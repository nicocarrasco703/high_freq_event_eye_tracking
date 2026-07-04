
import numpy as np
import cv2 as cv
from utils.image_processing import frame_filtering
from data_stream.camera_data import EVENT_DTYPE
from data_visualization.ellipse_visualization import show_fitted_ellipse
from math_helper.ellipse import ellipse_projection_distance, get_ellipse_params_from_equation
from utils.error_measures import calculate_mean_errors, calculate_errors


def online_fitting(candidate_points, gamma, b_update, A_update):
    """ Adjusts an ellipse to the given candidate points using least squares.

    :param candidate_points: candidate point array (N, 2)
    :param gamma: Ellipse update factor for multiple points, must be between 0 and 1. 0 drops old, 1 drops new.
    :param b_update: b column calculated last iteration (5, 1)
    :param A_update: A matrix calculated last iteration (5, 5)
    :returns:
     - estimated_ellipse: fitted ellipse coefficients (1, 6)
     - A_update: new A matrix (5, 5)
     - b_update: new b column (5, 1)
    """

    # init matrix A_new, column vector b
    A_new = np.zeros((5, 5), dtype=np.float64)
    estimated_ellipse, b = np.zeros((5, 1), dtype=np.float64), np.zeros((5, 1), dtype=np.float64)

    for i, point in enumerate(candidate_points):
        x = float(point[0])
        y = float(point[1])
        v_xy = np.array([[x ** 2], [x * y], [y ** 2], [x], [y]], dtype=np.float64)
        A_point = np.outer(v_xy, v_xy)
        A_new = A_new + A_point
        b = b + v_xy

    if len(candidate_points) > 1:
        A_update = gamma * A_update + (1 - gamma) * A_new
        b_update = gamma * b_update + (1 - gamma) * b
        estimated_ellipse = np.linalg.solve(A_update, b_update)

    estimated_ellipse = estimated_ellipse.reshape((1, 5))
    # add d = -1
    estimated_ellipse = np.concatenate((estimated_ellipse, np.array([[-1]])), axis=1)
    return estimated_ellipse, A_update, b_update


def process_frame(frame, timestamp, kernel_size, threshold_history, binarization_thr, adaptive_thr=False):
    """ Process frames to find candidate points for pupil fitting.

    :param frame: frame object
    :param timestamp: current timestamp of the frame
    :param kernel_size: kernel size for morphological operations, must be an odd integer
    :param threshold_history: history of binarization thresholds used in previous frames
    :param binarization_thr: fixed binarization threshold for the current frame
    :param adaptive_thr: if true, use adaptive thresholding

    :returns:
    - candidate_points: list of candidate points extracted from the frame
    - binarization_thr: updated binarization threshold for the next frame (if using adaptive thresholding)
    - threshold_history: updated history of binarization thresholds
    """

    candidate_points = []
    frame_img = frame['img']
    img = cv.cvtColor(frame_img, cv.COLOR_GRAY2BGR)

    filtered_image, new_bin_thr, threshold_history = frame_filtering(img, timestamp, binarization_thr,
                                                                     threshold_history, min_area=300, max_area=4000,
                                                                     kernel_size=kernel_size, adaptive_thr=adaptive_thr)

    if np.any(filtered_image):
        edges = cv.Canny(filtered_image, 100, 200)

        contours, _ = cv.findContours(edges, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

        contour = max(contours, key=cv.contourArea)

        list_of_tuples = [tuple(inner_list) for outer_list in contour for inner_list in outer_list]

        candidate_points.extend(list_of_tuples)

        binarization_thr = new_bin_thr

    return candidate_points, binarization_thr, threshold_history


def process_event(event, delta, pupil_ellipses, last_estimation_timestamp):
    """ Process event to find if it is a candidate point.

    :param event: candidate event
    :param delta: distance threshold for considering a point as an outlier when fitting the ellipse
    :param pupil_ellipses: dictionary of fitted ellipses with timestamps as keys
    :param last_estimation_timestamp: timestamp of the last fitted ellipse if any

    :return: list of candidate points that are at `delta` distance from the last fitted ellipse
    """

    # if I have no last estimation, use a default ellipse
    if last_estimation_timestamp is None:
        last_estimation = np.array(
            [0.0011111111111111111, 0, 0.0025, -0.40444444444444444, -0.65, 78.05444444444444]).reshape((1, 6))
    else:
        last_estimation = pupil_ellipses.get(last_estimation_timestamp)

    a, h, b, g, f, d = last_estimation.flatten()

    candidate_point = []

    x = event['col']
    y = event['row']

    distance, x_proj, y_proj = ellipse_projection_distance(x, y, a, h, b, g, f, d)

    if distance < delta:
        candidate_point.append((x, y))

    return candidate_point


def fit_pupil(eye_dataset, user_name, iterations, blink_timestamps, hyperparams=None, visualization_mode=False):
    """ Fits pupil ellipses over the eye dataset using online fitting.

    :param eye_dataset: data stream of Event and Frame objects for user `user_name`
    :param user_name: name of the user
    :param iterations: number of iterations to process
    :param blink_timestamps: list of blink timestamps to skip
    :param hyperparams: hyperparameters
        - gamma: Ellipse update factor for multiple points, must be between 0 and 1. 0 drops old, 1 drops new.
        - delta: Distance threshold for considering a point as an outlier when fitting the ellipse.
        - update_rate: How many candidate points to accumulate before fitting the ellipse.
        - bin_threshold: Binarization threshold for frame processing.
        - kernel_size: Kernel size for morphological operations in frame processing, must be an odd integer.
        - adaptive_thr: Whether to use adaptive thresholding for frame processing instead of a fixed binarization threshold.
    :param visualization_mode: Enable visualization mode

    :returns:
    - unused_events: the total number of unused events due to invalid ellipses
    - mean_center_distance_error: mean error in pixels of the distance between the center of the last event fitted ellipse and the center of the next frame ellipse (ground truth)
    - mean_iou_error: mean Intersection over Union (IoU) between the last event fitted ellipse and he next frame ellipse (ground truth)
    - pupil_ellipses: dictionary of fitted ellipses with timestamps as keys
    """

    # default hyperparameters
    gamma = 0.5
    delta = 3
    update_rate = 20
    binarization_thr = 30
    adaptive_thr = False

    if hyperparams is not None:
        gamma = hyperparams['gamma']
        delta = hyperparams['delta']
        update_rate = hyperparams['update_rate']
        binarization_thr = hyperparams['bin_threshold']
        kernel_size = hyperparams['kernel_size']
        adaptive_thr = hyperparams['adaptive_thr']


    if iterations == 0:
        iterations = len(eye_dataset)

    A_update = np.eye(5, 5, dtype=np.float64)
    b_update = np.zeros((5, 1), dtype=np.float64)
    A_update_inv = np.eye(5, 5, dtype=np.float64)

    total_unused_events = 0

    frame_to_plot = None
    last_fitted_timestamp = None
    saved_ellipse = False
    wait_for_frame = False

    event_candidate_points = []
    frame_candidate_points = []
    threshold_history = []
    pupil_ellipses = {}
    center_distance_errors = []
    iou_errors = []

    t0 = eye_dataset.events['timestamp'][0]
    blink_start = (blink_timestamps[0])[0]
    blink_end = (blink_timestamps[0])[1]



    for i, entry in enumerate(eye_dataset):

        if i == iterations:
            break

        current_timestamp = entry['timestamp']

        # blink filtering, we clip the blink interval by adding 50ms to supress outliers
        if current_timestamp >= blink_start-50_000 and current_timestamp <= blink_end + 50_000:
            continue
        elif current_timestamp > blink_end and len(blink_timestamps) > 1:
            blink_timestamps.pop(0)
            if len(blink_timestamps) != 0:
                blink_start = (blink_timestamps[0])[0]
                blink_end = (blink_timestamps[0])[1]
                A_update = np.eye(5, 5, dtype=np.float64)
                b_update = np.zeros((5, 1), dtype=np.float64)
                wait_for_frame = True

        if isFrame(entry):
            wait_for_frame = False
            frame_candidate_points, binarization_thr, threshold_history = process_frame(entry, current_timestamp,
                                                                                        kernel_size, threshold_history,
                                                                                        binarization_thr, adaptive_thr)
            np.random.shuffle(frame_candidate_points)
        elif isEvent(entry) and not wait_for_frame:
            event_candidate_point_for_timestamp = process_event(entry, delta, pupil_ellipses, last_fitted_timestamp)
            event_candidate_points.extend(event_candidate_point_for_timestamp)

        # update every 20 candidate points generated from events or if a frame arrives
        if len(frame_candidate_points) > 0:
            event_candidate_points = []
            ellipse, A_update, b_update = online_fitting(np.array(frame_candidate_points), gamma,
                                                                       b_update, A_update)
            try:
                get_ellipse_params_from_equation(*ellipse.flatten())
            except ValueError as e:
                if "The equation does not represent an ellipse" in str(e):
                    ellipse = None
            if ellipse is not None and isValidEllipse(ellipse):
                saved_ellipse = True
                pupil_ellipses[current_timestamp] = ellipse
                calculate_errors(current_timestamp, last_fitted_timestamp, center_distance_errors, iou_errors, pupil_ellipses)
                if visualization_mode:
                    if entry['img'] is not None:
                        frame_to_plot = entry['img']
                    if frame_to_plot is not None:
                        show_fitted_ellipse(user_name, current_timestamp - t0, ellipse, frame_to_plot, frame_candidate_points, True)
            frame_candidate_points = []
        elif len(event_candidate_points) == update_rate:
            ellipse, A_update, b_update = online_fitting(np.array(event_candidate_points), gamma,
                                                                       b_update, A_update)
            try:
                get_ellipse_params_from_equation(*ellipse.flatten())
            except ValueError as e:
                if "The equation does not represent an ellipse" in str(e):
                    total_unused_events += len(event_candidate_points)
                    ellipse = None
            if ellipse is not None and isValidEllipse(ellipse):
                saved_ellipse = True
                pupil_ellipses[current_timestamp] = ellipse
                if visualization_mode:
                    show_fitted_ellipse(user_name, current_timestamp - t0, ellipse, frame_to_plot, event_candidate_points, False)
            event_candidate_points = []

        # save last timestamp where an ellipse was fitted
        if saved_ellipse:
            last_fitted_timestamp = current_timestamp
            saved_ellipse = False

    mean_center_distance_error, mean_iou_error = calculate_mean_errors(center_distance_errors, iou_errors)

    print(f"-------- Pupil fitting algorithm ended after {iterations} iterations -------- \n")
    print(f'Last processed timestamp: {current_timestamp}')
    print(f'Last fitted ellipse timestamp: {last_fitted_timestamp}')
    print('Unused events due to invalid ellipses:', total_unused_events)
    print(f'Total fitted ellipses: {len(pupil_ellipses)}\n')
    print(f"Mean error in ellipse center distance: {mean_center_distance_error} pixels.")
    print(f"Mean Intersection over Union (IoU): {mean_iou_error}.")

    return total_unused_events, mean_center_distance_error, mean_iou_error, pupil_ellipses


def isValidEllipse(ellipse) -> bool:
    return not np.all(ellipse == np.array([0, 0, 0, 0, 0, -1]))


def isFrame(entry) -> bool:
    return isinstance(entry, dict) and entry.get('type') == 'frame'


def isEvent(entry) -> bool:
    return hasattr(entry, 'dtype') and entry.dtype == EVENT_DTYPE




