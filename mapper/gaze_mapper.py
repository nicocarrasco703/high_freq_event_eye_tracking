from numpy.linalg import lstsq
from utils.stats import get_stable_fixation_center
import numpy as np
from scipy.linalg import lstsq


class Regressor():
    def __init__(self, eye_data, screen_size=(1080, 1920)):
        assert eye_data is not None, "eye_data cannot be None"
        self.screen_size = screen_size
        self.subject_data = eye_data
        self._is_fitted = False
        self._coef_x = None
        self._coef_y = None
        self._fov = None

    def _build_ls_calibration_matrix(self, pupil_centers, calibration_points):
        A_list = []
        Bx_list = []
        By_list = []

        for point in calibration_points:
            xcs, ycs = pupil_centers[point]
            for xc, yc in zip(xcs, ycs):
                A_list.append([xc ** 2, xc * yc, yc ** 2, xc, yc, 1])
                Bx_list.append(point[0])
                By_list.append(point[1])

        A = np.array(A_list)
        Bx = np.array(Bx_list)
        By = np.array(By_list)

        return A, Bx, By

    def fit(self, fov, pupil_ellipses, calibration_points):
        self._fov = fov
        pupil_centers = {}
        for point in calibration_points:
            timestamps = self.subject_data.get_stimulus_frame_timestamp(point)
            xcs, ycs, _ = get_stable_fixation_center(timestamps, pupil_ellipses, window_size=8)
            pupil_centers[point] = [xcs, ycs]

        A, Bx, By = self._build_ls_calibration_matrix(pupil_centers, calibration_points)

        self._coef_x = lstsq(A, Bx)[0]
        self._coef_y = lstsq(A, By)[0]

        self._is_fitted = True

    def predict(self, xc, yc):
        if not self._is_fitted:
            raise ValueError("The regressor is not fitted yet. Please call fit() first.")

        A_pred = np.array([xc ** 2, xc * yc, yc ** 2, xc, yc, 1])

        x_pred = np.dot(A_pred, self._coef_x)
        y_pred = np.dot(A_pred, self._coef_y)

        return x_pred, y_pred