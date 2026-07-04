import cv2 as cv
import numpy as np
from skimage import measure
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from skimage.filters import threshold_multiotsu

def frame_filtering(image, timestamp, binarization_thr, threshold_history, min_area=300, max_area=4000, kernel_size=5,
                    adaptive_thr=False):
    """
    Filters the binary image to find the pupil region based on area and compactness.

    :param image: Input binary image (numpy array)
    :param min_area: Minimum area of the pupil region to be considered
    :param max_area: Maximum area of the pupil region to be considered
    :param kernel_size: Size of the morphological operation kernel
    :param adaptive_thr: Use adaptive thresholding

    :return: pupil_mask (binary image of the pupil region)

    Args:
        adaptive_thr:
        threshold_history:
        binarization_thr:
    """

    # to grayscale
    gray_image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    # binarization
    _, binarized_image = cv.threshold(gray_image, binarization_thr, maxval=255, type=cv.THRESH_BINARY_INV)

    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv.morphologyEx(binarized_image, cv.MORPH_OPEN, kernel)
    cleaned = cv.morphologyEx(cleaned, cv.MORPH_CLOSE, kernel)

    label_image = measure.label(cleaned > 0, connectivity=2)

    min_row = 0
    regions = measure.regionprops(label_image)

    pupil_region = None
    best_compactness = 0.0

    roi = []

    for region in regions:
        area = region.area
        # filter regions based on area, delete those outside the specified range
        if not (min_area <= area <= max_area):
            label_image[label_image == region.label] = 0
            continue
        roi.append(region)

    # take the region with highest row in bounding box
    roi = sorted(roi, key=lambda r: r.bbox[0])

    for region in roi:
        if region.bbox[0] > min_row: # only consider regions that are below the current minimum row
            min_row = region.bbox[0]
            compactness = 4 * np.pi * region.area / (region.perimeter ** 2)
            if compactness > best_compactness:
                best_compactness = compactness
                pupil_region = region

    if adaptive_thr and pupil_region is not None:
        binarization_thr, thresholds, threshold_history = recalculate_bin_threshold(image, pupil_region.bbox, 10, threshold_history)

    if pupil_region != None:
        pupil_mask = (label_image == pupil_region.label).astype(np.uint8) * 255
    else:
        pupil_mask = np.zeros(label_image.shape, dtype=np.uint8)

    return pupil_mask, binarization_thr, threshold_history


def recalculate_bin_threshold(img, pupil_bbox, margin, threshold_history):

    min_row = max(pupil_bbox[0] - margin, 0)
    min_col = max(pupil_bbox[1] - margin, 0)
    max_row = pupil_bbox[2] + margin
    max_col = pupil_bbox[3] + margin

    max_row = min(max_row, img.shape[0])
    max_col = min(max_col, img.shape[1])

    roi = img[min_row:max_row, min_col:max_col]

    gray_roi = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
    thresholds = threshold_multiotsu(gray_roi)
    new_threshold = thresholds[0]
    threshold_history.append(new_threshold)

    return new_threshold, thresholds, threshold_history