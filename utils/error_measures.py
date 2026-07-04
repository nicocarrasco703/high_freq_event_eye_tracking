import numpy as np
import cv2 as cv
from numpy.typing import NDArray
from math_helper.ellipse import get_ellipse_params_from_equation, get_ellipse_center

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def plot_ellipses_debug(
    ellipse1: NDArray,
    ellipse2: NDArray,
    label1: str = "Ellipse 1",
    label2: str = "Ellipse 2",
    img_size: tuple = (260, 346),
    title: str = "Ellipse Debug View"
):
    """Plot two ellipses with their centers and the distance vector between them.

    :param ellipse1: first ellipse coefficients (1, 6)
    :param ellipse2: second ellipse coefficients (1, 6)
    :param label1: label for the first ellipse
    :param label2: label for the second ellipse
    :param img_size: image size (height, width)
    :param title: plot title
    """
    center1, axes1, angle1, _ = get_ellipse_params_from_equation(*ellipse1.flatten())
    center2, axes2, angle2, _ = get_ellipse_params_from_equation(*ellipse2.flatten())

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    ellipse_patch1 = patches.Ellipse(
        xy=(center1[0], center1[1]),
        width=axes1[0] * 2,
        height=axes1[1] * 2,
        angle=angle1,
        linewidth=2,
        edgecolor="royalblue",
        facecolor="royalblue",
        alpha=0.3,
        label=label1,
    )
    ellipse_patch2 = patches.Ellipse(
        xy=(center2[0], center2[1]),
        width=axes2[0] * 2,
        height=axes2[1] * 2,
        angle=angle2,
        linewidth=2,
        edgecolor="tomato",
        facecolor="tomato",
        alpha=0.3,
        label=label2,
    )

    ax.add_patch(ellipse_patch1)
    ax.add_patch(ellipse_patch2)

    border1 = patches.Ellipse(
        xy=(center1[0], center1[1]),
        width=axes1[0] * 2,
        height=axes1[1] * 2,
        angle=angle1,
        linewidth=2,
        edgecolor="royalblue",
        facecolor="none",
    )
    border2 = patches.Ellipse(
        xy=(center2[0], center2[1]),
        width=axes2[0] * 2,
        height=axes2[1] * 2,
        angle=angle2,
        linewidth=2,
        edgecolor="tomato",
        facecolor="none",
    )
    ax.add_patch(border1)
    ax.add_patch(border2)

    ax.plot(*center1, "o", color="royalblue", markersize=7, zorder=5)
    ax.plot(*center2, "o", color="tomato", markersize=7, zorder=5)

    ax.annotate(
        f"  {label1}\n  ({center1[0]:.1f}, {center1[1]:.1f})",
        xy=center1, fontsize=9, color="royalblue", va="bottom"
    )
    ax.annotate(
        f"  {label2}\n  ({center2[0]:.1f}, {center2[1]:.1f})",
        xy=center2, fontsize=9, color="tomato", va="bottom"
    )

    distance = np.linalg.norm(np.array(center2) - np.array(center1))
    ax.annotate(
        "",
        xy=center2,
        xytext=center1,
        arrowprops=dict(
            arrowstyle="->",
            color="black",
            lw=1.8,
            connectionstyle="arc3,rad=0.0",
        ),
        zorder=6,
    )

    mid = ((center1[0] + center2[0]) / 2, (center1[1] + center2[1]) / 2)
    ax.annotate(
        f"d = {distance:.2f}px",
        xy=mid,
        fontsize=9,
        color="black",
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.7),
    )

    ax.set_xlim(0, img_size[1])
    ax.set_ylim(img_size[0], 0)  # Flip Y to match image coordinates
    ax.set_aspect("equal")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()

def intersection_over_union(ellipse1: NDArray, ellipse2: NDArray) -> float:
    """ Calculate the Intersection over Union (IoU) between two ellipses.

    :param ellipse1: first ellipse coefficients (1, 6)
    :param ellipse2: second ellipse coefficients (1, 6)

    :return: IoU value
    """

    center1, axes1, angle1, _ = get_ellipse_params_from_equation(*ellipse1.flatten())
    center2, axes2, angle2, _ = get_ellipse_params_from_equation(*ellipse2.flatten())

    img_size = (260, 346)
    img1 = np.zeros(img_size, dtype=np.uint8)
    img2 = np.zeros(img_size, dtype=np.uint8)

    # Draw ellipses
    cv.ellipse(img1, (int(center1[0]), int(center1[1])), (int(axes1[0]), int(axes1[1])),
               angle1, 0, 360, 255, -1)
    cv.ellipse(img2, (int(center2[0]), int(center2[1])), (int(axes2[0]), int(axes2[1])),
               angle2, 0, 360, 255, -1)

    # Calculate intersection and union
    intersection = np.logical_and(img1, img2)
    union = np.logical_or(img1, img2)

    iou = np.sum(intersection) / np.sum(union) if np.sum(union) != 0 else 0

    return iou

def dist_between_centers(current_fitted_ellipse: NDArray, last_fitted_ellipse: NDArray) -> float:
    """ Calculate the Euclidean distance between the centers of two ellipses.

    :param current_fitted_ellipse: current fitted ellipse coefficients (1, 6)
    :param last_fitted_ellipse: last event fitted ellipse coefficients (1, 6)

    :return: Euclidean distance between the centers of the two ellipses

    """

    frame_ellipse_center = get_ellipse_center(current_fitted_ellipse[0])
    last_event_ellipse_center = get_ellipse_center(last_fitted_ellipse[0])
    res = np.linalg.norm(frame_ellipse_center - last_event_ellipse_center, ord=2)
    return res

def calculate_mean_errors(center_distance_errors: list[float], iou_errors: list[float]) -> tuple[float, float]:
    center_distance_errors = np.array(center_distance_errors)
    mean_center_distance_error = np.inf
    if center_distance_errors.size > 0:
        mean_center_distance_error = np.mean(center_distance_errors)
    iou_errors = np.array(iou_errors)
    mean_iou_error = 0
    if iou_errors.size > 0:
        mean_iou_error = np.mean(iou_errors)
    return mean_center_distance_error, mean_iou_error

def calculate_errors(
    current_timestamp, last_fitted_timestamp,
    center_distance_errors, iou_errors, pupil_ellipses,
    debug: bool = False
):
    if last_fitted_timestamp is not None:
        current_fitted_ellipse = pupil_ellipses[current_timestamp]
        last_fitted_ellipse = pupil_ellipses[last_fitted_timestamp]
        distance_error = dist_between_centers(current_fitted_ellipse, last_fitted_ellipse)
        iou_error = intersection_over_union(current_fitted_ellipse, last_fitted_ellipse)
        center_distance_errors.append(distance_error)
        iou_errors.append(iou_error)

        if debug:
            plot_ellipses_debug(
                current_fitted_ellipse,
                last_fitted_ellipse,
                label1=f"Current ({current_timestamp})",
                label2=f"Last ({last_fitted_timestamp})",
                title=f"IoU={iou_error:.3f}  |  dist={distance_error:.2f}px"
            )