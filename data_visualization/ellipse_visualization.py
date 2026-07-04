import cv2 as cv
import numpy as np

from math_helper.ellipse import get_ellipse_params_from_equation


def show_fitted_ellipse(user_name, timestamp, ellipse, frame=None, used_points=[], from_frame=False):
    a, h, b, g, f, d = ellipse.flatten()
    if frame is not None:
        display_img = cv.cvtColor(frame, cv.COLOR_GRAY2BGR)
    else:
        display_img = np.zeros((260, 346, 3), dtype=np.uint8)
    try:
        center_new, axes_new, angle_new, _ = get_ellipse_params_from_equation(a, h, b, g, f, d)

        if not np.any(np.isnan(center_new)) and not np.isnan(axes_new[0]) and not np.isnan(axes_new[1]):
            center_new_int = (int(round(center_new[0])), int(round(center_new[1])))
            axes_new_int = (int(round(axes_new[0])), int(round(axes_new[1])))
            angle_new_float = float(angle_new)

            cv.ellipse(display_img, center_new_int, axes_new_int, angle_new_float, 0, 360, (82, 189, 247), 2)

    except ValueError as e:
        if str(e) == "The equation does not represent an ellipse.":
            print(f"Cannot plot ellipse at timestamp {timestamp} for user {user_name}: Not a valid ellipse.")


    point_color = (255, 0, 255) if from_frame else (0, 255, 0)

    for p in used_points:
        cv.circle(display_img, (int(p[0]), int(p[1])), 1, point_color, -1)

    info_text = f'User {user_name} | TS: {timestamp / 1e6:.3f} | {"Frame" if from_frame else "Events"}'
    cv.putText(display_img, info_text, (10, 20), cv.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    cv.imshow('Pupil Fit', display_img)

    if cv.waitKey(1) & 0xFF == ord('q'):
        cv.destroyAllWindows()
        exit()
