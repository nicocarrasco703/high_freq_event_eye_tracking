from math_helper.ellipse import get_ellipse_center
import numpy as np
from skimage.filters import threshold_multiotsu


def get_stable_fixation_center(timestamps, pupil_ellipses, window_size=10):
    if len(timestamps) == 0:
        raise ValueError("No timestamps provided.")

    centers = []
    centers_timestamps = []
    for i, t in enumerate(timestamps):
        try:
            xc, yc = get_ellipse_center(pupil_ellipses[t].flatten())
            centers.append((xc, yc))
            centers_timestamps.append(t)
        except KeyError:
            continue

    if not centers:
        raise ValueError("No valid pupil ellipses found for the given timestamps.")

    centers = np.array(centers)

    if len(centers) < window_size:
        return np.median(centers[:, 0]), np.median(centers[:, 1]), centers_timestamps

    min_variance = float('inf')
    best_window = None

    for i in range(len(centers) - window_size + 1):
        window = centers[i: i + window_size]

        var_x = np.var(window[:, 0])
        var_y = np.var(window[:, 1])
        total_var = var_x + var_y

        if total_var < min_variance:
            min_variance = total_var
            best_window = window
            ts = centers_timestamps[i: i + window_size]

    # stable_xc = np.median(best_window[:, 0])
    # stable_yc = np.median(best_window[:, 1])

    # return stable_xc, stable_yc, ts
    xcs = best_window[:, 0]
    ycs = best_window[:, 1]
    return xcs, ycs, ts

def event_batch_activity_profile(events, tau=50e3, scale=10000):
    last_on =  -1
    last_off = -1
    at_on = []
    at_on_timestamps = []
    at_off  = []
    at_off_timestamps = []
    for event in events:
        polarity = event['polarity']
        t = event['timestamp']
        if polarity > 0:
            if last_on == -1:
                last_on = t
                at_on.append(1)
                at_on_timestamps.append(t)
            else:
                dt = (t - last_on) / tau
                at_on.append(at_on[-1]*np.exp(-dt) + 1/scale)
                last_on = t
                at_on_timestamps.append(t)
        else:
            if last_off == -1:
                last_off = t
                at_off.append(1)
                at_off_timestamps.append(t)
            else:
                dt = (t - last_off) / tau
                at_off.append(at_off[-1]*np.exp(-dt) + 1/scale)
                last_off = t
                at_off_timestamps.append(t)
    return at_on, at_off, at_on_timestamps, at_off_timestamps


def interpolate_activity_profile(activity, timestamps, t_min, t_max,  dt=2e-3):
    activity = np.asarray(activity, dtype=np.float32)
    timestamps = np.asarray(timestamps, dtype=np.float64)

    if len(activity) < 2:
        return None

    t_new = np.arange(t_min, t_max, dt)

    activity_interp = np.interp(t_new, timestamps, activity)

    return activity_interp, t_new