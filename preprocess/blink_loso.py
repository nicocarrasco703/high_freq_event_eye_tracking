from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import os
import numpy as np
import pandas as pd

from scipy.ndimage import gaussian_filter1d, label
from scipy.signal import find_peaks, peak_widths

from data_stream.eye_data import EyeDataset
from utils.stats import (
    event_batch_activity_profile,
    interpolate_activity_profile,
)
import matplotlib.pyplot as plt
import seaborn as sns


SUBJECTS = [4, 5, 6, 7, 11, 12, 13, 14, 15, 18, 19, 20, 22, 23] 


SUBJECTS_EYE = {
    4: "left",
    5: "left",
    6: "left",
    7: "left",
    11: "left",
    12: "left",
    13: "left",
    14: "left",
    15: "left",
    18: "right",
    19: "right",
    20: "right",
    21: "right",
    22: "right",
    23: "right",}


DT = 2e-3
DT_MS = DT * 1e3

TAU = 15e3

PERCENTILE_95_MS = 400
PERCENTILE_95_LEN = int(PERCENTILE_95_MS / DT_MS)

PROM_HIGH_GRID = 0.16
PROM_LOW_GRID = 0.099

REL_HEIGHT_HIGH = 0.9
REL_HEIGHT_LOW = 0.6


def evaluate_iou_detection(pred_mask, y, dt_ms, iou_thresh=0.5):

    labels_pred, _ = label(pred_mask)
    labels_gt, _ = label(y)

    pred_ids = np.unique(labels_pred)
    pred_ids = pred_ids[pred_ids != 0]

    gt_ids = np.unique(labels_gt)
    gt_ids = gt_ids[gt_ids != 0]

    matches = []

    for pid in pred_ids:
        idx_p = np.where(labels_pred == pid)[0]
        for gid in gt_ids:
            idx_g = np.where(labels_gt == gid)[0]

            inter = np.intersect1d(idx_p, idx_g).size
            union = np.union1d(idx_p, idx_g).size

            if union == 0:
                continue

            iou = inter / union
            matches.append((iou, pid, gid))

    matches.sort(reverse=True)
    matched_pred = set()
    matched_gt = set()

    tp = 0
    for iou, pid, gid in matches:
        if iou < iou_thresh:
            break
        if pid in matched_pred:
            continue
        if gid in matched_gt:
            continue

        matched_pred.add(pid)
        matched_gt.add(gid)
        tp += 1

    fp = len(pred_ids) - len(matched_pred)
    fn = len(gt_ids) - len(matched_gt)

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0
    )

    return tp, fp, fn, f1


def find_first_greater_index(seq, target):

    left, right = 0, len(seq) - 1
    result = -1
    while left <= right:
        mid = (left + right) // 2
        if seq[mid] > target:
            result = mid
            right = mid - 1
        else:
            left = mid + 1

    return result


def load_dense_gt(ts, subject):

    df = pd.read_csv(
        f"./ground_truth/blink_gt_user_{subject}.csv"
    )

    y = np.zeros_like(ts)
    for _, row in df.iterrows():

        start = row["blink_start"] / 1e6
        end = row["blink_end"] / 1e6

        s = find_first_greater_index(ts, start)
        e = find_first_greater_index(ts, end)

        y[s:e] = 1

    return y


def precompute_activity(events):

    if len(events) == 0:
        return None

    at_on, at_off, t_on, t_off = event_batch_activity_profile(
        events,
        tau=TAU,
    )

    if len(t_on) == 0 or len(t_off) == 0:
        return None

    t_min = min(np.min(t_on), np.min(t_off))
    t_max = max(np.max(t_on), np.max(t_off))

    at_on, _ = interpolate_activity_profile(
        at_on,
        t_on,
        t_min,
        t_max,
        dt=DT_MS * 1e3,
    )

    at_off, _ = interpolate_activity_profile(
        at_off,
        t_off,
        t_min,
        t_max,
        dt=DT_MS * 1e3,
    )

    max_at = max(np.max(at_on), np.max(at_off))
    at_on /= max_at + 1e-6
    at_off /= max_at + 1e-6

    balance = gaussian_filter1d(
        at_on - at_off,
        sigma=7,
    )

    balance /= np.max(np.abs(balance)) + 1e-6

    x = np.arange(
        t_min / 1e6,
        t_max / 1e6,
        DT,
    )

    return {
        "balance": balance,
        "x": x,
    }

def detect_blinks_from_activity(activity,prom_high,prom_low,
                                rel_height_high=0.8,rel_height_low=0.8):

    if activity is None:
        return None

    balance = activity["balance"]
    x = activity["x"]

    roots = np.where(np.diff(np.sign(balance)) != 0)[0]
    blink_mask = np.zeros_like(x, dtype=bool)

    window = PERCENTILE_95_LEN // 2
    for r in roots:
        if r - window < 0:
            continue

        if r + window >= len(balance):
            continue

        roi = balance[r - window : r]
        peaks, _ = find_peaks(roi, prominence=prom_high)

        if len(peaks) == 0:
            continue

        closest = peaks[np.argmin(np.abs(peaks - r))]
        width = peak_widths(roi, [closest],
                            rel_height=rel_height_high)[0][0]
        left = int(r - np.round(width))
        roi = -balance[r : r + window]
        peaks, _ = find_peaks(roi,prominence=prom_low)

        if len(peaks) == 0:
            continue

        closest = peaks[np.argmin(np.abs(peaks - r))]

        width = peak_widths(roi,[closest],
                            rel_height=rel_height_low)[0][0]

        right = int(r + np.round(width))
        blink_mask[left:right] = True

    return blink_mask, x


def main():

    base_path = os.getenv("EYE_DATASET_PATH")
    print(base_path)
    subject_activity = {}
    for subject in SUBJECTS:
        print("Loading subject", subject)
        eye_data = EyeDataset(
            base_path,
            user=subject,
        )
        if SUBJECTS_EYE[subject] == "left":
            eye_data.collect_data(0)
        else:
            eye_data.collect_data(1)

        events = eye_data.events
        activity = precompute_activity(events)
        subject_activity[subject] = activity

    print("\n\nRunning final evaluation with best parameters...\n")

    final_f1_scores = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    for subject in SUBJECTS:
        activity = subject_activity[subject]

        result = detect_blinks_from_activity(
            activity,
            PROM_HIGH_GRID,
            PROM_LOW_GRID,
            REL_HEIGHT_HIGH,
            REL_HEIGHT_LOW,
        )

        if result is None:
            continue

        mask, x = result
        y = load_dense_gt(x, subject)
        tp, fp, fn, f1 = evaluate_iou_detection(mask,y,DT_MS)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        print(f"Subject {subject} -> F1: {round(f1, 4)}")
        final_f1_scores.append(f1)

    print("Final F1 Scores (MACRO) per subject", final_f1_scores)
    avg_f1_macro = np.mean(final_f1_scores)
    print("Final macro F1:", round(avg_f1_macro, 4))

    denom = 2 * total_tp + total_fp + total_fn
    avg_f1_micro = 2 * total_tp / denom
    print("Final CV micro F1:", round(avg_f1_micro, 4))
    
   
if __name__ == "__main__":
    main()
   