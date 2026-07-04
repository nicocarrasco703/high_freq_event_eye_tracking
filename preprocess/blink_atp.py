import os
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d, label
from scipy.signal import find_peaks, peak_widths
import pandas as pd
from data_stream.eye_data import EyeDataset
from utils.stats import event_batch_activity_profile, interpolate_activity_profile
import argparse

parser = argparse.ArgumentParser(description='Arguments for using the blink annotation pipeline')
parser.add_argument('--subjects', nargs="+", help='Subject/s to use')
parser.add_argument('--eye', default='left', choices=['left', 'right'],
                    help='Which eye to visualize, left or right')
parser.add_argument('--blink', default='pred', choices=['gt', 'pred'], help='Use ground truth blink annotations if available.')
opt = parser.parse_args()


highlight_color_1 = '#d01c8b'
highlight_color_2 = '#4dac26'
light_color_1 = '#fc8d59'
light_color_2 = '#91bfdb'
color_1 = '#0571b0'
color_2 = '#d73027'


def evaluate_iou_detection(pred_mask, y, dt_ms, iou_thresh=0.3):
    """
    Evaluate saccade detection using IoU matching.

    Args:
        pred_mask: boolean array of predicted saccades
        y: boolean array of ground truth saccades
        dt_ms: timestep in milliseconds
        iou_thresh: IoU threshold for matching (default 0.3)

    Returns:
        Dict with keys: 'tp', 'fp', 'fn', 'precision', 'recall', 'durations_ms'
    """
    # -------------------------
    # label segments
    # -------------------------
    labels_pred, n_pred = label(pred_mask)
    labels_gt, n_gt = label(y)

    pred_ids = np.unique(labels_pred)
    pred_ids = pred_ids[pred_ids != 0]

    gt_ids = np.unique(labels_gt)
    gt_ids = gt_ids[gt_ids != 0]

    # -------------------------
    # greedy IoU matching
    # -------------------------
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

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0

    print(
        "Pred events:", len(pred_ids),
        "GT events:", len(gt_ids)
    )
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1_score)

    # -------------------------
    # duration diagnostics
    # -------------------------
    durations_ms = [
        len(np.where(labels_pred == k)[0]) * dt_ms
        for k in pred_ids
    ]

    if len(durations_ms) > 0:
        print(
            "Durations ms:",
            np.min(durations_ms),
            np.median(durations_ms),
            np.max(durations_ms)
        )

    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'f1_score': f1_score,
        'precision': precision,
        'recall': recall,
        'durations_ms': durations_ms,
        'pred_ids': pred_ids,
        'gt_ids': gt_ids
    }

def load_dense_gt(ts, csv_file):

    df = pd.read_csv(csv_file)
    y = np.zeros_like(ts)

    for _,row in df.iterrows():
        blink_start = row['blink_start'] / 1e6
        blink_end = row['blink_end'] / 1e6
        start_idx = find_first_greater_index(ts, blink_start)
        end_idx = find_first_greater_index(ts, blink_end)
        y[start_idx:end_idx] = 1

    return y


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


def plot_blink_predictions_and_gt(at_balance, t, t0, blink_idxs, blinks_gt, interval_ms, subject, i):
    plt.figure(figsize=(12, 4))


    plt.plot((t-t0)/1e6, at_balance, color='tab:blue', label='$A_{ON} - A_{OFF}$')
    plt.xticks(np.arange(interval_ms * i, interval_ms * i + interval_ms + 1, 1))
    plt.grid(True)


    for idx, blink in enumerate(blink_idxs):
        label = 'Predicted blink' if idx == 0 else '_nolegend_'
        blink_start_time = t[blink[0]]
        blink_end_time = t[blink[1]]
        plt.axvspan(blink_start_time/1e6, blink_end_time/1e6, color=highlight_color_1, alpha=0.3, label=label)

    for idx, blink in enumerate(blinks_gt):
        label = 'GT Blink' if idx == 0 else '_nolegend_'
        plt.axvspan((blink[0] - t0)/1e6, (blink[1] - t0)/1e6, color=highlight_color_2, alpha=0.3, label=label)

    plt.ylabel('Normalised Activity [events/s]')
    plt.xlabel('Time [s]')
    plt.title(f'Subject {subject} - Difference of activity profiles')
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_blink_predictions(at_balance, t, t0, blink_idxs, interval_ms, subject, i):
    plt.figure(figsize=(12, 4))


    plt.plot((t-t0)/1e6, at_balance, color='tab:blue', label='$A_{ON} - A_{OFF}$')
    plt.xticks(np.arange(interval_ms * i, interval_ms * i + interval_ms + 1, 1))
    plt.grid(True)


    for idx, blink in enumerate(blink_idxs):
        label = 'Predicted blink' if idx == 0 else '_nolegend_'
        blink_start_time = t[blink[0]]
        blink_end_time = t[blink[1]]
        plt.axvspan(blink_start_time/1e6, blink_end_time/1e6, color=highlight_color_1, alpha=0.3, label=label)

    plt.ylabel('Activity difference')
    plt.xlabel('Time [s]')
    plt.title(f'Subject {subject} - Difference of activity profiles')
    plt.legend()
    plt.tight_layout()
    plt.show()

def main():
    user_train = opt.subjects


    # N_BINS = 30000
    # user_train =[4,5,11,15,18,20]
    # user_train = [13]
    # user_val = [21,22,23,24]
    # experiments = [1]
    base_path = os.getenv("EYE_DATASET_PATH")


    # PARAMETERS
    dt = 2e-3  # 2ms time step
    dt_ms = dt * 1e3
    tau = 15e3  # 10ms for activity profile
    MIN_DUR_MS = 80
    MAX_DUR_MS = 690
    PERCENTILE_75_MS = 240 #310
    PERCENTILE_95_MS = 300 #445

    # ------------------

    MIN_LEN = int(MIN_DUR_MS / dt_ms)
    MAX_LEN = int(MAX_DUR_MS / dt_ms)
    PERCENTILE_75_LEN = int(PERCENTILE_75_MS / dt_ms)
    PERCENTILE_95_LEN = int(PERCENTILE_95_MS / dt_ms)
    PROMINENCE_HIGH = 0.30
    PROMINENCE_LOW = 0.05

    # ----------------------
    all_tp = 0
    all_fp = 0
    all_fn = 0

    # blinks_gt = {u: [] for u in user_train}
    for user_name in (user_train):
        eye_data = EyeDataset(base_path, user=user_name)
        if opt.eye == 'left':
            print('Processing the left eye of subject ' + str(user_name) + '\n')
            eye_data.collect_data(0)
        else:
            print('Processing the right eye of subject ' + str(user_name) + '\n')
            eye_data.collect_data(1)
        events = eye_data.events

        at_on, at_off, t_on, t_off = event_batch_activity_profile(events, tau=tau)
        t_min = np.min([np.min(t_on), np.min(t_off)])
        t_max = np.max([np.max(t_on), np.max(t_off)])
        at_on, t = interpolate_activity_profile(at_on, t_on, t_min, t_max, dt=dt_ms * 1e3)
        at_off, _ = interpolate_activity_profile(at_off, t_off, t_min, t_max, dt=dt_ms * 1e3)

        # Get actual time duration in seconds and normalize activity
        t_min = t_min / 1e6
        t_max = t_max / 1e6
        max_at = np.max([np.max(at_on), np.max(at_off)])
        at_on = at_on / (max_at + 1e-6)
        at_off = at_off / (max_at + 1e-6)
        x = np.arange(t_min, t_max, dt)
        # Compute polarity balance with smoothing
        polarity_balance = (at_on - at_off)
        balance_s = gaussian_filter1d(polarity_balance, sigma=7)
        balance_s = balance_s / (np.max(np.abs(balance_s)) + 1e-6)

        if opt.blink == 'gt':
            y = load_dense_gt(x, f'ground_truth/blink_gt_user_{user_name}.csv')
            blink_mask = np.zeros_like(y, dtype=bool)

        # Find roots and search region 100ms before and after root
        roots = np.where(np.diff(np.sign(balance_s)) != 0)[0]
        window = PERCENTILE_95_LEN // 2
        blink_idxs = []
        for i, r in enumerate(roots):
            if r - window < 0 or r + window >= len(balance_s):
                continue
            roi = balance_s[r - window:r]
            peaks, props = find_peaks(
                roi,
                prominence=PROMINENCE_HIGH,
                distance=int(60 / dt_ms),
            )

            if (len(peaks) > 0):
                # print("Left Blink candidate at root ", x[r], " with peaks at ", peaks)
                distance_to_r = np.abs(peaks - r)
                closest_peak = peaks[np.argmin(distance_to_r)]
                peak_width = peak_widths(roi, [closest_peak], rel_height=1)[0][0]
                left = int(r - np.round(peak_width))

                # Find right negative peak after root
                window = PERCENTILE_95_LEN // 2
                roi = -balance_s[r:r + window]
                peaks, props = find_peaks(
                    roi,
                    prominence=PROMINENCE_LOW,
                    distance=int(60 / dt_ms),
                )
                if (len(peaks) > 0):
                    # print("Right Blink candidate at root ", r, " with peaks at ", peaks)
                    distance_to_r = np.abs(peaks - r)
                    closest_peak = peaks[np.argmin(distance_to_r)]
                    peak_width = peak_widths(roi, [closest_peak], rel_height=1)[0][0]
                    right = int(r + np.round(peak_width))
                    blink_idxs.append((left, right))
                    if opt.blink == 'gt':
                        blink_mask[left:right] = True
                    # blinks_gt[user_name].append([x[left], x[right]])
                else:
                    # print("No right peak found")
                    continue



        start_time = eye_data.events['timestamp'][0]
        end_time = eye_data.events['timestamp'][-1]
        interval = end_time - start_time

        print(f"First timestamp: {start_time}")

        print(start_time)
        if opt.blink == 'gt':
            with open(f'./ground_truth/blink_gt_user_{user_name}.csv', 'r') as f:
                reader = csv.reader(f)
                reader.__next__()
                blinks_gt = [(int(row[0]), int(row[1])) for row in reader]
            plot_blink_predictions_and_gt(balance_s, t, start_time, blink_idxs, blinks_gt, int(interval / 1e6), user_name, 0)
            df_gt_blinks = pd.read_csv(f'./ground_truth/blink_gt_user_{user_name}.csv')
            print(f"User {user_name}\n")
            total_gt_blinks = len(df_gt_blinks)-1
            print(f"Total ground truth blinks: {total_gt_blinks}\n")

        else:
            plot_blink_predictions(balance_s, t, start_time, blink_idxs, int(interval / 1e6), user_name, 0)

        # save prediction timestamps on csv file
        with open(f'predictions/blink_predictions_user_{user_name}.csv', 'w') as f:
            f.write('blink_start,blink_end\n')
            for left, right in blink_idxs:
                f.write(f'{int(t[left] + start_time)},{int(t[right] + start_time)}\n')

        print(f"Total predicted blinks: {len(blink_idxs)}\n\n")

        if opt.blink == 'gt':
            results = evaluate_iou_detection(blink_mask, y, dt_ms,iou_thresh=0.5)
            print(results['fn'])
            all_tp += results['tp']
            all_fp += results['fp']
            all_fn += results['fn']

        print("-------------------------------")

    # Run evaluation
    if opt.blink == 'gt':
        precision = all_tp / (all_tp + all_fp) if (all_tp + all_fp) > 0 else 0
        recall = all_tp / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0

        print("GLOBAL RESULTS")
        print("TP:", all_tp)
        print("FP:", all_fp)
        print("FN:", all_fn)

        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 score", 2*precision*recall/(precision+recall+1e-6))

    # print("Average blink duration")

if __name__ == "__main__":
    main()