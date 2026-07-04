import numpy as np
import pandas as pd
from pathlib import Path



def interval_iou(a_start, a_end, b_start, b_end):

    inter = max(
        0,
        min(a_end, b_end) - max(a_start, b_start)
    )
    union = (
        (a_end - a_start)
        + (b_end - b_start)
        - inter
    )
    if union == 0:
        return 0.0
    return inter / union


def evaluate_subject(intervals_a,intervals_b,iou_thresh=0.5):
    matches = []
    for i, (a_start, a_end) in enumerate(intervals_a):
        for j, (b_start, b_end) in enumerate(intervals_b):
            iou = interval_iou(
                a_start,
                a_end,
                b_start,
                b_end
            )
            matches.append((iou, i, j))

    matches.sort(reverse=True)

    matched_a = set()
    matched_b = set()

    tp = 0
    matched_ious = []
    unmatched_a = set(range(len(intervals_a)))
    unmatched_b = set(range(len(intervals_b)))

    # greedy matching
    for iou, i, j in matches:

        if iou < iou_thresh:
            break
        if i in matched_a:
            continue
        if j in matched_b:
            continue

        matched_a.add(i)
        matched_b.add(j)
        unmatched_a.discard(i)
        unmatched_b.discard(j)

        tp += 1
        matched_ious.append(iou)

    n_A = len(intervals_a)
    n_B = len(intervals_b)

    avg_duration_a = np.mean([
        (a_end - a_start)
        for a_start, a_end in intervals_a
    ]) if intervals_a else 0

    avg_duration_b = np.mean([
        (b_end - b_start)
        for b_start, b_end in intervals_b
    ]) if intervals_b else 0

    return {
        "tp": tp,
        "n_A": n_A,
        "n_B": n_B,
        "avg_duration_a": avg_duration_a,
        "avg_duration_b": avg_duration_b,
        "matched_ious": matched_ious,
        "unmatched_a_intervals": [
            intervals_a[i]
            for i in unmatched_a
        ],
        "unmatched_b_intervals": [
            intervals_b[j]
            for j in unmatched_b
        ]
    }



def load_intervals(csv_path):
    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return []
    return list(
        zip(
            df["blink_start"].values,
            df["blink_end"].values
        )
    )



def evaluate_dataset(dir_anno1,dir_anno2,iou_thresh=0.5):

    dir_anno1 = Path(dir_anno1)
    dir_anno2 = Path(dir_anno2)
    subjects = sorted(
        p.stem
        for p in dir_anno1.glob("*.csv")
    )
    total_tp = 0
    total_A = 0
    total_B = 0

    all_matched_ious = []
    per_subject_stats = []

    for subj in subjects:
        file1 = dir_anno1 / f"{subj}.csv"
        file2 = dir_anno2 / f"{subj}.csv"

        if not file2.exists():
            continue

        anno1 = load_intervals(file1)
        anno2 = load_intervals(file2)

        res = evaluate_subject(
            anno1,
            anno2,
            iou_thresh=iou_thresh
        )

        total_tp += res["tp"]
        total_A += res["n_A"]
        total_B += res["n_B"]

        all_matched_ious.extend(
            res["matched_ious"]
        )

        per_subject_stats.append({
            "subject": subj,
            "tp": res["tp"],
            "n_A": res["n_A"],
            "n_B": res["n_B"],
            "avg_duration_a": res["avg_duration_a"]/ 1e3,
            "avg_duration_b": res["avg_duration_b"]/ 1e3,
            "matched_ious": np.mean(res["matched_ious"]),
            "unmatched_a_intervals": res["unmatched_a_intervals"],
            "unmatched_b_intervals": res["unmatched_b_intervals"]
            
        })

    # ----------------------------------------------
    # MICRO metrics
    # ----------------------------------------------

    unmatched_A = total_A - total_tp
    unmatched_B = total_B - total_tp
    denom = total_A + total_B

    if denom > 0:
        agreement_rate = (
            2 * total_tp / denom
        )
    else:
        agreement_rate = 0
        disagreement_rate = 0

    mean_iou = (
        np.mean(all_matched_ious)
        if all_matched_ious
        else 0
    )

    median_iou = (
        np.median(all_matched_ious)
        if all_matched_ious
        else 0
    )

    return {
        # counts
        "total_tp": total_tp,
        "total_A": total_A,
        "total_B": total_B,
        "unmatched_A": unmatched_A,
        "unmatched_B": unmatched_B,

        # main metrics
        "agreement_rate": agreement_rate,
        "mean_iou": mean_iou,
        "median_iou": median_iou,

        #"n_matched_events": len(all_matched_ious),
        #"per_subject_stats": per_subject_stats
    }

def main():
    results = evaluate_dataset(
        dir_anno1="./ground_truth/nicom",
        dir_anno2="./ground_truth/nicoc",
        iou_thresh=0.5
    )
    print(results)


if __name__ == "__main__":
    main()