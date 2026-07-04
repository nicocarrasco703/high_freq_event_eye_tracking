import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def main():

    subjects = [11,12,18,19,20,21,22,23,24]
    df_blinks = pd.concat([pd.read_csv('ground_truth/blink_gt_user_' + str(subject) + '.csv') for subject in subjects], ignore_index=True)
    # df_blinks.drop(df_blinks.columns[-1], axis=1, inplace=True)


    blink_duration = df_blinks['blink_end'] - df_blinks['blink_start']
    blink_duration_ms = blink_duration / 1e3
    mean_blink_duration_ms = np.mean(blink_duration_ms)
    min_blink_duration_ms = np.min(blink_duration_ms)
    max_blink_duration_ms = np.max(blink_duration_ms)
    std_blink_duration_ms = np.std(blink_duration_ms)
    print(f"Average blink duration: {mean_blink_duration_ms:.2f} ms")
    print(f"Min blink duration: {min_blink_duration_ms:.2f} ms")
    print(f"Max blink duration: {max_blink_duration_ms:.2f} ms")
    print(f"Std blink duration: {std_blink_duration_ms:.2f} ms")
    # plt.hist(blink_duration_ms, bins=20)
    plt.xlabel('Blink Duration (ms)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Blink Durations')
    plt.boxplot(blink_duration_ms, vert=False)
    plt.show()
    print(np.percentile(blink_duration_ms, [25, 50, 75, 95]))

if __name__ == "__main__":
    main()