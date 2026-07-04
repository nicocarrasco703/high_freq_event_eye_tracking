import argparse
import random
from data_stream.eye_data import EyeDataset
import os
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image as Image

eye_data_path = '/data/eye_data'

parser = argparse.ArgumentParser(description='Arguments for using the eye visualizer')
parser.add_argument('--subject', type=int, default=24, help='which subject to evaluate')
parser.add_argument('--eye', default='left', choices=['left', 'right'],
                    help='Which eye to visualize, left or right')
parser.add_argument('--start_time', type=int, default=0, help='Start time for visualization in microseconds')
parser.add_argument('--end_time', type=int, default=0, help='End time for visualization in microseconds')
parser.add_argument('--interval', type=int, default=0, help='Interval duration in seconds for generating frames, default is full recording')
opt = parser.parse_args()

def plot_combined(events, frame_path, subject, timelapse, k, frame_end_timestamp):
    img_size = (260, 346)
    img_events = np.zeros(img_size, np.float64)
    for event in events:
        x, y = event['col'], event['row']
        img_events[y, x] += (1 if event['polarity'] == 1 else -1)
    try:
        img_frame = Image.open(str(frame_path['img_path'])).convert("L")
    except OSError:
        print(f"Error while opening image at {frame_path['img_path']}")
        img_frame = None

    if timelapse % 1e6 == 0:
        title = f"Data at {int(timelapse / 1e6)} seconds (timestamp {frame_end_timestamp})"
    else:
        title = f"Data at {int(timelapse / 1e3)} milliseconds (timestamp {frame_end_timestamp})"

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle(title, fontsize=16)

    # Left: grayscale frame
    if img_frame is not None:
        axes[0].imshow(img_frame, cmap='gray')
    axes[0].set_xlabel("x [pixels]")
    axes[0].set_ylabel("y [pixels]")

    # Right: polarity balance
    maxabsval = np.amax(np.abs(img_events))
    im = axes[1].imshow(img_events, cmap='gray', clim=(-maxabsval, maxabsval),
                        interpolation='nearest', aspect='auto')
    axes[1].set_xlabel("x [pixels]")
    axes[1].set_ylabel("y [pixels]")
    fig.colorbar(im, ax=axes[1])

    plt.tight_layout()

    save_path = f'data_analysis/user{subject}/combined_frames'
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(f'{save_path}/user{subject}_combined_{timelapse}.png')
    plt.close()

def plot_polarity_frame(events, subject, i, k):
    img_size = (260, 346)
    img = np.zeros(img_size, np.float64)

    for event in events:
        x, y = event['col'], event['row']
        img[y, x] += (1 if event['polarity'] == 1 else -1)

    plt.figure(figsize=(3.46, 2.60))


    maxabsval = np.amax(np.abs(img)) if np.any(img) else 1
    plt.imshow(img, cmap='viridis', clim=(-maxabsval, maxabsval), interpolation='nearest')

    plt.axis('off')
    plt.gca().set_axis_off()
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)

    save_path = f'data_analysis/user{subject}/event_polarity_frames_{k}'
    os.makedirs(save_path, exist_ok=True)

    plt.savefig(
        f'{save_path}/user{subject}_polarity_frame_{i}.png',
        bbox_inches='tight',
        pad_inches=0,
        transparent=True
    )
    plt.close()

def plot_polarity_balance(events, subject, timelapse, k):
    img_size = (260, 346)
    img = np.zeros(img_size, np.float64)
    for event in events:
        x, y = event['col'], event['row']
        img[y, x] += (1 if event['polarity'] == 1 else -1)
    fig = plt.figure(figsize=(12, 8))

    save_path = f'data_analysis/user{subject}/event_polarity_frames_{k}'
    output_image = f'{save_path}/user{subject}_polarity_frame_{timelapse}.png'

    if timelapse % 1e6 == 0:
        timelapse = int(timelapse / 1e6)
        fig.suptitle(f'Balance of event polarities at {timelapse} seconds', fontsize=16)
    else:
        timelapse = int(timelapse / 1e3)
        fig.suptitle(f'Balance of event polarities from {timelapse} miliseconds', fontsize=16)

    maxabsval = np.amax(np.abs(img))
    plt.imshow(img, cmap='seismic_r', clim=(-maxabsval, maxabsval), interpolation='nearest', aspect='auto')
    plt.xlabel("x [pixels]")
    plt.ylabel("y [pixels]")
    plt.tight_layout()
    plt.colorbar()
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(output_image)
    plt.close()

def plot_frame(frame, subject, timelapse, k):
    save_path = f'./data_analysis/user{subject}/frames_{k}'
    output_image = f'{save_path}/user{subject}_frame_{timelapse}.png'
    fig = plt.figure(figsize=(12, 8))
    try:
        img = Image.open(str(frame['img_path'])).convert("L")
    except OSError as e:
        print(f"Error while opening image at {frame['img_path']}")
        img = None
    if timelapse % 1e6 == 0:
        timelapse = int(timelapse / 1e6)
        fig.suptitle(f'Frame at {timelapse} seconds', fontsize=16)
    else:
        timelapse = int(timelapse / 1e3)
        fig.suptitle(f'Frame at {timelapse} miliseconds', fontsize=16)
    maxabsval = np.amax(np.abs(img))
    plt.imshow(frame, cmap='gray')
    plt.xlabel("x [pixels]")
    plt.ylabel("y [pixels]")
    plt.tight_layout()
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(output_image)
    plt.close()

def main():
    subjects = ['23']
    for subject in subjects:

        dataset = EyeDataset(eye_data_path, subject)

        if opt.eye == 'left':
            print('Using the left eye of subject ' + str(subject) + '\n')
            print('Loading Data from ' + eye_data_path + '..... \n')
            dataset.collect_data(0)
        else:
            print('Using the right eye of subject ' + str(subject)+ '\n')
            print('Loading Data from ' + eye_data_path + '..... \n')
            dataset.collect_data(1)
        total_duration = (dataset.events['timestamp'][-1] - dataset.events['timestamp'][0])
        print(f'Total duration of recording: {total_duration/1e6:.2f} seconds\n\n')

        num_recordings = 1
        interval = int(total_duration)

        if opt.start_time == 0 and opt.end_time == 0:
            start_time = dataset.events['timestamp'][0]
            end_time = dataset.events['timestamp'][-1]
            if opt.interval != 0:
                interval = int(opt.interval * 1e6)
                num_recordings = int((end_time - start_time) / interval) + 1
        else:
            start_time = opt.start_time
            end_time = opt.end_time
            if opt.interval != 0:
                interval = int(opt.interval * 1e6)
                num_recordings = int((end_time - start_time) / interval) + 1

        for k in range(num_recordings):
            frame_interval = 40e3
            t1 = int(start_time + k * interval)
            t2 = int(t1 + interval)

            num_frames = int((t2 - t1) / frame_interval) + 1

            for i in range(num_frames):
                frame_start = int(t1 + i * frame_interval)
                frame_end = min(int(frame_start + frame_interval), t2)
                events_in_frame = dataset.get_events_for_an_interval(frame_start, frame_end)
                frames_in_interval = dataset.get_frames_for_an_interval(frame_start, frame_end + 1)
                if len(frames_in_interval) > 0:
                    plot_combined(events_in_frame, frames_in_interval[0], subject,  int(k * 30e6) + frame_interval * i, k, frame_end)


if __name__ == '__main__':
    main()