import cv2
import numpy as np
import os
import argparse
from data_stream.eye_data import EyeDataset

parser = argparse.ArgumentParser(description='Arguments for using the eye visualizer')
parser.add_argument('--subject', type=int, default=24, help='which subject to evaluate')
parser.add_argument('--eye', default='left', choices=['left', 'right'],
                    help='Which eye to visualize, left or right')
opt = parser.parse_args()


def display_combined(events, frame_path, subject, frame_start):
    img_size = (260, 346)

    img_events = np.zeros(img_size, dtype=np.float64)
    if len(events) > 0:
        x = events['col']
        y = events['row']
        polarities = np.where(events['polarity'] == 1, 1, -1)
        np.add.at(img_events, (y, x), polarities)

    maxabsval = np.amax(np.abs(img_events))
    if maxabsval > 0:
        img_events_vis = ((img_events / maxabsval) * 127.5 + 127.5).astype(np.uint8)
    else:
        img_events_vis = np.full(img_size, 127, dtype=np.uint8)

    img_path = str(frame_path['img_path'])
    img_frame = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img_frame is None:
        print(f"Warning: Could not open {img_path}. Using blank frame.")
        img_frame = np.zeros(img_size, dtype=np.uint8)

    combined = cv2.hconcat([img_frame, img_events_vis])

    timestamp_sec = frame_start / 1e6
    text = f"Subject {subject} | Time: {timestamp_sec:.2f}s"
    cv2.putText(combined, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0) if maxabsval == 0 else (255, 255, 255), 2)

    cv2.imshow('Left: Frame | Right: Accumulated Events', combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        return False
    return True


def main():
    subject = opt.subject
    eye_data_path = os.getenv("EYE_DATASET_PATH")

    fps = 24.0
    frame_interval = int((1.0 / fps) * 1e6)

    dataset = EyeDataset(eye_data_path, subject)

    eye_str = 'left' if opt.eye == 'left' else 'right'
    eye_idx = 0 if opt.eye == 'left' else 1

    print(f'\nUsing the {eye_str} eye of subject {subject}')
    print(f'Loading Data from {eye_data_path}...')
    dataset.collect_data(eye_idx)

    start_time = dataset.events['timestamp'][0]
    end_time = dataset.events['timestamp'][-1]
    total_duration = end_time - start_time
    print(f'Total duration: {total_duration / 1e6:.2f} seconds')

    num_frames = int(total_duration / frame_interval) + 1

    abort_visualization = False

    for i in range(num_frames):
        frame_start = int(start_time + i * frame_interval)
        frame_end = min(int(frame_start + frame_interval), end_time)

        events_in_frame = dataset.get_events_for_an_interval(frame_start, frame_end)
        frames_in_interval = dataset.get_frames_for_an_interval(frame_start, frame_end + 1)

        if len(frames_in_interval) > 0:
            # Returns False if user presses 'q'
            keep_going = display_combined(events_in_frame, frames_in_interval[0], subject, frame_start - start_time)
            if not keep_going:
                abort_visualization = True
                break

    if abort_visualization:
        print("Visualization manually aborted by user.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()