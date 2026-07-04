import numpy as np
import matplotlib.pyplot as plt
import argparse
from data_stream.eye_data import EyeDataset
from scipy.ndimage import gaussian_filter1d
from utils.stats import event_batch_activity_profile, interpolate_activity_profile

eye_data_path = '/data/eye_data'

parser = argparse.ArgumentParser(description='Arguments to plot the activity profile of a subject')
parser.add_argument('--subject', type=int, default=24, help='which subject to evaluate')
parser.add_argument('--eye', default='left', choices=['left', 'right'],
                    help='Which eye to visualize, left or right')
parser.add_argument('--start_time', type=int, default=0, help='Start time for visualization in microseconds')
parser.add_argument('--end_time', type=int, default=0, help='End time for visualization in microseconds')
parser.add_argument('--interval', type=int, default=0,
                    help='Interval duration in seconds for generating frames, default is full recording')
opt = parser.parse_args()


def plot_activity_profile(at_on, at_off, balance_s, t, t0, interval, i, subject):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(19, 10), sharex=True)

    ax1.plot((t - t0) / 1e6, at_on, color='tab:orange', label='$A_{ON}$')
    ax1.plot((t - t0) / 1e6, at_off, color='tab:blue', label='$A_{OFF}$')

    ax1.set_xticks(np.arange(interval * i, interval * i + interval + 1, 1))
    ax1.grid(True)

    ax2.plot((t - t0) / 1e6, balance_s, color='tab:green', label='$A_{ON} - A_{OFF}$')
    ax2.set_xticks(np.arange(interval * i, interval * i + interval + 1, 1))
    ax2.grid(True)


    fig.supylabel('Normalised Activity [events/s]')
    fig.supxlabel('Time [s]')
    ax1.legend()
    ax2.legend()
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    subjects_blink_events = []
    blink_duration = 250_000 # 250ms in us

    eye_data = EyeDataset(eye_data_path, opt.subject)
    user = opt.subject

    if opt.eye == 'left':
        print('Using the left eye of subject ' + str(user) + '\n')
        print('Loading Data from ' + eye_data_path + '..... \n')
        eye_data.collect_data(0)
    else:
        print('Using the right eye of subject ' + str(user)+ '\n')
        print('Loading Data from ' + eye_data_path + '..... \n')
        eye_data.collect_data(1)

    # total duration of the recording in seconds
    total_duration = (eye_data.events['timestamp'][-1] - eye_data.events['timestamp'][0]) / 1e6

    t0 = eye_data.events['timestamp'][0]
    num_intervals = 1
    interval = int(total_duration)
    start_time = int(opt.start_time)
    end_time = int(opt.end_time)

    if start_time == 0 and end_time == 0:
        start_time = eye_data.events['timestamp'][0]
        end_time = eye_data.events['timestamp'][-1]
        if opt.interval != 0:
            interval = int(opt.interval * 1e6)
            num_intervals = int((end_time - start_time) / interval) + 1
        else:
            interval = end_time - start_time
            num_intervals = 1
    else:
        if opt.interval != 0:
            interval = int(opt.interval * 1e6)
            num_intervals = int((end_time - start_time) / interval) + 1
        else:
            interval = end_time - start_time
            num_intervals = 1

    for i in range(num_intervals):
        t1 = int(start_time + i * interval)
        t2 = int(t1 + interval)
        events = eye_data.get_events_for_an_interval(t1, t2)
        at_on, at_off, at_on_timestamps , at_off_timestamps = event_batch_activity_profile(events, 10e3, 10_000)

        dt = 2e-3  # 2ms time step
        dt_ms = dt * 1e3
        t_min = np.min([np.min(at_on_timestamps), np.min(at_off_timestamps)])
        t_max = np.max([np.max(at_on_timestamps), np.max(at_off_timestamps)])

        at_on, t = interpolate_activity_profile(at_on, at_on_timestamps, t_min, t_max, dt=dt_ms * 1e3)
        at_off, _ = interpolate_activity_profile(at_off, at_off_timestamps, t_min, t_max, dt=dt_ms * 1e3)

        t_min = t_min / 1e6
        t_max = t_max / 1e6
        max_at = np.max([np.max(at_on), np.max(at_off)])
        at_on = at_on / (max_at + 1e-6)
        at_off = at_off / (max_at + 1e-6)
        x = np.linspace(t_min, t_max, 30000)
        polarity_balance = (at_on - at_off)
        balance_s = gaussian_filter1d(polarity_balance, sigma=3)
        balance_s = balance_s / (np.max(np.abs(balance_s)) + 1e-6)

        plot_activity_profile(at_on, at_off, balance_s,  t, t0, int(interval / 1e6), i, user)
