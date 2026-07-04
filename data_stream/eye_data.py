import glob
import os
from PIL import Image
import numpy as np
from data_stream.camera_data import EVENT_DTYPE, FRAME_DTYPE, AER_RAW_DTYPE


def glob_imgs(path):
    imgs = []
    for ext in ['*.png', '*.jpg', '*.JPEG', '*.JPG']:
        imgs.extend(glob.glob(os.path.join(path,'**', ext), recursive=True))
    return imgs

'Parses the filename of the frames'
def get_path_info(path):
    path = path.split('/')[-1]
    filename = path.split('.')[0]
    path_parts = filename.split('_')
    index = int(path_parts[0])
    stimulus = path_parts[3]
    match stimulus:
        case 's':
            stimulus_type = 'saccade'
        case 'p':
            stimulus_type = 'pursuit'
        case _:
            stimulus_type = 'stop'

    timestamp = int(path_parts[4])
    return {'index': index, 'row': int(path_parts[1]), 'col': int(path_parts[2]), 'stimulus_type': stimulus_type,
            'timestamp': timestamp}


class EyeDataset:
    def __init__(self, data_dir, user):
        self.data_dir = data_dir
        self.user = user

        self.frames = np.array([], dtype=FRAME_DTYPE)
        self.events = np.array([], dtype=EVENT_DTYPE)

        self._frame_idx = 0
        self._event_idx = 0

    def __len__(self):
        return len(self.frames) + len(self.events)

    def __iter__(self):
        self._frame_idx = 0
        self._event_idx = 0
        return self

    def __next__(self):
        has_frames = self._frame_idx < len(self.frames)
        has_events = self._event_idx < len(self.events)

        if not has_frames and not has_events:
            raise StopIteration

        next_is_event = False

        if has_frames and has_events:
            f_time = self.frames[self._frame_idx]['timestamp']
            e_time = self.events[self._event_idx]['timestamp']
            if e_time < f_time:
                next_is_event = True
        elif has_events:
            next_is_event = True

        if next_is_event:
            record = self.events[self._event_idx]
            self._event_idx += 1
            return record
        else:
            record = self.frames[self._frame_idx]
            self._frame_idx += 1

            try:
                # pil_img = Image.open(str(record['img_path'])).convert("L")
                # load as np array
                img = np.array(Image.open(record['img_path']).convert('L'))
            except OSError as e:
                print(f"Error while opening image at {record['img_path']}")
                img = None

            return {
                'type': 'frame',
                'row': record['row'],
                'col': record['col'],
                'timestamp': record['timestamp'],
                'stimulus_type': record['stimulus_type'],
                'img': img
            }

    def get_stimulus_frame_timestamp(self, stimulus):
        x = stimulus[0]
        y = stimulus[1]
        mask = (self.frames['row'] == y) & (self.frames['col'] == x)
        filtered_frames = self.frames[mask]
        if len(filtered_frames) == 0:
            return None
        return filtered_frames['timestamp']

    def get_stimulus_frame(self, stimulus):
        x = stimulus[0]
        y = stimulus[1]
        mask = (self.frames['row'] == y) & (self.frames['col'] == x)
        filtered_frames = self.frames[mask]
        if len(filtered_frames) == 0:
            return None

        frames = {}
        for record in filtered_frames:
            try:
                t = record['timestamp']
                pil_img = Image.open(str(record['img_path'])).convert("L")
                frames[t] = pil_img
            except OSError as e:
                print(f"Error while opening image at {record['img_path']}")
        return frames

    def get_frame_stimulus(self) -> np.ndarray:
        return self.frames

    def get_events_for_an_interval(self, start_time: int, end_time: int) -> np.ndarray:
        mask = (self.events['timestamp'] >= start_time) & (self.events['timestamp'] <= end_time)
        return self.events[mask]

    def get_frames_for_an_interval(self, start_time: int, end_time: int) -> np.ndarray:
        mask = (self.frames['timestamp'] >= start_time) & (self.frames['timestamp'] <= end_time)
        return self.frames[mask]

    def get_saccade_stimulus(self) -> np.ndarray:
        mask = self.frames['stimulus_type'] == 's'
        return self.frames[mask]

    def collect_data(self, eye=0):
        print('Loading Frames into NumPy...')
        self.frames = self._load_frame_data_numpy(eye)
        print(f'Loaded {len(self.frames)} frames.')

        print('Loading Events into NumPy...')
        self.events = self._load_event_data_numpy(eye)
        print(f'Loaded {len(self.events)} events.')

    def _load_frame_data_numpy(self, eye):
        user_name = f"user{self.user}"
        img_dir = os.path.join(self.data_dir, user_name, str(eye), 'frames')

        img_filepaths = list(glob_imgs(img_dir))

        temp_list = []
        for fpath in img_filepaths:
            info = get_path_info(fpath)
            temp_list.append((
                info['timestamp'],
                info['row'],
                info['col'],
                str(info['stimulus_type']),
                str(fpath)
            ))

        arr = np.array(temp_list, dtype=FRAME_DTYPE)
        arr.sort(order='timestamp')
        return arr

    def _load_event_data_numpy(self, eye):
        user_name = f"user{self.user}"
        event_file = os.path.join(self.data_dir, user_name, str(eye), 'events.aerdat')

        if not os.path.exists(event_file):
            return np.array([], dtype=EVENT_DTYPE)

        raw_events = np.fromfile(event_file, dtype=AER_RAW_DTYPE)

        events = np.zeros(len(raw_events), dtype=EVENT_DTYPE)
        events['timestamp'] = raw_events['timestamp']
        events['row'] = raw_events['row']
        events['col'] = raw_events['col']
        # events['polarity'] = raw_events['polarity']
        events['polarity'] = (raw_events['polarity'] == 1).astype('i1')

        # mask = (raw_events['col'] != 186) & (raw_events['row'] != 180)
        # raw_filtered = raw_events[mask]
        #
        # events = np.zeros(len(raw_filtered), dtype=EVENT_DTYPE)
        # events['timestamp'] = raw_filtered['timestamp']
        # events['row'] = raw_filtered['row']
        # events['col'] = raw_filtered['col']
        # events['polarity'] = (raw_filtered['polarity'] == 1).astype('i1')

        return events







