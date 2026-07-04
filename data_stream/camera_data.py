import numpy as np

EVENT_DTYPE = np.dtype([
    ('timestamp', 'u8'),
    ('row', 'u2'),
    ('col', 'u2'),
    ('polarity', 'i1')
])

FRAME_DTYPE = np.dtype([
    ('timestamp', 'u8'),
    ('row', 'u2'),
    ('col', 'u2'),
    ('stimulus_type', 'U10'),
    ('img_path', 'U256')
])

AER_RAW_DTYPE = np.dtype({
    'names': ['polarity', 'row', 'col', 'timestamp'],
    'formats': ['u1', '<u2', '<u2', '<u4'],
    'offsets': [0, 1, 3, 5],
    'itemsize': 9
})