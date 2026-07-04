import numpy as np

center_point = (960, 540)  # (row, col)
screen_distance = 40

def pixel_to_horizontal_angle(col, center=center_point):
    """
    Convert pixel coordinates to horizontal angle in degrees.

    Parameters:
    col (int): The column index of the pixel.
    center (tuple): The (col, row) coordinates of the center point.

    Returns:
    float: The horizontal angle in degrees.
    """
    delta_col = (col - center[0]) / 18.5
    angle_rad = np.arctan(delta_col / screen_distance)
    angle_deg = 180 / np.pi * angle_rad
    # to integer
    return angle_deg

def pixel_to_vertical_angle(row, center=center_point):
    """
    Convert pixel coordinates to vertical angle in degrees.

    Parameters:
    row (int): The row index of the pixel.
    center (tuple): The (col, row) coordinates of the center point.
    Returns:
    float: The vertical angle in degrees.
    """
    delta_row = (row - center[1]) / 18.5
    angle_rad = np.arctan(delta_row / screen_distance)
    angle_deg = 180 / np.pi * angle_rad
    return angle_deg