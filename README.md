# 👁️ High Frequency Event-based Eye Tracking
![Pupil fitting algorithm example](./misc/pupil_fit.gif)

A preview of the pupil fitting algorithm.
## Method Overview & Contributions

This repository contains the implementation presented in **"High-frequency event-based Eye Tracking"** (accepted at JAIIO 2026). The architecture consists of two primary components:

*   **Eye Tracking & Gaze Mapping (Recreation):** A high-frequency gaze estimation algorithm combining event-based data and standard frames, reconstructed and implemented based on the methodology proposed by [1].
*   **Blink Detection (Original Contribution):** A lightweight blink detector designed specifically to handle event-based streams. This module represents the primary original contribution of our work, expanding upon previous frameworks to improve tracking continuity and robustness.



## Dataset
The dataset used in this project can be found [here](https://github.com/aangelopoulos/event_based_gaze_tracking). It consists recordings of eye movements of 27 subjects, with both left and right eye recordings. Each recording contains both events and frames.

## Dependencies

This project was built in `Python 3.14`, it is recommended to install this version. First create a conda environment with the following command:

```bash
conda create -n eye_tracking python=3.14
```

Then, activate the environment and install the dependencies:

```bash
conda activate eye_tracking
pip install -e .
```

## Project structure
```.
├── data_stream                                 # Data classes and data loading functions
│   ├── camera_data.py  
│   ├── eye_data.py
├── data_visualization                          # Visualization functions for events and frames
│   ├── ellipse_visualization.py  
│   ├── event_frame_visualization.py
├── fitter                                      # Fitting algorithm
│   ├── pupil_fitting.py
├── graphics                                    # Graphics and plotting functions
│   ├── activity_profiles_graphics.py
│   ├── generate_event_frames.py
├── mapper                                      # Gaze mapper to screen coordinates
│   ├── calibration.py
│   ├── gaze_mapper.py
├── math_helpers                                # Math helper functions
│   ├── angle_transforms.py
│   ├── ellipse.py
│   ├── identities.py
├── preprocess                                  # Blink detector annotations and evaluations
│   ├── ground_truth                            # Ground truth blink annotations made by human annotators
│   ├── outliers                                # Outlier blink annotations
│   ├── predictions                             # Blink detector predictions
│   ├── blink_atp.py
│   ├── blink_loso.py
│   ├── blink_stats.py
│   ├── blinks_iaa.py
├── utils                                       # Helper and utilities functions
│   ├── error_measures.py
│   ├── image_processing.py
│   ├── stats.py
├── main.py                                     # Main script for running the eye tracking algorithm
```


## Usage

### Running the algorithm

You can use the basic command to run the eye tracking algorithm on a specific subject and eye with a visualization of the results:

```python
python main.py --subject <n_subject> --eye <[left, right]> --visualize
```

The algorithm default hyperparameters for a subset of subjects are set in `config/default.py`, you can modify them as needed.

## References

[1] A. N. Angelopoulos, J. N. P. Martel, A. P. Kohli, J. Conradt and G. Wetzstein, "Event-Based Near-Eye Gaze Tracking Beyond 10,000 Hz," in IEEE Transactions on Visualization and Computer Graphics, vol. 27, no. 5, pp. 2577-2586, May 2021, doi: 10.1109/TVCG.2021.3067784.
