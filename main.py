import argparse
from data_stream.eye_data import EyeDataset
from fitter.pupil_fitting import fit_pupil
import csv
import os

# Arguments to run the eye visualizer and pupil fitting process. See --help for more details.
parser = argparse.ArgumentParser(description='Arguments for using the eye visualizer')
parser.add_argument('--subject', type=int, default=24, help='which subject to evaluate')
parser.add_argument('--eye', default='left', choices=['left', 'right'],
                    help='Which eye to visualize, left or right')
parser.add_argument('--its', type=int, default=0, help='How many iterations through the data to process. Default is all data')
parser.add_argument('--update_rate', type=int, default=20, help='How many candidate points to accumulate before fitting the ellipse.')
parser.add_argument('--delta', type=float, default=3, help='Distance threshold for considering a point as an outlier when fitting the ellipse.')
parser.add_argument('--gamma', type=float, default=0.5, help='Ellipse update parameter for multiple points, must be between 0 and 1. 0 drops old, 1 drops new.')
parser.add_argument('--gamma2', type=float, default=0.5, help='Ellipse update parameter for single point, must be between 0 and 1. 0 drops old, 1 drops new.')
parser.add_argument('--bin', type=int, default=30, help='Binarization threshold')
parser.add_argument('--kernel', type=int, default=5, help='Kernel size for morphological operations, must be an odd integer.')
parser.add_argument('--adaptive_thr', action='store_true', help='Whether to use adaptive thresholding')
parser.add_argument('--visualize', action='store_true',  help='If set, visualizes the fitted ellipses on the frames.')
parser.add_argument('--blinks', default='gt', choices=['gt', 'pred'], help='Whether to use ground truth blink annotations (gt) or predicted blinks (pred) for evaluation.')
opt = parser.parse_args()


def main():
    eye_data_path = os.getenv("EYE_DATASET_PATH")
    eye_dataset = EyeDataset(eye_data_path, opt.subject)
    user_name = str(opt.subject)
    iters = opt.its

    hyperparams = {
        'gamma': opt.gamma,
        'gamma_2': opt.gamma2,
        'delta': opt.delta,
        'update_rate': opt.update_rate,
        'bin_threshold': opt.bin,
        'kernel_size': opt.kernel,
        'adaptive_thr': opt.adaptive_thr
    }

    print('Using the following hyperparameters:')
    print(hyperparams)

    if opt.eye == 'left':
        print('Processing the left eye of subject ' + str(opt.subject) + '\n')
        eye_dataset.collect_data(0)
    else:
        print('Processing the right eye of subject ' + str(opt.subject)+ '\n')
        eye_dataset.collect_data(1)

    if iters != 0:
        print(f'Number of iterations through data: {iters}\n')
    else:
        print(f'Number of iterations through data: {len(eye_dataset)}\n')

    print('Fitting pupil to data..... \n')

    if opt.blinks == 'pred':
        # read blink detector predictions to remove preprocess, load into list of tuples [(blink_start),(blink_end)]
        with open(f'preprocess/predictions/blink_predictions_user_{user_name}.csv', 'r') as f:
            reader = csv.reader(f)
            reader.__next__()
            blink_predictions = [(int(row[0]), int(row[1])) for row in reader]
    else:
        with open(f'preprocess/ground_truth/blink_gt_user_{user_name}.csv', 'r') as f:
            reader = csv.reader(f)
            reader.__next__()
            blink_predictions = [(int(row[0]), int(row[1])) for row in reader]
        if os.path.exists(f'preprocess/outliers/outliers_user_{user_name}.csv'):
            with open(f'preprocess/outliers/outliers_user_{user_name}.csv', 'r') as f:
                print('Using outlier annotations to remove preprocess')
                reader = csv.reader(f)
                reader.__next__()
                for row in reader:
                    blink_predictions.append([int(row[0]), int(row[1])])

    total_unused_events, mean_center_dist, mean_iou, pupil_ellipses = fit_pupil(eye_dataset, user_name, iters,
                                                                                blink_predictions, hyperparams, opt.visualize)

if __name__ == '__main__':
    main()