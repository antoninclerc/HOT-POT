from drive_in.raw_covid_ds import CovidDataset
from drive_in.util.mapping_util import *
import os
from os.path import join
from drive_in.util.mapping_util import Calibrator, PatternExtractorHDF5, normalize_color, draw_landmarks
from multiprocessing import Pool, cpu_count
import mediapipe as mp
from datasets.ivy_mappers import DenseMapper
import h5py
from glob import glob

calib_folder = join("S:\\philipp", "covid\\calibrations") if os.name == "nt" else join(os.getenv("HOME"),
                                                                                       "working_dir/philipp",
                                                                                       "covid/calibrations")
output_folder = "P:\\philipp\\annotated_face_dataset_dense" \
    if os.name == "nt" else join(os.getenv("HOME"), "covid-results/philipp/annotated_face_dataset_dense")

DEBUG = False


def do_calibration(thermal, stereo, calib_folder):
    recording = StereoRecording(stereo)
    left = StereoLeftWrapper(recording)
    right = StereoRightWrapper(recording)
    thermal_rec = SingleRecording(thermal, shape=(480, 640))

    calib_name = "calibration_" + os.path.splitext(os.path.basename(thermal))[0] + ".h5"

    if not os.path.isfile(join(calib_folder, calib_name)):
        print(f"started calibration of {calib_name} into {calib_folder}")
        PatternExtractorHDF5(left, right, thermal_rec,
                             fps=5, verbose=False, output_folder=calib_folder, output_file_name=calib_name)
    return join(calib_folder, calib_name)