import os
import os.path as pt
import mediapipe as mp
from mapping_util import *
from neurovc.util import VideoLooper, Calibrator, PatternExtractorHDF5, imagesc, normalize_color
from neurovc.momag import mp_get_pose
import cv2
import mediapipe as mp
from ivy_mappers import DenseMapper
from raw_covid_ds import CovidDataset
from multiprocessing import Pool, cpu_count


def do_calibration(thermal, stereo, calib_folder):
    recording = StereoRecording(stereo)
    left = StereoLeftWrapper(recording)
    right = StereoRightWrapper(recording)
    thermal_rec = SingleRecording(thermal, shape=(480, 640))

    calib_name = "calibration_" + os.path.splitext(os.path.basename(thermal))[0] + ".h5"

    if not os.path.isfile(join(calib_folder, calib_name)):
        print(f"started calibration of {calib_name} into {calib_folder}")
        PatternExtractorHDF5(left, right, thermal_rec,
                             fps=5, verbose=True, output_folder=calib_folder, output_file_name=calib_name)
    return join(calib_folder, calib_name)


if __name__ == "__main__":

    ds = CovidDataset()

    calib_folder = join("S:\\philipp", "covid\\calibrations") if os.name == "nt" else join(os.getenv("HOME"),
                                                                                           "working_dir/philipp",
                                                                                           "covid/calibrations")

    print(f"length of the dataset = {len(ds)}")

    with Pool(cpu_count()) as pool:
        for sub in ds:
            res = pool.apply_async(do_calibration, (sub["thermal_calib"], sub["stereo_calib"], calib_folder))
        pool.close()
        pool.join()

    #for i in range(len(ds)):
    #    sub = ds[i]
    #    calib_file = do_calibration(sub["thermal_calib"], sub["stereo_calib"], calib_folder)
    #    calibrator = Calibrator(input_file=calib_file)
    #    try:
    #        sub = ds[i]
    #        calib_file = do_calibration(sub["thermal_calib"], sub["stereo_calib"], calib_folder)
    #        calibrator = Calibrator(input_file=calib_file)
    #    except:
    #        print(f"Could not calibrate sub {sub['thermal_calib']}")
