"""Script to precompute landmarks and the dense mapping"""
from drive_in.raw_covid_ds import CovidDataset
from drive_in.util.mapping_util import *
import os
from os.path import join
from neurovc.util import Calibrator, PatternExtractorHDF5, normalize_color, draw_landmarks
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


def generate_from_subject(sub):

    if os.path.isfile(join(output_folder, f"{sub['sid']}.h5")):
        return

    calib_file = do_calibration(sub["thermal_calib"], sub["stereo_calib"], calib_folder)
    try:
        stereo_recording = StereoRecording(sub["stereo_rec"])
        thermal_recording = SingleRecording(sub["thermal_rec"], shape=(480, 640))
    except:
        print(f"could not load hdf5 files for sub {sub['sid']}")
        return

    left = StereoLeftWrapper(stereo_recording)
    right = StereoRightWrapper(stereo_recording)
    
    recording = MultimodalRecording(left, right, thermal_recording, fps=5, offset=0)
    try:
        calibrator = Calibrator(input_file=calib_file)
    except:
        print(f"Calibration failed for sub {sub['sid']}")
        return

    success = False
    while not success:
        try:
            mapper_raft = DenseMapper(calibrator, 'RAFT', 0 if os.name == "nt" else np.random.randint(0, 2))
            success = True
        except:
            continue
    mapper_diso = DenseMapper(calibrator, 'DISO')

    mp_face_mesh = mp.solutions.face_mesh

    face_mesh1 = mp_face_mesh.FaceMesh(static_image_mode=False,
                                       max_num_faces=1,
                                       refine_landmarks=True,
                                       min_detection_confidence=0.25)
    face_mesh2 = mp_face_mesh.FaceMesh(static_image_mode=False,
                                       max_num_faces=1,
                                       refine_landmarks=True,
                                       min_detection_confidence=0.25)

    output_file = h5py.File(join(output_folder, f"{sub['sid']}.h5"), 'w')
    thermal_out = output_file.create_dataset("thermal", shape=(len(recording), 480, 640),
                                             chunks=(1, 480, 640), dtype=np.uint16)
    raft_out = output_file.create_dataset("color_RAFT", shape=(len(recording), 480, 640, 3),
                                          chunks=(1, 480, 640, 3), dtype=np.uint8)
    diso_out = output_file.create_dataset("color_DISO", shape=(len(recording), 480, 640, 3),
                                          chunks=(1, 480, 640, 3), dtype=np.uint8)

    lm_shape = (len(recording), 478, 2)
    pose_from_mapper_478_raft = output_file.create_dataset("pose_from_mapper_478_raft", shape=lm_shape,
                                                      chunks=(1, *lm_shape[1:]), dtype=float)

    pose_from_mapper_478_diso = output_file.create_dataset("pose_from_mapper_478_diso", shape=lm_shape,
                                                      chunks=(1, *lm_shape[1:]), dtype=float)

    for i in range(90, len(recording)):
        try:
            (left, right, (thermal, ts)) = recording[i]
        except:
            continue

        left = cv2.resize(left, None, fx=0.5, fy=0.5)[:480, :640]
        right = cv2.resize(right, None, fx=0.5, fy=0.5)
        mapped_diso = mapper_diso(left, right)[:480, :640]
        mapped_raft = mapper_raft(left, right)[:480, :640]

        results_diso = face_mesh1.process(cv2.cvtColor(mapped_diso, cv2.COLOR_BGR2RGB))
        results_raft = face_mesh2.process(cv2.cvtColor(
            ((mapped_diso.astype(float) + mapped_raft.astype(float)) * 0.5).astype(np.uint8), cv2.COLOR_BGR2RGB))

        if any([result.multi_face_landmarks is None for result in [results_raft, results_diso]]):
            continue

        pose_from_mapper_478_raft[i] = mp_get_pose(results_raft, 480, 640)[..., :2]
        pose_from_mapper_478_diso[i] = mp_get_pose(results_diso, 480, 640)[..., :2]

        thermal_out[i] = thermal
        diso_out[i] = mapped_diso.astype(np.uint8)
        raft_out[i] = mapped_raft.astype(np.uint8)

        preview_folder = join(output_folder, "previews")

        # visualizations:
        thermal_mapped = normalize_color(thermal, cv2.COLORMAP_INFERNO)

        if i % 10:
            previews = {
                "th_mp_raft": draw_landmarks(thermal_mapped, pose_from_mapper_478_raft[i])
            }
            for key in previews.keys():
                cv2.imwrite(join(preview_folder, f"{sub['sid']}_{key}_{i:04d}.png"), previews[key])


if __name__ == "__main__":
    ds = CovidDataset()

    valid_sid = [os.path.basename(x) for x in glob(join(output_folder, "idx_valid/*.png"))]

    if not os.path.isdir(output_folder):
        os.mkdir(output_folder)

    if DEBUG:
        for sub in ds:
            if any([sub["sid"] in x for x in valid_sid]):
                generate_from_subject(sub)
    else:
        with Pool(5) as pool:
            for sub in ds:
                if any([sub["sid"] in x for x in valid_sid]):
                    res = pool.apply_async(generate_from_subject, (sub, ))
            pool.close()
            pool.join()
