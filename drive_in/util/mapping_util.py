import h5py
from os.path import join

import cv2
import numpy as np
from drive_in.util.IO_util import Debayerer

# version: 220825


class SingleRecording:
    # class works for hfr and thermal hdf recordings
    def __init__(self, hdf_file, n_frames=None, shape=None):
        self.hdf_file = hdf_file
        with h5py.File(self.hdf_file, 'r') as f:
            frame_key = "Frames" if "Frames" in f.keys() else "FRAMES"
            self.width = f[frame_key].shape[1]  # .attrs['FrameWidth']
            self.height = f[frame_key].shape[2]  # .attrs['FrameHeight']
            if n_frames is None:
                self.n_frames = f[frame_key].shape[0]  # .attrs['FrameCount']
            else:
                self.n_frames = n_frames

        self.frames = h5py.File(self.hdf_file, 'r')[frame_key]
        self.timestamps = h5py.File(self.hdf_file, 'r')['Timestamps_ms'][:]
        self.shape = shape

    def get_frames(self, idx):
        if self.shape is None:
            frames = self.frames[idx]
        else:
            frames = self.frames[idx, :self.shape[0], :self.shape[1]]
        timestamps = self.timestamps[idx]
        return frames, timestamps

    def __getitem__(self, item):
        return self.get_frames(item)


class StereoRecording:
    def __init__(self, hdf_file, n_frames=None):
        self.hdf_file = hdf_file
        with h5py.File(self.hdf_file, 'r') as f:
            self.width_left = f['FRAMES'].attrs['Width_1']
            self.height_left = f['FRAMES'].attrs['Height_1']
            self.width_right = f['FRAMES'].attrs['Width_2']
            self.height_right = f['FRAMES'].attrs['Height_2']
            if n_frames is None:
                self.n_frames = f['FRAMES'].attrs['FrameCount']
            else:
                self.n_frames = n_frames

        self.left_debayerer = Debayerer(cv2.COLOR_BAYER_RG2BGR)
        self.right_debayerer = Debayerer(cv2.COLOR_BAYER_BG2BGR)

        self.left_right = h5py.File(self.hdf_file, 'r')['FRAMES']
        self.timestamps = h5py.File(self.hdf_file, 'r')['Timestamps_ms'][:]

        self.rgb_correction = None

    def __getitem__(self, item):
        tmp_frames = self.left_right[item]
        timestamps = self.timestamps[item]

        left, right = self.__split_stereo(tmp_frames)
        last_dim = len(left.shape)
        left = np.repeat(np.expand_dims(left, last_dim), 3, last_dim)
        right = np.repeat(np.expand_dims(right, last_dim), 3, last_dim)

        if self.rgb_correction is None:
            l = left[0] if last_dim == 3 else left
            r = right[0] if last_dim == 3 else right
            l = self.left_debayerer(l[..., 0])
            r = self.right_debayerer(r[..., 0])
            self.rgb_correction = np.expand_dims(r.mean((0, 1)) / l.mean((0, 1)), 0)

        if last_dim == 2:
            left = self.rgb_correction * self.left_debayerer(left[..., 0])
            right = self.right_debayerer(right[..., 0])
            return left, right, timestamps

        for i, (l, r) in enumerate(zip(left, right)):
            left[i] = np.clip(self.rgb_correction*self.left_debayerer(l[..., 0]).astype(float), 0, 255).astype(np.uint8)
            right[i] = self.right_debayerer(r[..., 0])

        return left, right, timestamps

    def get_left_frame(self, item):
        if isinstance(item, np.int64) or isinstance(item, np.int32) or isinstance(item, int):
            n_frames = 1
        else:
            n_frames = len(item)

        size_left = np.int(self.width_left * self.height_left)

        if self.rgb_correction is None:
            left, right, timestamps = self[item]
            return left

        left = np.reshape(self.left_right[item, :size_left], (n_frames, self.height_left, self.width_left))
        left = np.repeat(np.expand_dims(left, 3), 3, 3)

        for i, l in enumerate(left):
            left[i] = np.clip(self.rgb_correction*self.left_debayerer(l[..., 0]).astype(float), 0, 255).astype(np.uint8)

        return left

    def get_right_frame(self, item):
        if isinstance(item, np.int64) or isinstance(item, np.int32) or isinstance(item, int):
            n_frames = 1
        else:
            n_frames = len(item)

        size_right = np.int(self.width_right * self.height_right)

        if self.rgb_correction is None:
            left, right, timestamps = self[item]
            return left

        right = np.reshape(self.left_right[item, -size_right:], (n_frames, self.height_right, self.width_right))
        right = np.repeat(np.expand_dims(right, 3), 3, 3)


        for i, r in enumerate(right):
            right[i] = self.right_debayerer(r[..., 0])

        return right

    def plot_stereo_frame_pair(self, frame_num):
        cv2.imshow("left", cv2.resize(cv2.cvtColor(self.left[frame_num], cv2.COLOR_BAYER_BG2RGB), None, fx=0.3, fy=0.3))
        cv2.imshow("right", cv2.cvtColor(self.right[frame_num], cv2.COLOR_BAYER_BG2BGR))

    def get_right_left_frame(self, frame_num):
        right_frame = self.right[frame_num]
        left_frame = self.left[frame_num]

        return right_frame, left_frame

    def __split_stereo(self, f):

        n_frames = f.shape[0] if len(f.shape) == 2 else 1

        size_left = np.int(self.width_left * self.height_left)
        size_right = np.int(self.width_right * self.height_right)

        left_frames = np.reshape(f[..., :size_left], (n_frames, self.height_left, self.width_left))
        right_frames = np.reshape(f[..., -size_right:], (n_frames, self.height_right, self.width_right))

        return left_frames, right_frames


class StereoLeftWrapper:

    class Frames:
        def __init__(self, rec):
            self._rec = rec

        def __getitem__(self, item):
            return np.squeeze(np.stack([cv2.resize(x, None, fx=0.34, fy=0.34) for x in self._rec.get_left_frame(item)], 0))

    def __init__(self, stereo_recording):
        self.timestamps = stereo_recording.timestamps.copy()
        self._rec = stereo_recording
        self.frames = self.Frames(stereo_recording)

    def __getitem__(self, item):
        return self.frames[item]


class StereoRightWrapper:

    class Frames:
        def __init__(self, rec):
            self._rec = rec

        def __getitem__(self, item):
            return np.squeeze(self._rec.get_right_frame(item))

    def __init__(self, stereo_recording):
        self.timestamps = stereo_recording.timestamps.copy()
        self._rec = stereo_recording
        self.frames = self.Frames(stereo_recording)

    def __getitem__(self, item):
        return self.frames[item]


class MultimodalRecording:
    def __init__(self, left_file, right_file, thermal_file, folder="",
                 fps=10, offset=25):
        self.debayerer = lambda x: x # Debayerer(cv2.COLOR_BAYER_BG2BGR)

        if isinstance(left_file, str):
            self.left_recording = SingleRecording(join(folder, left_file))
        else:
            self.left_recording = left_file
        if isinstance(right_file, str):
            self.right_recording = SingleRecording(join(folder, right_file))
        else:
            self.right_recording = right_file
        if isinstance(thermal_file, str):
            self.thermal_recording = SingleRecording(join(folder, thermal_file))
        else:
            self.thermal_recording = thermal_file

        timestamp_baseline = np.min(np.array([
            self.left_recording.timestamps[0],
            self.thermal_recording.timestamps[0],
            self.right_recording.timestamps[0]]))

        left_time = np.array(self.left_recording.timestamps - timestamp_baseline).astype(float) + offset
        thermal_time = np.array(self.thermal_recording.timestamps - timestamp_baseline).astype(float)
        right_time = np.array(self.right_recording.timestamps - timestamp_baseline).astype(float) + offset

        left_time_resampled = np.arange(0, left_time[-1], 1000 / fps, float)
        self.idx_left = np.round(np.interp(left_time_resampled, left_time,
                                        np.arange(0, left_time.shape[0]))).astype(int)
        right_time_resampled = np.arange(0, right_time[-1], 1000 / fps, float)
        self.idx_right = np.round(np.interp(right_time_resampled, right_time,
                                        np.arange(0, right_time.shape[0]))).astype(int)
        thermal_time_resampled = np.arange(0, thermal_time[-1], 1000 / fps, float)
        self.idx_thermal = np.round(np.interp(thermal_time_resampled, thermal_time,
                                         np.arange(0, thermal_time.shape[0]))).astype(int)
        self.n_frames = np.min(np.array([self.idx_left.shape[0], self.idx_thermal.shape[0], self.idx_right.shape[0]]))

        self.thermal_ts = thermal_time_resampled
        self.right_ts = right_time_resampled
        self.left_ts = left_time_resampled
        self._counter = 0

    def __getitem__(self, item):
        if item >= self.n_frames:
            raise ValueError()
        return self.debayerer(self.left_recording[self.idx_left[item]]), \
               self.debayerer(self.right_recording[self.idx_right[item]]), \
               self.thermal_recording[self.idx_thermal[item]]

    def __iter__(self):
        self._counter = 0
        return self

    def __next__(self):
        if self._counter < len(self):
            self._counter += 1
            return self[self._counter - 1]
        else:
            raise StopIteration

    def __len__(self):
        return self.n_frames


if __name__ == "__main__":
    pass
