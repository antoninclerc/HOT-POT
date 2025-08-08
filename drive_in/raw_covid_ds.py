""" Dataset class to iterate through the complete covid dataset"""
import numpy as np
from glob import glob
import os
from os import walk, getenv
from os.path import basename, join
import pandas as pd


class CovidDataset:
    def __init__(self, base_path="Q:\\" if os.name == "nt" else join(getenv("HOME"), "covid_data")):

        self.base_path = base_path

        csv_file_path = join(base_path, "Lookup-Data/prefixed-camera-data-lookup.csv")
        keys = pd.read_csv(csv_file_path)['Subject_ID']
        lu_table = pd.read_csv(csv_file_path, index_col='Subject_ID')

        self.subjects = []

        for sid in keys:
            thermal_key = lu_table.loc[sid, "Thermal_Filename"]
            stereo_key = lu_table.loc[sid, "Stereo_Filename"]
            if isinstance(thermal_key, float) or isinstance(stereo_key, float):
                print(sid)
                continue

            thermal_file = join(base_path, thermal_key)
            stereo_file = join(base_path, stereo_key)

            thermal_calib, stereo_calib = self._get_calib_files(thermal_key)
            if thermal_calib is None or stereo_calib is None:
                print(f"no Calibration for {sid}")
                continue

            results_struct = {
                "sid": sid,
                "thermal_rec": thermal_file,
                "stereo_rec": stereo_file,
                "thermal_calib": thermal_calib,
                "stereo_calib": stereo_calib
            }

            self.subjects.append(results_struct)

    def _get_calib_files(self, file_base):
        spl = str.split(file_base, "_")
        id = np.where(np.array(spl) == "2020")[0][0]
        calib_folder = join(self.base_path, "Calibration", "_".join(spl[id:id-3:-1]))
        hr = int(spl[id + 1]) * 60 + int(spl[id + 2])

        calib_files = np.array(glob(join(calib_folder, "*.h5")))

        stereo_ids = np.where(np.array(["Stereo" in x for x in calib_files]))[0] #  or "18950051" in x
        thermal_ids = np.where(np.array(["Thermal" in x for x in calib_files]))[0]
        if len(stereo_ids) == 1 and len(thermal_ids) == 1:
            return calib_files[thermal_ids[0]], calib_files[stereo_ids[0]]

        def get_hr(ids):
            hrs = []
            for id in ids:
                tmp = str.split(os.path.basename(calib_files[id]), "_")
                id = np.where(np.array(tmp) == "2020")[0][0]
                hrs.append(int(tmp[id + 1]) * 60 + int(tmp[id + 2]))
            return np.array(hrs)

        stereo_hr = get_hr(stereo_ids)
        thermal_hr = get_hr(thermal_ids)

        if not all(stereo_hr == thermal_hr):
            print(stereo_hr)
            print(thermal_hr)

        all(stereo_hr == thermal_hr)

        tmp = (hr - thermal_hr)
        tmp[tmp < 0] = np.iinfo(int).max

        calib_idx = np.argmin(tmp)

        if not len(stereo_ids) or not len(thermal_ids):
            return None, None

        return calib_files[thermal_ids[calib_idx]], calib_files[stereo_ids[calib_idx]]

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, item):
        return self.subjects[item]


def covid_ds_main():
    test = CovidDataset()
    test[40]
    print(f"covid dataset length = {len(test)}")


if __name__ == "__main__":
    covid_ds_main()