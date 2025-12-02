"""
Supplementary material (partial OT variant).

This mirrors the UOT/noise sections from `run_supplementary_material.py`
but uses partial OT (mass = min(left, right)) via SynthFacesPartial,
and includes partial HOT on faces (no grid search).
"""

import contextlib
import os
import sys
import csv
from plot_noise_csvs import main as plot_noise_csvs
import numpy as np

from functions.synthetic_faces_partial import SynthFacesPartial


benchmark_path = "data/face_example/benchmark.mat"
groundtruth_path = "data/face_example/ground_truth.mat"
out_dir = "experiment_outputs/synthfaces_partial_supplementary"
os.makedirs(out_dir, exist_ok=True)
log_path = os.path.join(out_dir, "log.txt")

synth_faces = SynthFacesPartial(
    benchmark_path,
    groundtruth_path,
    fig_dir=out_dir,
)


class Tee(contextlib.AbstractContextManager):
    def __init__(self, path):
        self.path = path
        self.file = None
        self.stdout = None

    def __enter__(self):
        self.file = open(self.path, "w")
        self.stdout = sys.stdout
        sys.stdout = self
        return self

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def __exit__(self, exc_type, exc, tb):
        sys.stdout = self.stdout
        self.file.close()

def save_stats(name: str, stats: dict):
    """
    Save noisy_partial statistics to CSV in the experiment output directory.
    """
    path = os.path.join(out_dir, f"{name}_noisy_partial.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["alpha", "mean_face_error", "worst_face_error"])
        for a, m, w in zip(
            stats["alpha"], stats["mean_face_error"], stats["worst_face_error"]
        ):
            writer.writerow([a, m, w])
    print(f"Saved stats to {path}")


with Tee(log_path):
    synth_faces.load_data()

    print("\nComputation of the stability of partial OT under increasing Noise")
    alpha_values = np.logspace(-5, 1, 10)

    print("\nComputation for the Epipolar Distance - see Fig. ...")
    stats = synth_faces.noisy_partial(
        left_type="sub",
        right_type="sub",
        method="SymmetricEpipolar",
        n_repeat=10,
        alpha_values=alpha_values,
    )
    save_stats("SymmetricEpipolar_sub_sub", stats)
    stats = synth_faces.noisy_partial(
        left_type="dense",
        right_type="dense",
        method="SymmetricEpipolar",
        n_repeat=10,
        alpha_values=alpha_values,
    )
    save_stats("SymmetricEpipolar_dense_dense", stats)

    print("\nComputation for the Corrected Distance between Lines - see Fig. ...")
    stats = synth_faces.noisy_partial(
        left_type="sub",
        right_type="sub",
        method="CorrectedLine",
        n_repeat=10,
        alpha_values=alpha_values,
    )
    save_stats("CorrectedLine_sub_sub", stats)
    stats = synth_faces.noisy_partial(
        left_type="dense",
        right_type="dense",
        method="CorrectedLine",
        n_repeat=10,
        alpha_values=alpha_values,
    )
    save_stats("CorrectedLine_dense_dense", stats)

    # Generate mismatch plots for all noisy CSVs
    plot_noise_csvs()

    print("\nPartial OT one-off matches (no grid search) for reference")
    #synth_faces.solve_partial(left_type="sub", right_type="dense", method="Line")
    #synth_faces.solve_partial(left_type="dense", right_type="sub", method="Line")
    synth_faces.solve_partial(left_type="sub", right_type="dense", method="SymmetricEpipolar")
    synth_faces.solve_partial(left_type="dense", right_type="sub", method="SymmetricEpipolar")
    synth_faces.solve_partial(left_type="sub", right_type="dense", method="CorrectedLine")
    synth_faces.solve_partial(left_type="dense", right_type="sub", method="CorrectedLine")

    print("\nPartial HOT between faces (no grid search)")
    Pi, err_obj, point_match, err_points = synth_faces.compute_partial_HOT_faces(
        left_type="sub", right_type="sub", method="Line", solution=np.eye(4)
    )
    print("Transport plan (Pi) sub->sub:")
    print(Pi)
    print("Object-level mismatch:", err_obj)
    print(f"Point-level mismatch: {err_points if err_points is not None else 'N/A (unequal point counts)'}")

    Pi, err_obj, point_match, err_points = synth_faces.compute_partial_HOT_faces(
        left_type="dense", right_type="dense", method="CorrectedLine", solution=np.eye(4)
    )
    print("Transport plan (Pi) dense->dense:")
    print(Pi)
    print("Object-level mismatch:", err_obj)
    print(f"Point-level mismatch: {err_points if err_points is not None else 'N/A (unequal point counts)'}")
