"""
Results for realworld data (thermal mapping) experiment.

This script runs the experiment on the realworld thermal mapping dataset, 
computes the matching rates, and generates plots for analysis.
The results are saved in the specified output directory.
"""
import contextlib
import os
import sys
import numpy as np
import ot
import matplotlib.pyplot as plt

from functions.realworld_thermal import ThermalMappingDataset
from functions.utils import Points_Tools, LineDistance

# Output directory and logging
out_dir = "experiment_outputs/realworlddata"
os.makedirs(out_dir, exist_ok=True)
log_path = os.path.join(out_dir, "log.txt")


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


folder = "data/thermal_mapping_007"

def plot_3d_rgb_regularized(dataset, z_min: float, z_max: float, lamb_penal: float = 100.0, eta: float = 0.35):
    """3D reconstruction with regularized corrected line distance, equal axes."""
    N_left = len(dataset.landmarks_left)
    N_right = len(dataset.landmarks_right)
    N = max(N_left, N_right)
    a = np.ones(N_left) / N
    b = np.ones(N_right) / N

    x = Points_Tools.add_1_to_points(dataset.landmarks_left)
    y = Points_Tools.add_1_to_points(dataset.landmarks_right)
    pi_gt = np.eye(N_left, N_right)

    pts_gt = dataset._reconstruct_3d_from_ot_plan(
        x, y, pi_gt, eta=0.5,
        K_left=dataset.K_left, R_left=dataset.R_left, t_left=dataset.t_left,
        K_right=dataset.K_right, R_right=dataset.R_right, t_right=dataset.t_right,
        title="", equal=False, plot=False
    )

    C = LineDistance.cost_matrix_lines_corrected_z(
        x, y,
        dataset.K_left, dataset.K_right,
        dataset.R_left, dataset.R_right,
        dataset.t_left, dataset.t_right,
        z_min=z_min, z_max=z_max, lamb_penal=lamb_penal
    )
    G = ot.emd(a, b, C)

    pts_rec = dataset._reconstruct_3d_from_ot_plan(
        x, y, G, eta=eta,
        K_left=dataset.K_left, R_left=dataset.R_left, t_left=dataset.t_left,
        K_right=dataset.K_right, R_right=dataset.R_right, t_right=dataset.t_right,
        title="", equal=False, plot=False
    )

    all_pts = np.vstack([pts_gt, pts_rec])
    def pad_limits(vals, frac=0.05):
        vmin, vmax = vals.min(), vals.max()
        span = vmax - vmin or 1.0
        return vmin - frac * span, vmax + frac * span
    xlim = pad_limits(all_pts[:, 0])
    ylim = pad_limits(all_pts[:, 1])
    zlim = pad_limits(all_pts[:, 2])
    box_aspect = [xlim[1] - xlim[0], zlim[1] - zlim[0], ylim[1] - ylim[0]]

    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.scatter(pts_rec[:, 0], pts_rec[:, 2], pts_rec[:, 1], c="red", s=5, label="Reconstructed")
    ax1.set_xlim(xlim); ax1.set_ylim(zlim); ax1.set_zlim(ylim)
    ax1.invert_zaxis()
    ax1.set_box_aspect(box_aspect)
    # ax1.set_title("Reconstruction", fontsize=14)
    ax1.set_xticks(np.linspace(xlim[0],  xlim[1], 2))
    ax1.set_yticks(np.linspace(zlim[0],  zlim[1], 2))
    ax1.set_zticks(np.linspace(ylim[0],  ylim[1], 2))
    #ax1.set_xlabel("X", fontsize=12); ax1.set_ylabel("Z", fontsize=12); ax1.set_zlabel("Y", fontsize=12)
    ax1.tick_params(labelsize=15, pad=4)
    ax1.legend(fontsize=22)

    ax2 = fig.add_subplot(122, projection="3d")
    ax2.scatter(pts_gt[:, 0], pts_gt[:, 2], pts_gt[:, 1], c="blue", s=5, label="Ground Truth")
    ax2.set_xlim(xlim); ax2.set_ylim(zlim); ax2.set_zlim(ylim)
    ax2.invert_zaxis()
    ax2.set_box_aspect(box_aspect)
    # ax2.set_title("Ground Truth", fontsize=14)
    ax2.set_xticks(np.linspace(xlim[0], xlim[1], 2))
    ax2.set_yticks(np.linspace(zlim[0], zlim[1], 2))
    ax2.set_zticks(np.linspace(ylim[0],  ylim[1], 2))
    #ax2.set_xlabel("X", fontsize=12); ax2.set_ylabel("Z", fontsize=12); ax2.set_zlabel("Y", fontsize=12)
    ax2.tick_params(labelsize=15, pad=4)
    ax2.legend(fontsize=22)

    fig.tight_layout()
    dataset._save_fig(fig, "reconstruction_rgb_regularized.png")


with Tee(log_path):
    dataset = ThermalMappingDataset(folder_path=folder, fig_dir=out_dir)
    dataset.load_data()

    print("\nComputation of the Figs")
    dataset.plot_landmarks()
    dataset.compute_fundamental_and_plot_epipolar_RGB()

    print("\nComputation of the Figs")
    z_min = 1550.
    z_max = 1750.
    plot_3d_rgb_regularized(dataset, z_min=z_min, z_max=z_max)

    print("\nComputation of the Figs")
    dataset.compute_thermal_projection(mode='dense',  z_min=z_min, z_max=z_max)
    dataset.compute_thermal_projection(mode='sparse', z_min=z_min, z_max=z_max)
    dataset.compute_thermal_projection(mode='tfw',    z_min=z_min, z_max=z_max)

    print("\nComputation of the Figs")
    dataset.plot_thermal_matching_performance(mode='dense',  z_min=z_min, z_max=z_max)
    dataset.plot_thermal_matching_performance(mode='sparse', z_min=z_min, z_max=z_max)
    dataset.plot_thermal_matching_performance(mode='tfw',    z_min=z_min, z_max=z_max)
