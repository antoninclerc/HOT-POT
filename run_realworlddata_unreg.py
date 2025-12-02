"""
Real-world thermal mapping experiment without the regularized line distance.

This mirrors `run_realworlddata.py` but replaces the regularized
`cost_matrix_lines_corrected_z` with the unregularized
`cost_matrix_lines_corrected` in the OT computations.
"""

import contextlib
import os
import sys
import numpy as np
import ot
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

from functions.realworld_thermal import ThermalMappingDataset
from functions.utils import Points_Tools, LineDistance

# Output directory and logging
out_dir = "experiment_outputs/realworlddata_unreg"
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


def plot_3d_rgb_unreg(dataset, eta=0.35):
    """3D reconstruction using unregularized corrected line distance."""
    N_left = len(dataset.landmarks_left)
    N_right = len(dataset.landmarks_right)
    N = max(N_left, N_right)
    a = np.ones(N_left) / N
    b = np.ones(N_right) / N

    pi_gt = np.eye(N_left, N_right)
    x = Points_Tools.add_1_to_points(dataset.landmarks_left)
    y = Points_Tools.add_1_to_points(dataset.landmarks_right)

    points_3d_gt = dataset._reconstruct_3d_from_ot_plan(
        x, y, pi_gt, eta=0.5,
        K_left=dataset.K_left, R_left=dataset.R_left, t_left=dataset.t_left,
        K_right=dataset.K_right, R_right=dataset.R_right, t_right=dataset.t_right,
        title='Ground Truth 3D Reconstruction', equal=False, plot=False
    )

    C = LineDistance.cost_matrix_lines_corrected(
        x, y,
        dataset.K_left, dataset.K_right,
        dataset.R_left, dataset.R_right,
        dataset.t_left, dataset.t_right
    )
    G = ot.emd(a, b, C)

    points_3d = dataset._reconstruct_3d_from_ot_plan(
        x, y, G, eta=eta,
        K_left=dataset.K_left, R_left=dataset.R_left, t_left=dataset.t_left,
        K_right=dataset.K_right, R_right=dataset.R_right, t_right=dataset.t_right,
        title='Reconstruction via OT plan (unregularized)', equal=False, plot=False
    )

    # Shared limits and equal scale for GT and reconstruction (x,z,y order)
    all_pts = np.vstack([points_3d_gt, points_3d])
    def pad_limits(vals, frac=0.05):
        vmin, vmax = vals.min(), vals.max()
        span = vmax - vmin
        if span == 0:
            span = 1.0
        return vmin - frac * span, vmax + frac * span
    xlim = pad_limits(all_pts[:, 0])
    ylim = pad_limits(all_pts[:, 1])
    zlim = pad_limits(all_pts[:, 2])
    box_aspect = [xlim[1]-xlim[0], zlim[1]-zlim[0], ylim[1]-ylim[0]]

    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(points_3d[:, 0], points_3d[:, 2], points_3d[:, 1],
                c='red', s=3, label='Reconstructed')
    ax1.set_xlim(xlim); ax1.set_ylim(zlim); ax1.set_zlim(ylim)
    ax1.invert_zaxis()
    ax1.set_box_aspect(box_aspect)
    ax1.set_title('Reconstruction via OT (unreg)', fontsize=14)
    ax1.set_xlabel('X', fontsize=12); ax1.set_ylabel('Z', fontsize=12); ax1.set_zlabel('Y', fontsize=12)
    ax1.tick_params(labelsize=12, pad=4)
    ax1.set_xticks(np.linspace(xlim[0], xlim[1], 2))
    ax1.set_yticks(np.linspace(zlim[0], zlim[1], 2))
    ax1.set_zticks(np.linspace(ylim[0], ylim[1], 2))
    ax1.legend(fontsize=12)

    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(points_3d_gt[:, 0], points_3d_gt[:, 2], points_3d_gt[:, 1],
                c='blue', s=3, label='Ground Truth')
    ax2.set_xlim(xlim); ax2.set_ylim(zlim); ax2.set_zlim(ylim)
    ax2.invert_zaxis()
    ax2.set_box_aspect(box_aspect)
    ax2.set_title('Ground Truth', fontsize=14)
    ax2.set_xlabel('X', fontsize=12); ax2.set_ylabel('Z', fontsize=12); ax2.set_zlabel('Y', fontsize=12)
    ax2.tick_params(labelsize=12, pad=4)
    ax2.set_xticks(np.linspace(xlim[0], xlim[1], 2))
    ax2.set_yticks(np.linspace(zlim[0], zlim[1], 2))
    ax2.set_zticks(np.linspace(ylim[0], ylim[1], 2))
    ax2.legend(fontsize=12)
    fig.tight_layout()
    dataset._save_fig(fig, "reconstruction_rgb_unreg.png")

    z_values = points_3d[:, 2]
    z_values_gt = points_3d_gt[:, 2]
    counts1, bin_edges = np.histogram(z_values, bins=100)
    counts2, _ = np.histogram(z_values_gt, bins=bin_edges)

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    width = (bin_edges[1] - bin_edges[0]) * 0.4

    plt.figure(figsize=(10, 6))
    plt.bar(bin_centers - width / 2, counts1, width=width, color='red',
            label='Reconstructed', align='center')
    plt.bar(bin_centers + width / 2, counts2, width=width, color='blue',
            label='Ground Truth', align='center')
    plt.xlabel('Z value')
    plt.ylabel('Count')
    plt.title('Comparison of Z Histograms (unregularized)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    dataset._save_fig(plt.gcf(), "z_histograms_rgb_unreg.png")


def compute_thermal_projection_unreg(dataset, mode="dense"):
    """Projection using unregularized corrected line distance."""
    assert mode in ['dense', 'sparse', 'tfw']
    if mode == 'dense':
        y = dataset.dense_ther
        m = 1.001
        partial_mass = len(dataset.landmarks_left) / (m * len(y))
    elif mode == 'sparse':
        y = dataset.sparse_ther
        m = 1.001
        partial_mass = len(y) / (len(dataset.landmarks_left) * m)
    else:  # tfw
        y = dataset.tfw_ther
        m = 1.01
        partial_mass = len(y) / (len(dataset.landmarks_left) * m)

    landmarks_left_c = dataset.landmarks_left[::1]
    N_left = len(landmarks_left_c)
    N_right = len(y)
    N = max(N_left, N_right)
    a = np.ones(N_left) / N
    b = np.ones(N_right) / N

    x = Points_Tools.add_1_to_points(landmarks_left_c)
    y_h = Points_Tools.add_1_to_points(y)

    C = LineDistance.cost_matrix_lines_corrected(
        x, y_h,
        dataset.K_left, dataset.K_thermal,
        dataset.R_left, dataset.R_thermal,
        dataset.t_left, dataset.t_thermal
    )

    G = ot.partial.partial_wasserstein(a, b, C, partial_mass)

    RT_ther = Points_Tools.matrix_rot_t(dataset.R_thermal, dataset.t_thermal)
    pi_gt = np.eye(dataset.landmarks_left.shape[0])
    points_3d_gt = dataset._reconstruct_3d_from_ot_plan(
        Points_Tools.add_1_to_points(dataset.landmarks_left),
        Points_Tools.add_1_to_points(dataset.landmarks_right),
        pi_gt, eta=0.5,
        K_left=dataset.K_left, R_left=dataset.R_left, t_left=dataset.t_left,
        K_right=dataset.K_right, R_right=dataset.R_right, t_right=dataset.t_right,
        title='', equal=False
    )
    points_3d_gt_h = Points_Tools.add_1_to_points(points_3d_gt)
    ther_2d_gt = Points_Tools.project_points(points_3d_gt_h, dataset.K_thermal, RT_ther)[:, :2]

    alpha = 0.5 / N
    G_clean = np.zeros_like(G)
    col_max = np.max(G, axis=0)
    col_argmax = np.argmax(G, axis=0)
    n_match = 0
    for j in range(G.shape[1]):
        if col_max[j] > alpha:
            i = col_argmax[j]
            G_clean[i, j] = 1
            n_match += 1

    y_2d = y_h[:, :2]
    proj_pts = y_2d[np.argmax(G_clean, axis=1)]

    fig = plt.figure(figsize=(8, 6))
    plt.scatter(ther_2d_gt[:, 0], ther_2d_gt[:, 1], c='blue', label='GT projections')
    plt.scatter(proj_pts[:, 0], proj_pts[:, 1], c='red', label='Thermal matches')
    plt.legend()
    plt.title(f"Thermal projection ({mode}, unregularized)")
    plt.tight_layout()
    dataset._save_fig(fig, f"thermal_projection_{mode}_unreg.png")


def plot_thermal_matching_performance_unreg(dataset, mode="dense"):
    """Performance curves using unregularized corrected line distance."""
    assert mode in ['dense', 'sparse', 'tfw']
    if mode == 'dense':
        y = dataset.dense_ther
        m_list = np.round(np.arange(1.01, 8.1, 0.15), 2)
        get_partial_mass = (lambda m: len(dataset.landmarks_left)/(m*len(y)))
    elif mode == 'sparse':
        y = dataset.sparse_ther
        m_list = np.round(np.arange(1.01, 8.1, 0.15), 2)
        get_partial_mass = lambda m: len(y)/(m * len(dataset.landmarks_left))
    else:  # tfw
        y = dataset.tfw_ther
        m_list = np.round(np.arange(1.01, 2.5, 0.1), 2)
        get_partial_mass = lambda m: len(y)/(m * len(dataset.landmarks_left))

    x = Points_Tools.add_1_to_points(dataset.landmarks_left)
    y_h = Points_Tools.add_1_to_points(y)
    n_left, n_right = len(x), len(y)
    n = max(n_left, n_right)
    a = np.ones(n_left) / n
    b = np.ones(n_right) / n

    C = LineDistance.cost_matrix_lines_corrected(
        x, y_h,
        dataset.K_left, dataset.K_thermal,
        dataset.R_left, dataset.R_thermal,
        dataset.t_left, dataset.t_thermal
    )

    RT_ther = Points_Tools.matrix_rot_t(dataset.R_thermal, dataset.t_thermal)
    pi_gt = np.eye(dataset.landmarks_left.shape[0])
    points_3d_gt = dataset._reconstruct_3d_from_ot_plan(
        Points_Tools.add_1_to_points(dataset.landmarks_left),
        Points_Tools.add_1_to_points(dataset.landmarks_right),
        pi_gt, eta=0.5,
        K_left=dataset.K_left, R_left=dataset.R_left, t_left=dataset.t_left,
        K_right=dataset.K_right, R_right=dataset.R_right, t_right=dataset.t_right,
        title='', equal=False
    )
    points_3d_gt_h = Points_Tools.add_1_to_points(points_3d_gt)
    ther_2d_gt = Points_Tools.project_points(points_3d_gt_h, dataset.K_thermal, RT_ther)[:, :2]

    y_2d = y_h[:, :2]
    dist_matrix = cdist(ther_2d_gt, y_2d)

    mean_distances, median_distances, matched_counts = [], [], []

    for m in m_list:
        partial_mass = get_partial_mass(m)
        G = ot.partial.partial_wasserstein(a, b, C, partial_mass)
        alpha = 0.5 / n
        G_clean = np.zeros_like(G)
        col_max = np.max(G, axis=0)
        col_argmax = np.argmax(G, axis=0)
        n_match = 0
        for j in range(G.shape[1]):
            if col_max[j] > alpha:
                i = col_argmax[j]
                G_clean[i, j] = 1
                n_match += 1

        matched_counts.append(n_match)
        match_distances = dist_matrix[G_clean.astype(bool)]
        if len(match_distances) == 0:
            mean_distances.append(np.nan)
            median_distances.append(np.nan)
        else:
            mean_distances.append(np.mean(match_distances))
            median_distances.append(np.median(match_distances))

    plt.figure(figsize=(10, 6))
    plt.plot(m_list, mean_distances, label="Mean distance", marker='o')
    plt.plot(m_list, median_distances, label="Median distance", marker='s')
    plt.xlabel("m (partial OT mass ratio)")
    plt.ylabel("Distance")
    plt.title(f"Thermal matching performance ({mode}, unregularized)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    dataset._save_fig(plt.gcf(), f"thermal_performance_{mode}_unreg.png")


def main():
    folder = "data/thermal_mapping_007"
    with Tee(log_path):
        dataset = ThermalMappingDataset(folder_path=folder, fig_dir=out_dir)
        dataset.load_data()

        print("\nComputation of the Figs")
        dataset.plot_landmarks()
        dataset.compute_fundamental_and_plot_epipolar_RGB()

        print("\nComputation of the Figs")
        plot_3d_rgb_unreg(dataset)

        print("\nComputation of the Figs")
        compute_thermal_projection_unreg(dataset, mode='dense')
        compute_thermal_projection_unreg(dataset, mode='sparse')
        compute_thermal_projection_unreg(dataset, mode='tfw')

        print("\nComputation of the Figs")
        plot_thermal_matching_performance_unreg(dataset, mode='dense')
        plot_thermal_matching_performance_unreg(dataset, mode='sparse')
        plot_thermal_matching_performance_unreg(dataset, mode='tfw')


if __name__ == "__main__":
    main()
