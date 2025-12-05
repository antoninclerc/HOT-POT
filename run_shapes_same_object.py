"""
Experiment: same 3D objects projected onto different planes with noise.

For a fixed set of 3D objects, we sample multiple random camera poses,
project to 2D with noise, and evaluate hierarchical partial OT (object and
point levels) plus a flat partial OT baseline. We aggregate mean/std
mismatch rates and save a few visualizations.
"""

import os
import math
import random
import json
import argparse
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import ot

from functions.utils import Points_Tools, LineDistance, EpipolarDistance


@dataclass
class Config:
    n_objects: int = 5
    points_per_object: int = 10
    noise_std: float = 0.001  # pixel noise
    radius_min: float = 0.05
    radius_max: float = 0.1
    z_shift: float = 3.0
    n_repeats: int = 20
    seed: int = 0
    angle_deg: float = 5.1  # max random rotation per axis
    baseline: float = 1.    # translation on x for right camera
    max_c: float = 0.5
    min_c: float = -0.5
    method: str = "CorrectedLine"
    z_min: float = 2.5
    z_max: float = 3.5
    lamb_penal: float = 10.
    output_root: str = "experiment_outputs/same_object_synthetic"
    def slug(self) -> str:
        return (f"{self.method}_"
                f"objs{self.n_objects}_pts{self.points_per_object}_"
                f"noise{self.noise_std}_rep{self.n_repeats}_seed{self.seed}")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def load_configs(path: Path):
    if not path.exists():
        return [Config()]
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = [data]
    configs = []
    for cfg_dict in data:
        configs.append(Config(**cfg_dict))
    return configs


def generate_objects(cfg: Config):
    """
    Generate spheres with centers in [min_c, max_c]^3 shifted by z_shift,
    radii in [radius_min, radius_max]. Ensures centers are separated by more
    than the sum of radii. Points are sampled uniformly inside each sphere.
    """
    centers = []
    radii = []
    max_tries = 1000
    for i in range(cfg.n_objects):
        for _ in range(max_tries):
            c = np.random.uniform(cfg.min_c, cfg.max_c, size=3)
            c[2] += cfg.z_shift
            r = np.random.uniform(cfg.radius_min, cfg.radius_max)
            ok = True
            for cj, rj in zip(centers, radii):
                if np.linalg.norm(c - cj) <= (r + rj):
                    ok = False
                    break
            if ok:
                centers.append(c)
                radii.append(r)
                break
        else:
            raise RuntimeError("Could not place non-overlapping spheres")

    objs = []
    for c, r in zip(centers, radii):
        # sample inside sphere
        dirs = np.random.normal(size=(cfg.points_per_object, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        u = np.random.uniform(size=cfg.points_per_object) ** (1/3)
        pts = c + (r * u)[:, None] * dirs
        objs.append(pts)
    return objs


def random_rotation(max_angle_deg: float):
    ang = math.radians(max_angle_deg)
    rx, ry, rz = np.random.uniform(-ang, ang, size=3)
    return Points_Tools.rotation_matrix(rx, ry, rz)


def project_objects(objs, R, t, K):
    RT = Points_Tools.matrix_rot_t(R, t)
    proj = []
    for pts in objs:
        pts_h = Points_Tools.add_1_to_points(pts)
        proj.append(Points_Tools.project_points(pts_h, K, RT))
    return proj


def mismatch_rate(pi_est, pi_true):
    pi_perm = Points_Tools.perm_matrix(pi_est)
    total = min(pi_true.shape[0], pi_true.shape[1])
    correct = np.sum(pi_perm * pi_true)
    return float(1 - correct / total)


def naive_match(cost):
    """
    Greedy naive matching (from synth_faces.naive_matching): pick smallest cost,
    remove row/col iteratively until min(n,m) assignments made.
    """
    C = cost.copy()
    n, m = C.shape
    G = np.zeros((n, m))
    mini = min(n, m)
    while G.sum() < mini:
        i, j = np.unravel_index(np.argmin(C), C.shape)
        G[i, j] = 1
        C[i, :] = np.inf
        C[:, j] = np.inf
    return G


def combine_point_matching(pi_global_perm, inner_plans, point_sets_1, point_sets_2):
    offsets_left = [0]
    for pts in point_sets_1:
        offsets_left.append(offsets_left[-1] + len(pts))
    offsets_right = [0]
    for pts in point_sets_2:
        offsets_right.append(offsets_right[-1] + len(pts))
    total_left = offsets_left[-1]
    total_right = offsets_right[-1]
    combined = np.zeros((total_left, total_right))
    for i in range(pi_global_perm.shape[0]):
        j = np.argmax(pi_global_perm[i, :])
        if (i, j) in inner_plans:
            block = Points_Tools.perm_matrix(inner_plans[(i, j)])
            li, lj = offsets_left[i], offsets_left[i + 1]
            ri, rj = offsets_right[j], offsets_right[j + 1]
            combined[li:lj, ri:rj] = block
    return combined


def partial_hot(point_sets_1, point_sets_2, method, K, R_left, R_right, t_left, t_right, F, cfg: Config):
    n_1 = len(point_sets_1)
    n_2 = len(point_sets_2)
    C_cost = np.zeros((n_1, n_2))
    inner_plans = {}
    for i in range(n_1):
        for j in range(n_2):
            pts_1 = point_sets_1[i]
            pts_2 = point_sets_2[j]
            if pts_1.shape[1] == 2:
                pts_1 = Points_Tools.add_1_to_points(pts_1)
            if pts_2.shape[1] == 2:
                pts_2 = Points_Tools.add_1_to_points(pts_2)
            n1, n2 = len(pts_1), len(pts_2)
            a = np.ones(n1) / max(n1, n2)
            b = np.ones(n2) / max(n1, n2)
            partial_mass = min(a.sum(), b.sum())
            if method == "CorrectedLine":
                C = LineDistance.cost_matrix_lines_corrected(
                    pts_1, pts_2, K, K, R_left, R_right, t_left, t_right
                )
            elif method == "SymmetricEpipolar":
                C = EpipolarDistance.cost_matrix_sym(pts_1, pts_2, F)
            elif method == "RegularizedLine":
                C = LineDistance.cost_matrix_lines_corrected_z(
                    pts_1, pts_2, K, K, R_left, R_right, t_left, t_right,
                    z_min=cfg.z_min, z_max=cfg.z_max, lamb_penal=cfg.lamb_penal
                )
            else:
                raise ValueError(f"Unknown method {method}")
            Pi_local = ot.partial.partial_wasserstein(a, b, C, partial_mass)
            inner_plans[(i, j)] = Points_Tools.perm_matrix(Pi_local)
            C_cost[i, j] = np.sum(Pi_local * C)

    a_sets = np.ones(n_1) / max(n_1, n_2)
    b_sets = np.ones(n_2) / max(n_1, n_2)
    mass_sets = min(a_sets.sum(), b_sets.sum())
    Pi_global = ot.partial.partial_wasserstein(a_sets, b_sets, C_cost, mass_sets)
    Pi_global = Points_Tools.perm_matrix(Pi_global)
    return Pi_global, inner_plans


def triangulate_matches(match, proj_l, proj_r, K, R_left, t_left, R_right, t_right):
    # Flatten projections and track object indices for coloring
    offsets_l = [0]
    for pts in proj_l:
        offsets_l.append(offsets_l[-1] + len(pts))
    offsets_r = [0]
    for pts in proj_r:
        offsets_r.append(offsets_r[-1] + len(pts))
    flat_l = np.vstack(proj_l)
    flat_r = np.vstack(proj_r)
    labels = []
    for i in range(len(flat_l)):
        obj = max(k for k in range(len(offsets_l)-1) if offsets_l[k] <= i < offsets_l[k+1])
        labels.append(obj)
    labels = np.array(labels)

    t_left = t_left.reshape(-1, 1)
    t_right = t_right.reshape(-1, 1)
    P_left = K @ np.hstack((R_left, t_left))
    P_right = K @ np.hstack((R_right, t_right))

    points_3d = []
    colors = []
    for i in range(match.shape[0]):
        j = np.argmax(match[i])
        if match[i, j] <= 0:
            continue
        xl, yl = flat_l[i, :2]
        xr, yr = flat_r[j, :2]
        A = np.array([
            xl * P_left[2, :] - P_left[0, :],
            yl * P_left[2, :] - P_left[1, :],
            xr * P_right[2, :] - P_right[0, :],
            yr * P_right[2, :] - P_right[1, :],
        ])
        _, _, Vt = np.linalg.svd(A)
        Xh = Vt[-1]
        X = Xh[:3] / Xh[3]
        points_3d.append(X)
        colors.append(labels[i])
    return np.array(points_3d), np.array(colors)


def pad_limits(objs, frac=0.05):
    all_x = np.concatenate([pts[:, 0] for pts in objs])
    all_y = np.concatenate([pts[:, 1] for pts in objs])
    all_z = np.concatenate([pts[:, 2] for pts in objs])
    def pad(lim):
        span = lim[1] - lim[0]
        return (lim[0] - frac * span, lim[1] + frac * span)
    return pad((all_x.min(), all_x.max())), pad((all_y.min(), all_y.max())), pad((all_z.min(), all_z.max()))


def plot_cloud_views(points_by_obj, xlim, ylim, zlim, out_base, title_prefix):
    colors = ["red", "blue", "green", "purple", "orange", "cyan"]
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(121, projection="3d")
    for k, pts in enumerate(points_by_obj):
        c = colors[k % len(colors)]
        ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=c, s=30, label=f"Obj {k}")
    ax.set_title(f"{title_prefix} (3D)", fontsize=18)
    ax.set_xlim(xlim); ax.set_ylim(zlim); ax.set_zlim(ylim)
    ax.set_box_aspect([xlim[1]-xlim[0], zlim[1]-zlim[0], ylim[1]-ylim[0]])
    ax.view_init(elev=20, azim=30)
    ax.tick_params(labelsize=18)
    ax.legend(fontsize=18)
    ax2 = fig.add_subplot(122)
    for k, pts in enumerate(points_by_obj):
        c = colors[k % len(colors)]
        ax2.scatter(pts[:, 0], pts[:, 1], c=c, s=30, label=f"Obj {k}")
    ax2.set_aspect("equal")
    ax2.set_xlim(xlim); ax2.set_ylim(ylim)
    ax2.set_title(f"{title_prefix} (XY)", fontsize=18)
    ax2.tick_params(labelsize=18)
    ax2.legend(fontsize=18)
    fig.tight_layout()
    fig.savefig(out_base, dpi=300)
    plt.close(fig)


def plot_example(idx, objs, proj_l, proj_r, out_dir, suffix="", xlim=None, ylim=None, zlim=None):
    colors = ["red", "blue", "green", "purple", "orange", "cyan"]
    if xlim is None or ylim is None or zlim is None:
        xlim, ylim, zlim = pad_limits(objs)
    def pad_local(lim, frac=0.05):
        span = lim[1] - lim[0]
        return (lim[0] - frac * span, lim[1] + frac * span)
    # 3D plot: height H, width 2H
    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(121, projection="3d")
    for k, pts in enumerate(objs):
        c = colors[k % len(colors)]
        ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=c, s=30)
    #ax.set_title("3D objects", size=20)
    ax.set_xlim(xlim)
    ax.set_ylim(zlim)  # z plotted on Y axis
    ax.set_zlim(ylim)
    ax.set_box_aspect([xlim[1]-xlim[0], zlim[1]-zlim[0], ylim[1]-ylim[0]])
    ax.view_init(elev=20, azim=30)
    ax = fig.add_subplot(122)
    for k, pts in enumerate(objs):
        c = colors[k % len(colors)]
        ax.scatter(pts[:, 0], pts[:, 1], c=c, s=30, label=f"Obj {k}")
    ax.set_aspect("equal")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title("XY view", size=20)
    fig.tight_layout()
    fig.savefig(out_dir / f"example_{idx}_3d.png", dpi=300)
    plt.close(fig)

    # 2D projections: square plots with shared limits across cameras
    all_px = np.concatenate([p[:, 0] for p in proj_l + proj_r])
    all_py = np.concatenate([p[:, 1] for p in proj_l + proj_r])
    pxlim = pad_local((all_px.min(), all_px.max()))
    pylim = pad_local((all_py.min(), all_py.max()))

    for side, proj in [("left", proj_l), ("right", proj_r)]:
        fig = plt.figure(figsize=(6, 6))
        for k, pts in enumerate(proj):
            c = colors[k % len(colors)]
            plt.scatter(pts[:, 0], pts[:, 1], c=c, s=30, label=f"Obj {k}")
        # plt.title("Left Camera" if side == "left" else "Right Camera")
        plt.gca().invert_yaxis()
        plt.axis("equal")
        plt.xlim(pxlim)
        plt.ylim(pylim)
        if side == "right":
            plt.legend(fontsize=18)
        plt.tick_params(labelsize=18)
        plt.tight_layout()
        fig.savefig(out_dir / f"example_{idx}_{side}.png", dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="shape_matching_configs/default_same_object.json",
        help="Path to JSON config (single dict or list of dicts).",
    )
    args = parser.parse_args()

    cfgs = load_configs(Path(args.config))

    # Common output folder (no per-method split)
    base_slug = f"objs{cfgs[0].n_objects}_pts{cfgs[0].points_per_object}_" \
                f"noise{cfgs[0].noise_std}_rep{cfgs[0].n_repeats}_seed{cfgs[0].seed}"
    base_dir = Path(cfgs[0].output_root) / base_slug
    base_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    # For GT limits and plots, use the first config's objects
    gt_objs = None
    xlim_gt = ylim_gt = zlim_gt = None

    for cfg in cfgs:
        # Accumulate statistics across repetitions; keep outside the rep loop
        obj_errors = []
        point_errors = []
        ot_point_errors = []
        naive_point_errors = []
        w2_hot_list = []
        w2_ot_list = []
        w2_naive_list = []

        for rep in range(cfg.n_repeats):
            set_seed(cfg.seed + rep)

            suffix = f"_{cfg.method.lower()}"

            # Fixed 3D objects
            objs = generate_objects(cfg)
            if gt_objs is None:
                gt_objs = objs
                xlim_gt, ylim_gt, zlim_gt = pad_limits(gt_objs)
                # Save ground truth plots once
                plot_cloud_views(gt_objs, xlim_gt, ylim_gt, zlim_gt, base_dir / "ground_truth.png", "Ground Truth")

            K = np.eye(3)
            flat_gt = np.vstack(objs)

        
            R_left = random_rotation(cfg.angle_deg)
            R_right = random_rotation(cfg.angle_deg)
            t_left = np.zeros(3)
            t_right = np.array([cfg.baseline, 0, 0])

            proj_l = project_objects(objs, R_left, t_left, K)
            proj_r = project_objects(objs, R_right, t_right, K)

            # add noise
            proj_l = [pts + np.random.normal(scale=cfg.noise_std, size=pts.shape) for pts in proj_l]
            proj_r = [pts + np.random.normal(scale=cfg.noise_std, size=pts.shape) for pts in proj_r]

            t_vec_left = t_left
            t_vec_right = t_right
            F = EpipolarDistance.generate_F(K, K, t_vec_right - t_vec_left, R_right @ R_left.T)

            Pi_obj, inner_plans = partial_hot(
                proj_l, proj_r, cfg.method, K, R_left, R_right, t_vec_left, t_vec_right, F, cfg
            )
            err_obj = mismatch_rate(Pi_obj, np.eye(cfg.n_objects))
            point_match = combine_point_matching(Pi_obj, inner_plans, proj_l, proj_r)
            if point_match.shape[0] == point_match.shape[1]:
                err_pts = mismatch_rate(point_match, np.eye(point_match.shape[0]))
            else:
                err_pts = None
            obj_errors.append(err_obj)
            point_errors.append(err_pts)
            pts3d_hot, lbls_hot = triangulate_matches(
                point_match, proj_l, proj_r, K, R_left, t_left, R_right, t_right
            )

            # flat partial OT on all points if counts equal
            flat_err = None
            naive_err = None
            w2_naive = None
            total_l = sum(len(p) for p in proj_l)
            total_r = sum(len(p) for p in proj_r)
            if total_l == total_r:
                A = np.vstack([p if p.shape[1]==3 else Points_Tools.add_1_to_points(p) for p in proj_l])
                B = np.vstack([p if p.shape[1]==3 else Points_Tools.add_1_to_points(p) for p in proj_r])
                a = np.ones(total_l) / total_l
                b = np.ones(total_r) / total_r
                if cfg.method == "CorrectedLine":
                    C = LineDistance.cost_matrix_lines_corrected(
                        A, B, K, K, R_left, R_right, t_vec_left, t_vec_right
                    )
                elif cfg.method == "SymmetricEpipolar":
                    C = EpipolarDistance.cost_matrix_sym(A, B, F)
                elif cfg.method == "RegularizedLine":
                    C = LineDistance.cost_matrix_lines_corrected_z(
                        A, B, K, K, R_left, R_right, t_vec_left, t_vec_right,
                        z_min=cfg.z_min, z_max=cfg.z_max, lamb_penal=cfg.lamb_penal
                    )
                else:
                    C = cdist(A[:, :2], B[:, :2])
                Pi_flat = ot.emd(a, b, C)
                flat_err = mismatch_rate(Pi_flat, np.eye(total_l))
                Pi_naive = naive_match(C)
                naive_err = mismatch_rate(Pi_naive, np.eye(total_l))
                pts3d_naive, _ = triangulate_matches(Pi_naive, proj_l, proj_r, K, R_left, t_left, R_right, t_right)
                if pts3d_naive.shape == flat_gt.shape:
                    Cw = cdist(pts3d_naive, flat_gt) ** 2
                    a = b = np.ones(len(flat_gt)) / len(flat_gt)
                    w2_naive = float(np.sqrt(ot.emd2(a, b, Cw)))
            ot_point_errors.append(flat_err)
            naive_point_errors.append(naive_err)
            w2_naive_list.append(w2_naive)

            if rep < 3:
                # Save point-level maps as images
                fig = plt.figure(figsize=(6, 6))
                plt.imshow(point_match, cmap="cividis")
                plt.title("HOT Point-Level Plan")
                fig.tight_layout()
                fig.savefig(base_dir / f"{cfg.method}_example_{rep}_pointmap_hot.png", dpi=300)
                plt.close(fig)

                # Only one set of example plots; suffix applied for distinction
                plot_example(rep, objs, proj_l, proj_r, base_dir, suffix=suffix, xlim=xlim_gt, ylim=ylim_gt, zlim=zlim_gt)

                # 3D reconstruction plots with GT limits and styles
                rec_dir = base_dir / "reconstruction"
                rec_dir.mkdir(exist_ok=True, parents=True)

                hot_groups = [pts3d_hot[lbls_hot == k] for k in np.unique(lbls_hot)] if pts3d_hot.size else []
                plot_cloud_views(
                    hot_groups,
                    xlim_gt, ylim_gt, zlim_gt,
                    rec_dir / f"{cfg.method}_example_{rep}_hot_reconstruction.png",
                    "HOT Reconstruction"
                )

                if flat_err is not None:
                    pts3d_ot, lbls_ot = triangulate_matches(
                        Pi_flat, proj_l, proj_r, K, R_left, t_left, R_right, t_right
                    )
                    ot_groups = [pts3d_ot[lbls_ot == k] for k in np.unique(lbls_ot)] if pts3d_ot.size else []
                    plot_cloud_views(
                        ot_groups,
                        xlim_gt, ylim_gt, zlim_gt,
                        rec_dir / f"{cfg.method}_example_{rep}_ot_reconstruction.png",
                        "OT Reconstruction"
                    )

            # Wasserstein-2 between reconstructed and ground truth (if sizes/dims match)
            if 'pts3d_hot' in locals() and pts3d_hot.shape == flat_gt.shape:
                Cw = cdist(pts3d_hot, flat_gt) ** 2
                a = b = np.ones(len(flat_gt)) / len(flat_gt)
                w2_hot = float(np.sqrt(ot.emd2(a, b, Cw)))
            else:
                w2_hot = None
            w2_hot_list.append(w2_hot)

            if Pi_flat is not None:
                pts3d_ot, _ = triangulate_matches(Pi_flat, proj_l, proj_r, K, R_left, t_left, R_right, t_right)
                if pts3d_ot.shape == flat_gt.shape:
                    Cw = cdist(pts3d_ot, flat_gt) ** 2
                    a = b = np.ones(len(flat_gt)) / len(flat_gt)
                    w2_ot = float(np.sqrt(ot.emd2(a, b, Cw)))
                else:
                    w2_ot = None
            else:
                w2_ot = None
            w2_ot_list.append(w2_ot)
        def mean_std(vals):
            vals = [v for v in vals if v is not None]
            if not vals:
                return None, None
            arr = np.array(vals)
            return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

        obj_mean, obj_std = mean_std(obj_errors)
        pts_mean, pts_std = mean_std(point_errors)
        flat_mean, flat_std = mean_std(ot_point_errors)
        naive_mean, naive_std = mean_std(naive_point_errors)
        w2_hot_mean, w2_hot_std = mean_std(w2_hot_list)
        w2_ot_mean, w2_ot_std = mean_std(w2_ot_list)
        w2_naive_mean, w2_naive_std = mean_std(w2_naive_list)

        summary_rows.append({
            "method": cfg.method,
            "object_mismatch_mean": obj_mean,
            "object_mismatch_std": obj_std,
            "point_mismatch_hot_mean": pts_mean,
            "point_mismatch_hot_std": pts_std,
            "point_mismatch_ot_mean": flat_mean,
            "point_mismatch_ot_std": flat_std,
            "point_mismatch_naive_mean": naive_mean,
            "point_mismatch_naive_std": naive_std,
            "w2_hot_mean": w2_hot_mean,
            "w2_hot_std": w2_hot_std,
            "w2_ot_mean": w2_ot_mean,
            "w2_ot_std": w2_ot_std,
            "w2_naive_mean": w2_naive_mean,
            "w2_naive_std": w2_naive_std,
        })

    # Write combined summary once
    summary_path = base_dir / "summary.csv"
    with open(summary_path, "w") as f:
        header = [
            "method",
            "object_mismatch_mean", "object_mismatch_std",
            "point_mismatch_hot_mean", "point_mismatch_hot_std",
            "point_mismatch_ot_mean", "point_mismatch_ot_std",
            "point_mismatch_naive_mean", "point_mismatch_naive_std",
            "w2_hot_mean", "w2_hot_std",
            "w2_ot_mean", "w2_ot_std",
            "w2_naive_mean", "w2_naive_std",
        ]
        f.write(",".join(header) + "\n")
        for row in summary_rows:
            f.write(",".join(str(row[h]) for h in header) + "\n")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
