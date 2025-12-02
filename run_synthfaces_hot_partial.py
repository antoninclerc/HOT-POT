"""
Partial HOT experiments for the synthetic faces dataset.

Uses partial OT at both point and object levels (mass = min side),
no grid search.
"""

import contextlib
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import ot

from functions.synthetic_faces_partial import SynthFacesPartial
from functions.synthetic_faces import reconstruct_from_plan
from functions.utils import Points_Tools

benchmark_path = "data/face_example/benchmark.mat"
groundtruth_path = "data/face_example/ground_truth.mat"
out_dir = "experiment_outputs/synthfaces_hot_partial"
os.makedirs(out_dir, exist_ok=True)
log_path = os.path.join(out_dir, "log.txt")
rec_dir = Path(out_dir) / "reconstruction"
rec_dir.mkdir(parents=True, exist_ok=True)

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


with Tee(log_path):
    synth_faces.load_data()

    def evaluate_and_reconstruct(left_type, right_type, method, solution):
        Pi, err_obj, point_match, err_points = synth_faces.compute_partial_HOT_faces(
            left_type=left_type, right_type=right_type, method=method, solution=solution
        )
        print(f"\n{method} {left_type} -> {right_type}")
        print("Transport plan (Pi):")
        print(Pi)
        print("Object-level mismatch:", err_obj)
        print(f"Point-level mismatch: {err_points if err_points is not None else 'N/A (unequal point counts)'}")

        # Reconstruct 3D from point-level plan
        if left_type == "sub":
            x2d = synth_faces.sub2d_l_b
        else:
            x2d = synth_faces.orig2d_l_b
        if right_type == "sub":
            y2d = synth_faces.sub2d_r_b
        else:
            y2d = synth_faces.orig2d_r_b
        x = Points_Tools.add_1_to_points(x2d)
        y = Points_Tools.add_1_to_points(y2d)

        pts_3d = reconstruct_from_plan(
            x, y, point_match,
            synth_faces.K_b, synth_faces.K_b,
            synth_faces.R_left_b, synth_faces.R_right_b,
            synth_faces.t_left_b, synth_faces.t_right_b
        )

        def w2_distance(A, B):
            C = cdist(A, B) ** 2
            a = np.ones(len(A)) / len(A)
            b = np.ones(len(B)) / len(B)
            return float(np.sqrt(ot.emd2(a, b, C)))

        gt_dense = synth_faces.orig3d_gt.reshape(-1, 3)
        gt_sub = synth_faces.sub3d_gt.reshape(-1, 3)
        w2_dense = w2_distance(pts_3d, gt_dense)
        w2_sub = w2_distance(pts_3d, gt_sub)

        # Shared limits for consistent view
        all_pts = np.vstack([pts_3d, gt_dense, gt_sub])
        def pad(lim, frac=0.05):
            span = lim[1] - lim[0]
            return (lim[0] - frac * span, lim[1] + frac * span)
        xlim = pad((all_pts[:, 0].min(), all_pts[:, 0].max()))
        ylim = pad((all_pts[:, 1].min(), all_pts[:, 1].max()))
        zlim = pad((all_pts[:, 2].min(), all_pts[:, 2].max()))

        for gt, name in [(gt_dense, "dense"), (gt_sub, "sub")]:
            fig = plt.figure(figsize=(10, 5))
            ax = fig.add_subplot(121, projection='3d')
            ax.scatter(pts_3d[:, 0], pts_3d[:, 2], pts_3d[:, 1], c='red', s=3, label='Reconstructed')
            ax.set_xlim(xlim); ax.set_ylim(zlim); ax.set_zlim(ylim)
            ax.set_box_aspect([xlim[1]-xlim[0], zlim[1]-zlim[0], ylim[1]-ylim[0]])
            ax.set_title(f"{method} {left_type}->{right_type} ({name})")
            ax.legend()
            ax2 = fig.add_subplot(122, projection='3d')
            ax2.scatter(gt[:, 0], gt[:, 2], gt[:, 1], c='blue', s=3, label='GT')
            ax2.set_xlim(xlim); ax2.set_ylim(zlim); ax2.set_zlim(ylim)
            ax2.set_box_aspect([xlim[1]-xlim[0], zlim[1]-zlim[0], ylim[1]-ylim[0]])
            ax2.set_title("Ground Truth")
            ax2.legend()
            fig.tight_layout()
            fig.savefig(rec_dir / f"{method}_{left_type}_{right_type}_{name}_reconstruction.png", dpi=300)
            plt.close(fig)

        return {
            "method": method,
            "left": left_type,
            "right": right_type,
            "w2_dense": w2_dense,
            "w2_sub": w2_sub,
        }

    results = []
    for method in ["CorrectedLine", "SymmetricEpipolar"]:
        results.append(evaluate_and_reconstruct("sub", "sub", method, np.eye(4)))
        results.append(evaluate_and_reconstruct("dense", "dense", method, np.eye(4)))
        results.append(evaluate_and_reconstruct("sub", "dense", method, np.eye(4)))
        results.append(evaluate_and_reconstruct("dense", "sub", method, np.eye(4)))

    metrics_path = rec_dir / "w2_metrics.csv"
    with open(metrics_path, "w") as f:
        f.write("method,left,right,w2_dense,w2_sub\n")
        for r in results:
            f.write(f"{r['method']},{r['left']},{r['right']},{r['w2_dense']},{r['w2_sub']}\n")
