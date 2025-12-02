"""
Partial OT experiments for the synthetic faces dataset.

This mirrors `run_synthfaces_uot.py` but swaps unbalanced OT calls for
partial OT (transport mass = min(left, right)). Other balanced evaluations
remain unchanged.
"""

import contextlib
import os
import sys
import numpy as np
from scipy.spatial.distance import cdist
import ot
import matplotlib.pyplot as plt
from functions.synthetic_faces_partial import SynthFacesPartial
from functions.synthetic_faces import reconstruct_from_plan


# Paths
benchmark_path = "data/face_example/benchmark.mat"
groundtruth_path = "data/face_example/ground_truth.mat"
out_dir = "experiment_outputs/synthfaces_partial_experiment"
os.makedirs(out_dir, exist_ok=True)
log_path = os.path.join(out_dir, "log.txt")

# Dataset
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

    print("\nComputation of the Figs")
    synth_faces.plot_data()

    print("\nComputation of the One-To-One Matching for the differents costs - see Tab")
    synth_faces.compute_OT("dense", method="SymmetricEpipolar", plot=False, error=True)
    #synth_faces.compute_OT("dense", method="Line", plot=False, error=True)
    synth_faces.compute_OT("dense", method="CorrectedLine", plot=False, error=True)
    synth_faces.compute_OT("sub", method="SymmetricEpipolar", plot=True, error=True)
    #synth_faces.compute_OT("sub", method="Line", plot=True, error=True)
    synth_faces.compute_OT("sub", method="CorrectedLine", plot=True, error=True)

    synth_faces.naive_matching("dense", method="SymmetricEpipolar", plot=False, error=True)
    #synth_faces.naive_matching("dense", method="Line", plot=False, error=True)
    synth_faces.naive_matching("dense", method="CorrectedLine", plot=False, error=True)
    synth_faces.naive_matching("sub", method="SymmetricEpipolar", plot=False, error=True)
    #synth_faces.naive_matching("sub", method="Line", plot=False, error=True)
    synth_faces.naive_matching("sub", method="CorrectedLine", plot=False, error=True)

    print("\nComputation of the Fig")
    synth_faces.plot_epipolar_lines()

    print("\nComputation of the partial OT for the different costs - see Tabs")
    #synth_faces.solve_partial(left_type="sub", right_type="dense", method="Line")
    #synth_faces.solve_partial(left_type="dense", right_type="sub", method="Line")
    def reconstruct_and_eval(left_type, right_type, method):
        x, y, _ = synth_faces._prepare_lrtype_and_cost(left_type, right_type, method)
        Pi = synth_faces.solve_partial(left_type=left_type, right_type=right_type, method=method)

        pts_3d = reconstruct_from_plan(
            x, y, Pi,
            synth_faces.K_b, synth_faces.K_b,
            synth_faces.R_left_b, synth_faces.R_right_b,
            synth_faces.t_left_b, synth_faces.t_right_b
        )

        rec_dir = os.path.join(out_dir, "reconstruction")
        os.makedirs(rec_dir, exist_ok=True)

        def w2_distance(A, B):
            C = cdist(A, B) ** 2
            a = np.ones(len(A)) / len(A)
            b = np.ones(len(B)) / len(B)
            return float(np.sqrt(ot.emd2(a, b, C)))

        gt_dense = synth_faces.orig3d_gt.reshape(-1, 3)
        gt_sub = synth_faces.sub3d_gt.reshape(-1, 3)
        w2_dense = w2_distance(pts_3d, gt_dense)
        w2_sub = w2_distance(pts_3d, gt_sub)

        # Shared limits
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
            ax.set_title(f"{method} {left_type}->{right_type} ({name})", fontsize=14)
            ax.set_xlabel("X", fontsize=12)
            ax.set_ylabel("Z", fontsize=12)
            ax.set_zlabel("Y", fontsize=12)
            ax.tick_params(labelsize=12)
            ax.legend(fontsize=12)
            ax2 = fig.add_subplot(122, projection='3d')
            ax2.scatter(gt[:, 0], gt[:, 2], gt[:, 1], c='blue', s=3, label='GT')
            ax2.set_xlim(xlim); ax2.set_ylim(zlim); ax2.set_zlim(ylim)
            ax2.set_box_aspect([xlim[1]-xlim[0], zlim[1]-zlim[0], ylim[1]-ylim[0]])
            ax2.set_title("Ground Truth", fontsize=14)
            ax2.set_xlabel("X", fontsize=12)
            ax2.set_ylabel("Z", fontsize=12)
            ax2.set_zlabel("Y", fontsize=12)
            ax2.tick_params(labelsize=12)
            ax2.legend(fontsize=12)
            fig.tight_layout()
            fig.savefig(os.path.join(rec_dir, f"{method}_{left_type}_{right_type}_{name}_reconstruction.png"), dpi=300)
            plt.close(fig)

        return {
            "method": method,
            "left": left_type,
            "right": right_type,
            "w2_dense": w2_dense,
            "w2_sub": w2_sub,
        }

    results = []
    results.append(reconstruct_and_eval("sub", "dense", "SymmetricEpipolar"))
    results.append(reconstruct_and_eval("dense", "sub", "SymmetricEpipolar"))
    results.append(reconstruct_and_eval("sub", "dense", "CorrectedLine"))
    results.append(reconstruct_and_eval("dense", "sub", "CorrectedLine"))

    metrics_path = os.path.join(out_dir, "reconstruction", "w2_metrics.csv")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        f.write("method,left,right,w2_dense,w2_sub\n")
        for r in results:
            f.write(f"{r['method']},{r['left']},{r['right']},{r['w2_dense']},{r['w2_sub']}\n")

    # print("\nComputation of the stability of partial OT under increasing Noise for the Corrected Distance between Lines - see Fig")
    # alpha_values = np.logspace(-5, 1, 10)

    # synth_faces.noisy_partial(
    #     left_type="sub",
    #     right_type="sub",
    #     method="CorrectedLine",
    #     n_repeat=10,
    #     alpha_values=alpha_values,
    # )
    # synth_faces.noisy_partial(
    #     left_type="dense",
    #     right_type="dense",
    #     method="CorrectedLine",
    #     n_repeat=10,
    #     alpha_values=alpha_values,
    # )
