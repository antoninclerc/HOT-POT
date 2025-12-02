"""
synthetic_faces_partial.py

Partial-OT variant of the synthetic faces analysis. This mirrors the main
`SynthFaces` workflow but swaps every unbalanced OT solve for partial OT with
the transported mass set to the minimum available on the two sides (the
default partial setting).
"""

import numpy as np
import ot

from .synthetic_faces import SynthFaces
from .utils import Points_Tools, EpipolarDistance, LineDistance, Visible_Points
from .OT_solvers import UOT, Noisy


class SynthFacesPartial(SynthFaces):
    """
    Synthetic faces analysis using partial OT instead of unbalanced OT.

    All transport plans are computed with the transported mass equal to
    min(sum(a), sum(b)), i.e., the minimum of the left/right point masses.
    """

    @staticmethod
    def _partial_plan(a, b, C):
        """Compute partial OT plan with default mass min(sum(a), sum(b))."""
        partial_mass = min(a.sum(), b.sum())
        Pi = ot.partial.partial_wasserstein(a, b, C, partial_mass)
        return Pi, partial_mass

    @staticmethod
    def _cost_matrix(points_l, points_r, method, F, K, R_left, R_right,
                     t_left, t_right):
        """Shared cost-matrix helper."""
        if method == "Epipolar":
            return EpipolarDistance.cost_matrix(points_l, points_r, F)
        if method == "Line":
            return LineDistance.cost_matrix_lines(
                points_l, points_r, K, K, R_left, R_right, t_left, t_right
            )
        if method == "CorrectedLine":
            return LineDistance.cost_matrix_lines_corrected(
                points_l, points_r, K, K, R_left, R_right, t_left, t_right
            )
        if method == "SymmetricEpipolar":
            return EpipolarDistance.cost_matrix_sym(points_l, points_r, F)
        raise ValueError("Method must be 'Epipolar', 'Line', "
                         "'SymmetricEpipolar' or 'CorrectedLine'")

    def _weights_partial_mass(self, n_left, n_right):
        """
        Build uniform weights scaled by max size (mirrors unbalanced code)
        and return the corresponding partial mass (min side).
        """
        n = max(n_left, n_right)
        a = np.ones(n_left) / n
        b = np.ones(n_right) / n
        partial_mass = min(a.sum(), b.sum())  # = min(n_left, n_right) / n
        return a, b, partial_mass

    def solve_partial(
        self,
        left_type: str = "sub",
        right_type: str = "dense",
        method: str = "Epipolar",
        eta: float = 0.5,
        p_value_threshold: float = 0.05,
    ):
        """
        Partial OT analogue of `solve_uot`: computes a plan that transports
        only the minimum available mass between the two sides.
        """
        x, y, C = self._prepare_lrtype_and_cost(left_type, right_type, method)
        a, b, _ = self._weights_partial_mass(len(x), len(y))

        faces_l, faces_r = Points_Tools.points_faces(left_type, right_type)
        uot_faces = UOT(faces_l=faces_l,
                        faces_r=faces_r,
                        eta=eta,
                        p_value_threshold=p_value_threshold)

        Pi, _ = self._partial_plan(a, b, C)

        results = uot_faces.match_faces(Pi)
        uot_faces.print_results(
            f"Partial OT from {left_type} to {right_type} with {method} "
            f"distance", results
        )
        return Pi

    def noisy_partial(
        self,
        left_type="sub",
        right_type="dense",
        method="Epipolar",
        eta=0.5,
        p_value_threshold=0.05,
        n_repeat: int = 10,
        alpha_values=np.logspace(-4, 2, 20),
    ):
        """
        Partial OT analogue of `noisy_UOT_faces`: adds noise and recomputes
        partial OT for each level; returns aggregated stats.
        """
        x, y, _ = self._prepare_lrtype_and_cost(left_type, right_type, method)
        a, b, _ = self._weights_partial_mass(len(x), len(y))

        faces_l, faces_r = Points_Tools.points_faces(left_type, right_type)
        uot_faces = UOT(faces_l=faces_l,
                        faces_r=faces_r,
                        eta=eta,
                        p_value_threshold=p_value_threshold)

        seed = 123
        stats = {
            "alpha": [],
            "mean_face_error": [],
            "worst_face_error": [],
        }

        for noise in alpha_values:
            means = []
            worsts = []
            for _ in range(n_repeat):
                seed1 = seed + 1
                x_n = Noisy.add_noise(x, noise, seed=seed)
                y_n = Noisy.add_noise(y, noise, seed=seed1)
                C = self._cost_matrix(
                    x_n, y_n, method, self.F,
                    self.K_b, self.R_left_b, self.R_right_b,
                    self.t_left_b, self.t_right_b
                )
                Pi, _ = self._partial_plan(a, b, C)
                matching = uot_faces.match_faces(Pi)
                means.append(1 - np.mean(matching["theta_hat"]))
                worsts.append(1 - np.min(matching["theta_hat"]))
                seed += 2

            stats["alpha"].append(noise)
            stats["mean_face_error"].append(float(np.mean(means)))
            stats["worst_face_error"].append(float(np.mean(worsts)))

        return stats

    def compute_partial_visible_points(
        self,
        left_type: str = "sub",
        right_type: str = "dense",
        method: str = "Epipolar",
        eta: float = 0.5,
        p_value_threshold: float = 0.05,
    ):
        """
        Partial OT analogue of `compute_UOT_visible_points`, matching only
        the visible points with partial mass = min(left, right).
        """
        faces_left, faces_right = Points_Tools.points_faces(left_type,
                                                            right_type)

        if left_type == "sub":
            left3d = self.sub3d_gt.reshape(-1, 3)
        elif left_type == "dense":
            left3d = self.orig3d_gt.reshape(-1, 3)
        else:
            raise ValueError("left_type must be 'sub' or 'dense'")

        if right_type == "sub":
            right3d = self.sub3d_gt.reshape(-1, 3)
        elif right_type == "dense":
            right3d = self.orig3d_gt.reshape(-1, 3)
        else:
            raise ValueError("right_type must be 'sub' or 'dense'")

        visible_l = Visible_Points(left3d, self.t_left_b, faces_left)
        visible_r = Visible_Points(right3d, self.t_right_b, faces_right)

        points_l, _ = visible_l.visible_points_o3d()
        points_r, _ = visible_r.visible_points_o3d()
        faces_l = visible_l.indices_visibles_par_objet()
        faces_r = visible_r.indices_visibles_par_objet()

        proj_l = Points_Tools.project_points(
            Points_Tools.add_1_to_points(points_l), self.K_b, self.RT_left
        )
        proj_r = Points_Tools.project_points(
            Points_Tools.add_1_to_points(points_r), self.K_b, self.RT_right
        )

        C = self._cost_matrix(
            proj_l, proj_r, method, self.F,
            self.K_b, self.R_left_b, self.R_right_b,
            self.t_left_b, self.t_right_b
        )

        a, b, _ = self._weights_partial_mass(len(proj_l), len(proj_r))
        Pi, _ = self._partial_plan(a, b, C)

        uot_visible = UOT(faces_l=faces_l,
                          faces_r=faces_r,
                          eta=eta,
                          p_value_threshold=p_value_threshold)

        results = uot_visible.match_faces(Pi)
        uot_visible.print_results(
            f"Partial OT between visible {left_type} and {right_type} "
            f"with {method}", results
        )

        return Pi

    def _partial_hot(
        self,
        point_sets_1: list[np.ndarray],
        point_sets_2: list[np.ndarray],
        method: str,
    ):
        """
        Hierarchical partial OT: partial transport inside each object pair,
        then partial transport between objects, both with mass = min side.
        Returns outer plan and inner point-level plans.
        """
        n_1 = len(point_sets_1)
        n_2 = len(point_sets_2)
        C_cost = np.zeros((n_1, n_2))
        inner_plans = {}

        for i in range(n_1):
            for j in range(n_2):
                pts_1 = Points_Tools.add_1_to_points(point_sets_1[i])
                pts_2 = Points_Tools.add_1_to_points(point_sets_2[j])
                n_pts_1 = len(pts_1)
                n_pts_2 = len(pts_2)

                a = np.ones(n_pts_1) / max(n_pts_1, n_pts_2)
                b = np.ones(n_pts_2) / max(n_pts_1, n_pts_2)
                partial_mass = min(a.sum(), b.sum())

                C = self._cost_matrix(
                    pts_1,
                    pts_2,
                    method,
                    self.F,
                    self.K_b,
                    self.R_left_b,
                    self.R_right_b,
                    self.t_left_b,
                    self.t_right_b,
                )
                Pi_local = ot.partial.partial_wasserstein(a, b, C, partial_mass)
                inner_plans[(i, j)] = Points_Tools.perm_matrix(Pi_local)
                C_cost[i, j] = np.sum(Pi_local * C)

        weights_sets_1 = np.ones(n_1) / max(n_1, n_2)
        weights_sets_2 = np.ones(n_2) / max(n_1, n_2)
        partial_mass_sets = min(weights_sets_1.sum(), weights_sets_2.sum())

        Pi_global = ot.partial.partial_wasserstein(
            weights_sets_1, weights_sets_2, C_cost, partial_mass_sets
        )
        Pi_global = Points_Tools.perm_matrix(Pi_global)
        return Pi_global, inner_plans

    def compute_partial_HOT_faces(
        self,
        left_type: str = "sub",
        right_type: str = "dense",
        method: str = "Epipolar",
        solution: np.ndarray | None = None,
    ):
        """
        Compute hierarchical partial OT between faces, with partial transport
        at point and object levels (mass = min side). No grid search.
        """
        if left_type == "sub":
            point_sets_1 = self.sub2d_l_face
        elif left_type == "dense":
            point_sets_1 = self.orig2d_l_face
        else:
            raise ValueError("left_type must be 'sub' or 'dense'")

        if right_type == "sub":
            point_sets_2 = self.sub2d_r_face
        elif right_type == "dense":
            point_sets_2 = self.orig2d_r_face
        else:
            raise ValueError("right_type must be 'sub' or 'dense'")

        def mismatch_rate(pi_est, pi_true):
            pi_perm = Points_Tools.perm_matrix(pi_est)
            total = min(pi_true.shape[0], pi_true.shape[1])
            correct = np.sum(pi_perm * pi_true)
            return float(1 - correct / total)

        def combine_point_matching(pi_global_perm, inner_plans):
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

        Pi, inner_plans = self._partial_hot(point_sets_1, point_sets_2, method)
        err_obj = None if solution is None else mismatch_rate(Pi, solution)

        point_match = combine_point_matching(Pi, inner_plans)
        if point_match.shape[0] == point_match.shape[1]:
            gt_points = np.eye(point_match.shape[0])
            err_points = mismatch_rate(point_match, gt_points)
        else:
            err_points = None

        return Pi, err_obj, point_match, err_points
