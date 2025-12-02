"""
OT_solvers.py

This module provides implementations for the following Optimal 
Transport variants:
- Unbalanced Optimal Transport (UOT)
- Noisy Optimal Transport (robust to perturbations)
- Higher-Order Transport (HOT)

Each solver is encapsulated in its own class:
- UOT: handles unbalanced UOT problems.
- Noisy: evaluates and integrates robustness to noise in OT plans.
- HOT: handles unbalanced HOT problems.

Author: Antonin Clerc
Date: 2025-07-11
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import ot
from scipy.stats import norm
import os
import csv
from datetime import datetime

from .utils import Points_Tools, EpipolarDistance, LineDistance

SEED_NOISE = 123


class UOT:
    def __init__(
        self, 
        faces_l: list[list[int]] | list[np.ndarray], 
        faces_r: list[list[int]] | list[np.ndarray], 
        eta: float | None = None, 
        p_value_threshold: float | None = None
    ):
        """
        Initialize the Unbalanced Optimal Transport (UOT) matcher.

        Parameters
        ----------
        faces_l : list of lists or arrays
            Each element contains indices of points that belong to a face in
            the left set.
        faces_r : list of lists or arrays
            Each element contains indices of points that belong to a face in 
            the right set.
        eta : float or None
            Threshold parameter to filter matching probabilities in 
            the transport plan.
        p_value_threshold : float or None
            Significance level for hypothesis testing of matching proportions.
        """
        self.faces_l = faces_l
        self.faces_r = faces_r
        self.eta = eta
        self.p_value_threshold = p_value_threshold

    def match_faces(
        self, 
        Pi: np.ndarray
    ):
        """
        Perform statistical testing on face matchings using the 
        transport matrix Pi.

        Parameters
        ----------
        Pi : np.ndarray, shape (N1, N2)
            Transport plan matrix with Pi[i, j] representing the matching 
            probability between point i in the left set 
            and point j in the right set.

        Returns
        -------
        dict
            A dictionary containing:
            - "theta_hat": np.ndarray, estimated matching proportions per face
            - "n_i": np.ndarray, number of matched points per face
            - "N_i": np.ndarray, size of each face (number of points)
        """
        N1, N2 = Pi.shape
        N = max(N1, N2)
        n_faces = len(self.faces_l)
        matched_counts = np.zeros(n_faces, dtype=int)

        if N1 < N2:
            for i in range(N1):
                face_left = next(j for j in range(n_faces) 
                                 if i in self.faces_l[j])
                
                max_prob = np.max(Pi[i, :])
                if max_prob > (self.eta or 0) / N:
                    matched_idx = np.argmax(Pi[i, :])
                    try:
                        face_right = next(j for j in range(n_faces) 
                                          if matched_idx in self.faces_r[j])
                        
                        if face_left == face_right:
                            matched_counts[face_left] += 1
                    except StopIteration:
                        pass
            face_sizes = np.array([len(face) for face in self.faces_l])
        else:
            for i in range(N2):
                face_right = next(j for j in range(n_faces) 
                                  if i in self.faces_r[j])
                
                max_prob = np.max(Pi[:, i])
                if max_prob > (self.eta or 0) / N:
                    matched_idx = np.argmax(Pi[:, i])
                    try:
                        face_left = next(j for j in range(n_faces) 
                                         if matched_idx in self.faces_l[j])
                        
                        if face_left == face_right:
                            matched_counts[face_left] += 1
                    except StopIteration:
                        pass
            face_sizes = np.array([len(face) for face in self.faces_r])

        theta_hat = np.zeros_like(face_sizes, dtype=np.float64)

        for i, size in enumerate(face_sizes):
            if size > 0:
                theta_hat[i] = matched_counts[i] / size
            else:
                theta_hat[i] = 0.0

        return {
            "theta_hat": theta_hat,
            "n_i": matched_counts,
            "N_i": face_sizes,
        }

    def print_results(
        self, 
        name: str, 
        result: dict[str, np.ndarray | np.ndarray | np.ndarray]
    ):
        """
        Print the statistical matching results in a readable format.

        Parameters
        ----------
        name : str
            Name or description of the dataset or matching scenario.
        result : dict
            Output dictionary from the match_faces method containing 
            matching statistics and hypothesis test results.
        """
        print(f"\n--- Results for: {name} ---")
        print("Face\tMatched/Total\tMatched proportion")
        for idx, (n_i, N_i, theta) in enumerate(
            zip(result['n_i'], result['N_i'], result['theta_hat'])
        ):
            print(f"{idx}\t{int(n_i)}/{int(N_i)}\t\t{theta:.3f}")
        overall = np.mean(result["theta_hat"]) if len(result["theta_hat"]) else 0.0
        print(f"Average proportion over faces: {overall:.3f}\n")

    def error_matching(
        self, 
        Pi: np.ndarray
    ):
        """
        Calculate average and minimum matching error metrics from Pi.

        Parameters
        ----------
        Pi : np.ndarray
            Transport plan matrix with matching probabilities.

        Returns
        -------
        list of float
            [average error over 4 faces, minimum error across faces]
        """
        result = self.match_faces(Pi)
        avg_error = 1 - np.sum(result["theta_hat"]) / 4
        min_error = 1 - np.min(result["theta_hat"])
        return [avg_error, min_error]

    def grid_search_kl(
        self, 
        C_c: np.ndarray, 
        x_aug: np.ndarray | list, 
        y_aug: np.ndarray | list, 
        reg1_values: list[float] | np.ndarray, 
        reg2_values: list[float] | np.ndarray
    ):
        """
        Perform grid search over KL regularization parameters for 
        unbalanced optimal transport.

        Parameters
        ----------
        C_c : np.ndarray
            Cost matrix between augmented points x_aug and y_aug.
        x_aug : array-like
            Augmented points on the left side.
        y_aug : array-like
            Augmented points on the right side.
        reg1_values : list or array-like
            List of values for the first KL regularization parameter.
        reg2_values : list or array-like
            List of values for the second KL regularization parameter.

        Returns
        -------
        best_reg : tuple
            Tuple of (best_reg1, best_reg2) values minimizing average error.
        errors : np.ndarray
            Array of shape (len(reg1_values), len(reg2_values), 2) 
            containing average and minimum errors.
        """
        M = len(x_aug)
        N = len(y_aug)
        maxi = max(M, N)
        a = np.ones(M) / maxi
        b = np.ones(N) / maxi

        errors = np.zeros((len(reg1_values), len(reg2_values), 2))

        for i, r1 in enumerate(reg1_values):
            for j, r2 in enumerate(reg2_values):
                Pi_kl = ot.unbalanced.mm_unbalanced(a, b, C_c, 
                                                    reg_m=(r1, r2), div="kl")
                rate_kl = self.error_matching(Pi_kl)
                errors[i, j, :] = rate_kl

        idx_min = np.unravel_index(np.argmin(errors[:, :, 0]), 
                                   errors[:, :, 0].shape)
        
        best_reg = (reg1_values[idx_min[0]], reg2_values[idx_min[1]])

        fig, axs = plt.subplots(1, 2, figsize=(14, 5))

        im0 = axs[0].imshow(errors[:, :, 0], origin='lower', aspect='auto', 
                            norm=LogNorm())
        axs[0].set_xlabel('reg2')
        axs[0].set_ylabel('reg1')
        axs[0].set_title('Average Error')
        fig.colorbar(im0, ax=axs[0])

        im1 = axs[1].imshow(errors[:, :, 1], origin='lower', aspect='auto', 
                            norm=LogNorm())
        axs[1].set_xlabel('reg2')
        axs[1].set_ylabel('reg1')
        axs[1].set_title('Min Error')
        fig.colorbar(im1, ax=axs[1])

        plt.suptitle('Grid Search KL Regularization')
        plt.show()

        return best_reg, errors


class Noisy:
    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        method: str,
        K_1: np.ndarray,
        K_2: np.ndarray,
        R_1: np.ndarray,
        R_2: np.ndarray,
        t_1: np.ndarray,
        t_2: np.ndarray,
    ):
        """
        Initialize epipolar geometry parameters and compute the 
        fundamental matrix.

        Parameters
        ----------
        x : np.ndarray
            Points in the first image (shape: N x d).
        y : np.ndarray
            Points in the second image (shape: N x d).
        method : str
            Matching or processing method name.
        K_1 : np.ndarray
            Intrinsic camera matrix of the first camera.
        K_2 : np.ndarray
            Intrinsic camera matrix of the second camera.
        R_1 : np.ndarray
            Rotation matrix of the first camera.
        R_2 : np.ndarray
            Rotation matrix of the second camera.
        t_1 : np.ndarray
            Translation vector of the first camera.
        t_2 : np.ndarray
            Translation vector of the second camera.
        """
        self.x = x
        self.y = y
        self.method = method
        self.K_1 = K_1
        self.K_2 = K_2
        self.R_1 = R_1
        self.R_2 = R_2
        self.t_1 = t_1
        self.t_2 = t_2

        self.t = t_2 - t_1
        self.R = self.R_2 @ self.R_1.T

        self.F = EpipolarDistance.generate_F(self.K_1, self.K_2, 
                                             self.t, self.R)

    @staticmethod
    def add_noise(
        x: np.ndarray, 
        amp: float, 
        seed: int = None
    ):
        """
        Add Gaussian noise to the first two coordinates of input points.

        Parameters
        ----------
        x : np.ndarray
            Input points of shape (N, d). Noise is added to the first 
            two dimensions.
        amp : float
            Standard deviation (amplitude) of the Gaussian noise.
        seed : int, optional
            Random seed for reproducibility. If None, randomness is not fixed.
        
        Returns
        -------
        np.ndarray
            Points with added Gaussian noise on the first two coordinates.
        """
        rng = np.random.default_rng(seed)
        N = x.shape[0]
        noise = np.zeros_like(x)
        noise[:, :2] = amp * rng.standard_normal((N, 2))
        return x + noise

    def noisy_UOT_faces(
        self,
        reg: float,
        n_repeat: int,
        points_l: list,
        points_r: list,
        eta: float,
        p_value_threshold: float,
        alpha_values: list,
    ):
        """
        Evaluate face matching robustness under increasing Gaussian noise.

        Adds Gaussian noise repeatedly to input points, computes cost matrices
        using the specified method, runs unbalanced optimal transport (UOT),
        and records rejection counts and matching errors for each noise level.

        Parameters
        ----------
        reg : float
            Regularization parameter for unbalanced optimal transport.
        n_repeat : int
            Number of repetitions per noise level.
        points_l : list
            Left face groups (point indices).
        points_r : list
            Right face groups (point indices).
        method : str
            Cost computation method: 'Epipolar', 'Line', 
            'SymmetricEpipolar', or 'CorrectedLine'.
        eta : float
            Threshold parameter for UOT face matching.
        p_value_threshold : float
            Significance threshold for hypothesis testing.
        alpha_values : list
            Noise levels (standard deviations) to test.

        Returns
        -------
        None
            Shows plots of hypothesis rejection counts and assignment 
            errors vs noise.
        """
        seed = SEED_NOISE
        
        M, N = len(self.x), len(self.y)
        maxi = max(N, M)
        a = np.ones(M) / maxi
        b = np.ones(N) / maxi

        error_mean_face_kl = []
        error_worst_face_kl = []

        std_mean_face_kl = []
        std_worst_face_kl = []

        for noise in alpha_values:
            rejs_kl = []
            means_kl = []
            worsts_kl = []

            for _ in range(n_repeat):
                seed1 = seed + 1
                x_n = self.add_noise(self.x, noise, seed=seed)
                y_n = self.add_noise(self.y, noise, seed=seed1)

                if self.method == 'Epipolar':
                    C = EpipolarDistance.cost_matrix(x_n, y_n, self.F)
                elif self.method == 'Line':
                    C = LineDistance.cost_matrix_lines(
                        x_n, y_n, self.K_1, self.K_2, 
                        self.R_1, self.R_2, 
                        self.t_1, self.t_2
                    )
                elif self.method == 'CorrectedLine':
                    C = LineDistance.cost_matrix_lines_corrected(
                        x_n, y_n, self.K_1, self.K_2, 
                        self.R_1, self.R_2, 
                        self.t_1, self.t_2
                    )
                elif self.method == 'SymmetricEpipolar':
                    C = EpipolarDistance.cost_matrix_sym(x_n, y_n, self.F)
                else:
                    raise ValueError("Method must be 'Epipolar', "
                                     "'Line', 'SymmetricEpipolar' or "
                                     "'CorrectedLine'")

                uot_faces = UOT(
                    faces_l=points_l,
                    faces_r=points_r,
                    eta=eta,
                    p_value_threshold=p_value_threshold,
                )
                G_kl = ot.unbalanced.mm_unbalanced(a, b, C, reg, div="kl")

                matching = uot_faces.match_faces(G_kl)
                means_kl.append(1 - np.mean(matching["theta_hat"]))
                worsts_kl.append(1 - np.min(matching["theta_hat"]))
                seed += 2

            error_mean_face_kl.append(np.mean(means_kl))
            error_worst_face_kl.append(np.mean(worsts_kl))

            std_mean_face_kl.append(float(np.std(means_kl, ddof=1)))
            std_worst_face_kl.append(float(np.std(worsts_kl, ddof=1)))

        # Plot hypothesis rejections vs noise
        plt.figure(figsize=(5, 4))
        plt.plot(alpha_values, error_mean_face_kl, 
                 label="Mean face error", color="blue")
        plt.fill_between(
            alpha_values,
            np.array(error_mean_face_kl) - np.array(std_mean_face_kl),
            np.array(error_mean_face_kl) + np.array(std_mean_face_kl),
            color="blue",
            alpha=0.2,
        )
        plt.plot(alpha_values, error_worst_face_kl, ':', 
                 label="Worst face error", color="blue")
        plt.fill_between(
            alpha_values,
            np.array(error_worst_face_kl) - np.array(std_worst_face_kl),
            np.array(error_worst_face_kl) + np.array(std_worst_face_kl),
            color="blue",
            alpha=0.2,
        )
        plt.hlines(0.5, np.min(alpha_values), np.max(alpha_values), 
                   color='orange')
        plt.xscale('log')
        plt.xlabel(r"Noise level $\alpha$")
        plt.ylabel("Error metrics")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        
        # Create output folder if it doesn't exist
        output_dir = "data/data_noise"
        os.makedirs(output_dir, exist_ok=True)

        # Generate filename using method and face group names
        left_name = str(M)
        right_name = str(N)
        now = datetime.now()
        timestamp = now.strftime("%y%m%d%H%M")  # Format: aajjmmhhmm
        
        filename = (f"{timestamp}_method_{self.method}_" +
                   f"{left_name}_{right_name}.csv")
        filepath = os.path.join(output_dir, filename)

        # Write results to CSV file
        with open(filepath, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "alpha", 
                "mean_reject_kl", "std_reject_kl",
                "mean_mean_face_error_kl", "std_mean_face_error_kl",
                "mean_worst_face_error_kl", "std_worst_face_error_kl",
            ])
            for i, alpha in enumerate(alpha_values):
                writer.writerow([
                    alpha,
                    error_reject_kl[i], std_reject_kl[i],
                    error_mean_face_kl[i], std_mean_face_kl[i],
                    error_worst_face_kl[i], std_worst_face_kl[i],
                ])

        
    def Noisy_HOT(
        self,
        method: str,
        lamb_pts: tuple = None,
        lamb_obj: tuple = None,
        lamb_pts_values: np.ndarray = np.logspace(-5, 2, 10),
        lamb_obj_values: np.ndarray = np.logspace(-5, 2, 10),
        solution: np.ndarray = None,
        alpha_values: np.ndarray = np.logspace(-5, 2, 10),
        n_repeat: int = 10,
    ):
        """
        Evaluate HOT matching error under increasing Gaussian noise.
    
        If regularization parameters lamb_pts and lamb_obj are not provided,
        they are computed by running HOT once on the original data.
    
        Then, for each noise level in alpha_values, repeated noisy versions
        of the point clouds are generated a
        nd HOT matching errors are computed.
    
        The mean and standard deviation of errors are plotted 
        against noise levels.
    
        Parameters
        ----------
        method : str
            The HOT method to use.
        lamb_pts : float or None
            Regularization parameter for points 
            (None to estimate automatically).
        lamb_obj : float or None
            Regularization parameter for objects 
            (None to estimate automatically).
        lamb_pts_values : list
            Candidate values for lamb_pts (used in parameter search).
        lamb_obj_values : list
            Candidate values for lamb_obj (used in parameter search).
        solution : any
            Additional parameter required by HOT 
            (depends on the implementation).
        alpha_values : list of float
            Noise levels (standard deviations) to test.
        n_repeat : int
            Number of repetitions per noise level.
    
        Returns
        -------
        None
            Displays a plot of the assignment errors with noise.
        """
        if lamb_obj is None and lamb_pts is None:
            hot = HOT(self.x, self.y, self.K_1, self.K_2, 
                      self.R_1, self.R_2, 
                      self.t_1, self.t_2)
            _, lambs, _, _, _ = hot.HOT(method, lamb_pts, lamb_obj, 
                                        lamb_pts_values, lamb_obj_values, solution)
            lamb_pts, lamb_obj = lambs
        else:
            lambs = (lamb_pts, lamb_obj)
        print(f"Best regularizations : {lambs}")
        errors = []
        stds = []
        seed = SEED_NOISE
        for noise in alpha_values:
            errs = []
            for _ in range(n_repeat):
                x_n = np.zeros_like(self.x)
                y_n = np.zeros_like(self.y)
                for i in range(len(x_n)):
                    seed += 1
                    x_n[i] = self.add_noise(self.x[i], noise, seed=seed)
                for i in range(len(y_n)):
                    seed += 1
                    y_n[i] = self.add_noise(self.y[i], noise, seed=seed)
    
                hot = HOT(x_n, y_n, self.K_1, self.K_2, 
                          self.R_1, self.R_2, 
                          self.t_1, self.t_2)
                _, _, err_obj, _, err_pts = hot.HOT(
                    method, lamb_pts, lamb_obj, 
                    lamb_pts_values, lamb_obj_values, 
                    solution, graphe=False)
                errs.append(err_pts)
                
    
            errors.append(np.mean(errs))
            stds.append(np.std(errs, ddof=1))
        
        plt.figure(figsize=(5, 4))
        plt.plot(alpha_values, errors, label="Mean error", color="blue")
        plt.fill_between(
            alpha_values,
            np.array(errors) - np.array(stds),
            np.array(errors) + np.array(stds),
            color="blue",
            alpha=0.2,
        )
        plt.xscale('log')
        plt.xlabel(r"Noise level $\alpha$")
        plt.ylabel("Error metrics")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        
        os.makedirs("data/data_noise", exist_ok=True)
        left = len(self.x)
        right = len(self.y)
        left_0 = len(self.x[0])
        right_0 = len(self.y[0])
        now = datetime.now()
        timestamp = now.strftime("%y%m%d%H%M")  # Format: aajjmmhhmm
        file = (f"{timestamp}_{method}_{left}_{left_0}" +
                f"_{right}_{right_0}_HOT.csv")
        
        with open(file, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["alpha", "mean_error", "std_error"])
            for alpha, err, std in zip(alpha_values, errors, stds):
                writer.writerow([f"{alpha:.5e}", f"{err:.6f}", f"{std:.6f}"])
        


class HOT:
    def __init__(
        self,
        point_sets_1: list[np.ndarray],
        point_sets_2: list[np.ndarray],
        K_1: np.ndarray,
        K_2: np.ndarray,
        R_1: np.ndarray,
        R_2: np.ndarray,
        t_1: np.ndarray,
        t_2: np.ndarray,
    ) -> None:
        """
        Initialize the HOT instance with two sets of point 
        clouds and camera parameters.

        Parameters
        ----------
        point_sets_1 : list of np.ndarray
            List of 2D point clouds (arrays) from first view.
        point_sets_2 : list of np.ndarray
            List of 2D point clouds (arrays) from second view.
        K_1, K_2 : np.ndarray
            Intrinsic camera matrices for first and second camera.
        R_1, R_2 : np.ndarray
            Rotation matrices for first and second camera.
        t_1, t_2 : np.ndarray
            Translation vectors for first and second camera.
        """
        self.point_sets_1 = point_sets_1
        self.point_sets_2 = point_sets_2
        self.K_1 = K_1
        self.K_2 = K_2
        self.R_1 = R_1
        self.R_2 = R_2
        self.t_1 = t_1
        self.t_2 = t_2

        self.R = self.R_2 @ self.R_1.T
        self.t = self.t_2 - self.t_1
        self.F = EpipolarDistance.generate_F(self.K_2, self.K_1, 
                                             self.t, self.R)

    def _iter_HOT(
        self,
        method: str,
        lamb_pts: float,
        lamb_obj: float,
        graphe: bool = False,
    ):
        """
        Perform one iteration of the HOT matching algorithm between point sets.

        Parameters
        ----------
        method : str
            Cost matrix computation method ('CorrectedLine', 
            'Epipolar', 'Line' or 'SymmetricEpipolar').
        lamb_pts : float
            Regularization parameter for point-wise unbalanced OT.
        lamb_obj : float
            Regularization parameter for object-wise unbalanced OT.
        graphe : bool
            Whether to plot the graph of the cost matrix and optimal plan.

        Returns
        -------
        (Pi_global, inner_plans) : tuple
            Pi_global is the optimal transport matrix between point sets.
            inner_plans is a dict keyed by (i, j) storing the point-level
            transport plan between set i and set j (permuted).
        """
        n_1 = len(self.point_sets_1)
        n_2 = len(self.point_sets_2)
        C_cost = np.zeros((n_1, n_2))
        inner_plans = {}

        for i in range(n_1):
            for j in range(n_2):
                pts_1 = Points_Tools.add_1_to_points(self.point_sets_1[i])
                pts_2 = Points_Tools.add_1_to_points(self.point_sets_2[j])
                n_pts_1 = len(pts_1)
                n_pts_2 = len(pts_2)

                weights_1 = np.ones(n_pts_1) / max(n_pts_1, n_pts_2)
                weights_2 = np.ones(n_pts_2) / max(n_pts_1, n_pts_2)

                if method == 'CorrectedLine':
                    C = LineDistance.cost_matrix_lines_corrected(
                        pts_1, pts_2, self.K_1, self.K_2, 
                        self.R_1, self.R_2, self.t_1, self.t_2
                    )
                elif method == 'Epipolar':
                    C = EpipolarDistance.cost_matrix(pts_1, pts_2, self.F)
                elif method == "Line":
                    C = LineDistance.cost_matrix_lines(
                        pts_1, pts_2, self.K_1, self.K_2, 
                        self.R_1, self.R_2, self.t_1, self.t_2
                    )
                elif method == 'SymmetricEpipolar':
                    C = EpipolarDistance.cost_matrix_sym(pts_1, pts_2, self.F)
                else:
                    raise ValueError(f"Unknown cost matrix method: {method}")

                Pi = ot.unbalanced.mm_unbalanced(weights_1, weights_2, 
                                                 C, lamb_pts, div='kl')
                inner_plans[(i, j)] = Points_Tools.perm_matrix(Pi)
                C_cost[i, j] = np.sum(Pi * C)
        
        if graphe:
            os.makedirs("Figure", exist_ok=True)
            plt.figure(figsize=(10, 10))
            im = plt.imshow(C_cost, cmap="viridis")
            for i in range(C_cost.shape[0]):
                for j in range(C_cost.shape[1]):
                    plt.text(j, i, str(round(C_cost[i, j], 3)),
                            ha="center", va="center", color="w", fontsize=30)
            cbar = plt.colorbar(im, fraction=0.046, pad=0.02)
            cbar.ax.tick_params(labelsize=30)
            plt.xticks([])
            plt.yticks([])
            filename = (f"Figure/hot_costmatrix_"
                        f"{len(self.point_sets_1[0])}_"
                        f"{len(self.point_sets_2[0])}_"
                        f"{method}.png"
                       )
            plt.savefig(filename)


        weights_sets_1 = np.ones(n_1) / max(n_1, n_2)
        weights_sets_2 = np.ones(n_2) / max(n_1, n_2)

        Pi_global = ot.unbalanced.mm_unbalanced(weights_sets_1, weights_sets_2, 
                                                C_cost, lamb_obj, div='kl')
        
        if graphe:
            plt.figure(figsize=(10, 10))
            im = plt.imshow(Pi_global, cmap="viridis_r")

            for i in range(Pi_global.shape[0]):
                for j in range(Pi_global.shape[1]):
                    plt.text(j, i, str(round(Pi_global[i, j], 3)),
                            ha="center", va="center", color="w", fontsize=30)
            cbar = plt.colorbar(im, fraction=0.046, pad=0.02)
            cbar.ax.tick_params(labelsize=30)
            plt.xticks([])
            plt.yticks([])
            filename = (f"Figure/hot_transportmatrix_"
                        f"{len(self.point_sets_1[0])}_"
                        f"{len(self.point_sets_2[0])}_"
                        f"{method}.png"
                       )
            plt.savefig(filename)

        return Pi_global, inner_plans

    def HOT(
        self,
        method: str,
        lamb_pts: float = None,
        lamb_obj: float = None,
        lamb_pts_values: np.ndarray = np.logspace(-5, 2, 10),
        lamb_obj_values: np.ndarray = np.logspace(-5, 2, 10),
        solution: np.ndarray = None,
        graphe: bool = True
    ):
        """
        Compute the HOT matching matrix with optional parameter tuning.

        If lamb_pts and lamb_obj are None, performs grid search to 
        find optimal parameters.

        Parameters
        ----------
        method : str
            Cost matrix method to use.
        lamb_pts : float or None
            Regularization parameter for point-wise OT 
            (None to trigger grid search).
        lamb_obj : float or None
            Regularization parameter for object-wise OT 
            (None to trigger grid search).
        lamb_pts_values : list
            Candidate values for lamb_pts in grid search.
        lamb_obj_values : list
            Candidate values for lamb_obj in grid search.
        solution : np.ndarray or None
            Ground-truth permutation matrix for error calculation.
        graphe : bool
            Whether to plot the cost matrix.

        Returns
        -------
        Pi : np.ndarray
            Computed optimal transport matrix (object level).
        (lamb_pts, lamb_obj) : tuple of floats
            The parameters used.
        err_obj : float or None
            Mismatch rate between object-level Pi and solution if provided.
        point_match : np.ndarray or None
            Combined point-level permutation induced by object and point plans.
        err_points : float or None
            Mismatch rate of point-level permutation vs block-diagonal identity
            if a solution is provided.
        """
        def mismatch_rate(pi_est, pi_true):
            pi_perm = Points_Tools.perm_matrix(pi_est)
            total = min(pi_true.shape[0], pi_true.shape[1])
            correct = np.sum(pi_perm * pi_true)
            return float(1 - correct / total)

        def combine_point_matching(pi_global_perm, inner_plans):
            """Build combined point-level permutation from object and point plans."""
            offsets_left = [0]
            for pts in self.point_sets_1:
                offsets_left.append(offsets_left[-1] + len(pts))
            offsets_right = [0]
            for pts in self.point_sets_2:
                offsets_right.append(offsets_right[-1] + len(pts))
            total_left = offsets_left[-1]
            total_right = offsets_right[-1]
            combined = np.zeros((total_left, total_right))
            # Determine object matches
            for i in range(pi_global_perm.shape[0]):
                j = np.argmax(pi_global_perm[i, :])
                if (i, j) in inner_plans:
                    block = Points_Tools.perm_matrix(inner_plans[(i, j)])
                    li, lj = offsets_left[i], offsets_left[i + 1]
                    ri, rj = offsets_right[j], offsets_right[j + 1]
                    combined[li:lj, ri:rj] = block
            return combined

        if lamb_pts is None or lamb_obj is None:
            lamb_pts, lamb_obj = self._grid_search_HOT(method, solution, 
                                                       lamb_pts_values, 
                                                       lamb_obj_values)

        Pi, inner_plans = self._iter_HOT(method, lamb_pts, lamb_obj, graphe=graphe)
        Pi = Points_Tools.perm_matrix(Pi)
        err_obj = None if solution is None else mismatch_rate(Pi, solution)

        point_match = combine_point_matching(Pi, inner_plans)
        # Only meaningful if total points are equal
        if point_match.shape[0] == point_match.shape[1]:
            gt_points = np.eye(point_match.shape[0])
            err_points = mismatch_rate(point_match, gt_points)
        else:
            err_points = None

        return Pi, (lamb_pts, lamb_obj), err_obj, point_match, err_points
    
    def _grid_search_HOT(
        self,
        method: str,
        solution: np.ndarray,
        lamb_pts_values: np.ndarray = np.logspace(-5, 2, 10),
        lamb_obj_values: np.ndarray = np.logspace(-5, 2, 10)
    ):
        """
        Perform a grid search over pairs of regularization parameters to find
        the best HOT parameters.
    
        The method tests all combinations of pairs of lamb_pts and lamb_obj 
        values, where each parameter is a tuple of two floats. 
        The error is computed against the provided ground-truth solution, 
        and the parameters minimizing the error are returned.
    
        Parameters
        ----------
        method : str
            The cost matrix method to use in the HOT iterations.
        solution : np.ndarray
            Ground-truth permutation matrix for error evaluation.
        lamb_pts_values : list of float
            Candidate values for point-wise regularization parameters.
        lamb_obj_values : list of float
            Candidate values for object-wise regularization parameters.
    
        Returns
        -------
        best_params : tuple of tuples
            Best parameters found in the form ((lamb1_pts, lamb2_pts), 
                                               (lamb1_obj, lamb2_obj)).
        """
        best_err = None
        best_params = None
        nb_runs = 0
        total_runs = len(lamb_pts_values) ** 2 * len(lamb_obj_values) ** 2
        for lamb1_pts in lamb_pts_values:
            for lamb2_pts in lamb_pts_values:
                for lamb1_obj in lamb_obj_values:
                    for lamb2_obj in lamb_obj_values:
                        Pi = self._iter_HOT(method, (lamb1_pts, lamb2_pts), 
                                            (lamb1_obj, lamb2_obj))
                        Pi = Points_Tools.perm_matrix(Pi)
                        total = min(solution.shape[0], solution.shape[1])
                        correct = np.sum(Pi * solution)
                        err = float(1 - correct / total)
                        if best_err is None or err <= best_err:
                            best_err = err
                            best_params = ((lamb1_pts, lamb2_pts), 
                                           (lamb1_obj, lamb2_obj))
                            nb_runs += 1
                            print(f"Trial {nb_runs}/{total_runs}", end="\r")

        return best_params
