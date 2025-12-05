"""
synthetic_faces.py

This module defines the SynthFaces class, which provides tools for loading,
processing, and projecting synthetic face datasets used in optimal transport
experiments.

Author: Antonin Clerc
Date: 2025-07-11
"""

import numpy as np
from numpy.linalg import svd
import scipy.io
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import ot
import time

import os

from .utils import Points_Tools, EpipolarDistance, LineDistance, Visible_Points
from .OT_solvers import UOT, Noisy, HOT
from scipy.spatial.distance import cdist


def reconstruct_from_plan(
    x: np.ndarray,
    y: np.ndarray,
    Pi: np.ndarray,
    K_left: np.ndarray,
    K_right: np.ndarray,
    R_left: np.ndarray,
    R_right: np.ndarray,
    t_left: np.ndarray,
    t_right: np.ndarray,
):
    """
    Triangulate 3D points from a transport plan between two sets of 2D points.

    Parameters
    ----------
    x, y : np.ndarray
        Homogeneous 2D points (N x 3, M x 3).
    Pi : np.ndarray
        Transport plan matrix.
    K_left, K_right : np.ndarray
        Intrinsic camera matrices.
    R_left, R_right : np.ndarray
        Rotation matrices.
    t_left, t_right : np.ndarray
        Translation vectors.

    Returns
    -------
    pts_3d : np.ndarray
        Reconstructed 3D points.
    """
    Pi_perm = Points_Tools.perm_matrix(Pi)
    N = Pi_perm.shape[0]
    indices = np.argmax(Pi_perm, axis=1)

    t_left = t_left.reshape(-1, 1)
    t_right = t_right.reshape(-1, 1)
    P_left = K_left @ np.hstack((R_left, t_left))
    P_right = K_right @ np.hstack((R_right, t_right))

    pts_3d = []
    for i in range(N):
        j = indices[i]
        xl, yl = x[i, 0], x[i, 1]
        xr, yr = y[j, 0], y[j, 1]
        A = np.array([
            xl * P_left[2, :] - P_left[0, :],
            yl * P_left[2, :] - P_left[1, :],
            xr * P_right[2, :] - P_right[0, :],
            yr * P_right[2, :] - P_right[1, :]
        ])
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        Xh = Vt[-1]
        X = Xh[:3] / Xh[3]
        pts_3d.append(X)

    return np.array(pts_3d)

class SynthFaces:
    def __init__(
        self, 
        benchmark_path: str, 
        ground_truth_path: str, 
        img_height: int = 1080,
        fig_dir: str = "experiment_outputs/synthfaces_uot",
    ):
        """
        Inputs:
        - benchmark_path (str): Path to the benchmark results file.
        - ground_truth_path (str): Path to the ground truth data file.
        - img_height (int, optional): Height of the images 
            used for evaluation (default: 1080).
        """
        self.benchmark_path = benchmark_path
        self.ground_truth_path = ground_truth_path
        self.img_height = img_height
        self.fig_dir = fig_dir
        os.makedirs(self.fig_dir, exist_ok=True)

    def _save_fig(self, fig, name: str):
        """Save figure to the experiment-specific directory."""
        path = os.path.join(self.fig_dir, name)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)

    def load_data(self):
        """
        Loads benchmark and ground truth data from .mat files 
        and stores relevant calibration, 2D, and 3D point data into 
        instance variables. Also computes relative transformations and 
        prepares fundamental matrices and pose matrices for stereo geometry.
        
        This method:
        - Loads camera calibration and 2D/3D point projections.
        - Computes the relative translation and rotation between stereo pairs.
        - Reshapes arrays where needed.
        - Applies a vertical flip correction.
        - Computes the fundamental matrix and pose matrices.
        - Stores the number of faces based on 2D detections.
        """
        # Load benchmark data
        mat_b = scipy.io.loadmat(self.benchmark_path)
        self.K_b = mat_b['K']
        self.R_left_b = np.array(mat_b['R_left'])
        self.R_right_b = np.array(mat_b['R_right'])
        self.t_left_b = np.array(mat_b['t_left']).flatten()
        self.t_right_b = np.array(mat_b['t_right']).flatten()
        self.t = self.t_right_b-self.t_left_b
        self.R = self.R_left_b.T @ self.R_right_b 

        self.orig2d_l_b = np.array(mat_b['orig2d_l']).reshape(
            -1, mat_b['orig2d_l'].shape[-1])
        
        self.orig2d_r_b = np.array(mat_b['orig2d_r']).reshape(
            -1, mat_b['orig2d_r'].shape[-1])
        
        self.sub2d_l_b = np.array(mat_b['sub2d_l']).reshape(
            -1, mat_b['sub2d_l'].shape[-1])
        
        self.sub2d_r_b = np.array(mat_b['sub2d_r']).reshape(
            -1, mat_b['sub2d_r'].shape[-1])
        

        self.orig2d_l_face = np.array(mat_b['orig2d_l'])
        self.orig2d_r_face = np.array(mat_b['orig2d_r'])
        self.sub2d_l_face = np.array(mat_b['sub2d_l'])
        self.sub2d_r_face = np.array(mat_b['sub2d_r'])

        # Load ground truth data
        mat_gt = scipy.io.loadmat(self.ground_truth_path)
        self.orig3d_gt = mat_gt['orig3d']
        self.sub3d_gt = mat_gt['sub3d']

        self.orig2d_l_gt = np.array(mat_gt['orig2d_l'])
        self.orig2d_r_gt = np.array(mat_gt['orig2d_r'])
        self.sub2d_l_gt = np.array(mat_gt['sub2d_l'])
        self.sub2d_r_gt = np.array(mat_gt['sub2d_r'])

        # Flip Y-coordinates
        self._undo_flip()

        # Print shapes
        self._print_shapes()
        
        self.F = EpipolarDistance.generate_F(self.K_b, 
                                             self.K_b, 
                                             self.t, 
                                             self.R)
        
        self.RT_left = Points_Tools.matrix_rot_t(self.R_left_b, 
                                                 self.t_left_b)
        
        self.RT_right = Points_Tools.matrix_rot_t(self.R_right_b, 
                                                  self.t_right_b)
        
        self.nb_faces = self.orig2d_l_face.shape[0]

    def _undo_flip(self):
        """
        Reverses the vertical image coordinate flip by inverting 
        the Y-coordinates for all 2D Landmarks using the image height. 
        This correction is applied to both benchmark and ground truth data, 
        including per-face annotations.
        """
        H = self.img_height
        self.orig2d_l_b[:, 1] = H - self.orig2d_l_b[:, 1]
        self.orig2d_r_b[:, 1] = H - self.orig2d_r_b[:, 1]
        self.sub2d_l_b[:, 1] = H - self.sub2d_l_b[:, 1]
        self.sub2d_r_b[:, 1] = H - self.sub2d_r_b[:, 1]

        self.orig2d_l_gt[:, 1] = H - self.orig2d_l_gt[:, 1]
        self.orig2d_r_gt[:, 1] = H - self.orig2d_r_gt[:, 1]
        self.sub2d_l_gt[:, 1] = H - self.sub2d_l_gt[:, 1]
        self.sub2d_r_gt[:, 1] = H - self.sub2d_r_gt[:, 1]

        nb_faces = self.orig2d_l_face.shape[0]
        for face in range(nb_faces):
            self.orig2d_l_face[face, :, 1] = H - self.orig2d_l_face[face, :, 1]
            self.orig2d_r_face[face, :, 1] = H - self.orig2d_r_face[face, :, 1]
            self.sub2d_l_face[face, :, 1] = H - self.sub2d_l_face[face, :, 1]
            self.sub2d_r_face[face, :, 1] = H - self.sub2d_r_face[face, :, 1]

    def _print_shapes(self):
        """
        Prints the shapes of the dense and subsampled 
        2D benchmark keypoint arrays for both left and right views.
        """
        print('Dense, left', self.orig2d_l_b.shape)
        print('Dense, right', self.orig2d_r_b.shape)
        print('\nSubsampled, left', self.sub2d_l_b.shape)
        print('Subsampled, right', self.sub2d_r_b.shape)
    
    def plot_data(self, plot_per_face=False):
        """
        Plots 3D ground truth landmarks for each face.
        
        Displays both the original and the subsampled 3D Landmarks,
        with points color-coded per face in a 3D scatter plot.
        """
        
        # === 3D original ground truth ===
        print("\n== 3D Landmarks ==")
        print("Shape of original 3D Landmarks:", self.orig3d_gt.shape)
        print("Shape of subsampled 3D Landmarks:", self.sub3d_gt.shape)
        
        fig = plt.figure(figsize=(10, 10))
        ax = plt.axes(projection='3d')
        for i in range(self.orig3d_gt.shape[0]):
            ax.scatter3D(
                self.orig3d_gt[i, :, 0],
                self.orig3d_gt[i, :, 2],
                self.orig3d_gt[i, :, 1],
                label=f'Face {i + 1}', s=50
            )
        #ax.set_xlabel('X', fontsize=14)
        #ax.set_ylabel('Z',  fontsize=14)
        #ax.legend(fontsize=20)
        ax.tick_params(axis='both', which='major', labelsize=22)
        self._save_fig(fig, "3d_landmarks.png")
        
        # === 3D subsampled ground truth ===
        fig = plt.figure(figsize=(10, 10))
        ax = plt.axes(projection='3d')
        for i in range(self.sub3d_gt.shape[0]):
            ax.scatter3D(
                self.sub3d_gt[i, :, 0],
                self.sub3d_gt[i, :, 2],
                self.sub3d_gt[i, :, 1],
                label=f'Face {i + 1}', s=50
            )
        ax.tick_params(axis='both', which='major', labelsize=22)
        #ax.set_xlabel('X', fontsize=14)
        #ax.set_ylabel('Z',  fontsize=14)
        ax.legend(fontsize=35)
        self._save_fig(fig, "3d_subsampled_landmarks.png")
        
        # === Full Data 2D points ===
        fig = plt.figure(figsize=(10, 10))
        plt.plot(self.orig2d_l_b[:, 0], self.orig2d_l_b[:, 1], 'ro', 
                 label='Left - Full Data')
        plt.plot(self.orig2d_r_b[:, 0], self.orig2d_r_b[:, 1], 'bo', 
                 label='Right - Full Data')
        plt.legend()
        self._save_fig(fig, "2d_full_points.png")
        
        # === Subsampled 2D points ===
        fig = plt.figure(figsize=(10, 10))
        plt.plot(self.sub2d_l_b[:, 0], self.sub2d_l_b[:, 1], 'ro', 
                 label='Left - Subsampled')
        plt.plot(self.sub2d_r_b[:, 0], self.sub2d_r_b[:, 1], 'bo', 
                 label='Right - Subsampled')
        plt.legend()
        self._save_fig(fig, "2d_subsampled_points.png")
        
        # === 1 plot per face ===
        if plot_per_face:
            for face in range(self.nb_faces):
                fig = plt.figure(figsize=(6, 6))
                plt.plot(self.orig2d_l_face[face, :, 0],
                         self.orig2d_l_face[face, :, 1],
                         'ro', label='Left Full Data')
                plt.plot(self.orig2d_r_face[face, :, 0],
                         self.orig2d_r_face[face, :, 1],
                         'bo', label='Right Full Data')
                plt.plot(self.sub2d_l_face[face, :, 0],
                         self.sub2d_l_face[face, :, 1],
                         'k+', markersize=10, label='Subsampled')
                plt.plot(self.sub2d_r_face[face, :, 0],
                         self.sub2d_r_face[face, :, 1],
                         'k+', markersize=10)
                plt.axis("equal")
                plt.legend()
                self._save_fig(fig, f"face_{face+1}.png")
        
        # === Caméra gauche ===
        fig = plt.figure(figsize=(20, 10))
        for face in range(self.nb_faces):
            plt.plot(self.orig2d_l_face[face, :, 0],
                     self.orig2d_l_face[face, :, 1],
                     'o', markersize=15, label=f'Face {face+1}')
        #plt.legend()
        plt.ylim((350, 750))
        plt.tick_params(axis='both', which='major', labelsize=30)
        plt.tick_params(axis='both', which='minor', labelsize=20)

        self._save_fig(fig, "camera_left.png")
        
        # === Caméra droite ===
        fig = plt.figure(figsize=(20, 10))
        for face in range(self.nb_faces):
            plt.plot(self.orig2d_r_face[face, :, 0],
                     self.orig2d_r_face[face, :, 1],
                     'o', markersize=15, label=f'Face {face+1}')
        #plt.axis("equal")
        plt.legend(fontsize=30)
        plt.ylim((350, 750))
        #plt.title("Right Camera")
        plt.tick_params(axis='both', which='major', labelsize=30)
        plt.tick_params(axis='both', which='minor', labelsize=20)
        self._save_fig(fig, "camera_right.png")        

    def plot_epipolar_lines(self, 
        n_lines: int =20
    ):
        """
        Plots epipolar lines corresponding to the left subsampled 2D points
        and overlays right-view subsampled points from face 1 and face 3.
    
        Inputs:
        - n_lines (int, optional): Number of epipolar lines 
            and corresponding points to display.
        """
        # Extract left-view subsampled points
        x = self.sub2d_l_b  # [N, 2] array
        x_h = Points_Tools.add_1_to_points(x)
    
        # Compute epipolar lines using the fundamental matrix F
        L = EpipolarDistance.calcul_epipolar_lines(x_h, self.F)
    
        xs = np.linspace(700, 1100, 1000)
    
        def compute_epipolar_y(xs, line):
            """Returns y values of an epipolar line given x 
            values and line coefficients [a, b, c]."""
            a, b, c = line
            return -(a * xs + c) / b
    
        # Select a subset of lines to display
        L_subset = L[:n_lines]
    
        fig = plt.figure(figsize=(24, 12))

        # Plot epipolar lines (thicker lines)
        for li in L_subset:
            plt.plot(xs, compute_epipolar_y(xs, li), color='black', 
                     linewidth=2, alpha=0.6)
        
        # Plot corresponding right-view subsampled points for face 1 and face 3
        plt.plot(
            self.sub2d_r_face[0, :n_lines, 0], 
            self.sub2d_r_face[0, :n_lines, 1],
            'ro', markersize=15, label='Subsampled Right View – Face 1'
        )
        plt.plot(
            self.sub2d_r_face[2, :n_lines, 0], 
            self.sub2d_r_face[2, :n_lines, 1],
            'bo', markersize=15, label='Subsampled Right View – Face 3'
        )
        
        plt.grid(True)
        plt.legend(fontsize=35)
        plt.tick_params(labelsize=30)
        
        self._save_fig(fig, "epipolar_lines.png")

    def _prepare_data_and_cost(self, 
        data: str, 
        method: str
    ):
        """
        Prepares the matching points and computes the cost matrix 
        based on the specified method.
    
        Inputs:
        - data (str): Dataset type to use. Must be either 'sub' (subsampled) 
            or 'dense' (original).
        - method (str): Cost computation method. Must be one of:
            - 'Epipolar': based on epipolar geometry,
            - 'Line': based on 3D backprojection line distances,
            - 'CorrectedLine': same as 'Line' but with reprojection correction,
            - 'SymmetricEpipolar': symmetric epipolar distance.
    
        Returns:
        - x (np.ndarray): Homogeneous 2D points from the 
            left image, shape (N, 3).
        - y (np.ndarray): Homogeneous 2D points from the 
            right image, shape (N, 3).
        - C (np.ndarray): Cost matrix of shape (N, N) representing 
            pairwise matching costs.
        """
        # Select point sets based on data type
        if data == 'sub':
            x = self.sub2d_l_b
            y = self.sub2d_r_b
        elif data == 'dense':
            x = self.orig2d_l_b
            y = self.orig2d_r_b
        else:
            raise ValueError("Argument 'data' must be either 'sub' or 'dense'")
    
        # Convert to homogeneous coordinates
        x = Points_Tools.add_1_to_points(x)
        y = Points_Tools.add_1_to_points(y)
    
        # Compute cost matrix using the selected method
        if method == 'Epipolar':
            C = EpipolarDistance.cost_matrix(x, y, self.F)
        elif method == 'Line':
            C = LineDistance.cost_matrix_lines(
                x, y, self.K_b, self.K_b, self.R_left_b, self.R_right_b,
                self.t_left_b, self.t_right_b
            )
        elif method == 'CorrectedLine':
            C = LineDistance.cost_matrix_lines_corrected(
                x, y, self.K_b, self.K_b, self.R_left_b, self.R_right_b,
                self.t_left_b, self.t_right_b
            )
        elif method == 'SymmetricEpipolar':
            C = EpipolarDistance.cost_matrix_sym(x, y, self.F)
        else:
            raise ValueError(
            "Argument 'method' must be 'Epipolar', 'Line' or 'CorrectedLine'")
    
        return x, y, C

    
    def _prepare_lrtype_and_cost(self, 
        left_type: str, 
        right_type: str, 
        method: str
    ):
        """
        Prepares the left and right 2D point sets and computes 
        the cost matrix using the specified method.
    
        Inputs:
        - left_type (str): Type of the left dataset. Must be either 
            'sub' (subsampled) or 'dense' (original).
        - right_type (str): Type of the right dataset. 
            Must be either 'sub' or 'dense'.
        - method (str): Method used to compute the cost matrix.
            Accepted values are:
            - 'Epipolar': uses the fundamental matrix,
            - 'Line': based on 3D line distances,
            - 'CorrectedLine': line distances with reprojection correction,
            - 'SymmetricEpipolar': symmetric epipolar distance.
    
        Returns:
        - x (np.ndarray): Left 2D points in homogeneous coordinates, 
            shape (N, 3).
        - y (np.ndarray): Right 2D points in homogeneous coordinates, 
            shape (N, 3).
        - C (np.ndarray): Cost matrix of shape (N, N) 
            computed using the specified method.
        """
        # Select left points
        if left_type == "sub":
            x = self.sub2d_l_b
        elif left_type == "dense":
            x = self.orig2d_l_b
        else:
            raise ValueError("Argument 'left_type' must be 'sub' or 'dense'")
    
        # Select right points
        if right_type == "sub":
            y = self.sub2d_r_b
        elif right_type == "dense":
            y = self.orig2d_r_b
        else:
            raise ValueError("Argument 'right_type' must be 'sub' or 'dense'")
    
        # Convert to homogeneous coordinates
        x = Points_Tools.add_1_to_points(x)
        y = Points_Tools.add_1_to_points(y)
    
        # Compute cost matrix
        if method == 'Epipolar':
            C = EpipolarDistance.cost_matrix(x, y, self.F)
        elif method == 'Line':
            C = LineDistance.cost_matrix_lines(
                x, y, self.K_b, self.K_b,
                self.R_left_b, self.R_right_b,
                self.t_left_b, self.t_right_b
            )
        elif method == 'CorrectedLine':
            C = LineDistance.cost_matrix_lines_corrected(
                x, y, self.K_b, self.K_b,
                self.R_left_b, self.R_right_b,
                self.t_left_b, self.t_right_b
            )
        elif method == 'SymmetricEpipolar':
            C = EpipolarDistance.cost_matrix_sym(x, y, self.F)
        else:
            raise ValueError(
            "Argument 'method' must be 'Epipolar', 'Line' or 'CorrectedLine'")
    
        return x, y, C

    def compute_OT(self, 
        data: str = 'sub', 
        method: str = 'Epipolar', 
        plot: bool = False, 
        error: bool = True
    ):
        """
        Computes the optimal transport plan between left and right 2D points.
    
        Inputs:
        - data (str, optional): Dataset type to use. Options are:
            'sub' for subsampled points (default),
            'dense' for dense/original points.
        - method (str, optional): Method to compute the cost matrix.
            Options are 'Epipolar' (default), 'Line', 'SymmetricEpipolar',
            or 'CorrectedLine'.
        - plot (bool, optional): If True, plots the cost matrix and 
            transport plan. Default is False.
        - error (bool, optional): If True, prints the number 
            and rate of matching errors. Default is True.
    
        Returns:
        - G (np.ndarray): Optimal transport matrix of shape (N, N).
        """
        x, y, C = self._prepare_data_and_cost(data, method)
    
        N = len(x)
        a = np.ones(N) / N  # uniform distribution on left points
        b = np.ones(N) / N  # uniform distribution on right points
    
        G = ot.emd(a, b, C)
    
        if plot:
            fig, ax = plt.subplots(figsize=(10, 10))
            im = ax.imshow(C, cmap='plasma', norm=LogNorm())
            #ax.set_title(f"Cost matrix ({data}, {method})", fontsize=18)
            ax.tick_params(labelsize=25)
            cbar = fig.colorbar(im, fraction=0.04, pad=0.02)
            cbar.ax.tick_params(labelsize=25)
            self._save_fig(fig, f"compute_ot_{data}_{method}_cost.png")
            
            fig, ax = plt.subplots(figsize=(10, 10))
            im = ax.imshow(G, cmap='plasma_r')
            #ax.set_title(f"OT plan ({data}, {method})", fontsize=18)
            ax.tick_params(labelsize=25)
            cbar = fig.colorbar(im, fraction=0.04, pad=0.02)
            cbar.ax.tick_params(labelsize=25)
            self._save_fig(fig, f"compute_ot_{data}_{method}_plan.png")
        
        if error:
            nb_error = sum(1 for i in range(N) if G[i, i] == 0)

            print("\nOT matching - EMD algorithm")
            print(f"Distance : {method} with {data} Landmarks")
            print(f"Number of errors : {nb_error}")
            print(f"Error rate = {nb_error / N:.2f}")
            CG = C*G
            print(f"Cost = {np.sum(CG):.4g}")
    
        return G

    
    def compute_OT_faces(self, 
        data: str = 'sub', 
        method: str = 'Epipolar'
    ):
        """
        Computes and plots the optimal transport plan for each face.
    
        Inputs:
        - data (str, optional): Dataset type, 'sub' (default) or 'dense'.
        - method (str, optional): Cost calculation method. Options:
          'Epipolar' (default), 'Line', 'SymmetricEpipolar',
          or 'CorrectedLine'.

        This function plots the cost matrix and transport plan for each face,
        and prints the number and rate of errors.
        """
        print('\n')
        for face in range(self.nb_faces):
            x, y, C = self._prepare_data_and_cost(data, method)
    
            N = len(x)
            a = np.ones(N) / N
            b = np.ones(N) / N
    
            G = ot.emd(a, b, C)
    
            fig = plt.figure(figsize=(12, 5))

            plt.subplot(1, 2, 1)
            plt.imshow(C, cmap='viridis')
            plt.title(f"Cost matrix for OT between points of Face {face + 1}", fontsize=18)
            cbar = plt.colorbar()
            cbar.ax.tick_params(labelsize=16)
            plt.xticks(size=16)
            plt.yticks(size=16)

            plt.subplot(1, 2, 2)
            plt.imshow(G, cmap='plasma')
            plt.title(
                f"Optimal transport plan between points of Face {face + 1}", fontsize=18)
            cbar = plt.colorbar()
            cbar.ax.tick_params(labelsize=16)
            plt.xticks(size=16)
            plt.yticks(size=16)

            plt.tight_layout()
            self._save_fig(fig, f"compute_ot_face{face+1}_{data}_{method}.png")
    
            nb_error = sum(1 for i in range(N) if G[i, i] == 0)
            print(f"Face {face + 1} : \n")
            print(f"Number of errors : {nb_error}\n")
            print(f"Error rate = {nb_error / N:.2f}")

        
    def naive_matching(self, 
        data: str = 'sub', 
        method: str = 'Epipolar', 
        plot: bool = False, 
        error: bool = True
    ):
        """
        Performs a naive matching between two sets of points by greedily 
        pairing the minimum cost entries in the cost matrix.
    
        Inputs:
        - data (str, optional): Dataset type, 'sub' (default) or 'dense'.
        - method (str, optional): Cost calculation method. Options:
          'Epipolar' (default), 'Line', 'SymmetricEpipolar',
          or 'CorrectedLine'.
        - plot (bool, optional): Whether to plot the cost matrix 
            and matching plan. Default is False.
        - error (bool, optional): Whether to print error count and rate. 
            Default is True.
    
        Returns:
        - G (np.ndarray): Binary matrix representing the naive matching plan.
        """
        x, y, C = self._prepare_data_and_cost(data, method)
    
        n, m = C.shape
        G = np.zeros((n, m))
        mini = min(n, m)
        Cost = C.copy()
        step = 0
        while np.sum(G) < mini:
            i, j = np.unravel_index(np.argmin(Cost), Cost.shape)
            G[i, j] = 1
            Cost[i, :] = np.inf
            Cost[:, j] = np.inf
            step += 1
    
        if plot:
            fig = plt.figure(figsize=(12, 5))

            plt.subplot(1, 2, 1)
            plt.imshow(C, cmap='viridis')
            plt.title('Cost matrix')
            plt.colorbar()
    
            plt.subplot(1, 2, 2)
            plt.imshow(G, cmap='plasma')
            plt.title('Optimal transport plan for the naive matching')
            plt.colorbar()

            plt.tight_layout()
            self._save_fig(fig, f"naive_matching_{data}_{method}.png")
    
        if error:
            nb_error = sum(1 for i in range(mini) if G[i, i] == 0)

            print("\nNaive matching")
            print(f"Distance : {method} with {data} Landmarks")
            print(f"Number of errors : {nb_error}")
            print(f"Error rate = {nb_error / mini:.2f}")
            CG = C*G
            print(f"Cost = {np.sum(CG):.4g}")
    
        return G

    def project_and_plot_3d(self, 
        Pi: np.ndarray, 
        left_type: str = "sub", 
        right_type: str = "sub", 
        title: str = "3D Projection"
    ):
        """
        Triangulates 3D points from matched 2D points in left and right images 
        based on a matching matrix, then plots the 3D points with distinction 
        between matched and mismatched indices.
    
        Inputs:
        - Pi (np.ndarray): Matching matrix with shape (N, M), where Pi[i, j] 
            represents the matching score or weight between point i in the 
            left image and point j in the right image.
        - left_type (str, optional): Type of left points, 
            'sub' (default) or 'dense'.
        - right_type (str, optional): Type of right points, 
            'sub' (default) or 'dense'.
        - title (str, optional): Title of the 3D plot 
            (default: "3D Projection").
    
        Returns:
        - points_3d (np.ndarray): Array of triangulated 3D points 
            of shape (N, 3).
        - indices_y (np.ndarray): Array of indices from the right points 
            matched to each left point.
        """
        if left_type == "sub":
            x = self.sub2d_l_b
        elif left_type == "dense":
            x = self.orig2d_l_b
        else:
            raise ValueError("left_type must be 'sub' or 'dense'")
    
        if right_type == "sub":
            y = self.sub2d_r_b
        elif right_type == "dense":
            y = self.orig2d_r_b
        else:
            raise ValueError("right_type must be 'sub' or 'dense'")
    
        N = x.shape[0]
    
        # Associate correct right points according to matching matrix Pi
        indices_y = np.array([np.argmax(Pi[i, :]) for i in range(N)])
        y_matched = y[indices_y]
    
        # Projection matrices for left and right cameras
        P_left = self.K_b @ np.hstack((self.R_left_b, 
                                       self.t_left_b.reshape(-1, 1)))
        
        P_right = self.K_b @ np.hstack((self.R_right_b, 
                                        self.t_right_b.reshape(-1, 1)))
    
        # Triangulate points by solving AX=0 for each matched pair
        points_3d = []
        for i in range(N):
            A = np.array([
                x[i, 0] * P_left[2, :] - P_left[0, :],
                x[i, 1] * P_left[2, :] - P_left[1, :],
                y_matched[i, 0] * P_right[2, :] - P_right[0, :],
                y_matched[i, 1] * P_right[2, :] - P_right[1, :]
            ])
            _, _, V = svd(A, full_matrices=False)
            Xh = V[-1]
            X = Xh[:3] / Xh[3]
            points_3d.append(X)
    
        points_3d = np.array(points_3d)
    
        # Identify matched vs mismatched indices
        expected_indices = np.arange(N)
        indices_diff = np.where(indices_y != expected_indices)[0]
        indices_eq = np.where(indices_y == expected_indices)[0]
    
        # Plotting
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
    
        if len(indices_diff) > 0:
            ax.scatter(points_3d[indices_diff, 0], points_3d[indices_diff, 2], 
                       points_3d[indices_diff, 1],
                       c='red', label='Mismatched indices', s=50)
    
        if len(indices_eq) > 0:
            ax.scatter(points_3d[indices_eq, 0], points_3d[indices_eq, 2], 
                       points_3d[indices_eq, 1],
                       c='blue', label='Matched indices', marker='x', s=50)
    
        ax.set_xlabel('X axis')
        ax.set_ylabel('Z axis')
        ax.set_zlabel('Y axis')
        ax.set_title(title)
        ax.legend()
        self._save_fig(fig, f"projection_{title.replace(' ', '_')}.png")
    
        return points_3d, indices_y
    
    def solve_uot(self, 
        left_type: str = 'sub', 
        right_type: str = 'dense', 
        method: str = 'Epipolar',
        reg: tuple = None, 
        reg1_values: np.ndarray = np.logspace(-5, 2, 10), 
        reg2_values: np.ndarray = np.logspace(-5, 2, 10),
        eta: float = 0.5, 
        p_value_threshold: float = 0.05
    ):
        """
        Solve Unbalanced Optimal Transport (UOT) problem between 
        two sets of points with optional regularization grid search.
    
        Inputs:
        - left_type (str): Type of points on the left ('sub' or 'dense').
        - right_type (str): Type of points on the right ('sub' or 'dense').
        - method (str): Method to prepare data and cost matrix.
        - reg (tuple): Regularization parameter. 
            If None, a grid search is performed.
        - reg1_values (np.ndarray): Values for first regularization 
            parameter search.
        - reg2_values (np.ndarray): Values for second regularization 
            parameter search.
        - eta (float): Parameter used in UOT algorithm.
        - p_value_threshold (float): Threshold for p-value in 
            matching evaluation.
    
        Returns:
        - Pi (np.ndarray): Optimal transport matrix.
        - best_reg (float): Selected regularization parameter.
        """
        x, y, C = self._prepare_lrtype_and_cost(left_type, right_type, method)
    
        M, N = len(x), len(y)
        maxi = max(N, M)
        a = np.ones(M) / maxi
        b = np.ones(N) / maxi
    
        faces_l, faces_r = Points_Tools.points_faces(left_type, right_type)
        uot_faces = UOT(faces_l=faces_l, 
                        faces_r=faces_r, 
                        eta=eta, 
                        p_value_threshold=p_value_threshold)
    
        if reg is None:
            best_reg, _ = uot_faces.grid_search_kl(C, 
                                                   x, 
                                                   y, 
                                                   reg1_values, 
                                                   reg2_values)
        else:
            best_reg = reg
    
        Pi = ot.unbalanced.mm_unbalanced(a, b, C, reg_m=best_reg, div="kl")
    
        results = uot_faces.match_faces(Pi)
        uot_faces.print_results(
        f"Matching from {left_type} to {right_type} with {method} distance",
        results)
        print(f"Regularization used : {best_reg}")
        return Pi, best_reg
    
    
    def noisy_UOT(self, 
        left_type='sub', 
        right_type='dense', 
        method='Epipolar',
        reg=None, 
        reg1_values: np.ndarray = np.logspace(-5, 2, 10), 
        reg2_values: np.ndarray = np.logspace(-5, 2, 10),
        eta=0.5, 
        p_value_threshold=0.05, 
        n_repeat: int = 10, 
        alpha_values=np.logspace(-4, 2, 20)
    ):
        """
        Perform noisy Unbalanced Optimal Transport (UOT) computations with 
        repetitions and parameter sweeps.
    
        Inputs:
        - left_type (str): Type of points on the left ('sub' or 'dense').
        - right_type (str): Type of points on the right ('sub' or 'dense').
        - method (str): Method to prepare data and cost matrix.
        - reg (tuple): Regularization parameter. If None, a grid search 
            is performed.
        - reg1_values (np.ndarray): Values for first regularization 
            parameter search.
        - reg2_values (np.ndarray): Values for second regularization 
            parameter search.
        - eta (float): Parameter used in UOT algorithm.
        - p_value_threshold (float): Threshold for p-value in 
            matching evaluation.
        - n_repeat (int): Number of repetitions for noisy UOT.
        - alpha_values (np.ndarray): Values for noise parameter sweep.
    
        Note:
        This function does not return anything. It runs noisy UOT 
            analyses internally.
        """
        x, y, C = self._prepare_lrtype_and_cost(left_type, right_type, method)
    
        faces_l, faces_r = Points_Tools.points_faces(left_type, right_type)
        uot_faces = UOT(faces_l=faces_l, 
                        faces_r=faces_r, 
                        eta=eta, 
                        p_value_threshold=p_value_threshold)
    
        if reg is None:
            best_reg, _ = uot_faces.grid_search_kl(C, 
                                                   x, 
                                                   y, 
                                                   reg1_values=reg1_values, 
                                                   reg2_values=reg2_values)
        else:
            best_reg = reg
        
        print(f"Regularization used for computing matching between {left_type}"
              f" and {right_type} with noise using "
              f"{method} distance : {best_reg}")
        
        Noisy_UOT = Noisy(x, 
                          y, 
                          method, 
                          self.K_b, 
                          self.K_b, 
                          self.R_left_b, 
                          self.R_right_b, 
                          self.t_left_b, 
                          self.t_right_b)
        
        Noisy_UOT.noisy_UOT_faces(best_reg, 
                                  n_repeat, 
                                  faces_l, 
                                  faces_r, 
                                  eta, 
                                  p_value_threshold, 
                                  alpha_values)

    def compute_HOT_faces(self, 
        left_type: str = 'sub', 
        right_type: str = 'dense', 
        method: str = 'Epipolar',
        solution: np.ndarray = None, 
        lamb_pts: tuple = None, 
        lamb_obj: tuple = None,
        lamb_pts_values: np.ndarray = np.logspace(-5, 2, 10), 
        lamb_obj_values: np.ndarray = np.logspace(-5, 2, 10)
    ):
        """
        Compute the HOT (Hierarchical Optimal Transport) matching 
        between faces from two point sets.
    
        Inputs:
        - left_type (str): Type of left point set ('sub' or 'dense').
        - right_type (str): Type of right point set ('sub' or 'dense').
        - method (str): Method for HOT computation.
        - solution (optional): Reference solution for regularization selection.
        - lamb_pts (tuple): Regularization parameter for points.
        - lamb_obj (tuple): Regularization parameter for objects.
        - lamb_pts_values (np.ndarray): Grid values for points 
            regularization parameter.
        - lamb_obj_values (np.ndarray): Grid values for objects 
            regularization parameter.
    
        Returns:
        - Pi (np.ndarray): Optimal transport plan matrix (object level).
        - reg (tuple): Selected regularization parameters (lamb_pts, lamb_obj).
        - err_obj (float or None): Object-level mismatch vs solution.
        - point_match (np.ndarray): Combined point-level permutation.
        - err_points (float): Point-level mismatch vs identity.
        """
        if left_type == 'sub':
            point_sets_1 = self.sub2d_l_face
        elif left_type == 'dense':
            point_sets_1 = self.orig2d_l_face
        else:
            raise ValueError("left_type must be 'sub' or 'dense'")
    
        if right_type == 'sub':
            point_sets_2 = self.sub2d_r_face
        elif right_type == 'dense':
            point_sets_2 = self.orig2d_r_face
        else:
            raise ValueError("right_type must be 'sub' or 'dense'")
    
        hot = HOT(point_sets_1, point_sets_2,
                  self.K_b, self.K_b,
                  self.R_left_b, self.R_right_b,
                  self.t_left_b, self.t_right_b)
    
        if solution is None and (lamb_pts is None or lamb_obj is None):
            raise ValueError(
                    "Please enter regularizations or a reference solution for "
                    "regularization selection")

    
        Pi, reg, err_obj, point_match, err_points = hot.HOT(
            method, 
            lamb_pts, 
            lamb_obj, 
            lamb_pts_values, 
            lamb_obj_values, 
            solution)
        return Pi, reg, err_obj, point_match, err_points

    def compute_UOT_visible_points(self, 
        left_type: str = 'sub', 
        right_type: str = 'dense', 
        method: str = 'Epipolar', 
        reg: tuple = None, 
        reg1_values: np.ndarray = np.logspace(-5, 2, 10), 
        reg2_values: np.ndarray = np.logspace(-5, 2, 10), 
        eta: float = 0.5, 
        p_value_threshold: float = 0.05
    ):
        """
        Compute the Unbalanced Optimal Transport (UOT) plan 
        between visible points on two views.
    
        Inputs:
        - left_type (str): Type of left points ('sub' or 'dense').
        - right_type (str): Type of right points ('sub' or 'dense').
        - method (str): Cost computation method 
            ('Epipolar', 'Line', 'SymmetricEpipolar', or 'CorrectedLine').
        - reg (tuple): Regularization parameter. 
            If None, grid search is performed.
        - reg1_values (np.ndarray): Grid search values for first 
            regularization parameter.
        - reg2_values (np.ndarray): Grid search values for second 
            regularization parameter.
        - eta (float): Parameter for UOT.
        - p_value_threshold (float): Threshold for statistical testing in UOT.
    
        Returns:
        - Pi (np.ndarray): Optimal transport matrix between visible points.
        - best_reg (tuple): Selected regularization parameter.
        """
        faces_left, faces_right = Points_Tools.points_faces(left_type, 
                                                            right_type)
    
        if left_type == 'sub':
            left3d = self.sub3d_gt.reshape(-1, 3)
        elif left_type == 'dense':
            left3d = self.orig3d_gt.reshape(-1, 3)
        else:
            raise ValueError("left_type must be 'sub' or 'dense'")
    
        if right_type == 'sub':
            right3d = self.sub3d_gt.reshape(-1, 3)
        elif right_type == 'dense':
            right3d = self.orig3d_gt.reshape(-1, 3)
        else:
            raise ValueError("right_type must be 'sub' or 'dense'")
    
        visible_l = Visible_Points(left3d, self.t_left_b, faces_left)
        visible_r = Visible_Points(right3d, self.t_right_b, faces_right)
    
        visible_points_l, _ = visible_l.visible_points_o3d()
        visible_points_r, _ = visible_r.visible_points_o3d()
        faces_l = visible_l.indices_visibles_par_objet()
        faces_r = visible_r.indices_visibles_par_objet()
        
        print('\n')
        print("Number of visible points left camera:", visible_points_l.shape)
        print("Number of visible points right camera:", visible_points_r.shape)
        print('\n')
    
        points_l = Points_Tools.project_points(
            Points_Tools.add_1_to_points(visible_points_l), 
            self.K_b, 
            self.RT_left)
        
        points_r = Points_Tools.project_points(
            Points_Tools.add_1_to_points(visible_points_r), 
            self.K_b, 
            self.RT_right)
    
        for face_idx in range(len(faces_l)):
            print(f"Number of visible points corresponding to face {face_idx} "
                  f"on the left camera: {len(faces_l[face_idx])}")
    
        for face_idx in range(len(faces_r)):
            print(f"Number of visible points corresponding to face {face_idx}"
                  f" on the right camera: {len(faces_r[face_idx])}")
    
        # Compute cost matrix based on the chosen method
        if method == 'Epipolar':
            C = EpipolarDistance.cost_matrix(points_l, points_r, self.F)
        elif method == 'Line':
            C = LineDistance.cost_matrix_lines(points_l, points_r,
                                               self.K_b, self.K_b,
                                               self.R_left_b, self.R_right_b,
                                               self.t_left_b, self.t_right_b)
        elif method == 'CorrectedLine':
            C = LineDistance.cost_matrix_lines_corrected(
                                            points_l, points_r,
                                            self.K_b, self.K_b,
                                            self.R_left_b, self.R_right_b,
                                            self.t_left_b, self.t_right_b)
        elif method == 'SymmetricEpipolar':
            C = EpipolarDistance.cost_matrix_sym(points_l, points_r, self.F)
        else:
            raise ValueError("Method must be 'Epipolar', "
                             "'Line' or 'CorrectedLine'")
    
        uot_visible = UOT(faces_l=faces_l, 
                          faces_r=faces_r, 
                          eta=eta, 
                          p_value_threshold=p_value_threshold)
    
        if reg is None:
            best_reg, _ = uot_visible.grid_search_kl(C, points_l, points_r,
                                                     reg1_values=reg1_values,
                                                     reg2_values=reg2_values)
        else:
            best_reg = reg
        
        M, N = len(points_l), len(points_r)
        maxi = max(N, M)
        a = np.ones(M) / maxi
        b = np.ones(N) / maxi
        Pi = ot.unbalanced.mm_unbalanced(a, b, C, reg_m=best_reg, div="kl")
    
        results = uot_visible.match_faces(Pi)
        uot_visible.print_results(f"Matching from {left_type} to {right_type}", 
                                  results)
    
        return Pi, best_reg
    
    def compute_noisy_HOT(self, 
        left_type: str = 'sub', 
        right_type: str = 'dense', 
        method='Epipolar', 
        solution: np.ndarray = None, 
        lamb_pts: tuple = None, 
        lamb_obj: tuple = None, 
        lamb_pts_values: np.ndarray = np.logspace(-5, 2, 10), 
        lamb_obj_values: np.ndarray = np.logspace(-5, 2, 10), 
        alpha_values: np.ndarray = np.logspace(-5, 2, 10), 
        n_repeat: int = 10
    ):
        """
        Compute the Noisy Hierarchical Optimal Transport (HOT) 
        between two point sets.
    
        Inputs:
        - left_type (str): Type of points on the left ('sub' or 'dense').
        - right_type (str): Type of points on the right ('sub' or 'dense').
        - method (str): Method to compute HOT (e.g., 'Epipolar').
        - solution (optional): Reference solution used for 
        regularization selection.
        - lamb_pts (tuple): Regularization parameter for points.
        - lamb_obj (tuple): Regularization parameter for objects.
        - lamb_pts_values (np.ndarray): Grid values for lamb_pts during search.
        - lamb_obj_values (np.ndarray): Grid values for lamb_obj during search.
        - alpha_values (np.ndarray): Grid values for noise parameter alpha.
        - n_repeat (int): Number of repetitions for noisy HOT estimation.
    
        Note:
        This method runs the Noisy_HOT computation but does not return 
        results directly.
        """
        if left_type == 'sub':
            point_sets_1 = self.sub2d_l_face
        elif left_type == 'dense':
            point_sets_1 = self.orig2d_l_face
        else:
            raise ValueError("left_type must be 'sub' or 'dense'")
    
        if right_type == 'sub':
            point_sets_2 = self.sub2d_r_face
        elif right_type == 'dense':
            point_sets_2 = self.orig2d_r_face
        else:
            raise ValueError("right_type must be 'sub' or 'dense'")
    
        faces_l, faces_r = Points_Tools.points_faces(left_type, right_type)
        
        noisy_uot = Noisy(point_sets_1, point_sets_2, method, 
                          self.K_b, self.K_b, 
                          self.R_left_b, self.R_right_b, 
                          self.t_left_b, self.t_right_b)
        
        noisy_uot.Noisy_HOT(method, lamb_pts, lamb_obj, lamb_pts_values, 
                            lamb_obj_values, solution, alpha_values, n_repeat)
        
    def _timed_cost_matrix(self, method_name, func, *args, label=""):
        """
        Utility to time the execution of a cost matrix function.

        Inputs:
            method_name (str): Name of the method for display.
            func (Callable): Function to compute the cost matrix.
            *args: Arguments to pass to the function.
            label (str): Description of the data (e.g., "Subsampled", "Full").
        """
        start = time.time()
        _ = func(*args)
        end = time.time()
        print("\nExecution time for Cost Matrix with "
              f"{method_name} using {label} data: "
              f"{end - start:.6f} seconds")

    def _timed_method_generic(self, method_name, func, *args, label=""):
        """
        Utility to time the execution of any method.
    
        Inputs:
            method_name (str): Name of the method for display.
            func (Callable): Function to call.
            *args: Arguments to pass to the function.
            label (str): Contextual description (e.g., "Dense - Epipolar").
        """
        start = time.time()
        func(*args)
        end = time.time()
        print(f"\nExecution time for {method_name} [{label}]: "
              f"{end - start:.6f} seconds")
    
    
    def running_time(self):
        """
        Compare execution times of cost matrix computation methods,
        OT solvers, naive matching, and unbalanced OT using 
        subsampled and full 2D point data.
        """
        # --- Subsampled data ---
        points_l = Points_Tools.add_1_to_points(self.sub2d_l_b)
        points_r = Points_Tools.add_1_to_points(self.sub2d_r_b)
    
        self._timed_cost_matrix("Epipolar Distance",
                                EpipolarDistance.cost_matrix,
                                points_l, points_r, self.F,
                                label="Subsampled")
    
        self._timed_cost_matrix("Line Distance",
                                LineDistance.cost_matrix_lines,
                                points_l, points_r,
                                self.K_b, self.K_b,
                                self.R_left_b, self.R_right_b,
                                self.t_left_b, self.t_right_b,
                                label="Subsampled")
    
        self._timed_cost_matrix("Corrected Line Distance",
                                LineDistance.cost_matrix_lines_corrected,
                                points_l, points_r,
                                self.K_b, self.K_b,
                                self.R_left_b, self.R_right_b,
                                self.t_left_b, self.t_right_b,
                                label="Subsampled")

        self._timed_cost_matrix("Symmetric Epipolar Distance",
                                EpipolarDistance.cost_matrix_sym,
                                points_l, points_r, self.F,
                                label="Subsampled")

        # --- Full data ---
        points_l = Points_Tools.add_1_to_points(self.orig2d_l_b)
        points_r = Points_Tools.add_1_to_points(self.orig2d_r_b)
    
        self._timed_cost_matrix("Epipolar Distance",
                                EpipolarDistance.cost_matrix,
                                points_l, points_r, self.F,
                                label="Full")
    
        self._timed_cost_matrix("Line Distance",
                                LineDistance.cost_matrix_lines,
                                points_l, points_r,
                                self.K_b, self.K_b,
                                self.R_left_b, self.R_right_b,
                                self.t_left_b, self.t_right_b,
                                label="Full")
    
        self._timed_cost_matrix("Corrected Line Distance",
                                LineDistance.cost_matrix_lines_corrected,
                                points_l, points_r,
                                self.K_b, self.K_b,
                                self.R_left_b, self.R_right_b,
                                self.t_left_b, self.t_right_b,
                                label="Full")
        
        self._timed_cost_matrix("Symmetric Epipolar Distance",
                                EpipolarDistance.cost_matrix_sym,
                                points_l, points_r, self.F,
                                label="Full")
    
        # --- Optimal Transport ---
        for mode in ['dense', 'sub']:
            for method in ['Epipolar', 'Line', 'SymmetricEpipolar', 'CorrectedLine']:
                label = f"{mode.capitalize()} - {method}"
                self._timed_method_generic("compute_OT", 
                                           self.compute_OT, mode, 
                                           method, False, False, label=label)
    
        # --- Naive Matching ---
        for mode in ['dense', 'sub']:
            for method in ['Epipolar', 'Line', 'SymmetricEpipolar', 'CorrectedLine']:
                label = f"{mode.capitalize()} - {method}"
                self._timed_method_generic("naive_matching", 
                                           self.naive_matching, 
                                           mode, method, False, False, 
                                           label=label)
    
        # --- Unbalanced OT ---
        self._timed_method_generic("solve_uot", self.solve_uot,
                                   'sub', 'dense', 'Line',
                                   5e-5, 1e-3, 
                                   label="Sub → Dense - Line")
    
        self._timed_method_generic("solve_uot", self.solve_uot,
                                   'dense', 'sub', 'Line',
                                   5e-5, 1e-3, 
                                   label="Dense → Sub - Line")
    
        self._timed_method_generic("solve_uot", self.solve_uot,
                                   'sub', 'dense', 'Epipolar',
                                   1e-5, 0.5, 
                                   label="Sub → Dense - Epipolar")
    
        self._timed_method_generic("solve_uot", self.solve_uot,
                                   'dense', 'sub', 'Epipolar',
                                   1e-5, 1e-3, 
                                   label="Dense → Sub - Epipolar")

        self._timed_method_generic("solve_uot", self.solve_uot,
                                   'sub', 'dense', 'SymmetricEpipolar',
                                   1e-5, 5e-5,
                                   label="Sub → Dense - SymmetricEpipolar")

        self._timed_method_generic("solve_uot", self.solve_uot,
                                   'dense', 'sub', 'SymmetricEpipolar',
                                   1e-5, 5e-5,
                                   label="Dense → Sub - SymmetricEpipolar")

        self._timed_method_generic("solve_uot", self.solve_uot,
                                   'sub', 'dense', 'CorrectedLine',
                                   1e-5, 5e-5, 
                                   label="Sub → Dense - CorrectedLine")
    
        self._timed_method_generic("solve_uot", self.solve_uot,
                                   'dense', 'sub', 'CorrectedLine',
                                   2e-2, 5e-5,
                                   label="Dense → Sub - CorrectedLine")
        # --- HOT ---
        for method in ['Epipolar', 'Line', 'SymmetricEpipolar', 'CorrectedLine']:
            for left_type, right_type, lamb_pts in [
                ('sub', 'sub', (10, 10)),
                ('dense', 'dense', (10, 10)),
                ('sub', 'dense', (2, 10)),
                ('dense', 'sub', (10, 2))
            ]:
                label = f"{left_type.capitalize()} → {right_type.capitalize()}"
                " - {method}"
                self._timed_method_generic("compute_HOT_faces", 
                                           self.compute_HOT_faces,
                                           left_type, right_type, method, 
                                           np.eye(4), lamb_pts, (2, 2), None, None, 
                                           False,
                                           label=label)
