"""
realworld_thermal.py

This module defines the ThermalMappingDataset class, which provides tools
for loading, processing, and projecting real world dataset used in 
optimal transport experiments.

Author: Antonin Clerc
Date: 2025-07-11
"""

import os
import numpy as np
import scipy.io
import cv2
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from scipy.linalg import svd
from scipy.spatial.distance import cdist
import ot
import sklearn.cluster

from .utils import EpipolarDistance, Points_Tools, LineDistance


class ThermalMappingDataset:

    def __init__(self, 
        folder_path: str,
        fig_dir: str = "experiment_outputs/realworlddata"
    ):
        """
        Initialize the calibration object with the specified folder path.

        Inputs:
        - folder_path (str): Path to the folder containing calibration and
            landmark files.
        """
        self.folder_path = folder_path
        self.fig_dir = fig_dir
        os.makedirs(self.fig_dir, exist_ok=True)



    def load_data(self, clusters=None, clustering_algorithm='agglomerative'):
        """
        Load and undistort camera and thermal landmarks from files.
    
        This function loads the intrinsic and extrinsic camera parameters, 
        as well as landmarks from RGB and thermal images. Landmarks are 
        undistorted using the provided calibration data.
    
        Inputs:
        - clusters (int or None): Whether clustering should be applied to reduce the
            number of landmarks (default: None, no clustering).
        - clustering_algorithm (str): Clustering algorithm to use if clustering
            is applied (default: 'agglomerative').
        
        Returns:
        None
        """
        calibration_path = os.path.join(self.folder_path, 'calibration.mat')
        data = scipy.io.loadmat(calibration_path)

        self.K_left = np.array(data['K_left'])
        self.K_right = np.array(data['K_right'])
        self.dist_left = np.array(data['dist_left'])
        self.dist_right = np.array(data['dist_right'])
        self.K_thermal = np.array(data['K_thermal'])
        self.dist_thermal = np.array(data['dist_thermal'])

        self.R_left = np.array(data['R_left'])
        self.R_right = np.array(data['R_right'])
        self.R_thermal = np.array(data['R_thermal'])

        self.t_left = np.array(data['t_left']).ravel()
        self.t_right = np.array(data['t_right']).ravel()
        self.t_thermal = np.array(data['t_thermal']).ravel()

        landmarks_path = os.path.join(self.folder_path, 
                                      'landmarks_mediapipe.mat')
        land = scipy.io.loadmat(landmarks_path)

        self.landmarks_left = cv2.undistortPoints(
            np.array(land['landmarks_left'])[:, :2],
            self.K_left,
            self.dist_left,
            P=self.K_left
        ).reshape(-1, 2)

        self.landmarks_right = cv2.undistortPoints(
            np.array(land['landmarks_right'])[:, :2].reshape(-1, 1, 2),
            self.K_right,
            self.dist_right,
            P=self.K_right
        ).reshape(-1, 2)
        
        if clusters is not None:
            if clustering_algorithm == 'kmeans':
                kmeans = sklearn.cluster.KMeans(n_clusters=clusters, 
                                                init='k-means++')
                kmeans.fit(self.landmarks_left)
                cluster_centers = kmeans.cluster_centers_
            else:
                ac = sklearn.cluster.AgglomerativeClustering(n_clusters=
                                                             clusters)
                ac.fit(self.landmarks_left)
                labels = ac.labels_
                cluster_centers = np.array([
                    self.landmarks_left[labels == i].mean(axis=0)
                    for i in np.unique(labels)
                    if i != -1
                ])
            # Find closest points in dataset
            distances = np.linalg.norm(self.landmarks_left[:, np.newaxis] 
                                       - cluster_centers, axis=2)
            closest_points_index = np.argmin(distances, axis=0)
            self.landmarks_left = self.landmarks_left[closest_points_index]
            self.landmarks_right = self.landmarks_right[closest_points_index]


        thermal_path = os.path.join(self.folder_path, 'thermal_landmarks.mat')
        ther = scipy.io.loadmat(thermal_path)

        self.dense_ther = cv2.undistortPoints(
            np.array(ther['dense_landmarks'])[:, :2].reshape(-1, 1, 2),
            self.K_thermal,
            self.dist_thermal,
            P=self.K_thermal
        ).reshape(-1, 2)

        self.sparse_ther = cv2.undistortPoints(
            np.array(ther['sparse_landmarks'])[:, :2].reshape(-1, 1, 2),
            self.K_thermal,
            self.dist_thermal,
            P=self.K_thermal
        ).reshape(-1, 2)

        self.tfw_ther = cv2.undistortPoints(
            np.array(ther['tfw_landmarks'])[:, :2].reshape(-1, 1, 2),
            self.K_thermal,
            self.dist_thermal,
            P=self.K_thermal
        ).reshape(-1, 2)

        self.thermal_resolution = tuple(ther['thermal_resolution'].ravel())

        self.left_height = 2056
        self.right_height = 1028
        self.left_width = 2464
        self.right_width = 1232
        self.ther_height = self.thermal_resolution[1]
        self.ther_width = self.thermal_resolution[0]
        self.downsample_left = 4
        self.downsample_right = 2
        
        self.R_RGB = self.R_right @ self.R_left.T
        self.t_RGB = self.t_right - self.t_left
        self.F_RGB = EpipolarDistance.generate_F(self.K_left, self.K_right, 
                                                 self.t_RGB, self.R_RGB)
        
        print(f"Left Landmarks:         {self.landmarks_left.shape}")
        print(f"Right Landmarks:        {self.landmarks_right.shape}")
        print(f"Thermal Dense:          {self.dense_ther.shape}")
        print(f"Thermal Sparse:         {self.sparse_ther.shape}")
        print(f"Thermal TFW (5 points): {self.tfw_ther.shape}")

    def _save_fig(self, fig, name: str):
        """Save figure to the configured directory."""
        path = os.path.join(self.fig_dir, name)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)

    def plot_landmarks(self, 
        save: bool = True, 
        output_dir: str = None
    ):
        """
        Plot all landmarks individually, with common axis limits and optional
        background images. Useful for visual inspection and saving 
        publication-quality visualizations.

        Inputs:
        - save (bool): Whether to save the figures instead of displaying them
            (default: False).
        - output_dir (str): Directory where to save the figures if save=True
            (default: "figures").
        """
        if output_dir is None:
            output_dir = self.fig_dir
        os.makedirs(output_dir, exist_ok=True)

        # Stereo coordinates
        x_left = self.downsample_left * self.landmarks_left[:, 0]
        y_left = (self.left_height - self.downsample_left 
                  * self.landmarks_left[:, 1])
        x_right = self.downsample_right * self.landmarks_right[:, 0]
        y_right = (self.right_height - self.downsample_right 
                   * self.landmarks_right[:, 1])

        # Axis limits (shared for stereo)
        x_min = min(x_left.min(), x_right.min())
        x_max = max(x_left.max(), x_right.max())
        y_min = min(y_left.min(), y_right.min())
        y_max = max(y_left.max(), y_right.max())

        def plot_with_options(x, y, color, label, fname=None):
            plt.figure(figsize=(6, 6))
            plt.plot(x, y, 'o', color=color, label=label)
            plt.xlim(x_min, x_max)
            plt.ylim(y_min, y_max)
            plt.axis('equal')
            plt.legend()
            plt.tight_layout()
            if save and fname:
                self._save_fig(plt.gcf(), fname)
            else:
                self._save_fig(plt.gcf(), f"landmarks_{label}.png")

        plot_with_options(x_left, y_left, 'red', 'Left', 'left.png')
        plot_with_options(x_right, y_right, 'blue', 'Right', 'right.png')

        # Thermal coordinates (x inverted)
        x_dense = self.ther_width - self.dense_ther[:, 0]
        y_dense = self.ther_height - self.dense_ther[:, 1]
        x_sparse = self.ther_width - self.sparse_ther[:, 0]
        y_sparse = self.ther_height - self.sparse_ther[:, 1]
        x_tfw = self.ther_width - self.tfw_ther[:, 0]
        y_tfw = self.ther_height - self.tfw_ther[:, 1]

        # Thermal axis limits
        x_min_th, x_max_th = 220, 465
        y_min_th, y_max_th = 45, 300

        def plot_thermal(x, y, color, label, fname=None, style="plot"):
            plt.figure(figsize=(6, 6))
            if style == "scatter":
                plt.scatter(
                    x, y, s=30, color=color, edgecolors='black',
                    linewidths=0.5, label=label
                )
            else:
                plt.plot(x, y, 'o', color=color, label=label)
            plt.xlim(x_min_th, x_max_th)
            plt.ylim(y_min_th, y_max_th)
            plt.axis('equal')
            plt.axis("off")
            plt.tight_layout()
            if save and fname:
                self._save_fig(plt.gcf(), fname)
            else:
                self._save_fig(plt.gcf(), f"landmarks_{label}.png")

        plot_thermal(x_dense, y_dense, 'red', 'Thermal - full',
                     'thermal_dense.png')
        plot_thermal(x_sparse, y_sparse, 'red', 'Thermal - subsampled',
                     'thermal_sparse.png', style="scatter")
        plot_thermal(x_tfw, y_tfw, 'red', 'Thermal - 5 points',
                     'thermal_tfw.png')

        def overlay_on_image(x, y, image_filename, fname=None, 
                             color='red', label=''):
            image_path = os.path.join(self.folder_path, image_filename)
            plt.figure(figsize=(12, 12))
            plt.plot(x, y, 'o', color=color, label=label)
            img = mpimg.imread(image_path)
            plt.imshow(img)
            plt.axis('off')
            target_name = fname or f"overlay_{label}.png"
            self._save_fig(plt.gcf(), target_name)

        # Overlay stereo landmarks
        overlay_on_image(
            self.downsample_left * self.landmarks_left[:, 0],
            self.downsample_left * self.landmarks_left[:, 1],
            "left_debayered_full.png",
            "left_overlay.png",
            color='red',
            label='Left'
        )

        overlay_on_image(
            self.downsample_right * self.landmarks_right[:, 0],
            self.downsample_right * self.landmarks_right[:, 1],
            "right_debayered_full.png",
            "right_overlay.png",
            color='blue',
            label='Right'
        )

        # Overlay all thermal landmarks on thermal image
        thermal_image_path = os.path.join(
            self.folder_path, "thermal_colored.png"
        )
        plt.figure(figsize=(12, 12))
        plt.plot(self.dense_ther[:, 0], self.dense_ther[:, 1],
                 'o', color='blue', label='Thermal - full')
        plt.plot(self.sparse_ther[:, 0], self.sparse_ther[:, 1],
                 'o', color='cyan', label='Thermal - subsampled')
        plt.plot(self.tfw_ther[:, 0], self.tfw_ther[:, 1],
                 'o', color='black', label='Thermal - 5 points')
        plt.legend(fontsize=45)
        img = mpimg.imread(thermal_image_path)
        plt.imshow(img)
        plt.axis('off')
        self._save_fig(plt.gcf(), 'thermal_overlay.png')

        
        
    def compute_fundamental_and_plot_epipolar_RGB(self,
        n_lines: int = 20
    ):
        """
        Compute the fundamental matrix and plot epipolar lines associated with 
        the first N landmarks from the left RGB image, overlaying them on 
        the right RGB.
    
        Inputs:
        - n_lines (int): Number of landmark points used to 
            generate epipolar lines (default: 20).
    
        Returns:
        - None
        """
        x = Points_Tools.add_1_to_points(self.landmarks_left[:n_lines])
        y = self.landmarks_right[:n_lines]
    
        # Compute epipolar lines in the right image corresponding 
        # to x in the left
        L = EpipolarDistance.calcul_epipolar_lines(x, self.F_RGB)
    
        xs = np.linspace(100, 400, 1000)
    
        def compute_epipolar_y(xs_vals, line_coeffs):
            """
            Compute y values of an epipolar line for given x values and line
            coefficients [a, b, c].
            """
            a, b, c = line_coeffs
            return -(a * xs_vals + c) / b
    
        plt.figure(figsize=(7, 7))
        for li in L:
            plt.plot(xs, compute_epipolar_y(xs, li), color='black', alpha=0.8)
    
        plt.plot(y[:, 0], y[:, 1], 'bo', label='Points in right RGB')
        plt.title(
            'Epipolar lines from left RGB and corresponding points\n'
            'on the right RGB. Points may not lie exactly on the lines.'
        )
        plt.axis('equal')
        plt.legend()
        self._save_fig(plt.gcf(), "epipolar_lines_rgb.png")

        
    def _reconstruct_3d_from_ot_plan(self,
        x: np.ndarray,
        y: np.ndarray,
        pi: np.ndarray,
        eta: float,
        K_left: np.ndarray,
        R_left: np.ndarray,
        t_left: np.ndarray,
        K_right: np.ndarray,
        R_right: np.ndarray,
        t_right: np.ndarray,
        title: str = '3D reconstruction',
        elev: int = 30,
        azim: int = 45,
        equal: bool = False,
        plot: bool = False
    ):
        """
        Reconstruct 3D points from optimal transport plan between two 
        image sets using camera intrinsic and extrinsic parameters, 
        with optional 3D plotting.
    
        Inputs:
        - x (np.ndarray): Nx2 array of points in the left image.
        - y (np.ndarray): Mx2 array of points in the right image.
        - pi (np.ndarray): NxM optimal transport plan matrix.
        - eta (float): Threshold scaling parameter to filter matched points.
        - K_left (np.ndarray): 3x3 intrinsic camera matrix for the left camera.
        - R_left (np.ndarray): 3x3 rotation matrix for the left camera.
        - t_left (np.ndarray): 3x1 translation vector for the left camera.
        - K_right (np.ndarray): 3x3 intrinsic camera matrix for the 
            right camera.
        - R_right (np.ndarray): 3x3 rotation matrix for the right camera.
        - t_right (np.ndarray): 3x1 translation vector for the right camera.
        - title (str): Title for the 3D plot (default: '3D reconstruction').
        - elev (int): Elevation angle for 3D plot view (default: 30).
        - azim (int): Azimuth angle for 3D plot view (default: 45).
        - equal (bool): Whether to set equal aspect ratio on 3D plot 
            (default: False).
        - plot (bool): Whether to display a 3D scatter plot of reconstructed 
            points (default: False).
    
        Returns:
        - np.ndarray: Array of reconstructed 3D points of 
            shape (num_matches, 3).
        """
        # Step 1: Extract matched pairs
        N, M = pi.shape
        threshold = eta / max(N, M)
        matched_indices = np.argwhere(pi > threshold)
        x_matched = x[matched_indices[:, 0]]
        y_matched = y[matched_indices[:, 1]]
    
        # Step 2: Triangulation matrices
        t_left = t_left.reshape(-1, 1)
        t_right = t_right.reshape(-1, 1)
        P_left = K_left @ np.hstack((R_left, t_left))
        P_right = K_right @ np.hstack((R_right, t_right))
    
        points_3d = []
        for i in range(x_matched.shape[0]):
            A = np.array([
                x_matched[i, 0] * P_left[2, :] - P_left[0, :],
                x_matched[i, 1] * P_left[2, :] - P_left[1, :],
                y_matched[i, 0] * P_right[2, :] - P_right[0, :],
                y_matched[i, 1] * P_right[2, :] - P_right[1, :]
            ])
            _, _, V = svd(A)
            Xh = V[-1]
            X = Xh[:3] / Xh[3]
            points_3d.append(X)
    
        points_3d = np.array(points_3d)
    
        if plot:
            # Step 3: 3D Plot
            #plt.ion()
            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(points_3d[:, 0], points_3d[:, 2], points_3d[:, 1], 
                       c='blue', s=2)
            ax.set_xlabel('X axis', fontsize=12)
            ax.set_ylabel('Z axis', fontsize=12)
            ax.set_zlabel('Y axis', fontsize=12)
            ax.set_title(title, fontsize=14)
            ax.view_init(elev=elev, azim=azim)
            if equal:
                ax.set_box_aspect([1, 1, 1])  # Equal aspect ratio
            self._save_fig(fig, f"reconstruction_{title.replace(' ', '_')}.png")

        return points_3d

        
    def plot_3D_RGB(self,
        eta: float = 0.35,
        z_min: float = 1550.,
        z_max: float = 1750.,
        lamb_penal: float = 100.,
        bins: int = 100
    ):
        """
        Compare 3D reconstruction via identity (ground truth) and OT plan 
        (GRGB), then plots histograms of Z coordinate distributions.
    
        Inputs:
        - eta (float): Filtering threshold for matches (low values of pi 
            removed).
        - z_min (float): Minimum depth bound for cost matrix computation.
        - z_max (float): Maximum depth bound for cost matrix computation.
        - lamb_penal (float): Regularization weight for cost calculation.
        - bins (int): Number of bins for the depth histograms.
    
        Returns:
        - None: Displays plots directly.
        """
        # 1. Prepare distributions a and b (uniform)
        N_left = len(self.landmarks_left)
        N_right = len(self.landmarks_right)
        N = max(N_left, N_right)
        a = np.ones(N_left) / N
        b = np.ones(N_right) / N
    
        # 2. Ground truth projection (identity transport plan)
        pi_gt = np.eye(N_left, N_right)
        x = Points_Tools.add_1_to_points(self.landmarks_left)
        y = Points_Tools.add_1_to_points(self.landmarks_right)
    
        points_3d_gt = self._reconstruct_3d_from_ot_plan(
            x, y, pi_gt, eta=0.5,
            K_left=self.K_left, R_left=self.R_left, t_left=self.t_left,
            K_right=self.K_right, R_right=self.R_right, t_right=self.t_right,
            title='Ground Truth 3D Reconstruction', equal=False, plot=True
        )
    
        # 3. Compute OT plan GRGB with corrected z-cost matrix
        Cz = LineDistance.cost_matrix_lines_corrected_z(
            x, y, self.K_left, self.K_right,
            self.R_left, self.R_right,
            self.t_left, self.t_right,
            z_min=z_min, z_max=z_max, lamb_penal=lamb_penal
        )
        GRGB = ot.emd(a, b, Cz)
    
        # 4. 3D reconstruction using OT plan GRGB
        points_3d = self._reconstruct_3d_from_ot_plan(
            x, y, GRGB, eta=eta,
            K_left=self.K_left, R_left=self.R_left, t_left=self.t_left,
            K_right=self.K_right, R_right=self.R_right, t_right=self.t_right,
            title='Reconstruction via OT plan', equal=False, plot=True
        )
    
        # 5. Compare histograms of depth (Z coordinate)
        z_values = points_3d[:, 2]
        z_values_gt = points_3d_gt[:, 2]
    
        counts1, bin_edges = np.histogram(z_values, bins=bins)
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
        plt.title('Comparison of Z Histograms (3rd coordinate)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        self._save_fig(plt.gcf(), "z_histograms_rgb.png")

        
    def compute_thermal_projection(self, z_min=1550., z_max=1750.,
        mode: str = 'dense'
    ):
        """
        Compute 3D projections using optimal transport between landmarks_left 
        and thermal landmarks, depending on the selected thermal data mode.
    
        Inputs:
        - mode (str): Type of thermal data to use. One of 'dense', 'sparse', 
            or 'tfw'.
    
        Returns:
        - None: Displays a plot showing the projection and matching between 
        ground truth and thermal points.
        """
        assert mode in ['dense', 'sparse', 'tfw'], (
            "Mode must be one of 'dense', 'sparse', or 'tfw'.")
    
        # Select thermal data and partial mass parameter based on mode
        if mode == 'dense':
            y = self.dense_ther
            m = 1.001
            partial_mass = len(self.landmarks_left) / (m * len(y))
        elif mode == 'sparse':
            y = self.sparse_ther
            m = 1.001
            partial_mass = len(y) / (len(self.landmarks_left) * m)
        else:  # 'tfw'
            y = self.tfw_ther
            m = 1.01
            partial_mass = len(y) / (len(self.landmarks_left) * m)
    
        # Use all landmarks on left side (can be adjusted if needed)
        landmarks_left_c = self.landmarks_left[::1]
    
        N_left = len(landmarks_left_c)
        N_right = len(y)
        N = max(N_left, N_right)
    
        # Uniform distributions normalized by max size
        a = np.ones(N_left) / N
        b = np.ones(N_right) / N
    
        # Homogeneous coordinates for landmarks and thermal points
        x = Points_Tools.add_1_to_points(landmarks_left_c)
        y_1 = Points_Tools.add_1_to_points(y)
    
        # Compute cost matrix for OT with corrected z-distance
        Cc = LineDistance.cost_matrix_lines_corrected_z(
            x, y_1,
            self.K_left, self.K_thermal,
            self.R_left, self.R_thermal,
            self.t_left, self.t_thermal,
            z_min=z_min, z_max=z_max, lamb_penal=1000.
        )
    
        # Compute partial Wasserstein transport plan
        Gther = ot.partial.partial_wasserstein(a, b, Cc, partial_mass)
    
        # Transformation matrix for thermal camera (rotation + translation)
        RT_ther = Points_Tools.matrix_rot_t(self.R_thermal, self.t_thermal)
    
        # Compute ground truth 3D reconstruction using identity transport plan
        pi_gt = np.eye(self.landmarks_left.shape[0])
        points_3d_gt = self._reconstruct_3d_from_ot_plan(
            Points_Tools.add_1_to_points(self.landmarks_left),
            Points_Tools.add_1_to_points(self.landmarks_right),
            pi_gt, eta=0.5,
            K_left=self.K_left, R_left=self.R_left, t_left=self.t_left,
            K_right=self.K_right, R_right=self.R_right, t_right=self.t_right,
            title='Ground Truth 3D Reconstruction', equal=False
        )
    
        points_3d_gt_homog = Points_Tools.add_1_to_points(points_3d_gt)
    
        # Project ground truth 3D points onto thermal camera plane
        ther_2d_gt = Points_Tools.project_points(points_3d_gt_homog, 
                                                 self.K_thermal, RT_ther)
    
        # Clean transport plan by keeping only strong matches (threshold alpha)
        alpha = 0.5 / N
        G_clean = np.zeros_like(Gther)
    
        col_max = np.max(Gther, axis=0)
        col_argmax = np.argmax(Gther, axis=0)
    
        n_match = 0
        for j in range(Gther.shape[1]):
            if col_max[j] > alpha:
                i = col_argmax[j]
                G_clean[i, j] = 1
                n_match += 1
    
        # Prepare 2D points for plotting with y-axis flipped
        ther_2d_gt_2 = ther_2d_gt[:, :2].copy()
        ther_2d_gt_2[:, 1] = -ther_2d_gt_2[:, 1]
        y_2d = y_1[:, :2].copy()
        y_2d[:, 1] = -y_2d[:, 1]
    
        # Plot ground truth projection, thermal points and matching links
        plt.figure(figsize=(6, 6))
        indices = np.argwhere(G_clean != 0)
    
        plt.plot(ther_2d_gt[:, 0], -ther_2d_gt[:, 1], 'bo')
                 #label='Projected GT')
        plt.plot(y_1[:, 0], -y_1[:, 1], 'ro') 
                 #label=f'{mode.capitalize()} thermal points')
    
        for i, j in indices:
            pt1 = ther_2d_gt_2[i]
            pt2 = y_2d[j]
            plt.plot([pt1[0], pt2[0]], [pt1[1], pt2[1]], color='cyan', 
                     linewidth=3)
    
        plt.legend(fontsize=12)
        plt.axis('off')
        #plt.title(f'Projection and matching: {mode}. {n_match}'
        #          'matches are plotted.')
        self._save_fig(plt.gcf(), f"thermal_projection_{mode}.png")
        
    def plot_thermal_matching_performance(self,  z_min=1550., z_max=1750.,
        mode: str = 'dense'
    ):
        """
        Plot mean and median matching distances for varying matching ratios,
        using optimal transport between landmarks_left and thermal points.
    
        Inputs:
        - mode (str): Type of thermal data to use. One of 'dense', 
            'sparse', or 'tfw'.
    
        Returns:
        - None: Displays a plot showing mean and median matching distances
          for different matching ratios.
        """
        assert mode in ['dense', 'sparse', 'tfw'], (
            "Mode must be one of 'dense', 'sparse', or 'tfw'."
        )
    
        if mode == 'dense':
            y = self.dense_ther
            m_list = np.round(np.arange(1.01, 8.1, 0.15), 2)
            get_partial_mass = (lambda m: len(self.landmarks_left)/(m*len(y)))
        elif mode == 'sparse':
            y = self.sparse_ther
            m_list = np.round(np.arange(1.01, 8.1, 0.15), 2)
            get_partial_mass = lambda m: len(y)/(m * len(self.landmarks_left))
        else:  # 'tfw'
            y = self.tfw_ther
            m_list = np.round(np.arange(1.01, 2.5, 0.1), 2)
            get_partial_mass = lambda m: len(y)/(m * len(self.landmarks_left))
    
        x = Points_Tools.add_1_to_points(self.landmarks_left)
        y_homog = Points_Tools.add_1_to_points(y)
    
        n_left, n_right = len(x), len(y)
        n = max(n_left, n_right)
    
        a = np.ones(n_left) / n
        b = np.ones(n_right) / n
    
        Cc = LineDistance.cost_matrix_lines_corrected_z(
            x, y_homog,
            self.K_left, self.K_thermal,
            self.R_left, self.R_thermal,
            self.t_left, self.t_thermal,
            z_min=z_min, z_max=z_max, lamb_penal=1000.
        )
    
        RT_ther = Points_Tools.matrix_rot_t(self.R_thermal, self.t_thermal)
    
        # Projection des points 3D GT dans le plan thermique
        pi_gt = np.eye(self.landmarks_left.shape[0])
        points_3d_gt = self._reconstruct_3d_from_ot_plan(
            Points_Tools.add_1_to_points(self.landmarks_left),
            Points_Tools.add_1_to_points(self.landmarks_right),
            pi_gt,
            eta=0.5,
            K_left=self.K_left, R_left=self.R_left, t_left=self.t_left,
            K_right=self.K_right, R_right=self.R_right, t_right=self.t_right,
            title='', equal=False
        )
        points_3d_gt_homog = Points_Tools.add_1_to_points(points_3d_gt)
        ther_2d_gt = Points_Tools.project_points(points_3d_gt_homog, 
                                                 self.K_thermal, RT_ther)
        ther_2d_gt = ther_2d_gt[:, :2]
    
        # Distance matrices
        y_2d = y_homog[:, :2]
        dist_matrix = cdist(ther_2d_gt, y_2d)
    
        mean_distances = []
        median_distances = []
        matched_counts = []
    
        for m in m_list:
            partial_mass = get_partial_mass(m)
            Gther = ot.partial.partial_wasserstein(a, b, Cc, partial_mass)
    
            # Clean the transport plan
            alpha = 0.5 / n
            G_clean = np.zeros_like(Gther)
            col_max = np.max(Gther, axis=0)
            col_argmax = np.argmax(Gther, axis=0)
            n_match = 0
            for j in range(Gther.shape[1]):
                if col_max[j] > alpha:
                    i = col_argmax[j]
                    G_clean[i, j] = 1
                    n_match += 1
    
            if n_match == 0:
                mean_distances.append(np.nan)
                median_distances.append(np.nan)
                matched_counts.append(0)
                continue
    
            # Compute matched distances
            weighted_distances = dist_matrix * G_clean
            matched_dists = weighted_distances[weighted_distances > 0]
    
            mean_dist = np.mean(matched_dists)
            median_dist = np.median(matched_dists)
    
            mean_distances.append(mean_dist)
            median_distances.append(median_dist)
            matched_counts.append(n_match)
    
        # Plotting
        plt.figure(figsize=(10, 5))
        plt.plot(matched_counts, mean_distances, 'o-', 
                 label='Mean distance')
        plt.plot(matched_counts, median_distances, 's-', 
                 label='Median distance')
        plt.xlabel('Number of matched points', fontsize=14)
        plt.ylabel('Distance (pixels)', fontsize=14)
        plt.title(f'Matching performance: {mode}', fontsize=15)
        plt.legend(fontsize=12)
        plt.grid(True)
        plt.tight_layout()
        self._save_fig(plt.gcf(), f"thermal_matching_performance_{mode}.png")
    
        print(f'Median for the maximal number of matches with {mode}'
              f' landmarks: {median_distances[0]}')
        print(f'Mean for the maximal number of matches with {mode}'
              f' landmarks: {mean_distances[0]}')
