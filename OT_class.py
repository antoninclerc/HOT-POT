import numpy as np
from numpy.linalg import svd

import scipy.io

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import ot

from scipy.stats import norm

import open3d as o3d

SEED = 123

class Points_Tools:
    @staticmethod
    def add_1_to_points(
        points: np.ndarray
    ):
        """
        Convert points to homogeneous coordinates by appending 1.

        Input:
        - points (np.ndarray): Array of shape (N, d), typically d=2 or 3.

        Returns:
        - points_h (np.ndarray): Points in homogeneous coordinates (N, d+1).
        """
        n = len(points)
        ones = np.ones((n, 1))
        return np.hstack((points, ones))

    @staticmethod
    def remove_1_from_points(
        points: np.ndarray
    ):
        """
        Remove the homogeneous coordinate from points.

        Input:
        - points (np.ndarray): Homogeneous points (N, d+1).

        Returns:
        - points_cartesian (np.ndarray): 
             Points in Cartesian coordinates (N, d).
        """
        return points[:, :-1]

    @staticmethod
    def matrix_rot_t(
        R: np.ndarray,
        t: np.ndarray
    ):
        """
        Create a rotation-translation matrix [R | t].

        Inputs:
        - R (np.ndarray): Rotation matrix (3x3).
        - t (np.ndarray): Translation vector (3,).

        Returns:
        - RT (np.ndarray): Matrix (3x4).
        """
        return np.hstack((R, t.reshape(-1, 1)))

    @staticmethod
    def translation_matrix(
        t: np.ndarray
    ):
        """
        Create a skew-symmetric matrix from a translation 
        vector for cross product.

        Input:
        - t (np.ndarray): Translation vector (3,).

        Returns:
        - T_M (np.ndarray): Skew-symmetric matrix (3x3).
        """
        tx, ty, tz = t
        return np.array([
            [0, -tz, ty],
            [tz, 0, -tx],
            [-ty, tx, 0]
        ])

    @staticmethod
    def perm_matrix(
        Pi: np.ndarray,
        eta: float = 0.5
    ):
        """
        Create a permutation matrix from a transport plan Pi with thresholding.

        Inputs:
        - Pi (np.ndarray): Transport plan matrix (N, M).
        - eta (float): Threshold parameter.

        Returns:
        - P (np.ndarray): Permutation matrix with entries 0 or 1.
        """
        N, M = Pi.shape
        threshold = eta / max(N, M)
        P = np.zeros_like(Pi)

        for i in range(N):
            j_max = np.argmax(Pi[i])
            if Pi[i, j_max] > threshold:
                P[i, j_max] = 1
        return P

    @staticmethod
    def points_faces(
        left_type: str,
        right_type: str
    ):
        """
        Define index ranges corresponding to different face partitions
        depending on left/right types.

        Inputs:
        - left_type (str): 'sub' or 'dense' for left points.
        - right_type (str): 'sub' or 'dense' for right points.

        Returns:
        - faces_left (list of range): Index partitions for left faces.
        - faces_right (list of range): Index partitions for right faces.
        """
        if left_type == 'sub':
            N_left = 260
        elif left_type == 'dense':
            N_left = 1872

        if right_type == 'sub':
            N_right = 260
        elif right_type == 'dense':
            N_right = 1872

        faces_left = [
            range(N_left // 4),
            range(N_left // 4, N_left // 2),
            range(N_left // 2, 3 * N_left // 4),
            range(3 * N_left // 4, N_left),
        ]

        faces_right = [
            range(N_right // 4),
            range(N_right // 4, N_right // 2),
            range(N_right // 2, 3 * N_right // 4),
            range(3 * N_right // 4, N_right),
        ]
        return faces_left, faces_right

    @staticmethod
    def project_points(
        points: np.ndarray,
        K: np.ndarray,
        RT: np.ndarray
    ):
        """
        Project 3D points into 2D image plane using camera matrices.

        Inputs:
        - points (np.ndarray): Points in homogeneous coordinates (N, 4 or 3).
        - K (np.ndarray): Camera intrinsic matrix (3x3).
        - RT (np.ndarray): Camera extrinsic matrix [R|t] (3x4).

        Returns:
        - points_cam (np.ndarray): Projected points in homogeneous 
            image coordinates normalized (N, 3).
        """
        points_cam = (K @ (RT @ points.T)).T
        return points_cam / points_cam[:, 2].reshape(-1, 1)

    @staticmethod
    def rotation_matrix(
        thetax: float,
        thetay: float,
        thetaz: float
    ):
        """
        Calcule la matrice de rotation 3D correspondant aux angles donnés
        autour des axes X, Y et Z (en radians).

        Ordre des rotations : Z → Y → X (R = Rx @ Ry @ Rz)
        """
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(thetax), -np.sin(thetax)],
            [0, np.sin(thetax),  np.cos(thetax)]
        ])

        Ry = np.array([
            [ np.cos(thetay), 0, np.sin(thetay)],
            [0, 1, 0],
            [-np.sin(thetay), 0, np.cos(thetay)]
        ])

        Rz = np.array([
            [np.cos(thetaz), -np.sin(thetaz), 0],
            [np.sin(thetaz),  np.cos(thetaz), 0],
            [0, 0, 1]
        ])

        R = Rx @ Ry @ Rz
        return R


class SynthFaces:
    def __init__(
        self, 
        benchmark_path: str, 
        ground_truth_path: str, 
        img_height: int = 1080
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
    
    def plot_data(self):
        """
        Plots 3D ground truth landmarks for each face.
    
        Displays both the original and the subsampled 3D Landmarks,
        with points color-coded per face in a 3D scatter plot.
        """
        # 3D original ground truth
        print("\n== 3D Landmarks ==")
        print("Shape of original 3D Landmarks:", self.orig3d_gt.shape)
        print("Shape of subsampled 3D Landmarks:", self.sub3d_gt.shape)
    
        plt.figure(figsize=(10, 10))
        ax = plt.axes(projection='3d')
        for i in range(self.orig3d_gt.shape[0]):
            ax.scatter3D(
                self.orig3d_gt[i, :, 0],
                self.orig3d_gt[i, :, 2],
                self.orig3d_gt[i, :, 1],
                label=f'Face {i + 1}'
            )
        ax.set_xlabel('X')
        ax.set_ylabel('Z')
        ax.set_zlabel('Y')
        ax.set_title('Original 3D Landmarks')
        ax.legend()
        plt.show()
    
        # 3D subsampled ground truth
        plt.figure(figsize=(10, 10))
        ax = plt.axes(projection='3d')
        for i in range(self.sub3d_gt.shape[0]):
            ax.scatter3D(
                self.sub3d_gt[i, :, 0],
                self.sub3d_gt[i, :, 2],
                self.sub3d_gt[i, :, 1],
                label=f'Face {i + 1}'
            )
        ax.set_xlabel('X')
        ax.set_ylabel('Z')
        ax.set_zlabel('Y')
        ax.set_title('Subsampled 3D Landmarks')
        ax.legend()
        plt.show()
        
    def plot_2d_projections(self):
        """
        Plots 2D projected landmarks from both the benchmark 
        and ground truth datasets.
    
        Includes:
        - Original and subsampled 2D landmarks from left and right views
        - Per-face 2D landmarks for both views (original and subsampled)
        """
        # 2D original points
        plt.figure(figsize=(10, 10))
        plt.plot(*self.orig2d_l_b.T, 'ro', label='Original Left View')
        plt.plot(*self.orig2d_r_b.T, 'bo', label='Original Right View')
        plt.legend()
        plt.title('Projected Original 2D Landmarks')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.grid(True)
        plt.show()
        
        # 2D subsampled points
        plt.figure(figsize=(10, 10))
        plt.plot(*self.sub2d_l_b.T, 'ro', label='Subsampled Left View')
        plt.plot(*self.sub2d_r_b.T, 'bo', label='Subsampled Right View')
        plt.legend()
        plt.title('Projected Subsampled 2D Landmarks')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.grid(True)
        plt.show()
        
        # Face-based 2D points
        nb_faces = self.orig2d_l_face.shape[0]
        print("\n== 2D Faces ==")
        print("Number of faces:", nb_faces)
        print("Shape of original 2D face Landmarks:", 
              self.orig2d_l_face.shape)
        print("Shape of subsampled 2D face Landmarks:", 
              self.sub2d_l_face.shape)
        
        plt.figure(figsize=(12, 12))
        for face in range(nb_faces):
            plt.subplot(2, 2, face + 1)
            plt.plot(*self.orig2d_l_face[face].T, 'ro', 
                     label='Original Left')
            plt.plot(*self.orig2d_r_face[face].T, 'bo', 
                     label='Original Right')
            plt.plot(*self.sub2d_l_face[face].T, 'k+', 
                     label='Subsampled Left')
            plt.plot(*self.sub2d_r_face[face].T, 'k+', 
                     label='Subsampled Right')
            plt.title(f'Face {face + 1} – 2D Landmarks')
            plt.xlabel('X')
            plt.ylabel('Y')
            plt.legend()
            plt.grid(True)
        plt.tight_layout()
        plt.show()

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
        x_h = Points_Tools.add_1_to_points(x)  # Convert to homogeneous coordinates [N, 3]
    
        # Compute epipolar lines using the fundamental matrix F
        L = EpipolarDistance.calcul_epipolar_lines(x_h, self.F)  # [N, 3] array of [a, b, c] coefficients
    
        xs = np.linspace(700, 1100, 1000)
    
        def compute_epipolar_y(xs, line):
            """Returns y values of an epipolar line given x 
            values and line coefficients [a, b, c]."""
            a, b, c = line
            return -(a * xs + c) / b
    
        # Select a subset of lines to display
        L_subset = L[:n_lines]
    
        plt.figure(figsize=(12, 12))
        
        # Plot epipolar lines
        for li in L_subset:
            plt.plot(xs, compute_epipolar_y(xs, li), color='black', 
                     linewidth=1, alpha=0.6)
    
        # Plot corresponding right-view subsampled points for face 1 and face 3
        plt.plot(
            self.sub2d_r_face[0, :n_lines, 0], 
            self.sub2d_r_face[0, :n_lines, 1],
            'ro', label='Subsampled Right View – Face 1'
        )
        plt.plot(
            self.sub2d_r_face[2, :n_lines, 0], 
            self.sub2d_r_face[2, :n_lines, 1],
            'bo', label='Subsampled Right View – Face 3'
        )
        
        plt.title("""Epipolar Lines from Left Subsampled Points with Right View Points from Faces 1 & 3""")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.grid(True)
        plt.legend()
        plt.show()

        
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
            - 'CorrectedLine': same as 'Line' but with reprojection correction.
    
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
            - 'CorrectedLine': line distances with reprojection correction.
    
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
            Options are 'Epipolar' (default), 'Line', or 'CorrectedLine'.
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
            plt.figure(figsize=(12, 5))
    
            plt.subplot(1, 2, 1)
            plt.imshow(C, cmap='viridis')
            plt.title('Cost matrix')
            plt.colorbar()
    
            plt.subplot(1, 2, 2)
            plt.imshow(G, cmap='plasma')
            plt.title('Optimal transport plan')
            plt.colorbar()
    
            plt.tight_layout()
            plt.show()
    
        if error:
            nb_error = sum(1 for i in range(N) if G[i, i] == 0)
            print("OT matching - EMD algorithm")
            print(f"\nDistance : {method} with {data} Landmarks :")
            print(f"Number of errors : {nb_error}")
            print(f"Error rate = {nb_error / N:.2f}")
    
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
          'Epipolar' (default), 'Line', or 'CorrectedLine'.
    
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
    
            plt.figure(figsize=(12, 5))
    
            plt.subplot(1, 2, 1)
            plt.imshow(C, cmap='viridis')
            plt.title(f"Cost matrix for OT between points of Face {face + 1}")
            plt.colorbar()
    
            plt.subplot(1, 2, 2)
            plt.imshow(G, cmap='plasma')
            plt.title(
                f"Optimal transport plan between points of Face {face + 1}")
            plt.colorbar()
    
            plt.tight_layout()
            plt.show()
    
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
          'Epipolar' (default), 'Line', or 'CorrectedLine'.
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
            plt.figure(figsize=(12, 5))
    
            plt.subplot(1, 2, 1)
            plt.imshow(C, cmap='viridis')
            plt.title('Cost matrix')
            plt.colorbar()
    
            plt.subplot(1, 2, 2)
            plt.imshow(G, cmap='plasma')
            plt.title('Optimal transport plan for the naive matching')
            plt.colorbar()
    
            plt.tight_layout()
            plt.show()
    
        if error:
            nb_error = sum(1 for i in range(mini) if G[i, i] == 0)
            print("Naive matching")
            print(f"\nDistance : {method} with {data} Landmarks :")
            print(f"Number of errors : {nb_error}")
            print(f"Error rate = {nb_error / mini:.2f}")
    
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
        plt.show()
    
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
                                  method,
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
        - Pi (np.ndarray): Optimal transport plan matrix.
        - reg (tuple): Selected regularization parameters (lamb_pts, lamb_obj).
        - err (float or None): Error relative to the reference solution, 
            or None if not applicable.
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

    
        if solution is not None:
            Pi, reg, err = hot.HOT(method, 
                                   lamb_pts, 
                                   lamb_obj, 
                                   lamb_pts_values, 
                                   lamb_obj_values, 
                                   solution)
            return Pi, reg, err
        else:
            Pi, reg, _ = hot.HOT(method, 
                                 lamb_pts, 
                                 lamb_obj, 
                                 lamb_pts_values, 
                                 lamb_obj_values, 
                                 solution)
            return Pi, reg, None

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
            ('Epipolar', 'Line', or 'CorrectedLine').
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
   
class EpipolarDistance:
    @staticmethod
    def cost_matrix(
        x: np.ndarray, 
        y: np.ndarray, 
        F: np.ndarray
    ):
        """
        Compute the epipolar cost matrix between two sets of points given 
        the fundamental matrix.

        Parameters
        ----------
        x : np.ndarray
            Points from the first image, shape (N, 3) in homogeneous 
            coordinates.
        y : np.ndarray
            Points from the second image, shape (M, 3) in homogeneous 
            coordinates.
        F : np.ndarray
            Fundamental matrix, shape (3, 3).

        Returns
        -------
        np.ndarray
            Cost matrix of shape (N, M), epipolar distances between points.
        """
        x = np.asarray(x)
        y = np.asarray(y)
        L = x @ F.T
        num = np.abs(L @ y.T)
        denom = np.linalg.norm(L[:, :2], axis=1).reshape(-1, 1)
        C = num / denom
        return C

    @staticmethod
    def generate_F(
        K1: np.ndarray, 
        K2: np.ndarray, 
        t: np.ndarray, 
        R: np.ndarray
    ):
        """
        Generate the fundamental matrix F from intrinsic 
        and extrinsic parameters.

        Parameters
        ----------
        K1 : np.ndarray
            Intrinsic matrix of camera 1 (3x3).
        K2 : np.ndarray
            Intrinsic matrix of camera 2 (3x3).
        t : np.ndarray
            Translation vector from camera 1 to camera 2 (3,).
        R : np.ndarray
            Rotation matrix from camera 1 to camera 2 (3x3).

        Returns
        -------
        np.ndarray
            Fundamental matrix (3x3).
        """
        T_M = Points_Tools.translation_matrix(t)
        K1_inv = np.linalg.inv(K1)
        K2_inv = np.linalg.inv(K2)
        F = K2_inv.T @ T_M @ R @ K1_inv
        return F
    
    @staticmethod
    def calcul_epipolar_lines(
        x: np.ndarray, 
        F: np.ndarray
    ):
        """
        Calculate epipolar lines corresponding to points x 
        using fundamental matrix F.

        Parameters
        ----------
        x : np.ndarray
            Points in homogeneous coordinates (N, 3).
        F : np.ndarray
            Fundamental matrix (3x3).

        Returns
        -------
        List[np.ndarray]
            List of epipolar lines for each point.
        """
        L = [F @ xi for xi in x]
        return L

class LineDistance:
    @staticmethod
    def changement_repere_point(
        x: np.ndarray,
        t: np.ndarray,
        R: np.ndarray
    ):
        """
        Change the coordinate system of a point by translating and rotating it.

        Inputs:
        - x: ndarray of shape (..., 3), points in original coordinates
        - t: ndarray of shape (3,), translation vector
        - R: ndarray of shape (3, 3), rotation matrix

        Returns:
        - ndarray of shape (..., 3), points in the new coordinate system
        """
        return (x - t) @ R

    @staticmethod
    def changement_repere_vecteurdirecteur(
        v: np.ndarray,
        R: np.ndarray
    ):
        """
        Change the coordinate system of a direction vector by rotating it.

        Inputs:
        - v: ndarray of shape (..., 3), vectors in original coordinates
        - R: ndarray of shape (3, 3), rotation matrix

        Returns:
        - ndarray of shape (..., 3), vectors in the new coordinate system
        """
        return v @ R

    @staticmethod
    def vecteur_point(
        x: np.ndarray,
        K: np.ndarray
    ):
        """
        Convert image points to normalized camera coordinates by applying 
        inverse intrinsic matrix.

        Inputs:
        - x: ndarray of shape (..., 3), homogeneous image points
        - K: ndarray of shape (3, 3), camera intrinsic matrix

        Returns:
        - ndarray of shape (..., 3), normalized direction vectors in 
            camera coordinates
        """
        K_inv = np.linalg.inv(K)
        return x @ K_inv.T

    @staticmethod
    def cost_matrix_lines(
        x1: np.ndarray,
        x2: np.ndarray,
        K1: np.ndarray,
        K2: np.ndarray,
        R1: np.ndarray,
        R2: np.ndarray,
        t1: np.ndarray,
        t2: np.ndarray
    ):
        """
        Compute cost matrix between two sets of image points represented as 
        lines, measuring the epipolar line distances in global coordinates.

        Inputs:
        - x1: ndarray of shape (N, 3), homogeneous points from first image
        - x2: ndarray of shape (M, 3), homogeneous points from second image
        - K1: ndarray of shape (3, 3), intrinsic matrix of first camera
        - K2: ndarray of shape (3, 3), intrinsic matrix of second camera
        - R1: ndarray of shape (3, 3), rotation matrix of first camera
        - R2: ndarray of shape (3, 3), rotation matrix of second camera
        - t1: ndarray of shape (3,), translation vector of first camera
        - t2: ndarray of shape (3,), translation vector of second camera

        Returns:
        - ndarray of shape (N, M), matrix of distances between epipolar lines
        """
        x1 = np.asarray(x1)
        x2 = np.asarray(x2)
        N = x1.shape[0]
        M = x2.shape[0]

        l1_cam = LineDistance.vecteur_point(x1, K1)
        l2_cam = LineDistance.vecteur_point(x2, K2)

        l1_g = LineDistance.changement_repere_vecteurdirecteur(l1_cam, R1)
        l2_g = LineDistance.changement_repere_vecteurdirecteur(l2_cam, R2)

        zero = np.zeros((1, 3))
        x1_g = LineDistance.changement_repere_point(np.tile(zero, 
                                                            (N, 1)), 
                                                            t1, R1)
        x2_g = LineDistance.changement_repere_point(np.tile(zero, 
                                                            (M, 1)), 
                                                            t2, R2)

        C = np.zeros((N, M))
        for i in range(N):
            xi = x1_g[i]
            li = l1_g[i]
            x_diff = x2_g - xi  # (M, 3)
            n = np.cross(np.tile(li, (M, 1)), l2_g)  # (M, 3)
            num = np.abs(np.sum(n * x_diff, axis=1))  # (M,)
            denom = np.linalg.norm(n, axis=1) + 1e-12
            C[i, :] = num / denom

        return C

    @staticmethod
    def cost_matrix_lines_corrected(
        x1: np.ndarray,
        x2: np.ndarray,
        K1: np.ndarray,
        K2: np.ndarray,
        R1: np.ndarray,
        R2: np.ndarray,
        t1: np.ndarray,
        t2: np.ndarray
    ):
        """
        Compute a corrected cost matrix between two sets of 
        image points represented as lines, accounting for visibility 
        and correcting naive distance calculations.

        Inputs:
        - x1: ndarray of shape (N, 3), homogeneous points from first image
        - x2: ndarray of shape (M, 3), homogeneous points from second image
        - K1: ndarray of shape (3, 3), intrinsic matrix of first camera
        - K2: ndarray of shape (3, 3), intrinsic matrix of second camera
        - R1: ndarray of shape (3, 3), rotation matrix of first camera
        - R2: ndarray of shape (3, 3), rotation matrix of second camera
        - t1: ndarray of shape (3,), translation vector of first camera
        - t2: ndarray of shape (3,), translation vector of second camera

        Returns:
        - ndarray of shape (N, M), corrected matrix of distances 
            between epipolar lines
        """
        x1 = np.asarray(x1)
        x2 = np.asarray(x2)
        N = x1.shape[0]
        M = x2.shape[0]
        C = np.zeros((N, M))

        l2_cam = LineDistance.vecteur_point(x2, K2)
        l2_g = LineDistance.changement_repere_vecteurdirecteur(l2_cam, R2)
        zero = np.zeros((M, 3))
        x2_g = LineDistance.changement_repere_point(zero, t2, R2)

        for i in range(N):
            l1_cam = LineDistance.vecteur_point(x1[i], K1)
            l1_g = LineDistance.changement_repere_vecteurdirecteur(l1_cam, R1)
            x1_g = LineDistance.changement_repere_point(np.zeros(3), t1, R1)

            l1_tile = np.tile(l1_g, (M, 1))
            x1_tile = np.tile(x1_g, (M, 1))

            n = np.cross(l1_tile, l2_g)
            n1 = np.cross(n, l2_g)
            n2 = np.cross(n, l1_tile)
            x = x2_g - x1_tile

            c1 = np.sum(x * n1, axis=1)/(np.sum(l1_tile * n1, axis=1) + 1e-12)
            c2 = -np.sum(x * n2, axis=1)/(np.sum(l2_g * n2, axis=1) + 1e-12)

            B1 = x1_tile + c1[:, np.newaxis] * l1_tile
            B2 = x2_g + c2[:, np.newaxis] * l2_g

            B1_l = B1 @ R1.T - t1
            B2_r = B2 @ R2.T - t2

            mask = (B1_l[:, 2] > 0) & (B2_r[:, 2] > 0)

            numer = np.abs(np.sum(np.cross(l1_tile, l2_g) * x, axis=1))
            denom = np.linalg.norm(np.cross(l1_tile, l2_g), axis=1) + 1e-12
            d_line = numer / denom

            d_naive = np.linalg.norm(x, axis=1)

            C[i, :] = np.where(mask, d_line, d_naive)

        return C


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
            - "z_scores": np.ndarray, test statistics for matching proportions
            - "p_values": np.ndarray, p-values of the hypothesis tests
            - "reject_H0": np.ndarray of bool, rejection indicators per face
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
        z_scores = np.zeros_like(face_sizes, dtype=np.float64)

        for i, size in enumerate(face_sizes):
            if size > 0:
                theta_hat[i] = matched_counts[i] / size
                z_scores[i] = (theta_hat[i] - 0.5) / np.sqrt(0.25 / size)
            else:
                theta_hat[i] = 0.0
                z_scores[i] = 0.0

        p_values = 1 - norm.cdf(z_scores)
        reject_H0 = p_values < (self.p_value_threshold or 1.0)

        return {
            "theta_hat": theta_hat,
            "n_i": matched_counts,
            "N_i": face_sizes,
            "z_scores": z_scores,
            "p_values": p_values,
            "reject_H0": reject_H0
        }

    def print_results(
        self, 
        name: str, 
        result: dict[str, np.ndarray | np.ndarray | np.ndarray | np.ndarray |
                     np.ndarray | np.ndarray | np.ndarray | bool]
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
        print("θ̂ (matched proportions)       :", result['theta_hat'])
        print("n_i (number of good matches)   :", result['n_i'])
        print("N_i (face sizes)               :", result['N_i'])
        print("z-scores                      :", result['z_scores'])
        print("p-values                      :", result['p_values'])
        print("Reject H₀ (θ_i < 0.5)?         :", result['reject_H0'])
        print()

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
    def add_noise(x: np.ndarray, amp: float, seed: int = None) -> np.ndarray:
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
        method: str,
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
            Cost computation method: 'Epipolar', 'Line', or 'CorrectedLine'.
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
        seed = SEED
        
        M, N = len(self.x), len(self.y)
        maxi = max(N, M)
        a = np.ones(M) / maxi
        b = np.ones(N) / maxi

        error_reject_kl = []
        error_mean_face_kl = []
        error_worst_face_kl = []

        std_reject_kl = []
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

                if method == 'Epipolar':
                    C = EpipolarDistance.cost_matrix(x_n, y_n, self.F)
                elif method == 'Line':
                    C = LineDistance.cost_matrix_lines(
                        x_n, y_n, self.K_1, self.K_2, 
                        self.R_1, self.R_2, 
                        self.t_1, self.t_2
                    )
                elif method == 'CorrectedLine':
                    C = LineDistance.cost_matrix_lines_corrected(
                        x_n, y_n, self.K_1, self.K_2, 
                        self.R_1, self.R_2, 
                        self.t_1, self.t_2
                    )
                else:
                    raise ValueError("Method must be 'Epipolar', "
                                     "'Line' or 'CorrectedLine'")

                uot_faces = UOT(
                    faces_l=points_l,
                    faces_r=points_r,
                    eta=eta,
                    p_value_threshold=p_value_threshold,
                )
                G_kl = ot.unbalanced.mm_unbalanced(a, b, C, reg, div="kl")

                matching = uot_faces.match_faces(G_kl)
                rejs_kl.append(sum(matching["reject_H0"]))
                means_kl.append(1 - np.mean(matching["theta_hat"]))
                worsts_kl.append(1 - np.min(matching["theta_hat"]))
                seed += 2

            error_reject_kl.append(np.mean(rejs_kl))
            error_mean_face_kl.append(np.mean(means_kl))
            error_worst_face_kl.append(np.mean(worsts_kl))

            std_reject_kl.append(float(np.std(rejs_kl, ddof=1)))
            std_mean_face_kl.append(float(np.std(means_kl, ddof=1)))
            std_worst_face_kl.append(float(np.std(worsts_kl, ddof=1)))

        # Plot hypothesis rejections vs noise
        plt.figure(figsize=(12, 10))
        plt.plot(alpha_values, error_reject_kl, label="H₀ rejections – KL", 
                 color="blue")
        plt.fill_between(
            alpha_values,
            np.array(error_reject_kl) - np.array(std_reject_kl),
            np.array(error_reject_kl) + np.array(std_reject_kl),
            color="blue",
            alpha=0.2,
        )
        plt.xscale('log')
        plt.xlabel(r"Noise level $\alpha$")
        plt.ylabel("H₀ rejections (count)")
        plt.title("Matching performance vs noise "
                  f"($p$-value ≤ {p_value_threshold})")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        # Plot assignment errors vs noise
        plt.figure(figsize=(12, 10))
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
        plt.hlines(0.5, np.min(alpha_values), np.max(alpha_values), color='orange')
        plt.xscale('log')
        plt.xlabel(r"Noise level $\alpha$")
        plt.ylabel("Error metrics")
        plt.title("Assignment errors under increasing noise ")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

        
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
            _, lambs, _ = hot.HOT(method, lamb_pts, lamb_obj, 
                                  lamb_pts_values, lamb_obj_values, solution)
            lamb_pts, lamb_obj = lambs
        else:
            lambs = (lamb_pts, lamb_obj)
        print(f"Best regularizations : {lambs}")
        errors = []
        stds = []
    
        for noise in alpha_values:
            errs = []
            for _ in range(n_repeat):
                x_n = np.zeros_like(self.x)
                y_n = np.zeros_like(self.y)
                for i in range(len(x_n)):
                    x_n[i] = self.add_noise(self.x[i], noise, seed=SEED)
                for i in range(len(y_n)):
                    y_n[i] = self.add_noise(self.y[i], noise, seed=SEED)
    
                hot = HOT(x_n, y_n, self.K_1, self.K_2, 
                          self.R_1, self.R_2, 
                          self.t_1, self.t_2)
                _, _, err = hot.HOT(method, lamb_pts, lamb_obj, 
                                    lamb_pts_values, lamb_obj_values, solution)
                errs.append(err)
    
            errors.append(np.mean(errs))
            stds.append(np.std(errs, ddof=1))
    
        plt.figure(figsize=(12, 10))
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
        plt.title("Assignment errors")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()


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
    ):
        """
        Perform one iteration of the HOT matching algorithm between point sets.

        Parameters
        ----------
        method : str
            Cost matrix computation method ('CorrectedLine', 
            'Epipolar', 'Line').
        lamb_pts : float
            Regularization parameter for point-wise unbalanced OT.
        lamb_obj : float
            Regularization parameter for object-wise unbalanced OT.

        Returns
        -------
        Pi_global : np.ndarray
            Optimal transport matrix representing the matching 
            between point sets.
        """
        n_1 = len(self.point_sets_1)
        n_2 = len(self.point_sets_2)
        C_cost = np.zeros((n_1, n_2))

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
                else:
                    raise ValueError(f"Unknown cost matrix method: {method}")

                Pi = ot.unbalanced.mm_unbalanced(weights_1, weights_2, 
                                                 C, lamb_pts, div='kl')
                C_cost[i, j] = np.sum(Pi * C)

        weights_sets_1 = np.ones(n_1) / max(n_1, n_2)
        weights_sets_2 = np.ones(n_2) / max(n_1, n_2)

        Pi_global = ot.unbalanced.mm_unbalanced(weights_sets_1, weights_sets_2, 
                                                C_cost, lamb_obj, div='kl')
        return Pi_global

    def HOT(
        self,
        method: str,
        lamb_pts: float = None,
        lamb_obj: float = None,
        lamb_pts_values: np.ndarray = np.logspace(-5, 2, 10),
        lamb_obj_values: np.ndarray = np.logspace(-5, 2, 10),
        solution: np.ndarray = None,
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

        Returns
        -------
        Pi : np.ndarray
            Computed optimal transport matrix.
        (lamb_pts, lamb_obj) : tuple of floats
            The parameters used.
        err : float or None
            Error norm between Pi and solution 
            if solution is provided, else None.
        """
        if lamb_pts is not None and lamb_obj is not None:
            Pi = self._iter_HOT(method, lamb_pts, lamb_obj)
            Pi = Points_Tools.perm_matrix(Pi)
            if solution is not None:
                err = np.linalg.norm(Pi - solution)
                return Pi, (lamb_pts, lamb_obj), err
            else:
                return Pi, (lamb_pts, lamb_obj), None
        else:
            lamb_pts, lamb_obj = self._grid_search_HOT(method, solution, 
                                                       lamb_pts_values, 
                                                       lamb_obj_values)
            Pi = self._iter_HOT(method, lamb_pts, lamb_obj)
            Pi = Points_Tools.perm_matrix(Pi)
            err = np.linalg.norm(Pi - solution)
            return Pi, (lamb_pts, lamb_obj), err
    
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
    
        for lamb1_pts in lamb_pts_values:
            for lamb2_pts in lamb_pts_values:
                for lamb1_obj in lamb_obj_values:
                    for lamb2_obj in lamb_obj_values:
                        Pi = self._iter_HOT(method, (lamb1_pts, lamb2_pts), 
                                            (lamb1_obj, lamb2_obj))
                        Pi = Points_Tools.perm_matrix(Pi)
                        err = np.linalg.norm(Pi - solution)
                        if best_err is None or err <= best_err:
                            best_err = err
                            best_params = ((lamb1_pts, lamb2_pts), 
                                           (lamb1_obj, lamb2_obj))
    
        return best_params

class Visible_Points:
    def __init__(
        self, 
        points_3d: np.ndarray, 
        camera_position: np.ndarray, 
        points_par_objet: list[list[int]], 
        radius: float = 500, 
        tol: float = 1e-10
    ):
        """
        Initialize the Visible_Points class.

        Parameters
        ----------
        points_3d : np.ndarray
            Array of 3D points of shape (N, 3).
        camera_position : np.ndarray
            Position of the camera as a 3D vector.
        points_par_objet : list of list of int
            List where each element is a list of indices of points 
            belonging to an object.
        radius : float, optional
            Radius parameter for hidden point removal (default is 500).
        tol : float, optional
            Tolerance for matching visible points to original points 
            (default is 1e-10).
        """
        self.points_3d = points_3d
        self.camera_position = camera_position
        self.radius = radius
        self.tol = tol
        self.points_par_objet = points_par_objet

    def visible_points_o3d(self):
        """
        Use Open3D's hidden point removal to find visible points 
        from the camera.

        Returns
        -------
        visible : np.ndarray
            Array of visible points (subset of self.points_3d).
        pt_map : np.ndarray
            Indices of visible points in the original point cloud.
        """
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points_3d)
        _, pt_map = pcd.hidden_point_removal(self.camera_position, self.radius)
        visible = np.asarray(pcd.points)[pt_map]
        return visible, pt_map

    def _find_visible_indices(self):
        """
        Find indices of visible points in the original point cloud.

        Returns
        -------
        indices : np.ndarray
            Indices in self.points_3d corresponding to visible points.
            If no match is found for a visible point, -1 is used.
        """
        indices = []
        visible_points, _ = self.visible_points_o3d()
        for vp in visible_points:
            matches = np.where(np.all(np.isclose(self.points_3d, vp, 
                                                 atol=self.tol), axis=1))[0]
            if matches.size > 0:
                indices.append(matches[0])  # Assumes unique match
            else:
                indices.append(-1)  # Could raise an error if preferred
        return np.array(indices)

    def indices_visibles_par_objet(self):
        """
        Get the visible point indices for each object.

        Returns
        -------
        nouveaux_indices : list of list of int
            For each object, a list of indices corresponding to visible points.
        """
        indices_visibles = self._find_visible_indices()
        # Create a map from original index to visible index
        map_visibles = {idx: i for i, idx in enumerate(indices_visibles) 
                        if idx != -1}
        
        nouveaux_indices = []
        for objet in self.points_par_objet:
            indices_objet = [map_visibles[idx] for idx in objet 
                             if idx in map_visibles]
            nouveaux_indices.append(indices_objet)
        return nouveaux_indices

class GeomShapes:
    def __init__(
        self,
        K_1: np.ndarray,
        K_2: np.ndarray,
        R_1: np.ndarray,
        R_2: np.ndarray,
        t_1: np.ndarray,
        t_2: np.ndarray,
        shape: str,
        n_shapes: int,
        n_left: int,
        n_right: int,
        centers: list | np.ndarray = None,
        radius: float = 1.0,
        box_size: float = 100,
        max_trials: int = 10000,
        length_range: tuple = (0.5, 2.0),
        center_box: tuple = ((-5, 5), (-5, 5), (-5, 5)),
        random_state: int = SEED,
    ):
        """
        Initialize the GeomShapes class with camera parameters 
        and shape settings.

        Parameters
        ----------
        K_1 : np.ndarray
            Intrinsic matrix of the first camera.
        K_2 : np.ndarray
            Intrinsic matrix of the second camera.
        R_1 : np.ndarray
            Rotation matrix of the first camera.
        R_2 : np.ndarray
            Rotation matrix of the second camera.
        t_1 : np.ndarray
            Translation vector of the first camera.
        t_2 : np.ndarray
            Translation vector of the second camera.
        shape : str
            Type of geometric shape to generate ('circles' or 'lines').
        n_shapes : int
            Number of shapes to generate.
        n_left : int
            Number of points per shape on the left surface.
        n_right : int
            Number of points per shape on the right surface.
        centers : list or np.ndarray, optional
            List of centers for the shapes. 
            If None, shapes are to be generated.
        radius : float or list, optional
            Radius or list of radii for the shapes (default 1.0).
        box_size : float, optional
            Size of the bounding box for placing shapes (default 100).
        max_trials : int, optional
            Maximum attempts to place non-intersecting shapes (default 10000).
        length_range : tuple, optional
            Allowed length range for shapes (default (0.5, 2.0)).
        center_box : tuple of tuples, optional
            Bounds for center coordinates in 3D 
            (default ((-5, 5), (-5, 5), (-5, 5))).
        random_state : int or None, optional
            Random seed for reproducibility.
        """
        self.K_1 = K_1
        self.K_2 = K_2
        self.R_1 = R_1
        self.R_2 = R_2
        self.t_1 = t_1
        self.t_2 = t_2
        self.centers = centers
        self.shape = shape
        self.n_shapes = n_shapes
        self.n_left = n_left
        self.n_right = n_right
        self.radius = radius
        self.box_size = box_size
        self.max_trials = max_trials
        self.length_range = length_range
        self.center_box = center_box
        self.random_state = random_state

        self.t = self.t_2 - self.t_1
        self.R = self.R_1.T @ self.R_2
        self.F = EpipolarDistance.generate_F(self.K_1, self.K_2, 
                                             self.t, self.R)
        self.RT_1 = Points_Tools.matrix_rot_t(self.R_1, self.t_1)
        self.RT_2 = Points_Tools.matrix_rot_t(self.R_2, self.t_2)

        if self.random_state is not None:
            np.random.seed(self.random_state)

    def _generate_discrete_spheres(
        self, 
        side: str
        ):
        """
        Generate discrete sphere points evenly distributed on sphere surfaces.

        Parameters
        ----------
        side : str
            'left' or 'right' to select number of points per sphere.

        Returns
        -------
        spheres : np.ndarray
            Array of shape (n_shapes, n_points, 3) with points on each sphere.
        """
        if isinstance(self.radius, (float, int)):
            radii = [self.radius] * self.n_shapes
        else:
            radii = self.radius

        if self.centers is None or len(self.centers) != self.n_shapes:
            raise ValueError("The number of centers must equal self.n_shapes.")

        spheres = []

        if side == 'left':
            n_points = self.n_left
        elif side == 'right':
            n_points = self.n_right
        else:
            raise ValueError(f"side = {side} must be 'left' or 'right'")

        offset = 2.0 / n_points
        increment = np.pi * (3.0 - np.sqrt(5.0))

        for i in range(self.n_shapes):
            points = []
            for j in range(n_points):
                y = ((j * offset) - 1) + (offset / 2)
                r = np.sqrt(1 - y * y)
                phi = j * increment
                x = np.cos(phi) * r
                z = np.sin(phi) * r

                cx, cy, cz = self.centers[i]
                x = cx + radii[i] * x
                y = cy + radii[i] * y
                z = cz + radii[i] * z

                points.append([x, y, z])
            spheres.append(points)

        return np.array(spheres)

    def _generate_non_intersecting_centers(self):
        """
        Generate centers for spheres that do not intersect, 
        within the bounding box.
    
        Raises
        ------
        RuntimeError
            If unable to place all spheres without intersection 
            within max_trials.
        """
        
        centers = []
        trials = 0
        
        seed = self.random_state
        rng = np.random.default_rng(seed)
        
        while len(centers) < self.n_shapes and trials < self.max_trials:
            candidate = rng.uniform(
            [b[0] for b in self.center_box],
            [b[1] for b in self.center_box]
        )
            # Check distance to all existing centers
            if all(np.linalg.norm(candidate - c) >= 2 * self.radius 
                   for c in centers):
                centers.append(candidate)
            trials += 1
            seed += 1
            rng = np.random.default_rng(seed)
            

        if len(centers) < self.n_shapes:
            raise RuntimeError(
                f"Failed to place {self.n_shapes} non-intersecting spheres" 
                "after {self.max_trials} attempts."
            )

        self.centers = np.array(centers)
    
    def _generate_discrete_random_lines(
        self, 
        side: str
    ):
        """
        Generate multiple random lines with points sampled along each line.
    
        Parameters
        ----------
        side : str
            Either 'left' or 'right' specifying which side's 
            points to generate.
    
        Returns
        -------
        np.ndarray
            Array of shape (n_shapes, n_points, 3) containing 3D points 
            along each line.
        """
        seed = self.random_state
        rng = np.random.default_rng(seed)
    
        # Random lengths for each line
        lengths = rng.uniform(self.length_range[0], self.length_range[1], 
                              size=self.n_shapes)
    
        # Random centers within the specified 3D bounding box
        x_centers = rng.uniform(self.center_box[0][0], self.center_box[0][1], 
                                self.n_shapes)
        y_centers = rng.uniform(self.center_box[1][0], self.center_box[1][1], 
                                self.n_shapes)
        z_centers = rng.uniform(self.center_box[2][0], self.center_box[2][1], 
                                self.n_shapes)
        centers = np.stack([x_centers, y_centers, z_centers], axis=1)
    
        if side == 'left':
            n_points = self.n_left
        elif side == 'right':
            n_points = self.n_right
        else:
            raise ValueError(f"side = {side} must be 'left' or 'right'")
    
        t_values = np.linspace(-0.5, 0.5, n_points)
    
        lines = []
        for i in range(self.n_shapes):
            center = centers[i]
            length = lengths[i]
    
            # Random unit direction vector on the sphere
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
    
            # Generate points along the line centered at 'center'
            points = [center + t * length * direction for t in t_values]
            lines.append(points)
    
        return np.array(lines)
    
    
    def _points_obj(self):
        """
        Generate indices for each shape's points on left and right views.
    
        Returns
        -------
        tuple
            Two lists of range objects corresponding to point indices per shape.
        """
        shapes_l = [range(self.n_left * i, self.n_left * (i + 1)) 
                    for i in range(self.n_shapes)]
        shapes_r = [range(self.n_right * i, self.n_right * (i + 1)) 
                    for i in range(self.n_shapes)]
        return shapes_l, shapes_r
    
    
    def _generate_shapes(self):
        """
        Generate and project 3D points for the specified shapes ('spheres' or 
        'lines'), including visibility filtering and camera projection.
    
        Returns
        -------
        tuple
            Visible 3D points (left), indices per shape (left), 
            projected 2D points (left),
            visible 3D points (right), indices per shape (right), 
            projected 2D points (right).
        """
        if self.shape == 'spheres':
            if self.centers is None:
                self._generate_non_intersecting_centers()
    
            spheres_l0 = self._generate_discrete_spheres(side='left')
            spheres_r0 = self._generate_discrete_spheres(side='right')
            spheres_l0 = spheres_l0.reshape(-1, 3)
            spheres_r0 = spheres_r0.reshape(-1, 3)
    
            shapes_l, shapes_r = self._points_obj()
    
            visible_l = Visible_Points(spheres_l0, self.t_1, shapes_l)
            visible_r = Visible_Points(spheres_r0, self.t_2, shapes_r)
    
            visible_points_l, _ = visible_l.visible_points_o3d()
            visible_points_r, _ = visible_r.visible_points_o3d()
    
            spheres_l = visible_l.indices_visibles_par_objet()
            spheres_r = visible_r.indices_visibles_par_objet()
    
            points_l = Points_Tools.project_points(
                Points_Tools.add_1_to_points(visible_points_l), 
                self.K_1, self.RT_1)
            points_r = Points_Tools.project_points(
                Points_Tools.add_1_to_points(visible_points_r), 
                self.K_2, self.RT_2)
    
            return (visible_points_l, spheres_l, points_l, 
                    visible_points_r, spheres_r, points_r)

        elif self.shape == 'lines':
            lines_l0 = self._generate_discrete_random_lines('left')
            lines_r0 = self._generate_discrete_random_lines('right')
            lines_l0 = lines_l0.reshape(-1, 3)
            lines_r0 = lines_r0.reshape(-1, 3)
            
            shapes_l, shapes_r = self._points_obj()
    
            visible_l = Visible_Points(lines_l0, self.t_1, shapes_l)
            visible_r = Visible_Points(lines_r0, self.t_2, shapes_r)
    
            visible_points_l, _ = visible_l.visible_points_o3d()
            visible_points_r, _ = visible_r.visible_points_o3d()
    
            lines_l = visible_l.indices_visibles_par_objet()
            lines_r = visible_r.indices_visibles_par_objet()
    
            points_l = Points_Tools.project_points(
                Points_Tools.add_1_to_points(visible_points_l), 
                self.K_1, self.RT_1)
            points_r = Points_Tools.project_points(
                Points_Tools.add_1_to_points(visible_points_r), 
                self.K_2, self.RT_2)
    
            return (visible_points_l, lines_l, points_l, 
                    visible_points_r, lines_r, points_r)

        else:
            raise ValueError(f"Shape = {self.shape} cannot be used, "
                             "please use 'spheres' or 'lines'.")

    
    def _plot_shapes(
        self, 
        shapes_l: np.ndarray, 
        points_l_3d: np.ndarray, 
        shapes_r: np.ndarray, 
        points_r_3d: np.ndarray
    ):
        """
        Plot all 3D shapes from left and right views with different colors.
    
        Inputs:
        - shapes_l (list of lists of int): Each sublist contains indices of 
            3D points (in points_l_3d) that form a single shape on the left side.
        - points_l_3d (np.ndarray of shape [n_points, 3]): 3D coordinates 
            of points on the left side.
        - shapes_r (list of lists of int): Same as shapes_l, 
            but for the right side.
        - points_r_3d (np.ndarray of shape [n_points, 3]): 3D coordinates of 
            points on the right side.
        """
        fig = plt.figure(figsize=(12, 6))

        # Left subplot
        ax_l = fig.add_subplot(121, projection='3d')
        ax_l.set_title('Left shapes')
        ax_l.set_ylim((self.center_box[2][0], self.center_box[2][1]))
        for shape in shapes_l:
            coords = points_l_3d[shape]
            ax_l.scatter(coords[:, 0], coords[:, 2], coords[:, 1], s=10)
    
        # Right subplot
        ax_r = fig.add_subplot(122, projection='3d')
        ax_r.set_title('Right shapes')
        ax_l.set_ylim((self.center_box[2][0], self.center_box[2][1]))
        for shape in shapes_r:
            coords = points_r_3d[shape]
            ax_r.scatter(coords[:, 0], coords[:, 2], coords[:, 1], s=10)
        
        plt.tight_layout()
        plt.show()
        
    def HOT_Shapes(
        self,
        method='Epipolar',
        lamb_pts: tuple = None,
        lamb_obj: tuple = None,
        lamb_pts_values: np.ndarray = np.logspace(-5, 2, 10),
        lamb_obj_values: np.ndarray = np.logspace(-5, 2, 10),
        solution: np.ndarray = None
    ):
        """
        Compute the HOT matching between
        shapes generated on left and right views using specified parameters.
    
        Parameters
        ----------
        method : str, optional
            Method to use for HOT, by default 'Epipolar'.
        lamb_pts : float or None, optional
            Regularization parameter for points, by default None.
        lamb_obj : float or None, optional
            Regularization parameter for objects, by default None.
        lamb_pts_values : array-like, optional
            Array of values to test for points regularization, by default 
            logarithmically spaced from 1e-5 to 1e2.
        lamb_obj_values : array-like, optional
            Array of values to test for objects regularization, by default 
            logarithmically spaced from 1e-5 to 1e2.
        solution : optional
            Initial solution or prior to HOT optimization, by default None.
    
        Returns
        -------
        Pi : array-like
            Optimal transport plan between objects.
        lamb : tuple
            Optimal regularization parameters found (points and objects).
        err : float
            Error or cost associated with the optimal transport.
        """
        (visible_points_l, shapes_l, points_l, 
         visible_points_r, shapes_r, points_r) = self._generate_shapes()
        
        points_l = Points_Tools.remove_1_from_points(points_l)
        points_r = Points_Tools.remove_1_from_points(points_r)
        
        self._plot_shapes(shapes_l, visible_points_l, 
                          shapes_r, visible_points_r)
        
        objs_l = [[points_l[i] for i in indices] for indices in shapes_l]
        objs_r = [[points_r[i] for i in indices] for indices in shapes_r]
        
        hot = HOT(objs_l, objs_r, self.K_1, self.K_2, 
                  self.R_1, self.R_2, self.t_1, self.t_2)
        
        Pi, lamb, err = hot.HOT(method, lamb_pts, lamb_obj, 
                                lamb_pts_values, lamb_obj_values, solution)
        return Pi, lamb, err    
    
    def noisy_HOT_shapes(
        self,
        method='Epipolar',
        lamb_pts: tuple = None,
        lamb_obj: tuple = None,
        lamb_pts_values: np.ndarray = np.logspace(-5, 2, 10),
        lamb_obj_values: np.ndarray = np.logspace(-5, 2, 10),
        solution: np.ndarray = None,
        alpha_values: np.ndarray = np.logspace(-5, 2, 10),
        n_repeat: int = 10
    ):
        """
        Perform noisy HOT matching between shapes from two views.
        
        Inputs:
        -------
        method : str, default='Epipolar'
            Type of geometric distance used for matching. 
            Options include 'Epipolar', 'Line', or 'CorrectedLine'.
        
        lamb_pts : tuple or None, default=None
            Tuple of regularization parameters for the pointwise term. 
            If None, grid search is performed over `lamb_pts_values`.
        
        lamb_obj : tuple or None, default=None
            Tuple of regularization parameters for the object-level term. 
            If None, grid search is performed over `lamb_obj_values`.
        
        lamb_pts_values : np.ndarray, default=np.logspace(-5, 2, 10)
            Array of candidate regularization values for the pointwise term.
        
        lamb_obj_values : np.ndarray, default=np.logspace(-5, 2, 10)
            Array of candidate regularization values for the object-level term.
        
        solution : np.ndarray or None, default=None
            Ground-truth permutation matrix for matching, used to compute 
            matching error during parameter selection.
        
        alpha_values : np.ndarray, default=np.logspace(-5, 2, 10)
            Array of candidate noise levels or additional regularization 
            parameters, depending on the method used.
        
        n_repeat : int, default=10
            Number of repetitions for evaluating robustness under noise.
        """
        
        (visible_points_l, shapes_l, points_l, 
         visible_points_r, shapes_r, points_r) = self._generate_shapes()
        
        self._plot_shapes(shapes_l, visible_points_l, 
                          shapes_r, visible_points_r)
        
        points_l = Points_Tools.remove_1_from_points(points_l)
        points_r = Points_Tools.remove_1_from_points(points_r)
        
        objs_l = [[points_l[i] for i in indices] for indices in shapes_l]
        objs_r = [[points_r[i] for i in indices] for indices in shapes_r]
        
        noisy_uot = Noisy(objs_l, objs_r, method, 
                          self.K_1, self.K_2, 
                          self.R_1, self.R_2, 
                          self.t_1, self.t_2)
        noisy_uot.Noisy_HOT(method, lamb_pts, lamb_obj, lamb_pts_values, 
                            lamb_obj_values, solution, alpha_values, n_repeat)


