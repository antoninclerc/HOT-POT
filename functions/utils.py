"""
utils.py

This modul provides the following class:
    - Points_Tool for basic operation on the points cloud
    - EpipolarDistance for computing the Epipolar Lines and Cost
    - LineDistance for computing the (Corrected) Distance between Lines
    - Visible_Points for computing the visible points on each camera

Author: Antonin Clerc
Date: 2025-07-11
"""

import numpy as np
import open3d as o3d
import os
import csv
import matplotlib.pyplot as plt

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
    
    @staticmethod
    def plot_noisy_results_HOT(filename: str):
        """
        Load and plot noise sensitivity results from a CSV file in 'data_noise/'.
    
        Parameters
        ----------
        filename : str
            The CSV filename located in the 'data_noise/' directory.
        """
        path = os.path.join("data/data_noise", filename)
    
        if not os.path.exists(path):
            raise FileNotFoundError(f"File '{path}' does not exist.")
    
        # Load CSV data
        data = np.loadtxt(path, delimiter=',', skiprows=1)
        alpha = data[:, 0]
        errors = data[:, 1]
        stds = data[:, 2]
    
        # Plot
        plt.figure(figsize=(5, 4))
        plt.plot(alpha, errors, label="Mean error", color="blue")
        plt.fill_between(alpha, errors - stds, errors + stds, 
                         color="blue", alpha=0.2)
        plt.xscale("log")
        plt.xlabel(r"Noise level $\alpha$", fontsize=14)
        plt.ylabel("Error rate", fontsize=14)
    
        # Title from filename
        #title = filename.replace("_HOT.csv", "").replace("_", " ")
        #plt.title(f"Assignment errors for {title}")
        plt.tick_params(axis='both', labelsize=10)
        plt.xscale('log')
        plt.xlabel(r"Noise level $\alpha$")
        plt.ylabel("Error")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        
    @staticmethod
    def plot_matching_vs_noise(filename: str, p_value_threshold: float = 0.05):
        """
        Plot hypothesis rejection and assignment error curves from a CSV file.
        
        Parameters
        ----------
        filename : str
            Name of the CSV file in 'data_noise/' folder.
        p_value_threshold : float, optional
            Threshold used to interpret H₀ rejection (default is 0.05).
        
        Returns
        -------
        None
        """
        filepath = os.path.join("data/data_noise", filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File '{filepath}' not found.")
    
        # Initialize storage
        alpha_values = []
        error_reject_kl, std_reject_kl = [], []
        error_mean_face_kl, std_mean_face_kl = [], []
        error_worst_face_kl, std_worst_face_kl = [], []
        
        # Read CSV
        with open(filepath, "r") as file:
            reader = csv.DictReader(file)
            for row in reader:
                alpha_values.append(float(row["alpha"]))
        
                error_reject_kl.append(
                    float(row["mean_reject_kl"])
                )
                std_reject_kl.append(
                    float(row["std_reject_kl"])
                )
        
                error_mean_face_kl.append(
                    float(row["mean_mean_face_error_kl"])
                )
                std_mean_face_kl.append(
                    float(row["std_mean_face_error_kl"])
                )
        
                error_worst_face_kl.append(
                    float(row["mean_worst_face_error_kl"])
                )
                std_worst_face_kl.append(
                    float(row["std_worst_face_error_kl"])
                )

    
        alpha_values = np.array(alpha_values)
    
        # 1. Plot H₀ rejection rate
        plt.figure(figsize=(10, 10))
        plt.plot(alpha_values, error_reject_kl, label="H₀ rejections", 
                 color="blue")
        plt.fill_between(
            alpha_values,
            np.array(error_reject_kl) - np.array(std_reject_kl),
            np.array(error_reject_kl) + np.array(std_reject_kl),
            color="blue",
            alpha=0.2,
        )
        plt.xscale('log')
        plt.xlabel(r"Noise level $\alpha$", fontsize=14)
        plt.ylabel("H₀ rejections (count)", fontsize=14)
        plt.legend(fontsize=14)
        plt.tick_params(axis='both', labelsize=14)
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        
        # 2. Plot assignment errors (mean and worst face errors)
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
                   color='orange', label="Threshold 0.5")
        plt.xscale('log')
        plt.tick_params(axis='both', labelsize=10)
        plt.xscale('log')
        plt.xlabel(r"Noise level $\alpha$")
        plt.ylabel("Error")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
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
    def cost_matrix_sym(
        x: np.ndarray, 
        y: np.ndarray, 
        F: np.ndarray
    ):
        """
        Compute a symmetric epipolar cost matrix between two sets of points.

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
            Symmetric cost matrix of shape (N, M).
        """
        C_xy = EpipolarDistance.cost_matrix(x, y, F)
        C_yx = EpipolarDistance.cost_matrix(y, x, F.T)
        C = 0.5 * (C_xy + C_yx.T)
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
    
    @staticmethod
    def cost_matrix_lines_corrected_z(x1, x2, K1, K2, R1, R2, t1, t2, z_min=None, z_max=None, lamb_penal=1.):
        x1 = np.asarray(x1)
        x2 = np.asarray(x2)
        N = x1.shape[0]
        M = x2.shape[0]
        C = np.zeros((N, M))
    
        # Pré-traitements pour x2 (utilisé pour tous i)
        l2_cam = LineDistance.vecteur_point(x2, K2)       # (M, 3)
        l2_g = LineDistance.changement_repere_vecteurdirecteur(l2_cam, R2)  # (M, 3)
        zero = np.zeros((M, 3))
        x2_g = LineDistance.changement_repere_point(zero, t2, R2)  # (M, 3)
    
        for i in range(N):
            # Point de x1 dans le repère caméra 1
            l1_cam = LineDistance.vecteur_point(x1[i], K1)      # (3,)
            l1_g = LineDistance.changement_repere_vecteurdirecteur(l1_cam, R1)  # (3,)
            x1_g = LineDistance.changement_repere_point(np.zeros(3), t1, R1)     # (3,)
    
            # Réplication pour vectorisation
            l1_tile = np.tile(l1_g, (M, 1))  # (M, 3)
            x1_tile = np.tile(x1_g, (M, 1))  # (M, 3)
    
            # Calculs géométriques
            n = np.cross(l1_tile, l2_g)  # (M, 3)
            n1 = np.cross(n, l2_g)       # (M, 3)
            n2 = np.cross(n, l1_tile)    # (M, 3)
            x = x2_g - x1_tile           # (M, 3)
    
            c1 = np.sum(x * n1, axis=1) / np.sum(l1_tile * n1, axis=1)
            c2 = -np.sum(x * n2, axis=1) / np.sum(l2_g * n2, axis=1)
    
            B1 = x1_tile + c1[:, np.newaxis] * l1_tile  # (M, 3)
            B2 = x2_g + c2[:, np.newaxis] * l2_g        # (M, 3)          
    
            # Re-projection dans les caméras
            B1_l = B1 @ R1.T + t1  # (M, 3)
            B2_r = B2 @ R2.T + t2  # (M, 3)
            
            # Condition de validité
            mask = (B1_l[:, 2] > 0) & (B2_r[:, 2] > 0)
    
            # Distance entre lignes (si ok) ou entre centres
            numer = np.abs(np.sum(np.cross(l1_tile, l2_g) * x, axis=1))
            denom = np.linalg.norm(np.cross(l1_tile, l2_g), axis=1) + 1e-12
            d_ligne = numer / denom
            
            if z_min is not None and z_max is not None:
                z_center = 0.5 * (z_min + z_max)
                z_radius = 0.5 * (z_max - z_min)
                z_intersection = 0.5 * (B1[:, 2] + B2[:, 2])  # (M,)
    
                # Écart par rapport à la zone admissible
                z_deviation = np.abs(z_intersection - z_center) - z_radius
                z_deviation_clipped = np.where(z_deviation > 0, z_deviation, 0.0)
    
                # Appliquer seulement sur les cas valides (mask)
                z_penalty = np.where(mask, z_deviation_clipped**2, 0.0)
    
                # Ajouter la pénalisation à la distance ligne
                d_ligne += lamb_penal * z_penalty
    
    
            d_naif = np.linalg.norm(x, axis=1)
    
            C[i, :] = np.where(mask, d_ligne, d_naif)
    
        return C
    
    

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