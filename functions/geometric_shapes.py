"""
optimal_transport_shapes.py

This module provides a class for handling optimal transport computations 
between geometric shapes in a stereo setup.

Author: Antonin Clerc
Date: 2025-07-11
"""

import numpy as np
import matplotlib.pyplot as plt

from .utils import Points_Tools, EpipolarDistance, Visible_Points
from .OT_solvers import Noisy, HOT

SEED_SHAPES = 123  # Fixed seed for reproducibility of synthetic shapes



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
        random_state: int = SEED_SHAPES,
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
            2 lists of range objects corresponding to point indices per shape.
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
        - shapes_l (list of lists of int): Each sublist contains indices of 3D
            points (in points_l_3d) that form a single shape on the left side.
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
            Options include 'Epipolar', 'Line', 'SymmetricEpipolar', 
            or 'CorrectedLine'.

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