"""
Results for geometric shapes experiment.

This script runs the experiment on synthetic geometric shapes (spheres and lines),
computes the matching metrics, and generates plots for analysis.
"""

import contextlib
import os
import sys
import numpy as np

from functions.geometric_shapes import GeomShapes
from functions.utils import Points_Tools

K_1 = np.eye(3)
K_2 = np.eye(3)

t_1 = np.array([0., 0., 0.])
t_2 = np.array([1., 0., 0.]) #np.array(1., 0., 0.])

theta_x = np.pi / 8
theta_y = np.pi / 8
theta_z = 1000 * np.pi
R_1 = np.eye(3)
R_2 = Points_Tools.rotation_matrix(theta_x, theta_y, theta_z)

out_dir = "experiment_outputs/run_shapes"
os.makedirs(out_dir, exist_ok=True)
log_path = os.path.join(out_dir, "log.txt")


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
    print("\nComputation of HOT for geometric shapes")
    print("Computation for the spheres using the Corrected Distance between Lines - see Tab.")
    shape = 'spheres'
    n_shapes = 5
    reg_values = np.logspace(-5, 1, 10)

    ns_left = [5, 10, 20, 50]
    ns_right = [5, 10, 20, 50]

    for r in range(5):
        for n_left in ns_left:
            for n_right in ns_right:
                print(f"\nMatching with n_left = {n_left}, n_right = {n_right}")
                Shapes = GeomShapes(
                    K_1, K_2, R_1, R_2, t_1, t_2, shape, n_shapes,
                    n_left=n_left, n_right=n_right, radius=1.0,
                    box_size=20, max_trials=1000,
                    center_box=((-10, 10), (-10, 10), (10, 50)), random_state=r
                )
        
            Pi, lamb, err_obj, point_match, err_points = Shapes.HOT_Shapes(
                method="CorrectedLine",
                solution=np.eye(5),
                lamb_pts_values=reg_values,
                lamb_obj_values=reg_values
            )
            print(f"\nNumber of  points on left : {n_left}, on right : {n_right} for the {shape}")
            print("Optimal transport plan (Pi):")
            print(Pi)
            print("Optimal regularization parameters (lambda):", lamb)
            print("Object-level mismatch:", err_obj)
            print(f"Point-level mismatch: {err_points if err_points is not None else 'N/A (unequal point counts)'}")

    print("\nComputation for the lines using the Corrected Distance between Lines - see Tab.")
    shape = 'lines'
    n_shapes = 5
    reg_values = np.logspace(-5, 1, 10)

    ns_left = [5, 10, 20, 50]
    ns_right = [5, 10, 20, 50]
    for r in range(5):
        for n_left in ns_left:
            for n_right in ns_right:
                Shapes = GeomShapes(K_1, K_2, R_1, R_2, t_1, t_2, shape, n_shapes,
                    n_left=n_left, n_right=n_right, 
                    box_size=200, max_trials=1000, length_range=(1., 10.0),
                    center_box=((-50, 50), (-50, 50), (10, 50)), random_state=r
                )
        
            Pi, lamb, err_obj, point_match, err_points = Shapes.HOT_Shapes(
                method="CorrectedLine",
                solution=np.eye(n_shapes),
                lamb_pts_values=reg_values,
                lamb_obj_values=reg_values
            )
            print(f"\nNumber of  points on left : {n_left}, on right : {n_right} for the {shape}")
            print("Optimal transport plan (Pi):")
            print(Pi)
            print("Optimal regularization parameters (lambda):", lamb)
            print("Object-level mismatch:", err_obj)
            print(f"Point-level mismatch: {err_points if err_points is not None else 'N/A (unequal point counts)'}")
        
