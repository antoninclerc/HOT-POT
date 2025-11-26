"""
Supplementary material
"""

from functions.synthetic_faces import SynthFaces
from functions.geometric_shapes import GeomShapes
from functions.utils import Points_Tools
import numpy as np

### Loading of the Synthetique Faces Dataset
benchmark_path = 'data/face_example/benchmark.mat'
groundtruth_path = 'data/face_example/ground_truth.mat'

synth_faces = SynthFaces(benchmark_path, groundtruth_path)
synth_faces.load_data()


### Section ...
print("\nComputation of the stability of the UOT under increasing Noise")
alpha_values = np.logspace(-5, 1, 10)
reg_values = np.logspace(-5, 1, 10)


print("\nComputation for the Epipolar Distance - see Fig. ...")
synth_faces.noisy_UOT(left_type='sub', right_type='sub', method='SymmetricEpipolar', reg=None, n_repeat=10, alpha_values=alpha_values, reg1_values=reg_values, reg2_values=reg_values)
synth_faces.noisy_UOT(left_type='dense', right_type='dense', method='SymmetricEpipolar', reg=None, n_repeat=10, alpha_values=alpha_values, reg1_values=reg_values, reg2_values=reg_values)

print("\nComputation for the Distance between Lines - see Fig. ...")
synth_faces.noisy_UOT(left_type='sub', right_type='sub', method='Line', reg=None, n_repeat=10, alpha_values=alpha_values, reg1_values=reg_values, reg2_values=reg_values)
synth_faces.noisy_UOT(left_type='dense', right_type='dense', method='Line', reg=None, n_repeat=10, alpha_values=alpha_values, reg1_values=reg_values, reg2_values=reg_values)


### Section ...
print("\nComputation of the HOT")
reg_values = np.logspace(-5, 1, 10)
Pi, reg, err = synth_faces.compute_HOT_faces(left_type='sub', right_type='sub', method='Line', solution= np.eye(4), lamb_pts=(0.46415888336127725, 1e-05), lamb_obj=(0.021544346900318822, 0.021544346900318822), lamb_pts_values=reg_values, lamb_obj_values=reg_values)
print("Optimal transport plan (Pi):")
print(Pi)
print("Optimal regularization parameters (lambda):", reg)
print("Matching error:", err)


Pi, reg, err = synth_faces.compute_HOT_faces(left_type='dense', right_type='dense', method='Line', solution= np.eye(4), lamb_pts=None, lamb_obj=None, lamb_pts_values=reg_values, lamb_obj_values=reg_values)
print("Optimal transport plan (Pi):")
print(Pi)
print("Optimal regularization parameters (lambda):", reg)
print("Matching error:", err)


Pi, reg, err = synth_faces.compute_HOT_faces(left_type='sub', right_type='dense', method='Line', solution= np.eye(4), lamb_pts=(1e-05, 0.5), lamb_obj=(0.02, 0.02), lamb_pts_values=reg_values, lamb_obj_values=reg_values)
print("Optimal transport plan (Pi):")
print(Pi)
print("Optimal regularization parameters (lambda):", reg)
print("Matching error:", err)


Pi, reg, err = synth_faces.compute_HOT_faces(left_type='dense', right_type='sub', method='Line', solution= np.eye(4), lamb_pts=(0.5, 1e-05), lamb_obj=(0.02, 0.02), lamb_pts_values=reg_values, lamb_obj_values=reg_values)
print("Optimal transport plan (Pi):")
print(Pi)
print("Optimal regularization parameters (lambda):", reg)
print("Matching error:", err)


print("\nComputation of the stability of the HOT under increasing Noise")
reg_values = np.logspace(-5, 1, 10)

print("\nComputation for the Epipolar Distance - see Fig. ...")
synth_faces.compute_noisy_HOT(left_type='sub', right_type='sub', method='SymmetricEpipolar', solution= np.eye(4), lamb_pts=None, lamb_obj=None, lamb_pts_values=reg_values, lamb_obj_values=reg_values, alpha_values=reg_values, n_repeat=10)
synth_faces.compute_noisy_HOT(left_type='dense', right_type='dense', method='SymmetricEpipolar', solution= np.eye(4), lamb_pts=None, lamb_obj=None, lamb_pts_values=reg_values, lamb_obj_values=reg_values, alpha_values=reg_values, n_repeat=10)

print("\nComputation for the Distance between Lines - see Fig. ...")
synth_faces.compute_noisy_HOT(left_type='sub', right_type='sub', method='Line', solution= np.eye(4), lamb_pts=None, lamb_obj=None, lamb_pts_values=reg_values, lamb_obj_values=reg_values, alpha_values=reg_values, n_repeat=10)
synth_faces.compute_noisy_HOT(left_type='dense', right_type='dense', method='Line', solution= np.eye(4), lamb_pts=None, lamb_obj=None, lamb_pts_values=reg_values, lamb_obj_values=reg_values, alpha_values=reg_values, n_repeat=10)

print("\nComputation of the running time")
synth_faces.running_time()

### Section ...
print("\nComputation of HOT for geometric shapes")
K_1 = np.eye(3)
K_2 = np.eye(3)

t_1 = np.array([0., 0., 0.])
t_2 = np.array([1., 0., 0.])

theta_x = np.pi / 8
theta_y = np.pi / 8
theta_z = 0
R_1 = np.eye(3)
R_2 = Points_Tools.rotation_matrix(theta_x, theta_y, theta_z)

print("\nComputation for the Epipolar Distance")
print("Computation for the spheres - see Tab.")
shape = 'spheres'
n_shapes = 5
reg_values = np.logspace(-5, 1, 10)

ns_left = [5, 10, 20, 50]
ns_right = [5, 10, 20, 50]

for n_left in ns_left:
    for n_right in ns_right:
        Shapes = GeomShapes(
            K_1, K_2, R_1, R_2, t_1, t_2, shape, n_shapes,
            n_left=n_left, n_right=n_right, radius=1.0,
            box_size=20, max_trials=1000, length_range=(1, 10.0),
            center_box=((-10, 10), (-10, 10), (10, 50))
        )

        Pi, lamb, err = Shapes.HOT_Shapes(
            method="SymmetricEpipolar",
            solution=np.eye(n_shapes),
            lamb_pts=10,
            lamb_obj=10,
            lamb_pts_values=reg_values,
            lamb_obj_values=reg_values
        )
        print(f"\nNumber of  points on left : {n_left}, on right : {n_right}")
        print("Epipolar Distance")
        print("Optimal transport plan (Pi):")
        print(Pi)
        print("Optimal regularization parameters (lambda):", lamb)
        print("Matching error:", err)

print("\nComputation for the Lines - see Tab.")
shape = 'lines'
n_shapes = 5
reg_values = np.logspace(-5, 1, 10)

ns_left = [5, 10, 20, 50]
ns_right = [5, 10, 20, 50]

for n_left in ns_left:
    for n_right in ns_right:
        Shapes = GeomShapes(K_1, K_2, R_1, R_2, t_1, t_2, shape, n_shapes,
            n_left=n_left, n_right=n_right, 
            box_size=200, max_trials=1000, length_range=(1., 10.0),
            center_box=((-50, 50), (-50, 50), (10, 50))
        )

        Pi, lamb, err = Shapes.HOT_Shapes(
            method="SymmetricEpipolar",
            solution=np.eye(n_shapes),
            lamb_pts=10,
            lamb_obj=10,
            lamb_pts_values=reg_values,
            lamb_obj_values=reg_values
        )
        print(f"\nNumber of  points on left : {n_left}, on right : {n_right} for the {shape}")
        print("Optimal transport plan (Pi):")
        print(Pi)
        print("Optimal regularization parameters (lambda):", lamb)
        print("Matching error:", err)

print("\nComputation for the Distance between Lines")
print("Computation for the spheres - see Tab.")
shape = 'spheres'
n_shapes = 5
reg_values = np.logspace(-5, 1, 10)

ns_left = [5, 10, 20, 50]
ns_right = [5, 10, 20, 50]

for n_left in ns_left:
    for n_right in ns_right:
        Shapes = GeomShapes(
            K_1, K_2, R_1, R_2, t_1, t_2, shape, n_shapes,
            n_left=n_left, n_right=n_right, radius=1.0,
            box_size=20, max_trials=1000, length_range=(1., 10.),
            center_box=((-10, 10), (-10, 10), (10, 50))
        )

        Pi, lamb, err = Shapes.HOT_Shapes(
            method="Line",
            solution=np.eye(n_shapes),
            lamb_pts=10,
            lamb_obj=10,
            lamb_pts_values=reg_values,
            lamb_obj_values=reg_values
        )
        print(f"\nNumber of  points on left : {n_left}, on right : {n_right}")
        print("Distance between Lines")
        print("Optimal transport plan (Pi):")
        print(Pi)
        print("Optimal regularization parameters (lambda):", lamb)
        print("Matching error:", err)


print("\nComputation for the lines - see Tab.")
shape = 'lines'
n_shapes = 5
reg_values = np.logspace(-5, 1, 10)

ns_left = [5, 10, 20, 50]
ns_right = [5, 10, 20, 50]

for n_left in ns_left:
    for n_right in ns_right:
        Shapes = GeomShapes(K_1, K_2, R_1, R_2, t_1, t_2, shape, n_shapes,
            n_left=n_left, n_right=n_right, 
            box_size=200, max_trials=1000, length_range=(1., 10.0),
            center_box=((-50, 50), (-50, 50), (10, 50))
        )

        Pi, lamb, err = Shapes.HOT_Shapes(
            method="Line",
            solution=np.eye(n_shapes),
            lamb_pts=10,
            lamb_obj=10,
            lamb_pts_values=reg_values,
            lamb_obj_values=reg_values
        )
        print(f"\nNumber of  points on left : {n_left}, on right : {n_right} for the {shape}")
        print("Optimal transport plan (Pi):")
        print(Pi)
        print("Optimal regularization parameters (lambda):", lamb)
        print("Matching error:", err)
