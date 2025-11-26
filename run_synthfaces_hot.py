"""
Results for the section ...
"""
import numpy as np

from functions.synthetic_faces import SynthFaces

### Loading of the Synthetique Faces Dataset
benchmark_path = 'data/face_example/benchmark.mat'
groundtruth_path = 'data/face_example/ground_truth.mat'

synth_faces = SynthFaces(benchmark_path, groundtruth_path)
synth_faces.load_data()

print("\nComputation of the HOT with the Corrected Distance between Lines")
print("Computation between sub --> sub" )

reg_values = np.logspace(-5, 1, 10)
Pi, reg, err = synth_faces.compute_HOT_faces(left_type='sub', right_type='sub', method='CorrectedLine', solution= np.eye(4), lamb_pts=(10, 10), lamb_obj=(2, 2), lamb_pts_values=reg_values, lamb_obj_values=reg_values)
print("Optimal transport plan (Pi):")
print(Pi)
print("Optimal regularization parameters (lambda):", reg)
print("Matching error:", err)
    
print("\nComputation between dense --> dense" )

reg_values = np.logspace(-5, 1, 10)
Pi, reg, err = synth_faces.compute_HOT_faces(left_type='dense', right_type='dense', method='CorrectedLine', solution= np.eye(4), lamb_pts=(10, 10), lamb_obj=(2, 2), lamb_pts_values=reg_values, lamb_obj_values=reg_values)
print("Optimal transport plan (Pi):")
print(Pi)
print("Optimal regularization parameters (lambda):", reg)
print("Matching error:", err)

print("\nComputation between sub --> dense" )

reg_values = np.logspace(-5, 1, 10)
Pi, reg, err = synth_faces.compute_HOT_faces(left_type='sub', right_type='dense', method='CorrectedLine', solution= np.eye(4), lamb_pts=(2, 10), lamb_obj=(2, 2), lamb_pts_values=reg_values, lamb_obj_values=reg_values)
print("Optimal transport plan (Pi):")
print(Pi)
print("Optimal regularization parameters (lambda):", reg)
print("Matching error:", err)

print("\nComputation between dense --> sub" )
Pi, reg, err = synth_faces.compute_HOT_faces(left_type='dense', right_type='sub', method='CorrectedLine', solution= np.eye(4), lamb_pts=(10, 2), lamb_obj=(2, 2), lamb_pts_values=reg_values, lamb_obj_values=reg_values)
print("Optimal transport plan (Pi):")
print(Pi)
print("Optimal regularization parameters (lambda):", reg)
print("Matching error:", err)


print("\nComputation of the stability of the HOT under increasing Noise for the Corrected Distance between Lines - see Figs")
reg_values = np.logspace(-5, 1, 10)
alpha_values = np.logspace(-5, 3, 15)

synth_faces.compute_noisy_HOT(left_type='sub', right_type='sub', method='CorrectedLine', solution= np.eye(4), lamb_pts=(10, 10), lamb_obj=(2, 2), lamb_pts_values=reg_values, lamb_obj_values=reg_values, alpha_values=alpha_values, n_repeat=10)
synth_faces.compute_noisy_HOT(left_type='dense', right_type='dense', method='CorrectedLine', solution= np.eye(4), lamb_pts=(10, 10), lamb_obj=(2, 2), lamb_pts_values=reg_values, lamb_obj_values=reg_values, alpha_values=alpha_values, n_repeat=10)
