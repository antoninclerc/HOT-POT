"""
Results for the section ...
"""

from functions.synthetic_faces import SynthFaces
import numpy as np

### Loading of the Synthetique Faces Dataset
benchmark_path = 'data/face_example/benchmark.mat'
groundtruth_path = 'data/face_example/ground_truth.mat'

synth_faces = SynthFaces(benchmark_path, groundtruth_path)
synth_faces.load_data()


print("\nComputation of the Figs")
synth_faces.plot_data()


print("\nComputation of the One-To-One Matching for the differents costs - see Tab")
synth_faces.compute_OT('dense', method='SymmetricEpipolar', plot=False, error=True)
synth_faces.compute_OT('dense', method='Line', plot=False, error=True)
synth_faces.compute_OT('dense', method='CorrectedLine', plot=False, error=True)
synth_faces.compute_OT('sub', method='SymmetricEpipolar', plot=True, error=True)
synth_faces.compute_OT('sub', method='Line', plot=True, error=True)
synth_faces.compute_OT('sub', method='CorrectedLine', plot=True, error=True)

synth_faces.naive_matching('dense',method='SymmetricEpipolar', plot=False, error=True)
synth_faces.naive_matching('dense', method='Line', plot=False, error=True)
synth_faces.naive_matching('dense',  method='CorrectedLine', plot=False, error=True)
synth_faces.naive_matching('sub', method='SymmetricEpipolar', plot=False, error=True)
synth_faces.naive_matching('sub', method='Line', plot=False, error=True)
synth_faces.naive_matching('sub',  method='CorrectedLine', plot=False, error=True)

print("\nComputation of the Fig")
synth_faces.plot_epipolar_lines()

print("\nComputation of the UOT for the different costs - see Tabs ")
reg_values = np.logspace(-5, 1, 10)

synth_faces.solve_uot(left_type='sub', right_type='dense', method='Line', reg1_values=reg_values, reg2_values=reg_values)
synth_faces.solve_uot(left_type='dense', right_type='sub', method='Line', reg1_values=reg_values, reg2_values=reg_values)
synth_faces.solve_uot(left_type='sub', right_type='dense', method='SymmetricEpipolar', reg1_values=reg_values, reg2_values=reg_values)
synth_faces.solve_uot(left_type='dense', right_type='sub', method='SymmetricEpipolar', reg1_values=reg_values, reg2_values=reg_values)
synth_faces.solve_uot(left_type='sub', right_type='dense', method='CorrectedLine', reg1_values=reg_values, reg2_values=reg_values)
synth_faces.solve_uot(left_type='dense', right_type='sub', method='CorrectedLine', reg1_values=reg_values, reg2_values=reg_values)

print("\nComputation of the stability of the UOT under increasing Noise for the Corrected Distance between Lines - see Fig")
alpha_values = np.logspace(-5, 1, 10)
reg_values = np.logspace(-5, 1, 10)


synth_faces.noisy_UOT(left_type='sub', right_type='sub', method='CorrectedLine', reg=None, n_repeat=10, alpha_values=alpha_values, reg1_values=reg_values, reg2_values=reg_values)
synth_faces.noisy_UOT(left_type='dense', right_type='dense', method='CorrectedLine', reg=None, n_repeat=10, alpha_values=alpha_values, reg1_values=reg_values, reg2_values=reg_values)