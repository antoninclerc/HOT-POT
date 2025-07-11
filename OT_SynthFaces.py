import OT_class as OT
import numpy as np

reg_values = np.logspace(-2, 1, 2)
alpha_values = np.logspace(-2, 1, 2)
benchmark_path = 'face_example/benchmark.mat'
groundtruth_path = 'face_example/ground_truth.mat'

synth_faces = OT.SynthFaces(benchmark_path, groundtruth_path)
synth_faces.load_data()
#synth_faces.plot_data()
#synth_faces.plot_epipolar_lines()
#G = synth_faces.compute_OT('dense', method='Line', plot=True, error=True)
#synth_faces.compute_OT_faces(data='sub', method='CorrectedLine')
#M = synth_faces.naive_matching('dense', plot=True, error=True)
#d_points, y_matched = synth_faces.project_and_plot_3d(G, left_type='dense', right_type='dense')
#Pi_UOT, regUOT = synth_faces.solve_uot(left_type='sub', right_type='dense', method='CorrectedLine', reg1_values=reg_values, reg2_values=reg_values)
#synth_faces.noisy_UOT(left_type='sub', right_type='dense', method='CorrectedLine', reg=regUOT, n_repeat=5, alpha_values=alpha_values)
#Pi, reg, err = synth_faces.compute_HOT_faces(left_type='sub', right_type='dense', method='Epipolar', solution= np.eye(4), lamb_pts_values=reg_values, lamb_obj_values=reg_values)
#Pi, best_reg = synth_faces.compute_UOT_visible_points(left_type='sub', right_type='sub', method='CorrectedLine', reg=None, reg1_values=reg_values, reg2_values=reg_values, eta=0.5, p_value_threshold=0.05)
#synth_faces.compute_noisy_HOT(left_type='sub', right_type='sub', method='CorrectedLine', solution= np.eye(4), lamb_pts=None, lamb_obj=None, lamb_pts_values=reg_values, lamb_obj_values=reg_values, alpha_values=reg_values, n_repeat=1)

K_1 = np.eye(3)
K_2 = np.eye(3)
t_1 = np.array([0., 0., 0.])
t_2 = np.array([1., 0., 0.])

theta_x = np.pi / 8
theta_y = np.pi / 8
theta_z = 0
R_1 = np.eye(3)
R_2 = OT.Points_Tools.rotation_matrix(theta_x, theta_y, theta_z)
shape = 'spheres'
n_left = 10
n_right = 20
n_shapes = 5
Shapes = OT. GeomShapes(K_1, K_2, R_1, R_2, t_1, t_2, shape, n_shapes, n_left, n_right, radius=1.0, box_size=100, max_trials=10000, length_range=(0.5, 2.0), center_box=((-5, 5), (-5, 5), (-5, 5)), random_state=None)
#Pi, lamb, err = Shapes.HOT_Shapes(method='CorrectedLine', solution= np.eye(5), lamb_pts_values=reg_values, lamb_obj_values=reg_values)