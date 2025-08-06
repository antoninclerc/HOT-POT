"""
Results for Section...
"""
from functions.realworld_thermal import ThermalMappingDataset

# Loading Real world Dataset
folder = "data/thermal_mapping_007"
dataset = ThermalMappingDataset(folder)
dataset.load_data()

print("\nComputation of the Figs")
dataset.plot_landmarks()
dataset.compute_fundamental_and_plot_epipolar_RGB()

print("\nComputation of the Figs")
dataset.plot_3D_RGB()

print("\nComputation of the Figs")
dataset.compute_thermal_projection(mode='dense')
dataset.compute_thermal_projection(mode='sparse')
dataset.compute_thermal_projection(mode='tfw')

print("\nComputation of the Figs")
dataset.plot_thermal_matching_performance('dense')
dataset.plot_thermal_matching_performance('sparse')