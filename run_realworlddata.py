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

z_min = 1550.
z_max = 1750.

print("\nComputation of the Figs")
dataset.compute_thermal_projection(mode='dense',  z_min=z_min, z_max=z_max)
dataset.compute_thermal_projection(mode='sparse', z_min=z_min, z_max=z_max)
dataset.compute_thermal_projection(mode='tfw',    z_min=z_min, z_max=z_max)

print("\nComputation of the Figs")
dataset.plot_thermal_matching_performance(mode='dense',  z_min=z_min, z_max=z_max)
dataset.plot_thermal_matching_performance(mode='sparse', z_min=z_min, z_max=z_max)
dataset.plot_thermal_matching_performance(mode='tfw',    z_min=z_min, z_max=z_max)