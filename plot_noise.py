"""
Plot the UOT and HOT when Noise is added on data 
for differents cost and landmarks
"""

from functions.utils import Points_Tools

# HOT
# Corrected distance between lines
Points_Tools.plot_noisy_results_HOT(filename='CorrectedLine_4_65_4_65_HOT.csv')
Points_Tools.plot_noisy_results_HOT(filename='CorrectedLine_4_468_4_468_HOT.csv')

# Epipolar Distance
Points_Tools.plot_noisy_results_HOT(filename='Epipolar_4_65_4_65_HOT.csv')
Points_Tools.plot_noisy_results_HOT(filename='Epipolar_4_468_4_468_HOT.csv')

# Distance between lines
Points_Tools.plot_noisy_results_HOT(filename='Line_4_65_4_65_HOT.csv')
Points_Tools.plot_noisy_results_HOT(filename='Line_4_468_4_468_HOT.csv')

# UOT
#Corrected distance between lines
Points_Tools.plot_matching_vs_noise(filename='method_CorrectedLine_260_260.csv')
Points_Tools.plot_matching_vs_noise(filename='method_CorrectedLine_1872_1872.csv')

# Epipolar Distance
Points_Tools.plot_matching_vs_noise(filename='method_Epipolar_260_260.csv')
Points_Tools.plot_matching_vs_noise(filename='method_Epipolar_1872_1872.csv')

# Distance between lines
Points_Tools.plot_matching_vs_noise(filename='method_Line_260_260.csv')
Points_Tools.plot_matching_vs_noise(filename='method_Line_1872_1872.csv')