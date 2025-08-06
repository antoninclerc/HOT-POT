# Featureless Stereo Matching

This repository contains the code used for the paper **[title to be inserted]**, and enables full reproducibility of the figures presented.

## Scripts Overview

- **`run_synthfaces_uot.py` and `run_synthfaces_hot.py`**
  Generate the figures related to synthetic face datasets for UOT and HOT, respectively.
  **Note:** Computation time is high due to systematic grid search for parameter selection. To reduce runtime, use the parameter values reported in the paper.

- **`run_realworlddata.py`**
  Generates the figures corresponding to landmark matching between RGB and thermal cameras (see Section *[to be specified]* of the paper).

- **`run_shapes.py`**
  Produces the figures related to HOT on synthetic geometric shapes (currently circles and lines are implemented) (see Section *[to be specified]*).
  **Note:** Grid search is also used here; to speed up computation, use the fixed parameters from the paper.

- **`run_supplementary_material.py`**
  Generates the figures shown in the supplementary material.
  **Note:** Grid search is performed by default; using the fixed parameters from the paper will significantly reduce computation time.

- **`plot_noise.py`**
  Generates the figures that evaluate the stability of HOT and UOT under different noise levels.
  Noise data is precomputed and stored in `data/data_noise` to reduce runtime.

## Installation

Install the required dependencies with:

```bash
pip install -r requirements.txt
```

## Project Structure

```bash
├── data/                         # Input and generated datasets
├── data_noise/                  # Precomputed noise data
├── face_example/                # Example data for faces
├── functions/                   # Custom functions and dataset classes
├── thermal_mapping_007/         # Real-world dataset (RGB/Thermal)
├── run_synthfaces_uot.py        # Main script for UOT on synthetic faces
├── run_synthfaces_hot.py        # Main script for HOT on synthetic faces
├── run_realworlddata.py         # Script for real-world thermal/RGB landmark matching
├── run_shapes.py                # Script for HOT with geometric shapes
├── run_supplementary_material.py# Script for supplementary figures
├── plot_noise.py                # Noise stability plotting
└── README.md                    # Project documentation
```

## Citation

If you use this code, please cite the associated paper(s):
**[Citation to be inserted here]**

### Authors

- Antonin Clerc
- Michael Quellmalz
- Philipp Flotho
- Moritz Piening
- Gabriele Steidl

### Contact

For questions, please contact:

- antonin.clerc4@etu.univ-lorraine.fr
- quellmalz@math.tu-berlin.de



