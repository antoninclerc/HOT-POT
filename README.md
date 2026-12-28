# HOT-POT: Optimal Transport for Sparse Stereo Matching

This repository contains the official code for the paper **HOT-POT: Optimal Transport for Sparse Stereo Matching**, providing full reproducibility for all figures and experiments presented in the paper.

---

## Installation

Install the required dependencies using `pip`:

```bash
pip install -r requirements.txt
```

---

## Scripts Overview

### Table Generation
* **`build_face_match_table.py`**: Parses experiment logs on face datasets and generates a LaTeX table comparing Naive, OT, and HOT matching across distance metrics and landmark densities. Output saved to `experiment_outputs/synthfaces_hot_partial/face_match_table.tex`.
* **`build_synth_table.py`**: Aggregates synthetic experiment metrics across noise levels to produce formatted LaTeX tables for point/object mismatch rates and Wasserstein distances.

### Noise Analysis & Plotting
* **`plot_noise.py`**: Evaluates the robustness of UOT and HOT across increasing noise levels using various cost functions (`CorrectedLine`, `Epipolar`, `Line`).
  * *`plot_noise_csvs.py`*: Performs a similar noise response analysis specifically for CSV outputs stored in `data/data_noise/`.

### Real-World Data Experiments
* **`run_realworlddata.py`**: Evaluates OT-based landmark matching on real-world RGB/thermal mapping data using a *regularized* corrected line distance, generating 3D reconstructions and projection plots in `experiment_outputs/realworlddata/`.
  * *`run_realworlddata_unreg.py`*: Differs by using an *unregularized* cost matrix (`cost_matrix_lines_corrected`) and partial Wasserstein OT to test alignment without regularization.

### Synthetic Shape Experiments
* **`run_shapes.py`**: Tests HOT matching on basic synthetic geometric shapes (spheres and lines) under varying landmark densities and regularization parameters.
  * *`run_shapes_same_object.py`*: Differs by evaluating multi-view projections of identical 3D shapes with noise, comparing HOT directly against flat OT and Naive baselines.

### Synthetic Face Experiments
* **`run_synthfaces_partial.py`**: Evaluates partial Optimal Transport (flat OT) on synthetic face landmarks across different densities and cost functions.
  * *`run_synthfaces_hot_partial.py`*: Differs by applying *Hierarchical* Partial Optimal Transport (HOT) at both the object level and point level.
* **`run_supplementary_material_partial.py`**: Generates supplementary noise stability plots, transport plans, and mismatch statistics for partial OT/HOT on synthetic faces.

---

## Project Structure
```text
├── data/                           # Datasets and noise configurations
│   ├── data_noise/                 # Data for noise stability experiments
│   ├── face_exemple/               # Synthetic face data
│   └── thermal_mapping_007/        # Thermal face dataset
├── experiment_outputs/             # Experiment results (generated images and logs)
├── functions/                      # Custom modules, helper utilities, and dataset classes
├── shape_matching_configs/         # Experiment configuration files
├── build_*.py                      # Scripts to summarize experiment results
├── plot_*.py                       # Scripts to generate figures from experiments
├── run_*.py                        # Scripts to execute experiments
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```
---

## Citation

If you find this work useful or use this codebase in your research, please cite:

```bibtex
@article{Clerc_2026,
  abbr          = {JMIV},
  title         = {HOT-POT: Optimal Transport for Sparse Stereo Matching},
  author        = {Clerc, Antonin and Quellmalz, Michael and Piening, Moritz and Flotho, Philipp and Kornhardt, Gregor and Steidl, Gabriele},
  journal       = {Journal of Mathematical Imaging and Vision},
  volume        = {68},
  number        = {4},
  issn          = {1573-7683},
  publisher     = {Springer Science and Business Media LLC},
  year          = {2026},
  month         = Aug,
  doi           = {10.1007/s10851-026-01336-3},
  url           = {http://dx.doi.org/10.1007/s10851-026-01336-3},
}
```

---

## Contact

For questions or issues regarding the code, feel free to reach out:

* **Antonin Clerc**: `antonin.clerc@math.u-bordeaux.fr`
* **Michael Quellmalz**: `quellmalz@math.tu-berlin.de`
* **Moritz Piening**: `piening@math.tu-berlin.de`