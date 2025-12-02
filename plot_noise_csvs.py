"""
Generate mismatch plots from noisy OT CSV outputs.

For each CSV in data/data_noise starting with "method_", plot
mean_mean_face_error_kl vs alpha, save to experiment_outputs/noise_plots.
Axes: x = alpha (Noise Level, log-scale), y = Mismatch Ratio (0..1).
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    data_dir = Path("data/data_noise")
    out_dir = Path("experiment_outputs/noise_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    for csv_path in sorted(data_dir.glob("method_*.csv")):
        df = pd.read_csv(csv_path)
        if "alpha" not in df or "mean_mean_face_error_kl" not in df:
            continue

        plt.figure(figsize=(6, 4))
        plt.plot(df["alpha"], df["mean_mean_face_error_kl"], marker="o")
        plt.xscale("log")
        plt.ylim(-0.05, 1.05)
        plt.xlabel("Noise Level", fontsize=12)
        plt.ylabel("Mismatch Ratio", fontsize=12)
        plt.grid(False)
        plt.tight_layout()

        out_path = out_dir / f"{csv_path.stem}_mismatch.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
