"""
Aggregate synthetic experiment summaries across noise levels and emit LaTeX
tables for point mismatch (percent), object mismatch (raw), and Wasserstein
distances (raw).
"""

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple


SLUG_RE = re.compile(
    r"objs(?P<n_objects>\d+)_pts(?P<points_per_object>\d+)_"
    r"noise(?P<noise>[0-9.]+)_rep(?P<n_repeats>\d+)_seed(?P<seed>\d+)"
)


VariantData = Dict[str, Dict[float, Tuple[float, float]]]
MethodData = Dict[str, VariantData]


def parse_slug(name: str):
    match = SLUG_RE.fullmatch(name)
    if not match:
        return None
    data = match.groupdict()
    return {
        "n_objects": int(data["n_objects"]),
        "points_per_object": int(data["points_per_object"]),
        "noise": float(data["noise"]),
        "noise_str": data["noise"],
        "n_repeats": int(data["n_repeats"]),
        "seed": int(data["seed"]),
    }


def maybe_float(val):
    if val in (None, "", "None"):
        return None
    try:
        return float(val)
    except ValueError:
        return None


def load_summary(path: Path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def format_entry(mean: float, std: float, percent: bool) -> str:
    std = std if std is not None else 0.0
    if percent:
        mean, std = mean * 100, std * 100
    std_int = int(round(std))
    return f"{mean:.1f}$\\pm${std_int}"


def format_method(name: str) -> str:
    mapping = {
        "CorrectedLine": "$d^{\\text{ray}}$",
        "SymmetricEpipolar": "$d^{\\text{epi}}$",
        "RegularizedLine": "$d^{\\text{reg}}$",
    }
    return mapping.get(name, name)


def collect_data(
    root: Path,
    n_objects: int,
    points_per_object: int,
    n_repeats: int,
    seed: int,
):
    summary_cache = []
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        parsed = parse_slug(folder.name)
        if not parsed:
            continue
        if (
            parsed["n_objects"] != n_objects
            or parsed["points_per_object"] != points_per_object
            or parsed["n_repeats"] != n_repeats
            or parsed["seed"] != seed
        ):
            continue
        summary_path = folder / "summary.csv"
        if not summary_path.exists():
            continue
        summary_cache.append((parsed, load_summary(summary_path)))
    return summary_cache


def build_table(
    noises: List[float],
    noise_labels: Dict[float, str],
    methods: MethodData,
    percent: bool,
    variants_order: List[str],
) -> str:
    header_cells = ["Method"]
    for idx, noise in enumerate(noises):
        label = noise_labels[noise]
        header_cells.append(f"$\\sigma={label}$" if idx == 0 else f"${label}$")

    lines = [
        f"\\begin{{tabular}}{{|l{'c' * len(noises)}|}}",
        "\\toprule",
        " & ".join(header_cells) + " \\\\",
        "\\midrule",
    ]

    method_names = sorted(methods.keys())
    for m_idx, method in enumerate(method_names):
        variants = methods[method]
        for variant in variants_order:
            if variant not in variants:
                continue
            method_label = format_method(method)
            row_cells = [f"{method_label} {variant}".strip()]
            vals = variants.get(variant, {})
            for noise in noises:
                if noise in vals:
                    mean, std = vals[noise]
                    row_cells.append(format_entry(mean, std, percent))
                else:
                    row_cells.append("--")
            lines.append(" & ".join(row_cells) + " \\\\")
        if m_idx < len(method_names) - 1:
            lines.append("\\midrule")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def build_metric_table(
    summary_cache,
    variant_keys,
    variants_order,
    percent,
):
    methods: MethodData = {}
    noise_labels: Dict[float, str] = {}
    for parsed, rows in summary_cache:
        noise = parsed["noise"]
        noise_added = False
        for row in rows:
            method = row.get("method")
            if not method:
                continue
            variants = methods.setdefault(method, {})
            for variant, (mean_key, std_key) in variant_keys.items():
                mean = maybe_float(row.get(mean_key))
                std = maybe_float(row.get(std_key))
                if mean is None:
                    continue
                if not noise_added:
                    noise_labels[noise] = parsed["noise_str"]
                    noise_added = True
                variants.setdefault(variant, {})[noise] = (
                    mean,
                    std if std is not None else 0.0,
                )
    noises = sorted(noise_labels.keys())
    if not noises or not methods:
        return None
    return build_table(noises, noise_labels, methods, percent, variants_order)


def main():
    parser = argparse.ArgumentParser(
        description="Build a LaTeX table summarizing synthetic experiments across noise levels."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("experiment_outputs/same_object_synthetic"),
        help="Root directory containing noise-level subfolders.",
    )
    parser.add_argument("--n-objects", type=int, required=True)
    parser.add_argument("--points-per-object", type=int, required=True)
    parser.add_argument("--n-repeats", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to save the LaTeX table (defaults to root/latex_table_<slug>.tex).",
    )
    args = parser.parse_args()

    summary_cache = collect_data(
        args.root,
        args.n_objects,
        args.points_per_object,
        args.n_repeats,
        args.seed,
    )
    if not summary_cache:
        raise SystemExit("No matching experiment folders found.")

    point_variants = {
        "Naive": ("point_mismatch_naive_mean", "point_mismatch_naive_std"),
        "OT": ("point_mismatch_ot_mean", "point_mismatch_ot_std"),
        "HOT": ("point_mismatch_hot_mean", "point_mismatch_hot_std"),
    }
    point_table = build_metric_table(
        summary_cache,
        point_variants,
        ["Naive", "OT", "HOT"],
        percent=True,
    )

    obj_variants = {"": ("object_mismatch_mean", "object_mismatch_std")}
    obj_table = build_metric_table(
        summary_cache,
        obj_variants,
        [""],
        percent=True,
    )

    w2_variants = {
        "Naive": ("w2_naive_mean", "w2_naive_std"),
        "OT": ("w2_ot_mean", "w2_ot_std"),
        "HOT": ("w2_hot_mean", "w2_hot_std"),
    }
    w2_table = build_metric_table(
        summary_cache,
        w2_variants,
        ["Naive", "OT", "HOT"],
        percent=False,
    )

    if not point_table and not obj_table and not w2_table:
        raise SystemExit("No data found for any metric.")
    if not point_table:
        raise SystemExit("No data found for point mismatch.")
    if not w2_table:
        raise SystemExit("No data found for Wasserstein distances.")

    latex_parts = [
        "\\begin{table*}[t]",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{1.3pt}",
        "\\centering",
        "\\begin{minipage}{0.48\\linewidth}",
        "\\centering",
        "\\caption{Pointwise mismatch (percent, lower is better)}",
        point_table.strip(),
        "\\end{minipage}",
        "\\hfill",
        "\\begin{minipage}{0.48\\linewidth}",
        "\\centering",
        "\\setlength{\\tabcolsep}{1.5pt}",
        "\\caption{Wasserstein distances (lower is better)}",
        w2_table.strip(),
        "\\end{minipage}",
        "\\end{table*}",
    ]

    if obj_table:
        latex_parts.extend(
            [
                "",
                "\\begin{table}[t]",
                "\\scriptsize",
                "\\centering",
                "\\setlength{\\tabcolsep}{1.5pt}",
                "\\caption{Object mismatch (percent, lower is better)}",
                obj_table.strip(),
                "\\end{table}",
            ]
        )

    latex = "\n".join(latex_parts)

    if args.output is None:
        args.output = args.root / (
            f"latex_table_objs{args.n_objects}_pts{args.points_per_object}_"
            f"rep{args.n_repeats}_seed{args.seed}.tex"
        )
    args.output.write_text(latex)
    print(f"Saved LaTeX tables to {args.output}")


if __name__ == "__main__":
    main()
