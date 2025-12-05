"""
Build a LaTeX table for dense/sub sampled face matching (Naive, OT, HOT).

It reads logs from:
- experiment_outputs/synthfaces_partial_experiment/log.txt (Naive + OT)
- experiment_outputs/synthfaces_hot_partial/log.txt (HOT)
and produces a table with counts and error rates per method/distances.
"""

import re
from pathlib import Path


LOG_PARTIAL = Path("experiment_outputs/synthfaces_partial_experiment/log.txt")
LOG_HOT = Path("experiment_outputs/synthfaces_hot_partial/log.txt")


def parse_sizes(text: str):
    dense = re.search(r"Dense, left \((\d+),", text)
    sub = re.search(r"Subsampled, left \((\d+),", text)
    return int(dense.group(1)) if dense else None, int(sub.group(1)) if sub else None


def parse_partial_log(path: Path):
    text = path.read_text()
    dense_n, sub_n = parse_sizes(text)
    records = {}
    pattern = re.compile(
        r"(OT matching|Naive matching).*?Distance : (\w+) with (dense|sub) Landmarks\s+"
        r"Number of errors : (\d+)\s+Error rate = ([0-9.]+)",
        re.DOTALL,
    )
    for match in pattern.finditer(text):
        variant = "OT" if match.group(1).startswith("OT") else "Naive"
        dist = match.group(2)
        subset = "dense" if match.group(3) == "dense" else "sub"
        errors = int(match.group(4))
        rate = float(match.group(5))
        records.setdefault(dist, {}).setdefault(subset, {})[variant] = (
            errors,
            rate * 100,
        )
    return records, dense_n, sub_n


def parse_hot_log(path: Path):
    text = path.read_text()
    dense_n, sub_n = parse_sizes(text)
    records = {}
    method_pattern = re.compile(
        r"^(CorrectedLine|SymmetricEpipolar) (dense|sub) -> (dense|sub)$", re.MULTILINE
    )
    mismatch_pattern = re.compile(r"Point-level mismatch: ([0-9.]+)")
    for m in method_pattern.finditer(text):
        method, left, right = m.group(1), m.group(2), m.group(3)
        if left != right:
            continue  # unequal counts, skip
        subset = left
        after = text[m.end():]
        mismatch_match = mismatch_pattern.search(after)
        if not mismatch_match:
            continue
        mismatch = float(mismatch_match.group(1))
        n_pts = dense_n if subset == "dense" else sub_n
        errors = round(mismatch * n_pts) if n_pts is not None else None
        records.setdefault(method, {}).setdefault(subset, {})["HOT"] = (
            errors,
            mismatch * 100,
        )
    return records


def merge_records(partial_rec, hot_rec):
    merged = {}
    for dist, subsets in partial_rec.items():
        merged.setdefault(dist, {})
        for subset, variants in subsets.items():
            merged[dist].setdefault(subset, {}).update(variants)
    for dist, subsets in hot_rec.items():
        merged.setdefault(dist, {})
        for subset, variants in subsets.items():
            merged[dist].setdefault(subset, {}).update(variants)
    return merged


def fmt(val):
    return "--" if val is None else str(val)


def fmt_pct(val):
    return "--" if val is None else f"{val:.0f}\\%"


def method_label(name: str) -> str:
    mapping = {
        "SymmetricEpipolar": "$d^{\\text{epi}}$",
        "CorrectedLine": "$d^{\\text{ray}}$",
    }
    return mapping.get(name, name)


def build_table(data, n_dense, n_sub):
    lines = [
        "\\begin{tabular}{|l|c|c|c|c|c|c|}",
        "\\hline",
        f"\\textbf{{$c$}} & \\multicolumn{{3}}{{c|}}{{Full ($N={n_dense}$)}} & "
        f"\\multicolumn{{3}}{{c|}}{{Sub ($N={n_sub}$)}} \\\\",
        "\\cline{2-7}",
        " & Naive & OT & HOT & Naive & OT & HOT \\\\",
        "\\hline",
    ]
    for method in ["SymmetricEpipolar", "CorrectedLine"]:
        md = data.get(method, {})
        dense = md.get("dense", {})
        sub = md.get("sub", {})
        counts = [
            fmt(dense.get("Naive", (None, None))[0]),
            fmt(dense.get("OT", (None, None))[0]),
            fmt(dense.get("HOT", (None, None))[0]),
            fmt(sub.get("Naive", (None, None))[0]),
            fmt(sub.get("OT", (None, None))[0]),
            fmt(sub.get("HOT", (None, None))[0]),
        ]
        pcts = [
            fmt_pct(dense.get("Naive", (None, None))[1]),
            fmt_pct(dense.get("OT", (None, None))[1]),
            fmt_pct(dense.get("HOT", (None, None))[1]),
            fmt_pct(sub.get("Naive", (None, None))[1]),
            fmt_pct(sub.get("OT", (None, None))[1]),
            fmt_pct(sub.get("HOT", (None, None))[1]),
        ]
        lines.append(f"\\multirow{{2}}{{*}}{{{method_label(method)}}}")
        lines.append(" & " + " & ".join(counts) + " \\\\")
        lines.append(" & " + " & ".join(pcts) + " \\\\")
        lines.append("\\hline")
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def main():
    if not LOG_PARTIAL.exists():
        raise SystemExit(f"Missing log file: {LOG_PARTIAL}")
    if not LOG_HOT.exists():
        raise SystemExit(f"Missing log file: {LOG_HOT}")

    partial_rec, n_dense, n_sub = parse_partial_log(LOG_PARTIAL)
    hot_rec = parse_hot_log(LOG_HOT)
    data = merge_records(partial_rec, hot_rec)
    latex = build_table(data, n_dense, n_sub)
    out_path = LOG_HOT.parent / "face_match_table.tex"
    out_path.write_text(latex)
    print(f"Saved table to {out_path}")


if __name__ == "__main__":
    main()
