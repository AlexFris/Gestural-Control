#!/usr/bin/env python3
"""
Inspect and prepare the gesture dataset.

Usage:
    python prepare_dataset.py               # report only
    python prepare_dataset.py --fix         # remove flagged samples interactively
    python prepare_dataset.py --merge       # write merged training_data.csv
    python prepare_dataset.py --fix --merge # both

Checks per class:
  - Near-zero feature vectors  (likely corrupt / hand not detected)
  - Outliers per dimension     (IQR × IQR_FACTOR from Q1 / Q3)
  - Class balance summary
"""

from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from config import DATASET_DIR

IQR_FACTOR = 3.0   # how many IQR widths beyond Q1/Q3 counts as an outlier


# ---------- I/O helpers -------------------------------------------------------

def load_label(label_dir: Path) -> tuple[np.ndarray, list[tuple[Path, int]]]:
    """
    Load all session CSVs for one label.
    Returns (N×63 float32 array, list of (session_path, row_index) provenance).
    """
    rows, prov = [], []
    for f in sorted(label_dir.glob("session_*.csv")):
        with open(f) as fp:
            for i, line in enumerate(fp):
                line = line.strip()
                if not line:
                    continue
                try:
                    vals = [float(v) for v in line.split(",")]
                except ValueError:
                    continue
                if len(vals) == 63:
                    rows.append(vals)
                    prov.append((f, i))
    if not rows:
        return np.empty((0, 63), dtype=np.float32), []
    return np.array(rows, dtype=np.float32), prov


def remove_rows(path: Path, rows_to_drop: set[int]):
    """Rewrite a session CSV, skipping the given row indices."""
    lines = path.read_text().splitlines()
    kept  = [ln for i, ln in enumerate(lines) if i not in rows_to_drop]
    path.write_text("\n".join(kept) + ("\n" if kept else ""))


# ---------- Analysis ----------------------------------------------------------

def find_near_zero(data: np.ndarray, thresh: float = 0.01) -> np.ndarray:
    """Boolean mask: True = feature vector has near-zero norm (likely corrupt)."""
    return np.linalg.norm(data, axis=1) < thresh


def find_outliers(data: np.ndarray) -> np.ndarray:
    """Boolean mask: True = at least one feature dimension is an IQR outlier."""
    if len(data) < 4:
        return np.zeros(len(data), dtype=bool)
    q1  = np.percentile(data, 25, axis=0)
    q3  = np.percentile(data, 75, axis=0)
    iqr = q3 - q1
    low = q1 - IQR_FACTOR * iqr
    hi  = q3 + IQR_FACTOR * iqr
    return np.any((data < low) | (data > hi), axis=1)


# ---------- Main --------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Gesture dataset inspector")
    ap.add_argument("--fix",   action="store_true",
                    help="Interactively remove flagged samples")
    ap.add_argument("--merge", action="store_true",
                    help="Write merged training_data.csv")
    args = ap.parse_args()

    dataset_dir = Path(DATASET_DIR)
    if not dataset_dir.exists():
        print(f"[ERROR] Dataset directory not found: {dataset_dir}")
        sys.exit(1)

    labels = sorted(d.name for d in dataset_dir.iterdir() if d.is_dir())
    if not labels:
        print("No label directories found — record some samples first.")
        sys.exit(0)

    print(f"\n{'='*56}")
    print(f"  Gesture dataset  —  {dataset_dir.resolve()}")
    print(f"{'='*56}\n")

    all_data: dict[str, np.ndarray] = {}
    all_prov: dict[str, list]       = {}

    for label in labels:
        data, prov = load_label(dataset_dir / label)
        all_data[label] = data
        all_prov[label] = prov
        n = len(data)
        print(f"[{label}]  {n} sample(s)")

        if n == 0:
            continue

        zero_mask    = find_near_zero(data)
        outlier_mask = find_outliers(data)
        # Outlier flag should not double-count already-zero vectors
        outlier_only = outlier_mask & ~zero_mask

        flagged: list[tuple[int, str]] = []   # (sample_idx, reason)
        for i in np.where(zero_mask)[0]:
            print(f"  ✗ sample {i:4d}  near-zero vector  ← "
                  f"{all_prov[label][i][0].name} row {all_prov[label][i][1]}")
            flagged.append((int(i), "zero"))
        for i in np.where(outlier_only)[0]:
            print(f"  ⚠ sample {i:4d}  outlier           ← "
                  f"{all_prov[label][i][0].name} row {all_prov[label][i][1]}")
            flagged.append((int(i), "outlier"))

        if not flagged:
            print("  ✓ no issues found")

        # ------ interactive fix ------
        if args.fix and flagged:
            print(f"\n  {len(flagged)} issue(s) flagged for '{label}'.")
            ans = input("  Remove ALL flagged samples for this label? [y/N] ").strip().lower()
            if ans == "y":
                # Group by file and collect row indices to drop
                to_drop: dict[Path, set[int]] = {}
                for idx, _ in flagged:
                    f, row = all_prov[label][idx]
                    to_drop.setdefault(f, set()).add(row)
                for f, rows in to_drop.items():
                    remove_rows(f, rows)
                print(f"  Removed {len(flagged)} sample(s) from '{label}'.")
            else:
                print("  Skipped.")

        print()

    # ------ class balance ------
    print(f"{'─'*40}")
    print("Class balance:")
    total = sum(len(d) for d in all_data.values())
    for lbl in labels:
        n   = len(all_data[lbl])
        bar = "█" * min(36, n // max(1, total // 36))
        print(f"  {lbl:24s}  {n:5d}  {bar}")
    print(f"  {'TOTAL':24s}  {total:5d}")

    # ------ merge ------
    if args.merge:
        out = dataset_dir / "training_data.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label"] + [f"f{i}" for i in range(63)])
            for lbl in labels:
                for row in all_data[lbl]:
                    w.writerow([lbl] + [f"{v:.6f}" for v in row])
        print(f"\nMerged dataset → {out}  ({total} rows, {len(labels)} classes)")

    print()


if __name__ == "__main__":
    main()
