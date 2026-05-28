#!/usr/bin/env python3
"""
Gesture classifier — quality check, training, and evaluation in one step.

Usage:
    python train.py               # interactive: prompts before removing flagged samples
    python train.py --clean       # auto-remove all flagged samples without prompting
    python train.py --no-clean    # skip quality check, train on data as-is

Output:
    trained_model/gesture_model.pkl   — sklearn pipeline (scaler + MLP)
    trained_model/labels.json         — ordered list of class names

Requires:
    pip install scikit-learn joblib matplotlib
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.widgets import Button
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

import numpy as np
import joblib
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DATASET_DIR, MODEL_DIR

IQR_FACTOR  = 3.0
ZERO_THRESH = 0.01

# Hand skeleton connections (same topology as live overlay)
_HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]
_FINGERTIPS = {4, 8, 12, 16, 20}
_KNUCKLES   = {5, 9, 13, 17}

_LM_NAMES = {
    0:  "wrist",
    1:  "thumb-cmc",   2:  "thumb-mcp",   3:  "thumb-ip",    4:  "thumb-tip",
    5:  "index-mcp",   6:  "index-pip",   7:  "index-dip",   8:  "index-tip",
    9:  "mid-mcp",    10:  "mid-pip",    11:  "mid-dip",     12:  "mid-tip",
    13: "ring-mcp",   14:  "ring-pip",   15:  "ring-dip",    16:  "ring-tip",
    17: "pinky-mcp",  18:  "pinky-pip",  19:  "pinky-dip",   20:  "pinky-tip",
}
_AXES = ['x', 'y', 'z']


# ---------- Visualisation helpers ---------------------------------------------

def _lm_xyz(row: np.ndarray) -> np.ndarray:
    return row.reshape(21, 3)


def _z_to_sizes(z: np.ndarray, s_near: float = 120, s_far: float = 6) -> np.ndarray:
    """Map z values to dot sizes: closer (lower z) → larger dot."""
    z_min, z_max = z.min(), z.max()
    span = z_max - z_min
    if span < 1e-6:
        return np.full_like(z, (s_near + s_far) / 2)
    t = (z - z_min) / span          # 0 = closest, 1 = furthest
    return s_near + t * (s_far - s_near)


def _outlier_lms(row: np.ndarray, low: np.ndarray, hi: np.ndarray) -> set[int]:
    """Landmark indices where at least one axis is outside the IQR bounds."""
    flags = (row < low) | (row > hi)
    return {int(d) // 3 for d in np.where(flags)[0]}


def _outlier_detail_lines(
    row: np.ndarray, low: np.ndarray, hi: np.ndarray,
    iqr: np.ndarray, q1: np.ndarray, q3: np.ndarray,
) -> list[str]:
    """One plain-language line per outlying dimension."""
    dims  = np.where((row < low) | (row > hi))[0]
    lines = []
    for d in dims:
        val  = row[d]
        lm   = _LM_NAMES[d // 3]
        axis = _AXES[d % 3]
        if iqr[d] < 1e-9:
            continue
        typ_lo = q1[d]
        typ_hi = q3[d]
        if val > hi[d]:
            excess = (val - hi[d]) / iqr[d]
            word   = "slightly" if excess < 0.5 else "notably" if excess < 2.0 else "far"
            lines.append(
                f"• {lm} {axis}:  {val:+.3f}   "
                f"typical range {typ_lo:+.3f} to {typ_hi:+.3f}   "
                f"{word} higher than typical"
            )
        else:
            excess = (low[d] - val) / iqr[d]
            word   = "slightly" if excess < 0.5 else "notably" if excess < 2.0 else "far"
            lines.append(
                f"• {lm} {axis}:  {val:+.3f}   "
                f"typical range {typ_lo:+.3f} to {typ_hi:+.3f}   "
                f"{word} lower than typical"
            )
    return lines


def _draw_hand(
    ax,
    xyz: np.ndarray,
    label_lines: list[str],
    normal: bool,
    highlight_lms: set[int] | None = None,
):
    """Draw one hand skeleton; dot size encodes depth (z); label below the plot."""
    line_col      = "#4a90d9" if normal else "#e05555"
    tip_col       = "#00cc66" if normal else "#ff8800"
    knk_col       = "#f0c040" if normal else "#ffaa44"
    dot_col       = "#aaaaaa" if normal else "#dddddd"
    highlight_col = "#ff44ff"   # magenta — outlying landmark

    xy   = xyz[:, :2]
    sizes = _z_to_sizes(xyz[:, 2])

    for a, b in _HAND_CONNECTIONS:
        ax.plot([xy[a, 0], xy[b, 0]], [xy[a, 1], xy[b, 1]],
                color=line_col, linewidth=1.4, zorder=1)
    for i in range(21):
        if highlight_lms and i in highlight_lms:
            c = highlight_col
        elif i in _FINGERTIPS:
            c = tip_col
        elif i in _KNUCKLES:
            c = knk_col
        else:
            c = dot_col
        ax.scatter(xy[i, 0], xy[i, 1], s=sizes[i], color=c, zorder=2)

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")

    text_col = "#444444" if normal else "#cc2222"
    ax.text(0.5, -0.04, "\n".join(label_lines),
            transform=ax.transAxes, ha="center", va="top",
            fontsize=6.5, color=text_col, multialignment="center",
            linespacing=1.4)


def _visualise_flagged(
    label: str,
    data: np.ndarray,
    flagged: list[int],
    q1: np.ndarray,
    q3: np.ndarray,
    all_outlier_counts: dict[str, int] | None = None,
) -> tuple[list[int], bool]:
    """
    Show each outlier one at a time, reusing a single window.
    Returns (indices_to_remove, remove_all_remaining).
    remove_all_remaining=True signals the caller to auto-remove outliers
    from all subsequent labels without further review.
    """
    if not _HAS_MPL:
        print("  [visualise] matplotlib not installed — skipping.")
        return [], False

    iqr = q3 - q1
    low = q1 - IQR_FACTOR * iqr
    hi  = q3 + IQR_FACTOR * iqr

    normal_idx = [i for i in range(len(data)) if i not in set(flagged)]
    n_ref      = min(5, len(normal_idx))
    step       = max(1, len(normal_idx) // n_ref) if n_ref else 1
    ref_idx    = normal_idx[::step][:n_ref]

    to_remove:          list[int] = []
    remove_all_remaining: bool    = False

    # Create one figure for the whole review session
    fig = plt.figure(figsize=(14, 9))
    plt.show(block=False)

    for sample_num, idx in enumerate(flagged):
        decision = [None]

        # Clear and rebuild the figure contents
        fig.clf()
        fig.patch.set_facecolor("#f8f8f8")
        fig.suptitle(
            f"'{label}'   —   Outlier {sample_num + 1} of {len(flagged)}\n"
            f"Magenta dots = landmark(s) that triggered the flag",
            fontsize=10, fontweight="bold", y=0.97,
        )

        n_cols = max(5, n_ref)
        gs = gridspec.GridSpec(
            2, n_cols, figure=fig,
            height_ratios=[1, 2],
            hspace=0.15, wspace=0.25,
            top=0.88, bottom=0.22, left=0.04, right=0.96,
        )

        # Top row: normal reference skeletons
        for col, ref in enumerate(ref_idx):
            ax = fig.add_subplot(gs[0, col])
            _draw_hand(ax, _lm_xyz(data[ref]), [f"normal  #{ref}"], normal=True)
        for col in range(len(ref_idx), n_cols):
            fig.add_subplot(gs[0, col]).axis("off")

        # Bottom row: the outlier, centred across middle 3 columns
        margin = (n_cols - 3) // 2
        ax_out = fig.add_subplot(gs[1, margin : margin + 3])
        hl_lms = _outlier_lms(data[idx], low, hi)
        _draw_hand(ax_out, _lm_xyz(data[idx]), [], normal=False,
                   highlight_lms=hl_lms)

        # Plain-language explanation text below the skeleton
        detail = _outlier_detail_lines(data[idx], low, hi, iqr, q1, q3)
        detail_txt = (
            f"Sample #{idx}  —  {len(detail)} outlying dimension(s):\n\n"
            + "\n".join(detail)
        ) if detail else f"Sample #{idx}  —  outlier (no dimension detail available)"

        fig.text(0.5, 0.195, detail_txt,
                 ha="center", va="top", fontsize=8.5,
                 color="#aa1111", family="monospace", linespacing=1.6)

        # Buttons — must be recreated after fig.clf()
        ax_keep       = fig.add_axes([0.06, 0.04, 0.17, 0.08])
        ax_remove     = fig.add_axes([0.26, 0.04, 0.17, 0.08])
        ax_remove_all = fig.add_axes([0.46, 0.04, 0.25, 0.08])
        ax_skip       = fig.add_axes([0.74, 0.04, 0.20, 0.08])

        btn_keep       = Button(ax_keep,       "Keep sample",
                                color="#d4edda", hovercolor="#a8d5b5")
        btn_remove     = Button(ax_remove,     "Remove sample",
                                color="#f8d7da", hovercolor="#e8a0a5")
        btn_remove_all = Button(ax_remove_all, "Remove all remaining",
                                color="#f5c6cb", hovercolor="#dc7b84")
        btn_skip       = Button(ax_skip,       "Skip remaining",
                                color="#fff3cd", hovercolor="#ffe599")

        def _on_keep(_, d=decision):
            d[0] = "keep"

        def _on_remove(_, d=decision):
            d[0] = "remove"

        def _on_remove_all(_, d=decision):
            d[0] = "remove_all"

        def _on_skip(_, d=decision):
            d[0] = "skip"

        btn_keep.on_clicked(_on_keep)
        btn_remove.on_clicked(_on_remove)
        btn_remove_all.on_clicked(_on_remove_all)
        btn_skip.on_clicked(_on_skip)

        fig.canvas.draw()
        fig.canvas.flush_events()

        # Block until a button is clicked or the window is closed
        while decision[0] is None:
            if not plt.fignum_exists(fig.number):
                decision[0] = "keep"
                break
            plt.pause(0.05)

        if decision[0] == "remove":
            to_remove.append(idx)

        elif decision[0] == "remove_all":
            to_remove.extend(flagged[sample_num:])   # current + all remaining
            remove_all_remaining = True
            print(f"\n  Removing all remaining outliers from '{label}' "
                  f"and all subsequent gestures.")
            if all_outlier_counts:
                print("  Outlier counts per gesture (initial snapshot):")
                for lbl, cnt in sorted(all_outlier_counts.items(),
                                       key=lambda kv: kv[0]):
                    marker = "  ← current" if lbl == label else ""
                    print(f"    {lbl:24s}  {cnt:3d} outlier(s){marker}")
            break

        elif decision[0] == "skip":
            skipped = flagged[sample_num + 1:]
            if skipped:
                print(f"\n  Skipped {len(skipped)} remaining outlier(s) for "
                      f"'{label}' — kept without review:")
                for rem in skipped:
                    dims = np.where((data[rem] < low) | (data[rem] > hi))[0]
                    names = ", ".join(
                        f"{_LM_NAMES[d//3]}-{_AXES[d%3]}" for d in dims[:3]
                    )
                    if len(dims) > 3:
                        names += f" +{len(dims)-3} more"
                    print(f"    #{rem:4d}  {names}")
            break
        # "keep" or window closed → next outlier

    if plt.fignum_exists(fig.number):
        plt.close(fig)

    return to_remove, remove_all_remaining


# ---------- Data I/O ----------------------------------------------------------

def load_label(label_dir: Path) -> tuple[np.ndarray, list[tuple[Path, int]]]:
    """Load all session CSVs for one label → (N×63 array, provenance list)."""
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
    lines = path.read_text().splitlines()
    kept  = [ln for i, ln in enumerate(lines) if i not in rows_to_drop]
    path.write_text("\n".join(kept) + ("\n" if kept else ""))


# ---------- Quality checks ----------------------------------------------------

def find_near_zero(data: np.ndarray) -> np.ndarray:
    return np.linalg.norm(data, axis=1) < ZERO_THRESH


def find_outliers(data: np.ndarray) -> np.ndarray:
    if len(data) < 4:
        return np.zeros(len(data), dtype=bool)
    q1  = np.percentile(data, 25, axis=0)
    q3  = np.percentile(data, 75, axis=0)
    iqr = q3 - q1
    low = q1 - IQR_FACTOR * iqr
    hi  = q3 + IQR_FACTOR * iqr
    return np.any((data < low) | (data > hi), axis=1)


# ---------- Quality check + optional clean ------------------------------------

def quality_check(
    dataset_dir: Path,
    labels: list[str],
    auto_clean: bool,
    skip_clean: bool,
) -> dict[str, tuple[np.ndarray, list]]:

    print(f"\n{'='*58}")
    print(f"  Data quality check")
    print(f"{'='*58}\n")

    # Snapshot of outlier counts per label (used for "Remove all remaining" summary)
    initial_outlier_counts: dict[str, int] = {}
    if not skip_clean:
        for lbl in labels:
            d, _ = load_label(dataset_dir / lbl)
            if len(d) >= 4:
                cnt = int(find_outliers(d).sum())
                if cnt > 0:
                    initial_outlier_counts[lbl] = cnt

    all_data: dict[str, tuple[np.ndarray, list]] = {}
    force_remove_all = False   # set True when user clicks "Remove all remaining"

    for label in labels:
        data, prov = load_label(dataset_dir / label)
        n = len(data)
        print(f"[{label}]  {n} sample(s)")

        if n == 0:
            all_data[label] = (data, prov)
            print()
            continue

        # --- Near-zero: auto-remove, no prompt needed -----------------------
        zero_idx = [int(i) for i in np.where(find_near_zero(data))[0]]
        if zero_idx and not skip_clean:
            print(f"  ✗ Auto-removing {len(zero_idx)} near-zero / "
                  f"missing-landmark sample(s)")
            to_drop: dict[Path, set[int]] = {}
            for idx in zero_idx:
                f, row = prov[idx]
                to_drop.setdefault(f, set()).add(row)
            for f, rows in to_drop.items():
                remove_rows(f, rows)
            keep = [i for i in range(len(data)) if i not in set(zero_idx)]
            data = data[keep]
            prov = [prov[i] for i in keep]
        elif zero_idx:
            print(f"  ✗ {len(zero_idx)} near-zero sample(s) found (skipped — "
                  f"use without --no-clean to remove)")

        # --- Outliers: visualise + prompt ------------------------------------
        outlier_idx = [int(i) for i in np.where(find_outliers(data))[0]]
        for i in outlier_idx:
            f, row = prov[i]
            print(f"  ⚠ {i:4d}  outlier  ← {f.name} row {row}")

        if not zero_idx and not outlier_idx:
            print("  ✓ no issues found")

        if outlier_idx and not skip_clean:
            q1 = np.percentile(data, 25, axis=0)
            q3 = np.percentile(data, 75, axis=0)

            if auto_clean or force_remove_all:
                to_remove_idx = outlier_idx
                print(f"  Auto-removing {len(outlier_idx)} outlier(s).")
            else:
                to_remove_idx, remove_all = _visualise_flagged(
                    label, data, outlier_idx, q1, q3, initial_outlier_counts
                )
                if remove_all:
                    force_remove_all = True

            if to_remove_idx:
                to_drop: dict[Path, set[int]] = {}
                for idx in to_remove_idx:
                    f, row = prov[idx]
                    to_drop.setdefault(f, set()).add(row)
                for f, rows in to_drop.items():
                    remove_rows(f, rows)
                keep = [i for i in range(len(data)) if i not in set(to_remove_idx)]
                data = data[keep]
                prov = [prov[i] for i in keep]
                print(f"  Removed {len(to_remove_idx)} outlier(s). "
                      f"{len(data)} remaining.")

        all_data[label] = (data, prov)
        print()

    # Class balance summary
    print(f"{'─'*40}")
    print("Class balance:")
    total = sum(len(d) for d, _ in all_data.values())
    for lbl in labels:
        n   = len(all_data[lbl][0])
        bar = "█" * min(36, n // max(1, total // 36))
        print(f"  {lbl:24s}  {n:5d}  {bar}")
    print(f"  {'TOTAL':24s}  {total:5d}\n")

    return all_data


# ---------- Training ----------------------------------------------------------

def build_dataset(
    all_data: dict[str, tuple[np.ndarray, list]],
    labels: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    X_parts, y_parts = [], []
    for label in labels:
        data, _ = all_data[label]
        if len(data) == 0:
            continue
        X_parts.append(data)
        y_parts.extend([label] * len(data))
    if not X_parts:
        print("[ERROR] No usable samples after quality check.")
        sys.exit(1)
    return np.vstack(X_parts), np.array(y_parts)


def train_and_report(X: np.ndarray, y: np.ndarray) -> Pipeline:
    class_names = sorted(set(y))
    n_samples   = len(X)
    n_classes   = len(class_names)
    min_per_class = min((y == c).sum() for c in class_names)

    print(f"{'='*58}")
    print(f"  Training  —  {n_samples} samples  ·  {n_classes} classes")
    print(f"{'='*58}\n")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=1000,
            random_state=42,
        )),
    ])

    # Use as many folds as possible without exceeding min samples per class
    n_splits = min(5, int(min_per_class))
    if n_splits < 2:
        print("[WARNING] Too few samples for cross-validation — skipping CV report.\n")
    else:
        print(f"Running {n_splits}-fold cross-validation …")
        cv     = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        y_pred = cross_val_predict(pipeline, X, y, cv=cv)
        print("\nCross-validation report (out-of-fold predictions):\n")
        print(classification_report(y, y_pred, target_names=class_names))

    print("Training final model on full dataset …")
    pipeline.fit(X, y)
    print("Done.\n")

    return pipeline


# ---------- Save --------------------------------------------------------------

def save_model(pipeline: Pipeline, labels: list[str], model_dir: Path):
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path  = model_dir / "gesture_model.pkl"
    labels_path = model_dir / "labels.json"
    joblib.dump(pipeline, model_path)
    labels_path.write_text(json.dumps(labels, indent=2))
    print(f"Model  → {model_path}")
    print(f"Labels → {labels_path}")


# ---------- Main --------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Gesture classifier trainer")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--clean",    action="store_true",
                       help="Auto-remove all flagged samples without prompting")
    group.add_argument("--no-clean", action="store_true",
                       help="Skip quality check and train on data as-is")
    args = ap.parse_args()

    dataset_dir = Path(DATASET_DIR)
    model_dir   = Path(MODEL_DIR)

    if not dataset_dir.exists():
        print(f"[ERROR] Dataset directory not found: {dataset_dir}")
        sys.exit(1)

    labels = sorted(d.name for d in dataset_dir.iterdir() if d.is_dir())
    if not labels:
        print("No gesture classes found. Record some samples first.")
        sys.exit(0)

    all_data = quality_check(
        dataset_dir, labels,
        auto_clean=args.clean,
        skip_clean=args.no_clean,
    )

    X, y = build_dataset(all_data, labels)
    pipeline = train_and_report(X, y)
    save_model(pipeline, sorted(set(y)), model_dir)

    print("\nRun main.py to use the classifier live.")


if __name__ == "__main__":
    main()
