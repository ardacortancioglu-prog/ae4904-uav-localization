"""
AE 4904 - Step 4b: new grid-cell labels for another cell size (experiment E2), without new images.

    python scripts/04_relabel_cells.py --cell-m 400
    python scripts/04_relabel_cells.py --cell-m 750

Re-running 02_build_dataset.py would re-encode all 132k JPEGs for every cell size.
Only the cell labels depend on the cell size, so this script reads the CSVs of
data/dataset/, recomputes the cell columns from the true position (x_m, y_m) in
the same way as 02, and writes data/dataset_cell<N>/ with:
    train/val/test/robustness.csv   same rows and same split, new cell labels;
                                    'image' points to the existing JPEGs (absolute path)
    grid.json                       the new grid (cell centres for the decoder)
Train on it with:  python scripts/05_train.py --model H --data data/dataset_cell400
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "data" / "dataset"
SPLITS = ["train", "val", "test", "robustness"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cell-m", type=float, required=True)
    a = p.parse_args()
    cell = a.cell_m
    out = PROJECT / "data" / f"dataset_cell{cell:.0f}"
    out.mkdir(parents=True, exist_ok=True)

    old_grid = json.loads((SRC / "grid.json").read_text())
    W, H = old_grid["map_width_m"], old_grid["map_height_m"]
    n_cols, n_rows = math.ceil(W / cell), math.ceil(H / cell)

    # ---- new cell columns, same formulas as 02_build_dataset.add_position_labels
    tables = {}
    for s in SPLITS:
        df = pd.read_csv(SRC / f"{s}.csv")
        df["image"] = [str(SRC / p) for p in df["image"]]          # reuse the existing JPEGs
        df["cell_col"] = np.floor(df["x_m"] / cell).astype(int)
        df["cell_row"] = np.floor(df["y_m"] / cell).astype(int)
        df["cell_off_x"] = df["x_m"] / cell - df["cell_col"]       # position inside the cell, 0..1
        df["cell_off_y"] = df["y_m"] / cell - df["cell_row"]
        df["cell_id"] = df["cell_row"] * n_cols + df["cell_col"]
        tables[s] = df

    # ---- a class for every cell that appears in train (as in 02)
    train_cells = sorted(tables["train"]["cell_id"].unique())
    cell_to_class = {int(c): i for i, c in enumerate(train_cells)}
    for s, df in tables.items():
        df["class_idx"] = df["cell_id"].map(cell_to_class).fillna(-1).astype(int)
        df.to_csv(out / f"{s}.csv", index=False)

    classes = []
    for c, i in cell_to_class.items():
        r, col = divmod(c, n_cols)
        classes.append({"class_idx": i, "cell_id": c, "cell_row": r, "cell_col": col,
                        "center_x_m": (col + 0.5) * cell, "center_y_m": (r + 0.5) * cell})
    grid = {**{k: v for k, v in old_grid.items() if k != "classes"},
            "cell_m": cell, "n_cols": n_cols, "n_rows": n_rows, "num_classes": len(classes),
            "classes": classes}
    (out / "grid.json").write_text(json.dumps(grid, indent=2))
    shutil.copy(SRC / "videos.csv", out / "videos.csv")

    counts = tables["train"]["class_idx"].value_counts()
    print(f"{cell:.0f} m cells: {len(classes)} classes seen in train, "
          f"{int((counts >= 50).sum())} with >= 50 training images -> {out}")


if __name__ == "__main__":
    main()
