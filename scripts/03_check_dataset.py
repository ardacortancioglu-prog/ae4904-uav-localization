"""
AE 4904 - Step 3: look at the dataset before training anything.

Makes 4 figures in data/dataset/figures/:
  1_map_trajectories.png  the map, the grid, and every keyframe position coloured by split
  2_class_counts.png      images per class (cell) in train / val / test
  3_samples.png           random UAV images with their cell and position
  4_conditions.png        altitude / yaw distributions per split

If the dots in figure 1 do not sit on the map, or the samples in figure 3 do not
look like the map at those positions, the labels are wrong - fix that first.
Run:  python scripts/03_check_dataset.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

DS = Path(__file__).resolve().parents[1] / "data" / "dataset"
COLORS = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green", "robustness": "tab:red"}


def main():
    grid = json.loads((DS / "grid.json").read_text())
    df = pd.concat([pd.read_csv(f) for f in DS.glob("*.csv") if f.stem in COLORS], ignore_index=True)
    fig_dir = DS / "figures"
    fig_dir.mkdir(exist_ok=True)
    W, H, cell = grid["map_width_m"], grid["map_height_m"], grid["cell_m"]

    # 1. map + trajectories
    rgb = np.asarray(Image.open(DS / "map" / "map_rgb.png"))
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(rgb, extent=[0, W, H, 0])
    for k in range(grid["n_cols"] + 1):
        ax.axvline(k * cell, color="white", lw=0.4, alpha=0.6)
    for k in range(grid["n_rows"] + 1):
        ax.axhline(k * cell, color="white", lw=0.4, alpha=0.6)
    for c in grid["classes"]:
        ax.text(c["center_x_m"], c["center_y_m"], str(c["class_idx"]), color="yellow",
                fontsize=6, ha="center", va="center")
    for s, g in df.groupby("split"):
        ax.scatter(g.x_m, g.y_m, s=3, c=COLORS[s], label=f"{s} ({g.video_id.nunique()} videos)")
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_xlabel("x east (m)"); ax.set_ylabel("y south (m)")
    ax.set_title(f"R2 map, {cell:.0f} m grid, {grid['num_classes']} classes")
    ax.legend(markerscale=4, loc="lower right")
    fig.savefig(fig_dir / "1_map_trajectories.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # 2. class counts
    main_df = df[df.split.isin(["train", "val", "test"]) & (df.class_idx >= 0)]
    counts = main_df.groupby(["class_idx", "split"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(14, 4))
    counts[[c for c in ["train", "val", "test"] if c in counts]].plot.bar(
        stacked=True, ax=ax, width=0.9, color=[COLORS[c] for c in ["train", "val", "test"] if c in counts])
    ax.set_xlabel("class (grid cell)"); ax.set_ylabel("images")
    ax.set_title("Images per class - very small classes will be hard to learn")
    ax.tick_params(axis="x", labelsize=6)
    fig.savefig(fig_dir / "2_class_counts.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    # 3. samples
    smp = df.sample(min(12, len(df)), random_state=0)
    fig, axes = plt.subplots(3, 4, figsize=(16, 7))
    for ax, r in zip(axes.flat, smp.itertuples()):
        ax.imshow(Image.open(DS / r.image))
        ax.set_title(f"{r.split} | class {r.class_idx}\n"
                     f"x={r.x_m:.0f} y={r.y_m:.0f} m | {r.alt_agl_m:.0f} m AGL", fontsize=8)
        ax.axis("off")
    fig.savefig(fig_dir / "3_samples.png", dpi=110, bbox_inches="tight"); plt.close(fig)

    # 4. conditions
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    for s, g in df.groupby("split"):
        for ax, col in zip(axes, ["alt_agl_m", "yaw_deg", "pitch_deg"]):
            ax.hist(g[col].dropna(), bins=30, alpha=0.5, color=COLORS[s], label=s, density=True)
            ax.set_title(col)
    axes[0].legend()
    fig.savefig(fig_dir / "4_conditions.png", dpi=110, bbox_inches="tight"); plt.close(fig)

    print(df.groupby("split").agg(images=("image", "size"), videos=("video_id", "nunique"),
                                  classes=("class_idx", lambda c: c[c >= 0].nunique())))
    print(f"Figures saved in {fig_dir}")


if __name__ == "__main__":
    main()
