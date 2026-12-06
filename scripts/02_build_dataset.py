"""
AE 4904 - Step 2: turn the raw sat2uav output into a train / val / test dataset.

Each sample = one UAV keyframe image + where the UAV was on the map.
Two kinds of labels are written for every image, one per approach:

  (a) classification : the map is cut into square cells (default 500 m).
                       class_idx = which cell the UAV is over.
                       cell_off_x, cell_off_y in [0, 1] = where inside that cell
                       (for the hybrid model: cell + offset -> refined position).
  (c) regression     : x_norm, y_norm in [0, 1] = UAV position on the map
                       (0,0 = top-left / north-west corner). x_m, y_m are the same in metres.

Splitting is done BY VIDEO (70 / 15 / 15). The 30 keyframes of one video are
almost identical, so splitting by frame would leak test images into training.
The robustness videos become a separate 'robustness' split (never trained on).

Run (from the Project folder):
    python scripts/02_build_dataset.py
Output: data/dataset/
    images/<split>/<video_id>/<frame>.jpg
    train.csv  val.csv  test.csv  robustness.csv  (one row per image)
    videos.csv          one row per video with all its XML metadata
    map/imagery.tif     the reference map,  map/map_rgb.png  (RGB preview)
    grid.json           cell size, which cells are classes, cell centres
    dataset_info.json   counts and settings
"""
import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]

FRAME_FIELDS = {  # XML tag -> csv column
    "Lat": "lat", "Lon": "lon",
    "AltitudeAGLM": "alt_agl_m", "AltitudeMSLM": "alt_msl_m",
    "YawDeg": "yaw_deg", "PitchDeg": "pitch_deg", "SpeedMPS": "speed_mps",
}


# ---------------------------------------------------------------- XML parsing
def parse_video_xml(xml_path):
    """Return (video_metadata_dict, list_of_keyframe_dicts) or None if not a sat2uav XML."""
    root = ET.parse(xml_path).getroot()
    if not root.tag.endswith("UAVFootageMetadata"):
        return None
    meta = {}
    for section in root:
        if section.tag == "TelemetryFrames":
            continue
        for el in section.iter():
            if el is not section and len(el) == 0 and el.text and el.text.strip():
                meta[f"{section.tag}.{el.tag}"] = el.text.strip()

    frames = []
    for fr in root.find("TelemetryFrames").findall("Frame"):
        png = fr.get("keyframePng")
        if not png:                      # only keyframes have an image
            continue
        d = {"frame_index": int(fr.get("index")), "time_sec": float(fr.get("timeSec", "nan")), "png": png}
        for tag, col in FRAME_FIELDS.items():
            el = fr.find(tag)
            d[col] = float(el.text) if el is not None and el.text else float("nan")
        frames.append(d)
    return meta, frames


def find_png(xml_path, png):
    """keyframePng may be a bare file name or a relative path - try the usual places."""
    xml_path = Path(xml_path)
    name = Path(png).name
    for c in (xml_path.parent / png, xml_path.parent / xml_path.stem / png, xml_path.parent / xml_path.stem / name):
        if c.exists():
            return c
    hits = list(xml_path.parent.glob(f"**/{name}"))
    same_video = [h for h in hits if h.parent.name == xml_path.stem]
    if same_video:
        return same_video[0]
    return hits[0] if len(hits) == 1 else None


def collect_videos(folder, tag):
    """All sat2uav videos under folder -> (videos list, frames DataFrame)."""
    videos, rows = [], []
    for xml in sorted(Path(folder).glob("**/*.xml")):
        if xml.name.startswith("_"):
            continue
        parsed = parse_video_xml(xml)
        if parsed is None:
            continue
        meta, frames = parsed
        rel = xml.relative_to(folder)
        video_id = "__".join(rel.with_suffix("").parts)        # chunk_00__R2_v000_...
        videos.append({"video_id": video_id, "source": tag, "xml": str(xml), **meta})
        for f in frames:
            src = find_png(xml, f.pop("png"))
            if src is None:
                print(f"  ! keyframe image missing for {video_id} frame {f['frame_index']}, skipped")
                continue
            rows.append({"video_id": video_id, "src": str(src), **f})
    return videos, pd.DataFrame(rows)


# ---------------------------------------------------------------- map / geo
class Map:
    def __init__(self, tif):
        import rasterio
        from pyproj import Transformer
        with rasterio.open(tif) as ds:
            self.crs = ds.crs
            self.left, self.bottom, self.right, self.top = ds.bounds
            self.res_x, self.res_y = ds.res
            self.width_px, self.height_px = ds.width, ds.height
            rgb = ds.read([1, 2, 3])
        self.rgb = np.moveaxis(rgb, 0, -1)
        self.width_m = self.right - self.left
        self.height_m = self.top - self.bottom
        self._to_map = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        self._to_ll = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)

    def latlon_to_xy(self, lat, lon):
        """-> metres from the top-left corner (x to the east, y to the south)."""
        e, n = self._to_map.transform(np.asarray(lon), np.asarray(lat))
        return np.asarray(e) - self.left, self.top - np.asarray(n)

    def xy_to_latlon(self, x, y):
        lon, lat = self._to_ll.transform(np.asarray(x) + self.left, self.top - np.asarray(y))
        return lat, lon


def add_position_labels(df, m, cell_m):
    x, y = m.latlon_to_xy(df["lat"].values, df["lon"].values)
    df["x_m"], df["y_m"] = x, y
    df["x_norm"], df["y_norm"] = x / m.width_m, y / m.height_m
    df["pixel_col"], df["pixel_row"] = x / m.res_x, y / m.res_y
    df["cell_col"] = np.floor(x / cell_m).astype(int)
    df["cell_row"] = np.floor(y / cell_m).astype(int)
    df["cell_off_x"] = x / cell_m - df["cell_col"]          # position inside the cell, 0..1
    df["cell_off_y"] = y / cell_m - df["cell_row"]
    inside = (x >= 0) & (y >= 0) & (x < m.width_m) & (y < m.height_m)
    if (~inside).any():
        print(f"  ! {int((~inside).sum())} frames fall outside the map and are dropped")
    return df[inside].copy()


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(PROJECT / "data" / "raw" / "R2"))
    p.add_argument("--out", default=str(PROJECT / "data" / "dataset"))
    p.add_argument("--cell-m", type=float, default=500.0, help="Grid cell size for classification (m)")
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--img-width", type=int, default=0, help="Resize images to this width (0 = keep)")
    p.add_argument("--jpg-quality", type=int, default=95)
    a = p.parse_args()

    raw, out = Path(a.raw), Path(a.out)
    tifs = list((raw / "scene").glob("**/imagery.tif"))
    if not tifs:
        sys.exit(f"No imagery.tif under {raw / 'scene'} - run 01_generate_data.py first.")
    if out.exists():
        shutil.rmtree(out)
    (out / "map").mkdir(parents=True)

    print("Loading map ...")
    m = Map(tifs[0])
    shutil.copy(tifs[0], out / "map" / "imagery.tif")
    Image.fromarray(m.rgb.astype(np.uint8)).save(out / "map" / "map_rgb.png")
    print(f"  {m.width_m:.0f} m x {m.height_m:.0f} m, {m.res_x:.2f} m/px, CRS {m.crs}")

    print("Reading videos ...")
    videos, frames = collect_videos(raw / "train_videos", "main")
    if frames.empty:
        sys.exit("No keyframes found in data/raw/R2/train_videos.")
    rv, rf = collect_videos(raw / "robustness_videos", "robustness") if (raw / "robustness_videos").exists() else ([], pd.DataFrame())
    print(f"  main: {len(videos)} videos / {len(frames)} keyframes   robustness: {len(rv)} videos / {len(rf)} keyframes")

    # ---- split by video
    ids = sorted({v["video_id"] for v in videos})
    random.Random(a.seed).shuffle(ids)
    n_val, n_test = round(len(ids) * a.val), round(len(ids) * a.test)
    split_of = {v: "test" for v in ids[:n_test]}
    split_of.update({v: "val" for v in ids[n_test:n_test + n_val]})
    split_of.update({v: "train" for v in ids[n_test + n_val:]})
    frames["split"] = frames["video_id"].map(split_of)
    if not rf.empty:
        rf["split"] = "robustness"
        frames = pd.concat([frames, rf], ignore_index=True)
    for v in videos:
        v["split"] = split_of[v["video_id"]]
    for v in rv:
        v["split"] = "robustness"

    # ---- labels
    frames = add_position_labels(frames, m, a.cell_m)
    n_cols, n_rows = math.ceil(m.width_m / a.cell_m), math.ceil(m.height_m / a.cell_m)
    frames["cell_id"] = frames["cell_row"] * n_cols + frames["cell_col"]
    train_cells = sorted(frames.loc[frames.split == "train", "cell_id"].unique())
    cell_to_class = {int(c): i for i, c in enumerate(train_cells)}
    frames["class_idx"] = frames["cell_id"].map(cell_to_class).fillna(-1).astype(int)

    classes = []
    for c, i in cell_to_class.items():
        r, col = divmod(c, n_cols)
        cx, cy = (col + 0.5) * a.cell_m, (r + 0.5) * a.cell_m
        lat, lon = m.xy_to_latlon(cx, cy)
        classes.append({"class_idx": i, "cell_id": c, "cell_row": r, "cell_col": col,
                        "center_x_m": cx, "center_y_m": cy, "center_lat": float(lat), "center_lon": float(lon)})

    # ---- images
    print("Writing images ...")
    new_paths = []
    for i, r in enumerate(frames.itertuples()):
        rel = Path("images") / r.split / r.video_id / f"{r.frame_index:05d}.jpg"
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        im = Image.open(r.src).convert("RGB")
        if a.img_width and im.width != a.img_width:
            im = im.resize((a.img_width, round(im.height * a.img_width / im.width)), Image.BILINEAR)
        im.save(out / rel, quality=a.jpg_quality)
        new_paths.append(rel.as_posix())
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(frames)}")
    frames["image"] = new_paths

    # ---- write tables
    cols = ["image", "split", "video_id", "frame_index", "time_sec",
            "class_idx", "cell_id", "cell_row", "cell_col", "cell_off_x", "cell_off_y",
            "x_norm", "y_norm", "x_m", "y_m", "pixel_col", "pixel_row",
            "lat", "lon", "alt_agl_m", "alt_msl_m", "yaw_deg", "pitch_deg", "speed_mps"]
    for s in ["train", "val", "test", "robustness"]:
        part = frames[frames.split == s]
        if len(part):
            part[cols].to_csv(out / f"{s}.csv", index=False)
    pd.DataFrame(videos + rv).drop(columns=["xml"]).to_csv(out / "videos.csv", index=False)

    grid = {"cell_m": a.cell_m, "n_cols": n_cols, "n_rows": n_rows, "num_classes": len(classes),
            "map_width_m": m.width_m, "map_height_m": m.height_m, "map_res_m": m.res_x,
            "map_crs": str(m.crs), "map_top_left_easting": m.left, "map_top_left_northing": m.top,
            "note": "x to the east, y to the south, origin = top-left corner of map/imagery.tif",
            "classes": classes}
    (out / "grid.json").write_text(json.dumps(grid, indent=2))

    counts = frames.groupby("split").agg(images=("image", "size"), videos=("video_id", "nunique"))
    unseen = frames[(frames.class_idx < 0)].groupby("split").size().to_dict()
    info = {"splits": counts.to_dict(orient="index"), "num_classes": len(classes), "cell_m": a.cell_m,
            "images_in_cells_not_seen_in_train": unseen, "split_seed": a.seed,
            "split_rule": "by video", "val_frac": a.val, "test_frac": a.test}
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2))

    print("\n", counts.to_string())
    print(f"\n{len(classes)} classes ({a.cell_m:.0f} m cells, {n_cols}x{n_rows} grid).")
    if unseen:
        print(f"Images whose cell never appears in train (class_idx = -1): {unseen}")
    print(f"Dataset written to {out}\nNext:  python scripts/03_check_dataset.py")


if __name__ == "__main__":
    main()
