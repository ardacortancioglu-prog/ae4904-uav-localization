"""
AE 4904 - Step 6: classical baseline - feature matching against the map (no learning, CPU only).

    python scripts/06_feature_baseline.py                 # SIFT, 300 test images, R = 250 / 1000 / 2000 m
    python scripts/06_feature_baseline.py --n 20 --radii 250     # quick smoke test
    python scripts/06_feature_baseline.py --methods sift,orb     # also ORB
    python scripts/06_feature_baseline.py --split robustness     # harder conditions -> runs/feature_baseline_robustness/

Classical localization needs a rough idea of where the UAV is (a "prior", e.g. from dead
reckoning) and searches the map only around it. We simulate a prior that is off by up to
R metres and see how accuracy and success rate change with R. The CNN needs no prior.

Per test image:
  1. north-up : rotate clockwise by the yaw (as in uav_dataset.load_image), keep a mask of valid pixels
  2. 1 m/px   : scale by the ground sample distance  gsd = 2 * altitude * tan(FOV / 2) / image width
                (near-nadir camera, so the ground footprint is treated as a flat rectangle)
  3. window   : prior = true position + uniform noise in [-R, R] per axis; search the map within
                R + half the frame size around the prior
  4. match    : frame keypoints vs. map keypoints in the window, Lowe ratio test 0.75
  5. fit      : similarity transform with RANSAC (5 px). Success = >= 15 inliers and scale 0.8-1.25
  6. locate   : frame centre through the transform = predicted position. On failure the
                prediction is the prior itself (what a real system would fall back to).
Map keypoints are detected once, tile by tile, and cached in data/feature_cache_<method>.npz.

Output: runs/feature_baseline/  predictions.csv  results.json  fig_error_vs_window.png  fig_match_example.png
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "dataset"
OUT = PROJECT / "runs" / "feature_baseline"
CNN_MEDIAN_M = 48          # Hybrid (30 epochs), test median error, no prior needed
Image.MAX_IMAGE_PIXELS = None

RATIO, RANSAC_PX, MIN_INLIERS, SCALE_OK = 0.75, 5.0, 15, (0.8, 1.25)


def make_detector(method):
    if method == "sift":
        return cv2.SIFT_create(), cv2.NORM_L2
    return cv2.ORB_create(5000), cv2.NORM_HAMMING


def map_features(method, map_gray, tile=1000, margin=64, per_tile=8000):
    """Keypoints of the whole map, detected tile by tile (a 10k x 10k image at once needs too
    much memory). A keypoint is kept only if it lies in its tile's core, so the overlapping
    margins do not create duplicates (duplicates would make the ratio test reject good matches)."""
    cache = PROJECT / "data" / f"feature_cache_{method}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["xy"], z["desc"]
    det = cv2.SIFT_create(per_tile) if method == "sift" else cv2.ORB_create(per_tile)
    H, W = map_gray.shape
    all_xy, all_desc = [], []
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            ya, xa = max(0, y0 - margin), max(0, x0 - margin)
            kps, desc = det.detectAndCompute(map_gray[ya:y0 + tile + margin, xa:x0 + tile + margin], None)
            if desc is None:
                continue
            xy = np.array([k.pt for k in kps], np.float32) + (xa, ya)
            core = (xy[:, 0] >= x0) & (xy[:, 0] < x0 + tile) & (xy[:, 1] >= y0) & (xy[:, 1] < y0 + tile)
            all_xy.append(xy[core])
            all_desc.append(desc[core])
        print(f"  map features: row {y0 // tile + 1}/{math.ceil(H / tile)}", flush=True)
    xy, desc = np.concatenate(all_xy), np.concatenate(all_desc)
    if method == "sift":
        desc = desc.astype(np.uint8)            # SIFT values are whole numbers 0..255: 4x smaller cache
    np.savez(cache, xy=xy, desc=desc)
    return xy, desc


def north_up_frame(path, yaw_deg, alt_m, fov_deg):
    """Steps 1 + 2: grayscale frame rotated north-up and scaled to 1 m/px, plus its valid-pixel mask."""
    img = Image.open(path).convert("L")
    gsd = 2 * alt_m * math.tan(math.radians(fov_deg) / 2) / img.width       # metres per pixel
    size = (round(img.width * gsd), round(img.height * gsd))
    img = img.resize(size, Image.BILINEAR)
    mask = Image.new("L", size, 255)
    img = np.array(img.rotate(-yaw_deg, resample=Image.BILINEAR, expand=True))
    mask = np.array(mask.rotate(-yaw_deg, expand=True))
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))       # no keypoints on the rotated border
    return img, mask


def locate(frame, mask, det, norm, map_xy, map_desc, prior, R):
    """Steps 3-6 for one frame. Returns (pred_xy, success, n_inliers, details for the figure)."""
    h, w = frame.shape
    half = R + max(h, w) / 2
    inside = (np.abs(map_xy[:, 0] - prior[0]) <= half) & (np.abs(map_xy[:, 1] - prior[1]) <= half)
    kps, desc = det.detectAndCompute(frame, mask)
    if desc is None or inside.sum() < MIN_INLIERS:
        return prior, False, 0, None
    win_xy, win_desc = map_xy[inside], map_desc[inside]
    if norm == cv2.NORM_L2:
        win_desc = win_desc.astype(np.float32)
    pairs = cv2.BFMatcher(norm).knnMatch(desc, win_desc, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < MIN_INLIERS:
        return prior, False, len(good), None
    src = np.float32([kps[m.queryIdx].pt for m in good])
    dst = np.float32([win_xy[m.trainIdx] for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX)
    if M is None:
        return prior, False, 0, None
    n_in, scale = int(inl.sum()), math.hypot(M[0, 0], M[1, 0])
    if n_in < MIN_INLIERS or not SCALE_OK[0] <= scale <= SCALE_OK[1]:
        return prior, False, n_in, None
    pred = M @ np.array([w / 2, h / 2, 1.0])               # frame centre on the map
    return pred, True, n_in, (kps, good, inl.ravel().astype(bool), win_xy)


def summarise(g):
    e, ok = g["error_m"], g["success"]
    return {"n": len(g), "success_rate": ok.mean(), "median_m": e.median(), "mean_m": e.mean(),
            "p90_m": e.quantile(0.9), "median_success_only_m": e[ok].median() if ok.any() else None,
            "within_100m": (e < 100).mean(), "within_250m": (e < 250).mean(),
            "runtime_s": g["runtime_s"].mean()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--radii", default="250,1000,2000")
    p.add_argument("--methods", default="sift")
    p.add_argument("--split", default="test", choices=["test", "robustness"])
    a = p.parse_args()
    radii = [int(r) for r in a.radii.split(",")]
    global OUT
    if a.split != "test":                          # keep the test results; write next to them
        OUT = OUT.with_name(f"feature_baseline_{a.split}")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # ---- sample: at most one image per flight
    test = pd.read_csv(DATA / f"{a.split}.csv")
    vids = pd.read_csv(DATA / "videos.csv").query("split == @a.split")
    test = test.merge(vids[["video_id", "CameraAndOptics.HorizontalFOVDeg"]], on="video_id")
    sample = test.groupby("video_id").sample(1, random_state=a.seed)
    sample = sample.sample(min(a.n, len(sample)), random_state=a.seed).reset_index(drop=True)
    print(f"{len(sample)} {a.split} images from {sample.video_id.nunique()} flights")

    print("loading map ...")
    map_gray = cv2.imread(str(DATA / "map" / "map_rgb.png"), cv2.IMREAD_GRAYSCALE)

    rows, example = [], None
    for method in a.methods.split(","):
        det, norm = make_detector(method)
        map_xy, map_desc = map_features(method, map_gray)
        print(f"[{method}] {len(map_xy)} map keypoints")
        for R in radii:
            for i, r in sample.iterrows():
                frame, mask = north_up_frame(DATA / r["image"], r["yaw_deg"], r["alt_agl_m"],
                                             r["CameraAndOptics.HorizontalFOVDeg"])
                true = np.array([r["x_m"], r["y_m"]])
                prior = true + rng.uniform(-R, R, 2)
                t = time.time()
                pred, ok, n_in, det_info = locate(frame, mask, det, norm, map_xy, map_desc, prior, R)
                rows.append({"image": r["image"], "method": method, "R": R, "success": ok,
                             "n_inliers": n_in, "pred_x_m": pred[0], "pred_y_m": pred[1],
                             "error_m": float(np.hypot(*(pred - true))), "runtime_s": time.time() - t})
                if ok and example is None and method == "sift":
                    example = (frame, prior, R, det_info)
            done = pd.DataFrame([x for x in rows if x["method"] == method and x["R"] == R])
            s = summarise(done)
            print(f"[{method}] R {R:5d} m  success {s['success_rate']:.0%}  median {s['median_m']:6.0f} m  "
                  f"median (success only) {s['median_success_only_m'] or float('nan'):5.1f} m  "
                  f"{s['runtime_s']:.2f} s/image", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "predictions.csv", index=False)
    results = {f"{m}_R{R}": {k: (None if v is None else float(v)) for k, v in summarise(g).items()}
               for (m, R), g in df.groupby(["method", "R"])}
    (OUT / "results.json").write_text(json.dumps(results, indent=2))

    # ---- figure 1: median error and success rate vs. search window
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for m, g in df.groupby("method"):
        s = g.groupby("R").apply(summarise, include_groups=False).apply(pd.Series)
        ax1.plot(s.index, s["median_m"], "o-", label=m.upper())
        ax2.plot(s.index, 100 * s["success_rate"], "o-", label=m.upper())
    ax1.axhline(CNN_MEDIAN_M, ls="--", c="k", label="CNN, no prior needed")
    for ax, yl in [(ax1, "median error (m)"), (ax2, "success rate (%)")]:
        ax.set_xscale("log")
        ax.set_xticks(radii, [str(r) for r in radii])
        ax.set_xlabel("prior error R (m)")
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
        ax.legend()
    ax2.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(OUT / "fig_error_vs_window.png", dpi=150)

    # ---- figure 2: one successful SIFT match, inliers only
    if example:
        frame, prior, R, (kps, good, inl, win_xy) = example
        h, w = frame.shape
        half = int(R + max(h, w) / 2)
        x0, y0 = int(max(0, prior[0] - half)), int(max(0, prior[1] - half))
        crop = map_gray[y0:int(prior[1] + half), x0:int(prior[0] + half)]
        map_kps = [cv2.KeyPoint(float(x - x0), float(y - y0), 1) for x, y in win_xy]
        inliers = [m for m, k in zip(good, inl) if k]
        inliers = inliers[::max(1, len(inliers) // 80)]           # ~80 lines, readable on a slide
        img = cv2.drawMatches(frame, kps, crop, map_kps, inliers, None,
                              matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        cv2.imwrite(str(OUT / "fig_match_example.png"), img)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
