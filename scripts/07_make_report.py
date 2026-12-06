"""
AE 4904 - Step 7: one PDF with everything done so far (data, training curves, results, SIFT).

    python scripts/07_make_report.py        ->  reports/AE4904_progress.pdf

Reads only saved outputs (data/dataset/*.csv + figures, runs/*/log.csv, results.json,
predictions_*.csv), so it can be re-run at any time after new experiments.
Every page is a matplotlib figure; the pages are collected with PdfPages.
"""
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
DATA, RUNS = PROJECT / "data" / "dataset", PROJECT / "runs"
OUT = PROJECT / "reports" / "AE4904_progress.pdf"
A4 = (11.69, 8.27)                                   # landscape, inches

# one fixed colour per model, the same on every page
COL = {"A": "#257de0", "C": "#f47230", "H": "#00b894", "H_rot": "#f2a600", "SIFT": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 2})


# ---------------------------------------------------------------- helpers
def results(run):
    return json.loads((RUNS / run / "results.json").read_text())


def log(run):
    return pd.read_csv(RUNS / run / "log.csv")


def new_page(title, subtitle=None):
    fig = plt.figure(figsize=A4)
    fig.text(0.04, 0.94, title, fontsize=17, weight="bold", color=INK)
    if subtitle:
        fig.text(0.04, 0.905, subtitle, fontsize=10.5, color=INK2)
    return fig


def text_block(fig, x, y, paragraphs, width=95, size=10.5, gap=0.032):
    """Write paragraphs top-down; lines starting with '#' are bold headings."""
    for p in paragraphs:
        if p.startswith("#"):
            fig.text(x, y, p.lstrip("# "), fontsize=size + 1.5, weight="bold", color=INK)
            y -= gap * 1.1
            continue
        for line in textwrap.wrap(p, width) or [""]:
            fig.text(x, y, line, fontsize=size, color=INK)
            y -= gap * 0.82
        y -= gap * 0.35
    return y


def image_page(pdf, title, path, caption):
    fig = new_page(title, caption)
    ax = fig.add_axes([0.04, 0.03, 0.92, 0.84])
    ax.imshow(Image.open(path))
    ax.axis("off")
    pdf.savefig(fig)
    plt.close(fig)


def table(ax, df, col_w=None, size=9):
    ax.axis("off")
    t = ax.table(cellText=df.values, colLabels=df.columns, loc="upper center",
                 cellLoc="center", colWidths=col_w)
    t.auto_set_font_size(False)
    t.set_fontsize(size)
    t.scale(1, 1.45)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(weight="bold", color=INK)
            cell.set_facecolor("#f0efec")


def plain_log(ax, axes="xy"):
    """Log axes with plain tick labels (50, 100, 1000) instead of 5x10^1."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for a in axes:
        axis = ax.xaxis if a == "x" else ax.yaxis
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())


def cdf(ax, err, label, color, ls="-"):
    e = np.sort(np.asarray(err))
    ax.plot(e, np.arange(1, len(e) + 1) / len(e), label=label, color=color, ls=ls)


def fmt(v, kind="m"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{v:.0f}" if kind == "m" else f"{100 * v:.1f}%"


# ---------------------------------------------------------------- the runs
RUN_INFO = [  # name, model, what it is
    ("A",          "A", "Grid-cell classification, 15 ep, every 3rd frame"),
    ("C",          "C", "x/y regression, 15 ep, every 3rd frame"),
    ("H",          "H", "Hybrid (cell + offset), 15 ep, every 3rd frame"),
    ("A_long",     "A", "Grid-cell classification, 30 ep, all frames"),
    ("C_long",     "C", "x/y regression, 30 ep, all frames"),
    ("H_long",     "H", "Hybrid, 30 ep, all frames  (main model)"),
    ("H_cell400",  "H", "E2: Hybrid with 400 m cells (short setup)"),
    ("H_cell750",  "H", "E2: Hybrid with 750 m cells (short setup)"),
    ("H_long_rot", "H_rot", "E3: Hybrid without north-up rotation, 30 ep"),
]


def trivial_baseline():
    """Always predict the mean training position -> error on the test set."""
    tr, te = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
    return float(np.median(np.hypot(te.x_m - tr.x_m.mean(), te.y_m - tr.y_m.mean())))


def sift_predictions(split):
    """SIFT predictions (R = 1000 m) joined with the dataset rows (for altitude / pitch)."""
    folder = "feature_baseline" + ("_robustness" if split == "robustness" else "")
    p = pd.read_csv(RUNS / folder / "predictions.csv")
    p = p[p.R == 1000]
    meta = pd.read_csv(DATA / f"{split}.csv")[["image", "alt_agl_m", "pitch_deg"]]
    return p.merge(meta, on="image")


# ================================================================= pages
def page_title(pdf, base):
    h = results("H_long")["test"]
    s_rob = json.loads((RUNS / "feature_baseline_robustness" / "results.json").read_text())["sift_R1000"]
    fig = new_page("AE 4904 - UAV localisation from one camera image",
                   "Progress package: everything done up to 3 Dec 2026 (data, training, evaluation, baselines)")
    text_block(fig, 0.04, 0.83, [
        "# The task",
        "Estimate where a UAV is over a known 10 km x 10 km map (Las Vegas, region R2 of the sat2uav "
        "generator) from one downward-looking camera image, without GNSS. All models use an "
        "ImageNet-pretrained ResNet-18 and are scored by the position error in metres.",
        "# Main results (test set, 18,000 images from 600 unseen flights)",
        f"- Hybrid model (cell class + offset inside the cell): median error {h['median_m']:.0f} m, "
        f"{100 * h['within_100m']:.0f}% of images within 100 m.",
        f"- Direct x/y regression: median {results('C_long')['test']['median_m']:.0f} m.   "
        f"Grid-cell classification (500 m cells): median {results('A_long')['test']['median_m']:.0f} m "
        "(cannot do better than the cell size).",
        f"- Trivial baseline (always predict the mean training position): median {base:,.0f} m.",
        f"- Harder robustness set (haze, blur, tilt, other altitudes): Hybrid {results('H_long')['robustness']['median_m']:.0f} m "
        f"vs. SIFT feature matching {s_rob['median_m']:.0f} m. SIFT is slower but much more robust "
        f"(mean {s_rob['mean_m']:.0f} m vs. {results('H_long')['robustness']['mean_m']:.0f} m).",
        "# Contents",
        "1 Data and method   2 Dataset figures   3 Training curves   4 Results of all runs   "
        "5 Experiments E2 (cell size) and E3 (north-up)   6 SIFT baseline   7 Robustness analysis   "
        "8 What is left",
    ], width=120)
    pdf.savefig(fig)
    plt.close(fig)


def page_method(pdf):
    n = {s: len(pd.read_csv(DATA / f"{s}.csv", usecols=["video_id"])) for s in
         ["train", "val", "test", "robustness"]}
    v = {s: pd.read_csv(DATA / f"{s}.csv", usecols=["video_id"]).video_id.nunique() for s in n}
    fig = new_page("1  Data and method")
    text_block(fig, 0.04, 0.86, [
        "# Data (sat2uav, region R2 Las Vegas)",
        "Map: 10 km x 10 km orthophoto (NAIP) at 1 m/pixel. Flights: 10 s straight segments, rendered at "
        "3 fps -> 30 images per flight (640 x 360 px). Main set: day, RGB, nadir camera, 400-800 m "
        "above ground. Robustness set (evaluation only): 300-1200 m, camera tilt down to -70 deg, haze, "
        "motion blur, low sun, sensor noise.",
        f"Split BY FLIGHT, so no flight is in two sets: train {n['train']:,} images ({v['train']} flights), "
        f"val {n['val']:,} ({v['val']}), test {n['test']:,} ({v['test']}), robustness {n['robustness']:,} "
        f"({v['robustness']}).",
        "# Input pre-processing",
        "Each image is rotated by the UAV heading so north is up (heading is known from the compass), "
        "the central 360 px disc is kept (so rotation adds no black corners) and resized to 224 x 224.",
        "# Three models, same ResNet-18 backbone",
        "A - grid-cell classification: the map is cut into 500 m cells; the network picks one of 270 "
        "cells (cells with >= 50 training images). Predicted position = cell centre.",
        "C - direct regression: the network outputs x, y in 0..1 (sigmoid), scaled to metres.",
        "H - hybrid: a cell classifier plus a 2-D offset inside the predicted cell -> refined position.",
        "# Training",
        "AdamW (backbone lr 1e-4, head lr 1e-3), cosine decay, bf16 mixed precision, batch 64, "
        "on an RTX 3070 Ti laptop GPU. After each epoch the validation set is scored by its median "
        "error in metres; the best epoch is kept and training stops early after 4-6 epochs without "
        "improvement. The test and robustness sets are used only once, with the best checkpoint.",
        "Short setup: 15 epochs, every 3rd frame (28k images).  Long setup: 30 epochs, all 84k images.",
    ], width=125)
    pdf.savefig(fig)
    plt.close(fig)


def page_robust_samples(pdf):
    df = pd.read_csv(DATA / "robustness.csv")
    vids = pd.read_csv(DATA / "videos.csv")
    vids = vids[vids.split == "robustness"].set_index("video_id")   # ids repeat across the two sets
    pick = df.groupby("video_id").first().reset_index().sample(8, random_state=3)
    fig = new_page("2e  Robustness-set samples",
                   "Evaluation only - wider conditions than training (altitude, tilt, haze, blur, sun)")
    for i, (_, r) in enumerate(pick.iterrows()):
        ax = fig.add_axes([0.04 + (i % 4) * 0.235, 0.47 - (i // 4) * 0.42, 0.22, 0.36])
        ax.imshow(Image.open(DATA / r.image))
        ax.axis("off")
        meta = vids.loc[r.video_id]
        haze = "haze" if meta["LightingAndAtmosphere.HazeEnabled"] else "clear"
        blur = ", blur" if meta["SensorAndArtifacts.MotionBlurEnabled"] else ""
        ax.set_title(f"{r.alt_agl_m:.0f} m AGL, pitch {r.pitch_deg:.0f} deg\n{haze}{blur}, "
                     f"sun {meta['LightingAndAtmosphere.SunElevationDeg']:.0f} deg",
                     fontsize=8.5, color=INK2)
    pdf.savefig(fig)
    plt.close(fig)


def curves_page(pdf, title, runs, subtitle):
    """2 x 2: val median error, val top-1, val within 100 m, train loss - per epoch."""
    fig = new_page(title, subtitle)
    axs = [fig.add_axes([0.07 + c * 0.48, 0.49 - r * 0.42, 0.40, 0.33]) for r in (0, 1) for c in (0, 1)]
    for name, label, color, ls in runs:
        L = log(name)
        best = L.val_median_m.idxmin()
        axs[0].plot(L.epoch, L.val_median_m, color=color, ls=ls, label=label)
        axs[0].plot(L.epoch[best], L.val_median_m[best], "o", ms=8, color=color, mec="white", mew=2)
        if "val_top1_acc" in L:
            axs[1].plot(L.epoch, 100 * L.val_top1_acc, color=color, ls=ls, label=label)
        axs[2].plot(L.epoch, 100 * L.val_within_100m, color=color, ls=ls, label=label)
        axs[3].plot(L.epoch, L.train_loss, color=color, ls=ls, label=label)
    axs[0].set(title="Validation median error (dot = best epoch, kept)", ylabel="m", yscale="log")
    axs[1].set(title="Validation top-1 cell accuracy (A and H only)", ylabel="%")
    axs[2].set(title="Validation images within 100 m", ylabel="%")
    axs[3].set(title="Training loss (scale differs per model type)", ylabel="loss", yscale="log")
    for ax in axs:
        ax.set_xlabel("epoch")
        ax.title.set_fontsize(10.5)
    axs[0].set_yticks([30, 50, 100, 200, 500])
    plain_log(axs[0], "y")
    axs[0].legend(frameon=False, fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def page_results_table(pdf, base):
    rows = []
    for name, _, what in RUN_INFO:
        r = results(name)
        t, rb = r["test"], r.get("robustness", {})
        rows.append([name, what, fmt(r["val"]["median_m"]), fmt(t["median_m"]), fmt(t["mean_m"]),
                     fmt(t["p90_m"]), fmt(t["within_100m"], "%"), fmt(t.get("top1_acc"), "%"),
                     fmt(t.get("top5_acc"), "%"), fmt(rb.get("median_m")), fmt(rb.get("mean_m")),
                     str(len(log(name)))])
    sift_test, sift_rob = [json.loads((RUNS / f / "results.json").read_text())["sift_R1000"]
                           for f in ("feature_baseline", "feature_baseline_robustness")]
    rows.append(["SIFT", "Feature matching, prior radius 1 km, 300 images/set", "-",
                 fmt(sift_test["median_m"]), fmt(sift_test["mean_m"]), fmt(sift_test["p90_m"]),
                 fmt(sift_test["within_100m"], "%"), "-", "-", fmt(sift_rob["median_m"]),
                 fmt(sift_rob["mean_m"]), "-"])
    rows.append(["Trivial", "Always predict the mean training position", "-", fmt(base),
                 "-", "-", "-", "-", "-", "-", "-", "-"])
    cols = ["Run", "What", "Val\nmedian", "Test\nmedian", "Test\nmean", "Test\np90", "Test\n<100 m",
            "Test\ntop-1", "Test\ntop-5", "Robust.\nmedian", "Robust.\nmean", "Epochs\nrun"]
    fig = new_page("4  Results of all runs",
                   "Errors in metres. Val picks the best epoch; test = 18,000 images, robustness = 12,000 "
                   "(SIFT: 300 images per set)")
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.82])
    table(ax, pd.DataFrame(rows, columns=cols),
          col_w=[0.07, 0.29] + [0.064] * 10, size=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def page_model_comparison(pdf):
    runs = [("A_long", "A  classification", COL["A"]), ("C_long", "C  regression", COL["C"]),
            ("H_long", "H  hybrid", COL["H"])]
    fig = new_page("4b  Model comparison (long setup)",
                   "Left: median error. Right: share of test images located within a given error")
    ax = fig.add_axes([0.07, 0.12, 0.38, 0.70])
    x = np.arange(len(runs))
    for i, (name, label, c) in enumerate(runs):
        r = results(name)
        for j, (split, alpha) in enumerate([("test", 1.0), ("robustness", 0.45)]):
            v = r[split]["median_m"]
            ax.bar(i + (j - 0.5) * 0.36, v, 0.34, color=c, alpha=alpha, edgecolor="white", lw=2)
            ax.text(i + (j - 0.5) * 0.36, v + 4, f"{v:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, [r[1] for r in runs])
    ax.set(ylabel="median error (m)", title="Median error: solid = test, light = robustness set")
    ax.grid(axis="x", visible=False)

    ax = fig.add_axes([0.55, 0.12, 0.40, 0.70])
    for name, label, c in runs:
        cdf(ax, pd.read_csv(RUNS / name / "predictions_test.csv").error_m, label, c)
    cdf(ax, sift_predictions("test").error_m, "SIFT (300 imgs)", COL["SIFT"], "--")
    ax.set(xscale="log", xlim=(5, 5000), ylim=(0, 1), xlabel="position error (m, log scale)",
           ylabel="fraction of test images", title="Error distribution on the test set")
    ax.axvline(100, color=INK2, lw=1, ls=":")
    plain_log(ax, "x")
    ax.legend(frameon=False, loc="upper left")
    pdf.savefig(fig)
    plt.close(fig)


def page_e2_e3(pdf):
    fig = new_page("5  Experiments: E2 cell size and E3 north-up rotation")
    # E2: three cell sizes, short setup
    ax = fig.add_axes([0.07, 0.14, 0.38, 0.66])
    e2 = [("H_cell400", "400 m"), ("H", "500 m"), ("H_cell750", "750 m")]
    shades = ["#84b9f3", "#257de0", "#0f4a96"]                 # one hue, light -> dark = cell size
    for i, ((name, lab), c) in enumerate(zip(e2, shades)):
        r = results(name)["test"]
        ax.bar(i, r["median_m"], 0.6, color=c, edgecolor="white", lw=2)
        ax.text(i, r["median_m"] + 1, f"{r['median_m']:.0f} m\ntop-1 {100 * r['top1_acc']:.0f}%\n"
                f"<100 m {100 * r['within_100m']:.0f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(3), [e[1] for e in e2])
    ax.set(ylim=(0, 85), ylabel="test median error (m)", xlabel="cell size",
           title="E2: smaller cells -> lower error,\nalthough cell accuracy drops")
    ax.grid(axis="x", visible=False)
    # E3: north-up vs no rotation (validation curves)
    ax = fig.add_axes([0.56, 0.14, 0.39, 0.66])
    for name, lab, c in [("H_long", "north-up (rotated by heading)", COL["H"]),
                         ("H_long_rot", "no rotation", COL["H_rot"])]:
        L, t = log(name), results(name)["test"]
        ax.plot(L.epoch, L.val_median_m, color=c,
                label=f"{lab}: test {t['median_m']:.0f} m, top-1 {100 * t['top1_acc']:.0f}%")
    ax.set(yscale="log", xlabel="epoch", ylabel="validation median error (m)",
           title="E3: rotating images north-up helps\n(Hybrid, long setup)")
    ax.set_yticks([50, 60, 80, 100, 120])
    plain_log(ax, "y")
    ax.legend(frameon=False)
    pdf.savefig(fig)
    plt.close(fig)


def page_sift(pdf):
    fig = new_page("6  SIFT feature-matching baseline",
                   "Match the image against map keypoints within radius R of a prior position; "
                   "affine fit with RANSAC; >= 15 inliers = success")
    ax = fig.add_axes([0.02, 0.36, 0.55, 0.52])
    ax.imshow(Image.open(RUNS / "feature_baseline" / "fig_match_example.png"))
    ax.axis("off")
    ax.set_title("Example match (test image -> map), inlier lines", fontsize=10, color=INK2)
    rows = []
    for split, folder in [("test", "feature_baseline"), ("robustness", "feature_baseline_robustness")]:
        res = json.loads((RUNS / folder / "results.json").read_text())
        for k, s in res.items():
            rows.append([split[:6], k.split("_R")[1] + " m", f"{100 * s['success_rate']:.0f}%",
                         fmt(s["median_m"]), fmt(s["mean_m"]), fmt(s["within_100m"], "%"),
                         f"{s['runtime_s']:.2f}"])
    ax = fig.add_axes([0.60, 0.40, 0.38, 0.45])
    table(ax, pd.DataFrame(rows, columns=["Set", "R", "Success", "Median", "Mean",
                                          "<100 m", "s/img"]), size=9)
    text_block(fig, 0.04, 0.30, [
        "- On the test set SIFT is very accurate (median ~25 m) for every prior radius: the frames are "
        "rendered from the same orthophoto as the map, which makes matching easier than with real images.",
        "- On the robustness set SIFT still matches 100% of the images and beats the CNN (123 m vs. 174 m "
        "median, 136 m vs. 776 m mean): it never confuses two distant places, the CNN sometimes does.",
        "- Cost: 0.2-2.2 s per image on the CPU and a stored keypoint map (644k keypoints), against "
        "a few ms per image for the CNN on the GPU.",
    ], width=150, size=10)
    pdf.savefig(fig)
    plt.close(fig)


def page_robustness(pdf):
    h = pd.read_csv(RUNS / "H_long" / "predictions_robustness.csv")
    s = sift_predictions("robustness")
    for d in (h, s):  # horizontal distance from the UAV to the point the camera looks at
        d["look_ahead_m"] = d.alt_agl_m * np.tan(np.radians(90 + d.pitch_deg))
    fig = new_page("7  Why the robustness set is harder: camera tilt",
                   "Label = UAV position; a tilted camera sees the ground ahead of the UAV "
                   "(look-ahead = altitude x tan(90 deg + pitch))")
    ax = fig.add_axes([0.07, 0.13, 0.40, 0.68])
    bins = [0, 25, 50, 100, 200, 400, 800, 3000]
    for d, lab, c in [(h, "Hybrid CNN", COL["H"]), (s, "SIFT", COL["SIFT"])]:
        g = d.groupby(pd.cut(d.look_ahead_m, bins)).error_m
        med, cnt = g.median(), g.size()
        mid = [np.sqrt(max(i.left, 10) * i.right) for i in med.index]
        ok = cnt >= 10
        ax.plot(np.array(mid)[ok], med[ok], "o-", color=c, label=lab, ms=8, mec="white", mew=2)
    lim = [10, 3000]
    ax.plot(lim, lim, color=INK2, lw=1, ls=":", label="error = look-ahead")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=(10, 3000), xlabel="look-ahead distance (m)",
           ylabel="median position error (m)", title="Median error per look-ahead bin (robustness set)")
    plain_log(ax)
    ax.legend(frameon=False)
    text_block(fig, 0.04, 0.045, ["SIFT's error equals the look-ahead: it finds the seen ground patch "
               "almost exactly, but that patch is not under the UAV. The CNN has the same offset plus its "
               "own error. With known pitch and altitude this offset could be subtracted."],
               width=150, size=10)
    ax = fig.add_axes([0.56, 0.13, 0.39, 0.68])
    cdf(ax, h.error_m,"Hybrid CNN (12,000 imgs)", COL["H"])
    cdf(ax, s.error_m, "SIFT (300 imgs)", COL["SIFT"], "--")
    cdf(ax, pd.read_csv(RUNS / "H_long" / "predictions_test.csv").error_m, "Hybrid CNN, test set",
        COL["H"], ":")
    ax.set(xscale="log", xlim=(5, 10000), ylim=(0, 1), xlabel="position error (m, log scale)",
           ylabel="fraction of images", title="Error distribution on the robustness set")
    plain_log(ax, "x")
    ax.legend(frameon=False, loc="upper left")
    pdf.savefig(fig)
    plt.close(fig)
    corr = np.corrcoef(np.log1p(s.look_ahead_m), np.log1p(s.error_m))[0, 1]
    print(f"SIFT robustness: corr(log look-ahead, log error) = {corr:.2f}")


def page_left(pdf):
    fig = new_page("8  What is left")
    text_block(fig, 0.04, 0.86, [
        "# Done",
        "Data generation (4,400 flights, 132k images) - dataset build and checks - models A, C, H "
        "(short and long setup) - E2 cell size - E3 north-up ablation - SIFT baseline on test and "
        "robustness sets - this results package.",
        "# Still to do (deliverable is a presentation, no written report)",
        "1. Slide figures: one clean figure per finding (the pages above are the raw material).",
        "2. Presentation: storyline, slides and speaker notes; agree who presents which part.",
        "3. Share code, results and this PDF with the four project partners (e.g. a shared folder "
        "or git repository).",
        "4. Optional: delete the ~50 GB of raw PNG renders (the built JPEG dataset is kept).",
        "5. Optional extras if time allows: correct the tilt offset (look-ahead) using pitch and "
        "altitude - would remove most of the robustness-set error for SIFT; per-condition analysis "
        "(haze, blur, altitude); CNN (coarse) + SIFT (fine) as a two-stage localiser.",
        "# Where things are",
        "Code: scripts/01-07.  Dataset: data/dataset/.  Runs: runs/<name>/ (log.csv, results.json, "
        "predictions, best.pt).  SIFT: runs/feature_baseline*/.  This PDF: reports/AE4904_progress.pdf "
        "(re-make with python scripts/07_make_report.py).",
    ], width=125)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    OUT.parent.mkdir(exist_ok=True)
    base = trivial_baseline()
    figs = DATA / "figures"
    with PdfPages(OUT) as pdf:
        page_title(pdf, base)
        page_method(pdf)
        image_page(pdf, "2a  Map and flight trajectories", figs / "1_map_trajectories.png",
                   "Flights per split on the 10 km map (corners get no flights by design)")
        image_page(pdf, "2b  Images per grid cell", figs / "2_class_counts.png",
                   "Training images per 500 m cell (cells with >= 50 images become classes)")
        image_page(pdf, "2c  Sample images with their map patch", figs / "3_samples.png",
                   "Camera image next to the map at the labelled position")
        image_page(pdf, "2d  Flight conditions", figs / "4_conditions.png",
                   "Altitude, camera pitch, heading and speed of the generated flights")
        page_robust_samples(pdf)
        curves_page(pdf, "3a  Training curves - long setup (30 epochs, all frames)",
                    [("A_long", "A classification", COL["A"], "-"),
                     ("C_long", "C regression", COL["C"], "-"),
                     ("H_long", "H hybrid", COL["H"], "-"),
                     ("H_long_rot", "H without north-up (E3)", COL["H_rot"], "-")],
                    "Validation is scored every epoch; the test set is evaluated ONCE with the best "
                    "epoch (so there is no test curve, see section 4)")
        curves_page(pdf, "3b  Training curves - short setup (15 epochs, every 3rd frame)",
                    [("A", "A classification", COL["A"], "-"), ("C", "C regression", COL["C"], "-"),
                     ("H", "H hybrid, 500 m", COL["H"], "-"),
                     ("H_cell400", "H hybrid, 400 m (E2)", COL["H"], "--"),
                     ("H_cell750", "H hybrid, 750 m (E2)", COL["H"], ":")],
                    "Early stopping: training ends after 4 epochs without a better validation median")
        page_results_table(pdf, base)
        page_model_comparison(pdf)
        page_e2_e3(pdf)
        page_sift(pdf)
        page_robustness(pdf)
        page_left(pdf)
    print(f"trivial baseline median {base:.0f} m\nsaved {OUT}")


if __name__ == "__main__":
    main()
