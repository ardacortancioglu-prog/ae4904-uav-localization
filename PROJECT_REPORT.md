# AE 4904 – GNSS-Denied UAV Localization with Deep Learning
### Progress report: everything done so far (as of 3 December 2026)

> **In one sentence:** from a single downward-looking camera image, our best model (the *Hybrid* ResNet-18) finds a UAV's position on a 10 km × 10 km map of Las Vegas with a **median error of 48 m**. **88 %** of test images are within 100 m, compared with **3,239 m** for guessing the map's average position.

---

## Contents
1. [Problem and scope](#1-problem-and-scope)
2. [Where we are in the schedule](#2-where-we-are-in-the-schedule)
3. [Data: how it was made](#3-data-how-it-was-made)
4. [The final dataset](#4-the-final-dataset)
5. [Pre-processing: north-up images](#5-pre-processing-north-up-images)
6. [The three models](#6-the-three-models)
7. [Training](#7-training)
8. [Results](#8-results)
9. [Problems met and how they were solved](#9-problems-met-and-how-they-were-solved)
10. [Limitations](#10-limitations)
11. [What is left to do](#11-what-is-left-to-do)
12. [Files and how to reproduce](#12-files-and-how-to-reproduce)

---

## 1. Problem and scope

**Project brief:** estimate the geographic position of a UAV by matching onboard camera imagery with reference satellite imagery, as an alternative to GNSS. Performance is to be evaluated across diverse flight and imaging conditions.

**How we turned it into an Intro AI & ML project:**
- **Learned, not hand-crafted.** The UAV image goes into a CNN that outputs a position on the map. We use transfer learning from an ImageNet-pretrained ResNet-18.
- **Fixed mission area.** We work on one known 10 km × 10 km map. The model learns this area: a *closed-set* localization problem.
- **Simplifying assumptions**, which are realistic for a GNSS-denied UAV:
  - the camera points nearly straight down;
  - altitude is roughly known (400–800 m AGL in training);
  - heading is known from the compass and gyros, and we use it to rotate images north-up.
- **Three ways of predicting position** are compared:
  - **(A) classification:** which 500 m map cell?
  - **(C) regression:** x/y on the map directly.
  - **Hybrid:** cell, then the offset inside the cell.

![Pipeline](report_figures/01_pipeline.png)

---

## 2. Where we are in the schedule

The plan had **4 weeks (1–28 December)**. Today is **3 December, day 3 of week 1**.

| Week | Planned | Status |
|---|---|---|
| **1** (1–7 Dec) | Set up the generator, render the data, build and check the dataset | ✅ **Done** (1–2 Dec) |
| **2** (8–14 Dec) | Dataloader, train Models A and C, first results | ✅ **Done early** (2–3 Dec), including the Hybrid and longer training |
| **3** (15–21 Dec) | Experiments: model comparison, robustness, cell size, north-up, classical baseline | 🟡 **About 50 % done.** Model comparison and robustness analysis are done; cell size, north-up ablation and the SIFT baseline are still open |
| **4** (22–28 Dec) | Figures, report, slides | 🟡 **Started.** This document and its figures are a first draft of the results section |

**We are roughly 1.5 weeks ahead of schedule.** The remaining work is in [Section 11](#11-what-is-left-to-do).

---

## 3. Data: how it was made

### 3.1 The generator: sat2uav
[`sat2uav`](https://github.com/xsunseter-eng/Satellite-to-uav) is an open-source, GPU-accelerated generator of synthetic UAV videos.
- **Inputs:** real aerial imagery (NAIP) and real elevation data (USGS 3DEP).
- **Outputs:** for each flight, an MP4, keyframe images, and an XML file with the full 6-DoF telemetry (lat, lon, altitude, yaw, pitch, roll) for every frame.
- **Labels:** every image has an exact position label, which real datasets rarely offer.

### 3.2 Region and map
- **Region:** R2 (Las Vegas, NV), centred on downtown at 36.1699° N, 115.1398° W.
- **Map:** 10 km × 10 km at 1 m/px, which is 10,000 × 10,000 px, in UTM zone 11N.
- **Imagery:** 9 NAIP tiles photographed on 16 May 2024.
- **Elevation:** 536–667 m above sea level, so the ground is fairly flat.
- **Area covered:** downtown, the I-15 / US-95 interchange, residential suburbs and the desert edge.

### 3.3 Shrinking the problem on purpose
The generator's default settings mix 6 spectral modes, night scenes, altitudes from 120 m to 15 km and oblique views. That is far too varied for a small CNN in a course project. We therefore **narrowed the conditions** for training and kept the harder conditions for a separate **robustness set**:

| Parameter | Main set (train/val/test) | Robustness set |
|---|---|---|
| Camera / light | RGB, daytime | RGB, daytime |
| Altitude AGL | 400–800 m | **300–1,200 m** |
| Camera pitch | −90° to −85° (near-nadir) | **−90° to −70°** |
| Field of view | 45–60° | 35–70° |
| Speed | 90–160 km/h | 90–250 km/h |
| Sun elevation | 35–70° | **10–78°** |
| Haze visibility (configured) | 20–40 km | **5–40 km** |
| Blur / sensor noise | mild | stronger |
| Lens defects (crack, droplet) | none | 10 % each |
| Frame size | 640 × 360 | 640 × 360 |

**Rendering details:**
- Each flight lasts 10 s and is rendered at **3 fps with every frame kept**, giving 30 images per flight. That is about 6× faster than rendering at 30 fps and keeping every 10th frame.
- The full run (4,400 flights) took about 12.5 hours on the GPU of the project laptop and finished on 2 December at 20:23.

---

## 4. The final dataset

| Split | Flights | Images | Grid cells covered |
|---|---|---|---|
| Train | 2,800 | 84,000 | 300 |
| Validation | 600 | 18,000 | 271 |
| Test | 600 | 18,000 | 267 |
| Robustness | 400 | 12,000 | 259 |
| **Total** | **4,400** | **132,000** | |

- **Split by flight, not by image.** The 30 frames of one flight are almost identical. Splitting by image would put near-copies of test images in the training set and give falsely good scores.
- **Coverage.** Flights start within about 4.5 km of the map centre, so the four map corners have no data, by design.
- **Class balance.** The training set has a median of 299 images per 500 m cell. The 33 cells on the edge of the covered circle have fewer than 100.

**Labels stored for every image:**

| Label | Use |
|---|---|
| `class_idx` (500 m grid cell) | Model A, Hybrid |
| `cell_off_x`, `cell_off_y` (0–1 inside the cell) | Hybrid |
| `x_norm`, `y_norm` (0–1 on the map), `x_m`, `y_m` (metres) | Model C, evaluation |
| `lat`, `lon`, `alt_agl_m`, `yaw_deg`, `pitch_deg`, `speed_mps` | analysis, north-up rotation |

**All 4,400 flights on the map**, coloured by split:

![Trajectories](data/dataset/figures/1_map_trajectories.png)

**Random sample images:**

![Samples](data/dataset/figures/3_samples.png)

**Images per class** (most cells have 200–600 images; cells on the edge have few):

![Class counts](data/dataset/figures/2_class_counts.png)

---

## 5. Pre-processing: north-up images

A real UAV knows its heading from its compass and gyros even without GNSS. We use the heading to **rotate every frame so north points up**, the same orientation as the map. The CNN then only has to recognise *where* it is, not also *which way it is facing*.

Steps:
1. Rotate the 640 × 360 frame clockwise by the heading (yaw).
2. Cut out the central disc, 360 px in diameter. It is always fully inside the frame, whatever the angle.
3. Black out the corners, so the shape of the rotated frame cannot reveal the heading.
4. Resize to 224 × 224, the standard ResNet input.
5. During training only, apply colour jitter (brightness, contrast, saturation). We use **no flips**, because a mirrored image shows a place that does not exist on the map.
6. Normalise with the ImageNet mean and standard deviation, since the backbone was trained that way.

![North-up pre-processing](report_figures/02_north_up.png)

---

## 6. The three models

All three share the same **ImageNet-pretrained ResNet-18 backbone**: 11 M parameters, turning each image into 512 features. Only the small output **head** and the **loss** differ.

![Model architectures](report_figures/03_models.png)

| Model | Head | Output → position | Loss |
|---|---|---|---|
| **A: classification** | Linear 512 → K | Most likely cell → **centre** of that cell | Cross-entropy |
| **C: regression** | Linear 512 → 2, sigmoid | x, y in [0, 1] × 10 km | L1 |
| **Hybrid** | Linear 512 → K (cell) **+** Linear 512 → 2K (offset per cell), sigmoid | Most likely cell + that cell's offset → (column + off_x, row + off_y) × 500 m | Cross-entropy + L1 on the **true** cell's offset |

*K = 270 classes: 500 m cells with at least 50 training images.*

**How the Hybrid works, with an example from the test set:**
- The model picked cell 25 (correct). This cell spans x 4,500–5,000 m and y 1,500–2,000 m.
- Its offset output for that cell was (0.90, 0.22), which gives the position (4,951 m, 1,609 m).
- The true position is (4,937 m, 1,582 m), so the **error is 31 m**.

This is the same idea as class-specific box regression in object detectors: classify first, then refine the position for that class.

---

## 7. Training

| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rates | backbone 1e-4, head 1e-3 (the pretrained backbone needs smaller steps) |
| Batch size | 64 |
| Learning-rate schedule | Cosine annealing over all epochs |
| Mixed precision | bfloat16 autocast on the GPU |
| Model selection | Epoch with the best validation error; early-stopping patience 4–6 |
| Short runs | 15 epochs, every 3rd frame (about 28,000 training images), about 1 min per epoch |
| Long runs | 30 epochs, all frames (84,000 training images), about 3.2 min per epoch |

The training code (`scripts/05_train.py`, `uav_dataset.py`, `uav_models.py`) was written and run by Claude Code on the project laptop during the night of 2–3 December. All runs finished at 05:54.

![Training curves](report_figures/04_training_curves.png)

**What the curves show:**
- **Model A** converges in about 5 epochs and then stays flat at about 199 m. That floor comes from the grid, not from learning (see 8.2).
- **Model C** learns slowly. At 15 epochs it had not converged (242 m); doubling the training to 30 epochs and all frames cut its error to 72 m.
- **The Hybrid** is the best model from epoch 1 onwards and keeps improving up to 30 epochs.

---

## 8. Results

### 8.1 Test set (18,000 images from 600 unseen flights, same conditions as training)

| Model | Median error | Mean error | 90 % within | Within 100 m | Within 250 m | Correct cell (top-1 / top-5) |
|---|---|---|---|---|---|---|
| Guess map mean (baseline) | 3,239 m | 3,014 m | n/a | ~0 % | ~0 % | n/a |
| A: classification (15 ep) | 204 m | 263 m | 306 m | 12.7 % | 71.5 % | 86.4 % / 98.4 % |
| C: regression (15 ep) | 242 m | 368 m | 737 m | 14.2 % | 51.6 % | n/a |
| C: regression (30 ep) | 72 m | 125 m | 228 m | 67.8 % | 91.2 % | n/a |
| Hybrid (15 ep) | 56 m | 139 m | 127 m | 82.7 % | 96.8 % | 86.5 % / 98.4 % |
| **Hybrid (30 ep)** | **48 m** | **133 m** | **106 m** | **88.4 %** | **97.1 %** | 87.1 % / 97.9 % |

![Test error distribution](report_figures/05_test_error_cdf.png)

### 8.2 What the numbers mean
- **All models beat the baseline by a factor of 16–67.** The CNN really recognises places.
- **Model A is limited by the grid, not by learning.** Even with the correct cell, it can only answer "the cell centre". For random points in a 500 m square, the average distance to the centre is about 190 m. Model A's 199–204 m is essentially this limit. Its classification itself is good: 86 % top-1 and 98 % top-5.
- **Model C must place the UAV anywhere on a 10 km map with only two numbers.** A small relative mistake becomes a large error in metres. It needs much longer training than the others.
- **The Hybrid combines both strengths.** Classification does the coarse work (which 500 m square) and the offset head refines inside it. The result is a 4× lower median error than A and 1.5× lower than C, from the same backbone.
- **Mean ≫ median** because of a small number of large errors:
  - 13 % of test images get the wrong cell, but only **2.1 %** are more than 1 km off;
  - most wrong cells are *neighbours* (border cases, a few hundred metres off);
  - a few are *look-alike* places far away.

### 8.3 Where on the map it works

Median Hybrid error per 500 m cell. Green means accurate. The red cells are mainly at the edge of the covered area, where training data is thin.

![Error map](report_figures/07_error_map.png)

### 8.4 Example predictions (Hybrid, 30 epochs)

Columns: camera frame | north-up model input | map at the **true** position (green circle) | map at the **predicted** position (red cross). Each map crop is 900 m × 900 m.

![Examples](report_figures/08_examples.png)

- **Rows 1–2:** typical results. The predicted map crop is practically the same place as the true one.
- **Row 3:** wrong cell, but the neighbouring one, about 300 m away in a regular residential grid.
- **Row 4:** a rare failure, 7.3 km away. These are the cause of the high mean error.

### 8.5 Robustness: diverse flight and imaging conditions (12,000 images, never trained on)

| Model | Median | Mean | Within 100 m | Within 250 m | Top-1 cell |
|---|---|---|---|---|---|
| A (15 ep) | 260 m | 736 m | 9.0 % | 47.4 % | 55.4 % |
| C (30 ep) | 260 m | 569 m | 13.6 % | 48.2 % | n/a |
| **Hybrid (30 ep)** | **174 m** | 776 m | **26.5 %** | **67.2 %** | 55.3 % |

![Robustness](report_figures/06_robustness.png)

**Findings:**
- **Altitude.** Error grows outside the training band, most strongly above it: the Hybrid's median is about 125–140 m inside 400–800 m, 206 m at 800–1,000 m and 299 m at 1,000–1,200 m. Higher altitude means a larger, smaller-scale view the network has never seen.
- **Camera tilt.** The median rises from 85 m (near-vertical) to 259 m at −75° to −70°. Part of this is **geometric, not a model failure**: the label is the UAV's own position, but a tilted camera looks at ground a few hundred metres ahead of the UAV.
- **Overall.** The Hybrid stays the best model. It degrades gracefully in the median but has more large failures (larger mean) in hard conditions.

---

## 9. Problems met and how they were solved

| Problem | Solution |
|---|---|
| The repo is a *generator*, not a ready dataset | Wrote our own configs and a 3-step pipeline (generate → build → check) |
| Default generator settings far too varied for a course project | Narrowed the conditions for training; harder conditions kept for a robustness set |
| A name clash in our generation script (`import sat2uav` hid the `sat2uav()` helper function) | Renamed the import |
| GPU renderer assumed Linux (EGL) | Got it working on native Windows (WGL); no WSL needed |
| First 10 km map download cut off partway (incomplete NAIP tile) | Retried; the second download succeeded |
| 30 fps rendering too slow for 4,400 flights | Render at 3 fps and keep every frame: same images, about 6× faster |
| 10 km map + small cells → too few images per cell | 500 m cells, plus the Hybrid's offset for precision |
| Generator does not fully respect the visibility range (some 3–5 km haze in the main set) | Accepted; reported as a limitation |
| Regression under-trained at 15 epochs | Long run: 30 epochs, all frames (242 m → 72 m) |

---

## 10. Limitations
- **Synthetic data.** UAV frames are rendered from the same orthophoto used as the map. Real flights would differ in date, season, shadows, sensor and 3-D effects, so real-world error would be higher.
- **Closed set.** The models only work over the 10 km area they were trained on. A new area needs new training data.
- **Known heading and altitude band.** Results depend on north-up rotation and near-nadir views. Tilted views and altitudes outside the band are clearly worse (Section 8.5).
- **Look-alike areas.** Regular residential grids cause most of the wrong-cell predictions.
- **Edge cells.** The map corners and the edge of the covered circle have little or no training data.

---

## 11. What is left to do

| # | Task | Why | Effort |
|---|---|---|---|
| 1 | **North-up ablation:** train the Hybrid without rotation (`--no-north-up`) | Shows how much the known heading helps | 1 overnight run |
| 2 | **Classical baseline: SIFT/ORB + RANSAC** against the map, with a rough prior position | The brief mentions *feature-matching algorithms*; gives a learned-vs-classical comparison | 2–3 days |
| 3 | **Model A, 30 epochs, all frames** | Fair comparison with the long C and Hybrid runs | 1 run |
| 4 | **Cell-size experiment:** 400 / 750 m | Accuracy vs. resolution trade-off; only needs `02_build_dataset.py --cell-m`, no new rendering | 2 runs |
| 5 | Optional: **top-k averaging** in the Hybrid (weight the top 3 cells by probability) | Could soften the neighbour-cell errors | Code only, no retraining |
| 6 | **Report and slides** | Final deliverable; this document is the first draft of the methods and results | Week 4 |

---

## 12. Files and how to reproduce

```
Project/
├── PROJECT_REPORT.md          ← this document
├── report_figures/            ← figures used here
├── sat2uav_configs/           ← generator settings (main + robustness)
├── scripts/
│   ├── 01_generate_data.py    ← download map, render flights (resumable)
│   ├── 02_build_dataset.py    ← labels, split by flight, JPEGs + CSVs
│   ├── 03_check_dataset.py    ← sanity-check figures
│   ├── 05_train.py            ← train/evaluate A, C, H
│   ├── uav_dataset.py         ← dataset, north-up pre-processing
│   └── uav_models.py          ← ResNet-18 + the three heads, loss, decoder
├── data/dataset/              ← 132,000 images, CSV labels, map, grid.json
└── runs/<A|C|H|C_long|H_long>/ ← best.pt, log.csv, results.json, predictions_*.csv
```

| Step | Command |
|---|---|
| Generate the data | `run_full.ps1`, or `python scripts/01_generate_data.py --repo ../Satellite-to-uav --size-km 10` |
| Build and check the dataset | `python scripts/02_build_dataset.py`, then `python scripts/03_check_dataset.py` |
| Train | `python scripts/05_train.py --model H --epochs 30 --frame-step 1 --name H_long` (also `--model A` or `--model C`) |
