# AE 4904 – GNSS-Denied UAV Localization: Project Summary

*Status as of 2 December 2026: dataset finished and checked. Model training has not started yet.*

---

## 1. Project in one paragraph

**Goal.** Estimate a UAV's position over a known area from one downward-looking camera image, with no GNSS.

**Method.** The problem is solved with **machine learning**: an ImageNet-pretrained **ResNet-18**, fine-tuned (transfer learning).

**Three model variants to compare:**
- **(a) Classification:** predict which 500 m grid cell of the map the UAV is over.
- **(c) Regression:** predict the UAV's x/y position on the map directly.
- **Hybrid:** predict the cell, then the offset inside that cell, for a refined position.

**Data.** Synthetic UAV flights rendered over real aerial imagery of Las Vegas with the open-source **sat2uav** generator.

---

## 2. What we decided, and why

| Decision | Choice | Reason |
|---|---|---|
| Course fit | ML-based localization, not classical-only | AE 4904 is an Intro to AI & ML course, so it needs a learned model |
| Data source | sat2uav generator, region **R2 Las Vegas** | Exact position labels, open data (NAIP + USGS 3DEP), full control over conditions |
| Shrinking the data | Narrow the conditions, not only the count | The default generator mixes 6 spectral modes, night, 120 m–15 km altitude and oblique views, which is too hard for a small CNN |
| Map size | **10 km × 10 km** square (side length) around downtown Las Vegas | Larger, more varied area: downtown, suburbs, desert edge |
| Amount of data | **4,000 main + 400 robustness flights** | Enough images per grid cell for a 10 km map |
| Rendering speed | 3 fps, every frame saved | Same 30 images per flight, about 6× faster than 30 fps |
| Grid cell size | **500 m** (300 classes) | Smaller cells would leave too few images per class |
| Split rule | **By flight**, 70 / 15 / 15 | The 30 frames of one flight are nearly identical, so splitting by frame would leak test images into training |
| Robustness set | Separate flights in harder conditions, never trained on | Covers the brief's "diverse flight and imaging conditions" |

---

## 3. The generator configuration (shrunk on purpose)

| Parameter | Main set (train/val/test) | Robustness set |
|---|---|---|
| Spectral mode | RGB only | RGB only |
| Time of day | Day only | Day only |
| Altitude AGL | 400–800 m | 300–1,200 m |
| Camera pitch | −90° to −85° (near-nadir) | −90° to −70° |
| Field of view | 45–60° | 35–70° |
| Speed | 90–160 km/h | 90–250 km/h |
| Sun elevation | 35–70° | 10–78° |
| Haze visibility | 20–40 km (set) | 5–40 km |
| Motion blur / noise | Mild | Stronger |
| Lens defects (crack, droplet) | None | 10% each |
| Resolution | 640 × 360 | 640 × 360 |

Config files: `sat2uav_configs/ae4904_r2_train.yaml`, `sat2uav_configs/ae4904_r2_robustness.yaml`

---

## 4. Pipeline (scripts in `scripts/`)

| Step | Script | What it does |
|---|---|---|
| 1 | `01_generate_data.py` | Downloads the 10 km map, picks a working GPU renderer, renders flights in resumable chunks of 50 |
| 2 | `02_build_dataset.py` | Reads each flight's XML telemetry, computes labels, splits by flight, writes JPEG images and CSV files |
| 3 | `03_check_dataset.py` | Sanity-check figures: positions on the map, class counts, sample images, condition ranges |
| — | `run_full.ps1` | Runs steps 1→2→3 unattended on Windows |

Run environment: native Windows, conda env `sat2uav`, GPU renderer `gpu_opengl_raymarch`. The full run ended on 2 December 2026 at 20:23.

---

## 5. The final dataset (`data/dataset/`)

### Reference map
- 10,000 × 10,000 px at 1.0 m/px (EPSG:32611, UTM zone 11N)
- Centre 36.1699° N, 115.1398° W (downtown Las Vegas)
- Built from 9 NAIP tiles taken on 16 May 2024, plus a USGS 3DEP elevation model (536–667 m above sea level)

### Splits

| Split | Flights | Images | Grid cells covered |
|---|---|---|---|
| Train | 2,800 | 84,000 | 300 |
| Validation | 600 | 18,000 | 271 |
| Test | 600 | 18,000 | 267 |
| Robustness | 400 | 12,000 | 259 |
| **Total** | **4,400** | **132,000** | |

### Labels in each CSV row

| Purpose | Columns |
|---|---|
| (a) classification | `class_idx` (0–299; −1 = cell never seen in training) |
| Hybrid refinement | `cell_off_x`, `cell_off_y`: position inside the cell (0–1) |
| (c) regression | `x_norm`, `y_norm` (0–1); also `x_m`, `y_m` in metres (origin = top-left corner, x east, y south) |
| Geo / pixel | `lat`, `lon`, `pixel_col`, `pixel_row` |
| Flight state | `alt_agl_m`, `yaw_deg`, `pitch_deg`, `speed_mps` |
| Per-flight conditions | `videos.csv`: sun, visibility, FoV, … |

Other files:
- `grid.json`: class → cell centre, in metres and lat/lon
- `map/imagery.tif`, `map/map_rgb.png`
- `figures/`

### Quality checks (from the figures and CSVs)
- **Positions land on the map.** Flights cover a circle of about 4.5 km radius around the centre. The corners have no data by design.
- **Ranges are respected.** The CSVs show altitude 396–809 m, pitch −90° to −85° and speed 90–162 km/h in train/test, and 301–1,201 m with pitch down to −70° in the robustness set.
- **Class balance.**
  - Training images per class: median 299, maximum 568.
  - 33 edge-of-circle classes have fewer than 100 training images.
- **Almost no unseen cells.** Only 3 validation, 14 test and 44 robustness images fall in a cell with no training data.
- **Trivial baseline.** Always guessing the mean training position gives a median test error of **3,239 m**. Every model must clearly beat this.

![Map and trajectories](data/dataset/figures/1_map_trajectories.png)
![Images per class](data/dataset/figures/2_class_counts.png)
![Sample images](data/dataset/figures/3_samples.png)

---

## 6. Problems we hit and how they were solved

| Problem | Fix |
|---|---|
| The repo is a generator, not a ready dataset | Wrote our own configs and a 3-step pipeline |
| My script's `import sat2uav` hid its own `sat2uav()` helper function | Claude Code renamed the import |
| GPU renderer expected Linux (EGL) | Claude Code got it working on native Windows (WGL), so no WSL was needed |
| First 10 km map download broke partway (incomplete tile read) | Retried; the second download succeeded |
| 30 fps rendering was slow for 4,400 flights | Rendered at 3 fps with every frame kept: same images, about 6× faster |
| Generator does not fully honour the visibility range (some 3–5 km haze in the main set) | Accepted; noted as a limitation |
| A 10 km map with 300 m cells would leave many cells nearly empty | Moved to 500 m cells plus the hybrid offset for refinement |

---

## 7. Limitations to state in the report
- **Synthetic-to-real gap.** UAV frames are rendered from the same orthophoto used as the map, which is easier than real flights (different dates, seasons, cameras).
- **Closed set.** The models work only over this mapped area.
- **Repetitive urban texture.** Similar-looking street grids can confuse neighbouring cells.
- **Simplifying assumptions.** Near-nadir camera and a known altitude band; heading is recorded but is not used unless we choose to.
- **Coverage gaps.** The map corners and the edge of the circle have little or no data.

---

## 8. Next steps (weeks 2–4)
1. **Training script.** Build a dataloader from the CSVs and train Model A (classification), Model C (regression) and the hybrid on ResNet-18.
2. **Experiments.**
   - E1: compare A, C and the hybrid on test.
   - E2: cell size 400 / 500 / 750 m (rebuild labels with `--cell-m`, no new rendering).
   - E3: rotate images north-up using the known heading.
   - E4: robustness breakdown by altitude, pitch and visibility.
3. **Classical baseline.** SIFT/ORB matching against the map with a rough prior. This matches the brief's "feature-matching algorithms" wording and gives a learned-vs-classical comparison.
4. **Metrics.**
   - Error in metres: median, mean, 90th percentile.
   - Success rate: share of images under 100 m and under 250 m.
   - Model A only: top-1 and top-5 accuracy.
5. **Report and slides.**

Full plan: AE 4904 Project Plan (Claude doc). Commands: `README.md`.
