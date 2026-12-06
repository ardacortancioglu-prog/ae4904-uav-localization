# GNSS-Denied UAV Localization with Deep Learning (AE 4904)

**Problem.** When GNSS is jammed or unavailable, can a UAV find out where it is from its camera alone?

**What we did.** We trained a convolutional neural network to answer that question from **one downward-looking camera image**. The answer is a position on a known 10 km × 10 km map of Las Vegas.

**Data.** 132,000 synthetic UAV images, rendered from real U.S. government aerial photos and elevation data.

**Models.** An ImageNet-pretrained **ResNet-18** in three variants (classification, regression and a hybrid), compared with a classical **SIFT** feature-matching baseline.

| | |
|---|---|
| **Best CNN (Hybrid)** | median error **48 m**, **88 %** of test images within 100 m, no prior position needed |
| **Area covered** | 100 km² around downtown Las Vegas, NV, USA |
| **Course** | AE 4904 – Introduction to AI & ML, December 2026 |
| **Full write-up** | [`PROJECT_REPORT.md`](PROJECT_REPORT.md) · PDF: [`reports/AE4904_progress.pdf`](reports/AE4904_progress.pdf) |
| **Dataset datasheet** | [`docs/DATASET.md`](docs/DATASET.md): full description of the data, sources, processing, columns and limitations |
| **Literature review** | [`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md): related work and how this project fits in |

![Pipeline](report_figures/01_pipeline.png)

---

## Contents
1. [The idea in short](#1-the-idea-in-short)
2. [The dataset, in detail](#2-the-dataset-in-detail)
   - [2.1 Where the data comes from](#21-where-the-data-comes-from)
   - [2.2 How one UAV image is made](#22-how-one-uav-image-is-made)
   - [2.3 Generator settings](#23-generator-settings-main-set-vs-robustness-set)
   - [2.4 Splits and sizes](#24-splits-and-sizes)
   - [2.5 Folder structure](#25-folder-structure-of-datadataset)
   - [2.6 Labels: every CSV column explained](#26-labels-every-csv-column-explained)
   - [2.7 Coordinate system and grid](#27-coordinate-system-and-grid)
   - [2.8 Per-flight metadata](#28-per-flight-metadata-videoscsv)
   - [2.9 Getting the dataset](#29-getting-the-dataset)
3. [Models](#3-models)
4. [Results](#4-results)
5. [Repository layout](#5-repository-layout)
6. [Getting started](#6-getting-started)
7. [Limitations](#7-limitations)
8. [Sources, licences and credits](#8-sources-licences-and-credits)

---

## 1. The idea in short

**Task.** We work over one fixed area, a "mission area" with a known map.
- **Input:** a single UAV camera image.
- **Output:** the UAV's position on the map, in metres.
- **Score:** distance from the true position, in metres.

**Assumptions** (realistic for a UAV that has lost GNSS):
- **Camera:** looks almost straight down (pitch −90° to −85°).
- **Altitude:** roughly known from the barometer (400–800 m above ground).
- **Heading:** known from the compass and gyros. We use it to rotate every image so north is up, the same orientation as the map.

**Why synthetic data?** Real UAV datasets with exact positions are rare and small. A generator gives us:
- exact labels for every image,
- as many images as we need,
- full control over flight and imaging conditions, which the brief asks us to vary.

---

## 2. The dataset, in detail

> The complete datasheet, covering motivation, collection, preprocessing, file formats, intended uses and limitations, is in **[`docs/DATASET.md`](docs/DATASET.md)**. Related work is in **[`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md)**.

### 2.1 Where the data comes from

The images are synthetic, but everything they are built from is **real, public data**:

| Ingredient | What it is | Who provides it | Details for our map |
|---|---|---|---|
| **NAIP aerial imagery** | Aerial orthophotos of the USA (the *National Agriculture Imagery Program*). Photographed from aircraft, corrected so that every pixel sits at its true map position. 4 bands: red, green, blue, near-infrared. | **USDA** Farm Production and Conservation Business Center | 9 tiles, all flown on **16 May 2024**, native resolution **0.6 m/pixel**. Tile IDs: `nv_m_3611555_{nw,ne,sw,se}`, `nv_m_3611556_{nw,sw}`, `nv_m_3611563_{nw,ne}`, `nv_m_3611564_nw` (`…_11_060_20240516`) |
| **USGS 3DEP elevation** | The *3D Elevation Program* seamless digital elevation model: ground height above sea level. It is a **bare-earth** model (terrain only, no buildings). | **U.S. Geological Survey** | Tile `n37w116`, 1/3 arc-second (about 10 m). Our area ranges from **536 m to 667 m** above sea level. |
| **Download service** | Both datasets are read from Microsoft's **Planetary Computer** STAC catalogue (collections `naip` and `3dep-seamless`). No account or API key needed. | Microsoft | Downloaded automatically by `sat2uav fetch` |
| **Renderer** | **sat2uav**, an open-source, GPU-accelerated generator of synthetic UAV flight videos. It drapes the aerial photo over the elevation model and "flies" a virtual camera over it. | [xsunseter-eng/Satellite-to-uav](https://github.com/xsunseter-eng/Satellite-to-uav) | Region **R2 (Las Vegas, NV)**, engine `gpu_opengl_raymarch` |

**The reference map** (`data/dataset/map/imagery.tif`):
- The 9 NAIP tiles are mosaicked, cut to a **10 km × 10 km square** around downtown Las Vegas (centre **36.1699° N, 115.1398° W**) and resampled to **1.0 m/pixel**.
- That gives a **10,000 × 10,000 pixel** image in **UTM zone 11N (EPSG:32611)**.
- It covers downtown, the I-15 / US-95 interchange, residential suburbs and the desert edge.
- This single image plays the role of the "satellite map" in the project brief.

### 2.2 How one UAV image is made

For each of the 4,400 flights, sat2uav does the following:

1. **Pick a random flight** inside the map: a start point within about 4.5 km of the centre, a heading, a speed and an altitude, all drawn from the ranges in 2.3.
2. **Pick random camera and imaging conditions:** field of view, camera tilt, sun position, haze, white balance, sensor noise, motion blur, lens defects.
3. **Fly for 10 seconds.** At each frame the GPU ray-marches from the virtual camera onto the elevation model textured with the NAIP photo, then applies the lighting, atmosphere and sensor effects.
4. **Save the output:** 30 frames per flight (3 frames per second), each 640 × 360 RGB, plus an XML file with the exact 6-DoF pose for every frame: latitude, longitude, altitude, yaw, pitch, roll and speed.

Our script `02_build_dataset.py` then turns these into a training dataset. It:
- converts each frame's lat/lon into map metres and pixels,
- computes the labels,
- splits by flight,
- saves the frames as JPEGs, with one CSV row per image.

### 2.3 Generator settings: main set vs. robustness set

The generator's defaults mix night scenes, 6 sensor types and altitudes up to 15 km, which is far too much for a course project. We **narrowed** the conditions for training and kept **harder** conditions for a separate test of robustness:

| Parameter | Main set (train / val / test) | Robustness set (test only) |
|---|---|---|
| Sensor | RGB colour, daytime | RGB colour, daytime |
| Altitude above ground | 400–800 m | **300–1,200 m** |
| Camera pitch | −90° to −85° (straight down) | **−90° to −70°** (up to 20° tilt) |
| Horizontal field of view | 45–60° | **35–70°** |
| Speed | 90–162 km/h | **90–252 km/h** |
| Sun elevation | 35–70° | **10–78°** (low sun, long shadows) |
| Haze visibility | 20–40 km configured (the generator's visibility model actually produced 2.5–40 km in both sets) | 5–40 km configured |
| Motion blur, rolling shutter, noise | mild | stronger |
| Lens defects (crack, water droplet) | none | 10 % of flights each |
| Image size | 640 × 360 px | 640 × 360 px |
| Flight length | 10 s at 3 fps = 30 images | same |

Exact settings: [`sat2uav_configs/ae4904_r2_train.yaml`](sat2uav_configs/ae4904_r2_train.yaml) and [`sat2uav_configs/ae4904_r2_robustness.yaml`](sat2uav_configs/ae4904_r2_robustness.yaml).

### 2.4 Splits and sizes

| Split | Flights | Images | Used for |
|---|---|---|---|
| **train** | 2,800 | 84,000 | training the networks |
| **val** | 600 | 18,000 | choosing the best epoch (early stopping) |
| **test** | 600 | 18,000 | final score, same conditions as training |
| **robustness** | 400 | 12,000 | final score under harder conditions, never trained on |
| **Total** | **4,400** | **132,000** | about 8 GB of JPEGs |

**Split rule: by flight, never by image.**
- The 30 frames of one flight are nearly identical.
- If they were spread over train and test, the network would effectively be tested on images it had already seen, and the scores would be far too optimistic.
- All frames of a flight are therefore in the same split, assigned randomly 70 / 15 / 15 with a fixed seed.

### 2.5 Folder structure of `data/dataset/`

```
data/dataset/
├── train.csv  val.csv  test.csv  robustness.csv   ← one row per image (labels, see 2.6)
├── videos.csv                                     ← one row per flight (conditions, see 2.8)
├── grid.json                                      ← grid definition and class → cell centre table (see 2.7)
├── dataset_info.json                              ← counts per split, settings used
├── map/
│   ├── imagery.tif                                ← the 10 km reference map (GeoTIFF, 4 bands, 1 m/px)
│   └── map_rgb.png                                ← the same map as a plain RGB image
├── images/
│   └── <split>/<flight_id>/<frame>.jpg            ← e.g. images/train/chunk_00__footage_000__footage_000/00000.jpg
└── figures/                                       ← sanity-check plots (trajectories, class counts, samples)
```

### 2.6 Labels: every CSV column explained

Every row of `train.csv`, `val.csv`, `test.csv` and `robustness.csv` is one image:

| Column | Meaning | Used by |
|---|---|---|
| `image` | Path of the JPEG, relative to `data/dataset/` | all |
| `split` | train / val / test / robustness | all |
| `video_id` | Which flight the image belongs to | splitting, analysis |
| `frame_index`, `time_sec` | Frame number in the flight (0–29), time in seconds | analysis |
| `class_idx` | Number of the 500 m grid cell the UAV is over (−1 = a cell with no training images) | **Model A**, Hybrid |
| `cell_id`, `cell_row`, `cell_col` | The same cell, as raw id and as row and column in the 20 × 20 grid | Hybrid, plots |
| `cell_off_x`, `cell_off_y` | Where inside its cell the UAV is: 0 = left/top edge, 1 = right/bottom edge | **Hybrid** |
| `x_norm`, `y_norm` | Position on the whole map, 0–1 | **Model C** |
| `x_m`, `y_m` | Position in metres from the map's top-left corner (x east, y south) | evaluation (error in m) |
| `pixel_col`, `pixel_row` | Same position in map pixels (equal to metres here, because 1 m/px) | plotting on the map |
| `lat`, `lon` | Real-world position (WGS 84) | reference |
| `alt_agl_m`, `alt_msl_m` | Altitude above ground and above sea level (m) | robustness analysis |
| `yaw_deg` | Heading (0° = north, clockwise) | **north-up rotation** |
| `pitch_deg` | Camera tilt (−90° = straight down) | robustness analysis |
| `speed_mps` | Ground speed (m/s) | analysis |

**Example row** (first training image):

| image | class_idx | cell_off_x, cell_off_y | x_m, y_m | lat, lon | alt_agl_m | yaw_deg | pitch_deg |
|---|---|---|---|---|---|---|---|
| `images/train/chunk_00__footage_000__footage_000/00000.jpg` | 69 | 0.52, 0.05 | 7,261 m, 2,526 m | 36.19180, −115.11414 | 659 m | 60.9° | −87.6° |

### 2.7 Coordinate system and grid

**Map frame:**
- **Origin:** the top-left (north-west) corner of the map, at UTM easting 662,304 m, northing 4,009,396 m (EPSG:32611).
- **Axes:** **x grows east, y grows south**, both in metres, so they match image pixel columns and rows.

**Grid for classification:**
- The map is divided into **20 × 20 cells of 500 m**.
- Flights only cover a circle around the centre, so **300 cells** contain data. These are the classes; 270 of them have at least 50 training images and are used by the models.

**`grid.json`** stores:
- the cell size and grid shape,
- the map's corner coordinates and CRS,
- for every class: its row, column and centre, in metres and in lat/lon.

**Other cell sizes:** `scripts/04_relabel_cells.py` rebuilds the labels with 400 m or 750 m cells without re-rendering anything.

### 2.8 Per-flight metadata (`videos.csv`)

One row per flight with everything the generator recorded, grouped as in its XML schema. Useful for analysing errors by condition:

| Group | Examples of columns |
|---|---|
| `Summary.*` | render engine, resolution, fps, duration |
| `SceneProvenance.*` | region, CRS, imagery and elevation collections, elevation range |
| `FlightParameters.*` | start position, heading, speed (m/s, km/h, knots, Mach), altitude (m, ft) |
| `CameraAndOptics.*` | spectral mode, horizontal FoV, camera depression angle, lens distortion k1, k2, p1, p2 |
| `LightingAndAtmosphere.*` | sun azimuth and elevation, shadow strength, colour temperature, haze, final visibility (km), glare |
| `SensorAndArtifacts.*` | shutter time, motion blur, rolling shutter, noise, lens crack or droplet |

### 2.9 Getting the dataset

The dataset (about 8 GB) is **not in this repository**, because GitHub limits file and repo sizes. You have two options:
- **Download it (recommended):** **(link coming soon – ask Arda)**. Unzip it so that you have `data/dataset/train.csv` and so on.
- **Regenerate it yourself:** install sat2uav and run `scripts/01_generate_data.py` → `02_build_dataset.py` → `03_check_dataset.py`. Rendering takes about 13 hours on a laptop GPU. See [`docs/DATA_GENERATION.md`](docs/DATA_GENERATION.md). The flight parameters are seeded, so the configs reproduce the same flights.

---

## 3. Models

All three models share the same **ResNet-18 backbone, pretrained on ImageNet**. It turns each north-up 224 × 224 image into 512 features (transfer learning). They differ only in the small output layer on top and in how that output becomes a position:

| Model | Output layer | How it gives a position | Loss |
|---|---|---|---|
| **A – classification** | 270 cell scores | centre of the most likely 500 m cell | cross-entropy |
| **C – regression** | 2 numbers (x, y) in 0–1 | × 10 km | L1 |
| **Hybrid** | 270 cell scores **+** an (x, y) offset for every cell | most likely cell + its offset inside the cell | cross-entropy + L1 |

![Models](report_figures/03_models.png)

**North-up pre-processing:**
1. Rotate the frame by its heading.
2. Cut the central disc.
3. Resize it to 224 × 224.

![North-up](report_figures/02_north_up.png)

**Training:**
- **Optimizer:** AdamW, with learning rate 1e-4 for the backbone and 1e-3 for the head, and a cosine schedule.
- **Batch and precision:** batch size 64, bfloat16 mixed precision.
- **Augmentation:** colour jitter. No flips, because a mirrored image shows a place that does not exist on the map.
- **Long runs:** 30 epochs on all 84,000 training images, about 1.5 h on a laptop GPU.

---

## 4. Results

**Test set** (18,000 images, 600 unseen flights):

| Method | Median error | Within 100 m | Needs a prior position? |
|---|---|---|---|
| Guess the map's average position | 3,239 m | ~0 % | no |
| A: grid-cell classification (500 m cells, 30 ep) | 205 m | 13 % | no |
| C: x/y regression (30 ep) | 72 m | 68 % | no |
| **Hybrid: cell + offset inside the cell (30 ep)** | **48 m** | **88 %** | **no** |
| Hybrid without north-up rotation (30 ep) | 54 m | 82 % | no |
| Hybrid, 400 m cells (15 ep) | 54 m | 84 % | no |
| Hybrid, 750 m cells (15 ep) | 65 m | 75 % | no |
| SIFT + RANSAC (300 images, search window ±250 m to ±2 km around a prior) | 25 m | 100 % | **yes** |

**Robustness set** (harder conditions never seen in training):
- **Hybrid (12,000 images):** median error 174 m.
- **SIFT (300 images, with a prior):** median error 122 m.
- **Both** get worse above 800 m altitude and with a tilted camera.

**Discussion point:** SIFT is very accurate here, partly because the UAV frames are rendered from the same orthophoto that serves as the map. It also needs a rough prior position, while the CNN needs none.

![Test error](report_figures/05_test_error_cdf.png)
![Examples](report_figures/08_examples.png)

---

## 5. Repository layout

```
├── README.md                 ← this page
├── PROJECT_REPORT.md         ← detailed report with all figures
├── PROJECT_SUMMARY.md        ← short dataset summary
├── CLAUDE.md                 ← project notes (also read by Claude Code)
├── requirements.txt          ← Python packages
├── docs/DATASET.md           ← datasheet: everything about the dataset
├── docs/LITERATURE_REVIEW.md ← literature review with 36 references
├── docs/DATA_GENERATION.md   ← how the dataset was generated (detailed commands)
├── reports/                  ← progress report PDF
├── report_figures/           ← figures used in the report
├── sat2uav_configs/          ← generator settings: main set + robustness set
├── scripts/
│   ├── 01_generate_data.py     download the map, render flights with sat2uav
│   ├── 02_build_dataset.py     labels, split by flight, JPEGs + CSVs
│   ├── 03_check_dataset.py     sanity-check figures
│   ├── 04_relabel_cells.py     rebuild labels for another cell size (400 / 750 m)
│   ├── 05_train.py             train + evaluate Model A / C / Hybrid
│   ├── 06_feature_baseline.py  SIFT (or ORB) + RANSAC baseline
│   ├── 07_make_report.py       builds the PDF report
│   ├── uav_dataset.py          dataset + north-up pre-processing
│   └── uav_models.py           ResNet-18 + the three heads, losses, decoding
├── runs/<name>/              ← config.json, log.csv, results.json per experiment (+ SIFT figures)
└── *.ps1                     ← Windows scripts that run whole stages unattended
```

---

## 6. Getting started

```bash
# 1. code
git clone https://github.com/ardacortancioglu-prog/ae4904-uav-localization.git
cd ae4904-uav-localization

# 2. environment (Python 3.10+, NVIDIA GPU recommended)
conda create -n ae4904 python=3.11 && conda activate ae4904
pip install -r requirements.txt          # for GPU: install torch from https://pytorch.org first

# 3. data: download dataset.zip (see 2.9) and unzip it to data/dataset/

# 4. train and evaluate
cd scripts
python 05_train.py --model H --epochs 30 --frame-step 1 --name H_long    # Hybrid, ~1.5 h on a laptop GPU
python 05_train.py --model A --name A                                     # Model A, short run
python 06_feature_baseline.py --n 300 --methods sift --split test        # SIFT baseline (CPU)
```

**Useful flags for `05_train.py`:**
- `--model A|C|H`: which model to train.
- `--epochs`: number of epochs.
- `--frame-step 3`: use every 3rd frame, for faster runs.
- `--no-north-up`: turn off the heading rotation.
- `--data`: use another labelled dataset folder, for example the 400 m cells.
- `--name`: name of the output folder in `runs/`.

**Outputs:** each run writes `runs/<name>/` containing `best.pt`, `log.csv`, `results.json`, and per-image predictions for test and robustness.

**Trained weights:** see the repo's **Releases** page. Save a file there as `runs/<name>/best.pt`.

---

## 7. Limitations

- **Synthetic images.**
  - The UAV images are rendered from the same aerial photo that is used as the map.
  - The elevation model is bare-earth, so buildings are flat textures without 3-D height or parallax.
  - Real flights would differ in date, season, shadows, camera and 3-D effects, so real-world errors would be larger. This also favours SIFT.
- **One fixed area.** The networks learn this 10 km map. A new area needs new training data.
- **Assumptions.** Results rely on a known heading (north-up) and a near-vertical camera. Tilted views and altitudes outside 400–800 m are clearly worse (robustness set).
- **Look-alike areas.** Regular residential street grids cause most wrong-cell predictions.
- **Coverage.** The map corners have no flights, and edge cells have few training images.

---

## 8. Sources, licences and credits

- **NAIP imagery:** U.S. Department of Agriculture (USDA), National Agriculture Imagery Program. Public domain.
- **USGS 3DEP:** U.S. Geological Survey, 3D Elevation Program. Public domain.
- **Microsoft Planetary Computer:** used to access NAIP and 3DEP (STAC API).
- **sat2uav:** synthetic UAV video generator by xsunseter-eng, [github.com/xsunseter-eng/Satellite-to-uav](https://github.com/xsunseter-eng/Satellite-to-uav). See that repository for its licence.
- **ResNet-18 and ImageNet weights:** torchvision (PyTorch).
- **OpenCV:** SIFT and RANSAC for the classical baseline.
