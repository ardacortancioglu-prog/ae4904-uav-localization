# GNSS-Denied UAV Localization with Deep Learning (AE 4904)

The project estimates a UAV's position on a map from **one downward-looking camera image**, with no GNSS.
- **Data:** 132,000 synthetic UAV images rendered over a 10 km × 10 km map of Las Vegas.
- **Models:** an ImageNet-pretrained **ResNet-18**, fine-tuned in three variants (classification, regression and a hybrid).
- **Baseline:** classical **SIFT** feature matching + RANSAC.

**Best CNN (Hybrid):** median error **48 m**, and 88 % of test images within 100 m, over a 100 km² area, with no prior position needed.

📄 Full write-up: [`PROJECT_REPORT.md`](PROJECT_REPORT.md) · PDF: [`reports/AE4904_progress.pdf`](reports/AE4904_progress.pdf)

![Pipeline](report_figures/01_pipeline.png)

---

## Results (test set: 18,000 images from 600 unseen flights)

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

**Discussion point:** SIFT is very accurate here partly because the UAV frames are rendered from the same orthophoto that serves as the map. It also needs a rough prior position, while the CNN needs none.

![Examples](report_figures/08_examples.png)

---

## Repository layout

```
├── README.md                 ← this page
├── PROJECT_REPORT.md         ← detailed report with all figures
├── PROJECT_SUMMARY.md        ← short dataset summary
├── CLAUDE.md                 ← project notes (also read by Claude Code)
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

## Getting started (teammates)

### 1. Get the code
```bash
git clone https://github.com/ardacortancioglu-prog/ae4904-uav-localization.git
cd ae4904-uav-localization
```

### 2. Get the dataset (not in Git: about 8 GB)
Download **`dataset.zip`** from: **(link coming soon – ask Arda)**
Unzip it so that the folder is `data/dataset/` (with `train.csv`, `val.csv`, `test.csv`, `robustness.csv`, `images/`, `map/`, `grid.json`).

### 3. Get the trained models (optional, not in Git)
They are on the **Releases** page of this repo (`best.pt`, about 45 MB each).
Put each one in `runs/<name>/best.pt`.

### 4. Python environment
```bash
conda create -n ae4904 python=3.11
conda activate ae4904
pip install -r requirements.txt
```
You need an NVIDIA GPU with CUDA for training. Evaluation and the SIFT baseline also run on CPU, but slowly.

### 5. Run
```bash
cd scripts
python 05_train.py --model H --epochs 30 --frame-step 1 --name H_long    # train the Hybrid (~1.5 h on a laptop GPU)
python 06_feature_baseline.py --n 300 --methods sift --split test       # SIFT baseline (CPU); --methods sift,orb adds ORB
```
Use `--model A` or `--model C` for the other two models, and `--no-north-up` for the rotation ablation.

**Regenerating the data from scratch** (only if needed; about 13 h of GPU rendering): see [`docs/DATA_GENERATION.md`](docs/DATA_GENERATION.md).

---

## Data source and credits
- **Synthetic flights:** [sat2uav](https://github.com/xsunseter-eng/Satellite-to-uav), region R2 (Las Vegas).
- **Imagery:** USDA NAIP aerial imagery (public domain).
- **Elevation:** USGS 3DEP.
- **Backbone:** torchvision ResNet-18, ImageNet weights.
- **Limitations:** the images are synthetic and rendered from the same orthophoto used as the map, so real-flight accuracy will be lower. Details in `PROJECT_REPORT.md`, section 10.
