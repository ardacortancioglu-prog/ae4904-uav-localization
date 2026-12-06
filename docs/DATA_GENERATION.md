# AE 4904 – UAV localization dataset (sat2uav, region R2 Las Vegas)

The full plan is in the project plan doc. This file only lists the commands.

## 0. Where to run

sat2uav's GPU renderer creates its OpenGL context with **EGL**, which only works on Linux.
- **Recommended: WSL2 (Ubuntu) on this PC.** WSLg gives it GPU OpenGL.
  Inside WSL your project folder is `/mnt/c/Users/Arda/Desktop/MSC_RELOADED/AE4904/Project`.
- **Or Google Colab** (Linux + NVIDIA GPU). Copy this folder to Drive and run the same commands.
- Native Windows: only `cpu_raymarch` will work (slow). `01_generate_data.py` tries the GPU engines
  first and falls back to the CPU one automatically.

## 1. Install sat2uav (once)

```bash
sudo apt install -y ffmpeg libegl1 libgl1 git python3-venv     # WSL/Ubuntu (Colab already has most)
cd /mnt/c/Users/Arda/Desktop/MSC_RELOADED/AE4904
git clone https://github.com/xsunseter-eng/Satellite-to-uav
python3 -m venv .venv && source .venv/bin/activate
pip install -e "./Satellite-to-uav[dev]" matplotlib pandas
cd Satellite-to-uav && pytest -v && cd ..          # expect: 6 passed
sat2uav list-regions                                # confirm the R2 id (R2_LAS_VEGAS_NV)
```

## 2. Generate, build, check

```bash
cd Project
python scripts/01_generate_data.py --repo ../Satellite-to-uav     # 10 km map, 4000 + 400 flights; re-run to resume
python scripts/02_build_dataset.py                                 # -> data/dataset/
python scripts/03_check_dataset.py                                 # -> data/dataset/figures/
```

Quick trial first (recommended): `python scripts/01_generate_data.py --repo ../Satellite-to-uav --train-videos 20 --robust-videos 4`,
then build + check. If the figures look right, delete `data/raw/R2/train_videos` and `robustness_videos` and run the full command.

Useful options
- `01_generate_data.py --lat 36.17 --lon -115.20` moves the map centre (e.g. to mix urban and desert).
- `02_build_dataset.py --cell-m 400` rebuilds the labels with other grid cells (default 500 m, no re-rendering).
- `02_build_dataset.py --img-width 320` stores smaller images.

## 3. What you get (`data/dataset/`)

| File | Content |
|---|---|
| `train.csv`, `val.csv`, `test.csv` | one row per image; split by video (70/15/15) |
| `robustness.csv` | wider flight/imaging conditions, evaluation only |
| `images/<split>/<video>/<frame>.jpg` | the UAV keyframes |
| `videos.csv` | all XML metadata per video (FoV, sun, visibility, ...) |
| `grid.json` | cell size, class → cell centre (m and lat/lon) |
| `map/imagery.tif`, `map/map_rgb.png` | the reference satellite map |

Label columns:
- **(a) classification:** `class_idx` (−1 = cell never seen in training); `cell_off_x`, `cell_off_y` = position inside the cell (0..1) for the hybrid model
- **(c) regression:** `x_norm`, `y_norm` in [0, 1] (origin top-left, x east, y south); `x_m`, `y_m` in metres
- **Extras:** `lat`, `lon`, `alt_agl_m`, `yaw_deg`, `pitch_deg`, `speed_mps`
