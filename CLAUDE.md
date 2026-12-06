# AE 4904 project – notes for Claude Code

Intro to AI & ML course project (4 weeks): estimate a UAV's position over a known map from one
downward-looking camera image, GNSS-denied. Two CNN approaches on an ImageNet-pretrained ResNet-18:
(a) grid-cell classification and (c) direct x/y regression. The full plan is in the project plan doc (see README).

## Data pipeline (already written; run it, do not rewrite it)
- Generator: sat2uav (https://github.com/xsunseter-eng/Satellite-to-uav), region R2 Las Vegas.
- Map: 10 km x 10 km square (side length, not radius) centred on R2 default (36.1699, -115.1398), 1 m/px.
- `sat2uav_configs/ae4904_r2_train.yaml`: 4000 flights, narrow conditions (day, RGB, nadir, 400-800 m AGL),
  rendered at 3 fps with every frame a keyframe (30 images per 10 s flight).
- `sat2uav_configs/ae4904_r2_robustness.yaml`: 400 flights, wider conditions, evaluation only.
- `scripts/01_generate_data.py --repo <path>`: fetch map, pick render engine, render in resumable chunks of 50.
- `scripts/02_build_dataset.py`: labels + split BY VIDEO (70/15/15) -> `data/dataset/`.
- `scripts/03_check_dataset.py`: sanity figures -> `data/dataset/figures/`.

## Decisions (2026-12-02)
- 10 km map + 4000/400 flights (user's choice: more data, larger area).
- Labels: 500 m cells for Model A (default of 02_build_dataset.py, ~250 reachable classes);
  refined position from Model C (x/y regression) and the hybrid model (cell class + `cell_off_x/y`
  offset inside the cell). Report error in metres for all three.
- Flight start points are sampled inside a circle of ~0.45 x map width around the centre, so the map
  corners get no data; that is expected.
- Disk: raw PNG keyframes ~50 GB for 132k images; built JPEG dataset ~8 GB. After 02 succeeds the raw
  `train_videos`/`robustness_videos` PNGs can be deleted (keep `scene/`).

## How to run it
1. sat2uav's GPU renderer forces an EGL OpenGL context (Linux only). On this Windows PC use WSL2
   (project path inside WSL: /mnt/c/Users/Arda/Desktop/MSC_RELOADED/AE4904/Project). Native Windows
   only works with the slow `cpu_raymarch` engine.
2. Install: clone the repo next to Project/, venv, `pip install -e "./Satellite-to-uav[dev]" matplotlib pandas`,
   `pytest -v` in the repo (expect 6 passed), `sat2uav list-regions` to confirm the id `R2_LAS_VEGAS_NV`.
3. Trial first: `python scripts/01_generate_data.py --repo ../Satellite-to-uav --train-videos 20 --robust-videos 4`,
   then 02 and 03. Open `data/dataset/figures/1_map_trajectories.png` and `3_samples.png` and check that
   positions sit on the map and the images look like the map at those positions.
4. If the trial is right: delete `data/raw/R2/train_videos` and `data/raw/R2/robustness_videos`, run the full 01, then 02 and 03.

## Things to verify on the first real output (the scripts were written from reading the repo, not from real output)
- XML tags: root `UAVFootageMetadata`; `TelemetryFrames/Frame` with attrs `index`, `timeSec`, `keyframePng`
  and children `Lat`, `Lon`, `AltitudeAGLM`, `YawDeg`, `PitchDeg`, `SpeedMPS`.
- `keyframePng` path resolves to the PNG (02 prints a warning per missing image).
- The trajectory points in figure 1 land inside the map, not in a corner or off it.
- Does `sat2uav generate` honour our YAML ranges (check `alt_agl_m` / `pitch_deg` in figure 4)?
If something does not match, fix 02_build_dataset.py minimally and say what changed.

## Style
The user wants short, readable, well-commented code that is easy to explain in a course report.
