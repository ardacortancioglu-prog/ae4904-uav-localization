# Datasheet: AE4904-LV10 Synthetic UAV Localization Dataset

*A full description of the dataset used in this project, following the "datasheets for datasets" idea (Gebru et al., 2021): why it was made, what is in it, how it was made, how it may be used, and its limitations.*

| | |
|---|---|
| **Name** | AE4904-LV10 (Las Vegas, 10 km map) |
| **Version** | 1.0, built 2 December 2026 |
| **Task** | Absolute visual localization: UAV camera image → position on a known map |
| **Size** | 132,000 RGB images (640 × 360 JPEG) from 4,400 synthetic flights; about 8 GB |
| **Area** | 10 km × 10 km around downtown Las Vegas, NV, USA (centre 36.1699° N, 115.1398° W) |
| **Made by** | Arda (AE 4904 project team), with the open-source sat2uav generator |
| **Source data** | USDA NAIP aerial imagery (2024) + USGS 3DEP elevation; both public domain |

---

## 1. Motivation

**Why was the dataset made?**
- The AE 4904 project asks for a UAV localization method that works without GNSS and that can be evaluated across diverse flight and imaging conditions.
- Real UAV datasets with exact positions exist (see `LITERATURE_REVIEW.md`, Section 6), but they are small, cover few conditions, or are built for building retrieval rather than UAV self-positioning.
- A generator gives exact labels, enough images to train a CNN, and full control over conditions.

**What gap does it fill for us?** It provides three things in one dataset:
- many images over one large, fixed map,
- a clean in-distribution test set,
- a separate **robustness** set with harder conditions.

---

## 2. Composition

### 2.1 What one sample is
One sample is **one UAV camera frame** plus the UAV's exact state when it was taken:
- **Image:** 640 × 360 px, RGB, JPEG (quality 95).
- **Position:** map metres, map pixels, lat/lon, grid cell and offset inside the cell.
- **Flight state:** altitude above ground and above sea level, heading (yaw), camera pitch, speed.

Each frame also belongs to a **flight** (30 frames, 10 s). The flight carries its full imaging conditions in `videos.csv`.

### 2.2 Size and splits

| Split | Flights | Images | Conditions | Purpose |
|---|---|---|---|---|
| train | 2,800 | 84,000 | main | training |
| val | 600 | 18,000 | main | model selection / early stopping |
| test | 600 | 18,000 | main | final in-distribution score |
| robustness | 400 | 12,000 | wider and harder | final out-of-distribution score |
| **total** | **4,400** | **132,000** | | |

**How the splits were made:**
- **Train, val and test:** all three come from one run of 4,000 flights, split **by flight** (70 / 15 / 15, random with a fixed seed). No flight appears in two splits.
- **Robustness:** a separate run of 400 flights with its own settings and seed.

### 2.3 Conditions (measured from the data, not only configured)

| Parameter | Main set | Robustness set |
|---|---|---|
| Altitude above ground | 396–809 m | 301–1,201 m |
| Camera pitch | −90° to −85° | −90° to −70° |
| Horizontal field of view | 45.0–60.0° | 35.1–69.8° |
| Speed | 90–162 km/h | 90–252 km/h |
| Sun elevation | 35–70° | 10–78° |
| Visibility (haze) | 2.5–40 km | 2.5–40 km |
| Lens crack / water droplet | none | about 10 % of flights each |
| Spectral mode | RGB | RGB |
| Time of day | day | day |

**Note on visibility:** we configured 20–40 km for the main set. The generator's physical visibility model still produced visibilities down to about 2.5 km, so some main-set flights are hazier than intended.

### 2.4 Spatial coverage
- **Where flights start:** inside a circle of about 4.5 km radius around the map centre, so the **map corners have no data**.
- **Grid:** the map is divided into 20 × 20 cells of 500 m.
  - **300 cells** contain training images.
  - **270** of them have at least 50 training images and are used as classes.
  - Median: **299** training images per cell. 33 edge cells have fewer than 100.
- **Unseen cells:** only 3 val, 14 test and 44 robustness images fall in a cell without training images.
- **Land cover:** dense downtown (high-rises, casinos), the I-15 / US-95 freeway interchange, regular residential street grids, commercial areas, parks, and the desert edge.

### 2.5 Is anything missing or noisy?
- **Labels have no noise.** Positions come directly from the renderer's telemetry, so they are exact. This is not true of real GNSS-labelled data.
- **Visibility** exceeds the configured range (see 2.3).
- **The camera does not look exactly straight down.** Pitch is between −90° and −85°, so the image centre can be up to about 70 m away from the point directly below the UAV (at 800 m altitude). The label is the **UAV's position**, not the image centre.

### 2.6 Does it contain personal or sensitive data?
- **No people or private information is identifiable.** NAIP imagery is public aerial photography at 0.6 m/pixel (resampled to 1 m), where people and licence plates cannot be identified.
- **The area is a public city area.**

---

## 3. Collection process (how it was made)

### 3.1 Source data

| Source | Provider | Content | Used version |
|---|---|---|---|
| **NAIP** | USDA (National Agriculture Imagery Program) | Aerial orthophotos, 4 bands (R, G, B, NIR), 0.6 m | 9 tiles flown 16 May 2024: `nv_m_3611555_{nw,ne,sw,se}`, `nv_m_3611556_{nw,sw}`, `nv_m_3611563_{nw,ne}`, `nv_m_3611564_nw` (suffix `_11_060_20240516`) |
| **3DEP seamless DEM** | USGS (3D Elevation Program) | Bare-earth terrain height | tile `n37w116`, 1/3 arc-second; heights 536–667 m |
| **Access** | Microsoft Planetary Computer (STAC API) | Collections `naip`, `3dep-seamless` | queried automatically, no key |

### 3.2 Map construction (`sat2uav fetch`)
1. Query the STAC API for NAIP and 3DEP tiles covering a 10 km × 10 km square around the region centre.
2. Mosaic the tiles and reproject them to **UTM zone 11N (EPSG:32611)**.
3. Resample to **1.0 m/pixel**: imagery bilinear, elevation bilinear.
4. Write `imagery.tif` (10,000 × 10,000 px, 4 bands) and `dsm.tif` (elevation on the same grid).

### 3.3 Flight rendering (`sat2uav generate`, engine `gpu_opengl_raymarch`)

For each flight:
1. **Sample the flight:** start point (within about 4.5 km of the centre), heading, speed and altitude, uniformly within the configured ranges.
2. **Sample the camera and conditions:** field of view, pitch, sun azimuth and elevation, shadow strength, colour temperature, white-balance tint, haze, glare, shutter time (motion blur), rolling shutter, auto-exposure, sensor noise and lens defects.
3. **Render 30 frames** (10 s at 3 fps). For every pixel, the GPU ray-marches from the virtual camera onto the elevation surface textured with the NAIP image, then applies lighting, atmosphere and sensor effects.
4. **Write the outputs:** an MP4, 30 PNG keyframes and an XML file (`UAVFootageMetadata` schema 1.1) with the full pose of every frame and all sampled conditions.

**Rendering time:** about 12.7 hours for all 4,400 flights on a laptop GPU (1–2 December 2026). The flights were rendered in resumable chunks of 50.

### 3.4 Settings files
- Main set: `sat2uav_configs/ae4904_r2_train.yaml` (4,000 flights, seed 42)
- Robustness set: `sat2uav_configs/ae4904_r2_robustness.yaml` (400 flights, seed 777)
- Each chunk of 50 flights uses the seed `base_seed × 100 + chunk_index`.

---

## 4. Preprocessing and labelling (`scripts/02_build_dataset.py`)

1. **Parse** every flight XML and keep the frames that have a keyframe image.
2. **Convert** each frame's lat/lon into the map's UTM coordinates with `pyproj`, then into **metres from the map's top-left corner**: x to the east, y to the south. Because the map is 1 m/px, these equal pixel column and row.
3. **Drop** frames outside the map (the script prints how many).
4. **Labels:**
   - `x_norm`, `y_norm` = position ÷ map size, in [0, 1]. Used by **Model C**.
   - `cell_col`, `cell_row` = ⌊position ÷ 500 m⌋. `class_idx` = index among the cells that occur in the training split (−1 otherwise). Used by **Model A**.
   - `cell_off_x`, `cell_off_y` = position inside the cell, in [0, 1]. Used by the **Hybrid**.
5. **Split** flights 70 / 15 / 15 into train / val / test with a fixed seed.
6. **Save** each frame as JPEG (quality 95) at `images/<split>/<flight_id>/<frame>.jpg` and write one CSV per split.
7. **Write** `grid.json` (grid definition, class → cell centre in metres and lat/lon), `videos.csv` (all per-flight metadata, flattened) and `dataset_info.json` (counts and settings).

**Other cell sizes:** `scripts/04_relabel_cells.py` rebuilds the labels with another cell size (400 m, 750 m) from the same images.

**Applied at training time** (in `scripts/uav_dataset.py`, not stored in the dataset):
- north-up rotation by `yaw_deg`,
- central-disc crop, resized to 224 × 224,
- colour jitter,
- ImageNet normalisation.

---

## 5. File format reference

```
data/dataset/
├── train.csv  val.csv  test.csv  robustness.csv
├── videos.csv
├── grid.json
├── dataset_info.json
├── map/imagery.tif   map/map_rgb.png
├── images/<split>/<flight_id>/<frame>.jpg
└── figures/
```

### 5.1 Per-image CSV columns

| Column | Type | Unit / range | Description |
|---|---|---|---|
| `image` | str | path | JPEG path relative to `data/dataset/` |
| `split` | str | train/val/test/robustness | split name |
| `video_id` | str | | flight id (`chunk_XX__footage_YYY__footage_YYY`) |
| `frame_index` | int | 0–29 | frame number within the flight |
| `time_sec` | float | s | time since the flight start |
| `class_idx` | int | 0–299, −1 | grid-cell class (−1 = cell absent from train) |
| `cell_id` | int | 0–399 | raw cell id = row × 20 + column |
| `cell_row`, `cell_col` | int | 0–19 | cell position in the 20 × 20 grid |
| `cell_off_x`, `cell_off_y` | float | 0–1 | position inside the cell (0 = west/north edge) |
| `x_norm`, `y_norm` | float | 0–1 | position on the whole map |
| `x_m`, `y_m` | float | m | metres from the top-left corner (x east, y south) |
| `pixel_col`, `pixel_row` | float | px | map pixel (= metres at 1 m/px) |
| `lat`, `lon` | float | degrees (WGS 84) | geographic position |
| `alt_agl_m` | float | m | altitude above ground |
| `alt_msl_m` | float | m | altitude above mean sea level |
| `yaw_deg` | float | ° (0 = north, clockwise) | heading |
| `pitch_deg` | float | ° (−90 = straight down) | camera pitch |
| `speed_mps` | float | m/s | ground speed |

### 5.2 `grid.json`

| Key | Value in v1.0 |
|---|---|
| `cell_m` | 500 |
| `n_cols`, `n_rows` | 20, 20 |
| `num_classes` | 300 |
| `map_width_m`, `map_height_m` | 10,000, 10,000 |
| `map_res_m` | 1.0 |
| `map_crs` | EPSG:32611 |
| `map_top_left_easting`, `map_top_left_northing` | 662,304.05, 4,009,396.31 |
| `classes[]` | per class: `class_idx`, `cell_id`, `cell_row`, `cell_col`, `center_x_m`, `center_y_m`, `center_lat`, `center_lon` |

**Converting between map metres and UTM:**
- easting = `map_top_left_easting + x_m`
- northing = `map_top_left_northing − y_m`

### 5.3 `videos.csv` (one row per flight)

All XML fields, flattened as `<Section>.<Field>`:

| Section | Fields (selection) |
|---|---|
| `Summary` | VideoFile, RenderEngine, ResolutionWidth/Height, FPS, DurationSec, TotalFrames, KeyframeInterval |
| `SceneProvenance` | RegionId, Country, CRS, GSDMeters, OriginLat/Lon, ImageryCollection, DSMCollection, ElevationMin/MaxMSL, HasRealNIR, HasRealDSM |
| `FlightParameters` | StartEasting/NorthingM, StartOffsetFromOriginM, YawDeg, SpeedMPS/KMH/KTAS, MachNumberISA, AltitudeAGLMeters/Feet |
| `CameraAndOptics` | SpectralMode, HorizontalFOVDeg, PitchDepressionDeg, DistortionK1/K2/P1/P2 |
| `LightingAndAtmosphere` | IsNight, SunAzimuthDeg, SunElevationDeg, ShadowStrength, ColorTempKelvin, WhiteBalanceTint, HazeEnabled, VisibilityKM, final_visibility_km, SunGlareEnabled, GlareIntensity, SpecularGlint, weather_state |
| `SensorAndArtifacts` | MotionBlurEnabled, ShutterSec, rolling shutter, auto-exposure, noise, lens crack and droplet |

Join it to the image CSVs on `video_id`.

---

## 6. Uses

**Intended uses:**
- training and comparing CNNs for absolute UAV localization over a known map (classification, regression, hybrid);
- comparing learned methods with classical feature matching;
- studying robustness to altitude, camera tilt, lighting, haze and lens defects.

**Uses to avoid, or to report with care:**
- **Claims about real-flight accuracy.** The images are rendered from the same orthophoto that serves as the map, and buildings have no 3-D height, so accuracy will be optimistic (see Section 8).
- **Generalization to other cities or maps.** The dataset covers one 10 km area.
- **Evaluating methods that rely on image ↔ map appearance differences** (season, sensor): there are none in this data.

---

## 7. Distribution and maintenance
- **Repository:** code, configs and documentation at https://github.com/ardacortancioglu-prog/ae4904-uav-localization
- **Data files:** shared as a zip download (link in the README). Too large for GitHub.
- **Reproducibility:** run `scripts/01_generate_data.py` → `02` → `03` with the two configs. Flight parameters are seeded; small rendering differences between GPUs are possible.
- **Licence of the source data:** NAIP and 3DEP are U.S. government works in the public domain. Check the licence of the sat2uav generator in its repository before redistributing renders commercially.
- **Maintainer:** Arda (AE 4904 project), via the GitHub repository's issues.

---

## 8. Known limitations
1. **No appearance gap between image and map.** Frames are rendered from the same 2024 NAIP mosaic used as the reference map. Real systems face different dates, seasons, sensors and lighting.
2. **Bare-earth elevation.** Buildings are flat textures with no 3-D height, parallax or occlusion. Fine at 400–800 m with a downward camera; unrealistic for low or oblique flights.
3. **One area, mostly urban.** Results may not transfer to forests, farmland, water or mountains.
4. **Synthetic sensor effects.** Haze, blur, noise and lens defects are simulated.
5. **Corners and edges** of the map have little or no data.
6. **Visibility** exceeds its configured range (Section 2.3).
