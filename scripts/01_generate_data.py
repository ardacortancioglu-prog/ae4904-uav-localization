"""
AE 4904 - Step 1: generate the raw UAV data for region R2 (Las Vegas) with sat2uav.

What it does
  1. Fetches ONE satellite map ("scene") of R2: imagery.tif (NAIP R,G,B,NIR) + dsm.tif.
     This 10 km x 10 km map is the reference map the UAV is localized in.
  2. Finds a render engine that works on this machine (GPU first, CPU last).
  3. Renders the main videos (configs/ae4904_r2_train.yaml) in chunks of 50,
     then the robustness videos (configs/ae4904_r2_robustness.yaml).
     Chunks that are already complete are skipped, so you can stop and re-run.

Before running (once):
    git clone https://github.com/xsunseter-eng/Satellite-to-uav
    cd Satellite-to-uav
    pip install -e ".[dev]"
    pytest -v                      # should say 6 passed
    (ffmpeg must be on PATH)

Run (from the Project folder):
    python scripts/01_generate_data.py --repo PATH/TO/Satellite-to-uav

Output: data/raw/R2/scene/...            the map
        data/raw/R2/train_videos/chunk_XX  main videos (split later by video)
        data/raw/R2/robustness_videos/chunk_XX
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
ENGINES = ["gpu_opengl_raymarch", "gpu_opengl_mesh", "cpu_raymarch"]

# Runs sat2uav's own CLI with the current Python, whatever its entry point looks like.
CLI = ("import sys; from sat2uav.cli import main; "
       "sys.argv = ['sat2uav'] + sys.argv[1:]; r = main(); "
       "sys.exit(r if isinstance(r, int) else 0)")


def sat2uav(args, cwd):
    cmd = [sys.executable, "-c", CLI, *[str(a) for a in args]]
    print("  >", "sat2uav", " ".join(str(a) for a in args))
    return subprocess.run(cmd, cwd=cwd).returncode == 0


def count_videos(folder):
    return len(list(Path(folder).glob("**/*.xml"))) if Path(folder).exists() else 0


def write_chunk_config(base_cfg_path, out_path, n_videos, seed):
    cfg = yaml.safe_load(Path(base_cfg_path).read_text())
    cfg["num_videos"] = n_videos
    cfg["seed"] = seed
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="Path to the cloned Satellite-to-uav repo")
    p.add_argument("--region", default="R2_LAS_VEGAS_NV")
    p.add_argument("--size-km", type=float, default=10.0, help="Map side length in km (square map, NOT a radius)")
    p.add_argument("--gsd", type=float, default=1.0, help="Map resolution, m/pixel")
    p.add_argument("--lat", type=float, default=None, help="Optional map centre latitude")
    p.add_argument("--lon", type=float, default=None, help="Optional map centre longitude")
    p.add_argument("--engine", default="auto", choices=["auto"] + ENGINES)
    p.add_argument("--train-videos", type=int, default=None, help="Override num_videos of train config")
    p.add_argument("--robust-videos", type=int, default=None, help="Override num_videos of robustness config")
    p.add_argument("--chunk", type=int, default=50, help="Videos per chunk (resume unit)")
    p.add_argument("--only", default="all", choices=["all", "fetch", "train", "robustness"])
    a = p.parse_args()

    repo = Path(a.repo).resolve()
    raw = PROJECT / "data" / "raw" / "R2"
    scene = raw / "scene"
    cfg_dir = PROJECT / "sat2uav_configs"

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is not on PATH. Install it first (sat2uav needs it to write MP4s).")
    try:
        import sat2uav as _check  # noqa: F401  (renamed so it does not shadow the sat2uav() helper)
    except ImportError:
        sys.exit("sat2uav is not installed in this Python. Run  pip install -e .  inside the repo.")

    # ---- 1. map ------------------------------------------------------------
    if not list(scene.glob("**/imagery.tif")):
        print(f"[1/3] Fetching the {a.size_km} km R2 map at {a.gsd} m/px ...")
        args = ["fetch", "--region", a.region, "--out", scene, "--size-km", a.size_km, "--gsd", a.gsd]
        if a.lat is not None and a.lon is not None:
            args += ["--lat", a.lat, "--lon", a.lon]
        if not sat2uav(args, repo):
            print("Fetch failed. Check the exact region id with:  sat2uav list-regions")
            sys.exit(1)
    else:
        print("[1/3] Map already present, skipping fetch.")
    if a.only == "fetch":
        return

    # ---- 2. engine ---------------------------------------------------------
    engines = ENGINES if a.engine == "auto" else [a.engine]
    engine = None
    probe_root = raw / "_engine_probe"
    for e in engines:
        if len(engines) == 1:
            engine = e
            break
        print(f"[2/3] Testing render engine '{e}' with 1 video ...")
        out = probe_root / e
        shutil.rmtree(out, ignore_errors=True)
        cfg = write_chunk_config(cfg_dir / "ae4904_r2_train.yaml", probe_root / f"{e}.yaml", 1, 1)
        t0 = time.time()
        ok = sat2uav(["generate", "--scene", scene_dir(scene), "--out", out, "--config", cfg,
                      "--engine", e, "--num-videos", 1], repo) and count_videos(out) == 1
        if ok:
            engine = e
            print(f"      '{e}' works: {time.time() - t0:.1f} s per video")
            break
        print(f"      '{e}' failed on this machine, trying the next one.")
    shutil.rmtree(probe_root, ignore_errors=True)
    if engine is None:
        sys.exit("No render engine worked. On Windows the GPU engines need EGL: use WSL2 or Colab (see README).")

    # ---- 3. videos ---------------------------------------------------------
    jobs = []
    if a.only in ("all", "train"):
        jobs.append(("train_videos", cfg_dir / "ae4904_r2_train.yaml", a.train_videos))
    if a.only in ("all", "robustness"):
        jobs.append(("robustness_videos", cfg_dir / "ae4904_r2_robustness.yaml", a.robust_videos))

    for folder, base_cfg, n_override in jobs:
        base = yaml.safe_load(base_cfg.read_text())
        n_total = n_override or int(base["num_videos"])
        n_chunks = -(-n_total // a.chunk)
        print(f"[3/3] {folder}: {n_total} videos in {n_chunks} chunk(s), engine={engine}")
        for i in range(n_chunks):
            n = min(a.chunk, n_total - i * a.chunk)
            out = raw / folder / f"chunk_{i:02d}"
            if count_videos(out) >= n:
                print(f"      chunk_{i:02d} complete, skipping")
                continue
            shutil.rmtree(out, ignore_errors=True)
            seed = int(base["seed"]) * 100 + i          # different flights in every chunk
            cfg = write_chunk_config(base_cfg, out.parent / f"_cfg_chunk_{i:02d}.yaml", n, seed)
            t0 = time.time()
            if not sat2uav(["generate", "--scene", scene_dir(scene), "--out", out, "--config", cfg,
                            "--engine", engine, "--num-videos", n, "--seed", seed], repo):
                sys.exit(f"Generation failed in {out}. Re-run the same command to resume.")
            print(f"      chunk_{i:02d}: {count_videos(out)} videos in {(time.time() - t0) / 60:.1f} min")

    print("\nDone. Next:  python scripts/02_build_dataset.py")


def scene_dir(scene):
    """Folder that holds imagery.tif (sat2uav fetch may add a sub-folder)."""
    return next(scene.glob("**/imagery.tif")).parent


if __name__ == "__main__":
    main()
