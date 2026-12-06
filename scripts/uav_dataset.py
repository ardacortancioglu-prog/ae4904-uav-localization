"""
AE 4904 - Step 4: PyTorch data loading for all three models.

One Dataset serves every model; each sample returns the image and ALL labels:
    class_idx  -> Model A (grid-cell classification) and the hybrid's cell head
    xy         -> Model C (x_norm, y_norm in [0, 1], direct regression)
    offset     -> hybrid's offset head (cell_off_x, cell_off_y in [0, 1] inside the cell)
    xy_m       -> true position in metres, used only for evaluation

Design choices (easy to justify in the report):
  - north_up=True (default): every frame is rotated so north points up, using the
    UAV heading (yaw). A real UAV knows its heading from compass + gyros even
    without GNSS, so this is fair, and the CNN no longer has to recognise places
    from every rotation. Checked against the map: rotating the frame CLOCKWISE by
    yaw (PIL rotate(-yaw)) lines it up with the north-up map.
    After rotating, the central disc of 360 px diameter is kept (it is always fully
    inside the frame, whatever the angle), the corners are blacked out so they
    cannot leak the heading, and the result is resized to 224 x 224.
  - north_up=False: the plain frame resized to 216 x 384 (60 %, keeps 16:9).
  - Augmentation = colour jitter only. No flips: a flipped image shows a place that
    does not exist on the map, so it would get a wrong label.
  - ImageNet mean/std normalisation, because the ResNet-18 backbone was trained on it.
  - Jitter + normalisation run on the GPU per batch (prepare_batch); the loader
    workers only decode + rotate + resize, which keeps loading ~1.7x faster.
  - frame_step: the 30 frames of one flight are near-duplicates; keeping every
    3rd frame (frame_step=3) makes an epoch 3x faster and loses little.
  - min_train_images: grid cells with fewer training images than this are dropped
    for the classification models (too few to learn); classes are renumbered 0..K-1.

Run this file directly for a quick self-test:
    python scripts/uav_dataset.py
"""
import json
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "dataset"

IMG_SIZE = (216, 384)                      # (height, width) without north-up
NORTH_UP_SIZE = 224                        # square side with north-up
DISC_PX = 360                              # diameter of the kept disc in the 640 x 360 frame
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 1 inside the disc, 0 in the corners (applied to every north-up image)
_yy, _xx = torch.meshgrid(torch.arange(NORTH_UP_SIZE), torch.arange(NORTH_UP_SIZE), indexing="ij")
_c = (NORTH_UP_SIZE - 1) / 2
DISC_MASK = (((_yy - _c) ** 2 + (_xx - _c) ** 2) <= (NORTH_UP_SIZE / 2) ** 2).float()


def load_image(path, yaw_deg, north_up):
    """CPU part (in the loader workers): decode (+ rotate north-up) + resize -> [0, 1] tensor."""
    img = Image.open(path).convert("RGB")
    if not north_up:
        return transforms.functional.to_tensor(img.resize(IMG_SIZE[::-1], Image.BILINEAR))
    img = img.rotate(-yaw_deg, resample=Image.BILINEAR)          # clockwise by yaw -> north up
    w, h = img.size
    l, t = (w - DISC_PX) // 2, (h - DISC_PX) // 2
    img = img.crop((l, t, l + DISC_PX, t + DISC_PX)).resize((NORTH_UP_SIZE, NORTH_UP_SIZE), Image.BILINEAR)
    return transforms.functional.to_tensor(img) * DISC_MASK


def prepare_batch(imgs, train):
    """GPU part, on a whole batch at once: (train only) colour jitter, then ImageNet normalisation.
    Jitter on the CPU cut loading speed by ~40 %, so it runs here instead."""
    if train:
        b = imgs.shape[0]
        rand = lambda lo, hi: torch.empty(b, 1, 1, 1, device=imgs.device).uniform_(lo, hi)  # noqa: E731
        imgs = imgs * rand(0.8, 1.2)                                           # brightness
        mean = imgs.mean(dim=(1, 2, 3), keepdim=True)
        imgs = (imgs - mean) * rand(0.8, 1.2) + mean                           # contrast
        gray = imgs.mean(dim=1, keepdim=True)
        imgs = (imgs - gray) * rand(0.8, 1.2) + gray                           # saturation
        imgs = imgs.clamp(0, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=imgs.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=imgs.device).view(1, 3, 1, 1)
    return (imgs - mean) / std


def make_class_map(min_train_images=0, root=DATA):
    """Old class_idx -> new contiguous index, keeping only cells with enough training images."""
    counts = pd.read_csv(Path(root) / "train.csv", usecols=["class_idx"])["class_idx"].value_counts()
    keep = sorted(c for c, n in counts.items() if c >= 0 and n >= min_train_images)
    return {old: new for new, old in enumerate(keep)}


class UAVDataset(Dataset):
    def __init__(self, split, class_map, frame_step=1, drop_unknown_class=True, north_up=True, root=DATA):
        self.split, self.class_map, self.frame_step = split, class_map, frame_step
        self.drop_unknown_class, self.north_up, self.root = drop_unknown_class, north_up, Path(root)
        self.df = self._load_table()

    def _load_table(self):
        df = pd.read_csv(self.root / f"{self.split}.csv")
        df = df[df["frame_index"] % self.frame_step == 0]            # subsample frames per flight
        df["class_idx"] = df["class_idx"].map(self.class_map).fillna(-1).astype(int)
        if self.drop_unknown_class:                                   # cells we do not classify
            df = df[df["class_idx"] >= 0]
        return df.reset_index(drop=True)

    # On Windows every loader worker gets a pickled copy of this object. Sending the
    # table (~7 MB) made the 8 workers start one after another (~2 min); without it
    # they start in parallel (~15 s) and each worker re-reads the CSV itself (~0.3 s).
    def __getstate__(self):
        state = self.__dict__.copy()
        state["df"] = None
        return state

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        if self.df is None:                                           # first call inside a worker
            self.df = self._load_table()
        r = self.df.iloc[i]
        img = load_image(self.root / r["image"], r["yaw_deg"], self.north_up)
        return img, {
            "class_idx": torch.tensor(r["class_idx"], dtype=torch.long),
            "xy": torch.tensor([r["x_norm"], r["y_norm"]], dtype=torch.float32),
            "offset": torch.tensor([r["cell_off_x"], r["cell_off_y"]], dtype=torch.float32),
            "xy_m": torch.tensor([r["x_m"], r["y_m"]], dtype=torch.float32),
        }


def get_loaders(batch_size=64, frame_step=1, min_train_images=50, workers=8, north_up=True, root=DATA):
    """Loaders for train / val / test / robustness + the class map and grid info."""
    class_map = make_class_map(min_train_images, root)
    loaders = {}
    for split in ["train", "val", "test", "robustness"]:
        if not (Path(root) / f"{split}.csv").exists():
            continue
        is_train = split == "train"
        ds = UAVDataset(split, class_map,
                        frame_step=frame_step if is_train else 1,   # always evaluate on all frames
                        drop_unknown_class=is_train,                # keep every eval image (metres)
                        north_up=north_up, root=root)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=is_train, num_workers=workers,
                                    pin_memory=True, persistent_workers=workers > 0, drop_last=is_train)
    grid = json.loads((Path(root) / "grid.json").read_text())
    return loaders, class_map, grid


if __name__ == "__main__":
    loaders, class_map, grid = get_loaders(frame_step=1, min_train_images=50)
    print(f"classes kept: {len(class_map)} of {grid['num_classes']} (min 50 training images per cell)")
    for split, dl in loaders.items():
        n_unknown = int((dl.dataset.df["class_idx"] < 0).sum())
        print(f"  {split:10s} {len(dl.dataset):6d} images  {len(dl):5d} batches  (class -1: {n_unknown})")

    imgs, y = next(iter(loaders["train"]))
    print("batch:", tuple(imgs.shape), {k: tuple(v.shape) for k, v in y.items()})
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = prepare_batch(imgs.to(dev), train=True)
    print(f"on {dev}: pixel mean/std after jitter + normalisation: {x.mean():.2f} / {x.std():.2f}")
    print("xy range:", y["xy"].min().item(), y["xy"].max().item(),
          " offset range:", y["offset"].min().item(), y["offset"].max().item())

    t, n = time.time(), 0
    for k, (imgs, _) in enumerate(loaders["train"]):
        if k == 10:                                   # skip worker start-up (slow on Windows)
            t, n = time.time(), 0
        n += len(imgs)
        if k == 110:
            break
    rate = n / (time.time() - t)
    print(f"loading speed: {rate:.0f} images/s  -> one full train epoch needs >= {len(loaders['train'].dataset) / rate / 60:.1f} min of loading")
