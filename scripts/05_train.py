"""
AE 4904 - Step 5: train one model and evaluate it in metres.

    python scripts/05_train.py --model A      # grid-cell classification
    python scripts/05_train.py --model C      # direct x/y regression
    python scripts/05_train.py --model H      # hybrid: cell + offset inside the cell
Options: --epochs 15 --frame-step 3 --freeze-backbone (baseline) --no-north-up
         --data data/dataset_cell400 (other cell size, made by 04_relabel_cells.py)
         --max-batches N (smoke test: only N training batches per epoch)

Training: AdamW, backbone lr 1e-4 / head lr 1e-3 (the pretrained backbone needs
smaller steps than the new head), cosine learning-rate decay, bf16 mixed precision.
After every epoch the model is scored on the validation set by its MEDIAN position
error in metres; the best epoch is saved, and training stops early when it has not
improved for --patience epochs.

Output: runs/<name>/  config.json  log.csv  best.pt  results.json
                      predictions_test.csv  predictions_robustness.csv
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from uav_dataset import PROJECT, get_loaders, prepare_batch
from uav_models import Decoder, UAVNet, compute_loss


@torch.no_grad()
def evaluate(model, loader, decoder, kind, device, max_batches=None):
    """Predict every image of a split -> DataFrame with true / predicted position and error (m)."""
    model.eval()
    preds, cls_pred, top5 = [], [], []
    for b, (imgs, y) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x = prepare_batch(imgs.to(device, non_blocking=True), train=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(x.contiguous(memory_format=torch.channels_last))
        preds.append(decoder(kind, out).cpu())
        if "logits" in out:
            cls_pred.append(out["logits"].argmax(1).cpu())
            top5.append(out["logits"].float().topk(5, dim=1).indices.cpu())
    df = loader.dataset.df.iloc[:sum(len(p) for p in preds)].copy()
    p = torch.cat(preds).numpy()
    df["pred_x_m"], df["pred_y_m"] = p[:, 0], p[:, 1]
    df["error_m"] = np.hypot(df["pred_x_m"] - df["x_m"], df["pred_y_m"] - df["y_m"])
    if cls_pred:
        df["pred_class"] = torch.cat(cls_pred).numpy()
        t5 = torch.cat(top5).numpy()
        df["top5_hit"] = [c in row for c, row in zip(df["class_idx"], t5)]
    return df


def summarise(df):
    """Error statistics in metres (+ accuracy for the models with a cell head)."""
    e = df["error_m"]
    s = {"n": len(df), "mean_m": e.mean(), "median_m": e.median(), "p90_m": e.quantile(0.9),
         "within_100m": (e < 100).mean(), "within_250m": (e < 250).mean()}
    if "pred_class" in df:
        known = df["class_idx"] >= 0                       # accuracy only where the cell is a class
        s["top1_acc"] = (df.loc[known, "pred_class"] == df.loc[known, "class_idx"]).mean()
        s["top5_acc"] = df.loc[known, "top5_hit"].mean()
    return {k: float(v) for k, v in s.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["A", "C", "H"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--frame-step", type=int, default=3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--min-train-images", type=int, default=50)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--no-north-up", action="store_true")
    p.add_argument("--max-batches", type=int, default=None, help="Smoke test: batches per epoch")
    p.add_argument("--data", default=None, help="Dataset folder (default data/dataset); E2 uses data/dataset_cell<N>")
    p.add_argument("--name", default=None)
    a = p.parse_args()

    name = a.name or f"{a.model}{'_frozen' if a.freeze_backbone else ''}{'_rot' if a.no_north_up else ''}"
    out_dir = PROJECT / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(a), indent=2))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False      # auto-tuning cost 23 s and gave no speed-up here

    loaders, class_map, grid = get_loaders(a.batch, a.frame_step, a.min_train_images, a.workers,
                                           north_up=not a.no_north_up,
                                           **({"root": PROJECT / a.data} if a.data else {}))
    model = UAVNet(a.model, len(class_map), a.freeze_backbone).to(device).to(memory_format=torch.channels_last)
    decoder = Decoder(class_map, grid, device)
    print(f"[{name}] {len(class_map)} classes, {len(loaders['train'].dataset)} training images, device {device}")

    groups = [{"params": model.head_parameters(), "lr": a.lr_head}]
    if not a.freeze_backbone:
        groups.append({"params": model.backbone.parameters(), "lr": a.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    steps_per_epoch = min(len(loaders["train"]), a.max_batches or math.inf)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * steps_per_epoch)

    log, best, bad_epochs = [], math.inf, 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for b, (imgs, y) in enumerate(loaders["train"]):
            if b >= steps_per_epoch:
                break
            x = prepare_batch(imgs.to(device, non_blocking=True), train=True)
            y = {k: v.to(device, non_blocking=True) for k, v in y.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(x.contiguous(memory_format=torch.channels_last))
                loss = compute_loss(a.model, out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total, n = total + loss.item() * len(imgs), n + len(imgs)
        train_min = (time.time() - t0) / 60

        val = summarise(evaluate(model, loaders["val"], decoder, a.model, device,
                                 max_batches=a.max_batches))
        row = {"epoch": epoch, "train_loss": total / n, "train_min": train_min,
               **{f"val_{k}": v for k, v in val.items()}}
        log.append(row)
        pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
        msg = f"epoch {epoch:2d}  loss {row['train_loss']:.4f}  val median {val['median_m']:6.0f} m  " \
              f"mean {val['mean_m']:6.0f} m"
        if "top1_acc" in val:
            msg += f"  top1 {val['top1_acc']:.3f}"
        print(msg + f"  ({train_min:.1f} min)", flush=True)

        if val["median_m"] < best:                              # keep the best epoch
            best, bad_epochs = val["median_m"], 0
            torch.save({"model": model.state_dict(), "class_map": class_map, "args": vars(a),
                        "epoch": epoch}, out_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= a.patience:
                print(f"no improvement for {a.patience} epochs, stopping")
                break

    # ---- final evaluation with the best checkpoint
    model.load_state_dict(torch.load(out_dir / "best.pt", weights_only=False)["model"])
    results = {}
    for split in ["val", "test", "robustness"]:
        if split not in loaders:
            continue
        df = evaluate(model, loaders[split], decoder, a.model, device, max_batches=a.max_batches)
        results[split] = summarise(df)
        if split != "val":
            df.to_csv(out_dir / f"predictions_{split}.csv", index=False)
        r = results[split]
        print(f"{split:10s} median {r['median_m']:6.0f} m  mean {r['mean_m']:6.0f} m  "
              f"p90 {r['p90_m']:6.0f} m  <100 m {r['within_100m']:.1%}"
              + (f"  top1 {r['top1_acc']:.3f}  top5 {r['top5_acc']:.3f}" if "top1_acc" in r else ""))
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
