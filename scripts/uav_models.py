"""
AE 4904 - The three models. All share an ImageNet-pretrained ResNet-18 backbone
(512 features after global average pooling); only the head and the loss differ.

  A  classification : Linear(512 -> K) cell scores,          cross-entropy
  C  regression     : Linear(512 -> 2), sigmoid -> x, y in [0, 1] of the map, L1 loss
  H  hybrid         : Linear(512 -> K) cell scores           (cross-entropy)
                    + Linear(512 -> 2K) offset per cell, sigmoid -> where inside the cell (L1)
                      The offset loss uses the TRUE cell's offset; at test time the
                      offset of the PREDICTED cell is used (like class-specific box
                      regression in object detectors).

Every model's output is turned into a position in metres by `Decoder`, so all
three are evaluated with the same error metric.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class UAVNet(nn.Module):
    def __init__(self, kind, num_classes, freeze_backbone=False):
        super().__init__()
        assert kind in ("A", "C", "H")
        self.kind, self.K, self.frozen = kind, num_classes, freeze_backbone
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.fc = nn.Identity()                      # -> 512 features
        if freeze_backbone:                                   # baseline: train only the head
            for p in self.backbone.parameters():
                p.requires_grad = False
        if kind in ("A", "H"):
            self.cls_head = nn.Linear(512, num_classes)
        if kind == "C":
            self.xy_head = nn.Linear(512, 2)
        if kind == "H":
            self.off_head = nn.Linear(512, 2 * num_classes)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:                                       # keep BatchNorm statistics fixed too
            self.backbone.eval()
        return self

    def forward(self, x):
        f = self.backbone(x)
        out = {}
        if self.kind in ("A", "H"):
            out["logits"] = self.cls_head(f)
        if self.kind == "C":
            out["xy"] = torch.sigmoid(self.xy_head(f))
        if self.kind == "H":
            out["offsets"] = torch.sigmoid(self.off_head(f)).view(-1, self.K, 2)
        return out

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("backbone.")]


def compute_loss(kind, out, y):
    """Training loss. Images whose cell is not a class (class_idx = -1) never reach training."""
    if kind == "A":
        return F.cross_entropy(out["logits"], y["class_idx"])
    if kind == "C":
        return F.l1_loss(out["xy"], y["xy"])
    rows = torch.arange(len(y["class_idx"]), device=y["class_idx"].device)
    off_true_cell = out["offsets"][rows, y["class_idx"]]            # offset of the TRUE cell
    return F.cross_entropy(out["logits"], y["class_idx"]) + F.l1_loss(off_true_cell, y["offset"])


class Decoder:
    """Turns model outputs into positions in metres (x east, y south, from the map's top-left)."""

    def __init__(self, class_map, grid, device):
        cells = {c["class_idx"]: c for c in grid["classes"]}       # old class index -> cell info
        new_to_old = sorted(class_map, key=class_map.get)
        self.cell_m = grid["cell_m"]
        self.map_wh = torch.tensor([grid["map_width_m"], grid["map_height_m"]], device=device)
        self.centre = torch.tensor([[cells[o]["center_x_m"], cells[o]["center_y_m"]] for o in new_to_old],
                                   device=device)
        self.colrow = torch.tensor([[cells[o]["cell_col"], cells[o]["cell_row"]] for o in new_to_old],
                                   device=device, dtype=torch.float32)

    def __call__(self, kind, out):
        if kind == "C":
            return out["xy"].float() * self.map_wh
        cls = out["logits"].argmax(1)
        if kind == "A":
            return self.centre[cls]                                # centre of the predicted cell
        rows = torch.arange(len(cls), device=cls.device)
        off = out["offsets"][rows, cls].float()                    # offset of the PREDICTED cell
        return (self.colrow[cls] + off) * self.cell_m
