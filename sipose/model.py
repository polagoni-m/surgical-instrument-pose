"""Models.

* ``RegressNet``  - baseline 0: ResNet-18 + global pooling + FC -> (x, y) per keypoint.
* ``PoseNet(arch="deconv")`` - baseline 1: SimpleBaseline-style heatmaps
  (ResNet-18 C5 -> 3 transposed convs -> stride-4 heatmaps).
* ``PoseNet(arch="fpn")``   - our design: multi-scale top-down fusion of C2..C5 so
  the stride-4 head sees high-resolution features (thin jaw tips are only a few
  pixels wide after downscaling), plus an optional auxiliary *limb orientation
  field* head (2 channels per skeleton edge, a unit vector along the instrument
  part) that is used only as a training signal and dropped at export time.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

STRIDE = 4


def _resnet18(pretrained: bool) -> nn.Module:
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    return torchvision.models.resnet18(weights=weights)


class _Backbone(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        r = _resnet18(pretrained)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4

    def forward(self, x):
        c2 = self.layer1(self.stem(x))  # stride 4, 64 ch
        c3 = self.layer2(c2)  # stride 8, 128
        c4 = self.layer3(c3)  # stride 16, 256
        c5 = self.layer4(c4)  # stride 32, 512
        return c2, c3, c4, c5


def _conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class RegressNet(nn.Module):
    """Direct coordinate regression. Outputs normalised coords in [0, 1] (x / W_in, y / H_in)."""

    def __init__(self, num_kpts: int, pretrained: bool = True):
        super().__init__()
        self.backbone = _Backbone(pretrained)
        self.fc = nn.Linear(512, num_kpts * 2)
        self.num_kpts = num_kpts

    def forward(self, x):
        c5 = self.backbone(x)[-1]
        v = F.adaptive_avg_pool2d(c5, 1).flatten(1)
        return {"coords": torch.sigmoid(self.fc(v)).view(-1, self.num_kpts, 2)}


class PoseNet(nn.Module):
    def __init__(self, num_kpts: int, num_limbs: int = 0, arch: str = "fpn", width: int = 128, pretrained: bool = True):
        super().__init__()
        if arch not in ("deconv", "fpn"):
            raise ValueError(arch)
        self.arch = arch
        self.num_kpts = num_kpts
        self.num_limbs = num_limbs
        self.export_mode = False  # when True forward() returns only the heatmap tensor
        self.backbone = _Backbone(pretrained)
        if arch == "deconv":
            layers, cin = [], 512
            for _ in range(3):
                up = nn.ConvTranspose2d(cin, width, 4, stride=2, padding=1, bias=False)
                layers += [up, nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
                cin = width
            self.neck = nn.Sequential(*layers)
        else:
            self.lat = nn.ModuleList([nn.Conv2d(c, width, 1) for c in (64, 128, 256, 512)])
            self.smooth = nn.Sequential(_conv_bn_relu(width, width), _conv_bn_relu(width, width))
        self.hm_head = nn.Conv2d(width, num_kpts, 1)
        self.limb_head = nn.Conv2d(width, 2 * num_limbs, 1) if num_limbs > 0 else None

    def _features(self, x):
        feats = self.backbone(x)
        if self.arch == "deconv":
            return self.neck(feats[-1])
        p = self.lat[3](feats[3])
        for i in (2, 1, 0):
            lat = self.lat[i](feats[i])
            p = lat + F.interpolate(p, size=lat.shape[-2:], mode="bilinear", align_corners=False)
        return self.smooth(p)

    def forward(self, x):
        f = self._features(x)
        hm = self.hm_head(f)
        if self.export_mode:
            return hm
        out = {"heatmaps": hm}
        if self.limb_head is not None:
            out["limbs"] = self.limb_head(f)
        return out


def build_model(cfg: dict, num_kpts: int, num_limbs: int, pretrained: bool = True) -> nn.Module:
    kind = cfg["model"]
    if kind == "regress":
        return RegressNet(num_kpts, pretrained=pretrained)
    use_limbs = cfg.get("limb_weight", 0.0) > 0
    return PoseNet(num_kpts, num_limbs if use_limbs else 0, arch=kind, width=cfg.get("width", 128), pretrained=pretrained)
