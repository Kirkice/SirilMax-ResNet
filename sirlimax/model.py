from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .images import PREPROCESSING

ARCHITECTURE = "residual-unet-6x3-v1"


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True),
                                    nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.layers(x))


class Up(nn.Module):
    def __init__(self, source: int, dest: int):
        super().__init__()
        self.mix = nn.Sequential(nn.Conv2d(source + dest, dest, 3, padding=1), ResidualBlock(dest))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.mix(torch.cat((x, skip), dim=1))


class ResidualUNet(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        channels = [width * i for i in (1, 2, 3, 4)]
        self.stem = nn.Sequential(nn.Conv2d(6, width, 3, padding=1), ResidualBlock(width))
        self.down = nn.ModuleList(nn.Sequential(nn.Conv2d(a, b, 2, stride=2), ResidualBlock(b)) for a, b in zip(channels, channels[1:]))
        self.up = nn.ModuleList(Up(b, a) for a, b in reversed(list(zip(channels, channels[1:]))))
        self.output = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.stem(inputs)
        skips = []
        for down in self.down:
            skips.append(x)
            x = down(x)
        for up, skip in zip(self.up, reversed(skips)):
            x = up(x, skip)
        return inputs[:, 3:6] + self.output(x)


class FinishedModel(nn.Module):
    def __init__(self, model: ResidualUNet):
        super().__init__()
        self.model = model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs).clamp(0, 1)


def load_model(path: Path, device: torch.device) -> FinishedModel:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != ARCHITECTURE or checkpoint["preprocessing"] != PREPROCESSING:
        raise ValueError("checkpoint architecture or preprocessing version does not match this runtime")
    model = ResidualUNet(checkpoint["width"])
    model.load_state_dict(checkpoint["weights"])
    return FinishedModel(model).to(device).eval()


def check_tile(tile: int, halo: int) -> None:
    if tile % 8 or halo % 8 or halo < 0 or tile <= 2 * halo:
        raise ValueError("tile and halo must be multiples of 8, with tile > 2 * halo >= 0")


@torch.inference_mode()
def predict_tiled(model: nn.Module, source: np.ndarray, device: torch.device, tile: int, halo: int) -> np.ndarray:
    check_tile(tile, halo)
    h, w, _ = source.shape
    core = tile - 2 * halo
    result = np.empty((h, w, 3), dtype=np.float32)
    for y in range(0, h, core):
        for x in range(0, w, core):
            sy, sx = max(0, y - halo), max(0, x - halo)
            ey, ex = min(h, y - halo + tile), min(w, x - halo + tile)
            patch = source[sy:ey, sx:ex]
            top, left = sy - (y - halo), sx - (x - halo)
            bottom, right = tile - patch.shape[0] - top, tile - patch.shape[1] - left
            if top or bottom or left or right:
                patch = np.pad(patch, ((top, bottom), (left, right), (0, 0)), mode="edge")
            tensor = torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1))).unsqueeze(0).to(device)
            pred = model(tensor)[0].permute(1, 2, 0)
            hh, ww = min(core, h - y), min(core, w - x)
            result[y:y + hh, x:x + ww] = pred[halo:halo + hh, halo:halo + ww].cpu().numpy()
    return result
