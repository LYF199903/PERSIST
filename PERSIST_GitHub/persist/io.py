from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import center_crop, pil_to_tensor, resize, to_pil_image


def load_image(path: str | Path, size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    image = resize(image, size, interpolation=InterpolationMode.BICUBIC, antialias=True)
    image = center_crop(image, [size, size])
    return pil_to_tensor(image).float().div(255).unsqueeze(0)


def save_image(image: torch.Tensor, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    to_pil_image(image.detach().cpu().squeeze(0)).save(path, format="PNG")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_metadata(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

