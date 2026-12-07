from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import SurrogateConfig


@dataclass
class _Encoder:
    model: torch.nn.Module
    mean: torch.Tensor
    std: torch.Tensor
    weight: float


class OpenClipEnsemble(torch.nn.Module):
    """Equal-weight utility over normalized projected global image embeddings."""

    def __init__(self, specs: tuple[SurrogateConfig, ...], device: torch.device):
        super().__init__()
        try:
            import open_clip
        except ImportError as exc:
            raise RuntimeError("Install open_clip_torch to load the paper surrogates") from exc
        encoders = []
        for spec in specs:
            model = open_clip.create_model(spec.model, pretrained=spec.pretrained).eval().to(device)
            model.requires_grad_(False)
            cfg = model.visual.preprocess_cfg
            mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
            std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
            self.add_module(f"encoder_{len(encoders)}", model)
            encoders.append(_Encoder(model, mean, std, spec.weight))
        self.encoders = encoders

    @torch.no_grad()
    def encode_targets(self, target: torch.Tensor) -> list[torch.Tensor]:
        return [F.normalize(e.model.encode_image((target - e.mean) / e.std), dim=-1) for e in self.encoders]

    def utility(self, images: torch.Tensor, targets: list[torch.Tensor]) -> torch.Tensor:
        values = torch.zeros(images.shape[0], device=images.device)
        for encoder, target in zip(self.encoders, targets, strict=True):
            features = F.normalize(
                encoder.model.encode_image((images - encoder.mean) / encoder.std), dim=-1
            )
            values = values + encoder.weight * (features * target).sum(-1)
        return values

