from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SurrogateConfig:
    model: str
    pretrained: str
    weight: float


@dataclass(frozen=True)
class AttackConfig:
    seed: int
    image_size: int
    epsilon: float
    step_size: float
    steps: int
    grid_rows: int
    grid_cols: int
    endpoint_samples: int
    endpoint_weight: float
    partial_samples: int
    retention_min: float
    retention_max: float
    tail_k: int
    drpe_weight: float
    spatial_modes: tuple[str, ...]
    surrogates: tuple[SurrogateConfig, ...]

    @property
    def unit_count(self) -> int:
        return self.grid_rows * self.grid_cols

    def validate(self) -> None:
        if not 0 < self.epsilon <= 1:
            raise ValueError("epsilon must be in (0, 1]")
        if not 0 < self.step_size <= self.epsilon:
            raise ValueError("step_size must be in (0, epsilon]")
        if self.steps < 1 or self.image_size < 1:
            raise ValueError("steps and image_size must be positive")
        if not 1 <= self.endpoint_samples <= self.unit_count:
            raise ValueError("endpoint_samples must be in [1, M]")
        if not 1 <= self.tail_k <= self.partial_samples:
            raise ValueError("tail_k must be in [1, partial_samples]")
        if not 0 < self.retention_min <= self.retention_max <= 1:
            raise ValueError("retention interval must lie in (0, 1]")
        if set(self.spatial_modes) != {"uniform", "block", "dispersed"}:
            raise ValueError("paper configuration requires all three spatial modes")
        if not self.surrogates or abs(sum(x.weight for x in self.surrogates) - 1) > 1e-6:
            raise ValueError("surrogate weights must sum to one")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> AttackConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw["spatial_modes"] = tuple(raw["spatial_modes"])
    raw["surrogates"] = tuple(SurrogateConfig(**item) for item in raw["surrogates"])
    config = AttackConfig(**raw)
    config.validate()
    return config

