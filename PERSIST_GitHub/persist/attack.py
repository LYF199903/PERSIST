from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import AttackConfig
from .masks import coalition_mask, sample_retained, unit_masks


@dataclass(frozen=True)
class AttackResult:
    image: torch.Tensor
    perturbation: torch.Tensor
    losses: dict[str, float]


def endpoint_consistency(
    empty: torch.Tensor, full: torch.Tensor, singletons: torch.Tensor, leave_one_out: torch.Tensor
) -> torch.Tensor:
    independent = singletons - empty
    full_context = full - leave_one_out
    return (full_context - independent).abs().mean()


def topk_tail_loss(losses: torch.Tensor, k: int) -> torch.Tensor:
    return losses.topk(k, largest=True, sorted=False).values.mean()


class PersistAttack:
    def __init__(self, config: AttackConfig, ensemble: torch.nn.Module, device: torch.device):
        config.validate()
        self.cfg = config
        self.ensemble = ensemble
        self.device = device

    def _partial_sets(self, generator: torch.Generator) -> list[torch.Tensor]:
        cfg = self.cfg
        ratios = torch.empty(cfg.partial_samples).uniform_(
            cfg.retention_min, cfg.retention_max, generator=generator
        )
        modes = torch.randint(len(cfg.spatial_modes), (cfg.partial_samples,), generator=generator)
        result = []
        for ratio, mode_index in zip(ratios, modes, strict=True):
            count = max(1, min(cfg.unit_count, int(torch.ceil(ratio * cfg.unit_count))))
            result.append(
                sample_retained(
                    cfg.spatial_modes[int(mode_index)], count, cfg.grid_rows, cfg.grid_cols, generator
                )
            )
        return result

    def run(self, source: torch.Tensor, target: torch.Tensor, *, seed: int | None = None) -> AttackResult:
        cfg = self.cfg
        source = source.to(self.device)
        target = target.to(self.device)
        if source.shape != (1, 3, cfg.image_size, cfg.image_size) or target.shape != source.shape:
            raise ValueError(f"source and target must have shape (1,3,{cfg.image_size},{cfg.image_size})")

        generator = torch.Generator(device="cpu").manual_seed(cfg.seed if seed is None else seed)
        units = unit_masks(cfg.grid_rows, cfg.grid_cols, cfg.image_size, cfg.image_size, device=self.device)
        target_features = self.ensemble.encode_targets(target)
        delta = torch.empty(source.shape).uniform_(-cfg.epsilon, cfg.epsilon, generator=generator).to(self.device)
        delta = ((source + delta).clamp(0, 1) - source).requires_grad_(True)
        latest: dict[str, float] = {}

        for _ in range(cfg.steps):
            endpoint_ids = torch.randperm(cfg.unit_count, generator=generator)[: cfg.endpoint_samples]
            empty_mask = torch.zeros_like(units[0])
            full_mask = torch.ones_like(units[0])
            singleton_masks = units.index_select(0, endpoint_ids.to(self.device))
            leave_masks = full_mask.unsqueeze(0) - singleton_masks
            partial_masks = torch.stack(
                [coalition_mask(units, ids.to(self.device)) for ids in self._partial_sets(generator)]
            )
            masks = torch.cat(
                [empty_mask.unsqueeze(0), full_mask.unsqueeze(0), singleton_masks, leave_masks, partial_masks]
            )
            states = (source + masks * delta).clamp(0, 1)
            utility = self.ensemble.utility(states, target_features)
            empty, full = utility[0], utility[1]
            b = cfg.endpoint_samples
            singleton_values = utility[2 : 2 + b]
            leave_values = utility[2 + b : 2 + 2 * b]
            partial_values = utility[2 + 2 * b :]

            target_loss = 1 - full
            ec_loss = endpoint_consistency(empty, full, singleton_values, leave_values)
            drpe_loss = topk_tail_loss(1 - partial_values, cfg.tail_k)
            loss = target_loss + cfg.endpoint_weight * ec_loss + cfg.drpe_weight * drpe_loss
            gradient = torch.autograd.grad(loss, delta, create_graph=False)[0]
            with torch.no_grad():
                delta -= cfg.step_size * gradient.sign()
                delta.clamp_(-cfg.epsilon, cfg.epsilon)
                delta.copy_((source + delta).clamp(0, 1) - source)
            delta.requires_grad_(True)
            latest = {
                "total": float(loss.detach()),
                "target": float(target_loss.detach()),
                "endpoint_consistency": float(ec_loss.detach()),
                "drpe": float(drpe_loss.detach()),
            }

        image = (source + delta.detach()).clamp(0, 1)
        return AttackResult(image=image, perturbation=image - source, losses=latest)

