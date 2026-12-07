import unittest

import torch
import torch.nn.functional as F

from persist.attack import PersistAttack
from persist.config import AttackConfig, SurrogateConfig


class TinyEnsemble(torch.nn.Module):
    @torch.no_grad()
    def encode_targets(self, target):
        return [F.normalize(target.flatten(1), dim=-1)]

    def utility(self, images, targets):
        return (F.normalize(images.flatten(1), dim=-1) * targets[0]).sum(-1)


def tiny_config() -> AttackConfig:
    return AttackConfig(
        seed=7, image_size=8, epsilon=0.1, step_size=0.02, steps=2,
        grid_rows=2, grid_cols=2, endpoint_samples=2, endpoint_weight=0.05,
        partial_samples=3, retention_min=0.25, retention_max=0.75,
        tail_k=2, drpe_weight=0.05,
        spatial_modes=("uniform", "block", "dispersed"),
        surrogates=(SurrogateConfig("dummy", "dummy", 1.0),),
    )


class AttackTests(unittest.TestCase):
    def test_attack_replay_and_constraints(self):
        source = torch.full((1, 3, 8, 8), 0.5)
        target = torch.linspace(0, 1, source.numel()).reshape_as(source)
        attack = PersistAttack(tiny_config(), TinyEnsemble(), torch.device("cpu"))
        first = attack.run(source, target, seed=11)
        second = attack.run(source, target, seed=11)
        self.assertTrue(torch.equal(first.image, second.image))
        self.assertGreaterEqual(float(first.image.min()), 0)
        self.assertLessEqual(float(first.image.max()), 1)
        self.assertLessEqual(float(first.perturbation.abs().max()), 0.100001)
        self.assertEqual(set(first.losses), {"total", "target", "endpoint_consistency", "drpe"})


if __name__ == "__main__":
    unittest.main()
