from pathlib import Path
import unittest

import torch

from persist.attack import endpoint_consistency, topk_tail_loss
from persist.config import load_config
from persist.masks import coalition_mask, sample_retained, unit_masks


ROOT = Path(__file__).parents[1]


class CoreTests(unittest.TestCase):
    def test_paper_configuration_is_frozen(self):
        cfg = load_config(ROOT / "configs/paper.yaml")
        self.assertEqual(cfg.unit_count, 64)
        self.assertEqual((cfg.steps, cfg.endpoint_samples, cfg.partial_samples, cfg.tail_k), (500, 16, 16, 4))
        self.assertAlmostEqual(cfg.epsilon, 16 / 255)
        self.assertAlmostEqual(cfg.step_size, 1 / 255)
        self.assertEqual((cfg.endpoint_weight, cfg.drpe_weight), (0.05, 0.05))

    def test_unit_partition_and_coalitions_are_exact(self):
        masks = unit_masks(8, 8, 31, 29)
        self.assertEqual(masks.shape, (64, 1, 31, 29))
        self.assertTrue(torch.all(masks.sum(0) == 1))
        retained = torch.tensor([0, 7, 63])
        coalition = coalition_mask(masks, retained)
        self.assertEqual(coalition.sum(), masks.index_select(0, retained).sum())
        self.assertEqual(coalition.max(), 1)

    def test_spatial_samplers_are_unique_exact_and_replayable(self):
        for mode in ("uniform", "block", "dispersed"):
            a = sample_retained(mode, 23, 8, 8, torch.Generator().manual_seed(9))
            b = sample_retained(mode, 23, 8, 8, torch.Generator().manual_seed(9))
            self.assertTrue(torch.equal(a, b))
            self.assertEqual(len(a), 23)
            self.assertEqual(len(torch.unique(a)), 23)
            self.assertGreaterEqual(int(a.min()), 0)
            self.assertLess(int(a.max()), 64)

    def test_endpoint_loss_matches_definition(self):
        value = endpoint_consistency(
            torch.tensor(0.1), torch.tensor(0.9), torch.tensor([0.2, 0.4]), torch.tensor([0.7, 0.8])
        )
        self.assertTrue(torch.isclose(value, torch.tensor(0.15)))

    def test_topk_tail_uses_largest_losses(self):
        losses = torch.tensor([0.1, 0.8, 0.3, 0.7, 0.2])
        self.assertTrue(torch.isclose(topk_tail_loss(losses, 2), torch.tensor(0.75)))


if __name__ == "__main__":
    unittest.main()
