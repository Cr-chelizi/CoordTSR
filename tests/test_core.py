import unittest

import numpy as np
import torch

from coordtsr import CoordTSR
from coordtsr.evaluate import cyclic_mismatch
from coordtsr.extent import transform
from coordtsr.metrics import binary_metrics
from coordtsr.refinement import TokenSpatialRefinement


class TestCore(unittest.TestCase):
    def test_forward_and_auxiliary(self):
        torch.set_num_threads(2)
        model = CoordTSR(True).eval()
        with torch.inference_mode():
            scores = model(torch.zeros(1, 3, 256, 256), torch.zeros(1, 4, 768),
                           torch.tensor([[True, True, False, False]]))
        self.assertEqual(scores["logits"].shape, (1, 1, 256, 256))
        self.assertEqual(len(scores["auxiliary"]), 2)
        for score in [scores["logits"], *scores["auxiliary"]]:
            self.assertTrue(torch.isfinite(score).all())

    def test_empty_text_bypasses_refinement(self):
        module = TokenSpatialRefinement(4, grids=(4,))
        feature = torch.rand(2, 4, 4, 4)
        with torch.no_grad():
            module.refine[-1].bias.fill_(1)
            out = module(feature, torch.rand(2, 3, 768),
                         torch.tensor([[False, False, False], [True, False, True]]))
        torch.testing.assert_close(out[0], feature[0])
        torch.testing.assert_close(out[1], feature[1] + 1)

    def test_empty_masks(self):
        mask = np.zeros((4, 4), dtype=float)
        both_empty = binary_metrics(mask, mask)
        self.assertEqual(both_empty["dice"], 1.0)
        self.assertEqual(both_empty["hd95_pixels"], 0.0)
        truth = mask.copy()
        truth[1, 1] = 1
        miss = binary_metrics(mask, truth)
        self.assertEqual(miss["dice"], 0.0)
        self.assertIsNone(miss["hd95_pixels"])

    def test_audit_controls(self):
        texts = ["a", "b", "a", "c"]
        shifted = cyclic_mismatch(texts)
        self.assertCountEqual(texts, shifted)
        self.assertTrue(all(a != b for a, b in zip(texts, shifted)))
        prompt = "No tumor in the breast ultrasound image."
        self.assertEqual(transform("busi", prompt), (prompt, prompt, prompt, False))


if __name__ == "__main__":
    unittest.main()
