"""Tests for the original EMCAD profiling adapter (no GPU needed for mocks)."""
import os
import tempfile
import unittest
from contextlib import nullcontext
from unittest.mock import patch
import torch
from torch import nn
from lib.model_complexity import log_model_complexity

class AuthorComplexityTests(unittest.TestCase):
    def test_uses_author_function_only(self):
        model = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
        model.train()
        model[1].eval()
        # Only the device lookup is simulated; actual profiling is mocked.
        class ParameterProxy:
            device = torch.device("cuda:0")
        with tempfile.TemporaryDirectory() as directory:
            output = os.path.join(directory, "model_complexity.txt")
            def author(m, size, logger):
                self.assertIs(m, model)
                self.assertEqual(size, 224)
                self.assertFalse(m.training)
                logger.info("flops: 1.25, params: 0.5, Total params: : 0.6000")
            with patch.object(model, "parameters", return_value=iter([ParameterProxy()])), \
                 patch("torch.cuda.device", return_value=nullcontext()), \
                 patch("torch.random.fork_rng", return_value=nullcontext()), \
                 patch("utils.utils.cal_params_flops", side_effect=author) as fn:
                log_model_complexity(model, (1, 1, 224, 224), output_path=output)
                fn.assert_called_once()
            with open(output, encoding="utf-8") as stream:
                result = stream.read()
            self.assertIn("(1, 3, 224, 224)", result)
            self.assertIn("flops: 1.25, params: 0.5, Total params: : 0.6000", result)
            self.assertTrue(model.training)
            self.assertFalse(model[1].training)

if __name__ == "__main__":
    unittest.main()
