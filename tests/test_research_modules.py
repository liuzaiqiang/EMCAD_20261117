"""Shape, numerical behavior, ablation isolation and checkpoint regression."""
import argparse
from io import BytesIO
import subprocess
import sys
import unittest

import torch

from lib.networks import EMCADNet
from lib.research_module1 import Module1
from lib.research_module2 import Module2
from lib.research_options import (
    add_research_options, finalize_research_train, research_kwargs, restore_research_test,
    resume_config_fields,
)

BASE = "2a60ab7c61231c41ad9aeb2729c32005c5d0f980"


def configuration(first, second, width=8):
    return finalize_research_train(argparse.Namespace(
        use_module1=first, use_module2=second, module1_width=width, module2_width=width,
    ))


def historical_model():
    contents = subprocess.check_output(["git", "show", f"{BASE}:lib/networks.py"])
    namespace = {"__name__": "_historical_emcad"}
    exec(compile(contents, "historical/lib/networks.py", "exec"), namespace)
    return namespace["EMCADNet"]


class ResearchModulesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_independent_modules_and_checkpoint(self):
        for height, width in ((9, 11), (5, 6), (1, 1)):
            torch.manual_seed(370)
            for classes in (1, 4, 9):
                with self.subTest(shape=(height, width), classes=classes):
                    examples = (
                        (Module1(12, 6, 0.2, 0.6), (torch.randn(2, 12, height, width),)),
                        (Module2(12, classes, 6, 0.3, 0.6),
                         (torch.randn(2, classes, height, width), torch.randn(2, 12, height, width))),
                    )
                    for model, inputs in examples:
                        model.train()
                        targets = tuple(value.requires_grad_() for value in inputs)
                        prediction = model(*targets)
                        self.assertEqual(prediction.shape, targets[0].shape)
                        self.assertTrue(prediction.isfinite().all())
                        prediction.square().mean().backward()
                        for param in model.parameters():
                            if height > 1:
                                self.assertIsNotNone(param.grad)
                                self.assertTrue(param.grad.isfinite().all())
                                self.assertGreater(param.grad.abs().sum().item(), 0.0)
                        stream = BytesIO()
                        torch.save(model.state_dict(), stream)
                        stream.seek(0)
                        model.load_state_dict(torch.load(stream), strict=True)
                        model.eval()
                        with torch.no_grad():
                            torch.testing.assert_close(prediction, model(*targets), rtol=0, atol=0)

    def test_configuration_and_legacy_defaults(self):
        parser = argparse.ArgumentParser()
        add_research_options(parser)
        old = restore_research_test(parser.parse_args([]), {})
        self.assertEqual(research_kwargs(old), {})
        self.assertEqual(set(vars(old)) - resume_config_fields(old), set())
        used = configuration(1, 1)
        restored = restore_research_test(parser.parse_args([]), vars(used))
        self.assertEqual(vars(restored), vars(used))
        with self.assertRaises(ValueError):
            restore_research_test(parser.parse_args(["--use_module1", "0"]), vars(used))
        with self.assertRaises(ValueError):
            restore_research_test(parser.parse_args([]), dict(vars(used), module2_mechanism="wrong"))

    def test_ablation_matrix_against_historical_network(self):
        torch.manual_seed(31)
        reference = historical_model()(num_classes=4, encoder="pvt_v2_b0", pretrain=False)
        reference.eval()
        features = torch.randn(2, 1, 64, 96)
        targets = torch.randint(4, (2, 64, 96))
        with torch.no_grad():
            reference_outputs = reference(features)
        for first, second in ((0, 0), (1, 0), (0, 1), (1, 1)):
            with self.subTest(use_module1=first, use_module2=second):
                torch.manual_seed(31)
                model = EMCADNet(num_classes=4, encoder="pvt_v2_b0", pretrain=False,
                                 **research_kwargs(configuration(first, second)))
                self.assertEqual(hasattr(model, "research_module1"), bool(first))
                self.assertEqual(hasattr(model, "research_module2"), bool(second))
                for name, value in reference.state_dict().items():
                    torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
                model.eval()
                if not first and not second:
                    self.assertEqual(tuple(model.state_dict()), tuple(reference.state_dict()))
                    model.load_state_dict(reference.state_dict(), strict=True)
                    with torch.no_grad():
                        for actual, expected in zip(model(features), reference_outputs):
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    continue
                model.train()
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
                predictions = model(features)
                self.assertEqual(len(predictions), 4)
                for logits in predictions:
                    self.assertEqual(tuple(logits.shape), (2, 4, 64, 96))
                    self.assertTrue(logits.isfinite().all())
                loss = sum(torch.nn.functional.cross_entropy(output, targets) for output in predictions)
                loss.backward()
                for key, param in model.named_parameters():
                    if key.startswith("research_"):
                        self.assertTrue(param.grad.isfinite().all(), key)
                optimizer.step()
                self.assertTrue(loss.isfinite())

    def test_cuda_mixed_precision(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        torch.manual_seed(130)
        model = EMCADNet(1, encoder="pvt_v2_b0", pretrain=False,
                         **research_kwargs(configuration(1, 1))).cuda().train()
        data = torch.randn(2, 3, 64, 64, device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = model(data)[-1]
            loss = output.float().square().mean()
        loss.backward()
        self.assertTrue(output.isfinite().all())
        for name, parameter in model.named_parameters():
            if name.startswith("research_"):
                self.assertTrue(parameter.grad.isfinite().all(), name)


if __name__ == "__main__":
    unittest.main()
