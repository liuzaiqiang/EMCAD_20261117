"""CPU regression checks for opt-in optimizer and scheduler overrides."""
import argparse
from types import SimpleNamespace
import unittest
import torch
from lib.training_options import add_optimizer_options, build_optimizer, build_scheduler


class TrainingOptionsTest(unittest.TestCase):
    def test_default_update_matches_adamw(self):
        p = torch.nn.Parameter(torch.tensor([1.0]))
        q = torch.nn.Parameter(p.detach().clone())
        args = SimpleNamespace(base_lr=1e-4, max_epochs=5)
        actual = build_optimizer(args, [p])
        expected = torch.optim.AdamW([q], lr=1e-4, weight_decay=1e-4)
        self.assertIsNone(build_scheduler(args, actual))
        for _ in range(3):
            p.grad = torch.tensor([0.5])
            q.grad = p.grad.clone()
            actual.step()
            expected.step()
        self.assertTrue(torch.equal(p, q))

    def test_explicit_overrides(self):
        parser = argparse.ArgumentParser()
        add_optimizer_options(parser, add_scheduler=True)
        args = parser.parse_args(["--optimizer", "sgd", "--momentum", "0.8",
                                  "--scheduler", "cosine", "--cosine_t_max", "4"])
        args.base_lr = 0.01
        args.max_epochs = 8
        p = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = build_optimizer(args, [p])
        self.assertIsInstance(optimizer, torch.optim.SGD)
        self.assertEqual(optimizer.param_groups[0]["momentum"], 0.8)
        scheduler = build_scheduler(args, optimizer)
        self.assertEqual(scheduler.T_max, 4)
        p.grad = torch.tensor([0.5])
        optimizer.step()
        scheduler.step()
        self.assertLess(optimizer.param_groups[0]["lr"], args.base_lr)


if __name__ == "__main__":
    unittest.main()
