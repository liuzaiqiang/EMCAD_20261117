"""Full-model CPU tests; run inside the repository's actual conda environment."""
import argparse
import unittest
from unittest.mock import patch
import torch
from lib.networks import EMCADNet
from lib.research_factory import build_research_model
from lib.research_options import add_research_options, restore_research_options
from lib.research_variant import PAIR


def args_for(a, b):
    parser = argparse.ArgumentParser()
    add_research_options(parser)
    return parser.parse_args(["--module1",str(a),"--module2",str(b)])


class ResearchModelTest(unittest.TestCase):
    def test_baseline_exact(self):
        kwargs = dict(encoder="pvt_v2_b0", pretrain=False, num_classes=9)
        torch.manual_seed(77)
        original = EMCADNet(**kwargs).eval()
        torch.manual_seed(77)
        candidate = build_research_model(args_for(0,0), **kwargs).eval()
        self.assertIs(type(candidate), type(original))
        self.assertEqual(list(original.state_dict()), list(candidate.state_dict()))
        for key, value in original.state_dict().items():
            self.assertTrue(torch.equal(value, candidate.state_dict()[key]), key)
        self.assertEqual(sum(p.numel() for p in original.parameters()), sum(p.numel() for p in candidate.parameters()))
        x = torch.randn(1,1,64,64)
        with torch.no_grad():
            for p, q in zip(original(x), candidate(x)):
                self.assertTrue(torch.equal(p,q))
        candidate.load_state_dict(original.state_dict(), strict=True)

    def test_four_modes_and_optimizer(self):
        for a,b in ((0,0),(1,0),(0,1),(1,1)):
            with self.subTest(a=a,b=b):
                for classes in (1,4,9):
                    kwargs = dict(encoder="pvt_v2_b0", pretrain=False, num_classes=classes)
                    args = args_for(a,b)
                    model = build_research_model(args, **kwargs).train()
                    keys = list(model.state_dict())
                    self.assertEqual(any("research_module1" in k for k in keys), bool(a))
                    self.assertEqual(any("research_module2" in k for k in keys), bool(b))
                    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
                    x = torch.randn(2,1 if classes != 1 else 3,64,64)
                    out = model(x)
                    self.assertEqual(len(out), 4)
                    self.assertTrue(all(y.shape == (2,classes,64,64) and torch.isfinite(y).all() for y in out))
                    opt.zero_grad()
                    sum(y.square().mean() for y in out).backward()
                    for name,p in model.named_parameters():
                        if "research_module" in name:
                            self.assertIsNotNone(p.grad, name)
                            self.assertTrue(torch.isfinite(p.grad).all(), name)
                    opt.step()
                    state = model.state_dict()
                    restored = build_research_model(args, **kwargs)
                    restored.load_state_dict(state, strict=True)
                    model.eval(); restored.eval()
                    with torch.no_grad():
                        for p,q in zip(model(x),restored(x)):
                            self.assertTrue(torch.equal(p,q))

    def test_config_restore(self):
        with patch("sys.argv", ["test"]):
            args = args_for(0,0)
            restore_research_options(args, {"research_pair": PAIR, "module1": 1, "module2": 1})
            self.assertEqual((args.module1,args.module2), (1,1))
            with self.assertRaises(ValueError):
                restore_research_options(args, {"research_pair": "wrong", "module1": 1})
        with patch("sys.argv", ["test","--module1","1"]):
            with self.assertRaises(ValueError):
                restore_research_options(args_for(1,0), {})


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
