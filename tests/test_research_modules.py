"""运行：python -m unittest discover -s tests -p test_research_modules.py -v
仅依赖 CPU PyTorch 的模块与隔离测试；完整 EMCAD 测试需要项目依赖。
"""
import argparse
import io
import json
import tempfile
from pathlib import Path
import unittest
import torch
from torch import nn
from lib.research_runtime import add_research_args, attach_research, finalize_train, restore_research
from lib.research_variant import FIRST, SECOND


def args_for(a, b):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="unused")
    add_research_args(parser)
    args = parser.parse_args(["--module1", str(a), "--module2", str(b)])
    finalize_train(args)
    return args


class Gate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 1)

    def forward(self, g, x):
        return x * self.conv(g).sigmoid()


class Toy(nn.Module):
    def __init__(self, c=8):
        super().__init__()
        self.decoder = nn.Module()
        for i in (1, 2, 3):
            setattr(self.decoder, "lgag" + str(i), Gate(c))
            setattr(self.decoder, "mscb" + str(i), nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c)))
            setattr(self, "out_head" + str(i), nn.Conv2d(c, 1, 1))

    def forward(self, x):
        g = x
        for i in (3, 2, 1):
            g = getattr(self.decoder, "lgag" + str(i))(g, x) + g
            g = getattr(self.decoder, "mscb" + str(i))(g)
        return self.out_head1(g)


class ResearchTests(unittest.TestCase):
    def test_independent_modules(self):
        from lib.research_skip import SkipCorrection
        from lib.research_boundary import BoundaryRefinement
        for h, w in [(7, 11), (16, 18), (1, 1)]:
            for mod in (SkipCorrection(8), BoundaryRefinement(8)):
                x = torch.randn(2, 8, h, w, requires_grad=True)
                g = torch.randn_like(x)
                y = mod(g, x, x * 0.5) if isinstance(mod, SkipCorrection) else mod(x)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(torch.isfinite(y).all())
                y.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                for p in mod.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                clone = type(mod)(8)
                clone.load_state_dict(mod.state_dict(), strict=True)
                self.assertEqual(set(clone.state_dict()), set(mod.state_dict()))

    def test_four_combinations(self):
        torch.manual_seed(21)
        original = Toy().eval()
        inp = torch.randn(2, 8, 9, 13)
        reference = original(inp)
        base_state = original.state_dict()
        for a, b in ((0,0), (1,0), (0,1), (1,1)):
            model = Toy().eval()
            model.load_state_dict(base_state, strict=True)
            model = attach_research(model, args_for(a,b))
            self.assertEqual(any("correction." in k for k in model.state_dict()), bool(a))
            self.assertEqual(any("refinement." in k for k in model.state_dict()), bool(b))
            if not a and not b:
                self.assertEqual(set(base_state), set(model.state_dict()))
                self.assertTrue(torch.equal(reference, model(inp)))
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            optimizer.zero_grad()
            y = model(inp)
            self.assertTrue(torch.isfinite(y).all())
            y.square().mean().backward()
            for n, p in model.named_parameters():
                if "correction." in n or "refinement." in n:
                    self.assertIsNotNone(p.grad, n)
                    self.assertTrue(torch.isfinite(p.grad).all(), n)
            optimizer.step()
            buf = io.BytesIO()
            torch.save(model.state_dict(), buf)
            buf.seek(0)
            reloaded = attach_research(Toy(), args_for(a,b))
            reloaded.load_state_dict(torch.load(buf, map_location="cpu"), strict=True)
            self.assertTrue(torch.equal(model.eval()(inp), reloaded.eval()(inp)))

    def test_unified_switches(self):
        parser = argparse.ArgumentParser()
        add_research_args(parser)
        for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
            new = parser.parse_args(["--module1", str(a), "--module2", str(b)])
            self.assertNotIn(FIRST, vars(new))
            self.assertNotIn(SECOND, vars(new))
            finalize_train(new)
            self.assertEqual((new.module1, new.module2), (a, b))
        default = parser.parse_args([])
        self.assertEqual((default.module1, default.module2), (0, 0))
        for legacy in (FIRST, SECOND):
            with self.assertRaises(SystemExit):
                parser.parse_args(["--" + legacy, "1"])

    def test_config_restore(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps(vars(args_for(1, 0))), encoding="utf-8")
            parser = argparse.ArgumentParser()
            parser.add_argument("--checkpoint", default=str(Path(d) / "best.pth"))
            add_research_args(parser, testing=True)
            args = parser.parse_args([])
            restore_research(args)
            self.assertEqual(args.module1, 1)
            self.assertEqual(args.module2, 0)
            with self.assertRaises(ValueError):
                restore_research(parser.parse_args(["--module1", "0"]))
            saved = vars(args_for(1, 0)).copy()
            del saved["module1"]
            path.write_text(json.dumps(saved), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required switch: module1"):
                restore_research(parser.parse_args([]))


if __name__ == "__main__":
    unittest.main()
