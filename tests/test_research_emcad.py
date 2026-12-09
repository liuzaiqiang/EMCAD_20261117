"""Requires installed project dependencies; CPU or CUDA; no data/pretrained download.
Run explicitly: python -m unittest discover -s tests -p test_research_emcad.py -v
"""
import argparse
import unittest
import torch
from lib.networks import EMCADNet
from lib.research_runtime import add_research_args, attach_research
from lib.research_variant import FIRST, SECOND


class EMCADRegression(unittest.TestCase):
    def test_baseline_and_combinations(self):
        torch.set_num_threads(2)
        torch.manual_seed(21)
        baseline = EMCADNet(num_classes=9, encoder="pvt_v2_b0", pretrain=False, activation="relu6").eval()
        state = baseline.state_dict()
        x = torch.randn(1, 1, 224, 224)
        with torch.no_grad():
            expected = baseline(x)
        for a, b in ((0,0), (1,0), (0,1), (1,1)):
            p = argparse.ArgumentParser()
            add_research_args(p)
            args = p.parse_args(["--"+FIRST,str(a),"--"+SECOND,str(b)])
            model = EMCADNet(num_classes=9, encoder="pvt_v2_b0", pretrain=False, activation="relu6")
            model.load_state_dict(state, strict=True)
            model = attach_research(model, args).eval()
            with torch.no_grad():
                out = model(x)
            self.assertEqual(len(out), 4)
            self.assertTrue(all(t.shape == (1,9,224,224) and torch.isfinite(t).all() for t in out))
            if not a and not b:
                self.assertEqual(set(model.state_dict()), set(state))
                self.assertTrue(all(torch.equal(u,v) for u,v in zip(expected,out)))


if __name__ == "__main__":
    unittest.main()
