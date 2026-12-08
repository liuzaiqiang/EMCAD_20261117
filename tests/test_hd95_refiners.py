"""CPU smoke tests: tiny/odd/non-square shapes, finite gradients, and checkpoint options."""
import json
import os
import unittest
from argparse import Namespace
from unittest.mock import patch
import torch
from lib.research_pair import SkipRefiner, DecoderRefiner, SETTINGS
from lib.research_control import record_flags, restore_flags, module_options

class HD95Refiners(unittest.TestCase):
    def test_shapes_and_gradients(self):
        torch.manual_seed(321)
        for cls in (SkipRefiner, DecoderRefiner):
            for c,h,w in ((16,1,1),(64,7,11),(128,28,28),(320,14,14)):
                with self.subTest(cls=cls.__name__,shape=(c,h,w)):
                    module = cls(c)
                    g = torch.randn(2,c,h,w,requires_grad=True)
                    s = torch.randn(2,c,h,w,requires_grad=True)
                    y = module(g,s)
                    self.assertEqual(y.shape,g.shape)
                    self.assertTrue(torch.isfinite(y).all())
                    y.square().mean().backward()
                    for param in module.parameters():
                        self.assertIsNotNone(param.grad)
                        self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertTrue(torch.isfinite(g.grad).all())
                    self.assertTrue(torch.isfinite(s.grad).all())

    def test_restore_and_isolate(self):
        for a,b in ((0,0),(1,0),(0,1),(1,1)):
            with patch.dict(os.environ, {"RESEARCH_A":str(a),"RESEARCH_B":str(b),
                    "RESEARCH_A_GAIN":"0.43" if a else "invalid",
                    "RESEARCH_B_GAIN":"0.57" if b else "invalid"},clear=True):
                args=Namespace()
                record_flags(args)
                cfg=json.loads(json.dumps(vars(args)))
                self.assertEqual(set(cfg["research_options"]), {k for k,v in (("A",a),("B",b)) if v})
            with patch.dict(os.environ,{"RESEARCH_A":"auto","RESEARCH_B":"auto"},clear=True):
                restored=Namespace()
                restore_flags(restored,cfg)
                self.assertEqual(vars(restored),cfg)
            if a:
                with patch.dict(os.environ,{"RESEARCH_A_GAIN":"nan"},clear=True):
                    with self.assertRaises(ValueError):
                        module_options("A")
if __name__ == "__main__":
    unittest.main()
