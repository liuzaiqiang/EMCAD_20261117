"""Run: OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_mis_pair.py"""
import os
import unittest
import json
from argparse import Namespace
from unittest.mock import patch
import torch
from lib.research_pair import SkipRefiner, DecoderRefiner
from lib.research_control import record_flags, restore_flags

class MISPairTest(unittest.TestCase):
    def test_forward_backward(self):
        torch.manual_seed(2222)
        for cls in (SkipRefiner,DecoderRefiner):
            for c,h,w in ((16,1,1),(64,7,11),(128,14,14),(64,56,56)):
                for zero in (False,True):
                    with self.subTest(cls=cls.__name__,shape=(c,h,w),zero=zero):
                        m=cls(c)
                        g=(torch.zeros if zero else torch.randn)(2,c,h,w).requires_grad_()
                        s=(torch.zeros if zero else torch.randn)(2,c,h,w).requires_grad_()
                        y=m(g,s)
                        self.assertEqual(y.shape,g.shape)
                        self.assertTrue(torch.isfinite(y).all())
                        y.square().mean().backward()
                        for name,p in m.named_parameters():
                            self.assertIsNotNone(p.grad,name)
                            self.assertTrue(torch.isfinite(p.grad).all(),name)
                        self.assertTrue(torch.isfinite(g.grad).all())
                        self.assertTrue(torch.isfinite(s.grad).all())
    def test_config(self):
        for a,b in ((0,0),(1,0),(0,1),(1,1)):
            with patch.dict(os.environ,{"RESEARCH_A":str(a),"RESEARCH_B":str(b),
                     "RESEARCH_A_GAIN":".41" if a else "invalid",
                     "RESEARCH_B_GAIN":".53" if b else "invalid"},clear=True):
                args=Namespace()
                record_flags(args)
                cfg=json.loads(json.dumps(vars(args)))
                self.assertEqual(set(cfg["research_options"]),{k for k,v in (("A",a),("B",b)) if v})
            with patch.dict(os.environ,{"RESEARCH_A":"auto","RESEARCH_B":"auto"},clear=True):
                args=Namespace()
                restore_flags(args,cfg)
                self.assertEqual(vars(args),cfg)
