"""Regression tests for independent pixel fusion, options and exact off path."""
import unittest
import os
from unittest.mock import patch
import torch
from lib.networks import EMCADNet
from lib.pixel_reliability import PixelReliabilityFusion, OPTION_SPECS, resize

class PixelFusionTests(unittest.TestCase):
    def test_core(self):
        torch.set_num_threads(1)
        for k in (1,4,9):
            for size in ((1,1),(7,11),(56,56)):
                m = PixelReliabilityFusion(k)
                xs = [torch.randn(2,k,*size,requires_grad=True) for _ in range(4)]
                fine = resize(xs[-1], (size[0]*4,size[1]*4))
                y = m(xs, fine)
                self.assertEqual(y.shape,fine.shape)
                self.assertTrue(torch.isfinite(y).all())
                y.square().mean().backward()
                for p in [*xs,*m.parameters()]:
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                with torch.no_grad():
                    torch.testing.assert_close(m([xs[-1]]*4,fine),fine,atol=0,rtol=0)

    def test_override_and_checkpoint(self):
        torch.set_num_threads(1)
        changes = {name:str(lo) for name,(_,lo,_) in OPTION_SPECS.items()}
        with patch.dict(os.environ, changes):
            m = PixelReliabilityFusion(9)
        with patch.dict(os.environ, {n:str(v[0]) for n,v in OPTION_SPECS.items()}):
            clone = PixelReliabilityFusion(9)
        clone.load_state_dict(m.state_dict(), strict=True)
        x = [torch.randn(2,9,7,11) for _ in range(4)]
        fine = resize(x[-1],(28,44))
        with torch.no_grad():
            torch.testing.assert_close(m(x,fine),fine,atol=0,rtol=0)
            torch.testing.assert_close(clone(x,fine),fine,atol=0,rtol=0)
        with patch.dict(os.environ, {"FUSION_TEMPERATURE":"0"}):
            with self.assertRaises(ValueError):
                PixelReliabilityFusion(9)

    def test_explicit_checkpoint_config(self):
        from lib.research_261129 import checkpoint_fusion_options
        from lib.pixel_reliability import FUSION_VARIANT
        opts = {name: (lo+hi)/2 for name, (_,lo,hi) in OPTION_SPECS.items()}
        config = {"pixel_fusion_options": opts, "pixel_fusion_variant": FUSION_VARIANT}
        flags = {"DySample": 1, "PixelReliability": 1}
        with patch.dict(os.environ, {"FUSION_TEMPERATURE": "0"}):
            restored = checkpoint_fusion_options(config, flags)
            m = PixelReliabilityFusion(9, options=restored)
        self.assertEqual(restored, opts)
        self.assertTrue(all(torch.isfinite(b).all() for b in m.buffers()))
        with self.assertRaises(ValueError):
            checkpoint_fusion_options(dict(config, pixel_fusion_variant="wrong"), flags)

    def test_four_model_modes(self):
        torch.set_num_threads(1)
        for k in (1,4,9):
            for a in (0,1):
                torch.manual_seed(2222)
                m0=EMCADNet(num_classes=k,encoder="pvt_v2_b0",pretrain=False,
                            research_flags={"DySample":a,"PixelReliability":0}).eval()
                torch.manual_seed(2222)
                m1=EMCADNet(num_classes=k,encoder="pvt_v2_b0",pretrain=False,
                            research_flags={"DySample":a,"PixelReliability":1}).eval()
                self.assertFalse(hasattr(m0,"pixel_reliability"))
                self.assertTrue(hasattr(m1,"pixel_reliability"))
                self.assertEqual(hasattr(m0,"research_pair"),bool(a))
                self.assertEqual(hasattr(m1,"research_pair"),bool(a))
                for name,p in m0.state_dict().items():
                    torch.testing.assert_close(p,m1.state_dict()[name],atol=0,rtol=0)
                x=torch.randn(2,1,64,64)
                with torch.no_grad():
                    y0,y1=m0(x),m1(x)
                    for l,r in zip(y0[:3],y1[:3]):
                        torch.testing.assert_close(l,r,atol=0,rtol=0)
                    self.assertTrue(all(y.shape==(2,k,64,64) and torch.isfinite(y).all() for y in y1))
                m1(x)[-1].square().mean().backward()
                for p in m1.pixel_reliability.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
