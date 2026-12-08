"""Run from repository root: python -m unittest discover -s tests -p test_research_ablation.py"""
import os
import subprocess
import unittest
from unittest.mock import patch
import torch
from lib.decoders import EMCAD

class ResearchAblation(unittest.TestCase):
    def test_four_settings(self):
        # 从固定基线读取原始 decoder，不依赖当前分支的关闭路径作为自身对照。
        ns = {"__name__": "baseline_decoder"}
        code = subprocess.check_output(["git", "show", "1c6c9492eb71ec06a79dd5fddfb46a38ad00fd82:lib/decoders.py"], text=True)
        exec(compile(code, "baseline_decoder.py", "exec"), ns)
        channels = [64, 48, 32, 16]
        torch.manual_seed(123)
        base = ns["EMCAD"](channels=channels, expansion_factor=2).eval()
        x = torch.randn(2, 64, 4, 4)
        skips = [torch.randn(2,c,h,h) for c,h in zip(channels[1:], [8,16,32])]
        with torch.no_grad():
            expected = base(x, skips)
        isolated = {}
        for a,b in [(0,0),(1,0),(0,1),(1,1)]:
            with self.subTest(a=a,b=b), patch.dict(os.environ, {"RESEARCH_A":str(a),"RESEARCH_B":str(b)}):
                torch.manual_seed(123)
                model = EMCAD(channels=channels, expansion_factor=2).eval()
                state = model.state_dict()
                # 对同一 seed，所有共享基础层初始化必须一致；对每个启用的模块，
                # 其初始参数不依赖另一模块是否启用，排除消融中的随机初始化干扰。
                for k,v in base.state_dict().items():
                    torch.testing.assert_close(v, state[k], rtol=0, atol=0)
                for name, enabled in (("research_a.",a),("research_b.",b)):
                    if enabled:
                        own = {k:v.detach().clone() for k,v in state.items() if k.startswith(name)}
                        if name in isolated:
                            self.assertEqual(set(own),set(isolated[name]))
                            for k,v in own.items():
                                torch.testing.assert_close(v,isolated[name][k],rtol=0,atol=0)
                        else:
                            isolated[name] = own
                keys = set(state)
                self.assertEqual(any(k.startswith("research_a.") for k in keys), bool(a))
                self.assertEqual(any(k.startswith("research_b.") for k in keys), bool(b))
                outputs = model(x, skips)
                for p,q in zip(outputs, expected):
                    self.assertEqual(p.shape,q.shape)
                    self.assertTrue(torch.isfinite(p).all())
                if not (a or b):
                    self.assertEqual(keys, set(base.state_dict()))
                    for k,v in base.state_dict().items():
                        torch.testing.assert_close(v, model.state_dict()[k], rtol=0, atol=0)
                    for p,q in zip(outputs, expected):
                        torch.testing.assert_close(p,q,rtol=0,atol=0)
                else:
                    sum(p.square().mean() for p in outputs).backward()
                    for name,param in model.named_parameters():
                        if name.startswith(("research_a.","research_b.")):
                            self.assertIsNotNone(param.grad,name)
                            self.assertTrue(torch.isfinite(param.grad).all(),name)
