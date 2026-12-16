"""显式配置链：CLI -> 构造参数；不使用全局状态或环境变量来切换模型。"""
import math
import sys
from lib.ddxx_variant import VARIANT

DEFAULTS = dict(use_module1=0, use_module2=0, module1_width=8,
                module1_gain=0.1, module1_window=3, module1_eps=0.01,
                module2_gain=0.1, module2_window=3, module2_eps=0.05,
                module2_temperature=0.5)

def add_ddxx_options(parser):
    for key, value in DEFAULTS.items():
        kw = dict(type=type(value), default=None)
        if key.startswith("use_"):
            kw["choices"] = [0, 1]
        parser.add_argument("--" + key, **kw)

def resolved(args):
    values = {k: DEFAULTS[k] if getattr(args, k, None) is None else getattr(args, k) for k in DEFAULTS}
    for k, v in values.items():
        if not math.isfinite(v):
            raise ValueError(k + " must be finite")
        if k.startswith("use_") and v not in (0, 1):
            raise ValueError(k + " must be 0 or 1")
        if k.endswith("window") and (v < 3 or v % 2 != 1 or v > 15):
            raise ValueError(k + " must be odd in [3,15]")
        if k.endswith("gain") and not 0 < v <= 1:
            raise ValueError(k + " must be in (0,1]")
        if k.endswith("eps") and v <= 0:
            raise ValueError(k + " must be positive")
    if not 1 <= values["module1_width"] <= 64 or values["module2_temperature"] <= 0:
        raise ValueError("invalid width or temperature")
    return values

def finalize_ddxx_train(args):
    v = resolved(args)
    # 双关时不在 config/RNG/checkpoint 中引入研究配置，兼容旧基线完整续训。
    for key in DEFAULTS:
        if hasattr(args, key):
            delattr(args, key)
    if v["use_module1"] or v["use_module2"]:
        vars(args).update(v)
        args.ddxx_variant = VARIANT
    print("[DDXX] variant={} options={}".format(VARIANT, v), flush=True)
    return args

def restore_ddxx_test(args, config):
    for key, default in DEFAULTS.items():
        saved = config.get(key, default)
        requested = getattr(args, key, None)
        if requested is not None and requested != saved:
            raise ValueError("--{} conflicts with checkpoint config: {} != {}".format(key, requested, saved))
        setattr(args, key, saved)
    v = resolved(args)
    if (v["use_module1"] or v["use_module2"]) and config.get("ddxx_variant") != VARIANT:
        raise ValueError("Checkpoint belongs to another DDXX branch")
    print("[DDXX] restored variant={} options={}".format(VARIANT, v), flush=True)

def ddxx_kwargs(args):
    v = resolved(args)
    if not (v["use_module1"] or v["use_module2"]):
        return {}
    return {"research": v}

if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    add_ddxx_options(parser)
    resolved(parser.parse_args())
