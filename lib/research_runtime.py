"""严格隔离的研究模块集成层，关闭时不导入、不实例化、不调用创新模块。"""
import json
import math
from pathlib import Path
from torch import nn
from lib.research_variant import FIRST, SECOND, RESEARCH_ID


def stages(value):
    result = [int(v) for v in value.split(",")]
    if not result or len(set(result)) != len(result) or any(v not in (1, 2, 3) for v in result):
        raise ValueError("stages must be distinct values in {1,2,3}")
    return result


def options():
    for flag, default_stages in ((FIRST, "1,2,3"), (SECOND, "1,2")):
        yield flag, int, 0
        yield flag + "_stages", str, default_stages
        yield flag + "_gain", float, 0.1
        yield flag + "_window", int, 3
        yield flag + "_eps", float, 1e-4


def add_research_args(parser, testing=False):
    for name, typ, default in options():
        kwargs = {"type": typ, "default": None if testing else default}
        if name in (FIRST, SECOND):
            kwargs["choices"] = [0, 1]
        # 统一 CLI 开关；内部 dest 保留原名，兼容旧权重配置。
        if name == FIRST:
            parser.add_argument("--module1", "--" + name, dest=name, **kwargs)
        elif name == SECOND:
            parser.add_argument("--module2", "--" + name, dest=name, **kwargs)
        else:
            parser.add_argument("--" + name, **kwargs)


def validate(args):
    for flag in (FIRST, SECOND):
        enabled = getattr(args, flag, 0)
        if enabled not in (0, 1):
            raise ValueError(flag + " must be 0 or 1")
        if enabled:
            stages(getattr(args, flag + "_stages"))
            gain = getattr(args, flag + "_gain")
            if not math.isfinite(gain) or not -1.0 < gain < 1.0:
                raise ValueError(flag + "_gain must be finite and between -1 and 1")
            window, eps = getattr(args, flag + "_window"), getattr(args, flag + "_eps")
            if window < 3 or window % 2 != 1 or not math.isfinite(eps) or eps <= 0:
                raise ValueError(flag + "_window must be odd >= 3; eps must be finite and positive")


def tag(args):
    return {(0, 0): "baseline", (1, 0): "module_a_" + FIRST, (0, 1): "module_b_" + SECOND,
            (1, 1): "module_ab_" + FIRST + "_" + SECOND}[(getattr(args, FIRST), getattr(args, SECOND))]


def finalize_train(args):
    validate(args)
    args.module1, args.module2 = getattr(args, FIRST), getattr(args, SECOND)
    args.research_id = RESEARCH_ID
    args.research_tag = tag(args)
    # Shell 已预留独立目录。直接 Python 启动时也隔离；各数据集包装器可能再设默认输出根。
    if not getattr(args, "run_dir", None) and getattr(args, "output_dir", None):
        args.output_dir = str(Path(args.output_dir) / args.research_tag)


def restore_research(args, config_path=None):
    path = Path(config_path) if config_path else Path(args.checkpoint).resolve().parent / "config.json"
    with path.open("r", encoding="utf-8") as f:
        saved = json.load(f)
    if saved.get("research_tag", "baseline") != "baseline" and saved.get("research_id") != RESEARCH_ID:
        raise ValueError("Checkpoint belongs to a different research branch: " + str(saved.get("research_id")))
    for name, typ, default in options():
        value = saved.get(name, default)
        explicit = getattr(args, name)
        if explicit is not None and explicit != value:
            raise ValueError("Checkpoint research option mismatch: " + name)
        setattr(args, name, value)
    validate(args)
    args.module1, args.module2 = getattr(args, FIRST), getattr(args, SECOND)
    args.research_id = RESEARCH_ID
    args.research_tag = tag(args)
    print("[RESEARCH] restored:", args.research_tag, {name: getattr(args, name) for name, _, _ in options()})


class _SkipWrapper(nn.Module):
    def __init__(self, original, correction):
        super().__init__()
        self.original = original
        self.correction = correction

    def forward(self, g, x):
        return self.correction(g, x, self.original(g, x))


class _RefineWrapper(nn.Module):
    def __init__(self, original, refinement):
        super().__init__()
        self.original = original
        self.refinement = refinement

    def forward(self, x):
        return self.refinement(self.original(x))


def attach_research(model, args):
    if not getattr(args, FIRST, 0) and not getattr(args, SECOND, 0):
        return model
    validate(args)
    decoder = model.decoder
    if getattr(args, FIRST, 0):
        from lib.research_skip import SkipCorrection
        for level in stages(getattr(args, FIRST + "_stages")):
            channels = getattr(model, "out_head" + str(level)).in_channels
            name = "lgag" + str(level)
            setattr(decoder, name, _SkipWrapper(getattr(decoder, name),
                    SkipCorrection(channels, getattr(args, FIRST + "_gain"), getattr(args, FIRST + "_window"), getattr(args, FIRST + "_eps"))))
    if getattr(args, SECOND, 0):
        from lib.research_boundary import BoundaryRefinement
        for level in stages(getattr(args, SECOND + "_stages")):
            channels = getattr(model, "out_head" + str(level)).in_channels
            name = "mscb" + str(level)
            setattr(decoder, name, _RefineWrapper(getattr(decoder, name),
                    BoundaryRefinement(channels, getattr(args, SECOND + "_gain"), getattr(args, SECOND + "_window"), getattr(args, SECOND + "_eps"))))
    return model
