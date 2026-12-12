"""最小依赖注入：00 返回原始 EMCADNet，不导入/实例化任何研究模块。"""
import json
from pathlib import Path
from torch import nn
from lib.research_options import validate_research_options, DEFAULTS
from lib.research_variant import PAIR


class NativeLogitHead(nn.Module):
    def __init__(self, base, correction):
        super().__init__()
        self.base = base
        self.research_module2 = correction

    def forward(self, x):
        return self.research_module2(x, self.base(x))


def build_research_model(args, **kwargs):
    validate_research_options(args)
    from lib.networks import EMCADNet
    # 新模块 checkpoint 不能在不同分支或不同结构设置间隐式混用。
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint and (args.module1 or args.module2):
        config_path = Path(getattr(args, "train_config", None) or (Path(checkpoint).resolve().parent / "config.json"))
        if not config_path.is_file():
            raise FileNotFoundError("research checkpoint requires config.json: " + str(config_path))
        with config_path.open(encoding="utf-8") as stream:
            config = json.load(stream)
        if config.get("research_pair") != PAIR or any(config.get(k, v) != getattr(args, k) for k, v in DEFAULTS.items()):
            raise ValueError("research checkpoint configuration mismatch")
    model = EMCADNet(**kwargs)
    if not args.module1 and not args.module2:
        return model
    if args.module1:
        from lib.research_module1 import Module1
        channels = model.decoder.eucb1.in_channels
        model.decoder.mscb2.add_module("research_module1", Module1(
            channels, width=args.module1_width, gain=args.module1_gain))
    if args.module2:
        from lib.research_module2 import Module2
        head = model.out_head1
        model.out_head1 = NativeLogitHead(head, Module2(
            head.in_channels, head.out_channels,
            window=args.module2_window, gain=args.module2_gain))
    return model
