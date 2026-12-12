"""显式 CLI 配置、checkpoint 结构恢复与实验标记。仅使用标准库。"""
import argparse
import sys
from lib.research_variant import PAIR

DEFAULTS = {
    "module1": 0, "module2": 0, "module1_width": 4,
    "module1_gain": 0.1, "module2_window": 3, "module2_gain": 0.1,
}


def add_research_options(parser):
    parser.add_argument("--module1", type=int, choices=(0, 1), default=0)
    parser.add_argument("--module2", type=int, choices=(0, 1), default=0)
    parser.add_argument("--module1_width", type=int, default=4)
    parser.add_argument("--module1_gain", type=float, default=0.1)
    parser.add_argument("--module2_window", type=int, choices=(3, 5, 7, 9), default=3)
    parser.add_argument("--module2_gain", type=float, default=0.1)
    parser.set_defaults(research_pair=PAIR)


def validate_research_options(args):
    for field, default in DEFAULTS.items():
        if not hasattr(args, field):
            setattr(args, field, default)
    if args.module1 not in (0, 1) or args.module2 not in (0, 1):
        raise ValueError("module1 and module2 must be 0 or 1")
    if not isinstance(args.module1_width, int) or not 2 <= args.module1_width <= 16:
        raise ValueError("module1_width must be an integer in [2, 16]")
    if args.module2_window not in (3, 5, 7, 9):
        raise ValueError("module2_window must be 3, 5, 7 or 9")
    if not 0 < args.module1_gain <= 1 or not 0 < args.module2_gain <= 1:
        raise ValueError("module gains must be in (0, 1]")
    if (args.module1 or args.module2) and getattr(args, "research_pair", PAIR) != PAIR:
        raise ValueError("research pair mismatch")
    args.research_pair = PAIR
    return args


def experiment_tag(args):
    validate_research_options(args)
    return ("baseline", "module_b", "module_a", "module_ab")[2*args.module1+args.module2]


def restore_research_options(args, config):
    # 旧 baseline config 没有研究字段，按 00 恢复；启用权重必须对应本分支。
    saved = {key: config.get(key, value) for key, value in DEFAULTS.items()}
    if (saved["module1"] or saved["module2"]) and config.get("research_pair") != PAIR:
        raise ValueError("checkpoint research_pair does not match " + PAIR)
    for key, value in saved.items():
        opt = "--" + key
        explicit = any(token == opt or token.startswith(opt+"=") for token in sys.argv[1:])
        if explicit and getattr(args, key) != value:
            raise ValueError("checkpoint conflict: " + key)
        setattr(args, key, value)
    args.research_pair = PAIR
    validate_research_options(args)
    print("[INFO] research_pair={} experiment={} {}".format(PAIR, experiment_tag(args), saved))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_research_options(parser)
    args = parser.parse_args()
    try:
        print(experiment_tag(args))
    except ValueError as exc:
        parser.error(str(exc))
