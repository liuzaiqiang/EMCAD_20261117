"""独立消融；所有启用模块的超参数随 config.json 持久化并在测试时恢复。"""
import os
import logging
import math

def flags():
    values = tuple(os.environ.get(k, "0") for k in ("RESEARCH_A", "RESEARCH_B"))
    if any(v not in ("0", "1") for v in values):
        raise ValueError("RESEARCH_A/B must be 0 or 1 before constructing EMCAD")
    return tuple(v == "1" for v in values)

def checked_value(key, raw, bounds):
    default, low, high = bounds
    value = float(raw)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError("{} must be finite and in [{}, {}]".format(key, low, high))
    return value

def module_options(module):
    from lib.research_pair import SETTINGS
    return {key: checked_value(key, os.environ.get(key, str(spec[0])), spec)
            for key, spec in SETTINGS[module].items()}

def record_flags(args):
    from lib.research_pair import PAIR_NAME
    a, b = flags()
    args.research_a, args.research_b = int(a), int(b)
    args.research_pair = PAIR_NAME
    # 关闭模块的参数不解析、不校验、不影响对照实验。
    args.research_options = {name: module_options(name) for name, enabled in zip(("A", "B"), (a,b)) if enabled}
    msg = "Research pair={} A={} B={} options={}".format(PAIR_NAME, int(a), int(b), args.research_options)
    logging.info("%s", msg)
    print(msg, flush=True)

def restore_flags(args, config):
    from lib.research_pair import PAIR_NAME, SETTINGS
    for key, attr in (("RESEARCH_A", "research_a"), ("RESEARCH_B", "research_b")):
        saved = str(config.get(attr, 0))
        requested = os.environ.get(key, "auto")
        if saved not in ("0", "1") or requested not in ("auto", saved):
            raise ValueError("{}: checkpoint={} requested={}".format(key, saved, requested))
        os.environ[key] = saved
    enabled = flags()
    if any(enabled) and config.get("research_pair") != PAIR_NAME:
        raise ValueError("Checkpoint research pair does not match this branch")
    saved_options = config.get("research_options", {})
    for name, active in zip(("A","B"), enabled):
        if not active:
            continue
        options = saved_options.get(name, {})
        if set(options) != set(SETTINGS[name]):
            raise ValueError("Missing or incompatible research_options for module " + name)
        for key, spec in SETTINGS[name].items():
            value = checked_value(key, options[key], spec)
            requested = os.environ.get(key, "auto")
            if requested != "auto" and checked_value(key, requested, spec) != value:
                raise ValueError("{}: checkpoint={} requested={}".format(key,value,requested))
            os.environ[key] = str(value)
    record_flags(args)
