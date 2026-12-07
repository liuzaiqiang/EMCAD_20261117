"""独立消融、训练配置和测试 checkpoint 结构校验。"""
import os
import logging

def flags():
    values = tuple(os.environ.get(k, "0") for k in ("RESEARCH_A", "RESEARCH_B"))
    if any(v not in ("0", "1") for v in values):
        raise ValueError("RESEARCH_A/B must be 0 or 1 before constructing EMCAD")
    return tuple(v == "1" for v in values)

def record_flags(args):
    from lib.research_pair import PAIR_NAME
    a, b = flags()
    args.research_a, args.research_b = int(a), int(b)
    args.research_pair = PAIR_NAME
    logging.info("Research pair=%s A=%d B=%d", PAIR_NAME, a, b)
    print("Research pair={} A={} B={}".format(PAIR_NAME, int(a), int(b)), flush=True)

def restore_flags(args, config):
    from lib.research_pair import PAIR_NAME
    for key, attr in (("RESEARCH_A", "research_a"), ("RESEARCH_B", "research_b")):
        saved = str(config.get(attr, 0))
        requested = os.environ.get(key, "auto")
        if saved not in ("0", "1") or requested not in ("auto", saved):
            raise ValueError("{}: checkpoint={} requested={}".format(key, saved, requested))
        os.environ[key] = saved
    if any(flags()) and config.get("research_pair") != PAIR_NAME:
        raise ValueError("Checkpoint research pair does not match this branch")
    record_flags(args)
