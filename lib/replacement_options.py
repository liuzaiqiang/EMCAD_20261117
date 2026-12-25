"""显式启动配置与权重配置校验，旧基线配置无需迁移。"""
import argparse
import math

from lib.replacement_pair import MODULE1, MODULE2


DEFAULTS = {
    "use_module1": 0,
    "use_module2": 0,
    "module1_strength": 1.0,
    "module1_scale_floor": 0.01,
    "module2_temperature": 1.0,
    "module2_window": 3,
    "module2_epsilon": 0.01,
}


def add_replacement_options(parser):
    for name, default in DEFAULTS.items():
        choices = {"choices": (0, 1)} if name.startswith("use_") else {}
        parser.add_argument("--" + name, type=type(default), default=argparse.SUPPRESS, **choices)


def configure_replacement(args, saved=None):
    requested = {name: vars(args).pop(name) for name in DEFAULTS if name in vars(args)}
    config = dict(DEFAULTS)
    if saved is None:
        config.update(requested)
    else:
        config.update(saved)
        for key, value in requested.items():
            if value != config[key]:
                raise ValueError(f"--{key}={value} conflicts with checkpoint value {config[key]}")
    for key in ("module1_scale_floor", "module2_epsilon"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    first = config["use_module1"]
    second = config["use_module2"]
    if first not in (0, 1) or second not in (0, 1):
        raise ValueError("Replacement switches must be 0 or 1")
    if first or "module1_strength" in requested:
        strength = config["module1_strength"]
        if not math.isfinite(strength) or not 0 < strength <= 1:
            raise ValueError("module1_strength must be in (0, 1]")
    if first:
        if config.get("module1", MODULE1) != MODULE1:
            raise ValueError("Checkpoint uses a different EUCB replacement")
        config["module1"] = MODULE1
    if second or {"module2_window", "module2_temperature"} & requested.keys():
        window = config["module2_window"]
        temperature = config["module2_temperature"]
        if window < 3 or window % 2 == 0 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("module2 needs an odd window >=3 and a positive finite temperature")
    if second:
        if config.get("module2", MODULE2) != MODULE2:
            raise ValueError("Checkpoint uses a different LGAG replacement")
        config["module2"] = MODULE2
    if first or second:
        args.replacement_config = config
    return args


def decoder_factories(config):
    factories = {}
    if config.get("use_module1"):
        from lib.replacement_upsampling import PhaseReconstruction

        def upsample(in_channels, out_channels, **_original):
            return PhaseReconstruction(in_channels, out_channels, MODULE1, config["module1_strength"],
                                       config.get("module1_scale_floor", DEFAULTS["module1_scale_floor"]))

        factories["upsample_factory"] = upsample
    if config.get("use_module2"):
        from lib.replacement_skip import SkipEvidence

        def skip(F_g, **_original):
            return SkipEvidence(F_g, MODULE2, config["module2_temperature"], config["module2_window"],
                                config.get("module2_epsilon", DEFAULTS["module2_epsilon"]))

        factories["skip_factory"] = skip
    return factories


def experiment_mode(config):
    first = config.get("use_module1", 0)
    second = config.get("use_module2", 0)
    return {(0, 0): "baseline", (1, 0): "module_a",
            (0, 1): "module_b", (1, 1): "module_ab"}[first, second]


if __name__ == "__main__":
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Check replacement options before starting EMCAD")
    parser.add_argument("--checkpoint-config", type=Path)
    add_replacement_options(parser)
    args = parser.parse_args()
    saved = None
    if args.checkpoint_config is not None:
        with args.checkpoint_config.open(encoding="utf-8") as stream:
            saved = json.load(stream).get("replacement_config", {})
    try:
        configure_replacement(args, saved)
    except ValueError as exc:
        parser.error(str(exc))
    print(experiment_mode(getattr(args, "replacement_config", {})))
