"""Two explicit ablation switches shared by training, inference and launchers."""
import argparse
import json
import math
from pathlib import Path

from lib.research_pair import MODULE1, MODULE2

PAIRS = ("baseline", "module_a", "module_b", "module_ab")
SWITCHES = ("use_module1", "use_module2")
OPTIONS = {
    "module1_width": (int, 16),
    "module1_gain": (float, 0.1),
    "module1_scale": (float, 1.0),
    "module2_width": (int, 8),
    "module2_gain": (float, 0.25),
    "module2_scale": (float, 1.0),
}


def ablation_name(use_module1=0, use_module2=0):
    return PAIRS[int(use_module1) + 2 * int(use_module2)]


def add_research_options(parser, switches_only=False):
    for name in SWITCHES:
        parser.add_argument("--" + name, type=int, choices=(0, 1))
    if not switches_only:
        for name, (convert, default) in OPTIONS.items():
            parser.add_argument("--" + name, type=convert, help=f"Default for training: {default}")


def _validate(settings):
    for name in SWITCHES:
        if type(settings[name]) is not int or settings[name] not in (0, 1):
            raise ValueError(f"{name} must be 0 or 1")
    for name, (convert, _) in OPTIONS.items():
        value = settings[name]
        valid_type = type(value) is int if convert is int else type(value) in (int, float)
        if not valid_type or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite {convert.__name__}")
        if name.endswith("width") and not 2 <= value <= 128:
            raise ValueError(f"{name} must be between 2 and 128")
        if name.endswith("gain") and not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
        if name.endswith("scale") and not 0.05 <= value <= 20:
            raise ValueError(f"{name} must be in [0.05, 20]")


def _resolve(args, saved=None):
    settings = {}
    for name, (_, default) in OPTIONS.items():
        current = getattr(args, name, None)
        settings[name] = saved.get(name, default) if saved is not None else (
            default if current is None else current
        )
    for name in SWITCHES:
        current = getattr(args, name, None)
        settings[name] = saved.get(name, 0) if saved is not None else (0 if current is None else current)
    _validate(settings)

    for index, mechanism in enumerate((MODULE1, MODULE2), start=1):
        switch = f"use_module{index}"
        implementation = f"module{index}_mechanism"
        if saved is not None:
            if settings[switch] and saved.get(implementation) != mechanism:
                raise ValueError(f"Checkpoint {implementation}={saved.get(implementation)!r} cannot load as {mechanism!r}")
            for name, value in settings.items():
                if name != switch and not (settings[switch] and name.startswith(f"module{index}_")):
                    continue
                current = getattr(args, name, None)
                if current is not None and current != value:
                    raise ValueError(f"--{name}={current} conflicts with checkpoint configuration {value}")
                if settings[switch] and name != switch and name not in saved:
                    raise ValueError(f"Incomplete checkpoint configuration: {name}")
        setattr(args, implementation, mechanism if settings[switch] else None)
    for name, value in settings.items():
        setattr(args, name, value)
    return args


def finalize_research_train(args):
    return _resolve(args)


def restore_research_test(args, config):
    return _resolve(args, config)


def research_kwargs(args):
    if not any(getattr(args, name, 0) for name in SWITCHES):
        return {}
    return {"research": {name: getattr(args, name) for name in (*SWITCHES, *OPTIONS)}}


def resume_config_fields(args):
    """Strip inactive settings from resume comparison, including historical baseline resumes."""
    inactive = set()
    for index in (1, 2):
        switch = f"use_module{index}"
        if getattr(args, switch, 0):
            continue
        inactive.update(name for name in OPTIONS if name.startswith(f"module{index}_"))
        inactive.update((switch, f"module{index}_mechanism"))
    return inactive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate launcher ablation settings")
    parser.add_argument("--config", type=Path)
    add_research_options(parser)
    args = parser.parse_args()
    try:
        config_path = args.config
        if config_path:
            with config_path.open(encoding="utf-8") as stream:
                restore_research_test(args, json.load(stream))
        else:
            finalize_research_train(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    fields = {name: getattr(args, name) for name in (*SWITCHES, *OPTIONS,
                                                       "module1_mechanism", "module2_mechanism")}
    print(ablation_name(args.use_module1, args.use_module2))
    print(json.dumps(fields, sort_keys=True))
