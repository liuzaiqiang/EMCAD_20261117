"""Compatibility adapter: only the original EMCAD cal_params_flops is used.

The original function in utils/utils.py is restored verbatim from main.
No additional profiling, arithmetic conversion or custom estimates.
"""
import logging

import torch


def log_model_complexity(model, input_shape, prefix="model", output_path=None):
    """Keep the existing training call signature and sidecar log.

    The caller's channel count is deliberately ignored: the original function
    always profiles [1, 3, size, size] on CUDA. No CPU or other profiler fallback.
    """
    from utils.utils import cal_params_flops

    if len(input_shape) != 4 or input_shape[-2] != input_shape[-1]:
        raise ValueError("Original EMCAD profiling requires a square input size")
    size = int(input_shape[-1])
    target = model.module if isinstance(model, torch.nn.DataParallel) else model
    device = next(target.parameters()).device
    records = [
        "{}_complexity_method=utils.utils.cal_params_flops (main)".format(prefix),
        "{}_complexity_input_shape={}".format(prefix, (1, 3, size, size)),
        "{}_complexity_units=author THOP value / 1e9; params / 1e6; no x2".format(prefix),
    ]
    for line in records:
        logging.info("%s", line)

    class ProfileLogger:
        def info(self, message, *args):
            line = message % args if args else message
            records.append(line)
            logging.info("%s", line)

    modes = [(module, module.training) for module in target.modules()]
    try:
        if device.type != "cuda":
            raise RuntimeError("Original cal_params_flops requires a CUDA model and input")
        target.eval()
        # Ensure the author's .cuda() targets the actual model GPU, and profiling
        # does not consume the experiment's random sequence.
        with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]), torch.no_grad():
            cal_params_flops(target, size, ProfileLogger())
    except Exception as exc:
        # Preserve the baseline policy: a profiler failure is logged, not
        # substituted by a different statistic or a fabricated value.
        line = "{}_complexity_unavailable={}".format(prefix, exc)
        records.append(line)
        logging.warning("%s", line)
    finally:
        for module, training in modes:
            module.training = training
        if output_path is not None:
            with open(output_path, "w", encoding="utf-8") as stream:
                stream.write("\n".join(records) + "\n")
