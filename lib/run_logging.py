"""Log run phases and optionally trace an actual model forward pass."""

import logging
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from weakref import WeakKeyDictionary

from torch.nn import DataParallel


_traced_phases = WeakKeyDictionary()


def _timestamp():
    return datetime.now().astimezone().isoformat(sep=" ", timespec="seconds")


def _emit(message):
    logger = logging.getLogger()
    if logger.handlers and logger.isEnabledFor(logging.INFO):
        logger.info("%s", message)
    else:
        print(message, flush=True)


@contextmanager
def _trace_forward(model, phase, context):
    parallel = isinstance(model, DataParallel) and bool(model.device_ids)
    target = model.module if isinstance(model, DataParallel) else model
    completed = _traced_phases.setdefault(target, set())
    if phase in completed:
        yield
        return

    thread = threading.local()
    calls = 0

    def start(_module, inputs):
        # DataParallel copies hooks to all replicas. Log the primary GPU only.
        thread.active = phase not in completed and (
            not parallel or inputs[0].device.index == model.device_ids[0]
        )
        if thread.active:
            _emit(f"MODEL_TRACE_START {context} time={_timestamp()}")

    def layer_hook(path):
        def log_layer(module, _inputs):
            nonlocal calls
            if getattr(thread, "active", False):
                calls += 1
                _emit(f"MODEL_LAYER {context} step={calls} layer={path} type={type(module).__name__}")
        return log_layer

    def finish(_module, _inputs, _output):
        if getattr(thread, "active", False):
            thread.active = False
            completed.add(phase)
            _emit(f"MODEL_TRACE_END {context} time={_timestamp()} layers={calls}")

    handles = []
    try:
        handles.append(target.register_forward_pre_hook(start))
        handles.append(target.register_forward_hook(finish))
        for name, module in target.named_modules():
            if name:
                handles.append(module.register_forward_pre_hook(layer_hook(name)))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def run_phase(phase, dataset, *, epoch=None, split=None, model=None):
    """Write wall-clock boundaries and monotonic elapsed time for one phase."""
    context = f"dataset={dataset} phase={phase}"
    if epoch is not None:
        context += f" epoch={epoch}"
    if split is not None:
        context += f" split={split}"
    _emit(f"PHASE_START {context} time={_timestamp()}")
    started = time.perf_counter()
    status = "ok"
    try:
        if model is not None and os.environ.get("MODEL_TRACE", "0") == "1":
            with _trace_forward(model, phase, context):
                yield
        else:
            yield
    except BaseException as error:
        status = type(error).__name__
        raise
    finally:
        elapsed = time.perf_counter() - started
        _emit(f"PHASE_END {context} time={_timestamp()} elapsed_seconds={elapsed:.3f} status={status}")
