"""Epoch-boundary restart support; inference weights retain their original format."""
from contextlib import contextmanager
import hashlib
import inspect
import logging
import os
from pathlib import Path
import random
import re
import shutil
import stat
import tempfile
import time
import uuid

try:
    import fcntl
except ImportError:
    fcntl = None

import numpy as np
import torch
from utils.checkpoint_stats import without_profiling_stats

VERSION = 1
LATEST = "resume_latest.pth"
_SNAPSHOT_NAME = re.compile(r"epoch_[0-9]{6,}_[0-9a-f]{32}")
_SOURCE_RETIRE = "_resume_source_to_retire"
# Only run-location/initialization options may change; optimization settings may not.
IGNORED = {"run_dir", "output_dir", "resume_from", "resume_save_every", "resume_enabled",
           "checkpoint", "pretrained_dir", "no_pretrain", _SOURCE_RETIRE}


def add_resume_options(parser):
    parser.add_argument("--resume_enabled", type=int, choices=[0, 1], default=1,
                        help="1: enable complete checkpoints and resume; 0: disable both")
    parser.add_argument("--resume_save_every", type=int, default=None,
                        help="positive epoch interval; default max(1, max_epochs // 4)")
    parser.add_argument("--resume_from", default=None,
                        help="trusted complete resume_latest.pth, not a best/Top-N weight")


def configure_resume(args):
    # Default 1 preserves behavior and compatibility with existing version-1 checkpoints.
    args.resume_enabled = getattr(args, "resume_enabled", 1)
    if args.resume_enabled not in (0, 1):
        raise ValueError("--resume_enabled must be 0 or 1")
    if not args.resume_enabled and args.resume_from:
        raise ValueError("--resume_from requires --resume_enabled 1")
    if args.max_epochs < 1:
        raise ValueError("--max_epochs must be positive")
    if args.resume_save_every is None:
        args.resume_save_every = max(1, args.max_epochs // 4)
    if args.resume_save_every < 1:
        raise ValueError("--resume_save_every must be positive")
    if args.resume_from:
        if getattr(args, "checkpoint", None):
            raise ValueError("--resume_from and --checkpoint are mutually exclusive")
        args.resume_from = str(Path(args.resume_from).expanduser().resolve(strict=True))
        if not Path(args.resume_from).is_file():
            raise ValueError("--resume_from must be a file")
    return args


def due(args, epoch):
    return bool(args.resume_enabled) and (epoch % args.resume_save_every == 0 or epoch == args.max_epochs)


def _sync_dir(path):
    # Linux: fsync directory entries as well as file data for power-loss durability.
    if os.name == "posix":
        fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_torch_save(obj, path):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(obj, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        _sync_dir(path.parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _target(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def _config(args):
    return {k: v for k, v in vars(args).items() if k not in IGNORED}


def _loader_identity(args, loaders):
    result = {}
    for name, loader in loaders.items():
        dataset = loader.dataset
        result[name] = {
            "samples": len(dataset), "batches": len(loader),
            "manifest_sha256": getattr(dataset, "manifest_sha256", None),
        }
    list_dir = getattr(args, "list_dir", None)
    if list_dir:
        root = Path(list_dir)
        result["lists"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(root.glob("*.txt"))}
    return result


def _generators(loaders):
    states = {}
    for name, loader in loaders.items():
        if loader.persistent_workers:
            raise RuntimeError("Resume requires non-persistent DataLoader workers")
        if loader.generator is not None:
            states[name] = loader.generator.get_state()
    return states


def _rng(model, loaders):
    uses_cuda = next(model.parameters()).is_cuda
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if uses_cuda else None,
            "loaders": _generators(loaders)}


def _restore_rng(state, model, loaders):
    uses_cuda = next(model.parameters()).is_cuda
    cuda = state["cuda"]
    if uses_cuda != (cuda is not None):
        raise ValueError("CPU/CUDA device type changed since checkpoint")
    if cuda is not None and len(cuda) != torch.cuda.device_count():
        raise ValueError("Visible CUDA device count changed since checkpoint")
    if set(state["loaders"]) != set(_generators(loaders)):
        raise ValueError("DataLoader generator configuration changed")
    for name, value in state["loaders"].items():
        loaders[name].generator.set_state(value)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


def _artifact_files(run_dir):
    # Selection weights are atomically replaced, so hardlinks are immutable snapshots.
    # CSV/JSON history is copied, because it can be appended or overwritten later.
    for p in sorted(run_dir.iterdir()):
        if not p.is_file() or p.name == LATEST:
            continue
        if p.suffix in (".pth", ".csv", ".jsonl") or p.name in (
                "best.json", "best_validation.json", "last.json", "synapse_topk_manifest.json"):
            yield p


def _copy_sync(src, dst):
    shutil.copy2(src, dst)
    with open(dst, "rb") as stream:
        os.fsync(stream.fileno())


def _snapshot(run_dir, epoch):
    root = run_dir / "resume_snapshots"
    root.mkdir(exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Unsafe resume snapshot root: " + str(root))
    folder = root / ("epoch_%06d_%s" % (epoch, uuid.uuid4().hex))
    folder.mkdir()
    names = []
    for src in _artifact_files(run_dir):
        dst = folder / src.name
        if src.suffix == ".pth":
            try:
                os.link(src, dst)
            except OSError:
                _copy_sync(src, dst)
        else:
            _copy_sync(src, dst)
        names.append(src.name)
    _sync_dir(folder)
    _sync_dir(root)
    _sync_dir(run_dir)
    return folder, names


def _file_identity(path):
    """Do not follow symlinks or accept a directory as a checkpoint."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Not a regular checkpoint file: " + str(path))
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _owned_snapshot(root, folder):
    """Only remove exact generation names created by _snapshot, never symlinks."""
    return (folder.parent == root and not root.is_symlink() and
            not folder.is_symlink() and _SNAPSHOT_NAME.fullmatch(folder.name) is not None)


def _remove_snapshot(root, folder):
    if not _owned_snapshot(root, folder):
        logging.warning("RESUME_CLEANUP_SKIPPED unsafe_snapshot=%s", folder)
        return False
    if not folder.exists():
        return True
    if not folder.is_dir():
        logging.warning("RESUME_CLEANUP_SKIPPED not_directory=%s", folder)
        return False
    shutil.rmtree(folder)
    _sync_dir(root)
    logging.info("RESUME_OLD_SNAPSHOT_REMOVED path=%s", folder)
    return True


@contextmanager
def _save_lock(directory):
    """Serialize checkpoint publication/retirement among Linux writers."""
    if fcntl is None:
        yield
        return
    path = directory / ".resume_save.lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _retire_source(args, run_dir):
    pending = getattr(args, _SOURCE_RETIRE, None)
    if not pending:
        return
    # Cross-directory removal needs locking; fail closed on unsupported platforms.
    if fcntl is None:
        logging.warning("RESUME_CLEANUP_SKIPPED cross_directory_lock_unavailable")
        setattr(args, _SOURCE_RETIRE, None)
        return
    try:
        with _save_lock(pending[0].parent):
            _retire_source_locked(args, run_dir)
    except OSError:
        logging.warning("RESUME_CLEANUP_FAILED source=%s", pending[0], exc_info=True)


def _retire_source_locked(args, run_dir):
    """Retire only the exact checkpoint actually restored, after a durable new save.

    Other runs, user-renamed checkpoint copies and ordinary model weights are
    never searched or deleted. A changed source is preserved. Independent
    training processes must not concurrently write the same experiment directory.
    """
    pending = getattr(args, _SOURCE_RETIRE, None)
    if not pending:
        return
    source, identity, snapshot = pending
    if (source.name != LATEST or source.parent == run_dir or
            not _owned_snapshot(source.parent / "resume_snapshots", snapshot)):
        logging.warning("RESUME_CLEANUP_SKIPPED unsafe_source=%s", source)
        setattr(args, _SOURCE_RETIRE, None)
        return
    try:
        if _file_identity(source) != identity:
            logging.warning("RESUME_CLEANUP_SKIPPED source_changed=%s", source)
            setattr(args, _SOURCE_RETIRE, None)
            return
    except (FileNotFoundError, ValueError):
        logging.warning("RESUME_CLEANUP_SKIPPED source_missing_or_not_regular=%s", source)
        setattr(args, _SOURCE_RETIRE, None)
        return
    except OSError:
        logging.warning("RESUME_CLEANUP_FAILED source=%s", source, exc_info=True)
        return
    try:
        source.unlink()
        _sync_dir(source.parent)
        logging.info("RESUME_OLD_CHECKPOINT_REMOVED path=%s", source)
        _remove_snapshot(source.parent / "resume_snapshots", snapshot)
    except OSError:
        # New checkpoint is already durable; cleanup failure must not destroy it.
        logging.warning("RESUME_CLEANUP_FAILED source=%s", source, exc_info=True)
        return
    setattr(args, _SOURCE_RETIRE, None)


def save_resume(args, run_dir, epoch, global_step, model, optimizer, scheduler,
                scaler, loaders, selection, writer=None):
    if not due(args, epoch):
        return
    started = time.perf_counter()
    logging.info("RESUME_SAVE_START epoch=%d global_step=%d", epoch, global_step)
    run_dir = Path(run_dir).resolve()
    with _save_lock(run_dir):
        if writer is not None:
            writer.flush()
        folder, names = _snapshot(run_dir, epoch)
        checkpoint = {
            "resume_version": VERSION, "completed_epoch": epoch, "global_step": global_step,
            "model_state_dict": without_profiling_stats(_target(model).state_dict()),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "rng": _rng(model, loaders), "config": _config(args),
            "loader_identity": _loader_identity(args, loaders),
            "selection": selection, "artifact_folder": str(folder.relative_to(run_dir)),
            "artifact_names": names,
        }
        # Publish the complete checkpoint only after all matching selection/history files exist.
        latest = run_dir / LATEST
        replaced = latest.is_file() and not latest.is_symlink()
        atomic_torch_save(checkpoint, latest)
        if replaced:
            logging.info("RESUME_OLD_CHECKPOINT_REPLACED path=%s", latest)
        # Remove superseded generations only after the new pointer is durable.
        # Exact names and a dedicated directory limit cleanup to our own snapshots.
        for old in folder.parent.iterdir():
            if old != folder and _owned_snapshot(folder.parent, old) and old.is_dir():
                try:
                    _remove_snapshot(folder.parent, old)
                except OSError:
                    logging.warning("RESUME_CLEANUP_FAILED snapshot=%s", old, exc_info=True)
    # Across a resume into a fresh run directory, keep the old checkpoint until
    # this first successful new save. Subsequent saves replace only this latest.
    _retire_source(args, run_dir)
    # End-to-end wall time: writer flush, snapshot, state collection, serialization
    # (including GPU-to-CPU copies), fsync/replace and old snapshot cleanup.
    elapsed = time.perf_counter() - started
    logging.info("RESUME_SAVED epoch=%d global_step=%d elapsed_seconds=%.6f path=%s",
                 epoch, global_step, elapsed, run_dir / LATEST)
    print("RESUME_CHECKPOINT=" + str(run_dir / LATEST), flush=True)


def _load_trusted(path):
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False  # numpy/Python RNG; only load your own checkpoints
    return torch.load(path, **kwargs)


def restore_resume(args, run_dir, model, optimizer, scheduler, scaler, loaders):
    """Return (next 1-based epoch, global step, selection state). Never silently warm-start."""
    logging.info("RESUME_CONFIG enabled=%d save_every=%d", args.resume_enabled, args.resume_save_every)
    if not args.resume_enabled:
        if args.resume_from:
            raise ValueError("--resume_from requires --resume_enabled 1")
        return 1, 0, {}
    if not args.resume_from:
        return 1, 0, {}
    source = Path(args.resume_from).resolve()
    destination = Path(run_dir).resolve()
    if destination == source.parent:
        raise ValueError("Resume requires a new run directory; the original remains untouched")
    source_identity = _file_identity(source)
    checkpoint = _load_trusted(source)
    if not isinstance(checkpoint, dict) or checkpoint.get("resume_version") != VERSION:
        raise ValueError("Not a supported full training checkpoint: " + str(source))
    current = _config(args)
    previous = checkpoint["config"]
    changed = sorted(k for k in set(current) | set(previous)
                     if k not in current or k not in previous or current[k] != previous[k])
    if changed:
        raise ValueError("Resume configuration mismatch: " + ", ".join(changed)
                         + "; repeat the original training arguments")
    epoch = checkpoint["completed_epoch"]
    if not isinstance(epoch, int) or not 1 <= epoch <= args.max_epochs:
        raise ValueError("Invalid completed epoch")
    if epoch == args.max_epochs:
        raise ValueError("This checkpoint already completed all requested epochs")
    if checkpoint["loader_identity"] != _loader_identity(args, loaders):
        raise ValueError("DataLoader/dataset manifest changed since checkpoint")
    if (scheduler is None) != (checkpoint["scheduler_state_dict"] is None):
        raise ValueError("Scheduler configuration mismatch")
    if (scaler is None) != (checkpoint["scaler_state_dict"] is None):
        raise ValueError("AMP scaler configuration mismatch")
    artifact_folder = (source.parent / checkpoint["artifact_folder"]).resolve()
    if artifact_folder.parent != (source.parent / "resume_snapshots").resolve():
        raise ValueError("Invalid resume artifact directory")
    for name in checkpoint["artifact_names"]:
        if Path(name).name != name or not (artifact_folder / name).is_file():
            raise FileNotFoundError("Missing resume history artifact: " + str(name))
        if (destination / name).exists():
            raise FileExistsError("Resume destination is not empty: " + str(destination / name))
    # Only THOP bookkeeping may be absent from a profiled live model.
    target = _target(model)
    incompatible = target.load_state_dict(checkpoint["model_state_dict"], strict=False)
    missing = [k for k in incompatible.missing_keys
               if k.rsplit(".", 1)[-1] not in {"total_ops", "total_params"}]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError("Resume model keys mismatch: missing=%r unexpected=%r"
                           % (missing, incompatible.unexpected_keys))
    # The scheduler has already been constructed; loading optimizer preserves its saved LR.
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    for name in checkpoint["artifact_names"]:
        _copy_sync(artifact_folder / name, destination / name)
    # Register exactly the successfully restored source, not arbitrary files.
    # Do not retire renamed/user-managed copies or a changed source.
    if (source.name == LATEST and _owned_snapshot(source.parent / "resume_snapshots", artifact_folder)
            and _file_identity(source) == source_identity):
        setattr(args, _SOURCE_RETIRE, (source, source_identity, artifact_folder))
    _restore_rng(checkpoint["rng"], model, loaders)
    logging.info("RESUME_LOADED source=%s completed_epoch=%d next_epoch=%d global_step=%d",
                 source, epoch, epoch + 1, checkpoint["global_step"])
    return epoch + 1, checkpoint["global_step"], checkpoint["selection"]
