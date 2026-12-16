"""CPU regression tests for full epoch-boundary restart (no medical data required)."""
import copy
import logging
import re
from pathlib import Path
from types import SimpleNamespace
import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from lib.resume_training import (LATEST, atomic_torch_save, configure_resume, due,
                                 restore_resume, save_resume, _load_trusted)


def config(**kwargs):
    args = dict(max_epochs=4, resume_save_every=2, resume_from=None, seed=21,
                optimizer="adamw", base_lr=0.01)
    args.update(kwargs)
    return configure_resume(SimpleNamespace(**args))


def build():
    model = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(0.2),
                                torch.nn.Linear(5, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
    generator = torch.Generator().manual_seed(21)
    x = torch.arange(36, dtype=torch.float32).reshape(12, 3) / 36
    loader = DataLoader(TensorDataset(x), batch_size=3, shuffle=True,
                        generator=generator, num_workers=0)
    return model, optimizer, scheduler, {"train": loader}


def epoch_step(model, optimizer, scheduler, loaders):
    model.train()
    for (x,) in loaders["train"]:
        optimizer.zero_grad()
        target = random.random() + float(np.random.rand())
        loss = (model(x) - target).square().mean()
        loss.backward()
        optimizer.step()
    scheduler.step()


def test_interval():
    assert config(max_epochs=300, resume_save_every=None).resume_save_every == 75
    assert config(max_epochs=150, resume_save_every=None).resume_save_every == 37
    assert config(max_epochs=3, resume_save_every=None).resume_save_every == 1
    assert due(config(max_epochs=7, resume_save_every=3), 7)
    assert not due(config(), 1)
    with pytest.raises(ValueError):
        config(resume_save_every=0)


def test_resume_matches_uninterrupted_and_preserves_historical_best(tmp_path):
    random.seed(21)
    np.random.seed(21)
    torch.manual_seed(21)
    run = tmp_path / "first"
    run.mkdir()
    model, optimizer, scheduler, loaders = build()
    args = config()
    for _ in range(2):
        epoch_step(model, optimizer, scheduler, loaders)
    atomic_torch_save(model.state_dict(), run / "best.pth")
    old_best = _load_trusted(run / "best.pth")
    (run / "validation_metrics.csv").write_text("epoch,dice\n2,0.8\n")
    save_resume(args, run, 2, 8, model, optimizer, scheduler, None, loaders,
                {"best_dice": 0.8, "best_epoch": 2})
    assert (run / LATEST).is_file()
    for _ in range(2):
        epoch_step(model, optimizer, scheduler, loaders)
    expected = copy.deepcopy(model.state_dict())
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    expected_scheduler = copy.deepcopy(scheduler.state_dict())
    # Simulate later best/metrics being written before the next periodic checkpoint.
    atomic_torch_save(model.state_dict(), run / "best.pth")
    (run / "validation_metrics.csv").write_text("epoch,dice\n2,0.8\n3,0.9\n")
    new = tmp_path / "continued"
    new.mkdir()
    model2, optimizer2, scheduler2, loaders2 = build()
    resumed_args = config(resume_from=str(run / LATEST))
    start, step, selection = restore_resume(resumed_args, new, model2, optimizer2,
                                             scheduler2, None, loaders2)
    assert (start, step, selection["best_epoch"]) == (3, 8, 2)
    assert (new / "validation_metrics.csv").read_text() == "epoch,dice\n2,0.8\n"
    for k, v in _load_trusted(new / "best.pth").items():
        torch.testing.assert_close(v, old_best[k], rtol=0, atol=0)
    for _ in range(start, 5):
        epoch_step(model2, optimizer2, scheduler2, loaders2)
    for k, v in model2.state_dict().items():
        torch.testing.assert_close(v, expected[k], rtol=0, atol=0)
    assert scheduler2.state_dict() == expected_scheduler
    for param, state in optimizer2.state_dict()["state"].items():
        for k, v in state.items():
            torch.testing.assert_close(v, expected_optimizer["state"][param][k], rtol=0, atol=0)
    save_resume(resumed_args, new, 4, 16, model2, optimizer2, scheduler2, None,
                loaders2, selection)
    assert _load_trusted(new / LATEST)["completed_epoch"] == 4
    import lib.resume_training as resume
    if resume.fcntl is not None:
        assert not (run / LATEST).exists()
        assert list((run / "resume_snapshots").iterdir()) == []
    assert (run / "best.pth").is_file()
    assert (run / "validation_metrics.csv").is_file()


def test_bad_checkpoint_and_wrong_seed_rejected(tmp_path):
    model, optimizer, scheduler, loaders = build()
    source = tmp_path / "source"
    source.mkdir()
    dest = tmp_path / "dest"
    dest.mkdir()
    atomic_torch_save(model.state_dict(), source / "best.pth")
    with pytest.raises(ValueError, match="Not a supported"):
        restore_resume(config(resume_from=str(source / "best.pth")), dest,
                       model, optimizer, scheduler, None, loaders)
    epoch_step(model, optimizer, scheduler, loaders)
    epoch_step(model, optimizer, scheduler, loaders)
    save_resume(config(), source, 2, 8, model, optimizer, scheduler, None, loaders, {})
    with pytest.raises(ValueError, match="seed"):
        restore_resume(config(seed=22, resume_from=str(source / LATEST)), dest,
                       model, optimizer, scheduler, None, loaders)

def test_disabled_resume_skips_all_io_even_final_epoch(tmp_path, caplog):
    args = config(resume_enabled=0, resume_save_every=1)
    assert not due(args, 1)
    assert not due(args, args.max_epochs)
    # No model, optimizer or writer: disabled path must not access any of them.
    with caplog.at_level(logging.INFO):
        assert restore_resume(args, tmp_path, None, None, None, None, {}) == (1, 0, {})
        for epoch in range(1, args.max_epochs + 1):
            save_resume(args, tmp_path, epoch, 0, None, None, None, None, {}, {})
    assert list(tmp_path.iterdir()) == []
    assert "RESUME_CONFIG enabled=0" in caplog.text
    assert "RESUME_SAVE_START" not in caplog.text
    assert "RESUME_SAVED" not in caplog.text
    with pytest.raises(ValueError, match="requires"):
        config(resume_enabled=0, resume_from="some_checkpoint.pth")
    with pytest.raises(ValueError, match="0 or 1"):
        config(resume_enabled=2)


def test_save_timing_and_legacy_config_compatibility(tmp_path, caplog):
    model, optimizer, scheduler, loaders = build()
    source = tmp_path / "source"
    source.mkdir()
    dest = tmp_path / "dest"
    dest.mkdir()
    args = config(resume_enabled=1)
    epoch_step(model, optimizer, scheduler, loaders)
    epoch_step(model, optimizer, scheduler, loaders)
    with caplog.at_level(logging.INFO):
        save_resume(args, source, 1, 4, model, optimizer, scheduler, None, loaders, {})
        assert "RESUME_SAVE_START" not in caplog.text
        save_resume(args, source, 2, 8, model, optimizer, scheduler, None, loaders, {})
    assert "RESUME_SAVE_START epoch=2" in caplog.text
    match = re.search(r"RESUME_SAVED epoch=2 global_step=8 elapsed_seconds=([0-9.]+)", caplog.text)
    assert match and float(match.group(1)) >= 0.0
    # Version-1 files from before this feature did not have resume_enabled in config.
    assert "resume_enabled" not in _load_trusted(source / LATEST)["config"]
    restored = restore_resume(config(resume_from=str(source / LATEST)), dest,
                              model, optimizer, scheduler, None, loaders)
    assert restored[:2] == (3, 8)


def test_single_latest_and_cleanup_scope(tmp_path, caplog):
    model, optimizer, scheduler, loaders = build()
    run = tmp_path / "run"
    run.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    (other / LATEST).write_bytes(b"unrelated experiment")
    atomic_torch_save(model.state_dict(), run / "best.pth")
    atomic_torch_save(model.state_dict(), run / "epoch_001_valdice_85.pth")
    args = config(resume_save_every=1)
    epoch_step(model, optimizer, scheduler, loaders)
    save_resume(args, run, 1, 4, model, optimizer, scheduler, None, loaders, {})
    old = run / _load_trusted(run / LATEST)["artifact_folder"]
    unrelated = old.parent / "epoch_user_notes"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("keep")
    epoch_step(model, optimizer, scheduler, loaders)
    with caplog.at_level(logging.INFO):
        save_resume(args, run, 2, 8, model, optimizer, scheduler, None, loaders, {})
    assert _load_trusted(run / LATEST)["completed_epoch"] == 2
    assert not old.exists()
    assert len(list(run.glob("resume*.pth"))) == 1
    assert (run / "best.pth").is_file()
    assert (run / "epoch_001_valdice_85.pth").is_file()
    assert (unrelated / "keep.txt").read_text() == "keep"
    assert (other / LATEST).read_bytes() == b"unrelated experiment"
    assert "RESUME_OLD_CHECKPOINT_REPLACED" in caplog.text


def test_failed_new_save_keeps_source_and_snapshot(tmp_path, monkeypatch):
    import lib.resume_training as resume
    if resume.fcntl is None:
        pytest.skip("cross-directory cleanup requires Linux/POSIX locking")
    model, optimizer, scheduler, loaders = build()
    source = tmp_path / "source"
    dest = tmp_path / "dest"
    source.mkdir()
    dest.mkdir()
    args = config()
    epoch_step(model, optimizer, scheduler, loaders)
    epoch_step(model, optimizer, scheduler, loaders)
    save_resume(args, source, 2, 8, model, optimizer, scheduler, None, loaders, {})
    old = source / _load_trusted(source / LATEST)["artifact_folder"]
    resumed = config(resume_from=str(source / LATEST))
    restore_resume(resumed, dest, model, optimizer, scheduler, None, loaders)
    original = resume.atomic_torch_save
    def fail(*args, **kwargs):
        raise OSError("injected write failure")
    monkeypatch.setattr(resume, "atomic_torch_save", fail)
    with pytest.raises(OSError, match="injected"):
        save_resume(resumed, dest, 4, 16, model, optimizer, scheduler, None, loaders, {})
    assert (source / LATEST).is_file() and old.is_dir()
    assert not (dest / LATEST).exists()
    monkeypatch.setattr(resume, "atomic_torch_save", original)
    save_resume(resumed, dest, 4, 16, model, optimizer, scheduler, None, loaders, {})
    assert (dest / LATEST).is_file()
    assert not (source / LATEST).exists() and not old.exists()


def test_changed_source_is_never_retired(tmp_path, caplog):
    import lib.resume_training as resume
    if resume.fcntl is None:
        pytest.skip("cross-directory cleanup requires Linux/POSIX locking")
    model, optimizer, scheduler, loaders = build()
    source = tmp_path / "source"
    dest = tmp_path / "dest"
    source.mkdir()
    dest.mkdir()
    args = config(resume_save_every=1)
    epoch_step(model, optimizer, scheduler, loaders)
    save_resume(args, source, 1, 4, model, optimizer, scheduler, None, loaders, {})
    resumed = config(resume_from=str(source / LATEST))
    restore_resume(resumed, dest, model, optimizer, scheduler, None, loaders)
    # Simulate the source run having independently published a newer checkpoint.
    epoch_step(model, optimizer, scheduler, loaders)
    save_resume(args, source, 2, 8, model, optimizer, scheduler, None, loaders, {})
    current = source / _load_trusted(source / LATEST)["artifact_folder"]
    with caplog.at_level(logging.WARNING):
        save_resume(resumed, dest, 2, 8, model, optimizer, scheduler, None, loaders, {})
    assert "source_changed" in caplog.text
    assert _load_trusted(source / LATEST)["completed_epoch"] == 2
    assert current.is_dir() and (dest / LATEST).is_file()


def test_failed_same_directory_save_preserves_previous(tmp_path, monkeypatch):
    import lib.resume_training as resume
    model, optimizer, scheduler, loaders = build()
    args = config(resume_save_every=1)
    epoch_step(model, optimizer, scheduler, loaders)
    save_resume(args, tmp_path, 1, 4, model, optimizer, scheduler, None, loaders, {})
    old = tmp_path / _load_trusted(tmp_path / LATEST)["artifact_folder"]
    original = resume.atomic_torch_save
    def fail(*args, **kwargs):
        raise OSError("injected write failure")
    monkeypatch.setattr(resume, "atomic_torch_save", fail)
    with pytest.raises(OSError, match="injected"):
        save_resume(args, tmp_path, 2, 8, model, optimizer, scheduler, None, loaders, {})
    assert _load_trusted(tmp_path / LATEST)["completed_epoch"] == 1
    assert old.is_dir()
    monkeypatch.setattr(resume, "atomic_torch_save", original)
    save_resume(args, tmp_path, 2, 8, model, optimizer, scheduler, None, loaders, {})
    assert _load_trusted(tmp_path / LATEST)["completed_epoch"] == 2
    assert len(list((tmp_path / "resume_snapshots").iterdir())) == 1
    assert not old.exists()
