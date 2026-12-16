"""CPU regression tests for full epoch-boundary restart (no medical data required)."""
import copy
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
