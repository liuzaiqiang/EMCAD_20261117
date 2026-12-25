"""模块性质、四种消融、旧 checkpoint 和联合优化的 CPU 检查。"""
import argparse
from itertools import product

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from lib.decoders import EUCB, LGAG
from lib.networks import EMCADNet
from lib.replacement_options import add_replacement_options, configure_replacement
from lib.replacement_skip import SkipEvidence
from lib.replacement_upsampling import PhaseReconstruction
from lib.resume_training import configure_resume, restore_resume, save_resume

UPSAMPLERS = ["centerphase", "conservblend", "edgeflux", "limitedslope", "cornercross"]
GATES = ["signagree", "predictres", "stdreject", "crosscoherence"]


def _check_gradients(module):
    for parameter in module.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("mode", UPSAMPLERS)
@pytest.mark.parametrize("size", [(1, 1), (9, 13)])
def test_upsampling(mode, size):
    x = torch.randn(2, 8, *size, requires_grad=True)
    layer = PhaseReconstruction(8, 4, mode, 0.8)
    y = layer(x)
    assert y.shape == (2, 4, 2 * size[0], 2 * size[1])
    assert torch.isfinite(y).all()
    if mode in {"centerphase", "conservblend", "limitedslope"}:
        torch.testing.assert_close(torch.nn.functional.avg_pool2d(y, 2), layer.project(x))
    y.square().mean().backward()
    _check_gradients(layer)
    restored = PhaseReconstruction(8, 4, mode, 0.8).eval()
    restored.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(restored(x), y, atol=0, rtol=0)


@pytest.mark.parametrize("mode", GATES)
@pytest.mark.parametrize("size", [(1, 1), (9, 13)])
def test_skip(mode, size):
    x = torch.randn(2, 8, *size, requires_grad=True)
    g = torch.randn_like(x, requires_grad=True)
    layer = SkipEvidence(8, mode, 0.7, 3)
    y = layer(g, x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    _check_gradients(layer)
    restored = SkipEvidence(8, mode, 0.7, 3).eval()
    restored.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(restored(g, x), y, atol=0, rtol=0)


def _options(first, second):
    parser = argparse.ArgumentParser()
    add_replacement_options(parser)
    return configure_replacement(parser.parse_args(
        ["--use_module1", str(first), "--use_module2", str(second)]))


@pytest.mark.parametrize("first,second", list(product((0, 1), repeat=2)))
@pytest.mark.parametrize("encoder,classes,channels", [("pvt_v2_b0", 9, 1), ("resnet18", 1, 3)])
def test_model_modes(first, second, encoder, classes, channels):
    args = _options(first, second)
    model = EMCADNet(num_classes=classes, encoder=encoder, pretrain=False,
                     replacement_config=getattr(args, "replacement_config", None)).eval()
    for level in (1, 2, 3):
        assert type(getattr(model.decoder, f"eucb{level}")) is (PhaseReconstruction if first else EUCB)
        assert type(getattr(model.decoder, f"lgag{level}")) is (SkipEvidence if second else LGAG)
    with torch.no_grad():
        logits = model(torch.randn(1, channels, 64, 96))
    assert len(logits) == 4
    assert all(y.shape == (1, classes, 64, 96) and torch.isfinite(y).all() for y in logits)


def test_off_checkpoint_and_rng(tmp_path):
    def build(**kwargs):
        torch.manual_seed(123)
        return EMCADNet(encoder="pvt_v2_b0", pretrain=False, **kwargs).eval()

    original = build()
    original_rng = torch.random.get_rng_state()
    off = build(replacement_config={"use_module1": 0, "use_module2": 0})
    assert torch.equal(original_rng, torch.random.get_rng_state())
    assert original.state_dict().keys() == off.state_dict().keys()
    for key, tensor in off.state_dict().items():
        assert torch.equal(tensor, original.state_dict()[key])
    checkpoint = tmp_path / "weights.pth"
    torch.save(original.state_dict(), checkpoint)
    off.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
    with torch.no_grad():
        x = torch.randn(1, 1, 64, 96)
        for a, b in zip(original(x), off(x)):
            assert torch.equal(a, b)


def test_checkpoint_config_conflicts():
    active = _options(1, 1).replacement_config
    loaded = configure_replacement(argparse.Namespace(), active)
    assert loaded.replacement_config == active
    with pytest.raises(ValueError, match="conflicts"):
        configure_replacement(argparse.Namespace(use_module1=0), active)
    with pytest.raises(ValueError, match="different EUCB"):
        configure_replacement(argparse.Namespace(), dict(active, module1="wrong"))


def test_joint_training_checkpoint_and_validation(tmp_path):
    args = _options(1, 1)
    args.max_epochs = 2
    args.resume_save_every = 1
    args.resume_from = None
    configure_resume(args)
    def build():
        return EMCADNet(encoder="pvt_v2_b0", pretrain=False,
                        replacement_config=args.replacement_config)

    model = build()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(2, 3, 64, 64)
    y = (x[:, :1] > 0).float()
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    for images, masks in loader:
        loss = sum(torch.nn.functional.binary_cross_entropy_with_logits(z, masks) for z in model(images))
        loss.backward()
        for level in (1, 2, 3):
            _check_gradients(getattr(model.decoder, f"eucb{level}"))
            _check_gradients(getattr(model.decoder, f"lgag{level}"))
        optimizer.step()
    run = tmp_path / "first"
    run.mkdir()
    save_resume(args, run, 1, 1, model, optimizer, None, None, {"train": loader}, {})
    args.resume_from = str(run / "resume_latest.pth")
    restored = build()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
    destination = tmp_path / "second"
    destination.mkdir()
    state = restore_resume(args, destination, restored, restored_optimizer, None, None, {"train": loader})
    assert state[:2] == (2, 1)
    assert len(restored_optimizer.state) == len(optimizer.state) > 0
    model.eval()
    restored.eval()
    with torch.no_grad():
        for a, b in zip(model(x), restored(x)):
            assert torch.equal(a, b)


@pytest.mark.parametrize("phase,gate", list(product(UPSAMPLERS, GATES)))
def test_all_replacement_pairs(monkeypatch, phase, gate):
    from lib import replacement_options

    monkeypatch.setattr(replacement_options, "MODULE1", phase)
    monkeypatch.setattr(replacement_options, "MODULE2", gate)
    config = _options(1, 1).replacement_config
    model = EMCADNet(encoder="pvt_v2_b0", num_classes=4, pretrain=False,
                     replacement_config=config).eval()
    assert model.decoder.eucb1.mode == phase and model.decoder.lgag1.mode == gate
    with torch.no_grad():
        outputs = model(torch.randn(1, 1, 64, 64))
    assert all(output.shape == (1, 4, 64, 64) and torch.isfinite(output).all() for output in outputs)
