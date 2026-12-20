"""Small CPU sanity test using the actual EMCAD network, no pretrained data."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from lib.networks import EMCADNet
from lib.research_261129 import capture_training_flags, train_forward, add_auxiliary_loss


def check(k, enabled):
    torch.manual_seed(42)
    os.environ.update(DYSAMPLE_ENABLED="1", POINTREND_ENABLED="1",
                      MECHANISM_ENABLED=str(enabled))
    os.environ.pop("MECHANISM_STRENGTH", None)
    args = SimpleNamespace(supervision="mutation")
    capture_training_flags(args)
    net = EMCADNet(num_classes=k, pretrain=False, research_flags=args.research_flags)
    x = torch.randn(2, 1, 64, 64)
    y = torch.randint(max(2, k), (2, 64, 64))
    if k == 1:
        y = y[:, None].float()
    if enabled:
        option = args.mechanism_strength
        outputs, aux = net(x, mode="train", return_research_aux=True, mechanism=option)
    else:
        outputs, aux = train_forward(net, x)
        assert "lib.mechanism" not in sys.modules
        assert set(aux) == {"point_indices", "point_logits"}
    loss = sum(z.square().mean() for z in outputs)
    if enabled:
        loss = add_auxiliary_loss(loss, aux, y)
        from lib.mechanism import coarse_loss
        loss += option * coarse_loss(aux["coarse_heads"], y, aux.get("point_indices"))
    else:
        loss = add_auxiliary_loss(loss, aux, y)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    net.eval()
    with torch.no_grad():
        assert net(x)[-1].shape == (2, k, 64, 64)
    print("PASS", k, enabled)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for enabled in (0, 1):
        for k in (1, 9):
            check(k, enabled)
