"""Test mixed cells, point coverage, normalization and binary/multiclass agreement."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from lib.mechanism import cell_targets, distribution, coarse_loss

torch.set_num_threads(1)
y = torch.zeros(1, 4, 8)
y[:, :2, :4] = 1
for k in (1, 2, 9):
    labels = distribution(y, k)
    p, w = cell_targets(labels, (1, 2), None)
    torch.testing.assert_close(w.flatten(), torch.tensor([1.2, .8]))
    assert p[0, min(k-1, 1), 0, 0] == .5
    selected = torch.zeros_like(y[:, None])
    selected[:, :, :, :4] = 1
    _, w = cell_targets(labels, (1, 2), selected)
    torch.testing.assert_close(w, torch.ones_like(w))
    z = torch.zeros(1, k, 1, 2, requires_grad=True)
    logits = z.detach().clone()
    logits[:, min(k-1, 1), :, 1] = 3
    logits.requires_grad_()
    idx = selected.flatten().nonzero().view(1, -1)
    loss = coarse_loss([logits], y, idx)
    assert loss > coarse_loss([logits], y)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
print("RMMS revision tests passed")
