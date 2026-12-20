"""Test the detached supervision gate and all supported loss group counts."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from lib.mechanism import gain_gate, blend

for k in (1, 4, 9):
    y = torch.ones(1, 1, 2, dtype=torch.long)
    z = torch.zeros(1, k, 1, 2)
    z[0, min(k - 1, 1), 0] = torch.tensor([6., -6.])
    z.requires_grad_()
    outputs = [-z, -z, -z, z]
    idx = torch.tensor([[0]])
    gate = gain_gate(outputs, y, idx)
    assert not gate.requires_grad and 0.9 < gate < 1
    assert gain_gate(outputs, y, idx + 1) == 0
    assert gain_gate(outputs, y, None) == 0
    for mode, count in (("mutation", 15), ("deep_supervision", 4), ("paper", 5)):
        for progress in (0., 0.5, 1.):
            value = blend(torch.tensor(2.), torch.tensor(1.), mode, outputs, y, idx, progress, .15)
            torch.testing.assert_close(value, 2 + .15 * progress * gate * (count - 2))
print("PCDS revision tests passed")
