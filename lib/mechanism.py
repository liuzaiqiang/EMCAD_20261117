"""RMMS · 原生尺度软标签监督。对 p4、p3、p2 三个原生粗尺度头追加面积占比软标签交叉熵，三头取均值后乘以参数值。保留原有全分辨率损失。"""
import torch
import torch.nn.functional as F


def distribution(target, channels):
    labels = target[:, 0] if target.ndim == 4 else target
    if channels == 1:
        return labels[:, None].float()
    return F.one_hot(labels.long(), channels).permute(0, 3, 1, 2).float()


def soft_ce(logits, target):
    if logits.shape[1] == 1:
        return F.binary_cross_entropy_with_logits(logits.float(), target)
    return -(target * logits.float().log_softmax(1)).sum(1).mean()


def coarse_loss(heads, target):
    y = distribution(target, heads[0].shape[1])
    return sum(soft_ce(z, F.adaptive_avg_pool2d(y, z.shape[-2:])) for z in heads) / len(heads)
