"""DSPS · 双阶段点监督。将原点损失权重 0.2 按比例分给两轮。第一轮用半分辨率区域类别占比，第二轮保留原标签。参数为第一轮份额。"""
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


def point_loss(last, aux, target, share):
    logits, index = aux["first_stage"]
    pooled = F.avg_pool2d(distribution(target, logits.size(1)), 2, 2)
    labels = pooled.flatten(2).gather(2, index[:, None].expand_as(logits))
    return (1 - share) * last + share * soft_ce(logits, labels)
