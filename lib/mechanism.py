"""RGS · 细化退化惩罚。末轮逐点比较更新前后交叉熵，仅惩罚误差增大的点。更新前的参考值停止梯度。额外损失系数为 0.2 乘以参数值。"""
import torch.nn.functional as F


def penalty(aux, labels):
    y = labels.flatten(1).gather(1, aux["point_indices"])

    def error(z):
        if z.shape[1] == 1:
            return F.binary_cross_entropy_with_logits(z[:, 0].float(), y.float(), reduction="none")
        return F.cross_entropy(z.float(), y.long(), reduction="none")

    return (error(aux["point_logits"]) - error(aux["before"].detach())).relu().mean()
