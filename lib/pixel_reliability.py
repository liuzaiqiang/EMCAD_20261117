"""Pixel reliability fusion for the four existing EMCAD segmentation heads.

Independent experimental implementation, not an official reproduction of
Attention to Scale, HMA or PIPO-FAN. See README_research.md for attribution.
Reliability signals are proxies, not calibrated clinical confidence.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class PixelReliabilityFusion(nn.Module):
    """Estimate reliability per head and pixel, with a bounded fine-head anchor.

    Expects [p4,p3,p2,p1] logits at identical spatial resolution.
    Returns logits, not probabilities, for the original segmentation losses.
    """
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = int(num_classes)
        if self.num_classes < 1:
            raise ValueError("num_classes must be positive")
        # Shared across heads; four local reliability cues, not raw class scores.
        self.reliability = nn.Sequential(
            nn.Conv2d(4, 8, 1), nn.ReLU(inplace=True), nn.Conv2d(8, 1, 1)
        )
        nn.init.normal_(self.reliability[-1].weight, std=0.01)
        nn.init.zeros_(self.reliability[-1].bias)
        # Learn scale preference while mildly favoring the finest initial head.
        self.scale_prior = nn.Parameter(torch.tensor([-0.4, -0.2, 0.0, 0.2]))
        # Maximum 0.5 of the final probability may come from the weighted mixture.
        self.mix_logit = nn.Parameter(torch.tensor(-1.5))

    def _probabilities(self, logits):
        z = logits.float()
        if self.num_classes == 1:
            p = z.sigmoid()
            return torch.cat((1.0 - p, p), dim=1)
        return z.softmax(dim=1)

    @staticmethod
    def _edge(p):
        # Local probability variation; bounded in [0,1] up to roundoff.
        mean = F.avg_pool2d(p, 3, stride=1, padding=1, count_include_pad=False)
        return (p - mean).abs().sum(dim=1, keepdim=True).mul(0.5).clamp(0, 1)

    def _evidence(self, probabilities):
        # Detach score evidence: the heads cannot reduce their losses merely by
        # changing confidence to manipulate routing; fusion values remain live.
        with torch.no_grad():
            ps = [p.detach() for p in probabilities]
            total = sum(ps)
            edges = [self._edge(p) for p in ps]
            edge_total = sum(edges)
            cues = []
            uncertainty = []
            for p, e in zip(ps, edges):
                # Entropy, leave-one-out disagreement (total variation), local
                # agreement, and discrepancy from peers' local boundary cues.
                h = -(p * p.clamp_min(1e-7).log()).sum(1, keepdim=True)
                h = (h / math.log(p.shape[1])).clamp(0, 1)
                peer = (total - p) / 3.0
                d = ((p - peer).abs().sum(1, keepdim=True) * 0.5).clamp(0, 1)
                local_d = F.avg_pool2d(d, 3, stride=1, padding=1, count_include_pad=False)
                edge_d = (e - (edge_total - e) / 3.0).abs().clamp(0, 1)
                cues.append(torch.cat((1-h, 1-d, 1-local_d, 1-edge_d), 1))
                uncertainty.append(h)
            return cues, uncertainty[-1]

    def forward(self, logits, return_aux=False):
        if len(logits) != 4 or any(z.ndim != 4 or z.shape != logits[-1].shape
                                  for z in logits):
            raise ValueError("expected four aligned NCHW logits")
        if logits[-1].shape[1] != self.num_classes:
            raise ValueError("prediction channel count does not match fusion")
        probabilities = [self._probabilities(z) for z in logits]
        cues, anchor_entropy = self._evidence(probabilities)
        scores = []
        for i, x in enumerate(cues):
            # Fixed confidence/peer agreement plus learned joint cue correction.
            learned = self.reliability(x.to(self.reliability[0].weight.dtype)).float()
            scores.append(learned + x[:, :1] + x[:, 1:2] + self.scale_prior[i])
        scores = torch.cat(scores, 1)
        weights = scores.softmax(1)
        quality = scores.sigmoid()
        advantage = (weights * quality).sum(1, keepdim=True) - quality[:, 3:4]
        mixture = sum(weights[:, i:i+1] * p for i, p in enumerate(probabilities))
        # Fine-head correction is stronger at uncertain pixels but never exceeds
        # 50%. A nonzero floor allows correction of confidently wrong predictions.
        alpha = 0.5 * (self.mix_logit + 4.0 * advantage).sigmoid() * (0.25 + 0.75 * anchor_entropy)
        fused = (1-alpha) * probabilities[-1] + alpha * mixture
        if self.num_classes == 1:
            p = fused[:, 1:2].clamp(1e-6, 1-1e-6)
            out = torch.logit(p)
        else:
            out = fused.clamp_min(1e-7).log()
        out = out.to(logits[-1].dtype)
        if return_aux:
            return out, {"quality_logits": scores, "head_probabilities": torch.stack([p.detach() for p in probabilities], dim=1)}
        return out


def reliability_loss(aux, target):
    """Fit head quality to its detached true-class probability.

    Labels are only used during training. Boundaries receive at most twice
    the interior weight; this is a proxy, not a direct HD95 loss.
    """
    scores, probs = aux["quality_logits"], aux["head_probabilities"]
    if target.ndim == 4 and target.shape[1] == 1:
        target = target[:, 0]
    if target.ndim != 3 or target.shape[-2:] != scores.shape[-2:]:
        raise ValueError("Target must be BHW or B1HW and match output resolution")
    with torch.no_grad():
        classes = probs.shape[2]
        if classes == 2:
            fg = target.float().clamp(0, 1)
            label = torch.stack((1-fg, fg), dim=1)
        else:
            label = F.one_hot(target.long(), classes).permute(0, 3, 1, 2).float()
        correctness = (probs * label[:, None]).sum(2).clamp(0, 1)
        boundary = (F.max_pool2d(label, 3, 1, 1) +
                    F.max_pool2d(-label, 3, 1, 1)).amax(1, keepdim=True)
        weight = 1 + boundary.clamp(0, 1)
    loss = F.binary_cross_entropy_with_logits(scores.float(), correctness, reduction="none")
    return (loss * weight).sum() / (weight.sum().clamp_min(1) * 4)


def train_forward(model, images):
    raw = model.module if hasattr(model, "module") else model
    if hasattr(raw, "pixel_reliability"):
        return model(images, mode="train", return_reliability_aux=True)
    return model(images, mode="train"), {}


def add_reliability_loss(loss, aux, target, weight):
    return loss + weight * reliability_loss(aux, target) if aux and weight else loss
