"""Independent four-head prediction fusion. See README_research.md for attribution."""
import os
import math
import torch
from torch import nn
from torch.nn import functional as F


OPTION_SPECS = {
    "FUSION_STRENGTH": (0.6, 0.0, 1.0),
    "FUSION_CONFLICT_PENALTY": (0.5, 0.0, 5.0),
    "FUSION_TEMPERATURE": (1.0, 0.1, 5.0),
}


FUSION_VARIANT = "class_pairwise_v2"


def validate_fusion_options(values):
    if not isinstance(values, dict) or set(values) != set(OPTION_SPECS):
        raise ValueError("Fusion options missing or belong to another variant")
    options = {}
    for name, (_, lo, hi) in OPTION_SPECS.items():
        raw = float(values[name])
        if not math.isfinite(raw) or not lo <= raw <= hi:
            raise ValueError(f"{name} must be finite and in [{lo}, {hi}]")
        options[name] = raw
    return options


def fusion_options_from_env():
    return validate_fusion_options({name: os.environ.get(name, str(spec[0]))
                                    for name, spec in OPTION_SPECS.items()})


def resize(x, size):
    return x if x.shape[-2:] == tuple(size) else F.interpolate(
        x, size=size, mode="bilinear", align_corners=False)


def center(x):
    return x-x.mean(1, keepdim=True) if x.shape[1] > 1 else x


def pool(x, k=3):
    return F.avg_pool2d(x, k, stride=1, padding=k//2, count_include_pad=False)


def aligned_logits(native, fine, classes):
    if len(native) != 4 or any(x.ndim != 4 or x.shape[1] != classes
                               or x.shape[0] != fine.shape[0] for x in native):
        raise ValueError("Expected four native NCHW logits and a matching final head")
    size = native[-1].shape[-2:]
    return [center(resize(x.float(), size)) for x in native]


def small_scorer(channels):
    m = nn.Sequential(nn.Conv2d(channels, 8, 1), nn.SiLU(), nn.Conv2d(8, 1, 1))
    nn.init.normal_(m[-1].weight, std=0.01)
    nn.init.zeros_(m[-1].bias)
    return m


def add_correction(fine, delta):
    return (fine.float()+resize(delta, fine.shape[-2:])).to(fine.dtype)

class PixelReliabilityFusion(nn.Module):
    """Class-conditioned pairwise tournament with conflict-limited logit fusion."""
    def __init__(self, num_classes, options=None):
        super().__init__()
        self.num_classes = int(num_classes)
        self.pair_score = small_scorer(4)
        self.class_prior = nn.Parameter(torch.tensor([-0.3,-0.1,0.1,0.5])[:,None]
                                        .repeat(1,self.num_classes))
        opts = fusion_options_from_env() if options is None else validate_fusion_options(options)
        self.register_buffer("competition_strength", torch.tensor(opts["FUSION_STRENGTH"]))
        self.register_buffer("conflict_penalty", torch.tensor(opts["FUSION_CONFLICT_PENALTY"]))
        self.register_buffer("competition_temperature", torch.tensor(opts["FUSION_TEMPERATURE"]))

    def forward(self, native, fine):
        z = aligned_logits(native, fine, self.num_classes)
        b,k,h,w = z[-1].shape
        with torch.no_grad():
            p = [x.softmax(1) if k>1 else x.sigmoid() for x in z]
            local = [pool(x) for x in p]
            consensus = sum(local)/4
            confidence = [(2*x-1).abs() for x in p]
            stability = [1-(x-y).abs() for x,y in zip(p,local)]
            support = [1-(x-consensus).abs() for x in p]
            spread = torch.stack(p,1).amax(1)-torch.stack(p,1).amin(1)
        # Six unordered pairs; antisymmetric learned score means i winning
        # against j contributes exactly the opposite vote to j.
        wins = [torch.zeros_like(p[0]) for _ in range(4)]
        for i in range(4):
            for j in range(i+1,4):
                cues = torch.stack((confidence[i]-confidence[j],
                                    stability[i]-stability[j],
                                    support[i]-support[j],
                                    (p[i]-p[j]).abs()),2)
                direct = cues.reshape(b*k,4,h,w)
                reverse = torch.cat((-direct[:,:3],direct[:,3:]),1)
                vote = (self.pair_score(direct.to(self.pair_score[0].weight.dtype)).float()-self.pair_score(reverse.to(self.pair_score[0].weight.dtype)).float()
                        ).tanh().reshape(b,k,h,w)
                # Confidence differences alone cannot decide ties: local
                # agreement and the learned pair comparator also contribute.
                vote = 0.5*vote+0.5*(support[i]-support[j])
                wins[i] = wins[i]+vote
                wins[j] = wins[j]-vote
        score = torch.stack(wins,1)/3+self.class_prior.float()[None,:,:,None,None]
        weight = (score/self.competition_temperature).softmax(1)
        delta = sum(weight[:,i]*(z[i]-z[-1]) for i in range(3))
        gate = self.competition_strength/(1+self.conflict_penalty*spread)
        return add_correction(fine, center(gate*delta))
