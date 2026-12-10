"""Independent four-head prediction fusion. See README_research.md for attribution."""
import os
import math
import torch
from torch import nn
from torch.nn import functional as F


OPTION_SPECS = {
    "FUSION_STRENGTH": (0.5, 0.0, 1.0),
    "FUSION_DETAIL_STRENGTH": (0.25, 0.0, 1.0),
    "FUSION_TEMPERATURE": (1.0, 0.1, 5.0),
}


FUSION_VARIANT = "dual_band_v1"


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
    """Dual-band, independently routed structure/detail logit correction."""
    def __init__(self, num_classes, options=None):
        super().__init__()
        self.num_classes = int(num_classes)
        self.structure_score = small_scorer(3)
        self.detail_score = small_scorer(3)
        self.structure_prior = nn.Parameter(torch.tensor([-0.1, 0., 0.1, 0.4]))
        self.detail_prior = nn.Parameter(torch.tensor([-0.6, -0.3, 0., 0.8]))
        opts = fusion_options_from_env() if options is None else validate_fusion_options(options)
        # Persistent buffers make inference use the trained configuration after
        # strict checkpoint loading, independent of launch environment defaults.
        self.register_buffer("structure_strength", torch.tensor(opts["FUSION_STRENGTH"]))
        self.register_buffer("detail_strength", torch.tensor(opts["FUSION_DETAIL_STRENGTH"]))
        self.register_buffer("band_temperature", torch.tensor(opts["FUSION_TEMPERATURE"]))

    def forward(self, native, fine):
        z = aligned_logits(native, fine, self.num_classes)
        low = [pool(x, 5) for x in z]
        high = [x-l for x,l in zip(z, low)]
        with torch.no_grad():
            consensus = sum(low)/4
            fine_detail = high[-1]
            sc, dc = [], []
            for x,l,h in zip(z,low,high):
                p = x.softmax(1) if self.num_classes > 1 else x.sigmoid()
                if self.num_classes == 1:
                    p = torch.cat((1-p,p),1)
                confidence = 1+(p*p.clamp_min(1e-7).log()).sum(1,keepdim=True)/math.log(p.shape[1])
                low_error = (l-consensus).abs().mean(1,keepdim=True)
                low_scale = (l.abs()+consensus.abs()).mean(1,keepdim=True)
                agreement = 1-low_error/(low_scale+1e-4)
                amp = h.abs().mean(1,keepdim=True)
                stability = 1-amp/(x.abs().mean(1,keepdim=True)+amp+1e-4)
                detail_error = (h-fine_detail).abs().mean(1,keepdim=True)
                detail_scale = (h.abs()+fine_detail.abs()).mean(1,keepdim=True)
                detail_agreement = 1-detail_error/(detail_scale+1e-4)
                contrast = amp/(amp+l.abs().mean(1,keepdim=True)+1e-4)
                sc.append(torch.cat((confidence,agreement,stability),1))
                dc.append(torch.cat((confidence,detail_agreement,contrast),1))
        sl = torch.cat([self.structure_score(c.to(self.structure_score[0].weight.dtype)).float()+c[:,1:2] for c in sc],1)
        sh = torch.cat([self.detail_score(c.to(self.detail_score[0].weight.dtype)).float()+c[:,1:2] for c in dc],1)
        wl = ((sl+self.structure_prior.float()[None,:,None,None])/self.band_temperature).softmax(1)
        wh = ((sh+self.detail_prior.float()[None,:,None,None])/self.band_temperature).softmax(1)
        dl = sum(wl[:,i:i+1]*(low[i]-low[-1]) for i in range(3))
        dh = sum(wh[:,i:i+1]*(high[i]-high[-1]) for i in range(3))
        delta = self.structure_strength*dl+self.detail_strength*dh
        return add_correction(fine, delta)
