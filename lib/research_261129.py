"""Content-aware grouped dynamic upsampling; independently adapted from DySample (ICCV 2023)."""
import math
import os
import json
import torch
from torch import nn
from torch.nn import functional as F
from lib.research_261129_config import PAIR

def contrast(x):
    return x-F.avg_pool2d(x,3,1,1,count_include_pad=False)

def small_init(layer):
    nn.init.normal_(layer.weight,std=0.001)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer

def base_grid(h,w,device):
    y=(torch.arange(h,device=device,dtype=torch.float32)+0.5)*2/h-1
    x=(torch.arange(w,device=device,dtype=torch.float32)+0.5)*2/w-1
    yy,xx=torch.meshgrid(y,x,indexing="ij")
    return torch.stack((xx,yy),-1)[None]

def flags_from_env():
    flags={}
    for name in PAIR:
        value=os.environ.get(name.upper()+"_ENABLED","1")
        if value not in ("0","1"):
            raise ValueError(name.upper()+"_ENABLED must be 0 or 1")
        flags[name]=int(value)
    return flags

def validate_flags(flags):
    if flags is None:
        return flags_from_env()
    if set(flags)!=set(PAIR) or any(type(v) not in (int,bool) or v not in (0,1) for v in flags.values()):
        raise ValueError("Research flags do not match branch "+str(PAIR))
    return {name:int(flags[name]) for name in PAIR}

def capture_training_flags(args):
    args.research_flags=flags_from_env()
    if args.research_flags['PixelReliability']:
        from lib.pixel_reliability import fusion_options_from_env, FUSION_VARIANT
        args.pixel_fusion_variant = FUSION_VARIANT
        args.pixel_fusion_options = fusion_options_from_env()
    else:
        args.pixel_fusion_variant = None
        args.pixel_fusion_options = {}
    print('PIXEL_FUSION_OPTIONS '+json.dumps(args.pixel_fusion_options, sort_keys=True))
    print("RESEARCH_FLAGS "+json.dumps(args.research_flags,sort_keys=True))

def checkpoint_flags(config):
    return validate_flags(config.get("research_flags",{name:0 for name in PAIR}))

def checkpoint_fusion_options(config, flags):
    if not flags["PixelReliability"]:
        return None
    from lib.pixel_reliability import validate_fusion_options, FUSION_VARIANT
    if config.get("pixel_fusion_variant", FUSION_VARIANT) != FUSION_VARIANT:
        raise ValueError("Checkpoint fusion variant does not match this branch")
    return validate_fusion_options(config.get("pixel_fusion_options"))


class DySample(nn.Module):
    """Grouped offsets from semantic and high-frequency proposals."""
    def __init__(self,c):
        super().__init__()
        self.groups=math.gcd(c,4)
        n=min(c,32)
        self.project=nn.Conv2d(c,n,1)
        self.semantic_offset=small_init(nn.Conv2d(n,8*self.groups,1))
        self.detail_offset=small_init(nn.Conv2d(n,8*self.groups,3,padding=1))
        self.scope=nn.Conv2d(2*n,8*self.groups,1)
    def forward(self,x):
        b,c,h,w=x.shape
        z=self.project(x)
        high=contrast(z)
        gate=self.scope(torch.cat((z,high.abs()),1)).sigmoid()
        strength=(high.abs().mean(1,keepdim=True)/(z.abs().mean(1,keepdim=True)+1e-3)).clamp(0,1)
        mix=0.5*gate+0.5*strength
        off=0.5*((1-mix)*self.semantic_offset(z)+mix*self.detail_offset(high)).tanh()
        off=F.pixel_shuffle(off,2).reshape(b,2,self.groups,2*h,2*w).permute(0,2,3,4,1).float()
        grid=base_grid(2*h,2*w,x.device)[:,None]+off*off.new_tensor([2/w,2/h])
        out=F.grid_sample(x.reshape(b*self.groups,c//self.groups,h,w).float(),grid.reshape(b*self.groups,2*h,2*w,2),align_corners=False,padding_mode="border")
        return out.reshape(b,c,2*h,2*w).to(x.dtype)

class ResearchPair(nn.Module):
    """Only the enabled dynamic upsamplers are instantiated."""
    def __init__(self, channels, k, flags):
        super().__init__()
        self.flags = validate_flags(flags)
        self.blocks = nn.ModuleDict()
        if self.flags["DySample"]:
            self.blocks["DySample"] = nn.ModuleList([DySample(c) for c in channels[:-1]])

    def decode(self, dec, x, skips):
        if "DySample" not in self.blocks:
            return dec(x, skips)
        from lib.decoders import channel_shuffle
        d = dec.cab4(x) * x
        d = dec.sab(d) * d
        d = dec.mscb4(d)
        features = [d]
        for i, (stage, skip) in enumerate(zip((3, 2, 1), skips)):
            up = getattr(dec, "eucb" + str(stage))
            d = self.blocks["DySample"][i](d)
            for layer in list(up.up_dwc.children())[1:]:
                d = layer(d)
            d = up.pwc(channel_shuffle(d, up.in_channels))
            d = d + getattr(dec, "lgag" + str(stage))(g=d, x=skip)
            d = getattr(dec, "cab" + str(stage))(d) * d
            d = dec.sab(d) * d
            d = getattr(dec, "mscb" + str(stage))(d)
            features.append(d)
        return features
