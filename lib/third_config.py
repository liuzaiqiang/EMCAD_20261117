"""Third-mechanism experiment configuration, independent of original flags."""
import os
import math


def capture_third_flags(args):
    value=os.environ.get("MECHANISM_ENABLED","0")
    if value not in ("0","1"):
        raise ValueError("MECHANISM_ENABLED must be 0 or 1")
    enabled=int(value)
    args.mechanism_enabled=enabled
    args.mechanism_name="TADS"
    if enabled and args.supervision not in ("mutation","paper","deep_supervision"):
        raise ValueError("This mechanism requires multi-head supervision")
    if enabled:
        strength=float(os.environ.get("MECHANISM_STRENGTH","0.25"))
        if not math.isfinite(strength) or not 0<strength<=1:
            raise ValueError("MECHANISM_STRENGTH must be in (0,1]")
        args.mechanism_strength=strength
    print("MECHANISM",args.mechanism_name,enabled,getattr(args,"mechanism_strength",None),flush=True)
