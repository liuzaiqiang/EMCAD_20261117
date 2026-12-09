"""Runtime optimizer/scheduler options; no model construction or forward changes."""
import torch


def add_optimizer_options(parser, add_scheduler=False):
    parser.add_argument("--optimizer", choices=["adamw", "adam", "sgd"], default="adamw")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--nesterov", type=int, choices=[0, 1], default=0)
    parser.add_argument("--adam_amsgrad", type=int, choices=[0, 1], default=0)
    if add_scheduler:
        parser.add_argument("--scheduler", choices=["constant", "cosine"], default="constant")
        parser.add_argument("--min_lr", type=float, default=1e-6)
        parser.add_argument("--cosine_t_max", type=int, default=None)


def build_optimizer(args, parameters):
    name = getattr(args, "optimizer", "adamw")
    common = {"lr": args.base_lr, "weight_decay": getattr(args, "weight_decay", 0.0001)}
    if name == "sgd":
        return torch.optim.SGD(parameters, momentum=getattr(args, "momentum", 0.9),
                               nesterov=bool(getattr(args, "nesterov", 0)), **common)
    if name not in ("adamw", "adam"):
        raise ValueError("Unsupported optimizer: {}".format(name))
    cls = torch.optim.AdamW if name == "adamw" else torch.optim.Adam
    return cls(parameters, betas=(getattr(args, "adam_beta1", 0.9),
                                 getattr(args, "adam_beta2", 0.999)),
               eps=getattr(args, "adam_eps", 1e-8),
               amsgrad=bool(getattr(args, "adam_amsgrad", 0)), **common)


def build_scheduler(args, optimizer):
    name = getattr(args, "scheduler", "constant")
    if name == "constant":
        return None
    if name != "cosine":
        raise ValueError("Unsupported scheduler: {}".format(name))
    t_max = getattr(args, "cosine_t_max", None)
    t_max = args.max_epochs if t_max is None else t_max
    if t_max <= 0:
        raise ValueError("--cosine_t_max must be positive")
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t_max, eta_min=getattr(args, "min_lr", 1e-6))
