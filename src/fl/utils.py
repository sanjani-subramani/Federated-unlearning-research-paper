import random
import numpy as np
import torch


def seed_everything(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def _float_items(sd):
    return {k: v for k, v in sd.items() if v.is_floating_point()}


def compute_model_diff(old, new):
    """new - old for every floating-point entry of two state dicts (or modules)."""
    old = old.state_dict() if hasattr(old, "state_dict") else old
    new = new.state_dict() if hasattr(new, "state_dict") else new
    return {k: (new[k].detach().cpu() - old[k].detach().cpu()) for k in _float_items(old)}


def apply_model_diff(base, diff, scale: float = 1.0):
    """Return a new state dict = base + scale * diff (non-float entries copied from base)."""
    base = base.state_dict() if hasattr(base, "state_dict") else base
    out = {}
    for k, v in base.items():
        out[k] = (v.detach().cpu() + scale * diff[k]) if k in diff else v.detach().cpu().clone()
    return out


def flatten_params(sd):
    """Flatten the floating-point entries of a state dict into one vector; also return the layout."""
    sd = sd.state_dict() if hasattr(sd, "state_dict") else sd
    items = _float_items(sd)
    layout = [(k, v.shape) for k, v in items.items()]
    vec = torch.cat([v.detach().cpu().reshape(-1) for v in items.values()]) if items else torch.zeros(0)
    return vec, layout


def unflatten_params(vec, layout):
    out, i = {}, 0
    for k, shape in layout:
        n = int(np.prod(shape)); out[k] = vec[i:i + n].reshape(shape).clone(); i += n
    return out
