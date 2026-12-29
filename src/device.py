"""Device handling. Data and stored client updates stay on the CPU; models live on the selected device and
every forward pass moves its inputs (and the labels compared with its outputs) there. All moves are no-ops on CPU.
The device is chosen once (runner flag --gpu); torch's default device is deliberately left at CPU so that data
loading, random generators, numpy conversions and checkpoints behave the same in both modes."""
import torch

_DEVICE = torch.device("cpu")


def set_device(device):
    global _DEVICE
    _DEVICE = torch.device(device)


def get_device():
    return _DEVICE


def device_of(module):
    """Device of a module's parameters (the selected device if it has none)."""
    p = next(module.parameters(), None)
    return p.device if p is not None else _DEVICE


def to_device(module, *tensors):
    """Move tensors to the module's device; returns one tensor, or a tuple for several."""
    d = device_of(module)
    out = tuple(t.to(d) for t in tensors)
    return out[0] if len(out) == 1 else out
