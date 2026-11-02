"""Swap a diffusers VAE to horizontal-only circular padding, with no weight changes."""
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.downsampling import Downsample2D


def _lr_circular_hook(pad, mode):
    left, right, top, bottom = pad

    def hook(_module, args):
        x = F.pad(args[0], (left, right, 0, 0), mode=mode)
        x = F.pad(x, (0, 0, top, bottom), mode="constant", value=0)
        return (x,)

    return hook


def make_lr_circular(model, horizontal_mode="circular"):
    """Wrap left/right, keep zero padding top/bottom. Returns the number of convs changed.

    horizontal_mode="constant" keeps the hook path but zero pads, as a control.
    """
    n = 0
    # Downsample2D with padding=0 zero-pads right/bottom by hand, before its conv.
    # Conv2d's padding_mode never sees that pad, so disable it and pad in the hook.
    for m in model.modules():
        if isinstance(m, Downsample2D) and m.padding == 0 and m.use_conv:
            m.padding = None
            m.conv.register_forward_pre_hook(_lr_circular_hook((0, 1, 0, 1), horizontal_mode))
            n += 1
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.padding != (0, 0):
            px, py = m.padding[1], m.padding[0]
            m.padding = (0, 0)
            m.register_forward_pre_hook(_lr_circular_hook((px, px, py, py), horizontal_mode))
            n += 1
    return n
