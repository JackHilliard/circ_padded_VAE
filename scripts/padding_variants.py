"""Experimental top/bottom padding variants and encoder GroupNorm replay."""
import os, sys
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration"))
from flux2_circular_vae import _WrapPad, apply_circular_padding


class PolePad(_WrapPad):
    """Wrap left/right, and continue over the pole: row -1 is row 0 half a turn around."""

    def __call__(self, _module, args):
        x = args[0]
        parts = [x]
        half = x.shape[-1] // 2
        if self.top:
            parts.insert(0, torch.roll(x[..., :self.top, :].flip(-2), half, -1))
        if self.bottom:
            parts.append(torch.roll(x[..., -self.bottom:, :].flip(-2), half, -1))
        x = torch.cat(parts, -2)
        return (F.pad(x, (self.left, self.right, 0, 0), mode="circular"),)


class MirrorPad(_WrapPad):
    """Wrap left/right, and flip the edge rows both ways top/bottom, with no half-width shift.

    At padding 1 the vertical flip does nothing, so the pad is the edge row reversed left to right.
    """

    def __call__(self, _module, args):
        x = args[0]
        parts = [x]
        if self.top:
            parts.insert(0, x[..., :self.top, :].flip(-2, -1))
        if self.bottom:
            parts.append(x[..., -self.bottom:, :].flip(-2, -1))
        return (F.pad(torch.cat(parts, -2), (self.left, self.right, 0, 0), mode="circular"),)


class EdgePad(_WrapPad):
    """Choose zero or repeated-edge padding separately for left/right and top/bottom."""
    sides, ends = "constant", "constant"

    def __call__(self, _module, args):
        x = F.pad(args[0], (0, 0, self.top, self.bottom), mode=self.ends)
        return (F.pad(x, (self.left, self.right, 0, 0), mode=self.sides),)


def edge_pad(sides, ends):
    return type("Pad", (EdgePad,), dict(sides=sides, ends=ends))


def _swap_pad(vae, kind):
    apply_circular_padding(vae)
    for m in vae.modules():
        for k, h in list(m._forward_pre_hooks.items()):
            if type(h) is _WrapPad:
                m._forward_pre_hooks[k] = kind(h.left, h.right, h.top, h.bottom, h.original_padding)
    return vae


def make_edge_pad(vae, sides, ends):
    return _swap_pad(vae, edge_pad(sides, ends))


def make_pole(vae):
    return _swap_pad(vae, PolePad)


def make_mirror(vae):
    return _swap_pad(vae, MirrorPad)


def gn_apply(m, x, mean, var):
    b, c = x.shape[:2]
    v = x.reshape((b, m.num_groups, c // m.num_groups) + x.shape[2:])
    dims = (b, m.num_groups) + (1,) * (v.dim() - 2)
    v = (v - mean.view(dims)) / (var.view(dims) + m.eps).sqrt()
    w = (1, c) + (1,) * (x.dim() - 2)
    return v.reshape(x.shape) * m.weight.view(w) + m.bias.view(w)


@torch.no_grad()
def encode_with_replay(stock, model, x):
    stats, hs = {}, []
    for n, m in stock.encoder.named_modules():
        if isinstance(m, nn.GroupNorm):
            def grab(mod, a, n=n):
                v = a[0].reshape(a[0].shape[0], mod.num_groups, -1)
                stats[n] = (v.mean(-1), v.var(-1, unbiased=False))
            hs.append(m.register_forward_pre_hook(grab))
    stock.encoder(x)
    for h in hs: h.remove()
    torch.cuda.empty_cache()
    hs = [m.register_forward_hook(lambda mod, a, o, n=n: gn_apply(mod, a[0], *stats[n]))
          for n, m in model.encoder.named_modules() if isinstance(m, nn.GroupNorm)]
    z = model.encode(x).latent_dist.mode()
    for h in hs: h.remove()
    torch.cuda.empty_cache()
    return z
