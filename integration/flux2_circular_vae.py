"""Left/right circular padding for the Flux.2 VAE, for 360 equirectangular panoramas.

Copy this one file into a project. It needs torch and a diffusers version that has
AutoencoderKLFlux2. Weights are not changed, so no finetuning or new checkpoint is needed.

    from flux2_circular_vae import apply_circular_padding
    apply_circular_padding(pipe.vae)   # patches in place, encoder and decoder

    with circular_padding(pipe.vae):   # or only for part of the code
        latents = pipe.vae.encode(panorama).latent_dist.mode()

Rules (see INTEGRATION.md):
  * Every image passing through a patched VAE must span a full 360 degrees horizontally.
  * Encode and decode must both be patched. Patching one side nearly doubles edge error.
  * Tiling must stay off, because each tile would wrap onto itself. Patched VAEs raise if it is on.

Command line, reconstructs one panorama:
    python flux2_circular_vae.py input.png output.png
"""
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.downsampling import Downsample2D

__all__ = ["apply_circular_padding", "remove_circular_padding", "is_circular_padding_applied",
           "circular_padding", "verify_circular_padding"]


class _WrapPad:
    """Forward pre-hook: pad a conv input, wrapping left/right and zero padding top/bottom.

    The padding amounts are exactly what the constant padding used. A hook is used rather than a
    Conv2d subclass because accelerate's offload wrappers bypass a changed class.
    """

    def __init__(self, left, right, top, bottom, original_padding):
        self.left, self.right, self.top, self.bottom = left, right, top, bottom
        self.original_padding = original_padding

    def __call__(self, _module, args):
        x = F.pad(args[0], (self.left, self.right, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, self.top, self.bottom), mode="constant", value=0)
        return (x,)


class _TilingGuard:
    """Forward pre-hook on the encoder and decoder: refuse to run while tiling is enabled."""

    def __init__(self, vae):
        self.vae = vae

    def __call__(self, _module, _args):
        if getattr(self.vae, "use_tiling", False):
            raise RuntimeError("Circular padding cannot be used with VAE tiling: call vae.disable_tiling().")


def _own_hooks(module, kind):
    return [key for key, hook in module._forward_pre_hooks.items() if isinstance(hook, kind)]


def is_circular_padding_applied(vae):
    return any(_own_hooks(m, _WrapPad) for m in vae.modules())


def _check_supported(vae):
    """Raise rather than silently leave zero padding in an architecture this file does not know."""
    if any(isinstance(m, nn.Conv3d) for m in vae.modules()):
        raise ValueError("Conv3d found: this patch only handles 2D image VAEs.")
    handled = {id(m.conv) for m in vae.modules() if isinstance(m, Downsample2D)}
    for name, m in vae.named_modules():
        if isinstance(m, nn.Conv2d):
            if isinstance(m.padding, str) or m.padding_mode != "zeros":
                raise ValueError(f"{name}: unsupported padding {m.padding!r} / {m.padding_mode!r}.")
            if m.padding == (0, 0) and max(m.stride) > 1 and id(m) not in handled:
                raise ValueError(
                    f"{name}: stride {m.stride} without padding, outside diffusers Downsample2D. This usually "
                    "means a manual F.pad in a custom Downsample, which this patch cannot reach. Use the "
                    "diffusers AutoencoderKLFlux2, or replace that F.pad by hand."
                )


def apply_circular_padding(vae):
    """Patch a VAE in place and return it. Safe to call twice."""
    if is_circular_padding_applied(vae):
        return vae
    _check_supported(vae)
    if getattr(vae, "use_tiling", False):
        raise ValueError("Circular padding cannot be used with VAE tiling: call vae.disable_tiling() first.")

    # Downsample2D with padding=0 zero pads right/bottom by hand before its conv, out of reach of
    # Conv2d.padding_mode. Setting padding to None skips that F.pad, and the hook takes over.
    for m in vae.modules():
        if isinstance(m, Downsample2D) and m.use_conv and m.padding == 0:
            m.padding = None
            m.conv.register_forward_pre_hook(_WrapPad(0, 1, 0, 1, (0, 0)))

    for m in vae.modules():
        if isinstance(m, nn.Conv2d) and m.padding != (0, 0):
            pad_y, pad_x = m.padding
            original, m.padding = m.padding, (0, 0)
            m.register_forward_pre_hook(_WrapPad(pad_x, pad_x, pad_y, pad_y, original))

    for part in (vae.encoder, vae.decoder):
        part.register_forward_pre_hook(_TilingGuard(vae))
    return vae


def remove_circular_padding(vae):
    """Undo apply_circular_padding in place and return the VAE."""
    for m in vae.modules():
        for key in _own_hooks(m, _WrapPad):
            m.padding = m._forward_pre_hooks.pop(key).original_padding
        for key in _own_hooks(m, _TilingGuard):
            del m._forward_pre_hooks[key]
        if isinstance(m, Downsample2D) and m.padding is None:
            m.padding = 0
    return vae


@contextmanager
def circular_padding(vae):
    """Patch for the duration of a with-block, then restore the VAE's previous state."""
    was_applied = is_circular_padding_applied(vae)
    apply_circular_padding(vae)
    try:
        yield vae
    finally:
        if not was_applied:
            remove_circular_padding(vae)


@torch.no_grad()
def verify_circular_padding(vae, height=64, width=128, shift=64, tolerance=0.05):
    """Check true wraparound: rolling the input must roll the output. Returns the maximum error.

    A stock VAE scores about 0.5 here, a patched VAE far below tolerance. shift must be a multiple
    of 8 to stay on the latent grid. Raises AssertionError on failure.
    """
    param = next(vae.parameters())
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(1, 3, height // 8, width // 8, generator=generator)
    x = F.interpolate(noise, size=(height, width), mode="bilinear").clamp(-1, 1).to(param.device, param.dtype)

    def reconstruct(image):
        return vae.decode(vae.encode(image).latent_dist.mode()).sample

    error = (torch.roll(reconstruct(x), shift, -1) - reconstruct(torch.roll(x, shift, -1))).abs().max().item()
    assert error < tolerance, f"Output does not wrap: max error {error:.4f} >= {tolerance}"
    return error


def _main():
    import argparse
    import numpy as np
    from diffusers import AutoencoderKLFlux2
    from PIL import Image

    parser = argparse.ArgumentParser(description="Reconstruct a 360 equirectangular panorama.")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--repo", default="black-forest-labs/FLUX.2-klein-4B")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    array = np.asarray(Image.open(args.input).convert("RGB"), dtype=np.float32) / 127.5 - 1
    height, width = array.shape[:2]
    if width != 2 * height or width % 8:
        raise SystemExit(f"Expected a 2:1 panorama with width divisible by 8, got {width} x {height}.")

    vae = AutoencoderKLFlux2.from_pretrained(args.repo, subfolder="vae").to(args.device).eval()
    apply_circular_padding(vae)
    x = torch.from_numpy(array).permute(2, 0, 1)[None].to(args.device)
    with torch.no_grad():
        output = vae.decode(vae.encode(x).latent_dist.mode()).sample.clamp(-1, 1)
    pixels = ((output[0] + 1) * 127.5 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(args.output)


if __name__ == "__main__":
    _main()
