# Integrating circular padding with the Flux.2 VAE

Instructions for a coding agent or developer adding this to an existing project.

## What this does

`flux2_circular_vae.py` makes the Flux.2 VAE wrap its convolution padding left/right, so a 360
equirectangular panorama reconstructs without a seam at its left/right edge. Top and bottom stay
zero padded. Weights do not change, so use the normal checkpoint with no finetuning.

Measured on 30 panoramas at 1536 x 768, stock vs patched, encoding and decoding:

- Left/right seam gap: 0.0270 to 0.0192, against 0.0195 in the input.
- MSE within 8 px of the edge: -11.6%. L1: -6.6%.
- L1 in the middle half of the image: +1.1%, a small cost that comes from GroupNorm.

## Steps

1. Copy `flux2_circular_vae.py` into the project's source tree. It is the only file needed.
   Requires `torch` and a `diffusers` version with `AutoencoderKLFlux2`.
2. Find where the VAE is created. Search for `AutoencoderKLFlux2`, `Flux2Pipeline`,
   `Flux2KleinPipeline`, `from_pretrained`, and `.vae`.
3. Pick the pattern below from what the project processes.
4. Search for `enable_tiling`, `vae.tiled`, and any manual tiling. Disable them on panorama paths.
5. Re-encode any cached panorama latents made by a stock encoder.
6. Add `verify_circular_padding(vae)` once at startup or in a test.

## Patterns

Every image through this VAE is a full 360 panorama:

```python
from flux2_circular_vae import apply_circular_padding, verify_circular_padding

vae = AutoencoderKLFlux2.from_pretrained(repo, subfolder="vae")
apply_circular_padding(vae)           # or apply_circular_padding(pipe.vae)
verify_circular_padding(vae)          # small forward pass, raises if the output does not wrap
```

The same VAE also handles normal images:

```python
from flux2_circular_vae import circular_padding

with circular_padding(vae):
    latents = vae.encode(panorama).latent_dist.mode()
    panorama_out = vae.decode(latents).sample
```

Undo a permanent patch with `remove_circular_padding(vae)`. Output then matches stock exactly.
`diffusers` scaling and batch norm around the VAE, and latent patchifying, need no changes.

Command line check, 2:1 image with width divisible by 8:

```bash
python flux2_circular_vae.py input.png output.png
```

## Rules

| Rule | Why |
|---|---|
| Only patch for images spanning a full 360 degrees | Wrapping joins the left and right edges, which is wrong for normal images and crops |
| Patch encoder and decoder together | One side only raises edge L1 from 0.016 to about 0.027. `apply_circular_padding` always does both |
| Do not mix stock latents with a patched decoder | Same mismatch. Re-encode cached latents |
| Keep tiling off | Tiles would wrap onto themselves. Patched VAEs raise an error |
| Do not use `Conv2d(padding_mode="circular")` | It wraps vertically too and misses the downsamplers' manual `F.pad` |
| Keep image width divisible by 8 | Needed for clean wrapping on the latent grid |

Memory on the untiled VAE in float32: about 3.2 GB at 1024 x 512 and 6.3 GB at 1536 x 768.
2048 x 1024 ran out of memory on 8 GB. Mid-block attention grows quickly with size.

## How it works

This table is enough to reimplement the patch if a project cannot use the file.

| Layers | Stock padding | Patched |
|---|---|---|
| 55 standard 3x3 `Conv2d` | 1 on each side, zeros | Left/right 1 wrapped column, top/bottom 1 zero row |
| 3 `Downsample2D` | Manual `F.pad(x, (0, 1, 0, 1))`, zeros | Right 1 wrapped column, bottom 1 zero row |
| 1x1 convs, GroupNorm, attention | None | Unchanged |

Padding is set to `(0, 0)` on each conv and applied in a forward pre-hook. On `Downsample2D`,
`padding` becomes `None` to skip its `F.pad`. The amount of padding never changes.

## Compatibility

Tested with diffusers 0.42.0.dev0 and torch 2.6.0 on the VAE alone:

- `copy.deepcopy`, and `state_dict` saving, which stays unchanged.
- float16, and sequential CPU offload through accelerate, patched before or after offload.
- Gradients through the patched VAE.

Not tested:

- A full `Flux2KleinPipeline` run. Generated panoramas are unmeasured, and this patch does not
  make the denoiser aware of the wraparound.
- `torch.compile`, or `torch.jit` tracing.
- Other diffusers VAEs. They may work, but `verify_circular_padding` must pass first.

The BFL reference code and ComfyUI have their own VAE classes. `apply_circular_padding` raises
`ValueError` on a stride-2 conv with no padding outside `Downsample2D`, because a manual `F.pad`
there cannot be reached. Port the table above by hand for those.

## Confirm the integration

```bash
python test_flux2_circular_vae.py
```

Inside the project, check that these hold:

- `is_circular_padding_applied(vae)` is true on panorama paths and false on normal image paths.
- `verify_circular_padding(vae)` returns less than 0.05. Stock scores about 0.5.
- A reconstructed panorama, rolled by half its width, has no vertical step at its centre.
