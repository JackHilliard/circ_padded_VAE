"""Sanity checks: padding coverage, shift equivariance, and GPU memory per resolution."""
import copy, sys, os
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from diffusers.models.downsampling import Downsample2D
from circular_padding import make_lr_circular

vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").cuda().eval()
print("params(M):", sum(p.numel() for p in vae.parameters()) / 1e6, "dtype:", next(vae.parameters()).dtype)
print("Downsample2D:", [(m.padding, m.use_conv) for m in vae.modules() if isinstance(m, Downsample2D)])
convs = [m for m in vae.modules() if isinstance(m, nn.Conv2d)]
print("convs total:", len(convs), "padded:", sum(m.padding != (0, 0) for m in convs), "kernels:", {m.kernel_size for m in convs})

circ = copy.deepcopy(vae)
print("changed:", make_lr_circular(circ))
print("left with builtin padding:", sum(m.padding != (0, 0) for m in circ.modules() if isinstance(m, nn.Conv2d)))
print("weights identical:", all(torch.equal(a, b) for a, b in zip(vae.parameters(), circ.parameters())))

@torch.no_grad()
def rec(m, x):
    return m.decode(m.encode(x).latent_dist.mode()).sample

torch.manual_seed(0)
x = (torch.randn(1, 3, 64, 256).cuda()).clamp(-1, 1)
x = torch.nn.functional.interpolate(x, size=(256, 512), mode="bilinear").clamp(-1, 1)
for name, m in [("constant", vae), ("circular", circ)]:
    a = torch.roll(rec(m, x), 128, -1)
    b = rec(m, torch.roll(x, 128, -1))
    print(f"{name}: equivariance error, roll by 128px: max={(a-b).abs().max():.5f} mean={(a-b).abs().mean():.6f}")

for w in [1024, 1536, 2048]:
    for dt in [torch.float32]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            rec(circ, torch.zeros(1, 3, w // 2, w).cuda())
            print(w, "ok, peak GB", torch.cuda.max_memory_allocated() / 2**30)
        except torch.OutOfMemoryError:
            print(w, "OOM")
