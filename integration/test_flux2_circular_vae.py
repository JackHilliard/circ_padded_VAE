"""Tests for flux2_circular_vae. Run: python test_flux2_circular_vae.py [panorama.png saved_recon.npy]"""
import copy, os, sys
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from flux2_circular_vae import (apply_circular_padding, circular_padding, is_circular_padding_applied,
                                remove_circular_padding, verify_circular_padding)

CACHE = os.environ.get("VAE_CACHE_DIR")
stock = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir=CACHE).eval()
torch.manual_seed(0)
x = torch.nn.functional.interpolate(torch.randn(1, 3, 16, 32), size=(128, 256), mode="bilinear").clamp(-1, 1)


@torch.no_grad()
def rec(vae, image=x):
    param = next(vae.parameters())
    if param.device.type != "meta":  # accelerate offload moves inputs itself
        image = image.to(param.device, param.dtype)
    return vae.decode(vae.encode(image).latent_dist.mode()).sample


reference = rec(stock)
patched = apply_circular_padding(copy.deepcopy(stock))
assert is_circular_padding_applied(patched)
assert sum(m.padding == (0, 0) and bool(m._forward_pre_hooks) for m in patched.modules() if isinstance(m, nn.Conv2d)) == 58
assert not any(m.padding != (0, 0) for m in patched.modules() if isinstance(m, nn.Conv2d))
print("58 convs patched, none keep built-in padding")

assert all(torch.equal(a, b) for a, b in zip(stock.state_dict().values(), patched.state_dict().values()))
assert list(stock.state_dict()) == list(patched.state_dict())
print("state_dict unchanged")

once = rec(patched); apply_circular_padding(patched)
assert torch.equal(once, rec(patched)); print("apply twice is a no-op")

clone = copy.deepcopy(patched)
assert torch.equal(once, rec(clone))
remove_circular_padding(clone)
assert torch.equal(reference, rec(clone)) and is_circular_padding_applied(patched)
print("deepcopy keeps the patch, and removing it from the copy leaves the original patched")

remove_circular_padding(patched)
assert torch.equal(reference, rec(patched)) and not is_circular_padding_applied(patched)
print("remove restores stock output exactly")

with circular_padding(patched):
    assert is_circular_padding_applied(patched) and torch.equal(once, rec(patched))
assert not is_circular_padding_applied(patched)
apply_circular_padding(patched)
with circular_padding(patched):
    pass
assert is_circular_padding_applied(patched); print("context manager restores the previous state")

try:
    verify_circular_padding(stock); raise SystemExit("stock VAE should fail verify")
except AssertionError as e:
    print("verify rejects stock:", e)
print("verify accepts patched, max error", verify_circular_padding(patched))

patched.enable_tiling()
try:
    rec(patched); raise SystemExit("tiling should raise")
except RuntimeError as e:
    print("tiling refused:", e)
patched.disable_tiling()

weight = next(patched.encoder.parameters())
image = x.clone().requires_grad_(True)
patched.zero_grad(); patched.decode(patched.encode(image).latent_dist.mode()).sample.mean().backward()
assert image.grad is not None and weight.grad is not None; print("gradients flow to input and encoder weights")

class Custom(nn.Module):
    def __init__(self):
        super().__init__(); self.conv = nn.Conv2d(3, 3, 3, stride=2, padding=0)
try:
    apply_circular_padding(Custom()); raise SystemExit("unknown downsampler should raise")
except ValueError as e:
    print("unknown downsampler refused:", str(e)[:70])

if torch.cuda.is_available():
    half = copy.deepcopy(patched).cuda().half()
    print("float16 verify, max error", verify_circular_padding(half)); del half; torch.cuda.empty_cache()
    from accelerate import cpu_offload
    off = cpu_offload(copy.deepcopy(patched), "cuda:0")
    e = (rec(off) .cpu() - once).abs().max().item()
    assert e < 0.05, e; print("sequential CPU offload keeps the patch, max diff", e)
    apply_after = cpu_offload(copy.deepcopy(stock), "cuda:0"); apply_circular_padding(apply_after)
    e = (rec(apply_after).cpu() - once).abs().max().item()
    assert e < 0.05, e; print("patching after offload works, max diff", e)
    del off, apply_after; torch.cuda.empty_cache()

    if len(sys.argv) == 3:
        from PIL import Image
        a = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype=np.float32) / 127.5 - 1
        big = torch.from_numpy(a).permute(2, 0, 1)[None]
        out = rec(patched.cuda(), big).clamp(-1, 1)[0].permute(1, 2, 0).cpu().numpy()
        d = np.abs((out + 1) / 2 * 255 + 0.5 - np.load(sys.argv[2])).max()
        print("matches the experiment's saved output, max diff in 0-255 levels:", d)
        assert d <= 2
print("ALL PASSED")
