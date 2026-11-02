"""Check that the interior shift is a CUDA numeric artifact, and ablate encoder vs decoder."""
import copy, os, sys
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from circular_padding import make_lr_circular

stock = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").eval()
ctrl = copy.deepcopy(stock); make_lr_circular(ctrl, "constant")
circ = copy.deepcopy(stock); make_lr_circular(circ)
W = 1536; MID = slice(W // 4, 3 * W // 4)


def load(n):
    a = np.asarray(Image.open(f"data/panos_1536/{n}.png").convert("RGB"), dtype=np.float32) / 127.5 - 1
    return torch.from_numpy(a).permute(2, 0, 1)[None]


@torch.no_grad()
def rec(enc, dec, x):
    z = enc.encode(x).latent_dist.mode()
    if x.is_cuda: torch.cuda.empty_cache()
    out = dec.decode(z).sample.clamp(-1, 1).cpu()
    if x.is_cuda: torch.cuda.empty_cache()
    return out


def bands(r, x):
    e = (r - x).abs().mean((0, 1, 2)) / 2
    return e[:16].add(e[-16:]).mean().item() / 2, e[MID].mean().item()


names = ["fireplace", "balcony", "hotel_room", "green_sanctuary", "wooden_studio_07", "clarens_midday"]
for m in (stock, ctrl, circ): m.cuda()
pairs = dict(stock=(stock, stock), control=(ctrl, ctrl), circular=(circ, circ), enc_only=(circ, ctrl), dec_only=(ctrl, circ))
res = {k: [] for k in pairs}
for n in names:
    x = load(n)
    for k, (e, d) in pairs.items():
        res[k].append(bands(rec(e, d, x.cuda()), x))
print("GPU, 6 panos: <16px L1, interior L1")
for k, v in res.items():
    print(f"  {k:9s} {np.mean(v, 0)}")

for m in (stock, ctrl, circ): m.cpu()
torch.cuda.empty_cache()
print("CPU, 2 panos: stock, control, circular (<16px, interior)")
for n in names[:2]:
    x = load(n)
    out = {k: rec(m, m, x) for k, m in dict(stock=stock, control=ctrl, circular=circ).items()}
    print(" ", n, "stock==control max", (out["stock"] - out["control"]).abs().max().item(), {k: bands(v, x) for k, v in out.items()}, flush=True)
