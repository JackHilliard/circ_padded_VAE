"""Replay the control encoder's GroupNorm stats / attention update inside the circular encoder."""
import copy, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from circular_padding import make_lr_circular

stock = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").eval()
ctrl = copy.deepcopy(stock).cuda(); make_lr_circular(ctrl, "constant")
circ = copy.deepcopy(stock).cuda(); make_lr_circular(circ)
W = 1536; MID = slice(W // 4, 3 * W // 4)


def gn_stats(x, g):
    v = x.reshape(x.shape[0], g, -1)
    return v.mean(-1), v.var(-1, unbiased=False)


def gn_apply(m, x, mean, var):
    b, c = x.shape[:2]
    shape = (b, m.num_groups, c // m.num_groups) + x.shape[2:]
    v = x.reshape(shape)
    dims = (b, m.num_groups) + (1,) * (v.dim() - 2)
    v = (v - mean.view(dims)) / (var.view(dims) + m.eps).sqrt()
    w = (1, c) + (1,) * (x.dim() - 2)
    return v.reshape(x.shape) * m.weight.view(w) + m.bias.view(w)


def capture(x):
    gn, attn, hs = {}, {}, []
    for n, m in ctrl.encoder.named_modules():
        if isinstance(m, nn.GroupNorm):
            hs.append(m.register_forward_pre_hook(lambda mod, a, n=n: gn.__setitem__(n, gn_stats(a[0], mod.num_groups))))
        elif type(m).__name__ == "Attention":
            hs.append(m.register_forward_hook(lambda mod, a, o, n=n: attn.__setitem__(n, o - a[0])))
    z = ctrl.encoder(x)
    for h in hs: h.remove()
    return gn, attn


@torch.no_grad()
def run(x, freeze_gn=False, freeze_attn=False):
    gn, attn = capture(x); torch.cuda.empty_cache()
    hs = []
    for n, m in circ.encoder.named_modules():
        if freeze_gn and isinstance(m, nn.GroupNorm):
            hs.append(m.register_forward_hook(lambda mod, a, o, n=n: gn_apply(mod, a[0], *gn[n])))
        elif freeze_attn and type(m).__name__ == "Attention":
            hs.append(m.register_forward_hook(lambda mod, a, o, n=n: a[0] + attn[n]))
    z = circ.encode(x).latent_dist.mode()
    for h in hs: h.remove()
    torch.cuda.empty_cache()
    return circ.decode(z).sample.clamp(-1, 1).cpu()


names = ["fireplace", "balcony", "hotel_room", "green_sanctuary", "wooden_studio_07", "clarens_midday"]
res = {k: [] for k in ["circular", "freeze_groupnorm", "freeze_attention", "freeze_both", "control"]}
for n in names:
    a = np.asarray(Image.open(f"data/panos_1536/{n}.png").convert("RGB"), dtype=np.float32) / 127.5 - 1
    x = torch.from_numpy(a).permute(2, 0, 1)[None]; g = x.cuda()
    with torch.no_grad():
        z = ctrl.encode(g).latent_dist.mode(); torch.cuda.empty_cache()
        c = ctrl.decode(z).sample.clamp(-1, 1).cpu(); torch.cuda.empty_cache()
    outs = dict(circular=run(g), freeze_groupnorm=run(g, freeze_gn=True), freeze_attention=run(g, freeze_attn=True),
                freeze_both=run(g, True, True), control=c)
    for k, r in outs.items():
        e = (r - x).abs().mean((0, 1, 2)) / 2
        res[k].append([e[:16].add(e[-16:]).mean().item() / 2, e[MID].mean().item()])
    print(n, flush=True)
print("<16px L1, interior L1, interior change vs control")
base = np.mean(res["control"], 0)[1]
for k, v in res.items():
    m = np.mean(v, 0); print(f"{k:18s} {m[0]:.5f} {m[1]:.5f} {100 * (m[1] / base - 1):+.2f}%")
