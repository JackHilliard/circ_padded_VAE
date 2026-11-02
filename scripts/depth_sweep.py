"""Keep circular padding only at the shallowest depths, for separate encoder and decoder cuts.

keep=4 wraps every depth, keep=1 only full resolution, keep=0 none.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from flux2_circular_vae import _WrapPad, apply_circular_padding
from projection import zenith_view
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--panos", default="data/panos_1536")
ap.add_argument("--out", default="results/depth/dev.json")
ap.add_argument("--cells", help="encoder,decoder pairs such as 4,4;3,4")
a = ap.parse_args()
H, W = 768, 1536


class TogglePad(_WrapPad):
    wrap = True

    def __call__(self, _module, args):
        x = F.pad(args[0], (self.left, self.right, 0, 0), mode="circular" if self.wrap else "constant")
        return (F.pad(x, (0, 0, self.top, self.bottom), mode="constant", value=0),)


vae = apply_circular_padding(AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").cuda().eval())
hooks = {"encoder": [], "decoder": []}
seen = {}
for part in hooks:
    for name, m in getattr(vae, part).named_modules():
        if isinstance(m, nn.Conv2d):
            for k, h in list(m._forward_pre_hooks.items()):
                if type(h) is _WrapPad:
                    t = TogglePad(h.left, h.right, h.top, h.bottom, h.original_padding)
                    m._forward_pre_hooks[k] = t
                    hooks[part].append(t)
                    m.register_forward_pre_hook(lambda _m, args, t=t: seen.__setitem__(id(t), args[0].shape[-1] - t.left - t.right))

with torch.no_grad():
    vae.decode(vae.encode(torch.zeros(1, 3, 64, 128).cuda()).latent_dist.mode())
depth = {id(t): {128: 0, 64: 1, 32: 2, 16: 3}[seen[id(t)]] for ts in hooks.values() for t in ts}
for part, ts in hooks.items():
    print(part, {f"1/{2 ** d}": sum(depth[id(t)] == d for t in ts) for d in range(4)})


def set_keep(part, keep):
    """keep is a count of shallow depths, or a 4-character mask such as 1101 for 1/1 to 1/8."""
    mask = keep if isinstance(keep, str) else "1" * keep + "0" * (4 - keep)
    for t in hooks[part]:
        t.wrap = mask[depth[id(t)]] == "1"


lat = np.pi / 2 - (np.arange(H) + .5) / H * np.pi; lat_w = np.cos(lat)[:, None]
dist = np.minimum(np.arange(W), W - 1 - np.arange(W))
names = sorted(p.stem for p in Path(a.panos).glob("*.png"))
parse = lambda v: v if len(v) == 4 else int(v)
cells = [tuple(map(parse, c.split(","))) for c in a.cells.split(";")] if a.cells else [(e, d) for e in range(5) for d in range(5)]
rows = {f"{e},{d}": [] for e, d in cells}
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)

for i, n in enumerate(names):
    img = np.asarray(Image.open(Path(a.panos) / f"{n}.png").convert("RGB"), dtype=np.float32) / 255
    x = torch.from_numpy(img).permute(2, 0, 1)[None].cuda() * 2 - 1
    target = zenith_view(img * 255, 488) / 255
    zs = {}
    with torch.no_grad():
        for e in sorted({c[0] for c in cells}, key=str):
            set_keep("encoder", e)
            zs[e] = vae.encode(x).latent_dist.mode(); torch.cuda.empty_cache()
        for e, d in cells:
            set_keep("decoder", d)
            r = vae.decode(zs[e]).sample.clamp(-1, 1); torch.cuda.empty_cache()
            r = ((r[0] + 1) / 2).permute(1, 2, 0).float().cpu().numpy()
            s = np.abs(r - img).mean(2)
            rows[f"{e},{d}"].append(dict(edge8=float(s[:, dist < 8].mean()), edge16=float(s[:, dist < 16].mean()), middle=float(s[:, W // 4:3 * W // 4].mean()),
                                         sphere=float((s * lat_w).sum() / (lat_w.sum() * W)), seam=float(np.abs(r[:, 0] - r[:, -1]).mean()),
                                         top_view=float(np.abs(zenith_view(r * 255, 488) / 255 - target).mean())))
    print(i + 1, n, flush=True)
    out.write_text(json.dumps(dict(names=names[:i + 1], rows=rows)))
