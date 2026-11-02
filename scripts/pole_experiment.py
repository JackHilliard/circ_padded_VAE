"""Measure pole-aware padding and encoder GroupNorm replay, and render zenith perspective views."""
import copy, json, os, sys
from math import comb
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration"))
from diffusers import AutoencoderKLFlux2
from flux2_circular_vae import _WrapPad, apply_circular_padding
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from projection import zenith_view
from padding_variants import encode_with_replay, make_pole

R = Path("results/pole"); (R / "recon").mkdir(parents=True, exist_ok=True); (R / "top_view").mkdir(exist_ok=True)
INK, MUTED = "#0b0b0b", "#52514e"


stock = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").cuda().eval()
circ = apply_circular_padding(copy.deepcopy(stock))
pole = make_pole(copy.deepcopy(stock))
names = sorted(p.stem for p in Path("data/panos_1536").glob("*.png"))
variants = ["constant", "circular", "pole", "circular_gn", "pole_gn"]
H, W = 768, 1536
lat_w = np.cos((np.arange(H) + .5) / H * np.pi - np.pi / 2)[:, None]
regions = dict(top16=(slice(0, 16), slice(None)), top_quarter=(slice(0, H // 4), slice(None)), bottom_quarter=(slice(-H // 4, None), slice(None)),
               side16=None, equator=(slice(H // 4, 3 * H // 4), slice(W // 4, 3 * W // 4)))
scores = {v: {k: [] for k in list(regions) + ["sphere_weighted", "top_view", "seam_gap", "pole_ring"]} for v in variants}
scores["input"] = {"pole_ring": [], "seam_gap": []}
views = {}


def score(name, r, img):
    e = np.abs(r - img).mean(2)
    s = scores[name]
    for k, reg in regions.items():
        s[k].append(float((e[:, :16].mean() + e[:, -16:].mean()) / 2 if reg is None else e[reg].mean()))
    s["sphere_weighted"].append(float((e * lat_w).sum() / (lat_w.sum() * W)))
    a, b = zenith_view(r * 255, 488) / 255, zenith_view(img * 255, 488) / 255
    s["top_view"].append(float(np.abs(a - b).mean()))
    s["seam_gap"].append(float(np.abs(r[:, 0] - r[:, -1]).mean()))
    s["pole_ring"].append(float(r[0].std(0).mean()))  # the top row is one point on the sphere


@torch.no_grad()
def dec(m, z):
    out = m.decode(z).sample.clamp(-1, 1); torch.cuda.empty_cache()
    return ((out[0] + 1) / 2).permute(1, 2, 0).float().cpu().numpy()


for i, n in enumerate(names):
    img = np.asarray(Image.open(f"data/panos_1536/{n}.png").convert("RGB"), dtype=np.float32) / 255
    x = torch.from_numpy(img).permute(2, 0, 1)[None].cuda() * 2 - 1
    with torch.no_grad():
        zs = dict(constant=stock.encode(x).latent_dist.mode(), circular=circ.encode(x).latent_dist.mode(), pole=pole.encode(x).latent_dist.mode())
    torch.cuda.empty_cache()
    zs["circular_gn"] = encode_with_replay(stock, circ, x); zs["pole_gn"] = encode_with_replay(stock, pole, x)
    recs = {v: dec(dict(constant=stock, circular=circ, pole=pole, circular_gn=circ, pole_gn=pole)[v], zs[v]) for v in variants}
    for v, r in recs.items():
        score(v, r, img)
        if v in ("circular", "pole"):
            np.save(R / "recon" / f"{n}_{v}.npy", (r * 255 + .5).astype(np.uint8))
    scores["input"]["pole_ring"].append(float(img[0].std(0).mean())); scores["input"]["seam_gap"].append(float(np.abs(img[:, 0] - img[:, -1]).mean()))
    print(i + 1, n, flush=True)
    del zs

rng = np.random.default_rng(0)
def paired(c, k):
    c, k = np.array(c), np.array(k)
    idx = rng.integers(0, len(c), (10000, len(c)))
    p = 100 * (k[idx].mean(1) / c[idx].mean(1) - 1)
    return dict(value=float(k.mean()), pct=float(100 * (k.mean() / c.mean() - 1)), ci=[float(v) for v in np.percentile(p, [2.5, 97.5])], improved=int((k < c).sum()))

metrics = dict(names=names, scores=scores, vs_constant={}, vs_circular={})
for v in variants[1:]:
    metrics["vs_constant"][v] = {k: paired(scores["constant"][k], scores[v][k]) for k in scores[v]}
for v in variants[2:]:
    metrics["vs_circular"][v] = {k: paired(scores["circular"][k], scores[v][k]) for k in scores[v]}
(R / "metrics.json").write_text(json.dumps(metrics, indent=1))
print("means", {v: {k: round(float(np.mean(scores[v][k])), 5) for k in scores[v]} for v in scores})
for group in ["vs_constant", "vs_circular"]:
    print(group)
    for v, d in metrics[group].items():
        print(" ", v, {k: f"{m['pct']:+.1f}% [{m['ci'][0]:+.1f},{m['ci'][1]:+.1f}] {m['improved']}/30" for k, m in d.items()})
