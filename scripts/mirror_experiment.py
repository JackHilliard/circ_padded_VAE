"""Flipped mirror top/bottom padding with no half-width shift, scored like pole_experiment."""
import copy, json, os, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from padding_variants import MirrorPad, apply_circular_padding, encode_with_replay, make_mirror
from projection import zenith_view

R = Path("results/pole")
H, W = 768, 1536
lat_w = np.cos((np.arange(H) + .5) / H * np.pi - np.pi / 2)[:, None]
regions = dict(top16=(slice(0, 16), slice(None)), top_quarter=(slice(0, H // 4), slice(None)), bottom_quarter=(slice(-H // 4, None), slice(None)),
               side16=None, equator=(slice(H // 4, 3 * H // 4), slice(W // 4, 3 * W // 4)))
saved = json.loads((R / "metrics.json").read_text())
names = saved["names"]; scores = dict(saved["scores"]); variants = ["circular_check", "mirror", "mirror_gn"]
keys = list(regions) + ["sphere_weighted", "top_view", "seam_gap", "pole_ring"]
for v in variants:
    scores[v] = {k: [] for k in keys}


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


x = torch.arange(12.).reshape(1, 1, 3, 4)
assert torch.equal(MirrorPad(0, 0, 1, 1, (0, 0))(None, (x,))[0][:, :, 0], x[:, :, 0].flip(-1)), "padding 1 should reverse the edge row"
print("padding 1 pad is the edge row reversed left to right")

stock = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").cuda().eval()
circ = apply_circular_padding(copy.deepcopy(stock))
mirror = make_mirror(copy.deepcopy(stock))


@torch.no_grad()
def dec(m, z):
    out = m.decode(z).sample.clamp(-1, 1); torch.cuda.empty_cache()
    return ((out[0] + 1) / 2).permute(1, 2, 0).float().cpu().numpy()


for i, n in enumerate(names):
    img = np.asarray(Image.open(f"data/panos_1536/{n}.png").convert("RGB"), dtype=np.float32) / 255
    x = torch.from_numpy(img).permute(2, 0, 1)[None].cuda() * 2 - 1
    with torch.no_grad():
        zc, zm = circ.encode(x).latent_dist.mode(), mirror.encode(x).latent_dist.mode()
    torch.cuda.empty_cache()
    zg = encode_with_replay(stock, mirror, x)
    recs = dict(circular_check=dec(circ, zc), mirror=dec(mirror, zm), mirror_gn=dec(mirror, zg))
    for v, r in recs.items():
        score(v, r, img)
    np.save(R / "recon" / f"{n}_mirror.npy", (recs["mirror"] * 255 + .5).astype(np.uint8))
    print(i + 1, n, flush=True)

drift = max(abs(a - b) for k in keys for a, b in zip(scores["circular"][k], scores["circular_check"][k]))
print("max score change from re-running circular:", drift)
del scores["circular_check"]
rng = np.random.default_rng(0)
def paired(c, k):
    c, k = np.array(c), np.array(k)
    idx = rng.integers(0, len(c), (10000, len(c)))
    p = 100 * (k[idx].mean(1) / c[idx].mean(1) - 1)
    return dict(value=float(k.mean()), pct=float(100 * (k.mean() / c.mean() - 1)), ci=[float(v) for v in np.percentile(p, [2.5, 97.5])], improved=int((k < c).sum()))

out = dict(names=names, means={v: {k: float(np.mean(scores[v][k])) for k in keys} for v in scores if v != "input"},
           input=dict(pole_ring=float(np.mean(scores["input"]["pole_ring"]))))
for base in ["constant", "circular", "pole"]:
    out[f"mirror_vs_{base}"] = {k: paired(scores[base][k], scores["mirror"][k]) for k in keys}
out["mirror_gn_vs_circular_gn"] = {k: paired(scores["circular_gn"][k], scores["mirror_gn"][k]) for k in keys}
(R / "mirror_metrics.json").write_text(json.dumps(out, indent=1))
for v, m in out["means"].items():
    print(f"{v:12s}", {k: round(x, 5) for k, x in m.items()})
for g in ["mirror_vs_constant", "mirror_vs_circular", "mirror_vs_pole", "mirror_gn_vs_circular_gn"]:
    print(g, {k: f"{m['pct']:+.1f}% [{m['ci'][0]:+.1f},{m['ci'][1]:+.1f}] {m['improved']}/30" for k, m in out[g].items()})
