"""Do non-panorama photos also depend on zero padding? Repeated-edge padding on perspective crops."""
import copy, json, os, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from padding_variants import make_edge_pad
from projection import perspective

Image.MAX_IMAGE_PIXELS = None
SIZE, FOV, B = 768, 65, 16
R = Path("results/crops"); R.mkdir(parents=True, exist_ok=True); C = Path("data/crops_768"); C.mkdir(exist_ok=True)
names = json.loads(Path("results/pole/metrics.json").read_text())["names"]
stock = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").cuda().eval()
models = dict(stock=stock, control=make_edge_pad(copy.deepcopy(stock), "constant", "constant"),
              ends=make_edge_pad(copy.deepcopy(stock), "constant", "replicate"),
              sides=make_edge_pad(copy.deepcopy(stock), "replicate", "constant"),
              all=make_edge_pad(copy.deepcopy(stock), "replicate", "replicate"))


@torch.no_grad()
def rec(m, x):
    out = m.decode(m.encode(x).latent_dist.mode()).sample.clamp(-1, 1); torch.cuda.empty_cache()
    return ((out[0] + 1) / 2).permute(1, 2, 0).float().cpu().numpy()


def regions(e):
    return dict(top=e[:B].mean(), bottom=e[-B:].mean(), left=e[:, :B].mean(), right=e[:, -B:].mean(), interior=e[256:512, 256:512].mean())


rows, keep = [], {}
for i, n in enumerate(names):
    with Image.open(f"data/raw/{n}.jpg") as im:
        erp = np.asarray(im.convert("RGB").reduce(2))
    for yaw in (90, 270):
        crop = perspective(erp, SIZE, FOV, yaw) / 255
        img = crop.astype(np.float32)
        Image.fromarray((img * 255 + .5).astype(np.uint8)).save(C / f"{n}_{yaw}.png")
        x = torch.from_numpy(img).permute(2, 0, 1)[None].cuda() * 2 - 1
        rs = {k: rec(m, x) for k, m in models.items()}
        row = dict(name=n, yaw=yaw, top_flat=float(img[0].std(0).mean()), bottom_flat=float(img[-1].std(0).mean()),
                   control_diff=float(np.abs(rs["control"] - rs["stock"]).max()))
        for k, r in rs.items():
            row[k] = {a: float(b) for a, b in regions(np.abs(r - img).mean(2)).items()}
        rows.append(row); keep[f"{n}_{yaw}"] = (img, rs["stock"], rs["ends"])
    print(i + 1, n, flush=True)
(R / "rows.json").write_text(json.dumps(rows))
print("hook control vs stock, worst max diff:", max(r["control_diff"] for r in rows))

rng = np.random.default_rng(0)
by = lambda v, a: np.array([np.mean([r[v][a] for r in rows if r["name"] == n]) for n in names])
def paired(c, k):
    idx = rng.integers(0, len(c), (10000, len(c)))
    p = 100 * (k[idx].mean(1) / c[idx].mean(1) - 1)
    return dict(stock=float(c.mean()), value=float(k.mean()), abs=float((k - c).mean()), pct=float(100 * (k.mean() / c.mean() - 1)),
                ci=[float(v) for v in np.percentile(p, [2.5, 97.5])], improved=int((k < c).sum()))
out = {v: {a: paired(by("stock", a), by(v, a)) for a in ["top", "bottom", "left", "right", "interior"]} for v in ["ends", "sides", "all"]}
def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])
d = np.array([r["ends"]["top"] - r["stock"]["top"] for r in rows]); f = np.array([r["top_flat"] for r in rows])
out["flatness"] = dict(spearman_top_row_spread_vs_added_error=spearman(f, d), flattest_third_added=float(d[f <= np.percentile(f, 33)].mean()),
                       busiest_third_added=float(d[f >= np.percentile(f, 67)].mean()), flattest_third_spread=float(f[f <= np.percentile(f, 33)].mean()),
                       busiest_third_spread=float(f[f >= np.percentile(f, 67)].mean()))
(R / "metrics.json").write_text(json.dumps(out, indent=1))
for v in ["ends", "sides", "all"]:
    print(v, {a: f"{m['stock']:.5f}->{m['value']:.5f} {m['pct']:+.1f}% [{m['ci'][0]:+.1f},{m['ci'][1]:+.1f}] {m['improved']}/30" for a, m in out[v].items()})
print(out["flatness"])

order = sorted(rows, key=lambda r: r["top_flat"]); picks = [order[3], order[len(order) // 2], order[-4]]
W, H, G = 384, 384, 3
kinds = ["Input", "Stock", "Repeat top/bottom", "Stock err x8", "Repeat err x8"]
sheet = Image.new("RGB", (5 * W + 4 * G, 20 + 3 * (H + 18 + 4)), "white"); draw = ImageDraw.Draw(sheet); font = ImageFont.load_default(13)
for j, k in enumerate(kinds):
    draw.text((j * (W + G) + W // 2, 10), k, fill="#0b0b0b", font=font, anchor="mm")
for i, r in enumerate(picks):
    img, s, e = keep[f"{r['name']}_{r['yaw']}"]
    err = lambda a: np.repeat((1 - np.clip(8 * np.abs(a - img).mean(2), 0, 1))[..., None], 3, 2)
    y = 20 + i * (H + 22)
    for j, a in enumerate([img, s, e, err(s), err(e)]):
        sheet.paste(Image.fromarray((a[:H, 192:192 + W] * 255 + .5).astype(np.uint8)), (j * (W + G), y))
    draw.text((0, y + H + 2), f"{r['name']} yaw {r['yaw']}, top row spread {r['top_flat']:.3f}", fill="#52514e", font=font)
sheet.save(R / "crop_top_comparison.png")
