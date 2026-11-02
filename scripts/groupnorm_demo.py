"""Held-out demonstration of encoder GroupNorm replay: stats shift, interior recovery, cost, wraparound."""
import copy, json, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from padding_variants import apply_circular_padding, encode_with_replay
from projection import zenith_view

R = Path("results/groupnorm"); R.mkdir(parents=True, exist_ok=True)
P = Path("data_holdout/panos_1536")
names = sorted(p.stem for p in P.glob("*.png"))
H, W = 768, 1536
stock = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").cuda().eval()
circ = apply_circular_padding(copy.deepcopy(stock))
VARIANTS = ["constant", "circular", "replay"]
lat = np.pi / 2 - (np.arange(H) + .5) / H * np.pi; lat_w = np.cos(lat)[:, None]
dist = np.minimum(np.arange(W), W - 1 - np.arange(W))


@torch.no_grad()
def dec(m, z):
    out = m.decode(z).sample.clamp(-1, 1); torch.cuda.empty_cache()
    return ((out[0] + 1) / 2).permute(1, 2, 0).float().cpu().numpy()


@torch.no_grad()
def enc(m, x):
    z = m.encode(x).latent_dist.mode(); torch.cuda.empty_cache()
    return z


def stats(model, x):
    out, hs = {}, []
    for n, m in model.encoder.named_modules():
        if isinstance(m, nn.GroupNorm):
            def grab(mod, a, n=n):
                v = a[0].reshape(a[0].shape[0], mod.num_groups, -1)
                out[n] = (v.mean(-1).cpu(), v.std(-1).cpu())
            hs.append(m.register_forward_pre_hook(grab))
    with torch.no_grad():
        model.encoder(x)
    for h in hs: h.remove()
    torch.cuda.empty_cache()
    return out


def load(n):
    a = np.asarray(Image.open(P / f"{n}.png").convert("RGB"), dtype=np.float32) / 255
    return a, torch.from_numpy(a).permute(2, 0, 1)[None].cuda() * 2 - 1


rows, cols, layer_shift, maps = [], [], {}, {}
for i, n in enumerate(names):
    img, x = load(n)
    zs = dict(constant=enc(stock, x), circular=enc(circ, x), replay=encode_with_replay(stock, circ, x))
    recs = dict(constant=dec(stock, zs["constant"]), circular=dec(circ, zs["circular"]), replay=dec(circ, zs["replay"]))
    row = dict(name=n)
    for v, r in recs.items():
        e = np.abs(r - img).mean(2)
        a, b = zenith_view(r * 255, 488) / 255, zenith_view(img * 255, 488) / 255
        row[v] = dict(edge8=float(e[:, dist < 8].mean()), edge16=float(e[:, dist < 16].mean()), middle=float(e[:, W // 4:3 * W // 4].mean()),
                      sphere=float((e * lat_w).sum() / (lat_w.sum() * W)), top_view=float(np.abs(a - b).mean()),
                      seam=float(np.abs(r[:, 0] - r[:, -1]).mean()), mse8=float(((r - img) ** 2).mean(2)[:, dist < 8].mean()))
    row["seam_input"] = float(np.abs(img[:, 0] - img[:, -1]).mean())
    mid = slice(48, 144)
    for v in ["circular", "replay"]:
        row[f"latent_mid_{v}"] = float((zs[v] - zs["constant"])[..., mid].abs().mean())
        row[f"pixels_mid_{v}"] = float(np.abs(recs[v] - recs["constant"])[:, W // 4:3 * W // 4].mean())
    rows.append(row)
    cols.append([np.abs(recs[v] - img).mean((0, 2)) for v in VARIANTS])
    maps[n] = {v: np.abs(recs[v] - recs["constant"]).mean(2)[::2, ::2] for v in ["circular", "replay"]}
    if i < 10:
        a, b = stats(stock, x), stats(circ, x)
        for k in a:
            d = (b[k][0] - a[k][0]).abs() / a[k][1].clamp_min(1e-6); s = (b[k][1] / a[k][1] - 1).abs()
            layer_shift.setdefault(k, []).append((float(d.mean()), float(s.mean())))
    print(i + 1, n, flush=True)

(R / "rows.json").write_text(json.dumps(rows, indent=1))
np.save(R / "columns.npy", np.array(cols))
rng = np.random.default_rng(0)
out = dict(n=len(rows), input_seam=float(np.mean([r["seam_input"] for r in rows])))
def paired(c, k):
    idx = rng.integers(0, len(c), (10000, len(c)))
    p = 100 * (k[idx].mean(1) / c[idx].mean(1) - 1)
    return dict(pct=float(100 * (k.mean() / c.mean() - 1)), ci=[float(v) for v in np.percentile(p, [2.5, 97.5])], improved=int((k < c).sum()))
for key in rows[0]["constant"]:
    a, b, c = [np.array([r[v][key] for r in rows]) for v in VARIANTS]
    out[key] = dict(constant=float(a.mean()), circular=float(b.mean()), replay=float(c.mean()), circular_vs_constant=paired(a, b), replay_vs_circular=paired(b, c), replay_vs_constant=paired(a, c))
for key in ["latent_mid_circular", "latent_mid_replay", "pixels_mid_circular", "pixels_mid_replay"]:
    out[key] = float(np.mean([r[key] for r in rows]))
shift = {k: np.mean(v, 0) for k, v in layer_shift.items()}
out["stat_shift"] = dict(mean_shift_in_std_units=float(np.mean([v[0] for v in shift.values()])), max_mean_shift=float(max(v[0] for v in shift.values())),
                         std_change=float(np.mean([v[1] for v in shift.values()])), max_std_change=float(max(v[1] for v in shift.values())),
                         worst_layer=max(shift, key=lambda k: shift[k][0]), layers=len(shift))

# wraparound: a stride-multiple roll should roll the output, and replay may break this
img, x = load(names[0]); shift_px = 128
def rolled_error(encode, model):
    a = np.roll(dec(model, encode(x)), shift_px, 1); b = dec(model, encode(torch.roll(x, shift_px, -1)))
    return float(np.abs(a - b).max()), float(np.abs(a - b).mean())
out["roll"] = dict(circular=rolled_error(lambda t: enc(circ, t), circ), replay=rolled_error(lambda t: encode_with_replay(stock, circ, t), circ))

# cost
def timed(fn):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        for _ in range(3): fn()
    torch.cuda.synchronize()
    return (time.time() - t) / 3, torch.cuda.max_memory_allocated() / 2 ** 30
torch.cuda.empty_cache()
out["cost"] = dict(encode_seconds=timed(lambda: enc(circ, x))[0], replay_seconds=timed(lambda: encode_with_replay(stock, circ, x))[0])
torch.cuda.empty_cache(); out["cost"]["encode_peak_gb"] = timed(lambda: enc(circ, x))[1]
torch.cuda.empty_cache(); out["cost"]["replay_peak_gb"] = timed(lambda: encode_with_replay(stock, circ, x))[1]
(R / "metrics.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items()}, indent=0)[:3500])

imp = sorted(rows, key=lambda r: r["replay"]["middle"] / r["circular"]["middle"])
picks = [imp[len(imp) // 5]["name"], imp[len(imp) // 2]["name"], imp[4 * len(imp) // 5]["name"]]
G, F = 4, ImageFont.load_default(13)
canvas = Image.new("RGB", (2 * 768 + G, 20 + 3 * (384 + 20)), "white"); draw = ImageDraw.Draw(canvas)
for j, t in enumerate(["Circular vs stock, difference x64", "Circular with GroupNorm replay vs stock, difference x64"]):
    draw.text((j * (768 + G) + 384, 10), t, fill="#0b0b0b", font=F, anchor="mm")
for i, n in enumerate(picks):
    y = 20 + i * 404
    for j, v in enumerate(["circular", "replay"]):
        a = (255 * (1 - np.clip(64 * maps[n][v], 0, 1))).astype(np.uint8)
        canvas.paste(Image.fromarray(a).convert("RGB"), (j * (768 + G), y))
    draw.text((0, y + 386), n, fill="#52514e", font=F)
canvas.save(R / "difference_from_stock.png")
