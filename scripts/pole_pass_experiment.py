"""Second VAE pass with the poles rotated to the equator, blended into the polar caps. No training."""
import json, os, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from flux2_circular_vae import apply_circular_padding
from projection import erp_rays, pitch_back, pitch_poles_to_equator, zenith_view

Image.MAX_IMAGE_PIXELS = None
R = Path("results/pole"); (R / "pole_pass").mkdir(exist_ok=True)
H, W, START, END = 768, 1536, np.radians(55), np.radians(65)
saved = json.loads((R / "metrics.json").read_text()); names = saved["names"]
vae = apply_circular_padding(AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").cuda().eval())
_, _, _, lat = erp_rays(H, W)
weight = np.clip((np.abs(lat) - START) / (END - START), 0, 1)[..., None]; weight = weight * weight * (3 - 2 * weight)
lat_w = np.cos(lat)


@torch.no_grad()
def rec(a):
    x = torch.from_numpy(a.astype(np.float32)).permute(2, 0, 1)[None].cuda() * 2 - 1
    z = vae.encode(x).latent_dist.mode(); torch.cuda.empty_cache()
    out = vae.decode(z).sample.clamp(-1, 1); torch.cuda.empty_cache()
    return ((out[0] + 1) / 2).permute(1, 2, 0).float().cpu().numpy()


def score(r, img):
    e = np.abs(r - img).mean(2)
    a, b = zenith_view(r * 255, 488) / 255, zenith_view(img * 255, 488) / 255
    return dict(top16=float(e[:16].mean()), top_quarter=float(e[:H // 4].mean()), bottom_quarter=float(e[-H // 4:].mean()),
                sphere_weighted=float((e * lat_w).sum() / lat_w.sum()), top_view=float(np.abs(a - b).mean()),
                seam_gap=float(np.abs(r[:, 0] - r[:, -1]).mean()), pole_ring=float(r[0].std(0).mean()))


rows = []
for i, n in enumerate(names):
    img = np.asarray(Image.open(f"data/panos_1536/{n}.png").convert("RGB"), dtype=np.float32) / 255
    with Image.open(f"data/raw/{n}.jpg") as im:
        fine = np.asarray(im.convert("RGB").reduce(2))
    plain = rec(img)
    rotated = pitch_poles_to_equator(fine, H, W) / 255
    back = pitch_back(rec(rotated), H, W)
    resample_only = pitch_back(rotated, H, W)
    blended = (1 - weight) * plain + weight * back
    rows.append(dict(name=n, plain=score(plain, img), blended=score(blended, img), resample_only=score((1 - weight) * img + weight * resample_only, img)))
    np.save(R / "pole_pass" / f"{n}.npy", (blended.clip(0, 1) * 255 + .5).astype(np.uint8))
    print(i + 1, n, flush=True)
(R / "pole_pass_rows.json").write_text(json.dumps(rows))
rng = np.random.default_rng(0)
out = {}
for k in rows[0]["plain"]:
    c, b, q = [np.array([r[v][k] for r in rows]) for v in ["plain", "blended", "resample_only"]]
    idx = rng.integers(0, len(c), (10000, len(c)))
    p = 100 * (b[idx].mean(1) / c[idx].mean(1) - 1)
    out[k] = dict(plain=float(c.mean()), blended=float(b.mean()), resample_only=float(q.mean()), pct=float(100 * (b.mean() / c.mean() - 1)),
                  ci=[float(v) for v in np.percentile(p, [2.5, 97.5])], improved=int((b < c).sum()))
(R / "pole_pass_metrics.json").write_text(json.dumps(out, indent=1))
for k, m in out.items():
    print(f"{k:16s} plain {m['plain']:.5f} blended {m['blended']:.5f} resample-only {m['resample_only']:.5f} {m['pct']:+.1f}% [{m['ci'][0]:+.1f},{m['ci'][1]:+.1f}] {m['improved']}/30")

picks = ["smelting_tower_interior", "clarens_midday", "hotel_room", "kloofendal_overcast_puresky"]
S, G = 488, 3
sheet = Image.new("RGB", (3 * S + 2 * G + 2 * S + 2 * G, 20 + 4 * (S + 22)), "white"); draw = ImageDraw.Draw(sheet); font = ImageFont.load_default(13)
for j, k in enumerate(["Input", "Circular", "Circular + pole pass", "Circular err x8", "Pole pass err x8"]):
    draw.text((j * (S + G) + S // 2, 10), k, fill="#0b0b0b", font=font, anchor="mm")
for i, n in enumerate(picks):
    a = zenith_view(np.asarray(Image.open(f"data/panos_1536/{n}.png").convert("RGB")), S)
    b = zenith_view(np.load(f"results/baseline/recon/{n}_circular.npy"), S); c = zenith_view(np.load(R / "pole_pass" / f"{n}.npy"), S)
    err = lambda v: np.repeat(255 * (1 - np.clip(8 * np.abs(v - a).mean(2) / 255, 0, 1))[..., None], 3, 2)
    y = 20 + i * (S + 22)
    for j, v in enumerate([a, b, c, err(b), err(c)]):
        sheet.paste(Image.fromarray((v + .5).clip(0, 255).astype(np.uint8)), (j * (S + G), y))
    draw.text((0, y + S + 2), n, fill="#52514e", font=font)
sheet.save(R / "top_view_pole_pass.png")
