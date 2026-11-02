"""Reconstruct panoramas with constant vs left/right circular padding and save per-column errors."""
import argparse, copy, json, os, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from circular_padding import make_lr_circular

ap = argparse.ArgumentParser()
ap.add_argument("--panos", default="data/panos_1536")
ap.add_argument("--out", default="results/baseline")
ap.add_argument("--roll-deg", type=float, default=0, help="yaw every panorama before the VAE; the rolled image is the ground truth")
a = ap.parse_args()
out = Path(a.out); (out / "recon").mkdir(parents=True, exist_ok=True)

vae = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").cuda().eval()
circ = copy.deepcopy(vae)
make_lr_circular(circ)


@torch.no_grad()
def reconstruct(model, x):
    # posterior mode: deterministic, so the two models differ only by padding
    return model.decode(model.encode(x).latent_dist.mode()).sample.clamp(-1, 1)


def to_unit(t):
    return ((t[0] + 1) / 2).permute(1, 2, 0).float().cpu().numpy()


rows, l1_cols, mse_cols = [], [], []
paths = sorted(Path(a.panos).glob("*.png"))
for i, p in enumerate(paths):
    img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255
    img = np.roll(img, round(img.shape[1] * a.roll_deg / 360), axis=1)
    x = torch.from_numpy(img).permute(2, 0, 1)[None].cuda() * 2 - 1
    recs = {"constant": to_unit(reconstruct(vae, x)), "circular": to_unit(reconstruct(circ, x))}
    row = dict(name=p.stem, seam_input=float(np.abs(img[:, 0] - img[:, -1]).mean()))
    l1_cols.append([]); mse_cols.append([])
    for k, r in recs.items():
        np.save(out / "recon" / f"{p.stem}_{k}.npy", (r * 255 + 0.5).astype(np.uint8))
        l1_cols[-1].append(np.abs(r - img).mean(axis=(0, 2)))
        mse_cols[-1].append(((r - img) ** 2).mean(axis=(0, 2)))
        row[f"seam_{k}"] = float(np.abs(r[:, 0] - r[:, -1]).mean())
    rows.append(row)
    print(i + 1, len(paths), row, flush=True)

# axes: pano, padding (0=constant, 1=circular), column
np.savez(out / "column_errors.npz", l1=np.array(l1_cols), mse=np.array(mse_cols), names=[r["name"] for r in rows])
(out / "seam.json").write_text(json.dumps(rows, indent=1))
