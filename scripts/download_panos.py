"""Download a seeded indoor/outdoor sample of Poly Haven tonemapped panoramas (CC0)."""
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np, requests
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
UA = {"User-Agent": "circ-padded-vae-experiment"}

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--width", type=int, default=1536)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="data")
ap.add_argument("--exclude", help="panos.json of a sample to keep out of this one")
a = ap.parse_args()
raw, out = Path(a.out) / "raw", Path(a.out) / f"panos_{a.width}"
raw.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)


def seam_safe_resize(img, width):
    """Resize with wrapped columns on both sides so the filter never clamps at the seam."""
    arr = np.asarray(img.convert("RGB"))
    pad = arr.shape[1] // 8
    wrapped = Image.fromarray(np.concatenate([arr[:, -pad:], arr, arr[:, :pad]], axis=1))
    w_scaled = round(wrapped.width * width / arr.shape[1])
    small = wrapped.resize((w_scaled, width // 2), Image.LANCZOS)
    left = (w_scaled - width) // 2
    return small.crop((left, 0, left + width, width // 2))


assets = requests.get("https://api.polyhaven.com/assets?t=hdris", headers=UA, timeout=60).json()
rng = random.Random(a.seed)
excluded = {m["name"] for m in json.loads(Path(a.exclude).read_text())} if a.exclude else set()
meta = []
for cat in ["indoor", "outdoor"]:
    names = sorted(k for k, v in assets.items() if cat in v["categories"] and k not in excluded)
    rng.shuffle(names)
    got = 0
    for name in names:
        if got == a.n // 2:
            break
        info = requests.get(f"https://api.polyhaven.com/files/{name}", headers=UA, timeout=60).json()
        tm = info.get("tonemapped")
        if not tm:
            continue
        dst = raw / f"{name}.jpg"
        data = requests.get(tm["url"], headers=UA, timeout=300).content
        if hashlib.md5(data).hexdigest() != tm["md5"]:
            print("md5 mismatch, skipping", name); continue
        dst.write_bytes(data)
        with Image.open(dst) as im:
            src = im.size
            if src[0] != 2 * src[1]:
                print("not 2:1, skipping", name, src); continue
            seam_safe_resize(im, a.width).save(out / f"{name}.png")
        meta.append(dict(name=name, category=cat, source_size=src)); got += 1
        print(cat, got, name, src, flush=True)
(Path(a.out) / "panos.json").write_text(json.dumps(meta, indent=1))
