"""Top quadrant as a 90 degree perspective view looking straight up, before and after the VAE."""
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from projection import zenith_view

R, B, P = Path("results/pole"), Path("results/baseline"), Path("data/panos_1536")
SIZE, GAP, ROW_GAP, HEADER, LABEL = 488, 3, 4, 20, 18
INK, MUTED = "#0b0b0b", "#52514e"
font = ImageFont.load_default(13)
seam = {r["name"]: r for r in json.loads((B / "seam.json").read_text())}
names = sorted(seam)


def views(n):
    v = {"input": np.asarray(Image.open(P / f"{n}.png").convert("RGB")), "constant": np.load(B / "recon" / f"{n}_constant.npy"),
         "circular": np.load(B / "recon" / f"{n}_circular.npy"), "pole-aware": np.load(R / "recon" / f"{n}_pole.npy"),
         "mirror": np.load(R / "recon" / f"{n}_mirror.npy")}
    v = {k: zenith_view(a, SIZE) for k, a in v.items()}
    for k in ["constant", "circular", "pole-aware", "mirror"]:
        e = np.abs(v[k] - v["input"]).mean(2) / 255
        v[f"{k} error"] = np.repeat((255 * (1 - np.clip(8 * e, 0, 1)))[..., None], 3, 2)
    return v


def sheet(rows, kinds, path):
    width = len(kinds) * SIZE + (len(kinds) - 1) * GAP
    canvas = Image.new("RGB", (width, HEADER + len(rows) * (SIZE + LABEL + ROW_GAP)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, k in enumerate(kinds):
        draw.text((j * (SIZE + GAP) + SIZE // 2, HEADER // 2), k.replace(" error", " err x8").capitalize(), fill=INK, font=font, anchor="mm")
    for i, (n, label) in enumerate(rows):
        y = HEADER + i * (SIZE + LABEL + ROW_GAP); v = views(n)
        for j, k in enumerate(kinds):
            canvas.paste(Image.fromarray((v[k] + .5).clip(0, 255).astype(np.uint8)), (j * (SIZE + GAP), y))
        draw.text((0, y + SIZE + 2), label, fill=MUTED, font=font)
    canvas.save(path)


rel = sorted(names, key=lambda n: seam[n]["seam_circular"] - seam[n]["seam_constant"])
picks = [rel[0], rel[len(rel) // 3], rel[2 * len(rel) // 3], rel[-1]]
rows = [(n, f"{n} ({l})") for n, l in zip(picks, ["best", "upper third", "lower third", "worst"])]
sheet(rows, ["input", "constant", "circular"], R / "top_view_comparison.png")
sheet(rows, ["constant error", "circular error"], R / "top_view_error_maps.png")
sheet(rows, ["input", "circular", "pole-aware", "pole-aware error"], R / "top_view_pole_aware.png")
sheet(rows, ["input", "circular", "mirror", "pole-aware"], R / "top_view_padding_compare.png")
sheet(rows, ["circular error", "mirror error", "pole-aware error"], R / "top_view_padding_errors.png")
for n in names:
    sheet([(n, n)], ["input", "constant", "circular", "constant error", "circular error"], R / "top_view" / f"{n}.png")
print(picks)
