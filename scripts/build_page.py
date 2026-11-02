"""Assemble the results page and its images into site/."""
import json, shutil
from pathlib import Path
import numpy as np
from PIL import Image

B, T, O, ROLL = Path("results/baseline"), Path("results/rot30"), Path("site"), 128
(O / "img/base").mkdir(parents=True, exist_ok=True); (O / "img/rot").mkdir(exist_ok=True)
for src, dst in [(B / "seam_comparison.png", "base_seam"), (B / "seam_error_maps.png", "base_error"), (T / "seam_comparison.png", "rot_seam"),
                 (T / "seam_error_maps.png", "rot_error"), (T / "file_join_comparison.png", "join_seam"), (T / "file_join_error_maps.png", "join_error")]:
    shutil.copy(src, O / "img" / f"{dst}.png")
for src, dst in [("top_view_comparison", "top_view"), ("top_view_error_maps", "top_error"), ("top_view_padding_compare", "top_compare"), ("top_view_padding_errors", "top_compare_error"), ("top_view_pole_pass", "top_pole_pass")]:
    shutil.copy(Path("results/pole") / f"{src}.png", O / "img" / f"{dst}.png")
shutil.copy("results/crops/crop_top_comparison.png", O / "img/crop_top.png")
shutil.copy("results/groupnorm/difference_from_stock.png", O / "img/gn_difference.png")
for f in (T / "qualitative_file_join").glob("*.png"):
    shutil.copy(f, O / "img" / f"join_{f.name}")
for f in (B / "qualitative").glob("*.png"):
    shutil.copy(f, O / "img/base" / f.name)
for f in (T / "qualitative").glob("*.png"):
    shutil.copy(f, O / "img/rot" / f.name)


def profile(root):
    Z = np.load(root / "column_errors.npz"); l1 = Z["l1"]; W = l1.shape[-1]
    dist = np.minimum(np.arange(W), W - 1 - np.arange(W))
    return {k: [round(float(l1[:, j][:, dist == d].mean()), 6) for d in range(160)] for j, k in enumerate(["constant", "circular"])}


cat = {m["name"]: m["category"] for m in json.loads(Path("data/panos.json").read_text())}
rot = {r["name"]: r for r in json.loads((T / "seam.json").read_text())}
panos = []
for r in json.loads((B / "seam.json").read_text()):
    n = r["name"]; a = np.asarray(Image.open(f"data/panos_1536/{n}.png").convert("RGB")).astype(float) / 255
    typical = float(np.median(np.abs(np.diff(a, axis=1)).mean((0, 2)))); join = float(np.abs(a[:, 0] - a[:, -1]).mean())
    q = rot[n]
    panos.append(dict(name=n, category=cat[n], input=r["seam_input"], constant=r["seam_constant"], circular=r["seam_circular"],
                      change=100 * (r["seam_circular"] / r["seam_constant"] - 1), rot_input=q["seam_input"], rot_constant=q["seam_constant"],
                      rot_circular=q["seam_circular"], join=join, typical=typical, join_ratio=join / typical))
data = dict(base=json.loads((B / "metrics.json").read_text()), rot=json.loads((T / "metrics.json").read_text()),
            locations=json.loads((T / "seam_locations.json").read_text()), profiles=dict(base=profile(B), rot=profile(T)), panos=panos,
            polePass=json.loads(Path("results/pole/pole_pass_metrics.json").read_text()),
            groupnorm=json.loads(Path("results/groupnorm/metrics.json").read_text()))
html = Path("scripts/page_template.html").read_text().replace("__DATA__", json.dumps(data))
(O / "index.html").write_text(html)
