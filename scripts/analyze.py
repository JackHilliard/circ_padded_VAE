"""Band statistics, edge-loss profile, and 180-degree seam-centred before/after figures."""
import argparse, json
from pathlib import Path
from math import comb
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results/baseline")
ap.add_argument("--roll-deg", type=float, default=0)
A = ap.parse_args()
R = Path(A.results); P = Path("data/panos_1536"); Q = R / "qualitative"; Q.mkdir(exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
Z = np.load(R / "column_errors.npz"); l1, mse, names = Z["l1"], Z["mse"], list(Z["names"])
seam = {r["name"]: r for r in json.loads((R / "seam.json").read_text())}
cat = {m["name"]: m["category"] for m in json.loads(Path("data/panos.json").read_text())}
W = l1.shape[-1]; dist = np.minimum(np.arange(W), W - 1 - np.arange(W))
rng = np.random.default_rng(0)
ROLL = round(W * A.roll_deg / 360)


def paired(c, k):
    """Mean constant/circular, % change, bootstrap 95% CI of it, wins, two-sided sign test."""
    idx = rng.integers(0, len(c), (10000, len(c)))
    pct = 100 * (k[idx].mean(1) / c[idx].mean(1) - 1)
    wins = int((k < c).sum()); n = len(c); t = min(wins, n - wins)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(t + 1)) / 2 ** n)
    return dict(constant=float(c.mean()), circular=float(k.mean()), pct=float(100 * (k.mean() / c.mean() - 1)),
                ci=[float(x) for x in np.percentile(pct, [2.5, 97.5])], improved=wins, n=n, sign_p=p)


bands = {f"<{b}px": dist < b for b in [8, 16, 32, 64, 128]}
bands["interior (middle half)"] = (np.arange(W) >= W // 4) & (np.arange(W) < 3 * W // 4)
res = {"L1": {}, "MSE": {}}
for name, arr in [("L1", l1), ("MSE", mse)]:
    for b, m in bands.items():
        res[name][b] = paired(arr[:, 0, m].mean(1), arr[:, 1, m].mean(1))
res["seam_gap"] = paired(np.array([seam[n]["seam_constant"] for n in names]), np.array([seam[n]["seam_circular"] for n in names]))
res["seam_gap"]["input"] = float(np.mean([seam[n]["seam_input"] for n in names]))
ov = lambda i, c: [np.mean([seam[n][f"seam_{k}"] for n in names if cat[n] == c]) for k in ["constant", "circular"]]
res["seam_gap_by_category"] = {c: ov(0, c) for c in ["indoor", "outdoor"]}
(R / "metrics.json").write_text(json.dumps(res, indent=1))
for name in ["L1", "MSE"]:
    print(name)
    for b, s in res[name].items():
        print(f"  {b:24s} {s['constant']:.5f} -> {s['circular']:.5f}  {s['pct']:+.1f}% [{s['ci'][0]:+.1f},{s['ci'][1]:+.1f}] {s['improved']}/{s['n']} p={s['sign_p']:.2g}")
s = res["seam_gap"]; print("seam gap", s); print(res["seam_gap_by_category"])

plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
d = np.arange(0, 160)
prof = np.stack([[l1[:, j][:, dist == x].mean() for x in d] for j in [0, 1]])
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
ax.plot(d + 1, prof[0], color=BLUE, lw=2, label="Constant padding")
ax.plot(d + 1, prof[1], color=ORANGE, lw=2, label="Left/right circular padding")
ax.set_xscale("log"); ax.set_xlabel("Pixels from the left/right image edge, counting the edge column as 1 (1536 x 768 image)"); ax.set_ylabel("Mean L1 error (0-1 pixel range)")
ax.set_ylim(bottom=0); ax.grid(axis="y", color=GRID); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Reconstruction error near the panorama seam, 30 panoramas", loc="left", fontsize=12); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(R / "edge_loss_profile.png"); plt.close(fig)


SECTION_DEG, GAP, GROUP_GAP, HEADER, FOOTER = 30, 3, 14, 20, 20
HALF = round(W * SECTION_DEG / 360) // 2


def seam_view(a, seam_col=0):
    """Yaw so seam_col is centred, then keep a 30 degree wide section."""
    return np.roll(a, W // 2 - seam_col, axis=1)[:, W // 2 - HALF:W // 2 + HALF]


def load(n):
    return dict(input=np.roll(np.asarray(Image.open(P / f"{n}.png").convert("RGB")), ROLL, axis=1),
              constant=np.load(R / "recon" / f"{n}_constant.npy"), circular=np.load(R / "recon" / f"{n}_circular.npy"))


def strips(n, kinds, seam_col=0):
    im = {k: seam_view(v, seam_col) for k, v in load(n).items()}
    out = []
    for k in kinds:
        if k.endswith(" error"):
            e = np.abs(im[k.split()[0]].astype(float) - im["input"]).mean(2) / 255
            out.append(np.repeat((255 * (1 - np.clip(8 * e, 0, 1))).astype(np.uint8)[..., None], 3, 2))
        else:
            out.append(im[k])
    return out


def sheet(picks, kinds, labels, path, seam_col=0):
    """Exact-pixel contact sheet: no resampling, thin white gaps between strips."""
    sw, sh = 2 * HALF, strips(picks[0], kinds[:1])[0].shape[0]
    gw = len(kinds) * sw + (len(kinds) - 1) * GAP
    canvas = Image.new("RGB", (len(picks) * gw + (len(picks) - 1) * GROUP_GAP, HEADER + sh + FOOTER), "white")
    draw = ImageDraw.Draw(canvas); font = ImageFont.load_default(13)
    for i, n in enumerate(picks):
        x0 = i * (gw + GROUP_GAP)
        for j, (k, a) in enumerate(zip(kinds, strips(n, kinds, seam_col))):
            x = x0 + j * (sw + GAP)
            canvas.paste(Image.fromarray(a), (x, HEADER))
            draw.text((x + sw // 2, HEADER // 2), k.replace(" error", " err x8").capitalize(), fill=INK, font=font, anchor="mm")
        draw.text((x0, HEADER + sh + 3), labels[i], fill=MUTED, font=font)
    canvas.save(path)


rel = sorted(names, key=lambda n: seam[n]["seam_circular"] - seam[n]["seam_constant"])
picks = [rel[0], rel[len(rel) // 3], rel[2 * len(rel) // 3], rel[-1]]
labels = [f"{n} ({l})" for n, l in zip(picks, ["best", "upper third", "lower third", "worst"])]
sheet(picks, ["input", "constant", "circular"], labels, R / "seam_comparison.png")
sheet(picks, ["constant error", "circular error"], labels, R / "seam_error_maps.png")
for n in names:
    sheet([n], ["input", "constant", "circular", "constant error", "circular error"], [n], Q / f"{n}.png")
print("picks", picks, "section px", 2 * HALF)

if ROLL:
    def gaps(a):
        """Jump across the VAE edge and the file join, with normal adjacent-column variation."""
        a = a.astype(float) / 255
        adj = np.abs(np.diff(a, axis=1)).mean((0, 2))
        return dict(vae_edge=np.abs(a[:, 0] - a[:, -1]).mean(), file_join=adj[ROLL - 1], typical=np.median(adj))

    table = {n: {k: gaps(v) for k, v in load(n).items()} for n in names}
    out = {k: {m: float(np.mean([table[n][k][m] for n in names])) for m in ["vae_edge", "file_join", "typical"]} for k in ["input", "constant", "circular"]}
    out["input_file_join_above_typical_x2"] = [n for n in names if table[n]["input"]["file_join"] > 2 * table[n]["input"]["typical"]]
    (R / "seam_locations.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    sheet(picks, ["input", "constant", "circular"], labels, R / "file_join_comparison.png", ROLL)
    sheet(picks, ["constant error", "circular error"], labels, R / "file_join_error_maps.png", ROLL)
    (R / "qualitative_file_join").mkdir(exist_ok=True)
    for n in out["input_file_join_above_typical_x2"]:
        sheet([n], ["input", "constant", "circular", "constant error", "circular error"], [n], R / "qualitative_file_join" / f"{n}.png", ROLL)
    diffs = [np.abs(np.roll(np.load(f"results/baseline/recon/{n}_circular.npy").astype(int), ROLL, 1) - np.load(R / "recon" / f"{n}_circular.npy").astype(int)).mean() / 255 for n in names]
    print("circular, rotated run vs rotating the unrotated run: mean abs diff", float(np.mean(diffs)))
