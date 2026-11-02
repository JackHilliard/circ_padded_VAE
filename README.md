# Circular padding in the FLUX.2 klein 4B VAE

Does left/right circular padding remove the seam of a 360 equirectangular panorama
when it is reconstructed by the VAE, with no finetuning?

Use it in another project: see `integration/INTEGRATION.md`.

## Setup

- VAE: `black-forest-labs/FLUX.2-klein-4B` (`vae/`), float32, untiled, posterior mode.
- Data: 30 Poly Haven tonemapped panoramas, 15 indoor and 15 outdoor, seeded sample,
  resized to 1536 x 768 with wrapped columns so the resize adds no seam.
  2048 x 1024 runs out of memory on the 8 GB GPU.
- Change: all 58 padded convs wrap horizontally and zero pad vertically. That is 55 standard
  convs plus 3 `Downsample2D` layers, whose manual `F.pad` `padding_mode` would not reach.
  Weights are unchanged.
- Errors are measured on a 0-1 pixel range, per panorama, and compared pairwise.

## Reproduce

    conda env create -p ./env -f environment.yml
    ./env/bin/python -I scripts/check_setup.py
    ./env/bin/python -I scripts/download_panos.py
    ./env/bin/python -I scripts/run_experiment.py
    ./env/bin/python -I scripts/analyze.py
    ./env/bin/python -I scripts/run_experiment.py --roll-deg 30 --out results/rot30
    ./env/bin/python -I scripts/analyze.py --results results/rot30 --roll-deg 30
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ./env/bin/python -I scripts/diagnose_interior.py
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ./env/bin/python -I scripts/diagnose_global_ops.py

## Results (30 panoramas)

Change in reconstruction loss, circular vs constant, with bootstrap 95% CI:

| Region | L1 | MSE | Panoramas improved (L1) |
|---|---|---|---|
| < 8 px from edge | -6.6% [-7.8, -5.7] | -11.6% [-13.7, -9.9] | 29/30 |
| < 16 px | -4.3% [-5.2, -3.6] | -7.2% [-8.6, -6.3] | 28/30 |
| < 32 px | -2.5% [-3.2, -2.0] | -4.4% [-5.3, -3.8] | 27/30 |
| < 64 px | -1.2% [-1.6, -0.9] | -2.4% [-2.9, -2.0] | 26/30 |
| < 128 px | -0.3% [-0.5, +0.0] | -1.0% [-1.2, -0.7] | 17/30 |
| Middle half | +1.1% [+0.8, +1.6] | +1.0% [+0.8, +1.6] | 0/30 |

Mean left/right seam gap, `|col[0] - col[-1]|`: input 0.0195, constant 0.0270,
circular 0.0192 (30/30 improved).

## Diagnostics (6 panoramas)

Applying the change to one side only is much worse than either full model:

| Variant | L1, < 16 px | L1, middle half |
|---|---|---|
| Stock | 0.01637 | 0.01440 |
| Circular encoder and decoder | 0.01567 | 0.01454 |
| Circular encoder only | 0.02838 | 0.01453 |
| Circular decoder only | 0.02668 | 0.01441 |

The middle-half increase comes from the encoder's GroupNorm, whose statistics are global:

| Circular model, with control values replayed in its encoder | L1, < 16 px | Middle half vs control |
|---|---|---|
| Nothing replayed | 0.01567 | +0.92% |
| GroupNorm statistics | 0.01550 | -0.20% |
| Attention update | 0.01563 | +0.83% |
| Both | 0.01545 | -0.17% |

The hook path with zero padding is identical to stock on CPU and differs by under 0.003 on GPU,
which does not move the loss. Replay needs a constant-padded pass, so it is a diagnostic here.

## Rotated by 30 degrees (30 panoramas)

Each panorama is rolled 128 px before the VAE and the rolled image is the ground truth, so the
VAE edge and the file's own left/right join land in different places.

| Mean jump across | Input | Constant | Circular |
|---|---|---|---|
| VAE edge (input is continuous here) | 0.0192 | 0.0259 | 0.0187 |
| File join (interior here) | 0.0195 | 0.0191 | 0.0192 |
| Typical adjacent columns | 0.0186 | 0.0186 | 0.0187 |

Edge loss matches the unrotated run: -11.1% MSE within 8 px, and the middle half is still +1.1% L1.
The rotated circular output equals the rotated unrotated output (mean difference 0.00004).
The input join exceeds twice the typical column jump in 3 of 30 panoramas: `fireplace` (2.1x),
`wooden_studio_08` (2.3x) and `kloofendal_overcast_puresky` (5.0x, larger than every other column).

## Top view and tested improvements (30 panoramas)

`scripts/pole_experiment.py` then `scripts/top_views.py` write to `results/pole/`. The top view is a
90 degree perspective view looking straight up, covering the top quarter of the panorama's height.

| Variant | Seam gap | L1 < 16 px | Sphere-weighted L1 | Top view L1 | Top 16 rows L1 |
|---|---|---|---|---|---|
| Constant | 0.0270 | 0.01358 | 0.01362 | 0.00775 | 0.00630 |
| Circular | 0.0192 | 0.01300 | 0.01374 | 0.00789 | 0.00640 |
| Circular, GroupNorm replay | 0.0190 | 0.01284 | 0.01358 | 0.00775 | 0.00629 |
| Pole-aware | 0.0194 | 0.01374 | 0.01407 | 0.00830 | 0.01385 |
| Pole-aware, GroupNorm replay | 0.0186 | 0.01331 | 0.01364 | 0.00795 | 0.01368 |
| Two-way flip, no shift | 0.0194 | 0.01410 | 0.01407 | 0.00831 | 0.01552 |
| Two-way flip, GroupNorm replay | 0.0186 | 0.01367 | 0.01364 | 0.00796 | 0.01538 |
| Repeated edge row | 0.0194 | 0.01406 | 0.01408 | 0.00832 | 0.01614 |

Pole-aware padding fills top and bottom padding with the layer's edge rows flipped and rolled by
half the width. It adds a star artifact at the zenith, and the cause is not established.
The two-way flip (`scripts/mirror_experiment.py`) flips edge rows both ways with no shift, which at
padding 1 reverses the row left to right. Repeated edge row is that run without the left-right flip,
saved in `results/pole/repeat_row_metrics.json`. All of these are far worse than zero padding at the
poles on stock weights.
GroupNorm replay needs a second encoder pass. None of these is in `integration/`.

## Ordinary photos and the pole pass

`scripts/crop_experiment.py` uses 60 perspective crops, 65 degrees and 768 x 768, with no wrapping.
Results go to `results/crops/`. Change in L1 within 16 px of each edge, against stock:

| Repeated edges | Top | Bottom | Left | Right | Interior |
|---|---|---|---|---|---|
| Top and bottom | +95.3% | +95.7% | +7.5% | +8.2% | +2.1% |
| Left and right | +7.8% | +5.9% | +94.9% | +94.3% | +1.7% |
| All four | +104.9% | +102.2% | +103.1% | +103.0% | +4.5% |

`scripts/pole_pass_experiment.py` adds a second VAE pass with the poles rotated to the equator and
blends it in above 55-65 degrees latitude. It raised top view L1 12.3% and sphere-weighted L1 6.3%.
Its lower seam gap and top row spread match resampling blur alone.

## GroupNorm replay on held-out panoramas

`scripts/download_panos.py --seed 1 --out data_holdout --exclude data/panos.json` then
`scripts/groupnorm_demo.py` test 30 new panoramas, with results in `results/groupnorm/`.

| Metric | Constant | Circular | Circular + replay | Replay vs circular |
|---|---|---|---|---|
| L1 within 16 px | 0.01163 | 0.01106 | 0.01093 | -1.21%, 30/30 |
| L1, middle half | 0.01102 | 0.01115 | 0.01102 | -1.12%, 30/30 |
| Sphere-weighted L1 | 0.01160 | 0.01169 | 0.01157 | -1.04%, 30/30 |
| Seam gap | 0.02409 | 0.01798 | 0.01775 | -1.30%, 30/30 |

Interior loss returns to stock, but interior pixels do not: mean difference from stock falls 19%.
Encoding takes 1.40 s instead of 0.69 s at 1536 x 768, and peak memory rises from 4.0 GB to 4.6 GB.
It does nothing for decode-only use.

## Removing circular padding by depth

`scripts/depth_sweep.py` keeps wrapping only at chosen feature resolutions, with results in
`results/depth/`. On the 30 held-out panoramas, L1 within 8 px is 0.01189 for stock, 0.01102 for full
wrapping, and 0.01439 at best for any partial setting tested. Middle-half L1 stays above stock in
every partial setting that wraps in the encoder. The second encoder pass stays the only working
interior fix.

## Figures

Results are not tracked in git. The commands above and the scripts named in each section write them
to `results/`.

- `results/pole/top_view_comparison.png`, `top_view_error_maps.png`, `top_view_pole_aware.png`.
- `results/pole/top_view/`: top view for all 30 panoramas.

- `results/rot30/seam_comparison.png` and `seam_error_maps.png`: 30 degrees around the new VAE edge.
- `results/rot30/file_join_comparison.png` and `file_join_error_maps.png`: 30 degrees around the file join.

- `results/baseline/seam_comparison.png`: 30 degree section centred on the seam, full height, exact pixels.
  Examples are the best, thirds and worst panoramas by seam-gap improvement.
- `results/baseline/seam_error_maps.png`: absolute error x8 for the same sections.
- `results/baseline/edge_loss_profile.png`: L1 against distance from the edge.
- `results/baseline/qualitative/`: all 30 panoramas.
- `results/baseline/metrics.json`: all statistics.
