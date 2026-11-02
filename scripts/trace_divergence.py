"""Find the first module where the zero-padding hook control diverges from the stock VAE."""
import copy, os, sys
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers import AutoencoderKLFlux2
from circular_padding import make_lr_circular

stock = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-4B", subfolder="vae", cache_dir="models").eval()
copied = copy.deepcopy(stock)
ctrl = copy.deepcopy(stock); make_lr_circular(ctrl, "constant")
torch.manual_seed(0)
x = torch.nn.functional.interpolate(torch.randn(1, 3, 32, 64), size=(128, 256), mode="bilinear").clamp(-1, 1)

def trace(model, x):
    log = []
    hs = [m.register_forward_hook(lambda _m, _i, o, n=n: log.append((n, o.detach().clone()))) for n, m in model.named_modules()
          if isinstance(m, (nn.Conv2d, nn.GroupNorm)) or type(m).__name__ in ("Attention", "Downsample2D", "Upsample2D")]
    with torch.no_grad():
        out = model.decode(model.encode(x).latent_dist.mode()).sample
    for h in hs: h.remove()
    return log, out

for dev in ["cpu", "cuda"]:
    a, oa = trace(stock.to(dev), x.to(dev))
    b, ob = trace(ctrl.to(dev), x.to(dev))
    c, oc = trace(copied.to(dev), x.to(dev))
    print(dev, "deepcopy vs stock max", (oa - oc).abs().max().item(), "| hook control vs stock max", (oa - ob).abs().max().item())
    print("  modules logged", len(a), len(b))
    for (n, t), (n2, t2) in zip(a, b):
        d = (t - t2).abs().max().item() if t.shape == t2.shape else float("nan")
        if d != 0:
            print("  first diff at", n, n2, t.shape, t2.shape, d); break
    stock.cpu(); ctrl.cpu(); copied.cpu()
