#!/usr/bin/env python
# Writes: logits_v4.npz  and  signals_v4.json
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.models import resnet18
from safetensors.torch import load_file

BASE = Path(__file__).resolve().parent
TARGET_PATH = BASE / "target_model" / "weights.safetensors"
SUSPECT_DIR = BASE / "suspect_models"
DATA_ROOT   = BASE / "data"
OUT_NPZ     = BASE / "logits_v4.npz"
OUT_JSON    = BASE / "signals_v4.json"

NUM_SUSPECTS = 360
N_CLEAN = 1500
N_ADV   = 1500
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = (0.5071, 0.4867, 0.4408)
STD  = (0.2675, 0.2565, 0.2761)


def make_model():
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, 100)
    return m


def load_model(path):
    sd = load_file(str(path), device="cpu")
    m = make_model()
    try:
        m.load_state_dict(sd, strict=True)
    except Exception:
        m.load_state_dict(sd, strict=False)
    return m.to(DEVICE).eval()


class MultiFeat:
    LAYERS = ["layer1", "layer2", "layer3", "layer4"]
    def __init__(self, model):
        self.feats, self.handles = {}, []
        for n in self.LAYERS:
            self.handles.append(getattr(model, n).register_forward_hook(self._mk(n)))
        self.handles.append(model.fc.register_forward_pre_hook(self._fc))
    def _mk(self, n):
        def h(_m, _i, o): self.feats[n] = o.mean(dim=(2, 3)).detach()
        return h
    def _fc(self, _m, i): self.feats["penult"] = i[0].detach()
    def close(self):
        for h in self.handles: h.remove()


def linear_cka(X, Y):
    X = X - X.mean(0, keepdim=True); Y = Y - Y.mean(0, keepdim=True)
    xy = (X.t() @ Y).norm() ** 2; xx = (X.t() @ X).norm(); yy = (Y.t() @ Y).norm()
    return (xy / (xx * yy + 1e-12)).item()


def flat_weights(model):
    return torch.cat([p.detach().reshape(-1).float().cpu()
                      for _, p in sorted(model.state_dict().items())
                      if p.dtype.is_floating_point])


@torch.no_grad()
def forward_feats(model, x):
    grab = MultiFeat(model); logits = model(x)
    feats = dict(grab.feats); grab.close()
    return logits, feats


def pgd_attack(model, x, y, mean, std, eps=8/255, alpha=2/255, steps=10):
    xa = (x + 0.001 * torch.randn_like(x)).clamp(0, 1).detach()
    for _ in range(steps):
        xa.requires_grad_(True)
        loss = F.cross_entropy(model((xa - mean) / std), y)
        g = torch.autograd.grad(loss, xa)[0]
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1).detach()
    return xa


@torch.no_grad()
def logits_batched(model, x, bs=1024):
    return torch.cat([model(x[i:i+bs]).cpu() for i in range(0, len(x), bs)])


def main():
    print(f"[*] device = {DEVICE}")
    to_tensor = transforms.ToTensor(); normalize = transforms.Normalize(MEAN, STD)
    test = datasets.CIFAR100(root=str(DATA_ROOT), train=False, download=True, transform=to_tensor)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(test), generator=g)[:N_CLEAN]
    clean_raw = torch.stack([test[i][0] for i in idx]).to(DEVICE)
    clean_y = torch.tensor([test[i][1] for i in idx])
    clean_norm = normalize(clean_raw)
    mean_t = torch.tensor(MEAN, device=DEVICE).view(1, 3, 1, 1)
    std_t  = torch.tensor(STD,  device=DEVICE).view(1, 3, 1, 1)

    print("[*] loading target + crafting adversarial battery ...")
    target = load_model(TARGET_PATH)
    adv_raw = pgd_attack(target, clean_raw[:N_ADV], clean_y[:N_ADV].to(DEVICE), mean_t, std_t)
    adv_norm = (adv_raw - mean_t) / std_t
    battery = torch.cat([clean_norm, adv_norm], dim=0)
    n_clean = clean_norm.shape[0]

    t_logits = logits_batched(target, battery).float().numpy()
    _, t_feats = forward_feats(target, clean_norm)
    t_flat = flat_weights(target)
    del target
    if DEVICE == "cuda": torch.cuda.empty_cache()

    D = battery.shape[0]
    suspect_logits = np.zeros((NUM_SUSPECTS, D, 100), dtype=np.float32)
    signals = {}
    for i in range(NUM_SUSPECTS):
        m = load_model(SUSPECT_DIR / f"suspect_{i:03d}.safetensors")
        suspect_logits[i] = logits_batched(m, battery).float().numpy()
        _, s_feats = forward_feats(m, clean_norm)
        cka_multi = float(np.mean([linear_cka(t_feats[k], s_feats[k]) for k in t_feats]))
        w_cos = F.cosine_similarity(t_flat, flat_weights(m), dim=0).item()
        signals[i] = dict(weight_cos=w_cos, cka_multi=cka_multi)
        if i % 30 == 0 or i == NUM_SUSPECTS - 1:
            print(f"    [{i:3d}] w_cos={w_cos:+.3f} cka_multi={cka_multi:.3f}")
        del m, s_feats
        if DEVICE == "cuda": torch.cuda.empty_cache()

    np.savez_compressed(OUT_NPZ, suspect_logits=suspect_logits,
                        target_logits=t_logits.astype(np.float32),
                        clean_y=clean_y.numpy(), n_clean=np.array([n_clean]))
    OUT_JSON.write_text(json.dumps(signals, indent=2))
    print(f"[*] wrote {OUT_NPZ} and {OUT_JSON}")


if __name__ == "__main__":
    main()