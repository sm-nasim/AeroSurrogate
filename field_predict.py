"""CPU inference from section geometry and incidence, with no panel solve."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from field_data import GAP, X, Y, catalog, distance
from field_models import MODELS
from field_train import ROOT, SEEDS


def restored(name, seed, device, folder=ROOT):
    model = MODELS[name]().to(device)
    model.load_state_dict(
        torch.load(folder / f"{name}_{seed}.pt", weights_only=True, map_location=device)
    )
    return model.eval()


def project(model, inputs, scale):
    """Recover two response components from direct predictions at +8 and -8 degrees."""
    a = inputs[:, 4:5] * math.radians(8)
    endpoints = inputs.repeat(2, 1, 1, 1)
    endpoints[: len(a), 4] = 1
    endpoints[len(a) :, 4] = -1
    pos, neg = (model(endpoints) * scale)[:, :2].chunk(2)
    x = (pos + neg) / (2 * math.cos(math.radians(8)))
    y = (pos - neg) / (2 * math.sin(math.radians(8)))
    delta = a.cos() * x + a.sin() * y
    velocity = delta + torch.cat([a.cos(), a.sin()], 1)
    return torch.cat([delta, 1 - velocity.square().sum(1, keepdim=True)], 1)


@torch.inference_mode()
def predict(code, alpha, name, seed, device="cpu"):
    if code not in dict(catalog()) or not -12 <= alpha <= 12:
        raise ValueError("Use a catalog section and alpha between -12 and 12 degrees")
    d = distance(code).astype("f")
    x, y = np.meshgrid(X, Y)
    mask = d >= GAP
    features = np.stack([x - 0.5, y, 5 * d, mask, np.full_like(x, alpha / 8)])
    model = restored(name.removesuffix("_project"), seed, device)
    inputs = torch.tensor(features[None], dtype=torch.float32, device=device)
    scale = torch.tensor([0.15, 0.15, 0.30], device=device)[None, :, None, None]
    output = (
        project(model, inputs, scale)
        if name.endswith("_project")
        else model(inputs) * scale
    )
    out = output[0].cpu().numpy()
    out[0] += np.cos(np.deg2rad(alpha))
    out[1] += np.sin(np.deg2rad(alpha))
    out[:, ~mask] = np.nan
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("code")
    p.add_argument("alpha", type=float)
    p.add_argument(
        "--model", choices=[*MODELS, "unet_project", "fno_project"], default="fno_basis"
    )
    p.add_argument("--seed", type=int, choices=SEEDS, default=17)
    p.add_argument("--out", type=Path, default=Path("prediction.npz"))
    args = p.parse_args()
    torch.set_num_threads(4)
    u, v, cp = predict(args.code, args.alpha, args.model, args.seed)
    np.savez_compressed(
        args.out,
        x=X,
        y=Y,
        u=u,
        v=v,
        cp=cp,
        code=args.code,
        alpha=args.alpha,
        model=args.model,
        seed=args.seed,
    )
    print(
        args.out, dict(catalog())[args.code], float(np.nanmin(cp)), float(np.nanmax(cp))
    )


if __name__ == "__main__":
    main()
