"""Train matched field models. Select checkpoints using validation loss."""

import argparse
import time

import numpy as np
import pandas as pd
import torch

from field_data import GAP, ROOT
from field_models import MODELS

SEEDS = (17, 29, 43)
EPOCHS = 144
BATCH = 64


class FieldSet:
    def __init__(self, device, filename="basis.npz"):
        with np.load(ROOT / filename) as d:
            self.codes = d["codes"]
            self.split = d["split"]
            self.angles = d["angles"]
            self.sdf = torch.as_tensor(d["sdf"], device=device)
            self.flow = torch.as_tensor(d["flow"], device=device)
            x, y = np.meshgrid(d["x"], d["y"])
        self.device = device
        self.coordinates = torch.tensor(
            np.stack([x - 0.5, y]), device=device, dtype=torch.float32
        )
        self.alpha = torch.tensor(self.angles, dtype=torch.float32, device=device)
        self.scale = torch.tensor([0.15, 0.15, 0.30], device=device)[
            None, :, None, None
        ]

    def cases(self, group, outer=False):
        ids = np.where(self.split == group)[0]
        angles = np.where((abs(self.angles) > 8) == outer)[0]
        return torch.tensor(
            np.array(np.meshgrid(ids, angles, indexing="ij")).reshape(2, -1).T,
            device=self.device,
        )

    def batch(self, pairs):
        ids, j = pairs.T
        d = self.sdf[ids]
        mask = d >= GAP
        angle = self.alpha[j, None, None]
        c, s = torch.cos(torch.deg2rad(angle)), torch.sin(torch.deg2rad(angle))
        flow = self.flow[ids]
        u = flow[:, 0] * c + flow[:, 1] * s
        target = torch.stack([u.real - c, u.imag - s, 1 - u.abs() ** 2], 1)
        coords = self.coordinates.expand(len(ids), -1, -1, -1)
        features = torch.cat(
            [
                coords,
                (d * 5)[:, None],
                mask[:, None],
                (angle / 8).expand_as(d)[:, None],
            ],
            1,
        )
        return features, target, mask[:, None]


def loss(model, batch, scale):
    inputs, truth, mask = batch
    return (((model(inputs) - truth / scale) ** 2) * mask).sum() / (3 * mask.sum())


def fit(ds, name, seed, pilot=False):
    epochs = 32 if pilot else EPOCHS
    folder = ROOT / "pilot" if pilot else ROOT
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = MODELS[name]().to(ds.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs if pilot else 128, eta_min=0.0001 if pilot else 0.00002
    )
    train = ds.cases("train")
    valid = ds.cases("valid")
    rng = torch.Generator(device=ds.device).manual_seed(seed)
    rows = []
    best = float("inf")
    start = time.perf_counter()
    params = sum(p.numel() for p in model.parameters())
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        for batch in train[
            torch.randperm(len(train), generator=rng, device=ds.device)
        ].split(BATCH):
            err = loss(model, ds.batch(batch), ds.scale)
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
            total = total + err.detach() * len(batch)
        if pilot or epoch <= 128:
            schedule.step()
        model.eval()
        with torch.no_grad():
            score = sum(
                loss(model, ds.batch(b), ds.scale) * len(b) for b in valid.split(BATCH)
            ).item() / len(valid)
        if not np.isfinite(score):
            raise RuntimeError("Invalid validation metric")
        if score < best:
            best = score
            torch.save(model.state_dict(), folder / f"{name}_{seed}.tmp")
        rows.append(
            [
                name,
                seed,
                params,
                epoch,
                total.item() / len(train),
                score,
                time.perf_counter() - start,
            ]
        )
        if epoch == 1 or epoch % 4 == 0:
            print(
                name,
                seed,
                epoch,
                params,
                round(score, 5),
                round(rows[-1][-1], 2),
                flush=True,
            )
    (folder / f"{name}_{seed}.tmp").replace(folder / f"{name}_{seed}.pt")
    pd.DataFrame(
        rows,
        columns=[
            "model",
            "seed",
            "parameters",
            "epoch",
            "training",
            "validation",
            "elapsed_s",
        ],
    ).to_csv(folder / f"{name}_{seed}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--basis-only", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "pilot" if args.pilot else ROOT
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    ds = FieldSet("cuda")
    for seed in SEEDS:
        for name in MODELS:
            if args.basis_only and not name.endswith("_basis"):
                continue
            if (
                args.resume
                and (folder / f"{name}_{seed}.csv").exists()
                and len(pd.read_csv(folder / f"{name}_{seed}.csv"))
                == (32 if args.pilot else EPOCHS)
                and (folder / f"{name}_{seed}.pt").exists()
            ):
                continue
            fit(ds, name, seed, args.pilot)
