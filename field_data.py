"""Generate compact potential-flow labels and verify every geometry at two resolutions."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon
from scipy.spatial import cKDTree

from panels import contour, solve, source

ROOT = Path("results/operator")
ANGLES = np.arange(-12, 13, 2)
GAP = 0.006
X = np.linspace(-0.25, 1.25, 96)
Y = np.linspace(-0.375, 0.375, 48)
Z = X[None, :] + 1j * Y[:, None]


def catalog():
    codes = [
        f"{m}{p}{t:02d}"
        for m in range(7)
        for p in (range(2, 8) if m else [0])
        for t in range(8, 19)
    ]
    ordinary = [c for c in codes if c[1] != "2"]
    ids = np.random.default_rng(2027).permutation(ordinary)
    return [
        (
            c,
            "forward"
            if c[1] == "2"
            else "test"
            if c in ids[:51]
            else "valid"
            if c in ids[51:102]
            else "train",
        )
        for c in codes
    ]


def coordinates(z):
    return np.column_stack([z.real.ravel(), z.imag.ravel()])


def distance(code):
    # Dense cosine-spaced boundary sampling plus a polygon sign test.
    boundary = coordinates(contour(code, 4096))
    points = coordinates(Z)
    d = cKDTree(boundary).query(points)[0]
    d[Polygon(boundary).contains_points(points)] *= -1
    return d.reshape(Z.shape)


def basis(code, n, mask):
    h, v = solve(code, 0, n), solve(code, 90, n)
    weights = np.column_stack([s.strength[:-1] + 1j * s.strength[-1] for s in (h, v)])
    flow = np.zeros((*Z.shape, 2), complex)
    points = Z[mask]
    chunks = np.array_split(points, 5)
    flow[mask] = np.vstack([source(p, h.vertices) @ weights + [1, 1j] for p in chunks])
    return np.moveaxis(flow, -1, 0)


def reconstruct(flow, angles=ANGLES):
    a = np.deg2rad(angles)[:, None, None]
    return np.cos(a) * flow[0] + np.sin(a) * flow[1]


def generate(item):
    code, group = item
    sdf = distance(code)
    mask = sdf >= GAP
    coarse, fine = [basis(code, n, mask) for n in (160, 320)]
    direct = solve(code, 8, 320)
    z = Z[mask][::53]
    check = np.max(abs(direct.velocity(z) - reconstruct(fine, [8])[0][mask][::53]))
    u, v = reconstruct(coarse)[:, mask], reconstruct(fine)[:, mask]
    cp = 1 - abs(v) ** 2
    row = {
        "code": code,
        "split": group,
        "fluid": int(mask.sum()),
        "max_speed": abs(v).max(),
        "velocity_rmse": np.sqrt(np.mean(abs(u - v) ** 2)),
        "cp_mae": np.mean(abs(1 - abs(u) ** 2 - cp)),
        "superposition": check,
        "wall": direct.metrics["wall_residual"],
        "kutta": direct.metrics["kutta_residual"],
    }
    if not (
        np.isfinite(v).all()
        and check < 1e-9
        and row["wall"] < 1e-9
        and row["kutta"] < 1e-9
    ):
        raise ValueError(row)
    return row, sdf.astype("f"), fine.astype("complex64")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, item in enumerate(pool.map(generate, catalog()), 1):
            records.append(item)
            if i % 50 == 0:
                print(i, flush=True)
    rows, sdf, flow = zip(*records)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "geometry.csv", index=False)
    print(df.describe().T.to_string())
    if df.velocity_rmse.max() > 0.01 or df.cp_mae.max() > 0.01:
        raise ValueError("Excessive grid dependence; inspect geometry.csv")
    np.savez_compressed(
        ROOT / "basis.npz",
        codes=df.code.to_numpy(str),
        split=df.split.to_numpy(str),
        sdf=sdf,
        flow=flow,
        x=X,
        y=Y,
        angles=ANGLES,
    )


if __name__ == "__main__":
    main()
