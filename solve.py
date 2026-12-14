"""Solve for the exterior velocity and pressure of a four-digit NACA section."""

import argparse
from pathlib import Path

import numpy as np

from field_data import GAP, X, Y, Z, distance
from panels import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", help="Four digits, e.g. 2412")
    parser.add_argument("alpha", type=float, help="Angle of attack in degrees")
    parser.add_argument("--panels", type=int, default=320)
    parser.add_argument("--out", type=Path, default=Path("flow.npz"))
    args = parser.parse_args()
    if not np.isfinite(args.alpha):
        parser.error("Angle must be finite")
    try:
        solution = solve(args.code, args.alpha, args.panels)
    except ValueError as exc:
        parser.error(str(exc))
    fluid = distance(args.code) >= GAP
    velocity = np.full_like(Z, np.nan + 1j * np.nan)
    velocity[fluid] = solution.velocity(Z[fluid])
    np.savez_compressed(
        args.out,
        x=X,
        y=Y,
        u=velocity.real,
        v=velocity.imag,
        cp=1 - abs(velocity) ** 2,
        vertices=solution.vertices,
        surface_cp=solution.cp,
        **solution.metrics,
    )
    print(
        f"NACA {args.code}  |  {args.alpha:g}°  |  CL {solution.metrics['cl']:.6f}  |  {args.out}"
    )


if __name__ == "__main__":
    main()
