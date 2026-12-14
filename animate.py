"""Rebuild the README pressure contour loop from two panel solutions."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from field_data import GAP, X, Y, basis, distance
from panels import contour


def render():
    code = "3412"
    mask = distance(code) >= GAP
    a, b = basis(code, 320, mask)
    vertices = contour(code, 320)
    fig, ax = plt.subplots(figsize=(8, 4.15), dpi=100, facecolor="#f3f7fa")
    fig.subplots_adjust(left=0.075, right=0.87, bottom=0.15, top=0.85)
    ax.set_aspect("equal")
    ax.set(
        xlabel="x / chord", ylabel="y / chord", xlim=(-0.23, 1.23), ylim=(-0.36, 0.36)
    )
    ax.set_title(
        "NACA 3412   /   Pressure coefficient",
        loc="left",
        color="#193853",
        weight="bold",
        pad=14,
    )
    angle = ax.set_title("", loc="right", color="#077467", weight="bold", pad=14)
    ax.fill(
        vertices.real,
        vertices.imag,
        color="#132e46",
        edgecolor="white",
        lw=0.8,
        zorder=5,
    )
    levels = np.linspace(-1.6, 1, 27)
    frames = []
    for deg in 12 * np.sin(2 * np.pi * np.arange(48) / 48):
        c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
        cp = 1 - np.abs(c * a + s * b) ** 2
        plot = ax.contourf(
            X,
            Y,
            np.ma.array(cp, mask=~mask),
            levels=levels,
            cmap="RdBu_r",
            extend="both",
        )
        if not frames:
            fig.colorbar(
                plot,
                cax=fig.add_axes([0.90, 0.15, 0.022, 0.70]),
                ticks=[-1.6, -1.2, -0.8, -0.4, 0, 0.4, 0.8, 1],
            )
        angle.set_text(f"α = {deg:+.1f}°")
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        frames.append(
            im.quantize(192)
            if not frames
            else im.quantize(palette=frames[0], dither=Image.Dither.NONE)
        )
        plot.remove()
    plt.close(fig)
    frames[0].save(
        "pressure.gif",
        save_all=True,
        append_images=frames[1:],
        duration=110,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    render()
