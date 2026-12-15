"""Render steady pressure, streamlines and the lift curve for one airfoil."""

import matplotlib
import numpy as np
from PIL import Image
from scipy.integrate import cumulative_trapezoid

from panels import solve

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap


def stream_function(velocity, x, y):
    """Integrate dψ = u dy - v dx from the exterior, avoiding the body."""

    def integral(values, coords, axis):
        return cumulative_trapezoid(values, coords, axis=axis, initial=0)

    # Start both paths at the lower left. At each x, use the path that
    # approaches from outside the section, above or below its mean line.
    u, v = velocity.real, velocity.imag
    base = integral(-v[0], x, 0)
    top = integral(u[:, 0], y, 0)[-1] + integral(-v[-1], x, 0)
    below = base + integral(u, y, 0)
    above = top + integral(u[::-1], y[::-1], 0)[::-1]
    p = np.clip(x, 0, 1)
    camber = 0.02 * (1 - (p - 0.4) ** 2 / np.where(p < 0.4, 0.4**2, 0.6**2))
    return np.where(y[:, None] >= camber, above, below)


def render():
    angles = np.linspace(-8, 8, 33)
    cases = [solve("2412", a, 320) for a in angles]
    lift = [s.metrics["cl"] for s in cases]
    # Evaluate the two independent free-stream responses just once.
    x = np.linspace(-0.36, 1.36, 431)
    y = np.linspace(-0.62, 0.62, 312)
    z = x[None, :] + 1j * y[:, None]
    horizontal, vertical = [solve("2412", a, 320).velocity(z) for a in (0, 90)]
    ink, accent = "#142d40", "#00746e"
    fig = plt.figure(figsize=(10, 4.1), dpi=100, facecolor="white")
    ax = fig.add_axes([0.025, 0.223, 0.628, 0.635])
    ax.set(xlim=(-0.245, 1.245), ylim=(-0.308, 0.308), aspect="equal")
    ax.axis("off")
    ax.set_title("NACA 2412", loc="left", weight="bold", color=ink, fontsize=15, pad=12)
    angle = ax.set_title("", loc="right", color=ink, fontsize=13, pad=12)
    levels = np.linspace(-1.5, 1.5, 31)
    cmap = ListedColormap(plt.get_cmap("RdBu_r")(np.linspace(0.03, 0.97, 30)))
    norm = BoundaryNorm(levels, cmap.N)
    key = fig.add_axes([0.055, 0.124, 0.565, 0.035])
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=key,
        orientation="horizontal",
        ticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5],
        extend="min",
    )
    bar.ax.tick_params(length=0, labelsize=9, colors=ink)
    bar.outline.set_visible(False)
    bar.set_label("Pressure coefficient  $C_p$", color=ink, fontsize=11)
    chart = fig.add_axes([0.736, 0.224, 0.235, 0.633])
    chart.set_title("Lift coefficient", loc="left", color=ink, fontsize=13, pad=12)
    value = chart.set_title(
        "", loc="right", color=accent, weight="bold", fontsize=13, pad=12
    )
    chart.set(
        xticks=[-8, -4, 0, 4, 8],
        yticks=[-0.5, 0, 0.5, 1],
        xlim=(-9, 9),
        ylim=(-0.85, 1.35),
    )
    chart.set_xlabel("Angle of attack (°)", fontsize=11, color=ink, labelpad=8)
    chart.tick_params(colors=ink, length=0, pad=7)
    chart.spines[:].set_visible(False)
    chart.grid(color="#dce3e7", lw=0.8)
    chart.axhline(0, color="#8b9da6", lw=1)
    chart.plot(angles, lift, color=accent, lw=2.3)
    (point,) = chart.plot([], [], "o", ms=10, mec="white", mew=1.6, color=accent)
    (guide,) = chart.plot([], [], ls="--", lw=1, color=ink)
    frames = []
    for deg, case, cl in zip(angles, cases, lift):
        vel = case.free.real * horizontal + case.free.imag * vertical
        psi = stream_function(vel, x, y)
        # Rotate coordinates so the free stream is horizontal in every frame.
        grid = (z - 0.5) * case.free.conjugate() + 0.5
        outline = (case.vertices - 0.5) * case.free.conjugate() + 0.5
        pressure = ax.contourf(
            grid.real,
            grid.imag,
            1 - abs(vel) ** 2,
            levels=levels,
            cmap=cmap,
            norm=norm,
            extend="min",
        )
        # Offset the integration constant at the inlet to keep lines stationary.
        psi -= np.interp((x[0] - 0.5) * np.tan(np.radians(deg)), y, psi[:, 0])
        paths = ax.contour(
            grid.real,
            grid.imag,
            psi,
            levels=np.arange(-0.6, 0.601, 0.045) + 0.012,
            colors=ink,
            linewidths=0.64,
            alpha=0.67,
            linestyles="solid",
        )
        (body,) = ax.fill(
            outline.real,
            outline.imag,
            facecolor=ink,
            lw=1.1,
            edgecolor="white",
            zorder=4,
        )
        angle.set_text(f"Angle of attack   {deg:+.1f}°")
        value.set_text(f"{cl:.2f}")
        point.set_data([deg], [cl])
        guide.set_data([deg, deg], [-0.85, cl])
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        frames.append(
            im.quantize(160)
            if not frames
            else im.quantize(palette=frames[0], dither=Image.Dither.NONE)
        )
        for artist in (pressure, paths, body):
            artist.remove()
    plt.close(fig)
    # Begin at the 4° example in the quick start.
    order = list(range(24, 33)) + list(range(31, 0, -1)) + list(range(24))
    frames[24].save(
        "pressure.gif",
        save_all=True,
        append_images=[frames[i] for i in order[1:]],
        duration=[320 if i in (0, 32) else 100 for i in order],
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    render()
