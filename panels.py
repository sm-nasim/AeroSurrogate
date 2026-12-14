"""2-D incompressible potential flow with source panels and a common vortex sheet."""

from dataclasses import dataclass

import numpy as np


def contour(code, n):
    """Closed trailing edge, cosine spacing, counterclockwise from trailing edge."""
    if n < 8 or n % 2:
        raise ValueError("Use a four-digit string and an even panel count >= 8")
    if isinstance(code, tuple):
        m, p, t = code  # Continuous mean-line parameters, all as fractions of chord.
        if not (0 <= m < 0.1 and 0 < p < 1 and 0 < t < 0.5):
            raise ValueError("Invalid section parameters")
    else:
        if len(code) != 4 or not code.isdigit():
            raise ValueError("Use four digits or a tuple of chord fractions")
        m, p, t = int(code[0]) * 0.01, int(code[1]) * 0.1, int(code[2:]) * 0.01
    if t == 0 or (m and not p):
        raise ValueError("Invalid thickness or camber location")
    x = (1 - np.cos(np.linspace(0, np.pi, n // 2 + 1))) / 2
    h = (
        5
        * t
        * (
            0.2969 * np.sqrt(x)
            - 0.126 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            - 0.1036 * x**4
        )
    )
    h[-1] = 0
    k = m / np.where(x < p, p**2, (1 - p) ** 2)
    angle = np.arctan(2 * k * (p - x))
    center = x + 1j * (m - k * (x - p) ** 2)
    offset = 1j * h * np.exp(1j * angle)
    return np.r_[(center + offset)[::-1], (center - offset)[1:]]


def dot(a, b):
    return np.real(a * np.conj(b))


def source(z, vertices, surface=False):
    edges = np.diff(vertices)
    length = np.abs(edges)
    tangent = edges / length
    local = (z[:, None] - vertices[:-1]) * tangent.conj()
    x, y = local.real, local.imag
    # Integrated source velocity in the tangential and left-normal directions.
    u = np.log((x * x + y * y) / ((x - length) ** 2 + y * y)) / (4 * np.pi)
    v = np.arctan2(y * length, x * (x - length) + y * y) / (2 * np.pi)
    if surface:
        np.fill_diagonal(u, 0.0)
        np.fill_diagonal(v, -0.5)
    return (u + 1j * v) * tangent


@dataclass
class Solution:
    vertices: np.ndarray
    free: complex
    strength: np.ndarray
    cp: np.ndarray
    metrics: dict

    def velocity(self, z):
        """Exterior velocity, normalized by the unit free-stream speed."""
        points = np.asarray(z).ravel()
        out = np.empty_like(points, dtype=complex)
        for start in range(0, len(points), 2048):
            s = slice(start, start + 2048)
            influence = source(points[s], self.vertices)
            out[s] = self.free + influence @ (
                self.strength[:-1] + 1j * self.strength[-1]
            )
        return out.reshape(np.shape(z))


def solve(code, alpha, n=160):
    vertices = contour(code, n)
    edges = np.diff(vertices)
    ds = np.abs(edges)
    tangent = edges / ds
    normal = -1j * tangent
    mid = (vertices[1:] + vertices[:-1]) / 2
    free = np.exp(1j * np.radians(alpha))
    src = source(mid, vertices, True)
    # A unit vortex rotates each source influence by +90 degrees.
    matrix = np.column_stack([src, 1j * src.sum(axis=1)])
    system = dot(matrix, normal[:, None])
    kutta = dot(matrix[0], tangent[0]) + dot(matrix[-1], tangent[-1])
    rhs = -np.r_[dot(free, normal), dot(free, tangent[0] + tangent[-1])]
    strength = np.linalg.solve(np.vstack([system, kutta]), rhs)
    velocity = free + matrix @ strength
    vt = dot(velocity, tangent)
    cp = 1 - vt**2
    force = -(cp * normal * ds).sum() * free.conjugate()
    metrics = {
        "code": code,
        "alpha": alpha,
        "panels": n,
        "cl": force.imag,
        "cd_residual": force.real,
        "cl_circulation": -2 * strength[-1] * ds.sum(),
        "net_source": strength[:-1] @ ds,
        "wall_residual": np.max(np.abs(dot(velocity, normal))),
        "kutta_residual": abs(vt[0] + vt[-1]),
    }
    return Solution(vertices, free, strength, cp, metrics)
