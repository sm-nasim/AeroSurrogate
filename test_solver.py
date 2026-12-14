import numpy as np

from field_data import GAP, Z, basis, distance
from panels import solve


def test_symmetry():
    plus = solve("0012", 4, 160)
    minus = solve("0012", -4, 160)
    np.testing.assert_allclose(plus.cp, minus.cp[::-1], atol=1e-9)


def test_panel_refinement():
    a, b = [solve("2412", 4, n).metrics for n in [160, 320]]
    assert abs(a["cl"] - b["cl"]) < 0.003
    assert abs(b["cl"] - b["cl_circulation"]) < 0.004
    assert b["wall_residual"] < 1e-10 and b["kutta_residual"] < 1e-10


def test_panel_solver_and_superposition():
    assert abs(solve("0012", 0, 80).metrics["cl"]) < 1e-10
    section = "3412"
    valid = distance(section) >= GAP
    a, b = basis(section, 160, valid)
    theta = np.deg2rad(6)
    estimate = (a * np.cos(theta) + b * np.sin(theta))[valid][::40]
    direct = solve(section, 6, 160).velocity(Z[valid][::40])
    np.testing.assert_allclose(estimate, direct, atol=1e-8)
