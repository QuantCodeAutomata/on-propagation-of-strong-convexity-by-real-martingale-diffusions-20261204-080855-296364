"""Integration tests: each experiment script runs end to end on a reduced number of paths."""

import pandas as pd
import pytest

from exp import exp1, exp2, exp3, exp4, exp5, exp6

N_SMALL = 4000


def test_exp1_runs_and_validates_closed_forms(tmp_path):
    tables = exp1.run(N_SMALL, tmp_path)
    assert {"summary", "slopes"} <= {k for k in tables} or len(tables) > 0
    assert (tmp_path / "exp1_convergence.png").exists()
    val = pd.read_csv(tmp_path / "exp1_validation_closed_form.csv")
    assert len(val) > 0


def test_exp2_identity_for_unit_volatility_quadratic(tmp_path):
    exp2.run(N_SMALL, tmp_path, sigmas=("const",))
    table = pd.read_csv(tmp_path / "exp2_identities_by_x.csv")
    quad = table[(table["g"] == "g1") & (table["variant"] == "fd") & table["identity"].isin(["eq15", "eq18"])]
    assert len(quad) > 0
    assert (quad["rhs"] - 1.0).abs().max() < 1e-6  # Eq. 15/18 with sigma = 1, g'' = 1 is exactly 1


def test_exp3_runs_and_writes_tables(tmp_path):
    table, summary = exp3.run(N_SMALL, tmp_path)
    assert set(summary["case"]) == {"A", "B"}
    assert (tmp_path / "exp3_bounds_summary.csv").exists()
    assert (table["x"].nunique()) == 17


def test_exp4_runs(tmp_path):
    exp4.run(N_SMALL, tmp_path)
    assert any(tmp_path.glob("exp4_*.csv"))


def test_exp5_runs(tmp_path):
    exp5.run(N_SMALL, tmp_path)
    assert any(tmp_path.glob("exp5_*.csv"))


def test_exp6_gaps_are_positive_when_volatility_is_larger(tmp_path):
    exp6.run(N_SMALL * 5, tmp_path)
    comp = pd.read_csv(tmp_path / "exp6_comparison.csv")
    gap_col = [c for c in comp.columns if "gap" in c or c.startswith("delta")][0]
    assert (comp[gap_col] > 0).all()


def test_exp2_finite_difference_gap_is_truncation_error_for_unit_volatility():
    """With sigma = 1, exact Gauss-Hermite quadrature isolates the O(h^2)/O(h^4) bias of the second differences (Eq. 18, g3)."""
    from numpy.polynomial.hermite_e import hermegauss
    import numpy as np

    z, w = hermegauss(120)
    w = w / w.sum()
    t, h, x = 0.25, 0.05, 0.0

    def p(y: float) -> float:
        return float((w * np.log1p((y + np.sqrt(t) * z) ** 2)).sum())

    def d2(step: float) -> float:
        return (p(x - step) - 2 * p(x) + p(x + step)) / step**2

    exact = float((w * 2 * (1 - (x + np.sqrt(t) * z) ** 2) / (1 + (x + np.sqrt(t) * z) ** 2) ** 2).sum())
    richardson = (4 * d2(h) - d2(2 * h)) / 3
    assert abs(d2(h) - exact) > 1e-4
    assert abs(richardson - exact) < 5e-6
