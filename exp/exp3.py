"""Experiment 3: propagation of strong convexity (Corollary 2.10, Eq. 22).

Run from the repository root: ``python -m exp.exp3 [--n-paths N]``.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, models, strong_convexity

CASES = {"A": "tanh", "B": "sqrt2sin"}  # case A: sigma = 1 + 0.4 tanh x; case B: sigma = sqrt(2 + sin x)


def run(n_paths: int, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate (P_t f)'' for f = x^2/2 in both cases; write the grid table, time summary and figure."""
    x = models.x_grid()
    tables = []
    for case, sigma_name in CASES.items():
        t0 = time.time()
        bag = strong_convexity.run_strong_convexity(
            sigma_name, x, config.EXP3_TIMES, config.FD_STEP, n_paths, config.CHUNK_SIZE,
            config.EXP3_SEED + len(tables), config.EXP3_DT,
        )
        print(f"[exp3] case {case}: {time.time() - t0:.0f}s", flush=True)
        rho = config.EXP3_RHO_B if case == "B" else strong_convexity.semiconvexity_parameter(sigma_name)
        tables.append(strong_convexity.bound_table(bag, case, sigma_name, x, config.EXP3_TIMES, config.EXP3_MU, rho, config.Z_THRESHOLD))
    table = pd.concat(tables, ignore_index=True)
    summary = strong_convexity.summary_by_time(table, config.Z_THRESHOLD)
    ratio_points = table[np.isin(table["x"], config.EXP3_RATIO_POINTS)]
    out_dir.mkdir(exist_ok=True)
    table.to_csv(out_dir / "exp3_second_derivative_by_x.csv", index=False)
    summary.to_csv(out_dir / "exp3_bounds_summary.csv", index=False)
    ratio_points.to_csv(out_dir / "exp3_ratio_eq22.csv", index=False)
    _plot(summary, out_dir / "exp3_strong_convexity.png")
    return table, summary


def _plot(summary: pd.DataFrame, path: Path) -> None:
    """Grid minimum of (P_t f)'' with 95% CI against the theoretical lower bounds, per case."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (case, grp) in zip(axes, summary.groupby("case")):
        ax.errorbar(grp["t"], grp["min_d2"], yerr=[grp["min_d2"] - grp["ci95_low"], grp["ci95_high"] - grp["min_d2"]],
                    fmt="o-", label="min over grid of (P_t f)'' (95% CI)")
        ax.plot(grp["t"], grp["bound_ratio"], "s--", label="mu inf sigma^2 / sup sigma^2")
        ax.plot(grp["t"], grp["bound_semiconvex"], "^--", label="mu exp(rho t / 2)")
        ax.set_xlabel("t")
        ax.set_ylabel("second derivative")
        ax.set_title(f"Case {case}: {CASES[case]} volatility")
        ax.legend(fontsize=7)
    fig.suptitle("Strong convexity of P_t f for f = x^2/2 (Corollary 2.10)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-paths", type=int, default=config.N_PATHS_RUN)
    parser.add_argument("--out-dir", type=Path, default=Path(config.RESULTS_DIR))
    args = parser.parse_args()
    table, summary = run(args.n_paths, args.out_dir)
    print(summary.round(4).to_string())
    print(f"bound violations (ratio bound): {int(table['violates_ratio'].sum())}; (semiconvex bound): {int(table['violates_semiconvex'].sum())}")


if __name__ == "__main__":
    main()
