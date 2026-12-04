"""Experiment 6: convex-order comparison of martingale diffusions with ordered volatilities (Section 4).

Run from the repository root: ``python -m exp.exp6 [--n-paths N] [--out-dir DIR]``.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import comparison, config, models

SPREAD = (config.EXP6_SPREAD_POINTS, config.EXP6_SPREAD_WEIGHTS)


def run(n_paths: int, out_dir: Path) -> None:
    """Run both volatility pairs and the theta sensitivity; write aggregate tables to ``out_dir``."""
    out_dir.mkdir(exist_ok=True)
    functions = models.exp6_functions()
    names = tuple(functions)
    unit = models.homogeneous(models.sigma_const)
    tables = []

    t0 = time.time()
    bag = comparison.run_pair(unit, {"sqrt(2+sin x)": models.homogeneous(models.sigma_bar_pair1)}, functions,
                              config.EXP6_T, config.EXP6_DT, n_paths, config.EXP6_CHUNK_SIZE, config.EXP6_SEED,
                              SPREAD)
    tables += [comparison.comparison_table(bag, "pair1_homogeneous", ["sqrt(2+sin x)"], names, k, config.Z_THRESHOLD)
               for k in ("gap", "spread")]
    print(f"[exp6] pair 1: {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    bag = comparison.run_pair(unit, {"sqrt(1.5+0.5cos)": comparison.sigma_pair2_bar}, functions, config.EXP6_T,
                              config.EXP6_DT, n_paths, config.EXP6_CHUNK_SIZE, config.EXP6_SEED + 1, SPREAD)
    tables += [comparison.comparison_table(bag, "pair2_inhomogeneous", ["sqrt(1.5+0.5cos)"], names, k,
                                           config.Z_THRESHOLD) for k in ("gap", "spread")]
    print(f"[exp6] pair 2: {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    thetas = {f"theta={th}": models.homogeneous(models.sigma_sqrt_theta(th)) for th in config.EXP6_THETAS}
    bag = comparison.run_pair(unit, thetas, functions, config.EXP6_T, config.EXP6_DT, n_paths,
                              config.EXP6_CHUNK_SIZE, config.EXP6_SEED + 2, None)
    sens = comparison.comparison_table(bag, "theta_sensitivity", list(thetas), names, "gap", config.Z_THRESHOLD)
    sens.insert(3, "theta", [float(b.split("=")[1]) for b in sens["big"]])
    tables.append(sens)
    print(f"[exp6] theta sensitivity: {time.time() - t0:.0f}s", flush=True)

    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out_dir / "exp6_comparison.csv", index=False)
    summary = (table.groupby(["pair", "kind"], sort=False)
               .agg(n=("ok", "size"), n_ok=("ok", "sum"), min_delta=("delta", "min"), min_z=("z", "min")).reset_index())
    summary.to_csv(out_dir / "exp6_summary.csv", index=False)
    print(table.to_string())
    print(summary.to_string())
    _plot_theta(sens, out_dir / "exp6_theta_gap.png")


def _plot_theta(sens: pd.DataFrame, path: Path) -> None:
    """Delta_f versus theta with 95% bars, one line per test function."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for f, grp in sens.groupby("f", sort=False):
        ax.errorbar(grp["theta"], grp["delta"], yerr=1.96 * grp["se"], marker="o", capsize=3, label=f)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel(r"$\theta$ in $\bar\sigma^2 = 1 + \theta(1+\sin x)$")
    ax.set_ylabel(r"$E[f(\bar M_T)] - E[f(M_T)]$")
    ax.set_title("Convex-order gap versus volatility gap")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-paths", type=int, default=config.N_PATHS_RUN)
    parser.add_argument("--out-dir", type=Path, default=Path(config.RESULTS_DIR))
    args = parser.parse_args()
    run(args.n_paths, args.out_dir)


if __name__ == "__main__":
    main()
