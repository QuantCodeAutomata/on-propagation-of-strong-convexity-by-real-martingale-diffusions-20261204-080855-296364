"""Experiment 4: time-inhomogeneous diffusions (Lemmas 3.1, 3.2, 3.5, Theorem 3.7).

Run from the repository root: ``python -m exp.exp4 [--n-paths N] [--out-dir DIR]``.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, inhomogeneous, models, timedep

FUNCTIONS = {k: models.G_FUNCTIONS[k] for k in ("g2", "g3")}  # admissible test functions of the identity checks


def log_log_slope(n: np.ndarray, err: np.ndarray) -> float:
    """Least-squares slope of log error against log n."""
    return float(np.polyfit(np.log(n), np.log(err), 1)[0])


def run(n_paths: int, out_dir: Path) -> None:
    """Run the four checks and write tables and the convergence figure to ``out_dir``."""
    out_dir.mkdir(exist_ok=True)
    c = timedep.exp4_coeffs()
    x = models.x_grid()
    T = config.EXP4_T

    consts = timedep.assumption_constants(c, T, config.EXP4_BOUND_GRID, config.EXP4_BOUND_X_RANGE)
    pd.DataFrame([consts]).T.reset_index().rename(columns={"index": "quantity", 0: "value"}).to_csv(
        out_dir / "exp4_assumption_constants.csv", index=False)

    t0 = time.time()
    bag = inhomogeneous.run_main(c, x, config.FD_STEP, config.EXP4_H, FUNCTIONS, config.EXP4_N_STEPS, T,
                                 config.EXP4_CONVEXITY_PIECES, config.EXP4_PRODUCT_PIECES, n_paths, config.EXP4_CHUNK_SIZE, config.EXP4_SEED)
    print(f"[exp4] main simulation: {time.time() - t0:.0f}s", flush=True)
    conv = inhomogeneous.convexity_rows(bag, config.EXP4_CONVEXITY_PIECES, x, config.Z_THRESHOLD)
    conv.to_csv(out_dir / "exp4_convexity_by_x.csv", index=False)
    conv.groupby(["n", "f"]).agg(n_points=("x", "size"), n_ok=("ok", "sum"), min_d2=("d2", "min"), min_z=("z", "min")).reset_index().to_csv(
        out_dir / "exp4_convexity_summary.csv", index=False)
    ident = pd.concat(
        [inhomogeneous.identity_rows(bag, f"eq33_n{n}", f"eq33_n{n}", tuple(FUNCTIONS), x, config.Z_THRESHOLD) for n in config.EXP4_PRODUCT_PIECES]
        + [inhomogeneous.identity_rows(bag, "eq36", "eq36", tuple(FUNCTIONS), x, config.Z_THRESHOLD)], ignore_index=True)
    ident.to_csv(out_dir / "exp4_identities_by_x.csv", index=False)
    inhomogeneous.summarize_identities(ident).to_csv(out_dir / "exp4_identities_summary.csv", index=False)

    t0 = time.time()
    starts = np.asarray(config.EXP4_L2_STARTS)
    l2bag = inhomogeneous.run_l2(c, starts, config.EXP4_L2_PIECES, config.EXP4_N_STEPS, T, n_paths, config.EXP4_CHUNK_SIZE, config.EXP4_SEED + 1000)
    print(f"[exp4] L2 simulation: {time.time() - t0:.0f}s", flush=True)
    l2 = inhomogeneous.l2_table(l2bag, config.EXP4_L2_PIECES, starts)
    l2.to_csv(out_dir / "exp4_l2_by_x.csv", index=False)
    avg = l2.groupby(["scheme", "n"], sort=False)["l2_error"].mean().reset_index()
    slopes = avg.groupby("scheme").apply(lambda d: log_log_slope(d["n"].to_numpy(float), d["l2_error"].to_numpy()), include_groups=False)
    summary = avg.pivot(index="n", columns="scheme", values="l2_error").reset_index()
    summary["ratio_average_over_snapshot"] = summary["average"] / summary["snapshot"]
    summary.to_csv(out_dir / "exp4_l2_summary.csv", index=False)
    slopes.rename("loglog_slope").reset_index().to_csv(out_dir / "exp4_l2_slopes.csv", index=False)
    _plot(avg, out_dir / "exp4_l2_convergence.png")
    print(summary.to_string())
    print(slopes.to_string())
    print(conv.groupby(["n", "f"])["ok"].agg(["size", "sum"]).to_string())
    print(inhomogeneous.summarize_identities(ident).to_string())
    print(pd.Series(consts).to_string())


def _plot(avg: pd.DataFrame, path: Path) -> None:
    """E|M^{(n)}_T - M_T|^2 versus n (log-log), averaged over the starting points."""
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for scheme, grp in avg.groupby("scheme"):
        ax.loglog(grp["n"], grp["l2_error"], "o-", label=f"{scheme} approximation")
    n = avg["n"].unique().astype(float)
    ax.loglog(n, avg["l2_error"].iloc[0] * (n / n[0]) ** -2.0, "k:", label="slope -2")
    ax.set_xlabel("number of pieces n")
    ax.set_ylabel("E|M_T^(n) - M_T|^2 (mean over starting points)")
    ax.set_title("L2 convergence of piecewise-constant approximations (Lemma 3.2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-paths", type=int, default=config.N_PATHS_RUN)
    parser.add_argument("--out-dir", type=Path, default=Path(config.RESULTS_DIR))
    args = parser.parse_args()
    run(args.n_paths, args.out_dir)


if __name__ == "__main__":
    main()
