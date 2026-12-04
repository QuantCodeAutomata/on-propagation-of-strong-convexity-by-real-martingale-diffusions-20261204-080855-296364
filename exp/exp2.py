"""Experiment 2: resolvent equation and second-derivative identities (Lemmas 2.2, 2.7, 2.8).

Run from the repository root: ``python -m exp.exp2 [--n-paths N]``.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, identities, models


def run(n_paths: int, out_dir: Path, sigmas: tuple[str, ...] = config.EXP2_SIGMAS) -> pd.DataFrame:
    """Run all (sigma, g) combinations; write the long table, the summary and a figure."""
    x = models.x_grid()
    functions = {name: models.G_FUNCTIONS[name] for name in config.EXP2_FUNCTIONS}
    tables = []
    for sigma_name in sigmas:
        t0 = time.time()
        bag = identities.run_identities(
            sigma_name, functions, x, config.EXP2_TIMES, config.EXP2_LAMBDAS, config.FD_STEP,
            n_paths, config.EXP2_CHUNK_SIZE, config.EXP2_SEED, config.EXP2_DT, exact=(sigma_name == "const"),
        )
        print(f"[exp2] sigma={sigma_name}: {time.time() - t0:.0f}s", flush=True)
        tables.append(identities.identity_table(bag, sigma_name, config.EXP2_FUNCTIONS, x, config.EXP2_TIMES, config.EXP2_LAMBDAS, config.Z_THRESHOLD))
    table = pd.concat(tables, ignore_index=True)
    summary = summarize(table)
    out_dir.mkdir(exist_ok=True)
    table.to_csv(out_dir / "exp2_identities_by_x.csv", index=False)
    summary.to_csv(out_dir / "exp2_identities_summary.csv", index=False)
    _plot(table, out_dir / "exp2_identities.png")
    return summary


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Per (sigma, g, identity, variant, param): max |z|, share of grid points outside the tolerance, max |diff|."""
    finite = table.assign(absz=table["z"].abs(), absdiff=table["diff"].abs())
    keys = ["sigma", "g", "identity", "variant", "param"]
    out = finite.groupby(keys).agg(
        max_abs_z=("absz", "max"),
        share_not_ok=("ok", lambda s: float((~s).mean())),
        max_abs_trunc=("trunc", "max"),
        max_abs_diff=("absdiff", "max"),
        max_se=("se", "max"),
        n_points=("x", "size"),
    )
    return out.reset_index()


def _plot(table: pd.DataFrame, path: Path) -> None:
    """Right-hand side against left-hand side of the three identities for every (sigma, g)."""
    sub = table[table["variant"] == "richardson"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, ident in zip(axes, ("eq13", "eq15", "eq18")):
        d = sub[sub["identity"] == ident]
        for (sigma, g), grp in d.groupby(["sigma", "g"]):
            ax.scatter(grp["rhs"], grp["lhs"], s=5, alpha=0.5, label=f"{sigma}/{g}")
        lim = [d["rhs"].min(), d["rhs"].max()]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xscale("symlog")
        ax.set_yscale("symlog")
        ax.set_xlabel("right-hand side (direct Monte Carlo)")
        ax.set_ylabel("left-hand side (second difference)")
        ax.set_title({"eq13": "Eq. (13)", "eq15": "Eq. (15)", "eq18": "Eq. (18)"}[ident])
    axes[0].legend(fontsize=5, ncol=2)
    fig.suptitle("Second-derivative identities: both sides over all grid points, parameters and test functions")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-paths", type=int, default=config.N_PATHS_RUN)
    parser.add_argument("--out-dir", type=Path, default=Path(config.RESULTS_DIR))
    args = parser.parse_args()
    summary = run(args.n_paths, args.out_dir)
    for variant, grp in summary.groupby("variant"):
        n_cells = int(grp["n_points"].sum())
        n_bad = int((grp["share_not_ok"] * grp["n_points"]).round().sum())
        print(f"{variant}: {n_bad} of {n_cells} grid points outside the tolerance; max |z| = {grp['max_abs_z'].max():.2f}")


if __name__ == "__main__":
    main()
