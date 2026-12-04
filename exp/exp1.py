"""Experiment 1: Erlang method of stages (Lemma 2.4, Theorem 2.5).

Run from the repository root: ``python -m exp.exp1 [--n-paths N]``.
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, erlang, models
from src.stats import z_score

MODELS = {  # label -> (volatility name, exact sampling)
    "A_exact": ("const", True),
    "A_euler": ("const", False),
    "B_euler": ("arctan", False),
}


def run(n_paths: int, out_dir: Path) -> dict[str, pd.DataFrame]:
    """Run all three configurations and write the aggregate tables and figures."""
    x = models.x_grid()
    stages = config.EXP1_STAGES
    funcs = models.CONVEX_FUNCTIONS
    convex_labels = ["P_T"] + [f"R^{n}" for n in config.EXP1_CONVEXITY_STAGES]
    conv_idx = [0] + [1 + stages.index(n) for n in config.EXP1_CONVEXITY_STAGES]
    summary, byx, convexity, validation = [], [], [], []
    for label, (sigma_name, exact) in MODELS.items():
        t0 = time.time()
        bag = erlang.run_erlang(
            sigma_name, funcs, stages, config.EXP1_T, n_paths, config.CHUNK_SIZE,
            config.EXP1_SEED, config.EXP1_DT, exact,
        )
        print(f"[exp1] {label}: {time.time() - t0:.0f}s, N={bag['abs:val'].n}", flush=True)
        for name in funcs:
            table = erlang.convergence_table(bag, name, stages, x)
            table.insert(0, "model", label)
            byx.append(table)
            for n, grp in table.groupby("n"):
                summary.append(
                    {
                        "model": label, "f": name, "n": n,
                        "rms_diff": float(np.sqrt((grp["diff"] ** 2).mean())),
                        "max_abs_diff": float(grp["diff"].abs().max()),
                        "rms_se": float(np.sqrt((grp["se_diff"] ** 2).mean())),
                        "scale_T_over_sqrt_n": config.EXP1_T / np.sqrt(n),
                    }
                )
            d2_sel = erlang.convexity_table(bag, name, convex_labels, conv_idx, x, config.Z_THRESHOLD)
            d2_sel.insert(0, "model", label)
            convexity.append(d2_sel)
            if sigma_name == "const":
                validation.append(_validate_bm(bag, name, stages, x, label))
    summary_df, byx_df = pd.DataFrame(summary), pd.concat(byx, ignore_index=True)
    convexity_df, validation_df = pd.concat(convexity, ignore_index=True), pd.concat(validation, ignore_index=True)
    slopes_df = _slopes(summary_df, stages, x)
    out_dir.mkdir(exist_ok=True)
    summary_df.to_csv(out_dir / "exp1_convergence_summary.csv", index=False)
    byx_df.to_csv(out_dir / "exp1_convergence_by_x.csv", index=False)
    convexity_df.to_csv(out_dir / "exp1_convexity_checks.csv", index=False)
    validation_df.to_csv(out_dir / "exp1_validation_closed_form.csv", index=False)
    slopes_df.to_csv(out_dir / "exp1_convergence_slopes.csv", index=False)
    _plot(summary_df, byx_df, slopes_df, out_dir / "exp1_convergence.png")
    return {"summary": summary_df, "convexity": convexity_df, "validation": validation_df, "slopes": slopes_df}


def _validate_bm(bag, name, stages, x, label) -> pd.DataFrame:
    """z-scores of the MC estimates of P_T f (closed form) and R^n f (Erlang quadrature) for sigma = 1."""
    val = bag[f"{name}:val"]
    rows = []
    for i, xi in enumerate(x):
        ref = float(erlang.bm_closed_form(name, xi, config.EXP1_T))
        rows.append({"model": label, "f": name, "operator": "P_T", "x": xi, "mc": val.mean[0, i],
                     "reference": ref, "se": val.se[0, i], "z": float(z_score(val.mean[0, i], ref, val.se[0, i]))})
        for j, n in enumerate(stages):
            ref = erlang.erlang_exact(name, xi, n, config.EXP1_T)
            rows.append({"model": label, "f": name, "operator": f"R^{n}", "x": xi, "mc": val.mean[j + 1, i],
                         "reference": ref, "se": val.se[j + 1, i],
                         "z": float(z_score(val.mean[j + 1, i], ref, val.se[j + 1, i]))})
    return pd.DataFrame(rows)


def _slopes(summary: pd.DataFrame, stages, x) -> pd.DataFrame:
    """Log-log slope of the noise-corrected rms error; sigma = 1 also from the deterministic mixture."""
    rows = []
    n = np.asarray(stages, dtype=float)
    for (label, name), grp in summary.groupby(["model", "f"]):
        grp = grp.sort_values("n")
        rows.append({"model": label, "f": name, "source": "monte_carlo",
                     "slope": erlang.convergence_slope(n, grp["rms_diff"].to_numpy(), grp["rms_se"].to_numpy())})
    for name in models.CONVEX_FUNCTIONS:
        if name == "square":
            continue  # E[T_n] = T: the Erlang error vanishes identically for f(x) = x^2
        rms = np.array([np.sqrt(np.mean([(erlang.erlang_exact(name, xi, int(k), config.EXP1_T)
                                          - float(erlang.bm_closed_form(name, xi, config.EXP1_T))) ** 2
                                         for xi in x])) for k in n])
        rows.append({"model": "A_exact", "f": name, "source": "deterministic_quadrature",
                     "slope": float(np.polyfit(np.log(n), np.log(rms), 1)[0])})
    return pd.DataFrame(rows)


def _plot(summary: pd.DataFrame, byx: pd.DataFrame, slopes: pd.DataFrame, path: Path) -> None:
    """Log-log plot of the rms (over x) error against n with reference slopes -1/2 and -1."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, name in zip(axes, models.CONVEX_FUNCTIONS):
        for label, marker in zip(MODELS, "osd"):
            grp = summary[(summary["model"] == label) & (summary["f"] == name)].sort_values("n")
            ax.loglog(grp["n"], grp["rms_diff"].clip(lower=1e-6), marker=marker, label=f"{label} rms |R^n f - P_T f|")
        n = np.asarray(config.EXP1_STAGES, dtype=float)
        ax.loglog(n, 0.3 / np.sqrt(n), "k--", label="slope -1/2")
        ax.loglog(n, 0.3 / n, "k:", label="slope -1")
        ax.set_title(f"f = {name}")
        ax.set_xlabel("n (Erlang stages)")
    axes[0].set_ylabel("rms over x of |R^n_{n/T} f(x) - P_T f(x)|")
    axes[0].legend(fontsize=7)
    fig.suptitle("Lemma 2.4: convergence of the Erlang approximation (T = 1)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-paths", type=int, default=config.N_PATHS_RUN)
    parser.add_argument("--out-dir", type=Path, default=Path(config.RESULTS_DIR))
    args = parser.parse_args()
    res = run(args.n_paths, args.out_dir)
    print(res["slopes"].to_string())
    conv = res["convexity"]
    print("convexity violations:", int((~conv["ok"]).sum()), "of", len(conv))
    val = res["validation"]
    print("validation |z|>3:", int((val["z"].abs() > config.Z_THRESHOLD).sum()), "of", len(val))


if __name__ == "__main__":
    main()
