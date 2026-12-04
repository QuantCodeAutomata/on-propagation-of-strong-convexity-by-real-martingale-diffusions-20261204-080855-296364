"""Experiment 5: time-inhomogeneous strong convexity (Proposition 3.9) and the change of measure (Remark 3.10, Eq. 47).

Run from the repository root: ``python -m exp.exp5 [--n-paths N] [--out-dir DIR]``.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, inhom_strong, inhomogeneous, models, timedep

FUNCTIONS = {
    "quadratic": (models.g1, models.d2_g1),  # f = x^2/2, f'' = 1 (mu = 1)
    "quartic": (models.exp5_f_quartic, models.exp5_d2_f_quartic),  # f'' = 1 + w x^2 >= 1
}


def run(n_paths: int, out_dir: Path) -> None:
    """Run both horizons and write bound and identity tables to ``out_dir``."""
    out_dir.mkdir(exist_ok=True)
    c = timedep.exp5_coeffs()
    x = models.x_grid()
    bounds, idents, rho_rows = [], [], []
    for T in config.EXP5_TIMES:
        t0 = time.time()
        n_steps = int(round(config.EXP5_DT_STEPS_PER_UNIT * T))
        bag = inhom_strong.run_strong(c, x, config.FD_STEP, FUNCTIONS, T, n_steps, n_paths, config.EXP5_CHUNK_SIZE,
                                      config.EXP5_SEED + int(1000 * T))
        print(f"[exp5] T={T}: {time.time() - t0:.0f}s", flush=True)
        bounds.append(inhom_strong.bound_rows(bag, c, x, T, config.EXP5_MU, "quadratic"))
        for label in ("eq36", "eq47"):
            tab = inhomogeneous.identity_rows(bag, label, label, tuple(FUNCTIONS), x, config.Z_THRESHOLD)
            tab.insert(0, "T", T)
            idents.append(tab)
        rho_rows.append({"T": T, "int_rho": timedep.integral_rho(c, T), "rho_min": timedep.min_rho(c, T),
                         "bound_prop39": config.EXP5_MU * float(np.exp(0.5 * timedep.integral_rho(c, T))),
                         "bound_naive": config.EXP5_MU * float(np.exp(0.5 * timedep.min_rho(c, T) * T))})
    bound = pd.concat(bounds, ignore_index=True)
    ident = pd.concat(idents, ignore_index=True)
    summary = (ident.groupby(["T", "identity", "g", "variant"], sort=False)
               .agg(n_points=("x", "size"), n_ok=("ok", "sum"), max_abs_z=("z", lambda v: float(np.max(np.abs(v)))),
                    max_abs_diff=("diff", lambda v: float(np.max(np.abs(v)))), max_se=("se", "max")).reset_index())
    bound.to_csv(out_dir / "exp5_bounds.csv", index=False)
    ident.to_csv(out_dir / "exp5_identities_by_x.csv", index=False)
    summary.to_csv(out_dir / "exp5_identities_summary.csv", index=False)
    pd.DataFrame(rho_rows).to_csv(out_dir / "exp5_rho_integrals.csv", index=False)
    print(bound.to_string())
    print(summary.to_string())
    print(pd.DataFrame(rho_rows).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-paths", type=int, default=config.N_PATHS_RUN)
    parser.add_argument("--out-dir", type=Path, default=Path(config.RESULTS_DIR))
    args = parser.parse_args()
    run(args.n_paths, args.out_dir)


if __name__ == "__main__":
    main()
