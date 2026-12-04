# On propagation of (strong-)convexity by real martingale diffusions: numerical verification

Paper: *On propagation of (strong-)convexity by real martingale diffusions*, Julio Backhoff, Armand Ley, Clara Unterberger, arXiv:2612.05905 [math.PR], December 2026.

The paper proves, with Erlang's method of stages, that real martingale diffusions propagate convexity, and derives explicit
formulas for the second derivative of `x -> P_t f(x) = E[f(M_t^x)]` and hence moduli of strong convexity. The paper has no
numerical section and gives no values for volatilities, grids, sample sizes or step sizes; all of them are simulation design
choices, marked "not specified in the paper" in `src/config.py`. This repository checks the statements by Monte Carlo.
Everything is simulated (no market data, no API keys).

| Experiment | Content | Paper reference | Command |
|---|---|---|---|
| exp1 | Gamma-stage approximation `R^n_{n/T} f -> P_T f`, convexity of `P_T f` and `R^n f`, closed-form validation | Lemma 2.4, Theorem 2.5 | `python -m exp.exp1` |
| exp2 | Resolvent equation and second-derivative identities, homogeneous case | Lemmas 2.2, 2.7, 2.8 (Eqs. 13, 15, 18) | `python -m exp.exp2` |
| exp3 | Strong-convexity lower bounds and the Gronwall inequality | Corollary 2.10, Eq. 22 | `python -m exp.exp3` |
| exp4 | Piecewise-constant volatility, product formula, general second-derivative identity | Lemmas 3.1, 3.2, 3.5, Theorem 3.7 (Eqs. 31, 33, 36) | `python -m exp.exp4` |
| exp5 | Time-inhomogeneous strong convexity and change of measure | Proposition 3.9, Remark 3.10 (Eq. 47) | `python -m exp.exp5` |
| exp6 | Convex-order comparison of ordered volatilities | Section 4 | `python -m exp.exp6` |

## Setup and usage

```
pip install -r requirements.txt
python -m pytest                     # unit and integration tests (about 1 minute)
python -m exp.exp1                   # likewise exp2 ... exp6; ./reproduce.sh runs everything
```

Each experiment accepts `--n-paths` and `--out-dir` (defaults: `N_PATHS_RUN` of `src/config.py` and `results/`).
The executed configuration equals the design configuration (200,000 paths, full grids); the run of all six experiments
takes about 35 minutes on 4 CPUs (exp2 about 6.5 min, exp4 about 7 min, exp5 about 4.5 min).
Outputs are aggregate tables (`.csv`, indexed by starting point, parameter or function) and static figures (`.png`) in `results/`.
Findings, deviations and verdicts are in `results/RESULTS.md`.

## Layout

- `src/`: library modules (`config.py` parameters; `models.py` volatilities and test functions; `stats.py` Monte Carlo moments and z-scores;
  `erlang.py`, `identities.py`, `strong_convexity.py`, `inhomogeneous.py`, `inhom_strong.py`, `timedep.py` experiment-specific components)
- `exp/`: experiment scripts; `data/generate_synthetic.py`: the random-number streams (Brownian increments, random clocks, initial laws)
- `tests/`: pytest suite; `results/`: saved tables, figures and `RESULTS.md`
