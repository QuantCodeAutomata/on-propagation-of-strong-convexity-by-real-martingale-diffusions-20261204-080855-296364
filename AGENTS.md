# Guide for coding agents

Monte Carlo verification of the results of *On propagation of (strong-)convexity by real martingale diffusions*
(Backhoff, Ley, Unterberger, arXiv:2612.05905, 2026): Erlang-stage approximation, resolvent and second-derivative identities,
strong-convexity bounds, time-inhomogeneous extensions and convex-order comparison. Everything is simulated; no market data and no API keys.

## Layout
- `src/`: flat library modules; `config.py` holds every parameter (module-level, each with meaning/unit/source; paper-prescribed or "not specified in the paper").
- `exp/`: `exp1.py` ... `exp6.py`, run as `python -m exp.exp<k>` from the repository root (options `--n-paths`, `--out-dir`).
- `data/generate_synthetic.py`: the random-number streams used by all experiments (Brownian increments, random clocks, initial laws).
- `tests/`: pytest suite for `src/` components and the experiment workflows (synthetic inputs, small path counts).
- `results/`: aggregate `.csv` tables (rows indexed by starting point, parameter or function) and static `.png` figures, plus `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` (equivalently `python -m pytest -m "not market_data"`; there are no market-data tests)
- Experiments, paper design configuration (200,000 paths, full grids; about 35 minutes in total): `./reproduce.sh` or `python -m exp.exp1` ... `python -m exp.exp6`

## Conventions
- Parameters live only in `src/config.py`; experiments call `src/` functions with their declared signatures.
- No raw or date-indexed series, no `.html` outputs in the repository; save only aggregate tables and static figures in `results/`.
- Re-running an experiment overwrites its files in `results/`; the numbers and verdicts in `results/RESULTS.md` must then be checked against the new files and updated by hand.
