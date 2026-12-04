# Results: numerical verification of "On propagation of (strong-)convexity by real martingale diffusions"

Paper: Julio Backhoff, Armand Ley, Clara Unterberger, *On propagation of (strong-)convexity by real martingale diffusions*,
arXiv:2612.05905 [math.PR], December 2026.

The paper contains proofs only: no numerical values, tables or figures are reported. Every check below is therefore a Monte Carlo test of a
proven statement; "reproduced" means that the statement holds numerically within the acceptance band (|z| <= 3 standard errors, or the stated inequality),
and the paper's own numbers do not exist for comparison. All simulation settings (volatilities, grids, 200,000 paths, Euler step ~1e-3, seeds)
are design choices not specified in the paper. Data: everything is simulated; no market data. Executed configuration = design configuration
(`N_PATHS_RUN = N_PATHS_PAPER = 200,000`, one run of every experiment). All numbers come from the files in `results/` written by that run.

## Exp 1. Erlang method of stages: convergence of R^n_{n/T} f to P_T f and propagation of convexity (Lemma 2.4, Theorem 2.5)

Setup: models A (sigma = 1, exact sampling), B (sigma = 1 + 0.4 arctan(x)/pi, Euler), A also by Euler for comparison; f = |x|, (x-1)^+, x^2; T = 1; stages n in {1,2,5,10,20,50,100};
grid -2..2 step 0.25; common random numbers. Files: `exp1_convergence_summary.csv`, `exp1_convergence_by_x.csv`, `exp1_convergence_slopes.csv`,
`exp1_convexity_checks.csv`, `exp1_validation_closed_form.csv`, `exp1_convergence.png`.

| Metric | Result | Verdict |
|---|---|---|
| Convergence R^n f -> P_T f in n (Lemma 2.4) | rms error over the grid for f = \|x\|, model A: 0.0413 (n=1), 0.0100 (n=5), 0.00284 (n=20), 0.00051 (n=100); decreasing in n for f = \|x\| and (x-1)^+ in all three models (f = x^2 is at the noise level) | reproduced |
| Rate: error of order T/sqrt(n) (inferred scale) | error stays below the T/sqrt(n) scale at every n; fitted log-log slope (noise-corrected) -0.96 (A, \|x\|), -0.96 (A, (x-1)^+), -0.87/-0.90 (A Euler), -0.87/-0.90 (B Euler); slope for x^2 not estimable (error below 3 SE) | not reproduced (observed order n^-1 differs from the inferred n^-1/2; the T/sqrt(n) envelope holds) |
| Convexity of P_T f and R^n f (n = 2, 10, 50), D2 >= -3 SE | 0 violations of 540 second differences; smallest z = 23.5 | reproduced |
| Closed-form validation, sigma = 1 (Bachelier / x^2 + T) | 0 of 816 estimates with \|z\| > 3; max \|z\| = 2.2 | reproduced |

The rate n^-1/2 is only an upper envelope inferred from Var(T_n) = T^2/n (the paper states no rate). The observed order n^-1 is consistent with
E[T_n] = T: the first-order term of the expansion of t -> E[f(M_t)] around t = T cancels and the leading error is proportional to Var(T_n) = T^2/n. A deterministic
computation without Monte Carlo noise (Gamma mixture of the exact Gaussian kernel by quadrature, model A) gives fitted slopes -0.95 (\|x\|) and -0.96 ((x-1)^+) (`exp1_convergence_slopes.csv`, source `deterministic_quadrature`), so the observed order is not a Monte Carlo or discretisation artefact.

## Exp 2. Resolvent equation and second-derivative identities (Lemmas 2.2, 2.7, 2.8; Eqs. 13, 15, 18)

Setup: sigma_1 = 1, sigma_2 = 1 + 0.4 tanh x, sigma_3 = sqrt(2 + sin x); g1..g4; lambda in {1,2,5}, t in {0.25,0.5,1}; central second difference h = 0.05 ("fd") and its
Richardson combination with step 2h ("richardson", O(h^4)); acceptance |diff| <= 3 SE + finite-difference truncation allowance. Files: `exp2_identities_summary.csv`, `exp2_identities_by_x.csv`, `exp2_identities.png`.

| Metric | Result | Verdict |
|---|---|---|
| Eq. (13), all sigma and g | 1224 rows (fd + Richardson), all accepted; max \|z\| = 1.95 (fd), 1.95 (Richardson) | reproduced |
| Eq. (18), all sigma and g | 1224 rows, all accepted | reproduced |
| Eq. (15), all sigma and g | 1224 rows; 6 rows rejected (2 of 612 step-h, 4 of 612 Richardson), all at constant sigma (g3, g4) | partially reproduced |
| sigma = 1, g1 = x^2/2: both sides equal 1 | LHS = 1.0 exactly; Eq. (15), (18) RHS = 1 exactly; Eq. (13) RHS mean 1.0004 (se ~ 0.01) | reproduced |

Rejected rows: Richardson variant, constant sigma, g3 at lambda = 5, x = +-0.5 (diff ~2e-6, se 1.5e-8) and g4 at x = 0 for lambda = 2, 5 (diff 1.4e-5 and 2.7e-5, se 2.6e-6, 3.2e-6),
plus the step-h variant of g4 at x = 0, lambda = 2, 5 (diff 4.1e-4, 6.4e-4). With constant sigma and exact sampling the paired difference has a Monte Carlo standard error of order 1e-8
under common random numbers (exactly zero for g1, where the reported z-scores of order 1e5 reflect the floor 1e-9 on the standard error and are not meaningful), so the test resolves
the finite-difference truncation error itself. The step-h differences of g4 at x = 0 equal the O(h^2) truncation estimate (g4'' = \|x\| has a kink at 0), and the Richardson residuals are of the size
of the O(h^4) term (h^4 = 6e-6). A quadrature check of the Gaussian kernel at g3, t = 0.25, x = -2 gives the exact Richardson residual -1.33e-7 against the Monte Carlo -1.32e-7, i.e. the discrepancy is a finite-difference error and not an identity violation.
For sigma_2 and sigma_3 the maximum |z| is 1.9 (Eq. 13), 4.7 step-h / 2.2 Richardson (Eq. 15), 8.4 step-h / 2.2 Richardson (Eq. 18); all these rows are accepted with the truncation allowance.

## Exp 3. Propagation of strong convexity: Corollary 2.10 and Eq. (22)

Setup: f = x^2/2 (mu = 1); case A sigma = 1 + 0.4 tanh x (bound mu inf sigma^2 / sup sigma^2 = 0.1837); case B sigma^2 = 2 + sin x (rho = -1; bound e^{-t/2}); t in {0.1, 0.5, 1, 2}.
Files: `exp3_bounds_summary.csv`, `exp3_ratio_eq22.csv`, `exp3_second_derivative_by_x.csv`, `exp3_strong_convexity.png`.

| Metric | Result | Verdict |
|---|---|---|
| Cor. 2.10(2), case A: (P_t f)'' >= 0.1837 | grid minimum 0.973, 0.905, 0.856, 0.798 for t = 0.1, 0.5, 1, 2; 0 violations | reproduced |
| Cor. 2.10(3), case B: (P_t f)'' >= e^{-t/2} | grid minimum 0.955, 0.828, 0.734, 0.641 vs bound 0.951, 0.779, 0.607, 0.368; 0 violations | reproduced |
| Eq. (22), case B: E[sigma^2(M_t^x)]/sigma^2(x) >= e^{-t/2} at x in {-2,-1,0,1,2} | 0 violations of 20 (t, x) entries | reproduced |
| Identity (Eq. 18) vs finite differences | max \|z\| = 1.56 | reproduced |
| Conservativeness of the bounds | grid minimum / ratio bound: 5.3 to 4.3 (A), 2.9 to 1.9 (B); grid minimum / e^{rho t/2} (case B, rho = -1): 1.003 (t = 0.1) to 1.74 (t = 2) | reproduced (ratio bound conservative; semiconvexity bound nearly tight for small t) |

The numerical c(t) (minimum over the grid of E[sigma^2(M_t)/sigma^2(x)]) equals the grid minimum of (P_t f)'' for f = x^2/2 (column `c_t_grid`); a grid minimum overestimates the infimum over all x.

## Exp 4. Time-inhomogeneous diffusions (Lemmas 3.1, 3.2, 3.5, Theorem 3.7)

Setup: sigma^2(t,x) = a(t) + b(t) sin x, a = 2 + 0.4 cos(2 pi t/T), b = 0.3 cos(2 pi t/T), T = 1, Euler step T/512. Files: `exp4_convexity_summary.csv`, `exp4_convexity_by_x.csv`, `exp4_identities_summary.csv`,
`exp4_identities_by_x.csv`, `exp4_l2_summary.csv`, `exp4_l2_by_x.csv`, `exp4_l2_slopes.csv`, `exp4_assumption_constants.csv`, `exp4_l2_convergence.png`.

| Metric | Result | Verdict |
|---|---|---|
| Lemma 3.1: convexity for n = 2, 4, 8 pieces (f = \|x\|, (x-1)^+, x^4/12) | 135 of 135 second differences non-negative; smallest z = 56.6 (min over summary rows) | reproduced |
| Eq. (33), n = 2, 4, g2, g3 | 136 of 136 (n = 2, 4; g2, g3; 17 points; fd and Richardson) within the band; max \|z\| = 1.76 | reproduced |
| Theorem 3.7 / Eq. (36), g2, g3 | 68 of 68 (g2, g3; fd and Richardson) within the band; max \|z\| = 2.20 | reproduced |
| Lemma 3.2: E\|M^(n) - M\|^2 decays with n | snapshot 3.9e-2 (n=2) to 3.5e-5 (n=64), local average 1.3e-2 to 1.1e-5; log-log slopes -2.01 (snapshot), -2.02 (local average) | reproduced |
| Local-average at least as fast as snapshot | ratio local-average/snapshot error between 0.26 and 0.34 for every n; same slope | reproduced (smaller constant, equal rate) |
| Assumption 3.6 constants and condition (32) | M = 2.348, K = 1.029, sigma^2 in [1.3, 2.7]; max sigma^2(t_{k-1},x)/sigma^2(t_k,x) = 2.08, 1.54, 1.33, 1.16, 1.08, 1.04 for n = 2..64, below exp(M T/n) = 3.23, 1.80, 1.34, 1.16, 1.08, 1.04 | reproduced |

## Exp 5. Time-inhomogeneous strong convexity and change of measure (Proposition 3.9, Remark 3.10, Eq. 47)

Setup: sigma^2 = a(t)(2 + sin x), a = 1 + 0.3 cos(2 pi t/T); f = x^2/2 (mu = 1); T in {1, 0.5}; Eq. (47) also for f = x^2/2 + 0.5 x^4/12. Files: `exp5_bounds.csv`, `exp5_rho_integrals.csv`, `exp5_identities_summary.csv`, `exp5_identities_by_x.csv`.

| Metric | Result | Verdict |
|---|---|---|
| Prop. 3.9: (P_T f)'' >= exp(int rho / 2) | grid minimum 0.7342 (Eq. 36), 0.7337 (Eq. 47), 0.7346 (finite difference) vs bound 0.6065 at T = 1; 0.828, 0.828, 0.830 vs 0.7788 at T = 0.5; 0 estimates more than 3 SE below the bound | reproduced |
| Prop. 3.9 bound tighter than the constant-rho_min bound exp(rho_min T/2) | 0.6065 > 0.5220 (T = 1); 0.7788 > 0.7225 (T = 0.5); int rho = -1, -0.5 as predicted | reproduced |
| Eq. (47) vs finite differences (both f) | 136 of 136 (2 horizons, 2 f, 17 points, fd and Richardson) within the band; max \|z\| = 2.18 | reproduced |
| Eq. (36) vs finite differences (both f) | 136 of 136 within the band; max \|z\| = 2.29 | reproduced |

## Exp 6. Convex-order comparison of ordered volatilities (Section 4)

Setup: pair 1 sigma^2 = 1 vs 2 + sin x; pair 2 sigma^2 = 1 vs 1.5 + 0.5 cos(2 pi t/T); five convex test functions; identical start M_0 = M_bar_0 = 0 ("gap") and mean-preserving-spread start for the larger-volatility diffusion ("spread"); theta-sensitivity sigma_bar^2 = 1 + theta (1 + sin x).
Coupled paths (variance reduction only). Files: `exp6_comparison.csv`, `exp6_summary.csv`, `exp6_theta_gap.png`.

| Metric | Result | Verdict |
|---|---|---|
| Delta_f >= 0 (identical start), both pairs, all five f | 10 of 10 positive, smallest Delta 0.059 (z = 69) | reproduced |
| Convex-order step from the initial law (spread start) | 10 of 10 positive, smallest Delta 0.048 (z = 32) | reproduced |
| Gap grows with the volatility gap theta (f = \|x\|) | Delta = 0.093, 0.175, 0.316 for theta = 0.25, 0.5, 1 (all z > 450) | reproduced |

## Deviations from the paper

- The paper gives no simulation design: volatility functions, test functions, grids, number of paths, time steps, finite-difference step h = 0.05, acceptance band of 3 standard errors, and seeds are design choices (see `src/config.py`).
- Exp 1, model B uses sigma_B = 1 + (0.4/pi) arctan x with Euler-Maruyama paths interpolated linearly at the random time T_n; for sigma = 1 the exact representation x + sqrt(T_n) Z is used (and Euler as comparison). The O(dt) bias of this scheme is not analysed in the paper.
- Exp 4 and exp 5 use an Euler step T/512 ~ 1.95e-3 (partitions of size 2^k are exact on this grid) instead of a round value 2e-3.
- Finite differences carry an O(h^2) bias, so the acceptance criterion in exp 2-5 is |LHS - RHS| <= 3 SE + a truncation allowance estimated from the difference between the step-h and Richardson second differences (`truncation_allowance` in `src/identities.py`); a Richardson variant is reported besides the step-h variant. Exp 2 shows 6 rows outside this band (constant sigma, g3/g4 in Eq. 15; see Exp 2), which are finite-difference errors, not violations of the identities.
- Exp 1: the observed convergence order is n^-1 instead of the n^-1/2 scale inferred from Var(T_n) = T^2/n; the paper states no rate. The cause is isolated by the deterministic quadrature (see Exp 1).
- Exp 3: infima and suprema of sigma^2 are taken from the analytic range of the chosen parametric volatility; c(t) is a minimum over the grid and overestimates the infimum over all x.
- Exp 6: the coupling of the two diffusions is used only for variance reduction; the theorem compares marginal laws.

## Not reproduced

- Convergence rate n^-1/2 of the Erlang approximation in Exp 1 (observed n^-1; see the table of Exp 1). The paper states no rate.
- The paper reports no numerical results, so there are no numerical values of the paper to compare against. Moment bounds with the constant C_p (Lemma 2.1, Eqs. 7-8, 10-11) are not checked because the constant is not explicit in the paper.
