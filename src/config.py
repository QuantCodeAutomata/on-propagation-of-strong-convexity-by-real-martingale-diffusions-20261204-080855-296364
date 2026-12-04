"""All experiment parameters (module-level variables).

Each variable carries its meaning, unit and source. Paper sections refer to
Backhoff, Ley, Unterberger, "On propagation of (strong-)convexity by real
martingale diffusions". The paper reports no numerical values for the
simulation design below (volatilities, grids, sample sizes, step sizes); these
are experimental design choices and are marked "not specified in the paper".
"""

# --------------------------------------------------------------------------
# Common Monte Carlo design
# --------------------------------------------------------------------------
N_PATHS_PAPER = 200_000  # Monte Carlo paths per configuration; not specified in the paper
N_PATHS_RUN = 200_000  # executed number of paths (equal to the design value)
CHUNK_SIZE = 50_000  # paths simulated at once to bound memory; implementation choice
EXP2_CHUNK_SIZE = 20_000  # paths per chunk in exp 2 (85 starting points x 6 clocks per path); implementation choice
Z_THRESHOLD = 3.0  # acceptance band in standard errors; not specified in the paper
X_GRID_MIN = -2.0  # lower end of the grid of starting points; not specified in the paper
X_GRID_MAX = 2.0  # upper end of the grid of starting points; not specified in the paper
X_GRID_STEP = 0.25  # spacing of the grid of starting points; not specified in the paper
FD_STEP = 0.05  # step h of central second differences in exp 2-5; not specified in the paper
RESULTS_DIR = "results"  # output directory for aggregate tables and static figures

# --------------------------------------------------------------------------
# Experiment 1: Erlang method of stages (Lemma 2.4, Theorem 2.5)
# --------------------------------------------------------------------------
EXP1_SEED = 20261201  # base seed of the PCG64 streams; not specified in the paper
EXP1_T = 1.0  # evaluation time T; not specified in the paper
EXP1_DT = 1e-3  # Euler-Maruyama step for the state-dependent volatility; not specified in the paper
EXP1_STAGES = (1, 2, 5, 10, 20, 50, 100)  # Erlang shapes n; not specified in the paper
EXP1_CONVEXITY_STAGES = (2, 10, 50)  # n at which R^n_{n/T} f is checked for convexity
EXP1_H = 0.25  # step h of the discrete second difference (= grid spacing)
EXP1_ARCTAN_AMPLITUDE = 0.4  # sigma_B(x) = 1 + (0.4/pi) arctan(x); not specified in the paper

# --------------------------------------------------------------------------
# Experiment 2: resolvent equation and second-derivative identities
# (Lemmas 2.2, 2.7, 2.8)
# --------------------------------------------------------------------------
EXP2_SEED = 20261202  # base seed; not specified in the paper
EXP2_DT = 1e-3  # Euler-Maruyama step; not specified in the paper
EXP2_LAMBDAS = (1.0, 2.0, 5.0)  # rates of the exponential clock; not specified in the paper
EXP2_TIMES = (0.25, 0.5, 1.0)  # deterministic times t of Eq. (18); not specified in the paper
EXP2_SIGMAS = ("const", "tanh", "sqrt2sin")  # sigma_1, sigma_2, sigma_3 of the design
EXP2_FUNCTIONS = ("g1", "g2", "g3", "g4")  # test functions of the design

# --------------------------------------------------------------------------
# Experiment 3: propagation of strong convexity (Corollary 2.10, Eq. 22)
# --------------------------------------------------------------------------
EXP3_SEED = 20261203  # base seed; not specified in the paper
EXP3_DT = 1e-3  # Euler-Maruyama step; not specified in the paper
EXP3_TIMES = (0.1, 0.5, 1.0, 2.0)  # times t; not specified in the paper
EXP3_MU = 1.0  # strong-convexity modulus of f(x) = x^2/2
EXP3_RHO_B = -1.0  # semiconvexity parameter of sigma_B^2 = 2 + sin x (second derivative -sin x >= -1)
EXP3_CASE_A_INF_SIGMA2 = 0.36  # inf of (1 + 0.4 tanh x)^2 over the closure of its range
EXP3_CASE_A_SUP_SIGMA2 = 1.96  # sup of (1 + 0.4 tanh x)^2 over the closure of its range
EXP3_RATIO_POINTS = (-2.0, -1.0, 0.0, 1.0, 2.0)  # starting points for the Eq. (22) ratio table

# --------------------------------------------------------------------------
# Experiment 4: time-inhomogeneous diffusions (Lemmas 3.1, 3.2, 3.5, Theorem 3.7)
# --------------------------------------------------------------------------
EXP4_SEED = 20261204  # base seed; not specified in the paper
EXP4_T = 1.0  # terminal time T; not specified in the paper
EXP4_CHUNK_SIZE = 20_000  # paths per chunk in exp 4 (up to 272 coupled starting points per path); implementation choice
EXP4_N_STEPS = 512  # Euler steps on [0, T] (dt = T/512 ~ 1.95e-3, divisible by every partition size used)
EXP4_A_MEAN = 2.0  # a(t) = 2 + 0.4 cos(2 pi t / T): mean level; not specified in the paper
EXP4_A_AMPLITUDE = 0.4  # amplitude of a(t); not specified in the paper
EXP4_B_AMPLITUDE = 0.3  # b(t) = 0.3 cos(2 pi t / T): amplitude; not specified in the paper
EXP4_CONVEXITY_PIECES = (2, 4, 8)  # numbers of pieces n of Lemma 3.1 check
EXP4_PRODUCT_PIECES = (2, 4)  # numbers of pieces n of the product formula (Eq. 33) check
EXP4_L2_PIECES = (2, 4, 8, 16, 32, 64)  # numbers of pieces n of the Lemma 3.2 convergence study
EXP4_L2_STARTS = (-2.0, -1.0, 0.0, 1.0, 2.0)  # starting points of the L2 study (subset of the grid)
EXP4_H = 0.25  # step of the discrete second difference in the convexity check (grid spacing)
EXP4_BOUND_GRID = 2001  # points per axis of the (t, x) grid used to estimate M and K (Assumption 3.6)
EXP4_BOUND_X_RANGE = 20.0  # x in [-range, range] for the constants M and K

# --------------------------------------------------------------------------
# Experiment 5: time-inhomogeneous strong convexity (Proposition 3.9, Remark 3.10)
# --------------------------------------------------------------------------
EXP5_SEED = 20261205  # base seed; not specified in the paper
EXP5_TIMES = (1.0, 0.5)  # horizons T; not specified in the paper
EXP5_PERIOD = 1.0  # period of a(t) = 1 + 0.3 cos(2 pi t / period); not specified in the paper
EXP5_A_AMPLITUDE = 0.3  # amplitude of a(t); not specified in the paper
EXP5_DT_STEPS_PER_UNIT = 512  # Euler steps per unit time (dt ~ 1.95e-3); not specified in the paper
EXP5_CHUNK_SIZE = 20_000  # paths per chunk in exp 5; implementation choice
EXP5_MU = 1.0  # strong-convexity modulus of f(x) = x^2/2
EXP5_QUARTIC_WEIGHT = 0.5  # weight w in f(x) = x^2/2 + w x^4/12 for the non-trivial Eq. (47) check

# --------------------------------------------------------------------------
# Experiment 6: convex-order comparison (Section 4)
# --------------------------------------------------------------------------
EXP6_SEED = 20261206  # base seed; not specified in the paper
EXP6_T = 1.0  # terminal time T; not specified in the paper
EXP6_DT = 1e-3  # Euler-Maruyama step; not specified in the paper
EXP6_CHUNK_SIZE = 50_000  # paths per chunk in exp 6; implementation choice
EXP6_PAIR2_MEAN = 1.5  # sigma_bar^2(t,x) = 1.5 + 0.5 cos(2 pi t / T) (pair 2): mean level; not specified in the paper
EXP6_PAIR2_AMPLITUDE = 0.5  # amplitude of the pair-2 volatility; not specified in the paper
EXP6_THETAS = (0.25, 0.5, 1.0)  # volatility-gap scalings in sigma_bar^2 = 1 + theta (1 + sin x)
EXP6_SPREAD_POINTS = (-1.0, 0.0, 1.0)  # support of the mean-preserving-spread initial law
EXP6_SPREAD_WEIGHTS = (0.25, 0.5, 0.25)  # probabilities of the three-point initial law
