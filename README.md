# Scaled Proximal Gradient Methods for Multiobjective Optimization

Numerical experiments for *Scaled Proximal Gradient Methods for Multiobjective Optimization: Objective Imbalance, Improved Linear Convergence and Nesterov's Acceleration* by Jian Chen, Hao Luo, Liping Tang and Xinmin Yang.

## Reproduce the experiments

From the repository root, use Python 3.11 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python test/test_all.py --plan
python test/test_all.py
```

The last command runs 34,400 solver calls for the tables, followed by separate plotting runs. The full experiment can take several hours. Each problem uses 200 shared starting points with seed 1110. The stopping test uses the unscaled proximal residual in Definition 4. The solver uses warm-started spectral projected gradient iterations with a primal–dual gap check.

| Paper | Examples | Methods | Tolerance | Iteration limit |
|---|---:|---:|---:|---:|
| Section 6.1, Table 2, Figures 1–2 | 15 | 4 | 1e-6 | 500 |
| Section 6.2, Table 4, Figures 3–6 | 8 | 6 | 1e-4 | 3000 |
| Section 6.3, Table 6, Figures 7–8 | 16 | 4 | 1e-6 | 2000 |

For a single group, run `python test/test_ordinary.py`, `python test/test_QP.py`, or `python "test/test_portfolio selection.py"`. The ordinary identifiers MPG-Explicit and SPGMO-Explicit correspond to PGMO_ex and SPGMO_ex in the paper.

## Inputs and outputs

- `Problems/` defines the objectives and starting distributions. QP matrices are generated from the fixed seed. QPa–QPd scale the complete first objective by 1, 10, 100 and 1000.
- `Problems/ff_benchmark_data/` contains the monthly returns and the exact statistics used by the solvers. FF25, FF32, FF48 and FF100MEOP cover all 657 months from July 1971 through March 2026. Data sources are listed in [dataset_information.csv](Problems/ff_benchmark_data/dataset_information.csv).
- `data/Profile/Summary*.csv` reports mean work, mean wall-clock time in milliseconds and success fractions over all starts. `Results*.csv` gives individual runs. Solver timing includes the stopping test and excludes file I/O and plotting. Unsuccessful runs have infinite performance ratios.
- `data/Ordinary/`, `data/QP/` and `data/PS/` contain the generated endpoints. The profiles, purity plots, objective-space plots and residual curves are written to `data/Profile/`, `data/Metric/`, `data/Picture/` and `data/error/`. Purity uses feasible converged endpoints and complete objectives. The error plots use starting point 3 for all methods on each problem.

The default run replaces matching outputs in `data/` and keeps per-start records in a new `runs/` directory. To use a separate output directory, pass `--data-dir PATH`. Use `--no-plots` for tables only.
