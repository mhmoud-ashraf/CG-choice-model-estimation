# Ranking-based Choice Model Estimation

This project estimates customer choice from observed assortment-level purchase shares. Each customer follows a preference ranking and selects the highest-ranked available option, including the no-purchase option. The estimator fits a mixture of rankings by minimizing the sum of absolute errors in the observed shares.

Eyad Moria and Mahmoud Elsayed (me) developed the project as *Machine Learning-Driven Column Generation in Assortment Optimization* as our final project for **IE 3051: Large-Scale and Computational Optimization**. This project proposes learning which columns to retain. The implemented experiments compare exhaustive enumeration, two exact column-generation methods, and a penalized mixed-integer selector. The learned selector remains future work. The fitted model estimates demand for assortment optimization.

## Benchmark at a glance

Both exact column-generation variants matched the exhaustive LP objective within `1e-6` on **all 180 seeded cases**. Exhaustive LP had the lowest median runtime (8.6 ms), while multiple pricing had the lowest 90th-percentile runtime (135 ms). The penalized MILP selector matched the reference in 136 cases; it is not a learned selector.

![Benchmark chart: single pricing and multiple pricing match the exhaustive LP in 180 of 180 cases; penalized selection matches in 136. Exhaustive LP has the lowest median runtime, while multiple pricing has the lowest 90th-percentile runtime.](docs/benchmark-overview.svg)

Source: [Summary.csv](Summary.csv). Runtime markers show the median and nearest-rank 90th percentile of the recorded `Time(...)` values. Agreement counts compare absolute training objective differences to exhaustive LP on the same cases.

## Quick start

Use Python 3.10 or later. From the repository root on macOS or Linux, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python CompareSolvers.py --output results/quick.csv
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. All current solvers use SciPy/HiGHS and work without a commercial solver license.

## Methods

| CSV label | Method | Training objective guarantee |
| --- | --- | --- |
| `GB` | Exhaustive LP over all distinct observed-choice columns | Reference optimum |
| `CGSP` | Exact pricing, one improving column per iteration | Full LP optimum within tolerance |
| `CGMP` | Exact pricing, up to five distinct improving columns per iteration by default | Full LP optimum within tolerance |
| `CGMPSub` | Multiple pricing followed by penalized MILP subset selection | Can stop early when the penalty outweighs the improvement in the current batch |

The historical `GB` label and `GurobiSolver.py` entry point are retained for continuity. See the [model formulation, pseudocode, and verification notes](docs/methodology.md).

## Reproduce the experiments

```sh
python CompareSolvers.py --full
python -m nbconvert --to html --execute Visualization.ipynb
```

The full grid runs 180 seeded cases and writes `Summary.csv`. The notebook reads that file and reports training and validation L1 error, elapsed time, iterations, and column counts. Use `--help` to customize the grid and output path.

Single and multiple pricing matched the exhaustive objective within `1e-6` in all 180 cases. Penalized selection stopped on its column penalty in 45 cases. See [Summary.csv](Summary.csv) for the recorded results.

Each instance samples distinct nonempty product sets and generates 10,000 synthetic choices per assortment with independent 80% training and 20% validation samples drawn uniformly over the available alternatives. For $n$ products, there are at most $2^n-1$ distinct nonempty assortments. The presentation's preliminary 205 runs are preserved in [HistoricalSummary.csv](HistoricalSummary.csv). The revised generator treats assortments as sets, which removes infeasible grid entries and changes the draws for the same seeds. Compare methods within each run.

Runtime includes model construction and optimization. `nCols` counts distinct LP columns, including those with zero fitted weight. `Gap(GB-…)` is the exhaustive training error minus the named method's training error. Validation uses held-out synthetic purchases from the same assortments.

## Use a fitted model

```python
from CG_SinglePricing import ColGenSP
from InstanceGenerator import Instance

instance = Instance(4, 5, seed=42).generate_instance()
model = ColGenSP(instance).CG_solve()
print(model.objVal, model.validation_error)
print(model.probabilities)  # Keys are (option, assortment).
```

