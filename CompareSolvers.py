"""Compare exhaustive LP, single pricing, multiple pricing and subset selection."""

import argparse
import csv
from itertools import product
from pathlib import Path
from time import perf_counter

from CG_MultiplePricing import ColGenMP
from CG_SinglePricing import ColGenSP
from InstanceGenerator import Instance
from OptColSelect import CGColSelect
from choice_model import ExhaustiveSolver


def compare(instance, count, penalty):
    start = perf_counter()
    baseline = ExhaustiveSolver(instance).build_model().optimize()
    row = {"ObjVal(GB)": baseline.objVal, "ValL1(GB)": baseline.validation_error,
           "Time(GB)": perf_counter() - start, "nCols(GB)": baseline.n_columns}
    for label, solver in (
        ("CGSP", ColGenSP(instance)),
        ("CGMP", ColGenMP(instance, count)),
        ("CGMPSub", CGColSelect(instance, count, penalty)),
    ):
        model = solver.CG_solve()
        gap = baseline.objVal - model.objVal
        if gap > 1e-6 or (abs(gap) > 1e-6 and
                          (penalty == 0 or solver.stop_reason != "column penalty")):
            raise RuntimeError(f"{label} disagrees with the exhaustive LP by {gap:.6g}")
        row.update({
            f"ObjVal({label})": model.objVal, f"ValL1({label})": model.validation_error,
            f"Time({label})": solver.Runtime, f"nCols({label})": model.n_columns,
            f"K({label})": solver.iter, f"Gap(GB-{label})": gap,
            f"Stop({label})": solver.stop_reason,
        })
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="run the full feasible benchmark grid")
    parser.add_argument("--products", type=int, nargs="+")
    parser.add_argument("--assortments", type=int, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--customers", type=int, default=10000)
    parser.add_argument("--n-pricing", type=int, default=5)
    parser.add_argument("--penalty", type=float, default=0.001)
    parser.add_argument("--output", type=Path, default=Path("Summary.csv"))
    args = parser.parse_args()

    products = args.products or ([2, 3, 4, 5, 6, 8] if args.full else [2, 3, 5])
    assortments = args.assortments or ([2, 3, 4, 5, 10, 15, 20, 25] if args.full else [2, 5])
    seeds = args.seeds or ([0, 42, 68, 84, 100] if args.full else [0, 42])
    if min(products) < 1 or min(assortments) < 1 or args.customers < 2:
        parser.error("products and assortments must be positive and customers at least two")
    if args.n_pricing < 1 or not 0 <= args.penalty < float("inf"):
        parser.error("pricing count must be positive and penalty finite and nonnegative")
    cases = [(n, m, seed) for n, m, seed in product(products, assortments, seeds) if m < 2**n]
    if not cases:
        parser.error("the grid contains no feasible instances")

    rows = []
    for index, (n, m, seed) in enumerate(cases, start=1):
        instance = Instance(n, m, args.customers, seed).generate_instance()
        results = compare(instance, args.n_pricing, args.penalty)
        rows.append({"Instance": index, "N": n, "M": m, "Seed": seed, **results})
        print(f"[{index}/{len(cases)}] N={n} M={m} seed={seed} "
              f"baseline={results['ObjVal(GB)']:.6f} subset={results['ObjVal(CGMPSub)']:.6f}",
              flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} cases to {args.output}")


if __name__ == "__main__":
    main()
