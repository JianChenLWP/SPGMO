"""Run one or more benchmark groups and save each accepted endpoint.

The elapsed times cover the solver call, including its stopping test.
The row numbered start in an endpoint file corresponds to that start in results.csv.
"""

import argparse
import csv
import os
import sys
from collections import Counter
from datetime import datetime
from importlib import import_module
from pathlib import Path
from time import perf_counter, process_time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np

if __package__:
    from .paper_output import METHODS, ORDINARY_METHODS, ORDINARY_STATUSES, PS_DATASETS, PS_PROBLEMS, export_group
else:
    from paper_output import METHODS, ORDINARY_METHODS, ORDINARY_STATUSES, PS_DATASETS, PS_PROBLEMS, export_group

BASE = Path(__file__).resolve().parents[1]
SEED = 1110
ALIASES = {"Imb1": "JOS_ill1", "Imb2": "JOS_ill2"}
MMAN1_PROBLEMS = [f"MMAN1_{n}" for n in (100, 200, 500)]
GROUPS = {
    "ordinary": (1e-6, 500,
                 "DD1 DEB Far1 FDS FF1 Hil1 Imb1 Imb2 VU1 WIT1 WIT2 WIT3".split() + MMAN1_PROBLEMS,
                 ORDINARY_METHODS),
    "qp": (1e-4, 3000, ["QP" + c for c in "abcdefgh"], METHODS["qp"]),
    "ps": (1e-6, 2000, list(PS_PROBLEMS), METHODS["ps"]),
}
METRICS = ("residual_lower", "residual_upper", "nfev", "ngev", "inner_calls",
           "inner_iters", "inner_evals", "refinements", "max_gap_ratio")
FIELDS = ("problem", "method", "start", "seed", "bb_seed", "tol", "max_iter",
          "status", "converged", "iterations", *METRICS, "seconds", "cpu_seconds", "message")


def local_module(folder, name):
    module = import_module(name)
    if Path(module.__file__).resolve() != BASE / folder / (name + ".py"):
        raise ImportError(f"Expected {folder}/{name}.py, imported {module.__file__}")
    return module


def _progress(records, total):
    """Show measured work even if some attempts did not converge."""
    if not records:
        return f"iter=-- feval=-- time(ms)=-- recorded=0/{total}"
    it, nf, ms = np.mean(records, axis=0)
    return f"iter={it:.2f} feval={nf:.2f} time(ms)={ms:.2f} recorded={len(records)}/{total}"


def ordinary_endpoint(func, result, tol, limit):
    """Validate a first-hit run before recording or rechecking its endpoint."""
    status, k = result.status, len(result.trajectory) - 1
    if status not in ORDINARY_STATUSES:
        raise ValueError(f"Unknown ordinary status: {status}")
    if status in {"converged", "max_iter"} and not (
            0 <= result.residual_lower <= result.residual_upper < np.inf
            and 0 <= result.max_gap_ratio <= 1):
        raise ValueError("Invalid ordinary residual bounds or subproblem gap")
    if status == "converged" and not (
            result.first_hit == k and 0 <= k <= limit and result.residual_upper <= tol):
        raise ValueError("Inconsistent ordinary first hit")
    if status == "max_iter" and not (
            result.first_hit is None and k == limit and result.residual_lower > tol):
        raise ValueError("Inconsistent ordinary iteration cap")
    x = result.trajectory[-1]
    domain = getattr(func, "smooth_domain", None)
    if not np.isfinite(x).all() or (domain is not None and not domain(x)):
        if status in {"converged", "max_iter"}:
            raise ValueError("Ordinary endpoint outside the smooth domain")
        return None
    return x


def run_group(group, selected, args, folder):
    tol, limit, _, methods = GROUPS[group]
    if group == "ps" and args.max_iter is not None and args.max_iter > limit:
        raise ValueError(f"Portfolio experiments are capped at {limit} outer iterations")
    limit = args.max_iter or limit
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "endpoints").mkdir()
    (folder / "objectives").mkdir()
    with (folder / "results.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for name in selected:
            func = local_module("Problems", ALIASES.get(name, name))
            # RandomState reproduces the original np.random.seed/rand starts.
            rng = np.random.RandomState(SEED)
            starts = func.width * rng.rand(args.starts, func.dim) + func.interval_start
            if group == "ps":
                starts /= starts.sum(axis=1, keepdims=True)
            np.savetxt(folder / f"starts_{name}.txt", starts)
            for label, module_name in methods.items():
                method = local_module("methods", module_name)
                endpoints = np.full_like(starts, np.nan)
                objectives = np.full((args.starts, len(func.Val(starts[0]))), np.nan)
                statuses = Counter()
                measurements = []
                for i, x0 in enumerate(starts):
                    # Independent of the number of earlier iterations and the
                    # method order. Keep the BB perturbation separate from x0.
                    bb_seed = SEED + i + 1
                    np.random.seed(bb_seed)
                    row = dict(problem=name, method=label, start=i+1, seed=SEED,
                               bb_seed=bb_seed, tol=tol, max_iter=limit)
                    try:
                        x_start = x0.copy()
                        cpu_start = process_time()
                        start = perf_counter()
                        try:
                            result = method.MGD(func, x_start, tol, limit, return_info=True,
                                                record_residuals=False)
                        finally:
                            row["seconds"] = perf_counter() - start
                            row["cpu_seconds"] = process_time() - cpu_start
                        row.update(status=result.status, iterations=len(result.trajectory)-1,
                                   message=getattr(result, "message", ""))
                        row.update({field: getattr(result, field) for field in METRICS})
                        x = (ordinary_endpoint(func, result, tol, limit)
                             if group == "ordinary" else result.trajectory[-1])
                        if x is not None:
                            values = func.Val(x)
                            if group != "ps":
                                values = values + func.g(x)
                            if not np.all(np.isfinite(x)) or not np.all(np.isfinite(values)):
                                raise FloatingPointError("Nonfinite endpoint or objective")
                            endpoints[i], objectives[i] = x, values
                    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                        row.update(status="error", message=f"{type(exc).__name__}: {exc}")
                        print(f"{name} {label} start {i+1}: {row['message']}", file=sys.stderr)
                    row["converged"] = int(row["status"] == "converged")
                    writer.writerow(row)
                    statuses[row["status"]] += 1
                    if "iterations" in row and "nfev" in row:
                        measurements.append((row["iterations"], row["nfev"], row["seconds"] * 1000))
                    if row["status"] in {"accuracy_failure", "domain_failure", "stagnation"}:
                        print(f"{name} {label} start {i+1}: {row['message']}", file=sys.stderr)
                stream.flush()
                filename = f"{label}_{name}.txt"
                np.savetxt(folder / "endpoints" / filename, endpoints)
                np.savetxt(folder / "objectives" / filename, objectives)
                print(group, name, label, _progress(measurements, args.starts),
                      f"success rate={statuses['converged'] / args.starts:.2%}",
                      dict(statuses), flush=True)
    export_group(folder, args.data_dir, group, selected, methods, args.starts)


def main(group=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if group is None:
        parser.add_argument("--group", choices=(*GROUPS, "all"), default="all")
    parser.add_argument("--starts", type=int, default=200)
    parser.add_argument("--max-iter", type=int, help="override each group's iteration cap")
    parser.add_argument("--problems", nargs="+", help="e.g. DD1 Imb1 QPa FF25a")
    parser.add_argument("--out", type=Path, help="directory for the additional run archive only")
    parser.add_argument("--data-dir", type=Path, default=BASE / "data",
                        help="destination for original filenames and tables (default: project data/)")
    args = parser.parse_args()
    if args.starts < 1 or (args.max_iter is not None and args.max_iter < 1):
        parser.error("--starts and --max-iter must be positive")
    group = group or args.group
    groups = list(GROUPS) if group == "all" else [group]
    aliases = {module: label for label, module in ALIASES.items()}
    wanted = {aliases.get(p, p) for p in (args.problems or [])}
    unknown = wanted - {p for g in groups for p in GROUPS[g][2]}
    if unknown:
        parser.error(f"unknown problems for {group}: {sorted(unknown)}")
    selected = {g: [p for p in GROUPS[g][2] if not wanted or p in wanted] for g in groups}
    if selected.get("ps") and args.max_iter and args.max_iter > GROUPS["ps"][1]:
        parser.error(f"Portfolio experiments allow at most {GROUPS['ps'][1]} iterations")
    root = (args.out or BASE / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    args.data_dir = args.data_dir.resolve()
    if root.is_relative_to(BASE / "data"):
        parser.error("Use --data-dir for original files and --out for a separate run archive")
    for g, names in selected.items():
        if names and (root / g).exists():
            parser.error(f"{root / g} exists; choose a fresh --out")
    sys.path[:0] = [str(BASE / "methods"), str(BASE / "Problems")]
    print("Replacing same-named experiment files in", args.data_dir, flush=True)
    print("Additional per-start records in", root, flush=True)
    for g, names in selected.items():
        if names:
            run_group(g, names, args, root / g)


if __name__ == "__main__":
    main()
