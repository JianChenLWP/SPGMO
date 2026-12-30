"""Run the paper's three benchmark groups and generate Figures 1--8."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    # Configure the numerical libraries before importing NumPy. Serial timing
    # covers only MGD, excluding illustration runs.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["MPLBACKEND"] = "Agg"

if __package__:
    from .paper_runs import BASE, GROUPS, SEED, run_group
    from .paper_output import LAYOUT
else:
    from paper_runs import BASE, GROUPS, SEED, run_group
    from paper_output import LAYOUT

import numpy as np


def show_plan(starts, cap):
    total = 0
    for group, (tol, budget, problems, methods) in GROUPS.items():
        directory, prefix, suffix, _, labels = LAYOUT[group]
        count = starts * len(problems) * len(methods)
        total += count
        print(f"{group}  {len(problems)} problems x {len(methods)} methods x {starts} starts"
              f" = {count}  tol={tol:g}  max_iter={cap or budget}")
        print("  " + ", ".join(problems))
        print("  " + ", ".join(f"{label} ({module}.py)"
                               for label, module in zip(labels, methods.values(), strict=True)))
        print(f"  {directory}/{prefix}<method><problem>   Profile/*{suffix}"
              f"   matrices {starts * len(problems)} x {len(methods)}")
    print(f"Total runs = {total}  seed = {SEED}", flush=True)


def draw_all(root, data, starts, cap, curves):
    """Run each plotting entry with the same data directory and no GUI."""
    def call(script, *args):
        subprocess.run([sys.executable, "-B", str(BASE / script), *map(str, args)],
                       cwd=BASE, check=True,
                       env=dict(os.environ, MPLBACKEND="Agg", MPC_RUN_ARCHIVE=str(root)))

    common = ("--data-dir", data, "--no-show")
    for group in GROUPS:
        tag = "" if group == "ordinary" else "_" + group.upper()
        call(f"data/Profile/profile{tag}.py", *common)
        call(f"data/Metric/Purity{tag}.py", *common)
    call("data/Picture/Compute Objective_QP.py", *common, "--problems", "QPe", "QPf", "QPg", "QPh")
    if curves:
        # Generate the histories outside the timed benchmark.
        error_dir = data / "error"
        options = ["--output-dir", error_dir, "--no-show"]
        if cap:
            options += ["--max-iter", cap]
        if starts < 3:
            options += ["--start", 1]
        call("data/error/plot_norm4.py", "--archive", root, *options)
        call("data/error/definition4_curves.py", *options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--starts", type=int, default=200, help="starts per problem (default 200)")
    mode.add_argument("--redraw", type=Path, help="regenerate figures from an existing test_all batch")
    parser.add_argument("--plan", action="store_true", help="list problems, methods and paths only")
    parser.add_argument("--out", type=Path, help="new run archive, default runs/<timestamp>")
    parser.add_argument("--data-dir", type=Path, help="override data destination")
    parser.add_argument("--no-plots", action="store_true", help="write tables and raw data only")
    parser.add_argument("--no-curves", action="store_true", help="skip residual curves")
    args = parser.parse_args(argv)
    default_data = (BASE / "data").resolve()
    if args.redraw:
        if args.out or args.data_dir or args.no_plots:
            parser.error("--redraw uses the batch's saved paths and requires plotting")
        root = args.redraw.resolve()
        config = json.loads((root / "batch.json").read_text(encoding="utf-8"))
        args.starts, args.max_iter = config["starts"], config["max_iter"]
        data = Path(config["data_dir"])
    else:
        if not 1 <= args.starts <= 200:
            parser.error("--starts must be in [1, 200]")
        args.max_iter = None
        root = (args.out or BASE / "runs" / datetime.now().strftime("all_%Y%m%d_%H%M%S_%f")).resolve()
        data = (args.data_dir or (default_data if args.starts == 200 else root / "data")).resolve()
        if root.is_relative_to(default_data) or root.is_relative_to(data):
            parser.error("Use a separate run archive outside the data destination")
        if args.starts != 200 and data == default_data:
            parser.error("Short tests use an isolated data directory. Omit --data-dir.")
        if any((root / g).exists() for g in GROUPS) or (root / "batch.json").exists():
            parser.error(f"Existing batch at {root}. Use a fresh --out or --redraw.")
    args.data_dir = data
    show_plan(args.starts, args.max_iter)
    print("Data:", data, "\nArchive:", root, flush=True)
    if args.plan:
        return 0
    sys.path[:0] = [str(BASE / p) for p in ("methods", "Problems")]
    if not args.redraw:
        root.mkdir(parents=True, exist_ok=True)
        config = dict(starts=args.starts, max_iter=args.max_iter, seed=SEED, data_dir=str(data),
                      groups=GROUPS, python=sys.executable, numpy=np.__version__)
        with (root / "batch.json").open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2, ensure_ascii=False)
        for group, (_, _, problems, _) in GROUPS.items():
            run_group(group, problems, args, root / group)
    if not args.no_plots:
        draw_all(root, data, args.starts, args.max_iter, not args.no_curves)
    print("All three groups completed. Output:", data, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
