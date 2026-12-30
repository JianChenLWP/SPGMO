"""Export per-start data and per-problem means and success rates."""
import csv
from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np


# The order below defines the columns in the performance matrices.
ORDINARY_METHODS = {
    "PGMO": "PG", "SPGMO": "BB",
    "MPG-Explicit": "MPG_Explicit", "SPGMO-Explicit": "SPGMO_Explicit",
}
QP_METHODS = {"PGMO": "PG_L", "APGMO": "APG_L", "APGMO-sc": "APG_mu",
              "SPGMO": "BB_L", "ASPGMO": "ABB_L", "ASPGMO-sc": "ABB_mu"}
PS_METHODS = {"PGMO": "PG_ls_PS", "APGMO": "APG_ls_PS",
              "SPGMO": "BB_ls_PS", "ASPGMO": "ABB_ls_PS"}
METHODS = {"ordinary": ORDINARY_METHODS, "qp": QP_METHODS, "ps": PS_METHODS}
_ORDINARY_LABELS = {"PGMO": "PGMO_ls", "SPGMO": "SPGMO_ls"}
ORDINARY_STATUSES = {"converged", "max_iter", "accuracy_failure", "domain_failure",
                     "stagnation", "error"}
PS_DATASETS = ("FF25", "FF32", "FF48", "FF100MEOP")
PS_PROBLEMS = tuple(base + suffix for base in PS_DATASETS for suffix in "abcd")


def ordinary_layout(methods):
    if set(methods) != set(ORDINARY_METHODS):
        raise ValueError("Expected the four ordinary methods")
    return tuple(ORDINARY_METHODS), tuple(_ORDINARY_LABELS.get(m, m) for m in ORDINARY_METHODS)


# The prefixes are filenames, not iteration limits. Keep these spellings for
# data/Metric, data/Picture and data/Profile, including -sc and the PS prefix.
LAYOUT = {
    "ordinary": ("Ordinary", "e2000", "2000", "Common",
                 ordinary_layout(ORDINARY_METHODS)[1]),
    "qp": ("QP", "L2000", "_QP2000", "Quadratic",
           ("PGMO_L", "APGMO_L", "APGMO_sc", "SPGMO_L", "ASPGMO_L", "ASPGMO_sc")),
    "ps": ("PS", "PS", "_PS", "Portfolio",
           ("PGMO_bt", "APGMO_bt", "SPGMO_bt", "ASPGMO_bt")),
}
PAPER_NAMES = {"DEB": "Deb", "Imb1": "Imbalance1", "Imb2": "Imbalance2"}
PROFILE_FIELDS = {"Iter": "iterations", "Feval": "nfev", "Time": "seconds",
                  "CPUTime": "cpu_seconds", "Success": "converged"}


def _csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summary(records, family, method):
    """Record all measured attempts. Keep incomplete runs out of paper rankings."""
    counts = Counter(r["status"] for r in records)
    failed = len(records) - counts["converged"] - counts["max_iter"]
    result = dict(family=family, method=method, runs=len(records),
                  success=counts["converged"], limit=counts["max_iter"],
                  failures=failed, success_rate=counts["converged"] / len(records))
    for label, key in (("iter", "iterations"), ("feval", "nfev"), ("geval", "ngev"),
                       ("time_ms", "seconds"), ("cpu_ms", "cpu_seconds"),
                       ("inner_calls", "inner_calls"), ("spg_updates", "inner_iters"),
                       ("dual_evals", "inner_evals"), ("refinements", "refinements")):
        values = [float(r[key]) if r.get(key) else np.nan for r in records]
        if label.endswith("_ms"):
            values = np.asarray(values) * 1000
        result["mean_" + label] = np.mean(values)
        if not label.endswith("_ms"):
            result["total_" + label] = int(sum(values)) if np.isfinite(values).all() else ""
    for label, key in (("max_residual_upper", "residual_upper"), ("max_gap_ratio", "max_gap_ratio")):
        result[label] = max((float(r[key]) for r in records if r.get(key)), default=np.nan)
    return result


def export_group(folder, data_dir, group, problems, methods, starts):
    """Prepare a complete group before replacing any existing experiment files."""
    folder, data_dir = Path(folder), Path(data_dir)
    directory, prefix, suffix, family, names = LAYOUT[group]
    supplied = list(methods)
    methods = list(METHODS[group])
    if len(supplied) != len(methods) or set(supplied) != set(methods):
        raise ValueError(f"{group}: incomplete or outdated method labels")
    if group == "ps" and set(problems).difference(PS_PROBLEMS):
        raise ValueError("Only current PS problems can be exported. Use FF100MEOPa-d for 100 assets.")
    if len(names) != len(methods):
        raise ValueError(f"{group}: inconsistent method labels")
    # Index by problem, method and one-based start, independent of run order.
    with (folder / "results.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    statuses = ORDINARY_STATUSES if group == "ordinary" else {"converged", "max_iter", "accuracy_failure", "error"}
    for r in records:
        if (r["status"] not in statuses or
                r["converged"] != str(int(r["status"] == "converged"))):
            raise ValueError(f"Invalid {group} status or inconsistent convergence flag")
    by_key = {(r["problem"], r["method"], int(r["start"])): r for r in records}
    shape = (len(problems) * starts, len(methods))
    if len(by_key) != len(records) or len(records) != shape[0] * shape[1]:
        raise ValueError("Incomplete run or duplicate results, existing files retained")
    matrices = {key: np.full(shape, np.nan) for key in PROFILE_FIELDS}
    summaries = {}
    totals = []
    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mpc-", dir=data_dir) as temp:
        staging = Path(temp)
        profile = staging / "Profile"
        profile.mkdir()
        (staging / directory).mkdir()
        for col, (method, paper_name) in enumerate(zip(methods, names)):
            all_rows = []
            for block, problem in enumerate(problems):
                rows = [by_key[problem, method, i] for i in range(1, starts + 1)]
                all_rows.extend(rows)
                summaries[problem, paper_name] = dict(
                    problem=problem, tol=rows[0]["tol"], max_iter=rows[0]["max_iter"],
                    **_summary(rows, family, paper_name))
                span = slice(block * starts, (block + 1) * starts)
                for key, field in PROFILE_FIELDS.items():
                    matrices[key][span, col] = [float(r[field]) if r.get(field) else np.nan
                                                for r in rows]
                # The per-start archive already uses np.savetxt with its original
                # %.18e format. The legacy file has no extension or header.
                source = folder / "endpoints" / f"{method}_{problem}.txt"
                with source.open("rb") as stream:
                    if sum(1 for line in stream if line.strip()) != starts:
                        raise ValueError(f"Incomplete endpoint file: {source}")
                copyfile(source, staging / directory / (prefix + method + problem))
            totals.append(_summary(all_rows, family, paper_name))

        for key, matrix in matrices.items():
            np.savetxt(profile / (key + suffix), matrix)
        copyfile(folder / "results.csv", profile / f"Results{suffix}.csv")
        _csv(profile / f"Summary{suffix}.csv",
             [summaries[p, m] for p in problems for m in names])
        _csv(profile / f"Work{suffix}.csv", totals)
        # Each replacement is on the same filesystem. A truncated np.savetxt
        # or a missing component above cannot replace an existing raw file.
        for subdir in (directory, "Profile"):
            dest = data_dir / subdir
            dest.mkdir(exist_ok=True)
            for item in (staging / subdir).iterdir():
                item.replace(dest / item.name)
    print(f"{family}: updated {data_dir / directory}, {data_dir / 'Profile'} "
          f"(matrix {shape[0]} x {shape[1]})", flush=True)
