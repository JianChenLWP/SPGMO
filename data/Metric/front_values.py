"""Load composite objective vectors in each paper experiment's original units."""
import csv
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BASE / "data"), str(BASE / "test"), str(BASE / "Problems")]
from paper_runs import ALIASES, GROUPS, local_module
from paper_output import LAYOUT, ORDINARY_STATUSES
import numpy as np


def check_ordinary_status(row):
    """Keep the per-start log and performance success flags consistent."""
    status = row["status"]
    if status not in ORDINARY_STATUSES or (
            "converged" in row and float(row["converged"]) != int(status == "converged")):
        raise ValueError(f"Invalid ordinary status or convergence flag for "
                         f"{row['problem']}/{row['method']}, start {row['start']}")


def objective_values(func, X, *, portfolio=False):
    """One row per start. Infeasible or missing rows cannot enter a front."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != func.dim:
        raise ValueError(f"{func.__name__}: expected {func.dim} columns, got {X.shape}")
    valid = np.isfinite(X).all(axis=1)
    # DEB's quotient can be finite on the wrong side of its pole.  Apply
    # the model domain before evaluating it, not the initial sampling box.
    domain = getattr(func, "smooth_domain", None)
    if domain is not None:
        for i in np.flatnonzero(valid):
            valid[i] = domain(X[i])
    if portfolio:
        # g_i is the simplex indicator, zero only at feasible portfolios.
        valid &= (X.min(axis=1) >= -1e-12) & (np.abs(X.sum(axis=1) - 1) <= 1e-12)
    values = []
    for x in X[valid]:
        f = np.asarray(func.Val(x), dtype=float)
        if not portfolio:
            g = np.asarray(func.g(x), dtype=float)
            if g.shape != f.shape:
                raise ValueError(f"Different objective and regularizer shapes: {f.shape}, {g.shape}")
            f = f + g
        values.append(f)
    # A method may have no usable endpoints. Preserve both row IDs and dimension.
    m = len(values[0]) if values else (2 if portfolio else len(func.g(np.zeros(func.dim))))
    F = np.full((len(X), m), np.nan)
    if values:
        F[valid] = values
    return F


def _check_archive(func, group, X, F, stored):
    """Never add g to a saved composite vector. Reject unrecognized model drift."""
    if stored.shape != F.shape:
        raise ValueError("Archived objective dimensions do not match the endpoints")
    valid = np.isfinite(F).all(axis=1)
    if not np.isfinite(stored[valid]).all():
        raise ValueError("Nonfinite archived objective at a finite endpoint")
    if np.allclose(stored[valid], F[valid], rtol=1e-12, atol=1e-12):
        return "current"
    raise ValueError(f"{func.__name__}: archived values disagree with f+g; check the experiment version")


class FrontData:
    """Bind the original filenames to a single experiment, including start IDs."""

    def __init__(self, group, data_dir=BASE / "data"):
        self.group = group
        self.directory, self.prefix, suffix, _, self.labels = LAYOUT[group]
        self.data = Path(data_dir).resolve()
        self.methods = list(GROUPS[group][3])
        self.problems = GROUPS[group][2]
        self.archive = None
        self.status = {}
        results = self.data / "Profile" / f"Results{suffix}.csv"
        if results.exists():
            with results.open(encoding="utf-8-sig", newline="") as stream:
                for r in csv.DictReader(stream):
                    key = (r["problem"], r["method"])
                    start = int(r["start"])
                    ids = self.status.setdefault(key, {})
                    if (start in ids or key[0] not in self.problems
                            or (group != "ordinary" and key[1] not in self.methods)):
                        raise ValueError(f"Duplicate or unknown record {key}, start {start}")
                    if group == "ordinary":
                        check_ordinary_status(r)
                    elif r["status"] not in ("converged", "max_iter", "accuracy_failure", "error"):
                        raise ValueError(f"Unrecognized status for {key}, start {start}")
                    if group != "ordinary" and "converged" in r and (
                            float(r["converged"]) != int(r["status"] == "converged")):
                        raise ValueError(f"Inconsistent {group.upper()} convergence flag for {key}, start {start}")
                    ids[start] = r["status"]
            present = {p for p, _ in self.status}
            self.problems = [p for p in self.problems if p in present]
            if not self.problems:
                raise ValueError(f"Empty experiment: {results}")
            # Never guess from directory dates. The full results table and
            # every endpoint file must match the archived experiment exactly.
            raw = results.read_bytes()
            archive = os.environ.get("MPC_RUN_ARCHIVE")
            if archive:
                # The combined driver knows the precise archive, including
                # the case where --out and --data-dir have different parents.
                paths = [Path(archive) / group / "results.csv"]
            elif self.data == BASE / "data":
                paths = (BASE / "runs").glob(f"*/{group}/results.csv")
            else:
                paths = [self.data.parent / group / "results.csv"]
            for path in paths:
                if path.is_file() and path.stat().st_size == len(raw) and path.read_bytes() == raw:
                    self.archive = path.parent
                    break
            if archive and not self.archive:
                raise ValueError(f"{results} does not match the requested run archive {archive}")
        if not self.status:
            raise ValueError(f"Missing per-start data in {results}")
        self._check_batch(set(self.status))

    def _check_batch(self, keys):
        if keys != {(p, m) for p in self.problems for m in self.methods}:
            raise ValueError(f"Incomplete or mixed {self.group} method sets")
        if self.status:
            ids = set(range(1, len(next(iter(self.status.values()))) + 1))
            if any(r.keys() != ids for r in self.status.values()):
                raise ValueError(f"Missing or misaligned {self.group} start IDs")

    def load(self, problem, method, *, with_points=False):
        if problem not in self.problems or method not in self.methods:
            raise ValueError(f"{problem}/{method} does not belong to this {self.group} batch")
        func = local_module("Problems", ALIASES.get(problem, problem))
        path = self.data / self.directory / (self.prefix + method + problem)
        X = np.loadtxt(path, ndmin=2)
        F = objective_values(func, X, portfolio=self.group == "ps")
        ids = self.status.get((problem, method), {})
        if self.status and set(ids) != set(range(1, len(X) + 1)):
            raise ValueError(f"{path}: missing or misaligned status records")
        status = np.array([ids.get(i, "unknown") for i in range(1, len(X) + 1)])
        model = "current"
        if self.archive:
            filename = f"{method}_{problem}.txt"
            if path.read_bytes() != (self.archive / "endpoints" / filename).read_bytes():
                raise ValueError(f"{path}: endpoint file does not match Results; check the batch")
            stored = np.loadtxt(self.archive / "objectives" / filename, ndmin=2)
            model = _check_archive(func, self.group, X, F, stored)
        if with_points:
            return F, status, model, X
        return F, status, model
