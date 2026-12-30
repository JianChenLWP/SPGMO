"""Inexact spectral projected gradient for the MPC paper's simplex dual.

The input model is
  min_d max_i {base_i + J_i d + reg_i (||y+d||_1 - ||y||_1)} + L/2 ||d||^2.
reg=None means y+d must belong to the unit simplex (portfolio model).
Rows can already be scaled. In an accelerated model base is generally nonzero.
"""
from collections import deque
from dataclasses import dataclass
from decimal import Decimal, localcontext

import numpy as np

EPS = np.finfo(float).eps
DESCENT_GAP = 0.01


class AccuracyError(RuntimeError):
    """The requested accuracy could not be verified. No step should be taken."""


@dataclass
class Solution:
    lam: np.ndarray
    step: np.ndarray
    point: np.ndarray
    gap: float
    target: float
    iterations: int
    evaluations: int
    lower: float
    upper: float
    refined: bool = False


def project(v, radius=1.0, *, threshold=False):
    """Euclidean simplex projection, invariant to a large common offset."""
    v = np.asarray(v, dtype=float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all() or not (0 < radius < np.inf):
        raise ValueError("Invalid simplex vector or radius")
    return _projection(v, radius, threshold)


def _projection(v, radius, threshold=False):
    top = v.max()
    shifted = np.maximum(v - top, -radius)
    z = np.sort(shifted)[::-1]
    levels = (np.cumsum(z) - radius) / np.arange(1, len(z) + 1)
    tau = levels[np.flatnonzero(z > levels)[-1]]
    p = np.maximum(shifted - tau, radius * 0)
    p[p.argmax()] += radius - p.sum()
    return (p, tau + top) if threshold else p


def l1_change(y, d):
    """Compute ||y+d||_1 - ||y||_1 without cancelling two large sums."""
    signed = np.where(y < 0, -d, d)
    return np.maximum(signed, -2 * np.abs(y) - signed).sum()


def _projected(lam, r, a):
    # Centering the gradient preserves the projection. In the interior keep
    # small weights intact, in particular on badly imbalanced two-row models.
    if lam.dtype == object:
        return _projection(lam + Decimal(a) * (r - r[0]), Decimal(1))
    if lam.size == 2:
        delta = (0.5 * a) * (r[0] - r[1])
        u, v = lam[0] + delta, lam[1] - delta
        if u <= v:
            u = max(u, 0.0)
            return np.array([u, 1.0 - u])
        v = max(v, 0.0)
        return np.array([1.0 - v, v])
    z = lam + a * (r - r.mean())
    if z.min() >= 0 and abs(z.sum() - 1) <= 8 * EPS:
        z[z.argmax()] += 1 - z.sum()
        return z
    return project(z)


def _bb(s, r, new_r, floor=1e-30):
    # BB1 for the negative dual, whose gradient is -r.
    denom = float(s @ (r - new_r))
    if denom > 0:
        return min(1e30, max(floor, float(s @ s) / denom))
    return min(1e30, 2 / max(float(np.ptp(new_r)), 1e-30))


def solve(J, y, base, reg, lam, *, L=1.0, atol=1e-8, rtol=1e-5,
          max_iter=500, critical_tol=None, require_descent=False, measure=False,
          step_gap_ratio=None):
    """Solve by warm-started nonmonotone SPG, with a primal-dual gap test.

    For a step require gap/L <= atol**2 + rtol**2 * ||d||**2.
    critical_tol is exclusively for the unscaled Definition 4 test at y.
    In this mode an interval that decides stationarity suffices. Such a
    point must not be used as an outer step without checking the gap.
    For a plotted residual, measure=True additionally requires the full
    gap tolerance. A threshold decision alone can give a very poor norm.
    For a centered L1 model, require_descent verifies a main step.
    With critical_tol and step_gap_ratio a nonstationary solve continues
    until it passes the same tests. This is safe only when the two
    models coincide. At the weighted prox, w @ r <= -L ||d||^2, so a
    relative gap cap eta guarantees max(r) <= -(1-eta) L ||d||^2.
    """
    J, y, base, lam = (np.asarray(z, dtype=float) for z in (J, y, base, lam))
    if (y.ndim != 1 or not y.size or lam.ndim != 1 or not lam.size or
            J.shape != (lam.size, y.size) or base.shape != lam.shape or
            not all(np.isfinite(z).all() for z in (J, y, base, lam))):
        raise ValueError("Invalid subproblem dimensions or non-finite data")
    if not (0 < L < np.inf and 0 <= atol < np.inf and 0 <= rtol < 1 and max_iter >= 0):
        raise ValueError("Invalid curvature, error tolerance or SPG budget")
    if critical_tol is not None and (L != 1 or np.any(base) or not 0 < critical_tol < np.inf):
        raise ValueError("Definition 4 requires an unscaled, centered model and tol > 0")
    if require_descent and (critical_tol is not None or np.any(base) or reg is None):
        raise ValueError("Descent requires a centered L1 step, not an auxiliary test")
    if require_descent and step_gap_ratio is None:
        step_gap_ratio = DESCENT_GAP
    if step_gap_ratio is not None and (reg is None or not 0 < step_gap_ratio < 1
                                      or (critical_tol is None and not require_descent)):
        raise ValueError("A step gap ratio in (0,1) requires a centered L1 direction or residual")
    portfolio = reg is None
    if not portfolio:
        reg = np.asarray(reg, dtype=float)
        if reg.shape != lam.shape or not np.isfinite(reg).all() or reg.min() < 0:
            raise ValueError("Invalid L1 coefficients")
    if lam.min() < 0 or abs(lam.sum() - 1) > 8 * EPS:
        lam = project(lam)
    else:
        lam = lam.copy()

    args = (float(L), atol, rtol, max_iter, critical_tol, measure, step_gap_ratio)
    if portfolio and critical_tol is not None and critical_tol <= (y.size + 8) * EPS:
        # A unit-simplex projection can round back to y before the gap test.
        # For machine-scale PS thresholds, refine before the first projection.
        return _decimal_iterate(J, y, base, reg, lam, *args, precision=64)
    return _iterate(J, y, base, reg, lam, *args)


def _decimal_iterate(J, y, base, reg, lam, *args, precision=40):
    with localcontext() as ctx:
        ctx.prec = precision
        as_decimal = np.frompyfunc(Decimal.from_float, 1, 1)
        weights = as_decimal(lam)
        weights[weights.argmax()] += 1 - weights.sum()
        return _iterate(as_decimal(J), as_decimal(y), as_decimal(base),
                        None if reg is None else as_decimal(reg), weights, *args, refined=True)


def _iterate(J, y, base, reg, lam, L, atol, rtol, max_iter, critical_tol, measure,
             step_gap_ratio, *, refined=False):
    """Same SPG loop in binary64 and, if the updates stall, Decimal."""
    portfolio = reg is None
    raw_J, raw_base = J, base
    number = Decimal if refined else float
    curvature = number(L)
    # In ordinary direction models the dual curvature can be of order
    # ||J||^2/L > 1e30. Clipping BB1 to 1e-30
    # then forces overshoots even in Decimal. Keep positive representable
    # BB steps, with the same nonmonotone test and gap requirements.
    bb_floor = np.finfo(float).tiny if step_gap_ratio is not None else 1e-30
    if portfolio:
        # Row constants vanish for feasible steps. Retain the correction
        # for an extrapolate not exactly on the affine hyperplane.
        shift = J.mean(axis=1)
        J = J - shift[:, None]
        base = base + shift * (1 - y.sum())
    evaluations = 0

    def oracle(w):
        nonlocal evaluations
        evaluations += 1
        z = -(w @ J) / curvature
        if portfolio:
            p = _projection(y + z, number(1))
            d = p - y
            r = J @ d + base
        else:
            width = (w @ reg) / curvature
            # soft(y+z,width) - y, computed directly for small steps.
            d = np.minimum(np.maximum(-y, z - width), z + width)
            p = y + d
            r = J @ d + reg * l1_change(y, d) + base
        q = d @ d
        dual = float(w @ r + curvature * q / 2)
        if not np.isfinite(dual):
            raise AccuracyError("Non-finite dual value")
        return r, d, p, float(q), dual

    state = oracle(lam)
    history = deque(maxlen=5)
    progress_gap, progress_it = np.inf, 0
    for it in range(max_iter + 1):
        r, d, p, q, dual = state
        gap = float(lam @ (r.max() - r))
        target = L * (atol * atol + rtol * rtol * q)
        # Strong convexity of both weighted and max models gives this
        # distance bound, with no factor of two.
        radius = np.sqrt(gap / L)
        norm = np.sqrt(q)
        lower, upper = max(0.0, norm - radius), norm + radius
        if critical_tol is not None:
            # A subtraction of two nearly equal large norms can create a
            # spurious positive lower bound. Keep solving instead of ruling
            # out a first hit from rounding noise. Here a very small dual
            # BB step can also be necessary to resolve the interval.
            if 0 < lower <= (y.size + 8) * EPS * upper:
                lower = 0.
                bb_floor = np.finfo(float).tiny
            # At the origin the primal model is zero, hence
            # ||d*||^2 <= -2*D(lam). This bound can be much sharper.
            if not portfolio:
                # -D = q/2 + g_w(y) - <xi,y>, xi in partial g_w(p).
                # Only coordinates reaching or crossing zero contribute.
                width = lam @ reg
                xi = np.where(p == 0, np.clip(-(lam @ J) - d, -width, width),
                              width * np.sign(p))
                extra = np.abs(y) @ (width - np.sign(y) * xi)
                upper = min(upper, np.sqrt(q + 2 * float(extra)))
            done = (upper <= critical_tol or lower > critical_tol) and (not measure or gap <= target)
        else:
            done = gap <= target
        if step_gap_ratio is not None and (critical_tol is None or lower > critical_tol):
            # A threshold-only decision cannot certify an outer step.
            target = min(target, step_gap_ratio * L * q)
            done = (q > 0 and gap <= target and
                    float(r.max()) <= -(1 - step_gap_ratio) * L * q)
        if done:
            return Solution(lam.astype(float, copy=False), d.astype(float, copy=False),
                            p.astype(float, copy=False), gap, target, it, evaluations,
                            lower, upper, refined)
        if it == max_iter:
            break

        if not refined and lam.size == 2:
            # A spectral step may alternate between tiny corrections and
            # large jumps when the two dual slopes agree to machine accuracy.
            # Looking only at the multiplier displacement misses this cycle.
            # An undecided residual interval is NEVER a stationarity test pass,
            # even if the ordinary direction gap target is already met.
            if critical_tol is not None and gap <= target:
                break
            if gap < 0.5 * progress_gap:
                progress_gap, progress_it = gap, it
            elif it - progress_it >= 8:
                break

        if it == 0:
            # A deterministic curvature probe, only if the warm start fails.
            probe = _projected(lam, r, 0.01 / max(float(np.ptp(r)), 1e-30))
            scale = _bb(probe - lam, r, oracle(probe)[0], bb_floor)
        projected = _projected(lam, r, scale)
        delta = projected - lam
        if not refined and it >= 3 and np.max(np.abs(delta)) < 8 * EPS:
            break
        # Center at an active row. Inactive rows may have much smaller
        # values and would amplify rounding in sum(delta) near optimality.
        gain = float(delta @ (r - r[lam.argmax()]))
        if gain <= 0:
            break
        history.append(dual)
        ref = min(history)
        accepted = False
        for j in range(60):
            t = 0.5 ** j
            w = projected if j == 0 else (1 - number(t)) * lam + number(t) * projected
            if np.array_equal(w, lam):
                break
            candidate = oracle(w)
            rounding = 16 * EPS * (abs(ref) + L * q + float(lam @ np.abs(r)))
            if candidate[-1] >= ref + 1e-4 * t * gain - rounding:
                scale = _bb(w - lam, r, candidate[0], bb_floor)
                lam, state = w, candidate
                accepted = True
                break
        if not accepted:
            break

    if not refined and it < max_iter:
        # Windows longdouble has no extra mantissa bits. Resume from the
        # current weights, with the remaining budget and the SAME gap target.
        sol = _decimal_iterate(raw_J, y, raw_base, reg, lam, L, atol, rtol,
                               max_iter - it, critical_tol, measure, step_gap_ratio)
        sol.iterations += it
        sol.evaluations += evaluations
        return sol
    criterion = (f"direction target={target:.5g}" if critical_tol is None
                 else f"unresolved stationarity threshold={critical_tol:.7g}")
    raise AccuracyError(f"SPG: {it} updates, gap={gap:.5g}, {criterion}, "
                        f"norm interval=[{lower:.7g}, {upper:.7g}], refined={refined}")
