"""Shared iteration and stopping logic for the three MPC experiment groups."""
from dataclasses import dataclass, field

import numpy as np

if __package__:
    from . import spg
else:
    import spg


@dataclass
class Run:
    trajectory: np.ndarray
    status: str = "max_iter"
    message: str = ""
    residual_lower: float = 0.0
    residual_upper: float = np.inf
    nfev: int = 0
    ngev: int = 0
    inner_calls: int = 0
    inner_iters: int = 0
    inner_evals: int = 0
    refinements: int = 0
    max_gap_ratio: float = 0.0
    steps: list = field(default_factory=list)
    residuals: list = field(default_factory=list)
    residual_bounds: list = field(default_factory=list)
    first_hit: int | None = None

    @property
    def dist(self):
        """Legacy fourth return value, one Definition 4 norm per accepted step."""
        return self.residuals[1:]

    def record(self, solution, *, check=False, direction=False):
        self.inner_calls += 1
        self.inner_iters += solution.iterations
        self.inner_evals += solution.evaluations
        self.refinements += int(solution.refined)
        if check:
            self.residual_lower = solution.lower
            self.residual_upper = solution.upper
        if (not check or direction) and solution.target > 0:
            self.max_gap_ratio = max(self.max_gap_ratio, solution.gap / solution.target)


def _bb_scaling(change, s):
    q = float(s @ s)
    if q <= 0:
        raise spg.AccuracyError("No displacement for the BB scaling")
    a = change @ s / q
    a = np.where(a < 0, np.linalg.norm(change, axis=1) / np.sqrt(q), a)
    return np.clip(a, 1e-3, 1e3)


def _roundoff(a, b):
    return 32 * spg.EPS * (np.abs(a) + np.abs(b))


# Bello-Cruz et al. (2025), doi:10.1007/s10589-025-00711-x, Secs. 3 and 6.1.
# The two unscaled policies use the Definition 4 model. Apply the same
# stricter direction certificate to both policies, with and without BB.
EXPLICIT_GAMMA = 1.9999
EXPLICIT_GAP = (1 - EXPLICIT_GAMMA / 2) / 2


def _explicit_shrink(t, slope, change):
    """Safeguarded quadratic interpolation of the rejected smooth component."""
    remainder = change - t * slope
    if slope < 0 and remainder > 0:
        trial = -slope * t**2 / (2 * remainder)
        if 0.1 * t <= trial <= 0.9 * t:
            return trial
    return 0.5 * t


def _ordinary_search(x, d, G, reg, alpha, smooth_change, domain, *, explicit):
    """Freeze the direction and BB scales throughout Armijo or Explicit."""
    slopes = G @ d
    psi = slopes + reg * spg.l1_change(x, d)
    margin = (EXPLICIT_GAMMA / 2) * (d @ d) * alpha
    # Check after conversion from high precision. The bound also guarantees
    # composite descent in Step 3.3 by convexity of the regularizers.
    if not np.all(psi < -margin):
        raise spg.AccuracyError("Ordinary direction lacks the required descent margin")
    if explicit:
        j = int(np.argmax(slopes / alpha))
    all_rows = False
    t = 1.0
    for _ in range(60):
        h = t * d
        p = x + h
        if np.array_equal(x, p):
            raise spg.AccuracyError("Ordinary step rounded to zero")
        if not np.isfinite(p).all() or (domain is not None and not domain(p)):
            t *= 0.5
            continue
        df = smooth_change(p, h)
        if not np.isfinite(df).all():
            t *= 0.5
            continue
        if not explicit:
            if np.all(df + reg * spg.l1_change(x, h) <= 1e-4 * t * psi):
                return p, t
            t *= 0.5
            continue
        # Explicit on f_i / alpha_i, in original units. The allowance
        # is proportional to t, and the interpolation ratio is invariant
        # to division of the reference function by its frozen scale.
        bad = df > t * (slopes + margin)
        if all_rows:
            if not bad.any():
                return p, t
            j = int(np.argmax(bad))
        elif not bad[j]:
            # Step 3.2 uses the full F, including each L1 increment.
            increase = df + reg * spg.l1_change(x, h) > 0
            if not increase.any():
                return p, t
            j = int(np.argmax(increase))
            all_rows = True
        t = _explicit_shrink(t, slopes[j], df[j])
    raise spg.AccuracyError("Ordinary line search exhausted")


def run(Func, x, erro, k_max, *, policy, scaled, momentum=None, portfolio=False,
        return_info=False, inner_rtol=1e-5, inner_atol=None, inner_max_iter=None,
        restart=None, record_residuals=None, continue_after_tol=False):
    """Policies include armijo, explicit, backtrack and known.

    The auxiliary residual test has its own multipliers. It never replaces
    the most recent main-subproblem warm start, even across backtracking.
    PGMO and MPG-Explicit share the step and residual solve at each point.
    Recorded residuals include x0 and every accepted iterate. Diagnostic
    runs may continue after first_hit without changing the table budget.
    """
    x = np.asarray(x, dtype=float).copy()
    if not (0 < erro < np.inf and k_max >= 0 and x.ndim == 1 and np.isfinite(x).all()):
        raise ValueError("Invalid starting point, outer tolerance or budget")
    if portfolio and (x.min() < 0 or abs(x.sum() - 1) > 1e-12):
        raise ValueError("Portfolio initial point must be on the simplex")
    ordinary = policy in ("armijo", "explicit")
    if ordinary and (momentum or portfolio or continue_after_tol):
        raise ValueError("Ordinary searches require nonaccelerated L1 steps up to the first hit")
    if restart is not None:
        if momentum != "convex" or not np.isfinite(restart) or restart < 1 or int(restart) != restart:
            raise ValueError("A restart requires convex momentum and a positive integer period")
        restart = int(restart)
    if record_residuals is None:
        record_residuals = return_info or policy == "known" or continue_after_tol
    if continue_after_tol and not record_residuals:
        raise ValueError("Diagnostic continuation requires residual history")
    if inner_atol is None:
        inner_atol = 0.02 * erro
    if inner_atol < 0 or not 0 <= inner_rtol < 1:
        raise ValueError("Invalid inner accuracy")
    # Sampling boxes are not constraints of the ordinary L1 model.
    domain = getattr(Func, "smooth_domain", None)
    value_change = getattr(Func, "value_change", None)
    out = Run(x[None, :])
    path = [x]

    def grad(z):
        out.ngev += 1
        return np.asarray(Func.Gra(z), dtype=float)

    def value(z):
        out.nfev += 1
        return np.asarray(Func.Val(z), dtype=float)

    def smooth_change(p, h):
        # Count a stable increment as one vector evaluation, even on rejection.
        if value_change is None:
            return value(p) - fx
        out.nfev += 1
        return value_change(x, h, fx)

    G = grad(x)
    m = G.shape[0]
    # The unscaled test can be much more ill-conditioned than the scaled
    # step on three-objective models. An explicit budget still caps both.
    check_budget = inner_max_iter
    if check_budget is None:
        # On FDS even the threshold-only test can need more than 1000
        # updates at a change of active face. All four policies share a cap.
        check_budget = (10000 if ordinary or record_residuals else 1000) if m > 2 else 500
    if inner_max_iter is None:
        inner_max_iter = 500
    check_atol = min(1e-9, erro * 1e-4) if record_residuals else 1e-8
    step_atol = min(inner_atol, check_atol) if record_residuals else inner_atol
    reg = None if portfolio else np.asarray(getattr(Func, "l1_weights", np.ones(m)), dtype=float) / x.size
    lam = np.full(m, 1.0 / m)
    check_lam = lam.copy()
    zero = np.zeros(m)
    alpha = np.ones(m)
    quadratic = getattr(Func, "F", None) in ("QPa", "QPb", "QPc", "QPd", "QPe", "QPf", "QPg", "QPh")
    prev = x
    theta = theta_prev = 1.0
    if policy == "known":
        alpha = np.broadcast_to(np.asarray(Func.L, dtype=float), (m,)).copy()
        if not scaled:
            alpha.fill(alpha.max())
        if np.any(alpha <= 0):
            raise ValueError("Smoothness constants must be positive")
    if momentum == "strong":
        mu = np.sqrt(1 / (Func.kappa * (1 if scaled else Func.imb)))

    try:
        for k in range(k_max + 1):
            # Definition 4, including x0 and the very last accepted point.
            # Use raw gradients, the original g_i, zero offsets, and L=1.
            # A threshold-only check is sufficient for timing, not for plotting.
            take_step = ordinary and not scaled and k < k_max
            if take_step:
                # If the lower bound rules out stopping, continue the same
                # SPG solve to main-step accuracy before starting the search.
                check = spg.solve(G, x, zero, reg, check_lam, critical_tol=erro,
                                  max_iter=check_budget, measure=record_residuals,
                                  atol=step_atol, rtol=inner_rtol, step_gap_ratio=EXPLICIT_GAP)
            else:
                check = spg.solve(G, x, zero, reg, check_lam, critical_tol=erro,
                                  max_iter=check_budget, measure=record_residuals,
                                  atol=check_atol)
            check_lam = check.lam
            out.record(check, check=True, direction=take_step and check.lower > erro)
            if record_residuals:
                out.residuals.append(float(np.linalg.norm(check.step)))
                out.residual_bounds.append((check.lower, check.upper))
            if check.upper <= erro:
                if out.first_hit is None:
                    out.first_hit = k
                if not continue_after_tol:
                    out.status = "converged"
                    break
            if k == k_max:
                if continue_after_tol and check.upper <= erro:
                    out.status = "converged"
                break

            if scaled and policy != "known":
                if k == 0:
                    near = x + 2e-3 * np.random.rand(x.size) - 1e-3
                    alpha = _bb_scaling(G - grad(near), x - near)
                elif ordinary:
                    alpha = _bb_scaling(G - prev_G, x - prev)
                else:
                    alpha = np.maximum(1e-3, alpha / 1.8)
            elif policy == "backtrack" and k > 0:
                alpha *= 0.5

            beta = 0.0
            if momentum == "convex":
                if restart is not None and k % restart == 0:
                    theta = theta_prev = 1.0
                beta = theta * (1 - theta_prev) / theta_prev
                theta_prev, theta = theta, 2 * theta / (np.sqrt(theta**2 + 4) + theta)
            elif momentum == "strong":
                beta = (1 - mu) / (1 + mu)
            y = x + beta * (x - prev)
            J = grad(y) if beta else G

            # Center the intercept at y, before row scaling. For a quadratic,
            # the trapezoidal gradient identity avoids subtracting large f's.
            if policy == "known" and (not beta or quadratic):
                offset = 0.5 * (G + J) @ (y - x) if beta else zero
            else:
                fx = value(x)
                fy = value(y) if beta else fx
                offset = fy - fx
            if beta and not portfolio:
                offset = offset + reg * spg.l1_change(x, y - x)

            t = 1.0
            for _ in range(60):
                if ordinary:
                    # The scaled model has its own multipliers; never take
                    # the unscaled threshold test as a BB search direction.
                    if scaled:
                        sol = spg.solve(G / alpha[:, None], x, zero, reg / alpha, lam,
                                        atol=step_atol / max(1.0, alpha.min()),
                                        rtol=inner_rtol, max_iter=check_budget,
                                        require_descent=True, step_gap_ratio=EXPLICIT_GAP)
                        out.record(sol)
                        lam = sol.lam
                    else:
                        sol = check
                    p, t = _ordinary_search(x, sol.step, G, reg, alpha, smooth_change,
                                            domain, explicit=policy == "explicit")
                    break
                # Dividing a common-L model by L gives the same minimizer.
                coeff = None if portfolio else reg / alpha
                sol = spg.solve(J / alpha[:, None], y, offset / alpha, coeff, lam,
                                atol=inner_atol / max(1.0, alpha.min()),
                                rtol=inner_rtol, max_iter=inner_max_iter)
                out.record(sol)
                lam = sol.lam
                d, p = sol.step, sol.point
                if policy == "known":
                    break
                # Test each smooth component before accepting a trial. A
                # rejected trial may warm-start SPG but is never returned.
                fp = value(p)
                majorant = J @ d + 0.5 * alpha * (d @ d)
                bad = fp - fy > majorant + _roundoff(fp, fy)
                if np.isfinite(fp).all() and not bad.any():
                    break
                if not scaled or not np.isfinite(fp).all():
                    alpha *= 2.0
                else:
                    alpha[bad] *= 2.0
            else:
                raise spg.AccuracyError("Outer backtracking exhausted")

            if np.array_equal(x, p) and not beta:
                if check.upper <= erro:
                    out.status = "converged"
                    break
                raise spg.AccuracyError("Outer step vanished before stationarity")
            prev, prev_G = x, G
            x = p
            path.append(x)
            out.steps.append(t)
            out.residual_lower, out.residual_upper = 0.0, np.inf
            G = grad(x)

    except spg.AccuracyError as exc:
        if not return_info:
            raise
        out.status = "accuracy_failure"
        out.message = str(exc)

    out.trajectory = np.stack(path)
    if return_info:
        return out
    legacy = (out.trajectory, out.nfev, out.steps)
    return legacy + (out.dist,) if policy == "known" else legacy
