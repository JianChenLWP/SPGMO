"""M-MAN_1 from Lapucci & Mansueto (2023), Appendix C, with ordinary's L1 term.

The box [-10, 10]^n is used only to sample x0. Both smooth functions are
defined on R^n. Val and Gra exclude the regularizer, as in the other problems.
"""
import numpy as np


interval_start = -10.0
width = 20.0


def _shift(x):
    return x - np.arange(1, x.size + 1)


def Val(x):
    z = _shift(x)
    with np.errstate(over="ignore"):  # Return +inf for oversized backtracking trials.
        return np.array([z @ z / x.size, np.sum(np.exp(-x) + x)])


def Gra(x):
    return np.vstack((2 * _shift(x) / x.size, -np.expm1(-x)))


def value_change(x, h, fx):
    """Evaluate f(x+h)-f(x) for Armijo without subtracting large totals."""
    df1 = h @ (2 * _shift(x) + h) / x.size
    with np.errstate(over="ignore"):
        # Factor out the larger exponential so expm1 never overflows.
        exp_diff = np.exp(-np.minimum(x, x + h)) * np.expm1(-np.abs(h))
        delta = np.where(h < 0, -exp_diff, exp_diff) + h
    # Near x=0 the two first-order terms cancel. Retain the quadratic
    # remainder of exp(-h) even when h is below machine epsilon.
    small = np.abs(h) < 1e-3
    if np.any(small):
        t, a = h[small], x[small]
        remainder = t*t * (0.5 + t * (-1/6 + t * (1/24 + t * (-1/120 + t/720))))
        delta[small] = -np.expm1(-a) * t + np.exp(-a) * remainder
    return np.array([df1, delta.sum()])


def g(x):
    return np.full(2, np.abs(x).mean())


def Ifindomain(x):
    return np.isfinite(x).all()


smooth_domain = Ifindomain
