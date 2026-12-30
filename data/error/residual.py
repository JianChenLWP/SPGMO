"""Squared Definition 4 residual for the ordinary and portfolio curves."""
from fractions import Fraction as F
from math import lcm

import numpy as np


def maximize(end, probe):
    """Concave piecewise quadratic on [0,end]. Probe gives slope and -curvature."""
    lo, hi, t = F(0), end, F(0)
    for _ in range(256):
        slope, curvature, state = probe(t)
        if not slope or (t == 0 and slope < 0) or (t == end and slope > 0):
            return t, state
        if slope > 0:
            lo = t
        else:
            hi = t
        if t == 0:
            t = end
        else:
            candidate = t + slope / curvature if curvature else t
            t = candidate if lo < candidate < hi else (lo + hi) / 2
    raise ArithmeticError("unable to locate exact dual maximum")


def residual_squared(x, G, portfolio, *, l1_weights=None):
    """Exact squared norm for the unscaled model with g_i = w_i ||x||_1/n.

    The three-objective FDS calculation assumes a common L1 penalty.
    """
    x, G = np.asarray(x, dtype=float), np.asarray(G, dtype=float)
    if x.ndim != 1 or not x.size or G.shape not in ((2, x.size), (3, x.size)):
        raise ValueError("expected two or three gradient rows matching x")
    weights = (1,) * len(G)
    if l1_weights is not None:
        w = np.asarray(l1_weights)
        if (portfolio or w.shape != (len(G),) or w.dtype.kind not in "iuf"
                or not np.isfinite(w).all() or any(v < 0 or int(v) != v for v in w)):
            raise ValueError("L1 weights must be nonnegative integers, one per L1 row")
        weights = tuple(int(v) for v in w)
        if len(G) != 2 and len(set(weights)) > 1:
            raise ValueError("unequal L1 weights require exactly two objectives")
    # A common denominator keeps all vector operations in Python integers.
    # All input denominators are powers of two except the penalty's n.
    data = [v.as_integer_ratio() for v in np.concatenate((x, G.ravel()))]
    scale = lcm(x.size, max(q for _, q in data))
    packed = np.array([p * (scale // q) for p, q in data], dtype=object)
    x, G = packed[:x.size], packed[x.size:].reshape(G.shape)
    a = G[1] - G[0]
    b = G[2] - G[0] if len(G) == 3 else None
    width0 = weights[0] * (scale // x.size)
    delta = (weights[1] - weights[0]) * (scale // x.size)
    xnorm = sum(abs(x)) if delta else 0

    def outer(s):
        # Weights are (1-s-t, t, s). Maximize over t at fixed s.
        center = (x - G[0]) * s.denominator
        if b is not None:
            center -= s.numerator * b

        def inner(t):
            den = s.denominator * t.denominator
            t_num = t.numerator * s.denominator
            y = center * t.denominator - t_num * a
            if portfolio:
                total, k = -scale * den, 0
                for v in sorted(y, reverse=True):
                    if k and k * v <= total:
                        break
                    total += v
                    k += 1
                p = np.maximum(y * k - total, 0)
            else:
                k, width = 1, width0 * den + delta * t_num
                p = np.maximum(y - width, 0) + np.minimum(y + width, 0)
            # p and d are represented in units of 1/(scale * den * k).
            d, active = p - x * (den * k), p != 0
            u = a[active]
            slope = a @ d
            if delta:
                # The dual slope is the *composite* row difference. On
                # each active sign region dp/dt = -(a + delta * sign(p)).
                slope += delta * (sum(abs(p)) - den * xnorm)
                u = u + delta * np.sign(p[active])
            curvature = k * sum(v*v for v in u)
            if portfolio:
                curvature -= sum(u)**2
            return F(slope, den), curvature, (d, active, den * k)

        t, (d, active, den) = maximize(1 - s, inner)
        state = (t, d, den)
        if b is None:
            return 0, 0, state
        # FDS. On an interior face eliminate t by orthogonal projection.
        # On an edge the reference row is the surviving one of rows 0,1.
        h = (b-a if t == 1 - s else b)[active]
        u = a[active]
        curvature = sum(v*v for v in h)
        if 0 < t < 1 - s and len(u) and u @ u:
            curvature -= F((u @ h)**2, u @ u)
        return F(b @ d - max(0, a @ d), den), curvature, state

    s, (t, d, den) = maximize(F(1) if b is not None else F(0), outer)
    q = G @ d
    # Subtract the common penalty increment without affecting the gap.
    if delta:
        q[1] += delta * (sum(abs(x * den + d)) - den * xnorm)
    # Verify a zero gap with no tolerance, independently of the search.
    if sum(w * v for w, v in zip((1-s-t, t, s), q)) != max(q):
        raise ArithmeticError("dual complementarity failed")
    return F(d @ d, (scale * den)**2)
