"""Stable increments shared by WIT1, WIT2 and WIT3."""
import numpy as np


def wit_change(x, h, a):
    # Factor differences of even powers instead of subtracting powers.
    z = x - 2
    w = z + h
    second = h * (z + w)
    fourth = second * (z**2 + w**2)
    eighth = fourth[1] * (z[1]**4 + w[1]**4)
    return np.array([a * second.sum() + (1 - a) * (fourth[0] + eighth),
                     h @ (2 * (x + 2 * a) + h)])
