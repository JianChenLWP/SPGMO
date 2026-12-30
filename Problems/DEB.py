import numpy as np
F = "DEB"
dim = 2
width = 0.9
interval_start = 0.1


def Val(x):
    f1 = x[0]
    f2 = (2 - np.exp( - ((x[1] - 0.2) / 0.004) ** 2) - 0.8 * np.exp( - ((x[1] - 0.6) / 0.4) ** 2)) / (x[0] +1e-10)
    return np.array([f1, f2])


def smooth_domain(x):
    # Stay on the positive branch of the quotient. The sampling box is
    # not an indicator in the L1 subproblem, and x[1] = 0 is admissible.
    return x[0] + 1e-10 > 0 and np.isfinite(x).all()


def _bump_change(x, h, center, width):
    """Difference of two Gaussian values without subtracting near equals."""
    u, v = (x - center) / width, h / width
    delta = -v * (2 * u + v)
    if delta > 0:
        return -np.exp(-(u + v)**2) * np.expm1(-delta)
    return np.exp(-u**2) * np.expm1(delta)


def value_change(x, h, fx):
    """f(x+h)-f(x) for the actual line-search parameter h=t*d."""
    dn = (-_bump_change(x[1], h[1], 0.2, 0.004)
          - 0.8 * _bump_change(x[1], h[1], 0.6, 0.4))
    return np.array([h[0], (dn - fx[1] * h[0]) / (x[0] + 1e-10 + h[0])])


def Gra(x):
    Gra_1 = np.zeros(2)
    Gra_2 = np.zeros(2)
    Gra_1[0] = 1
    Gra_2[0] = - (2 - np.exp( - ((x[1] - 0.2) / 0.004) ** 2) - 0.8 * np.exp( - ((x[1] - 0.6) / 0.4) ** 2)) / (x[0] +1e-10) ** 2
    Gra_2[1] = (2 * (x[1] - 0.2) / 0.004 ** 2 * np.exp( - ((x[1] - 0.2) / 0.004) ** 2) + \
               1.6 * (x[1] - 0.6) / 0.4 ** 2 * np.exp( - ((x[1] - 0.6) / 0.4) ** 2)) / (x[0] +1e-10)
    return np.vstack((Gra_1, Gra_2))


def g(x):
    n = len(x)
    g1 = 1 / n * np.sum(np.abs(x))
    return np.array([g1, g1])
