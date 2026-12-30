import numpy as np
F = "FDS"
dim = 10
width = 4
interval_start = -2


def Val(x):
    n = len(x)
    f1 = 1 / n ** 2 * np.sum(np.array([(k + 1) * (x[k] - k - 1) ** 4 for k in range(n)]))
    f2 = np.exp(np.sum(np.array([x[k] / n for k in range(n)]))) + np.sum(np.array([x[k] ** 2 for k in range(n)]))
    f3 = 1 / (n * (n + 1)) * np.sum(np.array([(k + 1) * (n - k) * np.exp(-x[k]) for k in range(n)]))
    return np.array([f1, f2, f3])


def value_change(x, h, fx):
    """Stable quartic, quadratic and exponential differences."""
    n = len(x)
    i = np.arange(1, n + 1)
    z = x - i
    fourth = h * (2 * z + h) * (z**2 + (z + h)**2)
    return np.array([
        (i @ fourth) / n**2,
        np.exp(x.mean()) * np.expm1(h.mean()) + h @ (2 * x + h),
        (i * (n + 1 - i)) @ (np.exp(-x) * np.expm1(-h)) / (n * (n + 1)),
    ])


def Gra(x):
    n = len(x)
    Gra_1 = np.zeros(n)
    Gra_2 = np.zeros(n)
    Gra_3 = np.zeros(n)
    for k in range(n):
        Gra_1[k] = 4 / n ** 2 * (k + 1) * (x[k] - k -1) ** 3
        Gra_2[k] = 1 / n * np.exp(np.sum(np.array([x[k] / n for k in range(n)]))) + 2 * x[k]
        Gra_3[k] = - 1 / (n * (n + 1)) * (k + 1) * (n - k) * np.exp(-x[k])
    return np.vstack((Gra_1, Gra_2, Gra_3))


def g(x):
    n = len(x)
    g1 = 1 / n * np.sum(np.abs(x))
    return np.array([g1, g1, g1])
