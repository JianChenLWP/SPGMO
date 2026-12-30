import numpy as np
F = "DD"
dim = 5
width =  40
interval_start = -20


def Val(x):
    f1 = np.sum(x**2)
    f2 = 3 * x[0] + 2 * x[1] - x[2] / 3 + 0.01 * (x[3] - x[4]) ** 3
    return np.array([f1, f2])


def value_change(x, h, fx):
    """Direct quadratic and cubic differences along the Armijo step."""
    z, v = x[3] - x[4], h[3] - h[4]
    cubic = v * (3 * z * (z + v) + v * v)
    return np.array([h @ (2 * x + h), 3*h[0] + 2*h[1] - h[2]/3 + 0.01*cubic])


def Gra(x):
    Gra_1 = 2 * x
    Gra_2 = np.array([3,2,- 1/3, 0.03 * (x[3] - x[4]) ** 2, -0.03 * (x[3]-x[4]) ** 2])
    return np.vstack((Gra_1, Gra_2))


def g(x):
    n = len(x)
    g1 = 1 / n * np.sum(np.abs(x))
    return np.array([g1, g1])
