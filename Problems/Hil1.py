import numpy as np
dim = 2
width = 1
interval_start = 0
F = "Hil1"


def Val(x):
    a = np.pi / 180 * (45 + 40 * np.sin(2 * np.pi * x[0]) + 25 * np.sin(2 * np.pi * x[1]))
    b = 1 + 0.5 * np.cos(2 * np.pi * x[0])
    f1 = np.cos(a) * b
    f2 = np.sin(a) * b
    return np.array([f1, f2])


def Gra(x):
    a = np.pi / 180 * (45 + 40 * np.sin(2 * np.pi * x[0]) + 25 * np.sin(2 * np.pi * x[1]))
    b = 1 + 0.5 * np.cos(2 * np.pi * x[0])
    da1 =  4 * np.pi ** 2 / 9 * np.cos(2 * np.pi * x[0])
    da2 =  5 * np.pi ** 2 / 18 * np.cos(2 * np.pi * x[1])
    db1 = - np.pi * np.sin(2 * np.pi * x[0])
    Gra_1 = np.zeros(2)
    Gra_2 = np.zeros(2)
    Gra_1[0] = - np.sin(a) * da1 * b + np.cos(a) * db1
    Gra_1[1] = - np.sin(a) * da2 * b
    Gra_2[0] =  np.cos(a) * da1 * b + np.sin(a) * db1
    Gra_2[1] = np.cos(a) * da2 * b
    return np.vstack((Gra_1, Gra_2))


def g(x):
    n = len(x)
    g1 = 1 / n * np.sum(np.abs(x))
    return np.array([g1, g1])


def smooth_domain(x):
    # The trigonometric objectives are defined beyond the start interval.
    return np.isfinite(x).all()
