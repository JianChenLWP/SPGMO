import numpy as np
F = "WIT3"
dim = 2
width = 4
interval_start = -2


def Val(x):
    a = 0.9
    f1 = a * ((x[0] - 2) ** 2 + (x[1] - 2) ** 2) + (1-a) *((x[0] - 2) ** 4 + (x[1] - 2) ** 8)
    f2 = (x[0] + 2 * a) ** 2 + (x[1] + 2 * a) ** 2
    return np.array([f1, f2])


def value_change(x, h, fx):
    if __package__:
        from .wit_change import wit_change
    else:
        from wit_change import wit_change
    return wit_change(x, h, 0.9)


def Gra(x):
    a = 0.9
    Gra_1 = np.zeros(2)
    Gra_2 = np.zeros(2)
    Gra_1[0] = 2 * a * (x[0] - 2) + 4 * (1 - a) * (x[0] - 2) ** 3
    Gra_1[1] = 2 * a * (x[1] - 2) + 8 * (1 - a) * (x[1] - 2) ** 7
    Gra_2[0] = 2 * (x[0] + 2 * a)
    Gra_2[1] = 2 * (x[1] + 2 * a)
    return np.vstack((Gra_1, Gra_2))


def g(x):
    n = len(x)
    g1 = 1 / n * np.sum(np.abs(x))
    return np.array([g1, g1])
