import numpy as np
dim = 2
width = 4
interval_start = -2
F = "JOS_ill1"


def Val(x):
    n = len(x)
    f1 =  0.1 * x[0] ** 2 + 10 * x[1] ** 2
    f2 =   1 * (x[0] - 50) ** 2 + 100 * (x[1]+50)**2
    return np.array([f1, f2])


def Gra(x):
    n = len(x)
    Gra_1 = x * np.array([0.2,20])
    Gra_2 = (x + np.array([-50,50])) * np.array([2,200])
    return np.vstack((Gra_1, Gra_2))


def g(x):
    n = len(x)
    g1 = 1 / n * np.sum(np.abs(x))
    return np.array([g1, g1])
