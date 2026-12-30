import numpy as np
dim = 2
width = 4
interval_start = -2
F = "JOS_ill2"


def Val(x):
    n = len(x)
    f1 =  x[0] ** 2 + x[1] ** 2
    f2 =   100 * (x[0] - 50) ** 2 + 100 * (x[1]+50)**2
    return np.array([f1, f2])


def value_change(x, h, fx):
    """Direct differences avoid cancellation in the large shifted quadratic."""
    u = 2 * x + h
    return np.array([h @ u, 100 * (h[0] * (u[0] - 100) + h[1] * (u[1] + 100))])


def Gra(x):
    n = len(x)
    Gra_1 = x * np.array([2,2])
    Gra_2 = (x + np.array([-50,50])) * np.array([200,200])
    return np.vstack((Gra_1, Gra_2))


def g(x):
    n = len(x)
    g1 = 1 / n * np.sum(np.abs(x))
    return np.array([g1, g1])
