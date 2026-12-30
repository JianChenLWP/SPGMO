import numpy as np
from scipy.stats import ortho_group
np.random.seed(1110)
dim = 1000
width = 2 * dim
interval_start = -dim
kappa = 10000
imb = 1000
Q1 = ortho_group.rvs(dim=dim)
Q2 = ortho_group.rvs(dim=dim)
b1 = np.random.rand(dim) * dim * 2 - dim
b2 = np.random.rand(dim) * dim * 2 - dim
a1 = np.arange(0,dim,1) + 1
a2 = np.arange(0,dim,1) + 1
a1[0] = kappa
a1[1] = 1
a2[0] = kappa
a2[1] = 1
a1 = a1 * 0.1
a2 = a2 * 0.1

# Scale the complete first objective, including its L1 term.
L = np.array([imb * np.max(a1), np.max(a2)])
l1_weights = np.array([imb, 1])
np.random.shuffle(a1)
np.random.shuffle(a2)
A1 = np.dot(Q1.T,np.dot(np.diag(a1),Q1))
A2 = np.dot(Q2.T,np.dot(np.diag(a2),Q2))
F = "QPh"


def Val(x):
    f1 = 1 / 2 * np.dot(x,np.dot(A1,x)) + np.dot(b1,x)
    f2 = 1 / 2 * np.dot(x,np.dot(A2,x)) + np.dot(b2,x)
    return np.array([imb * f1, f2])


def Gra(x):
    n = len(x)
    Gra_1 = np.dot(A1,x) + b1
    Gra_2 = np.dot(A2,x) + b2
    return np.vstack((imb * Gra_1, Gra_2))


def g(x):
    n = len(x)
    g1 = 1 / n * np.sum(np.abs(x))
    return l1_weights * g1
