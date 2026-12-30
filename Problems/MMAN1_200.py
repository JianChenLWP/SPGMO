"""Ordinary composite M-MAN_1, n=200."""
if __package__:
    from .mman1 import Gra, Ifindomain, Val, g, interval_start, smooth_domain, value_change, width
else:
    from mman1 import Gra, Ifindomain, Val, g, interval_start, smooth_domain, value_change, width

F = "MMAN1_200"
dim = 200
