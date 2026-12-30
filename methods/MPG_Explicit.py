"""Ordinary MPG-Explicit with the MPC inexact SPG and Definition 4 test."""
if __package__:
    from .paper_methods import run
else:
    from paper_methods import run


def MGD(Func, x, erro, k_max, **options):
    return run(Func, x, erro, k_max, policy="explicit", scaled=False, **options)
