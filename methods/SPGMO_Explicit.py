"""Ordinary SPGMO with row-wise BB scales frozen during the explicit search."""
if __package__:
    from .paper_methods import run
else:
    from paper_methods import run


def MGD(Func, x, erro, k_max, **options):
    return run(Func, x, erro, k_max, policy="explicit", scaled=True, **options)
