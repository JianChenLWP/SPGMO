"""Periodic momentum restarts of the same ASPGMO_L implementation."""
if __package__:
    from .paper_methods import run
else:
    from paper_methods import run


def MGD(Func, x, erro, k_max, restart=None, **options):
    return run(Func, x, erro, k_max, policy="known", scaled=True, momentum="convex",
               restart=restart, **options)
