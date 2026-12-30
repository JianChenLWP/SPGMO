"""MPC ABB_ls_PS experiment. Set return_info=True for accuracy and work counters."""
if __package__:
    from .paper_methods import run
else:
    from paper_methods import run


def MGD(Func, x, erro, k_max, **options):
    return run(Func, x, erro, k_max, policy="backtrack", scaled=True, momentum="convex", portfolio=True,
               **options)
