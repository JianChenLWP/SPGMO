"""Portfolios: g is the simplex indicator; only feasible portfolios enter.

Use --no-show for batch execution. See front_values.py for objective
evaluation and purity_common.py for dominance and duplicate handling.
"""
if __name__ == "__main__":
    if __package__:
        from .purity_common import main
    else:
        from purity_common import main

    main("ps")
