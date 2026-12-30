"""Run the portfolio selection experiments and export the results for the paper."""


if __name__ == "__main__":
    if __package__:
        from .paper_runs import main
    else:
        from paper_runs import main

    main("ps")
