"""Figure 6: periodic restarts and fixed momentum, measured with Definition 4 on QPg and QPh."""
if __package__:
    from .definition4_curves import main
else:
    from definition4_curves import main


if __name__ == "__main__":
    main(("norm2",))
