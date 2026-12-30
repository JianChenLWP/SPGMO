"""Size and operating profitability, risk multiplier 10."""
if __package__:
    from .FF100MEOP import Ifindomain, STATS_PATH, V, a, dim, interval_start, scaled_functions, width
else:
    from FF100MEOP import Ifindomain, STATS_PATH, V, a, dim, interval_start, scaled_functions, width

F = "FF100MEOPb"
imb = 10
Val, Gra = scaled_functions(imb)
