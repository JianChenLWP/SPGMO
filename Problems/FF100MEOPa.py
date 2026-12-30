"""Size and operating profitability, risk multiplier 1."""
if __package__:
    from .FF100MEOP import Ifindomain, STATS_PATH, V, a, dim, interval_start, scaled_functions, width
else:
    from FF100MEOP import Ifindomain, STATS_PATH, V, a, dim, interval_start, scaled_functions, width

F = "FF100MEOPa"
imb = 1
Val, Gra = scaled_functions(imb)
