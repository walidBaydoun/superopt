"""The 95% interval of a mean over circuits when circuits of one family are not independent.

The circuits of the comparisons come in families: one algorithm at many widths, or random circuits of one generator. Treating each circuit as a draw of its own makes the interval too narrow.
Here a family is the unit: the variance of the mean is G/(G-1) times the sum over the families of the squared sum of (value - mean), over n^2 (the usual variance for clustered data), and the
half width is Student's t for G - 1 degrees of freedom. With one circuit per family it is the usual t interval.
"""
import math
import statistics as st


def mean_ci(values, families):
    """[mean, half of the 95% interval], rounded to 0.01; the half is None for a single family."""
    from scipy.stats import t
    values, sums = list(values), {}
    mean, n = st.mean(values), len(values)
    for v, f in zip(values, families, strict=True):
        sums[f] = sums.get(f, 0.0) + v - mean
    g = len(sums)
    if g < 2:
        return [round(mean, 2), None]
    return [round(mean, 2), round(float(t.ppf(0.975, g - 1)) * math.sqrt(g / (g - 1) * sum(s * s for s in sums.values())) / n, 2)]
