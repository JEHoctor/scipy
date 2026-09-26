import numpy as np
from scipy import stats
from bern import sample_int

def sample_real(alpha, beta, a, b, rng):
    # alpha, beta >= 1: integer-part mixture proposal, accept on fractional factor
    ia, ib = int(np.floor(alpha)), int(np.floor(beta))
    fa, fb = alpha - ia, beta - ib
    out = np.empty_like(a); todo = np.arange(len(a)); tries = 0
    while todo.size:
        x = sample_int(ia, ib, a[todo], b[todo], rng); tries += todo.size
        # x^fa increasing (max at b), (1-x)^fb decreasing (max at a)
        logr = fa * np.log(x / b[todo]) + fb * np.log1p(-x) - fb * np.log1p(-a[todo])
        ok = np.log(rng.random(todo.size)) < logr
        out[todo[ok]] = x[ok]; todo = todo[~ok]
    return out, len(a) / tries

rng = np.random.default_rng(1)
for args in [(2.5, 3.7, .0, 1.), (1.9, 1.9, .0, 1.), (2.5, 3.7, .3, .31), (9.99, 1.99, .8, .95)]:
    N = 200_000
    x, acc = sample_real(*args[:2], np.full(N, args[2]), np.full(N, args[3]), rng)
    d = stats.beta(*args[:2]); lo, hi = d.cdf(args[2]), d.cdf(args[3])
    print(args, "accept=%.3f" % acc, "p=%.3f" % stats.kstest(x, lambda t: (d.cdf(t) - lo) / (hi - lo)).pvalue)
