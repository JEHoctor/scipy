from bern import sample_int
import numpy as np
from scipy import stats
for seed in range(5):
    rng = np.random.default_rng(seed + 10)
    for args in [(1, 3, 0., 1.), (2, 1, .2, .9), (1, 1, .3, .4)]:
        N = 200_000
        x = sample_int(*args[:2], np.full(N, args[2]), np.full(N, args[3]), rng)
        d = stats.beta(*args[:2]); lo, hi = d.cdf(args[2]), d.cdf(args[3])
        print(seed, args, round(stats.kstest(x, lambda t: (d.cdf(t) - lo) / (hi - lo)).pvalue, 3))
