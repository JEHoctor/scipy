import numpy as np
from scipy import stats
from scipy.special import gammaln, xlogy

def sample_int(alpha, beta, a, b, rng):
    m, n = alpha - 1, beta - 1
    d0 = np.arange(m + 1)[:, None]; d2 = np.arange(n + 1)[None, :]
    c0, c2, c1 = m - d0, n - d2, 1 + d0 + d2
    C = -(gammaln(c0 + 1) + gammaln(c2 + 1) + gammaln(c1 + 1))     # amortized
    a_, b_ = a[:, None, None], b[:, None, None]
    logw = C + xlogy(c0, a_) + xlogy(c2, 1 - b_) + xlogy(c1, b_ - a_)
    w = np.exp(logw - logw.max(axis=(1, 2), keepdims=True)).reshape(len(a), -1)
    cw = np.cumsum(w, axis=1)
    k = (cw < rng.random(len(a))[:, None] * cw[:, -1:]).sum(axis=1)
    i, j = np.divmod(k, n + 1)
    y = rng.beta(i + 1, j + 1)
    return np.clip(a + (b - a) * y, a, b)

rng = np.random.default_rng(0)
for alpha, beta, a, b in [(3, 5, .1, .6), (7, 2, .0, .3), (4, 4, .5, .5001), (20, 30, .9, .95), (1, 3, 0, 1)]:
    N = 200_000
    x = sample_int(alpha, beta, np.full(N, a), np.full(N, b), rng)
    d = stats.beta(alpha, beta)
    lo, hi = d.cdf(a), d.cdf(b)
    lsf = d.logsf  # tail check via ks on conditional cdf
    cdf = lambda t: (d.cdf(t) - lo) / (hi - lo)
    if hi - lo < 1e-12:  # far tail: use sf
        cdf = lambda t: (d.sf(a) - d.sf(t)) / (d.sf(a) - d.sf(b))
    print(alpha, beta, a, b, stats.kstest(x, cdf).pvalue)
