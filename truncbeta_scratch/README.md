# Truncated beta sampling prototypes (scratch, not for merge)

- `bern.py` — `sample_int(alpha, beta, a, b, rng)`: exact sampler for integer
  alpha, beta truncated to per-draw `[a, b]`. Picks a Bernstein/order-statistic
  component `(d0, d2)` with weight
  `a^c0 (1-b)^c2 (b-a)^c1 / (c0! c1! c2!)`, `c0 = m-d0`, `c2 = n-d2`,
  `c1 = 1+d0+d2`, then returns `a + (b-a) * Beta(d0+1, d2+1)`.
  Running it does a KS check on a few cases.
- `chk.py` — extra KS checks over seeds / edge cases for `sample_int`.
- `frac.py` — `sample_real`: non-integer alpha, beta >= 1 via rejection, using
  the floor(alpha), floor(beta) integer sampler as the proposal and accepting on
  `(x/b)^{frac alpha} ((1-x)/(1-a))^{frac beta}`.

Run from this directory: `python bern.py`, `python chk.py`, `python frac.py`.
