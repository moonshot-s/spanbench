"""Estimate power for a two-sided exact McNemar test on paired outcomes.

Average over the possible numbers of discordant pairs. Each pair describes
one independent program.
"""

from functools import lru_cache
from math import comb, fsum


@lru_cache(None)
def critical(m):
    # Two tails. Under the paired null each discordant direction has p=1/2.
    mass = 0
    for k in range(m // 2 + 1):
        mass += comb(m, k)
        if 40 * mass > 2**m:
            return k - 1
    raise AssertionError


def binom(m, k, p):
    return comb(m, k) * (p**k) * ((1 - p) ** (m - k))


@lru_cache(None)
def reject(m, win):
    c = critical(m)
    return fsum(binom(m, k, win) + binom(m, k, 1 - win) for k in range(c + 1))


def power(n, q, effect):
    """Use n pairs, disagreement probability q and an absolute success-rate difference."""
    assert 0 <= effect <= q <= 1 and q > 0
    win = (q + effect) / (2 * q)
    return fsum(binom(n, m, q) * reject(m, win) for m in range(n + 1))


if __name__ == "__main__":
    for n in [29, 100, 200, 300, 400, 500]:
        print(n, [round(power(n, q, 0.10), 4) for q in (0.20, 0.30, 0.40, 0.50)])
        assert power(n, 0.30, 0) <= 0.05
