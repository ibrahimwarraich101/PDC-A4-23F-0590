"""Monte-Carlo estimation of pi.

Throw n random points into the unit square [0, 1) x [0, 1). The fraction that lands
inside the quarter circle x^2 + y^2 <= 1 tends to pi/4, so pi ~= 4 * hits / n.
"""

from multiprocessing import Pool

import numpy as np

# Points are generated in blocks so memory stays bounded for large n
# (n = 1e8 at once would need ~1.6 GB for x and y; one block needs ~32 MB).
CHUNK = 1 << 21  # 2,097,152 points per block


def count_hits(n, seed):
    """Count how many of n random points fall inside the quarter circle.

    Vectorised NumPy on a single core: this is the fastest single-threaded
    version, and the parallel workers reuse it for their share of the points.
    """
    rng = np.random.default_rng(seed)
    hits = 0
    remaining = n
    while remaining > 0:
        m = min(CHUNK, remaining)
        x = rng.random(m)
        y = rng.random(m)
        # x*x + y*y <= 1 is the same as being inside the circle, without a sqrt.
        hits += int(np.count_nonzero(x * x + y * y <= 1.0))
        remaining -= m
    return hits


def estimate_pi_serial(n, seed=12345):
    """Serial baseline (T_S): one process does all n samples."""
    return 4.0 * count_hits(n, seed) / n


def split_work(n, p):
    """Split n samples into p near-equal parts (the first n % p parts get one extra)."""
    base, extra = divmod(n, p)
    return [base + (1 if i < extra else 0) for i in range(p)]


def estimate_pi_parallel(n, p, pool=None, seed=12345):
    """Parallel version: p worker processes each count hits for about n/p points.

    Each worker gets its own independent random stream (SeedSequence.spawn),
    so no two workers produce the same points. The main process then adds
    the p partial counts together, which is the reduction step.

    `pool` lets the caller reuse an existing Pool of p workers. The timing loop
    does this so that process start-up isn't counted again on every run.
    """
    sizes = split_work(n, p)
    seeds = np.random.SeedSequence(seed).spawn(p)
    if pool is None:
        with Pool(processes=p) as own_pool:
            partial = own_pool.starmap(count_hits, zip(sizes, seeds))
    else:
        partial = pool.starmap(count_hits, zip(sizes, seeds))
    return 4.0 * sum(partial) / n
