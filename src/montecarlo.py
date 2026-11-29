"""Monte-Carlo estimation of pi.

Throw n random points into the unit square [0, 1) x [0, 1). The fraction that lands
inside the quarter circle x^2 + y^2 <= 1 tends to pi/4, so pi ~= 4 * hits / n.
"""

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
