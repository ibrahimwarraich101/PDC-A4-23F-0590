"""Run the whole performance study end-to-end.

    python src/main.py            # full study: n = 1e6, 1e7, 1e8
    python src/main.py --quick    # smoke test with small n (does not overwrite results)

Steps:
  1. Time the serial estimator (T_S) and the parallel estimator for p = 1, 2, 4, 8.
     Every (n, p) configuration is run REPEATS times and every run is saved.
  2. Compute the metrics (metrics.py), if that module exists.
  3. Draw the figures (plot.py), if that module exists.
"""

import argparse
import csv
import importlib.util
import os
import sys
import time
from multiprocessing import Pool

from montecarlo import estimate_pi_parallel, estimate_pi_serial

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC_DIR)
RESULTS_DIR = os.path.join(ROOT, "results")
RAW_CSV = os.path.join(RESULTS_DIR, "raw_timings.csv")

SIZES = [10**6, 10**7, 10**8]
PROCS = [1, 2, 4, 8]
REPEATS = 5

# The serial baseline gets its own workload label so metrics.py can pick out T_S
# without confusing it with the parallel version run on a single worker (p = 1).
SERIAL = "montecarlo_serial"
PARALLEL = "montecarlo_parallel"


def time_call(fn, *args, **kwargs):
    """Return (result, wall-clock seconds) for one call."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def run_timings(sizes, procs, repeats):
    """Time every configuration and return rows of (workload, n, p, run, time_sec)."""
    rows = []

    # Serial baseline T_S.
    for n in sizes:
        estimate_pi_serial(1000)  # warm-up: NumPy and the RNG are loaded before timing
        for run in range(1, repeats + 1):
            pi, t = time_call(estimate_pi_serial, n, seed=run)
            rows.append((SERIAL, n, 1, run, t))
            print(f"  serial    n={n:>11,}  run {run}  {t:8.4f} s  pi~{pi:.6f}")

    # Parallel version: one Pool per p, created BEFORE the timed runs and reused,
    # so process start-up is not part of T_P. A warm-up call makes every worker
    # import NumPy before the first timed run.
    for p in procs:
        with Pool(processes=p) as pool:
            estimate_pi_parallel(p * 1000, p, pool=pool)
            for n in sizes:
                for run in range(1, repeats + 1):
                    pi, t = time_call(estimate_pi_parallel, n, p, pool=pool, seed=run)
                    rows.append((PARALLEL, n, p, run, t))
                    print(f"  parallel  n={n:>11,}  p={p}  run {run}  {t:8.4f} s  pi~{pi:.6f}")
    return rows


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "n", "p", "run", "time_sec"])
        for workload, n, p, run, t in rows:
            w.writerow([workload, n, p, run, f"{t:.6f}"])


def run_step(module_name):
    """Run module.main() if src/<module_name>.py exists (lets main.py work before every step is written)."""
    if importlib.util.find_spec(module_name) is None:
        print(f"[skip] {module_name}.py not found")
        return
    module = importlib.import_module(module_name)
    module.main()


def main():
    parser = argparse.ArgumentParser(description="Monte-Carlo pi performance study")
    parser.add_argument("--quick", action="store_true",
                        help="small sizes and 2 repeats, written to results/quick_timings.csv")
    args = parser.parse_args()

    if args.quick:
        sizes, repeats, out = [10**5, 10**6], 2, os.path.join(RESULTS_DIR, "quick_timings.csv")
    else:
        sizes, repeats, out = SIZES, REPEATS, RAW_CSV

    print(f"Python {sys.version.split()[0]}, {os.cpu_count()} logical CPUs")
    print(f"Timing sizes={sizes}, p={PROCS}, {repeats} runs each\n")
    t0 = time.perf_counter()
    rows = run_timings(sizes, PROCS, repeats)
    write_csv(rows, out)
    print(f"\nWrote {len(rows)} rows to {os.path.relpath(out, ROOT)} "
          f"({time.perf_counter() - t0:.1f} s total)\n")

    if args.quick:
        return
    run_step("metrics")
    run_step("plot")


if __name__ == "__main__":
    main()
