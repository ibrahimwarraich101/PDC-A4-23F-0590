"""Metrics engine: turn raw timings into speedup, efficiency, cost, overhead and serial fraction.

    python src/metrics.py

Reads results/raw_timings.csv, takes the median of the repeated runs for every
(n, p) and writes results/metrics.csv. For each (n, p):

    T_S  serial time (median of the montecarlo_serial runs for that n)
    T_P  parallel time on p workers (median)
    S    speedup             = T_S / T_P
    E    efficiency          = S / p
    C    cost                = p * T_P
    T_o  total overhead      = p * T_P - T_S
    f    serial fraction     = (1/S - 1/p) / (1 - 1/p)   (Karp-Flatt; undefined at p = 1)

f is the experimentally determined serial fraction: Amdahl's law solved for f
using the measured speedup. If f stays flat as p grows, the limit is truly serial
work; if it grows with p, the limit is parallel overhead (start-up, IPC, contention).
"""

import os

import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC_DIR)
RAW_CSV = os.path.join(ROOT, "results", "raw_timings.csv")
METRICS_CSV = os.path.join(ROOT, "results", "metrics.csv")

SERIAL = "montecarlo_serial"
PARALLEL = "montecarlo_parallel"


def karp_flatt(speedup, p):
    """Serial fraction f from Amdahl's law; None at p = 1, where it is undefined (0/0)."""
    if p == 1:
        return None
    return (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p)


def compute_metrics(raw):
    medians = raw.groupby(["workload", "n", "p"], as_index=False)["time_sec"].median()
    t_s = medians[medians.workload == SERIAL].set_index("n")["time_sec"]
    par = medians[medians.workload == PARALLEL].sort_values(["n", "p"])

    rows = []
    for r in par.itertuples(index=False):
        ts, tp, p = t_s[r.n], r.time_sec, r.p
        s = ts / tp
        rows.append({
            "n": r.n,
            "p": p,
            "T_S": ts,
            "T_P": tp,
            "speedup": s,
            "efficiency": s / p,
            "cost": p * tp,
            "overhead": p * tp - ts,
            "serial_fraction": karp_flatt(s, p),
        })
    return pd.DataFrame(rows)


def print_table(m):
    header = (f"{'n':>12} {'p':>3} {'T_S (s)':>9} {'T_P (s)':>9} {'Speedup':>8} "
              f"{'Effic.':>7} {'Cost (s)':>9} {'T_o (s)':>9} {'f (K-F)':>8}")
    line = "-" * len(header)
    print(line)
    print(header)
    print(line)
    prev_n = None
    for r in m.itertuples(index=False):
        if prev_n is not None and r.n != prev_n:
            print(line)
        prev_n = r.n
        f = "N/A" if pd.isna(r.serial_fraction) else f"{r.serial_fraction:.4f}"
        print(f"{r.n:>12,} {r.p:>3} {r.T_S:>9.4f} {r.T_P:>9.4f} {r.speedup:>8.3f} "
              f"{r.efficiency:>7.3f} {r.cost:>9.4f} {r.overhead:>9.4f} {f:>8}")
    print(line)


def main():
    raw = pd.read_csv(RAW_CSV)
    m = compute_metrics(raw)
    m.to_csv(METRICS_CSV, index=False, float_format="%.6f", na_rep="N/A")
    print("Performance metrics (median of runs per configuration)")
    print_table(m)
    print(f"Wrote {len(m)} rows to {os.path.relpath(METRICS_CSV, ROOT)}\n")
    return m


if __name__ == "__main__":
    main()
