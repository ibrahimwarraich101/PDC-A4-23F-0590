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

Bonus: isoefficiency() estimates the n needed to keep E >= 0.6 as p doubles.
"""

import os

import numpy as np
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


def isoefficiency(m, target=0.6):
    """Bonus: estimate the smallest n that keeps E >= target for each p.

    Model fitted to the measurements (least squares, weighted by 1/n so every
    size counts equally):
        T_S(n)    = a * n                 serial work is linear in n
        T_o(n, p) = b_p + c_p * n         fixed cost per call (task dispatch, IPC,
                                          reduction) + per-point cost (shared memory
                                          bandwidth / hyper-threads competing for a core)
    Since E = T_S / (T_S + T_o), E >= target  <=>  T_S >= K * T_o with K = target/(1-target):
        n_min = K * b_p / (a - K * c_p)    if a > K * c_p
    otherwise no n is large enough: E only tends to a / (a + c_p) as n grows.
    """
    k = target / (1.0 - target)
    serial = m[m.p == 1].drop_duplicates("n")
    a = np.polyfit(serial.n, serial.T_S, 1, w=1.0 / serial.n)[0]
    out = []
    for p, g in m[m.p > 1].groupby("p"):
        c, b = np.polyfit(g.n, g.overhead, 1, w=1.0 / g.n)
        b = max(b, 0.0)
        e_limit = a / (a + c) if c > 0 else 1.0
        n_min = k * b / (a - k * c) if a > k * c else float("inf")
        out.append({"p": int(p), "b": b, "c": c, "e_limit": e_limit, "n_min": n_min})
    return a, pd.DataFrame(out)


def print_isoefficiency(m, target=0.6):
    a, iso = isoefficiency(m, target)
    print(f"Bonus: isoefficiency estimate (problem size needed to keep E >= {target})")
    print(f"  Fitted T_S(n) = {a:.3e} * n  seconds;  overhead model T_o = b + c*n")
    print(f"  {'p':>3} {'b (s)':>9} {'c (s/pt)':>10} {'E as n->inf':>12} {'n needed':>14} {'growth vs p/2':>14}")
    prev = None
    for r in iso.itertuples(index=False):
        n_txt = "unreachable" if np.isinf(r.n_min) else f"{r.n_min:,.0f}"
        if prev is None or np.isinf(prev):
            g_txt = "-"
        elif np.isinf(r.n_min):
            g_txt = "inf"
        else:
            g_txt = f"x{r.n_min / prev:.1f}"
        print(f"  {r.p:>3} {r.b:>9.4f} {r.c:>10.2e} {r.e_limit:>12.3f} {n_txt:>14} {g_txt:>14}")
        prev = r.n_min
    reachable = iso[~np.isinf(iso.n_min)]
    if len(reachable) >= 2:
        r0, r1 = reachable.iloc[-2], reachable.iloc[-1]
        print(f"  Doubling p from {int(r0.p)} to {int(r1.p)} needs about {r1.n_min / r0.n_min:.1f}x more "
              f"points to hold E >= {target}.")
    for r in iso[np.isinf(iso.n_min)].itertuples(index=False):
        print(f"  At p = {r.p} the per-point overhead caps efficiency at about {r.e_limit:.3f}, so no n reaches "
              f"E >= {target}. The workers compete for physical cores (hyper-threading) and "
              f"memory bandwidth, so this limit comes from the hardware, not from problem size.")
    print()


def main():
    raw = pd.read_csv(RAW_CSV)
    m = compute_metrics(raw)
    m.to_csv(METRICS_CSV, index=False, float_format="%.6f", na_rep="N/A")
    print("Performance metrics (median of runs per configuration)")
    print_table(m)
    print(f"Wrote {len(m)} rows to {os.path.relpath(METRICS_CSV, ROOT)}\n")
    print_isoefficiency(m)
    return m


if __name__ == "__main__":
    main()
