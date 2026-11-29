# PDC-A4-23F-0590 — Parallel Performance Analyzer

**Course:** Parallel & Distributed Computing, Assignment 4 (Question 3)
**Roll No:** 23F-0590
**Workload:** Option 3 — Monte-Carlo estimation of π with *n* samples

This project measures how a Monte-Carlo π estimator scales from 1 to 8 worker processes.
It compares a serial baseline against a Python `multiprocessing` version, computes the standard
parallel performance metrics, and plots the results.

## The workload

Throw *n* random points into the unit square. The fraction that lands inside the quarter circle
x² + y² ≤ 1 tends to π/4, so π ≈ 4 · hits / n.

- **Serial (T_S):** `estimate_pi_serial` in [src/montecarlo.py](src/montecarlo.py). Vectorised NumPy on one
  core, generating points in blocks of 2²¹ so memory stays bounded at n = 10⁸. This is the fastest
  single-threaded version and is the baseline for every speedup.
- **Parallel (T_P):** `estimate_pi_parallel`. The *n* points are split into *p* near-equal parts, and
  a `multiprocessing.Pool` of *p* workers counts the hits in each part with the same NumPy kernel.
  Each worker gets an independent random stream (`SeedSequence.spawn`), and the main process adds
  the *p* partial counts (the reduction).
- **Timing:** p = 1, 2, 4, 8 and n = 10⁶, 10⁷, 10⁸, 5 runs each; the median is used. One Pool per *p*
  is created and warmed up *before* the timed runs, so process start-up is not part of T_P.

## Machine specs

| | |
|---|---|
| CPU | 11th Gen Intel Core i5-1135G7 @ 2.40 GHz (Tiger Lake, turbo up to 4.2 GHz) |
| Cores / threads | 4 physical cores / 8 hardware threads (Hyper-Threading) |
| Cache | 8 MB shared L3 |
| RAM | 16 GB DDR4 (8 GB @ 3200 + 8 GB @ 2667 MT/s, so it runs at 2667) |
| OS | Windows 11 Pro 64-bit (build 26200) |
| Software | Python 3.15.0, NumPy 2.5.4, pandas 3.0.6, Matplotlib 3.11.2 |

It's a laptop, so clock speed depends on how many cores are busy and on temperature (see the analysis).

## How to run

```bash
pip install -r requirements.txt
python src/main.py
```

`main.py` runs everything end-to-end. It takes about 1.5 minutes on the machine above.

1. times the serial and parallel versions → `results/raw_timings.csv` (`workload,n,p,run,time_sec`)
2. computes the metrics → `results/metrics.csv`, and prints the table and the isoefficiency estimate
3. draws the figures → `figures/`

`python src/main.py --quick` is a few-second smoke test with small *n*. Its output goes to a separate,
git-ignored file and does not overwrite the real results. `metrics.py` and `plot.py` can also be run on their own.

## Metrics

For every (n, p), using the median of 5 runs:

| Metric | Formula |
|---|---|
| Speedup | S = T_S / T_P |
| Efficiency | E = S / p |
| Cost | C = p · T_P |
| Total overhead | T_o = p · T_P − T_S |
| Serial fraction (Karp-Flatt) | f = (1/S − 1/p) / (1 − 1/p), N/A at p = 1 |

## Results

Terminal output of `python src/main.py` (metrics step):

```
Performance metrics (median of runs per configuration)
----------------------------------------------------------------------------------
           n   p   T_S (s)   T_P (s)  Speedup  Effic.  Cost (s)   T_o (s)  f (K-F)
----------------------------------------------------------------------------------
   1,000,000   1    0.0543    0.0501    1.085   1.085    0.0501   -0.0042      N/A
   1,000,000   2    0.0543    0.0337    1.613   0.806    0.0673    0.0130   0.2400
   1,000,000   4    0.0543    0.0219    2.477   0.619    0.0877    0.0334   0.2049
   1,000,000   8    0.0543    0.0191    2.847   0.356    0.1526    0.0983   0.2585
----------------------------------------------------------------------------------
  10,000,000   1    0.5172    0.5272    0.981   0.981    0.5272    0.0101      N/A
  10,000,000   2    0.5172    0.3011    1.718   0.859    0.6021    0.0850   0.1643
  10,000,000   4    0.5172    0.1763    2.933   0.733    0.7053    0.1882   0.1213
  10,000,000   8    0.5172    0.1145    4.515   0.564    0.9164    0.3992   0.1103
----------------------------------------------------------------------------------
 100,000,000   1    5.1264    5.2257    0.981   0.981    5.2257    0.0993      N/A
 100,000,000   2    5.1264    3.0185    1.698   0.849    6.0370    0.9106   0.1776
 100,000,000   4    5.1264    1.6583    3.091   0.773    6.6332    1.5068   0.0980
 100,000,000   8    5.1264    1.0970    4.673   0.584    8.7763    3.6499   0.1017
----------------------------------------------------------------------------------

Bonus: isoefficiency estimate (problem size needed to keep E >= 0.6)
  Fitted T_S(n) = 5.132e-08 * n  seconds;  overhead model T_o = b + c*n
    p     b (s)   c (s/pt)  E as n->inf       n needed  growth vs p/2
    2    0.0044   8.58e-09        0.857        171,827              -
    4    0.0176   1.59e-08        0.763        960,434           x5.6
    8    0.0634   3.48e-08        0.596    unreachable            inf
  Doubling p from 2 to 4 needs about 5.6x more points to hold E >= 0.6.
  At p = 8 the per-point overhead caps efficiency at about 0.596, so no n reaches E >= 0.6.
```

The n = 10⁶, p = 1 row shows E slightly above 1 and a negative overhead. That's timing noise: both
runs take about 50 ms, so a few milliseconds of jitter change the ratio. It isn't real superlinear speedup.

## Figures

All figures are generated by [src/plot.py](src/plot.py) from `results/metrics.csv`.

### Dashboard
![Dashboard](figures/dashboard.png)

### Execution time
![Execution time vs p](figures/time_vs_p.png)

### Speedup
![Speedup vs p](figures/speedup_vs_p.png)

### Efficiency
![Efficiency vs p](figures/efficiency_vs_p.png)

### Overhead
![Overhead vs p](figures/overhead_vs_p.png)

## Project layout

```
PDC-A4-23F-0590/
├── src/
│   ├── main.py        ← runs everything end-to-end
│   ├── montecarlo.py  ← serial and parallel π estimators
│   ├── metrics.py     ← metrics table + isoefficiency bonus
│   └── plot.py        ← figures
├── results/
│   ├── raw_timings.csv
│   └── metrics.csv
├── figures/           ← all generated plots
├── README.md
├── requirements.txt
└── .gitignore
```
