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

## Analysis

**What the speedup curve shows.** Monte-Carlo π is embarrassingly parallel: the workers never
communicate while they work, and the only data moved is *p* seeds out and *p* integer counts back.
In theory the speedup should therefore be close to linear. The measured curve is clearly sublinear,
and the gap to the ideal line widens as *p* grows. At n = 10⁸ the speedup is 1.70, 3.09 and 4.67 for
p = 2, 4 and 8. The n = 10⁷ and n = 10⁸ curves almost overlap, while n = 10⁶ flattens to 2.85 at p = 8.
This means two different kinds of overhead are at work.

**Fixed overhead, which matters for small n.** Even with the Pool created ahead of time, every
parallel call still pays for task dispatch through the Pool's queues, pickling the arguments
(sizes and `SeedSequence` objects) and the results, waking the worker processes, and the final
reduction. The fitted fixed term *b* grows with *p*: about 4 ms at p = 2, 18 ms at p = 4 and 63 ms at
p = 8. At n = 10⁶ the whole serial job takes only 54 ms, so this cost dominates. Efficiency
drops to 0.36 at p = 8, and the Karp-Flatt serial fraction rises again (0.20 → 0.26) from p = 4 to p = 8.
A serial fraction that grows with *p* is the sign of parallel overhead rather than true serial work.
Process start-up itself is excluded from the timing. If it were included (creating a Windows `spawn`
pool takes tens to hundreds of milliseconds), small-n speedup would be even worse.

**Overhead that grows with n, which limits large n.** For n ≥ 10⁷ the total overhead T_o grows in
proportion to n (0.91 s at p = 2 and 3.65 s at p = 8, with n = 10⁸). That can't be dispatch cost. It's
hardware contention. (1) The CPU has 4 physical cores, so at p = 8 pairs of workers share a core
through Hyper-Threading and compete for its floating-point units. Hyper-Threading still helped:
going from 4 to 8 workers raised the speedup by about 1.5×, but not 2×. (2) Each block of 2²¹ points
uses about 32 MB of arrays, much more than the 8 MB L3 cache, so the kernel streams through
DRAM, and every worker shares the same memory bandwidth. (3) On a laptop, the turbo clock is
highest with one busy core and drops when all cores are loaded. This probably explains why
efficiency is already only 0.85 at p = 2 and why f is higher at p = 2 (0.18) than at p = 4 (0.10).

**Amdahl's law and Karp-Flatt.** For large n, f settles at about 0.10 for p = 4 and 8. Under Amdahl's
law that would cap the speedup near 1 / f ≈ 10 on unlimited processors. Since this "serial fraction"
is really contention, the practical limit on this machine is lower: adding workers beyond the
8 hardware threads cannot help.

**Isoefficiency and scalability.** Efficiency rises with n for a fixed p (at p = 4: 0.62 → 0.73 → 0.77)
and falls with p for a fixed n, which is the usual trade-off. The isoefficiency estimate shows that
keeping E ≥ 0.6 needs about 1.7 × 10⁵ points at p = 2 and 9.6 × 10⁵ at p = 4, i.e. 5.6× more work when
p doubles, so the system is only moderately scalable. At p = 8 the overhead per point is so high that
efficiency levels off at about 0.596 however large n gets: the measured 0.584 at n = 10⁸ is already
close to that limit. So the program scales well in software, with almost no communication, but on
this hardware it stops scaling at the number of physical cores and the memory bandwidth. Larger
problems can't fix that; more cores and more memory bandwidth can.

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
