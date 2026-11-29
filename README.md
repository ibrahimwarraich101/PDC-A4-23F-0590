# PDC-A4-23F-0590 — Parallel Performance Analyzer

**Course:** Parallel & Distributed Computing, Assignment 4 (Question 3)
**Roll No:** 23F-0590
**Workload:** Option 3 — Monte-Carlo estimation of π with *n* samples

This project measures how a Monte-Carlo π estimator scales from 1 to 8 worker processes.
It compares a serial baseline against a Python `multiprocessing` version, computes the standard
parallel performance metrics, and plots the results.

> Work in progress. Results, figures and analysis are added as the project develops.

## Project layout

```
PDC-A4-23F-0590/
├── src/
│   ├── main.py        ← runs everything end-to-end
│   ├── montecarlo.py  ← serial and parallel π estimators
│   ├── metrics.py
│   └── plot.py
├── results/
│   ├── raw_timings.csv
│   └── metrics.csv
├── figures/           ← all generated plots
├── README.md
├── requirements.txt
└── .gitignore
```
