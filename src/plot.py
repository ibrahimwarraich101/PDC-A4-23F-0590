"""Draw the performance figures from results/metrics.csv into figures/.

    python src/plot.py

Figures (one line per problem size n, p on a log2 axis):
    time_vs_p.png        execution time T_P (log scale), serial T_S shown for reference
    speedup_vs_p.png     speedup S with the ideal S = p line dashed
    efficiency_vs_p.png  efficiency E with the E = 0.6 target used by the isoefficiency bonus
    overhead_vs_p.png    total overhead T_o = p*T_P - T_S (log scale)
    dashboard.png        the four plots above in a 2x2 grid
"""

import os

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC_DIR)
METRICS_CSV = os.path.join(ROOT, "results", "metrics.csv")
FIG_DIR = os.path.join(ROOT, "figures")

# Fixed colour + marker per problem size (colour never carries identity alone).
SERIES_STYLE = {
    10**6: {"color": "#257de0", "marker": "o"},
    10**7: {"color": "#f47230", "marker": "s"},
    10**8: {"color": "#00b894", "marker": "^"},
}
INK = "#2b2b2b"        # titles and labels
MUTED = "#6b6b6b"      # axes, ticks, reference lines
GRID = "#e4e4e4"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def n_label(n):
    return f"n = 1e{len(str(int(n))) - 1}"


def p_axis(ax, procs):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(procs))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(p) for p in procs])
    ax.set_xlabel("Number of worker processes p")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_series(ax, m, column, label_ends=True, fmt="{:.2f}"):
    """One line per n; the value at the last point is written next to it (end label)."""
    ends = []
    for n, g in m.groupby("n"):
        g = g[g[column] > 0] if ax.get_yscale() == "log" else g
        st = SERIES_STYLE.get(n, {"color": MUTED, "marker": "o"})
        ax.plot(g.p, g[column], color=st["color"], marker=st["marker"], markersize=6,
                linewidth=2, label=n_label(n))
        if label_ends and len(g):
            last = g.iloc[-1]
            ends.append((last.p, last[column], f"{n_label(n)}: " + fmt.format(last[column])))
    place_end_labels(ax, ends)


def place_end_labels(ax, ends, min_gap_pt=11):
    """Write each series' final value beside its last point, pushing labels apart vertically
    so two lines that end close together never get overlapping text."""
    if not ends:
        return
    fig = ax.figure
    fig.canvas.draw()  # fixes the axis limits so data -> display conversion is final
    to_px = ax.transData.transform
    pt = fig.dpi / 72.0
    items = sorted(((to_px((x, y))[1], x, y, text) for x, y, text in ends))
    placed = []
    for y_px, x, y, text in items:
        if placed and y_px - placed[-1] < min_gap_pt * pt:
            y_px = placed[-1] + min_gap_pt * pt
        placed.append(y_px)
        dy_pt = (y_px - to_px((x, y))[1]) / pt
        ax.annotate(text, (x, y), xytext=(7, dy_pt), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK)


def plot_time(ax, m, procs):
    ax.set_yscale("log")
    draw_series(ax, m, "T_P", fmt="{:.3f} s")
    # Serial baseline as a short tick at p = 1 for each n (same colour as its line).
    for n, g in m.groupby("n"):
        ax.scatter([procs[0]], [g.T_S.iloc[0]], marker="_", s=260, linewidths=2,
                   color=SERIES_STYLE.get(n, {"color": MUTED})["color"], zorder=3)
    p_axis(ax, procs)
    ax.set_ylabel("Execution time T_P (s, log scale)")
    ax.set_title("Execution time vs p")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, marker="_", markersize=14, linestyle="none", mew=2))
    labels.append("serial T_S (at p = 1)")
    ax.legend(handles, labels, loc="upper right")


def plot_speedup(ax, m, procs):
    ax.plot(procs, procs, linestyle="--", color=MUTED, linewidth=1.5, label="ideal S = p")
    draw_series(ax, m, "speedup")
    p_axis(ax, procs)
    ax.set_ylabel("Speedup S = T_S / T_P")
    ax.set_title("Speedup vs p")
    ax.legend(loc="upper left")


def plot_efficiency(ax, m, procs):
    ax.axhline(1.0, linestyle="--", color=MUTED, linewidth=1.5, label="ideal E = 1")
    ax.axhline(0.6, linestyle=":", color=MUTED, linewidth=1.5, label="target E = 0.6")
    draw_series(ax, m, "efficiency")
    p_axis(ax, procs)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Efficiency E = S / p")
    ax.set_title("Efficiency vs p")
    ax.legend(loc="lower left")


def plot_overhead(ax, m, procs):
    ax.set_yscale("log")
    draw_series(ax, m, "overhead", fmt="{:.3f} s")
    p_axis(ax, procs)
    ax.set_ylabel("Total overhead T_o = p·T_P − T_S (s, log scale)")
    ax.set_title("Parallel overhead vs p")
    ax.legend(loc="upper left")
    dropped = m[m.overhead <= 0]
    if len(dropped):
        note = "; ".join(f"{n_label(r.n)}, p = {r.p}: T_o = {r.overhead:.4f} s" for r in dropped.itertuples())
        ax.text(0.99, 0.02, f"Not shown (T_o ≤ 0, timing noise): {note}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, color=MUTED)


PLOTS = [
    ("time_vs_p.png", plot_time),
    ("speedup_vs_p.png", plot_speedup),
    ("efficiency_vs_p.png", plot_efficiency),
    ("overhead_vs_p.png", plot_overhead),
]


def main():
    m = pd.read_csv(METRICS_CSV, na_values="N/A").sort_values(["n", "p"])
    procs = sorted(m.p.unique().tolist())
    os.makedirs(FIG_DIR, exist_ok=True)

    for name, fn in PLOTS:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        fn(ax, m, procs)
        ax.margins(x=0.08)
        ax.set_xlim(right=procs[-1] * 2.1)  # room for the end labels
        fig.savefig(os.path.join(FIG_DIR, name))
        plt.close(fig)
        print(f"  saved figures/{name}")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (_, fn) in zip(axes.flat, PLOTS):
        fn(ax, m, procs)
        ax.set_xlim(right=procs[-1] * 2.1)
    fig.suptitle("Monte-Carlo π: parallel performance dashboard (median of 5 runs)",
                 fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "dashboard.png"))
    plt.close(fig)
    print("  saved figures/dashboard.png")


if __name__ == "__main__":
    main()
