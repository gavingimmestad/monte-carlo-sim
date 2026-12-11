"""The experiments behind the README: draws figures/*.png and prints the tables.

    python report.py

Takes about a minute. Needs matplotlib.
"""

import math
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")                       # draw to files, never open a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

import mcpi

SEED = 2026
SIZES = np.unique(np.geomspace(100, 1_000_000, 9).round().astype(int))
CONVERGENCE_RUNS, COVERAGE_RUNS = 100, 1_000
# The same five hues stepped for each surface, in an order that keeps neighbours
# distinguishable with colour blindness.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", muted="#666666", grid="#e7e7e7",
                  axis="#c2c2c2", series=("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")),
    "dark": dict(surface="#191919", ink="#efefef", muted="#9c9c9c", grid="#303030",
                 axis="#474747", series=("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b")),
}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
                     "font.size": 9.5, "mathtext.fontset": "dejavusans",
                     "lines.linewidth": 2, "lines.solid_capstyle": "round",
                     "lines.solid_joinstyle": "round"})
thousands = FuncFormatter(lambda value, _: f"{value:,.0f}")


def chart(theme, title, note):
    """A figure in the house style: hairline grid, quiet axes, title at the top, note below."""
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor=t["surface"])
    fig.subplots_adjust(left=0.1, right=0.8, top=0.86, bottom=0.17)
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["axis"])
    ax.tick_params(colors=t["muted"], labelsize=8.5)
    ax.grid(color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    fig.text(0.02, 0.95, title, color=t["ink"], fontsize=12.5, va="top")
    fig.text(0.02, 0.03, note, color=t["muted"], fontsize=8.5)
    return fig, ax, t


def label(ax, t, text):
    ax.set_xlabel(text, color=t["muted"])


def legend(ax, t):
    ax.legend(frameon=False, labelcolor=t["ink"], loc="upper left", bbox_to_anchor=(1.02, 1))


def save(fig, name, theme):
    fig.savefig(f"figures/{name}-{theme}.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def points_figure(theme):
    rng = np.random.default_rng(SEED)
    n = 1_000
    x, y = rng.random(n), rng.random(n)
    inside = x * x + y * y <= 1
    hits = int(inside.sum())
    fig, ax, t = chart(theme, f"{n:,} random points in the unit square",
                       f"{hits} of {n:,} fall inside the quarter circle: 4 × {hits} / {n:,} = "
                       f"{4 * hits / n:.3f}, against π = 3.142.")
    fig.subplots_adjust(left=0.06, right=0.7)
    ax.scatter(x[inside], y[inside], s=9, color=t["series"][0], linewidths=0, label=f"inside ({hits})")
    ax.scatter(x[~inside], y[~inside], s=9, color=t["series"][1], linewidths=0,
               label=f"outside ({n - hits})")
    arc = np.linspace(0, math.pi / 2, 200)
    ax.plot(np.cos(arc), np.sin(arc), color=t["muted"], linewidth=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    legend(ax, t)
    save(fig, "points", theme)


def running_figure(theme):
    est, se = mcpi.running(1_000_000, np.random.default_rng(SEED))
    k = np.unique(np.geomspace(10, est.size, 600).astype(int)) - 1     # log-spaced points
    z = NormalDist().inv_cdf(0.975)
    fig, ax, t = chart(theme, "Hit-or-miss estimate of π as points are added",
                       "Shaded: the 95% confidence interval after each point. "
                       "The points axis is logarithmic.")
    ax.fill_between(k + 1, est[k] - z * se[k], est[k] + z * se[k], color=t["series"][0],
                    alpha=0.12, linewidth=0)
    ax.plot(k + 1, est[k], color=t["series"][0])
    ax.axhline(math.pi, color=t["muted"], linewidth=1)
    ax.annotate("π", (1, math.pi), xycoords=("axes fraction", "data"), xytext=(6, 0),
                textcoords="offset points", va="center", color=t["ink"], fontsize=11)
    ax.set(xscale="log", xlim=(10, est.size), ylim=(2.6, 3.6))
    ax.xaxis.set_major_formatter(thousands)
    label(ax, t, "points")
    save(fig, "running", theme)


def convergence_figure(theme, rmse):
    fig, ax, t = chart(theme, "Root-mean-square error against sample size",
                       f"{CONVERGENCE_RUNS} runs at each size. Both axes are logarithmic. "
                       r"Grey: error falling as $1/\sqrt{n}$ and as $n^{-3/2}$.")
    for color, method in zip(t["series"], mcpi.METHODS):
        ax.plot(SIZES, rmse[method], color=color, marker="o", markersize=5,
                markeredgecolor=t["surface"], markeredgewidth=1.5, label=method)
    # Drawn a little off the data, so they don't hide behind the lines they describe.
    for power, start, text in ((-0.5, 3 * rmse["hit-or-miss"][0], r"$1/\sqrt{n}$"),
                               (-1.5, rmse["stratified"][0] / 3, r"$n^{-3/2}$")):
        ax.plot(SIZES, start * (SIZES / SIZES[0]) ** power, color=t["muted"], linewidth=1, zorder=1)
        ax.annotate(text, (SIZES[-1], start * (SIZES[-1] / SIZES[0]) ** power), xytext=(6, 0),
                    textcoords="offset points", va="center", color=t["muted"], fontsize=8.5)
    ax.set(xscale="log", yscale="log")
    ax.xaxis.set_major_formatter(thousands)
    label(ax, t, "samples")
    legend(ax, t)
    save(fig, "convergence", theme)


def main():
    rng = np.random.default_rng(SEED)
    print(f"One run of each method at n = 1,000,000 (seed {SEED}):\n")
    print("| Method | Estimate | Error | Standard error | 95% interval |\n|---|---|---|---|---|")
    for method in mcpi.METHODS:
        est, se = mcpi.estimate(method, 1_000_000, rng)
        low, high = mcpi.interval(est, se)
        print(f"| {method} | {est:.9f} | {est - math.pi:+.1e} | {se:.1e} | {low:.9f} to {high:.9f} |")

    sizes = (100, 1_000, 10_000, 100_000)
    print(f"\nShare of {COVERAGE_RUNS:,} 95% intervals that contain π:\n")
    print("| Method | " + " | ".join(f"n = {n:,}" for n in sizes) + " |\n|---|" + "---|" * len(sizes))
    for method in mcpi.METHODS:
        shares = (mcpi.coverage(method, n, COVERAGE_RUNS, rng) for n in sizes)
        print(f"| {method} | " + " | ".join(f"{share:.1%}" for share in shares) + " |")

    rmse, slopes = {}, {}
    for method in mcpi.METHODS:
        rmse[method], slopes[method] = mcpi.convergence(method, SIZES, CONVERGENCE_RUNS, rng)
    print(f"\nRoot-mean-square error over {CONVERGENCE_RUNS} runs:\n")
    print(f"| Method | n = {SIZES[0]:,} | n = {SIZES[-1]:,} | Slope of log error on log n |"
          "\n|---|---|---|---|")
    for method in mcpi.METHODS:
        print(f"| {method} | {rmse[method][0]:.1e} | {rmse[method][-1]:.1e} | {slopes[method]:.2f} |")

    for theme in THEMES:
        points_figure(theme)
        running_figure(theme)
        convergence_figure(theme, rmse)


if __name__ == "__main__":
    main()
