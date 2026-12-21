"""Vector figures at final print size, using only the published CSV tables."""

import os
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "tmp/mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.6,
        "text.color": "#172b3a",
        "axes.labelcolor": "#28404f",
        "xtick.color": "#405965",
        "ytick.color": "#405965",
    }
)
ink = "#172b3a"
teal = "#006960"
gray = "#536875"
copper = "#a34017"


def data(file):
    with (HERE / "results" / f"{file}.csv").open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    (HERE / "src").mkdir(exist_ok=True)
    fig.savefig(
        HERE / "src" / f"{name}.pdf", metadata={"CreationDate": None, "Creator": "SpanBench"}
    )
    plt.close(fig)


def fmt(ax, ticks):
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.tick_params(axis="x", pad=2.5, length=0, labelsize=8)
    ax.set_axisbelow(True)
    for t in ticks:
        ax.axvline(t, c="#dae1e3", lw=0.7, zorder=0)


def canvas():
    """Plot the change from three masks per gap to eight masks in total."""
    rows = data("canvas_summary")
    fig = plt.figure(figsize=(6.2, 2.58))
    ax = fig.add_axes([0.508, 0.213, 0.314, 0.668])
    fmt(ax, [-100, -50, 0, 50])
    ax.set(xlim=(-102, 52), ylim=(-0.6, 7.8))
    ax.axvline(0, color=gray, lw=1.1, zorder=0)
    ax.set_xlabel("Change (points)", fontsize=8.4, labelpad=3)

    def text(x, y, t, **args):
        ax.text(
            x,
            y,
            t,
            transform=ax.get_yaxis_transform(),
            va="center",
            clip_on=False,
            fontsize=8.25,
            **args,
        )

    for x, t in [
        (-1.61, "Split"),
        (-1.16, "Gaps"),
        (-0.87, "Slots"),
        (-0.54, "Solved"),
        (-0.18, "Pairs"),
        (1.10, "Change"),
        (1.41, "Adj. p"),
    ]:
        text(x, 8.52, t, weight="bold", ha="left" if t == "Split" else "center")
    ax.axhline(2.94, -1.60, 1.54, color="#cddbdd", lw=0.7, clip_on=False)
    for y, r in zip([7, 6, 5, 4, 2, 1, 0], rows, strict=True):
        if r["k"] == "1":
            text(-1.61, y, "Dev" if r["split"] == "dev" else "Held out", weight="bold")
        text(-1.16, y, r["k"], ha="center")
        text(-0.87, y, r["fs_slots"] + " → " + r["ft_slots"], ha="center")
        text(-0.54, y, r["fs"] + " → " + r["ft"], ha="center", weight="bold")
        text(-0.12, y, r["n"], ha="right")
        lo, m, hi = [float(r[k]) for k in ("lo", "pct", "hi")]
        p = float(r["holm"])
        color = teal if m > 0 else copper if m < 0 else gray
        text(
            1.22,
            y,
            format(m, "+.1f").replace("-", "−") if m else "0.0",
            ha="right",
            color=color,
            weight="bold",
        )
        text(
            1.54,
            y,
            "<.001" if p < 0.001 else "1.00" if p == 1 else format(p, ".3f"),
            ha="right",
        )
        ax.plot([lo, hi], [y, y], c=color, lw=1.85, solid_capstyle="round")
        ax.scatter([m], [y], s=42, c=color, edgecolors="white", lw=0.6, zorder=3)
    save(fig, "canvas")


def forest():
    rows = [r for r in data("contrasts") if r["name"].startswith("base_k")]
    fig = plt.figure(figsize=(6.2, 1.90))
    ax = fig.add_axes([0.247, 0.23, 0.441, 0.635])
    fmt(ax, [-20, 0, 20, 40, 60, 80])
    ax.set(xlim=(-20, 80), ylim=(-0.5, 3.5))
    ax.axvline(0, c=gray, lw=1)
    ax.set_xlabel("Joint minus separate (percentage points)", fontsize=8.4, labelpad=3)

    def label(x, y, t, **attrs):
        ax.text(
            x, y, t, va="center", transform=ax.get_yaxis_transform(), clip_on=False, **attrs
        )

    for x, t in [(-0.53, "Gaps"), (-0.31, "Cases"), (1.07, "Gap"), (1.30, "95% interval")]:
        label(x, 3.93, t, weight="bold", fontsize=8.4)
    for y, r in zip(range(3, -1, -1), rows):
        lo, m, hi = map(float, (r["lo"], r["pct"], r["hi"]))
        label(-0.47, y, r["name"][-1], weight="bold")
        label(-0.18, y, r["n"], ha="right")
        label(1.235, y, f"{m:+.1f}", ha="right", weight="bold", color=teal, fontsize=8.5)
        label(1.30, y, f"[{lo:+.1f}, {hi:+.1f}]".replace("-", "−"), fontsize=8.45)
        ax.plot([lo, hi], [y, y], c=teal, lw=1.8, solid_capstyle="round")
        ax.scatter([m], [y], s=40, color=teal, edgecolor="white", lw=0.65, zorder=3)
    save(fig, "protocol")


def bounds():
    rows = data("locality_coverage")
    fig = plt.figure(figsize=(6.2, 2.5))
    ax = fig.add_axes([0.347, 0.221, 0.439, 0.658])
    fmt(ax, [0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.set(xlim=(0, 100), ylim=(-0.6, 6.6))

    def txt(x, y, s, **kw):
        ax.text(x, y, s, transform=ax.get_yaxis_transform(), clip_on=False, va="center", **kw)

    txt(-0.78, 7.09, "Split", weight="bold", fontsize=8.5)
    txt(-0.44, 7.09, "Interface", weight="bold", fontsize=8.5)
    txt(1.11, 7.09, "Exact / total", weight="bold", fontsize=8.5)
    for split, top in [("dev", 6), ("held", 2)]:
        txt(-0.78, top, "Dev" if top == 6 else "Held out", fontsize=8.6, weight="bold")
        for j, (key, name) in enumerate(
            [
                ("window_targets", "Diffusion"),
                ("ar_patch_chat", "AR patch"),
                ("ar_repair_chat", "AR rewrite"),
            ]
        ):
            r = next(r for r in rows if r["system"] == key and r["split"] == split)
            n, lo, hi, old = map(
                int, [r["attempted"], r["exact_complete"], r["upper"], r["old"]]
            )
            y = top - j
            txt(-0.44, y, name, fontsize=8.6)
            txt(
                1.11,
                y,
                f"{lo} / {n}" if lo == hi else f"{lo}–{hi} / {n}",
                fontsize=8.6,
                weight="bold" if lo == hi else "normal",
            )
            if lo == hi:
                ax.scatter([100 * lo / n], [y], s=39, c=teal, zorder=5)
            else:
                ax.plot(
                    [100 * lo / n, 100 * hi / n], [y, y], lw=3.4, c=gray, solid_capstyle="butt"
                )
                ax.plot(
                    [100 * lo / n, 100 * hi / n],
                    [y, y],
                    lw=0,
                    c=gray,
                    marker="|",
                    markersize=9,
                    mew=1.1,
                    clip_on=False,
                )
            # Put historical points just above the range to keep small differences visible.
            ax.scatter(
                [100 * old / n],
                [y + 0.29],
                facecolors="none",
                edgecolors=copper,
                lw=1.3,
                s=28,
                zorder=4,
            )
    ax.axhline(3.02, -0.78, 1.46, c="#d2dde0", lw=0.75, clip_on=False)
    ax.scatter([-0.34], [-0.242], transform=ax.transAxes, c=teal, s=30, clip_on=False)
    ax.plot(
        [0.135, 0.22], [-0.242, -0.242], transform=ax.transAxes, lw=3, c=gray, clip_on=False
    )
    ax.scatter(
        [0.86],
        [-0.242],
        transform=ax.transAxes,
        edgecolors=copper,
        facecolors="none",
        s=26,
        lw=1.25,
        clip_on=False,
    )
    for x, s in [(-0.29, "Exact score"), (0.27, "Possible range"), (0.91, "Old score")]:
        ax.text(x, -0.242, s, va="center", fontsize=8, transform=ax.transAxes)
    save(fig, "bounds")


if __name__ == "__main__":
    canvas()
    forest()
    bounds()
