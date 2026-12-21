"""Summarize harness logs and plot results by task and compute budget.

The report uses its own figure numbers. Figure 1 shows success by gap count
and distance. Figure 2 shows rename success and the unintended change
rate among successes. The CSV tables include the number of cases.
Install the viz extra to draw the plots.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from spanbench.taskids import REGIMES, VALID_K, parse_task_id


# Darker colors indicate greater distance.
_REGIME_RAMP = {
    "light": {"near": "#86b6ef", "mid": "#2a78d6", "far": "#104281"},
    "dark": {"near": "#cde2fb", "mid": "#3987e5", "far": "#184f95"},
}

# Use a fixed order for model colors.
_CATEGORICAL = {
    "light": [
        "#2a78d6",
        "#eb6834",
        "#1baf7a",
        "#eda100",
        "#e87ba4",
        "#008300",
        "#4a3aa7",
        "#e34948",
    ],
    "dark": [
        "#3987e5",
        "#d95926",
        "#199e70",
        "#c98500",
        "#d55181",
        "#008300",
        "#9085e9",
        "#e66767",
    ],
}

# Marker shapes distinguish series without relying on color.
_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

_INK = {
    "light": {
        "surface": "#fcfcfb",
        "primary": "#0b0b0b",
        "secondary": "#52514e",
        "muted": "#8a8880",
        "grid": "#e4e3df",
    },
    "dark": {
        "surface": "#1a1a19",
        "primary": "#ffffff",
        "secondary": "#c3c2b7",
        "muted": "#8a8880",
        "grid": "#333331",
    },
}


# Only F-T fixes the total mask budget.
_FIG1_XLABEL = {
    "F-S": "k  (dependent sites; per-span length fixed, total masked grows with k)",
    "F-T": "k  (dependent sites; total masked tokens held constant)",
    None: "k  (dependent sites)",
}


def wilson(n_ok: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return the observed rate and Wilson interval, or three zeros for no observations."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = n_ok / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = (z / d) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo = max(0.0, centre - half)
    hi = min(1.0, centre + half)
    return p, min(lo, p), max(hi, p)


@dataclass
class Cell:
    n: int = 0
    n_ok: int = 0
    n_ok_first: int = 0  # verified on round 1 (success@1)
    nfe: list[int] = field(default_factory=list)
    wall: list[float] = field(default_factory=list)
    rounds: list[int] = field(default_factory=list)
    # Average unintended changes only over successful renames.
    ucr_ok: list[float] = field(default_factory=list)
    ucr_all: list[float] = field(default_factory=list)

    def add(self, row: dict) -> None:
        self.n += 1
        ok = bool(row.get("success"))
        self.n_ok += ok
        self.n_ok_first += row.get("first_success_round") == 1
        self.nfe.append(int(row.get("nfe") or 0))
        self.wall.append(float(row.get("wall_time_s") or 0.0))
        self.rounds.append(int(row.get("n_rounds") or 0))
        u = _ucr_of(row)
        if u is not None:
            self.ucr_all.append(u)
            if ok:
                self.ucr_ok.append(u)

    @property
    def rate(self) -> float:
        return self.n_ok / self.n if self.n else 0.0

    @property
    def rate_at1(self) -> float:
        return self.n_ok_first / self.n if self.n else 0.0

    @property
    def ci(self) -> tuple[float, float, float]:
        return wilson(self.n_ok, self.n)

    @property
    def mean_nfe(self) -> float:
        return statistics.fmean(self.nfe) if self.nfe else 0.0

    @property
    def mean_wall(self) -> float:
        return statistics.fmean(self.wall) if self.wall else 0.0

    @property
    def mean_rounds(self) -> float:
        return statistics.fmean(self.rounds) if self.rounds else 0.0

    @property
    def has_ucr(self) -> bool:
        """Only rename tasks define a protected region."""
        return bool(self.ucr_all)

    @property
    def n_ucr_ok(self) -> int:
        return len(self.ucr_ok)

    @property
    def ucr_given_success(self) -> float | None:
        """Return the mean change rate among successes, or None if there were no successes."""
        return statistics.fmean(self.ucr_ok) if self.ucr_ok else None

    @property
    def median_ucr_given_success(self) -> float | None:
        return statistics.median(self.ucr_ok) if self.ucr_ok else None


def load_rows(paths: list[str | Path]) -> list[dict]:
    """Read JSON lines and label each result with the source file stem."""
    rows: list[dict] = []
    for p in paths:
        p = Path(p)
        with open(p, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    print(f"warning: {p}:{lineno} unparseable, skipped", file=sys.stderr)
                    continue
                row.setdefault("_run", p.stem)
                cell = row.get("cell") or {}
                if cell.get("k") is None or cell.get("regime") is None:
                    try:
                        tid = parse_task_id(row["instance_id"])
                        cell.setdefault("k", tid.k)
                        cell.setdefault("regime", tid.regime)
                        cell.setdefault("family", tid.family)
                    except Exception:
                        pass
                try:
                    cell.setdefault("family", parse_task_id(row["instance_id"]).family)
                except Exception:
                    cell.setdefault("family", "?")
                row["cell"] = cell
                rows.append(row)
    return rows


def _label(row: dict) -> str:
    """Label a series by model and runner."""
    return f"{row.get('model', '?')} / {row.get('runner', '?')}"


def _ucr_of(row: dict) -> float | None:
    """Read the unintended change rate for an edit, or None if it was not measured."""
    v = (row.get("details") or {}).get("verify") or {}
    u = v.get("ucr")
    if u is None:
        return None
    try:
        return float(u)
    except (TypeError, ValueError):
        return None


def _op_point(row: dict) -> dict:
    """Return the settings that identify a point on the curve."""
    op = (row.get("details") or {}).get("op_point")
    if isinstance(op, dict) and op:
        return dict(op)
    b = row.get("budget") or {}
    out = {}
    if b.get("max_rounds") is not None:
        out["R"] = b["max_rounds"]
    if b.get("max_nfe") is not None:
        out["nfe_cap"] = b["max_nfe"]
    return out


# Exclude descriptive fields when grouping points by setting.
_OP_ANNOTATIONS = frozenset({"interface_constrained"})


def _op_knobs(op: dict) -> dict:
    return {k: v for k, v in op.items() if k not in _OP_ANNOTATIONS}


def _op_label(op: dict) -> str:
    """Build a stable label from the settings."""
    knobs = _op_knobs(op)
    if not knobs:
        return "default"
    return ",".join(f"{k}={knobs[k]}" for k in sorted(knobs))


# Shorten labels on the plot only. Keep the full settings in tables.
_OP_ABBREV = {"steps": "T", "window": "w", "rounds": "R"}


def _op_label_short(op_label: str) -> str:
    if op_label == "default":
        return ""
    parts = []
    for part in op_label.split(","):
        k, _, v = part.partition("=")
        parts.append(f"{_OP_ABBREV.get(k, k)}={v}" if v else k)
    return ",".join(parts)


def _op_sort(op: dict):
    """Sort settings numerically so R=2 comes before R=10."""
    op = _op_knobs(op)
    out = []
    for k in sorted(op):
        v = op[k]
        try:
            out.append((k, 0, float(v)))
        except (TypeError, ValueError):
            out.append((k, 1, 0.0))
    return tuple(out) + ((str(op),) if not out else ())


def _is_interface_constrained(row: dict) -> bool:
    """Check the interface flag for edits restricted to target spans.

    Only the interface can establish that the surrounding text was fixed.
    An observed change rate of zero is insufficient.
    """
    op = (row.get("details") or {}).get("op_point") or {}
    return bool(op.get("interface_constrained"))


def _matches(row: dict, view: str | None, coord_type: str | None) -> bool:
    """Apply the requested filters. An unset filter also accepts records missing that field."""
    c = row.get("cell") or {}
    if view is not None and c.get("view") != view:
        return False
    if coord_type is not None and c.get("coord_type") != coord_type:
        return False
    return True


def aggregate_fig1(
    rows: list[dict],
    family: str = "CC",
    *,
    view: str | None = None,
    coord_type: str | None = None,
) -> dict[tuple[int, str], Cell]:
    """Group one task family by gap count and distance, optionally filtering by mask rule and
    task type.
    """
    cells: dict[tuple[int, str], Cell] = defaultdict(Cell)
    for row in rows:
        c = row["cell"]
        if c.get("family") != family:
            continue
        if not _matches(row, view, coord_type):
            continue
        k, regime = c.get("k"), c.get("regime")
        if k is None or regime is None:
            continue
        cells[(int(k), regime)].add(row)
    return dict(cells)


def aggregate_pareto(rows: list[dict]) -> dict[str, dict[int | None, Cell]]:
    """Group each series by its configured limit. Plot the forward passes used."""
    out: dict[str, dict[int | None, Cell]] = defaultdict(lambda: defaultdict(Cell))
    for row in rows:
        cap = (row.get("budget") or {}).get("max_nfe")
        out[_label(row)][cap].add(row)
    return {k: dict(v) for k, v in out.items()}


def aggregate_locality(
    rows: list[dict], family: str | None = None
) -> dict[str, dict[str, Cell]]:
    """Group edits with a recorded change rate by system and settings."""
    out: dict[str, dict[str, Cell]] = defaultdict(lambda: defaultdict(Cell))
    for row in rows:
        if _ucr_of(row) is None:
            continue
        if family is not None and (row.get("cell") or {}).get("family") != family:
            continue
        out[_label(row)][_op_label(_op_point(row))].add(row)
    return {k: dict(v) for k, v in out.items()}


def locality_table(rows: list[dict], family: str | None = None) -> list[dict]:
    """Report success and the mean change rate among successes for each setting."""
    agg = aggregate_locality(rows, family)
    seen_flag = {
        (_label(r), _op_label(_op_point(r))): _is_interface_constrained(r)
        for r in rows
        if _ucr_of(r) is not None
    }
    table = []
    for label, by_op in agg.items():
        for op, cell in by_op.items():
            p, lo, hi = cell.ci
            u = cell.ucr_given_success
            table.append(
                {
                    "model_runner": label,
                    "op_point": op,
                    "n": cell.n,
                    "success@N": round(p, 4),
                    "ci_lo": round(lo, 4),
                    "ci_hi": round(hi, 4),
                    "n_success": cell.n_ok,
                    "ucr|success": "n/a" if u is None else round(u, 4),
                    "ucr_median|success": (
                        "n/a"
                        if cell.median_ucr_given_success is None
                        else round(cell.median_ucr_given_success, 4)
                    ),
                    "mean_nfe": round(cell.mean_nfe, 2),
                    "interface_constrained": seen_flag.get((label, op), False),
                }
            )
    table.sort(key=lambda r: (r["model_runner"], r["op_point"]))
    return table


def model_budget_table(rows: list[dict]) -> list[dict]:
    """One row per (model/runner, budget cap), sorted for a stable table."""
    agg = aggregate_pareto(rows)
    table = []
    for label, by_cap in agg.items():
        for cap, cell in by_cap.items():
            p, lo, hi = cell.ci
            table.append(
                {
                    "model_runner": label,
                    "max_nfe": cap if cap is not None else "uncapped",
                    "n": cell.n,
                    "success@1": round(cell.rate_at1, 4),
                    "success@N": round(p, 4),
                    "ci_lo": round(lo, 4),
                    "ci_hi": round(hi, 4),
                    "mean_nfe": round(cell.mean_nfe, 2),
                    "mean_rounds": round(cell.mean_rounds, 2),
                    "mean_wall_s": round(cell.mean_wall, 3),
                }
            )
    table.sort(
        key=lambda r: (
            r["model_runner"],
            float("inf") if r["max_nfe"] == "uncapped" else r["max_nfe"],
        )
    )
    return table


def coverage_table(
    rows: list[dict],
    family: str = "CC",
    *,
    view: str | None = None,
    coord_type: str | None = None,
) -> list[dict]:
    """Include sample sizes for each gap count and distance group."""
    cells = aggregate_fig1(rows, family, view=view, coord_type=coord_type)
    ks = sorted({k for k, _ in cells} or VALID_K)
    return [{"k": k, **{r: cells.get((k, r), Cell()).n for r in REGIMES}} for k in ks]


def to_markdown(table: list[dict], title: str = "") -> str:
    if not table:
        return f"### {title}\n\n_(no rows)_\n" if title else "_(no rows)_\n"
    cols = list(table[0])
    out = [f"### {title}", ""] if title else []
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "|".join("---" for _ in cols) + "|")
    for r in table:
        out.append("| " + " | ".join(str(r.get(c, "-")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def to_latex(table: list[dict], caption: str = "", label: str = "") -> str:
    if not table:
        return "% (no rows)\n"
    cols = list(table[0])

    def esc(value):
        return str(value).replace("_", r"\_")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{" + "l" * len(cols) + "}",
        r"\toprule",
        " & ".join(esc(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for r in table:
        lines.append(" & ".join(esc(r.get(c, "-")) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        lines.append(rf"\caption{{{caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def to_csv(table: list[dict], path: Path) -> None:
    if not table:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


def _place_labels(ax, items, ink, *, min_gap_frac: float = 0.06) -> None:
    """Spread the labels at the ends of nearby lines to avoid overlap."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    span = (hi - lo) or 1.0
    ordered = sorted(items, key=lambda it: it[1])
    y_out: list[float] = []
    for _x, y, _text in ordered:
        frac = (y - lo) / span
        if y_out and frac - y_out[-1] < min_gap_frac:
            frac = y_out[-1] + min_gap_frac
        y_out.append(frac)
    for (x, _y, text), frac in zip(ordered, y_out):
        ax.annotate(
            text,
            xy=(x, lo + frac * span),
            xycoords="data",
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.5,
            color=ink["secondary"],
            annotation_clip=False,
        )


def _style(mode: str, *, ncols: int = 1, width: float = 6.0, height: float = 3.9):
    import matplotlib.pyplot as plt

    ink = _INK[mode]
    fig, axes = plt.subplots(
        1, ncols, figsize=(width * ncols, height), dpi=200, sharey=True, squeeze=False
    )
    fig.patch.set_facecolor(ink["surface"])
    for ax in axes[0]:
        ax.set_facecolor(ink["surface"])
        ax.grid(True, color=ink["grid"], linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(ink["grid"])
            ax.spines[side].set_linewidth(1.0)
        ax.tick_params(colors=ink["secondary"], labelsize=9, length=0)
    return fig, list(axes[0]), ink


def _log_ticks(lo: float, hi: float, *, base: int = 2, max_ticks: int = 6) -> list[int]:
    """Choose a small set of readable tick values for a logarithmic axis."""
    if lo <= 0 or hi <= 0:
        return []
    e_lo = math.floor(math.log(lo, base))
    e_hi = math.ceil(math.log(hi, base))
    ticks = [base**e for e in range(e_lo, e_hi + 1)]
    ticks = [t for t in ticks if lo / base <= t <= hi * base]
    step = max(1, math.ceil(len(ticks) / max_ticks))
    return [int(t) for t in ticks[::step]]


def _budget_of(row: dict):
    return (row.get("budget") or {}).get("max_nfe")


def _pretty(label: str, names: dict | None) -> str:
    """Use the display name when available, otherwise omit the repository owner."""
    if names and label in names:
        return names[label]
    return label.split("/", 1)[1] if "/" in label.split(" / ")[0] else label


def render_fig1(
    rows: list[dict],
    out: Path,
    *,
    mode: str = "light",
    family: str = "CC",
    title: str | None = None,
    max_nfe: int | None = None,
    model: str | None = None,
    view: str | None = None,
    coord_type: str | None = None,
    names: dict | None = None,
    no_lines: bool = False,
    max_panels: int = 4,
    panel_width: float | None = None,
    panel_height: float | None = None,
    direct_labels: bool = True,
    dodge: float = 0.0,
    panel_xlabel: bool = True,
    title_fontsize: float = 9.0,
    legend_outside: bool = False,
    yticks3: bool = False,
    supxlabel_text: str | None = None,
    marker_size: float = 6.0,
) -> Path | None:
    """Plot success by gap count and distance with Wilson intervals.

    Each panel shows one model at one forward-pass limit.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "matplotlib not installed; skipping Fig 1 (CSVs still written). "
            "pip install -e '.[viz]'",
            file=sys.stderr,
        )
        return None

    rows = [r for r in rows if (r.get("cell") or {}).get("family") == family]
    rows = [r for r in rows if _matches(r, view, coord_type)]
    wanted = None
    if model is not None:
        # Preserve the requested panel order.
        wanted = [m.strip() for m in model.split(",") if m.strip()]
        rows = [r for r in rows if _label(r) in wanted or r.get("model") in wanted]
    if not rows:
        print(f"no {family} rows; skipping Fig 1", file=sys.stderr)
        return None

    # Default to the highest available limit.
    budgets = sorted({b for b in (_budget_of(r) for r in rows) if b is not None})
    if max_nfe is None and len(budgets) > 1:
        max_nfe = budgets[-1]
        print(
            f"note: Fig 1 spans budgets {budgets}; pinning to max_nfe={max_nfe}. "
            f"Pass --fig1-max-nfe to choose another.",
            file=sys.stderr,
        )
    if max_nfe is not None:
        rows = [r for r in rows if _budget_of(r) in (max_nfe, None)]

    present = {_label(r) for r in rows}
    if wanted:
        labels = [w for w in wanted if w in present]
        labels += sorted(present - set(labels))  # matched by model name only
    else:
        labels = sorted(present)
    if len(labels) > max_panels:
        print(
            f"warning: {len(labels)} models exceeds {max_panels} panels; "
            f"showing {labels[:max_panels]} and dropping {labels[max_panels:]}. "
            f"Filter with --fig1-model.",
            file=sys.stderr,
        )
        labels = labels[:max_panels]

    fig, axes, ink = _style(
        mode,
        ncols=len(labels),
        width=panel_width or (6.0 if len(labels) == 1 else 3.6),
        height=panel_height or 3.9,
    )
    ramp = _REGIME_RAMP[mode]
    all_ks = sorted({int(r["cell"]["k"]) for r in rows if r["cell"].get("k") is not None})

    for panel, (label, ax) in enumerate(zip(labels, axes)):
        cells = aggregate_fig1(
            [r for r in rows if _label(r) == label], family, view=view, coord_type=coord_type
        )
        direct = []
        for i, regime in enumerate(REGIMES):
            xs, ys, los, his = [], [], [], []
            for k in all_ks:
                cell = cells.get((k, regime))
                if not cell or cell.n == 0:
                    continue  # Leave missing groups blank.
                p, lo, hi = cell.ci
                xs.append(k)
                ys.append(p)
                los.append(p - lo)
                his.append(hi - p)
            if not xs:
                continue
            # Offset the distance groups horizontally so their error bars remain visible.
            xs_plot = [x * (2 ** (dodge * (i - 1))) for x in xs]
            ax.errorbar(
                xs_plot,
                ys,
                yerr=[los, his],
                label=regime,
                color=ramp[regime],
                linewidth=0.0 if no_lines else 2.0,
                linestyle="none" if no_lines else "-",
                marker=_MARKERS[i],
                markersize=marker_size,
                markeredgecolor=ink["surface"],
                markeredgewidth=max(1.0, marker_size / 4),
                capsize=3,
                elinewidth=1.2,
                zorder=3 + i,
            )
            direct.append((xs[-1], ys[-1], regime))

        ax.set_xscale("log", base=2)
        ax.set_xticks(all_ks)
        ax.set_xticklabels([str(k) for k in all_ks])
        # Allow room for the leftmost offset on the log scale.
        ax.set_xlim(
            min(all_ks) * (2**-dodge) * 0.90, max(all_ks) * (1.9 if len(labels) == 1 else 2.4)
        )
        ax.set_ylim(-0.03, 1.03)
        if yticks3:
            # Use fewer ticks on short panels.
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_yticklabels(["0", "50%", "100%"])
        else:
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
        # Use one shared caption below the panels.
        if panel_xlabel:
            ax.set_xlabel("k", fontsize=9, color=ink["secondary"])
        if panel == 0:
            ax.set_ylabel("success rate", fontsize=9.5, color=ink["secondary"])
        if len(labels) > 1:
            ax.set_title(
                _pretty(label, names),
                fontsize=title_fontsize,
                color=ink["primary"],
                loc="left",
                pad=6,
            )
        # Convert fixed text height to a fraction of panel height.
        if direct_labels:
            _place_labels(ax, direct, ink, min_gap_frac=0.06 * 3.9 / (panel_height or 3.9))

    handles, leg_labels = axes[0].get_legend_handles_labels()
    if handles and legend_outside:
        # Keep the shared legend outside the plotting area.
        fig.legend(
            handles,
            leg_labels,
            ncol=len(leg_labels),
            frameon=False,
            fontsize=8,
            loc="upper right",
            bbox_to_anchor=(0.99, 1.06),
            labelcolor=ink["secondary"],
            handlelength=1.2,
            columnspacing=1.0,
            borderaxespad=0,
        )
    elif handles:
        leg = axes[0].legend(
            handles,
            leg_labels,
            title="span distance",
            frameon=False,
            fontsize=8.5,
            loc="lower left",
            labelcolor=ink["secondary"],
        )
        leg.get_title().set_color(ink["secondary"])
        leg.get_title().set_fontsize(8.5)

    sub = f"  (NFE budget {max_nfe})" if max_nfe is not None else ""
    if title != "":
        fig.suptitle(
            title or f"Fig 1  {family}: success vs k, by span-distance regime{sub}",
            fontsize=11,
            color=ink["primary"],
            x=0.01,
            ha="left",
        )
    # An empty caption leaves only the per-panel labels.
    if supxlabel_text != "":
        fig.supxlabel(
            supxlabel_text
            if supxlabel_text is not None
            else _FIG1_XLABEL.get(view, _FIG1_XLABEL[None]),
            fontsize=8.5 if legend_outside else 9.5,
            color=ink["secondary"],
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.02, 1, 1.0) if title == "" else (0, 0.02, 1, 0.94))
    fig.savefig(out, facecolor=ink["surface"], bbox_inches="tight")
    plt.close(fig)
    return out


def render_fig2(
    rows: list[dict],
    out: Path,
    *,
    mode: str = "light",
    family: str | None = None,
    title: str | None = None,
    names: dict | None = None,
    max_series: int = 8,
    width: float = 6.4,
    height: float = 3.9,
    legend_ncol: int = 1,
    constrained_note: bool = True,
    ann_fontsize: float = 9.5,
    ann_black: bool = False,
    leader: bool = False,
    min_gap: float | None = None,
    legend_loc: str = "below",
    xmax: float | None = None,
    ann_place: dict | None = None,
) -> Path | None:
    """Plot rename success against unintended changes among successful edits.

    Connect settings from the same system in parameter order. A hollow marker
    identifies an interface that restricts changes to the target spans.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "matplotlib not installed; skipping Fig 2 (CSVs still written). "
            "pip install -e '.[viz]'",
            file=sys.stderr,
        )
        return None

    agg = aggregate_locality(rows, family)
    if not agg:
        print(
            "no rows carry a UCR (no editing-track results yet); skipping "
            "Fig 2. This is expected until DC-b instances have been run.",
            file=sys.stderr,
        )
        return None

    flags = {
        (_label(r), _op_label(_op_point(r))): _is_interface_constrained(r)
        for r in rows
        if _ucr_of(r) is not None
    }

    fig, axes, ink = _style(mode, width=width, height=height)
    ax = axes[0]
    palette = _CATEGORICAL[mode]

    labels = sorted(agg)
    if len(labels) > max_series:
        print(
            f"warning: {len(labels)} series exceeds the {max_series}-slot "
            f"categorical order; plotting the first {max_series} and dropping "
            f"{labels[max_series:]}. Facet instead of cycling hues.",
            file=sys.stderr,
        )
        labels = labels[:max_series]

    any_constrained = False
    all_x: list[float] = []
    # Position labels after computing the axis limits.
    annotations: list[tuple] = []
    for i, label in enumerate(labels):
        colour = palette[i % len(palette)]
        marker = _MARKERS[i % len(_MARKERS)]
        pts = []
        for op, cell in agg[label].items():
            u = cell.ucr_given_success
            if u is None:  # nothing succeeded here; no locality to show
                continue
            p, lo, hi = cell.ci
            pts.append((_op_sort(_op_point_from_label(op)), op, u, p, lo, hi))
        if not pts:
            continue
        # Follow the order of settings even if the observed rates are nonmonotonic.
        pts.sort(key=lambda t: t[0])
        xs = [t[2] for t in pts]
        ys = [t[3] for t in pts]
        all_x.extend(xs)

        ax.plot(
            xs,
            ys,
            color=colour,
            linewidth=2.0,
            zorder=3 + i,
            label=_pretty(label, names),
            alpha=0.9,
        )
        ax.errorbar(
            xs,
            ys,
            yerr=[[y - t[4] for y, t in zip(ys, pts)], [t[5] - y for y, t in zip(ys, pts)]],
            fmt="none",
            ecolor=colour,
            elinewidth=1.2,
            capsize=3,
            alpha=0.55,
            zorder=2 + i,
        )
        for j, (_sort, op, x, y, _lo, _hi) in enumerate(pts):
            constrained = flags.get((label, op), False)
            any_constrained |= constrained
            ax.plot(
                [x],
                [y],
                marker=marker,
                markersize=7,
                color=colour if not constrained else ink["surface"],
                markeredgecolor=colour,
                markeredgewidth=1.8,
                zorder=5 + i,
            )
            # Show the asterisk only when its explanation is visible.
            annotations.append(
                (
                    x,
                    y,
                    _op_label_short(op) + ("*" if constrained and constrained_note else ""),
                    j,
                    colour,
                    _pretty(label, names),
                )
            )

    if not all_x:
        print("no cell had a successful instance; skipping Fig 2", file=sys.stderr)
        plt.close(fig)
        return None

    hi_x = max(all_x)
    if xmax is not None:
        # Scale the horizontal axis to the observed change rates.
        ax.set_xlim(-0.02 * xmax, xmax)
        ticks = [t for t in (0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04) if t <= xmax]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["0" if t == 0 else f"{t:g}" for t in ticks])
    else:
        ax.set_xlim(-0.02 * max(hi_x, 0.05), max(hi_x * 1.18, 0.05))
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    # Place labels after the axis limits are fixed.
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    x_span = (x_hi - x_lo) or 1.0
    y_span = (y_hi - y_lo) or 1.0
    todo = sorted([a for a in annotations if a[2]], key=lambda a: a[1])
    # Convert text height to axis units.
    yscale = 3.9 / height
    MIN_GAP = min_gap if min_gap is not None else 0.055 * yscale
    fracs: list[float] = []
    for _x, y, _t, _j, _c, _s in todo:
        frac = (y - y_lo) / y_span
        if fracs and frac - fracs[-1] < MIN_GAP:
            frac = fracs[-1] + MIN_GAP
        fracs.append(frac)
    # Move the label group back inside the axes if the top label would be clipped.
    if fracs and fracs[-1] > 0.94:
        shift = fracs[-1] - 0.94
        fracs = [f - shift for f in fracs]
    # Use the supplied positions for labels that need individual adjustment.
    if ann_place is not None:
        for x, y, text, _j, _c, series in todo:
            spec = ann_place.get((series, text))
            if spec is None:
                continue
            tx, ty, ha, va = spec
            ax.annotate(
                text,
                xy=(x, y),
                xytext=(tx, ty),
                textcoords="data",
                ha=ha,
                va=va,
                fontsize=ann_fontsize,
                color=ink["primary"] if ann_black else ink["secondary"],
                arrowprops=dict(
                    arrowstyle="-", linewidth=0.7, color=ink["primary"], shrinkA=2, shrinkB=3
                ),
                annotation_clip=False,
            )
    elif leader:
        # Keep labels in point order to avoid crossing lines.
        col_x = max(a[0] for a in todo) + 0.035 * x_span if todo else 0.0
        for (x, y, text, _j, _c, _s), frac in zip(todo, fracs):
            ax.annotate(
                text,
                xy=(x, y),
                xytext=(col_x, y_lo + frac * y_span),
                textcoords="data",
                ha="left",
                va="center",
                fontsize=ann_fontsize,
                color=ink["primary"] if ann_black else ink["secondary"],
                arrowprops=dict(
                    arrowstyle="-", linewidth=0.6, color=ink["muted"], shrinkA=2, shrinkB=2
                ),
                annotation_clip=False,
            )
    else:
        for (x, y, text, _j, _c, _s), frac in zip(todo, fracs):
            xfrac = (x - x_lo) / x_span
            side = -1 if xfrac > 0.82 else 1
            ax.annotate(
                text,
                xy=(x, y),
                xytext=(x + side * 0.03 * x_span, y_lo + frac * y_span),
                textcoords="data",
                ha=("right" if side < 0 else "left"),
                va="center",
                fontsize=ann_fontsize,
                color=ink["primary"] if ann_black else ink["secondary"],
                annotation_clip=False,
            )

    ax.set_xlabel(
        "UCR | success   (unintended-change rate on solved instances, lower is better)",
        fontsize=9.5,
        color=ink["secondary"],
    )
    ax.set_ylabel("success rate", fontsize=9.5, color=ink["secondary"])
    if title != "":
        ax.set_title(
            title or "Fig 2  success vs collateral change (DC-b)",
            fontsize=11,
            color=ink["primary"],
            loc="left",
            pad=10,
        )
    ax.annotate(
        "\u2196 better",
        xy=(0.02, 0.03),
        xycoords="axes fraction",
        fontsize=8.5,
        color=ink["muted"],
        ha="left",
        va="bottom",
    )
    # Scale offsets for the actual plot height.
    if any_constrained and constrained_note:
        ax.annotate(
            "* interface-constrained: UCR=0 by construction "
            "(targets-only masking), measures the API not the model",
            xy=(0.0, -0.22 * yscale),
            xycoords="axes fraction",
            fontsize=7.5,
            color=ink["muted"],
            ha="left",
            va="top",
        )
    if legend_loc == "inside-lr":
        ax.legend(
            frameon=False,
            fontsize=8,
            loc="lower center",
            ncol=2,
            labelcolor=ink["secondary"],
            handlelength=1.2,
            columnspacing=0.6,
            labelspacing=0.25,
            borderaxespad=0.1,
        )
    elif legend_loc == "inside":
        ax.legend(
            frameon=False,
            fontsize=8,
            loc="center right",
            labelcolor=ink["secondary"],
            handlelength=1.6,
            borderaxespad=0.4,
        )
    elif legend_loc == "right":
        ax.legend(
            frameon=False,
            fontsize=8,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            ncol=1,
            labelcolor=ink["secondary"],
            handlelength=1.8,
            borderaxespad=0,
        )
    else:
        ax.legend(
            frameon=False,
            fontsize=9,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.30 * yscale),
            ncol=legend_ncol,
            labelcolor=ink["secondary"],
            handlelength=2.4,
            borderaxespad=0,
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, facecolor=ink["surface"], bbox_inches="tight")
    plt.close(fig)
    return out


def _op_point_from_label(op_label: str) -> dict:
    """Parse a setting label for numeric sorting."""
    if op_label == "default":
        return {}
    out: dict = {}
    for part in op_label.split(","):
        k, _, v = part.partition("=")
        out[k] = v
    return out


def render_fig_compute(
    rows: list[dict],
    out: Path,
    *,
    mode: str = "light",
    title: str | None = None,
    max_series: int = 8,
) -> Path | None:
    """Plot success against actual forward passes for each configured limit."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping Fig 2 (CSVs still written).", file=sys.stderr)
        return None

    agg = aggregate_pareto(rows)
    if not agg:
        print("no rows; skipping Fig 2", file=sys.stderr)
        return None

    fig, axes, ink = _style(mode, width=6.4)
    ax = axes[0]
    palette = _CATEGORICAL[mode]

    # Keep the series order stable.
    labels = sorted(agg)
    if len(labels) > max_series:
        print(
            f"warning: {len(labels)} series exceeds the {max_series}-slot "
            f"categorical order; plotting the first {max_series} and dropping "
            f"{labels[max_series:]}. Facet instead of cycling hues.",
            file=sys.stderr,
        )
        labels = labels[:max_series]

    all_x: list[float] = []
    for i, label in enumerate(labels):
        # Connect points by the configured limit, since actual usage may decrease.
        pts = [
            (cap if cap is not None else float("inf"), c.mean_nfe, c.rate)
            for cap, c in agg[label].items()
            if c.n
        ]
        if not pts:
            continue
        pts.sort(key=lambda t: t[0])
        xs = [x for _, x, _ in pts]
        ys = [y for _, _, y in pts]
        all_x.extend(xs)
        ax.plot(
            xs,
            ys,
            label=label,
            color=palette[i % len(palette)],
            linewidth=2.0,
            marker=_MARKERS[i % len(_MARKERS)],
            markersize=6,
            markeredgecolor=ink["surface"],
            markeredgewidth=1.5,
            zorder=3 + i,
        )

    ax.set_xscale("log")
    # Use integer ticks for forward passes on the log axis.
    if all_x:
        from matplotlib.ticker import FixedLocator, FuncFormatter

        ax.xaxis.set_major_locator(FixedLocator(_log_ticks(min(all_x), max(all_x))))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(v):,}"))
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel(
        "mean NFE spent per instance  (forward passes, log scale)",
        fontsize=9.5,
        color=ink["secondary"],
    )
    ax.set_ylabel("success rate", fontsize=9.5, color=ink["secondary"])
    ax.set_title(
        title or "accuracy / compute Pareto",
        fontsize=11,
        color=ink["primary"],
        loc="left",
        pad=10,
    )
    # Place long series names outside the axes.
    ax.legend(
        frameon=False,
        fontsize=8.5,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        labelcolor=ink["secondary"],
        handlelength=2.4,
        borderaxespad=0,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, facecolor=ink["surface"], bbox_inches="tight")
    plt.close(fig)
    return out


def _factors_present(rows: list[dict], family: str) -> list[tuple[str | None, str | None]]:
    """List the mask rules and task types present in this family of results."""
    seen = set()
    for r in rows:
        c = r.get("cell") or {}
        if c.get("family") != family:
            continue
        seen.add((c.get("view"), c.get("coord_type")))
    if not seen or seen == {(None, None)}:
        return [(None, None)]
    return sorted(seen, key=lambda t: (str(t[0]), str(t[1])))


def build_report(
    paths: list[str],
    outdir: Path,
    *,
    mode: str = "light",
    family: str = "CC",
    latex: bool = False,
    fig1_max_nfe: int | None = None,
    fig1_model: str | None = None,
    fig1_view: str | None = None,
    fig1_coord_type: str | None = None,
) -> dict:
    rows = load_rows(paths)
    outdir.mkdir(parents=True, exist_ok=True)

    table = model_budget_table(rows)
    cov = coverage_table(rows, family)

    # Aggregate each combination of mask rule and task type separately.
    factors = _factors_present(rows, family)
    fig1_table = []
    for view, coord in factors:
        cells = aggregate_fig1(rows, family, view=view, coord_type=coord)
        for (k, r), c in sorted(
            cells.items(),
            key=lambda kv: (kv[0][0], REGIMES.index(kv[0][1]) if kv[0][1] in REGIMES else 9),
        ):
            fig1_table.append(
                {
                    "view": view or "-",
                    "coord_type": coord or "-",
                    "k": k,
                    "regime": r,
                    "n": c.n,
                    "success@1": round(c.rate_at1, 4),
                    "success@N": round(c.ci[0], 4),
                    "ci_lo": round(c.ci[1], 4),
                    "ci_hi": round(c.ci[2], 4),
                    "mean_nfe": round(c.mean_nfe, 2),
                }
            )

    loc = locality_table(rows)

    to_csv(table, outdir / "model_budget.csv")
    to_csv(fig1_table, outdir / "fig1_cells.csv")
    to_csv(cov, outdir / "coverage.csv")
    to_csv(loc, outdir / "locality.csv")

    md = "\n".join(
        [
            "# SpanBench report",
            "",
            f"Rows: {len(rows)} from {len(paths)} log(s).",
            "",
            to_markdown(table, "Model x budget"),
            to_markdown(fig1_table, f"Fig 1 cells ({family}, by view x coord_type)"),
            to_markdown(
                loc,
                "Fig 2 cells: success and UCR|success per operating point"
                + (" — no editing-track rows yet" if not loc else ""),
            ),
            to_markdown(cov, f"Coverage: instances per (k, regime) cell ({family})"),
        ]
    )
    (outdir / "report.md").write_text(md, encoding="utf-8")
    if latex:
        (outdir / "model_budget.tex").write_text(
            to_latex(
                table,
                caption="Success and compute by model and NFE budget.",
                label="tab:model-budget",
            ),
            encoding="utf-8",
        )

    # Make one plot per mask rule so the axis labels describe the right budget.
    views = [v for v in {v for v, _ in factors} if v is not None]
    if fig1_view is not None:
        views = [v for v in views if v == fig1_view]
    if views:
        f1_paths = {
            v: render_fig1(
                rows,
                outdir / f"fig1_success_vs_k_{v}_{mode}.png",
                mode=mode,
                family=family,
                view=v,
                coord_type=fig1_coord_type,
                title=f"Fig 1 ({v})  success vs k",
                max_nfe=fig1_max_nfe,
                model=fig1_model,
            )
            for v in sorted(views)
        }
        f1 = f1_paths.get("F-S") or next((p for p in f1_paths.values() if p), None)
    else:
        f1 = render_fig1(
            rows,
            outdir / f"fig1_success_vs_k_{mode}.png",
            mode=mode,
            family=family,
            coord_type=fig1_coord_type,
            max_nfe=fig1_max_nfe,
            model=fig1_model,
        )
    f2 = render_fig2(rows, outdir / f"fig2_locality_pareto_{mode}.png", mode=mode)
    fc = render_fig_compute(rows, outdir / f"fig_compute_pareto_{mode}.png", mode=mode)

    return {
        "n_rows": len(rows),
        "outdir": str(outdir),
        "fig1": str(f1) if f1 else None,
        "fig2": str(f2) if f2 else None,
        "fig_compute": str(fc) if fc else None,
        "tables": [
            "model_budget.csv",
            "fig1_cells.csv",
            "locality.csv",
            "coverage.csv",
            "report.md",
        ],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m spanbench.report",
        description="Build SpanBench figures and tables from harness logs.",
    )
    p.add_argument("logs", nargs="+", help="harness result JSONL file(s)")
    p.add_argument("--outdir", default="reports")
    p.add_argument("--mode", choices=("light", "dark", "both"), default="light")
    p.add_argument("--family", default="CC", help="family for Fig 1 (CC, DC-a, DC-b)")
    p.add_argument("--latex", action="store_true")
    p.add_argument(
        "--fig1-max-nfe",
        type=int,
        default=None,
        help="pin Fig 1 to one NFE budget (default: the largest present)",
    )
    p.add_argument(
        "--fig1-model",
        default=None,
        help="restrict Fig 1 to one model/runner instead of faceting",
    )
    p.add_argument(
        "--fig1-view",
        default=None,
        choices=("F-S", "F-T"),
        help="restrict Fig 1 to one factorial view (default: one figure each)",
    )
    p.add_argument(
        "--fig1-coord-type",
        default=None,
        choices=("same_value", "structural"),
        help="restrict Fig 1 to one coordination type",
    )
    args = p.parse_args(argv)

    modes = ("light", "dark") if args.mode == "both" else (args.mode,)
    summary = {}
    for mode in modes:
        summary = build_report(
            args.logs,
            Path(args.outdir),
            mode=mode,
            family=args.family,
            latex=args.latex,
            fig1_max_nfe=args.fig1_max_nfe,
            fig1_model=args.fig1_model,
            fig1_view=args.fig1_view,
            fig1_coord_type=args.fig1_coord_type,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
