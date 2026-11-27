"""Plot the newly computed TFIM table. Does not read archival targets."""

import argparse
import csv
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    with args.table.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    x = range(len(rows))
    fig = Figure(figsize=(7.1, 3.35), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for field, color, marker, label in [
        ("gross_p_TFIM99", "#21658a", "o", "Gross"),
        ("two_gross_p_TFIM99_loglogistic", "#98601e", "s", "Two-Gross"),
    ]:
        y = [float(row[field]) for row in rows]
        ax.plot([0], y[:1], linestyle="none", color=color, marker=marker)
        ax.plot(x[1:], y[1:], color=color, marker=marker, label=label)
    ax.axvline(.5, color="#bccbd6", ls="--", lw=1)
    ax.set(yscale="log", ylabel=r"Physical gate error requirement $p_{99}$",
           xlabel="Nearest-neighbour added idle error as a fraction of gate error")
    ax.set_xticks(x, ["Long range", *[f"{float(r['extra_idle_over_gate']):.0%}" for r in rows[1:]]])
    ax.yaxis.grid(True, color="#dde6ec", linewidth=.7, which="major")
    ax.legend(frameon=False)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=360)


if __name__ == "__main__":
    main()
