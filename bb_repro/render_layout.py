"""Redraw the BB unit cell and two code graphs from their mathematical supports."""

import argparse
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

from .layout import CELL, CODES, Site, tanner_edges

COLORS = {"R": "#d18b11", "X": "#d34f77", "Z": "#098c65", "L": "#1e709d"}
INK, QUIET, LOCAL, DISTANT = "#142c40", "#4b6072", "#b9c9d4", "#322242"


def draw(path, *, japanese_font=None, japanese_bold=None):
    japanese = japanese_font is not None
    fig = Figure(figsize=(7.10, 2.98), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 7.10), ylim=(0, 2.98), aspect="equal")
    ax.set_axis_off()

    def label(x, y, text, size=8.4, *, bold=False, color=INK, ha="left"):
        f = (japanese_bold or japanese_font) if bold else japanese_font
        fp = FontProperties(fname=f, size=size,
                            weight=("normal" if f else "bold") if bold else "normal")
        ax.text(x, y, text, fontproperties=fp, color=color, ha=ha, va="center", zorder=5)

    def line(a, b, c=LOCAL, width=.7, **kwargs):
        ax.plot((a[0], b[0]), (a[1], b[1]), color=c, linewidth=width,
                solid_capstyle="round", **kwargs)

    def mark(kind, x, y, ms, *, outline=.28):
        ax.plot(x, y, "o" if kind in "LR" else "s", mfc=COLORS[kind],
                mec="white", mew=outline, ms=ms, zorder=4)

    for x in (1.96, 4.52):
        line((x,.36), (x,2.89), "#dbe5eb", .65)
    label(.14, 2.76, "(a) 単位胞" if japanese else "(a) Unit cell", 11, bold=True)
    label(.14, 2.54, "IBM 図3(a)と同じ配置" if japanese else "Layout in IBM Fig. 3(a)", color=QUIET)
    pos = {k: (.61 + .72*x, 1.19 + .72*y) for k,(x,y) in CELL.items()}
    ax.add_patch(Rectangle((.36,.94), 1.22, 1.22, facecolor="#f1f6f9",
                           edgecolor="#c4d2db", linewidth=.7, linestyle=(0,(2,1.8))))
    for edge in tanner_edges(CODES[0]):
        if (edge.check.x, edge.check.y) != (0,0) or edge.distant:
            continue
        a, b = pos[edge.check.kind], pos[edge.data.kind]
        dx, dy = edge.offset
        if (dx, dy) == (0, 0):
            line(a,b,"#829bad",1.1)
        else:
            # Stub on both sides of the cell: roles match the neighbouring tile.
            line(a,(a[0]+.37*dx, a[1]+.37*dy),"#829bad",1.1)
            line(b,(b[0]-.37*dx, b[1]-.37*dy),"#829bad",1.1)
    for k, (x, y) in pos.items():
        mark(k, x, y, 22, outline=.7)
        label(x, y, k, 10.5, bold=True, color="white" if k != "R" else INK, ha="center")
    label(.98,.68,"丸：データ　四角：検査" if japanese else "Circles: data   Squares: checks",
          size=8.1, color=QUIET, ha="center")

    pitch = .080
    samples = {Site("X", 5, 4), Site("Z", 7, 0)}
    for i, (code, center_x) in enumerate(zip(CODES, (3.24,5.80), strict=True), start=1):
        n = 2*code.ell*code.m
        label(center_x-1.13, 2.76, f"({chr(97+i)}) {code.name}", 11, bold=True)
        label(center_x-1.13, 2.54, f"[[{n}, 12, {code.cited_distance}]]", color=QUIET)
        x0 = center_x - (2*code.ell-1)*pitch/2
        y0 = 1.48 - (2*code.m-1)*pitch/2
        def xy(a):
            x, y = a
            return x0+x*pitch, y0+y*pitch
        for edge in tanner_edges(code):
            a, b = edge.check.position, edge.data.position
            dx,dy = edge.offset
            if edge.distant:
                if edge.check in samples:
                    line(xy(a),xy(b),DISTANT,.95,zorder=3)
                continue
            bx,by = CELL[edge.data.kind]
            bx += 2*(edge.check.x+dx)
            by += 2*(edge.check.y+dy)
            if b == (bx,by):
                line(xy(a),xy(b),width=.48)
            else:
                vx, vy = (bx-a[0])*.5, (by-a[1])*.5
                line(xy(a),xy((a[0]+vx,a[1]+vy)),width=.48)
                line(xy(b),xy((b[0]-vx,b[1]-vy)),width=.48)
        for y in range(code.m):
            for x in range(code.ell):
                for k in CELL:
                    mark(k,*xy(Site(k,x,y).position), 3.35)
        x1,y1 = xy((2*code.ell-.5, 2*code.m-.5))
        x2,y2 = xy((-.5,-.5))
        for y in (y1,y2):
            line((x2,y),(x1,y),"#64799f",.80)
        for x in (x1,x2):
            line((x,y2),(x,y1),"#997047",.80,linestyle=(0,(2,1.35)))
        label(center_x, y2-.14, f"{code.ell} × {code.m} "+("単位胞" if japanese else "cells"),
              bold=True, color=QUIET, ha="center")
    line((.16,.30), (6.94,.30), "#dbe5eb", .72)
    label(.16,.15,"対辺を同一視（周期境界）。" if japanese else "Opposite sides identified (periodic).",
          bold=True, size=8.0)
    line((2.83,.15),(3.05,.15),DISTANT,1.04)
    label(3.13,.15,"濃線：長距離結合の例（X・Z検査から各2本）"
          if japanese else "Dark lines: two example distant links from one X and one Z check.",
          size=8.0, color=QUIET)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=360)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="Output PNG, PDF or SVG")
    p.add_argument("--japanese-font", type=Path, help="Optional local Japanese font")
    p.add_argument("--japanese-bold", type=Path)
    args = p.parse_args()
    draw(args.output, japanese_font=args.japanese_font, japanese_bold=args.japanese_bold)


if __name__ == "__main__":
    main()
