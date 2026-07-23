"""
Paper figure generator: one-line diagram of a test system, drawn from the
SAME network data the experiments run on (no hand-drawing, no transcription).

Layout: classic feeder tree (DFS from the substation over normally-closed
branches; leaves get sequential x, parents centered, depth on y). Tie
switches are dashed arcs with their branch ids; DERs are marked.

Usage:
  python3 figure_network.py ieee118 --out figures/fig_118bus
  python3 figure_network.py ieee33  --out figures/fig_33bus
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scenario_suite import NETWORKS, make_net


def tree_layout(net):
    adj = defaultdict(list)
    for bid, d in net.branches.items():
        if net.closed[bid]:
            adj[d["from"]].append(d["to"])
            adj[d["to"]].append(d["from"])
    sys.setrecursionlimit(10000)
    pos, leaf_x = {}, [0.0]

    def rec(u, parent, depth):
        kids = [v for v in adj[u] if v != parent]
        if not kids:
            pos[u] = (leaf_x[0], -depth)
            leaf_x[0] += 1.0
            return
        for v in kids:
            rec(v, u, depth + 1)
        xs = [pos[v][0] for v in kids]
        pos[u] = (sum(xs) / len(xs), -depth)

    rec(net.slack, None, 0)
    return pos


def render(net_name: str, out_stem: str):
    net = make_net(net_name)
    pos = tree_layout(net)
    depth = -min(y for _, y in pos.values())
    width = max(x for x, _ in pos.values())

    fig, ax = plt.subplots(figsize=(7.1, max(3.0, 0.16 * depth + 1.2)), dpi=300)

    for bid, d in net.branches.items():           # sectionalizing (solid)
        if not net.closed[bid]:
            continue
        (x1, y1), (x2, y2) = pos[d["from"]], pos[d["to"]]
        ax.plot([x1, x2], [y1, y2], color="#374151", lw=0.7, zorder=1)

    for bid, d in net.branches.items():           # ties (dashed arcs)
        if net.closed[bid]:
            continue
        p, q = pos[d["from"]], pos[d["to"]]
        ax.annotate("", xy=q, xytext=p,
                    arrowprops=dict(arrowstyle="-", color="#b91c1c",
                                    ls="--", lw=0.9,
                                    connectionstyle="arc3,rad=0.25"))
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.55
        ax.text(mx, my, str(bid), fontsize=4.5, color="#b91c1c",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white",
                          ec="#b91c1c", lw=0.4))

    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.scatter(xs, ys, s=5, color="#111827", zorder=3)
    for bus, (x, y) in pos.items():
        ax.text(x + 0.12, y + 0.12, str(bus), fontsize=3.6, color="#374151")

    sx, sy = pos[net.slack]
    ax.scatter([sx], [sy], marker="s", s=60, color="#1d4ed8", zorder=4)
    ax.text(sx, sy + 0.6, "substation", fontsize=6, color="#1d4ed8",
            ha="center")

    for name, g in net.ders.items():
        x, y = pos[g["bus"]]
        ax.scatter([x], [y], marker="^", s=45, color="#15803d", zorder=4)
        ax.text(x, y - 0.75, f"{name} ({g['p_max_kw']:.0f} kW)",
                fontsize=5.5, color="#15803d", ha="center")

    ax.set_axis_off()
    ax.set_xlim(-1.5, width + 1.5)
    fig.tight_layout(pad=0.2)
    out = pathlib.Path(out_stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png")
    print(f"{net_name}: depth={depth:.0f}, wrote {out}.pdf/.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("net", choices=list(NETWORKS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    render(a.net, a.out or f"figures/fig_{a.net}")
