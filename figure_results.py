"""Build the Results summary figure from the aggregated benchmark CSV.

Panel (a): mean restoration ratio by scenario class for the four cells
           (clean/guided, thinking-on, blind, nl_only) -- carries C2 and C3.
Panel (b): cost side -- mean LLM calls and wall time per episode, log scale,
           showing that blind spends MORE calls for LESS restoration and that
           thinking buys its gain with ~19x wall time.

Usage:  python3 figure_results.py [path/to/summary.csv] [out.pdf]
"""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV = sys.argv[1] if len(sys.argv) > 1 else "results/bench/summary.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/fig_results.pdf"

CELLS = [
    ("clean_OFF", "guided, clean", "#1f4e79"),
    ("ON",        "guided, thinking", "#2e8b57"),
    ("nl_only",   "guided, nl-only", "#7b68ee"),
    ("blind",     "blind retry", "#c0392b"),
]
LABELS = {"single": "single", "seq": "sequential", "casc": "cascading"}


def label_cell(r):
    if str(r.get("nothink")) == "True":
        return "ON"
    if r["replan_mode"] == "blind_retry":
        return "blind"
    if str(r.get("regime")) == "nl_only":
        return "nl_only"
    return "clean_OFF"


def main():
    d = pd.read_csv(CSV)
    d = d[(d["proposer"] == "llm") & (d["net"] == "ieee33") & (d["model"] == "qwen3:4b")].copy()
    d["cell"] = d.apply(label_cell, axis=1)
    d["cls"] = d["scenario_id"].map(lambda s: s.rsplit("_", 1)[0].split("_")[-1])

    fig, (ax1, ax3, ax2) = plt.subplots(1, 3, figsize=(7.1, 2.5),
                                        gridspec_kw={"width_ratios": [1.5, 1.0, 0.9]})

    # ---- panel (a): restoration by class ----
    classes = ["single", "seq", "casc"]
    x = np.arange(len(classes) + 1)          # +1 for the "all" group
    w = 0.20
    for i, (key, lab, col) in enumerate(CELLS):
        vals = []
        for c in classes:
            sel = d[(d.cell == key) & (d.cls == c)]
            vals.append(sel["restoration_ratio"].mean() * 100)
        vals.append(d[d.cell == key]["restoration_ratio"].mean() * 100)
        ax1.bar(x + (i - 1.5) * w, vals, w, label=lab, color=col,
                edgecolor="black", linewidth=0.4)

    ax1.set_xticks(x)
    ax1.set_xticklabels([LABELS[c] for c in classes] + ["all"], fontsize=8)
    ax1.set_ylabel("mean restoration [\\%]", fontsize=8)
    ax1.set_ylim(0, 100)
    ax1.tick_params(labelsize=8)
    ax1.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=7.2, loc="upper right", framealpha=0.95, ncol=2)
    ax1.set_title("(a) restoration by scenario class", fontsize=8.5, pad=4)

    # ---- panel (b): cost ----
    keys = [c[0] for c in CELLS]
    calls = [d[d.cell == k]["llm_calls"].mean() for k in keys]
    wall = [d[d.cell == k]["wall_time_s"].mean() for k in keys]
    xb = np.arange(len(keys))
    ax2.bar(xb - 0.2, calls, 0.4, label="LLM calls",
            color="#4a90d9", edgecolor="black", linewidth=0.4)
    ax2.bar(xb + 0.2, wall, 0.4, label="wall time [s]",
            color="#e8a33d", edgecolor="black", linewidth=0.4)
    ax2.set_yscale("log")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["clean", "think", "nl", "blind"], fontsize=7.5)
    ax2.tick_params(labelsize=8)
    ax2.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(fontsize=7.2, loc="upper left", framealpha=0.95)
    # ---- panel (b): scaling across systems ----
    full = pd.read_csv(CSV)
    llm3 = full[(full.proposer == "llm") & (full.model == "qwen3:4b") &
                (full.replan_mode == "counterexample_guided") &
                (full.regime.isna() | (full.regime == "clean")) &
                (full.nothink.isna())]
    nets = ["ieee33", "ieee69", "ieee118"]
    labs = ["33", "69", "118"]
    vals = [llm3[llm3.net == n]["restoration_ratio"].mean() * 100 for n in nets]
    calls = [llm3[llm3.net == n]["llm_calls"].mean() for n in nets]
    xs = np.arange(3)
    ax3.bar(xs, vals, 0.55, color="#1f4e79", edgecolor="black", linewidth=0.4)
    for x, v, c in zip(xs, vals, calls):
        ax3.text(x, v + 2, f"{v:.0f}%", ha="center", fontsize=7)
    ax3b = ax3.twinx()
    ax3b.plot(xs, calls, "o--", color="#c0392b", ms=4, lw=1.1)
    ax3b.set_ylabel("LLM calls/episode", fontsize=8, color="#c0392b")
    ax3b.tick_params(labelsize=7.5, colors="#c0392b")
    ax3b.set_ylim(0, max(calls) * 1.6)
    ax3.set_xticks(xs); ax3.set_xticklabels(labs, fontsize=8)
    ax3.set_xlabel("system (buses)", fontsize=8)
    ax3.set_ylim(0, 100)
    ax3.tick_params(labelsize=7.5)
    ax3.grid(axis="y", alpha=0.3, linewidth=0.5); ax3.set_axisbelow(True)
    ax3.set_title("(b) scale: restoration & effort", fontsize=8.5, pad=4)
    ax2.set_title("(c) cost per episode (log)", fontsize=8.5, pad=4)

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT}")

    # echo the numbers the figure encodes, for the caption
    for k, lab, _ in CELLS:
        s = d[d.cell == k]
        print(f"  {lab:22s} mean {s.restoration_ratio.mean()*100:5.1f}%  "
              f"calls {s.llm_calls.mean():5.1f}  wall {s.wall_time_s.mean():6.0f}s")


if __name__ == "__main__":
    main()
