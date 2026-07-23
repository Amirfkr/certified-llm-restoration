"""Fig. 2 -- certified restoration episode timeline from a real LLM run.

Plots served load and minimum bus voltage at every framework event, marking
commits, discarded proposals, the cascading-fault arrival, and the terminal
best-configuration restore. Works on any episode JSON written by benchmark.py.

Usage:  python3 figure_episode.py <episode.json> [out.pdf]
"""
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "results/bench/ieee33/ep.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/fig_timeline.pdf"

STYLE = {                       # phase -> (marker, colour, label)
    "INIT":          ("D", "#555555", "post-fault"),
    "COMMIT":        ("o", "#2e8b57", "commit"),
    "DISCARD":       ("x", "#c0392b", "rejected (reverted)"),
    "CASCADE_OK":    ("^", "#e8850c", "cascading fault"),
    "ROLLBACK":      ("s", "#8e44ad", "rollback"),
    "FINALIZE_BEST": ("*", "#1f4e79", "terminal best-restore"),
    "DONE":          ("*", "#1f4e79", "done"),
}


def main():
    doc = json.load(open(SRC))
    recs = doc["episode"]["records"]
    meta, summ = doc["suite_meta"], doc["summary"]

    idx, served, vmin, phases = [], [], [], []
    for i, r in enumerate(recs):
        m = r.get("metrics") or {}
        if m.get("served_kw") is None:
            continue
        idx.append(i)
        served.append(m["served_kw"])
        vmin.append(m.get("v_min_pu"))
        phases.append(r["phase"])

    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    ax2 = ax.twinx()

    ax.step(idx, served, where="post", color="#2e8b57", lw=1.2, zorder=2)
    ax2.step(idx, vmin, where="post", color="#4a90d9", lw=1.0,
             ls="--", zorder=2)
    ax2.axhline(meta["v_min"], color="#c0392b", lw=0.8, ls=":", zorder=1)

    seen = set()
    for i, s, p in zip(idx, served, phases):
        mk, col, lab = STYLE.get(p, ("o", "#888888", p))
        ax.plot(i, s, mk, color=col, ms=6 if mk == "*" else 4,
                mew=1.2, mfc="none" if mk in ("o", "s") else col,
                label=lab if lab not in seen else None, zorder=3)
        seen.add(lab)

    ax.set_xlabel("framework event (chronological)", fontsize=7.5)
    ax.set_ylabel("served load [kW]", fontsize=7.5, color="#2e8b57")
    ax2.set_ylabel("min bus voltage [p.u.]", fontsize=7.5, color="#4a90d9")
    ax.tick_params(labelsize=7, axis="y", colors="#2e8b57")
    ax.tick_params(labelsize=7, axis="x")
    ax2.tick_params(labelsize=7, colors="#4a90d9")
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_axisbelow(True)
    lo, hi = min(served), max(served)
    ax.set_ylim(lo - 0.10 * (hi - lo), hi + 0.10 * (hi - lo))
    ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.30),
              ncol=3, framealpha=0.95, handletextpad=0.4,
              columnspacing=1.0, borderpad=0.4)
    ax.set_title(f"{summ['scenario_id']} ({summ['class']}): "
                 f"feasible throughout = {summ['feasible_throughout']}",
                 fontsize=7.5, pad=3)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT}")
    print(f"  events plotted: {len(idx)}  commits {summ['n_commits']}  "
          f"discards {summ['n_discards']}  replans {summ['n_replans']}")
    print(f"  served at stop vs terminal restore: "
          f"{served[-2]:.1f} -> {served[-1]:.1f} kW")
    print(f"  v_min range: {min(v for v in vmin if v):.4f} .. "
          f"{max(v for v in vmin if v):.4f}  (limit {meta['v_min']})")


if __name__ == "__main__":
    main()
