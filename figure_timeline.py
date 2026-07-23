"""
Paper figure generator: certified sequential restoration timeline.

Reads an episode JSON produced by benchmark.py / run_episode.py and renders
served load + minimum voltage step by step, with the framework's events
marked (COMMIT / DISCARD / ROLLBACK / cascading fault). Data comes straight
from the run files -- nothing hand-drawn.

Usage:
  python3 figure_timeline.py results/bench/ieee33/rule/ieee33_casc_00.json
  python3 figure_timeline.py <episode.json> --out figures/fig_timeline
"""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PHASE_STYLE = {
    "COMMIT":   dict(marker="o", color="#1a7f37", label="commit"),
    "DISCARD":  dict(marker="x", color="#d97706", label="discard"),
    "ROLLBACK": dict(marker="v", color="#b91c1c", label="rollback"),
    "CASCADE_OK": dict(marker="s", color="#b91c1c", label="new fault"),
    "INIT":     dict(marker="D", color="#6b7280", label="post-fault"),
    "DONE":     dict(marker="*", color="#1d4ed8", label="done"),
}


def render(episode_json: str, out_stem: str):
    data = json.load(open(episode_json))
    ep = data["episode"]
    total_kw = None
    sc = data.get("scenario") or {}

    xs, served, vmin, phases, notes = [], [], [], [], []
    k = 0
    for r in ep["records"]:
        m = r.get("metrics") or {}
        if m.get("served_kw") is None:
            continue
        xs.append(k); k += 1
        served.append(m["served_kw"])
        vmin.append(m.get("v_min_pu"))
        phases.append(r["phase"])
        notes.append(r)

    fig, ax1 = plt.subplots(figsize=(7.0, 3.2), dpi=200)
    ax1.step(xs, served, where="post", color="#1a7f37", lw=1.6, alpha=0.85)
    for x, s, ph in zip(xs, served, phases):
        st = PHASE_STYLE.get(ph, dict(marker=".", color="gray", label=ph))
        ax1.plot([x], [s], st["marker"], color=st["color"], ms=7, zorder=5)
        if ph in ("ROLLBACK", "CASCADE_OK"):
            ax1.axvline(x, color="#b91c1c", ls="--", lw=0.9, alpha=0.6)

    ax1.set_xlabel("framework event (chronological)")
    ax1.set_ylabel("served load [kW]", color="#1a7f37")
    ax1.tick_params(axis="y", labelcolor="#1a7f37")
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    vx = [x for x, v in zip(xs, vmin) if v is not None]
    vy = [v for v in vmin if v is not None]
    ax2.plot(vx, vy, color="#1d4ed8", lw=1.2, alpha=0.8)
    ax2.axhline(0.95, color="#1d4ed8", ls=":", lw=1.0, alpha=0.7)
    ax2.set_ylabel("min bus voltage [pu]", color="#1d4ed8")
    ax2.tick_params(axis="y", labelcolor="#1d4ed8")

    # legend (unique phases only)
    seen, handles = set(), []
    for ph in phases:
        if ph in seen or ph not in PHASE_STYLE:
            continue
        seen.add(ph)
        st = PHASE_STYLE[ph]
        handles.append(plt.Line2D([], [], marker=st["marker"], color=st["color"],
                                  ls="", ms=7, label=st["label"]))
    ax1.legend(handles=handles, loc="lower right", fontsize=8, frameon=True)

    title = sc.get("id") or pathlib.Path(episode_json).stem
    fi = ", ".join(str(b) for b in (sc.get("initial_faults") or []))
    ca = sc.get("cascading") or []
    sub = f"fault br {fi}" + (f" + cascading br {ca[0][1]} @ step {ca[0][0]}" if ca else "")
    ax1.set_title(f"{title}   ({sub})   feasible throughout: "
                  f"{ep['feasible_throughout']}", fontsize=9)

    out = pathlib.Path(out_stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png")
    print(f"wrote {out}.pdf / {out}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("episode_json")
    ap.add_argument("--out", default="figures/fig_timeline")
    args = ap.parse_args()
    render(args.episode_json, args.out)
