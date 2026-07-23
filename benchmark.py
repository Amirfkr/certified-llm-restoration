"""
Paper-2 benchmark: run locked scenario suites through the certified sequential
framework and write per-episode JSON + an aggregate CSV.

Design:
  - LOCKED DATA : scenarios come from config/scenarios_<net>.json
                  (generate once with --make-scenarios; then frozen).
  - RESUMABLE   : one JSON per episode under results/bench/<net>/<runtag>/;
                  existing files are skipped, so an interrupted overnight run
                  continues where it stopped.
  - HONEST      : restoration ratio is computed against the physics-validated
                  baseline unserved power stored in the suite. Numbers in the
                  paper come from these files, never from prose.

Examples:
  python3 benchmark.py --make-scenarios                # (re)generate suites
  python3 benchmark.py --proposer rule --net all       # offline pipeline pass
  python3 benchmark.py --net ieee33 --model qwen3:4b   # thinking OFF (default)
  python3 benchmark.py --net ieee33 --model qwen3:4b --replan-mode blind_retry
  python3 benchmark.py --aggregate                     # -> results/bench/summary.csv
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import pathlib
import sys
import time

from rollback import Budgets
from sequential_runner import run_restoration, FaultSchedule
from scenario_suite import (NETWORKS, make_net, load_suite, write_suite,
                            suite_path)
from heuristic_proposer import GreedyBoundaryProposer

BENCH_DIR = pathlib.Path("results/bench")


# ------------------------------------------------------------ proposers ----
def build_proposer(args, net):
    if args.proposer == "rule":
        return GreedyBoundaryProposer(net.branches), "rule"
    from llm_backend import ChatLLM
    from llm_proposer import SequentialProposer, response_format_for
    llm = ChatLLM(args.base_url, api_key=args.api_key, model=args.model,
                  temperature=0.0, think=False,
                  reasoning_effort=(None if args.reasoning_effort == "default"
                                    else args.reasoning_effort),
                  max_tokens=(args.max_tokens or None),
                  timeout=args.timeout,
                  response_format=response_format_for(args.json_mode))
    return SequentialProposer(llm, net, nothink=args.nothink,
                              verbose=args.verbose), run_tag(args)


def run_tag(args) -> str:
    """Folder name encodes the EXACT config, so data can never be mislabelled."""
    if args.proposer == "rule":
        return "rule" if getattr(args, "regime", "clean") == "clean" \
            else f"rule_{args.regime}"
    tag = args.model.replace(":", "-").replace("/", "-")
    tag += f"-reason-{args.reasoning_effort}"
    tag += f"-json-{args.json_mode}"
    if args.max_tokens:
        tag += f"-cap{args.max_tokens}"
    mode = "guided" if args.replan_mode == "counterexample_guided" else "blind"
    tag = f"{tag}_{mode}"
    if getattr(args, "regime", "clean") != "clean":     # keep clean runtags stable
        tag += f"_{args.regime}"
    return tag


# ------------------------------------------------------------ one episode --
def run_scenario(args, net_name: str, suite: dict, sc: dict, out: pathlib.Path):
    meta = suite["meta"]
    net = make_net(net_name)
    proposer, _ = build_proposer(args, net)
    schedule = FaultSchedule(initial_faults=list(sc["initial_faults"]),
                             cascading=[tuple(c) for c in sc["cascading"]])
    b = meta["budgets"]
    t0 = time.time()
    ep = run_restoration(net, schedule, proposer,
                         v_min=meta["v_min"], v_max=meta["v_max"],
                         replan_mode=args.replan_mode,
                         regime=getattr(args, "regime", "clean"),
                         regime_seed=(abs(hash((sc["id"], getattr(args, "regime", "clean")))) % (2**31)),
                         budgets=Budgets(max_steps=b["max_steps"],
                                         max_replans_per_step=b["max_replans_per_step"],
                                         max_rollbacks=b["max_rollbacks"]))
    wall = time.time() - t0

    base_uns = sc["baseline_unserved_kw"]
    restored = max(0.0, base_uns - ep.final_unserved_kw)
    ratio = restored / base_uns if base_uns > 1e-9 else 1.0
    row = {
        "net": net_name, "scenario_id": sc["id"], "class": sc["class"],
        "regime": getattr(args, "regime", "clean"),
        "proposer": args.proposer, "model": args.model if args.proposer == "llm" else "",
        "replan_mode": args.replan_mode if args.proposer == "llm" else "",
        "reasoning_effort": args.reasoning_effort if args.proposer == "llm" else "",
        "json_mode": args.json_mode if args.proposer == "llm" else "",
        "nothink_switch": bool(args.nothink) if args.proposer == "llm" else "",
        "max_tokens": args.max_tokens if args.proposer == "llm" else "",
        "status": ep.status,
        "feasible_throughout": ep.feasible_throughout,
        "baseline_unserved_kw": base_uns,
        "final_unserved_kw": round(ep.final_unserved_kw, 1),
        "restored_kw": round(restored, 1),
        "restoration_ratio": round(ratio, 4),
        "final_v_min": round(ep.final_v_min, 4) if ep.final_v_min else "",
        "n_commits": ep.n_commits, "n_replans": ep.n_replans,
        "n_discards": ep.n_discards, "n_rollbacks": ep.n_rollbacks,
        "n_switch_ops": ep.n_switch_ops, "n_der_ops": ep.n_der_ops,
        "llm_calls": getattr(proposer, "n_calls", ""),
        "parse_failures": getattr(proposer, "n_parse_failures", ""),
        "empty_content": getattr(proposer, "n_empty_content", ""),
        "reasoning_fallback": getattr(proposer, "n_reasoning_fallback", ""),
        "truncated_replies": getattr(proposer, "n_truncated", ""),
        "wall_time_s": round(wall, 1),
    }
    with open(out, "w") as f:
        json.dump({"summary": row, "scenario": sc, "suite_meta": meta,
                   "episode": dataclasses.asdict(ep)}, f, indent=1, default=str)
    return row


# ------------------------------------------------------------ aggregation --
def aggregate() -> pathlib.Path:
    rows = []
    for p in sorted(BENCH_DIR.glob("*/*/*.json")):
        try:
            rows.append(json.load(open(p))["summary"])
        except Exception as e:                                    # noqa: BLE001
            print(f"  ! skipping unreadable {p}: {e}")
    if not rows:
        sys.exit("no episode files under results/bench/ - run the benchmark first")
    out = BENCH_DIR / "summary.csv"
    # union of columns across ALL episodes, first-seen order: episode files
    # written by different code versions may carry different fields.
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(1 for r in rows if r["feasible_throughout"] in (True, "True"))
    print(f"aggregated {len(rows)} episodes -> {out}")
    print(f"feasibility_throughout_rate = {n_ok}/{len(rows)} "
          f"= {100.0 * n_ok / len(rows):.1f}%")
    return out


# --------------------------------------------------------------------- CLI -
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default="all",
                    choices=["all"] + list(NETWORKS))
    ap.add_argument("--proposer", default="llm", choices=["llm", "rule"])
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY")
                    or os.environ.get("AVALAI_API_KEY"))
    ap.add_argument("--replan-mode", default="counterexample_guided",
                    choices=["counterexample_guided", "blind_retry"])
    ap.add_argument("--regime", default="clean",
                    choices=["clean", "incomplete", "nl_only"],
                    help="information regime for the INITIAL fault view: clean "
                         "(faulted branch reported), incomplete (upstream lockout "
                         "+ partial telemetry), nl_only (crew text only). Safety "
                         "is unaffected; this changes what the proposer must infer.")
    ap.add_argument("--reasoning-effort", default="none",
                    choices=["none", "low", "medium", "high", "default"],
                    help="Ollama /v1 thinking control ('none' disables thinking). "
                         "The native `think` field is IGNORED on this endpoint.")
    ap.add_argument("--nothink", action="store_true",
                    help="also append qwen3's /no_think soft switch (cosmetic; "
                         "the real switch is --reasoning-effort)")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="cap on output tokens (0 = no cap). WARNING: with "
                         "thinking ON, a cap truncates the REASONING and leaves "
                         "content EMPTY -- only use with --reasoning-effort none")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--json-mode", default="schema",
                    choices=["schema", "object", "off"],
                    help="constrained decoding of the action ('schema' = strict "
                         "action schema). With 'off', small models reply in prose "
                         "and every reply is a parse failure.")
    ap.add_argument("--limit", type=int, default=0,
                    help="run at most N scenarios per network (0 = all)")
    ap.add_argument("--classes", default="",
                    help="comma list to filter, e.g. single,cascading")
    ap.add_argument("--redo", default="",
                    help="comma list of scenario ids to re-run, overwriting "
                         "their saved episodes (e.g. ieee33_seq_05)")
    ap.add_argument("--make-scenarios", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.aggregate:
        aggregate()
        return

    nets = list(NETWORKS) if args.net == "all" else [args.net]

    if args.make_scenarios:
        for n in nets:
            s = write_suite(n)
            print(f"{suite_path(n)}: {len(s['scenarios'])} scenarios "
                  f"(load_scale={s['meta']['load_scale']})")
        return

    cls_filter = {c.strip() for c in args.classes.split(",") if c.strip()}
    tag = run_tag(args)
    for net_name in nets:
        suite = load_suite(net_name)
        outdir = BENCH_DIR / net_name / tag
        outdir.mkdir(parents=True, exist_ok=True)
        todo = [sc for sc in suite["scenarios"]
                if not cls_filter or sc["class"] in cls_filter]
        if args.limit:
            todo = todo[:args.limit]
        print(f"\n== {net_name} | {tag} | {len(todo)} scenario(s) ==")
        redo = {x.strip() for x in args.redo.split(",") if x.strip()}
        for sc in todo:
            out = outdir / f"{sc['id']}.json"
            if out.exists() and sc["id"] not in redo:
                print(f"  SKIP {sc['id']} (exists)")
                continue
            if out.exists():
                print(f"  REDO {sc['id']} (overwriting previous episode)")
            try:
                row = run_scenario(args, net_name, suite, sc, out)
            except KeyboardInterrupt:
                raise
            except Exception as e:                              # noqa: BLE001
                print(f"  ERROR {sc['id']}: {type(e).__name__}: {e} -- "
                      "episode not saved; it will be retried on the next run")
                continue
            print(f"  {sc['id']:<22} {row['status']:<18} "
                  f"restored {row['restored_kw']:>7.1f}/{row['baseline_unserved_kw']:<7.1f} kW "
                  f"({100 * row['restoration_ratio']:.0f}%)  "
                  f"P1={row['feasible_throughout']}  {row['wall_time_s']}s")
    print("\ndone. aggregate with:  python3 benchmark.py --aggregate")


if __name__ == "__main__":
    main()
