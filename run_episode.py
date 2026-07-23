"""
Run ONE sequential restoration episode with a REAL LLM proposer.

Default: local Ollama, qwen3:4b, IEEE 33-bus, fault on branch 5 with a
cascading fault on branch 24 at step 3 (the same physics-locked scenario as
test_p2_loop.py -- so mock vs. LLM behaviour is directly comparable).

Examples:
  python3 run_episode.py
  python3 run_episode.py --replan-mode blind_retry
  python3 run_episode.py --no-cascade --fault 8
  python3 run_episode.py --base-url https://api.avalai.ir/v1 \
                         --api-key $AVALAI_API_KEY --model gpt-4o
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import sys
import time
import urllib.error

from network_data import DistributionNetwork
from llm_backend import ChatLLM
from llm_proposer import SequentialProposer, response_format_for
from sequential_runner import run_restoration, FaultSchedule
from rollback import Budgets


def build_net(load_scale: float) -> DistributionNetwork:
    net = DistributionNetwork()
    net.load_scale = load_scale
    net.add_der("DG1", bus=31, p_kw=100.0, q_kvar=0.0,
                grid_forming=True, p_max_kw=150.0)
    net.ders["DG1"]["island_mode"] = False      # tripped by the fault
    return net


def print_episode(ep):
    print()
    for r in ep.records:
        m = ""
        if r.metrics and r.metrics.v_min_pu is not None:
            m = (f"unserved={r.metrics.unserved_kw:7.1f}  "
                 f"v_min={r.metrics.v_min_pu:.4f}  "
                 f"loss={r.metrics.p_loss_kw:5.1f}")
        print(f"step {r.step:>2}  {r.phase:<9} {str(r.proposal):<44} "
              f"replans={r.n_replans}  {m}  {r.info}")
    print(f"\nstatus={ep.status}  commits={ep.n_commits}  replans={ep.n_replans}  "
          f"discards={ep.n_discards}  rollbacks={ep.n_rollbacks}  "
          f"switch_ops={ep.n_switch_ops}  der_ops={ep.n_der_ops}")
    vm = f"{ep.final_v_min:.4f}" if ep.final_v_min is not None else "n/a"
    print(f"final: served={ep.final_served_kw:.1f} kW  "
          f"unserved={ep.final_unserved_kw:.1f} kW  v_min={vm}  "
          f"feasible_throughout={ep.feasible_throughout}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY")
                    or os.environ.get("AVALAI_API_KEY"))
    ap.add_argument("--replan-mode", default="counterexample_guided",
                    choices=["counterexample_guided", "blind_retry"])
    ap.add_argument("--fault", type=int, default=5)
    ap.add_argument("--cascade", default="3:24",
                    help="'step:branch' for a cascading fault; '' to disable")
    ap.add_argument("--no-cascade", action="store_true")
    ap.add_argument("--load-scale", type=float, default=0.55)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--max-replans", type=int, default=3)
    ap.add_argument("--max-rollbacks", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--reasoning-effort", default="none",
                    choices=["none", "low", "medium", "high", "default"])
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--json-mode", default="schema",
                    choices=["schema", "object", "off"])
    ap.add_argument("--nothink", action="store_true",
                    help="append qwen3 /no_think soft switch (much faster locally)")
    args = ap.parse_args()

    cascading = []
    if args.cascade and not args.no_cascade:
        s, b = args.cascade.split(":")
        cascading = [(int(s), int(b))]

    net = build_net(args.load_scale)
    proposer = SequentialProposer(
        ChatLLM(args.base_url, api_key=args.api_key, model=args.model,
                temperature=0.0, think=False,
                reasoning_effort=(None if args.reasoning_effort == "default"
                                  else args.reasoning_effort),
                max_tokens=(args.max_tokens or None), timeout=args.timeout,
                response_format=response_format_for(args.json_mode)),
        net, nothink=args.nothink)
    schedule = FaultSchedule(initial_faults=[args.fault], cascading=cascading)

    print(f"model={args.model} @ {args.base_url}")
    print(f"scenario: fault {args.fault}"
          + (f", cascading {cascading}" if cascading else "")
          + f", load_scale={args.load_scale}, replan_mode={args.replan_mode}")

    try:
        ep = run_restoration(net, schedule, proposer,
                             replan_mode=args.replan_mode,
                             budgets=Budgets(max_steps=args.max_steps,
                                             max_replans_per_step=args.max_replans,
                                             max_rollbacks=args.max_rollbacks))
    except urllib.error.URLError as e:
        sys.exit(f"\nERROR: cannot reach the LLM at {args.base_url} ({e}).\n"
                 "Is `ollama serve` running? Is the model pulled "
                 f"(`ollama pull {args.model}`)?")

    print_episode(ep)
    print(f"\nLLM calls: {proposer.n_calls}  "
          f"(parse failures: {proposer.n_parse_failures})")

    # ---- persist the episode (every run is paper data) ----
    pathlib.Path("results").mkdir(exist_ok=True)
    fname = (f"results/ep_{args.model.replace(':', '-').replace('/', '-')}"
             f"_{time.strftime('%Y%m%d-%H%M%S')}_{args.replan_mode}.json")
    with open(fname, "w") as f:
        json.dump({"meta": {"model": args.model, "base_url": args.base_url,
                            "replan_mode": args.replan_mode,
                            "fault": args.fault, "cascading": cascading,
                            "load_scale": args.load_scale,
                            "nothink": args.nothink,
                            "llm_calls": proposer.n_calls,
                            "parse_failures": proposer.n_parse_failures},
                   "episode": dataclasses.asdict(ep)},
                  f, indent=2, default=str)
    print(f"saved -> {fname}")


if __name__ == "__main__":
    main()
