"""Controlled demonstration of the re-certified rollback (Theorem 1 in action).

Structural insight motivating this demo: in a radial network with open-branch
faults, feasibility of the occupied configuration is MONOTONE -- an exogenous
branch opening only sheds load, it never invalidates the occupied state (all
80 benchmark episodes show CASCADE_OK, 0 rollbacks). The channel that DOES
invalidate an occupied state is an exogenous LOAD SURGE (cold-load pickup /
storm): the restored configuration, feeding the picked-up region through a
long tie path, violates the voltage floor under the new load, while the
pre-restore checkpoint still verifies. The framework must then retreat --
that retreat is the re-certified rollback.

Timeline (IEEE 33-bus, load_scale 0.55):
  t0   : permanent fault on branch 28 (bus 29-33 region dead, 407 kW)
  step0: rule proposer closes tie 37 -> full restoration, commit + checkpoint
  step1: exogenous load surge to load_scale 0.75
         -> occupied config (f28 + tie37) verifies INFEASIBLE (v_min 0.948)
         -> checkpoint of the restored config fails re-certification (popped)
         -> post-fault baseline checkpoint re-verifies FEASIBLE (v_min 0.951)
         -> ROLLBACK: tie 37 reopened, region shed, operation continues safely

Run:  python3 demo_rollback.py
"""
import dataclasses
import json
import os

from rollback import Budgets
from scenario_suite import make_net
from sequential_runner import run_restoration, FaultSchedule
from heuristic_proposer import GreedyBoundaryProposer

SURGE_STEP = 1
SURGE_TO = 0.75


def main():
    net = make_net("ieee33")
    proposer = GreedyBoundaryProposer(net.branches)
    schedule = FaultSchedule(initial_faults=[28],
                             load_surges=[(SURGE_STEP, SURGE_TO)])
    ep = run_restoration(net, schedule, proposer,
                         v_min=0.95, v_max=1.05,
                         budgets=Budgets(max_steps=20,
                                         max_replans_per_step=3,
                                         max_rollbacks=5))

    print(f"status={ep.status}  P1={ep.feasible_throughout}  "
          f"rollbacks={ep.n_rollbacks}  commits={ep.n_commits}")
    print("event log:")
    for r in ep.records:
        m = r.metrics
        extra = (f"  served={m.served_kw:.0f} v_min={m.v_min_pu:.4f}"
                 if m and m.served_kw is not None and m.v_min_pu else "")
        info = f"  [{r.info}]" if r.info else ""
        print(f"  step {r.step:>2}  {r.phase:<12} {r.proposal}{extra}{info}")

    assert ep.n_rollbacks >= 1, "demo must exercise the rollback path"
    assert ep.feasible_throughout, "P1 must hold through the rollback"

    os.makedirs("results/demo", exist_ok=True)
    out = "results/demo/rollback_demo.json"
    with open(out, "w") as f:
        json.dump({"schedule": {"initial_faults": [28],
                                "load_surges": [[SURGE_STEP, SURGE_TO]]},
                   "episode": dataclasses.asdict(ep)}, f, indent=1, default=str)
    print(f"\nwrote {out}")
    print("ROLLBACK DEMONSTRATED: occupied state invalidated by the surge, "
          "framework retreated to the re-certified checkpoint, P1 held.")


if __name__ == "__main__":
    main()
