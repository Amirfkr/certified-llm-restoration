"""Controlled demonstration that the re-certified rollback path executes.

Physics of the trigger (reportable insight): in a radial feeder with
open-branch faults, the feasibility of the OCCUPIED configuration is monotone
-- a new fault only de-energizes load, it cannot violate a constraint. The one
channel that CAN invalidate an occupied state is a grid-forming DER left in
island mode: a cascading fault that severs its subtree from the substation
strands the whole subtree load on the DER. If that load exceeds the DER
capacity, the occupied configuration fails re-verification and the framework
must roll back.

Script (deterministic operator, no LLM):
  step 0: close the restoring tie for the initial fault      -> COMMIT (ckpt 1)
  step 1: enable_der DG1 (island-ready while grid-connected) -> COMMIT (ckpt 2)
  step 2: cascading fault severs DG1's subtree               -> occupied state
          INFEASIBLE (DER island overload) -> ROLLBACK:
          ckpt 2 re-verifies infeasible (island still on)    -> popped (stale)
          ckpt 1 re-verifies feasible (island off)           -> restored
  operator then reports done.

Expected episode summary: n_rollbacks = 1, feasible_throughout = True.
Run:  python3 rollback_demo.py
"""
import json
import dataclasses

from scenario_suite import make_net, V_MIN, V_MAX
from sequential_runner import run_restoration, FaultSchedule
from rollback import Budgets
from verifier import verify


class ScriptedProposer:
    """Deterministic operator for the demonstration (decider-agnostic C1)."""

    def __init__(self, actions):
        self.actions = list(actions)

    def propose(self, obs, history):
        return self.actions.pop(0) if self.actions else {"act": "done"}

    def replan(self, feedback_prompt):
        return self.actions.pop(0) if self.actions else {"act": "done"}


def find_setup():
    """Pick (initial_fault, restoring_tie, severing_branch) on ieee33 such that
    the cascade strands DG1's subtree beyond its capacity."""
    probe = make_net("ieee33")
    der_bus = probe.ders["DG1"]["bus"]
    ties = [b for b in probe.branches if not probe.closed[b]]

    for f1 in sorted(b for b in probe.branches if probe.closed[b]):
        n1 = make_net("ieee33")
        n1.set_fault(f1)
        c1 = verify(n1, v_min=V_MIN, v_max=V_MAX)
        if not c1.feasible or not c1.de_energized_buses:
            continue
        if der_bus in c1.de_energized_buses:      # keep DG1 energized initially
            continue
        for tie in ties:
            n2 = make_net("ieee33")
            n2.set_fault(f1)
            n2.ders["DG1"]["island_mode"] = True      # step-0 action first
            c2a = verify(n2, v_min=V_MIN, v_max=V_MAX)
            if not c2a.feasible:
                continue
            try:
                n2.close_branch(tie)                   # step-1 action
            except ValueError:
                continue
            c2 = verify(n2, v_min=V_MIN, v_max=V_MAX)
            if not c2.feasible or (c2.unserved_kw or 0) > 1e-6:
                continue                          # want a full restore at step 1
            # find severing branches that make THIS occupied state fail with a
            # DER-capacity violation; prefer the least-degenerate one (smallest
            # de-energized set once the island is disabled again)
            cands = []
            for sev in sorted(b for b in n2.branches
                              if n2.closed[b] and b not in n2.faulted):
                n4 = n2.clone()
                n4.set_fault(sev)
                c4 = verify(n4, v_min=V_MIN, v_max=V_MAX)
                if c4.feasible:
                    continue
                kinds = sorted({v.kind.value for v in c4.violations})
                if "der_capacity" not in kinds:
                    continue
                n5 = n4.clone()                       # what rollback would restore
                n5.ders["DG1"]["island_mode"] = False
                c5 = verify(n5, v_min=V_MIN, v_max=V_MAX)
                if not c5.feasible:
                    continue                          # need a re-certifiable target
                cands.append((len(c5.de_energized_buses), sev, kinds))
            if cands:
                dead, sev, kinds = sorted(cands)[0]
                return f1, tie, sev, kinds, dead
    raise SystemExit("no qualifying (fault, tie, sever) triple found")


def main():
    f1, tie, sev, kinds, dead = find_setup()
    print(f"setup: initial fault {f1}, restoring tie {tie}, "
          f"cascading fault {sev}  (violations on occupied state: {kinds}; "
          f"{dead} buses lost after re-certified rollback)")

    net = make_net("ieee33")
    proposer = ScriptedProposer([
        {"act": "enable_der", "der": "DG1"},
        {"act": "close", "branch": tie},
    ])
    schedule = FaultSchedule(initial_faults=[f1], cascading=[(2, sev)])
    ep = run_restoration(net, schedule, proposer,
                         v_min=V_MIN, v_max=V_MAX,
                         budgets=Budgets(max_steps=6, max_replans_per_step=3,
                                         max_rollbacks=5))

    print("\n--- event log ---")
    for r in ep.records:
        line = f"  step {r.step:>2}  {r.phase:<10}"
        if r.phase in ("COMMIT", "DISCARD", "DONE"):
            line += f" {r.proposal}"
        if r.info:
            line += f"  | {r.info}"
        if r.metrics and r.metrics.served_kw is not None:
            line += f"  | served {r.metrics.served_kw:.1f} kW"
        print(line)

    print("\n--- summary ---")
    print(f"  status              : {ep.status}")
    print(f"  n_commits           : {ep.n_commits}")
    print(f"  n_rollbacks         : {ep.n_rollbacks}   <-- must be >= 1")
    print(f"  feasible_throughout : {ep.feasible_throughout}")
    assert ep.n_rollbacks >= 1, "rollback did not fire"
    assert ep.feasible_throughout, "safety invariant broken"
    print("\nROLLBACK DEMONSTRATED: stale checkpoint popped, earlier checkpoint "
          "re-certified and restored, P1 preserved.")

    with open("results/rollback_demo.json", "w") as fh:
        json.dump({"setup": {"initial_fault": f1, "tie": tie,
                             "cascading_fault": sev, "violation_kinds": kinds, "dead_after_rollback": dead},
                   "episode": dataclasses.asdict(ep)}, fh, indent=1, default=str)
    print("wrote results/rollback_demo.json")


if __name__ == "__main__":
    main()
