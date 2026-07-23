"""
Full control-flow test of the sequential runner on the REAL IEEE 33-bus physics.

Exercises every path of the Figure-1 loop deterministically with a scripted
proposer (every expected verifier outcome below was pre-verified by direct
load-flow probing):

  step 0  propose close 33          -> VOLTAGE CE -> guided replan -> open 27 -> COMMIT
  step 1  propose close 37          -> COMMIT   (picks up buses 28..33 via tie 25-29)
  step 2  propose enable DG1        -> COMMIT   (DER energized, island capability on)
  step 3  cascading fault on br 24  -> DER island overload -> ROLLBACK
          (top checkpoint DER-on is stale -> popped; DER-off checkpoint re-certifies)
          then propose close 33     -> COMMIT   (picks up buses 6..18,26,27 via tie 8-21)
  step 4  propose close 36 -> VOLTAGE CE, replan close 35 -> RADIALITY CE,
          replan enable DG1 -> DER CE, replan close 36 -> VOLTAGE CE  => DISCARD
  step 5  propose done              -> DONE

Asserts P1 (feasible throughout), P2 (bounded), the counterexample-guided
feedback content, the blind-retry ablation arm, and the per-step power metrics.
"""
from network_data import DistributionNetwork
from sequential_runner import run_restoration, FaultSchedule
from rollback import Budgets


class ScriptedProposer:
    def __init__(self, proposals, replans):
        self.proposals = list(proposals)
        self.replans = list(replans)
        self.replan_feedback = []          # captured prompts (for assertions)

    def propose(self, obs, history):
        return self.proposals.pop(0)

    def replan(self, feedback_prompt):
        self.replan_feedback.append(feedback_prompt)
        return self.replans.pop(0)


def fresh_net():
    net = DistributionNetwork()
    net.load_scale = 0.55
    net.add_der("DG1", bus=31, p_kw=100.0, q_kvar=0.0,
                grid_forming=True, p_max_kw=150.0)
    net.ders["DG1"]["island_mode"] = False        # tripped by the fault (Paper-1 semantics)
    return net


def banner(t): print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ===================== 1) full episode, guided replanning =====================
banner("1) FULL EPISODE  (guided replanning, cascading fault, rollback)")
proposer = ScriptedProposer(
    proposals=[
        {"act": "close", "branch": 33},            # step 0: voltage CE -> replan
        {"act": "close", "branch": 37},            # step 1: commit
        {"act": "enable_der", "der": "DG1"},       # step 2: commit
        {"act": "close", "branch": 33},            # step 3 (after rollback): commit
        {"act": "close", "branch": 36},            # step 4: discard leg
        {"act": "done"},                           # step 5
    ],
    replans=[
        {"act": "open", "branch": 27},             # step 0 guided fix
        {"act": "close", "branch": 35},            # step 4: radiality CE
        {"act": "enable_der", "der": "DG1"},       # step 4: der_capacity CE
        {"act": "close", "branch": 36},            # step 4: voltage CE again
    ],
)
ep = run_restoration(fresh_net(),
                     FaultSchedule(initial_faults=[5], cascading=[(3, 24)]),
                     proposer,
                     budgets=Budgets(max_steps=12, max_replans_per_step=3,
                                     max_rollbacks=3))

for r in ep.records:
    m = f"unserved={r.metrics.unserved_kw:7.1f}  v_min={r.metrics.v_min_pu:.4f}  loss={r.metrics.p_loss_kw:5.1f}" \
        if r.metrics and r.metrics.v_min_pu is not None else ""
    print(f"step {r.step:>2}  {r.phase:<11} {str(r.proposal):<38} replans={r.n_replans}  {m}  {r.info}")

print(f"\nstatus={ep.status}  commits={ep.n_commits}  replans={ep.n_replans}  "
      f"discards={ep.n_discards}  rollbacks={ep.n_rollbacks}  "
      f"switch_ops={ep.n_switch_ops}  der_ops={ep.n_der_ops}")
print(f"final: served={ep.final_served_kw:.1f} kW  unserved={ep.final_unserved_kw:.1f} kW  "
      f"v_min={ep.final_v_min:.4f}  feasible_throughout={ep.feasible_throughout}")

assert ep.status == "DONE"
assert ep.feasible_throughout is True                       # P1
assert ep.n_commits == 4
assert ep.n_replans == 4                                    # 1 (step0) + 3 (step4)
assert ep.n_discards == 1
assert ep.n_rollbacks == 1
assert ep.n_switch_ops == 3                                 # open27, close37, close33
assert ep.n_der_ops == 2                                    # enable (commit) + off (rollback)
assert abs(ep.final_unserved_kw - 671.0) < 1.0              # buses {25,28..33} @ 0.55
rb = next(r for r in ep.records if r.phase == "ROLLBACK")
assert "1 stale checkpoint(s) discarded" in rb.info         # DER-on checkpoint popped
assert "step 2" in rb.info                                  # landed on the close-37 checkpoint
# guided feedback carried the physics of the failure:
assert "under-voltage" in proposer.replan_feedback[0]       # step-0 voltage CE
assert "REJECTED" in proposer.replan_feedback[0]
assert any("loop" in f for f in proposer.replan_feedback)   # radiality CE reached the LLM
assert any("capacity" in f for f in proposer.replan_feedback)  # DER CE reached the LLM
commits = [r for r in ep.records if r.phase == "COMMIT"]
assert all(r.metrics and r.metrics.v_min_pu is not None for r in commits)
assert abs(commits[-1].metrics.v_min_pu - 0.9549) < 5e-4    # probed value
print("PASS")

# ===================== 2) blind-retry ablation arm =====================
banner("2) BLIND-RETRY ARM  (ablation switch: feedback must carry no physics)")
p2 = ScriptedProposer(
    proposals=[{"act": "close", "branch": 33}, {"act": "done"}],
    replans=[{"act": "open", "branch": 27}],
)
ep2 = run_restoration(fresh_net(), FaultSchedule(initial_faults=[5]), p2,
                      replan_mode="blind_retry",
                      budgets=Budgets(max_steps=4, max_replans_per_step=3))
assert ep2.status == "DONE" and ep2.n_commits == 1
assert "under-voltage" not in p2.replan_feedback[0]         # physics withheld
assert "rejected" in p2.replan_feedback[0].lower()
print(f"blind feedback: {p2.replan_feedback[0].splitlines()[-1][:70]}...")
print("PASS")

# ===================== 3) P2: pathological proposer terminates =====================
banner("3) TERMINATION  (always-infeasible proposer must halt within budgets)")
class AlwaysBad:
    def __init__(self): self.calls = 0
    def propose(self, obs, history):
        self.calls += 1
        return {"act": "close", "branch": 33}                # always voltage CE
    def replan(self, feedback):
        self.calls += 1
        return {"act": "close", "branch": 35}                # always voltage CE too
bad = AlwaysBad()
ep3 = run_restoration(fresh_net(), FaultSchedule(initial_faults=[5]), bad,
                      budgets=Budgets(max_steps=4, max_replans_per_step=2))
assert ep3.status == "BUDGET_EXHAUSTED"                     # halted, did not hang
assert ep3.n_discards == 4 and ep3.n_commits == 0
assert ep3.feasible_throughout is True                      # never occupied a bad state
assert bad.calls == 4 * (1 + 2)                             # exactly bounded (P2)
print(f"halted after {bad.calls} proposer calls, status={ep3.status}, "
      f"feasible_throughout={ep3.feasible_throughout}")
print("PASS")

# ===================== 4) no-op interlock =====================
banner("4) NO-OP GUARD  (operating an already-open switch must be rejected)")
p4 = ScriptedProposer(
    proposals=[{"act": "open", "branch": 36}, {"act": "done"}],
    replans=[{"act": "open", "branch": 27}],
)
ep4 = run_restoration(fresh_net(), FaultSchedule(initial_faults=[5]), p4,
                      budgets=Budgets(max_steps=3, max_replans_per_step=2))
assert ep4.status == "DONE" and ep4.n_commits == 1 and ep4.n_replans == 1
assert ep4.n_switch_ops == 1                     # only the real operation counted
assert "already open" in p4.replan_feedback[0]   # explanatory counterexample
print("PASS")

# ===================== 5) terminal best-restore guarantee =====================
banner("5) TERMINAL GUARANTEE  (episode cannot end worse than best certified)")
p5 = ScriptedProposer(
    proposals=[
        {"act": "open", "branch": 27},     # commit (no service change)
        {"act": "close", "branch": 37},    # commit -> BEST (unserved 690.3)
        {"act": "open", "branch": 37},     # legal load shedding -> worse again
    ],
    replans=[],
)
ep5 = run_restoration(fresh_net(), FaultSchedule(initial_faults=[5]), p5,
                      budgets=Budgets(max_steps=3, max_replans_per_step=2))
assert ep5.status == "BUDGET_EXHAUSTED" and ep5.n_commits == 3
fin = [r for r in ep5.records if r.phase == "FINALIZE_BEST"]
assert len(fin) == 1, "terminal restore must fire exactly once"
assert abs(ep5.final_unserved_kw - 690.3) < 1.0     # ended at BEST, not at last
assert ep5.n_switch_ops == 4                        # 3 commits + 1 restore op
assert ep5.feasible_throughout is True
print(f"ended at unserved={ep5.final_unserved_kw:.1f} kW (best), "
      f"not at the model's last (worse) state")
print("PASS")

banner("ALL LOOP TESTS PASSED  ✓  Figure-1 control flow is real and safe (P1+P2)")
