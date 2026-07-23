"""
Smoke test for the Paper-2 core (verifier counterexample + checkpoint/rollback),
running on the Paper-1 IEEE 33-bus network. Proves the new machinery works
end-to-end on the real physics before wiring the LLM loop.
"""
from network_data import DistributionNetwork
from verifier import verify, ViolationKind
from rollback import CheckpointStack

def banner(t): print("\n" + "=" * 68 + f"\n{t}\n" + "=" * 68)

# ---------------------------------------------------------------- 1. voltage CE
banner("1) VOLTAGE counterexample  (33-bus base case, nominal load)")
net = DistributionNetwork()
ce = verify(net, v_min=0.95, v_max=1.05)
print(f"feasible={ce.feasible}  v_min={ce.v_min:.4f} pu  "
      f"served={ce.served_kw:.0f} kW  n_violations={len(ce.violations)}")
print("\n--- as_prompt_feedback() (this is what the LLM receives) ---")
print(ce.as_prompt_feedback()[:600])

# ---------------------------------------------------------------- 2. radiality CE
banner("2) RADIALITY counterexample  (close tie 33 -> creates a loop)")
net = DistributionNetwork()
net.close_branch(33)                       # 8-21 tie, all sectionalizers closed -> loop
ce = verify(net)
kinds = {v.kind for v in ce.violations}
print(f"feasible={ce.feasible}  kinds={[k.value for k in kinds]}")
print("\n--- as_prompt_feedback() ---")
print(ce.as_prompt_feedback())
assert not ce.feasible and ViolationKind.RADIALITY in kinds, "loop must be caught"

# ---------------------------------------------------------------- 3. feasible
banner("3) FEASIBLE case  (base topology, lighter load so voltages are in band)")
net = DistributionNetwork(); net.load_scale = 0.4
ce = verify(net, v_min=0.95, v_max=1.05)
print(f"feasible={ce.feasible}  v_min={ce.v_min:.4f} pu  served={ce.served_kw:.0f} kW")
print(ce.as_prompt_feedback())

# ---------------------------------------------------------------- 4. rollback
banner("4) CHECKPOINT / ROLLBACK  (P1: never occupy an infeasible state)")
net = DistributionNetwork(); net.load_scale = 0.4
stack = CheckpointStack()

ce = verify(net, v_min=0.95, v_max=1.05)
assert ce.feasible, "start state should be feasible for this demo"
cp = stack.commit(step=0, net=net, served_kw=ce.served_kw, note="initial feasible")
saved_closed = dict(net.closed)
print(f"committed checkpoint @ step 0  (served={cp.served_kw:.0f} kW, stack={len(stack)})")

# a BAD action: open three main branches -> big de-energization
for bid in (1, 5, 10):
    net.open_branch(bid)
ce_bad = verify(net, v_min=0.95, v_max=1.05, require_full_service=True)
print(f"after bad action: feasible={ce_bad.feasible}  "
      f"unserved={ce_bad.unserved_kw:.0f} kW  ({len(ce_bad.violations)} violations)")
assert not ce_bad.feasible, "bad action should be infeasible"

# ROLLBACK -> restore last feasible checkpoint
used = stack.restore_top_into(net)
ce_restored = verify(net, v_min=0.95, v_max=1.05)
print(f"rolled back to step {used.step}: feasible={ce_restored.feasible}  "
      f"served={ce_restored.served_kw:.0f} kW")
assert net.closed == saved_closed, "rollback must restore the exact switch state"
assert ce_restored.feasible, "restored state must be feasible again (P1)"

banner("ALL CHECKS PASSED  ✓  verifier + checkpoint/rollback work on the real network")
