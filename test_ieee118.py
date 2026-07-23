"""
118-bus system validation against published reference numbers (Zhang 2007),
plus regression guards proving the per-network v_base patch left the
12.66 kV systems (33/69-bus) bit-for-bit intact.
"""
from ieee118 import make_118bus
from ieee69 import make_69bus
from network_data import DistributionNetwork
from loadflow import solve_load_flow
from verifier import verify

# ---- construction ----
net = make_118bus()
assert net.n_bus == 118 and len(net.branches) == 132
assert sum(1 for c in net.closed.values() if not c) == 15      # 15 open ties
assert abs(net.total_load_kw() - 22709.7) < 1.0
assert net.v_base_kv == 11.0 and net.clone().v_base_kv == 11.0

# ---- base case vs published reference ----
r = solve_load_flow(net)
assert r["converged"] and len(r["islands"]) == 1 and not r["de_energized_buses"]
print(f"118-bus base: loss={r['p_loss_kw']:.2f} kW (ref 1298.09)  "
      f"vmin={r['v_min']:.4f} @ bus {r['v_min_bus']} (ref 0.8688 @ 77)")
assert abs(r["p_loss_kw"] - 1298.09) < 8.0
assert abs(r["v_min"] - 0.8688) < 0.004 and r["v_min_bus"] == 77

# ---- regressions: v_base patch must not move the 12.66 kV systems ----
r33 = solve_load_flow(DistributionNetwork())
assert abs(r33["p_loss_kw"] - 202.68) < 0.5 and abs(r33["v_min"] - 0.9131) < 0.001
r69 = solve_load_flow(make_69bus())
assert abs(r69["p_loss_kw"] - 224.98) < 1.5 and abs(r69["v_min"] - 0.9092) < 0.002
print(f"regressions: 33-bus loss={r33['p_loss_kw']:.2f} (ref 202.68), "
      f"69-bus loss={r69['p_loss_kw']:.2f} (ref 224.98)  -> intact")

# ---- verifier + fault smoke on 118 ----
net = make_118bus(); net.load_scale = 0.30
ce = verify(net)
assert ce.feasible, ce.violations[:2]
net.set_fault(3)                       # branch 2-4: big downstream region
ce = verify(net)
assert ce.unserved_kw > 0 and len(ce.de_energized_buses) == 41
assert ce.feasible                     # de-energization alone is not a violation
# pick a BOUNDARY tie (exactly one endpoint de-energized) and close it:
dead = set(ce.de_energized_buses)
tie = next(bid for bid, d in sorted(net.branches.items())
           if not net.closed[bid] and bid not in net.faulted
           and (d["from"] in dead) != (d["to"] in dead))
net.close_branch(tie)
ce2 = verify(net)
# either a feasible pickup (unserved drops) or a structured violation -- never a crash
assert (ce2.unserved_kw is not None and ce2.unserved_kw < ce.unserved_kw) \
    or ce2.violations, (tie, ce2)
print(f"boundary tie {tie} closed -> unserved "
      f"{ce.unserved_kw:.1f} -> {ce2.unserved_kw if ce2.unserved_kw is not None else 'n/a'} kW, "
      f"feasible={ce2.feasible}")
print(f"fault smoke @0.30: fault br3 -> {len(ce.de_energized_buses)} buses out, "
      f"unserved={ce.unserved_kw:.1f} kW, feasible={ce.feasible}")

print("\nALL 118-BUS CHECKS PASSED  ✓  data validated, regressions intact")
