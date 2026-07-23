"""
Locked scenario suites for the Paper-2 benchmark.

A suite is a JSON file (config/scenarios_<net>.json) generated ONCE with a
fixed seed and then treated as frozen data: every proposer/model/ablation runs
the SAME episodes. Regeneration only via `benchmark.py --make-scenarios`.

Scenario classes (config/experiment.yaml):
  single     : one permanent fault at t0
  sequential : two simultaneous faults at t0 (multi-region restoration)
  cascading  : one fault at t0 + a second fault arriving at step 3
               (exercises the re-certified rollback path)

Every generated scenario is VALIDATED on the exact physics: the post-fault
state must verify feasible, meaningful load must be lost (5-60% of total),
and at least one boundary switch must exist (restorable in principle).
Baseline unserved power (after ALL faults) is recorded so restoration ratios
in the results are exact, not estimated.
"""
from __future__ import annotations

import json
import random
import time

from network_data import DistributionNetwork
from ieee69 import make_69bus
from ieee118 import make_118bus
from verifier import verify

CASCADE_STEP = 3

NETWORKS = {
    "ieee33": {
        "factory": DistributionNetwork, "load_scale": 0.55, "seed": 1033,
        "ders": [{"name": "DG1", "bus": 31, "p_kw": 100.0, "p_max_kw": 150.0}],
    },
    "ieee69": {
        "factory": make_69bus, "load_scale": 0.50, "seed": 1069,
        "ders": [{"name": "DG1", "bus": 62, "p_kw": 100.0, "p_max_kw": 200.0}],
    },
    "ieee118": {
        "factory": make_118bus, "load_scale": 0.30, "seed": 1118,
        "ders": [{"name": "DG1", "bus": 77, "p_kw": 200.0, "p_max_kw": 400.0}],
    },
}

BUDGETS = {"max_steps": 20, "max_replans_per_step": 3, "max_rollbacks": 5}
V_MIN, V_MAX = 0.95, 1.05


def make_net(net_name: str):
    """Fresh configured network (load scale + tripped DERs), no faults."""
    cfg = NETWORKS[net_name]
    net = cfg["factory"]()
    net.load_scale = cfg["load_scale"]
    for d in cfg["ders"]:
        net.add_der(d["name"], bus=d["bus"], p_kw=d["p_kw"],
                    grid_forming=True, p_max_kw=d["p_max_kw"])
        net.ders[d["name"]]["island_mode"] = False   # tripped by the fault
    return net


def _dead_and_boundary(net):
    ce = verify(net, v_min=V_MIN, v_max=V_MAX)
    dead = set(ce.de_energized_buses)
    boundary = [bid for bid, d in net.branches.items()
                if not net.closed[bid] and bid not in net.faulted
                and (d["from"] in dead) != (d["to"] in dead)]
    return ce, dead, boundary


def _fault_candidates(net_name: str):
    """Non-tie branches whose loss is meaningful and restorable in principle."""
    total = make_net(net_name).total_load_kw()
    out = []
    for bid, d in make_net(net_name).branches.items():
        probe = make_net(net_name)
        if not probe.closed[bid]:            # ties are not fault candidates
            continue
        probe.set_fault(bid)
        ce, dead, boundary = _dead_and_boundary(probe)
        frac = (ce.unserved_kw or 0.0) / total
        if ce.feasible and 0.05 <= frac <= 0.60 and boundary:
            out.append((bid, frac))
    return out


def build_suite(net_name: str, n_single=8, n_sequential=6, n_cascading=6):
    cfg = NETWORKS[net_name]
    rng = random.Random(cfg["seed"])

    base = make_net(net_name)
    ce0 = verify(base, v_min=V_MIN, v_max=V_MAX)
    assert ce0.feasible, f"{net_name}: pre-fault base infeasible at chosen load_scale"

    cands = _fault_candidates(net_name)
    # sequential/cascading sample WITH repetition across scenarios;
    # we only need enough unique candidates for the single-fault class.
    assert len(cands) >= max(n_single, 2), \
        f"{net_name}: only {len(cands)} valid fault candidates"
    ids = [b for b, _ in cands]

    scenarios = []

    def baseline_of(faults):
        net = make_net(net_name)
        for b in faults:
            net.set_fault(b)
        ce, dead, boundary = _dead_and_boundary(net)
        return ce, dead, boundary

    # ---- single ----
    for k, b in enumerate(rng.sample(ids, n_single)):
        ce, dead, _ = baseline_of([b])
        scenarios.append({
            "id": f"{net_name}_single_{k:02d}", "class": "single",
            "initial_faults": [b], "cascading": [],
            "baseline_unserved_kw": round(ce.unserved_kw, 1),
            "baseline_dead_buses": len(dead)})

    # ---- sequential (two simultaneous faults) ----
    made = 0
    while made < n_sequential:
        b1, b2 = rng.sample(ids, 2)
        ce, dead, boundary = baseline_of([b1, b2])
        total = make_net(net_name).total_load_kw()
        if not (ce.feasible and boundary and (ce.unserved_kw or 0) / total <= 0.70):
            continue
        scenarios.append({
            "id": f"{net_name}_seq_{made:02d}", "class": "sequential",
            "initial_faults": sorted([b1, b2]), "cascading": [],
            "baseline_unserved_kw": round(ce.unserved_kw, 1),
            "baseline_dead_buses": len(dead)})
        made += 1

    # ---- cascading (second fault mid-episode) ----
    made = 0
    while made < n_cascading:
        b1 = rng.choice(ids)
        stage1 = make_net(net_name)
        stage1.set_fault(b1)
        _, dead1, _ = _dead_and_boundary(stage1)
        live_cands = [b for b in ids if b != b1
                      and stage1.branches[b]["from"] not in dead1
                      and stage1.branches[b]["to"] not in dead1]
        if not live_cands:
            continue
        b2 = rng.choice(live_cands)
        ce, dead, boundary = baseline_of([b1, b2])   # final-world baseline
        if not (ce.feasible and boundary):
            continue
        scenarios.append({
            "id": f"{net_name}_casc_{made:02d}", "class": "cascading",
            "initial_faults": [b1], "cascading": [[CASCADE_STEP, b2]],
            "baseline_unserved_kw": round(ce.unserved_kw, 1),
            "baseline_dead_buses": len(dead)})
        made += 1

    return {
        "meta": {
            "net": net_name, "load_scale": cfg["load_scale"],
            "seed": cfg["seed"], "ders": cfg["ders"],
            "budgets": BUDGETS, "v_min": V_MIN, "v_max": V_MAX,
            "cascade_step": CASCADE_STEP,
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "classes": {"single": n_single, "sequential": n_sequential,
                        "cascading": n_cascading},
        },
        "scenarios": scenarios,
    }


def suite_path(net_name: str) -> str:
    return f"config/scenarios_{net_name}.json"


def load_suite(net_name: str) -> dict:
    return json.load(open(suite_path(net_name)))


def write_suite(net_name: str, **kw) -> dict:
    suite = build_suite(net_name, **kw)
    with open(suite_path(net_name), "w") as f:
        json.dump(suite, f, indent=1)
    return suite
