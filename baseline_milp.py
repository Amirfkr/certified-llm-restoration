"""
import logging; logging.getLogger("pyomo").setLevel(logging.ERROR)
MILP restoration baseline: maximize restored load, then minimize switching.

Model (standard in the restoration literature):
  - binary y_b   : branch closed;  faulted branches fixed open
  - binary e_i   : bus energized (energized bus serves its full load)
  - binary root_g: grid-forming DER g operates as the slack of its own island
  - z_b = y_b AND e_i AND e_j : branch electrically active (linearized)
  - spanning-forest radiality:  sum(z) = sum(e) - 1 - sum(root_g), plus a
    single-commodity connectivity flow from the substation and active roots
  - LinDistFlow voltages (v = |V|^2), big-M deactivated on inactive branches
  - GF DERs dispatchable in [0, Pmax]; PQ DERs inject fixed power when energized

IMPORTANT: LinDistFlow is an approximation, so every MILP solution is
re-verified with the exact BIBC-BCBV solver + the same check_constraints
used by the LLM agents. Reported feasibility is ALWAYS the exact one.
"""

import pyomo.environ as pyo
from network_data import S_BASE_MVA, V_BASE_KV
from loadflow import solve_load_flow, check_constraints


def _milp_once(net, v_min_milp, v_min_exact, v_max=1.05, w=None,
               eps_switch=0.5, time_limit=60, nogood_cuts=()):
    z_base = (getattr(net, "v_base_kv", V_BASE_KV) ** 2) / S_BASE_MVA
    base = S_BASE_MVA * 1000.0                      # kW per pu
    buses = list(range(1, net.n_bus + 1))
    brs = {bid: (d["from"], d["to"],
                 d["R"] / z_base, d["X"] / z_base)
           for bid, d in net.branches.items()}
    y0 = {bid: (1 if net.closed[bid] else 0) for bid in brs}
    switchable = [b for b in brs if b not in net.faulted]
    pL = {i: net.base_loads.get(i, (0, 0))[0] * net.load_scale / base
          for i in buses}
    qL = {i: net.base_loads.get(i, (0, 0))[1] * net.load_scale / base
          for i in buses}
    gf = {n: g for n, g in net.ders.items() if g["grid_forming"]}
    pq = {n: g for n, g in net.ders.items() if not g["grid_forming"]}
    pqp = {}
    pqq = {}
    for g in pq.values():
        pqp[g["bus"]] = pqp.get(g["bus"], 0) + g["p_kw"] / base
        pqq[g["bus"]] = pqq.get(g["bus"], 0) + g["q_kvar"] / base
    w = w or {i: 1.0 for i in buses}
    n = len(buses)
    Mp = 1.3 * (sum(pL.values()) + sum(d["p_max_kw"] for d in gf.values()) / base) + 0.001
    Mv, Mf = 0.65, float(n)

    m = pyo.ConcreteModel()
    m.y = pyo.Var(brs.keys(), domain=pyo.Binary)
    m.e = pyo.Var(buses, domain=pyo.Binary)
    m.z = pyo.Var(brs.keys(), domain=pyo.Binary)
    m.root = pyo.Var(gf.keys(), domain=pyo.Binary)
    m.P = pyo.Var(brs.keys(), bounds=(-Mp, Mp))
    m.Q = pyo.Var(brs.keys(), bounds=(-Mp, Mp))
    m.F = pyo.Var(brs.keys(), bounds=(-Mf, Mf))
    m.v = pyo.Var(buses, bounds=(0.6, v_max ** 2))
    m.gp = pyo.Var(gf.keys(), bounds=(0, None))
    m.gq = pyo.Var(gf.keys(), bounds=(0, None))
    m.sp = pyo.Var(bounds=(-10, 10))          # substation P
    m.sq = pyo.Var(bounds=(-10, 10))
    m.sf = pyo.Var(bounds=(0, Mf))            # substation connectivity flow
    m.gfl = pyo.Var(gf.keys(), bounds=(0, Mf))
    m.sw = pyo.Var(switchable, bounds=(0, 1))

    c = m.c = pyo.ConstraintList()
    for bid in brs:                                   # fixed / z-linearization
        if bid in net.faulted:
            c.add(m.y[bid] == 0)
        f, t, _, _ = brs[bid]
        c.add(m.z[bid] <= m.y[bid])
        c.add(m.z[bid] <= m.e[f])
        c.add(m.z[bid] <= m.e[t])
        c.add(m.z[bid] >= m.y[bid] + m.e[f] + m.e[t] - 2)
        # physical coupling: a CLOSED branch cannot separate energization
        # states (a live conductor energizes whatever it touches). Load
        # shedding therefore requires OPENING the boundary switch - matching
        # the exact solver and the agent's action semantics.
        c.add(m.e[f] >= m.e[t] + m.y[bid] - 1)
        c.add(m.e[t] >= m.e[f] + m.y[bid] - 1)
    for i in buses:                       # degree cut: live bus needs a live edge
        if i != net.slack:
            inc = [b for b, (f, t, _, _) in brs.items() if i in (f, t)]
            rt = sum(m.root[g] for g, d in gf.items() if d["bus"] == i)
            c.add(sum(m.z[b] for b in inc) + rt >= m.e[i])
    c.add(m.e[net.slack] == 1)
    c.add(m.v[net.slack] == 1.0)

    for g, d in gf.items():                           # GF DER roots
        b = d["bus"]
        c.add(m.root[g] <= m.e[b])
        c.add(m.v[b] >= 1.0 - Mv * (1 - m.root[g]))
        c.add(m.v[b] <= 1.0 + Mv * (1 - m.root[g]))
        c.add(m.gp[g] <= 0.99 * d["p_max_kw"] / base * m.e[b])
        # 1% headroom reserves for the real losses LinDistFlow neglects,
        # preventing boundary-capacity islands that the exact verifier
        # would reject by a few kW
        # P-only DG capability (convention used throughout this study and
        # common in the restoration literature): the grid-forming unit is an
        # ideal voltage source limited by ACTIVE power; reactive support is
        # assumed adequate. Kept symmetric with the exact verifier and the
        # agent. Q-capability curves are listed as future work.
        c.add(m.gq[g] <= Mp * m.e[b])
        c.add(m.gfl[g] <= Mf * m.root[g])

    # radiality: spanning forest
    c.add(sum(m.z[b] for b in brs)
          == sum(m.e[i] for i in buses) - 1 - sum(m.root[g] for g in gf))

    inc_in = {i: [] for i in buses}
    inc_out = {i: [] for i in buses}
    for bid, (f, t, _, _) in brs.items():
        inc_out[f].append(bid)
        inc_in[t].append(bid)

    for i in buses:                                   # balances
        gp_i = sum(m.gp[g] for g, d in gf.items() if d["bus"] == i)
        gq_i = sum(m.gq[g] for g, d in gf.items() if d["bus"] == i)
        fl_i = sum(m.gfl[g] for g, d in gf.items() if d["bus"] == i)
        sp_i = m.sp if i == net.slack else 0
        sq_i = m.sq if i == net.slack else 0
        sf_i = m.sf if i == net.slack else 0
        c.add(sum(m.P[b] for b in inc_in[i]) - sum(m.P[b] for b in inc_out[i])
              + sp_i + gp_i + pqp.get(i, 0) * m.e[i] == pL[i] * m.e[i])
        c.add(sum(m.Q[b] for b in inc_in[i]) - sum(m.Q[b] for b in inc_out[i])
              + sq_i + gq_i + pqq.get(i, 0) * m.e[i] == qL[i] * m.e[i])
        c.add(sum(m.F[b] for b in inc_in[i]) - sum(m.F[b] for b in inc_out[i])
              + sf_i + fl_i == m.e[i])

    for bid, (f, t, r, x) in brs.items():             # branch activation
        for var in (m.P, m.Q):
            c.add(var[bid] <= Mp * m.z[bid])
            c.add(var[bid] >= -Mp * m.z[bid])
        c.add(m.F[bid] <= Mf * m.z[bid])
        c.add(m.F[bid] >= -Mf * m.z[bid])
        c.add(m.v[t] - m.v[f] + 2 * (r * m.P[bid] + x * m.Q[bid])
              <= Mv * (1 - m.z[bid]))
        c.add(m.v[t] - m.v[f] + 2 * (r * m.P[bid] + x * m.Q[bid])
              >= -Mv * (1 - m.z[bid]))

    for i in buses:                                   # voltage floor if live
        c.add(m.v[i] >= (v_min_milp ** 2) * m.e[i])

    for b in switchable:                              # switching count
        c.add(m.sw[b] >= m.y[b] - y0[b])
        c.add(m.sw[b] >= y0[b] - m.y[b])

    for cut in nogood_cuts:               # exclude exactly-infeasible configs
        c.add(sum(1 - m.y[b] for b in switchable if cut[b] == 1)
              + sum(m.y[b] for b in switchable if cut[b] == 0) >= 1)

    m.obj = pyo.Objective(
        expr=sum(w[i] * pL[i] * base * m.e[i] for i in buses)
        - eps_switch * sum(m.sw[b] for b in switchable)
        - eps_switch * sum(m.root[g] for g in gf),
        sense=pyo.maximize)

    opt = pyo.SolverFactory("appsi_highs")
    opt.config.time_limit = time_limit
    try:
        opt.highs_options = {"time_limit": float(time_limit),
                             "mip_rel_gap": 0.01,
                             "threads": 1,          # deterministic B&B order
                             "random_seed": 0}
    except Exception:
        pass
    try:
        res = opt.solve(m)   # loads the incumbent (warns if suboptimal)
    except Exception as e:   # infeasible or no incumbent within the limit
        return {"method": "MILP", "solver_status": f"no-incumbent ({e})",
                "ops": [], "n_ops": 0, "exact_feasible": False,
                "exact_violations": ["MILP: no incumbent within time limit"],
                "exact_served_kw": 0.0, "exact_unserved_kw": None,
                "exact_v_min": None, "net": net}

    # ---- decode + EXACT re-verification ------------------------------
    ops = []
    net2 = net.clone()
    for b in switchable:
        yb = round(pyo.value(m.y[b]))
        if yb != y0[b]:
            ops.append({"branch": b, "action": "close" if yb else "open"})
            (net2.close_branch if yb else net2.open_branch)(b)
    for g in gf:                        # islanding decisions -> counted ops
        want = bool(round(pyo.value(m.root[g])))
        net2.ders[g]["island_mode"] = want   # keep exact model consistent
        if want and not bool(net.ders[g].get("island_mode", True)):
            ops.append({"der": g, "action": "island_on"})
    r_exact = solve_load_flow(net2)
    ok, viol = check_constraints(net2, r_exact, v_min=v_min_exact, v_max=v_max)
    return {
        "method": "MILP",
        "solver_status": str(getattr(getattr(res, "solver", res), "termination_condition", "ok")),
        "ops": ops, "n_ops": len(ops),
        "milp_served_kw": round(sum(w[i] * pL[i] * base
                                    * round(pyo.value(m.e[i]))
                                    for i in buses), 1),
        "exact_feasible": ok, "exact_violations": viol,
        "exact_served_kw": round(r_exact.get("served_load_kw", 0), 1),
        "exact_unserved_kw": round(r_exact.get("unserved_load_kw", 0), 1),
        "exact_v_min": round(r_exact["v_min"], 4)
        if r_exact.get("converged") else None,
        "net": net2,
        "y_config": {b: round(pyo.value(m.y[b])) for b in switchable},
    }


def solve_milp_restoration(net, v_min=0.95, v_max=1.05, w=None,
                           eps_switch=0.5, time_limit=25,
                           v_margin=0.005, max_cuts=8):
    """MILP + exact-verification loop with lazy no-good cuts.

    LinDistFlow is optimistic (it neglects losses and deep-drop
    nonlinearity), so each MILP incumbent is re-checked by the exact
    BIBC-BCBV verifier at the true v_min. If it fails, that exact-infeasible
    switch configuration is excluded via a no-good cut and the MILP is
    re-solved. Finite configuration space -> terminates; every returned
    "feasible" is certified by the same exact verifier the agents use.
    """
    cuts, last = [], None
    for it in range(max_cuts + 1):
        last = _milp_once(net, v_min + v_margin, v_min, v_max=v_max, w=w,
                          eps_switch=eps_switch, time_limit=time_limit,
                          nogood_cuts=cuts)
        last["cut_iterations"] = it
        if last["exact_feasible"] or "y_config" not in last:
            return last
        cuts.append(last["y_config"])
    return last
