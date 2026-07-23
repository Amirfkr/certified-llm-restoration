"""
BIBC-BCBV direct load flow for radial distribution networks (Teng, 2003),
extended to multi-island operation with grid-forming DERs.

For every connected component of the switched network:
  - component containing the substation  -> solved with grid slack;
  - component containing a grid-forming DER -> solved as an intentional
    island with the DER bus as slack (largest unit if several; the rest
    inject PQ), and the DER loading is checked against its capacity;
  - component with no source -> de-energized.

B = BIBC @ I ;  dV = BCBV @ B  =>  dV = DLF @ I  (no Jacobian, radial-exact).
This solver + `check_constraints` form the deterministic Verifier of the
Propose-Verify-Repair loop.
"""

import numpy as np
from network_data import DistributionNetwork, V_BASE_KV, S_BASE_MVA


def _solve_component(net, root, comp, v_root=1.0, tol=1e-8, max_iter=100):
    """Solve one radial component rooted at `root`. Returns per-island dict."""
    z_base = (getattr(net, "v_base_kv", V_BASE_KV) ** 2) / S_BASE_MVA  # per-network
    # BFS inside the component
    adj = {}
    for bid, d in net.branches.items():
        if net.closed[bid] and d["from"] in comp and d["to"] in comp:
            adj.setdefault(d["from"], []).append((d["to"], bid))
            adj.setdefault(d["to"], []).append((d["from"], bid))
    visited, parent, order, queue = {root}, {}, [], [root]
    while queue:
        u = queue.pop(0)
        for v, bid in adj.get(u, []):
            if v not in visited:
                visited.add(v)
                parent[v] = (u, bid)
                order.append(v)
                queue.append(v)

    # loop check inside the island
    tree_ids = {bid for (_, bid) in parent.values()}
    for bid, d in net.branches.items():
        if net.closed[bid] and bid not in tree_ids \
                and d["from"] in visited and d["to"] in visited:
            return {"ok": False,
                    "error": f"Topology contains a loop (island rooted at bus {root}); "
                             f"BIBC-BCBV requires a radial network."}

    # PQ injections of non-root DERs inside this island
    inj = {}
    pq_der_names = []
    for name, g in net.ders.items():
        if g["bus"] in visited and g["bus"] != root:
            inj[g["bus"]] = inj.get(g["bus"], 0j) + \
                complex(g["p_kw"], g["q_kvar"]) / (S_BASE_MVA * 1000.0)
            pq_der_names.append(name)

    load_kw = sum(net.base_loads.get(b, (0, 0))[0] for b in visited
                  if b != net.slack) * net.load_scale

    m = len(order)
    if m == 0:  # single-bus island
        p_root = net.base_loads.get(root, (0, 0))[0] * net.load_scale \
            if root != net.slack else 0.0
        return {"ok": True, "root": root, "buses": sorted(visited),
                "v_pu": {root: v_root}, "branch_current_pu": {},
                "p_loss_kw": 0.0, "q_loss_kvar": 0.0, "iterations": 0,
                "served_kw": p_root, "p_root_kw": p_root,
                "pq_ders": pq_der_names}

    bus_idx = {b: i for i, b in enumerate(order)}
    br_idx = {parent[b][1]: bus_idx[b] for b in order}
    path = {root: []}
    for b in order:
        pb, bid = parent[b]
        path[b] = path[pb] + [bid]

    BIBC = np.zeros((m, m))
    BCBV = np.zeros((m, m), dtype=complex)
    for b in order:
        j = bus_idx[b]
        for bid in path[b]:
            k = br_idx[bid]
            BIBC[k, j] = 1.0
            br = net.branches[bid]
            BCBV[j, k] = complex(br["R"], br["X"]) / z_base
    DLF = BCBV @ BIBC

    S = np.array([net.bus_load_pu(b) - inj.get(b, 0j) for b in order])
    V = np.full(m, complex(v_root, 0.0))
    converged, iters = False, 0
    for iters in range(1, max_iter + 1):
        I = np.conj(S / V)
        V_new = v_root - DLF @ I
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            converged = True
            break
        V = V_new
    if not converged:
        return {"ok": False,
                "error": f"Load flow did not converge in island rooted at {root}."}

    I = np.conj(S / V)
    B = BIBC @ I
    R_pu = np.array([net.branches[bid]["R"] / z_base
                     for bid, _ in sorted(br_idx.items(), key=lambda x: x[1])])
    X_pu = np.array([net.branches[bid]["X"] / z_base
                     for bid, _ in sorted(br_idx.items(), key=lambda x: x[1])])
    # reorder B to match sorted br_idx rows
    orderd = sorted(br_idx.items(), key=lambda x: x[1])
    Bo = np.array([B[k] for _, k in orderd])
    p_loss = float(np.sum(np.abs(Bo) ** 2 * R_pu) * S_BASE_MVA * 1000)
    q_loss = float(np.sum(np.abs(Bo) ** 2 * X_pu) * S_BASE_MVA * 1000)

    v_pu = {root: v_root}
    v_pu.update({b: float(np.abs(V[bus_idx[b]])) for b in order})
    branch_i = {bid: float(np.abs(B[k])) for bid, k in br_idx.items()}
    # power supplied by the root = component net load + losses
    p_net_load = float(np.sum(S.real)) * S_BASE_MVA * 1000
    p_root_kw = p_net_load + p_loss

    return {"ok": True, "root": root, "buses": sorted(visited),
            "v_pu": v_pu, "branch_current_pu": branch_i,
            "p_loss_kw": p_loss, "q_loss_kvar": q_loss,
            "iterations": iters, "served_kw": load_kw,
            "p_root_kw": p_root_kw, "pq_ders": pq_der_names}


def solve_load_flow(net: DistributionNetwork, v_slack=1.0,
                    tol=1e-8, max_iter=100):
    """Multi-island BIBC-BCBV load flow over the current switch states."""
    islands, der_overloads, errors = [], [], []
    v_pu, branch_i = {}, {}
    p_loss = q_loss = served = 0.0
    iters = 0
    energized = set()

    for comp in net.components():
        if net.slack in comp:
            root, rtype, cap, root_der = net.slack, "grid", None, None
        else:
            gf = [(n, g) for n, g in net.ders.items()
                  if g["grid_forming"] and g.get("island_mode", True)
                  and g["bus"] in comp]
            if not gf:
                continue  # de-energized island
            root_der, g = max(gf, key=lambda x: x[1]["p_max_kw"])
            root, rtype, cap = g["bus"], "der", g["p_max_kw"]

        r = _solve_component(net, root, comp, v_root=v_slack,
                             tol=tol, max_iter=max_iter)
        if not r["ok"]:
            errors.append(r["error"])
            continue
        energized.update(r["buses"])
        v_pu.update(r["v_pu"])
        branch_i.update(r["branch_current_pu"])
        p_loss += r["p_loss_kw"]
        q_loss += r["q_loss_kvar"]
        served += r["served_kw"]
        iters = max(iters, r["iterations"])
        meta = {"root_bus": root, "type": rtype, "buses": r["buses"],
                "load_kw": r["served_kw"], "p_root_kw": r["p_root_kw"],
                "pq_ders": r["pq_ders"]}
        if rtype == "der":
            meta.update({"der": root_der, "p_max_kw": cap})
            if r["p_root_kw"] > cap + 1e-6:
                der_overloads.append(
                    f"DER: grid-forming unit '{root_der}' at bus {root} must "
                    f"supply {r['p_root_kw']:.1f} kW > capacity {cap:.0f} kW.")
        islands.append(meta)

    if errors:
        return {"converged": False, "error": errors[0], "errors": errors,
                "islands": islands,
                "energized_buses": sorted(energized)}

    de_energized = sorted(set(range(1, net.n_bus + 1)) - energized)
    vmin_bus = min(v_pu, key=v_pu.get) if v_pu else None
    return {
        "converged": True,
        "iterations": iters,
        "v_pu": v_pu,
        "v_min": v_pu[vmin_bus] if vmin_bus else None,
        "v_min_bus": vmin_bus,
        "p_loss_kw": p_loss,
        "q_loss_kvar": q_loss,
        "branch_current_pu": branch_i,
        "islands": islands,
        "der_overloads": der_overloads,
        "energized_buses": sorted(energized),
        "de_energized_buses": de_energized,
        "served_load_kw": served,
        "unserved_load_kw": net.total_load_kw() - served,
    }


def check_constraints(net: DistributionNetwork, result,
                      v_min=0.95, v_max=1.05, i_max_pu=None,
                      require_full_service=False):
    """Deterministic verifier of the Propose-Verify-Repair loop.

    Returns (ok, violations). Violation strings are the structured feedback
    sent back to the LLM planner agent. Unserved load is a *soft* objective
    (reported in the result) unless require_full_service=True.
    """
    violations = []

    if not result.get("converged", False):
        violations.append("LOADFLOW: " + result.get("error", "did not converge"))
        return False, violations

    for bus, v in result["v_pu"].items():
        if v < v_min:
            violations.append(f"VOLTAGE: bus {bus} at {v:.4f} pu < {v_min} pu limit.")
        elif v > v_max:
            violations.append(f"VOLTAGE: bus {bus} at {v:.4f} pu > {v_max} pu limit.")

    if i_max_pu is not None:
        for bid, i in result["branch_current_pu"].items():
            if i > i_max_pu:
                violations.append(
                    f"THERMAL: branch {bid} current {i:.4f} pu > {i_max_pu} pu.")

    violations.extend(result.get("der_overloads", []))

    if require_full_service and result["de_energized_buses"]:
        violations.append(
            f"SERVICE: buses {result['de_energized_buses']} remain de-energized.")

    return len(violations) == 0, violations
