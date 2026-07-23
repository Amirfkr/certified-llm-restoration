"""Greedy rule-based baseline: iteratively close the single open branch that
most reduces unserved load while staying exactly feasible; stop when none."""
from loadflow import solve_load_flow, check_constraints


def solve_greedy_restoration(net0, v_min=0.95, v_max=1.05, max_ops=6):
    net = net0.clone()
    ops = []
    for _ in range(max_ops):
        r0 = solve_load_flow(net)
        best = None
        cands = [("branch", bid) for bid in net.branches
                 if not net.closed[bid] and bid not in net.faulted]
        cands += [("der", n) for n, g in net.ders.items()
                  if g["grid_forming"] and not g.get("island_mode", True)]
        for kind, key in cands:
            trial = net.clone()
            if kind == "branch":
                trial.close_branch(key)
            else:
                trial.ders[key]["island_mode"] = True
            r = solve_load_flow(trial)
            if not r.get("converged"):
                continue
            ok, _ = check_constraints(trial, r, v_min=v_min, v_max=v_max)
            if ok and r["unserved_load_kw"] < r0["unserved_load_kw"] - 1e-6:
                if best is None or r["unserved_load_kw"] < best[1]:
                    best = ((kind, key), r["unserved_load_kw"])
        if best is None:
            break
        (kind, key) = best[0]
        if kind == "branch":
            net.close_branch(key)
            ops.append({"branch": key, "action": "close"})
        else:
            net.ders[key]["island_mode"] = True
            ops.append({"der": key, "action": "island_on"})
    r = solve_load_flow(net)
    ok, viol = check_constraints(net, r, v_min=v_min, v_max=v_max)
    return {"method": "Greedy", "ops": ops, "n_ops": len(ops),
            "exact_feasible": ok, "exact_violations": viol,
            "exact_served_kw": round(r["served_load_kw"], 1),
            "exact_unserved_kw": round(r["unserved_load_kw"], 1),
            "exact_v_min": round(r["v_min"], 4) if r.get("converged") else None,
            "net": net}
