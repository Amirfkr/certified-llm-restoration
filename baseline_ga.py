"""GA baseline over switch-state genomes; fitness via the EXACT solver
(same verifier as the agents -> fair comparison, no approximation gap)."""
import random
from loadflow import solve_load_flow, check_constraints


def _fitness(net0, genome, sw_ids, gf_names, v_min, v_max):
    net = net0.clone()
    nb = len(sw_ids)
    for bid, bit in zip(sw_ids, genome[:nb]):
        net.closed[bid] = bool(bit)          # direct state (faults stay locked)
    for name, bit in zip(gf_names, genome[nb:]):
        net.ders[name]["island_mode"] = bool(bit)
    r = solve_load_flow(net)
    if not r.get("converged"):
        return -1e6, r, net
    ok, viol = check_constraints(net, r, v_min=v_min, v_max=v_max)
    ops = sum(1 for bid, bit in zip(sw_ids, genome[:nb])
              if bool(bit) != net0.closed[bid])         + sum(1 for name, bit in zip(gf_names, genome[nb:])
              if bool(bit) != bool(net0.ders[name].get("island_mode", True)))
    score = (r["served_load_kw"]
             - 300.0 * len(viol)             # gradient toward feasibility
             - 5000.0 * (1 if viol else 0)   # hard gap: any infeasible
             - 2.0 * ops)                    # solution loses to any feasible one
    return score, r, net


def solve_ga_restoration(net0, v_min=0.95, v_max=1.05, pop=30, gens=40,
                         seed=42, p_mut=None):
    rng = random.Random(seed)
    sw_ids = [b for b in net0.branches if b not in net0.faulted]
    gf_names = [n for n, g in net0.ders.items() if g["grid_forming"]]
    p_mut = p_mut or 1.0 / (len(sw_ids) + len(gf_names))
    base_g = [1 if net0.closed[b] else 0 for b in sw_ids]         + [1 if net0.ders[n].get("island_mode", True) else 0
           for n in gf_names]

    P = [list(base_g)]
    while len(P) < pop:
        g = list(base_g)
        for k in range(len(g)):
            if rng.random() < 0.08:
                g[k] ^= 1
        P.append(g)

    def score(g):
        return _fitness(net0, g, sw_ids, gf_names, v_min, v_max)[0]

    fits = [score(g) for g in P]
    for _ in range(gens):
        newP = [P[max(range(pop), key=lambda i: fits[i])]]     # elitism
        while len(newP) < pop:
            a, b = (max(rng.sample(range(pop), 3), key=lambda i: fits[i])
                    for _ in range(2))
            child = [P[a][k] if rng.random() < 0.5 else P[b][k]
                     for k in range(len(base_g))]
            for k in range(len(child)):
                if rng.random() < p_mut:
                    child[k] ^= 1
            newP.append(child)
        P = newP
        fits = [score(g) for g in P]

    best = P[max(range(pop), key=lambda i: fits[i])]
    _, r, net = _fitness(net0, best, sw_ids, gf_names, v_min, v_max)
    ok, viol = check_constraints(net, r, v_min=v_min, v_max=v_max)
    nb = len(sw_ids)
    ops = [{"branch": bid, "action": "close" if bit else "open"}
           for bid, bit in zip(sw_ids, best[:nb])
           if bool(bit) != net0.closed[bid]]         + [{"der": n, "action": "island_on" if bit else "island_off"}
           for n, bit in zip(gf_names, best[nb:])
           if bool(bit) != bool(net0.ders[n].get("island_mode", True))]
    return {"method": "GA", "ops": ops, "n_ops": len(ops),
            "exact_feasible": ok, "exact_violations": viol,
            "exact_served_kw": round(r["served_load_kw"], 1),
            "exact_unserved_kw": round(r["unserved_load_kw"], 1),
            "exact_v_min": round(r["v_min"], 4), "net": net}
