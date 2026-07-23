"""Run the single-shot optimization baselines (Greedy / GA / MILP) on the
frozen Paper-2 scenario suites, clean regime, with the SAME event protocol
as the framework: solve on the post-fault state; at each cascading arrival
the occupied configuration is re-verified exactly and the method re-solves
from its own occupied state. Every reported feasibility is the exact
BIBC-BCBV + check_constraints verdict (never the surrogate model's).

Outputs: results/baselines/<net>__<method>.csv  (+ per-episode JSON)
"""
import json, os, time, argparse
from scenario_suite import load_suite, make_net
from loadflow import solve_load_flow, check_constraints
from baseline_greedy import solve_greedy_restoration
from baseline_ga import solve_ga_restoration
from baseline_milp import solve_milp_restoration

V_MIN, V_MAX = 0.95, 1.05


def _exact(net):
    r = solve_load_flow(net)
    ok, viol = check_constraints(net, r, v_min=V_MIN, v_max=V_MAX)
    return r, ok, viol


def _solve(method, net, seed):
    if method == "greedy":
        return solve_greedy_restoration(net, v_min=V_MIN, v_max=V_MAX)
    if method == "ga":
        return solve_ga_restoration(net, v_min=V_MIN, v_max=V_MAX, seed=seed)
    if method == "milp":
        # LinDistFlow is optimistic on deep feeders; if the exact verifier
        # rejects the incumbent, tighten the modelled voltage floor and
        # re-solve so the baseline is exact-feasible (fair, not sabotaged).
        sol = None
        for vm in (0.005, 0.02, 0.04, 0.07):
            sol = solve_milp_restoration(net, v_min=V_MIN, v_max=V_MAX,
                                         v_margin=vm, max_cuts=8,
                                         time_limit=12)
            if sol.get("exact_feasible"):
                return sol
        return sol
    raise ValueError(method)


def run_episode(net_name, sc, method):
    t0 = time.time()
    net = make_net(net_name)
    for b in sc["initial_faults"]:
        net.set_fault(b)
    _, ok0, _ = _exact(net)                      # post-fault protection state
    feas_throughout = bool(ok0)
    n_ops = 0
    sol = _solve(method, net, seed=hash(sc["id"]) % 100000)
    n_ops += sol.get("n_ops", len(sol.get("ops", [])))
    if sol.get("exact_feasible"):
        net = sol["net"]                         # occupy only if certified
    # else: reject -> stay on the post-fault feasible state (no unsafe commit)

    for (_step, fb) in sorted(sc.get("cascading", [])):
        net.set_fault(fb)                        # exogenous arrival
        _, ok_ev, _ = _exact(net)                # occupied state re-verified
        feas_throughout &= bool(ok_ev)
        sol = _solve(method, net, seed=hash(sc["id"]) % 100000 + 1)
        n_ops += sol.get("n_ops", len(sol.get("ops", [])))
        if sol.get("exact_feasible"):
            net = sol["net"]                     # occupy only if certified

    r, ok_fin, viol = _exact(net)
    base = float(sc["baseline_unserved_kw"])
    final_unserved = float(r["unserved_load_kw"])
    restored = max(0.0, base - final_unserved)
    return {
        "net": net_name, "scenario_id": sc["id"], "class": sc["class"],
        "method": method, "feasible_throughout": feas_throughout,
        "exact_feasible_final": bool(ok_fin),
        "baseline_unserved_kw": base,
        "final_unserved_kw": round(final_unserved, 1),
        "restored_kw": round(restored, 1),
        "restoration_ratio": round(restored / base, 4) if base > 0 else 1.0,
        "final_v_min": round(r["v_min"], 4) if r.get("converged") else None,
        "n_ops": n_ops,
        "solver_status": sol.get("solver_status", ""),
        "cut_iterations": sol.get("cut_iterations", ""),
        "wall_time_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="all",
                    choices=["all", "ieee33", "ieee69", "ieee118"])
    ap.add_argument("--method", default="all",
                    choices=["all", "greedy", "ga", "milp"])
    a = ap.parse_args()
    nets = ["ieee33", "ieee69", "ieee118"] if a.net == "all" else [a.net]
    methods = ["greedy", "ga", "milp"] if a.method == "all" else [a.method]
    os.makedirs("results/baselines", exist_ok=True)

    for net_name in nets:
        suite = load_suite(net_name)
        for method in methods:
            rows, path = [], f"results/baselines/{net_name}__{method}.csv"
            for sc in suite["scenarios"]:
                row = run_episode(net_name, sc, method)
                rows.append(row)
                print(f"  {net_name:8s} {method:6s} {sc['id']:22s} "
                      f"ratio={row['restoration_ratio']:.2f} "
                      f"P1={row['feasible_throughout']} "
                      f"{row['wall_time_s']}s", flush=True)
            import csv
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            with open(path.replace(".csv", ".json"), "w") as f:
                json.dump(rows, f, indent=1)
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
