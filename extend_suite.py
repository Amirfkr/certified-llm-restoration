"""Extend a locked scenario suite WITHOUT invalidating existing results.

The original suite is frozen: its scenarios keep their ids, their faults, and
their recorded baselines. This script appends additional scenarios drawn with
a derived seed, skipping any fault set already present, and continues the id
numbering. Because benchmark.py skips episodes whose result file exists, a
sweep after extension re-runs only the new scenarios.

    python3 extend_suite.py --net ieee33 --add-single 16 --add-seq 12 --add-casc 12
    caffeinate -i python3 benchmark.py --net ieee33 --model qwen3:4b

Writes config/scenarios_<net>.json in place (a .bak copy is kept).
"""
import argparse
import json
import random
import shutil

from scenario_suite import (NETWORKS, make_net, _fault_candidates,
                            _dead_and_boundary, V_MIN, V_MAX)
from verifier import verify


def _baseline_of(net_name, faults):
    net = make_net(net_name)
    for b in faults:
        net.set_fault(b)
    ce, dead, boundary = _dead_and_boundary(net)
    return ce, dead, boundary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True,
                    choices=["ieee33", "ieee69", "ieee118"])
    ap.add_argument("--add-single", type=int, default=16)
    ap.add_argument("--add-seq", type=int, default=12)
    ap.add_argument("--add-casc", type=int, default=12)
    ap.add_argument("--seed-offset", type=int, default=7,
                    help="derived seed = base seed + offset (recorded in meta)")
    a = ap.parse_args()

    path = f"config/scenarios_{a.net}.json"
    doc = json.load(open(path))
    old = doc["scenarios"]
    print(f"{a.net}: existing suite has {len(old)} scenarios")

    def _key(sc):
        return (tuple(sorted(sc["initial_faults"])),
                tuple(sorted(tuple(c) for c in sc.get("cascading", []))))

    seen = {_key(s) for s in old}
    counts = {}
    for s in old:
        counts[s["class"]] = counts.get(s["class"], 0) + 1

    cfg = NETWORKS[a.net]
    rng = random.Random(cfg["seed"] + a.seed_offset)
    ids = [b for b, _ in _fault_candidates(a.net)]

    new = []

    def add(cls, faults, cascading):
        key = (tuple(sorted(faults)),
               tuple(sorted(tuple(c) for c in cascading)))
        if key in seen:
            return False
        ce, dead, _ = _baseline_of(a.net, faults)
        if not ce.feasible or (ce.unserved_kw or 0) <= 0:
            return False                      # need a real outage to restore
        seen.add(key)
        k = counts.get(cls, 0)
        counts[cls] = k + 1
        new.append({
            "id": f"{a.net}_{ {'single':'single','sequential':'seq','cascading':'casc'}[cls] }_{k:02d}",
            "class": cls,
            "initial_faults": list(faults),
            "cascading": cascading,
            "baseline_unserved_kw": round(ce.unserved_kw, 1),
            "baseline_dead_buses": len(dead),
        })
        return True

    guard = 0
    while sum(1 for s in new if s["class"] == "single") < a.add_single and guard < 5000:
        guard += 1
        add("single", [rng.choice(ids)], [])
    guard = 0
    while sum(1 for s in new if s["class"] == "sequential") < a.add_seq and guard < 5000:
        guard += 1
        b1, b2 = rng.sample(ids, 2)
        add("sequential", [b1, b2], [])
    guard = 0
    while sum(1 for s in new if s["class"] == "cascading") < a.add_casc and guard < 5000:
        guard += 1
        b1, b2 = rng.sample(ids, 2)
        step = rng.choice([2, 3, 4])
        add("cascading", [b1], [[step, b2]])

    shutil.copy(path, path + ".bak")
    doc["scenarios"] = old + new
    doc["meta"]["extended"] = {
        "added": len(new),
        "seed_offset": a.seed_offset,
        "original_count": len(old),
    }
    doc["meta"]["classes"] = {
        c: sum(1 for s in doc["scenarios"] if s["class"] == c)
        for c in ("single", "sequential", "cascading")}
    json.dump(doc, open(path, "w"), indent=1)

    print(f"appended {len(new)} scenarios -> {len(doc['scenarios'])} total")
    print("class counts:", doc["meta"]["classes"])
    print(f"backup of the original at {path}.bak")
    print("\nnow run the sweep; existing episodes are skipped:")
    print(f"  caffeinate -i python3 benchmark.py --net {a.net} --model qwen3:4b")


if __name__ == "__main__":
    main()
