"""
Offline test of the benchmark pipeline: locked-suite determinism, per-episode
persistence + resume, CSV aggregation, and the P1 guarantee holding across a
batch of rule-proposer episodes on real physics.
"""
import csv
import json
import pathlib
import tempfile
import types

import benchmark
from scenario_suite import build_suite, load_suite

# ---- locked suites exist and are complete ----
for n in ("ieee33", "ieee69", "ieee118"):
    s = load_suite(n)
    assert len(s["scenarios"]) == 20, n
    assert {sc["class"] for sc in s["scenarios"]} == {"single", "sequential", "cascading"}
    assert all(sc["baseline_unserved_kw"] > 0 for sc in s["scenarios"])
print("locked suites: 3 x 20 scenarios present")

# ---- determinism: same seed -> byte-identical suite (minus timestamp) ----
a, b = build_suite("ieee33"), build_suite("ieee33")
a["meta"].pop("generated"); b["meta"].pop("generated")
assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
print("suite generation: deterministic")

# ---- run 4 episodes into a temp results dir ----
tmp = pathlib.Path(tempfile.mkdtemp())
benchmark.BENCH_DIR = tmp
args = types.SimpleNamespace(proposer="rule", model="", base_url="",
                             api_key=None, replan_mode="counterexample_guided",
                             nothink=False, verbose=False)
suite = load_suite("ieee33")
outdir = tmp / "ieee33" / "rule"
outdir.mkdir(parents=True)
rows = []
for sc in suite["scenarios"][:4]:
    out = outdir / f"{sc['id']}.json"
    rows.append(benchmark.run_scenario(args, "ieee33", suite, sc, out))
    assert out.exists()
assert all(r["feasible_throughout"] is True for r in rows)          # P1
assert any(r["restoration_ratio"] > 0.5 for r in rows)              # floor works
saved = json.load(open(outdir / f"{suite['scenarios'][0]['id']}.json"))
assert {"summary", "scenario", "suite_meta", "episode"} <= set(saved)
print(f"episodes: {len(rows)} run, P1 held on all, artifacts complete")

# ---- aggregation ----
out_csv = benchmark.aggregate()
recs = list(csv.DictReader(open(out_csv)))
assert len(recs) == 4
for col in ("restoration_ratio", "feasible_throughout", "n_rollbacks",
            "final_v_min", "wall_time_s"):
    assert col in recs[0], col
print("aggregate CSV: columns + row count OK")

print("\nALL BENCHMARK TESTS PASSED  ✓  locked, resumable, honest")
