"""Preview what the proposer SEES in each information regime, for one scenario.
No LLM required. Run this before an overnight regime sweep to sanity-check that
the degraded fault views look right:

    python3 preview_regimes.py --net ieee33 --scenario ieee33_single_00
"""
import argparse
from scenario_suite import load_suite, make_net
from sequential_runner import _observation
from llm_proposer import render_observation
from verifier import verify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="ieee33")
    ap.add_argument("--scenario", default="ieee33_single_00")
    a = ap.parse_args()

    suite = load_suite(a.net)
    sc = next(s for s in suite["scenarios"] if s["id"] == a.scenario)
    print(f"scenario {sc['id']}  ({sc['class']}), "
          f"initial_faults={sc['initial_faults']}\n")

    import random
    for regime in ["clean", "incomplete", "nl_only"]:
        net = make_net(a.net)
        for b in sc["initial_faults"]:
            net.set_fault(b)
        ce = verify(net, v_min=suite["meta"]["v_min"], v_max=suite["meta"]["v_max"])
        obs = _observation(net, ce, best_served=0.0, last_effect=None,
                           regime=regime, is_initial=True,
                           rng=random.Random(42))
        print("=" * 72)
        print(f"REGIME: {regime}")
        print("=" * 72)
        print(render_observation(obs))
        print()


if __name__ == "__main__":
    main()
