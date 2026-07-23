"""
Scenario generator: injects a fault and produces the *information* the agents
will see, under three regimes:

  clean       - alarms explicitly identify the faulted branch (classical
                assumption; MILP baseline also solvable here);
  incomplete  - only an upstream lockout + loss-of-voltage alarms from a
                random subset of de-energized buses (fault section ambiguous);
  nl_only     - a natural-language crew field report, no structured alarm
                with the branch id (classical methods inapplicable).

Ground truth is kept under 'truth' for evaluation only - never shown to agents.
"""

import random
from loadflow import solve_load_flow

CREW_TEMPLATES = [
    "Crew {c}: pole down between bus {f} and bus {t}, conductor on the "
    "ground. Line is dead downstream. Estimated repair time {h} hours.",
    "Crew {c}: found a blown expulsion fuse and burn marks on the span "
    "connecting bus {f} to bus {t} after the storm; do not re-energize.",
    "Crew {c}: tree fell on the overhead section from bus {f} towards bus "
    "{t}; visible conductor damage, crew starting repairs, ETA {h} h.",
]


def make_scenario(net, fault_branch=None, load_scale=1.0,
                  regime="clean", seed=0, alarm_coverage=0.6):
    rng = random.Random(seed)
    switchable = [bid for bid in net.branches if bid not in net.faulted]
    if fault_branch is None:
        # pick a normally-closed branch so the fault actually interrupts load
        closed = [b for b in switchable if net.closed[b]]
        fault_branch = rng.choice(closed)

    net.load_scale = load_scale
    d = net.branches[fault_branch]
    f, t = d["from"], d["to"]
    net.set_fault(fault_branch)
    for g in net.ders.values():          # fault trips grid-forming units:
        if g["grid_forming"]:            # islanding must be re-enabled as an
            g["island_mode"] = False     # explicit restoration action
    r = solve_load_flow(net)
    dead = r.get("de_energized_buses", [])

    alarms, reports = [], []
    if regime == "clean":
        alarms.append(f"PROTECTION: permanent fault located on branch "
                      f"{fault_branch} (bus {f} - bus {t}); breaker LOCKOUT.")
        alarms += [f"SCADA: loss of voltage at bus {b}." for b in dead]
    elif regime == "incomplete":
        alarms.append(f"PROTECTION: upstream recloser of the feeder section "
                      f"beyond bus {f} went to LOCKOUT after 3 reclose attempts.")
        reporting = sorted(rng.sample(dead, max(1, int(alarm_coverage * len(dead))))) if dead else []
        alarms += [f"SCADA: loss of voltage at bus {b}." for b in reporting]
        alarms.append("NOTE: several RTUs in the affected area are not "
                      "reporting (communication loss).")
    elif regime == "nl_only":
        tpl = rng.choice(CREW_TEMPLATES)
        reports.append(tpl.format(c=rng.randint(1, 9), f=f, t=t,
                                  h=rng.choice([2, 4, 6, 8])))
    else:
        raise ValueError(f"unknown regime '{regime}'")

    return {
        "regime": regime,
        "alarms": alarms,
        "crew_reports": reports,
        "truth": {  # evaluation only - hidden from agents
            "fault_branch": fault_branch,
            "fault_terminals": [f, t],
            "de_energized_buses": dead,
            "interrupted_load_kw": round(r.get("unserved_load_kw", 0.0), 1),
            "load_scale": load_scale,
        },
    }


def sample_batch(net_factory, n, regimes=("clean", "incomplete", "nl_only"),
                 load_levels=(0.6, 0.8, 1.0), seed0=1000):
    """Yield n reproducible scenarios over fresh network copies."""
    out = []
    for i in range(n):
        rng = random.Random(seed0 + i)
        net = net_factory()
        sc = make_scenario(net,
                           load_scale=rng.choice(load_levels),
                           regime=rng.choice(regimes),
                           seed=seed0 + i)
        out.append((net, sc))
    return out
