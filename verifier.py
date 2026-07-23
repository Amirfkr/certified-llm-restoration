"""
Verifier (Paper 2): exact feasibility check WITH counterexample generation.

Wraps Paper-1's exact BIBC-BCBV load flow (loadflow.solve_load_flow) and turns
its result into a STRUCTURED Counterexample: every violation carries its kind,
location, offending value and limit -- not just a string. That structure is
what replanner.py feeds back to the LLM (natural-language counterexample) and
what the metrics use (feasibility-throughout, completeness gap).

Also carries the power-engineering metrics of the evaluated state (losses,
v_min/bus, served/unserved, de-energized buses) so every committed step in the
sequential runner is documented with real power-system quantities.

Same physics as Paper 1; only the OUTPUT is upgraded from bool -> Counterexample.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from loadflow import solve_load_flow


class ViolationKind(str, Enum):
    RADIALITY = "radiality"        # closed loop among energized buses
    LOADFLOW = "loadflow"          # non-convergence
    VOLTAGE = "voltage"
    THERMAL = "thermal"
    DER_CAPACITY = "der_capacity"
    SERVICE = "service"            # buses left de-energized (soft unless required)
    OPERATIONAL = "operational"    # interlock: e.g. closing a faulted branch


@dataclass
class Violation:
    kind: ViolationKind
    location: str
    value: float | None
    limit: float | None
    message: str


@dataclass
class Counterexample:
    feasible: bool
    violations: list[Violation] = field(default_factory=list)
    # --- power-engineering metrics of the evaluated state ---
    served_kw: float | None = None
    unserved_kw: float | None = None
    v_min: float | None = None
    v_min_bus: int | None = None
    p_loss_kw: float | None = None
    de_energized_buses: list[int] = field(default_factory=list)

    def as_prompt_feedback(self) -> str:
        """Natural-language counterexample fed back to the (re)proposer (plan section 5)."""
        if self.feasible:
            return "The proposed action is FEASIBLE (all constraints satisfied)."
        lines = ["The proposed action was REJECTED by the verifier:"]
        for v in self.violations:
            loc = f" at {v.location}" if v.location else ""
            nums = ""
            if v.value is not None and v.limit is not None:
                nums = f" (value={v.value:.4g}, limit={v.limit:.4g})"
            lines.append(f"- [{v.kind.value}]{loc}: {v.message}{nums}")
        lines.append("Propose a revised action that resolves ALL of the above.")
        return "\n".join(lines)


def operational_counterexample(message: str, location: str = "") -> Counterexample:
    """A rejection that comes from an operational interlock, not the load flow
    (e.g. attempting to close a faulted branch). Feeds the same replan loop."""
    return Counterexample(False, [Violation(ViolationKind.OPERATIONAL,
                                            location, None, None, message)])


def _closed_graph_cycle_branch(net):
    """Union-find cycle detection over the CLOSED-switch graph (topological
    radiality, as enforced in standard MILP restoration formulations --
    de-energized sections included). Returns the branch id that closes a
    cycle, or None."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for bid, br in sorted(net.branches.items()):
        if not net.closed.get(bid, False):
            continue
        ra, rb = find(br["from"]), find(br["to"])
        if ra == rb:
            return bid
        parent[ra] = rb
    return None


def verify(net, v_min=0.95, v_max=1.05, i_max_pu=None,
           require_full_service=False) -> Counterexample:
    """
    Check the network's CURRENT switch state and return a Counterexample.

    net: a Paper-1 DistributionNetwork whose switches already reflect the
         proposed action (stateful model, as in Paper 1).
    """
    # 0) topological radiality: the closed-switch graph must be a forest,
    #    including de-energized sections (consistent with the MILP baseline).
    loop_bid = _closed_graph_cycle_branch(net)
    if loop_bid is not None:
        return Counterexample(False, [Violation(
            ViolationKind.RADIALITY, f"branch {loop_bid}", None, None,
            f"closed branches form a loop; branch {loop_bid} closes a cycle "
            "(open a branch on that cycle first -- radial configuration "
            "required even through de-energized sections)")])

    r = solve_load_flow(net)
    violations: list[Violation] = []

    # 1) load flow / radiality (a loop makes a component non-radial -> solver error)
    if not r.get("converged", False):
        msg = r.get("error", "load flow did not converge")
        kind = ViolationKind.RADIALITY if "loop" in msg.lower() else ViolationKind.LOADFLOW
        violations.append(Violation(kind, "network", None, None, msg))
        return Counterexample(False, violations)

    # 2) voltage band
    for bus, v in r["v_pu"].items():
        if v < v_min:
            violations.append(Violation(ViolationKind.VOLTAGE, f"bus {bus}", v, v_min,
                                        f"under-voltage {v:.4f} pu below {v_min} pu"))
        elif v > v_max:
            violations.append(Violation(ViolationKind.VOLTAGE, f"bus {bus}", v, v_max,
                                        f"over-voltage {v:.4f} pu above {v_max} pu"))

    # 3) thermal
    if i_max_pu is not None:
        for bid, i in r["branch_current_pu"].items():
            if i > i_max_pu:
                violations.append(Violation(ViolationKind.THERMAL, f"branch {bid}", i, i_max_pu,
                                            f"branch current {i:.4f} pu over thermal limit"))

    # 4) DER capacity (grid-forming island overload) -- exact numbers from islands meta
    for isl in r.get("islands", []):
        if isl.get("type") == "der" and \
                isl.get("p_root_kw", 0.0) > isl.get("p_max_kw", 0.0) + 1e-6:
            violations.append(Violation(
                ViolationKind.DER_CAPACITY,
                f"DER '{isl.get('der')}' at bus {isl['root_bus']}",
                isl["p_root_kw"], isl["p_max_kw"],
                "grid-forming unit dispatch exceeds its capacity"))

    # 5) service (soft objective unless full service is required)
    if require_full_service and r.get("de_energized_buses"):
        de = r["de_energized_buses"]
        violations.append(Violation(ViolationKind.SERVICE, f"buses {de}",
                                    float(len(de)), 0.0,
                                    f"{len(de)} bus(es) remain de-energized"))

    return Counterexample(
        feasible=(len(violations) == 0),
        violations=violations,
        served_kw=r.get("served_load_kw"),
        unserved_kw=r.get("unserved_load_kw"),
        v_min=r.get("v_min"),
        v_min_bus=r.get("v_min_bus"),
        p_loss_kw=r.get("p_loss_kw"),
        de_energized_buses=list(r.get("de_energized_buses", [])),
    )
