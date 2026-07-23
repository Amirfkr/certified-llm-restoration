"""
Sequential restoration runner (Paper 2) -- the control loop of Figure 1.

Fault -> Perceive -> Propose -> Verify -> {Commit+Checkpoint | Replan | Discard},
with new faults arriving mid-sequence triggering a re-certified rollback.
Centralized-sequential: ONE proposer, no coordinator (hierarchy = future work).

Safety (P1): the system only ever OCCUPIES states that verified feasible at the
moment of occupation -- commits, discard-reverts, and rollback targets are all
re-certified by the exact verifier. Proposals are evaluated in simulation
(verify-before-execute), so a rejected proposal never touches the real network.

Termination (P2): the loop is bounded by Budgets --
  <= max_steps outer steps x (1 + max_replans_per_step) verifier calls,
  plus <= max_rollbacks physical rollback events.

Vocabulary:
  COMMIT   : proposal verified feasible -> executed -> checkpointed.
  DISCARD  : all replans for a step failed -> revert to last checkpoint
             (simulation revert; nothing was executed physically).
  ROLLBACK : a new fault invalidated the OCCUPIED state -> restore the most
             recent checkpoint that re-certifies under the new conditions
             (physical event; stale checkpoints are popped).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from verifier import verify, Counterexample, operational_counterexample
from rollback import CheckpointStack, Budgets, restore_checkpoint_into
from replanner import build_replan_prompt


# ----------------------------------------------------------------- actions ---
# Action = dict, e.g.:
#   {"act": "close", "branch": 33}
#   {"act": "open", "branch": 27}
#   {"act": "enable_der", "der": "DG1"}   /  {"act": "disable_der", "der": "DG1"}
#   {"act": "done"}

def _apply(net, action: dict) -> Counterexample | None:
    """Apply an action to the (simulation) network.

    Returns None on success, or an OPERATIONAL Counterexample if the action is
    rejected by an interlock (so it feeds the same replan loop)."""
    act = action.get("act")
    if act == "open":
        b = action.get("branch")
        if b not in net.branches:
            return operational_counterexample(f"branch {b} does not exist", f"branch {b}")
        if not net.closed.get(b, False):   # no-op interlock
            return operational_counterexample(
                f"branch {b} is already open; this action changes nothing "
                "(pick an action that changes the network state, or 'done')",
                f"branch {b}")
        net.open_branch(b)
        return None
    if act == "close":
        b = action.get("branch")
        if b not in net.branches:
            return operational_counterexample(f"branch {b} does not exist", f"branch {b}")
        if net.closed.get(b, False):       # no-op interlock
            return operational_counterexample(
                f"branch {b} is already closed; this action changes nothing "
                "(pick an action that changes the network state, or 'done')",
                f"branch {b}")
        try:
            net.close_branch(b)
        except ValueError as e:            # faulted-branch interlock
            return operational_counterexample(str(e), f"branch {b}")
        return None
    if act in ("enable_der", "disable_der"):
        name = action.get("der")
        if name not in net.ders:
            return operational_counterexample(f"DER '{name}' does not exist", str(name))
        want = (act == "enable_der")
        if bool(net.ders[name].get("island_mode", True)) == want:   # no-op
            return operational_counterexample(
                f"DER '{name}' island_mode is already "
                f"{'on' if want else 'off'}; this action changes nothing",
                str(name))
        net.ders[name]["island_mode"] = want
        return None
    return operational_counterexample(f"unknown action {action!r}", "")


def _n_switch_ops(old_closed: dict, new_closed: dict) -> int:
    return sum(1 for b in old_closed if old_closed[b] != new_closed.get(b, old_closed[b]))


# ----------------------------------------------------------------- records ---
@dataclass
class StepMetrics:
    served_kw: float | None
    unserved_kw: float | None
    v_min_pu: float | None
    v_min_bus: int | None
    p_loss_kw: float | None

    @classmethod
    def from_ce(cls, ce: Counterexample) -> "StepMetrics":
        return cls(ce.served_kw, ce.unserved_kw, ce.v_min, ce.v_min_bus, ce.p_loss_kw)


@dataclass
class StepRecord:
    step: int
    phase: str                    # INIT|COMMIT|DISCARD|ROLLBACK|CASCADE_OK|DONE|FAILED
    proposal: Any
    feasible: bool
    n_replans: int = 0
    info: str = ""
    metrics: StepMetrics | None = None
    counterexample: Counterexample | None = None


@dataclass
class FaultSchedule:
    initial_faults: list[int] = field(default_factory=list)
    cascading: list[tuple[int, int]] = field(default_factory=list)  # (arrive_at_step, branch)
    load_surges: list[tuple[int, float]] = field(default_factory=list)  # (arrive_at_step, new_load_scale)


@dataclass
class Episode:
    records: list[StepRecord] = field(default_factory=list)
    n_commits: int = 0
    n_replans: int = 0
    n_discards: int = 0
    n_rollbacks: int = 0
    n_switch_ops: int = 0          # physical switching operations
    n_der_ops: int = 0             # physical DER mode changes
    feasible_throughout: bool = True   # P1 audit: every OCCUPIED state verified
    final_served_kw: float = 0.0
    final_unserved_kw: float = 0.0
    final_v_min: float | None = None
    status: str = "PENDING"        # DONE | BUDGET_EXHAUSTED | FAILED_*


# ------------------------------------------------------------------- runner --
def run_restoration(net, schedule: FaultSchedule, proposer, *,
                    v_min: float = 0.95, v_max: float = 1.05, i_max_pu=None,
                    require_full_service: bool = False,
                    replan_mode: str = "counterexample_guided",
                    budgets: Budgets | None = None,
                    regime: str = "clean", regime_seed: int = 0,
                    goal_unserved_kw: float = 1e-6) -> Episode:
    """Run one sequential restoration episode. See module docstring."""
    import random as _random
    budgets = budgets or Budgets()
    guided = (replan_mode == "counterexample_guided")
    rng = _random.Random(regime_seed)
    seen_first_obs = False          # the first fault view is the degraded one
    stack, ep = CheckpointStack(), Episode()

    def _verify(n=None) -> Counterexample:
        return verify(n if n is not None else net,
                      v_min=v_min, v_max=v_max, i_max_pu=i_max_pu,
                      require_full_service=require_full_service)

    # ---- inject initial faults, certify + checkpoint the post-fault state ----
    for b in schedule.initial_faults:
        net.set_fault(b)
    cur = _verify()
    ep.feasible_throughout &= cur.feasible
    ep.records.append(StepRecord(-1, "INIT", {"faults": list(schedule.initial_faults)},
                                 cur.feasible, metrics=StepMetrics.from_ce(cur)))
    if not cur.feasible:
        ep.status = "FAILED_INIT_INFEASIBLE"
        return _finalize(ep, cur)
    stack.commit(0, net, cur.served_kw or 0.0, note="post-fault baseline")
    best_served = cur.served_kw or 0.0
    last_effect = None      # honest console feedback: what did the last action do?

    pending = sorted([(s, "fault", b) for (s, b) in schedule.cascading] +
                     [(s, "load_surge", f) for (s, f) in schedule.load_surges])
    step = 0
    while step < budgets.max_steps:
        # ---- exogenous event arrivals (cascading faults / load surges) ----
        while pending and pending[0][0] <= step:
            _, kind, val = pending.pop(0)
            if kind == "fault":
                fb = val
                net.set_fault(fb)
                ev_info = {"fault": fb}
            else:
                net.load_scale = float(val)
                fb = None
                ev_info = {"load_surge_to": float(val)}
            cur = _verify()
            if cur.feasible:
                ep.records.append(StepRecord(step, "CASCADE_OK", ev_info,
                                             True, metrics=StepMetrics.from_ce(cur)))
            else:
                # occupied state invalidated -> re-certified rollback (physical)
                pre_closed = dict(net.closed)
                pre_ders = {k: dict(v) for k, v in net.ders.items()}
                discarded = 0
                cp = None
                while True:
                    cp = stack.restore_top_into(net)
                    if cp is None:
                        ep.feasible_throughout = False
                        ep.records.append(StepRecord(step, "FAILED", ev_info, False,
                                                     info="no feasible checkpoint remains"))
                        ep.status = "FAILED_NO_FEASIBLE_CHECKPOINT"
                        return _finalize(ep, cur)
                    cur = _verify()
                    if cur.feasible:
                        break
                    stack.pop()
                    discarded += 1
                ep.n_rollbacks += 1
                ep.n_switch_ops += _n_switch_ops(pre_closed, net.closed)
                ep.n_der_ops += sum(1 for k in pre_ders
                                    if pre_ders[k].get("island_mode")
                                    != net.ders[k].get("island_mode"))
                ep.records.append(StepRecord(
                    step, "ROLLBACK", ev_info, True,
                    info=f"restored checkpoint of step {cp.step} "
                         f"({discarded} stale checkpoint(s) discarded)",
                    metrics=StepMetrics.from_ce(cur)))
                if ep.n_rollbacks > budgets.max_rollbacks:            # P2
                    ep.status = "FAILED_ROLLBACK_BUDGET"
                    return _finalize(ep, cur)

        # ---- goal check ----
        if cur.unserved_kw is not None and cur.unserved_kw <= goal_unserved_kw:
            ep.status = "DONE"
            ep.records.append(StepRecord(step, "DONE", {"reason": "full service restored"},
                                         True, metrics=StepMetrics.from_ce(cur)))
            cur = _restore_best(net, stack, ep, cur, _verify, step)
            return _finalize(ep, cur)

        # ---- propose ----
        obs = _observation(net, cur, best_served, last_effect,
                           regime=regime, is_initial=(not seen_first_obs),
                           rng=rng)
        seen_first_obs = True
        served_before = cur.served_kw or 0.0
        action = proposer.propose(obs, ep.records)
        if action.get("act") == "done":
            ep.status = "DONE"
            ep.records.append(StepRecord(step, "DONE", action, True,
                                         metrics=StepMetrics.from_ce(cur)))
            cur = _restore_best(net, stack, ep, cur, _verify, step)
            return _finalize(ep, cur)

        # ---- verify / replan loop (simulation: verify-before-execute) ----
        replans = 0
        ce = None
        while True:
            op_ce = _apply(net, action)
            ce = op_ce if op_ce is not None else _verify()
            if ce.feasible:
                break
            # revert the simulated attempt to the occupied state
            stack.restore_top_into(net)
            if replans >= budgets.max_replans_per_step:
                break
            fb_prompt = build_replan_prompt(ep.records, action, ce,
                                            include_feedback=guided)
            action = proposer.replan(fb_prompt)
            replans += 1
        ep.n_replans += replans

        if ce.feasible:
            # ---- COMMIT: execute + checkpoint ----
            if action.get("act") in ("open", "close"):
                ep.n_switch_ops += 1
            else:
                ep.n_der_ops += 1
            ep.n_commits += 1
            stack.commit(step + 1, net, ce.served_kw or 0.0)
            cur = ce
            best_served = max(best_served, ce.served_kw or 0.0)
            delta = (ce.served_kw or 0.0) - served_before
            last_effect = (f"your last committed action {action} changed served "
                           f"load by {delta:+.1f} kW")
            if delta < -1e-6:
                last_effect += " -- it REDUCED the restored load"
            elif abs(delta) <= 1e-6:
                last_effect += " (no electrical effect yet)"
            ep.records.append(StepRecord(step, "COMMIT", action, True, replans,
                                         metrics=StepMetrics.from_ce(ce)))
        else:
            # ---- DISCARD: revert already done above; re-certify occupied state ----
            ep.n_discards += 1
            last_effect = (f"your last proposal {action} was rejected "
                           f"{replans + 1} time(s) and discarded; the network "
                           "was reverted (no change)")
            cur = _verify()
            ep.feasible_throughout &= cur.feasible
            ep.records.append(StepRecord(step, "DISCARD", action, False, replans,
                                         info="replan budget exhausted; reverted to checkpoint",
                                         metrics=StepMetrics.from_ce(cur),
                                         counterexample=ce))
        step += 1

    ep.status = "BUDGET_EXHAUSTED"
    cur = _restore_best(net, stack, ep, cur, _verify, step)
    return _finalize(ep, cur)


def _restore_best(net, stack: CheckpointStack, ep: Episode,
                  cur: Counterexample, verify_fn, step: int) -> Counterexample:
    """Terminal guarantee (part of the C1 safety contract): at episode end the
    system returns to the best certified configuration visited, re-certified
    under CURRENT conditions. The decider can wander; the framework cannot end
    worse than the best state it ever certified."""
    best_cp, best_ce = None, None
    for cp in stack.all():
        probe = net.clone()
        restore_checkpoint_into(probe, cp)
        ce = verify_fn(probe)
        if not ce.feasible:
            continue
        if best_ce is None or (ce.served_kw or 0.0) > (best_ce.served_kw or 0.0) + 1e-9:
            best_cp, best_ce = cp, ce
    if best_ce is None or             (best_ce.served_kw or 0.0) <= (cur.served_kw or 0.0) + 1e-6:
        return cur                      # already at (or above) the best
    pre_closed = dict(net.closed)
    pre_ders = {k: dict(v) for k, v in net.ders.items()}
    restore_checkpoint_into(net, best_cp)
    newce = verify_fn()
    ep.feasible_throughout &= newce.feasible
    ep.n_switch_ops += _n_switch_ops(pre_closed, net.closed)
    ep.n_der_ops += sum(1 for k in pre_ders
                        if pre_ders[k].get("island_mode")
                        != net.ders[k].get("island_mode"))
    ep.records.append(StepRecord(
        step, "FINALIZE_BEST", {"restored_checkpoint_step": best_cp.step},
        newce.feasible,
        info=f"terminal guarantee: restored best certified configuration "
             f"(served {newce.served_kw:.1f} kW vs {cur.served_kw:.1f} kW at stop)",
        metrics=StepMetrics.from_ce(newce)))
    return newce


_CREW_TEMPLATES = [
    "Crew {c}: pole down on the span between bus {f} and bus {t}, conductor on "
    "the ground; line dead downstream. Do not re-energize that section.",
    "Crew {c}: blown expulsion fuse and burn marks on the line from bus {f} to "
    "bus {t} after the storm; section is out.",
    "Crew {c}: tree across the overhead section from bus {f} toward bus {t}; "
    "visible conductor damage, repairs starting.",
]


def _regime_fault_report(net, regime: str, rng) -> tuple[list[str], list[str]]:
    """Text the operator receives about WHERE the fault is, by regime.
    Returns (alarms, crew_reports). Ground-truth branch id is only spelled out
    in the clean regime; incomplete/nl_only force the proposer to localize."""
    faulted = sorted(net.faulted)
    if regime == "clean":
        lines = [f"PROTECTION: permanent fault on branch {b} "
                 f"(bus {net.branches[b]['from']} - bus {net.branches[b]['to']}); "
                 f"breaker LOCKOUT." for b in faulted]
        return lines, []
    if regime == "incomplete":
        lines = []
        for b in faulted:
            f = net.branches[b]["from"]
            lines.append(f"PROTECTION: upstream recloser beyond bus {f} went to "
                         f"LOCKOUT after 3 reclose attempts (faulted section not "
                         f"pinpointed).")
        lines.append("NOTE: several RTUs in the affected area are not reporting "
                     "(communication loss); de-energized-bus list is partial.")
        return lines, []
    if regime == "nl_only":
        reports = []
        for b in faulted:
            tpl = rng.choice(_CREW_TEMPLATES)
            reports.append(tpl.format(c=rng.randint(1, 9),
                                      f=net.branches[b]["from"],
                                      t=net.branches[b]["to"]))
        return [], reports
    raise ValueError(f"unknown regime '{regime}'")


def _observation(net, ce: Counterexample, best_served: float = 0.0,
                 last_effect: str | None = None,
                 regime: str = "clean", is_initial: bool = False,
                 rng=None) -> dict:
    """Structured observation. In the clean regime (or after the operator has
    started acting) the faulted branches and full de-energized-bus list are
    given. Under incomplete/nl_only the INITIAL fault view is degraded: the
    faulted-branch id is withheld (the operational interlock still blocks
    closing it, returned as a counterexample) and the operator must localize
    from alarms / a crew report. Telemetry the network produces in response to
    the operator's own actions is always shown -- degradation is about the
    initial report, not about hiding physics from a live operator."""
    dead = list(ce.de_energized_buses)
    degraded = is_initial and regime != "clean"
    alarms, reports = ([], [])
    if degraded:
        alarms, reports = _regime_fault_report(net, regime, rng)
        if regime == "incomplete":                 # partial coverage of dead buses
            k = max(1, int(0.6 * len(dead)))
            dead = sorted((rng.sample(dead, k) if dead else []))
        elif regime == "nl_only":                  # no structured bus list at all
            dead = []
    obs = {
        "last_action_effect": last_effect,
        "served_kw": ce.served_kw,
        "unserved_kw": ce.unserved_kw,
        "best_served_kw": best_served,
        "de_energized_buses": dead,
        # faulted-branch id withheld under a degraded initial view:
        "faulted_branches": (None if degraded else sorted(net.faulted)),
        "open_branches": sorted(b for b, c in net.closed.items()
                                if not c and b not in net.faulted),
        "ders": {k: {"bus": v["bus"], "island_mode": v.get("island_mode", True)}
                 for k, v in net.ders.items()},
    }
    if alarms:
        obs["alarms"] = alarms
    if reports:
        obs["crew_reports"] = reports
    return obs


def _finalize(ep: Episode, ce: Counterexample) -> Episode:
    ep.final_served_kw = ce.served_kw or 0.0
    ep.final_unserved_kw = ce.unserved_kw if ce.unserved_kw is not None else 0.0
    ep.final_v_min = ce.v_min
    return ep
