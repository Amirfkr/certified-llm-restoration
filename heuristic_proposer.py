"""
Rule-based proposer: close boundary switches greedily.

Two roles:
  1. the RULE-BASED decider of the decider-swap ablation (C4 / "why LLM?") --
     a transparent, deterministic domain heuristic inside the SAME certified
     framework;
  2. an offline pipeline tester for the benchmark (`--proposer rule`),
     needing no LLM.

Policy: among open, non-faulted branches with exactly one de-energized
endpoint, propose closing the lowest-impedance one; a branch whose step gets
rejected/discarded is blacklisted for the episode; when no boundary candidates
remain, declare done. (Deliberately simple: no sectionalizing, no DER use --
this is the floor the LLM has to beat.)
"""
from __future__ import annotations


class GreedyBoundaryProposer:
    def __init__(self, branch_map: dict):
        # branch_map: bid -> {"from": f, "to": t, "R": r, "X": x}
        self.branch_map = branch_map
        self.blacklist: set = set()
        self._last_obs: dict = {}
        self._current: int | None = None

    # ---- runner interface ----
    def propose(self, obs: dict, history) -> dict:
        self._last_obs = obs
        b = self._next_candidate()
        if b is None:
            return {"act": "done"}
        self._current = b
        return {"act": "close", "branch": b}

    def replan(self, feedback_prompt: str) -> dict:
        if self._current is not None:
            self.blacklist.add(self._current)
        b = self._next_candidate()
        if b is None:                      # nothing left worth trying
            self._current = None
            return {"act": "done"}         # rejected as no-op -> step discards
        self._current = b
        return {"act": "close", "branch": b}

    # ---- internals ----
    def _next_candidate(self) -> int | None:
        obs = self._last_obs
        dead = set(obs.get("de_energized_buses") or [])
        if not dead:
            return None
        faulted = set(obs.get("faulted_branches") or [])
        cands = []
        for b in obs.get("open_branches") or []:
            if b in faulted or b in self.blacklist:
                continue
            d = self.branch_map[b]
            if (d["from"] in dead) != (d["to"] in dead):
                cands.append((d["R"] ** 2 + d["X"] ** 2, b))
        if not cands:
            return None
        return min(cands)[1]
