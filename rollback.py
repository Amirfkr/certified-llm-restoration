"""
Checkpoint + rollback state machine (Paper 2) -- the safety substrate.

  P1 (Safety):     the system only ever OCCUPIES states that verified feasible
                   at the moment of occupation (commits and re-certified
                   rollback targets).
  P2 (Termination): bounded step / replan / rollback budgets guarantee halting.

Design decision (important for cascading faults): a Checkpoint snapshots ONLY
the CONTROLLABLE configuration -- switch states + DER settings. Exogenous
state (faults, load level) lives on the live network and is NEVER rolled back:
you cannot "un-fault" a line by restoring an old checkpoint. Consequently a
restored configuration is masked by the CURRENT fault set and must be
RE-CERTIFIED by the verifier before it counts as occupied; if the world changed
and it no longer verifies, the runner pops it and tries an earlier one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Budgets:
    """P2 termination guards."""
    max_steps: int = 40              # N: outer decision steps
    max_replans_per_step: int = 3    # counterexample-guided retries per step
    max_rollbacks: int = 5           # B: physical rollback events


@dataclass
class Checkpoint:
    step: int
    closed: dict                     # branch_id -> bool   (controllable)
    ders: dict                       # name -> der dict    (controllable)
    served_kw: float
    note: str = ""


def restore_checkpoint_into(net, cp: "Checkpoint") -> "Checkpoint":
    """Write a checkpoint's CONTROLLABLE config into `net`, masked by the
    CURRENT fault set (faulted branches stay open; exogenous state wins)."""
    net.closed = dict(cp.closed)
    for b in net.faulted:
        net.closed[b] = False
    net.ders = {k: dict(v) for k, v in cp.ders.items()}
    return cp


@dataclass
class CheckpointStack:
    _stack: list[Checkpoint] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self._stack)

    def all(self) -> list[Checkpoint]:
        return list(self._stack)

    def commit(self, step: int, net, served_kw: float, note: str = "") -> Checkpoint:
        """Snapshot a verified-feasible configuration. Caller MUST verify first."""
        cp = Checkpoint(step=step,
                        closed=dict(net.closed),
                        ders={k: dict(v) for k, v in net.ders.items()},
                        served_kw=served_kw, note=note)
        self._stack.append(cp)
        return cp

    def peek(self) -> Checkpoint | None:
        return self._stack[-1] if self._stack else None

    def pop(self) -> Checkpoint | None:
        return self._stack.pop() if self._stack else None

    def restore_top_into(self, net) -> Checkpoint | None:
        """
        Restore the top checkpoint's CONTROLLABLE config into `net`,
        masked by the CURRENT fault set (faulted branches stay open).

        Returns the checkpoint used, or None if the stack is empty. The
        checkpoint stays on the stack (the runner pops explicitly if the
        restored config fails re-certification).
        """
        cp = self.peek()
        if cp is None:
            return None
        return restore_checkpoint_into(net, cp)
