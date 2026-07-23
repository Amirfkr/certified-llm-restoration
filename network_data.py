"""
IEEE 33-bus radial distribution test system (Baran & Wu, 1989).
Includes 32 sectionalizing branches (normally closed) + 5 tie branches (normally open).

Units: R, X in ohms; loads in kW / kvar. V_base = 12.66 kV (line-to-line).
Total load: 3715 kW + j2300 kvar.

Part of: "A Tool-Augmented Multi-Agent LLM Framework for Post-Fault
Service Restoration in Active Distribution Networks" - Phase 1.
"""

import numpy as np

V_BASE_KV = 12.66          # line-to-line base voltage [kV]
S_BASE_MVA = 100.0         # base power [MVA]
Z_BASE = (V_BASE_KV ** 2) / S_BASE_MVA  # base impedance [ohm]

# ---------------------------------------------------------------------------
# Branch data: (branch_id, from_bus, to_bus, R_ohm, X_ohm)
# Branches 1..32 : sectionalizing switches (normally CLOSED)
# Branches 33..37: tie switches           (normally OPEN)
# ---------------------------------------------------------------------------
BRANCHES = [
    (1,   1,  2, 0.0922, 0.0470),
    (2,   2,  3, 0.4930, 0.2511),
    (3,   3,  4, 0.3660, 0.1864),
    (4,   4,  5, 0.3811, 0.1941),
    (5,   5,  6, 0.8190, 0.7070),
    (6,   6,  7, 0.1872, 0.6188),
    (7,   7,  8, 0.7114, 0.2351),
    (8,   8,  9, 1.0300, 0.7400),
    (9,   9, 10, 1.0440, 0.7400),
    (10, 10, 11, 0.1966, 0.0650),
    (11, 11, 12, 0.3744, 0.1238),
    (12, 12, 13, 1.4680, 1.1550),
    (13, 13, 14, 0.5416, 0.7129),
    (14, 14, 15, 0.5910, 0.5260),
    (15, 15, 16, 0.7463, 0.5450),
    (16, 16, 17, 1.2890, 1.7210),
    (17, 17, 18, 0.7320, 0.5740),
    (18,  2, 19, 0.1640, 0.1565),
    (19, 19, 20, 1.5042, 1.3554),
    (20, 20, 21, 0.4095, 0.4784),
    (21, 21, 22, 0.7089, 0.9373),
    (22,  3, 23, 0.4512, 0.3083),
    (23, 23, 24, 0.8980, 0.7091),
    (24, 24, 25, 0.8960, 0.7011),
    (25,  6, 26, 0.2030, 0.1034),
    (26, 26, 27, 0.2842, 0.1447),
    (27, 27, 28, 1.0590, 0.9337),
    (28, 28, 29, 0.8042, 0.7006),
    (29, 29, 30, 0.5075, 0.2585),
    (30, 30, 31, 0.9744, 0.9630),
    (31, 31, 32, 0.3105, 0.3619),
    (32, 32, 33, 0.3410, 0.5302),
    # --- tie branches (normally open) ---
    (33,  8, 21, 2.0000, 2.0000),
    (34,  9, 15, 2.0000, 2.0000),
    (35, 12, 22, 2.0000, 2.0000),
    (36, 18, 33, 0.5000, 0.5000),
    (37, 25, 29, 0.5000, 0.5000),
]

TIE_BRANCHES = {33, 34, 35, 36, 37}

# Bus loads: bus -> (P_kW, Q_kvar). Bus 1 is the slack (substation).
LOADS = {
    2: (100, 60),   3: (90, 40),    4: (120, 80),   5: (60, 30),
    6: (60, 20),    7: (200, 100),  8: (200, 100),  9: (60, 20),
    10: (60, 20),   11: (45, 30),   12: (60, 35),   13: (60, 35),
    14: (120, 80),  15: (60, 10),   16: (60, 20),   17: (60, 20),
    18: (90, 40),   19: (90, 40),   20: (90, 40),   21: (90, 40),
    22: (90, 40),   23: (90, 50),   24: (420, 200), 25: (420, 200),
    26: (60, 25),   27: (60, 25),   28: (60, 20),   29: (120, 70),
    30: (200, 600), 31: (150, 70),  32: (210, 100), 33: (60, 40),
}

N_BUS = 33
SLACK_BUS = 1


class DistributionNetwork:
    """Radial distribution network with switchable branches and scalable loads.

    This object is the single source of truth for topology and loading;
    the load-flow engine and (later) the LLM tools all operate on it.
    """

    def __init__(self, branches=BRANCHES, loads=LOADS, n_bus=N_BUS,
                 slack=SLACK_BUS, tie_ids=TIE_BRANCHES, v_base_kv=V_BASE_KV):
        self.n_bus = n_bus
        self.v_base_kv = v_base_kv   # line-to-line kV (12.66 default; 11 for the 118-bus)
        self.slack = slack
        self.branches = {b[0]: {"from": b[1], "to": b[2],
                                "R": b[3], "X": b[4]} for b in branches}
        # switch state: True = closed
        self.closed = {bid: (bid not in tie_ids) for bid in self.branches}
        # load multiplier per bus (1.0 = nominal, 0.0 = shed/de-energized)
        self.base_loads = dict(loads)
        self.load_scale = 1.0
        # faulted branches (isolated -> forced open, cannot be closed)
        self.faulted = set()
        # DER units: name -> dict(bus, p_kw, q_kvar, grid_forming, p_max_kw)
        self.ders = {}

    def clone(self):
        """Fast copy for search algorithms: branch/load tables are shared
        (read-only), mutable state (switches, faults, DERs) is copied."""
        new = object.__new__(DistributionNetwork)
        new.n_bus, new.slack = self.n_bus, self.slack
        new.v_base_kv = getattr(self, "v_base_kv", V_BASE_KV)
        new.branches = self.branches
        new.base_loads = self.base_loads
        new.load_scale = self.load_scale
        new.closed = dict(self.closed)
        new.faulted = set(self.faulted)
        new.ders = {k: dict(v) for k, v in self.ders.items()}
        return new

    # ---------------- DERs ----------------
    def add_der(self, name, bus, p_kw, q_kvar=0.0,
                grid_forming=False, p_max_kw=None):
        """Register a DER.

        p_kw / q_kvar   : current dispatch, injected as PQ whenever the unit
                          is energized and is NOT the island slack.
        p_max_kw        : capacity limit enforced when the unit forms an
                          intentional island (grid_forming=True).
        grid_forming    : can act as the voltage source (slack) of an island.
        """
        self.ders[name] = {"bus": bus, "p_kw": float(p_kw),
                           "q_kvar": float(q_kvar),
                           "grid_forming": bool(grid_forming),
                           "island_mode": True,   # may act as island root;
                           # scenario_gen trips this to False on a fault -
                           # re-enabling it is then an explicit restoration
                           # ACTION (agent tool / MILP variable / GA gene)
                           "p_max_kw": float(p_max_kw if p_max_kw is not None
                                             else p_kw)}

    def components(self):
        """Connected components over closed branches (covers ALL buses)."""
        adj = {b: [] for b in range(1, self.n_bus + 1)}
        for bid, f, t, _ in self.closed_branches():
            adj[f].append(t)
            adj[t].append(f)
        seen, comps = set(), []
        for s in range(1, self.n_bus + 1):
            if s in seen:
                continue
            comp, queue = {s}, [s]
            seen.add(s)
            while queue:
                u = queue.pop(0)
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        comp.add(v)
                        queue.append(v)
            comps.append(comp)
        return comps

    # ---------------- switching ----------------
    def open_branch(self, bid):
        self.closed[bid] = False

    def close_branch(self, bid):
        if bid in self.faulted:
            raise ValueError(f"Branch {bid} is faulted and cannot be closed.")
        self.closed[bid] = True

    def set_fault(self, bid):
        """Permanent fault on a branch: force open, lock."""
        self.faulted.add(bid)
        self.closed[bid] = False

    def clear_faults(self):
        self.faulted.clear()

    def closed_branches(self):
        return [(bid, d["from"], d["to"], complex(d["R"], d["X"]))
                for bid, d in self.branches.items() if self.closed[bid]]

    # ---------------- loads ----------------
    def bus_load_pu(self, bus, energized=True):
        """Complex load of a bus in per unit (on S_BASE_MVA)."""
        if not energized:
            return 0j
        p, q = self.base_loads.get(bus, (0.0, 0.0))
        return complex(p, q) * self.load_scale / (S_BASE_MVA * 1000.0)

    def total_load_kw(self):
        return sum(p for p, _ in self.base_loads.values()) * self.load_scale

    # ---------------- topology ----------------
    def connectivity(self):
        """BFS from slack over closed branches.

        Returns (energized_buses:set, parent:dict bus->(parent_bus, branch_id),
                 order:list of buses in BFS order excluding slack).
        """
        adj = {b: [] for b in range(1, self.n_bus + 1)}
        for bid, f, t, _ in self.closed_branches():
            adj[f].append((t, bid))
            adj[t].append((f, bid))
        visited = {self.slack}
        parent, order, queue = {}, [], [self.slack]
        while queue:
            u = queue.pop(0)
            for v, bid in adj[u]:
                if v not in visited:
                    visited.add(v)
                    parent[v] = (u, bid)
                    order.append(v)
                    queue.append(v)
        return visited, parent, order

    def is_radial(self):
        """Radial & fully energized: no loop among energized buses AND all buses reached.

        A loop exists iff some closed branch joins two energized buses but is
        not part of the BFS spanning tree. Closed branches inside a
        de-energized island are dead, not loops.
        """
        energized, parent, _ = self.connectivity()
        tree_ids = {bid for (_, bid) in parent.values()}
        loops = any(
            self.closed[bid] and bid not in tree_ids
            and d["from"] in energized and d["to"] in energized
            for bid, d in self.branches.items())
        fully_connected = len(energized) == self.n_bus
        return fully_connected and not loops, {
            "n_closed": sum(self.closed.values()),
            "energized": len(energized),
            "de_energized_buses": sorted(set(range(1, self.n_bus + 1)) - energized),
            "loops": loops,
        }
