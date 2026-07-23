"""
GridToolbox: the function-calling layer between LLM agents and the physics.

Every method returns a compact, JSON-serializable dict (token cost matters).
`TOOL_SPECS` follows the Anthropic/OpenAI tool-schema style so the same
definitions can be passed to any LLM backend (Ollama local or gateway APIs).
`dispatch()` is the single entry point used by the agent loop.
"""

import json
from loadflow import solve_load_flow, check_constraints


class GridToolbox:
    def __init__(self, net, scenario=None, v_min=0.95, v_max=1.05,
                 i_max_pu=None):
        self.net = net
        self.scenario = scenario or {}
        self.v_min, self.v_max, self.i_max_pu = v_min, v_max, i_max_pu
        self.action_log = []

    # ------------------------------------------------------------------
    def get_network_state(self):
        branches = {}
        for bid, d in self.net.branches.items():
            branches[bid] = {
                "from": d["from"], "to": d["to"],
                "closed": self.net.closed[bid],
                "faulted": bid in self.net.faulted,
            }
        loads = {b: {"p_kw": round(p * self.net.load_scale, 1),
                     "q_kvar": round(q * self.net.load_scale, 1)}
                 for b, (p, q) in self.net.base_loads.items()}
        energized, _, _ = self.net.connectivity()
        # buses energized via DER islands are added by a fresh solve
        r = solve_load_flow(self.net)
        return {
            "n_bus": self.net.n_bus,
            "substation_bus": self.net.slack,
            "voltage_limits_pu": [self.v_min, self.v_max],
            "branches": branches,
            "bus_loads": loads,
            "ders": self.net.ders,
            "de_energized_buses": r.get("de_energized_buses", []),
            "unserved_load_kw": round(r.get("unserved_load_kw", 0.0), 1),
        }

    # ------------------------------------------------------------------
    def get_alarm_log(self):
        return {
            "regime": self.scenario.get("regime", "none"),
            "alarms": self.scenario.get("alarms", []),
            "crew_reports": self.scenario.get("crew_reports", []),
        }

    # ------------------------------------------------------------------
    def run_power_flow(self):
        r = solve_load_flow(self.net)
        if not r["converged"]:
            return {"converged": False, "error": r["error"]}
        worst = sorted(r["v_pu"].items(), key=lambda kv: kv[1])[:5]
        islands = [{"root_bus": i["root_bus"], "type": i["type"],
                    **({"der": i["der"],
                        "dg_output_kw": round(i["p_root_kw"], 1),
                        "dg_capacity_kw": i["p_max_kw"]}
                       if i["type"] == "der" else {}),
                    "n_buses": len(i["buses"]),
                    "load_kw": round(i["load_kw"], 1)}
                   for i in r["islands"]]
        return {
            "converged": True,
            "v_min_pu": round(r["v_min"], 4),
            "v_min_bus": r["v_min_bus"],
            "worst_5_bus_voltages": {b: round(v, 4) for b, v in worst},
            "p_loss_kw": round(r["p_loss_kw"], 2),
            "served_load_kw": round(r["served_load_kw"], 1),
            "unserved_load_kw": round(r["unserved_load_kw"], 1),
            "de_energized_buses": r["de_energized_buses"],
            "islands": islands,
            "der_overloads": r["der_overloads"],
        }

    # ------------------------------------------------------------------
    def check_constraints(self):
        r = solve_load_flow(self.net)
        ok, viol = check_constraints(self.net, r, v_min=self.v_min,
                                     v_max=self.v_max, i_max_pu=self.i_max_pu)
        return {"feasible": ok, "violations": viol,
                "unserved_load_kw": round(r.get("unserved_load_kw", 0.0), 1)
                if r.get("converged") else None}

    # ------------------------------------------------------------------
    def operate_switch(self, branch_id, action):
        branch_id = int(branch_id)
        if branch_id not in self.net.branches:
            return {"ok": False, "error": f"branch {branch_id} does not exist."}
        try:
            if action == "open":
                self.net.open_branch(branch_id)
            elif action == "close":
                self.net.close_branch(branch_id)
            else:
                return {"ok": False,
                        "error": "action must be 'open' or 'close'."}
        except ValueError as e:  # faulted-branch lock
            return {"ok": False, "error": str(e)}
        self.action_log.append({"branch": branch_id, "action": action})
        d = self.net.branches[branch_id]
        return {"ok": True, "branch": branch_id,
                "terminals": [d["from"], d["to"]], "now_closed":
                self.net.closed[branch_id],
                "n_actions_so_far": len(self.action_log)}

    # ------------------------------------------------------------------
    def set_der_mode(self, name, island_mode):
        g = self.net.ders.get(name)
        if g is None:
            return {"ok": False, "error": f"no DER named '{name}'. "
                    f"Available: {list(self.net.ders)}"}
        if not g["grid_forming"]:
            return {"ok": False,
                    "error": f"'{name}' is not grid-forming; it cannot "
                             "operate as an island source."}
        g["island_mode"] = bool(island_mode)
        self.action_log.append({"der": name,
                                "action": "island_on" if island_mode
                                else "island_off"})
        return {"ok": True, "der": name, "bus": g["bus"],
                "island_mode": g["island_mode"],
                "p_max_kw": g["p_max_kw"],
                "n_actions_so_far": len(self.action_log)}

    # ------------------------------------------------------------------
    def get_action_log(self):
        return {"actions": self.action_log}


# ---------------------------------------------------------------------------
TOOL_SPECS = [
    {"name": "get_network_state",
     "description": "Full switched-network model: branches with switch/fault "
                    "status, bus loads (kW/kvar), DERs, currently de-energized "
                    "buses and unserved load.",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
    {"name": "get_alarm_log",
     "description": "Protection alarms and natural-language crew field "
                    "reports available for the current incident.",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
    {"name": "run_power_flow",
     "description": "Run the exact BIBC-BCBV load flow on the CURRENT switch "
                    "states. Returns min voltage, losses, islands with DG "
                    "loading, served/unserved load and de-energized buses.",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
    {"name": "check_constraints",
     "description": "Deterministic verifier: radiality, voltage band, "
                    "thermal, DER capacity. Returns feasible flag and a list "
                    "of violation messages.",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
    {"name": "operate_switch",
     "description": "Open or close one switchable branch. Faulted branches "
                    "are locked and cannot be closed.",
     "input_schema": {"type": "object",
                      "properties": {
                          "branch_id": {"type": "integer"},
                          "action": {"type": "string",
                                     "enum": ["open", "close"]}},
                      "required": ["branch_id", "action"]}},
    {"name": "set_der_mode",
     "description": "Enable/disable island mode of a grid-forming DER. "
                    "After a fault these units are TRIPPED (island_mode "
                    "false); enabling island mode lets the unit energize "
                    "an intentional island within its capacity.",
     "input_schema": {"type": "object",
                      "properties": {
                          "name": {"type": "string"},
                          "island_mode": {"type": "boolean"}},
                      "required": ["name", "island_mode"]}},
    {"name": "get_action_log",
     "description": "Chronological list of switching actions executed so far.",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
]


def dispatch(toolbox: GridToolbox, name: str, args: dict):
    """Single entry point for the agent loop. Always returns a JSON string."""
    fn = {
        "get_network_state": toolbox.get_network_state,
        "get_alarm_log": toolbox.get_alarm_log,
        "run_power_flow": toolbox.run_power_flow,
        "check_constraints": toolbox.check_constraints,
        "operate_switch": lambda **kw: toolbox.operate_switch(**kw),
        "set_der_mode": lambda **kw: toolbox.set_der_mode(**kw),
        "get_action_log": toolbox.get_action_log,
    }.get(name)
    if fn is None:
        return json.dumps({"error": f"unknown tool '{name}'"})
    try:
        return json.dumps(fn(**args) if args else fn())
    except Exception as e:  # never crash the agent loop
        return json.dumps({"error": f"{type(e).__name__}: {e}"})
