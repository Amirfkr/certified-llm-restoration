"""
Restoration pipeline = Diagnosis agent -> Planner agent (ReAct over tools)
-> deterministic Verifier gate (Propose-Verify-Repair) -> Reporter agent.

Every LLM message and tool call is recorded in `trace` - this is the raw
material for the paper's reasoning-trace figure and the metrics tables.
"""

import json
import re
from tools_api import TOOL_SPECS, dispatch
from llm_backend import assistant_msg, tool_msg
import prompts


def _extract_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class RestorationPipeline:
    def __init__(self, toolbox, llm, max_steps=25, max_repairs=3,
                 max_nudges=2, max_improve_nudges=2):
        self.tb = toolbox
        self.llm = llm
        self.max_steps = max_steps
        self.max_repairs = max_repairs
        self.max_nudges = max_nudges
        self.max_improve_nudges = max_improve_nudges
        self.trace = []

    # ------------------------------------------------------------------
    def _log(self, kind, **kw):
        self.trace.append({"event": kind, **kw})

    def _branch_table(self):
        rows = [f"{bid}: {d['from']} - {d['to']}"
                + (" [TIE, open]" if not self.tb.net.closed[bid] else "")
                for bid, d in sorted(self.tb.net.branches.items())]
        return "\n".join(rows)

    # ------------------------------------------------------------------
    def diagnose(self):
        alog = self.tb.get_alarm_log()
        user = ("INCIDENT INFORMATION\nAlarms:\n"
                + "\n".join(f"- {a}" for a in alog["alarms"]) + "\n"
                + ("Crew reports:\n" + "\n".join(f"- {r}" for r in alog["crew_reports"]) + "\n"
                   if alog["crew_reports"] else "")
                + f"\nBranch table (branch_id: from - to):\n{self._branch_table()}")
        resp = self.llm.chat([{"role": "system", "content": prompts.DIAGNOSIS_V1},
                              {"role": "user", "content": user}])
        diag = _extract_json(resp["content"]) or {
            "suspected_branch": None, "suspected_buses": [],
            "confidence": "low", "rationale": "unparseable diagnosis"}
        self._log("diagnosis", output=diag, raw=resp["content"])
        return diag

    # ------------------------------------------------------------------
    def plan(self, diagnosis):
        pf0 = self.tb.run_power_flow()
        alog = self.tb.get_alarm_log()
        net = self.tb.net
        open_sw = [f"{bid}(bus{d['from']}-bus{d['to']})"
                   for bid, d in sorted(net.branches.items())
                   if not net.closed[bid] and bid not in net.faulted]
        brief = ("SITUATION BRIEF\n"
                 f"Diagnosis agent output: {json.dumps(diagnosis)}\n"
                 f"Initial power flow: {json.dumps(pf0)}\n"
                 f"OPEN switchable branches (tie candidates you may close): "
                 f"{', '.join(open_sw) or 'none'}\n"
                 + "Grid-forming DERs: " + (", ".join(
                     f"{n}@bus{d['bus']}({d['p_max_kw']:.0f}kW,"
                     f"island_mode={'ON' if d.get('island_mode', True) else 'OFF'})"
                     for n, d in net.ders.items() if d["grid_forming"])
                     or "none") + "\n"
                 "Alarms:\n" + "\n".join(f"- {a}" for a in alog["alarms"] + alog["crew_reports"])
                 + f"\nVoltage limits: {self.tb.v_min}-{self.tb.v_max} pu.\n"
                   "Restore service now. Use tools; finish with FINAL_PLAN.")
        messages = [{"role": "system", "content": prompts.PLANNER_V1},
                    {"role": "user", "content": brief}]
        repairs = nudges = steps = tool_calls = improve_nudges = 0
        budget_warned = False
        feasible, final_text = False, ""

        while steps < self.max_steps:
            steps += 1
            if not budget_warned and steps >= self.max_steps - 5:
                budget_warned = True
                messages.append({"role": "user", "content":
                    "WARNING: only ~5 steps remain. Stop exploring. "
                    "Finalize your switching plan and output FINAL_PLAN now."})
            resp = self.llm.chat(messages, tools=TOOL_SPECS)
            messages.append(assistant_msg(resp))

            if resp["tool_calls"]:
                for call in resp["tool_calls"]:
                    out = dispatch(self.tb, call["name"], call["args"])
                    tool_calls += 1
                    self._log("tool_call", step=steps, name=call["name"],
                              args=call["args"], result=json.loads(out))
                    messages.append(tool_msg(call, out))
                continue

            text = resp["content"] or ""
            if "FINAL_PLAN" in text:
                verdict = self.tb.check_constraints()
                self._log("verifier_gate", step=steps, verdict=verdict)
                if verdict["feasible"]:
                    unserved = verdict.get("unserved_load_kw") or 0
                    if unserved > 1e-6 and improve_nudges < self.max_improve_nudges:
                        improve_nudges += 1
                        pf_now = self.tb.run_power_flow()
                        self._log("improve_nudge", step=steps,
                                  unserved_kw=unserved,
                                  de_energized=pf_now.get("de_energized_buses", []))
                        messages.append({"role": "user", "content":
                                         prompts.IMPROVE_MSG.format(
                                             kw=unserved,
                                             buses=pf_now.get("de_energized_buses", []))})
                        continue
                    feasible, final_text = True, text
                    break
                repairs += 1
                if repairs > self.max_repairs:
                    final_text = text
                    break
                messages.append({"role": "user", "content":
                                 prompts.REPAIR_MSG.format(
                                     violations="\n".join(verdict["violations"]),
                                     left=self.max_repairs - repairs + 1)})
                continue

            nudges += 1
            if nudges > self.max_nudges:
                break
            messages.append({"role": "user", "content":
                             "Continue: call a tool, or output FINAL_PLAN."})

        pf = self.tb.run_power_flow()
        return {"feasible": feasible, "final_text": final_text,
                "repairs_used": repairs, "improve_nudges_used": improve_nudges,
                "steps": steps,
                "n_tool_calls": tool_calls,
                "switch_ops": list(self.tb.action_log),
                "n_switch_ops": len(self.tb.action_log),
                "final_power_flow": pf}

    # ------------------------------------------------------------------
    def report(self, diagnosis, plan):
        user = ("Diagnosis: " + json.dumps(diagnosis) + "\n"
                "Executed switching actions: " + json.dumps(plan["switch_ops"]) + "\n"
                "Final power flow: " + json.dumps(plan["final_power_flow"]))
        resp = self.llm.chat([{"role": "system", "content": prompts.REPORTER_V1},
                              {"role": "user", "content": user}])
        self._log("report", text=resp["content"])
        return resp["content"]

    # ------------------------------------------------------------------
    def run(self):
        diagnosis = self.diagnose()
        plan = self.plan(diagnosis)
        final_check = self.tb.check_constraints()
        report = self.report(diagnosis, plan)
        truth = self.tb.scenario.get("truth", {})
        result = {
            "diagnosis": diagnosis,
            "diagnosis_correct": (diagnosis.get("suspected_branch")
                                  == truth.get("fault_branch")),
            **plan,
            "plan_accepted": plan["feasible"],
            "final_state_feasible": final_check["feasible"],
            "restored_pct": (100.0 if truth.get("interrupted_load_kw", 0) == 0
                             else 100.0 * (1 - plan["final_power_flow"]
                                           .get("unserved_load_kw", 0)
                                           / truth["interrupted_load_kw"])),
            "report": report,
        }
        self._log("summary", result={k: v for k, v in result.items()
                                     if k != "report"})
        return result

    def save_trace(self, path):
        with open(path, "w") as f:
            json.dump(self.trace, f, indent=1)
