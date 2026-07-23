"""
SequentialProposer (Paper 2): the real LLM proposer for the sequential runner.

Thin, backend-agnostic wrapper over Paper-1's ChatLLM (Ollama local or any
OpenAI-compatible gateway). Maintains ONE running conversation per episode so
the model keeps its own context; the runner injects verifier counterexamples
into that thread via replan().

Protocol with the model: one action per reply, as a single flat JSON object:
    {"act": "close", "branch": 33}
    {"act": "open", "branch": 27}
    {"act": "enable_der", "der": "DG1"}     {"act": "disable_der", "der": "DG1"}
    {"act": "done"}

Robustness: qwen3-style <think>...</think> blocks are stripped; the LAST valid
JSON object in the reply wins; "action" is accepted as an alias of "act";
branch ids arriving as strings are coerced to int. If no valid action can be
extracted, the proposer returns {"act": "invalid_format", ...} -- the runner
turns that into an OPERATIONAL counterexample, so a malformed reply flows
through the SAME self-correction loop as a physics violation.
"""
from __future__ import annotations

import json
import re
import time

VALID_ACTS = {"open", "close", "enable_der", "disable_der", "done"}

# Constrained-decoding schema: the model can only emit a well-formed action.
ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "act": {"type": "string",
                "enum": ["open", "close", "enable_der", "disable_der", "done"]},
        "branch": {"type": "integer"},
        "der": {"type": "string"},
    },
    "required": ["act"],
}


def response_format_for(mode: str):
    """mode: 'schema' (strict) | 'object' (any JSON) | 'off'."""
    if mode == "schema":
        return {"type": "json_schema",
                "json_schema": {"name": "restoration_action",
                                "strict": True,
                                "schema": ACTION_SCHEMA}}
    if mode == "object":
        return {"type": "json_object"}
    return None

SEQUENTIAL_OPERATOR_V1 = """You are the restoration operator of a radial \
power distribution network. A permanent fault has de-energized part of the \
network. You restore service ONE action at a time; after each action an exact \
load-flow verifier either COMMITS it or REJECTS it with the violated \
constraints, and you then propose a revised action.

GOAL, in strict priority order:
1. Re-energize as much load as possible (unserved_kw -> 0 if feasible).
2. Satisfy ALL constraints: radial topology (no loops), bus voltages within \
[{v_min}, {v_max}] pu, grid-forming DER island load within its capacity.
3. Use as few switching operations as possible.

FACTS:
- Faulted branches are locked open and can NEVER be closed.
- Closing a tie between two ENERGIZED buses creates a loop. To pick up only \
part of a de-energized region, first OPEN a sectionalizing branch inside it, \
then close the tie.
- A grid-forming DER serves an island only after enable_der; the island load \
(plus losses) must stay within its capacity.

REPLY FORMAT (strict): exactly ONE flat JSON object per reply, nothing else:
{{"act": "close", "branch": <id>}} | {{"act": "open", "branch": <id>}} | \
{{"act": "enable_der", "der": "<name>"}} | {{"act": "disable_der", "der": "<name>"}} | \
{{"act": "done"}}
Use {{"act": "done"}} only when no further feasible improvement exists.

NETWORK (static):
{topology}
"""


def build_system_prompt(net, v_min: float = 0.95, v_max: float = 1.05) -> str:
    branches = ", ".join(f"{bid}:{d['from']}-{d['to']}"
                         for bid, d in sorted(net.branches.items()))
    ties = sorted(b for b, closed in net.closed.items() if not closed)
    loads = ", ".join(f"{bus}:{p * net.load_scale:.0f}"
                      for bus, (p, _) in sorted(net.base_loads.items()))
    ders = "; ".join(
        f"{name}: bus {g['bus']}, dispatch {g['p_kw']:.0f} kW, "
        f"capacity {g['p_max_kw']:.0f} kW, grid_forming={g['grid_forming']}, "
        f"island_mode={'on' if g.get('island_mode', True) else 'off'}"
        for name, g in net.ders.items()) or "none"
    topology = (f"- branches (id:from-to): {branches}\n"
                f"- normally-open tie branches: {ties}\n"
                f"- bus loads (bus:kW): {loads}\n"
                f"- total load: {net.total_load_kw():.0f} kW\n"
                f"- DERs: {ders}")
    return SEQUENTIAL_OPERATOR_V1.format(v_min=v_min, v_max=v_max,
                                         topology=topology)


def render_observation(obs: dict) -> str:
    ders = "; ".join(f"{k}: bus {v['bus']}, "
                     f"island_mode={'on' if v['island_mode'] else 'off'}"
                     for k, v in obs.get("ders", {}).items()) or "none"
    eff = obs.get("last_action_effect")
    eff_line = f"- last action effect: {eff}\n" if eff else ""

    # Degraded-regime fault information (present only when the structured
    # faulted-branch id is withheld). The proposer must localize from these.
    field_lines = ""
    if obs.get("alarms"):
        field_lines += "- alarms:\n" + "".join(
            f"    * {a}\n" for a in obs["alarms"])
    if obs.get("crew_reports"):
        field_lines += "- crew field reports:\n" + "".join(
            f"    * {r}\n" for r in obs["crew_reports"])

    faulted = obs.get("faulted_branches")
    if faulted is None:
        fault_line = ("- faulted branch: NOT reported by protection; identify "
                      "the out-of-service section from the alarms/reports above. "
                      "(Any branch you propose to close is checked; a faulted "
                      "branch will be rejected with the reason.)\n")
    else:
        fault_line = (f"- faulted branches (locked open, CANNOT be closed): "
                      f"{faulted}\n")

    return ("CURRENT STATE:\n" + eff_line + field_lines + fault_line +
            f"- switchable branches currently OPEN (closable): "
            f"{obs.get('open_branches')}\n"
            f"- de-energized buses: {obs.get('de_energized_buses')}\n"
            f"- served: {obs.get('served_kw'):.1f} kW | "
            f"unserved: {obs.get('unserved_kw'):.1f} kW "
            f"(best certified served so far: {obs.get('best_served_kw', 0.0):.1f} kW)\n"
            f"- DERs: {ders}\n"
            "Propose the SINGLE next action as one JSON object only.")


def extract_action(text: str) -> dict | None:
    """Parse the model reply into an action dict, or None if impossible."""
    if not text:
        return None
    # thinking models emit "<think> ... </think> answer"; some templates drop
    # the opening tag. Parse ONLY what follows the last closing tag, so JSON
    # examples quoted inside the reasoning are never mistaken for the action.
    if re.search(r"</think>", text, flags=re.I):
        text = re.split(r"</think>", text, flags=re.I)[-1]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    best = None
    for cand in re.findall(r"\{[^{}]*\}", text):
        try:
            d = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(d, dict):
            continue
        act = d.get("act", d.get("action"))
        if not isinstance(act, str) or act.strip().lower() not in VALID_ACTS:
            continue
        act = act.strip().lower()
        out = {"act": act}
        if act in ("open", "close"):
            try:
                out["branch"] = int(d.get("branch"))
            except (TypeError, ValueError):
                continue
        elif act in ("enable_der", "disable_der"):
            der = d.get("der", d.get("name"))
            if not isinstance(der, str) or not der.strip():
                continue
            out["der"] = der.strip()
        best = out                      # LAST valid JSON in the reply wins
    return best


class SequentialProposer:
    """propose()/replan() interface expected by sequential_runner.

    NOTE: pass the ChatLLM already configured with
      reasoning_effort="none"                      (thinking off; the native
                                                    `think` field is ignored on
                                                    Ollama's /v1 endpoint), and
      response_format=response_format_for("schema") (constrained decoding).
    Without constrained decoding, small models answer in prose and every reply
    is a parse failure.
    """

    def __init__(self, llm, net, v_min: float = 0.95, v_max: float = 1.05,
                 max_history_msgs: int = 16, verbose: bool = True,
                 nothink: bool = False, retry_sleep: float = 15.0):
        # `nothink` only appends qwen3's /no_think soft switch. The switch that
        # actually works on Ollama's /v1 endpoint is ChatLLM(reasoning_effort=).
        self.llm = llm
        self.verbose = verbose
        self.nothink = nothink   # qwen3 soft switch: append /no_think per turn
        self.retry_sleep = retry_sleep
        self.n_retries = 0
        self.max_history_msgs = max_history_msgs
        self.messages = [{"role": "system",
                          "content": build_system_prompt(net, v_min, v_max)}]
        self.n_calls = 0
        self.n_parse_failures = 0
        self.n_empty_content = 0        # thinking-only replies (content == "")
        self.n_reasoning_fallback = 0   # action recovered from the reasoning field
        self.n_truncated = 0            # finish_reason == "length"

    # ------------------------------------------------ runner interface ----
    def propose(self, obs: dict, history) -> dict:
        self._user(render_observation(obs))
        return self._ask()

    def replan(self, feedback_prompt: str) -> dict:
        self._user(feedback_prompt)
        return self._ask()

    def _user(self, content: str):
        if self.nothink:
            content += "\n/no_think"
        self.messages.append({"role": "user", "content": content})

    # ------------------------------------------------------- internals ----
    def _trim(self):
        if len(self.messages) > 1 + self.max_history_msgs:
            self.messages = [self.messages[0]] + \
                self.messages[-self.max_history_msgs:]

    def _ask(self) -> dict:
        self._trim()
        self.n_calls += 1
        resp = None
        for attempt in range(3):          # transient-failure resilience
            try:
                resp = self.llm.chat(self.messages)
                break
            except (OSError, ValueError) as e:   # timeouts, resets, bad JSON
                if attempt == 2:
                    raise
                self.n_retries += 1
                print(f"    (LLM call failed: {type(e).__name__}: {e}; "
                      f"retry {attempt + 2}/3 in {self.retry_sleep:.0f}s)")
                time.sleep(self.retry_sleep)
        text = (resp.get("content") or "").strip()
        reasoning = (resp.get("reasoning") or "").strip()
        if resp.get("finish_reason") == "length":
            self.n_truncated += 1
        action = extract_action(text)
        if action is None and reasoning:
            # Ollama routes thinking-model output to `reasoning` and can leave
            # `content` empty. The action is still the model's own output, so
            # recover it rather than silently dropping the reply.
            if not text:
                self.n_empty_content += 1
            action = extract_action(reasoning)
            if action is not None:
                self.n_reasoning_fallback += 1
        # keep the thread coherent: store what the model actually committed to
        if text:
            thread_text = text
        elif action is not None:
            thread_text = json.dumps(action)   # recovered from `reasoning`
        else:
            thread_text = "(empty reply)"
        self.messages.append({"role": "assistant", "content": thread_text})
        if self.verbose:
            short = re.sub(r"<think>.*?</think>", "", text or reasoning,
                           flags=re.S | re.I)
            print(f"    LLM> {short.strip()[:110]}")
        if action is None:
            self.n_parse_failures += 1
            return {"act": "invalid_format",
                    "hint": "reply was not a valid action JSON. Valid acts: "
                            "open | close | enable_der | disable_der | done. "
                            'Examples: {"act": "close", "branch": 33} or '
                            '{"act": "enable_der", "der": "DG1"}',
                    "raw": (text or reasoning)[:150]}
        return action
