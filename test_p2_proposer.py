"""
Offline test of the REAL proposer pipeline (llm_proposer.SequentialProposer)
with a scripted FakeLLM -- validates, on real 33-bus physics, that:

  - qwen3-style <think> blocks are stripped before parsing
  - the LAST valid JSON in a reply wins; "action"/string-branch are normalized
  - a malformed reply becomes an OPERATIONAL counterexample and flows through
    the same replan loop (self-correction covers format errors too)
  - the guided counterexample text actually reaches the LLM's message thread
  - the conversation thread stays well-formed (system first, roles alternate)

No network access needed; the live run is `python3 run_episode.py`.
"""
from network_data import DistributionNetwork
from llm_proposer import SequentialProposer, extract_action
from sequential_runner import run_restoration, FaultSchedule
from rollback import Budgets


# ------------------------- unit checks: extract_action -------------------------
assert extract_action('<think>long reasoning...</think> {"act":"close","branch":33}') \
    == {"act": "close", "branch": 33}
assert extract_action('format is {"act": ...}. Final: {"act":"open","branch":"27"}') \
    == {"act": "open", "branch": 27}          # last valid JSON wins, str->int
assert extract_action('{"action":"enable_der","der":"DG1"}') \
    == {"act": "enable_der", "der": "DG1"}    # alias key accepted
assert extract_action("I think closing branch 33 is best.") is None
# thinking models: parse ONLY what follows the closing tag, so a JSON *example*
# quoted inside the reasoning can never be mistaken for the action
assert extract_action('reasoning: maybe {"act":"close","branch":99} ...</think>'
                      '{"act":"open","branch":27}') == {"act": "open", "branch": 27}
# a reply that is pure prose (what qwen3:4b does without constrained decoding)
assert extract_action("Final Answer: Close branch 33.") is None
assert extract_action('{"act":"close"}') is None            # missing branch
assert extract_action('{"act":"fly","branch":3}') is None   # unknown verb
print("extract_action unit checks: PASS")


# ------------------------- full pipeline with a FakeLLM -------------------------
class FakeLLM:
    """Same .chat(messages) contract as llm_backend.ChatLLM."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen_user_msgs = []

    def chat(self, messages, tools=None):
        self.seen_user_msgs.extend(m["content"] for m in messages
                                   if m["role"] == "user")
        return {"content": self.replies.pop(0), "tool_calls": [], "usage": {}}


fake = FakeLLM([
    # step 0, attempt 1: think-block + bad action -> VOLTAGE counterexample
    '<think>tie 33 connects 8-21, looks direct</think>\n{"act": "close", "branch": 33}',
    # step 0, replan 1: malformed reply -> invalid_format -> OPERATIONAL CE
    'Let me reconsider the sectionalizing options first.',
    # step 0, replan 2: alias key + string branch -> normalized -> COMMIT
    '{"action": "open", "branch": "27"}',
    # step 1: pick up buses 28..33 via tie 25-29 -> COMMIT
    '{"act": "close", "branch": 37}',
    # step 2: stop
    '{"act": "done"}',
])

net = DistributionNetwork()
net.load_scale = 0.55
net.add_der("DG1", bus=31, p_kw=100.0, grid_forming=True, p_max_kw=150.0)
net.ders["DG1"]["island_mode"] = False

proposer = SequentialProposer(fake, net, verbose=False)
ep = run_restoration(net, FaultSchedule(initial_faults=[5]), proposer,
                     budgets=Budgets(max_steps=6, max_replans_per_step=3))

for r in ep.records:
    print(f"  step {r.step:>2} {r.phase:<8} {str(r.proposal)[:56]:<56} replans={r.n_replans}")

assert ep.status == "DONE"
assert ep.feasible_throughout is True
assert ep.n_commits == 2                    # open 27, close 37
assert ep.n_replans == 2                    # voltage CE + format CE
assert proposer.n_calls == 5
assert proposer.n_parse_failures == 1
# guided physics reached the model's thread:
assert any("under-voltage" in m for m in fake.seen_user_msgs)
# the format failure was fed back through the SAME loop:
assert any("invalid_format" in m or "unknown action" in m
           for m in fake.seen_user_msgs)
# thread well-formed: system first, then strict user/assistant alternation
msgs = proposer.messages
assert msgs[0]["role"] == "system"
roles = [m["role"] for m in msgs[1:]]
assert all(r == ("user" if i % 2 == 0 else "assistant")
           for i, r in enumerate(roles))
# the model is TOLD what its last committed action did (progress feedback)
assert any("last committed action" in m and "changed served load" in m
           for m in fake.seen_user_msgs)
# commit telemetry reached the model (honest operator feedback)
assert any("no electrical effect" in m for m in fake.seen_user_msgs)   # after open 27
assert any("+440.0 kW" in m for m in fake.seen_user_msgs)               # after close 37
assert any("best certified served so far" in m for m in fake.seen_user_msgs)
# system prompt carries the static network facts the model needs
sp = msgs[0]["content"]
assert "33:8-21" in sp and "37:25-29" in sp and "DG1" in sp and "150 kW" in sp

# ------------------------- transient-failure resilience -------------------------
class FlakyLLM:
    """Fails the first call with a timeout, then behaves like the inner fake."""
    def __init__(self, inner):
        self.inner, self.tripped = inner, False
    def chat(self, messages, tools=None):
        if not self.tripped:
            self.tripped = True
            raise TimeoutError("simulated timeout")
        return self.inner.chat(messages, tools)

flaky = FlakyLLM(FakeLLM(['{"act": "open", "branch": 27}',
                          '{"act": "close", "branch": 37}',
                          '{"act": "done"}']))
net2 = DistributionNetwork(); net2.load_scale = 0.55
net2.add_der("DG1", bus=31, p_kw=100.0, grid_forming=True, p_max_kw=150.0)
net2.ders["DG1"]["island_mode"] = False
p3 = SequentialProposer(flaky, net2, verbose=False, retry_sleep=0.0)
ep3 = run_restoration(net2, FaultSchedule(initial_faults=[5]), p3,
                      budgets=Budgets(max_steps=4, max_replans_per_step=2))
assert ep3.status == "DONE" and ep3.n_commits == 2
assert p3.n_retries == 1
print("flaky-LLM resilience: episode survived a timeout via retry")

# ------------------------- payload cap reaches the wire -------------------------
import json as _json
import llm_backend

class _FakeResp:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self):
        return _json.dumps({"choices": [{"message":
                {"content": '{"act": "done"}'}}], "usage": {}}).encode()

_captured = {}
def _fake_urlopen(req, timeout=None):
    _captured.update(_json.loads(req.data.decode()))
    return _FakeResp()

_orig = llm_backend.urllib.request.urlopen
llm_backend.urllib.request.urlopen = _fake_urlopen
try:
    from llm_proposer import response_format_for
    llm = llm_backend.ChatLLM("http://x/v1", model="qwen3:4b",
                              think=False, max_tokens=800,
                              reasoning_effort="none",
                              response_format=response_format_for("schema"))
    llm.chat([{"role": "user", "content": "hi"}])
finally:
    llm_backend.urllib.request.urlopen = _orig
assert _captured.get("max_tokens") == 800
# THE switch that actually works on Ollama's /v1 (the native `think` field is
# ignored there; without this, thinking stays ON and `content` comes back EMPTY)
assert _captured.get("reasoning_effort") == "none"
# constrained decoding: without it, small models answer in prose
rf = _captured.get("response_format")
assert rf and rf["type"] == "json_schema"
props = rf["json_schema"]["schema"]["properties"]
assert set(props["act"]["enum"]) == {"open", "close", "enable_der",
                                     "disable_der", "done"}
print("payload check: reasoning_effort=none + json_schema reach the wire")

# ---- thinking-only reply: content empty, action lives in `reasoning` ----
class ThinkingOnlyLLM:
    """Reproduces Ollama's behaviour with thinking ON: content == ''."""
    def __init__(self): self.n = 0
    def chat(self, messages, tools=None):
        self.n += 1
        return {"content": "",
                "reasoning": 'let me think... I will open 27. {"act":"open","branch":27}',
                "finish_reason": "stop", "tool_calls": [], "usage": {}}

tnet = DistributionNetwork(); tnet.load_scale = 0.55
tnet.add_der("DG1", bus=31, p_kw=100.0, grid_forming=True, p_max_kw=150.0)
tnet.ders["DG1"]["island_mode"] = False
tp = SequentialProposer(ThinkingOnlyLLM(), tnet, verbose=False)
act = tp.propose({"served_kw": 1.0, "unserved_kw": 1.0, "de_energized_buses": [],
                  "faulted_branches": [5], "open_branches": [5], "ders": {},
                  "last_action_effect": "", "best_served_kw": 0.0}, [])
assert act == {"act": "open", "branch": 27}      # recovered, not dropped
assert tp.n_empty_content == 1 and tp.n_reasoning_fallback == 1
assert tp.n_parse_failures == 0
print("thinking-only reply: action recovered from `reasoning` (not silently dropped)")

print("\nALL PROPOSER TESTS PASSED  ✓  real-LLM pipeline is wired and robust")
