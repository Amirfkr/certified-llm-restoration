"""
Backend-agnostic chat client (OpenAI /chat/completions wire format).

Works unchanged with:
  - Ollama local      : ChatLLM("http://localhost:11434/v1", model="qwen3:4b")
  - Iran gateways     : ChatLLM("https://api.avalai.ir/v1", api_key=..., model=...)
    (AvalAI / GapGPT / ChatQT are all OpenAI-compatible)
  - Any OpenAI-compatible endpoint.

chat() returns {"content": str|None, "tool_calls": [{"id","name","args"}], "usage": {...}}
Tool schemas are kept in Anthropic style in tools_api.TOOL_SPECS and converted
here, so the same definitions drive every backend.
"""

import json
import urllib.request


def to_openai_tools(specs):
    return [{"type": "function",
             "function": {"name": s["name"],
                          "description": s["description"],
                          "parameters": s["input_schema"]}} for s in specs]


class ChatLLM:
    def __init__(self, base_url, api_key=None, model="qwen3:4b",
                 temperature=0.0, timeout=900, think=None, max_tokens=None,
                 reasoning_effort=None, response_format=None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        # NOTE (verified 2026-07-14): Ollama's OpenAI-compatible
        # /v1/chat/completions IGNORES the native `think` field. Thinking is
        # auto-enabled for thinking-capable models unless `reasoning_effort`
        # is sent ("none" disables it). When thinking is on, the model's
        # tokens go to `message.reasoning` and `message.content` can be EMPTY.
        # Reading only `content` silently drops the reply -> use both.
        self.think = think                      # native /api/chat only
        self.reasoning_effort = reasoning_effort  # "none"|"low"|"medium"|"high"
        self.max_tokens = max_tokens            # 0/None = no cap
        # Constrained decoding: {"type": "json_object"} or
        # {"type": "json_schema", "json_schema": {...}}. Without it, small
        # models answer in prose ("Final Answer: close branch 33") no matter
        # how strictly the prompt demands JSON.
        self.response_format = response_format

    def chat(self, messages, tools=None):
        payload = {"model": self.model, "messages": messages,
                   "temperature": self.temperature}
        if tools:
            payload["tools"] = to_openai_tools(tools)
        if self.think is not None:
            payload["think"] = self.think  # native field; ignored on /v1
        if self.reasoning_effort:           # the one that actually works on /v1
            payload["reasoning_effort"] = self.reasoning_effort
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        if self.response_format:
            payload["response_format"] = self.response_format
        import sys, time
        print(f"  ... calling {self.model} "
              f"({'with' if tools else 'no'} tools, may take a while on "
              f"local hardware) ...", end="", flush=True)
        t0 = time.time()
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.api_key}"}
                        if self.api_key else {})})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode())
        print(f" done in {time.time()-t0:.1f}s", flush=True)
        choice = data["choices"][0]
        msg = choice["message"]
        calls = [{"id": tc.get("id", f"call_{i}"),
                  "name": tc["function"]["name"],
                  "args": json.loads(tc["function"]["arguments"] or "{}")}
                 for i, tc in enumerate(msg.get("tool_calls") or [])]
        # thinking models may put everything in `reasoning`/`reasoning_content`
        reasoning = (msg.get("reasoning") or msg.get("reasoning_content")
                     or msg.get("thinking") or "")
        return {"content": msg.get("content"),
                "reasoning": reasoning,
                "finish_reason": choice.get("finish_reason"),
                "tool_calls": calls,
                "usage": data.get("usage", {}),
                "raw_message": msg}


def assistant_msg(resp):
    """Rebuild the assistant message (with tool calls) for the history."""
    m = {"role": "assistant", "content": resp.get("content") or ""}
    if resp["tool_calls"]:
        m["tool_calls"] = [{"id": c["id"], "type": "function",
                            "function": {"name": c["name"],
                                         "arguments": json.dumps(c["args"])}}
                           for c in resp["tool_calls"]]
    return m


def tool_msg(call, result_json_str):
    return {"role": "tool", "tool_call_id": call["id"],
            "name": call["name"], "content": result_json_str}
