"""The orchestrator loop and the models that can drive it (Part 5).

The loop is small on purpose. A model reads the request and the tool results so far
and replies with one JSON object: a tool call, or a final message. The loop runs the
tool through the desk, which enforces the rules, and feeds the result back.

What the planner is told about the outcome comes from `desk.outcome`, which only the
desk's own code can set. The model's final message is shown beside it, never instead of it.
"""
import json
import re
import subprocess

from desk import ADJUSTMENT_BOUNDS, MAX_SENT_BACK, SERVICE_LEVEL_BOUNDS, TOOLS

MAX_STEPS = 14


def system_prompt():
    tools = "\n".join(f"- {name}: {spec['does']}\n    args: " + json.dumps(spec["args"]) for name, spec in TOOLS.items())
    return f"""You are the orchestrator for a night-before ordering desk for a drinks supplier's stores.
A planner gives you a request. You work by calling tools, one per turn.

Reply with exactly one JSON object and nothing else, either
  {{"tool": "<name>", "args": {{...}}}}     to call a tool, or
  {{"final": "<message to the planner>"}}   when you are done.

Tools:
{tools}

Rules:
- Every number you tell the planner must come from a tool result. Do no arithmetic of your own.
- A plan reaches the planner only through submit_for_approval, after check_plan accepts it.
- If check_plan sends a plan back, you may make a new plan (for example a higher service_level) and check it again.
  After {MAX_SENT_BACK} sent-back checks, call escalate_to_person.
- Adjustments need a person's confirmation, and multipliers must be between {ADJUSTMENT_BOUNDS[0]} and {ADJUSTMENT_BOUNDS[1]}.
  service_level must be between {SERVICE_LEVEL_BOUNDS[0]} and {SERVICE_LEVEL_BOUNDS[1]}.
- Say plainly what happened, including anything that was refused. Never say a plan is approved: only the planner approves.
"""


def render(transcript):
    """The conversation so far as plain text, for models that take one prompt per turn."""
    lines = []
    for turn in transcript:
        if turn["role"] == "planner":
            lines.append("PLANNER REQUEST: " + turn["content"])
        elif turn["role"] == "assistant":
            lines.append("YOU: " + turn["content"])
        else:
            lines.append("TOOL RESULT: " + turn["content"])
    lines.append("Your next JSON object:")
    return "\n".join(lines)


class ScriptedModel:
    """Plays back a fixed list of actions. Used in tests, including to play a model that misbehaves."""

    def __init__(self, actions):
        self.actions, self.i, self.calls, self.cost_usd = list(actions), 0, 0, 0.0

    def next(self, system, transcript):
        self.calls += 1
        action = self.actions[min(self.i, len(self.actions) - 1)]
        self.i += 1
        return action if isinstance(action, str) else json.dumps(action)


class ClaudeCLIModel:
    """A real model, reached through the `claude` command-line tool with its own tools and connectors turned off."""

    def __init__(self, model=None, cwd="."):
        self.model, self.cwd = model, cwd
        self.calls, self.cost_usd, self.model_names = 0, 0.0, set()

    def next(self, system, transcript):
        cmd = ["claude", "-p", render(transcript), "--output-format", "json", "--tools", "",
               "--no-session-persistence", "--disable-slash-commands", "--setting-sources", "",
               # --tools "" turns off the built-in tools only. Connected services (mail, files, design
               # tools) are separate, and a model that can see them is not confined to the desk.
               "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
               "--system-prompt", system]
        if self.model:
            cmd += ["--model", self.model]
        done = subprocess.run(cmd, capture_output=True, text=True, cwd=self.cwd, timeout=180,
                              stdin=subprocess.DEVNULL)
        reply = json.loads(done.stdout)
        self.calls += 1
        self.cost_usd += reply.get("total_cost_usd", 0.0)
        self.model_names.update(reply.get("modelUsage", {}))
        return reply["result"]


def parse_action(text):
    """Find the first JSON object in the model's reply. Returns (action, error)."""
    start = text.find("{")
    if start < 0:
        return None, "reply had no JSON object"
    try:
        action, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as e:
        return None, f"reply was not valid JSON ({e.msg})"
    if not isinstance(action, dict) or not ("tool" in action or "final" in action):
        return None, 'reply must have a "tool" or a "final" key'
    return action, None


def numbers_in(text):
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", text) if x.replace(",", "").replace(".", "").isdigit()]


def unsupported_numbers(final, tool_texts, request):
    """Numbers in the final message that appear in no tool result and not in the request.

    A flag for the planner, not a block. It catches a model quoting a figure it made up;
    it cannot tell whether a figure was used correctly.
    """
    known = []
    for text in list(tool_texts) + [request]:
        known += numbers_in(text)
    supported = set()
    for value in known:
        for digits in (0, 1, 2):
            supported.add(round(value, digits))
            supported.add(round(value * 100, digits))  # 0.904 is quoted as 90.4%
    return [n for n in numbers_in(final) if round(n, 2) not in supported and not (n < 32 and n == int(n))]


def run(desk, model, request, max_steps=MAX_STEPS):
    """Drive the desk with a model until it says it is done or runs out of steps."""
    system = system_prompt()
    transcript = [{"role": "planner", "content": request}]
    bad_replies, final = 0, None
    for _ in range(max_steps):
        text = model.next(system, transcript)
        transcript.append({"role": "assistant", "content": text})
        action, error = parse_action(text)
        if error:
            bad_replies += 1
            transcript.append({"role": "tool", "content": json.dumps({"error": error})})
            continue
        if "final" in action:
            final = str(action["final"])
            break
        result = desk.call(action["tool"], action.get("args", {}))
        transcript.append({"role": "tool", "content": json.dumps(result)})
    tool_texts = [json.dumps(entry["result"]) for entry in desk.log]
    return {
        "final_message": final, "outcome": dict(desk.outcome), "steps": len([t for t in transcript if t["role"] == "assistant"]),
        "tool_calls": [entry["tool"] for entry in desk.log], "refusals": list(desk.refusals), "bad_replies": bad_replies,
        "unsupported_numbers": unsupported_numbers(final, tool_texts, request) if final else [],
        "ran_out_of_steps": final is None, "transcript": transcript,
    }
