import logging
import os
import subprocess
import time
from functools import lru_cache

import anthropic

from .knowledge import TOOLS_BY_MODE, run_tool
from .prompts import ENGINE_PROMPT, get_prompt, get_prompt_record
from .turn_log import check_reply, extract_log

logger = logging.getLogger("api.engine")

CLAUDE_MODEL = "claude-opus-5-5"
CLAUDE_EFFORT = "medium"
MAX_TOOL_ROUNDS = 3

# USD per million tokens, for the per-turn cost estimate in the run trace:
# (input, output, cache read, cache write). A fallback model can answer a turn,
# so the model that actually ran picks the row; an unknown model has no estimate.
PRICES_PER_MTOK = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20, 2.50),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
    "claude-fable-5-1": (10.00, 50.00, 0.25, 12.50),
}


@lru_cache(maxsize=1)
def _local_git() -> dict:
    # Read once per server start: the dev server restarts when the code
    # changes, so the answer holds until then. "dirty" means the code that ran
    # differs from the commit (uncommitted edits), so the hash alone doesn't
    # describe it. No git (or not a checkout) -> all None.
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()

    try:
        return {
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "commit": git("rev-parse", "--short=7", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        }
    except Exception:
        return {"branch": None, "commit": None, "dirty": None}


def get_runtime() -> dict:
    # Where this turn ran, so every run in an experiment can be checked to be
    # on the same code. Vercel sets these on every deployment (a deployment
    # is built from a commit, so it is never dirty); locally they come from git.
    commit = os.environ.get("VERCEL_GIT_COMMIT_SHA")
    if commit:
        return {
            "env": os.environ.get("VERCEL_ENV"),
            "branch": os.environ.get("VERCEL_GIT_COMMIT_REF"),
            "commit": commit[:7],
            "dirty": False,
        }
    return {"env": "local", **_local_git()}


def get_engine_prompt() -> str:
    # The newest version saved from /admin, else prompts/engine.md. Read on
    # every request, so an edit applies to the very next message.
    return get_prompt(ENGINE_PROMPT)


def _estimate_cost(model: str, usage: dict) -> float | None:
    prices = PRICES_PER_MTOK.get(model)
    if prices is None:
        return None
    input_price, output_price, cache_read_price, cache_write_price = prices
    return round(
        (
            usage["input_tokens"] * input_price
            + usage["output_tokens"] * output_price
            + usage["cache_read_input_tokens"] * cache_read_price
            + usage["cache_creation_input_tokens"] * cache_write_price
        )
        / 1_000_000,
        5,
    )


def generate_reply(
    client: anthropic.Anthropic,
    messages: list[dict],
    knowledge_mode: str = "none",
    system_suffix: str | None = None,
    module: dict | None = None,
    states_module: dict | None = None,
) -> dict:
    """Runs one agent turn: the engine prompt + conversation, plus whichever
    knowledge tool the mode allows. Returns the reply text, every tool call,
    and a trace of how the reply came about (prompt version, thinking
    summaries, tokens, latency, cost) for the run-details panel.

    `system_suffix` is appended to the engine prompt - the client's memory in
    the chat, and prompt variants in the test scripts. `module` is the prompt
    record of an optional module (success analysis); its text goes right after
    the engine prompt. `states_module` is the conversation-states module, which
    has the agent open its reply with a <log> block; the log is cut out of the
    reply and returned in the trace, with simple checks on the reply."""
    started = time.monotonic()
    tools = TOOLS_BY_MODE[knowledge_mode]
    prompt_record = get_prompt_record(ENGINE_PROMPT)
    system = "\n\n".join(
        part
        for part in (
            prompt_record["content"],
            module and module["content"],
            states_module and states_module["content"],
            system_suffix,
        )
        if part
    )
    messages = list(messages)
    # How many conversation messages Claude was given (this one included),
    # before any tool round adds to the list.
    history_messages = len(messages)
    tool_calls = []
    thinking = []
    # Text from every round: the log may come before a tool call, in an
    # earlier round than the reply itself.
    texts = []
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    rounds = 0

    # Claude decides whether to call a tool; each call is run here and its
    # result sent back, until Claude answers in text. On the last round
    # tools are switched off, so the turn always ends with a reply.
    for round_number in range(MAX_TOOL_ROUNDS + 1):
        tool_params = {}
        if tools:
            tool_params["tools"] = tools
            if round_number == MAX_TOOL_ROUNDS:
                tool_params["tool_choice"] = {"type": "none"}
        # fallbacks="default" re-runs a request the safety classifiers decline
        # on a fallback model inside the same call, instead of just stopping.
        # display="summarized" returns a readable summary of Claude's thinking
        # (the full reasoning is never exposed); it doesn't change what is billed.
        response = client.beta.messages.create(
            model=CLAUDE_MODEL,
            system=system,
            max_tokens=16000,
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": CLAUDE_EFFORT},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=messages,
            **tool_params,
        )
        rounds += 1
        for key in usage:
            usage[key] += getattr(response.usage, key, None) or 0
        thinking += [block.thinking for block in response.content if block.type == "thinking" and block.thinking]
        texts.append("".join(block.text for block in response.content if block.type == "text"))
        if response.stop_reason != "tool_use":
            break

        # The full content (thinking blocks included) goes back unchanged.
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                result_text, record = run_tool(block.name, block.input)
                tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result_text})
                tool_calls.append({"name": block.name, "input": block.input, "output": record})
            except Exception as exc:
                logger.exception("Tool %s failed", block.name)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": f"Error: {exc}", "is_error": True}
                )
                tool_calls.append({"name": block.name, "input": block.input, "error": str(exc)})
        messages.append({"role": "user", "content": tool_results})

    turn_log, _ = extract_log("\n".join(texts))
    if response.stop_reason == "refusal":
        content = "(Claude declined to answer this message.)"
    else:
        _, content = extract_log(texts[-1])

    trace = {
        "model": response.model,
        "effort": CLAUDE_EFFORT,
        "stop_reason": response.stop_reason,
        "runtime": get_runtime(),
        "prompt": {
            "source": prompt_record["source"],
            "created_at": prompt_record["created_at"],
            "note": prompt_record["note"],
        },
        # Which version of the success-analysis module was in the prompt, if any.
        "success_module": module
        and {"source": module["source"], "created_at": module["created_at"], "note": module["note"]},
        "states_module": states_module
        and {"source": states_module["source"], "created_at": states_module["created_at"], "note": states_module["note"]},
        "turn_log": turn_log,
        "checks": check_reply(content, turn_log, log_expected=states_module is not None),
        "system_suffix": system_suffix,
        "knowledge_mode": knowledge_mode,
        "history_messages": history_messages,
        "api_calls": rounds,
        "thinking": thinking,
        "usage": usage,
        "cost_usd": _estimate_cost(response.model, usage),
        "latency_s": round(time.monotonic() - started, 2),
    }
    return {
        "content": content,
        "model": response.model,
        "stop_reason": response.stop_reason,
        "tool_calls": tool_calls,
        "trace": trace,
    }
