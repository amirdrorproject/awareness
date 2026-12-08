"""The turn log: v10's internal-movement fields, filled by a separate call
after the agent's reply.

The agent itself writes no log. Asking it to write out its considerations
before replying had Anthropic block many turns as reasoning extraction, and
fields the agent fills before replying also act on it as instructions (Amir,
"השפעת המודולים", Nov 2026). So a separate call reads the conversation and
the reply and records what can be seen in them; the agent never sees the
fields. What the code records itself (prompt version, chunk ids, turn
number, time) is in the reply's trace as turn_meta (api/engine.py).

Runs after every reply, whatever the research switch says: this is the log
the backend agent will read.
"""

import anthropic
from pydantic import BaseModel

from .observer import _run, _transcript
from .turn_log import FIELDS_V10, REPLY_ROLES, is_set

TURN_LOG_PROMPT = "turn_log"
TURN_LOG_EFFORT = "medium"


class TurnRecord(BaseModel):
    # Keys and order follow turn_log.FIELDS_V10.
    requested: str
    bridge: str
    client_style: str
    readiness: str
    open_threads: str
    reply_role: str
    hypothesis: str
    loose_end: str
    existing_tool: str
    value_signal: str
    tool_unit: str
    exception: str


assert list(TurnRecord.model_fields) == list(FIELDS_V10.values())


def _format_tools(tool_calls: list[dict] | None) -> str:
    if not tool_calls:
        return "לא נשלפו יחידות מהספרייה."
    lines = []
    for call in tool_calls:
        hits = (call.get("output") or {}).get("hits") or []
        titles = ", ".join(hit.get("title") or hit.get("id") or "" for hit in hits)
        lines.append(f"- {call.get('name')}: {titles or 'בלי תוצאות'}")
    return "\n".join(lines)


def record_turn(client: anthropic.Anthropic, messages: list[dict], reply: str, tool_calls: list[dict] | None = None) -> dict:
    """`messages` is the conversation up to and including the client message
    the reply answers. Returns the log in the same shape as a parsed log
    (api/turn_log.py), plus how the call ran."""
    content = (
        f"השיחה עד הודעת הלקוח האחרונה:\n\n{_transcript(messages)}\n\n---\n\n"
        f"התגובה של הסוכן:\n\n{reply}\n\n---\n\n"
        f"יחידות שהסוכן שלף מהספרייה בתור הזה:\n{_format_tools(tool_calls)}\n\n---\n\n"
        "תעד את התור."
    )
    result = _run(client, TURN_LOG_PROMPT, content, TurnRecord, effort=TURN_LOG_EFFORT)
    fields = {key: result[key] for key in FIELDS_V10.values()}
    return {
        **fields,
        "version": "v10",
        "source": "separate_call",
        "role_type": next((r for r in REPLY_ROLES if fields["reply_role"].startswith(r)), None),
        "has_exception": is_set(fields["exception"]),
        "states": [],
        "move_type": None,
        "raw": "\n".join(f"{label}: {fields[key]}" for label, key in FIELDS_V10.items()),
        "meta": result["meta"],
    }
