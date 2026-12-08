"""The agent's own log of a turn, and simple checks on the reply it wrote.

From v10 the log documents the internal movement ("התנועה הפנימית"): the
log module (prompts/module_log.md) has the agent open each reply with a
<log> block of the fields below. The log is cut out of the reply before the
client sees it and kept in the run trace. What the code records itself
(prompt version, chunk ids, turn number, time) is kept next to it, in the
trace's turn_meta (api/engine.py).

Logs written under v8's conversation-states module have other fields; they
are still parsed, so traces collected before v10 keep reading. The checks
are plain code - no model call.
"""

import re

LOG_PATTERN = re.compile(r"<log>(.*?)</log>\s*", re.DOTALL)

# v10 line label -> key in the trace, in the order the module asks for them.
FIELDS_V10 = {
    "מה הלקוח ביקש": "requested",
    "גשר": "bridge",
    "סגנון הלקוח": "client_style",
    "בשלות": "readiness",
    "חוטים פתוחים": "open_threads",
    "תפקיד התגובה": "reply_role",
    "השערה": "hypothesis",
    "קצה חוט": "loose_end",
    "כלי שהלקוח כבר משתמש בו": "existing_tool",
    "סימן ערך מהלקוח": "value_signal",
    "כלי ויחידה": "tool_unit",
    "חריג": "exception",
}

# v8 labels, for traces collected before v10.
FIELDS_V8 = {
    "מצב": "state",
    "מאפיינים": "observed",
    "משימה": "task",
    "תנועה": "move",
    "הימנעות": "avoid",
    "השערה על המצב": "hypothesis",
    # The label before Nov 2026 ("a hypothesis you hold and don't show").
    "השערה מוחזקת": "held_hypothesis",
}

# Every label either version may write (used to parse and to show a log).
FIELDS = {**FIELDS_V10, **FIELDS_V8}

# The response roles v10 names; the agent may also write another in its own words.
REPLY_ROLES = [
    "יצירת מגע",
    "השלמת תמונה",
    "פתיחת מבט פנימי",
    "פתיחת דלת לחשיבה אסטרטגית",
    "מעבר לכלי",
]

# v8 moves and state letters, still derived for old logs.
MOVES = [
    "הקשבה",
    "הכרה במורכבות",
    "בירור",
    "הצעת השערה",
    "העמקה",
    "התרוממות לתמונה רחבה",
    "חיבור בין פרטים",
    "התקדמות לפעולה",
]
STATE_LETTERS = "אבגדה"

NONE_VALUES = {"אין", "אין.", "—", "-"}


def _is_set(value: str | None) -> bool:
    return bool(value) and value.strip() not in NONE_VALUES


def extract_log(text: str) -> tuple[dict | None, str]:
    """Splits the reply into (log, text the client sees). The log is None
    when the agent didn't write one."""
    match = LOG_PATTERN.search(text)
    if match is None:
        return None, text
    raw = match.group(1).strip()
    fields = {}
    for line in raw.splitlines():
        label, sep, value = line.partition(":")
        key = FIELDS.get(label.strip())
        if sep and key:
            fields[key] = value.strip()
    is_v10 = any(key in fields for key in FIELDS_V10.values() if key != "hypothesis")
    log = {
        **fields,
        "version": "v10" if is_v10 else "v8",
        # The v10 role the reply_role line starts with, if any (None = another role).
        "role_type": next((r for r in REPLY_ROLES if fields.get("reply_role", "").startswith(r)), None),
        "has_exception": _is_set(fields.get("exception")),
        # v8 only; empty for v10 logs.
        "states": sorted(set(re.findall(f"([{STATE_LETTERS}])[׳']", fields.get("state", "")))),
        "move_type": next((m for m in MOVES if fields.get("move", "").startswith(m)), None),
        # Sent back with the reply in the history, so the agent keeps its own
        # earlier logs (open threads, held hypotheses) from turn to turn.
        "raw": raw,
    }
    return log, (text[: match.start()] + text[match.end() :]).strip()


def check_reply(reply: str, log: dict | None, log_expected: bool) -> dict:
    """What the reply actually did, and the simple deviations in it."""
    words = len(reply.split())
    flags = []
    if log_expected:
        if log is None:
            flags.append("לא נכתב לוג")
        else:
            # "אין" is a valid value; only a missing line counts.
            missing = [label for label, key in FIELDS_V10.items() if not log.get(key)]
            if missing:
                flags.append(f"חסרים בלוג: {', '.join(missing)}")
    if log and log.get("has_exception"):
        flags.append(f"חריג: {log['exception']}")
    return {"words": words, "flags": flags}
