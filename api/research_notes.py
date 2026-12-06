"""Amir's research notes (supabase/research_notes.sql).

Kept in their own table, apart from the conversation and its traces, and
never sent to the agent: they are raw material for learning how Amir reads a
conversation, not part of the simulation.
"""

from typing import Optional

from .system_prompt import get_supabase_client

NOTES_TABLE = "research_notes"
NOTE_COLUMNS = "id, created_at, conversation_id, client_name, message_id, message_role, message_text, quote, text, tag"


def _db():
    db = get_supabase_client()
    if db is None:
        raise RuntimeError("Supabase is not configured (missing SUPABASE_URL/SUPABASE_SECRET_KEY).")
    return db


def save_note(fields: dict) -> dict:
    rows = _db().table(NOTES_TABLE).insert(fields).execute().data
    if not rows:
        raise RuntimeError("Saving the note returned no row.")
    return rows[0]


def delete_note(note_id: str, conversation_id: str) -> None:
    _db().table(NOTES_TABLE).delete().eq("id", note_id).eq("conversation_id", conversation_id).execute()


def list_notes(tag: Optional[str] = None, limit: int = 1000) -> list[dict]:
    query = _db().table(NOTES_TABLE).select(NOTE_COLUMNS).order("created_at", desc=True).limit(limit)
    if tag:
        query = query.eq("tag", tag)
    return query.execute().data or []
