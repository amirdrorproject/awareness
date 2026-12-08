"""The beta's setup, per Amir's "הכנה לבטא" work document (Nov 2026):

1. v10 is the engine prompt.
2. The v8 conversation-states module and its log are not loaded.
3. The success-analysis module is not loaded on every turn.
4. The agent is disconnected from the career agent's Pinecone index.
5. The turn log is filled by a separate call; the code records turn_meta.
6. The agent retrieves from the Business Awareness library, in its own index.

Old traces (v8 logs) must still be readable: data already collected is kept.
"""

import os
from pathlib import Path

import pytest

from api.knowledge import KNOWLEDGE_MODES, TOOLS_BY_MODE, run_tool
from api.library import LIBRARY_INDEX, SEARCH_LIBRARY_TOOL
from api.prompts import ENGINE_PROMPT, PROMPTS
from api.turn_log import extract_log

ROOT = Path(__file__).resolve().parent.parent
ENGINE_FILE = ROOT / "prompts" / "engine.md"

# Phrases that only the old modules and the v8 log put in front of the agent.
V8_INSTRUCTIONS = [
    "מצב א׳",
    "חמשת מצבי השיחה",
    "המשימה התקשורתית",
    "התרוממות לתמונה רחבה",
    "<log>",
    "מודול: ניתוח מצבי הצלחה",
]


# --- Step 1: v10 is the engine prompt ---------------------------------------


def test_engine_file_is_v10():
    text = ENGINE_FILE.read_text(encoding="utf-8")
    for heading in ("העיקרון המארגן", "התנועה הפנימית", "כלים וספריית הכלים", "סיום שיחה ולקוח חוזר"):
        assert heading in text
    # The v8 structure is gone.
    assert "איך השיחה נעה" not in text


def test_engine_file_has_no_pdf_artifacts():
    # Copying Hebrew from the PDF reverses some tokens; these must be fixed.
    text = ENGINE_FILE.read_text(encoding="utf-8")
    for broken in ("10v", "]מייל[", "כלי .1", "ער\"ן ,1201"):
        assert broken not in text


def test_beta_reads_its_own_engine_prompt():
    # The beta's versions live under their own name, so saving one never
    # changes the older preview links, which read "engine" (v8).
    assert ENGINE_PROMPT == "engine_beta"
    assert PROMPTS[ENGINE_PROMPT][0] == "engine.md"
    assert "engine" not in PROMPTS


def test_chat_sends_exactly_the_engine_prompt(chat):
    data, requests = chat()
    assert len(requests) == 1
    assert requests[0]["system"] == ENGINE_FILE.read_text(encoding="utf-8")
    assert data["trace"]["prompt"]["source"] == "file"


def test_trace_records_the_prompt_version(chat, monkeypatch):
    import api.engine

    monkeypatch.setattr(
        api.engine,
        "get_prompt_record",
        lambda name: {"content": "v10 text", "source": "admin", "created_at": "2026-11-30", "note": "v10"},
    )
    data, requests = chat()
    assert requests[0]["system"] == "v10 text"
    assert data["trace"]["prompt"]["note"] == "v10"


# --- Steps 2 and 3: no v8 modules ---------------------------------------------


def test_admin_no_longer_lists_the_old_modules():
    assert "module_states" not in PROMPTS
    assert "module_success" not in PROMPTS


def test_states_module_file_is_removed():
    assert not (ROOT / "prompts" / "module_states.md").exists()


def test_success_module_file_is_kept_for_the_library():
    # It is uploaded to the library as tool 1 (step 6), not loaded every turn.
    assert (ROOT / "prompts" / "module_success.md").exists()


@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"states_module": True},
        {"success_module": True},
        {"states_module": True, "success_module": True, "knowledge_mode": "full"},
    ],
)
def test_old_flags_do_not_add_anything_to_the_prompt(chat, flags):
    # An older browser tab may still send the v8 switches; they are ignored.
    data, requests = chat(**flags)
    system = requests[0]["system"]
    assert system == ENGINE_FILE.read_text(encoding="utf-8")
    for phrase in V8_INSTRUCTIONS:
        assert phrase not in system
    trace = data["trace"]
    assert "states_module" not in trace
    assert "success_module" not in trace


def test_reply_without_a_log_is_not_flagged(chat):
    data, _ = chat()
    assert data["trace"]["turn_log"] is None
    assert data["trace"]["checks"]["flags"] == []


def test_old_v8_logs_still_parse():
    # Traces saved before v10 must still read in RunDetails and the observer.
    raw = (
        "<log>\nמצב: ב׳\nמאפיינים: מספר סיפור\nמשימה: לאפשר לסיפור להתפתח\n"
        "תנועה: הקשבה, בלי לקטוע\nהימנעות: שאלות מוקדמות\nהשערה על המצב: אין\n</log>\n\nספר עוד."
    )
    log, reply = extract_log(raw)
    assert reply == "ספר עוד."
    assert log["states"] == ["ב"]
    assert log["move_type"] == "הקשבה"
    assert log["task"] == "לאפשר לסיפור להתפתח"


def test_frontend_no_longer_sends_the_old_switches():
    source = (ROOT / "lib" / "chat" / "useChat.ts").read_text(encoding="utf-8")
    for field in ("states_module", "success_module", "knowledge_mode"):
        assert field not in source


# --- Step 4: disconnected from the career agent's index -----------------------


def test_the_only_tool_is_the_ba_library():
    assert KNOWLEDGE_MODES == ("library", "none")
    assert TOOLS_BY_MODE == {"library": [SEARCH_LIBRARY_TOOL], "none": []}
    with pytest.raises(ValueError):
        run_tool("get_expression_bank", {})


def test_nothing_reads_the_career_index():
    assert LIBRARY_INDEX == "business-awareness"
    for path in ("api/knowledge.py", "api/library.py", "api/engine.py"):
        assert "career-agent-rag-beta" not in (ROOT / path).read_text(encoding="utf-8").split('"""', 2)[-1]


def test_chat_offers_the_library_and_touches_no_pinecone_without_a_call(chat):
    # The `chat` fixture makes Pinecone raise if anything constructs it.
    data, requests = chat(knowledge_mode="full")
    assert requests[0]["tools"] == [SEARCH_LIBRARY_TOOL]
    assert data["tool_calls"] == []
    assert data["trace"]["knowledge_mode"] == "library"


# --- Live: the real Supabase (RUN_LIVE_TESTS=1) -------------------------------


@pytest.mark.live
def test_live_beta_prompt_is_v10_and_old_links_keep_v8():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env.local")
    from api.prompts import get_prompt_record
    from api.system_prompt import get_supabase_client

    assert os.environ.get("SUPABASE_URL"), "SUPABASE_URL is not set"
    beta = get_prompt_record(ENGINE_PROMPT)
    assert beta["source"] == "admin"
    assert (beta["note"] or "").startswith("v10")

    old = (
        get_supabase_client()
        .table("prompt_versions")
        .select("note")
        .eq("name", "engine")
        .order("created_at", desc=True)
        .limit(1)
        .execute()
        .data
    )
    assert old and old[0]["note"] == "v8"


# --- Step 5: the turn log, filled by a separate call --------------------------

from fastapi.testclient import TestClient  # noqa: E402

import api.index  # noqa: E402
from api.turn_log import FIELDS_V10  # noqa: E402
from api.turn_record import TurnRecord  # noqa: E402
from tests.conftest import FakeAnthropic  # noqa: E402

TURN_LOG_FILE = ROOT / "prompts" / "turn_log.md"


def _record(**overrides) -> TurnRecord:
    values = {key: "אין" for key in FIELDS_V10.values()}
    values.update(
        requested="מה אני אומר לו בשיחה",
        reply_role="השלמת תמונה: מה העובד עושה בפועל",
        open_threads="שיחת המשוב בשבוע הבא",
    )
    values.update(overrides)
    return TurnRecord(**values)


def test_turn_log_prompt_is_editable_and_has_every_field():
    assert PROMPTS["turn_log"][0] == "turn_log.md"
    text = TURN_LOG_FILE.read_text(encoding="utf-8")
    for label in FIELDS_V10:
        assert f"- {label}:" in text


def test_record_schema_matches_the_fields():
    assert list(TurnRecord.model_fields) == list(FIELDS_V10.values())


def test_the_agent_never_sees_the_log_fields(chat):
    # Asking the agent to write out its considerations got turns blocked as
    # reasoning extraction, and the fields act on it as instructions.
    _, requests = chat()
    system = requests[0]["system"]
    # Phrases only the turn-log prompt has (v10 itself names some fields).
    for label in ("סימן ערך מהלקוח", "לוג התור", "תעד את התור", "<log>"):
        assert label not in system


def test_frontend_sends_only_what_was_said():
    source = (ROOT / "lib" / "chat" / "useChat.ts").read_text(encoding="utf-8")
    assert "<log>" not in source
    assert "/api/turn-log" in source


def test_code_records_turn_meta(chat):
    data, _ = chat(
        messages=[
            {"role": "user", "content": "היי"},
            {"role": "assistant", "content": "מה התפקיד שלך?"},
            {"role": "user", "content": "ראש צוות מכירות"},
        ]
    )
    meta = data["trace"]["turn_meta"]
    assert meta["turn_number"] == 2
    assert meta["chunk_ids"] == []
    assert meta["recorded_at"]
    assert meta["prompt_version"]["source"] == "file"


@pytest.fixture
def turn_log(offline, monkeypatch):
    """Posts to /api/turn-log with a fake client. Returns (json, the fake, saved patches)."""
    saved = []
    monkeypatch.setattr(api.index, "save_to_trace", lambda message_id, patch: saved.append((message_id, patch)))

    def post(record: TurnRecord, **body):
        fake = FakeAnthropic(parsed_output=record)
        monkeypatch.setattr(api.index.anthropic, "Anthropic", lambda **kwargs: fake)
        body.setdefault("messages", [{"role": "user", "content": "יש לי שיחת משוב בשבוע הבא"}])
        body.setdefault("reply", "מה הוא עושה בפועל?")
        response = TestClient(api.index.app).post("/api/turn-log", json=body)
        assert response.status_code == 200, response.text
        return response.json(), fake, saved

    return post


def test_turn_log_call_fills_and_saves_the_log(turn_log):
    data, fake, saved = turn_log(_record(), message_id="msg-1")
    assert data["version"] == "v10"
    assert data["source"] == "separate_call"
    assert data["role_type"] == "השלמת תמונה"
    assert data["has_exception"] is False
    assert data["raw"].splitlines()[0] == "מה הלקוח ביקש: מה אני אומר לו בשיחה"
    assert data["meta"]["prompt"]["source"] == "file"
    assert saved == [("msg-1", {"turn_log": data})]

    request = fake.messages.requests[0]
    assert request["system"] == TURN_LOG_FILE.read_text(encoding="utf-8")
    content = request["messages"][0]["content"]
    assert "יש לי שיחת משוב בשבוע הבא" in content and "מה הוא עושה בפועל?" in content


def test_turn_log_marks_an_exception(turn_log):
    data, _, _ = turn_log(_record(exception="מצוקה רגשית שחורגת מעולם העבודה"))
    assert data["has_exception"] is True


def test_turn_log_failure_is_reported_not_raised(turn_log):
    data, _, saved = turn_log(None)  # the model returned no parsed output
    assert "error" in data
    assert saved == []


# --- Step 6: the Business Awareness library ----------------------------------

import api.library  # noqa: E402
from scripts.build_ba_library import MAPPING, from_success_module  # noqa: E402

UNIT = [
    {"id": "rag_success_stories_analysis__chunk_001", "doc_id": "rag_success_stories_analysis", "chunk_title": "פתיחה",
     "text": "הסוכן משתמש במסמך זה...", "tool": "1", "subtool": "ניתוח מצבי הצלחה", "doc_type": "הנחיות לסוכן", "status": "פעיל"},
    {"id": "rag_success_stories_analysis__chunk_002", "doc_id": "rag_success_stories_analysis", "chunk_title": "מטרת התהליך",
     "text": "...", "tool": "1", "subtool": "ניתוח מצבי הצלחה", "doc_type": "הנחיות לסוכן", "status": "פעיל"},
]


def test_library_mapping_uses_v10_names():
    engine = ENGINE_FILE.read_text(encoding="utf-8")
    for doc_id, (tool, subtool, doc_type, status) in MAPPING.items():
        assert tool in {"1", "2"}
        assert subtool in engine, f"{doc_id}: subtool {subtool!r} is not a v10 name"
        assert doc_type in {"הנחיות לסוכן", "בנק עזר"}
        assert status == "פעיל"
    # What Amir listed: tool 1, patterns 2 and the blocks - and nothing from the career agent.
    assert {"rag_success_stories_analysis", "ba_module_success", "rag_bank_patterns"} <= set(MAPPING)
    assert sorted(d[:12] for d in MAPPING if d.startswith("rag_blocks_")) == [f"rag_blocks_{n}" for n in range(1, 7)]
    assert not any(word in d for d in MAPPING for word in ("cv", "bank_emotional", "framing", "proposal"))


def test_success_module_is_chunked_by_section():
    records = from_success_module()
    assert [r["chunk_title"] for r in records] == [
        "מודול: ניתוח מצבי הצלחה",
        "מתי להציע אותו",
        "איך לנהל את החקירה",
        "מה נחשב להתקדמות",
    ]
    assert all(r["tool"] == "1" and r["_id"].startswith("ba_module_success__chunk_") for r in records)
    text = (ROOT / "prompts" / "module_success.md").read_text(encoding="utf-8")
    for r in records:
        assert r["text"] in text


def test_library_returns_whole_units_with_their_metadata():
    text = api.library.format_units([UNIT])
    assert text.startswith("[כלי 1 · ניתוח מצבי הצלחה · הנחיות לסוכן · rag_success_stories_analysis]")
    assert "פתיחה" in text and "מטרת התהליך" in text
    assert api.library.format_units([]) == "לא נמצאה יחידה מתאימה בספרייה."


def test_a_library_call_records_its_chunk_ids(chat, monkeypatch):
    monkeypatch.setattr(api.library, "search_library", lambda query: {"query": query, "units": [UNIT]})
    data, requests = chat(tool_use={"name": "search_library", "input": {"query": "סיפור הצלחה"}})
    assert len(requests) == 2  # the tool call, then the reply
    sent_back = requests[1]["messages"][-1]["content"][0]
    assert sent_back["type"] == "tool_result" and "מטרת התהליך" in sent_back["content"]
    assert data["tool_calls"][0]["output"]["units"] == ["rag_success_stories_analysis"]
    assert data["trace"]["turn_meta"]["chunk_ids"] == [c["id"] for c in UNIT]


@pytest.mark.live
def test_live_library_index_is_built_and_retrieves():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env.local")
    api.library.load_library.cache_clear()
    units = api.library.load_library()
    assert set(units) == set(MAPPING)
    assert sum(len(chunks) for chunks in units.values()) == 47
    _, record = api.library.run_search({"query": "הלקוח סיפר על הצלחה ולא יודע איך עשה את זה"})
    assert record["units"][0] in {"rag_success_stories_analysis", "ba_module_success"}
