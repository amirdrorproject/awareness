"""The Business Awareness library: the tools' units the agent retrieves from.

Its own Pinecone index (business-awareness), apart from the career agent's,
built by scripts/build_ba_library.py. Every record carries the library's
metadata: tool, subtool, doc type (agent instructions / reference bank) and
status. v10: "the library is a store you retrieve from, not a programme you
deliver" - so a search returns whole units (every chunk of the best-matching
documents, in order), and the agent translates them into the conversation
one step at a time.
"""

import os
from functools import lru_cache

from pinecone import Pinecone

LIBRARY_INDEX = os.environ.get("PINECONE_BA_INDEX_NAME") or "business-awareness"
LIBRARY_NAMESPACE = "library"
ACTIVE_STATUS = "פעיל"
SEARCH_TOP_K = 5
MAX_UNITS = 2

SEARCH_LIBRARY_TOOL = {
    "name": "search_library",
    "description": (
        "מחפש בספריית הכלים של אמיר דרור ומחזיר את היחידה המתאימה ביותר, במלואה: "
        "כל השלבים שלה, עם הכלי, תת-הכלי וסוג החומר. בספרייה כרגע: כלי 1 (זיהוי ומתן שם ליכולות: "
        "ניתוח מצבי הצלחה) וכלי 2 (זיהוי ונטרול דפוסים: זיהוי דפוסים, בירור רגשות). "
        "השתמש בו כשאתה עובר לכלי או שוקל להציע אחד, לפי הפרק \"כלים וספריית הכלים\"."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "מה אתה מחפש: הכלי או המצב, במילים של הלקוח או במילים שלך.",
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}


def _index():
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("Pinecone is not configured (missing PINECONE_API_KEY).")
    return Pinecone(api_key=api_key).Index(LIBRARY_INDEX)


@lru_cache(maxsize=1)
def load_library() -> dict[str, list[dict]]:
    """Every active record, grouped by document, chunks in order. The library
    is small (~50 records) and changes only when the build script runs, so it
    is read once per server process."""
    index = _index()
    ids = [item.id for page in index.list(namespace=LIBRARY_NAMESPACE) for item in page.vectors]
    records = {}
    for start in range(0, len(ids), 50):
        records.update(index.fetch(ids=ids[start : start + 50], namespace=LIBRARY_NAMESPACE).vectors)
    units: dict[str, list[dict]] = {}
    for record in sorted(records.values(), key=lambda r: r.id):
        meta = record.metadata or {}
        if meta.get("status") != ACTIVE_STATUS:
            continue
        units.setdefault(meta["doc_id"], []).append({"id": record.id, **meta})
    return units


def search_library(query: str) -> dict:
    results = _index().search(
        namespace=LIBRARY_NAMESPACE,
        query={"inputs": {"text": query}, "top_k": SEARCH_TOP_K, "filter": {"status": {"$eq": ACTIVE_STATUS}}},
        fields=["doc_id"],
    )
    doc_ids = []
    for hit in results.result.hits:
        doc_id = hit.fields.get("doc_id")
        if doc_id and doc_id not in doc_ids:
            doc_ids.append(doc_id)
    library = load_library()
    units = [library[doc_id] for doc_id in doc_ids[:MAX_UNITS] if doc_id in library]
    return {"query": query, "units": units}


def format_units(units: list[list[dict]]) -> str:
    if not units:
        return "לא נמצאה יחידה מתאימה בספרייה."
    parts = []
    for chunks in units:
        first = chunks[0]
        header = f"[כלי {first['tool']} · {first['subtool']} · {first['doc_type']} · {first['doc_id']}]"
        body = "\n\n".join(f"{chunk['chunk_title']}\n{chunk['text']}" for chunk in chunks)
        parts.append(f"{header}\n\n{body}")
    return "\n\n---\n\n".join(parts)


def run_search(tool_input: dict) -> tuple[str, dict]:
    result = search_library(tool_input["query"])
    # The trace keeps which chunks came back (turn_meta.chunk_ids), not their text again.
    record = {
        "query": result["query"],
        "units": [chunks[0]["doc_id"] for chunks in result["units"]],
        "hits": [
            {"id": chunk["id"], "title": chunk["chunk_title"], "doc_id": chunk["doc_id"]}
            for chunks in result["units"]
            for chunk in chunks
        ],
    }
    return format_units(result["units"]), record
