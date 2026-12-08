"""Builds the Business Awareness library: its own Pinecone index, apart from
the career agent's (Amir's "הכנה לבטא", step 6).

    python -m scripts.build_ba_library            # show what would be uploaded
    python -m scripts.build_ba_library --upload   # create the index if needed and upload

What goes in (Amir, Nov 2026): tool 1 (success analysis: the career index's
rag_success_stories_analysis plus prompts/module_success.md, which v10 moved
from the fixed prompt into the library), patterns for tool 2
(rag_bank_patterns) and the blocks (rag_blocks_*). Records are copied from
the career index as they are; only their metadata is replaced with the
library's: tool, subtool, doc type, status. Running it again overwrites the
same ids, so it is safe to repeat after the mapping or the sources change.
"""

import argparse
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

from api.library import LIBRARY_INDEX, LIBRARY_NAMESPACE

ROOT = Path(__file__).resolve().parent.parent
SOURCE_INDEX = "career-agent-rag-beta"
SOURCE_NAMESPACE = "default"
EMBED_MODEL = "multilingual-e5-large"  # the same model as the career index

# Document types, as v10's library section names them.
AGENT_INSTRUCTIONS = "הנחיות לסוכן"
REFERENCE_BANK = "בנק עזר"

# doc_id -> (tool, subtool, doc type, status). Subtools are v10's names.
MAPPING = {
    "rag_success_stories_analysis": ("1", "ניתוח מצבי הצלחה", AGENT_INSTRUCTIONS, "פעיל"),
    "ba_module_success": ("1", "ניתוח מצבי הצלחה", AGENT_INSTRUCTIONS, "פעיל"),
    "rag_bank_patterns": ("2", "זיהוי דפוסים", REFERENCE_BANK, "פעיל"),
    "rag_blocks_1_when_and_principles": ("2", "בירור רגשות", AGENT_INSTRUCTIONS, "פעיל"),
    "rag_blocks_2_expressions_and_banks": ("2", "בירור רגשות", AGENT_INSTRUCTIONS, "פעיל"),
    "rag_blocks_3_stages": ("2", "בירור רגשות", AGENT_INSTRUCTIONS, "פעיל"),
    "rag_blocks_4_required_phrasings": ("2", "בירור רגשות", AGENT_INSTRUCTIONS, "פעיל"),
    "rag_blocks_5_deepening": ("2", "בירור רגשות", AGENT_INSTRUCTIONS, "פעיל"),
    "rag_blocks_6_pattern_breakdown": ("2", "זיהוי דפוסים", AGENT_INSTRUCTIONS, "פעיל"),
}


def _record(record_id: str, doc_id: str, chunk_id: str, title: str, text: str, source: str) -> dict:
    tool, subtool, doc_type, status = MAPPING[doc_id]
    return {
        "_id": record_id,
        "text": text,
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "chunk_title": title,
        "tool": tool,
        "subtool": subtool,
        "doc_type": doc_type,
        "status": status,
        "source": source,
    }


def from_career_index(pc: Pinecone) -> list[dict]:
    index = pc.Index(SOURCE_INDEX)
    ids = [
        item.id
        for doc_id in MAPPING
        if doc_id.startswith("rag_")
        for page in index.list(prefix=f"{doc_id}__", namespace=SOURCE_NAMESPACE)
        for item in page.vectors
    ]
    fetched = {}
    for start in range(0, len(ids), 50):
        fetched.update(index.fetch(ids=ids[start : start + 50], namespace=SOURCE_NAMESPACE).vectors)
    return [
        _record(
            record.id,
            record.metadata["doc_id"],
            record.metadata["chunk_id"],
            record.metadata.get("chunk_title", ""),
            record.metadata["text"],
            f"{SOURCE_INDEX}/{SOURCE_NAMESPACE}",
        )
        for record in sorted(fetched.values(), key=lambda r: r.id)
    ]


def from_success_module() -> list[dict]:
    # One chunk per section: sections are separated by two blank lines and
    # start with their heading; the file's first line is the module's name.
    text = (ROOT / "prompts" / "module_success.md").read_text(encoding="utf-8").strip()
    sections = [s.strip() for s in re.split(r"\n\s*\n\s*\n", text) if s.strip()]
    records = []
    for number, section in enumerate(sections, start=1):
        title = section.splitlines()[0].strip()
        chunk_id = f"chunk_{number:03d}"
        records.append(
            _record(f"ba_module_success__{chunk_id}", "ba_module_success", chunk_id, title, section, "prompts/module_success.md")
        )
    return records


def ensure_index(pc: Pinecone) -> None:
    if pc.has_index(LIBRARY_INDEX):
        return
    pc.create_index_for_model(
        name=LIBRARY_INDEX,
        cloud="aws",
        region="us-east-1",
        embed={"model": EMBED_MODEL, "field_map": {"text": "text"}},
    )
    while not pc.describe_index(LIBRARY_INDEX).status["ready"]:
        time.sleep(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upload", action="store_true", help="create the index if needed and upload")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env.local")
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    records = from_career_index(pc) + from_success_module()

    by_doc: dict[str, int] = {}
    for record in records:
        by_doc[record["doc_id"]] = by_doc.get(record["doc_id"], 0) + 1
    for doc_id, count in by_doc.items():
        tool, subtool, doc_type, status = MAPPING[doc_id]
        print(f"{doc_id}: {count} chunks | כלי {tool} | {subtool} | {doc_type} | {status}")
    missing = set(MAPPING) - set(by_doc)
    if missing:
        raise SystemExit(f"No records found for: {', '.join(sorted(missing))}")
    print(f"{len(records)} records -> {LIBRARY_INDEX}/{LIBRARY_NAMESPACE}")

    if not args.upload:
        print("Dry run. Pass --upload to create the index and upload.")
        return
    ensure_index(pc)
    index = pc.Index(LIBRARY_INDEX)
    for start in range(0, len(records), 90):  # upsert_records takes up to 96 at a time
        index.upsert_records(namespace=LIBRARY_NAMESPACE, records=records[start : start + 90])
    print("Uploaded.")


if __name__ == "__main__":
    main()
