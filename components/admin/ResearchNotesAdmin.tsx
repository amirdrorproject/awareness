"use client";

import { useEffect, useState } from "react";

// Every research note from every conversation, newest first, with a filter
// by tag and a download of the whole collection.

interface SavedNote {
  id: string;
  created_at: string;
  conversation_id: string | null;
  client_name: string | null;
  message_id: string | null;
  message_role: "user" | "assistant" | null;
  message_text: string | null;
  quote: string | null;
  text: string;
  tag: string | null;
}

function formatDate(iso: string) {
  return new Date(iso).toLocaleString("he-IL", { dateStyle: "short", timeStyle: "short" });
}

function download(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}

const CSV_COLUMNS: (keyof SavedNote)[] = [
  "created_at",
  "client_name",
  "conversation_id",
  "tag",
  "message_role",
  "quote",
  "text",
  "message_text",
];

function toCsv(notes: SavedNote[]) {
  const cell = (value: unknown) => `"${String(value ?? "").replace(/"/g, '""')}"`;
  const rows = notes.map((n) => CSV_COLUMNS.map((c) => cell(n[c])).join(","));
  // The BOM lets Excel read the Hebrew correctly.
  return "﻿" + [CSV_COLUMNS.join(","), ...rows].join("\n");
}

export default function ResearchNotesAdmin({ password }: { password: string }) {
  const [notes, setNotes] = useState<SavedNote[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tag, setTag] = useState("");
  const [openContext, setOpenContext] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/admin/notes", { headers: { "X-Admin-Password": password } })
      .then(async (res) => {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.detail ?? `Request failed: ${res.status}`);
        setNotes(data.notes);
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }, [password]);

  if (error) return <p className="text-sm text-red-600">{error}</p>;
  if (notes === null) return <p className="text-sm text-gray-500">טוען...</p>;

  const tags = Array.from(new Set(notes.map((n) => n.tag).filter((t): t is string => Boolean(t))));
  const shown = tag ? notes.filter((n) => n.tag === tag) : notes;
  const stamp = new Date().toISOString().slice(0, 10);

  return (
    <section className="flex flex-col gap-3">
      <p className="text-xs text-gray-500">
        מה שנרשם תוך כדי הסימולציות. ההערות נשמרות בנפרד מהשיחות ולא מגיעות לסוכן.
      </p>
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <select value={tag} onChange={(e) => setTag(e.target.value)} className="rounded border border-gray-300 px-2 py-1">
          <option value="">כל התגיות</option>
          {tags.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </select>
        <span className="text-gray-500">{shown.length} הערות</span>
        <button
          onClick={() => download(`research-notes-${stamp}.csv`, toCsv(shown), "text/csv;charset=utf-8")}
          disabled={shown.length === 0}
          className="ms-auto rounded-full border border-gray-300 px-3 py-1 hover:bg-gray-50 disabled:opacity-50"
        >
          הורדה כ-CSV
        </button>
        <button
          onClick={() => download(`research-notes-${stamp}.json`, JSON.stringify(shown, null, 2), "application/json")}
          disabled={shown.length === 0}
          className="rounded-full border border-gray-300 px-3 py-1 hover:bg-gray-50 disabled:opacity-50"
        >
          הורדה כ-JSON
        </button>
      </div>

      {shown.length === 0 ? (
        <p className="text-sm text-gray-500">עוד אין הערות.</p>
      ) : (
        <ul className="flex flex-col divide-y divide-gray-100 rounded-lg border border-gray-200">
          {shown.map((n) => (
            <li key={n.id} className="flex flex-col gap-1 px-3 py-2.5 text-sm">
              <div className="flex flex-wrap items-center gap-2 text-xs text-gray-500">
                <span>{formatDate(n.created_at)}</span>
                {n.client_name && <span>· {n.client_name}</span>}
                {n.tag && <span className="rounded-full bg-amber-100 px-2 py-0.5 text-amber-900">{n.tag}</span>}
                <span>
                  ·{" "}
                  {n.message_role
                    ? `על ${n.quote ? "משפט" : "הודעה"} של ${n.message_role === "user" ? "הלקוח" : "הסוכן"}`
                    : "על השיחה"}
                </span>
                {n.conversation_id && <span className="font-mono">· {n.conversation_id.slice(0, 8)}</span>}
              </div>
              {n.quote && <q className="italic text-gray-600">{n.quote}</q>}
              <p className="whitespace-pre-wrap text-gray-900">{n.text}</p>
              {n.message_text && n.message_text !== n.quote && (
                <>
                  <button
                    onClick={() => setOpenContext(openContext === n.id ? null : n.id)}
                    className="w-fit text-xs text-blue-700 hover:underline"
                  >
                    {openContext === n.id ? "הסתרת ההודעה המלאה" : "ההודעה המלאה"}
                  </button>
                  {openContext === n.id && (
                    <p className="whitespace-pre-wrap rounded bg-gray-50 p-2 text-xs text-gray-700">{n.message_text}</p>
                  )}
                </>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
