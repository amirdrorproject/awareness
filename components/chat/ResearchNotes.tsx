"use client";

import { useEffect, useId, useState } from "react";
import type { Message, NoteTarget, ResearchNote } from "@/lib/chat/types";

// Amir's research notes in the chat: marking a sentence in the dialogue,
// writing a note on it (or on the whole conversation), and showing the notes
// in place. They are kept beside the messages and never sent to the agent.

export const NOTE_TAGS = ["תגובה", "ניתוח", "אינטואיציה"];

// The attribute that marks a bubble's text as something a note can quote.
export const NOTE_TARGET_ATTR = "data-note-target";

function targetOf(node: Node | null): string | null {
  const element = node instanceof Element ? node : node?.parentElement;
  return element?.closest(`[${NOTE_TARGET_ATTR}]`)?.getAttribute(NOTE_TARGET_ATTR) ?? null;
}

// A small button over text selected inside one message: "add a note".
export function SelectionNoteButton({ onPick }: { onPick: (target: NoteTarget) => void }) {
  const [selection, setSelection] = useState<{ target: NoteTarget; top: number; left: number } | null>(null);

  useEffect(() => {
    // selectionchange, not mouseup, so selecting by touch works too.
    const onChange = () => {
      const current = document.getSelection();
      const quote = current?.toString().trim();
      if (!current || current.rangeCount === 0 || !quote) return setSelection(null);
      const messageId = targetOf(current.anchorNode);
      if (!messageId || messageId !== targetOf(current.focusNode)) return setSelection(null);
      const rect = current.getRangeAt(0).getBoundingClientRect();
      setSelection({ target: { messageId, quote }, top: Math.max(rect.top - 34, 4), left: rect.left + rect.width / 2 });
    };
    document.addEventListener("selectionchange", onChange);
    return () => document.removeEventListener("selectionchange", onChange);
  }, []);

  if (!selection) return null;
  return (
    <button
      // Keeps the selection while the button is pressed.
      onMouseDown={(e) => e.preventDefault()}
      onClick={() => {
        onPick(selection.target);
        document.getSelection()?.removeAllRanges();
        setSelection(null);
      }}
      style={{ top: selection.top, left: selection.left }}
      className="fixed z-20 -translate-x-1/2 rounded-full bg-amber-500 px-3 py-1 text-xs font-medium text-white shadow-md hover:bg-amber-600"
    >
      הוספת הערה
    </button>
  );
}

function roleLabel(role: Message["role"]) {
  return role === "user" ? "הלקוח" : "הסוכן";
}

export function NoteComposer({
  target,
  message,
  usedTags,
  onSave,
  onCancel,
}: {
  target: NoteTarget | null;
  message?: Message;
  usedTags: string[];
  onSave: (text: string, tag: string | null) => void;
  onCancel: () => void;
}) {
  const [text, setText] = useState("");
  const [tag, setTag] = useState("");
  const listId = useId();
  const tags = Array.from(new Set([...NOTE_TAGS, ...usedTags]));
  const save = () => text.trim() && onSave(text, tag || null);

  return (
    <div dir="rtl" className="flex flex-col gap-2 border-t border-amber-200 bg-amber-50 px-4 py-3 text-sm">
      <div className="text-xs text-amber-900">
        {target && message ? (
          target.quote ? (
            <>
              הערה על משפט של {roleLabel(message.role)}: <q className="italic">{target.quote}</q>
            </>
          ) : (
            <>הערה על ההודעה של {roleLabel(message.role)}</>
          )
        ) : (
          "הערה על השיחה"
        )}
        <span className="text-amber-700"> · נשמרת בנפרד ולא מגיעה לסוכן</span>
      </div>
      <textarea
        autoFocus
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) save();
          if (e.key === "Escape") onCancel();
        }}
        rows={3}
        placeholder="מה עלה לי כאן?"
        className="rounded border border-amber-300 bg-white p-2 text-gray-900 outline-none focus:border-amber-500"
      />
      <div className="flex flex-wrap items-center gap-2">
        <input
          type="text"
          value={tag}
          onChange={(e) => setTag(e.target.value)}
          list={listId}
          placeholder="תגית (לא חובה)"
          className="w-40 rounded border border-amber-300 bg-white px-2 py-1 text-xs outline-none focus:border-amber-500"
        />
        <datalist id={listId}>
          {tags.map((t) => (
            <option key={t} value={t} />
          ))}
        </datalist>
        <button
          onClick={save}
          disabled={!text.trim()}
          className="ms-auto rounded-full bg-amber-500 px-4 py-1 text-xs font-medium text-white hover:bg-amber-600 disabled:cursor-not-allowed disabled:opacity-50"
        >
          שמירה
        </button>
        <button onClick={onCancel} className="rounded-full px-3 py-1 text-xs text-gray-600 hover:bg-amber-100">
          ביטול
        </button>
      </div>
    </div>
  );
}

export function NoteCard({ note, onDelete }: { note: ResearchNote; onDelete: (note: ResearchNote) => void }) {
  return (
    <div dir="rtl" className="flex flex-col gap-1 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-gray-800">
      <div className="flex items-center gap-2 text-amber-800">
        <span className="font-semibold">הערה</span>
        {note.tag && <span className="rounded-full bg-amber-200/70 px-2 py-0.5">{note.tag}</span>}
        {note.state === "saving" && <span className="text-gray-500">שומר...</span>}
        {note.state === "error" && <span className="text-red-600">השמירה נכשלה</span>}
        <button
          onClick={() => confirm("למחוק את ההערה?") && onDelete(note)}
          className="ms-auto text-gray-400 hover:text-red-600"
          aria-label="מחיקת ההערה"
        >
          ×
        </button>
      </div>
      {note.quote && <q className="italic text-gray-600">{note.quote}</q>}
      <p className="whitespace-pre-wrap">{note.text}</p>
    </div>
  );
}
