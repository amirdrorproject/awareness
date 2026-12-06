"use client";

import { useState } from "react";
import { useChat } from "@/lib/chat/useChat";
import type { KnowledgeMode, NoteTarget } from "@/lib/chat/types";
import MessageList from "./MessageList";
import MessageInput from "./MessageInput";
import { NoteComposer, SelectionNoteButton } from "./ResearchNotes";

export default function ChatWindow() {
  const {
    messages,
    sendMessage,
    isAssistantTyping,
    useLangGraph,
    setUseLangGraph,
    knowledgeMode,
    setKnowledgeMode,
    successModule,
    setSuccessModule,
    statesModule,
    setStatesModule,
    researchObserver,
    setResearchObserver,
    saveHumanNote,
    notes,
    addNote,
    deleteNote,
    clientName,
    setClientName,
    memoryLoaded,
    status,
    isEnding,
    endConversation,
  } = useChat();
  // The research note being written: on a marked sentence (target) or on the
  // whole conversation (target null). Null when no note is open.
  const [composer, setComposer] = useState<{ target: NoteTarget | null } | null>(null);
  const usedTags = Array.from(new Set(notes.map((n) => n.tag).filter((t): t is string => Boolean(t))));

  return (
    <div className="flex h-[80vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-gray-200 bg-white shadow-lg">
      <div className="flex items-center justify-between border-b border-gray-200 px-4 py-3">
        <h1 className="text-lg font-semibold text-gray-900">
          Awareness Helper
        </h1>
        <div className="flex flex-col items-end gap-1">
          <label className="flex items-center gap-1.5 text-xs text-gray-500">
            Expression bank
            <select
              value={knowledgeMode}
              disabled={useLangGraph}
              onChange={(e) => setKnowledgeMode(e.target.value as KnowledgeMode)}
              className="rounded border border-gray-300 bg-white px-1 py-0.5 text-xs"
            >
              {/* "search" (retrieval) stays available to the API and the
                  comparison script, but full bank was chosen over it. */}
              <option value="full">Full bank</option>
              <option value="none">None</option>
            </select>
          </label>
          <label className="flex items-center gap-1.5 text-xs text-gray-500">
            <input
              type="checkbox"
              checked={successModule}
              disabled={useLangGraph}
              onChange={(e) => setSuccessModule(e.target.checked)}
            />
            Success analysis module
          </label>
          <label className="flex items-center gap-1.5 text-xs text-gray-500">
            <input
              type="checkbox"
              checked={statesModule}
              disabled={useLangGraph}
              onChange={(e) => setStatesModule(e.target.checked)}
            />
            Conversation states + turn log
          </label>
          <label className="flex items-center gap-1.5 text-xs text-gray-500">
            <input
              type="checkbox"
              checked={researchObserver}
              disabled={useLangGraph}
              onChange={(e) => setResearchObserver(e.target.checked)}
            />
            Research observer (+3 calls per turn)
          </label>
          <label className="flex items-center gap-1.5 text-xs text-gray-500">
            <input
              type="checkbox"
              checked={useLangGraph}
              onChange={(e) => setUseLangGraph(e.target.checked)}
            />
            Use LangGraph (experimental)
          </label>
        </div>
      </div>
      <div
        dir="rtl"
        className="flex flex-wrap items-center gap-2 border-b border-gray-200 px-4 py-2 text-xs text-gray-600"
      >
        <label className="flex items-center gap-1.5">
          לקוח
          <input
            type="text"
            value={clientName}
            onChange={(e) => setClientName(e.target.value)}
            disabled={useLangGraph}
            placeholder="שם, למשל יואב"
            className="w-32 rounded border border-gray-300 px-2 py-0.5"
          />
        </label>
        {memoryLoaded && (
          <span className="rounded-full bg-blue-50 px-2 py-0.5 text-blue-700">
            עם זיכרון משיחות קודמות
          </span>
        )}
        <button
          onClick={() => setComposer({ target: null })}
          title="אפשר גם לסמן משפט בדיאלוג ולהוסיף עליו הערה"
          className="ms-auto rounded-full border border-amber-300 bg-amber-50 px-3 py-0.5 text-amber-900 hover:bg-amber-100"
        >
          הערה על השיחה
        </button>
        <button
          onClick={endConversation}
          disabled={useLangGraph || isEnding || messages.length === 0}
          className="rounded-full border border-gray-300 px-3 py-0.5 hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {isEnding ? "שומר..." : "סיים שיחה ושמור"}
        </button>
        {status && <div className="w-full text-gray-500">{status}</div>}
      </div>
      <MessageList
        messages={messages}
        notes={notes}
        isAssistantTyping={isAssistantTyping}
        onSaveNote={saveHumanNote}
        onDeleteNote={deleteNote}
      />
      <SelectionNoteButton onPick={(target) => setComposer({ target })} />
      {composer && (
        <NoteComposer
          // A new target starts a fresh note.
          key={composer.target ? `${composer.target.messageId}:${composer.target.quote}` : "conversation"}
          target={composer.target}
          message={messages.find((m) => m.id === composer.target?.messageId)}
          usedTags={usedTags}
          onSave={(text, tag) => {
            addNote({ text, tag, quote: composer.target?.quote ?? null, messageId: composer.target?.messageId ?? null });
            setComposer(null);
          }}
          onCancel={() => setComposer(null)}
        />
      )}
      <MessageInput onSend={sendMessage} />
    </div>
  );
}
