"use client";

import { useEffect, useRef } from "react";
import type { Message, ResearchNote } from "@/lib/chat/types";
import MessageBubble from "./MessageBubble";
import { NoteCard } from "./ResearchNotes";
import TypingIndicator from "./TypingIndicator";

function NoteCards({
  notes,
  onDelete,
  align,
}: {
  notes: ResearchNote[];
  onDelete: (note: ResearchNote) => void;
  align?: "start" | "end";
}) {
  if (notes.length === 0) return null;
  return (
    <div className={`flex ${align === "end" ? "justify-end" : align === "start" ? "justify-start" : "justify-center"}`}>
      <div className="flex w-[85%] flex-col gap-1.5">
        {notes.map((note) => (
          <NoteCard key={note.id} note={note} onDelete={onDelete} />
        ))}
      </div>
    </div>
  );
}

export default function MessageList({
  messages,
  notes,
  isAssistantTyping = false,
  onSaveNote,
  onDeleteNote,
}: {
  messages: Message[];
  notes: ResearchNote[];
  isAssistantTyping?: boolean;
  onSaveNote: (id: string, text: string | null) => void;
  onDeleteNote: (note: ResearchNote) => void;
}) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isAssistantTyping]);

  // Conversation notes written before the first message.
  const leading = notes.filter((n) => !n.messageId && !n.afterMessageId);

  return (
    <div className="flex-1 overflow-y-auto px-4 py-4 space-y-3">
      {messages.length === 0 && !isAssistantTyping && leading.length === 0 ? (
        <p className="text-center text-sm text-gray-400 mt-8">
          עדיין אין הודעות. כתבו משהו כדי להתחיל.
        </p>
      ) : (
        <>
          <NoteCards notes={leading} onDelete={onDeleteNote} />
          {messages.map((message, index) => (
            <div key={message.id} className="space-y-1.5">
              <MessageBubble
                message={message}
                // The client's answer to this reply, to judge whether it moved things on.
                nextClientMessage={messages.slice(index + 1).find((m) => m.role === "user")?.content}
                onSaveNote={onSaveNote}
              />
              <NoteCards
                notes={notes.filter((n) => n.messageId === message.id)}
                onDelete={onDeleteNote}
                align={message.role === "user" ? "end" : "start"}
              />
              <NoteCards notes={notes.filter((n) => n.afterMessageId === message.id)} onDelete={onDeleteNote} />
            </div>
          ))}
        </>
      )}
      {isAssistantTyping && <TypingIndicator />}
      <div ref={bottomRef} />
    </div>
  );
}
