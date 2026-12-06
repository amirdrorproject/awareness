-- Run this manually in the Supabase SQL editor.
-- Amir's research notes: what he notices while running simulations. They are
-- kept here only, apart from the conversation, and never sent to the agent.
-- A note can point at a sentence in the dialogue (quote), at a message, or at
-- nothing (a note on the whole conversation). Safe to re-run.

create extension if not exists pgcrypto;

create table if not exists research_notes (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz not null default now(),
  -- No foreign key: a note can be written before the conversation's first
  -- turn is saved.
  conversation_id uuid,
  client_name text,
  -- The saved agent reply of the turn the note is on (for a client message,
  -- the reply that answered it), when there is one.
  message_id uuid,
  -- Whose message the quote is from: user (the client) or assistant (the agent).
  message_role text check (message_role in ('user', 'assistant')),
  -- The whole message at the time, so the note reads on its own.
  message_text text,
  -- The sentence Amir marked, if any.
  quote text,
  text text not null,
  -- Free label, e.g. תגובה / ניתוח / אינטואיציה.
  tag text
);

create index if not exists research_notes_created_at_idx on research_notes (created_at desc);
create index if not exists research_notes_conversation_id_idx on research_notes (conversation_id);
