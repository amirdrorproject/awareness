export type MessageRole = "user" | "assistant";
export type MessageSource = "chat" | "langgraph";

export interface ToolCall {
  name: string;
  input: Record<string, unknown>;
  // search_library (v10): the units returned and every chunk in them.
  // Older traces (expression bank): hits with a score for search, none for the full bank.
  output?: { query?: string; units?: string[]; hits?: { title: string; id?: string; doc_id?: string; score?: number }[] };
  error?: string;
}

// How a reply came about, from the backend (api/engine.py): shown in the
// run-details panel under each reply. A failed turn carries only `error`.
export interface PromptVersion {
  source: "admin" | "file";
  created_at: string | null;
  note: string | null;
}

export interface Usage {
  input_tokens: number;
  output_tokens: number;
  cache_read_input_tokens: number;
  cache_creation_input_tokens: number;
}

export interface RunTrace {
  model?: string;
  effort?: string;
  stop_reason?: string;
  // Where the turn ran: Vercel environment, branch and commit ("local" when run locally).
  runtime?: { env: string; branch: string | null; commit: string | null; dirty?: boolean | null };
  prompt?: PromptVersion;
  // The success-analysis module's version, when it was part of the prompt.
  // A failed turn only knows that it was on.
  success_module?: { source: "admin" | "file"; created_at: string | null; note: string | null } | true | null;
  // Same for the conversation-states module, under which the agent logs each turn.
  states_module?: { source: "admin" | "file"; created_at: string | null; note: string | null } | true | null;
  turn_log?: TurnLog | null;
  // What the code records on every turn, with or without the agent's log (v10 on).
  turn_meta?: TurnMeta;
  checks?: ReplyChecks;
  system_suffix?: string | null;
  memory_loaded?: boolean;
  knowledge_mode?: string;
  history_messages?: number;
  api_calls?: number;
  thinking?: string[];
  usage?: Usage;
  cost_usd?: number | null;
  latency_s?: number;
  error?: string;
}

// The agent's own log, written before its reply (api/turn_log.py). Any field
// can be missing if the agent left it out; a field with nothing to record is "אין".
export interface TurnLog {
  // v10: the internal-movement fields, filled by a separate call after the
  // reply (source "separate_call"). v8: written by the agent itself under the
  // conversation-states module; logs saved before v10 have no version and are v8.
  version?: "v10" | "v8";
  source?: "separate_call";
  // How the separate call ran.
  meta?: ObserverMeta & { effort?: string; prompt?: PromptVersion; cost_usd?: number | null; latency_s?: number };
  // v10 fields.
  requested?: string;
  bridge?: string;
  client_style?: string;
  readiness?: string;
  open_threads?: string;
  reply_role?: string;
  loose_end?: string;
  existing_tool?: string;
  value_signal?: string;
  tool_unit?: string;
  exception?: string;
  // The v10 response role reply_role starts with; null for a role in the agent's own words.
  role_type?: string | null;
  has_exception?: boolean;
  // v8 fields.
  state?: string;
  observed?: string;
  task?: string;
  move?: string;
  avoid?: string;
  // The hypothesis on the situation, or "אין".
  hypothesis?: string;
  // The earlier field (a hypothesis held back), in logs written before it changed.
  held_hypothesis?: string;
  // State letters found in `state` (א-ה); more than one means mixed.
  states: string[];
  // The move from the fixed list that `move` starts with, if any.
  move_type: string | null;
  raw: string;
}

export interface TurnMeta {
  prompt_version: PromptVersion;
  chunk_ids: string[];
  turn_number: number;
  recorded_at: string;
}

// What the reply actually did, checked in code.
export interface ReplyChecks {
  words: number;
  flags: string[];
}

// How one research-observer call ran (api/observer.py).
export interface ObserverMeta {
  model: string;
  effort: string;
  prompt: PromptVersion;
  usage: Usage;
  cost_usd: number | null;
  latency_s: number;
}

// Call 1: the story, read before the agent's reply.
export interface ObserverStory {
  narrator: string;
  tension: string;
  opportunities: string[];
  meta: ObserverMeta;
}

// The turn's outcome, judged from the client's next message (in call 1 of the
// next turn), or marked when the conversation ended on this reply.
export interface TurnOutcome {
  focus: string;
  progress: string;
  offer: string;
  no_client_reply?: boolean;
  meta?: ObserverMeta;
}

// Call 2: the agent's choice.
export interface ObserverChoice {
  direction: string;
  multiple_questions: "כן" | "לא";
  questions_note: string;
  meta: ObserverMeta;
}

export type Classification = "לא זיהה" | "זיהה ולא נתן משקל" | "זיהה ובחר אחרת" | "לא ניתן לקבוע";

// Call 3: the opportunities from call 1 against the agent's log. `skipped`
// says why no call was made (no log, or no opportunities).
export interface ObserverComparison {
  items: { opportunity: string; classification: Classification; evidence: string }[];
  conclusion: string;
  skipped?: string;
  meta?: ObserverMeta;
}

export type Recognition = "זיהה" | "זיהה חלקית" | "לא זיהה" | "לא ניתן לקבוע";

// Whether the agent or the observer saw what Amir wrote about the story.
export interface HumanComparison {
  agent: Recognition;
  agent_evidence: string;
  observer: Recognition;
  observer_evidence: string;
  meta: ObserverMeta;
}

export type ObserverStage = "story" | "choice" | "comparison" | "done" | "error";

export interface ObserverRun {
  // The step running now; absent on a turn the observer didn't run on (it
  // can still get an outcome from the next turn).
  stage?: ObserverStage;
  error?: string;
  story?: ObserverStory;
  choice?: ObserverChoice;
  comparison?: ObserverComparison;
  outcome?: TurnOutcome;
  humanComparison?: HumanComparison;
  humanState?: "pending" | "done" | "error";
}

export interface Message {
  id: string;
  role: MessageRole;
  content: string;
  createdAt: number;
  source?: MessageSource;
  internalAuditLog?: string;
  toolCalls?: ToolCall[];
  trace?: RunTrace;
  // The saved reply's row id, so later steps can add to its trace.
  dbId?: string | null;
  observer?: ObserverRun;
  // What Amir sees in the story; text null means he skipped. Until it is set
  // the observer's results stay hidden.
  humanNote?: { text: string | null };
  // While the separate turn-log call runs, or if it failed.
  turnLogState?: "pending" | "error";
}

// A research note: something Amir noticed during a simulation. Saved apart
// from the conversation (supabase/research_notes.sql), never sent to the agent.
export interface ResearchNote {
  id: string;
  text: string;
  tag: string | null;
  // The sentence marked in the dialogue, if any.
  quote: string | null;
  // The message the note is on; null for a note on the whole conversation.
  messageId: string | null;
  // Where a conversation note is shown: after the message that was last when
  // it was written (null: before the first message).
  afterMessageId: string | null;
  dbId?: string;
  state: "saving" | "saved" | "error";
}

// What a new note is attached to, chosen before it is written.
export interface NoteTarget {
  messageId: string;
  quote: string | null;
}
