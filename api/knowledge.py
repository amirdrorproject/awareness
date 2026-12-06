"""The tools the agent can call during a turn.

Until v10 this held the expression-bank tools, which read the career agent's
Pinecone index (career-agent-rag-beta, namespace "default"). v10 disconnects
the agent from that index: the agent gets its tools from the Business
Awareness library instead (its own namespace, with tool 1, patterns and the
blocks), which is added here when it is set up. Until then the agent has no
tools, and nothing on the chat path reads Pinecone.
"""

# Kept as a single mode so callers (and the knowledge_mode column on saved
# turns) stay valid; "search" and "full" were the expression-bank modes.
KNOWLEDGE_MODES = ("none",)

TOOLS_BY_MODE = {"none": []}


def run_tool(name: str, tool_input: dict) -> tuple[str, dict]:
    """Runs a tool call. Returns the text Claude gets back, plus a record for logging."""
    raise ValueError(f"Unknown tool: {name}")
