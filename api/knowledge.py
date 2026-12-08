"""The tools the agent can call during a turn.

Until v10 this held the expression-bank tools, which read the career agent's
Pinecone index (career-agent-rag-beta). v10 disconnects the agent from that
index: its only tool is the Business Awareness library, in its own index
(api/library.py).
"""

from .library import SEARCH_LIBRARY_TOOL, run_search

# "library" is the chat's mode; "none" (no tools) is kept for test scripts.
# "search" and "full" were the expression-bank modes.
KNOWLEDGE_MODES = ("library", "none")

TOOLS_BY_MODE = {"library": [SEARCH_LIBRARY_TOOL], "none": []}


def run_tool(name: str, tool_input: dict) -> tuple[str, dict]:
    """Runs a tool call. Returns the text Claude gets back, plus a record for logging."""
    if name == "search_library":
        return run_search(tool_input)
    raise ValueError(f"Unknown tool: {name}")
