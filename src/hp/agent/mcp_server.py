"""HP Agent over MCP: three read-only tools for LLM-driven callers.

Run over stdio: ``uv run python -m hp.agent``. Point ``HP_DEMO_OUT`` at a demo
output directory (default ``out/demo``). See docs/adr/005-read-only-mcp-tools.md.
"""

from __future__ import annotations

from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from hp.agent import tools

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)

server = MCPServer(
    name="hp-agent",
    instructions=(
        "Read-only access to the high-propensity model: who to target, which model is in "
        "production, and why it did or did not retrain. Nothing here can train or promote."
    ),
)


def _call(fn, *args, **kwargs) -> dict:
    try:
        return fn(*args, **kwargs)
    except tools.ToolInputError as e:
        raise ToolError(str(e)) from None


@server.tool(name="get-propensity-audience", annotations=READ_ONLY)
def get_propensity_audience(
    as_of: Annotated[str, Field(description="Last day of the window, YYYY-MM-DD.")],
    lookback_days: Annotated[
        int, Field(ge=1, le=tools.MAX_LOOKBACK_DAYS, description="Window length in days.")
    ] = 14,
    min_days_in_top_k: Annotated[
        int,
        Field(
            ge=1,
            description="Keep users in the daily top-k on at least this many days. Must be <= lookback_days.",
        ),
    ] = 3,
    limit: Annotated[int, Field(ge=1, le=1000, description="Maximum users returned.")] = 100,
) -> dict:
    """Users who were repeatedly among the most likely buyers: a campaign audience."""
    return _call(tools.get_propensity_audience, as_of, lookback_days, min_days_in_top_k, limit)


@server.tool(name="get-model-status", annotations=READ_ONLY)
def get_model_status(
    market: Annotated[str, Field(description="Market code.")] = "DEMO",
) -> dict:
    """The production model, who approved it and on what gate result, and today's retrain decision."""
    return _call(tools.get_model_status, market)


@server.tool(name="explain-retrain-decision", annotations=READ_ONLY)
def explain_retrain_decision(
    day: Annotated[
        str | None, Field(description="Decision day, YYYY-MM-DD. Omit for the latest.")
    ] = None,
) -> dict:
    """Why the loop did or did not retrain on a day, with the numbers and drift evidence."""
    return _call(tools.explain_retrain_decision, day)
