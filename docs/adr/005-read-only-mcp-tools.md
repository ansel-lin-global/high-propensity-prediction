# ADR 005: Expose the HP Agent's read-only capabilities as MCP tools

**Status:** Accepted

## Context

The HP Agent's callers are other agents and LLM hosts. Two protocols fit
agent callers: A2A (Agent2Agent), built around tasks, and MCP, built around
tools.

The three capabilities are **synchronous, read-only lookups with fixed
parameters** that answer in seconds. They need none of A2A's task machinery:
no long-running tasks, no follow-up questions, no streaming, no push
notifications. Every call returns a single answer. In shape they are "an API
plus a manual", which is what an MCP tool is.

MCP also gives the caller something A2A does not: a machine-readable list of
tools with a JSON Schema per parameter. An LLM that picks tools at run time can
fill arguments correctly from `tools/list` without reading a contract document.
A2A skills are described in prose only.

## Decision

1. **MCP tools over transport-independent functions.** The tools call plain
   functions in `hp.agent.tools`, so validation and error text exist once, and
   an A2A entry point, if one is needed, calls the same functions.
2. **Tools map one-to-one to the skills, with the same names.**
   - Ranges go in the schema (`lookback_days` 1–30), so an LLM sees the limit
     before calling.
   - JSON Schema cannot say `min_days_in_top_k <= lookback_days`, so that rule
     is in the description and checked in the tool, with an error a model can
     act on.
3. **Synchronous and stateless.** The calls are short, so long-running task
   support is not needed. A stateless server works with scale-to-zero hosting
   and needs no per-instance session.
4. **Authentication stays at the platform.** In a deployment, callers are
   service identities authorised by the hosting platform's IAM. OAuth in MCP
   solves "which human is this", and there are no human callers yet. This repo
   runs over stdio for local use.

## When to revisit

- **Add an A2A entry** for anything that triggers training, needs
  approval, or runs for minutes. Those need task state and follow-ups, which
  is A2A's strength, and synchronous MCP calls fit them badly.
- **Add OAuth** when individual people connect from an LLM client.

## Consequences

- A caller that only speaks A2A needs a thin adapter over the same functions;
  nothing in the tools has to change.
- `test_three_read_only_tools_with_schemas` checks that the schema exposes the
  limit, and `test_cross_field_limit_is_checked_by_the_tool` checks the rule
  the schema cannot express.
