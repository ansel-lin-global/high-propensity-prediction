# ADR 005: Expose the HP Agent over MCP, next to A2A

**Status:** Accepted

## Context

The HP Agent was first exposed over A2A (Agent2Agent), because the main caller
was another agent: an audience-planning assistant that already spoke A2A.

Once built, the three capabilities turned out to be **synchronous, read-only
lookups with fixed parameters** that answer in seconds. None of A2A's task
machinery was used: no long-running tasks, no follow-up questions, no
streaming, no push notifications. Every call returned a single message. In
shape they were "an API plus a manual", which is what an MCP tool is.

MCP also gives the caller something A2A does not: a machine-readable list of
tools with a JSON Schema per parameter. An LLM that picks tools at run time can
fill arguments correctly from `tools/list` without reading a contract document.
A2A skills are described in prose only.

## Decision

1. **Add MCP; keep A2A.** Existing A2A callers do not migrate. Both entry
   points call the same functions (`hp.agent.tools`), so validation and error
   text exist once.
2. **Tools map one-to-one to the skills, with the same names.**
   - Ranges go in the schema (`lookback_days` 1–30), so an LLM sees the limit
     before calling.
   - JSON Schema cannot say `min_days_in_top_k <= lookback_days`, so that rule
     is in the description and checked in the tool, with an error a model can
     act on.
3. **Synchronous and stateless.** The calls are short, so long-running task
   support is not needed. A stateless server works with scale-to-zero hosting
   and needs no per-instance session.
4. **Authentication stays at the platform.** In production, callers are
   service identities authorised by the hosting platform's IAM. OAuth in MCP
   solves "which human is this", and there are no human callers yet. This repo
   runs over stdio for local use.

## When to revisit

- **Drop A2A** once an LLM-driven caller uses MCP and the A2A entry has no
  traffic.
- **A2A is the right entry** for anything that triggers training, needs
  approval, or runs for minutes. Those need task state and follow-ups, which
  is A2A's strength, and synchronous MCP calls fit them badly.
- **Add OAuth** when individual people connect from an LLM client.

## Consequences

- Two entry points to document and test, kept cheap by sharing one
  implementation.
- `test_three_read_only_tools_with_schemas` checks that the schema exposes the
  limit, and `test_cross_field_limit_is_checked_by_the_tool` checks the rule
  the schema cannot express.
