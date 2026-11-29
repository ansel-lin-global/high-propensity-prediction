# Using the HP Agent from an MCP client

The agent serves three read-only tools over stdio, reading the output of
`just demo`.

```bash
just demo                     # writes out/demo/
```

## Claude Code

```bash
claude mcp add hp-agent \
  -e HP_DEMO_OUT="$PWD/out/demo" \
  -- uv run --directory "$PWD" python -m hp.agent
```

Then ask, for example:

- "Which model is in production, and who approved it?"
- "Why did the model retrain at the end of March?"
- "Give me users who were in the top 5% on at least 5 of the last 14 days."
- "Same, but over the last 45 days." The schema caps the window at 30 days,
  so the model should say so and offer 30.

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `get-propensity-audience` | `as_of`, `lookback_days` (1–30), `min_days_in_top_k` (≤ lookback), `limit` | users with days in top-k and mean score, plus the model that scored them |
| `get-model-status` | `market` | champion, approver, gate result, pending candidates, latest decision |
| `explain-retrain-decision` | `day` (optional) | decision, reason, the numbers behind it, nearby feature drift, follow-up gate report |

Why these are MCP tools and when A2A fits better:
[ADR 005](adr/005-read-only-mcp-tools.md). What the agent may and may not do:
[ADR 004](adr/004-agent-autonomy-contract.md).
