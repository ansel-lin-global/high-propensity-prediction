# ADR 004: Where an agent belongs in a classical ML loop

**Status:** Accepted

## Context

There is pressure to "add an agent" to every system. In a propensity model the
risky decisions are few and specific: whether to retrain, whether to promote,
and what the model may read. An agent that can take those decisions unchecked
has the flaw of the naive loop (drift → retrain → overwrite production), plus
being non-deterministic.

The loop also contains judgement work that rules do badly: reading a drift
report and saying *why* recall fell, or writing a promotion report a
reviewer can read in a minute.

## Decision

1. **One pattern, used wherever an agent appears:**
   *deterministic signal decides → agent explains or proposes → person decides.*

   | Step | Deterministic | Agent | Person |
   |---|---|---|---|
   | Retrain? | `retrain_trigger.decide` | writes a root-cause note for the trigger | — (training only makes a candidate) |
   | Candidate | training pipeline | may propose feature changes as a separate candidate | — |
   | Promote? | promotion gate | writes the promotion report | approves or rejects |
   | Audience | daily scoring | answers questions about it (this repo's MCP tools) | uses it |

   This repo builds only the last row's agent (the read-only MCP tools). The
   other rows describe the role an agent may take, not code that exists here.
2. **The agent never promotes.** There is no tool for it. `Registry.promote`
   needs a passed gate and a named approver, and the agent's credentials do not
   reach it.
3. **The tools in this repo are read-only.** `get-propensity-audience`,
   `get-model-status` and `explain-retrain-decision` read what the loop already
   recorded. A test (`test_no_tool_can_change_the_registry`) holds that line.
4. **If an agent explores features, guard its cost and blast radius
   structurally, not by asking it to behave:**
   - It reads a snapshot of the training extract, never the raw event
     history. The snapshot's size caps the worst case.
   - Queries name their columns; no `SELECT *`. On nested event tables most of
     the bytes are in columns nobody asked for.
   - The scan budget is a multiple of what the normal pipeline scans for that
     market, not one global number. Markets differ by an order of magnitude.
   - A fixed number of attempts per drift event, so several markets drifting
     at once do not compete for one budget, plus a wall-clock timeout.
   - Read-only SQL, own market only, and every attempt is recorded as a
     reviewable commit.
5. **Out of scope for the agent:** choosing algorithms or architectures,
   calibration, and anything that changes production.

## Consequences

- The system works with no agent at all. The agent improves explanations and
  proposals; it is never on the critical path of a decision.
- Every agent output sits next to the deterministic numbers it explains, so a
  reviewer can check one against the other.
- Incident analysis that connects pipeline version, data version, model
  version and deploy history needs lineage on every record: run id, code
  version, training window. That is why the registry and the audience rows
  carry them ([ADR 003](003-registry-and-promotion-gate.md)).
