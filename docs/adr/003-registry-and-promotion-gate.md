# ADR 003: A registry with one production pointer per market, behind a gate and a person

**Status:** Accepted

## Context

In v1, every training run trained three algorithms, picked the one with the
best recall, and copied it over production. Nothing compared it with the model
already in production. This was the biggest risk in the loop, more than any
drift logic: a bad training window or a data bug went straight to the campaign
audience.

v1 also could not answer "which model produced this audience list?" There was
no version and no pointer, only the newest file in a bucket.

## Decision

1. **One version line per (market, algorithm)**, as MLflow registered models
   named `hp-<market>-<algorithm>`. Each candidate is a new version. Sliding
   window details stay in the training run, not in the registry.
2. **One production pointer per market**, the `champion` alias. Exactly one
   line per market holds it. `promote` sets it and clears it on that market's
   other lines, and reading the champion fails loudly if two lines ever hold
   it. Changing a market from LightGBM to CatBoost is moving the pointer.
3. **The gate compares against the current Champion on the same rows.** Both
   models score the same recent labelled window. Metrics logged at training
   time are not compared: they come from different periods.
   - Primary metric: recall@k, tolerance 0. The candidate may not be worse.
   - Secondary: precision@k (±0.002) and PR-AUC (±0.005). Small trade-offs are
     allowed, so noise alone does not block every candidate.
   - No Champion yet (a new market): the gate passes and says why.
4. **Promotion needs a passed gate and a named person.** The gate result is
   stored on the version (`gate_passed`, `gate_reason`, full report). `promote`
   refuses a version without a pass, or without an approver. Automatic
   retraining ([ADR 002](002-conditional-retrain-trigger.md)) can create
   candidates; it cannot call `promote`.
5. **Rollback moves the pointer back** to the most recently promoted earlier
   version and marks the current one as rolled back, so a second rollback
   cannot jump forward to it again.
6. **MLflow, self-hosted.** Chosen over the cloud vendor's registry because:
   - The registry should not depend on the pipeline runtime, which may change.
   - Aliases already express a pointer, so no separate pointer table is needed.
   - Nested runs fit the shape: market → training run → (algorithm, window).
   - It ships an MCP server, which agents can use later.

   The demo uses a local SQLite file. The same code points at a server URI in
   production.

## Consequences

- At any time, "what is production for market X" has exactly one answer. That
  answer leads back to a gate report and an approver.
- Each audience row can carry the model version that scored it, so campaign
  results can be tied to a model.
- Gate tolerances are a policy choice. Set them from the run-to-run spread of
  re-training the same model on the same data; otherwise the gate measures
  noise.
- A person is the bottleneck. That is intended: promotion is rare and changes
  what customers receive. The gate report is written to be read in a minute.

## Found while testing

MLflow 3 returns model versions as integers, while references here use
strings. In `rollback`, the check that skips the current Champion compared the
two and never matched, so "rollback" chose the current version and changed
nothing. `test_rollback_restores_the_previous_champion` caught it.
