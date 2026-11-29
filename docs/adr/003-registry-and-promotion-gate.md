# ADR 003: A registry with one production pointer per market, behind a gate and a person

**Status:** Accepted

## Context

The simplest training loop trains a few algorithms, picks the one with the
best recall, and copies it over production. Nothing compares it with the model
already in production. That is the biggest risk in the whole loop, more than
any drift logic: a bad training window or a data bug goes straight to the
campaign audience.

Such a loop also cannot answer "which model produced this audience list?"
There is no version and no pointer, only the newest file in a bucket.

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
   - Primary metric: recall@k must **improve by at least 0.01**. A candidate
     that is only as good as production is not worth a reviewer's time or
     the risk of a change. A "not worse" rule (tolerance 0) passes exactly that
     candidate: in the end-to-end demo, a model trained on pre-change data
     matched the Champion and would have been promoted.
   - Secondary: precision@k may fall by up to 0.002 and PR-AUC by up to
     0.005. Small trade-offs are allowed, so noise alone does not block every
     candidate.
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
7. **Models are stored with cloudpickle**, not MLflow's default skops format,
   which refuses XGBoost and CatBoost types. Unpickling runs code, so only
   this project's own pipelines may write to the registry. That is an access
   control rule on the registry's storage, not something the format enforces.

## Consequences

- At any time, "what is production for market X" has exactly one answer. That
  answer leads back to a gate report and an approver.
- Each audience row can carry the model version that scored it, so campaign
  results can be tied to a model.
- The minimum gain and the tolerances are a policy choice. Set them from the run-to-run spread of
  re-training the same model on the same data; otherwise the gate measures
  noise.
- A person is the bottleneck. That is intended: promotion is rare and changes
  what customers receive. The gate report is written to be read in a minute.
- MLflow 3 returns model versions as integers, while references here are
  strings. Versions go through `str()` wherever a reference is built or
  compared; without it, `rollback`
  would never skip the current Champion and would "roll back" to itself
  (`test_rollback_restores_the_previous_champion`).
