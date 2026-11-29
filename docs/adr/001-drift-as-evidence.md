# ADR 001: Drift signals are evidence, not a retrain switch

**Status:** Accepted

## Context

Drift monitoring is easy to get subtly wrong, and wrong drift numbers are
dangerous when they can start a retrain. A common setup turns drift into a
switch: a single data-drift score (per-feature severities weighted by feature
importance) and a count of concept-drift flags, each with a threshold that
starts retraining. It has five pitfalls:

1. **PSI on different intervals.** If reference and current data are binned
   independently, each over its own range, a feature whose whole distribution
   moved scores close to zero.
2. **Jensen-Shannon on the wrong scale.** Squaring the JS distance into a
   divergence while keeping thresholds chosen for the distance under-reports
   categorical drift systematically.
3. **A baseline that sees the future.** Comparing today with a rolling mean that
   includes today lets a sudden drop hide inside its own reference.
4. **Correlated flags counted as independent.** Recall@k, precision@k and
   conversion rate all come from the same purchase events. One broken tracking
   tag lights all three, crosses a "three flags" rule, and retrains the model on
   labels that are wrong.
5. **A single score hides what happened.** One number can mean "a key feature
   collapsed" or "many minor features wobbled", and severity mappings and
   cut-offs on such a score rarely have a derivation.

The per-feature thresholds themselves (PSI 0.1 / 0.25) come from credit-scoring
practice. Their meaning depends on sample size: PSI from pure noise shrinks as
samples grow, so at large sample sizes a fixed 0.1 is orders of magnitude looser
than a statistical test would be (Yurdakul & Naranjo, 2020).

## Decision

1. **Build, don't buy.** Use the design ideas of Evidently, NannyML and
   deepchecks (distance-based effect sizes, reference-calibrated thresholds,
   p-norm aggregation) but implement them in about 150 lines of numpy. The
   libraries bring heavy dependencies, and in some cases telemetry or
   restrictive licences, for something this small.
2. **PSI uses bins from the reference sample**, open-ended at both sides, so
   both samples are counted on the same intervals.
3. **Categorical drift uses the JS distance** (base 2, between 0 and 1), and is
   compared on that scale.
4. **Each feature is judged against its own noise floor.** Draw two samples the
   size of the current data from the reference, compute the metric, repeat
   200 times, and take the 99th percentile. A value above the floor is unlikely
   to be sampling noise *at this sample size*, which no fixed threshold can say.
5. **Per-feature results are always kept** and sorted by size. The
   importance-weighted aggregate uses a p-norm (p = 3), so one severe drift on
   an important feature is not averaged away by many quiet ones. It is a
   summary line for reports. Nothing triggers on it.
6. **Concept signals are reported one by one with their data source.** Signals
   that share a source count as one piece of evidence. Baselines end where the
   evaluation window starts.
7. **Drift does not start retraining.** What can start it is decided separately
   in [ADR 002](002-conditional-retrain-trigger.md).

Each pitfall has a regression test in `tests/test_drift.py` that fails on the
naive logic (kept in `tests/failure_modes.py`) and passes on `hp.drift`.

## Consequences

- Reports say *which* feature moved and by how much relative to noise, which is
  what a person or an agent needs to find a cause.
- The noise floor is a per-feature test at 1%, run on every feature. On
  synthetic data with no drift, about 1–2% of feature checks still come out
  "drifted". That is acceptable for evidence, and one reason drift never acts
  on its own.
- Bootstrapping costs 0.1–0.2 s per feature at 6,000 rows. That's fine for a
  daily job. For large markets, cache the floor per reference window.
- A p-norm is still one number with blind spots: it cannot tell a slow drift
  across many features from noise. The per-feature table covers that.
