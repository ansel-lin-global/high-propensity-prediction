# ADR 001: Drift signals are evidence, not a retrain switch

**Status:** Accepted

## Context

In v1, drift decided retraining on its own. Data drift was a single score, the
sum of per-feature severities weighted by feature importance, and retraining
started when it crossed a threshold. Concept drift was a count of five flags;
three or more meant retrain.

A review of the production implementation found five defects:

1. **PSI compared different intervals.** Reference and current data were
   binned independently, each over its own range. A feature whose whole
   distribution moved scored close to zero.
2. **Jensen-Shannon on the wrong scale.** The JS distance was squared into a
   divergence, but thresholds had been chosen for the distance. Categorical
   drift was systematically under-reported.
3. **The baseline saw the future.** Concept drift compared today with a 7-day
   rolling mean that included today, so a sudden drop partly hid inside its
   own reference.
4. **Correlated flags were counted as independent.** Three of the five concept
   flags (recall@k, precision@k, conversion rate) came from the same
   purchase-event query. One broken tracking tag could light all three, cross
   the `>= 3` rule, and retrain the model on labels that were wrong.
5. **The single score hid what happened.** One number could mean "a key feature
   collapsed" or "many minor features wobbled". The severity mapping
   (`none=0, mild=1, strong=3`) and the 0.3 / 1.0 cut-offs had no derivation.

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

Each defect has a regression test in `tests/test_drift.py` that fails on the v1
logic (kept in `tests/v1_reference.py`) and passes on v2.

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
