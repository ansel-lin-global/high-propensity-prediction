# ADR 002: Retrain automatically on concept drift, but only to produce a candidate

**Status:** Accepted

## Context

[ADR 001](001-drift-as-evidence.md) took the retrain decision away from
drift scores. That leaves two options, and both are poor:

- **People decide.** Drift reports arrive daily, but people rarely read them
  daily, so models end up changing only at scheduled training, even after
  performance has clearly dropped.
- **Retrain on drift.** Feature drift measures inputs moving, not the model
  getting worse. A covariate shift with an unchanged purchase rule moves every
  drift metric and gives a retrain nothing to learn; high drift does not mean
  retraining helps.

The asymmetry that resolves this: **training is cheap, promotion is risky.** A
bad candidate that never reaches production costs one training run. So
retraining can be automatic as long as promotion is not
([ADR 003](003-registry-and-promotion-gate.md)).

## Decision

1. **A trigger only produces a candidate (Challenger).** It goes through the
   promotion gate and needs a person's approval. Nothing here changes that.
2. **Only concept drift can trigger, measured as online recall@k.** Trigger when
   the mean recall@k of the last 7 days is below the mean of the 28 days before
   them by more than `k` standard errors, on 3 consecutive days.
   - The standard error is that of the difference between the two means, from
     the market's own day-to-day spread in the baseline period:
     `σ = sd(baseline days) · √(1/7 + 1/28)`. So `k` is a z value, and small
     noisy markets get wider thresholds automatically.
   - At least 200 buyers inside the 7-day window. Otherwise recall is too noisy
     to act on, and the decision records that reason.
3. **Everything else is evidence, never a trigger.** Feature drift and score
   drift go into the candidate's report. Label drift (the overall conversion
   rate) never triggers: it reflects the market, which retraining cannot fix. A
   failed data-quality gate blocks the trigger.
4. **Guards.** At least 14 days between automatic retrains. No trigger within 7
   days of a scheduled training. No new candidate while one is waiting for
   approval.
5. **Training waits until the data covers the change.** The rule fires about
   a week after recall starts falling. At that point the 21-day training
   window holds almost no post-change data, so a candidate trained then has
   learned the old pattern. Training starts 14 days after the trigger, and
   no new trigger is accepted while one is in progress.
6. **Deterministic, not an agent.** `hp.retrain_trigger.decide` is a pure
   function. It returns a decision with a reason and the numbers behind it. The
   daily job records every decision, triggered or not, so "why didn't it
   retrain?" always has an answer.

## Choosing k

`scripts/backtest_trigger.py` runs the rule on 20 synthetic markets × 180 days
with no drift, and on markets with a concept shift of magnitude `m` on day 90,
scored by the pre-shift rule:

| k | false triggers / 100 days | caught, m=0.3 | median delay | caught, m=0.5 | median delay |
|---|---|---|---|---|---|
| 1.0 | 1.28 | 20/20 | 4.0 | 20/20 | 3.0 |
| 1.5 | 0.67 | 19/20 | 5.0 | 20/20 | 3.5 |
| **2.0** | **0.22** | **18/20** | **7.0** | **20/20** | **4.0** |
| 2.5 | 0.03 | 13/20 | 7.0 | 20/20 | 5.0 |
| 3.0 | 0.00 | 8/20 | 9.0 | 17/20 | 5.0 |

`k = 2.0`: about one false candidate per market every 15 months, each costing a
training run that the gate then rejects. Weak shifts are still caught, typically
within about a week. From 2.5 up, a third or more of weak shifts are missed. At small `k`, part of
the "caught" count is false triggers that happen to land after day 90.

### Why the standard error of the difference

The tempting estimate of σ is the spread of overlapping 7-day means over the
market's history. Those windows share most of their days, so over a short
history the spread comes out about 35% too small, and it ignores the noise in
the baseline mean itself. With that σ, "k = 1" is really about 0.6 standard
errors, and markets with no drift trigger 1–2 times per 100 days. The standard
error of the difference between the two means accounts for both.

### Why training waits

Training on the day of the trigger means training on days that are all before
the change. The end-to-end demo shows what happens then: the candidate scores
the same as the Champion. Decision 5 delays training until the window covers
the change, and the gate's minimum gain
([ADR 003](003-registry-and-promotion-gate.md)) refuses a candidate that only
matches production.

## Consequences

- A tracking outage does not trigger. Losing purchase events at random leaves
  the expected recall@k unchanged, and the buyer count falls below the minimum,
  so the decision says "too few buyers". A *non-random* outage (one platform's
  tag breaks) does bias recall. Catching that is the data-quality gate's job,
  and the trigger depends on it.
- A covariate shift with an unchanged purchase rule does not trigger, which is
  the point: inputs moving is not a reason to retrain on its own.
- The rule needs about 5 weeks of history per market before it can fire.
- **It detects a change, not a level.** If retraining does not bring recall
  back, the baseline slowly absorbs the lower level and the rule goes quiet.
  Scheduled training is the backstop. A market that stays below the level
  its Champion had at promotion needs a person to look, and that check
  belongs in the monitoring report, not in this trigger.
- These are synthetic numbers. On real data, check `k` again per market, since
  real daily recall is autocorrelated and has heavier tails than this generator.
