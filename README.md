# High-Propensity Purchase Prediction

[![CI](https://github.com/ansel-lin-global/high-propensity-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/ansel-lin-global/high-propensity-prediction/actions/workflows/ci.yml)

A propensity model for e-commerce campaigns, and the MLOps loop around it: drift
monitoring, a retrain trigger, a promotion gate with human approval, and a
read-only agent interface. **The whole loop runs on a laptop with synthetic
data.** No cloud account is needed.

> This repo is a public re-implementation of a production system that runs
> across several markets. The code, data and numbers here are my own,
> written from scratch. Nothing is copied from the production codebase; the
> design decisions are written up in [`docs/adr/`](docs/adr/).

## The question it answers

Each day: *which users are most likely to buy in the next 3 days?* The top 5%
become a campaign audience. The model ranks users from behavioural features
(sessions, product views, add-to-cart, engagement, recency, device, traffic
source) aggregated over a look-back window.

The hard part is not the model, it's knowing **when the model should
change**, and making sure it changes only for the better.

## What changed from v1, and why

v1 ([write-up](https://medium.com/@ansel-lin/from-model-to-deployment-building-an-automated-high-propensity-purchase-prediction-system-2aed17de9412))
retrained whenever drift was "strong" and copied the best new model straight
over production. Running that in production taught me it was wrong in
several ways:

| v1 | Problem found | v2 | Where |
|---|---|---|---|
| A weighted drift score triggered retraining | PSI compared different bins; JS was on the wrong scale; the baseline included the day judged; 3 "independent" flags came from one query | Drift is per-feature evidence against its own noise floor, never a trigger | [ADR 001](docs/adr/001-drift-scoring-redesign.md), [#9](https://github.com/ansel-lin-global/high-propensity-prediction/pull/9) |
| Retrain on any strong drift | Feature drift said almost nothing about whether retraining helped | Only a sustained drop in online recall@k triggers, with guards; training waits until the data covers the change | [ADR 002](docs/adr/002-conditional-retrain-trigger.md), [#10](https://github.com/ansel-lin-global/high-propensity-prediction/pull/10) |
| Best-of-today overwrote production | Nothing compared against the model already there | Registry with one production pointer per market; the gate compares with the champion on the same rows; a person approves; rollback | [ADR 003](docs/adr/003-registry-and-promotion-gate.md), [#11](https://github.com/ansel-lin-global/high-propensity-prediction/pull/11) |
| — | Where should an agent go? | Deterministic signal decides → agent explains → person decides | [ADR 004](docs/adr/004-agent-autonomy-contract.md) |
| — | How should other agents call it? | Read-only MCP tools next to A2A | [ADR 005](docs/adr/005-mcp-alongside-a2a.md), [#13](https://github.com/ansel-lin-global/high-propensity-prediction/pull/13) |

Each PR has a "found while testing" section. Several decisions came from
tests or the end-to-end demo proving my first version wrong. The clearest
case: the demo promoted a retrained model with exactly zero gain, which led to
the minimum-gain gate and to delaying training after a trigger ([#12](https://github.com/ansel-lin-global/high-propensity-prediction/pull/12)).

## The loop

```mermaid
flowchart LR
    D[Daily users] --> S[Score with champion]
    S --> A[Top-k audience<br/>+ model version]
    S -. labels after 3 days .-> M[Online recall@k]
    M --> Q{Data quality OK?}
    Q -- no --> X[Blocked, logged]
    Q -- yes --> T{Sustained drop<br/>vs own baseline?}
    D --> F[Weekly feature drift] -. evidence .-> R
    T -- no --> L[Decision logged]
    T -- yes --> W[Wait 14 days<br/>for post-change data]
    W --> C[Train candidate<br/>3 algorithms, sliding windows]
    C --> G{Gate vs champion<br/>same rows}
    G -- fail --> L
    G -- pass --> R[Report] --> H{Person approves}
    H -- yes --> P[Move production pointer]
```

## Run it

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/),
[just](https://github.com/casey/just). On macOS, LightGBM also needs
`brew install libomp`.

```bash
git clone https://github.com/ansel-lin-global/high-propensity-prediction.git
cd high-propensity-prediction
uv sync
just demo        # ~20 s: 150 simulated days × 5,000 users
just test
```

The demo injects a covariate shift (day 45), a tracking outage (days 55–57)
and a concept shift (day 80), then lets the loop react:

```
2026-02-01  day  31  train      initial training: CV recall@k catboost 0.216 | lightgbm 0.204 | xgboost 0.224 → xgboost
2026-02-01  day  31  promote    production → hp-demo-xgboost v1
2026-02-19  day  49  drift      sessions psi 2.460 (floor 0.005): evidence only
2026-02-28  day  58  no retrain blocked: data quality gate failed
2026-03-30  day  88  trigger    recall@k 0.120 < line 0.184 for 3 days
2026-03-30  day  88  schedule   training on 2026-04-13 (day 102), once the window covers the change
2026-04-13  day 102  gate       PASS: better than champion on the primary metric, others within limits (recall@k +0.022 vs champion)
2026-04-15  day 104  promote    production → hp-demo-xgboost v2
```

The covariate shift is reported but never retrains. The outage is blocked
instead of retraining on broken labels. The concept shift triggers a
retrain that goes through the gate and a reviewer.

Outputs land in `out/demo/`: daily decisions with reasons, the audience with
the model that scored it, gate and drift reports, and an MLflow registry
(`uv run mlflow ui --backend-store-uri sqlite:///out/demo/mlflow.db`).

Then ask questions about the run through the MCP agent: see
[docs/agent.md](docs/agent.md).

Other recipes: `just backtest` re-runs the trigger backtest behind ADR 002;
`just compile` compiles the Kubeflow pipelines.

## Repo layout

```
src/hp/
  synthetic.py         GA4-like data with injectable drift scenarios
  drift.py             PSI / JS distance, noise floors, p-norm summary, concept signals
  retrain_trigger.py   decide(): pure, returns a decision with a reason
  train.py             LightGBM / XGBoost / CatBoost, sliding-window validation
  promotion_gate.py    Challenger vs Champion on the same rows
  registry.py          MLflow lines, production pointer, promote / rollback CLI
  demo.py              the loop, one simulated day at a time
  agent/               read-only MCP tools
pipelines/             Kubeflow (Vertex AI) definitions: thin wrappers over src/hp
scripts/               backtest
docs/adr/              design decisions
tests/                 77 tests, including the v1 defects as regression tests
```

## Stack

Python 3.12 · LightGBM, XGBoost, CatBoost, scikit-learn · MLflow (registry) ·
Kubeflow Pipelines v2 (Vertex AI) · MCP Python SDK · uv, ruff, pytest,
pre-commit, GitHub Actions

## What is not here

- The production feature SQL, market configuration, data and results.
- Deployment: CI only compiles the pipelines. The `Dockerfile` defines the
  component image but is not built in CI.
- The agent roles in ADR 004 other than the read-only tools.

## About

I'm [Ansel](https://www.linkedin.com/in/ansel-lin/), a data scientist building
predictive systems, MLOps pipelines and agent integrations for e-commerce.
Find me on [Medium](https://medium.com/@ansel-lin) or
[GitHub](https://github.com/ansel-lin-global).
