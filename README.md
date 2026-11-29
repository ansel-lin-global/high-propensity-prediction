# High-Propensity Purchase Prediction

[![CI](https://github.com/ansel-lin-global/high-propensity-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/ansel-lin-global/high-propensity-prediction/actions/workflows/ci.yml)

A purchase-propensity model for e-commerce campaigns, and the MLOps loop around it:
drift monitoring, a retrain trigger, a promotion gate with human approval, and a
read-only agent interface over MCP. **The whole loop runs on a laptop with synthetic
data.** No cloud account is needed.

## The question it answers

Each day: *which users are most likely to buy in the next 3 days?* The top 5% become a
campaign audience. The model ranks users from behavioural features (sessions, product
views, add-to-cart, engagement, recency, device, traffic source) aggregated over a
look-back window.

The hard part is not the model. It is knowing **when the model should change**, and
making sure it changes only for the better.

## Highlights

- **Drift as calibrated evidence, not a switch.** PSI on shared reference bins, JS on
  the distance scale, and a per-feature noise floor from a 200-draw bootstrap at the
  current sample size, so "drifted" means "unlikely to be noise here", which a fixed
  threshold cannot say. Signals that share an upstream source count once; a p-norm
  summary keeps one severe feature from being averaged away. Nothing triggers on drift.
  ([ADR 001](docs/adr/001-drift-as-evidence.md))
- **A retrain trigger tuned by backtest.** Only a sustained drop in online recall@k
  triggers: the last 7 days against the 28 before, measured in standard errors of the
  difference, on 3 consecutive days, with buyer-count, data-quality and spacing guards.
  `k` was chosen from a backtest of false triggers against detection rate and delay.
  Training waits until the window covers the change.
  ([ADR 002](docs/adr/002-conditional-retrain-trigger.md))
- **Champion / challenger with a human in the loop.** An MLflow registry with one
  production pointer per market. The gate scores challenger and champion on the same
  rows and requires a minimum gain on the primary metric; promotion needs a named
  approver; rollback moves the pointer back.
  ([ADR 003](docs/adr/003-registry-and-promotion-gate.md))
- **A clear contract for agents in a classical ML loop.** Deterministic signal decides →
  agent explains or proposes → person decides. The agent never retrains, promotes or
  reads raw data on its own.
  ([ADR 004](docs/adr/004-agent-autonomy-contract.md))
- **Read-only MCP tools.** Three synchronous tools with JSON Schema limits, plus checks
  for the rules a schema cannot express, so an LLM host can answer "why did it retrain?"
  or "who approved this model?" from the run's own records.
  ([ADR 005](docs/adr/005-read-only-mcp-tools.md))
- **Pipelines that stay thin.** Kubeflow (Vertex AI) pipeline definitions wrap the same
  `src/hp` functions the demo runs, so the logic is tested once.

Each design choice has a decision record in [`docs/adr/`](docs/adr/) with its reasoning,
trade-offs and the evidence behind it.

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

The demo injects a covariate shift (day 45), a tracking outage (days 55–57) and a
concept shift (day 80), then lets the loop react. From CI (Linux x86-64):

<!-- demo-excerpt -->
```text
2026-02-01  day  31  train      initial training: CV recall@k catboost 0.227 | lightgbm 0.204 | xgboost 0.224 → catboost
2026-02-01  day  31  promote    production → hp-demo-catboost v1
2026-02-19  day  49  drift      sessions psi 2.460 (floor 0.005): evidence only
2026-02-28  day  58  no retrain blocked: data quality gate failed
2026-03-29  day  87  trigger    recall@k 0.140 < line 0.210 for 3 days
2026-03-29  day  87  schedule   training on 2026-04-12 (day 101), once the window covers the change
2026-04-12  day 101  gate       PASS: better than champion on the primary metric, others within limits (recall@k +0.022 vs champion)
2026-04-14  day 103  promote    production → hp-demo-catboost v2
```

The covariate shift is reported but never retrains. The outage is blocked instead of
retraining on broken labels. The concept shift triggers a retrain that goes through the
gate and a reviewer. (`v1` and `v2` here are MLflow model versions.)

CatBoost's scores differ slightly between CPU architectures, so on Apple Silicon
another algorithm may win and the trigger may land a day apart; the decisions are the
same. `tests/test_readme.py` checks the lines above exactly on Linux x86-64, and the
same sequence of decisions on other platforms.

Outputs land in `out/demo/`: daily decisions with reasons, the audience with the model
that scored it, gate and drift reports, and an MLflow registry
(`uv run mlflow ui --backend-store-uri sqlite:///out/demo/mlflow.db`).

Then ask questions about the run through the MCP agent: see
[docs/agent.md](docs/agent.md).

Other recipes: `just backtest` re-runs the trigger backtest behind ADR 002;
`just compile` compiles the Kubeflow pipelines.

## Engineering

- **Reproducible by construction.** A seeded GA4-like generator with injectable
  scenarios (covariate shift, concept shift, tracking outage); on a given platform the
  demo prints the same output on every run.
- **Tested at three levels.** Unit tests per module, scenario tests over the full loop
  (the outage is blocked, training waits for post-change data, the concept shift is
  recovered), and regression tests for each drift pitfall the design guards against.
- **CI** runs lint, format check, the test suite, compiles the pipelines, and runs a
  short demo on every push.

## Repo layout

```text
src/hp/
  synthetic.py         GA4-like data with injectable drift scenarios
  drift.py             PSI / JS distance, noise floors, p-norm summary, concept signals
  retrain_trigger.py   decide(): pure, returns a decision with a reason
  train.py             LightGBM / XGBoost / CatBoost, sliding-window validation
  promotion_gate.py    challenger vs champion on the same rows
  registry.py          MLflow lines, production pointer, promote / rollback CLI
  demo.py              the loop, one simulated day at a time
  agent/               read-only MCP tools
pipelines/             Kubeflow (Vertex AI) definitions: thin wrappers over src/hp
scripts/               trigger backtest
docs/adr/              design decision records
tests/                 unit, scenario and regression tests
```

## Stack

Python 3.12 · LightGBM, XGBoost, CatBoost, scikit-learn · MLflow (registry) ·
Kubeflow Pipelines v2 (Vertex AI) · MCP Python SDK · uv, ruff, pytest, pre-commit,
GitHub Actions

## Scope

- Synthetic data only: no real feature SQL, market configuration, data or results.
- Deployment: CI only compiles the pipelines. The `Dockerfile` defines the component
  image but is not built in CI.
- Of the agent roles in ADR 004, only the read-only tools are implemented.

## About

I'm [Ansel](https://www.linkedin.com/in/ansel-lin/), a data scientist building
predictive systems, MLOps pipelines and agent integrations for e-commerce.
Find me on [Medium](https://medium.com/@ansel-lin) or
[GitHub](https://github.com/ansel-lin-global).
