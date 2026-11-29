import asyncio
import json

import pytest
from mcp import Client

from hp.agent import tools
from hp.agent.mcp_server import server


@pytest.fixture
def out(demo_loop, monkeypatch):
    monkeypatch.setenv("HP_DEMO_OUT", str(demo_loop.out))
    return demo_loop.out


def call(name: str, args: dict):
    async def go():
        async with Client(server) as client:
            return await client.call_tool(name, args)

    return asyncio.run(go())


def body(result) -> dict:
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)


def test_three_read_only_tools_with_schemas():
    async def go():
        async with Client(server) as client:
            return (await client.list_tools()).tools

    listed = {t.name: t for t in asyncio.run(go())}
    assert set(listed) == {
        "get-propensity-audience",
        "get-model-status",
        "explain-retrain-decision",
    }
    assert all(t.annotations.read_only_hint for t in listed.values())
    lookback = listed["get-propensity-audience"].input_schema["properties"]["lookback_days"]
    assert lookback["maximum"] == tools.MAX_LOOKBACK_DAYS  # an LLM can see the limit up front


def test_model_status_traces_the_champion(out, demo_loop):
    status = body(call("get-model-status", {}))
    champion = demo_loop.champion
    assert status["champion"]["model"] == f"{champion.name}/v{champion.version}"
    assert status["champion"]["promoted_by"] == "demo-reviewer"
    assert status["latest_decision"]["day"] == str(demo_loop.decisions[-1].day)


def test_audience_returns_repeat_top_k_users(out, demo_loop):
    as_of = str(demo_loop.decisions[-1].day)
    result = body(call("get-propensity-audience", {"as_of": as_of, "lookback_days": 14}))
    assert result["status"] == "ok"
    assert result["days_with_data"] == 14
    assert result["users"] and all(u["days_in_top_k"] >= 3 for u in result["users"])
    assert result["scored_by"].startswith("hp-demo-")


def test_lookback_over_the_limit_is_a_readable_error(out):
    result = call("get-propensity-audience", {"as_of": "2026-04-01", "lookback_days": 45})
    assert result.is_error
    assert "30" in result.content[0].text


def test_cross_field_limit_is_checked_by_the_tool(out):
    args = {"as_of": "2026-04-01", "lookback_days": 5, "min_days_in_top_k": 9}
    result = call("get-propensity-audience", args)
    assert result.is_error
    assert "min_days_in_top_k must be between 1 and lookback_days (5)" in result.content[0].text


def test_explain_a_trigger_day(out, demo_loop):
    trigger = next(d for d in demo_loop.decisions if d.trigger)
    result = body(call("explain-retrain-decision", {"day": str(trigger.day)}))
    assert result["trigger"] is True
    assert result["numbers"]["recent"] < result["numbers"]["line"]
    assert "evidence only" in result["note"]
    assert result["follow_up"]


def test_explain_a_blocked_day_shows_the_reason(out, demo_loop):
    blocked = next(d for d in demo_loop.decisions if d.reason.startswith("blocked"))
    result = body(call("explain-retrain-decision", {"day": str(blocked.day)}))
    assert result["trigger"] is False
    assert "data quality" in result["reason"]


def test_unknown_day_says_which_days_exist(out):
    result = call("explain-retrain-decision", {"day": "2020-01-01"})
    assert result.is_error
    assert "decisions exist from" in result.content[0].text


def test_no_tool_can_change_the_registry(out, demo_loop):
    before = demo_loop.registry.champion("DEMO")
    for name, args in [
        ("get-model-status", {}),
        ("explain-retrain-decision", {}),
        ("get-propensity-audience", {"as_of": str(demo_loop.decisions[-1].day)}),
    ]:
        call(name, args)
    assert demo_loop.registry.champion("DEMO") == before
