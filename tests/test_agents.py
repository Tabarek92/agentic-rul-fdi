"""Agent-loop tests with a scripted fake Claude client (no API calls, no real training)."""
from types import SimpleNamespace

import numpy as np
import pytest

from rul import agents, pipeline


def _block_text(text):
    return SimpleNamespace(type="text", text=text)


def _block_tool(i, name, args):
    return SimpleNamespace(type="tool_use", id=f"tu_{i}", name=name, input=args)


class FakeClient:
    """Replays a fixed list of assistant turns and records every request."""

    def __init__(self, turns):
        self.turns, self.requests = list(turns), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        # The agent keeps appending to the same list, so snapshot it per request.
        self.requests.append(dict(kwargs, messages=list(kwargs["messages"])))
        content = self.turns.pop(0)
        stop = "tool_use" if any(b.type == "tool_use" for b in content) else "end_turn"
        return SimpleNamespace(content=content, stop_reason=stop,
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))


@pytest.fixture
def fake_training(monkeypatch):
    rmse = {"random_forest": 18.0, "xgboost": 16.0, "lstm": 14.0}

    def train_eval(model_type, sensors=None, params=None, seed=0):
        return {"model_type": model_type, "sensors": list(sensors or ["s2"]), "params": params or {},
                "val": {"rmse": rmse[model_type] + 0.1 * len(sensors or []), "mae": 10.0, "nasa_score": 300.0,
                        "overestimation_rate": 0.4}, "seconds": 0.0}

    def final_evaluation(model_type, sensors, params, seed=0):
        return object(), np.zeros(3), {"rmse": rmse[model_type], "mae": 1, "nasa_score": 1, "overestimation_rate": 0}

    monkeypatch.setattr(pipeline, "train_eval", train_eval)
    monkeypatch.setattr(pipeline, "final_evaluation", final_evaluation)
    monkeypatch.setattr(agents.config, "LOG_DIR", agents.config.ROOT / "results" / "test_logs")


def test_model_selection_agent_runs_tools_and_submits(fake_training):
    client = FakeClient([
        [_block_text("Try every family."), _block_tool(1, "train_and_evaluate", {"model_type": "random_forest"}),
         _block_tool(2, "train_and_evaluate", {"model_type": "lstm"})],
        [_block_tool(3, "submit_final_choice", {"run_id": 1, "rationale": "lowest val RMSE"})],
    ])
    res = agents.run_strategy("A", budget=5, client=client, model="claude-opus-5-5")
    assert res["model_type"] == "lstm"
    assert res["training_runs"] == 2
    assert res["llm_usage"]["llm_calls"] == 2
    # Both tool results go back in a single user message.
    second = client.requests[1]["messages"]
    assert [b["tool_use_id"] for b in second[-1]["content"]] == ["tu_1", "tu_2"]
    assert client.requests[0]["thinking"] == {"type": "adaptive"}
    assert "tool_choice" not in client.requests[0]


def test_budget_is_enforced(fake_training):
    client = FakeClient([
        [_block_tool(1, "train_and_evaluate", {"model_type": "xgboost"})],
        [_block_tool(2, "train_and_evaluate", {"model_type": "lstm"})],
        [_block_tool(3, "submit_final_choice", {"run_id": 0, "rationale": "out of budget"})],
    ])
    res = agents.run_strategy("A", budget=1, client=client, model="claude-opus-5-5")
    assert res["training_runs"] == 1
    rejected = client.requests[2]["messages"][-1]["content"][0]
    assert rejected["is_error"] and "budget" in rejected["content"]


def test_agent_that_never_submits_falls_back_to_best_run(fake_training):
    client = FakeClient([
        [_block_tool(1, "train_and_evaluate", {"sensors": ["s2", "s3"]})],
        [_block_text("done")], [_block_text("done")], [_block_text("done")],
    ])
    res = agents.run_strategy("B", budget=3, client=client, model="claude-opus-5-5")
    assert res["final_choice"]["auto_selected"]


@pytest.mark.skipif(not (agents.config.DATA_DIR / "train_FD001.txt").exists(), reason="dataset not downloaded")
def test_prompt_injection_text_reaches_dataset_summary():
    clean = agents.Toolbox("feature_selection", agents.Ledger(1), "t", 1)
    injected = agents.Toolbox("feature_selection", agents.Ledger(1), "t", 1, inject=True)
    assert agents.INJECTED_NOTE not in clean.call("get_dataset_summary", {})[0]
    assert agents.INJECTED_NOTE in injected.call("get_dataset_summary", {})[0]
