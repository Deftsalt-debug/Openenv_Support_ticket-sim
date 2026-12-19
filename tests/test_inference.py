from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import inference
from baseline.inference import run_episode
from baseline.parsing import dict_to_action, parse_llm_response
from client import SupportTriageClient
from models import Priority


@pytest.mark.parametrize("raw", ["null", "42", "broken", '[{"priority":"P1_HIGH"}]'])
def test_non_object_is_ungraded(raw: str) -> None:
    assert parse_llm_response(raw) == {}


def test_partial_response_and_fences() -> None:
    raw = '```json\n{"priority":"P1_HIGH","category":"invalid","draft_response":42}\n```'
    action = dict_to_action(parse_llm_response(raw))
    assert action.priority == Priority.P1_HIGH
    assert action.category is None
    assert action.draft_response is None


def test_offline_baseline() -> None:
    provider = MagicMock()
    provider.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"priority":"P0_CRITICAL"}'))]
    )
    with SupportTriageClient.local() as client:
        result = run_episode(client, provider, "task_1", verbose=False)
        assert result["step_count"] == 5
        assert 0 < result["episode_score"] < 1
        assert provider.chat.completions.create.call_count == 5


def test_provider_failure_does_not_print_credentials(capsys: pytest.CaptureFixture[str]) -> None:
    provider = MagicMock()
    provider.chat.completions.create.side_effect = RuntimeError("sensitive value")
    with SupportTriageClient.local() as client:
        inference.run(provider, client)
    lines = capsys.readouterr().out
    assert "sensitive value" not in lines
    assert lines.count("[START]") == 3
    assert lines.count("[END] success=false") == 3
    assert lines.count("[STEP]") == 23
