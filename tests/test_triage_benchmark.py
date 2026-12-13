"""No provider traffic. SDK integration uses only an in-memory transport."""
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from baseline import inference
from baseline.benchmark.cases import development, heldout, validate
from baseline.benchmark.policies import ModelAdapter, examine, gate, policy
from baseline.benchmark.report import analyze, summarize, write_report
from baseline.benchmark.runner import MODEL, evaluate, main, prepare
from baseline.benchmark.selection import sweep
from models import TicketData, TriageObservation
from tasks.task_definitions import TASK_3

VALID = {"priority": "P3_LOW", "category": "GENERAL",
         "assigned_team": "TIER1_SUPPORT", "decision": "RESPOND"}


def ticket(subject="Question", body="I need your advice"):
    return TicketData(ticket_id="opaque", subject=subject, body=body, customer_name="Alex",
                      customer_tier="pro", channel="email", timestamp="2026-11-01T12:00:00Z")


def adapter(text=json.dumps(VALID), limit=100):
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
    return ModelAdapter(client, MODEL, limit)


def test_split_and_selection():
    dev, test = development(), heldout()
    assert len(dev) == len({x.family for x in dev}) == 15
    assert len(test) == 32 and len({x.family for x in test}) == 16
    validate(dev, test)
    threshold, sweep_rows = sweep()
    assert threshold == 2
    best = max(r["accepted"] for r in sweep_rows if not r["errors"])
    assert best == 10
    assert len([x for x in test if x.urgent and not x.required]) == 2


def test_detect_leakage_even_with_different_ids():
    a, b = development()[0], heldout()[0]
    with pytest.raises(ValueError, match="Shared family"):
        validate([a], [replace(b, family=a.family)])
    for text in [a.ticket.body.upper(), a.ticket.body + " Slightly revised."]:
        with pytest.raises(ValueError, match="Duplicate|leakage"):
            validate([a], [replace(b, ticket=b.ticket.model_copy(update={"body": text}))])


@pytest.mark.parametrize("subject,body,why", [
    ("", "receipt", "missing_input"), ("Hello", "", "missing_input"),
    ("Hello", "Thanks", "no_cue"), ("Hello", "tax", "weak"),
    ("Tax and bug", "More", "tie"), ("Tax receipt", "bug", "conflict"),
])
def test_fallback(subject, body, why):
    t = ticket(subject, body)
    assert gate(examine(t), 2) == why
    model = adapter()
    result = policy("hybrid", 2, model)(t)
    assert result.path == "model" and result.reason == why and not result.manual
    assert model.calls == 1


def test_strong_rule_no_model_or_metadata_dependency():
    t = ticket("Production outage", "The site is offline.")
    model = adapter()
    result = policy("hybrid", 2, model)(t)
    assert result == policy("rules", 2)(t.model_copy(update={"ticket_id": "billing"}))
    assert not result.manual and result.action.assigned_team == "ENGINEERING"
    assert result.action.decision == "ESCALATE" and model.calls == 0
    assert policy("rules", 2)(ticket()).manual


@pytest.mark.parametrize("text, reason", [
    ("not JSON", "invalid_response"), ("[]", "invalid_response"),
    ('{"category":"GENERAL"}', "incomplete"),
    (json.dumps(dict(VALID, decision="MAYBE")), "incomplete"),
    (json.dumps(dict(VALID, priority="P0_CRITICAL")), "inconsistent_p0"),
    (json.dumps(dict(VALID, assigned_team="PRODUCT")), "inconsistent_team"),
])
def test_shared_review(text, reason):
    for name in ("llm", "hybrid"):
        model = adapter(text)
        r = policy(name, 2, model)(ticket())
        assert r.manual and r.review_reason == reason and model.calls == 1


def test_timeout_and_budget():
    model = adapter(limit=1)
    model.client.chat.completions.create.side_effect = TimeoutError()
    assert policy("llm", 2, model)(ticket()).review_reason == "request_TimeoutError"
    with pytest.raises(RuntimeError, match="limit"):
        model(ticket())
    assert model.calls == model.client.chat.completions.create.call_count == 1


def test_adapter_matches_repository_episode():
    t = ticket()
    obs = TriageObservation(ticket=t, task_id="task_3", task_instructions=TASK_3.instructions)
    env = Mock()
    env.reset.return_value = obs
    env.step.return_value = TriageObservation(done=True)
    model = adapter("```json\n" + json.dumps(VALID) + "\n```")
    inference.run_episode(env, model.client, "task_3", model=MODEL, verbose=False)
    for name in ("llm", "hybrid"):
        assert policy(name, 2, model)(t).action == env.step.call_args.args[0]
    calls = model.client.chat.completions.create.call_args_list
    assert len(calls) == 3 and calls[0] == calls[1] == calls[2]


def test_paired_run_and_replay():
    cases, plan, meta = prepare()
    model = adapter()
    meta.update(mode="live", repeats=2)
    rows = evaluate(cases, plan, 2, 2, 42, model, iter(range(1000)).__next__)
    assert len(rows) == 192 and all(r["elapsed_ns"] == 1 for r in rows)
    assert model.calls == 88
    raw = {"metadata": meta, "rows": rows}
    result = analyze(raw)
    assert result["results"]["hybrid"]["pooled"]["all"]["calls_per_ticket"] == 12/32
    assert result["differences"]["hybrid_minus_llm"]["calls_per_ticket"] == -20/32
    for call in model.client.chat.completions.create.call_args_list:
        prompt = call.kwargs["messages"][1]["content"]
        assert all(c.family not in prompt and c.rationale not in prompt for c in cases)
    for broken in (rows[:-1], rows + [rows[0]]):
        with pytest.raises(ValueError):
            analyze(dict(raw, rows=broken))
    broken = deepcopy(rows)
    broken[1]["gold"]["team"] = "wrong"
    with pytest.raises(ValueError, match="Unpaired"):
        analyze(dict(raw, rows=broken))


def test_denominators_and_tail():
    case = heldout()[0]
    r = evaluate([case], {case.ticket.ticket_id: None}, 2, 1, 1)[0]
    rows = [deepcopy(r) for _ in range(20)]
    for i, row in enumerate(rows):
        row["elapsed_ns"] = (i+1) * 1_000_000
    rows[0]["review_reason"] = "incomplete"
    rows[1]["predicted"]["assigned_team"] = "PRODUCT"
    rows[2]["predicted"]["decision"] = "RESPOND"
    rows[3]["gold"]["required"] = False
    s = summarize(rows)
    assert s["correct"] == 18 and s["manual_rate"] == 1/20
    assert s["urgent_miss_rate"] == 2/19 and s["false_escalations"] == 1
    assert s["urgent_not_correctly_routed"] == 3
    assert s["median_ms"] == 10.5 and s["p95_ms"] == 19
    assert summarize([rows[3]])["urgent_miss_rate"] is None


def test_offline_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "never-use")
    monkeypatch.setattr("baseline.benchmark.runner.ModelAdapter", Mock(side_effect=AssertionError()))
    dest = tmp_path / "pilot"
    main(["--out", str(dest), "--repeats", "3"])
    report = (dest / "report.md").read_text()
    assert write_report(dest / "run.json") == report
    data = json.loads((dest / "summary.json").read_text())
    assert set(data["results"]) == {"rules"} and data["differences"] == {}
    assert data["results"]["rules"]["pooled"]["all"]["total_calls"] == 0
    assert "never-use" not in (dest / "run.json").read_text()
    with pytest.raises(FileExistsError):
        main(["--out", str(dest)])


@pytest.mark.parametrize("flags", [
    ["--max-calls", "44"], ["--approve-live"], ["--approve-live", "--max-calls", "43"],
    ["--approve-live", "--max-calls", "44", "--repeats", "2"],
    ["--approve-live", "--max-calls", "44"], ["--repeats", "0"],
])
def test_fail_closed(flags, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "never"), *flags])
    assert not (tmp_path / "never").exists()


def test_real_sdk_with_in_memory_transport(tmp_path, monkeypatch):
    openai = pytest.importorskip("openai")
    original = openai.OpenAI
    for key in ("ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "all_proxy", "https_proxy", "http_proxy"):
        monkeypatch.delenv(key, raising=False)
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(429, json={"error": {"message": "test"}})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant",
                                                                 "content": json.dumps(VALID)}}]})

    def local_client(**kwargs):
        assert kwargs["max_retries"] == 0
        kwargs["http_client"].close()
        kwargs["http_client"] = httpx.Client(transport=httpx.MockTransport(handle))
        return original(**kwargs)

    monkeypatch.setattr(openai, "OpenAI", local_client)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    out = tmp_path / "mock"
    main(["--out", str(out), "--approve-live", "--max-calls", "44"])
    assert len(seen) == 44
    assert all(x["model"] == MODEL and x["temperature"] == 0 and x["max_tokens"] == 500 for x in seen)
    report = (out / "report.md").read_text()
    assert "Paired differences" in report and "Check model failures" in report
