"""The optional practice UI never borrows a caller's API episode."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from models import Priority, ReviewDecision
from server.app import COOKIE, app
from tasks import TASK_REGISTRY


@pytest.fixture
def http() -> Iterator[TestClient]:
    with TestClient(app) as browser:
        yield browser


def test_practice_assets_and_isolation(http: TestClient) -> None:
    assert http.get("/").json()["practice"] == "/practice"
    http.post("/reset", json={"task_id": "task_2", "seed": 5})
    cookie = http.cookies[COOKIE]
    initial = http.get("/state").json()
    for route, mime in [
        ("/practice", "text/html"),
        ("/practice/style.css", "text/css"),
        ("/practice/app.js", "text/javascript"),
    ]:
        resource = http.get(route)
        assert resource.status_code == 200
        assert resource.headers["content-type"].startswith(mime)
        assert "script-src 'self'" in resource.headers["content-security-policy"]
        assert resource.headers["x-content-type-options"] == "nosniff"
    assert http.get("/practice/nonexistent").status_code == 404
    with http.websocket_connect("/ws") as socket:
        socket.send_json({"type": "reset", "task_id": "task_1", "seed": 42})
        assert socket.receive_json()["ticket"]
        socket.send_json({"type": "step", "action": {"priority": "P3_LOW"}})
        assert socket.receive_json()["metadata"]["step"] == 1
    assert http.cookies[COOKIE] == cookie
    assert http.get("/state").json() == initial


def test_public_choices_match_the_grader(http: TestClient) -> None:
    data = http.get("/practice/options").json()
    assert data["choices"]["priority"] == [v.value for v in Priority]
    assert data["choices"]["decision"] == [v.value for v in ReviewDecision]
    assert len(data["tasks"]) == len(TASK_REGISTRY)
    for item in data["tasks"]:
        task = TASK_REGISTRY[item["id"]]
        assert set(item) == {"id", "fields", "title", "count"}
        assert item["fields"] == task.evaluated_fields
        assert item["count"] == task.num_tickets
    assert COOKIE not in http.cookies


def test_explanation_for_every_field_including_escalation(http: TestClient) -> None:
    with http.websocket_connect("/ws") as socket:
        socket.send_json({"type": "reset", "task_id": "task_3", "seed": 42})
        assert socket.receive_json()["ticket"]
        for _ in range(10):
            socket.send_json({"type": "step", "action": {"priority": "P3_LOW"}})
            meta = socket.receive_json()["metadata"]
            assert meta["field_feedback"].keys() == meta["field_scores"].keys()
            assert meta["field_feedback"]["escalation_reason"]
            assert meta["field_feedback"]["priority"]
