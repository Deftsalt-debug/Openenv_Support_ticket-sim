from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server.app import BODY_LIMIT, COOKIE, app
from server.sessions import Sessions
from server.support_triage_environment import SupportTriageEnvironment


@pytest.fixture
def http() -> Iterator[TestClient]:
    with TestClient(app) as client:
        yield client


def test_interleaved_clients_never_share_actions(http: TestClient) -> None:
    other = TestClient(app)
    try:
        a = http.post("/reset", json={"task_id": "task_2"}).json()
        b = other.post("/reset", json={"task_id": "task_3"}).json()
        assert a["metadata"]["episode_id"] != b["metadata"]["episode_id"]
        assert http.post("/step", json={"priority": "P1_HIGH"}).is_success
        assert other.get("/state").json()["step_count"] == 0
        assert http.get("/state").json()["task_id"] == "task_2"
        assert other.get("/state").json()["task_id"] == "task_3"
        http.delete("/session")
        assert http.get("/state").status_code == 409
        assert other.get("/state").status_code == 200
    finally:
        other.close()


def test_cookie_rotation_and_no_store(http: TestClient) -> None:
    first = http.post("/reset")
    old = http.cookies[COOKIE]
    assert "HttpOnly" in first.headers["set-cookie"]
    assert "samesite=strict" in first.headers["set-cookie"].lower()
    assert first.headers["cache-control"] == "no-store"
    http.post("/reset")
    assert old != http.cookies[COOKIE]
    assert app.state.sessions.get(old) is None
    assert http.get("/state").headers["cache-control"] == "no-store"


def test_compatibility_envelope_and_completed_episode(http: TestClient) -> None:
    assert http.post("/step", json={}).status_code == 409
    assert http.post("/reset").json()["ticket"]
    for n in range(5):
        obs = http.post("/step", json={"action": {"priority": "P1_HIGH"}}).json()
        assert obs["observation"]["ticket"] == obs["ticket"]
        assert obs["info"] == obs["metadata"]
        assert obs["done"] == (n == 4)
    assert http.post("/step", json={}).status_code == 409
    assert http.get("/state").json()["step_count"] == 5


@pytest.mark.parametrize(
    ("endpoint", "body", "status"),
    [
        ("reset", "{", 400),
        ("reset", "[]", 400),
        ("reset", '{"seed":true}', 422),
        ("reset", '{"task_id":"missing"}', 422),
        ("step", '{"action":null}', 422),
        ("step", '{"priority":"private input"}', 422),
        ("step", '{"wrong":1}', 422),
        ("step", '{"draft_response":"' + ("x" * 4097) + '"}', 422),
        ("reset", "x" * (BODY_LIMIT + 1), 413),
    ],
    ids=[
        "malformed",
        "array",
        "seed",
        "task",
        "null",
        "priority",
        "extra",
        "long draft",
        "oversize",
    ],
)
def test_invalid_input_preserves_episode(
    http: TestClient, endpoint: str, body: str, status: int
) -> None:
    http.post("/reset")
    before = http.get("/state").json()
    reply = http.post("/" + endpoint, content=body)
    assert reply.status_code == status
    assert set(reply.json()) == {"error"}
    assert "private input" not in reply.text
    assert http.get("/state").json() == before


def test_socket_recovers_and_isolates_clients(http: TestClient) -> None:
    with http.websocket_connect("/ws") as a, http.websocket_connect("/ws") as b:
        for socket in (a, b):
            socket.send_json({"type": "reset"})
            assert socket.receive_json()["type"] == "reset_result"
        for raw in ["{", "[]", '{"type":"step","action":{"priority":"bad"}}']:
            a.send_text(raw)
            assert a.receive_json()["type"] == "error"
        a.send_bytes(b"bad")
        assert a.receive_json()["type"] == "error"
        a.send_json({"type": "step", "action": {}})
        assert a.receive_json()["info"]["step"] == 1
        b.send_json({"type": "state"})
        assert b.receive_json()["state"]["step_count"] == 0


def test_foreign_socket_origin_declined(http: TestClient) -> None:
    with (
        pytest.raises(WebSocketDisconnect),
        http.websocket_connect("/ws", headers={"origin": "https://untrusted.invalid"}),
    ):
        pytest.fail("Should reject origin")


def test_capacity_expiry_and_access_refresh() -> None:
    now = 0.0
    store = Sessions(capacity=2, idle=10, clock=lambda: now)
    a = store.replace("", SupportTriageEnvironment())
    b = store.replace("", SupportTriageEnvironment())
    with pytest.raises(OverflowError):
        store.replace("", SupportTriageEnvironment())
    now = 8
    assert store.get(a)
    now = 10
    assert store.get(b) is None
    assert store.get(a)
    assert store.replace("", SupportTriageEnvironment())
    store.close()
    assert store.get(a) is None
