
from fastapi.testclient import TestClient
from server.app import app


def test_parallel_episodes_and_cleanup():
    with TestClient(app) as client:
        def start(seed):
            r = client.post("/reset", json={"seed": seed}, headers={"X-Triage-Session": "new"})
            assert r.status_code == 200, r.text
            return {"X-Triage-Session": r.json()["session_id"]}

        a, b = start(11), start(12)
        assert a != b
        before = client.get("/state", headers=b).json()
        assert client.post("/step", headers=a, json={"priority": "P2_MEDIUM"}).status_code == 200
        assert client.get("/state", headers=b).json() == before
        assert client.post("/reset", headers=a, json={"seed": 99}).status_code == 200
        assert client.get("/state", headers=b).json() == before
        assert client.delete("/session", headers=a).status_code == 200
        assert client.get("/state", headers=a).status_code == 404
        assert client.post("/step", headers=a, json={}).status_code == 404
        assert client.get("/state", headers=b).status_code == 200
        assert client.post("/reset").status_code == 200
        r = client.post("/step", json=[])
        assert r.status_code == 400 and "traceback" not in r.text


def test_expiration_frees_slots_without_changing_legacy_state(monkeypatch):
    import importlib
    server = importlib.import_module("server.app")
    monkeypatch.setattr(server, "MAX_HTTP_SESSIONS", 1)
    now = [10.0]
    monkeypatch.setattr(server, "monotonic", lambda: now[0])
    with TestClient(app) as client:
        headers = {"X-Triage-Session": "new"}
        key = client.post("/reset", headers=headers).json()["session_id"]
        assert client.post("/reset", headers=headers).status_code == 503
        assert client.post("/reset", content=b"{").status_code == 400
        now[0] += server.IDLE_SECONDS
        assert client.post("/reset", headers=headers).status_code == 200
        assert client.get("/state", headers={"X-Triage-Session": key}).status_code == 404


def test_recent_activity_changes_expiry_order(monkeypatch):
    import importlib
    server = importlib.import_module("server.app")
    now = [0]
    monkeypatch.setattr(server, "monotonic", lambda: now[0])
    monkeypatch.setattr(server, "IDLE_SECONDS", 10)
    with TestClient(app) as client:
        def start():
            key = client.post("/reset", headers={"X-Triage-Session": "new"}).json()["session_id"]
            return {"X-Triage-Session": key}

        a = start()
        now[0] = 1
        b = start()
        now[0] = 5
        assert client.get("/state", headers=a).status_code == 200
        now[0] = 11
        assert client.delete("/session", headers=b).status_code == 404
        assert client.get("/state", headers=a).status_code == 200


def test_bad_action_envelope_keeps_current_ticket():
    with TestClient(app) as client:
        client.post("/reset")
        previous = client.get("/state").json()
        assert client.post("/step", json={"action": []}).status_code == 400
        assert client.get("/state").json() == previous


def test_websocket_recovers_without_losing_either_episode():
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as a, client.websocket_connect("/ws") as b:
            def state(ws):
                ws.send_json({"type": "state"})
                return ws.receive_json()["state"]

            for ws in (a, b):
                ws.send_json({"type": "reset", "seed": 10})
                assert ws.receive_json()["type"] == "reset_result"
            before, other = state(a), state(b)
            assert before["episode_id"] != other["episode_id"]
            a.send_bytes(b"wrong format")
            assert a.receive_json()["type"] == "error"
            a.send_text("{")
            assert a.receive_json()["type"] == "error"
            for command in ([], None, 1, {"type": "step"}, {"type": "step", "action": []},
                            {"type": "reset", "task_id": "bad"}, {"type": "reset", "seed": []}):
                a.send_json(command)
                assert a.receive_json()["type"] == "error"
                assert state(a) == before
            a.send_json({"type": "step", "action": {"priority": "P2_MEDIUM"}})
            assert a.receive_json()["type"] == "step_result"
            assert state(a) != before
            assert state(b) == other
