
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
