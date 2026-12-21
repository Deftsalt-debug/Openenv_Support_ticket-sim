"""Run from stdin in an isolated container after the server starts."""

import os
from urllib.request import urlopen

from support_triage_env import Priority, SupportTriageClient, TriageAction

base = f"http://127.0.0.1:{os.environ['PORT']}"
for path, marker in [
    ("/practice", b"Triage desk"),
    ("/practice/app.js", b"new WebSocket"),
    ("/practice/style.css", b".workspace"),
    ("/practice/options", b"task_3"),
]:
    with urlopen(base + path, timeout=5) as response:
        assert marker in response.read(), path
print("Packaged practice UI passed")

with SupportTriageClient.remote(base) as a, SupportTriageClient.remote(base) as b:
    a.reset("task_1")
    b.reset("task_2")
    for index in range(5):
        obs = a.step(TriageAction(priority=Priority.P1_HIGH))
        assert obs.done == (index == 4)
    assert a.state().step_count == 5
    assert b.state().task_id == "task_2"
    assert b.state().step_count == 0
    print("Independent HTTP episodes passed")
