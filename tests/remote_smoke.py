"""Run from stdin in an isolated container after the server starts."""

import os

from support_triage_env import Priority, SupportTriageClient, TriageAction

base = f"http://127.0.0.1:{os.environ['PORT']}"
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
