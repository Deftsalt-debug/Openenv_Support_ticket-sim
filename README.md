---
title: Support Triage Env
emoji: 🎫
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8000
tags:
  - openenv
pinned: false
---
# Support triage environment

Evaluate a support agent on a seeded queue of synthetic tickets. Each step grades one action, returns feedback and advances the queue. The final score is the mean of the step rewards, each between 0 and 1.

| Task | Tickets | Graded fields |
| --- | ---: | --- |
| `task_1` | 5 | Priority |
| `task_2` | 8 | Priority, category, sentiment and team |
| `task_3` | 10 | All four labels, decision, draft reply and escalation reason |

The hard task samples from 15 scenarios. Draft grading uses length, the customer’s name and keyword matches. Treat this score as a heuristic.

## Practise in a browser

Run `server` after installation and open [Triage desk](http://127.0.0.1:8000/practice). The first queue is ready to grade. **New queue** changes the exercise or seed. **Guide** explains the rubric. Check one decision at a time and use **Review** to compare a ticket, your answer and the grader’s feedback. At the end, **Save results** downloads a JSON file including the synthetic messages, your drafts and the scores.

![Practice a synthetic documentation ticket](docs/practice.jpg)

Each tab uses a separate WebSocket and the same grader as the Python client. No keys or model calls are needed. Drafts never go to a customer. Keep the tab open. Reconnecting compares each complete ticket before replaying a confirmed answer on a fresh socket. Each reward and its field scores must still match. A changed queue leaves the draft in place and pauses submission. Reloading the page, closing the tab or starting another queue clears that tab's work. The browser seed control accepts signed 32-bit integers.

## Run locally

Use Python 3.10+ in a virtual environment and run `python -m pip install .`. No model or credentials are required.

```python
from support_triage_env import Priority, SupportTriageClient, TriageAction

with SupportTriageClient.local() as client:
    observation = client.reset(task_id="task_1", seed=42)
    while not observation.done:
        print(observation.ticket.subject)
        observation = client.step(TriageAction(priority=Priority.P1_HIGH))
    print(observation.metadata["episode_score"])
```

## Serve episodes

Run `server` for a local API at `http://127.0.0.1:8000`, or build a container.

```sh
docker build -t support-triage .
docker run --rm -p 127.0.0.1:8000:8000 support-triage
```

Use `SupportTriageClient.remote("http://127.0.0.1:8000")` in the same example. HTTP callers must retain the cookie from `POST /reset`. Send `{"action":{"priority":"P1_HIGH"}}` to `POST /step`, inspect `GET /state` and release the session with `DELETE /session`. Invalid actions leave the queue intact. Each `/ws` socket has its own episode and accepts JSON messages with `type` set to `reset`, `step` or `state`.

The single worker holds up to 256 HTTP sessions in memory. Idle sessions expire after 30 minutes. Restarting clears all sessions. Keep the API on a trusted network. `HOST` and `PORT` configure the listener. `TRIAGE_ORIGINS` accepts comma-separated browser origins.

## Development

With uv and Make installed, run `uv sync --locked --extra dev --extra baseline` and `uv run --no-sync make verify` for lint, types, tests and a wheel. CI also exercises the container. The optional `openenv` extra installs the SDK.

For a paid model run, configure `OPENAI_API_KEY` and use `uv run --no-sync triage-baseline --mode local`. Results go to `baseline_results.json`. The evaluation harness in `inference.py` uses `HF_TOKEN` or `API_KEY`, plus optional `MODEL_NAME` and `API_BASE_URL`. Only use providers you trust.

[Scoring rules](tasks/graders.py) · [Task definitions](tasks/task_definitions.py) · [Audit and licensing question](AUDIT.md)

## Practice screen regression checks

Run `node --test tests/practice.test.cjs` with Node.js 22 or later to test interrupted connections and queue changes. These tests use only built-in modules and synthetic tickets. The Python suite checks that every graded field has its own explanation.
