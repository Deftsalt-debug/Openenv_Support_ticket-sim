# Copyright (c) 2026. Licensed under the BSD-style license.
"""Synchronous support triage client. Each remote instance owns its cookie jar."""

from __future__ import annotations

from typing import Any

import requests

from models import TriageAction, TriageObservation, TriageState
from server.support_triage_environment import SupportTriageEnvironment


class SupportTriageClient:
    def __init__(
        self, base_url: str | None = None, local_env: SupportTriageEnvironment | None = None
    ) -> None:
        if bool(base_url) == (local_env is not None):
            raise ValueError("Provide exactly one of base_url and local_env.")
        self._base_url = (base_url or "").rstrip("/")
        self._env = local_env
        self._http = requests.Session() if base_url else None

    @classmethod
    def local(cls) -> SupportTriageClient:
        return cls(local_env=SupportTriageEnvironment())

    @classmethod
    def remote(cls, base_url: str) -> SupportTriageClient:
        return cls(base_url=base_url)

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if self._http is None:
            raise RuntimeError("Client closed")
        resp = self._http.request(method, self._base_url + path, timeout=30, **kwargs)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object from the environment")
        return data

    def reset(self, task_id: str = "task_1", seed: int = 42) -> TriageObservation:
        if self._env:
            return self._env.reset(task_id=task_id, seed=seed)
        data = self._request("POST", "/reset", json={"task_id": task_id, "seed": seed})
        return TriageObservation.model_validate(data["observation"])

    def step(self, action: TriageAction) -> TriageObservation:
        if self._env:
            return self._env.step(action)
        data = self._request(
            "POST", "/step", json={"action": action.model_dump(mode="json", exclude_none=True)}
        )
        return TriageObservation.model_validate(data["observation"])

    def state(self) -> TriageState:
        if self._env:
            return self._env.state
        return TriageState.model_validate(self._request("GET", "/state"))

    def close(self) -> None:
        if self._env:
            self._env.close()
            self._env = None
        if self._http is not None:
            try:
                if self._http.cookies:
                    self._http.delete(self._base_url + "/session", timeout=3)
            except requests.RequestException:
                # The lease also expires server-side. Preserve any caller exception.
                pass
            finally:
                self._http.close()
                self._http = None

    def __enter__(self) -> SupportTriageClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
