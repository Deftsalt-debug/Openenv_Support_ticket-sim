"""In-memory episode leases for the single-worker HTTP server."""

from collections import OrderedDict
from collections.abc import Callable
from secrets import token_urlsafe
from time import monotonic

from server.support_triage_environment import SupportTriageEnvironment


class Sessions:
    """All methods run synchronously on the server event loop."""

    def __init__(
        self, capacity: int = 256, idle: float = 1800, clock: Callable[[], float] = monotonic
    ) -> None:
        self._sessions: OrderedDict[str, tuple[float, SupportTriageEnvironment]] = OrderedDict()
        self._capacity = capacity
        self._idle = idle
        self._clock = clock

    def _expire(self) -> None:
        cutoff = self._clock() - self._idle
        while self._sessions:
            oldest = next(iter(self._sessions))
            if self._sessions[oldest][0] > cutoff:
                break
            self.remove(oldest)

    def get(self, key: str) -> SupportTriageEnvironment | None:
        self._expire()
        if key not in self._sessions:
            return None
        _, env = self._sessions[key]
        self._sessions[key] = (self._clock(), env)
        self._sessions.move_to_end(key)
        return env

    def replace(self, previous: str, env: SupportTriageEnvironment) -> str:
        self._expire()
        self.remove(previous)
        if len(self._sessions) >= self._capacity:
            raise OverflowError("Session capacity reached")
        key = token_urlsafe(32)
        self._sessions[key] = (self._clock(), env)
        return key

    def remove(self, key: str) -> None:
        item = self._sessions.pop(key, None)
        if item:
            item[1].close()

    def close(self) -> None:
        for key in list(self._sessions):
            self.remove(key)
