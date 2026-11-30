import hmac
import time
from collections import defaultdict, deque

import bcrypt


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, pw_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), pw_hash.encode())
    except ValueError:
        return False


def api_key_ok(provided: str | None, expected: str | None) -> bool:
    return bool(provided and expected and hmac.compare_digest(provided, expected))


class RateLimiter:
    """Small in-memory sliding-window limiter (per process)."""

    def __init__(self) -> None:
        self.events: dict[str, deque] = defaultdict(deque)

    def _trim(self, key: str, window: float) -> deque:
        q, now = self.events[key], time.monotonic()
        while q and now - q[0] > window:
            q.popleft()
        return q

    def allow(self, key: str, limit: int, window: float) -> bool:
        """Record an event; False if over the limit."""
        q = self._trim(key, window)
        if len(q) >= limit:
            return False
        q.append(time.monotonic())
        return True

    def count(self, key: str, window: float) -> int:
        return len(self._trim(key, window))

    def record(self, key: str) -> None:
        self.events[key].append(time.monotonic())

    def clear(self, key: str) -> None:
        self.events.pop(key, None)
