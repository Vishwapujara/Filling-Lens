import threading
import time
from collections import deque


class RateLimiter:
    """Token-bucket limiter enforcing at most `max_per_second` calls per rolling second.

    SEC's fair access policy caps automated requests at 10/sec per declared User-Agent;
    exceeding it gets your IP temporarily blocked.
    """

    def __init__(self, max_per_second: int = 10):
        self.max_per_second = max_per_second
        self._timestamps = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            while self._timestamps and now - self._timestamps[0] >= 1.0:
                self._timestamps.popleft()

            if len(self._timestamps) >= self.max_per_second:
                sleep_for = 1.0 - (now - self._timestamps[0])
                if sleep_for > 0:
                    time.sleep(sleep_for)
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= 1.0:
                    self._timestamps.popleft()

            self._timestamps.append(time.monotonic())
