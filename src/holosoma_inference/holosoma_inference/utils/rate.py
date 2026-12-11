import threading
import time


class PreciseRateLimiter:
    """Thread-safe rate limiter that sleeps until period-spaced deadlines on ``time.perf_counter()``.

    Deadlines advance by one period per cycle, so sleep overshoot does not accumulate. A cycle that
    overruns its deadline returns immediately and restarts the schedule from the current time.
    """

    def __init__(self, frequency: float, max_sleep_time: float = 0.1):
        """
        Initialize rate limiter

        Args:
            frequency: Target frequency (Hz)
            max_sleep_time: Maximum single sleep time (seconds), used to avoid long blocking
        """
        self.frequency = frequency
        self.period = 1.0 / frequency
        self.max_sleep_time = max_sleep_time

        # Time control variables
        self._next_time = None
        self._lock = threading.Lock()

    def sleep(self) -> float:
        """
        Sleep until next cycle

        Returns:
            Actual sleep time (seconds)
        """
        with self._lock:
            current_time = time.perf_counter()

            if self._next_time is None:
                self._next_time = current_time + self.period

            sleep_time = self._next_time - current_time

            # If already timed out, return immediately
            if sleep_time <= 0:
                self._next_time = current_time + self.period
                return 0.0

            # Segmented sleep for higher precision
            actual_sleep_time = 0.0
            while sleep_time > 0:
                this_sleep = min(sleep_time, self.max_sleep_time)
                time.sleep(this_sleep)
                actual_sleep_time += this_sleep
                sleep_time -= this_sleep

                if sleep_time > 0:
                    current_time = time.perf_counter()
                    sleep_time = self._next_time - current_time

            self._next_time += self.period

            return actual_sleep_time


RateLimiter = PreciseRateLimiter
