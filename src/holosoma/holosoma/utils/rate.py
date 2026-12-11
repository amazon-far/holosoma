"""Rate limiting for simulation loops."""

from __future__ import annotations

import time

from loguru import logger


class RateLimiter:
    """Paces a loop to a target frequency.

    Sleeps until absolute target times on ``time.perf_counter()``, so oversleeps don't accumulate as drift.
    """

    def __init__(self, frequency: float):
        """Initialize rate limiter.

        Parameters
        ----------
        frequency : float
            Target frequency in Hz (e.g., 1000.0 for 1000 Hz).
        """
        self.frequency: float = frequency
        self.dt: float = 1.0 / frequency
        self.next_target_time: float | None = None

        logger.info(f"Rate limiter initialized: {frequency} Hz ({self.dt * 1000:.2f} ms period)")

    def sleep(self) -> float:
        """Sleep until the next target time, then advance the target by one period.

        Returns
        -------
        float
            Actual sleep time in seconds (0.0 if already behind schedule).
        """
        current_time = time.perf_counter()

        if self.next_target_time is None:
            # First iteration - set target for next iteration
            self.next_target_time = current_time + self.dt
            return 0.0

        sleep_time = self.next_target_time - current_time
        if sleep_time > 0:
            time.sleep(sleep_time)
            actual_sleep = sleep_time
        else:
            actual_sleep = 0.0

        self.next_target_time += self.dt

        return actual_sleep
