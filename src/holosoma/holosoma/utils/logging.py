from __future__ import annotations

import logging
from types import FrameType

from loguru import logger


class LoguruLoggingBridge(logging.Handler):
    """Bridge Python's standard logging to loguru.

    This handler redirects all standard logging calls to loguru,
    providing unified logging output.
    """

    def emit(self, record: logging.LogRecord) -> None:
        # Get corresponding loguru level
        level: str | int
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Find caller from where the logged message originated
        frame: FrameType | None = logging.currentframe()
        depth = 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())
