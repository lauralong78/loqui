"""A single, lazily-configured logger for the package."""

from __future__ import annotations

import logging

_CONFIGURED = False


def get_logger(name: str = "loqui") -> logging.Logger:
    """Return a package logger with a sensible default handler.

    The handler is attached only once; downstream applications remain free to
    reconfigure logging without fighting duplicate handlers.
    """
    global _CONFIGURED
    logger = logging.getLogger(name)
    if not _CONFIGURED:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        _CONFIGURED = True
    return logger
