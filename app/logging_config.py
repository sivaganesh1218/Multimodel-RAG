import logging
import sys

from app.config import settings


def setup_logging() -> None:
    root = logging.getLogger()
    if root.handlers:            # --reload can call this twice; avoid duplicate lines
        root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    ))
    root.addHandler(handler)
    root.setLevel(settings.log_level.upper())

    # These libraries are extremely chatty at INFO/DEBUG
    for noisy in ("httpx", "httpcore", "chromadb", "urllib3", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)