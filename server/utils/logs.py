"""Logging that never holds an API key, a question, or anyone's documents: logs get pasted into issues."""

import logging
import os
import re
import sys

from utils import config

FORMAT = "%(asctime)s %(levelname)-7s %(name)-24s %(message)s"
DATE_FORMAT = "%H:%M:%S"

# Never printed, wherever their values turn up. SEC_USER_AGENT carries a contact email.
SECRET_VARIABLES = ("GROQ_API_KEY", "AWS_BEARER_TOKEN_BEDROCK", "DATABASE_URL", "TEST_DATABASE_URL",
                    "SEC_USER_AGENT")

# A key in a URL ends up inside the exceptions clients raise.
KEY_IN_URL = re.compile(r"([?&](?:key|api_key|apikey|access_token)=)[^&\s\"']+",
                        re.IGNORECASE)
REDACTED = "<redacted>"

# A database driver echoes its connection string (postgresql://user:PASSWORD@host) in its errors.
PASSWORD_IN_DSN = re.compile(r"(\b[a-z][a-z0-9+.-]*://[^:/@\s]+:)[^@\s]+(@)", re.IGNORECASE)


def redact(text: str) -> str:
    """Strip anything secret from a message before it is shown or stored: the values this process knows, and the shapes
    of keys in a URL and passwords in a connection string that it does not."""
    if not text:
        return text

    cleaned = str(text)
    for variable in SECRET_VARIABLES:
        value = os.environ.get(variable)
        if value and len(value) > 8:
            cleaned = cleaned.replace(value, REDACTED)
    cleaned = PASSWORD_IN_DSN.sub(lambda m: m.group(1) + REDACTED + m.group(2), cleaned)
    return KEY_IN_URL.sub(lambda m: m.group(1) + REDACTED, cleaned)


class _Redact(logging.Filter):
    """Last line of defence: nothing reaches a handler unredacted."""

    def filter(self, record):
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if record.args:
            record.args = tuple(
                redact(a) if isinstance(a, str) else a for a in record.args
            )
        return True


_configured = False


def setup() -> None:
    """Attach handlers once. Safe to call from anywhere."""
    global _configured
    if _configured:
        return

    root = logging.getLogger("groundedqa")
    root.setLevel(getattr(logging, config.LOG_LEVEL.upper(), logging.INFO))
    root.propagate = False

    root.addFilter(_Redact())

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(FORMAT, DATE_FORMAT))
    root.addHandler(console)

    if config.LOG_FILE:
        try:
            config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            to_file = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
            to_file.setFormatter(logging.Formatter(FORMAT, DATE_FORMAT))
            root.addHandler(to_file)
        except OSError:
            # A read-only or full disk is not a reason to refuse to run.
            root.warning("could not open %s for writing", config.LOG_FILE)

    _configured = True


def get(name: str) -> logging.Logger:
    """A logger for one module. Use the module's own name."""
    setup()
    logger = logging.getLogger(f"groundedqa.{name.rsplit('.', 1)[-1]}")
    # A logger's filters do not see what its children pass up, so each module's logger carries its own.
    if not any(isinstance(f, _Redact) for f in logger.filters):
        logger.addFilter(_Redact())
    return logger
