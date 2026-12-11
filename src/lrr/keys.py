"""API keys for the paid stages, read from the repo's .env first.

The README and .env.example tell the user to put the study's keys in .env. A key
already exported in the shell (an employer's key, say) must not silently win
over it, which is what `load_dotenv` does by default (override=False). So the
file is read with `dotenv_values` and the key is passed to the client
explicitly; the shell is only a fallback when .env has no value.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

from dotenv import dotenv_values

from lrr.corpus import ROOT

ENV_FILE = ROOT / ".env"


def api_key(name: str) -> str:
    """The value of `name` from .env, else from the environment. Never printed."""
    from_file = dotenv_values(ENV_FILE).get(name) if ENV_FILE.exists() else None
    from_shell = os.environ.get(name)
    if from_file:
        if from_shell and from_shell != from_file:
            print(f"{name}: using the value in {ENV_FILE}; the different value exported "
                  "in the shell is ignored", file=sys.stderr, flush=True)
        return from_file
    if from_shell:
        return from_shell
    raise RuntimeError(f"{name} is not set: add it to {ENV_FILE} (see .env.example)")


@contextmanager
def hidden_from_env(names: tuple[str, ...]) -> Iterator[None]:
    """Take `names` out of the environment while a client is built, then put them
    back. The SDKs read gateways, proxies and extra headers from the shell in their
    constructors; a paid client must not pick those up. Only for use before
    concurrent work starts: os.environ is shared by every thread."""
    saved = {name: os.environ.pop(name) for name in names if name in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)
