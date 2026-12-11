"""Keep the paid stages talking to the two model providers and to nobody else.

Two libraries used here report elsewhere unless told not to:

- Ragas posts a usage event (event type, model name, a per-machine id it stores in
  the user's data folder) to its maker's server on every LLM and embedding call,
  unless RAGAS_DO_NOT_TRACK is "true".
- LangChain sends every prompt and reply to LangSmith when the shell has tracing
  switched on (LANGSMITH_TRACING and its older names), which a machine used for
  other LangChain work may well have.

`quiet()` switches both off for this process, whatever the shell says. Both
libraries cache what they read from the environment, so the caches are cleared too.
"""

from __future__ import annotations

import os

SWITCHES = {
    "RAGAS_DO_NOT_TRACK": "true",
    "LANGSMITH_TRACING": "false", "LANGSMITH_TRACING_V2": "false",
    "LANGCHAIN_TRACING": "false", "LANGCHAIN_TRACING_V2": "false",
}


def quiet() -> None:
    os.environ.update(SWITCHES)
    # Imported here: both are heavy, and a run that never grades needs neither loaded
    # just to read this module.
    from langsmith import utils as langsmith_utils
    from ragas import _analytics

    _analytics.do_not_track.cache_clear()
    # get_env_var is an lru_cache behind typing overloads, which hide cache_clear
    langsmith_utils.get_env_var.cache_clear()  # pyright: ignore[reportFunctionMemberAccess]
