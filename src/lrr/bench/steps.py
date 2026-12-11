"""Steps the measuring loop asks of every store besides drop, build and search.

Most stores start each build from nothing because their drop() deletes all they
wrote, and their size on disk is final once build() returns, so these defaults do
nothing. A store that cannot be emptied that way (Neo4j), that keeps rewriting its
files after build() returns (Qdrant), or whose search setting changes the query
plan (pgvector) overrides the step it needs.
"""

from __future__ import annotations

from typing import Any


class StoreSteps:
    def fresh(self) -> None:
        """Make the next build start from an empty store. Runs before drop() and
        outside the timed region."""

    def settle(self) -> dict[str, float]:
        """Bring the files on disk to their final state before the settled size is
        read. Runs after the quality checks; what it returns is kept beside the size."""
        return {}

    def use_variant(self, variant: str, probe: Any, k: int) -> None:
        """Switch to a search setting before a pass over the queries, so that the
        switch is not timed as part of the first query."""
