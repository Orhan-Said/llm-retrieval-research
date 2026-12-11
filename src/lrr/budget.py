"""Spend control shared by the paid stages (answer generation now, judging later).

What holds: a unit of work (a question, or a row to grade) starts only when the
spend already recorded, plus the reservations of the work in flight, plus its own
reservation, fits under the cap. Spend recorded in earlier invocations counts,
because `open_budget` starts from the `usd` written in the stage's output files,
failed rows included. When a unit finishes, its reservation is released and its
real cost is charged, also when it failed.

What does not hold: a reservation is an estimate, not a proof. If a unit costs
more than it reserved, the recorded total can pass the cap by the sum of those
excesses over the units in flight at the time. Callers keep that small by
reserving the larger of a first estimate and the most a unit has cost so far.

All of this runs on one asyncio event loop; nothing here is safe across threads.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Iterable
from pathlib import Path

from lrr.store import read_rows


class Budget:
    """A cap, the spend recorded against it, and the reservations in flight."""

    def __init__(self, cap: float, spent: float = 0.0) -> None:
        self.cap = cap
        self.spent = spent
        self._held: dict[int, float] = {}
        self._ids = itertools.count()
        self._released = asyncio.Event()

    @property
    def reserved(self) -> float:
        return sum(self._held.values())

    async def reserve(self, amount: float) -> int | None:
        """A token to settle later, or None when `amount` can never fit.

        Waits while the amount would fit on its own but not beside the
        reservations in flight: one of them may cost less than it reserved.
        Spend only grows, so once `spent + amount` is over the cap it stays over.
        """
        if amount < 0:
            raise ValueError(f"negative reservation: {amount}")
        while True:
            if self.spent + amount > self.cap:
                return None
            if self.spent + self.reserved + amount <= self.cap:
                token = next(self._ids)
                self._held[token] = amount
                return token
            await self._released.wait()

    def settle(self, token: int, usd: float) -> None:
        """Release a reservation and charge what the work really cost."""
        del self._held[token]
        self.spent += usd
        released, self._released = self._released, asyncio.Event()
        released.set()


class Estimate:
    """What one unit of an arm reserves: the larger of a documented first
    estimate and the most a unit of that arm has cost so far in this run."""

    def __init__(self, first: float) -> None:
        self.first = first
        self.largest = 0.0

    def amount(self) -> float:
        return max(self.first, self.largest)

    def observe(self, usd: float) -> None:
        self.largest = max(self.largest, usd)


def recorded_spend(paths: Iterable[Path]) -> float:
    """The `usd` written in these files, good rows and error rows alike."""
    return sum(float(row.get("usd") or 0.0) for path in paths for row in read_rows(path))


def cap_text(cap: float) -> str:
    """A cap to the cent, or to a hundredth of a cent when the cent would round it."""
    return f"${cap:.2f}" if round(cap, 2) == cap else f"${cap:.4f}"


def open_budget(cap: float, paths: Iterable[Path]) -> Budget:
    """A budget that starts from what the stage's files already record, so a
    resumed run cannot spend its cap a second time."""
    spent = recorded_spend(paths)
    print(f"already spent ${spent:.4f} of {cap_text(cap)}", flush=True)
    return Budget(cap, spent)
