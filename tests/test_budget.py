import asyncio
import json

import pytest

from lrr import budget
from lrr.budget import Budget, Estimate, open_budget, recorded_spend


def test_a_reservation_that_fits_beside_the_ones_in_flight_is_granted():
    async def go():
        budget = Budget(1.0)
        first = await budget.reserve(0.5)
        second = await budget.reserve(0.25)
        return budget, first, second

    budget, first, second = asyncio.run(go())
    assert first is not None and second is not None
    assert (budget.spent, budget.reserved) == (0.0, 0.75)


def test_a_reservation_that_can_never_fit_is_refused_at_once():
    async def go():
        budget = Budget(1.0, spent=0.75)
        return budget, await budget.reserve(0.5)

    budget, token = asyncio.run(go())
    assert token is None
    assert (budget.spent, budget.reserved) == (0.75, 0.0)


def test_settling_releases_the_reservation_and_charges_the_real_cost():
    async def go():
        budget = Budget(1.0)
        token = await budget.reserve(0.5)
        assert token is not None
        budget.settle(token, 0.125)
        return budget

    budget = asyncio.run(go())
    assert (budget.spent, budget.reserved) == (0.125, 0.0)


def test_a_reservation_waits_for_one_in_flight_to_settle_when_it_could_then_fit():
    async def go():
        budget = Budget(1.0)
        held = await budget.reserve(0.75)
        assert held is not None
        waiting = asyncio.create_task(budget.reserve(0.5))
        await asyncio.sleep(0)
        assert not waiting.done()  # 0.75 + 0.5 is over the cap while the first is held
        budget.settle(held, 0.25)  # the first cost less than it reserved
        return budget, await waiting

    budget, token = asyncio.run(go())
    assert token is not None
    assert (budget.spent, budget.reserved) == (0.25, 0.5)


def test_the_reservation_is_the_first_estimate_until_a_question_costs_more():
    estimate = Estimate(0.25)
    assert estimate.amount() == 0.25
    estimate.observe(0.125)
    assert estimate.amount() == 0.25
    estimate.observe(0.5)
    assert estimate.amount() == 0.5


def test_recorded_spend_adds_the_usd_of_good_and_failed_rows(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    first.write_text("".join(json.dumps(r) + "\n" for r in [
        {"id": "Q1", "usd": 0.25}, {"id": "Q2", "error": "TimeoutError: slow", "usd": 0.125}]))
    second.write_text(json.dumps({"id": "Q3", "error": "old row without usd"}) + "\n")
    assert recorded_spend([first, second, tmp_path / "missing.jsonl"]) == 0.375


def test_opening_a_budget_starts_from_what_the_files_record_and_says_so(tmp_path, capsys):
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps({"id": "Q1", "usd": 0.25}) + "\n")
    budget = open_budget(1.0, [path])
    assert (budget.cap, budget.spent, budget.reserved) == (1.0, 0.25, 0.0)
    assert capsys.readouterr().out == "already spent $0.2500 of $1.00\n"


def test_a_negative_reservation_is_a_bug():
    with pytest.raises(ValueError, match="negative"):
        asyncio.run(Budget(1.0).reserve(-0.1))


def test_a_cap_is_printed_to_the_cent_unless_that_would_round_it():
    assert budget.cap_text(1) == "$1.00"
    assert budget.cap_text(0.44) == "$0.44"
    assert budget.cap_text(0) == "$0.00"
    assert budget.cap_text(0.006) == "$0.0060"   # the pilot's smallest shares are under a cent
    assert budget.cap_text(0.125) == "$0.1250"
