"""The order and arithmetic of a paid stage, without running one."""

import pytest
from next_global_q_toy import V1, summary_rows, write_partition

from lrr import keys
from lrr.next import common
from lrr.next.global_q import stage


def test_the_builds_of_each_stage():
    assert stage.first_builds() == [("C1", 600, 0), ("C0", 600, 0)]
    assert stage.later_builds("vault-S") == [("C1", 600, 1), ("C0", 600, 1), ("C1", 600, 2),
                                             ("C0", 600, 2), ("C1", 300, 0), ("C1", 1200, 0)]
    assert stage.later_builds("vault-L") == []


def test_the_pilot_projection_adds_spend_answers_left_and_builds():
    total = stage.projection(0.40, {"a": 0.01, "b": 0.05}, {"a": 68, "b": 20}, 0.12)
    assert total == pytest.approx(0.40 + 0.68 + 1.00 + 0.12)


def test_a_stage_without_keys_fails_with_the_keys_message(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw")
    monkeypatch.setattr(keys, "ENV_FILE", tmp_path / "absent.env")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["stage", "--corpus", "vault-S", "--max-usd", "4"])
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY is not set"):
        stage.main()
    assert not (tmp_path / "raw").exists()


def test_a_stage_needs_a_cap(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["stage", "--corpus", "vault-S"])
    with pytest.raises(SystemExit) as stopped:
        stage.main()
    assert stopped.value.code == 2
    assert "--max-usd" in capsys.readouterr().err


@pytest.fixture
def raw(tmp_path, monkeypatch):
    from lrr.next.global_q import communities

    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(communities, "current_vault_sha", lambda corpus: "toy")
    return tmp_path


def pilot_rows(arm: str, usd: float) -> list[dict]:
    return [{"arm": arm, "repeat": 0, "id": f"q{i}", "usd": usd, **V1} for i in range(4)]


def test_answers_and_builds_left_after_the_pilot(raw, monkeypatch):
    from lrr.next.global_q import costs
    from lrr.next.global_q.settings import PRIMARY_ARMS

    write_partition("vault-S")  # C1 has 3 communities, C0 has 2
    for arm in PRIMARY_ARMS:
        common.write_rows("global_q", f"answers__vault-S__{arm}__r0", pilot_rows(arm, 0.01))
    common.write_rows("global_q", "answers__vault-S__gq_rag_ref__r1",
                      [r | {"repeat": 1} for r in pilot_rows("gq_rag_ref", 0.01)[:2]]
                      + [{"arm": "gq_rag_ref", "repeat": 1, "id": "q9", "usd": 0.01,
                          "error": "RateLimitError", **V1}])
    assert stage.answers_left("vault-S", "gq_rag_ref", 3, 24) == 72 - 6
    assert stage.answers_left("vault-S", "long_context", 3, 24) == 72 - 4
    # A stand-in quote of 0.01 USD per community left, so the sum can be read by hand.
    monkeypatch.setattr(costs, "build_quote", lambda texts, output, target: 0.01 * len(texts))
    # Later builds on vault-S: C1 and C0 of sets 1 and 2, then C1 at 300 and at 1200.
    assert stage.builds_left("vault-S", stage.later_builds("vault-S")) == pytest.approx(0.16)
    common.write_rows("global_q", "summaries__vault-S__C1__t600__s1",
                      summary_rows("C1", 600, 1, ["a", "b", "c"]))
    assert stage.builds_left("vault-S", stage.later_builds("vault-S")) == pytest.approx(0.13)


def test_the_pilot_check_stops_a_stage_projected_over_its_cap(raw, monkeypatch):
    from lrr.next.global_q import costs
    from lrr.next.global_q.settings import PRIMARY_ARMS

    write_partition("vault-S")
    for arm in PRIMARY_ARMS:
        common.write_rows("global_q", f"answers__vault-S__{arm}__r0", pilot_rows(arm, 0.01))
    monkeypatch.setattr(costs, "build_quote", lambda texts, output, target: 0.01 * len(texts))
    # Spent 6 arms x 4 x 0.01 = 0.24; left 6 x 68 primary and 2 x 24 length-variant answers
    # at 0.01 = 4.56; builds 0.16. Projected 4.96.
    check = stage.pilot_check("vault-S", 4.00, 24)
    assert (check["spent"], check["projected"]) == (pytest.approx(0.24), pytest.approx(4.96))
    assert check["fits"] is False
    assert check["left"]["gq_source_mr"] == 68
    assert check["left"]["gq_community_c1_t1200"] == 24
    assert stage.pilot_check("vault-S", 5.00, 24)["fits"] is True


def test_the_pilot_check_refuses_a_pilot_that_left_an_arm_unanswered(raw):
    write_partition("vault-S")
    common.write_rows("global_q", "answers__vault-S__gq_rag_ref__r0",
                      pilot_rows("gq_rag_ref", 0.01))
    with pytest.raises(ValueError, match="long_context"):
        stage.pilot_check("vault-S", 4.00, 24)
