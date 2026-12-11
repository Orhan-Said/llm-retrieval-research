import numpy as np
import pytest

from lrr import env, stats


def test_the_interval_brackets_the_mean_and_narrows_with_more_data():
    rng = np.random.default_rng(1)
    few, many = rng.binomial(1, 0.7, 40).tolist(), rng.binomial(1, 0.7, 4000).tolist()
    mean, low, high = stats.mean_ci(few)
    assert low < mean < high
    wide, narrow = high - low, stats.mean_ci(many)[2] - stats.mean_ci(many)[1]
    assert narrow < wide / 5
    assert stats.mean_ci(many)[1] < 0.7 < stats.mean_ci(many)[2]


def test_constant_fractional_data_gets_a_width_and_empty_data_has_none():
    # Before #13 this asserted (1.0, 1.0, 1.0) for [1, 1, 1], and until the follow-up
    # it asserted (0.5, 0.5, 0.5) here: a percentile bootstrap cannot leave the observed
    # values. Data in [0, 1] now always gets the Wilson interval on its sum, 1.5 of 3;
    # the bounds are the roots of (0.5 - p)^2 = z^2 p (1 - p) / 3.
    mean, low, high = stats.mean_ci([0.5, 0.5, 0.5])
    assert (mean, round(low, 4), round(high, 4)) == (0.5, 0.1253, 0.8747)
    assert all(np.isnan(v) for v in stats.mean_ci([]))
    assert stats.interval([]).method == "none"


def test_no_successes_in_thirty_gives_the_wilson_upper_bound():
    cell = stats.interval([0.0] * 30)
    assert (cell.mean, round(cell.low, 4), round(cell.high, 4), cell.method) == (
        0.0, 0.0, 0.1135, "wilson")


def test_forty_successes_in_forty_gives_the_wilson_lower_bound():
    cell = stats.interval([1.0] * 40)
    assert (cell.mean, round(cell.low, 4), round(cell.high, 4), cell.method) == (
        1.0, 0.9124, 1.0, "wilson")
    assert stats.mean_ci([1.0, 1.0, 1.0]) == (1.0, pytest.approx(0.4385, abs=1e-4), 1.0)


def test_mixed_zeros_and_ones_also_get_the_wilson_interval():
    cell = stats.interval([1.0] * 20 + [0.0] * 20)
    assert (cell.mean, round(cell.low, 4), round(cell.high, 4), cell.method) == (
        0.5, 0.352, 0.648, "wilson")


def test_an_unbounded_sample_uses_the_seeded_bootstrap():
    values = [0.0, 0.5, 1.0, 0.25, 0.75, 1.0, 0.5, 0.0]
    cell = stats.interval(values, bounded=False)
    assert (cell.mean, round(cell.low, 4), round(cell.high, 4), cell.method) == (
        0.5, 0.25, 0.75, "bootstrap")
    above_one = stats.interval([0.0, 2.0, 1.0, 3.0])
    assert (above_one.mean, above_one.method) == (1.5, "bootstrap")


def test_a_fractional_sample_in_the_unit_range_gets_the_wilson_interval_on_its_sum():
    cell = stats.interval([0.0, 0.5, 1.0, 0.25, 0.75, 1.0, 0.5, 0.0])
    assert (cell.mean, round(cell.low, 4), round(cell.high, 4), cell.method) == (
        0.5, 0.2152, 0.7848, "wilson")


def test_one_fractional_value_does_not_collapse_the_interval_near_zero():
    # The case behind this test: 29 zeros and one 0.5 gave [0, 0.05] by bootstrap while 30
    # zeros gave [0, 0.1135], so the higher mean had the lower upper bound.
    zeros, almost = stats.interval([0.0] * 30), stats.interval([0.0] * 29 + [0.5])
    assert (round(almost.low, 4), round(almost.high, 4), almost.method) == (
        0.0017, 0.1413, "wilson")
    assert almost.high >= zeros.high


def test_one_fractional_value_does_not_raise_the_lower_bound_near_one():
    ones, almost = stats.interval([1.0] * 40), stats.interval([1.0] * 39 + [0.5])
    assert (round(almost.low, 4), round(almost.high, 4), almost.method) == (
        0.8909, 0.9987, "wilson")
    assert almost.low <= ones.low


def test_bounded_data_outside_the_unit_range_is_refused():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        stats.interval([0.5, 1.5], bounded=True)


def test_the_interval_is_the_same_on_every_run():
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 0.5]
    assert stats.mean_ci(values) == stats.mean_ci(values)


def test_a_paired_difference_that_is_always_positive_is_significant():
    base = np.random.default_rng(2).random(200)
    result = stats.paired_diff((base + 0.1).tolist(), base.tolist())
    assert result["diff"] == pytest.approx(0.1)
    assert result["low"] == pytest.approx(0.1) and result["high"] == pytest.approx(0.1)
    # No draw crosses zero: the smallest p 10,000 draws can resolve, never 0 (#52).
    assert result["p"] == pytest.approx(0.00019998, abs=1e-9)


def test_pairing_finds_a_gap_that_question_difficulty_would_hide():
    rng = np.random.default_rng(3)
    difficulty = rng.random(300)           # varies a lot between questions
    a, b = difficulty + 0.02, difficulty   # a is better by a little, on every question
    assert stats.paired_diff(a.tolist(), b.tolist())["p"] == pytest.approx(0.00019998, abs=1e-9)
    # unpaired, the two intervals overlap almost entirely
    assert stats.mean_ci(b.tolist())[2] > stats.mean_ci(a.tolist())[1]


def test_no_difference_gives_a_large_p_value_and_an_interval_around_zero():
    # Every gain on one question is matched by an equal loss on another, so the true
    # difference is exactly zero by construction and not by luck of a random draw.
    gains = np.random.default_rng(4).random(150)
    a = np.concatenate([0.5 + gains, 0.5 - gains])
    b = np.full(300, 0.5)
    result = stats.paired_diff(a.tolist(), b.tolist())
    assert result["diff"] == pytest.approx(0.0, abs=1e-12)
    assert result["low"] < 0 < result["high"]
    assert result["p"] > 0.9


def test_the_bootstrap_p_counts_the_observed_sample_as_one_draw():
    # 2 * min((le + 1) / (draws + 1), (ge + 1) / (draws + 1)), capped at 1
    assert stats.paired_diff([0.5, 0.5], [0.5, 0.5], draws=3)["p"] == 1.0  # 2 * 4/4, capped
    assert stats.paired_diff([1.0, 1.0], [0.0, 0.0], draws=9)["p"] == 0.2


def test_paired_samples_must_have_the_same_length():
    with pytest.raises(ValueError, match="same questions"):
        stats.paired_diff([1.0, 2.0], [1.0])


def test_percentile():
    assert stats.percentile([1, 2, 3, 4, 5], 0.5) == 3.0
    assert np.isnan(stats.percentile([], 0.5))


def test_the_environment_record_names_the_pinned_models_and_versions(monkeypatch):
    real_run = env.subprocess.run

    def no_docker(command, *args, **kwargs):
        # docker info can hang for 30 s per call while the daemon starts (#99)
        assert command[0] != "docker", f"the test shelled out to {command}"
        return real_run(command, *args, **kwargs)

    real_sh = env.sh

    def sh(*command: str) -> str:
        return "" if command[0] == "docker" else real_sh(*command)

    monkeypatch.setattr(env.subprocess, "run", no_docker)
    monkeypatch.setattr(env, "sh", sh)
    record = env.collect()
    assert record["runtime"]["docker"] == ""
    assert record["containers"]["lrr-postgres-1"] == {"image": "", "image_id": ""}
    assert record["models"]["embedders"]["bge-base"] == {
        "hub": "BAAI/bge-base-en-v1.5", "revision": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"}
    assert record["packages"]["ragas"] == "0.4.4"
    assert record["machine"]["cores"] >= 1
    assert env.version("no-such-package-xyz") == "not installed"
    assert real_sh("no-such-command-xyz") == ""
