"""The item matcher and the per-answer scores of global questions. The 71 matcher cases
were written before any answer existed; each names the vocabulary entry it must map to,
or None for no match."""

import pytest

from lrr.next.global_q import scoring

CASES = [
    # root causes
    ("root_causes", "retry storm", "a retry storm after a dependency timeout"),
    ("root_causes", "retry storms after dependency timeouts",
     "a retry storm after a dependency timeout"),
    ("root_causes", "expired TLS cert", "an expired TLS certificate"),
    ("root_causes", "an expired TLS certificate", "an expired TLS certificate"),
    ("root_causes", "misconfigured feature flags", "a misconfigured feature flag"),
    ("root_causes", "full disk on the primary", "a full disk on the primary node"),
    ("root_causes", "schema migration locking a hot table",
     "a schema migration that locked a hot table"),
    ("root_causes", "stale DNS records", "a stale DNS record"),
    ("root_causes", "clock drift", "clock drift between replicas"),
    ("root_causes", "unbounded queue consumers", "an unbounded queue consumer"),
    ("root_causes", "leaked connection pool", "a leaked database connection pool"),
    ("root_causes", "bad canary thresholds", "a bad canary threshold"),
    ("root_causes", "mistyped firewall rule", "a mistyped firewall rule"),
    ("root_causes", "file-descriptor exhaustion", None),
    ("root_causes", "exhausted file descriptor limits", "an exhausted file-descriptor limit"),
    ("root_causes", "cache stampede", "a cache stampede after a cold start"),
    ("root_causes", "failed leader elections", "a failed leader election"),
    ("root_causes", "secret rotated in one region only", "a secret rotated in only one region"),
    ("root_causes", "partial network partitions", "a partial network partition"),
    ("root_causes", "network partition", "a partial network partition"),
    ("root_causes", "time-zone bugs in scheduling rules", "a time-zone bug in a scheduling rule"),
    ("root_causes", "unindexed queries introduced in releases",
     "an unindexed query introduced in a release"),
    ("root_causes", "batch jobs overlapping peak traffic",
     "a batch job that overlapped with peak traffic"),
    ("root_causes", "overflowing 32-bit counters", "an overflowing 32-bit counter"),
    ("root_causes", "memory leak", "a memory leak in a JSON parser"),
    ("root_causes", "timeouts", None),
    ("root_causes", "region", None),
    ("root_causes", "DNS problems", None),
    ("root_causes", "human error", None),
    # detection methods
    ("monitors", "error-budget dashboard", "an error-budget dashboard"),
    ("monitors", "the error budget dashboard", "an error-budget dashboard"),
    ("monitors", "queue depth alarms", "a queue-depth alarm"),
    ("monitors", "latency SLO burn alerts", "a latency SLO burn alert"),
    ("monitors", "alerts", "a latency SLO burn alert"),
    ("monitors", "synthetic checkout probes", "a synthetic checkout probe"),
    ("monitors", "customer support escalations", "a customer support escalation"),
    ("monitors", "manual checks by the on-call engineer", "an on-call engineer's manual check"),
    ("monitors", "canary comparison", "a canary comparison job"),
    ("monitors", "partner status emails", "a partner's status email"),
    # rationales
    ("rationales", "failure mode visible", "it made the failure mode visible instead of silent"),
    ("rationales", "made failures visible instead of silent",
     "it made the failure mode visible instead of silent"),
    ("rationales", "held under peak load in the benchmark",
     "the benchmark showed it held under peak load"),
    ("rationales", "kept the migration reversible", "it kept the migration reversible"),
    ("rationales", "halved the hosting bill", "it halved the projected hosting bill"),
    ("rationales", "no new vendor contract needed", "it needed no new vendor contract"),
    ("rationales", "removed a single point of failure", "it removed a single point of failure"),
    ("rationales", "cut on-call load", "it cut the on-call load the most"),
    ("rationales", "met the audit requirement",
     "it was the only option that met the audit requirement"),
    ("rationales", "existing operational experience", None),
    ("rationales", "shorter release cycle", None),
    ("rationales", "cost", None),
    # options
    ("options", "CRUD", "a CRUD data model"),
    ("options", "a CRUD data model", "a CRUD data model"),
    ("options", "CRUD data models", "a CRUD data model"),
    ("options", "event sourcing", "event sourcing"),
    ("options", "Postgres", None),
    ("options", "PostgreSQL", "PostgreSQL"),
    ("options", "change data capture (CDC)", "change data capture"),
    ("options", "nightly batch loads", "nightly batch loads"),
    ("options", "static export", "a static export"),
    ("options", "queue", None),
    ("options", "active-active", "active-active regions"),
    # vendor kinds
    ("vendor_kinds", "error tracking", "error tracking"),
    ("vendor_kinds", "payments", "payment processing"),
    ("vendor_kinds", "payment processing", "payment processing"),
    ("vendor_kinds", "payment processors", None),
    ("vendor_kinds", "SMS", "SMS delivery"),
    ("vendor_kinds", "Postgres", "managed Postgres"),
    ("vendor_kinds", "identity providers", "identity provider"),
    # languages
    ("languages", "Kotlin", "Kotlin"),
    ("languages", "TS", None),
]


def test_there_are_71_cases():
    assert len(CASES) == 71


@pytest.mark.parametrize(("vocab", "item", "expected"), CASES)
def test_matcher_at_the_primary_mode(vocab, item, expected):
    assert scoring.match_item(item, scoring.VOCABS[vocab]) == expected


def test_the_sweep_modes_change_only_what_they_should():
    causes = scoring.VOCABS["root_causes"]
    cert = "an expired TLS certificate"
    assert scoring.match_item("expired TLS cert", causes, 0.5) == cert
    assert scoring.match_item("expired TLS cert", causes, 0.6) == cert
    assert scoring.match_item("expired TLS cert", causes, 0.8) is None
    assert scoring.match_item("expired TLS cert", causes, "exact") is None
    storm = "a retry storm after a dependency timeout"
    for mode in (0.5, 0.6, 0.8):
        assert scoring.match_item("retry storm", causes, mode) == storm
    assert scoring.match_item("retry storm", causes, "exact") is None


def test_tokens_fold_plurals_of_words_longer_than_three_letters():
    assert scoring.tokens("Stale DNS records") == ["stale", "dns", "record"]
    assert scoring.tokens("the error-budget dashboards") == ["error", "budget", "dashboard"]


def test_items_drop_text_in_parentheses():
    assert scoring.items("a retry storm after a dependency timeout (18 incidents); clock drift"
                         ) == ["retry storm after dependency timeout", "clock drift"]


def test_vocab_f1_counts_an_unmatched_item_as_wrong():
    out = scoring.vocab_f1("a stale DNS record; clock drift between replicas",
                           ["a stale DNS record", "an unbounded queue consumer"],
                           scoring.VOCABS["root_causes"])
    assert out["vocab_f1"] == 0.5
    assert out["em"] == 0.0
    noisy = scoring.vocab_f1("a stale DNS record; human error", ["a stale DNS record"],
                             scoring.VOCABS["root_causes"])
    assert noisy["vocab_f1"] == pytest.approx(2 / 3)
    assert noisy["unmatched"] == ["human error"]


def test_kendall_tau_b_with_left_out_items_tied_at_the_bottom():
    # Colour words, because a one-letter name such as "a" is an article to normalise.
    vocab = ("red", "green", "blue", "gray")
    first = scoring.tau_b("red; green; blue; gray",
                          {"red": 3, "green": 2, "blue": 2, "gray": 1}, vocab, "exact")
    assert round(first["tau_b"], 6) == 0.912871
    assert first["top1"] == 1.0
    reversed_order = scoring.tau_b("blue; green; red", {"red": 3, "green": 2, "blue": 1},
                                   vocab, "exact")
    assert reversed_order["tau_b"] == -1.0
    assert reversed_order["top1"] == 0.0
    short = scoring.tau_b("red; green", {"red": 3, "green": 2, "blue": 1, "gray": 0}, vocab,
                          "exact")
    assert round(short["tau_b"], 6) == 0.912871
    nothing = scoring.tau_b("purple", {"red": 3, "green": 2}, vocab, "exact")
    assert nothing["tau_b"] is None
    assert nothing["unmatched"] == ["purple"]


GC01 = {"id": "GC01", "kind": "number", "answer": ["45"], "vocab": None, "counts": None}
CAUSES = {"id": "GC07", "kind": "list", "vocab": "root_causes", "counts": None,
          "answer": ["a partial network partition", "a retry storm after a dependency timeout"]}
RANK = {"id": "GC12", "kind": "ranking", "vocab": "languages", "answer": ["Rust", "Go"],
        "counts": {"Rust": 3, "Go": 2, "Python": 1}}
ENTITY = {"id": "GD02", "kind": "entity", "vocab": None, "answer": ["INC-1038"], "counts": None}
CHOICE = {"id": "GC10", "kind": "entity", "vocab": "options", "counts": None,
          "answer": ["a CRUD data model"]}


def test_number_answers():
    right = scoring.score_global("45 incidents", GC01)
    assert right["em"] == 1.0
    assert right["primary"] == 1.0
    near = scoring.score_global("about 50", GC01)
    assert near["em"] == 0.0
    assert round(near["rel_err"], 6) == 0.111111
    assert near["within10"] == 0.0
    assert near["primary"] == 0.0


def test_list_answers_map_items_with_counts_in_parentheses():
    out = scoring.score_global("a retry storm after a dependency timeout (18 incidents); "
                               "a partial network partition", CAUSES)
    assert out["unmatched"] == []
    assert out["vocab_f1"] == 1.0
    assert out["em"] == 1.0
    assert out["primary"] == 1.0


def test_an_abstention_scores_zero():
    out = scoring.score_global("NOT_FOUND", CAUSES)
    assert out["abstained"] == 1.0
    assert out["primary"] == 0.0
    missing = scoring.score_global(None, GC01)
    assert missing["primary"] == 0.0


def test_ranking_primary_is_tau_b_floored_at_zero():
    good = scoring.score_global("Rust; Go; Python", RANK)
    assert good["tau_b"] == 1.0
    assert good["primary"] == 1.0
    bad = scoring.score_global("Python; Go; Rust", RANK)
    assert bad["tau_b"] == -1.0
    assert bad["primary"] == 0.0


def test_entities_with_and_without_a_vocabulary():
    assert scoring.score_global("INC-1038", ENTITY)["primary"] == 1.0
    assert scoring.score_global("INC-1039", ENTITY)["primary"] == 0.0
    assert scoring.score_global("CRUD", CHOICE)["em"] == 1.0
    assert scoring.score_global("CRUD; event sourcing", CHOICE)["em"] == 0.0


def test_sweep_gives_one_primary_per_mode():
    out = scoring.sweep("expired TLS cert", {**CAUSES, "answer": ["an expired TLS certificate"]})
    assert out == {"exact": 0.0, "0.5": 1.0, "0.6": 1.0, "0.8": 0.0}
