"""The guards of the link_rank runner and summary: what they refuse before any work, so
that a long pass cannot end in a refusal or a table cannot pass for what it is not
(lrr.next.link_rank.run.main, summary.build and main, derive.derive)."""

import pytest
from next_link_rank_toy import V1, V2, row

from lrr.next import common
from lrr.next.link_rank import derive, run, summary
from lrr.next.link_rank.settings import METHODS, SLUG

DIRTY = {"code": "aaaa111111+dirty.12345678", "commit": "abc1234"}


def never(*_args, **_kwargs):
    raise AssertionError("work started before the guard")


@pytest.fixture
def into_results(monkeypatch):
    """Rows would go to the repository's results folder; nothing reads the data."""
    monkeypatch.setattr(common, "RAW_NEXT", common.REPO_RESULTS / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", common.REPO_RESULTS / "summary")
    monkeypatch.setattr(run, "provenance", lambda _corpus: {})
    monkeypatch.setattr(run, "build_index", never)
    monkeypatch.setattr(run, "load_questions", never)


def test_a_dirty_run_into_the_results_folder_stops_before_the_index(into_results,
                                                                    monkeypatch):
    monkeypatch.setattr(run, "run_base", lambda **settings: {**settings, **DIRTY})
    with pytest.raises(ValueError, match="uncommitted changes"):
        run.main(["--corpus", "vault-S", "--stages", "quality", "latency"])


def test_a_subset_cannot_be_written_to_the_results_folder(into_results, monkeypatch):
    monkeypatch.setattr(run, "run_base", lambda **settings: {**settings, **V1})
    with pytest.raises(ValueError, match="subset"):
        run.main(["--corpus", "vault-S", "--ids", "F001"])
    with pytest.raises(ValueError, match="subset"):
        run.main(["--corpus", "vault-S", "--limit", "3"])


def test_the_published_summary_uses_every_replicate(into_results, monkeypatch):
    monkeypatch.setattr(summary, "build", never)
    with pytest.raises(ValueError, match="1000 replicates"):
        summary.main(["--reps", "50"])


def write_methods(corpus, version=V1, methods=METHODS):
    for method in methods:
        common.write_rows(SLUG, f"{corpus}__{method}__bge-base",
                          [row("F1", "factoid", "office", version, method=method)])


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")


def test_the_summary_for_the_results_refuses_rows_of_other_code(scratch, monkeypatch,
                                                                 capsys):
    write_methods("vault-S")
    monkeypatch.setattr(summary, "run_base", lambda: dict(V2))
    # In a trial folder the mismatch is noted, and the next guard (no sweep) speaks.
    with pytest.raises(FileNotFoundError, match="sweep"):
        summary.build(1)
    assert "trial: method rows are of code aaaa111111, this is bbbb222222" in (
        capsys.readouterr().out)
    monkeypatch.setattr(common, "SUMMARY", common.REPO_RESULTS / "summary")
    with pytest.raises(ValueError, match="method rows are of code aaaa111111"):
        summary.build(1)


def test_the_summary_refuses_a_corpus_without_its_derived_or_timed_rows(scratch,
                                                                        monkeypatch):
    write_methods("vault-S")
    monkeypatch.setattr(summary, "run_base", lambda: dict(V1))
    with pytest.raises(FileNotFoundError, match="vault-S__sweep__bge-base"):
        summary.build(1)
    common.write_rows(SLUG, "vault-S__sweep__bge-base", [row("F1", "factoid", "o", V1)])
    with pytest.raises(FileNotFoundError, match="checks__vault-S"):
        summary.build(1)
    common.write_rows(SLUG, "checks__vault-S", [row("F1", "factoid", "o", V1)])
    with pytest.raises(FileNotFoundError, match="latency__vault-S__bge-base"):
        summary.build(1)
    common.write_rows(SLUG, "latency__vault-S__bge-base", [row("F1", "factoid", "o", V1)])
    with pytest.raises(FileNotFoundError, match="stages__vault-S__bge-base"):
        summary.build(1)


def test_derive_refuses_method_rows_of_other_code(monkeypatch):
    monkeypatch.setattr(derive, "read_rows", lambda _slug, _name: [
        row("F1", "factoid", "office", V1)])
    monkeypatch.setattr(derive, "write_rows", never)
    with pytest.raises(ValueError, match="run the quality stage again"):
        derive.derive("vault-S", [], dict(V2))
    monkeypatch.setattr(derive, "run_base", lambda: dict(V2))
    with pytest.raises(ValueError, match="run the quality stage again"):
        derive.derive("vault-S", [], None)


def test_link_boths_beta0_is_held_against_link_context(monkeypatch):
    # Logits [1, 2] put B first at beta 0, as link_context does and graph_expand does not;
    # logits [2, 1] put A first, as graph_expand does and link_context does not.
    def trace(logits):
        return {"chunk_docs": ["A", "B"], "logits": logits, "top_links": {},
                "seeds": ["A"], "pool": ["A", "B"], "candidates": 2,
                "chunks": ["A#0", "B#0"]}

    docs = {"hybrid_rerank": ["A", "B"], "graph_expand": ["A", "B"],
            "link_context": ["B", "A"], "link_title": ["A", "B"],
            "link_bonus": ["A", "B"], "link_both": ["B", "A"]}
    logits = {"link_bonus": [2.0, 1.0], "link_both": [1.0, 2.0],
              "link_context": [1.0, 2.0], "link_title": [2.0, 1.0]}
    rows = {m: [row("F1", "factoid", "office", V1, method=m, docs=docs[m],
                    trace=trace(logits.get(m, [2.0, 1.0])))] for m in METHODS}
    monkeypatch.setattr(derive, "published", lambda _corpus, name: rows[name])
    found = {(r["check"], r["method"]): r for r in derive.check_rows("vault-S", rows)}
    both = found[("beta0", "link_both")]
    assert (both["n"], both["passed"]) == (1, 1)
    plain = found[("beta0", "link_bonus")]
    assert (plain["n"], plain["passed"]) == (1, 1)
