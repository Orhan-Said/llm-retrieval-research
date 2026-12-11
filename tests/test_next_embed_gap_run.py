"""The command line of embed_gap: what it refuses before any work starts, how the cost
step assembles its texts, and the probe's refusal to write after a published table
changed. Every store, model and corpus is a stand-in."""

import numpy as np
import pytest

from lrr.next import common
from lrr.next.embed_gap import checks, cost, probe, run, stores

V = {"code": "k1", "commit": "c0ffee1"}


def test_cost_texts_build_each_variant_once():
    calls: list[str] = []

    def texts_of(docs, chunks, rule):
        calls.append(rule)
        return [f"{rule}:{c}" for c in chunks]

    full, sampled = cost.texts_for({}, ["a", "b", "c", "d"], [3, 1], texts_of)
    assert calls == ["P0", "PH"]
    assert sampled == {"P0": ["P0:d", "P0:b"], "PH": ["PH:d", "PH:b"]}
    assert full["PH"] == ["PH:a", "PH:b", "PH:c", "PH:d"]


def test_cost_reference_comes_only_from_a_cached_file():
    full = {"P0": ["x", "y", "z"], "PH": ["hx", "hy", "hz"]}
    cached = {"P0": np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)}
    found = cost.references(full, [2, 0], lambda texts, rule: cached.get(rule))
    assert found["PH"] is None
    assert found["P0"].ravel().tolist() == pytest.approx([0.6, 0.8, 1.0, 0.0])


def test_a_cost_round_without_a_cached_reference_records_no_cosine():
    texts = {"P0": ["a"], "PH": ["T\n\na"]}
    reference = {"P0": np.array([[1.0, 0.0]], dtype=np.float32), "PH": None}
    rows = cost.cost_rows(texts, reference, 1, V,
                          encode=lambda batch: np.array([[1.0, 0.0]], dtype=np.float32),
                          tokenize=lambda batch: None, wordpieces=lambda batch: 1,
                          load=lambda: 0.5)
    got = {r["passage_variant"]: r for r in rows}
    assert (got["P0"]["min_cosine_vs_cache"], got["PH"]["min_cosine_vs_cache"]) == (1.0, None)
    assert (got["P0"]["reference_cached"], got["PH"]["reference_cached"]) == (True, False)
    table = {r["passage_variant"]: r for r in cost.cost_table(rows)}
    assert (table["P0"]["min_cosine_vs_cache"], table["PH"]["min_cosine_vs_cache"]) == (
        1.0, None)


def spies(monkeypatch):
    ran: list[str] = []
    monkeypatch.setattr(run, "RUNNERS", {step: (lambda _a, _v, s=step: ran.append(s))
                                         for step in run.STEPS})
    return ran


def test_dirty_code_is_refused_before_any_step_that_writes_into_results(monkeypatch):
    ran = spies(monkeypatch)
    monkeypatch.setattr(run, "code_version", lambda: {"code": "ab+dirty.12", "commit": "c+dirty"})
    monkeypatch.setattr(common, "RAW_NEXT", common.REPO_RESULTS / "raw" / "next")
    with pytest.raises(SystemExit, match="uncommitted changes"):
        run.main(["probe"])
    assert ran == []


def test_dirty_code_runs_when_rows_go_to_a_trial_folder(monkeypatch, tmp_path):
    ran = spies(monkeypatch)
    monkeypatch.setattr(run, "code_version", lambda: {"code": "ab+dirty.12", "commit": "c+dirty"})
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    run.main(["all"])
    assert ran == list(run.STEPS)


def test_a_failed_enforced_check_stops_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path)
    monkeypatch.setattr(run, "code_version", lambda: V)
    rows = [{"check": "lengths", "corpus": "vault-S", "variant": "PH", "passed": False},
            {"check": "cache_recompute", "corpus": "vault-S", "variant": "EP", "passed": None},
            {"check": "services", "corpus": "", "variant": "", "passed": False,
             "enforced": False}]
    monkeypatch.setattr(checks, "all_checks", lambda sizes, write: rows)
    with pytest.raises(SystemExit) as stopped:
        run.main(["checks", "--sizes", "S"])
    assert str(stopped.value) == "failed checks: lengths vault-S PH"
    assert len(common.read_rows("embed_gap", "checks")) == 3


def test_checks_pass_when_only_unchecked_and_unenforced_rows_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path)
    monkeypatch.setattr(run, "code_version", lambda: V)
    rows = [{"check": "cache_recompute", "corpus": "vault-S", "variant": "EP", "passed": None},
            {"check": "services", "corpus": "", "variant": "", "passed": False,
             "enforced": False}]
    monkeypatch.setattr(checks, "all_checks", lambda sizes, write: rows)
    run.main(["checks", "--sizes", "S"])
    assert [r["check"] for r in common.read_rows("embed_gap", "checks")] == [
        "cache_recompute", "services"]


def probe_fakes(monkeypatch, after):
    written: list[str] = []
    snaps = iter([{"postgres/pgvector_hnsw": 34220, "postgres/ops_x": 3}, after])
    monkeypatch.setattr(stores, "running_services", lambda: ["postgres", "qdrant"])
    monkeypatch.setattr(stores, "snapshot", lambda: next(snaps))
    monkeypatch.setattr(probe, "probe_corpus",
                        lambda corpus, *_a, **_k: [{"corpus": corpus, **V}])
    monkeypatch.setattr(common, "write_rows",
                        lambda slug, name, rows: written.append(name))
    return written


def test_the_probe_writes_nothing_when_a_published_table_changed(monkeypatch):
    written = probe_fakes(monkeypatch, {"postgres/pgvector_hnsw": 34219, "postgres/ops_x": 3})
    with pytest.raises(RuntimeError, match="pgvector_hnsw: 34220 rows before, 34219 after"):
        probe.run_probe("XL", 1, V)
    assert written == []


def test_the_probe_writes_every_corpus_when_only_other_tables_changed(monkeypatch):
    written = probe_fakes(monkeypatch, {"postgres/pgvector_hnsw": 34220, "postgres/ops_x": 9})
    assert probe.run_probe("XL", 1, V) == {"vault-XL": 1, "vault-L": 1, "musique": 1}
    assert written == ["probe__vault-XL", "probe__vault-L", "probe__musique"]
