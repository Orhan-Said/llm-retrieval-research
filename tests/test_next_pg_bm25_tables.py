"""The decision paths and run tables the summary test does not reach: H2a with its
subgroups, H2b, H4's attribution, the 2 by 2's share of the gap, the reproduction of the
published rows, the engines with their licences, and the timing table's index sizes."""

import json

import pytest

from lrr.next.pg_bm25 import tables_quality as tq
from lrr.next.pg_bm25 import tables_runs as tr
from lrr.next.pg_bm25 import timing

V = {"code": "aaaa111111", "commit": "abc1234"}


def rows(key, values, hyphen=()):
    store, variant = key.split("/")
    return [{**V, "size": "S", "part": "lexical", "store": store, "variant": variant,
             "id": f"Q{i:03}", "type": "factoid", "subtype": "office",
             "hyphen_number": i in hyphen, "answerable": True, "recall@5": v, "mrr": v,
             "notes": [f"N{i}"]} for i, v in enumerate(values)]


def top(pairs, a, b, group="all"):
    return next(p for p in pairs if (p["a"], p["b"], p["metric"], p["group"])
                == (a, b, "recall@5", group))


HYPHEN = range(20)
Q, T = "postgres-fts/ts_rank_q", "postgres-fts/ts_rank"


def test_h2a_holds_when_the_gain_sits_in_the_hyphen_number_questions():
    # 20 hyphen-number questions where the server's parse finds the note and the
    # study's words do not; 20 other questions where both find it.
    pairs = tq.pair_rows(rows(Q, [1.0] * 40, HYPHEN) + rows(T, [0.0] * 20 + [1.0] * 20, HYPHEN))
    row = top(pairs, Q, T)
    assert (row["role"], row["diff"], row["decision_level"]) == ("H2a", 0.5, 0.95)
    assert top(pairs, Q, T, "other")["diff"] == 0.0
    assert row["decision"] is True


def test_h2a_fails_when_the_other_questions_move_beyond_the_margin():
    other = [0.0] * 3 + [1.0] * 17
    pairs = tq.pair_rows(rows(Q, [1.0] * 40, HYPHEN) + rows(T, [0.0] * 20 + other, HYPHEN))
    assert top(pairs, Q, T, "other")["diff"] == 0.15
    assert top(pairs, Q, T)["decision"] is False


def test_h2b_needs_the_whole_interval_below_zero():
    split, fts5 = "postgres-fts-split/fts5tok", "sqlite-fts5/bm25"
    behind = tq.pair_rows(rows(split, [0.0] * 10) + rows(fts5, [1.0] * 10))
    assert (top(behind, split, fts5)["high"], top(behind, split, fts5)["decision"]) == (-1.0,
                                                                                         True)
    level = tq.pair_rows(rows(split, [1.0] * 10) + rows(fts5, [1.0] * 10))
    assert top(level, split, fts5)["decision"] is False


EXT, STUDY, LUCENE = ("pg_textsearch-hybrid/question", "study-hybrid/terms",
                      "study-hybrid-lucene/terms")


def test_h4_puts_a_hybrid_lead_down_to_the_idf_when_lucenes_fusion_leads_alike():
    study = [0.0] * 20 + [1.0] * 20
    pairs = tq.pair_rows(rows(EXT, [1.0] * 40) + rows(STUDY, study) + rows(LUCENE, [1.0] * 40))
    h3 = top(pairs, EXT, STUDY)
    assert (h3["reading"], h3["attribution"]) == ("ahead", "idf")
    pairs = tq.pair_rows(rows(EXT, [1.0] * 40) + rows(STUDY, study) + rows(LUCENE, study))
    assert top(pairs, EXT, STUDY)["attribution"] == "not all idf"


def test_the_share_of_the_gap_that_parsing_the_question_closes():
    found = tq.decomposition_rows(rows(Q, [1.0] * 2 + [0.0] * 6) + rows(T, [0.0] * 8)
                                  + rows("sqlite-fts5/bm25", [1.0] * 4 + [0.0] * 4))
    row = next(r for r in found if r["row"] == "english, question")
    assert row["ts_rank_recall@5"] == 0.25
    assert (row["ts_rank_low"], row["ts_rank_high"]) == pytest.approx((0.0715, 0.5907),
                                                                      abs=1e-4)
    assert row["bm25_recall@5"] is None
    assert (row["gap"], row["share_of_gap"]) == (0.5, 0.5)
    assert (row["share_low"], row["share_high"]) == (0.0, 1.25)
    plain = next(r for r in found if r["row"] == "english, study's words")
    assert "gap" not in plain


def published_rows(docs_q2):
    return [{**V, "id": "Q000", "docs": ["N0"], "recall@5": 1.0, "mrr": 1.0},
            {**V, "id": "Q001", "docs": docs_q2, "recall@5": 0.0, "mrr": 0.0}]


def test_the_follow_ups_stores_are_held_against_the_published_rows(tmp_path, monkeypatch):
    bench = tmp_path / "lexical__S.jsonl"
    build = {"kind": "build", "store": "postgres-fts", "quality": {"ts_rank": 0.5},
             "code": "old0000000", "commit": "0ld1234"}
    bench.write_text("\n".join(json.dumps(r) for r in (build, build, {"kind": "latency"})))
    monkeypatch.setattr(tr, "PUBLISHED_BENCH", tmp_path)
    mine = (rows("sqlite-fts5/bm25", [1.0, 0.0]) + rows("study-hybrid/terms", [1.0, 0.0])
            + rows("postgres-fts/ts_rank", [1.0, 0.0]))
    published = {"bm25": published_rows(["N1"]), "hybrid": published_rows(["N9"])}
    raw = [{**V, "size": "S", "method": "bm25", "source": "methods", "reproduces": True,
            "at": "2026-12-09T10:00:00", "load1": 3.0}]
    out = tr.reproduce_rows(raw, mine, lambda corpus, method: published[method])
    assert out[0] == {**V, "size": "S", "method": "bm25", "source": "methods",
                      "reproduces": True}
    by = {r["source"]: r for r in out[1:]}
    assert (by["sqlite-fts5/bm25"]["compared"], by["sqlite-fts5/bm25"]["reproduces"]) == (2,
                                                                                          True)
    hybrid = by["study-hybrid/terms"]
    assert (hybrid["reproduces"], hybrid["differing"], hybrid["equal"]) == (False, "Q001", 1)
    ts = by["postgres-fts/ts_rank"]
    assert (ts["compared"], ts["rerun_mean"], ts["published_mean"], ts["published_values"],
            ts["reproduces"], ts["published_code"]) == (2, 0.5, 0.5, 1, True, "old0000000")


def test_engines_carry_the_reported_versions_and_their_licences():
    servers = [{**V, "engine": "sqlite", "versions": {"sqlite": "3.50.4"}},
               {**V, "engine": "textsearch", "versions": {
                   "server": "17.12", "pg_textsearch": "1.6.1", "vector": "1.0.0"}},
               {**V, "engine": "paradedb", "versions": {
                   "server": "17.12", "pg_search": "0.28.1", "vector": "0.8.7"}}]
    found = [(r["engine"], r["version"], r["pinned"], r["postgres"], r["versions_match"],
              r["licence"]) for r in tr.engine_rows(servers)]
    assert found == [("SQLite FTS5", "3.50.4", None, None, True, "public domain"),
                     ("pg_textsearch", "1.6.1", "1.6.1", "17.12", True, "PostgreSQL"),
                     ("ParadeDB pg_search", "0.28.1", "0.28.0", "17.12", False, "AGPL-3.0"),
                     ("pgvector (textsearch server)", "1.0.0", "1.0.0", "17.12", True,
                      "PostgreSQL"),
                     ("pgvector (ParadeDB server)", "0.8.7", "0.8.7", "17.12", True,
                      "PostgreSQL")]


class Timed:
    variants = ("v",)

    def __init__(self, name, info):
        self.name, self._info = name, info

    def fresh(self):
        pass

    def drop(self):
        pass

    def build(self, _data):
        return {"load_s": 0.1}

    def settle(self):
        return {}

    def use_variant(self, *_):
        pass

    def search(self, *_):
        return [0]

    def size_bytes(self):
        return {"allocated": 8192, "apparent": 8192}

    def info(self):
        return dict(self._info)


def test_the_timing_table_reads_the_index_sizes_of_the_last_build(tmp_path):
    path = tmp_path / "lexical__S.jsonl"
    stores = [Timed("pg_textsearch", {"index_bytes": 2_500_000, "live_bytes": 1_250_000,
                                      "hnsw_index_bytes": 500_000}),
              Timed("paradedb", {"index_bytes": 3_000_000, "segments": 3}),
              Timed("sqlite-fts5", {"index": "fts5"})]
    timing.run_timed(path, {**V, "size": "S"}, stores, None, ["q"], 30, lambda *_: 1.0,
                     builds=1, rounds=1, sample=lambda: 0.25)
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    explained = [{"store": "pg_textsearch", "variant": "v", "execution_ms": e,
                  "bm25_share": s, "vector_share": 0.0, "workers_launched": 0}
                 for e, s in ((4.0, 0.8), (6.0, 0.6))]
    table = {r["store"]: r for r in tr.timing_rows(path, raw, explained)}
    textsearch = table["pg_textsearch"]
    assert (textsearch["index_mb"], textsearch["live_mb"], textsearch["hnsw_mb"],
            textsearch["segments"]) == (2.5, 1.25, 0.5, None)
    assert (textsearch["explained"], textsearch["exec_ms"], textsearch["bm25_share"],
            textsearch["workers"]) == (2, 5.0, pytest.approx(0.7), 0)
    assert (textsearch["cpu_other_min"], textsearch["cpu_other_max"]) == (0.25, 0.25)
    assert (table["paradedb"]["index_mb"], table["paradedb"]["segments"]) == (3.0, 3)
    # a store that reports no index size has none, not an index of 0 MB
    assert (table["sqlite-fts5"]["index_mb"], table["sqlite-fts5"]["limiter"]) == (None, None)
