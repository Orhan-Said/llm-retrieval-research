"""The retrieval and sweep tables, and which corpora the summary counts as finished
(lrr.next.same_subject.tables, tables_more, summary). Toy rows from
next_same_subject_toy; every expected value is worked out by hand in a comment."""

import csv

from next_same_subject_toy import V1, retrieval, rows

from lrr.corpus import load_questions
from lrr.next import common
from lrr.next.same_subject import summary, tables, tables_more

D25 = "vault-mention-text-XL-d25"


def vault_row(label: str, density: float, mentions: int) -> dict:
    return {"label": label, "size": "XL", "density": density, "mentions": mentions,
            "chunks": 34400, "mentions_by_type": {"person": mentions}, **V1}


def sweep_runs():
    # d25: graph_expand finds both questions, hybrid_rerank neither, so its lead is 1
    # on all (F001, L015) and on opaque (L015); vault-XL's lead is 0.
    d25 = [*rows(D25, "graph_expand", {"F001": 1.0, "L015": 1.0}),
           *rows(D25, "hybrid_rerank", {"F001": 0.0, "L015": 0.0})]
    return tables.runs_of([*retrieval(), *d25])


def test_sweep_has_the_lead_and_its_change_at_each_density_run():
    runs = sweep_runs()
    pairs = tables.pairs_lines(runs)
    contrasts = tables.contrasts_lines(runs)
    vaults = [vault_row("vault-mention-text-XL", 1.0, 19987), vault_row(D25, 0.25, 4997)]
    found = tables_more.sweep_lines(vaults, pairs, contrasts)
    # The primary: graph_expand 1 and 0, hybrid_rerank 0 and 0, so the lead is 0.5 on
    # all and 0 on opaque, and vault-XL's lead is 0, so each change equals its lead.
    assert [(r["label"], r["density"], r["mentions"], r["questions"], r["n"],
             r["lead_diff"], r["change_diff"]) for r in found] == [
        (D25, 0.25, 4997, "all", 2, 1.0, 1.0),
        (D25, 0.25, 4997, "link-following/opaque", 1, 1.0, 1.0),
        ("vault-mention-text-XL", 1.0, 19987, "all", 2, 0.5, 0.5),
        ("vault-mention-text-XL", 1.0, 19987, "link-following/opaque", 1, 0.0, 0.0)]
    assert {r["code"] for r in found} == {"codeA"}


def test_sweep_leaves_out_a_density_without_a_vaults_row():
    runs = sweep_runs()
    found = tables_more.sweep_lines([vault_row(D25, 0.25, 4997)], tables.pairs_lines(runs),
                                    tables.contrasts_lines(runs))
    assert {r["label"] for r in found} == {D25}


def test_retrieval_lines_hold_the_means_of_the_carrier_and_seed_measures():
    runs = tables.runs_of(retrieval())
    questions = {q["id"]: q for q in load_questions("vault-S")}
    mentions = {"vault-mention-text-XL": {"Aside 00002": "Project Vluho"}}
    found = tables.retrieval_lines(runs, questions, mentions)
    measures = ("carrier_top5", "same_name_top5", "carrier_pool", "start_seeded",
                "budget_cut")

    def line(corpus, method, kind):
        (one,) = [r for r in found
                  if (r["corpus"], r["method"], r["questions"]) == (corpus, method, kind)]
        return tuple(one[m] for m in measures)

    assert len(found) == 16  # 2 corpora, 2 methods, all and 3 question kinds

    # graph_expand on the variant: F001 shows Aside 00001 (no mention) and Kofi
    # Delacroix, L015 shows Aside 00002 (a Vluho carrier, and L015 names Vluho); the
    # seeds are Project Vluho, the start of L015 and not of F001; linked_recall 0.5
    # minus pool_recall 0 is 0.5 in both rows; no carrier is in the pool.
    assert line("vault-mention-text-XL", "graph_expand", "all") == (0.5, 0.5, 0.0, 0.5, 0.5)
    assert line("vault-mention-text-XL", "graph_expand", "link-following/opaque") == (
        1.0, 1.0, 0.0, 1.0, 0.5)
    # hybrid_rerank shows Project Vluho and INC-1083, records no seeds and no
    # linked_recall, and its pool holds INC-1083 only.
    assert line("vault-mention-text-XL", "hybrid_rerank", "all") == (
        0.0, 0.0, 0.0, None, None)
    # vault-XL has no carriers at all.
    assert line("vault-XL", "graph_expand", "all") == (0.0, 0.0, 0.0, 0.5, 0.5)


def test_only_finished_corpora_reach_the_tables():
    raw = {"retrieval": retrieval(), "vaults": [],
           "reproduce": [{"corpus": "vault-XL", "method": "bm25", **V1}]}
    kept, left = summary.finished(raw)
    assert {r["corpus"] for r in kept} == {"vault-XL"}
    assert len(kept) == 4
    assert left == ["vault-mention-text-XL"]
    done = {**raw, "vaults": [vault_row("vault-mention-text-XL", 1.0, 19987)]}
    kept, left = summary.finished(done)
    assert len(kept) == 8
    assert left == []


def write_raw(include_vaults: bool) -> None:
    by_file: dict[str, list[dict]] = {}
    for row in retrieval():
        by_file.setdefault(f"retrieval/{row['corpus']}__{row['method']}__bge-base",
                           []).append(row)
    for name, part in by_file.items():
        common.write_rows("same_subject", name, part)
    common.write_rows("same_subject", "reproduce/vault-XL",
                      [{"corpus": "vault-XL", "method": "bm25", **V1}])
    if include_vaults:
        common.write_rows("same_subject", "vaults/vault-mention-text-XL",
                          [vault_row("vault-mention-text-XL", 1.0, 19987)])


def test_a_variant_stopped_before_its_vaults_row_gets_no_decision(tmp_path, monkeypatch,
                                                                    capsys):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    write_raw(include_vaults=False)
    summary.main([])
    assert "left out (not finished): vault-mention-text-XL" in capsys.readouterr().out
    written = {p.name for p in (tmp_path / "summary").glob("*.csv")}
    assert "next_same_subject__decision.csv" not in written
    with (tmp_path / "summary" / "next_same_subject__pairs.csv").open() as handle:
        assert {r["corpus"] for r in csv.DictReader(handle)} == {"vault-XL"}


def test_a_finished_variant_gets_its_decision_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    write_raw(include_vaults=True)
    summary.main([])
    with (tmp_path / "summary" / "next_same_subject__decision.csv").open() as handle:
        decided = list(csv.DictReader(handle))
    assert [(r["questions"], r["change"]) for r in decided] == [
        ("all", "inconclusive"), ("link-following/opaque", "within margin")]
    with (tmp_path / "summary" / "next_same_subject__vaults.csv").open() as handle:
        assert [r["label"] for r in csv.DictReader(handle)] == ["vault-mention-text-XL"]
