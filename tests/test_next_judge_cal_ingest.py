"""Reading a grader's export: only the whitelisted keys, messages that never echo
what the file held, labels joined to the key, and the checks on the frame."""

import json

import pytest
from next_judge_cal_toy import QUESTIONS, V1, export, write_toy

from lrr.next import common
from lrr.next.judge_cal import ingest as ig
from lrr.next.judge_cal import sample as sp
from lrr.next.judge_cal import settings

BASE = {**V1, "at": "2026-12-09T10:00:00+00:00", "load1": 0.5}


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "out" / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "out" / "summary")
    generation, judge = write_toy(tmp_path)
    made = sp.build_first(generation, judge, QUESTIONS, limit=5, base=BASE)
    assert made is not None
    key = common.read_rows(settings.SLUG, f"sheet/{made['sheet']}__key")
    return key, judge, tmp_path


def everything_full(key):
    return {(row["arm"], row["id"]): "full" for row in key}


def write_export(folder, data) -> object:
    path = folder / "export.json"
    path.write_text(json.dumps(data))
    return path


def test_a_full_export_ingests_and_maps_labels_to_answer_rows(built):
    key, judge, folder = built
    labels = everything_full(key) | {("pa", "TQ01"): "wrong"}
    path = write_export(folder, export(key, labels))
    out = ig.ingest(path, "g1", judge_dir=judge, base=BASE)
    rows = common.read_rows(settings.SLUG, f"grades__{key[0]['sheet']}__g1")
    assert out.name == f"grades__{key[0]['sheet']}__g1.jsonl"
    assert len(rows) == len(key)
    by = {(r["arm"], r["id"]): r for r in rows}
    assert by["pa", "TQ01"]["label"] == "wrong"
    assert by["pb", "TQ01"]["label"] == "full"
    assert {r["grader"] for r in rows} == {"g1"}
    assert {r["declared_blind"] for r in rows} == {True}
    assert by["pa", "TQ01"]["card_seconds"] == 30


def test_a_partial_export_leaves_ungraded_rows_without_a_label(built):
    key, judge, folder = built
    path = write_export(folder, export(key, {("pa", "TQ01"): "partial"}))
    ig.ingest(path, "g2", judge_dir=judge, base=BASE)
    rows = common.read_rows(settings.SLUG, f"grades__{key[0]['sheet']}__g2")
    labelled = [r for r in rows if r["label"] is not None]
    assert [(r["arm"], r["id"], r["label"]) for r in labelled] == [("pa", "TQ01", "partial")]


@pytest.mark.parametrize(("change", "message", "hidden"), [
    (lambda e: e | {"grader": "Ada Lovelace"}, "unknown key at the top level",
     ("grader", "Ada")),
    (lambda e: e | {"Ada Lovelace": 1}, "unknown key at the top level", ("Ada",)),
    (lambda e: {k: v for k, v in e.items() if k != "cards"}, "missing key at the top level",
     ()),
    (lambda e: e | {"cards": {c: v | {"note": "Ada"} for c, v in e["cards"].items()}},
     "unknown key in a card entry", ("note", "Ada")),
    (lambda e: e | {"grades": {**e["grades"], "tAda0000000": "full"}},
     "an item id that is not in the key", ("tAda",)),
    (lambda e: e | {"cards": {**e["cards"], "cAda0000000": {"seconds": 1,
                                                             "reference_flag": False}}},
     "a card id that is not in the key", ("cAda",)),
    (lambda e: e | {"grades": {k: "maybe" for k in e["grades"]}}, "label", ("maybe",)),
    (lambda e: e | {"cards": {c: v | {"seconds": 601} for c, v in e["cards"].items()}},
     "seconds", ("601",)),
    (lambda e: e | {"cards": {c: v | {"seconds": True} for c, v in e["cards"].items()}},
     "seconds", ()),
    (lambda e: e | {"declared_blind": "yes"}, "declared_blind", ("yes",)),
    (lambda e: e | {"schema": "other/1"}, "schema", ("other",)),
    (lambda e: e | {"sheet": "s999999999999"}, "no key", ("s999",)),
])
def test_a_bad_export_is_refused_without_echoing_it(built, change, message, hidden):
    key, judge, folder = built
    path = write_export(folder, change(export(key, everything_full(key))))
    with pytest.raises(ig.GradeError) as caught:
        ig.ingest(path, "g1", judge_dir=judge, base=BASE)
    assert message in str(caught.value)
    for text in hidden:
        assert text not in str(caught.value)
    assert not common.raw_names(settings.SLUG, "grades__")


def test_grader_labels_cannot_be_names():
    assert ig.check_grader("g1") == "g1"
    assert ig.check_grader("g12") == "g12"
    for bad in ("Ada", "g0", "g100", "person-1", "g1 "):
        with pytest.raises(ig.GradeError) as caught:
            ig.check_grader(bad)
        assert bad.strip() not in str(caught.value)


def test_the_kept_copy_is_normalised(built):
    key, judge, folder = built
    data = export(key, everything_full(key))
    path = write_export(folder, {k: data[k] for k in reversed(list(data))})
    ig.ingest(path, "g1", judge_dir=judge, base=BASE)
    kept = common.raw_path(settings.SLUG, f"graded/{key[0]['sheet']}__g1", ".json")
    text = kept.read_text()
    loaded = json.loads(text)
    assert list(loaded) == ["cards", "declared_blind", "grades", "schema", "sheet"]
    assert list(loaded["grades"]) == sorted(loaded["grades"])
    assert text == json.dumps(loaded, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def test_exact_match_and_frame_checks(built):
    key, judge, folder = built
    with (judge / "vault-S__pb__r0__judge-x.jsonl").open("a") as out:
        out.write(json.dumps({"corpus": "vault-S", "arm": "pb", "repeat": 0, "id": "TQ05",
                              "judge": "judge-x", "scores": {"answer_accuracy": 0.25},
                              "errors": {}}) + "\n")
    path = write_export(folder, export(key, everything_full(key)))
    ig.ingest(path, "g1", judge_dir=judge, base=BASE)
    rows = common.read_rows(settings.SLUG, f"grades__{key[0]['sheet']}__g1")
    wrong_em = [(r["arm"], r["id"]) for r in rows if not r["em_reproduces"]]
    assert wrong_em == [("pa", "TQ06")]
    changed = [(r["arm"], r["id"]) for r in rows if not r["frame_unchanged"]]
    assert changed == [("pb", "TQ05")]
    pb = next(r for r in rows if (r["arm"], r["id"]) == ("pb", "TQ05"))
    assert pb["judges"]["judge-x"] == 1.0 and pb["judges_now"]["judge-x"] == 0.25


def test_a_second_ingest_needs_replace(built):
    key, judge, folder = built
    path = write_export(folder, export(key, everything_full(key)))
    ig.ingest(path, "g1", judge_dir=judge, base=BASE)
    with pytest.raises(FileExistsError):
        ig.ingest(path, "g1", judge_dir=judge, base=BASE)
    ig.ingest(path, "g1", judge_dir=judge, base=BASE, replace=True)
