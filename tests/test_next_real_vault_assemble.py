"""The parts of the protocol the review found untested or too lax: the order in which
discarded slots are replaced, the inverted comparer verdict of the necessity check,
`answer_in_code`, the 2k file, and the checks that pooled adjudication saw every v1
question with the top-5 lists of all nine methods."""

import json

import pytest
from next_real_vault_toy import write_folder
from test_next_real_vault_draw import VAULT
from test_next_real_vault_protocol import RAW, TITLES, TWO, put, reads, slot

from lrr.next.real_vault import assemble, decide, notes, protocol
from lrr.next.real_vault.quotes import span_record, verify_quote
from lrr.next.real_vault.settings import NINE

MODELS = {"writer": "w-model", "answerer": "a-model", "necessity": "n-model",
          "challenger": "c-model", "adjudicator": "j-model"}


def test_replacements_draw_the_scarcest_type_first():
    # Slot 0 (factoid) and slot 1 (link/hop) are both discarded, and the only spare
    # candidates of both types need note c. The link type has the smaller pool, so it
    # draws first and gets c; the factoid type then runs out.
    hand = {"seed": 1, "next": {"note/fact": 0, "link/hop": 0}, "skips": [], "shortfall": {},
            "orders": {"note/fact": [{"notes": ["c"], "linkers": []}],
                       "link/hop": [{"notes": ["c", "d"], "linkers": []}]},
            "slots": [slot("note/fact", ("a",), number=0),
                      slot("link/hop", ("b", "e"), number=1)],
            "discarded": [],
            "plan": {"note/fact": {"type": "factoid", "n": 1, "family": "factoid"},
                     "link/hop": {"type": "multi-hop", "n": 1, "family": "multi-hop"}}}
    records = [{"slot": 0, "subtype": "note/fact", "status": "discarded"},
               {"slot": 1, "subtype": "link/hop", "status": "discarded"}]
    state, grew = protocol._replace(hand, records)
    assert grew is True
    assert [(s["slot"], s["subtype"], s["notes"], s["replaces"]) for s in state["slots"][2:]] \
        == [(2, "link/hop", ["c", "d"], 1)]
    assert (state["discarded"], state["exhausted"]) == ([0, 1], ["note/fact"])


NECESSITY = {"writer/s00": TWO,
             "answerer/s00": {"answer": "calendar emoji; daily note", "ids": ["Due", "Sched"]},
             "necessity/s00_g0": {"answer": "NOT_FOUND", "ids": []},
             "necessity/s00_g1": {"answer": "a red flag", "ids": ["Sched"]}}


def test_a_necessity_comparer_saying_same_fails_and_saying_different_passes():
    pair = slot("folder/two_notes", ("Due", "Sched"))
    record = decide.decide(pair, reads(NECESSITY), RAW, TITLES)
    assert [n["name"] for n in record["needs"]] == ["s00_g1", "s00"]
    same = {**NECESSITY, "comparer/s00_g1": {"same": True}}
    record = decide.decide(pair, reads(same), RAW, TITLES)
    assert (record["status"], record["category"], record["reason"]) == (
        "discarded", "failed_necessity", "group 1 alone gives the answer")
    differ = {**NECESSITY, "comparer/s00_g1": {"same": False},
              "challenger/s00": {"alternatives": []}}
    record = decide.decide(pair, reads(differ), RAW, TITLES)
    assert (record["status"], record["comparers"]) == ("kept", 1)


def test_answer_in_code_needs_every_writer_span_inside_blanked_code():
    text = "Some prose first.\n```\ncode line one two\n```\nThen `inline bit` and prose.\n"
    raw = {"N": text}

    def at(part):
        start = text.index(part)
        return {"note": "N", "start": start, "end": start + len(part)}
    fence, inline, prose = at("code line one two"), at("inline bit"), at("Some prose first")
    assert assemble.in_code([[fence]], raw) is True
    assert assemble.in_code([[inline]], raw) is True
    assert assemble.in_code([[prose]], raw) is False
    assert assemble.in_code([[fence], [prose]], raw) is False
    assert assemble.in_code(None, raw) is False


def span(rv, note, quote):
    found = verify_quote(rv.raw[note], quote)
    assert found is not None
    return span_record(note, rv.raw[note], *found)


@pytest.fixture
def two_group(tmp_path):
    """A v1 file with one cross-note question on Filters and Scheduled Dates."""
    rv = notes.load_real_vault(write_folder(tmp_path / "docs", VAULT))
    record = {"slot": 0, "type": "cross-note", "subtype": "folder/two_notes",
              "family": "cross-note", "notes": ["Filters", "Scheduled Dates"], "linkers": [],
              "candidate": 0, "skipped_before": 0, "writer": 0, "comparers": 0,
              "accepted": {"question": "Q?", "answer": "A", "answer_ids": None,
                           "reference": "R."},
              "evidence": [["Filters"], ["Scheduled Dates"]],
              "spans": [[span(rv, "Filters", "Start dates are explained")],
                        [span(rv, "Scheduled Dates", "Compare Start Dates")]]}
    work, out = tmp_path / "work", tmp_path / "out"
    question = assemble.question_v1(record, rv.raw, MODELS, "vendor-x")
    assemble._write_questions(out / "tasks_docs_v1.jsonl", [question])
    (work / "pool").mkdir(parents=True)
    (work / "log.jsonl").write_text('{"record": "slot", "slot": 0}\n')
    return rv, work, out


def test_a_note_pooled_for_both_groups_moves_the_question_to_2k(two_group):
    rv, work, out = two_group
    (work / "pool" / "shown.json").write_text(json.dumps({"T01": ["Due Dates"]}))
    put(work, "adjudicator", "T01", {"judgements": [{"note": "Due Dates", "groups": [
        {"group": 0, "quote": "See Start Dates, Filters"},
        {"group": 1, "quote": "Filters and Scheduled Dates"}]}]})
    kept = assemble.assemble_v2(rv, work, out, MODELS, "vendor-x", partial=False)
    assert kept == []
    assert (out / "tasks_docs.jsonl").read_text() == ""
    (left,) = [json.loads(x) for x in (out / "tasks_docs_2k.jsonl").read_text().splitlines()]
    assert (left["id"], left["version"], left["evidence"]) == (
        "T01", "2k", [["Filters"], ["Scheduled Dates"]])
    assert left["added"]["pooled"] == [] and left["checked_by"]["adjudicator"] is None
    log = [json.loads(x) for x in (out / "tasks_docs_log.jsonl").read_text().splitlines()]
    assert log[-1] | {"reply": None} == {
        "record": "adjudication", "id": "T01", "shown": ["Due Dates"],
        "added_pooled": ["Due Dates", "Due Dates"], "quotes_rejected": 0,
        "left_out_single_note": True, "reply": None}


def test_v2_refuses_a_v1_question_that_pooling_never_saw(two_group):
    rv, work, out = two_group
    (work / "pool" / "shown.json").write_text("{}")
    with pytest.raises(SystemExit, match="T01: not in pool/shown.json"):
        assemble.assemble_v2(rv, work, out, MODELS, "vendor-x", partial=True)


def top5(work, methods):
    (work / "pool" / "v1_top5.jsonl").write_text("".join(
        json.dumps({"id": "T01", "method": m, "top5": ["Filters", "Due Dates"]}) + "\n"
        for m in methods))


def test_pooling_needs_the_top_five_of_all_nine_methods(two_group):
    rv, work, out = two_group
    top5(work, ["bm25", "dense"])
    with pytest.raises(SystemExit, match="T01: top-5 lists lack 7 of the nine methods"):
        protocol.pool_stage(rv, work, out)
    assert protocol.pool_stage(rv, work, out, partial=True) == {"T01": ["Due Dates"]}
    top5(work, NINE)
    assert protocol.pool_stage(rv, work, out) == {"T01": ["Due Dates"]}
