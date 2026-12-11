"""The raw rows behind the protocol and overlap tables: one row per slot outcome, per
adjudication and per question, and the leakage measures of a real question against
its notes as files."""

from lrr.next.real_vault import rows

SLOT = {"record": "slot", "slot": 3, "type": "factoid", "subtype": "note/fact",
        "status": "kept", "category": None, "replaces": 1, "writer_attempts": 2,
        "spans_rejected": 1, "quotes_rejected": 2, "comparers": 1,
        "added_challenger": ["Alt"], "needs": [], "replies": {}}
JUDGED = {"record": "adjudication", "id": "T04", "added_pooled": ["P1", "P2"],
          "quotes_rejected": 1, "left_out_single_note": False, "shown": ["P1", "P2"]}
QUESTION = {"id": "T04", "type": "factoid", "subtype": "note/fact", "answer_in_code": True,
            "evidence": [["Due"]], "spans": [[{"note": "Due"}]],
            "added": {"challenger": ["Alt"], "pooled": ["P1"]},
            "written_by": {"model": "w-model", "vendor": "anthropic"},
            "checked_by": {"answerer": "a-model", "necessity": None, "challenger": "c-model",
                           "comparer": "a-model", "adjudicator": "j-model",
                           "vendor": "anthropic"}}
BACKLINK = {**QUESTION, "id": "T05", "type": "link-following",
            "subtype": "backlink/pages_linking", "answer_in_code": False,
            "evidence": [["About Dates"], ["Changelog"]], "spans": None,
            "added": {"challenger": [], "pooled": []}}


def test_protocol_rows_from_the_log_and_the_question_files():
    found = rows.protocol_rows([SLOT, JUDGED], {"2": [QUESTION, BACKLINK]})
    assert found == [
        {"record": "slot", "slot": 3, "type": "factoid", "subtype": "note/fact",
         "status": "kept", "category": None, "replaces": 1, "writer_attempts": 2,
         "spans_rejected": 1, "quotes_rejected": 2, "comparers": 1, "added_challenger": 1},
        {"record": "adjudication", "id": "T04", "subtype": "note/fact", "added_pooled": 2,
         "quotes_rejected": 1, "left_out_single_note": False},
        {"record": "question", "version": "2", "id": "T04", "type": "factoid",
         "subtype": "note/fact", "answer_in_code": True, "index_linkers": 0, "linkers": 0,
         "added_pooled": 1, "writer_model": "w-model", "checker_models": "a-model c-model "
         "j-model", "vendors": "anthropic"},
        {"record": "question", "version": "2", "id": "T05", "type": "link-following",
         "subtype": "backlink/pages_linking", "answer_in_code": False, "index_linkers": 1,
         "linkers": 2, "added_pooled": 0, "writer_model": "w-model",
         "checker_models": "a-model c-model j-model", "vendors": "anthropic"}]


RAW = {"E": "Kiwi grows on vines.", "N1": "Apples fall.", "N2": "Pears ripen.",
       "N3": "Plums dry out now."}


def test_real_overlap_rows_measure_a_question_against_its_note_and_span():
    # Content terms of "Where does kiwi grow?": does, kiwi, grow ("where" is a stop
    # word). E matches kiwi and grow (porter: grows), so overlap 2/3; the span holds
    # the same two; the three length-matched notes match none; one word in a row.
    question = {"id": "T01", "type": "factoid", "family": "factoid",
                "question": "Where does kiwi grow?", "evidence": [["E"]],
                "spans": [[{"note": "E", "start": 0, "end": 19}]]}
    (row,) = rows.real_overlap_rows("tasks-docs-v2", [question], RAW)
    assert {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()} == {
        "set": "tasks-docs-v2", "id": "T01", "type": "factoid", "family": "factoid",
        "terms": 3, "overlap": 0.666667, "baseline": 0.0, "excess_overlap": 0.666667,
        "span_overlap": 0.666667, "names_title": 0.0, "max_shared_run": 1}
