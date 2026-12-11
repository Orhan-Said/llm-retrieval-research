"""Made-up answer and judge files for the judge_cal tests, so that nothing needs the
paid runs. Nine questions: two of each answerable type and one unanswerable; the two
multi-hop ones have two-sentence references. Arms pa and pb are graded by judge-x and
judge-y, arms wa, wb and wc by judge-x only. Planted on purpose: one pb reply with no
ANSWER line, one wa row that failed, one wb row the judge gave no value, one pa row
whose published exact match was set to 1.0 for a wrong answer, and one wc reply whose
text equals wa's on the same question.
"""

from __future__ import annotations

import json
from pathlib import Path

from lrr.metrics import score_answer
from lrr.prompts import parse_answer

CORPUS = "vault-S"
V1 = {"code": "aaaa111111", "commit": "abc1234"}
PAIRED_ARMS = ("pa", "pb")
WIDE_ARMS = ("wa", "wb", "wc")
ARMS = (*PAIRED_ARMS, *WIDE_ARMS)


def _q(qid: str, type_: str, subtype: str, question: str, answer: list[str], kind: str,
       reference: str) -> dict:
    return {"id": qid, "type": type_, "subtype": subtype, "question": question,
            "answer": answer, "answer_kind": kind, "reference": reference, "evidence": []}


QUESTIONS = [
    _q("TQ01", "factoid", "office", "Which office is Ann Lee based at?", ["North Office"],
       "entity", "Ann Lee is based at the North Office."),
    _q("TQ02", "factoid", "team", "Which team is Bo Chen on?", ["Team Red"], "entity",
       "Bo Chen is on Team Red."),
    _q("TQ03", "multi-hop", "mentor/office", "Which office is the mentor of Cy Dunn based at?",
       ["South Office"], "entity",
       "Cy Dunn is mentored by Di Eve. Di Eve is based at the South Office."),
    _q("TQ04", "multi-hop", "facilitator/joined",
       "On what date did the facilitator of the Fig sync join?", ["2024-01-15"], "date",
       "The Fig sync was facilitated by Ed Fox. Ed Fox joined on 2024-01-15."),
    _q("TQ05", "cross-note", "projects_of_team", "Which projects is Team Blue responsible for?",
       ["Project Oak", "Project Elm"], "list",
       "Team Blue is responsible for Project Oak and Project Elm."),
    _q("TQ06", "cross-note", "team_size", "How many people are on Team Green?", ["4"],
       "number", "Team Green has 4 people."),
    _q("TQ07", "link-following", "backlink/owner", "Who owns the gate service?", ["Gil Hart"],
       "entity", "The gate service is owned by Gil Hart."),
    _q("TQ08", "link-following", "alias/lead", "Who leads Project Ash?", ["Ida Jun"], "entity",
       "Project Ash is led by Ida Jun."),
    _q("TQ09", "unanswerable", "no_mentor", "Who mentors Kai Lin?", [], "none",
       "The vault does not contain this information."),
]
BY_ID = {q["id"]: q for q in QUESTIONS}
ANSWERABLE = tuple(q["id"] for q in QUESTIONS if q["answer_kind"] != "none")
UNPARSED = ("pb", "TQ04")       # a reply with no ANSWER line
FAILED = ("wa", "TQ02")         # a generation row with an error
UNSCORED = ("wb", "TQ02")       # the judge returned no value
WRONG_EM = ("pa", "TQ06")       # published em 1.0 for a wrong answer
SAME_TEXT = (("wa", "wc"), "TQ01")  # identical shown text in two arms
Texts = dict[tuple[str, str], str]  # (arm, question id) -> the answer it gave


def answer_text(arm: str, qid: str, texts: Texts | None = None) -> str:
    """What the arm answered: pa the reference answer, pb a sentence around it, the
    wide arms a near miss on odd arms; every arm's text differs on a question, except
    the planted pair. `texts` overrides the answer of (arm, question id)."""
    if texts and (arm, qid) in texts:
        return texts[arm, qid]
    q = BY_ID[qid]
    gold = ", ".join(q["answer"]) if q["answer"] else "NOT_FOUND"
    if (arm, qid) == WRONG_EM:
        return "7"
    if arm == "pa":
        return gold
    if arm == "pb":
        return f"It is {gold}."
    if arm in SAME_TEXT[0] and qid == SAME_TEXT[1]:
        return f"{gold} (same)"
    return f"{gold} ({arm})"


def reply(arm: str, qid: str, texts: Texts | None = None) -> str:
    if (arm, qid) == UNPARSED:
        return f"I think it is {answer_text(arm, qid, texts)}"
    return f"Looked at two notes.\nANSWER: {answer_text(arm, qid, texts)}"


def generation_row(arm: str, qid: str, texts: Texts | None = None) -> dict:
    q = BY_ID[qid]
    text = reply(arm, qid, texts)
    row = {"corpus": CORPUS, "arm": arm, "repeat": 0, "id": qid, "type": q["type"],
           "subtype": q["subtype"], "answer_kind": q["answer_kind"], "reply": text,
           "answer": parse_answer(text), "parsed": parse_answer(text) is not None,
           **score_answer(parse_answer(text) or "", q["answer"], q["answer_kind"]),
           "context_ids": [], **V1, "limit": 0}
    if (arm, qid) == WRONG_EM:
        row = {**row, "em": 1.0}
    if (arm, qid) == FAILED:
        row = {key: row[key] for key in ("corpus", "arm", "repeat", "id", "type", "subtype",
                                          "answer_kind")} | {"error": "TimeoutError", **V1}
    return row


def judge_row(arm: str, qid: str, judge: str, score: float | None) -> dict:
    q = BY_ID[qid]
    return {"corpus": CORPUS, "arm": arm, "repeat": 0, "id": qid, "type": q["type"],
            "judge": judge, "limit": 0, "long_context_sample": 40,
            "scores": {"answer_accuracy": score, "answer_relevancy": 0.9}, "errors": {},
            "usage": {}, "usd": 0.001, "seen": {"answer_accuracy": "answer"}, "parsed": True}


def default_score(arm: str, qid: str, judge: str) -> float | None:
    """Full marks where the arm's text is the gold answer or a sentence around it."""
    if (arm, qid) == UNSCORED:
        return None
    if (arm, qid) == WRONG_EM:
        return 0.0
    return 1.0 if arm in PAIRED_ARMS else (0.75 if judge == "judge-x" else 0.5)


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def write_toy(root: Path, scores: dict[tuple[str, str, str], float | None] | None = None,
              texts: Texts | None = None) -> tuple[Path, Path]:
    """Generation and judge folders under `root`; `scores` overrides the judge's value
    for (arm, question id, judge), and `texts` the answer of (arm, question id)."""
    generation, judge = root / "generation", root / "judge"
    chosen = scores or {}
    for arm in ARMS:
        ids = [q["id"] for q in QUESTIONS]
        write_jsonl(generation / f"{CORPUS}__{arm}__r0.jsonl",
                    [generation_row(arm, qid, texts) for qid in ids])
        judges = ("judge-x", "judge-y") if arm in PAIRED_ARMS else ("judge-x",)
        for name in judges:
            rows = [judge_row(arm, qid, name, chosen.get((arm, qid, name),
                                                         default_score(arm, qid, name)))
                    for qid in ANSWERABLE if (arm, qid) != FAILED]
            write_jsonl(judge / f"{CORPUS}__{arm}__r0__{name}.jsonl", rows)
    # A file of another corpus and a plans file beside the judge files are not read.
    write_jsonl(judge / "musique__pa__r0__judge-x.jsonl", [])
    write_jsonl(judge / "plans" / "invocations.jsonl", [{"corpus": CORPUS}])
    return generation, judge


def export(key: list[dict], labels: dict[tuple[str, str], str | None],
           declared_blind: bool = True, flagged: frozenset[str] = frozenset(),
           seconds: int = 30) -> dict:
    """The file a grader's browser would export: one label per item, taken from the
    label of any answer row behind it; cards get `seconds` each."""
    grades: dict[str, str] = {}
    for row in key:
        label = labels.get((row["arm"], row["id"]))
        if label is not None:
            grades[row["item"]] = label
    cards = {row["card"]: {"seconds": seconds, "reference_flag": row["id"] in flagged}
             for row in key}
    return {"schema": "lrr.judge_cal.export/1", "sheet": key[0]["sheet"],
            "declared_blind": declared_blind, "grades": grades, "cards": cards}
