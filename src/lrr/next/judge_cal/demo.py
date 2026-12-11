"""A demo sheet from made-up answers, so that a person can try the grading page and
pilot the rubric before any paid run exists.

    python -m lrr.next.judge_cal.demo --out DIR

Twelve vault questions, three per answerable type, the multi-hop ones those with the
longest references. Each gets four made-up answers: the reference answer itself, a
sentence around it, a near miss (a list with an item missing, a date's year alone, a
number one off, the first word of a name), and another question's answer of the same
kind. The made-up judge scores and arms exist only in the demo key. The files go to
DIR, never under results/ or data/, and nothing else reads them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lrr.corpus import ROOT, load_questions
from lrr.metrics import score_answer
from lrr.next import common
from lrr.sampling import family

from .cards import answer_fields, build_cards, key_rows, sheet_id
from .frame import Answer, answer_key, reference_sentences
from .settings import CORPUS, PRIMARY_JUDGE, settings_record
from .sheet import render

TYPES = ("factoid", "multi-hop", "cross-note", "link-following")
PER_TYPE = 3
FRAME = "fdemo00000000"  # not a digest of any file: the demo reads no run
# Made-up arm and judge score of each of the four answers.
MADE_UP = (("demo_exact", 1.0), ("demo_sentence", 0.75), ("demo_near", 0.5),
           ("demo_other", 0.0))


def chosen_questions(questions: list[dict]) -> list[dict]:
    out = []
    for type_ in TYPES:
        pool = [q for q in questions if q["type"] == type_]
        if type_ == "multi-hop":
            pool = sorted(pool, key=lambda q: (-reference_sentences(q["reference"]), q["id"]))
        out.extend(pool[:PER_TYPE])
    return out


def near_miss(q: dict) -> str:
    answer = q["answer"]
    if q["answer_kind"] == "list":
        return ", ".join(answer[:-1]) if len(answer) > 1 else f"{answer[0]}, Project Nowhere"
    if q["answer_kind"] == "date":
        return answer[0][:4]
    if q["answer_kind"] == "number":
        return str(int(float(answer[0])) + 1)
    return answer[0].split()[0]


def other_answer(q: dict, questions: list[dict]) -> str:
    """The answer of the next question in the file with the same kind and another answer."""
    later = questions[questions.index(q) + 1:] + questions
    found = next(o for o in later if o["answer_kind"] == q["answer_kind"]
                 and o["answer"] != q["answer"])
    return ", ".join(found["answer"])


def texts(q: dict, questions: list[dict]) -> tuple[str, ...]:
    exact = ", ".join(q["answer"])
    return exact, f"The answer is {exact}.", near_miss(q), other_answer(q, questions)


def demo_answers(questions: list[dict]) -> list[Answer]:
    out = []
    for q in chosen_questions(questions):
        for (arm, score), text in zip(MADE_UP, texts(q, questions), strict=True):
            scores = score_answer(text, q["answer"], q["answer_kind"])
            out.append(Answer(corpus=CORPUS, arm=arm, repeat=0, id=q["id"], type=q["type"],
                              family=family(q), answer_kind=q["answer_kind"],
                              question=q["question"], reference=q["reference"],
                              reference_sentences=reference_sentences(q["reference"]),
                              shown=text, seen="answer", abstained=scores["abstained"],
                              em=scores["em"], em_now=scores["em"], gen_commit="demo",
                              gen_code="demo", judges=((PRIMARY_JUDGE, score),)))
    return out


def check_out(out: Path) -> Path:
    resolved = out.resolve()
    for forbidden in (ROOT / "results", ROOT / "data"):
        if resolved == forbidden.resolve() or forbidden.resolve() in resolved.parents:
            raise ValueError(f"--out {out}: the demo never writes under {forbidden}")
    return resolved


def build_demo(out: Path, base: dict | None = None) -> Path:
    folder = check_out(out)
    stamp = base if base is not None else common.run_base()
    answers = demo_answers(load_questions(CORPUS))
    cards = build_cards(answers, FRAME, "first")
    sheet = sheet_id(cards, "first")
    fields = {answer_key(a): answer_fields(a) for a in answers}
    rows = key_rows(cards, dict.fromkeys(fields, "demo"), fields, sheet, FRAME, "first", None,
                    stamp, settings_record())
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{sheet}__key.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    page = folder / f"{sheet}.html"
    page.write_text(render(sheet, cards, "first"), encoding="utf-8")
    return page


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a demo grading sheet from made-up answers.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    page = build_demo(args.out)
    print(f"demo sheet: {len(chosen_questions(load_questions(CORPUS)))} cards, "
          f"{PER_TYPE * len(TYPES) * len(MADE_UP)} answers; {page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
