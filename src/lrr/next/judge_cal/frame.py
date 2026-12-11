"""The answers the calibration can sample: one per judged vault arm and answerable
question of repeat 0 that at least one judge model scored for answer accuracy, with
the text that judge graded and the exact match published for it.

The frame reads the generation and judge files of the main runs and never writes
there. It counts what it leaves out, by reason, so the status table can say how many
answers a failed row or a missing judge value kept out of the sample.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from lrr.judge_rows import JudgeInputs, merge, response
from lrr.metrics import score_answer
from lrr.prompts import parse_answer
from lrr.sampling import family
from lrr.store import read_rows

from .settings import CORPUS, METRIC, REPEAT, SENTENCE_END

Scores = dict[tuple[str, str], dict[str, float | None]]  # (arm, id) -> judge -> score


@dataclass(frozen=True)
class Answer:
    corpus: str
    arm: str
    repeat: int
    id: str
    type: str
    family: str
    answer_kind: str
    question: str
    reference: str
    reference_sentences: int
    shown: str  # the text the judge graded (lrr.judge_rows.response)
    seen: str  # "answer" or "reply"
    abstained: float  # the generation row's value
    em: float  # the generation row's published exact match
    em_now: float  # recomputed here the way lrr.run_generation.to_row computes it
    gen_commit: str
    gen_code: str
    judges: tuple[tuple[str, float | None], ...]  # (judge model, merged answer_accuracy)


@dataclass(frozen=True)
class Frame:
    answers: tuple[Answer, ...]
    error_rows: int  # answerable questions of a judged arm that only have failed rows
    unjudged: int  # good answerable rows no judge scored with a value
    digest: str


def reference_sentences(reference: str) -> int:
    return len(SENTENCE_END.split(reference.strip()))


def judge_level(score: float) -> str:
    """The judge's score on the person's three levels; 0.75 and up is full, so the
    cut matches the published `CORRECT_FROM`."""
    if score >= 0.75:
        return "full"
    return "partial" if score >= 0.5 else "wrong"


def judge_yes(score: float, cut: float) -> bool:
    return score >= cut


def answer_key_of(corpus: str, arm: str, repeat: int, qid: str) -> str:
    return "a" + hashlib.sha256(f"{corpus}|{arm}|{repeat}|{qid}".encode()).hexdigest()[:10]


def answer_key(answer: Answer) -> str:
    return answer_key_of(answer.corpus, answer.arm, answer.repeat, answer.id)


def _arm(path: Path) -> str:
    """The arm of a generation or judge file, the second part of its name."""
    return path.stem.split("__")[1]


def _generation_files(folder: Path, corpus: str, repeat: int) -> list[Path]:
    return sorted(folder.glob(f"{corpus}__*__r{repeat}.jsonl"))


def _judge_files(folder: Path, corpus: str, repeat: int) -> list[Path]:
    """Top-level judge files only: the plans folder beside them is not a judge file."""
    return sorted(folder.glob(f"{corpus}__*__r{repeat}__*.jsonl"))


def frame_digest(generation_dir: Path, judge_dir: Path, corpus: str, repeat: int) -> str:
    """'f' and 12 hex digits over the name and content of every file the frame reads,
    so an attempt appended to a judge file gives a new digest. The generation files of
    arms no judge scored are not read, so a later answer run of such an arm leaves the
    frame, and with it every card and item id, as it was."""
    judged = _judged_arms(judge_dir, corpus, repeat)
    files = [*(path for path in _generation_files(generation_dir, corpus, repeat)
               if _arm(path) in judged),
             *_judge_files(judge_dir, corpus, repeat)]
    listing = "".join(f"{path.parent.name}/{path.name}\t"
                      f"{hashlib.sha256(path.read_bytes()).hexdigest()}\n" for path in files)
    return "f" + hashlib.sha256(listing.encode()).hexdigest()[:12]


def judge_scores(judge_dir: Path, corpus: str = CORPUS, repeat: int = REPEAT) -> Scores:
    """Per arm and question, every judge model's merged answer_accuracy: a value, or
    None when the metric came back without one or its last attempt failed."""
    out: Scores = {}
    for path in _judge_files(judge_dir, corpus, repeat):
        _, arm, _, judge = path.stem.split("__")
        for qid, merged in merge(read_rows(path)).items():
            if METRIC in merged["scores"]:
                out.setdefault((arm, qid), {})[judge] = merged["scores"][METRIC]
    return out


def _judged_arms(judge_dir: Path, corpus: str, repeat: int) -> dict[str, tuple[str, ...]]:
    arms: dict[str, set[str]] = {}
    for path in _judge_files(judge_dir, corpus, repeat):
        _, arm, _, judge = path.stem.split("__")
        arms.setdefault(arm, set()).add(judge)
    return {arm: tuple(sorted(judges)) for arm, judges in arms.items()}


def _answer(row: dict, q: dict, judges: tuple[tuple[str, float | None], ...]) -> Answer:
    shown, seen = response(JudgeInputs(q["question"], row["reply"], q["reference"]), METRIC)
    em_now = score_answer(parse_answer(row["reply"]) or "", q["answer"], q["answer_kind"])["em"]
    return Answer(corpus=row["corpus"], arm=row["arm"], repeat=int(row["repeat"]), id=q["id"],
                  type=q["type"], family=family(q), answer_kind=q["answer_kind"],
                  question=q["question"], reference=q["reference"],
                  reference_sentences=reference_sentences(q["reference"]), shown=shown,
                  seen=seen, abstained=float(row["abstained"]), em=float(row["em"]),
                  em_now=float(em_now), gen_commit=row["commit"], gen_code=row["code"],
                  judges=judges)


def load_frame(generation_dir: Path, judge_dir: Path, questions: Sequence[dict],
               corpus: str = CORPUS, repeat: int = REPEAT) -> Frame:
    """Every sampleable answer of the judged arms, sorted by arm and question id. The
    row used per question is the last one without an error, as
    lrr.summary_generation.load_generation keeps it."""
    by_id = {q["id"]: q for q in questions}
    arms = _judged_arms(judge_dir, corpus, repeat)
    scores = judge_scores(judge_dir, corpus, repeat)
    answers: list[Answer] = []
    error_rows = unjudged = 0
    for path in _generation_files(generation_dir, corpus, repeat):
        arm = _arm(path)
        if arm not in arms:
            continue
        rows = read_rows(path)
        good = {r["id"]: r for r in rows if not r.get("error")}
        failed = {r["id"] for r in rows if r.get("error") and not r.get("interrupted")}
        answerable = {i for i in {r["id"] for r in rows} if by_id[i]["answer_kind"] != "none"}
        error_rows += len((failed - good.keys()) & answerable)
        for qid in sorted(answerable & good.keys()):
            values = scores.get((arm, qid), {})
            judges = tuple((judge, values.get(judge)) for judge in arms[arm])
            if all(value is None for _, value in judges):
                unjudged += 1
                continue
            answers.append(_answer(good[qid], by_id[qid], judges))
    return Frame(tuple(answers), error_rows, unjudged,
                 frame_digest(generation_dir, judge_dir, corpus, repeat))
