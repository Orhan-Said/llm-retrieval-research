"""The fixed settings of the judge calibration, each with its reason. They are set
before any grading, so that no threshold, weight or cut can be chosen after seeing how
the judges did."""

from __future__ import annotations

import hashlib
import re

from lrr import stats
from lrr.summary_judge import CORRECT_FROM

SLUG = "judge_cal"
CORPUS = "vault-S"  # the report's judge tables are on the vault; both judges graded it
REPEAT = 0  # the judge runs grade repeat 0 only (scripts/run_llm.sh)
METRIC = "answer_accuracy"  # the one judge metric a person can grade from three short texts
PRIMARY_JUDGE = "gpt-5.4-nano"  # the judge of the Ragas table; a test holds it to lrr.judge
# The second judge's --limit 40 in scripts/run_llm.sh: the census of the overlap.
PAIRED_QUESTIONS = 40
# Answers per wide arm and question type: 132 answers over 11 arms, a Kish effective
# size near 200 for the arm-weighted part, for about 15 more minutes of grading than 2.
WIDE_PER_CELL = 3
WEIGHTING = "arm_equal"  # the Ragas column and the exact-match headline give every arm a line
RETEST_CARDS = 30  # at 90% self-agreement over 30 questions the Wilson half-width is 0.111
RETEST_MIN_HOURS = 12  # a later sitting, so the first verdicts are not fresh in mind
JUDGE_FROM = CORRECT_FROM  # the published cut, imported so that it cannot drift
SWEEP_FROM = (0.5, 0.75, 1.0)  # every cut the five possible judge scores allow
PERSON_CORRECT = "full"  # correct means the person found the answer fully right
SWEEP_PERSON = ("full", "full_or_partial")  # the other reading of a partial answer
KAPPA_THRESHOLD = 0.6  # the H1 line, set before any data
EQUIVALENCE_MARGIN = 0.1  # the H3 margin in raw agreement, set before any data
PERSON_SCORE = {"full": 1.0, "partial": 0.5, "wrong": 0.0}  # on the judge's 0 to 1 scale
SEED = stats.SEED  # the repository's bootstrap seed
DRAWS = stats.DRAWS  # and number of draws
MAX_SECONDS = 600  # a card open longer than ten minutes was left, not graded
LABELS = ("full", "partial", "wrong", "cannot_judge")  # the judge's 4, 2, 0, and a way out
LEVELS = ("wrong", "partial", "full")  # three-level scale, in order, for weighted kappa
# A grader is a label the person types, never a name: g and a number from 1 to 99.
GRADER_PATTERN = re.compile(r"g[1-9][0-9]?")
DEFAULT_GRADER = "g1"
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")  # exact on this question file (checked in the design)
DECIMALS = 6  # as lrr.summary.DECIMALS

RUBRIC = (
    "The reference gives the correct answer to the question and, for some questions, the "
    "steps that lead to it. Grade whether the answer gives the correct answer to the "
    "question. It does not need to repeat the steps or use the same words.\n"
    "Full: the answer is correct and complete. Every name, number, date, unit and list item "
    "the question asks for is right, and nothing it gives as the answer is wrong.\n"
    "Partial: the answer is right in part. For example a list with an item missing or a "
    "wrong item added, a date with the right year but not the day the question asks for, or "
    "the right answer offered next to a wrong one.\n"
    "Wrong: the answer is wrong, does not answer the question, or says NOT_FOUND when the "
    "question has an answer.\n"
    "Cannot judge: you cannot tell, for example because the reference itself looks wrong."
)
RUBRIC_SHA = hashlib.sha256(RUBRIC.encode()).hexdigest()[:12]

# The grading procedure: grade first, look at results later.
BEFORE = ("Grade every answer before you open anything under results/raw/judge or the "
          "judge summaries, and keep the key file of this sheet closed.")
BLIND = {
    "first": "I have not looked at any judge score or exact-match score for a single "
             "answer before grading.",
    "retest": "I have not looked at my earlier grades or at any judge or exact-match score "
              "before grading.",
}
KINDS = ("first", "retest")


def settings_record(limit: int = 0, retest_cards: int = RETEST_CARDS) -> dict:
    """The settings a key row records, so a sheet says what it was drawn under: the
    constants, and the two trial options of the sampler as they were given (`limit`
    0 is the full draw), so a trial sheet can always be told from the real one."""
    return {"PAIRED_QUESTIONS": PAIRED_QUESTIONS, "WIDE_PER_CELL": WIDE_PER_CELL,
            "RETEST_CARDS": retest_cards, "RETEST_MIN_HOURS": RETEST_MIN_HOURS,
            "SEED": SEED, "WEIGHTING": WEIGHTING, "LIMIT": limit}
