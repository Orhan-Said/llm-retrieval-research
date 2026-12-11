"""The checks of a model reply that code alone can make.

A writer's question must not copy more than four words in a row from its evidence,
a link question must not name its target, a backlink question must name it and list
exactly the linking notes, and every span must be found in its note. An answerer must
reach the writer's answer from the evidence and use every group. Answers count as
equal when they normalise alike or share half their tokens; anything else goes to a
comparer session rather than being guessed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lrr.metrics import normalise, token_f1
from lrr.next.real_vault.questions import names_title, shared_run
from lrr.next.real_vault.quotes import span_record, verify_quote
from lrr.next.real_vault.settings import BACKLINK, MATCH_F1, MAX_SHARED_RUN, NOT_FOUND


@dataclass(frozen=True)
class WriterCheck:
    reasons: list[str]
    spans: list[list[dict]] = field(default_factory=list)  # one verified span per group
    rejected_spans: int = 0

    @property
    def ok(self) -> bool:
        return not self.reasons


def evidence_of(slot: dict) -> list[list[str]]:
    """The evidence groups a slot's question must have: one per linking note for a
    backlink question, else one per drawn note."""
    if slot["subtype"] == BACKLINK:
        return [[linker] for linker in slot["linkers"]]
    return [[note] for note in slot["notes"]]


def _text(reply: dict, key: str) -> str | None:
    value = reply.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else None


def check_writer(slot: dict, reply: dict, raw: dict[str, str], titles: set[str]) -> WriterCheck:
    """Every mechanical check of a writer's reply, with every reason it failed."""
    question = _text(reply, "question")
    if question is None or _text(reply, "reference") is None:
        return WriterCheck(["the reply lacks a question or a reference"])
    evidence = [note for group in evidence_of(slot) for note in group]
    reasons = [f"{run} words in a row copied from {note} (at most {MAX_SHARED_RUN})"
               for note in evidence
               if (run := shared_run(question, raw[note], titles)) > MAX_SHARED_RUN]
    target = slot["notes"][-1]
    if slot["subtype"] == "link/hop" and names_title(question, target):
        reasons.append(f"the question names the target page {target}")
    if slot["subtype"] == BACKLINK:
        if not names_title(question, target):
            reasons.append(f"the question does not name the page {target}")
        ids = reply.get("answer_ids")
        if not isinstance(ids, list) or sorted(map(str, ids)) != sorted(slot["linkers"]):
            reasons.append("answer_ids are not exactly the linking pages")
        return WriterCheck(reasons)
    if _text(reply, "answer") is None:
        reasons.append("the reply lacks an answer")
    given = reply.get("spans")
    given = given if isinstance(given, list) else []
    quotes = {str(s.get("note")): s.get("quote") for s in given if isinstance(s, dict)}
    spans, rejected = [], 0
    for note in evidence:
        quote = quotes.get(note)
        found = verify_quote(raw[note], quote) if isinstance(quote, str) else None
        if quote is None:
            reasons.append(f"no span for {note}")
        elif found is None:
            rejected += 1
            reasons.append(f"the span for {note} is not in the note, or is not 3 to 40 words")
        else:
            spans.append([span_record(note, raw[note], *found)])
    return WriterCheck(reasons, spans if not reasons else [], rejected)


def abstained(answer: str) -> bool:
    return NOT_FOUND.lower() in answer.lower()


def same_answer(answer: str, gold: str) -> bool | None:
    """True when the answers normalise alike or reach the token F1 threshold; None when
    only a comparer can tell."""
    if normalise(answer) == normalise(gold) or token_f1(answer, gold) >= MATCH_F1:
        return True
    return None


def check_answerer(reply: dict, gold: str, evidence: list[list[str]]) -> tuple[str, str | None]:
    """("pass" | "fail" | "compare", reason). An answerer must find the answer and use
    a note of every group."""
    answer = _text(reply, "answer") or NOT_FOUND
    if abstained(answer):
        return "fail", "the answerer replied NOT_FOUND"
    used = {str(i) for i in reply.get("ids") or []}
    unused = [g for g, group in enumerate(evidence) if not used & set(group)]
    if unused:
        return "fail", f"the answerer did not use group {unused[0]}"
    return ("pass", None) if same_answer(answer, gold) else ("compare", None)


def check_necessity(reply: dict, gold: str, group: int) -> tuple[str, str | None]:
    """A group alone must not give the answer."""
    answer = _text(reply, "answer") or NOT_FOUND
    if abstained(answer):
        return "pass", None
    if same_answer(answer, gold):
        return "fail", f"group {group} alone gives the answer"
    return "compare", None


def check_alternatives(found: list, evidence: list[list[str]], raw: dict[str, str]
                       ) -> tuple[list[list[dict]], int]:
    """Verified alternatives as span records per group, and how many claims were
    dropped (unknown note, a note already in the evidence, a bad group, an unverified
    quote). `found` is a list of {"group", "note", "quote"}."""
    added: list[list[dict]] = [[] for _ in evidence]
    taken = {note for group in evidence for note in group}
    rejected = 0
    for claim in found if isinstance(found, list) else []:
        claim = claim if isinstance(claim, dict) else {}
        group, note, quote = claim.get("group"), str(claim.get("note")), claim.get("quote")
        valid = (isinstance(group, int) and 0 <= group < len(evidence) and note in raw
                 and note not in taken and isinstance(quote, str))
        at = verify_quote(raw[note], quote) if valid else None  # type: ignore[arg-type]
        if at is None or note in {s["note"] for s in added[group]}:  # type: ignore[index]
            rejected += at is None
            continue
        added[group].append(span_record(note, raw[note], *at))  # type: ignore[index]
    return added, rejected


def single_note(added: list[list[dict]]) -> str | None:
    """A note verified for every group of a two-group question, which one note alone
    would then answer."""
    if len(added) < 2:
        return None
    shared = set.intersection(*({s["note"] for s in group} for group in added))
    return min(shared) if shared else None
