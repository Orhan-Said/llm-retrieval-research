"""The decision on one slot, from whatever reply files exist so far.

Deciding again from the same files gives the same result, so `protocol check` can be
run after every batch of model replies. A slot waits for the replies it lacks, is
kept when every check passes, or is discarded with its reason; a discarded slot is
replaced by the next seeded candidate, never rewritten, so no question is tuned until
it passes.
"""

from __future__ import annotations

from collections.abc import Callable

from lrr.next.real_vault.checks import (
    check_alternatives,
    check_answerer,
    check_necessity,
    check_writer,
    evidence_of,
    single_note,
)
from lrr.next.real_vault.quotes import span_record, verify_quote
from lrr.next.real_vault.settings import BACKLINK, TWO_GROUP

Read = Callable[[str, str], dict | None]


def name_of(slot: dict) -> str:
    return f"s{slot['slot']:02d}"


def stored_writer(reply: dict, raw: dict[str, str]) -> dict:
    """A writer reply as the log keeps it: as given, but each span as note id,
    offsets and sha256 (or marked unverified), so the log holds no copied passage."""
    out = {key: value for key, value in reply.items() if key != "spans"}
    if isinstance(reply.get("spans"), list):
        out["spans"] = [_stored_quote(s, raw) for s in reply["spans"]]
    return out


def _stored_quote(claim: object, raw: dict[str, str]) -> dict:
    claim = claim if isinstance(claim, dict) else {}
    note, quote = str(claim.get("note")), claim.get("quote")
    at = verify_quote(raw[note], quote) if note in raw and isinstance(quote, str) else None
    rest = {k: v for k, v in claim.items() if k not in ("note", "quote")}
    return {**rest, **(span_record(note, raw[note], *at) if at
                       else {"note": note, "verified": False})}


def stored_alternatives(reply: dict, raw: dict[str, str]) -> dict:
    found = reply.get("alternatives")
    found = found if isinstance(found, list) else []
    return {"alternatives": [_stored_quote(claim, raw) for claim in found]}


def _start(slot: dict) -> dict:
    return {"record": "slot", "slot": slot["slot"], "type": slot["type"],
            "subtype": slot["subtype"], "family": slot["family"], "notes": slot["notes"],
            "linkers": slot["linkers"], "candidate": slot["candidate"],
            "skipped_before": slot["skipped_before"], "writer": slot["writer"],
            "replaces": slot["replaces"], "replies": {}, "checks": [], "needs": [],
            "status": "waiting", "category": None, "reason": None, "writer_attempts": 0,
            "spans_rejected": 0, "quotes_rejected": 0, "comparers": 0}


def _end(record: dict, category: str, reason: str) -> dict:
    return {**record, "status": "discarded", "category": category, "reason": reason,
            "needs": []}


def _writer(record: dict, slot: dict, read: Read, raw: dict[str, str], titles: set[str]
            ) -> tuple[dict, dict | None, list[list[dict]]]:
    """The writer stage: the accepted reply and its spans, or None with the record
    saying what is missing or why the slot ended."""
    name = name_of(slot)
    previous: tuple[dict, list[str]] | None = None
    for attempt, file in enumerate((name, f"{name}_a2"), start=1):
        reply = read("writer", file)
        if reply is None:
            need = {"role": "writer", "name": file, "retry": previous}
            return {**record, "needs": [need]}, None, []
        record = {**record, "writer_attempts": attempt,
                  "replies": {**record["replies"], file: stored_writer(reply, raw)}}
        if "unwritable" in reply:
            return _end(record, "unwritable", str(reply["unwritable"])), None, []
        check = check_writer(slot, reply, raw, titles)
        record = {**record, "spans_rejected": record["spans_rejected"] + check.rejected_spans,
                  "checks": [*record["checks"], {"writer": file, "reasons": check.reasons}]}
        if check.ok:
            return record, reply, check.spans
        previous = (stored_writer(reply, raw), check.reasons)
    assert previous is not None
    return _end(record, "failed_wording", "; ".join(previous[1])), None, []


def _compared(record: dict, read: Read, file: str, question: str, answer: str, gold: str
              ) -> tuple[dict, bool | None]:
    """A comparer's verdict on two answers, or None while it is missing."""
    reply = read("comparer", file)
    if reply is None:
        need = {"role": "comparer", "name": file, "question": question, "answer": answer,
                "gold": gold}
        return {**record, "needs": [*record["needs"], need]}, None
    record = {**record, "comparers": record["comparers"] + 1,
              "replies": {**record["replies"], f"comparer/{file}": reply}}
    return record, bool(reply.get("same"))


def decide(slot: dict, read: Read, raw: dict[str, str], titles: set[str]) -> dict:
    """The log record of one slot: its replies (quotes as offsets), every check, what
    is still needed, and the status with its reason. A kept record carries the
    accepted writer reply and its evidence and spans, challenger additions included."""
    record, reply, spans = _writer(_start(slot), slot, read, raw, titles)
    if reply is None:
        return record
    evidence = evidence_of(slot)
    question, gold = reply["question"].strip(), str(reply.get("answer", "")).strip()
    record = {**record, "accepted": {"question": question, "answer": gold,
                                     "answer_ids": reply.get("answer_ids"),
                                     "reference": reply["reference"].strip()},
              "evidence": evidence, "spans": spans}
    if slot["subtype"] == BACKLINK:
        return {**record, "status": "kept", "spans": None}
    name = name_of(slot)
    stages = [("answerer", name, [n for g in evidence for n in g], None)]
    if slot["subtype"] in TWO_GROUP:
        stages += [("necessity", f"{name}_g{g}", group, g) for g, group in enumerate(evidence)]
    for role, file, notes, group in stages:
        answer = read(role, file)
        if answer is None:
            need = {"role": role, "name": file, "question": question, "notes": notes}
            record = {**record, "needs": [*record["needs"], need]}
            continue
        record = {**record, "replies": {**record["replies"], f"{role}/{file}": answer}}
        verdict, reason = (check_answerer(answer, gold, evidence) if group is None
                           else check_necessity(answer, gold, group))
        if verdict == "compare":
            record, same = _compared(record, read, file if group is not None else
                                     f"{name}_answerer", question, str(answer.get("answer")),
                                     gold)
            if same is None:
                continue
            verdict = "pass" if same == (group is None) else "fail"
            reason = (None if verdict == "pass" else "the comparer found the answers differ"
                      if group is None else f"group {group} alone gives the answer")
        record = {**record, "checks": [*record["checks"], {role: file, "verdict": verdict}]}
        if verdict == "fail":
            category = "failed_answerer" if group is None else "failed_necessity"
            return _end(record, category, str(reason))
    challenge = read("challenger", name)
    if challenge is None:
        need = {"role": "challenger", "name": name, "question": question, "answer": gold,
                "evidence": evidence}
        return {**record, "needs": [*record["needs"], need]}
    record = {**record, "replies": {**record["replies"],
                                    f"challenger/{name}": stored_alternatives(challenge, raw)}}
    added, rejected = check_alternatives(challenge.get("alternatives", []), evidence, raw)
    record = {**record, "quotes_rejected": rejected}
    shared = single_note(added)
    if shared is not None:
        return _end(record, "single_note", f"{shared} states the fact of every group")
    if record["needs"]:
        return record
    return {**record, "status": "kept", "added_challenger": [s["note"] for g in added for s in g],
            "evidence": [group + [s["note"] for s in more]
                         for group, more in zip(evidence, added, strict=True)],
            "spans": [mine + more for mine, more in zip(spans, added, strict=True)]}
