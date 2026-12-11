"""Build the question files from the protocol log and the adjudications.

v1 holds the kept slots after the model checks. v2 (primary) adds the notes that
pooled adjudication found to state a group's fact. If one pooled note alone states
every group of a two-group question, one note answers it, so v2 leaves it out and
2k keeps it with its original groups, as a further line. Every question records the
model names passed to `assemble` for each role (`--model ROLE=NAME`) and their vendor.
"""

from __future__ import annotations

import json
from pathlib import Path

from lrr.next.real_vault.checks import check_alternatives, single_note
from lrr.next.real_vault.decide import _stored_quote
from lrr.next.real_vault.draw import sources
from lrr.next.real_vault.notes import RealVault, blank_code
from lrr.next.real_vault.protocol import reader, write_json
from lrr.next.real_vault.questions import check_question, load_real_questions, question_path
from lrr.next.real_vault.settings import BACKLINK, DRAW_SEED, LOG_FILE, TWO_GROUP

ROLES = ("writer", "answerer", "necessity", "comparer", "challenger", "adjudicator")


def parse_models(pairs: list[str]) -> dict[str, str]:
    models = {}
    for pair in pairs:
        role, sep, name = pair.partition("=")
        if not sep or role not in ROLES or not name:
            raise SystemExit(f"--model {pair!r}: give ROLE=NAME with ROLE one of {ROLES}")
        models[role] = name
    return models


def in_code(spans: list[list[dict]] | None, raw: dict[str, str]) -> bool:
    """True when every writer span lies inside code that the parser blanks."""
    if not spans:
        return False
    firsts = [group[0] for group in spans]
    return all(not blank_code(raw[s["note"]])[s["start"]:s["end"]].strip() for s in firsts)


def _model(models: dict[str, str], role: str, used: bool) -> str | None:
    if not used:
        return None
    if role not in models:
        raise SystemExit(f"the {role} role was used: pass --model {role}=NAME")
    return models[role]


def question_v1(record: dict, raw: dict[str, str], models: dict[str, str], vendor: str) -> dict:
    subtype, notes = record["subtype"], record["notes"]
    backlink = subtype == BACKLINK
    accepted = record["accepted"]
    question = {
        "id": f"T{record['slot'] + 1:02d}", "type": record["type"], "subtype": subtype,
        "family": record["family"], "question": accepted["question"],
        "answer": sorted(record["linkers"]) if backlink else [accepted["answer"]],
        "answer_ids": sorted(record["linkers"]) if backlink else None,
        "answer_kind": "list" if backlink else "text", "reference": accepted["reference"],
        "evidence": record["evidence"], "spans": record["spans"],
        "source_notes": sources(subtype, notes),
        "draw": {"seed": DRAW_SEED, "slot": record["slot"], "candidate": record["candidate"],
                 "skipped_before": record["skipped_before"]},
        "link": {"from": notes[0], "to": notes[1]} if subtype == "link/hop" else None,
        "answer_in_code": in_code(record["spans"], raw),
        "added": {"challenger": record.get("added_challenger", []), "pooled": []},
        "written_by": {"kind": "model", "role": "writer", "model": models["writer"],
                       "writer": record["writer"], "vendor": vendor},
        "checked_by": {"answerer": _model(models, "answerer", not backlink),
                       "necessity": _model(models, "necessity", subtype in TWO_GROUP),
                       "challenger": _model(models, "challenger", not backlink),
                       "comparer": _model(models, "comparer", record["comparers"] > 0),
                       "adjudicator": None, "vendor": vendor},
        "version": "1"}
    check_question(question)
    return question


def _write_questions(path: Path, questions: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions),
                    encoding="utf-8")


def assemble_v1(rv: RealVault, work: Path, out: Path, models: dict[str, str], vendor: str,
                partial: bool) -> list[dict]:
    lines = (work / "log.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    waiting = [r["slot"] for r in records if r["status"] == "waiting"]
    if waiting and not partial:
        raise SystemExit(f"slots still waiting for replies: {waiting}; run `check` first")
    _model(models, "writer", True)
    kept = [question_v1(r, rv.raw, models, vendor)
            for r in sorted(records, key=lambda r: r["slot"]) if r["status"] == "kept"]
    _write_questions(question_path("1", out), kept)
    (out / LOG_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"assemble v1: {len(kept)} questions kept of {len(records)} slots, "
          f"{len(waiting)} waiting, {question_path('1', out)}", flush=True)
    return kept


def _adjudicated(q: dict, reply: dict, shown: list[str], raw: dict[str, str]
                 ) -> tuple[list[list[dict]], int, dict]:
    """Verified pooled additions per group, the claims dropped, and the log record."""
    claims, foreign = [], 0
    for judgement in reply.get("judgements", []) if isinstance(reply, dict) else []:
        note = str(judgement.get("note")) if isinstance(judgement, dict) else ""
        for claim in judgement.get("groups", []) if note in shown else []:
            claims.append({**claim, "note": note} if isinstance(claim, dict) else {})
        foreign += note not in shown
    added, rejected = check_alternatives(claims, q["evidence"], raw)
    stored = {"judgements": [_stored_quote(c, raw) for c in claims]}
    return added, rejected + foreign, stored


def assemble_v2(rv: RealVault, work: Path, out: Path, models: dict[str, str], vendor: str,
                partial: bool) -> list[dict]:
    shown = json.loads((work / "pool" / "shown.json").read_text(encoding="utf-8"))
    read = reader(work)
    kept, left, log, missing = [], [], [], []
    for q in load_real_questions("1", out):
        if q["subtype"] != BACKLINK and q["id"] not in shown:
            # v1 was assembled again after `pool`: this question was never adjudicated.
            raise SystemExit(f"{q['id']}: not in pool/shown.json; run `run v1-trial` and "
                             "`pool` again on this v1 file")
        notes = shown.get(q["id"], [])
        reply = read("adjudicator", q["id"]) if notes else None
        if notes and reply is None:
            missing.append(q["id"])
        if reply is None:
            kept.append({**q, "version": "2"})
            continue
        added, rejected, stored = _adjudicated(q, reply, notes, rv.raw)
        shared = single_note(added)
        log.append({"record": "adjudication", "id": q["id"], "shown": notes,
                    "added_pooled": [s["note"] for g in added for s in g],
                    "quotes_rejected": rejected, "left_out_single_note": shared is not None,
                    "reply": stored})
        if shared is not None:
            left.append(q)
            continue
        checked = {**q["checked_by"], "adjudicator": _model(models, "adjudicator", True)}
        kept.append({**q, "version": "2", "checked_by": checked,
                     "evidence": [g + [s["note"] for s in more]
                                  for g, more in zip(q["evidence"], added, strict=True)],
                     "spans": [g + more for g, more in zip(q["spans"], added, strict=True)],
                     "added": {**q["added"], "pooled": [s["note"] for g in added for s in g]}})
    if missing and not partial:
        raise SystemExit(f"adjudications missing for {missing}; run `pool` and the agents")
    for q in kept:
        check_question(q)
    _write_questions(question_path("2", out), kept)
    extra = question_path("2k", out)
    if left:
        _write_questions(extra, sorted([{**q, "version": "2k"} for q in kept + left],
                                       key=lambda q: q["id"]))
    else:
        extra.unlink(missing_ok=True)
    slot_lines = [line for line in (work / "log.jsonl").read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    (out / LOG_FILE).write_text("\n".join(slot_lines + [json.dumps(r, ensure_ascii=False)
                                                        for r in log]) + "\n", encoding="utf-8")
    write_json(work / "pool" / "adjudication.json", log)
    print(f"assemble v2: {len(kept)} questions, {len(left)} left out (2k), "
          f"{sum(len(r['added_pooled']) for r in log)} pooled notes added, "
          f"{len(missing)} adjudications missing", flush=True)
    return kept


def assemble_stage(rv: RealVault, work: Path, out: Path, version: str, models: dict[str, str],
                   vendor: str, partial: bool) -> list[dict]:
    if version == "1":
        return assemble_v1(rv, work, out, models, vendor, partial)
    return assemble_v2(rv, work, out, models, vendor, partial)
