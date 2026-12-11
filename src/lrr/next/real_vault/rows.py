"""Per-question overlap rows and per-slot protocol rows, the raw rows behind the
overlap and protocol tables.

Overlap is measured the same way on the real questions and on the 160 answerable
synthetic vault-S questions, so the two sets can be set side by side (never
differenced: they hold different questions). Protocol rows come from the committed
log and question files, so the funnel can be rebuilt without the model sessions.
"""

from __future__ import annotations

from lrr.corpus import count_tokens, load_documents, load_questions
from lrr.next.real_vault.questions import (
    content_terms,
    excess_overlap,
    names_title,
    shared_run,
    term_overlap,
)
from lrr.next.real_vault.settings import INDEX_PREFIX


def overlap_row(set_name: str, question: dict, docs: dict[str, str], tokens: dict[str, int],
                titles: set[str], span_texts: list[str] | None) -> dict:
    text = question["question"]
    notes = list(dict.fromkeys(n for group in question["evidence"] for n in group))
    measured = excess_overlap(text, question["evidence"], docs, tokens)
    return {"set": set_name, "id": question["id"], "type": question["type"],
            "family": question.get("family") or question["type"],
            "terms": len(content_terms(text)), "overlap": measured["overlap"],
            "baseline": measured["baseline"], "excess_overlap": measured["excess_overlap"],
            "span_overlap": term_overlap(text, span_texts) if span_texts else None,
            "names_title": float(any(names_title(text, note) for note in notes)),
            "max_shared_run": max(shared_run(text, docs[note], titles) for note in notes)}


def real_overlap_rows(set_name: str, questions: list[dict], raw: dict[str, str]) -> list[dict]:
    """Overlap of the real questions against their notes as files; span_overlap uses
    the writer's span of each group (none for backlink questions)."""
    tokens = {note: count_tokens(text) for note, text in raw.items()}
    titles = set(raw)
    rows = []
    for q in questions:
        spans = ([raw[g[0]["note"]][g[0]["start"]:g[0]["end"]] for g in q["spans"]]
                 if q["spans"] else None)
        rows.append(overlap_row(set_name, q, raw, tokens, titles, spans))
    return rows


def synthetic_overlap_rows(corpus: str = "vault-S") -> list[dict]:
    """The same measures on the answerable synthetic questions; family is the type."""
    docs = load_documents(corpus)
    tokens = {note: count_tokens(text) for note, text in docs.items()}
    return [overlap_row(corpus, q, docs, tokens, set(docs), None)
            for q in load_questions(corpus) if q["evidence"]]


def _models(question: dict) -> tuple[list[str], list[str]]:
    checked = question["checked_by"]
    checkers = sorted({v for k, v in checked.items() if k != "vendor" and v})
    vendors = sorted({question["written_by"].get("vendor"), checked.get("vendor")} - {None})
    return checkers, vendors


def protocol_rows(log: list[dict], files: dict[str, list[dict]]) -> list[dict]:
    """One row per slot outcome and per adjudication from the log, and one per
    question of each version file."""
    subtype_of = {q["id"]: q["subtype"] for qs in files.values() for q in qs}
    rows = []
    for record in log:
        if record.get("record") == "adjudication":
            rows.append({"record": "adjudication", "id": record["id"],
                         "subtype": subtype_of.get(record["id"]),
                         "added_pooled": len(record["added_pooled"]),
                         "quotes_rejected": record["quotes_rejected"],
                         "left_out_single_note": record["left_out_single_note"]})
            continue
        rows.append({"record": "slot", "slot": record["slot"], "type": record["type"],
                     "subtype": record["subtype"], "status": record["status"],
                     "category": record["category"], "replaces": record["replaces"],
                     "writer_attempts": record["writer_attempts"],
                     "spans_rejected": record["spans_rejected"],
                     "quotes_rejected": record["quotes_rejected"],
                     "comparers": record["comparers"],
                     "added_challenger": len(record.get("added_challenger", []))})
    for version, questions in files.items():
        for q in questions:
            checkers, vendors = _models(q)
            linkers = [n for group in q["evidence"] for n in group] if q["spans"] is None else []
            rows.append({"record": "question", "version": version, "id": q["id"],
                         "type": q["type"], "subtype": q["subtype"],
                         "answer_in_code": q["answer_in_code"],
                         "index_linkers": sum(n.startswith(INDEX_PREFIX) for n in linkers),
                         "linkers": len(linkers), "added_pooled": len(q["added"]["pooled"]),
                         "writer_model": q["written_by"]["model"],
                         "checker_models": " ".join(checkers), "vendors": " ".join(vendors)})
    return rows
