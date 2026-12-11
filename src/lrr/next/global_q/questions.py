"""Build, check and write the global question set of one vault size.

    python -m lrr.next.global_q.questions --corpus vault-S vault-L

Per size there are 24 questions: 18 about the corpus as a whole (14 aggregates `GC`,
4 themes `GT`) and 6 aggregates over one division (`GD`), in the fixed `RUN_ORDER`.
The truth comes from the world model (`facts.py`); the builder refuses to run when the
vault on disk is not the one that world renders, because the truth would then describe
other notes. The set is written to the follow-up's own raw folder
(`questions__<corpus>`); every answer row records `questions_sha`, the hash of the
question fields alone, so that rows scored against two versions are never mixed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random

from lrr.corpus import ROOT, check_evidence
from lrr.next.common import read_rows, run_base, write_rows
from lrr.next.global_q import facts
from lrr.next.global_q.settings import CORPORA, FAMILIES, RUN_ORDER, SEED, SLUG
from lrr.vault import build
from lrr.vault.world import build_world

KINDS = {"GC01": "number", "GC02": "number", "GC03": "number", "GC04": "number",
         "GC05": "number", "GC06": "number", "GC07": "list", "GC08": "list",
         "GC09": "ranking", "GC10": "entity", "GC11": "text", "GC12": "ranking",
         "GC13": "list", "GC14": "number", "GT01": "theme", "GT02": "theme", "GT03": "theme",
         "GT04": "theme", "GD01": "number", "GD02": "entity", "GD03": "list",
         "GD04": "number", "GD05": "number", "GD06": "entity"}
TIED = "If several are tied, name all of them."
TEXTS = {
    "GC01": "How many incident records are there in the notes?",
    "GC02": "How many incidents were rated SEV1?",
    "GC03": "How many incidents have a follow-up decision record?",
    "GC04": "How many components are tier 1?",
    "GC05": "How many projects have the status at-risk?",
    "GC06": "What is the total outage time, in minutes, over all incidents?",
    "GC07": "Which root causes were behind at least {t} incidents? Name each as the incident "
            "notes word it.",
    "GC08": f"Which detection method first noticed the most incidents? {TIED}",
    "GC09": "Rank the detection methods by how many incidents each first noticed, most first.",
    "GC10": f"Which option did decision records choose most often? {TIED}",
    "GC11": f"Which deciding argument do decision records give most often? {TIED}",
    "GC12": "Rank the programming languages by how many components are written in each, "
            "most first.",
    "GC13": "Which kinds of supply are provided by at least {t} vendors?",
    "GC14": "Of the decision records that weighed event sourcing against a CRUD data model, "
            "how many chose event sourcing?",
    "GT01": "What are the recurring causes of incidents here?",
    "GT02": "How do incidents usually come to light?",
    "GT03": "Which arguments most often decide architecture decisions?",
    "GT04": "Which technology choices does the organisation keep making?",
    "GD01": "How many SEV1 incidents hit components owned by the teams of the {div}?",
    "GD02": "Which incident on a component owned by a team of the {div} lasted longest?",
    "GD03": "Which detection method first noticed the most incidents on components owned by "
            f"the teams of the {{div}}? {TIED}",
    "GD04": "What is the combined annual contract value, in euros, of the vendors of the "
            "{div}?",
    "GD05": "What is the total outage time, in minutes, of incidents on components owned by "
            "the teams of the {div}?",
    "GD06": "Which project of the {div} has the largest approved budget?",
}
REFERENCES = {
    "GC01": "There are {a} incident records.", "GC02": "{a} incidents were rated SEV1.",
    "GC03": "{a} incidents have a follow-up decision record.",
    "GC04": "{a} components are tier 1.", "GC05": "{a} projects have the status at-risk.",
    "GC06": "The incidents lasted {a} minutes in total.",
    "GC07": "The root causes behind at least {t} incidents are: {a}.",
    "GC08": "The detection method that first noticed the most incidents: {a}.",
    "GC09": "From most to fewest incidents first noticed: {a}.",
    "GC10": "The option decision records chose most often: {a}.",
    "GC11": "The deciding argument given most often: {a}.",
    "GC12": "From most to fewest components: {a}.",
    "GC13": "The kinds of supply provided by at least {t} vendors are: {a}.",
    "GC14": "{a} of the decision records that weighed event sourcing against a CRUD data "
            "model chose event sourcing.",
    "GT01": "The recurring causes of incidents, each behind at least {t} incidents, are: {a}.",
    "GT02": "Incidents most often come to light through: {a}.",
    "GT03": "The arguments that most often decide architecture decisions are: {a}.",
    "GT04": "The technology choices the organisation keeps making are: {a}.",
    "GD01": "{a} SEV1 incidents hit components of the {div}.",
    "GD02": "{a} lasted longest of the {div}'s incidents.",
    "GD03": "On the {div}'s components, the most incidents were first noticed through: {a}.",
    "GD04": "The {div}'s vendors have a combined annual contract value of {a} euros.",
    "GD05": "Incidents on the {div}'s components lasted {a} minutes in total.",
    "GD06": "{a} has the largest approved budget of the {div}.",
}
DIVISION_KEYS = {"GD01": "sev1", "GD02": "longest", "GD03": "top_detection",
                 "GD04": "vendor_value", "GD05": "minutes", "GD06": "top_budget"}
STRUCTURAL = ("GC01",)  # nine incidents per division by construction (build_division)
LIST_KINDS = ("list", "theme")
# The fields a question is made of; questions_sha hashes these and nothing else.
QUESTION_FIELDS = ("id", "scope", "family", "type", "subtype", "kind", "answer_kind",
                   "question", "answer", "counts", "vocab", "threshold", "reference",
                   "evidence", "alt_evidence", "scope_notes", "division", "structural",
                   "all_vocab_f1")


def size_of(corpus: str) -> str:
    if corpus not in CORPORA:
        raise ValueError(f"{corpus!r}: this follow-up runs on {', '.join(CORPORA)}")
    return corpus.removeprefix("vault-")


def division_picks(seed: int = SEED) -> list[int]:
    """The division of each GD question: drawn once among the five divisions that every
    size has, so the truth is the same at both sizes."""
    rng = random.Random(f"{seed}:GD")
    return [rng.randrange(build.SIZES["S"]) for _ in DIVISION_KEYS]


def _row(qid: str, truth: dict, division: int | None, div_name: str = "") -> dict:
    kind = KINDS[qid]
    family = FAMILIES.get(qid, qid.lower())
    t = truth["threshold"]
    answer = truth["answer"]
    vocab = facts.VOCABS[truth["vocab"]] if truth["vocab"] else ()
    baseline = (facts.all_vocab_f1(len(answer), len(vocab))
                if kind in LIST_KINDS and vocab else None)
    return {"id": qid, "scope": "division" if division is not None else "corpus",
            "family": family, "type": "global", "subtype": family, "kind": kind,
            "answer_kind": kind,
            "question": TEXTS[qid].format(t=t, div=div_name),
            "answer": answer, "counts": truth["counts"], "vocab": truth["vocab"],
            "threshold": t,
            "reference": REFERENCES[qid].format(a="; ".join(answer), t=t, div=div_name),
            "evidence": truth["evidence"], "alt_evidence": truth["alt_evidence"],
            "scope_notes": truth["scope_notes"], "division": division,
            "structural": qid in STRUCTURAL, "all_vocab_f1": baseline}


def build_global(size: str) -> list[dict]:
    """The 24 questions of one size, in RUN_ORDER, with their truths."""
    world = build_world(SEED, build.SIZES[size])
    rows = {qid: _row(qid, truth, None) for qid, truth in facts.corpus_facts(world).items()}
    for qid, pick in zip(DIVISION_KEYS, division_picks(), strict=True):
        truth = facts.division_facts(world[pick])[DIVISION_KEYS[qid]]
        rows[qid] = _row(qid, truth, pick, world[pick].name)
    ordered = [rows[qid] for qid in RUN_ORDER]
    for q in ordered:
        if not q["evidence"]:
            raise ValueError(f"{q['id']} on vault-{size}: no evidence note")
        check_evidence(q)
    return ordered


def questions_sha(rows: list[dict]) -> str:
    """sha256 of the question fields, serialised with sorted keys."""
    plain = [{key: row[key] for key in QUESTION_FIELDS} for row in rows]
    return hashlib.sha256(json.dumps(plain, sort_keys=True).encode()).hexdigest()


def vault_digest(size: str) -> str:
    """The digest `lrr.vault.build.write` would write for this size, without writing."""
    _, notes, _ = build.make(size)
    digest = hashlib.sha256()
    for note in sorted(notes, key=lambda n: n.path):
        digest.update(note.path.encode() + b"\0" + note.text().encode())
    return digest.hexdigest()


def manifest_sha(size: str) -> str:
    path = ROOT / "data" / "vault" / size / "MANIFEST.json"
    return json.loads(path.read_text(encoding="utf-8"))["sha256"]


def require_vault(size: str) -> str:
    """The MANIFEST sha256 of the vault on disk, when it is the vault the world model
    renders; a ValueError otherwise."""
    on_disk, rendered = manifest_sha(size), vault_digest(size)
    if on_disk != rendered:
        raise ValueError(f"data/vault/{size}/MANIFEST.json has sha256 {on_disk[:12]}, but "
                         f"the world model renders {rendered[:12]}: regenerate the vault")
    return on_disk


def name_of(corpus: str) -> str:
    return f"questions__{corpus}"


def load(corpus: str) -> list[dict]:
    """The written question set of a corpus, in RUN_ORDER; refuses an absent set."""
    rows = read_rows(SLUG, name_of(corpus))
    if not rows:
        raise FileNotFoundError(f"no questions for {corpus}: run "
                                "python -m lrr.next.global_q.questions first")
    return rows


def write(corpus: str) -> list[dict]:
    size = size_of(corpus)
    sha = require_vault(size)
    base = run_base(corpus=corpus, vault_sha=sha)
    rows = [q | base for q in build_global(size)]
    write_rows(SLUG, name_of(corpus), rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", nargs="+", default=list(CORPORA), choices=CORPORA)
    args = parser.parse_args()
    for corpus in args.corpus:
        rows = write(corpus)
        corpus_rows = [q for q in rows if q["scope"] == "corpus"]
        print(f"questions {corpus}: {len(rows)} written, {len(corpus_rows)} corpus-wide in "
              f"{len({q['family'] for q in corpus_rows})} families, "
              f"sha {questions_sha(rows)[:12]}", flush=True)


if __name__ == "__main__":
    main()
