"""Build the public multi-hop slice from MuSiQue-Ans dev: `python -m lrr.musique`.

MuSiQue (Trivedi et al., TACL 2022) is CC BY 4.0. The official release is a
Google Drive archive; this reads a Hugging Face mirror pinned by commit and
checks the file hash, so the slice is the same on every machine.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from lrr.corpus import ROOT

REPO = "bdsaglam/musique"
REVISION = "22873a405dd809893b22ada0b499299fb612d2df"
FILE = "musique_ans_v1.0_dev.jsonl"
SHA256 = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
SEED = 20261209
PER_HOP = {2: 70, 3: 50, 4: 30}
# Quotation marks (straight, curly, LaTeX-style, guillemets, primes), hyphens and
# dashes, and whitespace. MuSiQue pools the same paragraph from several sources,
# typeset differently; without this a copy would count as a different document.
IGNORED = re.compile("[\"'`\u00b4\u2018-\u201f\u2032\u2033\u00ab\u00bb\u2039\u203a"
                     "\\-\u00ad\u2010-\u2015\u2212\\s]+")


def download() -> Path:
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{FILE}: unexpected sha256 {digest}")
    return path


def digest(title: str, text: str) -> str:
    """The same for paragraphs that differ only in quotation marks, dashes and spacing."""
    plain = IGNORED.sub("", title) + IGNORED.sub("", text)
    return hashlib.sha1(plain.encode()).hexdigest()[:8]


def doc_id(title: str, text: str) -> str:
    return f"{title} [{digest(title, text)}]"


def build(seed: int = SEED) -> dict:
    records = [json.loads(line) for line in download().open(encoding="utf-8")]
    rng = random.Random(seed)
    by_hop: dict[int, list[dict]] = {}
    for r in records:
        if r.get("answerable", True):
            by_hop.setdefault(len(r["question_decomposition"]), []).append(r)
    picked = [r for hop, n in PER_HOP.items()
              for r in rng.sample(sorted(by_hop[hop], key=lambda r: r["id"]), n)]
    paragraphs: dict[str, str] = {}
    first_id: dict[str, str] = {}  # digest -> id of the first copy seen, which is kept
    questions = []
    for i, r in enumerate(picked, start=1):
        ids = []
        for p in r["paragraphs"]:
            title, text = p["title"], p["paragraph_text"]
            key = first_id.setdefault(digest(title, text), doc_id(title, text))
            paragraphs.setdefault(key, f"# {title}\n\n{text}")
            ids.append(key)
        steps = r["question_decomposition"]
        questions.append({
            "id": f"MQ{i:03d}", "type": "multi-hop", "subtype": f"{len(steps)}hop",
            "question": r["question"], "answer": [r["answer"], *r.get("answer_aliases", [])],
            "answer_kind": "aliases", "reference": f"The answer is {r['answer']}.",
            "evidence": [[ids[s["paragraph_support_idx"]]] for s in steps],
            "division": -1, "sql_friendly": False, "path": [r["id"]],
        })
    out = ROOT / "data" / "musique"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paragraphs.jsonl").open("w", encoding="utf-8") as f:
        for key in sorted(paragraphs):
            f.write(json.dumps({"id": key, "text": paragraphs[key]}, ensure_ascii=False) + "\n")
    path = ROOT / "data" / "questions" / "musique.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    return {"source_records": len(records), "questions": len(questions),
            "paragraphs": len(paragraphs),
            "hops": {h: sum(q["subtype"] == f"{h}hop" for q in questions) for h in PER_HOP}}


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
