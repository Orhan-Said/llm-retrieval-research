"""Corpora as plain documents, and the one chunker every method shares."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[2]
ENCODING = "o200k_base"
CORPORA = ("vault-S", "vault-L", "vault-XL", "musique")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str  # note title (vault) or paragraph id (MuSiQue)
    position: int
    text: str
    tokens: int


@lru_cache(maxsize=1)
def encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING)


def count_tokens(text: str) -> int:
    return len(encoder().encode(text))


def check_corpus(corpus: str) -> str:
    """Refuse a name that is not a corpus. A typo such as 'vault-S musique' once read
    an empty folder and produced a full results file with recall 0."""
    if corpus not in CORPORA:
        raise ValueError(f"unknown corpus {corpus!r}; known corpora: {', '.join(CORPORA)}")
    return corpus


def load_documents(corpus: str) -> dict[str, str]:
    """`vault-S`, `vault-L`, `vault-XL` or `musique`: document id -> full text."""
    check_corpus(corpus)
    if corpus.startswith("vault-"):
        root = ROOT / "data" / "vault" / corpus.removeprefix("vault-")
        docs = {p.stem: p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.md"))}
    else:
        path = ROOT / "data" / "musique" / "paragraphs.jsonl"
        docs = ({r["id"]: r["text"] for r in map(json.loads, path.open(encoding="utf-8"))}
                if path.exists() else {})
    if not docs:
        raise ValueError(f"no documents for corpus {corpus!r}: generate or download it first")
    return docs


def questions_path(corpus: str) -> Path:
    name = "vault" if check_corpus(corpus).startswith("vault-") else corpus
    return ROOT / "data" / "questions" / f"{name}.jsonl"


def questions_sha(corpus: str) -> str:
    """Hash of the question file, stored in every result row so that rows scored
    against different versions of the questions are never compared."""
    return hashlib.sha256(questions_path(corpus).read_bytes()).hexdigest()


def check_evidence(question: dict) -> None:
    """Evidence groups must be disjoint: nDCG credits a document to one group only,
    while recall lets it cover every group it is in, so an overlap would make the
    two metrics disagree."""
    seen: set[str] = set()
    for group in question["evidence"]:
        for doc in set(group):
            if doc in seen:
                raise ValueError(
                    f"{question['id']}: {doc!r} sits in more than one evidence group")
            seen.add(doc)


def load_questions(corpus: str) -> list[dict]:
    questions = [json.loads(line) for line in questions_path(corpus).open(encoding="utf-8")]
    for question in questions:
        check_evidence(question)
    return questions


def chunk_documents(docs: dict[str, str], size: int, overlap: int) -> list[Chunk]:
    """Token-bounded chunks that prefer to break at headings, paragraphs, then sentences."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING, chunk_size=size, chunk_overlap=overlap,
        separators=["\n## ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for doc, text in docs.items():
        for i, piece in enumerate(splitter.split_text(text)):
            chunks.append(Chunk(f"{doc}#{i}", doc, i, piece, count_tokens(piece)))
    return chunks
