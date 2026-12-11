"""Raw result files: append-only rows that a rerun resumes from, and a store that
keeps each distinct context text once, because the same chunks recur in every arm."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class ContextStore:
    """`put` returns a short id for a text and writes the text the first time it is seen."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.texts: dict[str, str] = {}
        if path.exists():
            for line in path.open(encoding="utf-8"):
                row = json.loads(line)
                self.texts[row["id"]] = row["text"]

    def put(self, text: str) -> str:
        key = hashlib.sha256(text.encode()).hexdigest()[:16]
        if key not in self.texts:
            self.texts[key] = text
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as out:
                out.write(json.dumps({"id": key, "text": text}, ensure_ascii=False) + "\n")
        return key

    def get(self, key: str) -> str:
        return self.texts[key]


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
