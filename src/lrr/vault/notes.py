"""Note and fact-registry types shared by the renderer and the question builder."""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass, field
from typing import Any

import yaml

FOLDERS = {
    "division": "divisions", "office": "offices", "team": "teams", "person": "people",
    "project": "projects", "component": "components", "incident": "incidents",
    "decision": "decisions", "meeting": "meetings", "vendor": "vendors", "log": "journal",
    "handbook": "handbooks", "review": "reviews",
}


def link(title: str, alias: str | None = None) -> str:
    return f"[[{title}|{alias}]]" if alias else f"[[{title}]]"


def long_date(d: dt.date) -> str:
    return f"{d.day} {d.strftime('%B %Y')}"


def euros(n: int) -> str:
    return f"€{n:,}"


@dataclass
class Fact:
    value: Any
    notes: list[str] = field(default_factory=list)


class Registry:
    """Which note states which fact. This is where ground-truth evidence comes from."""

    def __init__(self) -> None:
        self.facts: dict[tuple[str, str], Fact] = {}

    def add(self, subject: str, predicate: str, value: object, note: str) -> None:
        fact = self.facts.setdefault((subject, predicate), Fact(value))
        if fact.value != value:
            raise ValueError(f"conflicting values for {subject}.{predicate}")
        if note not in fact.notes:
            fact.notes.append(note)

    def get(self, subject: str, predicate: str) -> Fact:
        return self.facts[(subject, predicate)]

    def has(self, subject: str, predicate: str) -> bool:
        return (subject, predicate) in self.facts


@dataclass
class Note:
    title: str
    type: str
    division: int
    frontmatter: dict
    lines: list[str] = field(default_factory=list)

    @property
    def path(self) -> str:
        return f"{FOLDERS[self.type]}/{self.title}.md"

    def text(self) -> str:
        front = yaml.safe_dump(self.frontmatter, sort_keys=False, allow_unicode=True).strip()
        blocks: list[str] = []
        para: list[str] = []
        for line in self.lines:
            if line.startswith(("## ", "- ")) or not line:
                if para:
                    blocks.append(" ".join(para))
                    para = []
                if line:
                    blocks.append(line)
            else:
                para.append(line)
        if para:
            blocks.append(" ".join(para))
        body = ""
        for prev, block in zip([""] + blocks, blocks, strict=False):
            joiner = "\n" if prev.startswith("- ") and block.startswith("- ") else "\n\n"
            body += (joiner if body else "") + block
        return f"---\n{front}\n---\n\n# {self.title}\n\n{body}\n"


class Writer:
    """Builds one note and records every fact it states."""

    def __init__(self, registry: Registry, rng: random.Random, title: str, type_: str,
                 division: int) -> None:
        self.registry, self.rng = registry, rng
        self.note = Note(title, type_, division, {"type": type_})

    def front(self, key: str, value: object, subject: str | None = None,
              predicate: str | None = None, fact_value: object | None = None) -> None:
        self.note.frontmatter[key] = value
        if subject and predicate:
            self.registry.add(subject, predicate, value if fact_value is None else fact_value,
                              self.note.title)

    def say(self, variants: str | tuple[str, ...], *facts: tuple[str, str, object]) -> None:
        """Add one sentence (a random variant) and register the facts it states."""
        text = variants if isinstance(variants, str) else self.rng.choice(variants)
        self.note.lines.append(text)
        for subject, predicate, value in facts:
            self.registry.add(subject, predicate, value, self.note.title)

    def heading(self, text: str) -> None:
        self.note.lines.append(f"## {text}")

    def filler(self, pool: tuple[str, ...], count: int = 1) -> None:
        self.note.lines += self.rng.sample(pool, count)
