"""Read a vault from disk the way a retrieval system would: Markdown files only.

Nothing here touches the generator's internal state. Links, backlinks and tags
are recovered from the text, as Obsidian does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)


@dataclass
class VaultNote:
    title: str
    path: str
    text: str  # the whole file, frontmatter included
    body: str
    frontmatter: dict
    links: list[str] = field(default_factory=list)  # targets, in order, duplicates removed
    aliases: dict[str, str] = field(default_factory=dict)  # alias text -> target

    @property
    def type(self) -> str:
        return str(self.frontmatter.get("type", ""))

    @property
    def tags(self) -> list[str]:
        return [str(t) for t in self.frontmatter.get("tags", [])]


@dataclass
class Vault:
    root: Path
    notes: dict[str, VaultNote]
    backlinks: dict[str, list[str]]

    def neighbours(self, title: str, backlinks: bool = True) -> list[str]:
        out = list(self.notes[title].links)
        if backlinks:
            out += [b for b in self.backlinks.get(title, []) if b not in out]
        return out


def parse_note(path: Path, root: Path) -> VaultNote:
    text = path.read_text(encoding="utf-8")
    match = FRONT.match(text)
    front = yaml.safe_load(match.group(1)) if match else {}
    body = text[match.end():] if match else text
    links: list[str] = []
    aliases: dict[str, str] = {}
    for target, alias in WIKILINK.findall(text):
        target = target.strip()
        if target not in links:
            links.append(target)
        if alias:
            aliases[alias.strip()] = target
    return VaultNote(path.stem, str(path.relative_to(root)), text, body, front or {}, links,
                     aliases)


def load_vault(root: Path) -> Vault:
    notes = {p.stem: parse_note(p, root) for p in sorted(root.rglob("*.md"))}
    backlinks: dict[str, list[str]] = {}
    for note in notes.values():
        note.links = [t for t in note.links if t in notes and t != note.title]
        for target in note.links:
            backlinks.setdefault(target, []).append(note.title)
    return Vault(root, notes, backlinks)
