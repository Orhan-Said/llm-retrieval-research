"""Read the Tasks documentation as a vault, with the link rules a real vault needs.

`lrr.vault.parse.load_vault` was written for the synthetic vault: it reads links
inside code, takes `B\\` from a table link `[[B\\|bee]]`, and resolves names by exact
case. On this vault that leaves 36 (note, target) pairs unresolved. This module
blanks code first (keeping every character offset, so spans found here point into
the file), splits links the way Obsidian does, and resolves a name case-insensitively
by path, then file name, then frontmatter alias. It builds the same `Vault` and
`VaultNote` objects, so every retrieval method reads it unchanged. Note text is
third-party data: nothing in it is executed or followed.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import yaml

from lrr.next.real_vault.settings import EXCLUDED_FOLDERS, IMAGE_EXT
from lrr.vault.parse import FRONT, Vault, VaultNote

FENCE_OPEN = re.compile(r"(`{3,}|~{3,})(.*)")
LINK = re.compile(r"(!?)\[\[([^\[\]\n]*)\]\]")
BACKTICKS = re.compile(r"`+")
BLANK_LINE = re.compile(r"\n[ \t]*\n")
# The classes every link occurrence falls in, exactly one each.
EXCLUSIVE = ("by_name", "self", "by_alias", "file_embed", "same_note_heading",
             "unresolved", "ambiguous")


@dataclass(frozen=True)
class RawLink:
    embed: bool
    page: str
    heading: str | None
    display: str | None
    start: int
    end: int


class Resolution(NamedTuple):
    target: str | None
    how: str  # path, stem, alias, ambiguous or unresolved


@dataclass(frozen=True)
class RealVault:
    docs: dict[str, str]  # note id -> document text (the file, or its nocode form)
    vault: Vault
    left_out: list[tuple[str, str]]  # (path without .md, reason)
    link_counts: dict[str, int]
    raw: dict[str, str] = field(default_factory=dict)  # note id -> the file as it is
    files: int = 0
    # note id -> (target, start, end) of every resolved link to another note, in order
    link_spans: dict[str, list[tuple[str, int, int]]] = field(default_factory=dict)


def split_front(text: str) -> tuple[dict, str]:
    """Frontmatter as a dict and the body after it. Malformed YAML raises: a note
    whose frontmatter cannot be read is not silently treated as having none."""
    match = FRONT.match(text)
    if not match:
        return {}, text
    front = yaml.safe_load(match.group(1))
    return (front if isinstance(front, dict) else {}), text[match.end():]


def left_out(rel: str, front: dict) -> str | None:
    """Why a file is not a note, or None. `rel` is its path without `.md`."""
    top = rel.split("/")[0]
    if "/" in rel and top in EXCLUDED_FOLDERS:
        return f"excluded folder {top}"
    if front.get("publish") is False:
        return "publish: false"
    return None


def _code_lines(lines: list[str]) -> list[bool]:
    """Which lines belong to a fenced code block, fence lines included. A fence opens
    after any spaces, tabs and callout markers, so indented fences and fences inside
    callouts count, and closes on the same character repeated at least as often."""
    flags: list[bool] = []
    fence: str | None = None
    for line in lines:
        stripped = line.rstrip("\n").lstrip(" \t>")
        if fence is None:
            match = FENCE_OPEN.match(stripped)
            opens = match is not None and not (
                match.group(1)[0] == "`" and "`" in match.group(2))
            if match is not None and opens:
                fence = match.group(1)
            flags.append(opens)
            continue
        flags.append(True)
        run = len(stripped) - len(stripped.lstrip(fence[0]))
        if run >= len(fence) and not stripped[run:].strip():
            fence = None
    return flags


def _blank(chars: list[str], start: int, end: int) -> None:
    for i in range(start, end):
        if chars[i] != "\n":
            chars[i] = " "


def blank_code(text: str) -> str:
    """The text with fenced code and inline code spans turned into spaces, newlines
    kept, so it has the same length and every offset still points into the file.
    An inline span opened by N backticks closes at the next run of exactly N in the
    same paragraph (CommonMark), so double-backtick spans are handled."""
    chars = list(text)
    position = 0
    for line, in_code in zip(text.splitlines(keepends=True),
                             _code_lines(text.splitlines(keepends=True)), strict=True):
        if in_code:
            _blank(chars, position, position + len(line))
        position += len(line)
    fenced = "".join(chars)
    runs = [(m.start(), m.end()) for m in BACKTICKS.finditer(fenced)]
    k = 0
    while k < len(runs):
        start, end = runs[k]
        close = next((j for j in range(k + 1, len(runs))
                      if runs[j][1] - runs[j][0] == end - start), None)
        if close is None or BLANK_LINE.search(fenced, start, runs[close][0]):
            k += 1
            continue
        _blank(chars, start, runs[close][1])
        k = close + 1
    return "".join(chars)


def drop_fences(text: str) -> str:
    """The nocode reading: the content of every line of a fenced code block removed,
    its line break kept, so paragraphs around a block stay apart for the chunker
    (1,037 chunks, the smallest note 33 tokens, as the design measured)."""
    lines = text.splitlines(keepends=True)
    return "".join(line if not code else "\n" * line.endswith("\n")
                   for line, code in zip(lines, _code_lines(lines), strict=True))


def find_links(text: str) -> list[RawLink]:
    """Wiki links in text whose code is already blanked. `\\|` (a pipe escaped inside a
    table) splits page from display text like `|`; the heading after `#` is kept
    apart, because a link resolves by its page."""
    found = []
    for match in LINK.finditer(text):
        inner = match.group(2).replace("\\|", "|")
        target, has_display, display = inner.partition("|")
        page, _, heading = target.partition("#")
        found.append(RawLink(match.group(1) == "!", page.strip(), heading.strip() or None,
                             display.strip() if has_display else None,
                             match.start(), match.end()))
    return found


def _aliases(front: dict) -> list[str]:
    value = front.get("aliases") or []
    return [str(a) for a in ([value] if isinstance(value, str) else value)]


def make_resolver(paths: dict[str, str], fronts: dict[str, dict]
                  ) -> Callable[[str], Resolution]:
    """Resolve a link's page case-insensitively: the full path without `.md`, then the
    file name, then the full text of a frontmatter alias. A key that names two notes
    is ambiguous and stays unresolved."""
    tables: list[tuple[str, dict[str, set[str]]]] = []
    for how, keys in (("path", {i: [p] for i, p in paths.items()}),
                      ("stem", {i: [i] for i in paths}),
                      ("alias", {i: _aliases(fronts.get(i, {})) for i in paths})):
        table: dict[str, set[str]] = {}
        for note, names in keys.items():
            for name in names:
                table.setdefault(name.lower(), set()).add(note)
        tables.append((how, table))

    def resolve(page: str) -> Resolution:
        for how, table in tables:
            found = table.get(page.lower())
            if found and len(found) > 1:
                return Resolution(None, "ambiguous")
            if found:
                return Resolution(next(iter(found)), how)
        return Resolution(None, "unresolved")

    return resolve


def _is_file_embed(link: RawLink) -> bool:
    suffix = link.page.rsplit(".", 1)[-1].lower() if "." in link.page else ""
    return link.embed and suffix in IMAGE_EXT


def _read(root: Path) -> tuple[dict[str, tuple[str, str, dict, str]], list[tuple[str, str]],
                               int]:
    """note id -> (path, file text, frontmatter, body); what was left out; files seen."""
    kept: dict[str, tuple[str, str, dict, str]] = {}
    skipped: list[tuple[str, str]] = []
    seen: dict[str, str] = {}
    files = sorted(root.rglob("*.md"))
    for path in files:
        rel = path.relative_to(root).with_suffix("").as_posix()
        raw = path.read_text(encoding="utf-8")
        reason = left_out(rel, {})
        front, body = ({}, raw) if reason else split_front(raw)
        reason = reason or left_out(rel, front)
        if reason:
            skipped.append((rel, reason))
            continue
        key = path.stem.lower()
        if key in seen:
            raise ValueError(f"two notes share the name {key!r}: {seen[key]} and {rel}")
        seen[key] = rel
        kept[path.stem] = (rel, raw, front, body)
    return kept, skipped, len(files)


def load_real_vault(root: Path, text: Callable[[str], str] = lambda t: t) -> RealVault:
    """The notes under `root` as documents and as a `Vault`. `text` turns a file into
    its document text (`drop_fences` for the nocode condition); links always come
    from the file itself, so both readings share one graph."""
    kept, skipped, files = _read(root)
    resolve = make_resolver({i: rel for i, (rel, _, _, _) in kept.items()},
                            {i: front for i, (_, _, front, _) in kept.items()})
    counts: dict[str, int] = dict.fromkeys(
        (*EXCLUSIVE, "occurrences", "note_embeds", "display_occurrences", "self_heading"), 0)
    notes: dict[str, VaultNote] = {}
    spans: dict[str, list[tuple[str, int, int]]] = {}
    for note, (rel, raw, front, body) in kept.items():
        links: list[str] = []
        display: dict[str, str] = {}
        spans[note] = []
        for link in find_links(blank_code(raw)):
            counts["occurrences"] += 1
            counts["display_occurrences"] += link.display is not None
            if not link.page:
                counts["same_note_heading"] += 1
                continue
            if _is_file_embed(link):
                counts["file_embed"] += 1
                continue
            target, how = resolve(link.page)
            if target is None:
                counts[how] += 1
                continue
            counts["note_embeds"] += link.embed
            if target == note:
                counts["self"] += 1
                counts["self_heading"] += link.heading is not None
                continue
            counts["by_alias" if how == "alias" else "by_name"] += 1
            links += [] if target in links else [target]
            spans[note].append((target, link.start, link.end))
            if link.display:
                display[link.display] = target
        notes[note] = VaultNote(note, f"{rel}.md", text(raw), body, front, links, display)
    backlinks: dict[str, list[str]] = {}
    for note in notes.values():
        for target in note.links:
            backlinks.setdefault(target, []).append(note.title)
    return RealVault({i: n.text for i, n in notes.items()}, Vault(root, notes, backlinks),
                     skipped, counts, {i: raw for i, (_, raw, _, _) in kept.items()}, files,
                     spans)


def notes_sha(docs: dict[str, str]) -> str:
    """sha256 over the sorted (id, text) pairs: names the exact notes a row was run on."""
    digest = hashlib.sha256()
    for note in sorted(docs):
        digest.update(f"{note}\x1e{docs[note]}\x1f".encode())
    return digest.hexdigest()


def _git(checkout: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(checkout), *args], capture_output=True,
                          text=True, check=True).stdout.strip()


def check_checkout(checkout: Path, commit: str) -> str:
    """Stop unless the checkout exists, sits at the pinned commit and has no changed
    file under docs. Returns the commit."""
    if not (checkout / ".git").exists():
        raise SystemExit(f"{checkout} is absent: run scripts/fetch_next.sh to make the "
                         "pinned checkout of the Tasks docs")
    head = _git(checkout, "rev-parse", "HEAD")
    if head != commit:
        raise SystemExit(f"{checkout} is at {head}, not the pinned commit {commit}")
    changed = _git(checkout, "status", "--porcelain", "--", "docs")
    if changed:
        raise SystemExit(f"{checkout}: files under docs changed since {commit}:\n{changed}")
    return head
