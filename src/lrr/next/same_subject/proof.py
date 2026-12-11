"""Programmatic proof that a variant changes no question's answer or evidence.

`prove` reads the variant from disk and checks it against the plan built in memory
(`build.Built`), one row per check. A variant with any failed check gets no retrieval
rows. Family "mention" gets checks 1, 2 and 4 to 11; family "same" 1 and 3 to 11.
Checks 7 and 8 (links) are in `proof_links.py`; 6 and 9 to 11 in `proof_text.py`.
"""

from __future__ import annotations

import bisect
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from lrr.next.same_subject.build import S_ROOT, Built, read_files
from lrr.next.same_subject.mentions import (
    TEMPLATE,
    aside_parts,
    assemble,
    mentioned,
    strip_mention,
)
from lrr.next.same_subject.pool import NEUTRAL
from lrr.next.same_subject.settings import ASIDE_DIGITS, ASIDE_FOLDER, CARRIERS
from lrr.vault.parse import FRONT

SHOWN = 5  # paths or titles a failed row names in its detail
ASIDE = re.compile(rf"Aside \d{{{ASIDE_DIGITS}}}")


@dataclass(frozen=True)
class Disk:
    """A variant as read from its folder, with what was added found in the text."""
    root: Path
    files: dict[str, str]  # path -> text
    s_files: dict[str, str]  # path -> text of data/vault/S
    added: dict[str, str | None]  # path of every note not in vault-S -> its mention

    def title(self, path: str) -> str:
        return Path(path).stem


def read_disk(root: Path, family: str) -> Disk:
    files = read_files(root)
    s_files = read_files(S_ROOT)
    added: dict[str, str | None] = {}
    for path, text in files.items():
        if path in s_files:
            continue
        if family == "same":
            added[path] = aside_parts(text)[1]
        else:
            added[path] = strip_mention(text, Path(path).stem)[1]
    return Disk(root, files, s_files, added)


def row(label: str, check: str, checked: int, failures: Sequence[str],
        note: str = "") -> dict:
    detail = "; ".join(failures[:SHOWN]) + (f" and {len(failures) - SHOWN} more"
                                            if len(failures) > SHOWN else "")
    return {"label": label, "check": check, "passed": not failures, "checked": checked,
            "failed": len(failures), "detail": detail or note}


def s_notes_identical(built: Built, disk: Disk) -> dict:
    """1: every file of data/vault/S is in the variant, byte for byte."""
    bad = [p for p, text in disk.s_files.items() if disk.files.get(p) != text]
    return row(built.variant.label, "s_notes_identical", len(disk.s_files), bad)


def distractors_restored(built: Built, disk: Disk, published_root: Path | None) -> dict:
    """2 (mention): the published vault of the size equals what `make` writes, and
    every other note without its inserted paragraph is that note."""
    bad: list[str] = []
    if published_root is not None:
        on_disk = read_files(published_root)
        if on_disk != built.published:
            bad.append(f"{published_root} differs from make()")
    expected = {p for p in built.published if p not in disk.s_files}
    if set(disk.added) != expected:
        bad.append(f"note paths differ: {len(set(disk.added) ^ expected)}")
    for path in sorted(set(disk.added) & expected):
        stripped, _ = strip_mention(disk.files[path], disk.title(path))
        if stripped != built.published[path]:
            bad.append(path)
    note = "" if published_root else "no published folder of this size; compared with make()"
    return row(built.variant.label, "distractors_restored", len(expected), bad, note)


def asides_closed(built: Built, disk: Disk) -> dict:
    """3 (same): every added note is an aside and holds only the fixed frontmatter, its
    heading, at most one mention, and neutral sentences five to a paragraph."""
    bad: list[str] = []
    pool = set(NEUTRAL)
    for path, mention in disk.added.items():
        title = disk.title(path)
        head, _, sentences = aside_parts(disk.files[path])
        fine = (path.startswith(f"{ASIDE_FOLDER}/") and ASIDE.fullmatch(title) is not None
                and head == f"# {title}" and set(sentences) <= pool
                and "\n## " not in disk.files[path]
                and assemble(title, mention, sentences) == disk.files[path])
        if not fine:
            bad.append(path)
    return row(built.variant.label, "asides_closed", len(disk.added), bad)


def one_mention(built: Built, disk: Disk) -> dict:
    """4: each carrier holds one mention sentence, of its planned project; no other
    added note holds one; mentions per project equal the plan."""
    bad: list[str] = []
    found: Counter[str] = Counter()
    for path, mention in disk.added.items():
        title = disk.title(path)
        count = len(TEMPLATE.findall(disk.files[path]))
        if mention is None:
            if count or title in built.mentions:
                bad.append(path)
            continue
        found[mentioned(mention)] += 1
        if count != 1 or built.mentions.get(title) != mentioned(mention):
            bad.append(path)
    planned = Counter({p: n for p, n in built.counts.items() if n})
    if found != planned:
        bad.append("mentions per project differ from the plan")
    return row(built.variant.label, "one_mention", len(disk.added), bad)


def _type_of(text: str) -> str:
    match = FRONT.match(text)
    return str((yaml.safe_load(match.group(1)) or {}).get("type", "")) if match else ""


def titles_in(texts: Mapping[str, str], titles: Iterable[str]) -> dict[str, Counter[str]]:
    """Word-bounded occurrences of each title in each text, scanned as one string."""
    keys = list(texts)
    starts, parts, at = [], [], 0
    for key in keys:
        starts.append(at)
        parts.append(texts[key])
        at += len(texts[key]) + 1
    joined = "\0".join(parts)
    found: dict[str, Counter[str]] = {key: Counter() for key in keys}
    for title in titles:
        pattern = re.compile(rf"(?<![\w-]){re.escape(title)}(?![\w-])")
        for match in pattern.finditer(joined):
            found[keys[bisect.bisect_right(starts, match.start()) - 1]][title] += 1
    return found


def carrier_rule(built: Built, disk: Disk) -> dict:
    """5: (mention) every carrier is of a carrier type of the variant; in every carrier
    and every aside the vault-S titles found are the one project, once."""
    v = built.variant
    bad: list[str] = []
    carrying = {p: m for p, m in disk.added.items() if m is not None}
    if v.family == "mention":
        types = CARRIERS[v.carriers]
        bad += [p for p in carrying if _type_of(disk.files[p]) not in types]
    scanned = disk.added if v.family == "same" else carrying
    found = titles_in({p: disk.files[p] for p in scanned},
                      [Path(p).stem for p in disk.s_files])
    for path, titles in found.items():
        mention = disk.added[path]
        expected = Counter({mentioned(mention): 1}) if mention is not None else Counter()
        if titles != expected:
            bad.append(path)
    return row(v.label, "carrier_rule", len(scanned), bad)


Check = Callable[[Built, Disk], dict]


def prove(built: Built, root: Path, published_root: Path | None) -> list[dict]:
    """Every check of the variant at `root`, one row each, in check order."""
    from lrr.next.same_subject import proof_links, proof_text

    disk = read_disk(root, built.variant.family)
    rows = [s_notes_identical(built, disk)]
    if built.variant.family == "mention":
        rows.append(distractors_restored(built, disk, published_root))
    else:
        rows.append(asides_closed(built, disk))
    rows += [one_mention(built, disk), carrier_rule(built, disk),
             proof_text.no_leak(built, disk), *proof_links.link_checks(built, disk),
             proof_text.questions_unchanged(built, disk), proof_text.titles_unique(built, disk),
             proof_text.df_as_planned(built, disk)]
    return rows
