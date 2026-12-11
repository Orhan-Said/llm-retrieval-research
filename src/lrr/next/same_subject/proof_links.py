"""Proof checks on the link graph: links unchanged (7) and backlink answers (8).

graph_expand and graph_ppr read the links that `lrr.vault.parse.load_vault` recovers
from the text, so the checks read them the same way. In text mode nothing added may
hold a link; in link mode a project gains exactly its carriers as backlinks.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from lrr.corpus import load_questions
from lrr.next.same_subject.build import S_ROOT, Built
from lrr.next.same_subject.proof import Disk, row
from lrr.vault.parse import Vault, load_vault


def link_diff(variant: Vault, small: Vault, mentions: Mapping[str, str], mode: str
              ) -> list[str]:
    """The vault-S notes whose links or backlinks differ from what the plan allows."""
    bad = []
    gained: dict[str, list[str]] = {}
    if mode == "link":
        for title, project in mentions.items():
            gained.setdefault(project, []).append(title)
    for title, note in small.notes.items():
        mine = variant.notes.get(title)
        if mine is None or mine.links != note.links:
            bad.append(f"{title} links")
            continue
        expected = [*small.backlinks.get(title, []), *gained.get(title, [])]
        have = variant.backlinks.get(title, [])
        if sorted(have) != sorted(expected):
            bad.append(f"{title} backlinks")
    return bad


def backlink_target(question: dict, titles: set[str]) -> str:
    """The note a backlink question names: the longest vault-S title in its text."""
    named = [t for t in titles
             if re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", question["question"])]
    if not named:
        raise ValueError(f"{question['id']}: names no note")
    return max(named, key=len)


def backlink_answer(vault: Vault, question: dict, titles: set[str]) -> set[str]:
    """The backlinks of the named note whose type is among the evidence notes' types."""
    kinds = {vault.notes[d].type for group in question["evidence"] for d in group}
    target = backlink_target(question, titles)
    return {b for b in vault.backlinks.get(target, []) if vault.notes[b].type in kinds}


def backlink_questions() -> list[dict]:
    return [q for q in load_questions("vault-S")
            if str(q.get("subtype", "")).startswith("backlink/")]


def link_checks(built: Built, disk: Disk) -> list[dict]:
    """7 and 8 for one variant."""
    label, mode = built.variant.label, built.variant.mode
    small = load_vault(S_ROOT)
    variant = load_vault(disk.root)
    bad = link_diff(variant, small, built.mentions, mode)
    if mode == "text":
        bad += [f"{p} holds a link" for p in disk.added
                if "[[" in (disk.files[p] if built.variant.family == "same"
                            else (disk.added[p] or ""))]
    titles = set(small.notes)
    asked = backlink_questions()
    wrong = [q["id"] for q in asked if backlink_answer(variant, q, titles) != set(q["answer"])]
    return [row(label, "links_unchanged", len(small.notes), bad),
            row(label, "backlink_answers", len(asked), wrong)]
