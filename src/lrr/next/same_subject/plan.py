"""Which notes carry a mention, of which project, and how many mentions each project gets.

Each project keeps its small-vault share of chunks: with C the chunk count of the
vault before any mention, project p gets d x df_S(p) x (C / 430 - 1) mentions at
density d. Counts are rounded by largest remainder. One seeded pass gives every
carrier position a project (counts of the "every eligible note" plan) and a priority;
a density keeps each project's positions of highest priority, so a note that carries
a mention at d = 0.25 carries the same mention at every larger density.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path

import yaml

from lrr.corpus import chunk_documents
from lrr.next.same_subject.settings import CARRIERS, CHUNK, S_CHUNKS, S_DIVISIONS, TEMPLATES
from lrr.next.same_subject.stems import chunk_df
from lrr.vault.notes import Note
from lrr.vault.parse import FRONT

PROJECT = "Project "


def distractors(notes: Sequence[Note]) -> list[Note]:
    """Notes of the divisions no question is about, in make order."""
    return [n for n in notes if n.division >= S_DIVISIONS]


def carriers(notes: Sequence[Note], kind: str) -> list[Note]:
    """Distractor notes of the types a variant may insert a mention into."""
    types = CARRIERS[kind]
    return [n for n in distractors(notes) if n.type in types]


def read_notes(root: Path) -> dict[str, str]:
    """Title (file stem) to text of every note under a vault folder."""
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.md"))}


def codeword(project: str) -> str:
    return project.removeprefix(PROJECT)


def project_titles(texts: Mapping[str, str]) -> list[str]:
    """Titles of the project notes among these notes, sorted."""
    out = []
    for title, text in texts.items():
        match = FRONT.match(text)
        front = yaml.safe_load(match.group(1)) if match else {}
        if (front or {}).get("type") == "project":
            out.append(title)
    return sorted(out)


def project_df(root: Path) -> dict[str, int]:
    """Chunk df of each project's codeword in the vault at `root` (data/vault/S)."""
    texts = read_notes(root)
    chunks = chunk_documents(texts, *CHUNK)
    titles = project_titles(texts)
    found = chunk_df(chunks, [codeword(t) for t in titles])
    return {title: found[codeword(title)] for title in titles}


def factor(chunks: int) -> Fraction:
    """C / 430 - 1: how many more chunks than vault-S a vault holds, per vault-S chunk."""
    return Fraction(chunks, S_CHUNKS) - 1


def largest_remainder(exact: Mapping[str, Fraction]) -> dict[str, int]:
    """Integers that sum to floor(sum + 1/2): each gets its floor, and the units left go
    to the largest fractional parts, ties broken by name."""
    total = math.floor(sum(exact.values(), Fraction(0)) + Fraction(1, 2))
    counts = {key: math.floor(value) for key, value in exact.items()}
    left = total - sum(counts.values())
    order = sorted(exact, key=lambda key: (-(exact[key] - counts[key]), key))
    for key in order[:left]:
        counts[key] += 1
    return counts


def mention_counts(df: Mapping[str, int], factor_: Fraction, density: Fraction | None,
                   available: int) -> dict[str, int]:
    """Mentions per project. With `density` None every one of the `available` positions
    carries one, split in proportion to df. More mentions than positions is refused."""
    if density is None:
        whole = sum(df.values())
        exact = {p: Fraction(available * n, whole) for p, n in df.items()}
    else:
        exact = {p: density * n * factor_ for p, n in df.items()}
    counts = largest_remainder(exact)
    if sum(counts.values()) > available:
        raise ValueError(f"{sum(counts.values())} mentions planned but only {available} "
                         "carrier positions")
    return counts


def assign(positions: Sequence[str], df: Mapping[str, int], rng_assign: random.Random,
           rng_priority: random.Random) -> list[tuple[str, str, int]]:
    """(title, project, priority) for every position. Projects come in the counts of the
    every-position plan, shuffled over the positions; priority 0 is kept first."""
    counts = mention_counts(df, Fraction(0), None, len(positions))
    projects = [p for p in sorted(counts) for _ in range(counts[p])]
    rng_assign.shuffle(projects)
    priorities = rng_priority.sample(range(len(positions)), len(positions))
    return list(zip(positions, projects, priorities, strict=True))


def select(assigned: Sequence[tuple[str, str, int]], counts: Mapping[str, int]
           ) -> dict[str, str]:
    """Title to project: each project's `counts[p]` positions of highest priority."""
    by_project: dict[str, list[tuple[int, str]]] = {}
    for title, project, priority in assigned:
        by_project.setdefault(project, []).append((priority, title))
    chosen: dict[str, str] = {}
    for project, wanted in sorted(counts.items()):
        have = sorted(by_project.get(project, []))
        if wanted > len(have):
            raise ValueError(f"{project}: {wanted} mentions planned but only {len(have)} "
                             "positions assigned to it")
        chosen |= {title: project for _, title in have[:wanted]}
    return chosen


def template_choice(positions: Sequence[str], rng: random.Random) -> dict[str, int]:
    """The template of each position, drawn once so every density and mode shares it."""
    return {title: rng.randrange(len(TEMPLATES)) for title in positions}
