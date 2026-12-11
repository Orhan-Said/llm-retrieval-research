"""Build one variant vault in memory and write it to its own folder.

    python -m lrr.next.same_subject.build --only vault-mention-text-L --vault-root DIR

Every variant holds the 395 vault-S notes unchanged. Family "mention" is the vault of
its size from `lrr.vault.build` with one sentence inserted into chosen notes of other
divisions; family "same" replaces every note of the other divisions with an aside of
at least the same length. Variants are written under data/cache/next/same_subject/
(ignored by git) unless a trial names another folder; the published vaults under
data/vault are read and hashed before and after, and never written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import tiktoken

from lrr.corpus import ROOT, chunk_documents, count_tokens
from lrr.next.same_subject import plan
from lrr.next.same_subject.mentions import aside_text, aside_title, insert_after_title, render
from lrr.next.same_subject.pool import NEUTRAL
from lrr.next.same_subject.settings import (
    ASIDE_FOLDER,
    BY_LABEL,
    CHUNK,
    DIVISIONS,
    S_DIVISIONS,
    SEED,
    SLUG,
    Variant,
    density_label,
    salt,
)
from lrr.vault.notes import Note, Registry
from lrr.vault.render import render_division
from lrr.vault.world import build_world

VAULTS = ROOT / "data" / "cache" / "next" / SLUG / "vaults"  # the full run's folder
PUBLISHED_VAULTS = ROOT / "data" / "vault"
S_ROOT = PUBLISHED_VAULTS / "S"
# A build writes into "<folder>.partial", marked with BUILDING until it is complete,
# and renames it at the end, so that a stopped build can be resumed by building again.
PARTIAL = ".partial"
BUILDING = "BUILDING"


@dataclass(frozen=True)
class Built:
    """A variant in memory: its files and the plan the proof checks them against."""
    variant: Variant
    files: dict[str, str]  # path relative to the vault folder -> text
    mentions: dict[str, str]  # title of the note that carries a mention -> project
    templates: dict[str, int]  # carrier title -> template
    position_types: dict[str, str]  # carrier title -> type of the note at that position
    counts: dict[str, int]  # planned mentions per project
    df_s: dict[str, int]  # vault-S chunk df per project
    base_chunks: int  # chunk count before any mention, C of the plan
    published: dict[str, str]  # path -> text of the unchanged vault of this size
    s_paths: frozenset[str]  # paths of the vault-S notes


def source_notes(size: str) -> list[Note]:
    """The notes of a size as `lrr.vault.build.make` writes them; T uses its own
    division count, so S is a prefix of every size."""
    world = build_world(SEED, DIVISIONS[size])
    registry = Registry()
    return [n for div in world for n in render_division(div, registry, SEED)]


def _chunk_count(texts: Mapping[str, str]) -> int:
    return len(chunk_documents(dict(texts), *CHUNK))


def _rng(variant: Variant, carriers: str, purpose: str) -> random.Random:
    return random.Random(salt(variant.size, carriers, variant.seed, purpose))


def _placement(variant: Variant, carriers: str, positions: list[str], df: Mapping[str, int],
               base_chunks: int) -> tuple[dict[str, int], dict[str, str], dict[str, int]]:
    counts = plan.mention_counts(df, plan.factor(base_chunks), variant.density, len(positions))
    assigned = plan.assign(positions, df, _rng(variant, carriers, "assign"),
                           _rng(variant, carriers, "priority"))
    chosen = plan.select(assigned, counts)
    templates = plan.template_choice(positions, _rng(variant, carriers, "template"))
    return counts, chosen, {t: templates[t] for t in chosen}


def _mention_files(variant: Variant, notes: list[Note], df: Mapping[str, int]) -> Built:
    published = {n.path: n.text() for n in notes}
    base_chunks = _chunk_count({n.title: published[n.path] for n in notes})
    positions = [n.title for n in plan.carriers(notes, variant.carriers)]
    counts, chosen, templates = _placement(variant, variant.carriers, positions, df,
                                           base_chunks)
    files = {n.path: (insert_after_title(published[n.path], n.title,
                                         render(chosen[n.title], variant.mode,
                                                templates[n.title]))
                      if n.title in chosen else published[n.path]) for n in notes}
    types = {n.title: n.type for n in notes if n.title in chosen}
    return Built(variant, files, chosen, templates, types, counts, dict(df), base_chunks,
                 published, _s_of(notes))


def _aside(variant: Variant, number: int, target: int, project: str | None,
           template: int | None) -> str:
    rng = random.Random(salt(variant.size, "eligible", variant.seed, f"aside:{number}"))
    if project is None or template is None:
        return aside_text(aside_title(number), None, target, NEUTRAL, rng)
    return aside_text(aside_title(number), render(project, variant.mode, template), target,
                      NEUTRAL, rng, sizing=render(project, "text", template))


def _same_files(variant: Variant, notes: list[Note], df: Mapping[str, int]) -> Built:
    others = plan.distractors(notes)
    s_notes = notes[:len(notes) - len(others)]
    number = {n.title: i for i, n in enumerate(others, start=1)}
    targets = {n.title: count_tokens(n.text()) for n in others}
    plain = {aside_title(number[n.title]): _aside(variant, number[n.title], targets[n.title],
                                                  None, None) for n in others}
    s_texts = {n.title: n.text() for n in s_notes}
    base_chunks = _chunk_count({**s_texts, **plain})
    positions = [n.title for n in plan.carriers(notes, "eligible")]
    counts, chosen, templates = _placement(variant, "eligible", positions, df, base_chunks)
    asides = dict(plain)
    for title, project in chosen.items():
        asides[aside_title(number[title])] = _aside(variant, number[title], targets[title],
                                                    project, templates[title])
    files = {n.path: s_texts[n.title] for n in s_notes}
    files |= {f"{ASIDE_FOLDER}/{title}.md": text for title, text in asides.items()}
    by_type = {n.title: n.type for n in others}
    mentions = {aside_title(number[t]): p for t, p in chosen.items()}
    return Built(variant, files, mentions,
                 {aside_title(number[t]): templates[t] for t in chosen},
                 {aside_title(number[t]): by_type[t] for t in chosen}, counts, dict(df),
                 base_chunks, {n.path: n.text() for n in notes}, _s_of(notes))


def variant_files(variant: Variant, df: Mapping[str, int]) -> Built:
    """The whole variant in memory, from the seed alone."""
    notes = source_notes(variant.size)
    if variant.family == "mention":
        return _mention_files(variant, notes, df)
    if variant.family == "same":
        return _same_files(variant, notes, df)
    raise ValueError(f"{variant.label}: unknown family {variant.family!r}")


def digest(files: Mapping[str, str]) -> str:
    """The sha256 of `lrr.vault.build.write`: every path and text in path order."""
    sha = hashlib.sha256()
    for path in sorted(files):
        sha.update(path.encode() + b"\0" + files[path].encode())
    return sha.hexdigest()


def read_files(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(root.rglob("*.md"))}


def manifest_of(built: Built) -> dict:
    """What a vault's MANIFEST.json and its row in vaults.jsonl say about it."""
    v = built.variant
    enc = tiktoken.get_encoding("o200k_base")
    return {"label": v.label, "family": v.family, "carriers": v.carriers, "mode": v.mode,
            "size": v.size, "density": density_label(v.density), "seed": v.seed,
            "vault_seed": SEED, "divisions": DIVISIONS[v.size], "notes": len(built.files),
            "tokens_o200k": sum(len(enc.encode(t)) for t in built.files.values()),
            "sha256": digest(built.files), "mentions": len(built.mentions),
            "mentions_by_project": dict(sorted(Counter(built.mentions.values()).items())),
            "mentions_by_type": dict(sorted(Counter(built.position_types.values()).items())),
            "planned": dict(sorted(built.counts.items())), "base_chunks": built.base_chunks,
            "plan_factor": str(plan.factor(built.base_chunks)),
            "s_notes": sum(1 for p in built.files if p in built.s_paths)}


def _s_of(notes: list[Note]) -> frozenset[str]:
    return frozenset(n.path for n in notes if n.division < S_DIVISIONS)


def vault_dir(label: str, root: Path = VAULTS) -> Path:
    return root / label.removeprefix("vault-")


def check_root(root: Path) -> Path:
    """A variant folder may not sit inside the published vaults."""
    resolved = root.resolve()
    if resolved == PUBLISHED_VAULTS.resolve() or PUBLISHED_VAULTS.resolve() in resolved.parents:
        raise ValueError(f"{root}: variants are never written under data/vault")
    return root


def _named(folder: Path, name: str) -> str | None:
    """The label a folder's manifest or building mark names, if it has one."""
    path = folder / name
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    return json.loads(text)["label"] if name == "MANIFEST.json" else text.strip()


def _clear_partial(partial: Path, label: str) -> None:
    """Remove what an interrupted build of this variant left; refuse anything else."""
    if not partial.exists():
        return
    ours = (not any(partial.iterdir()) or _named(partial, BUILDING) == label
            or _named(partial, "MANIFEST.json") == label)
    if not ours:
        raise ValueError(f"{partial} is not a partial build of {label}")
    shutil.rmtree(partial)


def write_vault(built: Built, out: Path, manifest: Mapping) -> dict:
    """Write the notes, MENTIONS.json and MANIFEST.json into a sibling `.partial`
    folder and only then give it the real name, so that a build stopped partway never
    leaves a folder that looks finished and the next run simply builds again. An
    existing folder is replaced only when its manifest names the same variant."""
    label = built.variant.label
    if out.exists() and _named(out, "MANIFEST.json") != label:
        raise ValueError(f"{out} exists and is not the folder of {label}")
    partial = out.with_name(out.name + PARTIAL)
    _clear_partial(partial, label)
    partial.mkdir(parents=True)
    (partial / BUILDING).write_text(label + "\n", encoding="utf-8")
    for path, text in built.files.items():
        target = partial / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    (partial / "MENTIONS.json").write_text(json.dumps(dict(sorted(built.mentions.items())),
                                                      indent=1, ensure_ascii=False) + "\n")
    (partial / "MANIFEST.json").write_text(json.dumps(dict(manifest), indent=2) + "\n")
    (partial / BUILDING).unlink()
    if out.exists():
        shutil.rmtree(out)
    partial.rename(out)
    return dict(manifest)


def source_hash(size: str) -> str:
    """A digest of the published vaults a build reads: S, and L or XL when built."""
    folders = [S_ROOT, *([PUBLISHED_VAULTS / size] if (PUBLISHED_VAULTS / size).exists()
                         and size != "T" else [])]
    sha = hashlib.sha256()
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                sha.update(str(path.relative_to(PUBLISHED_VAULTS)).encode() + b"\0"
                           + path.read_bytes())
    return sha.hexdigest()


def ensure(variant: Variant, root: Path, df: Mapping[str, int]) -> tuple[Built, dict, bool]:
    """Build a variant, write it unless its folder already holds exactly these files,
    and stop if a published vault changed meanwhile. Returns the plan, the manifest
    and whether the folder was written."""
    check_root(root)
    before = source_hash(variant.size)
    built = variant_files(variant, df)
    manifest = manifest_of(built)
    out = vault_dir(variant.label, root)
    same = (out / "MANIFEST.json").exists() and (
        json.loads((out / "MANIFEST.json").read_text()).get("sha256") == manifest["sha256"]
        and digest(read_files(out)) == manifest["sha256"])
    if not same:
        write_vault(built, out, manifest)
    if source_hash(variant.size) != before:
        raise RuntimeError(f"{variant.label}: a published vault under data/vault changed "
                           "during the build")
    return built, manifest, not same


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", required=True, choices=sorted(BY_LABEL))
    parser.add_argument("--vault-root", type=Path, default=VAULTS)
    args = parser.parse_args(argv)
    df = plan.project_df(S_ROOT)
    for label in args.only:
        _, manifest, wrote = ensure(BY_LABEL[label], args.vault_root, df)
        print(f"build {label}: {manifest['notes']} notes, {manifest['mentions']} mentions, "
              f"sha256 {manifest['sha256'][:12]}, {'written' if wrote else 'unchanged'}",
              flush=True)


if __name__ == "__main__":
    main()
