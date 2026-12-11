"""Write a vault to disk: `python -m lrr.vault.build --size S`.

Sizes share one seed, so S is a strict subset of L and L of XL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import tiktoken

from lrr.vault.notes import Note, Registry
from lrr.vault.render import render_division
from lrr.vault.world import Division, build_world

SEED = 20261209
SIZES = {"S": 5, "L": 40, "XL": 400}
ROOT = Path(__file__).resolve().parents[3]


def make(size: str, seed: int = SEED) -> tuple[list[Division], list[Note], Registry]:
    world = build_world(seed, SIZES[size])
    registry = Registry()
    notes = [n for div in world for n in render_division(div, registry, seed)]
    titles = [n.title for n in notes]
    if len(titles) != len(set(titles)):
        raise ValueError("duplicate note titles")
    return world, notes, registry


def write(size: str, out: Path, seed: int = SEED) -> dict:
    _, notes, _ = make(size, seed)
    if out.exists():
        shutil.rmtree(out)
    enc = tiktoken.get_encoding("o200k_base")
    digest = hashlib.sha256()
    tokens = 0
    for note in sorted(notes, key=lambda n: n.path):
        path = out / note.path
        path.parent.mkdir(parents=True, exist_ok=True)
        text = note.text()
        path.write_text(text, encoding="utf-8")
        digest.update(note.path.encode() + b"\0" + text.encode())
        tokens += len(enc.encode(text))
    manifest = {"size": size, "seed": seed, "divisions": SIZES[size], "notes": len(notes),
                "tokens_o200k": tokens, "sha256": digest.hexdigest()}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=SIZES, default="S")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    target = args.out or ROOT / "data" / "vault" / args.size
    print(json.dumps(write(args.size, target), indent=2))
