"""Where a measurement came from: code version, time and machine load.

Raw rows are combined later from files written in different sessions. These
fields let a summary refuse to mix runs of different code and let a reader see
under what load a timing was taken.

Two names for the code: `commit` is the commit a run started from, for looking it
up; `code` names the content of `CODE_PATHS` without `NOT_CODE` and is what
summaries compare, because a commit that only edits the README, the report text or
the code that builds the page must not make two result files look like different
code.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TypedDict

from lrr.corpus import ROOT

Git = Callable[[list[str]], str]

CODE_PATHS = ("src", "uv.lock")  # the package and the pinned dependencies decide a result
NOT_CODE = ("src/lrr/report",)  # reads the summaries and writes the page; measures nothing
# What git is asked about: the code paths, with pathspecs that leave NOT_CODE out.
SCOPE = (*CODE_PATHS, *(f":(exclude){path}" for path in NOT_CODE))


class Stamp(TypedDict):
    at: str
    load1: float


def _git(args: list[str]) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout


def git_commit(git: Git = _git) -> str:
    """Short hash of HEAD, with '+dirty' when the code in `SCOPE` differs from it,
    because then the hash alone does not name the code that ran. Untracked files count:
    a new module the run imported is not in the commit. Ignored build files do not."""
    try:
        head = git(["rev-parse", "--short", "HEAD"]).strip()
        changed = git(["status", "--porcelain", "--", *SCOPE]).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("+dirty" if changed else "")


def _digest(text: str, length: int) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def _measuring(listing: str) -> str:
    """A recursive tree listing without the files under `NOT_CODE` (ls-tree takes
    plain paths, so it cannot be told to leave them out)."""
    return "".join(line for line in listing.splitlines(keepends=True)
                   if not line.rstrip("\n").split("\t", 1)[-1].startswith(
                       tuple(f"{path}/" for path in NOT_CODE)))


def code_version(git: Git = _git) -> str:
    """Names what is in `CODE_PATHS` outside `NOT_CODE`: a digest of the files git
    records for them at HEAD, so every commit that leaves them alone gives the same
    name. Uncommitted changes add '+dirty.' and a digest of the changes themselves
    (the diff, and the content of untracked files), so two different edits are two
    different names."""
    try:
        base = _digest(_measuring(git(["ls-tree", "-r", "HEAD", *CODE_PATHS])), 10)
        if not git(["status", "--porcelain", "--", *SCOPE]).strip():
            return base
        diff = git(["diff", "HEAD", "--", *SCOPE])
        others = git(["ls-files", "--others", "--exclude-standard", "--", *SCOPE]).split()
        hashes = git(["hash-object", "--", *others]) if others else ""
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{base}+dirty.{_digest(diff + chr(10).join(others) + hashes, 8)}"


def versions() -> dict[str, str]:
    """The two fields every raw row carries about the code that wrote it."""
    return {"commit": git_commit(), "code": code_version()}


def stamp() -> Stamp:
    """UTC time and one-minute load average at the moment of the call."""
    return {"at": datetime.now(UTC).isoformat(timespec="seconds"),
            "load1": round(os.getloadavg()[0], 2)}
