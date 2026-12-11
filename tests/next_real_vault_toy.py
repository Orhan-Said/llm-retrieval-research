"""A toy documentation folder for the real-vault tests: every rule of the parser
meets one case, so the expected links and counts can be worked out by hand."""

from __future__ import annotations

from pathlib import Path

FILES = {
    "_meta/templates/T.md": "[[A]]\n",
    "README.md": "---\npublish: false\n---\n# R\n[[A]]\n",
    "A.md": ("---\naliases: [Alpha page]\n---\n"
             "See [[b|the second]] and [[Sub/C#Part|c part]].\n\n"
             "| x | [[B\\|bee]] |\n\n"
             "```\n[[Ghost]]\n```\n\n"
             "Inline `[[Ghost2]]` and `` a `[[Ghost3]]` b `` here.\n\n"
             "![[img.png]] ![[C]] [[#Local]] [[A#Self]]\n"),
    "B.md": "# B\nBack to [[Alpha page]].\n",
    "Sub/C.md": "# C\nNothing.\n",
}


def write_folder(root: Path, files: dict[str, str] = FILES) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def words(count: int, word: str = "plugin") -> str:
    """Prose of `count` words, for notes that must pass the drawable rule."""
    return " ".join([word] * count)
