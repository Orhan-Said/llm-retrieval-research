"""Renders a grading sheet: one self-contained HTML file with its data, style and
script inline, and a Content Security Policy that allows only that one script and that
one style and no request of any kind.

The texts to grade reach the page only inside a JSON block and are put into the page
with textContent, never as markup. The block escapes <, > and & as JSON unicode escapes,
so a text that contains </script> cannot close it and the block stays valid JSON
(lrr.report.build.as_json writes <\\!--, which JSON.parse rejects, so it is not used).
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from collections.abc import Sequence
from pathlib import Path

from .cards import Card, page_cards
from .settings import BEFORE, BLIND, LABELS, MAX_SECONDS, RUBRIC

HERE = Path(__file__).parent
MARKERS = ("@@CSP@@", "@@STYLE@@", "@@SCRIPT@@", "@@DATA@@", "@@SHEET@@", "@@RUBRIC@@",
           "@@BLIND@@", "@@BEFORE@@", "@@SETTINGS@@")
MARKER = re.compile("|".join(MARKERS))
DATA_BLOCK = re.compile(r'<script type="application/json" id="data">(.*?)</script>', re.DOTALL)


def payload(sheet: str, cards: Sequence[Card]) -> dict:
    """Exactly what the page holds: the sheet id and, per card, the question, the
    reference and the items to grade. No arm, question id, judge, score or part."""
    return {"sheet": sheet, "cards": page_cards(cards)}


def safe_json(value: object) -> str:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def _hash(text: str) -> str:
    return base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


def csp(script: str, style: str) -> str:
    return (f"default-src 'none'; script-src 'sha256-{_hash(script)}'; "
            f"style-src 'sha256-{_hash(style)}'; img-src 'none'; form-action 'none'; "
            "base-uri 'none'")


def _rubric_html() -> str:
    return "\n".join(f"<p>{html.escape(line)}</p>" for line in RUBRIC.split("\n"))


def render(sheet: str, cards: Sequence[Card], kind: str) -> str:
    shell = (HERE / "sheet_shell.html").read_text(encoding="utf-8")
    style = (HERE / "sheet.css").read_text(encoding="utf-8")
    script = (HERE / "sheet.js").read_text(encoding="utf-8")
    settings = (f'data-labels="{html.escape(" ".join(LABELS))}" '
                f'data-max-seconds="{MAX_SECONDS}"')
    # The policy holds letters, digits, quotes, '+/=;:-' and spaces only: no escaping.
    values = {"@@CSP@@": csp(script, style), "@@STYLE@@": style,
              "@@SCRIPT@@": script, "@@DATA@@": safe_json(payload(sheet, cards)),
              "@@SHEET@@": html.escape(sheet), "@@RUBRIC@@": _rubric_html(),
              "@@BLIND@@": html.escape(BLIND[kind]), "@@BEFORE@@": html.escape(BEFORE),
              "@@SETTINGS@@": settings}
    for marker in MARKERS:
        if shell.count(marker) != 1:
            raise ValueError(f"sheet_shell.html must hold {marker} exactly once")
    # One pass, so a text that happens to contain a marker is not replaced again.
    return MARKER.sub(lambda found: values[found.group(0)], shell)


def read_page(text: str) -> dict:
    """The data a built sheet holds, read back from its HTML."""
    found = DATA_BLOCK.search(text)
    if found is None:
        raise ValueError("the sheet holds no data block")
    return json.loads(found.group(1))
