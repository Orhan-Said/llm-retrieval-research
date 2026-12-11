"""Corpus figures of the real vault beside the synthetic vaults, all computed from the
files at run time, and the display-text finding.

The finding: the synthetic alias questions need a link whose display text names its
target with words the target lacks. On this vault display text labels a heading of
the target, so almost no link does, and that family cannot be built here.
"""

from __future__ import annotations

import re
from statistics import median

from lrr.corpus import chunk_documents, count_tokens
from lrr.next.real_vault.draw import Pool
from lrr.next.real_vault.notes import RealVault, blank_code, find_links
from lrr.next.real_vault.questions import _matches, _table, content_terms, phrase_in
from lrr.run_retrieval import CHILD, CHUNK
from lrr.vault.parse import WIKILINK, Vault

INCLUDED = re.compile(r"<!-- (?:include|snippet): [^>]*-->(.*?)<!-- end(?:Include|Snippet) -->",
                      re.DOTALL)


def base_figures(name: str, parser: str, docs: dict[str, str], vault: Vault) -> dict:
    """What every corpus row has: notes, chunks, tokens and links."""
    chunks = chunk_documents(docs, *CHUNK)
    per_note: dict[str, int] = dict.fromkeys(docs, 0)
    for chunk in chunks:
        per_note[chunk.doc] += 1
    tokens = sum(count_tokens(text) for text in docs.values())
    links = sum(len(note.links) for note in vault.notes.values())
    return {"corpus": name, "parser": parser, "notes": len(docs), "chunks": len(chunks),
            "tokens": tokens, "tokens_per_note": tokens / len(docs),
            "chunks_per_note": len(chunks) / len(docs),
            "chunks_median": median(per_note.values()), "chunks_max": max(per_note.values()),
            "links": links, "links_per_note": links / len(docs),
            "no_outlinks": sum(1 for n in vault.notes.values() if not n.links),
            "no_backlinks": sum(1 for n in vault.notes if not vault.backlinks.get(n))}


def unresolved_pairs(vault: Vault) -> int:
    """For `lrr.vault.parse.load_vault`: distinct (note, target) pairs whose target is
    not a note, which that loader drops without a word."""
    return sum(1 for note in vault.notes.values()
               for target in dict.fromkeys(t.strip() for t, _ in WIKILINK.findall(note.text))
               if target not in vault.notes)


def _share(texts: list[str], parts: list[str]) -> float:
    return sum(count_tokens(p) for p in parts) / sum(count_tokens(t) for t in texts)


def display_triples(rv: RealVault) -> list[tuple[str, str, str]]:
    """Distinct (note, target, display text) of display links between two notes."""
    found = []
    for note, spans in rv.link_spans.items():
        for target, start, end in spans:
            (link,) = find_links(blank_code(rv.raw[note][start:end]))
            if link.display:
                found.append((note, target, link.display))
    return sorted(set(found))


def display_pools(rv: RealVault) -> dict:
    """How many display links name their target with words it lacks. The title filter
    keeps display texts of two or more words (split at whitespace) with no content
    term in the target's
    title; the text filter keeps those with a content term, none of which the target's
    text holds (the synthetic alias rule)."""
    triples = display_triples(rv)
    title_kept, all_in_text, exact = 0, 0, 0
    text_kept = 0
    for _, target, display in triples:
        terms = content_terms(display)
        in_text = [_matches(_table([rv.raw[target]]), [t]) for t in terms]
        if terms and not any(in_text):
            text_kept += 1
        title = _table([target])
        # Words split at whitespace: "ON_HOLD" is one label, not two words.
        if len(display.split()) >= 2 and not any(_matches(title, [t]) for t in terms):
            title_kept += 1
            all_in_text += bool(terms) and all(in_text)
            exact += phrase_in([rv.raw[target]], display)
    return {"display_triples": len(triples), "display_title_filter": title_kept,
            "display_title_all_in_text": all_in_text, "display_title_exact": exact,
            "display_text_filter": text_kept}


def real_figures(rv: RealVault, nocode: RealVault) -> dict:
    """The row of the real vault under this follow-up's parser."""
    counts = rv.link_counts
    texts = list(rv.raw.values())
    return {**base_figures("tasks-docs", "real_vault", rv.docs, rv.vault),
            "files": rv.files, "left_out": len(rv.left_out),
            "child_chunks": len(chunk_documents(rv.docs, *CHILD)),
            "nocode_chunks": len(chunk_documents(nocode.docs, *CHUNK)),
            "unresolved": counts["unresolved"], "ambiguous": counts["ambiguous"],
            "link_occurrences": counts["occurrences"], "self_links": counts["self"],
            "self_heading_links": counts["self_heading"],
            "same_note_heading_links": counts["same_note_heading"],
            "note_embeds": counts["note_embeds"], "file_embeds": counts["file_embed"],
            "display_occurrences": counts["display_occurrences"], **display_pools(rv),
            "code_token_share": 1 - _share(texts, list(nocode.docs.values())),
            "include_token_share": _share(texts, [m.group(1) for t in texts
                                                  for m in INCLUDED.finditer(t)])}


def pool_rows(pools: dict[str, Pool], plan: tuple[tuple[str, str, int, str], ...]
              ) -> list[dict]:
    """One row per type: candidates, each filter's removed count, what remains."""
    return [{"type": type_, "subtype": subtype, "planned": n,
             "candidates": pools[subtype].candidates,
             **{f"removed_{name}": count for name, count in pools[subtype].removed.items()},
             "remaining": len(pools[subtype].pool)}
            for type_, subtype, n, _ in plan]
