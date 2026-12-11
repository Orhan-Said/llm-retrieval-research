"""The vault's link graph, its two-level Leiden communities, and their timing.

    python -m lrr.next.global_q.communities --corpus vault-S vault-L --rounds 5 --runs 5

The graph is the vault's own wiki-link graph (`lrr.vault.parse.load_vault`), undirected,
one node per note. C0 is `networkx.community.leiden_communities` on the whole graph,
C1 the same call on each C0 community's subgraph. Nodes are integers in sorted title
order and nodes and edges are added in sorted order, so the partition does not depend
on Python's string hash seed (a test runs it under two PYTHONHASHSEED values).

The stored rows (`communities__<corpus>`) carry the MANIFEST sha256 of the vault and
the partition's own hash; every later step loads them through `load`, which refuses
a partition of another vault. `timing__communities__<corpus>` times detection in
rounds that alternate the sizes, with CPU time beside wall time, and checks each run's
partition against the stored one. One untimed run per size comes first, so the first
timed run does not pay for cold caches; each size has its own file, so timing one size
later does not remove the other's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time

import networkx as nx

from lrr.arms.simple import corpus_text
from lrr.corpus import ROOT, count_tokens, load_documents
from lrr.next.common import read_rows, run_base, write_rows
from lrr.next.global_q.questions import manifest_sha, size_of
from lrr.next.global_q.settings import (
    CORPORA,
    LEIDEN,
    LEVELS,
    RUNS_PER_ROUND,
    SLUG,
    TIMING_ROUNDS,
)
from lrr.vault.build import make
from lrr.vault.parse import Vault, load_vault

Levels = dict[str, list[list[int]]]


def vault_of(corpus: str) -> Vault:
    return load_vault(ROOT / "data" / "vault" / size_of(corpus))


def link_graph(vault: Vault) -> tuple[nx.Graph, list[str]]:
    """The undirected link graph with integer nodes, and the title of each node."""
    titles = sorted(vault.notes)
    position = {title: i for i, title in enumerate(titles)}
    pairs = [(position[title], position[target])
             for title, note in vault.notes.items() for target in note.links]
    edges = sorted({(min(pair), max(pair)) for pair in pairs})
    graph = nx.Graph()
    graph.add_nodes_from(range(len(titles)))
    graph.add_edges_from(edges)
    return graph, titles


def _leiden(graph: nx.Graph) -> list[list[int]]:
    found = nx.community.leiden_communities(graph, **LEIDEN)
    return sorted((sorted(community) for community in found), key=lambda c: c[0])


def _rebuilt(graph: nx.Graph, nodes: list[int]) -> nx.Graph:
    """The subgraph on `nodes`, rebuilt with nodes and edges in sorted order."""
    sub = nx.Graph()
    sub.add_nodes_from(sorted(nodes))
    sub.add_edges_from(sorted(tuple(sorted(edge)) for edge in graph.subgraph(nodes).edges))
    return sub


def detect(graph: nx.Graph) -> Levels:
    """C0 over the whole graph, then C1 inside each C0 community, in C0 order."""
    top = _leiden(graph)
    sub = [community for parent in top for community in _leiden(_rebuilt(graph, parent))]
    return {"C0": top, "C1": sub}


def partition_sha(levels: Levels) -> str:
    return hashlib.sha256(json.dumps(levels, sort_keys=True).encode()).hexdigest()


def current_vault_sha(corpus: str) -> str:
    """The MANIFEST sha256 of the corpus on disk (a test stands in for it on toy data)."""
    return manifest_sha(size_of(corpus))


def build(corpus: str) -> list[dict]:
    """One row per community of both levels, without provenance (main adds it)."""
    size = size_of(corpus)
    graph, titles = link_graph(vault_of(corpus))
    levels = detect(graph)
    sha = partition_sha(levels)
    docs = load_documents(corpus)
    _, notes, _ = make(size)
    division = {note.title: note.division for note in notes}
    vault_sha = current_vault_sha(corpus)
    rows = []
    for level in LEVELS:
        for index, nodes in enumerate(levels[level]):
            members = [titles[n] for n in nodes]
            parent = (None if level == "C0" else
                      next(i for i, top in enumerate(levels["C0"]) if nodes[0] in top))
            rows.append({"level": level, "community": index, "parent": parent,
                         "members": members, "notes": len(members),
                         "tokens": count_tokens(corpus_text({t: docs[t] for t in members})),
                         "divisions": sorted({division[t] for t in members}),
                         "vault_sha": vault_sha, "leiden": LEIDEN, "partition_sha": sha})
    return rows


def name_of(corpus: str) -> str:
    return f"communities__{corpus}"


def stored(corpus: str) -> list[dict]:
    """The stored community rows, refused when absent or made from another vault."""
    rows = read_rows(SLUG, name_of(corpus))
    if not rows:
        raise FileNotFoundError(f"no communities for {corpus}: run "
                                "python -m lrr.next.global_q.communities first")
    on_disk = current_vault_sha(corpus)
    if {row["vault_sha"] for row in rows} != {on_disk}:
        raise ValueError(f"the stored communities of {corpus} were built from another vault "
                         f"than the one on disk ({on_disk[:12]})")
    return rows


def load(corpus: str, level: str) -> list[list[str]]:
    """The member titles of each community of one level, in community order."""
    rows = sorted((row for row in stored(corpus) if row["level"] == level),
                  key=lambda row: row["community"])
    return [list(row["members"]) for row in rows]


def stored_sha(corpus: str) -> str:
    return stored(corpus)[0]["partition_sha"]


def structure(rows: list[dict], graph: nx.Graph, titles: list[str]) -> dict[str, dict]:
    """Per level: how many communities, their sizes in notes and tokens, how many lie in
    one division, and the modularity of the partition on the graph."""
    position = {title: i for i, title in enumerate(titles)}
    out = {}
    for level in LEVELS:
        mine = [row for row in rows if row["level"] == level]
        if not mine:
            continue
        notes = [row["notes"] for row in mine]
        tokens = [row["tokens"] for row in mine]
        parts = [{position[t] for t in row["members"]} for row in mine]
        out[level] = {"communities": len(mine), "notes_min": min(notes),
                      "notes_median": statistics.median(notes), "notes_max": max(notes),
                      "tokens_median": statistics.median(tokens), "tokens_max": max(tokens),
                      "single_division": sum(len(row["divisions"]) == 1 for row in mine),
                      "modularity": nx.community.modularity(graph, parts)}
    return out


def timing_name(corpus: str) -> str:
    return f"timing__communities__{corpus}"


def time_rounds(corpora: list[str], rounds: int, runs: int) -> list[dict]:
    """Wall and CPU time of detection; the sizes alternate (the first size leads in even
    rounds), and every run's partition is checked against the stored one."""
    graphs = {corpus: link_graph(vault_of(corpus))[0] for corpus in corpora}
    expected = {corpus: stored_sha(corpus) for corpus in corpora}
    for corpus in corpora:  # warm-up, not timed
        detect(graphs[corpus])
    rows = []
    for round_no in range(rounds):
        order = corpora if round_no % 2 == 0 else corpora[::-1]
        for corpus in order:
            for run in range(runs):
                wall, cpu = time.perf_counter(), time.process_time()
                levels = detect(graphs[corpus])
                wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
                rows.append({"round": round_no, "corpus": corpus, "run": run,
                             "wall_s": round(wall, 6), "cpu_s": round(cpu, 6),
                             "c0": len(levels["C0"]), "c1": len(levels["C1"]),
                             "matches_stored": partition_sha(levels) == expected[corpus]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", nargs="+", default=list(CORPORA), choices=CORPORA)
    parser.add_argument("--rounds", type=int, default=TIMING_ROUNDS,
                        help="timing rounds; 0 skips the timing")
    parser.add_argument("--runs", type=int, default=RUNS_PER_ROUND)
    args = parser.parse_args()
    for corpus in args.corpus:
        base = run_base(corpus=corpus)
        rows = [row | base for row in build(corpus)]
        write_rows(SLUG, name_of(corpus), rows)
        counts = {level: sum(r["level"] == level for r in rows) for level in LEVELS}
        print(f"communities {corpus}: C0 {counts['C0']}, C1 {counts['C1']}, "
              f"partition {rows[0]['partition_sha'][:12]}", flush=True)
    if args.rounds:
        base = run_base(rounds=args.rounds, runs=args.runs)
        timed = [row | base for row in time_rounds(args.corpus, args.rounds, args.runs)]
        for corpus in args.corpus:
            write_rows(SLUG, timing_name(corpus), [r for r in timed if r["corpus"] == corpus])
        bad = sum(not row["matches_stored"] for row in timed)
        print(f"timing: {len(timed)} runs, {bad} partitions differ from the stored one",
              flush=True)
        if bad:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
