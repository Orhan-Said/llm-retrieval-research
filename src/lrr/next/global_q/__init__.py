"""Follow-up `global_q`: global questions answered from community summaries, against
a long-context baseline, on vault-S and vault-L.

The study's questions each need a few notes; a global question ("how many SEV1
incidents in all", "what are the recurring root causes") needs every note of a kind.
This package writes 24 such questions with their truth computed from the world model,
partitions the link graph with Leiden (C0 and C1), summarises each community, and
answers by map-reduce over the summaries, beside a RAG reference, whole-vault long
context, BM25 map-reduce and map-reduce over the raw community text.

No model, runnable now:
    python -m lrr.next.global_q.questions --corpus vault-S vault-L
    python -m lrr.next.global_q.communities --corpus vault-S vault-L --rounds 5 --runs 5
    python -m lrr.next.global_q.coverage --corpus vault-S vault-L
    python -m lrr.next.global_q.costs --corpus vault-S vault-L
    python -m lrr.next.global_q.summary_nollm

Paid, one command per corpus, each with its own cap (see `stage`):
    python -m lrr.next.global_q.stage --corpus vault-S --max-usd 4.00
    python -m lrr.next.global_q.stage --corpus vault-L --max-usd 8.00
    python -m lrr.next.global_q.summary
"""
