"""Follow-up pg_bm25: BM25 inside Postgres (pg_textsearch and ParadeDB) against SQLite
FTS5 and Postgres's ts_rank, for keyword search alone and fused with an exact pgvector
scan in one SQL statement.

Quality passes (`python -m lrr.next.pg_bm25.quality`) and timed passes
(`python -m lrr.next.pg_bm25.timed`) are separate commands, so the quality passes can
run beside other work and the timed ones alone; `python -m lrr.next.pg_bm25.summary`
writes the tables from the raw rows without running anything again.
"""
