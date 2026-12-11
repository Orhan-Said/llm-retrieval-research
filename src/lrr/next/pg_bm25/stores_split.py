"""`postgres-fts-split`: ts_rank over three tsvector columns of one table, for the 2 by
2 of tokens against ranking (hypothesis H2b).

- `presplit`: the english configuration over text pre-split as FTS5 splits it, asked
  with the study's words; it removes every parser difference.
- `fts5tok`: the `simple` configuration over FTS5's own tokens, asked with FTS5's tokens
  of the query; it removes the stemmer and stop-word differences too.
- `fts5tok-nostop`: the same without the english stop words, beside
  `reference/fts5-idf-nostop` for the stop-word cell.

The statement is the published one (`ts_rank(..., 1)`, OR of the words) over another
column, so only the tokens differ from `postgres-fts/ts_rank`.
"""

from __future__ import annotations

import time

from psycopg import sql

from lrr.next.pg_bm25 import sql as q
from lrr.next.pg_bm25.inputs import Inputs
from lrr.next.pg_bm25.pgbase import PgStore
from lrr.next.pg_bm25.settings import Query

# variant: (text column, tsvector column, configuration, query form)
COLUMNS = {"presplit": ("presplit", "tsv_presplit", "english", "terms"),
           "fts5tok": ("fts5tok", "tsv_fts5tok", "simple", "fts5"),
           "fts5tok-nostop": ("fts5tok_nostop", "tsv_fts5tok_nostop", "simple", "fts5-nostop")}


def _words(query: Query, form: str) -> list[str]:
    if form == "terms":
        return list(query.terms)
    return list(query.fts5 if form == "fts5" else query.fts5_nostop)


class SplitFts(PgStore):
    def __init__(self) -> None:
        super().__init__("postgres-fts-split", "textsearch", tuple(COLUMNS))

    def statement(self, query: Query, k: int, variant: str) -> tuple[sql.Composed, tuple]:
        _, vector, config, form = COLUMNS[variant]
        return (q.ts_rank_column(self.table, vector, config, k),
                (" | ".join(_words(query, form)),))

    def build(self, inputs: Inputs) -> dict[str, float]:
        t = sql.Identifier(self.table)
        generated = sql.SQL(", ").join(
            sql.SQL("{} tsvector GENERATED ALWAYS AS (to_tsvector({}, {})) STORED").format(
                sql.Identifier(vector), sql.Literal(config), sql.Identifier(text))
            for text, vector, config, _ in COLUMNS.values())
        start = time.perf_counter()
        self.db.execute(sql.SQL("CREATE TABLE {} (id int PRIMARY KEY, presplit text NOT NULL, "
                                "fts5tok text NOT NULL, fts5tok_nostop text NOT NULL, {})")
                        .format(t, generated))
        rows = zip(inputs.presplit, inputs.body("fts5"), inputs.body("fts5-nostop"), strict=True)
        with self.db.cursor() as cur, cur.copy(sql.SQL(
                "COPY {} (id, presplit, fts5tok, fts5tok_nostop) FROM STDIN").format(t)) as copy:
            for i, (presplit, tokens, nostop) in enumerate(rows):
                copy.write_row((i, presplit, tokens, nostop))
        loaded = time.perf_counter()
        for _, vector, _, _ in COLUMNS.values():
            self.db.execute(sql.SQL("CREATE INDEX {} ON {} USING gin ({})").format(
                sql.Identifier(q.index_name(self.table, f"gin_{vector}")), t,
                sql.Identifier(vector)))
        self.analyze()
        return {"load_s": loaded - start, "index_s": time.perf_counter() - loaded}

    def info(self) -> dict:
        return {**self.base_info(),
                "index": "gin over tsv_presplit (english), tsv_fts5tok and "
                         "tsv_fts5tok_nostop (simple)"}
