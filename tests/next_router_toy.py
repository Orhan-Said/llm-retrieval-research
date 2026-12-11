"""Made-up main-run generation rows for the router follow-up's compose tests: rows of
text2sql and text arms, and the Generation that lrr.summary_generation would load from
them. No row here came from a model call."""

from lrr.summary_generation import Generation

CODE = {"code": "aaaa111111", "commit": "abc1234"}
CALL = {"fresh_input": 100, "cache_read": 0, "cache_write": 0, "output": 20}
SQL, TEXT = "text2sql", "graph_expand"
QUESTIONS = [{"id": i, "type": "factoid", "subtype": "lead", "answer_kind": "entity"}
             for i in ("A", "B")]


def row(arm, repeat, qid, **fields):
    return {"corpus": "vault-S", "arm": arm, "repeat": repeat, "id": qid, "type": "factoid",
            "subtype": "lead", "answer_kind": "entity", **CODE, **fields}


def good(arm, repeat, qid, em, usd, rows=None, abstained=0.0):
    trace = {} if rows is None else {"sql": "SELECT 1", "rows": rows, "query_failed": False}
    return row(arm, repeat, qid, em=em, f1=em, abstained=abstained, usd=usd,
               calls=[{"purpose": "answer", **CALL}], trace=trace)


def error(arm, repeat, qid, usd, interrupted=False):
    extra = {"interrupted": True} if interrupted else {}
    return row(arm, repeat, qid, error="Boom", usd=usd, calls=[{"purpose": "x", **CALL}],
               **extra)


def generation(files):
    """What lrr.summary_generation.load_generation builds from these files."""
    runs, failed = {}, {}
    for (corpus, arm, repeat), rows in files.items():
        runs.setdefault((corpus, arm), {})[repeat] = {r["id"]: r for r in rows
                                                     if not r.get("error")}
        failed.setdefault((corpus, arm), {}).update(
            {r["id"]: r for r in rows if r.get("error") and not r.get("interrupted")})
    unanswered = {key: {i: r for i, r in failed[key].items()
                        if not any(i in good for good in runs[key].values())} for key in runs}
    return Generation(runs, files, unanswered, {})


def complete_files(skip=None, arms=(SQL, TEXT), em=1.0):
    """Every arm answers A and B in repeats 0 to 2, apart from the (arm, repeat, id)
    in `skip`."""
    files = {}
    for arm in arms:
        for r in range(3):
            files[("vault-S", arm, r)] = [
                good(arm, r, qid, em, 0.001, rows=1 if arm == SQL else None)
                for qid in ("A", "B") if (arm, r, qid) != skip]
    return files
