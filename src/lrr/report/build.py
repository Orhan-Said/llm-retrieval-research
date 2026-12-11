"""Build the report page from the results on disk.

    python -m lrr.report.build        # writes results/report/index.html

The page is one self-contained HTML file: styles, data and chart code are inlined,
and only the two charting libraries and the fonts come from a CDN. Text lives in
`report/sections/*.html.j2`; every figure in it is looked up in the summary tables,
so the build fails when a sentence asks for a number the results do not contain.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup

from lrr.corpus import ROOT
from lrr.report.data import Lookup, load

REPORT = ROOT / "report"
OUT = ROOT / "results" / "report" / "index.html"
SECTIONS = (
    ("summary", "Findings"), ("method", "Method"), ("retrieval", "Retrieval quality"),
    ("storage", "Storage back ends"), ("generation", "Answers, cost and latency"),
    ("vault", "Vaults, links and MCP"), ("beyond", "Memory layers and SQL"),
    ("decisions", "Decision matrix"), ("limits", "Limits"),
    ("followups", "Follow-up experiments"), ("next", "What to try next"),
    ("reproduce", "Reproduce"), ("sources", "Sources"),
)
# The nine items the first edition listed under "What to try next", in that order. Each
# has a package `lrr.next.<slug>` and a part `sections/followup_<slug>.html.j2`.
FOLLOWUPS = (
    ("real_vault", "A real vault"), ("same_subject", "The vault grown on the same subjects"),
    ("link_rank", "The link used when ranking"), ("embed_gap", "The query-passage gap"),
    ("pg_bm25", "BM25 inside Postgres"), ("global_q", "Global questions"),
    ("store_ops", "Filters, writes and concurrency"),
    ("judge_cal", "The judge against a person"), ("router", "A router"),
)
SCRIPTS = ("charts-core.js", "charts-retrieval.js", "charts-storage.js",
           "charts-generation.js", "charts-followups.js", "main.js")
EVIDENCE = {"measured": "Measured", "literature": "Literature", "opinion": "Opinion"}
# Tables that only sentences and table views read. The page inlines its data for the
# charts, and the three retrieval ones alone would add about 2 MB that no chart uses.
TEXT_ONLY = ("retrieval_contrasts", "retrieval_conditions", "retrieval_vs_dense",
             "generation_pairs", "generation_evidence", "generation_hops")


class Citations:
    """Numbers sources in the order the text first cites them."""

    def __init__(self, sources: dict[str, dict]) -> None:
        self.sources = sources
        self.order: list[str] = []

    def cite(self, *keys: str) -> Markup:
        links = []
        for key in keys:
            if key not in self.sources:
                raise KeyError(f"cited source {key!r} is not in report/sources.yaml")
            if key not in self.order:
                self.order.append(key)
            number = self.order.index(key) + 1
            links.append(f'<a href="#src-{key}">{number}</a>')
        return Markup(f'<sup class="cite">[{", ".join(links)}]</sup>')

    def listed(self) -> list[dict]:
        return [{"key": key, "number": i + 1, **self.sources[key]}
                for i, key in enumerate(self.order)]


def evidence(kind: str) -> Markup:
    """The marker that says where a claim comes from: own runs, a cited source, or judgement."""
    return Markup(f'<span class="ev ev-{kind}">{EVIDENCE[kind]}</span>')


NONE = "n/a"  # a cell no result reached, such as an arm the spend cap kept from every row


def fixed(digits: int):
    def render(value: float | None) -> str:
        return NONE if value is None else f"{value:,.{digits}f}"
    return render


def signed(value: float | None) -> str:
    return NONE if value is None else f"{value:+.3f}"


def milliseconds(value: float | None) -> str:
    if value is None:
        return NONE
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def p_value(value: float | None) -> str:
    """Three decimals, and a bound below that: the paired bootstrap's 10,000 draws
    cannot show a p under 2/10001, so its floor is not an exact value."""
    if value is None:
        return NONE
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def index_note(value: object) -> str:
    """What a store reports about its index. LanceDB prints a whole config object with
    an id and a timestamp of one build; a reader needs its type, how many rows it
    covers and the graph settings."""
    text = "" if value is None else str(value)
    if "IndexConfig(" not in text:
        return text

    def field(name: str) -> str:
        found = re.search(rf"{name}\W+(\w+)", text)
        return found.group(1).replace("_", "") if found else "?"

    rows, left = field("num_indexed_rows"), field("num_unindexed_rows")
    counted = f"{int(rows):,}" if rows.isdigit() else rows
    after = text.rpartition("]; ")[2] if "]; " in text else ""
    return (f"{field('index_type')}, {counted} rows indexed, {left} not indexed; "
            f"max_connections {field('max_connections')}, "
            f"construction_ef {field('construction_ef')}" + (f"; {after}" if after else ""))


FORMATS = {"f0": fixed(0), "f1": fixed(1), "f2": fixed(2), "f3": fixed(3), "f4": fixed(4),
           "ms": milliseconds, "signed": signed, "p": p_value}
TEXT = ("text", "label", "index")


def cell(row: dict, key: str, fmt: str, labels: dict[str, str]) -> str:
    """One table cell. `ci` shows a mean with its interval from the `_low`/`_high` columns."""
    value = row[key]
    if fmt == "ci":
        if value is None:
            return NONE
        return f"{value:.3f} ({row[f'{key}_low']:.2f} to {row[f'{key}_high']:.2f})"
    if fmt == "label":
        return labels.get(str(value), str(value))
    if fmt == "text":
        return "" if value is None else str(value)
    if fmt == "index":
        return index_note(value)
    return FORMATS[fmt](value)


def require(holds: bool, claim: str) -> str:
    """Put next to a sentence that states a comparison in words. The build stops when
    the results no longer support the sentence, so prose cannot drift from the data."""
    if not holds:
        raise AssertionError(f"the results no longer support this claim: {claim}")
    return ""


def check_versions(versions: list[dict], unstamped: list[str], draft: bool) -> str:
    """A page for release must rest on results that committed code wrote. A draft
    may show anything, and says that it is a draft."""
    if draft:
        return ""
    dirty = [f"{', '.join(v['tables'])} (code {v['code']})" for v in versions if v["dirty"]]
    if dirty:
        raise AssertionError(f"{'; '.join(dirty)}: written from a tree with uncommitted "
                             "changes; rerun from a clean commit or build with --draft")
    if unstamped:
        raise AssertionError(f"{', '.join(unstamped)}: rows with no code version; "
                             "rerun them or build with --draft")
    if not versions:
        raise AssertionError("no result table carries a code version; build with --draft")
    return ""


def shortcuts(look: Lookup) -> dict:
    """Lookups the text uses often, so a sentence stays readable in the template."""
    def r(metric: str, method: str, corpus: str = "vault-S", questions: str = "all",
          embedder: str = "bge-base") -> float:
        return look.pick("retrieval", metric, corpus=corpus, embedder=embedder, method=method,
                         questions=questions)

    def lat(column: str, method: str, corpus: str = "vault-S",
            embedder: str = "bge-base") -> float:
        """Method latency, which is measured apart from the quality runs."""
        return look.pick("retrieval_latency", column, corpus=corpus, embedder=embedder,
                         method=method)

    def pair(column: str, method: str, baseline: str, metric: str = "recall@5",
             corpus: str = "vault-S", questions: str = "all") -> float:
        """One paired comparison of two methods on the same questions."""
        return look.pick("retrieval_pairs", column, corpus=corpus, embedder="bge-base",
                         method=method, baseline=baseline, questions=questions, metric=metric)

    def apart(method: str, baseline: str, metric: str = "recall@5", corpus: str = "vault-S",
              questions: str = "all") -> int:
        """Which way a paired 95% interval points: 1 when all of it is above zero (the
        method scores higher than the baseline), -1 when all of it is below, 0 when it
        includes zero. A sentence that says "helps" or "no measurable difference" is
        guarded with this, not with which of two means is larger."""
        low = pair("low", method, baseline, metric, corpus, questions)
        high = pair("high", method, baseline, metric, corpus, questions)
        return 1 if low > 0 else -1 if high < 0 else 0

    def across(column: str, method: str, corpus: str, embedder: str = "bge-base",
               metric: str = "recall@5", questions: str = "all") -> float:
        """One method against itself under another condition, on the same questions:
        a larger vault against the small one, or bge-small against bge-base."""
        return look.pick("retrieval_conditions", column, method=method, corpus=corpus,
                         embedder=embedder, questions=questions, metric=metric)

    def moved(method: str, corpus: str, embedder: str = "bge-base", metric: str = "recall@5",
              questions: str = "all") -> int:
        """Like `apart`, for `across`: 1 when the condition scores higher than the one
        it is compared with, -1 when lower, 0 when the paired interval includes zero."""
        low = across("low", method, corpus, embedder, metric, questions)
        high = across("high", method, corpus, embedder, metric, questions)
        return 1 if low > 0 else -1 if high < 0 else 0

    def contrast(column: str, method: str, baseline: str, corpus: str, base: str = "vault-S",
                 metric: str = "recall@5", questions: str = "all", embedder: str = "bge-base",
                 base_embedder: str = "bge-base") -> float:
        """How the lead of a method over a baseline under one condition differs from
        its lead under a base condition, paired over the same questions. Use it when a
        sentence says a gap between two methods grows or shrinks on a larger vault or
        with another embedding model; `pair` gives the gap itself and `across` the
        change of one method alone."""
        return look.pick("retrieval_contrasts", column, method=method, baseline=baseline,
                         corpus=corpus, embedder=embedder, base_corpus=base,
                         base_embedder=base_embedder, questions=questions, metric=metric)

    def drift(method: str, baseline: str, corpus: str, base: str = "vault-S",
              metric: str = "recall@5", questions: str = "all", embedder: str = "bge-base",
              base_embedder: str = "bge-base") -> int:
        """Like `apart`, for `contrast`: 1 when the whole 95% interval is above zero (the
        lead is larger under the condition than under the base condition), -1 when all
        of it is below, 0 when it includes zero. A sentence that says a lead "grows",
        "shrinks" or "holds" is guarded with this, not with two differences side by side."""
        where = (method, baseline, corpus, base, metric, questions, embedder, base_embedder)
        low, high = contrast("low", *where), contrast("high", *where)
        return 1 if low > 0 else -1 if high < 0 else 0

    def share(method: str, baseline: str, questions: str, metric: str = "recall@5",
              corpus: str = "vault-S") -> float:
        """The part of the all-question paired difference that one question group adds:
        the group's difference times its size, over the all-question difference times
        the number of all questions. Use it when a sentence says a group accounts for
        most, or some fraction, of a method's lead over all questions."""
        total = (pair("diff", method, baseline, metric, corpus, "all")
                 * pair("n", method, baseline, metric, corpus, "all"))
        if total == 0:
            raise LookupError(f"retrieval_pairs {method} against {baseline} on {corpus} "
                              f"({metric}): the all-question difference is zero, so no "
                              "group has a share of it")
        part = (pair("diff", method, baseline, metric, corpus, questions)
                * pair("n", method, baseline, metric, corpus, questions))
        return part / total

    def answered(arm: str, corpus: str = "vault-S", questions: str = "answerable") -> bool:
        """An arm with at least one answer. A line alone does not say so: an arm the
        spend cap kept from every question still has one, with n 0."""
        return any(row["n"] > 0 for row in look.rows("generation", corpus=corpus, arm=arm,
                                                     questions=questions))

    def two(column: str, method: str, corpus: str = "vault-S",
            questions: str = "link-following/opaque") -> float:
        """Of the questions that name one note and are answered by a note it links to,
        how many have the start note, the answer note, both or neither in the top five."""
        return look.pick("two_note", column, corpus=corpus, embedder="bge-base", method=method,
                         questions=questions)

    def probe(column: str, store: str, variant: str, queries: str, size: str = "XL") -> float:
        return look.pick("ann_probe", column, size=size, store=store, variant=variant,
                         queries=queries)

    def ranked(metric: str, corpus: str = "vault-S", questions: str = "all",
               embedder: str = "bge-base") -> list[tuple[str, float]]:
        """Every method with its score, worst first, so that "the weakest" or "the best"
        in a sentence is checked against all methods and not a hand-picked few."""
        found = look.rows("retrieval", corpus=corpus, embedder=embedder, questions=questions)
        if not found:
            raise LookupError(f"no retrieval rows for {corpus} {embedder} {questions}")
        return sorted(((r["method"], r[metric]) for r in found), key=lambda item: item[1])

    def bench(table: str):
        def get(column: str, store: str, variant: str, size: str = "XL") -> float:
            return look.pick(f"bench_{table}", column, size=size, store=store, variant=variant)
        return get

    def corpus(column: str, name: str) -> float:
        return look.pick("corpora", column, corpus=name)

    def qn(kind: str = "all", column: str = "n", set: str = "vault") -> float:
        """How many questions of one kind a question set has (`with_evidence`: answerable)."""
        return look.pick("question_counts", column, set=set, questions=kind)

    def load_range(*tables: str) -> tuple[float, float]:
        """The lowest and highest one-minute load average over the rows of some tables.
        With no table named it covers the storage benchmark; a sentence about the
        method latency rounds names `retrieval_latency`."""
        names = tables or ("bench_vectors", "bench_lexical", "bench_graph")
        rows = [r for name in names for r in look.data[name]]
        return min(r["load1_min"] for r in rows), max(r["load1_max"] for r in rows)

    return {"r": r, "lat": lat, "pair": pair, "apart": apart, "across": across,
            "moved": moved, "contrast": contrast, "drift": drift, "share": share,
            "answered": answered, "two": two, "probe": probe,
            "ranked": ranked, "vec": bench("vectors"), "lex": bench("lexical"),
            "graph": bench("graph"), "corpus": corpus, "qn": qn, "load_range": load_range,
            "require": require}


# Follow-up tables a chart draws. The others are read by sentences and table views
# only, like `TEXT_ONLY`, and stay out of the page's inlined data.
CHARTED_NEXT: tuple[str, ...] = ()


def embedded(data: dict) -> dict:
    """The data the page carries for its charts: everything but the `TEXT_ONLY` tables
    and the follow-up tables no chart draws."""
    unused = {*TEXT_ONLY, *(name for name in data.get("next_tables", ())
                            if name not in CHARTED_NEXT)}
    return {name: value for name, value in data.items() if name not in unused}


def as_json(value: object) -> Markup:
    """JSON that is safe inside a <script> element."""
    return Markup(json.dumps(value, separators=(",", ":"), ensure_ascii=False)
                  .replace("</", "<\\/").replace("<!--", "<\\!--"))


def environment(data: dict, sources: dict[str, dict],
                draft: bool = False) -> tuple[Environment, Citations]:
    env = Environment(loader=FileSystemLoader(REPORT), autoescape=True,
                      undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    look, citations = Lookup(data), Citations(sources)
    env.globals.update(pick=look.pick, has=look.has, rows=look.rows,
                       has_table=look.has_table, followups=FOLLOWUPS, cite=citations.cite,
                       ev=evidence, labels=data["labels"], env=data["environment"], TEXT=TEXT,
                       musique_source=data["musique_source"], draft=draft,
                       code_versions=data.get("code_versions", []),
                       unstamped=data.get("unstamped", []), check_versions=check_versions,
                       cell=lambda row, key, fmt: cell(row, key, fmt, data["labels"]),
                       **shortcuts(look))
    env.filters.update(**FORMATS, label=lambda name: data["labels"].get(name, name))
    return env, citations


def build(data: dict | None = None, sections: tuple[tuple[str, str], ...] = SECTIONS,
          results: Path | None = None, draft: bool = False) -> str:
    data = load(results) if data is None else data
    sources = yaml.safe_load((REPORT / "sources.yaml").read_text(encoding="utf-8"))
    env, citations = environment(data, sources, draft)
    # Sections render first, in order, so citation numbers follow the reading order.
    rendered = [{"id": name, "title": title,
                 "html": Markup(env.get_template(f"sections/{name}.html.j2").render())}
                for name, title in sections if name != "sources"]
    if any(name == "sources" for name, _ in sections):
        html = env.get_template("sections/sources.html.j2").render(sources=citations.listed())
        rendered.append({"id": "sources", "title": dict(sections)["sources"], "html": Markup(html)})
    script = "\n".join((REPORT / name).read_text(encoding="utf-8") for name in SCRIPTS)
    return env.get_template("page.html.j2").render(
        sections=rendered, css=Markup((REPORT / "page.css").read_text(encoding="utf-8")),
        script=Markup(script), data_json=as_json(embedded(data)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the report page from the results on disk.")
    parser.add_argument("--only", nargs="*", help="build these sections only (while drafting)")
    parser.add_argument("--results", type=Path, help="read another results folder (a draft)")
    parser.add_argument("--out", type=Path, default=OUT, help="where to write the page")
    parser.add_argument("--draft", action="store_true",
                        help="allow results from uncommitted code; the page says it is a draft")
    args = parser.parse_args()
    sections = tuple(s for s in SECTIONS if not args.only or s[0] in args.only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    page = build(sections=sections, results=args.results, draft=args.draft)
    args.out.write_text(page, encoding="utf-8")
    print(f"{args.out}  ({args.out.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
