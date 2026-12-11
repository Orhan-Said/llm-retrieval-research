"""Write the headline results into the README from the same tables as the report.

    python -m lrr.report.readme       # rewrites the block between the two markers

The numbers in the README are looked up, never typed, so they cannot drift from
`results/summary/`. A lookup that finds no row stops the command.
"""

from __future__ import annotations

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from lrr.corpus import ROOT
from lrr.report.build import FORMATS, REPORT, shortcuts
from lrr.report.data import Lookup, load

README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def results_block(data: dict) -> str:
    env = Environment(loader=FileSystemLoader(REPORT), autoescape=False,
                      undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    look = Lookup(data)
    env.globals.update(pick=look.pick, has=look.has, rows=look.rows, has_table=look.has_table,
                       env=data["environment"],
                       **shortcuts(look))
    env.filters.update(**FORMATS, label=lambda name: data["labels"].get(name, name))
    return env.get_template("readme_results.md.j2").render().strip()


def replace_block(text: str, block: str) -> str:
    """Put `block` between the markers, keeping everything outside them."""
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        raise ValueError(f"README needs exactly one {START} followed by one {END}")
    head, rest = text.split(START)
    return f"{head}{START}\n{block}\n{END}{rest.split(END)[1]}"


def main() -> None:
    updated = replace_block(README.read_text(encoding="utf-8"), results_block(load()))
    README.write_text(updated, encoding="utf-8")
    print(README)


if __name__ == "__main__":
    main()
