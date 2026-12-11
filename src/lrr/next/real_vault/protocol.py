"""The question protocol, run between batches of model work.

    python -m lrr.next.real_vault.protocol draw --work DIR
    python -m lrr.next.real_vault.protocol check --work DIR
    python -m lrr.next.real_vault.protocol assemble --version 1 --work DIR --out DIR ...
    python -m lrr.next.real_vault.protocol pool --work DIR --out DIR
    python -m lrr.next.real_vault.protocol assemble --version 2 --work DIR --out DIR ...

`draw` makes the seeded draw once. `check` decides every slot from the reply files
present, draws a replacement for each discarded slot, writes the packets of every
reply still needed (packets/<role>/<name>.md, the reply goes to
replies/<role>/<name>.json) and the log. `pool` writes the adjudicator packets from
the top-5 lists of `run v1-trial`. The work folder defaults to data/raw/real_vault
(git-ignored); a trial passes a scratch folder and a scratch --out.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from lrr.next.real_vault import prompts
from lrr.next.real_vault.decide import decide
from lrr.next.real_vault.draw import candidates, draw, next_candidate
from lrr.next.real_vault.figures import pool_rows
from lrr.next.real_vault.notes import RealVault, check_checkout, load_real_vault
from lrr.next.real_vault.questions import duplicate_map, load_real_questions
from lrr.next.real_vault.settings import (
    CHECKOUT,
    DOCS_COMMIT,
    DOCS_ROOT,
    DRAW_SEED,
    DUPLICATE_WORDS,
    NINE,
    PLAN,
    QUESTIONS_DIR,
    REPLACE_ORDER,
    WORK_DIR,
)


def load_checked() -> RealVault:
    """The real vault, after checking the checkout against the pinned commit."""
    check_checkout(CHECKOUT, DOCS_COMMIT)
    return load_real_vault(DOCS_ROOT)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def reader(work: Path) -> Callable[[str, str], dict | None]:
    """Read replies/<role>/<name>.json; an absent file is a reply not yet written. A
    file that is not a JSON object stops the protocol with its path."""
    def read(role: str, name: str) -> dict | None:
        path = work / "replies" / role / f"{name}.json"
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise SystemExit(f"{path}: not valid JSON ({error}); fix or rewrite the reply")
        if not isinstance(value, dict):
            raise SystemExit(f"{path}: the reply must be one JSON object")
        return value
    return read


def draw_stage(rv: RealVault, work: Path) -> dict:
    """The seeded draw, made once: a second draw over existing replies is refused."""
    path = work / "draw.json"
    if path.exists():
        raise SystemExit(f"{path} exists: the draw is made once; `check` continues it")
    pools = candidates(rv)
    state = draw(pools, PLAN, DRAW_SEED)
    write_json(path, {**state, "pools": pool_rows(pools, PLAN)})
    print(f"draw: {len(state['slots'])} slots, pools "
          + ", ".join(f"{s} {len(p.pool)}" for s, p in pools.items())
          + f", {len(state['skips'])} skips", flush=True)
    return state


def _replace(state: dict, records: list[dict]) -> tuple[dict, bool]:
    """Draw the next candidate for each discarded slot that has no replacement yet,
    while the type has fewer live slots than planned. Discarded slots give their
    notes back first, and the scarcest type draws first (`REPLACE_ORDER`)."""
    state = {**state, "discarded": sorted(r["slot"] for r in records
                                          if r["status"] == "discarded")}
    replaced = {s["replaces"] for s in state["slots"] if s["replaces"] is not None}
    grew = False
    for record in sorted(records, key=lambda r: (REPLACE_ORDER.index(r["subtype"]),
                                                 r["slot"])):
        if record["status"] != "discarded" or record["slot"] in replaced:
            continue
        subtype = record["subtype"]
        live = sum(1 for r in records if r["subtype"] == subtype and r["status"] != "discarded")
        if live >= state["plan"][subtype]["n"]:
            continue
        state, slot = next_candidate(state, subtype, replaces=record["slot"])
        if slot is None:
            state = {**state, "exhausted": sorted({*state.get("exhausted", []), subtype})}
        else:
            grew = True
    return state, grew


def _packet(need: dict, slot: dict, rv: RealVault, work: Path,
            duplicates: dict[str, list[str]]) -> str:
    reply = work / "replies" / need["role"] / f"{need['name']}.json"
    role = need["role"]
    if role == "writer":
        return prompts.writer_packet(slot, rv.raw, reply, need["retry"])
    if role in ("answerer", "necessity"):
        return prompts.answerer_packet(need["question"], need["notes"], rv.raw, reply,
                                       necessity=role == "necessity")
    if role == "comparer":
        return prompts.comparer_packet(need["question"], need["answer"], need["gold"], reply)
    evidence = need["evidence"]
    near = sorted({d for group in evidence for n in group for d in duplicates[n]}
                  - {n for group in evidence for n in group})
    paths = {note: rv.vault.root / rv.vault.notes[note].path for note in rv.vault.notes}
    return prompts.challenger_packet(need["question"], need["answer"], evidence, near, paths,
                                     reply)


def check_stage(rv: RealVault, work: Path) -> list[dict]:
    """Decide every slot, replace discarded ones, write packets and the log."""
    state = json.loads((work / "draw.json").read_text(encoding="utf-8"))
    read, raw, titles = reader(work), rv.raw, set(rv.raw)
    while True:
        records = [decide(slot, read, raw, titles) for slot in state["slots"]]
        state, grew = _replace(state, records)
        if not grew:
            break
    write_json(work / "draw.json", state)
    duplicates = duplicate_map(raw, DUPLICATE_WORDS)
    slots = {s["slot"]: s for s in state["slots"]}
    needed = Counter()
    for record in records:
        for need in record["needs"]:
            path = work / "packets" / need["role"] / f"{need['name']}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_packet(need, slots[record["slot"]], rv, work, duplicates),
                            encoding="utf-8")
            needed[need["role"]] += 1
    lines = [json.dumps({k: v for k, v in r.items() if k != "needs"}, ensure_ascii=False)
             for r in records]
    (work / "log.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    status = Counter(r["status"] for r in records)
    print(f"check: {len(records)} slots, kept {status['kept']}, discarded "
          f"{status['discarded']}, waiting {status['waiting']}; packets "
          + (", ".join(f"{role} {n}" for role, n in sorted(needed.items())) or "none")
          + (f"; pools ran out: {', '.join(state['exhausted'])}" if state.get("exhausted")
             else ""), flush=True)
    return records


def pool_stage(rv: RealVault, work: Path, out: Path, partial: bool = False
               ) -> dict[str, list[str]]:
    """Adjudicator packets: for each v1 question with groups of written spans, every
    non-evidence note in the top 5 of any of the nine methods, without method names.
    Top-5 lists of fewer methods (a `v1-trial --methods` run) pass only a trial."""
    tops: dict[str, set[str]] = {}
    ran: dict[str, set[str]] = {}
    for line in (work / "pool" / "v1_top5.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        tops.setdefault(row["id"], set()).update(row["top5"])
        ran.setdefault(row["id"], set()).add(row["method"])
    shown: dict[str, list[str]] = {}
    for q in load_real_questions("1", out):
        if q["spans"] is None:
            continue
        if q["id"] not in tops:
            raise SystemExit(f"{q['id']}: no top-5 lists; run `run v1-trial` on this v1 file")
        lacking = sorted(set(NINE) - ran[q["id"]])
        if lacking and not partial:
            raise SystemExit(f"{q['id']}: top-5 lists lack {len(lacking)} of the nine methods "
                             f"({', '.join(lacking)}); run `run v1-trial` without --methods")
        evidence = {n for group in q["evidence"] for n in group}
        notes = sorted(tops[q["id"]] - evidence)
        shown[q["id"]] = notes
        if not notes:
            continue
        groups = [[rv.raw[s["note"]][s["start"]:s["end"]] for s in group[:1]]
                  for group in q["spans"]]
        reply = work / "replies" / "adjudicator" / f"{q['id']}.json"
        text = prompts.adjudicator_packet(q["question"], q["answer"][0], q["reference"], groups,
                                          notes, rv.raw, reply)
        path = work / "packets" / "adjudicator" / f"{q['id']}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    write_json(work / "pool" / "shown.json", shown)
    print(f"pool: {len(shown)} questions, {sum(1 for n in shown.values() if n)} adjudicator "
          f"packets, {sum(len(n) for n in shown.values())} notes to judge", flush=True)
    return shown


def main(argv: list[str] | None = None) -> None:
    from lrr.next.real_vault.assemble import assemble_stage, parse_models

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("draw", "check", "assemble", "pool"))
    parser.add_argument("--work", type=Path, default=WORK_DIR,
                        help="packets, replies, draw state and log (git-ignored)")
    parser.add_argument("--out", type=Path, default=QUESTIONS_DIR,
                        help="where the question files and the log are written")
    parser.add_argument("--version", choices=("1", "2"), help="assemble: v1 or v2")
    parser.add_argument("--model", action="append", default=[],
                        help="assemble: ROLE=NAME for every agent role used")
    parser.add_argument("--vendor", help="assemble: the vendor of every model used")
    parser.add_argument("--partial", action="store_true",
                        help="assemble: allow waiting slots or missing adjudications; "
                        "pool: allow top-5 lists of fewer than nine methods (trial)")
    args = parser.parse_args(argv)
    rv = load_checked()
    if args.stage == "draw":
        draw_stage(rv, args.work)
        check_stage(rv, args.work)
    elif args.stage == "check":
        check_stage(rv, args.work)
    elif args.stage == "pool":
        pool_stage(rv, args.work, args.out, args.partial)
    else:
        if args.version is None or args.vendor is None:
            parser.error("assemble needs --version and --vendor")
        assemble_stage(rv, args.work, args.out, args.version, parse_models(args.model),
                       args.vendor, args.partial)


if __name__ == "__main__":
    main()
