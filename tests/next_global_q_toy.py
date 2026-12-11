"""Stand-ins for the global_q tests: a fake generator that accounts for its calls the way
`lrr.llm.record` does, a toy partition of the four-note toy vault, toy summaries, and
toy questions, all small enough that every expected value can be worked out by hand."""

from lrr import llm
from lrr.llm import Call
from lrr.next import common

V1 = {"code": "aaaa111111", "commit": "abc1234"}
SLUG = "global_q"
PARTITION = "p" * 64
# C0: the linked notes and the lone Beta; C1 splits the first in two.
C0 = [["Alpha", "Delta", "Gamma"], ["Beta"]]
C1 = [["Alpha", "Gamma"], ["Delta"], ["Beta"]]


class RecordingAsk:
    """Replays scripted replies, keeps what it was sent and in which order, and records
    each call in the running question's recorder as `lrr.llm.record` does, so a question
    that fails halfway still accounts for what it paid. A reply that is an exception
    instance is raised instead of returned."""

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.seen: list[tuple[list, str]] = []

    async def __call__(self, messages, purpose, model="fake"):
        self.seen.append((messages, purpose))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        call = Call(purpose, "fake", 100, 0, 0, 20, 0.5, 0.002)
        calls = llm._RECORDER.get()
        if calls is not None:
            calls.append(call)
        return reply, call

    def human(self, index: int) -> str:
        """The human message of the call at `index`, as text."""
        message = dict(self.seen[index][0])["human"]
        return message if isinstance(message, str) else " ".join(b["text"] for b in message)


def write_partition(corpus: str = "toy") -> None:
    rows = [{"level": "C0", "community": i, "parent": None, "members": members,
             "notes": len(members), "tokens": 20 * len(members), "divisions": [0],
             "vault_sha": "toy", "partition_sha": PARTITION, **V1}
            for i, members in enumerate(C0)]
    parents = [0, 0, 1]
    rows += [{"level": "C1", "community": i, "parent": parents[i], "members": members,
              "notes": len(members), "tokens": 20 * len(members), "divisions": [0],
              "vault_sha": "toy", "partition_sha": PARTITION, **V1}
             for i, members in enumerate(C1)]
    common.write_rows(SLUG, f"communities__{corpus}", rows)


def summary_rows(level: str, target: int, set_no: int, texts: list[str],
                 usd: float = 0.002) -> list[dict]:
    members = C1 if level == "C1" else C0
    return [{"level": level, "target": target, "set": set_no, "community": i,
             "members": members[i], "summary": text, "summary_tokens": 5, "usd": usd,
             "partition_sha": PARTITION, **V1} for i, text in enumerate(texts)]


def write_summaries(corpus: str, level: str, target: int, set_no: int,
                    texts: list[str]) -> None:
    common.write_rows(SLUG, f"summaries__{corpus}__{level}__t{target}__s{set_no}",
                      summary_rows(level, target, set_no, texts))


def question(qid: str, text: str, answer: list[str], kind: str = "number",
             family: str = "incidents", scope: str = "corpus", vocab: str | None = None,
             counts: dict | None = None) -> dict:
    return {"id": qid, "scope": scope, "family": family, "type": "global",
            "subtype": family, "kind": kind, "answer_kind": kind, "question": text,
            "answer": answer, "counts": counts, "vocab": vocab, "threshold": None,
            "reference": f"The answer is {'; '.join(answer)}.", "evidence": [["Gamma"]],
            "alt_evidence": [], "scope_notes": ["Gamma"], "division": None,
            "structural": False, "all_vocab_f1": None}


QUESTIONS = [
    question("GC01", "How many incidents mention mango?", ["1"]),
    question("GC02", "How many projects mention kiwi?", ["2"], family="severity"),
    question("GT01", "What are the recurring causes of incidents here?",
             ["a stale DNS record"], kind="theme", family="cause", vocab="root_causes"),
]


def write_questions(corpus: str = "toy", questions: list[dict] | None = None) -> list[dict]:
    rows = [q | V1 for q in (questions or QUESTIONS)]
    common.write_rows(SLUG, f"questions__{corpus}", rows)
    return rows
