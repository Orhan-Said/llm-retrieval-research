"""Stand-ins for the link_rank tests: a reranker that counts one link, and notes or
vaults small enough that every expected value can be worked out by hand."""

import numpy as np

from lrr.vault.parse import Vault, VaultNote, load_vault

V1 = {"code": "aaaa111111", "commit": "abc1234"}
V2 = {"code": "bbbb222222", "commit": "def5678"}


def gamma_logits(_question, texts):
    """One logit per text: how often it holds the link [[Gamma]]."""
    return np.array([float(t.count("[[Gamma]]")) for t in texts], dtype=np.float32)


def word_tokens(question, texts):
    """Stands in for the XLM-R tokenizer: words of the question and the text."""
    return [len(question.split()) + len(t.split()) for t in texts]


def note(text: str, title: str = "N") -> VaultNote:
    return VaultNote(title, f"{title}.md", text, text, {})


def hub_vault(tmp_path) -> Vault:
    """Three notes that each link one hub note."""
    for name in ("S1", "S2", "S3"):
        (tmp_path / f"{name}.md").write_text(f"{name} cites [[Hub]].")
    (tmp_path / "Hub.md").write_text("Hub note.")
    return load_vault(tmp_path)


def row(qid: str, kind: str, subtype: str, version: dict, **fields) -> dict:
    """A hand-made raw row of one question."""
    return {"corpus": "vault-S", "id": qid, "type": kind, "subtype": subtype,
            **version, **fields}
