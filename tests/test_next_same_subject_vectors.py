"""The cached-vector check of the same_subject follow-up (lrr.next.same_subject.vectors):
the cache path against lrr.embed.embed, the comparison, the statuses, the rows and the
command line. Nothing here loads a model or reads the real embedding cache."""

import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest
from next_same_subject_toy import retrieval

from lrr import embed as embed_module
from lrr.corpus import Chunk
from lrr.next import common
from lrr.next.same_subject import build, index, summary, vectors

STAMP = {"code": "codeV", "commit": "cV", "at": "2026-12-10T00:00:00+00:00", "load1": 1.5}


def chunk(doc: str, position: int, text: str) -> Chunk:
    return Chunk(f"{doc}#{position}", doc, position, text, 1)


def arr(*rows: list[float]) -> np.ndarray:
    return np.asarray(rows, dtype=np.float32)


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    folder = tmp_path / "embeddings"
    monkeypatch.setattr(embed_module, "CACHE", folder)
    return folder


def write_vault(root, notes: dict[str, str]):
    for name, text in notes.items():
        path = root / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {name.split('/')[-1]}\n\n{text}\n", encoding="utf-8")
    return root


def test_cache_path_names_the_file_embed_writes(cache_dir, monkeypatch):
    stub = SimpleNamespace(encode=lambda texts, **_: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(embed_module, "_model", lambda name: stub)
    texts = ["alpha chunk", "beta chunk", "gamma chunk"]
    assert embed_module.embed(texts, "bge-base").shape == (3, 2)
    assert sorted(p.name for p in cache_dir.iterdir()) == [vectors.cache_path(texts).name]
    assert vectors.cache_path(texts, "bge-base").parent == cache_dir
    assert len(vectors.cache_path(texts).stem) == len("bge-base-") + 24
    assert vectors.cache_path(texts[::-1]) != vectors.cache_path(texts)  # order counts


def test_chunk_texts_are_the_ones_the_index_embeds(tmp_path, monkeypatch):
    words = ("amber", "basalt", "cobalt", "dune", "ember", "fjord", "garnet")
    long = " ".join(f"{words[i % 7]}{i}" for i in range(600))  # no sentence to break at
    root = write_vault(tmp_path / "v", {"b/Beta": long, "a/Alpha": "Alpha."})
    seen: list[list[str]] = []

    def capture(texts, *_, **__):
        seen.append(list(texts))
        return np.zeros((len(texts), 2), dtype=np.float32)

    monkeypatch.setattr(index, "embed", capture)
    monkeypatch.setattr(index.methods, "make_parent_doc", lambda children: None)
    index.timed_index("v", root, graph=False)
    index.variant_registry("v", root)["parent_doc"]()
    texts = {level: [c.text for c in vectors.chunks_of(root, split)]
             for level, split in vectors.LEVELS.items()}
    assert seen == [texts["chunk"], texts["child"]]
    assert vectors.LEVELS == {"chunk": (256, 32), "child": (64, 16)}
    assert vectors.chunks_of(root)[0].doc == "Alpha"
    # The note is long enough that one token less of size or overlap moves the chunks.
    for split in ((255, 32), (256, 31), (63, 16), (64, 15)):
        assert [c.text for c in vectors.chunks_of(root, split)] not in texts.values()


REF = [chunk("S1", 0, "one"), chunk("S1", 1, "two"), chunk("S2", 0, "dup"),
       chunk("S3", 0, "dup")]
REF_V = arr([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0])


def measures(small, compared, identical, gap, cosine=None):
    return {"small_chunks": small, "compared": compared, "identical": identical,
            "max_abs_diff": gap, "min_cosine": cosine}


@pytest.mark.parametrize(("grown", "vecs", "expected"), [
    (REF, REF_V.copy(), measures(4, 4, 4, 0.0, 1.0)),
    # S1#1 changed its text; X9 repeats an S text but is not an S note.
    ([chunk("S1", 0, "one"), chunk("S1", 1, "changed"), chunk("X9", 0, "two"), *REF[2:]],
     arr([1, 0, 0], [5, 5, 5], [0, 1, 0], [0, 0, 1], [1, 0, 0]), measures(4, 3, 3, 0.0, 1.0)),
    # "dup" is the text of S2#0 and S3#0, whose vectors differ: swapping them shows.
    (REF, arr([1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]), measures(4, 4, 2, 1.0, 0.0)),
    ([chunk("X9", 0, "one")], arr([1, 0, 0]), measures(0, 0, 0, None)),
    (REF[:1], arr([1, -0.0, 0]), measures(1, 1, 0, 0.0, 1.0)),  # -0.0 is other bits
])
def test_compare(grown, vecs, expected):
    assert vectors.compare(grown, vecs, REF, REF_V) == expected


def test_one_row_off_by_a_known_amount_in_any_block_leaves_the_inputs_alone():
    grown = [chunk("X9", 0, "extra"), *REF]
    vecs = arr([0, 1, 0], [1, 0.25, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0])
    before = (vecs.copy(), REF_V.copy(), list(grown), list(REF))
    for block in (1, 3, vectors.BLOCK):
        assert vectors.compare(grown, vecs, REF, REF_V, block) == {
            "small_chunks": 4, "compared": 4, "identical": 3, "max_abs_diff": 0.25,
            "min_cosine": pytest.approx(0.970142500145332)}
    assert np.array_equal(vecs, before[0]) and np.array_equal(REF_V, before[1])
    assert (grown, REF) == before[2:]


@pytest.mark.parametrize(("measured", "reference", "expected"), [
    (measures(430, 430, 430, 0.0), 430, "identical"),
    (measures(1, 1, 1, 0.0), 430, "partial"),  # a vault holding 1 of 430 vault-S chunks
    (measures(430, 429, 429, 0.0), 430, "partial"),  # one vault-S chunk changed its text
    (measures(431, 430, 430, 0.0), 430, "partial"),  # a vault-S note grew a chunk
    (measures(430, 430, 429, 5e-7), 430, "within_tolerance"),
    (measures(430, 430, 429, 2e-6), 430, "differs"),
    (measures(1, 1, 0, 0.5), 430, "differs"),  # a gap outranks the shortfall
    (measures(430, 430, 0, float("nan")), 430, "differs"),
    (measures(0, 0, 0, None), 430, "nothing_compared"),
    (measures(9, 5, 5, 0.0), None, "identical"),  # a base needs no coverage
    (measures(9, 5, 4, 1e-7), None, "within_tolerance"),
])
def test_status_of(measured, reference, expected):
    assert vectors.status_of(measured, reference) == expected


S_NOTES = {"people/Ann": "Ann runs Project Vluho.", "projects/Vluho": "Vluho is a project."}


def by_text(chunks):
    """A stand-in embedding: the same text always gets the same vector."""
    return np.asarray([list(hashlib.sha256(c.text.encode()).digest()[:4]) for c in chunks],
                      dtype=np.float32)


def vault(tmp_path, name, notes, make=by_text):
    """A vault folder and, at both levels, cached vectors where embed would put them."""
    root = write_vault(tmp_path / name, notes)
    for split in vectors.LEVELS.values():
        chunks = vectors.chunks_of(root, split)
        path = vectors.cache_path([c.text for c in chunks])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray(make(chunks), dtype=np.float32))
    return root


def statuses(rows, field="status"):
    return [(r["corpus"], r["level"], r[field]) for r in rows]


def facts(path):
    """What `file_facts` must say of a file, worked out here on its own."""
    mtime = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
    return {"cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "cache_bytes": path.stat().st_size, "cache_mtime": mtime}


def test_rows_of_a_check(tmp_path, cache_dir):
    s_root = vault(tmp_path, "S", S_NOTES)
    grown = vault(tmp_path, "grown", {**S_NOTES, "places/Rome": "Rome office."})
    sha = build.digest(build.read_files(grown))
    uncached = write_vault(tmp_path / "u", {"x/Y": "y."})
    rows = vectors.check([vectors.Corpus("vault-S", s_root, False, None),
                          vectors.Corpus("vault-grown", grown, True, sha),
                          vectors.Corpus("vault-absent", tmp_path / "no", True, "d4"),
                          vectors.Corpus("vault-uncached", uncached, True, None)], STAMP)
    assert [s for _, _, s in statuses(rows)] == [
        "reference", "reference", "identical", "identical", "missing_vault",
        "missing_vault", "missing_cache", "missing_cache"]
    s_path = vectors.cache_path([c.text for c in vectors.chunks_of(s_root)])
    g_path = vectors.cache_path([c.text for c in vectors.chunks_of(grown)])
    none = dict.fromkeys(vectors.MEASURED)
    tail = {"tolerance": 1e-6, "embedder": "bge-base", **STAMP}
    assert rows[0] == {
        "corpus": "vault-S", "level": "chunk", "split": [256, 32], "status": "reference",
        "fresh": False, **none, "chunks": 2, "cache_file": s_path.name,
        **facts(s_path), "reference_chunks": 2, "vault_sha256": None,
        "vault_sha256_ok": None, **tail}
    assert rows[2] == {
        "corpus": "vault-grown", "level": "chunk", "split": [256, 32], "status": "identical",
        "fresh": True, **none, "chunks": 3, "cache_file": g_path.name,
        **facts(g_path), "reference_chunks": 2, "small_chunks": 2,
        "compared": 2, "identical": 2, "max_abs_diff": 0.0,
        "min_cosine": pytest.approx(1.0, abs=1e-15), "reference_file": s_path.name,
        "reference_sha256": facts(s_path)["cache_sha256"], "vault_sha256": sha, "vault_sha256_ok": True, **tail}
    assert rows[0]["cache_bytes"] == 128 + 2 * 4 * 4  # .npy header, 2 rows of 4 float32
    assert rows[3]["split"] == [64, 16] and rows[3]["status"] == "identical"
    assert rows[4]["chunks"] is None and rows[4]["vault_sha256_ok"] is None
    assert rows[6]["chunks"] == 1 and rows[6]["compared"] is None
    json.dumps(rows)  # every field is plain JSON


def test_statuses_that_stop_or_limit_a_comparison(tmp_path, cache_dir):
    def grown(name):  # its own text list, so its own cache file
        return {**S_NOTES, "places/Rome": f"Rome office {name}."}

    corpora = [
        ("vault-S", vault(tmp_path, "S", S_NOTES), None),
        ("vault-diff", vault(tmp_path, "d", grown("d"), lambda c: by_text(c) + .5), None),
        ("vault-part", vault(tmp_path, "p", {"people/Ann": S_NOTES["people/Ann"]}), None),
        ("vault-same", vault(tmp_path, "s2", S_NOTES), None),
        ("vault-wide", vault(tmp_path, "w", grown("w"), lambda c: np.zeros((len(c), 5))), None),
        ("vault-short", vault(tmp_path, "h", grown("h"), lambda c: np.zeros((1, 4))), None),
        ("vault-other", vault(tmp_path, "o", {"x/Other": "other text."}), None),
        ("vault-moved", vault(tmp_path, "m", grown("m")), "not-its-sha"),
    ]
    rows = vectors.check([vectors.Corpus(label, root, True, sha)
                          for label, root, sha in corpora], STAMP)
    chunk_rows = [r for r in rows if r["level"] == "chunk"]
    assert [(r["corpus"], r["status"]) for r in chunk_rows] == [
        ("vault-S", "reference"), ("vault-diff", "differs"), ("vault-part", "partial"),
        ("vault-same", "same_file"), ("vault-wide", "bad_shape"),
        ("vault-short", "bad_shape"), ("vault-other", "nothing_compared"),
        ("vault-moved", "vault_changed")]
    assert [r["status"] for r in rows if r["level"] == "child"] == [
        r["status"] for r in chunk_rows]
    assert (chunk_rows[1]["max_abs_diff"], chunk_rows[1]["identical"]) == (0.5, 0)
    assert (chunk_rows[2]["compared"], chunk_rows[2]["reference_chunks"]) == (1, 2)
    assert chunk_rows[7]["identical"] == 2 and chunk_rows[7]["vault_sha256_ok"] is False
    assert vectors.failures(chunk_rows[:3]) == [
        "vault-diff chunk: differs, base None", "vault-part chunk: partial, base None"]


def test_without_the_reference_nothing_is_compared(tmp_path, cache_dir):
    s_root = write_vault(tmp_path / "S", S_NOTES)
    grown = vault(tmp_path, "g", {**S_NOTES, "places/Rome": "Rome office."})
    rows = vectors.check([vectors.Corpus("vault-S", s_root, False, None),
                          vectors.Corpus("vault-g", grown, True, None)], STAMP)
    assert [s for _, _, s in statuses(rows)] == [
        "missing_cache", "missing_cache", "missing_reference", "missing_reference"]
    assert rows[2]["compared"] is None and rows[2]["chunks"] == 3
    with pytest.raises(ValueError, match="vault-S first"):
        vectors.check([vectors.Corpus("vault-L", tmp_path, False, None)], STAMP)


def test_a_variant_is_also_held_against_its_published_base(tmp_path, cache_dir):
    big = {**S_NOTES, "places/Rome": "Rome office.", "places/Oslo": "Oslo office."}

    def oslo_off(chunks):
        vecs = by_text(chunks)
        return vecs + np.asarray([[.5 * c.doc.startswith("Oslo")] * 4 for c in chunks])

    mention = vault(tmp_path, "mL", {**big, "places/Rome": "Rome office. Project Vluho."},
                    oslo_off)
    rows = vectors.check([
        vectors.Corpus("vault-S", vault(tmp_path, "S", S_NOTES), False, None),
        vectors.Corpus("vault-L", l_root := vault(tmp_path, "L", big), False, None),
        vectors.Corpus("vault-mention-text-L", mention, True, None),
        vectors.Corpus("vault-mention-text-XL-d25", mention, True, None),
        vectors.Corpus("vault-same-text-L", l_root, True, None)], STAMP)
    assert statuses(rows) == [
        ("vault-S", "chunk", "reference"), ("vault-S", "child", "reference"),
        ("vault-L", "chunk", "identical"), ("vault-L", "child", "identical"),
        ("vault-mention-text-L", "chunk", "identical"),
        ("vault-mention-text-L", "child", "identical"),
        ("vault-mention-text-XL-d25", "chunk", "identical"),  # a sweep: no child index
        ("vault-same-text-L", "chunk", "identical"), ("vault-same-text-L", "child", "identical")]
    assert [s for _, _, s in statuses(rows, "base_status")] == [
        None, None, None, None, "differs", "differs", "missing_base", "same_file", "same_file"]
    # Ann, Oslo and Vluho are shared with vault-L; Rome changed its text.
    assert [(r["base"], r["base_compared"], r["base_identical"], r["base_max_abs_diff"])
            for r in rows[4:7]] == [("vault-L", 3, 2, 0.5), ("vault-L", 3, 2, 0.5),
                                    ("vault-XL", None, None, None)]
    assert rows[4]["base_sha256"] == rows[2]["cache_sha256"]
    assert len(vectors.failures(rows)) == 5


def vaults_rows(folder, *pairs):
    (folder / "vaults").mkdir(parents=True, exist_ok=True)
    for label, sha in pairs:
        with (folder / "vaults" / f"{label}.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps({"label": label, "sha256": sha}) + "\n")
    return folder


def test_corpora_are_the_published_vaults_then_the_variants_in_settings_order(tmp_path):
    # Settings put mention-text-XL before mention-link-XL; the alphabet does not.
    rows_dir = vaults_rows(tmp_path / "raw", ("vault-same-text-L", "s1"),
                           ("vault-mention-link-XL", "s2"), ("vault-mention-text-XL", "s3"),
                           ("vault-mention-text-XL", "s3"))
    found = vectors.corpora_of(tmp_path / "vaults", rows_dir)
    assert [(c.label, c.fresh, c.sha256) for c in found] == [
        ("vault-S", False, None), ("vault-L", False, None), ("vault-XL", False, None),
        ("vault-mention-text-XL", True, "s3"), ("vault-mention-link-XL", True, "s2"),
        ("vault-same-text-L", True, "s1")]
    assert found[0].root == vectors.PUBLISHED["vault-S"]
    assert found[3].root == tmp_path / "vaults" / "mention-text-XL"
    assert vectors.corpora_of(tmp_path / "vaults", tmp_path / "none")[-1].label == "vault-XL"
    vaults_rows(rows_dir, ("vault-same-text-L", "s9"))
    with pytest.raises(ValueError, match="more than one sha256 for vault-same-text-L"):
        vectors.corpora_of(tmp_path / "vaults", rows_dir)


def test_table_lines_keep_the_compared_fields():
    row = {"corpus": "vault-L", "level": "chunk", "split": [256, 32], "status": "identical",
           **dict.fromkeys(vectors.MEASURED, 7), "fresh": False, "tolerance": 1e-6,
           "vault_sha256": None, "vault_sha256_ok": None, "embedder": "bge-base", **STAMP}
    line = vectors.table_lines([row])[0]
    assert list(line) == [
        "corpus", "level", "status", "fresh", "chunks", "reference_chunks", "small_chunks",
        "compared", "identical", "max_abs_diff", "min_cosine", "base", "base_status",
        "base_compared", "base_identical", "base_max_abs_diff", "tolerance", "cache_file",
        "cache_sha256", "cache_mtime", "reference_sha256", "base_sha256", "vault_sha256",
        "vault_sha256_ok", "embedder", "code", "commit"]
    assert (line["corpus"], line["status"], line["compared"], line["code"]) == (
        "vault-L", "identical", 7, "codeV")


def test_the_raw_file_is_not_read_by_the_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw")
    toy_rows = retrieval()
    common.write_rows("same_subject", "retrieval/vault-mention-text-XL__graph_expand__bge-base",
                      toy_rows)
    common.write_rows("same_subject", vectors.RAW_NAME,
                      [{"corpus": "vault-S", "status": "reference", **STAMP}])
    assert common.raw_names("same_subject") == [
        "retrieval/vault-mention-text-XL__graph_expand__bge-base", "vectors"]
    loaded = summary.load()
    assert all(row["code"] == "codeA" for rows in loaded.values() for row in rows)
    assert sum(len(rows) for rows in loaded.values()) == len(toy_rows)
    # The one-stamp check sees only codeA, though the vectors file says codeV.
    assert summary.check_code(loaded, dev=False)["code"] == "codeA"


def point_at(tmp_path, monkeypatch, published, label, code="codeV"):
    root = tmp_path / "vaults" / label.removeprefix("vault-")
    sha = build.digest(build.read_files(root)) if root.exists() else "abc"
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "out" / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "out" / "summary")
    monkeypatch.setattr(vectors, "PUBLISHED", published)
    monkeypatch.setattr(vectors, "run_base", lambda: {**STAMP, "code": code})
    rows_dir = vaults_rows(tmp_path / "rows", (label, sha))
    return ["--vault-root", str(tmp_path / "vaults"), "--vault-rows", str(rows_dir)]


def test_main_refuses_before_any_work(tmp_path, cache_dir, monkeypatch):
    argv = point_at(tmp_path, monkeypatch, {}, "vault-mention-text-T", "codeV+dirty.1")
    with pytest.raises(SystemExit, match="no rows in vectors.jsonl"):
        vectors.main(["--table"])
    vaults_rows(tmp_path / "rows", ("vault-mention-text-T", "other"))  # a second digest
    with pytest.raises(SystemExit, match="more than one sha256 for vault-mention-text-T"):
        vectors.main([*argv, "--dev"])
    monkeypatch.setattr(vectors, "corpora_of", lambda *_: pytest.fail("work started"))
    with pytest.raises(SystemExit, match="uncommitted"):
        vectors.main(argv)
    monkeypatch.setattr(common, "RAW_NEXT", common.REPO_RESULTS / "raw" / "next")
    with pytest.raises(SystemExit, match="LRR_NEXT_RESULTS to a scratch folder"):
        vectors.main([*argv, "--dev"])
    assert not (tmp_path / "out").exists()


def test_main_writes_then_fails_on_a_failed_row(tmp_path, cache_dir, monkeypatch, capsys):
    s_root = vault(tmp_path, "S", S_NOTES)
    write_vault(tmp_path / "vaults" / "mention-text-L", {**S_NOTES, "x/Rome": "Rome."})
    argv = point_at(tmp_path, monkeypatch, {"vault-S": s_root, "vault-L": tmp_path / "noL"},
                    "vault-mention-text-L")
    with pytest.raises(SystemExit, match="check failed for 4 rows: vault-L chunk: "
                                         "missing_vault, base None; vault-L child"):
        vectors.main(argv)
    raw = common.read_rows("same_subject", vectors.RAW_NAME)
    assert [(r["corpus"], r["status"]) for r in raw] == [
        ("vault-S", "reference"), ("vault-S", "reference"), ("vault-L", "missing_vault"),
        ("vault-L", "missing_vault"), *[("vault-mention-text-L", "missing_cache")] * 2]
    table = (tmp_path / "out" / "summary" / "next_same_subject__vectors.csv").read_text()
    assert table.splitlines()[0].startswith("corpus,level,status,fresh,chunks,")
    assert len(table.splitlines()) == 7
    assert "vault-mention-text-L child: missing_cache" in capsys.readouterr().out
    # --table rewrites the table from the raw file alone, if the table is ever lost.
    common.remove_tables("same_subject")
    vectors.main(["--table"])
    assert (tmp_path / "out" / "summary" / "next_same_subject__vectors.csv").read_text() == table


def test_main_passes_when_every_row_agrees(tmp_path, cache_dir, monkeypatch):
    s_root = vault(tmp_path, "S", S_NOTES)
    vault(tmp_path / "vaults", "mention-text-T", {**S_NOTES, "x/Rome": "Rome."})
    argv = point_at(tmp_path, monkeypatch, {"vault-S": s_root}, "vault-mention-text-T")
    assert vectors.main(argv) is None
    raw = common.read_rows("same_subject", vectors.RAW_NAME)
    assert [s for _, _, s in statuses(raw)] == ["reference", "reference", "identical",
                                               "identical"]
    assert raw[2]["base"] is None  # a trial variant's base is vault-S itself
