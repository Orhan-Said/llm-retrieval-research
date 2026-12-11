import json

from lrr import musique
from lrr.store import read_rows


def test_musique_slice_is_built_from_the_checked_download(tmp_path, monkeypatch):
    def record(i, hops):
        return {"id": f"{hops}hop__{i}", "question": f"Q{i}?", "answer": f"A{i}",
                "answer_aliases": [f"a{i}"], "answerable": True,
                "paragraphs": [{"title": f"T{i}-{p}", "paragraph_text": f"text {i} {p}"}
                               for p in range(3)],
                "question_decomposition": [{"paragraph_support_idx": s} for s in range(hops)]}

    source = tmp_path / "dev.jsonl"
    records = [record(i, 2) for i in range(4)] + [record(9, 3)]
    records.append({**record(5, 2), "answerable": False})
    source.write_text("".join(json.dumps(r) + "\n" for r in records))
    monkeypatch.setattr(musique, "download", lambda: source)
    monkeypatch.setattr(musique, "ROOT", tmp_path)
    monkeypatch.setattr(musique, "PER_HOP", {2: 2, 3: 1})
    (tmp_path / "data" / "questions").mkdir(parents=True)
    summary = musique.build()
    assert summary == {"source_records": 6, "questions": 3, "paragraphs": 9,
                       "hops": {2: 2, 3: 1}}
    assert musique.build() == summary  # same seed, same slice
    questions = read_rows(tmp_path / "data" / "questions" / "musique.jsonl")
    assert [q["subtype"] for q in questions] == ["2hop", "2hop", "3hop"]
    last = questions[-1]
    assert last["answer"] == ["A9", "a9"]
    assert last["evidence"] == [[musique.doc_id("T9-0", "text 9 0")],
                                [musique.doc_id("T9-1", "text 9 1")],
                                [musique.doc_id("T9-2", "text 9 2")]]
    assert all("5" not in q["question"] for q in questions)  # the unanswerable record is left out
    paragraphs = read_rows(tmp_path / "data" / "musique" / "paragraphs.jsonl")
    assert paragraphs[0]["text"].startswith("# T")


def test_doc_id_ignores_quotation_marks_dashes_and_whitespace():
    plain = musique.doc_id("Lovin' You", "\"Lovin' You\" is a number-one hit.")
    assert plain == "Lovin' You [9b46fe86]"
    assert musique.doc_id("Lovin’ You", "``Lovin 'You ''is a number - one  hit.") == (
        "Lovin’ You [9b46fe86]")
    assert musique.doc_id("Lovin' You", "“Lovin’ You” is a number–one hit.") == plain


def test_doc_id_keeps_paragraphs_apart_when_a_word_or_digit_differs():
    assert musique.doc_id("World Series", "Won in 1909.") != musique.doc_id(
        "World Series", "Won in 1908.")
    assert musique.doc_id("Song", "A number-one hit.") != musique.doc_id(
        "Song", "A number-one song.")


def test_paragraphs_that_differ_only_in_punctuation_become_one_document(tmp_path, monkeypatch):
    first = "\"Just Got Started Lovin' You\" is a song. It became a number-one hit."
    twin = "``Just Got Started Lovin 'You ''is a song. It became a number - one hit."
    other = "\"Just Got Started Lovin' You\" is a song. It became a number-two hit."

    def record(i, text, title="Lovin' You"):
        return {"id": f"2hop__{i}", "question": f"Q{i}?", "answer": f"A{i}",
                "answerable": True,
                "paragraphs": [{"title": title, "paragraph_text": text},
                               {"title": f"T{i}", "paragraph_text": f"text {i}"}],
                "question_decomposition": [{"paragraph_support_idx": 0},
                                           {"paragraph_support_idx": 1}]}

    source = tmp_path / "dev.jsonl"
    records = [record(1, first), record(2, twin), record(3, other),
               record(4, twin, title="Lovin\u2019 You")]
    source.write_text("".join(json.dumps(r) + "\n" for r in records))
    monkeypatch.setattr(musique, "download", lambda: source)
    monkeypatch.setattr(musique, "ROOT", tmp_path)
    monkeypatch.setattr(musique, "PER_HOP", {2: 4})
    (tmp_path / "data" / "questions").mkdir(parents=True)
    summary = musique.build()
    assert summary["paragraphs"] == 6
    paragraphs = {p["id"]: p["text"] for p in
                  read_rows(tmp_path / "data" / "musique" / "paragraphs.jsonl")}
    rows = read_rows(tmp_path / "data" / "questions" / "musique.jsonl")
    questions = {q["path"][0]: q for q in rows}
    copies = {"2hop__1": ("Lovin' You", first), "2hop__2": ("Lovin' You", twin),
              "2hop__4": ("Lovin\u2019 You", twin)}
    kept = next(q["path"][0] for q in rows if q["path"][0] in copies)  # first copy seen
    title, text = copies[kept]
    merged = musique.doc_id(title, text)
    for record_id in copies:
        assert questions[record_id]["evidence"][0] == [merged], record_id
    assert questions["2hop__3"]["evidence"][0] == [musique.doc_id("Lovin' You", other)]
    assert questions["2hop__3"]["evidence"][0] != [merged]
    assert paragraphs[merged] == f"# {title}\n\n{text}"
    assert all(t in paragraphs for q in questions.values() for g in q["evidence"] for t in g)
