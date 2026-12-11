from lrr.store import ContextStore, append_row, read_rows


def test_a_text_is_written_once_and_found_again_after_reload(tmp_path):
    path = tmp_path / "deep" / "contexts.jsonl"
    store = ContextStore(path)
    first = store.put("[Alpha]\nkiwi")
    assert store.put("[Alpha]\nkiwi") == first
    other = store.put("[Beta]\nbanana")
    assert other != first
    assert len(path.read_text().splitlines()) == 2
    reloaded = ContextStore(path)
    assert reloaded.get(first) == "[Alpha]\nkiwi"
    assert reloaded.put("[Beta]\nbanana") == other
    assert len(path.read_text().splitlines()) == 2


def test_rows_round_trip_and_a_missing_file_reads_as_empty(tmp_path):
    path = tmp_path / "rows.jsonl"
    assert read_rows(path) == []
    append_row(path, {"id": "F001", "em": 1.0})
    append_row(path, {"id": "F002", "note": "café"})
    assert read_rows(path) == [{"id": "F001", "em": 1.0}, {"id": "F002", "note": "café"}]
