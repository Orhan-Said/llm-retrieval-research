import json

from lrr import env
from lrr.next import common, environment


def test_the_follow_up_record_adds_the_two_bm25_servers_to_the_published_three(monkeypatch):
    monkeypatch.setattr(env, "sh", lambda *command: command[-1] if "inspect" in command else "")
    record = environment.collect()
    assert list(record["containers"]) == [
        "lrr-postgres-1", "lrr-qdrant-1", "lrr-neo4j-1",
        "lrr-postgres-textsearch-1", "lrr-paradedb-1"]
    assert record["containers"]["lrr-paradedb-1"] == {
        "image": "lrr-paradedb-1", "image_id": "lrr-paradedb-1"}
    assert sorted(record["models"]["embedders"]) == [
        "bge-base", "bge-base-noinst", "bge-small", "e5-base"]


def test_the_follow_up_record_is_a_file_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(env, "sh", lambda *_command: "")
    monkeypatch.setattr(env, "code_version", lambda: "c0de")
    monkeypatch.setenv(common.RESULTS_ENV, str(tmp_path))
    path = environment.main()
    assert path == tmp_path / "environment_next.json"
    assert json.loads(path.read_text())["code"] == "c0de"
    assert [p.name for p in tmp_path.iterdir()] == ["environment_next.json"]
