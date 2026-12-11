from lrr import env, judge, llm


def test_judges_used_are_read_from_the_judge_files_written(tmp_path):
    for name in ("vault-S__dense__r0__gpt-5.4-nano.jsonl", "vault-S__bm25__r0__gpt-5.4-nano.jsonl",
                 "vault-S__dense__r0__gpt-5.4-mini.jsonl"):
        (tmp_path / name).write_text("")
    assert env.judges_used(tmp_path) == ["gpt-5.4-mini", "gpt-5.4-nano"]
    assert env.judges_used(tmp_path / "missing") == []


def test_the_generator_and_judge_come_from_the_code_that_calls_them(tmp_path, monkeypatch):
    monkeypatch.setattr(env, "sh", lambda *_command: "")
    monkeypatch.setattr(llm, "GENERATOR", "test-generator")
    monkeypatch.setattr(llm, "THINKING", "test thinking setting")
    monkeypatch.setattr(judge, "JUDGE", "test-judge")
    monkeypatch.setattr(judge, "OUT", tmp_path)
    (tmp_path / "vault-S__dense__r0__test-judge.jsonl").write_text("")
    (tmp_path / "vault-S__dense__r0__second-judge.jsonl").write_text("")
    models = env.collect()["models"]
    assert models["generator"] == {"model": "test-generator", "settings": "test thinking setting",
                                   "max_tokens": 16_000}
    assert models["judge"] == {"model": "test-judge", "also_used": ["second-judge"]}


def test_the_record_names_the_code_version_the_way_the_rows_do(monkeypatch):
    monkeypatch.setattr(env, "sh", lambda *_command: "")
    monkeypatch.setattr(env, "code_version", lambda: "c0de+dirty.1234abcd")
    record = env.collect()
    assert (record["code"], record["git_commit"]) == ("c0de+dirty.1234abcd", "")
