import pytest

from lrr import keys

NAME = "LRR_TEST_KEY"


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    """A stand-in for the repo's .env, so no test ever reads the real one."""
    path = tmp_path / ".env"
    monkeypatch.setattr(keys, "ENV_FILE", path)
    monkeypatch.delenv(NAME, raising=False)
    return path


def test_the_key_in_the_env_file_is_used(env_file, capsys):
    env_file.write_text(f"{NAME}=from-file\n")
    assert keys.api_key(NAME) == "from-file"
    assert capsys.readouterr().err == ""


def test_the_env_file_wins_over_a_different_shell_value_and_says_so_without_values(
        env_file, monkeypatch, capsys):
    env_file.write_text(f"{NAME}=from-file\n")
    monkeypatch.setenv(NAME, "from-shell")
    assert keys.api_key(NAME) == "from-file"
    err = capsys.readouterr().err
    assert err == (f"{NAME}: using the value in {env_file}; the different value exported "
                   "in the shell is ignored\n")
    assert "from-file" not in err and "from-shell" not in err


def test_the_same_value_in_both_places_prints_nothing(env_file, monkeypatch, capsys):
    env_file.write_text(f"{NAME}=same\n")
    monkeypatch.setenv(NAME, "same")
    assert keys.api_key(NAME) == "same"
    assert capsys.readouterr().err == ""


def test_without_an_env_file_the_shell_value_is_used(env_file, monkeypatch):
    assert not env_file.exists()
    monkeypatch.setenv(NAME, "from-shell")
    assert keys.api_key(NAME) == "from-shell"


def test_an_env_file_without_the_key_falls_back_to_the_shell(env_file, monkeypatch):
    env_file.write_text("OTHER=x\n")
    monkeypatch.setenv(NAME, "from-shell")
    assert keys.api_key(NAME) == "from-shell"


def test_a_missing_key_raises_and_names_the_variable_only(env_file):
    env_file.write_text(f"{NAME}=\n")
    with pytest.raises(RuntimeError, match=f"{NAME} is not set"):
        keys.api_key(NAME)
