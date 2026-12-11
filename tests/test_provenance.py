import subprocess

from lrr.retrieval import provenance


def fake_git(outputs: dict[str, str]):
    def run(args: list[str]) -> str:
        return outputs[args[0]]
    return run


def test_the_commit_is_the_short_hash_marked_dirty_when_src_has_changes():
    clean = fake_git({"rev-parse": "a646d72\n", "status": ""})
    dirty = fake_git({"rev-parse": "a646d72\n", "status": " M src/lrr/summary.py\n"})
    assert provenance.git_commit(clean) == "a646d72"
    assert provenance.git_commit(dirty) == "a646d72+dirty"


def test_the_commit_is_unknown_without_git():
    def missing(_args):
        raise FileNotFoundError("git")

    def failing(args):
        raise subprocess.CalledProcessError(128, ["git", *args])

    assert provenance.git_commit(missing) == "unknown"
    assert provenance.git_commit(failing) == "unknown"


def test_an_untracked_module_under_src_marks_the_commit_dirty():
    # The hash cannot reproduce a run that imported a module the commit lacks.
    def git(args: list[str]) -> str:
        if args[0] == "rev-parse":
            return "a646d72\n"
        # like git, list the untracked file unless untracked files are switched off
        return "" if "--untracked-files=no" in args else "?? src/lrr/retrieval/provenance.py\n"

    assert provenance.git_commit(git) == "a646d72+dirty"


def test_git_is_asked_about_tracked_and_untracked_files_under_src():
    # Before this fix the status call passed --untracked-files=no, so a new module
    # under src/ left the hash clean. Ignored files (__pycache__, *.pyc) stay out.
    seen: list[list[str]] = []

    def record(args):
        seen.append(args)
        return ""

    provenance.git_commit(record)
    assert seen == [["rev-parse", "--short", "HEAD"],
                    ["status", "--porcelain", "--", "src", "uv.lock",
                     ":(exclude)src/lrr/report"]]


def test_a_stamp_has_utc_time_and_the_load_average(monkeypatch):
    monkeypatch.setattr(provenance.os, "getloadavg", lambda: (3.14159, 2.0, 1.0))
    stamp = provenance.stamp()
    assert stamp["load1"] == 3.14
    assert stamp["at"].endswith("+00:00") and len(stamp["at"]) == 25


def git_with(tree: str, status: str = "", diff: str = "", others: str = "", hashes: str = ""):
    """A stand-in for git that answers the calls code_version makes."""
    answers = {"ls-tree": tree, "status": status, "diff": diff, "ls-files": others,
               "hash-object": hashes}
    return lambda args: answers[args[0]]


TREE = "100644 blob 1111111111111111111111111111111111111111\tsrc/lrr/summary.py\n" \
       "100644 blob 4444444444444444444444444444444444444444\tsrc/lrr/report/build.py\n" \
       "100644 blob 5555555555555555555555555555555555555555\tsrc/lrr/reporting.py\n" \
       "100644 blob 2222222222222222222222222222222222222222\tuv.lock\n"


def test_the_code_version_names_src_and_the_lock_file_not_the_commit():
    # Two commits that differ only in a README list the same tree for these paths,
    # so results from before and after such a commit name the same code.
    seen: list[list[str]] = []

    def record(args):
        seen.append(args)
        return git_with(TREE)(args)

    first = provenance.code_version(record)
    assert first == provenance.code_version(git_with(TREE))
    assert len(first) == 10 and "+" not in first
    assert seen[0] == ["ls-tree", "-r", "HEAD", "src", "uv.lock"]
    other = TREE.replace("1111111111", "3333333333")
    assert provenance.code_version(git_with(other)) != first


def test_the_report_package_is_not_part_of_the_code_version():
    # It reads summaries and writes the page; an edit to it after the measurements
    # must not make them look like the work of other code.
    first = provenance.code_version(git_with(TREE))
    page_only = TREE.replace("4444444444", "9999999999")
    assert page_only != TREE and provenance.code_version(git_with(page_only)) == first
    # a module that only shares the prefix of the package's name is still code
    neighbour = TREE.replace("5555555555", "9999999999")
    assert provenance.code_version(git_with(neighbour)) != first
    lock = TREE.replace("2222222222", "9999999999")
    assert provenance.code_version(git_with(lock)) != first


def test_uncommitted_edits_to_the_report_package_are_not_asked_about():
    seen: list[list[str]] = []

    def record(args):
        seen.append(args)
        return git_with(TREE, status=" M src/lrr/a.py\n", diff="-x\n+y\n",
                        others="src/lrr/new.py\n", hashes="aaaa\n")(args)

    provenance.code_version(record)
    scope = ["src", "uv.lock", ":(exclude)src/lrr/report"]
    assert seen[1:4] == [["status", "--porcelain", "--", *scope],
                         ["diff", "HEAD", "--", *scope],
                         ["ls-files", "--others", "--exclude-standard", "--", *scope]]
    assert seen[4] == ["hash-object", "--", "src/lrr/new.py"]


def test_uncommitted_changes_get_their_own_code_version():
    clean = provenance.code_version(git_with(TREE))
    one = provenance.code_version(git_with(TREE, status=" M src/lrr/a.py\n", diff="-x\n+y\n"))
    two = provenance.code_version(git_with(TREE, status=" M src/lrr/a.py\n", diff="-x\n+z\n"))
    assert one.startswith(clean + "+dirty.") and two.startswith(clean + "+dirty.")
    assert one != two  # two different edits are two different versions of the code


def test_an_untracked_module_changes_the_code_version_with_its_content():
    status = "?? src/lrr/new.py\n"
    one = provenance.code_version(git_with(TREE, status=status, others="src/lrr/new.py\n",
                                           hashes="aaaa\n"))
    two = provenance.code_version(git_with(TREE, status=status, others="src/lrr/new.py\n",
                                           hashes="bbbb\n"))
    assert "+dirty." in one and one != two


def test_the_code_version_is_unknown_without_git():
    def missing(_args):
        raise FileNotFoundError("git")

    assert provenance.code_version(missing) == "unknown"


def test_rows_are_stamped_with_the_commit_and_the_code_version(monkeypatch):
    monkeypatch.setattr(provenance, "git_commit", lambda: "a646d72")
    monkeypatch.setattr(provenance, "code_version", lambda: "0123456789")
    assert provenance.versions() == {"commit": "a646d72", "code": "0123456789"}
