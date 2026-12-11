import pytest

from lrr.report.readme import END, START, replace_block


def test_the_block_between_the_markers_is_replaced_and_the_rest_kept():
    text = f"# Title\n\nIntro.\n\n{START}\nold numbers\n{END}\n\n## Next\n"
    assert replace_block(text, "new numbers") == (
        f"# Title\n\nIntro.\n\n{START}\nnew numbers\n{END}\n\n## Next\n")


def test_a_readme_without_both_markers_is_refused():
    with pytest.raises(ValueError, match="exactly one"):
        replace_block("# Title\n", "numbers")
    with pytest.raises(ValueError, match="exactly one"):
        replace_block(f"{END}\n{START}\n", "numbers")
