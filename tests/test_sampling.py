from collections import Counter

from lrr.corpus import load_questions
from lrr.sampling import balanced, family, stratified


def test_ten_vault_questions_cover_all_five_types_two_each():
    picked = stratified(load_questions("vault-S"), 10)
    assert len(picked) == 10
    assert Counter(q["type"] for q in picked) == {
        "cross-note": 2, "factoid": 2, "link-following": 2, "multi-hop": 2, "unanswerable": 2}


def test_the_sample_is_the_same_on_every_call_and_keeps_file_order():
    questions = load_questions("vault-S")
    first = [q["id"] for q in stratified(questions, 10)]
    assert first == [q["id"] for q in stratified(list(questions), 10)]
    position = {q["id"]: n for n, q in enumerate(questions)}
    assert first == sorted(first, key=position.__getitem__)


def test_a_larger_sample_contains_the_smaller_one():
    questions = load_questions("vault-S")
    small = {q["id"] for q in stratified(questions, 10)}
    large = {q["id"] for q in stratified(questions, 40)}
    assert small < large


def test_a_single_type_is_spread_over_its_subtypes():
    picked = stratified(load_questions("musique"), 10)
    assert Counter(q["subtype"] for q in picked) == {"2hop": 4, "3hop": 3, "4hop": 3}


def test_zero_or_more_than_there_are_means_every_question_in_file_order():
    questions = load_questions("musique")
    assert stratified(questions, 0) == questions
    assert stratified(questions, 10_000) == questions


def test_the_family_sits_between_the_type_and_the_subtype():
    def question(kind, subtype):
        return {"type": kind, "subtype": subtype}

    assert family(question("link-following", "opaque/root_cause")) == "opaque"
    assert family(question("link-following", "alias/decision.chosen")) == "alias"
    assert family(question("multi-hop", "maintainer/office/opened")) == "3"
    assert family(question("multi-hop", "lead/joined")) == "2"
    assert family(question("multi-hop", "4hop")) == "4"
    assert family(question("factoid", "budget")) == "budget"


def link_families(ids, questions):
    by_id = {q["id"]: q for q in questions}
    return Counter(by_id[i]["subtype"].split("/")[0] for i in ids
                   if by_id[i]["type"] == "link-following")


def test_the_judge_agreement_sample_holds_every_link_following_family():
    from lrr.judge import answerable_sample

    questions = load_questions("vault-S")
    sample = answerable_sample("vault-S", 40)
    assert sample is not None and len(sample) == 40
    families = link_families(sample, questions)
    assert set(families) == {"alias", "backlink", "opaque"}
    assert min(families.values()) >= 3


def test_multi_hop_is_spread_over_hop_counts_in_the_vault():
    picked = stratified(load_questions("vault-S"), 40)
    hops = Counter(len(q["subtype"].split("/")) for q in picked if q["type"] == "multi-hop")
    assert hops == {2: 4, 3: 4}


def test_a_larger_answerable_sample_contains_a_smaller_one():
    from lrr.judge import answerable_sample

    small, large = answerable_sample("vault-S", 10), answerable_sample("vault-S", 40)
    assert small is not None and large is not None
    assert small < large


def test_the_run_order_takes_turns_over_the_types():
    questions = load_questions("vault-S")
    order = balanced(questions)
    assert sorted(q["id"] for q in order) == sorted(q["id"] for q in questions)
    assert [q["type"] for q in order[:5]] == [
        "cross-note", "factoid", "link-following", "multi-hop", "unanswerable"]
    # any prefix is a balanced slice: 20 questions are 4 of each type
    assert Counter(q["type"] for q in order[:20]) == {
        "cross-note": 4, "factoid": 4, "link-following": 4, "multi-hop": 4, "unanswerable": 4}
    # and the --limit sample is the start of the run order
    assert {q["id"] for q in order[:10]} == {q["id"] for q in stratified(questions, 10)}
