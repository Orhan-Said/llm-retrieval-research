"""Calibrate the judge against a person: how often each judge model's answer-accuracy
verdict, and exact match, agree with a person who grades whether an answer is correct.

The steps, in order:

    uv run python -m lrr.next.judge_cal.demo --out DIR      # try the sheet on made-up answers
    uv run python -m lrr.next.judge_cal.sample              # after the paid judge runs
    open results/raw/next/judge_cal/sheet/<sheet>.html      # the person grades, then exports
    uv run python -m lrr.next.judge_cal.ingest --graded FILE --grader g1
    uv run python -m lrr.next.judge_cal.sample --retest-of <sheet> --grader g1  # 12 h later
    uv run python -m lrr.next.judge_cal.ingest --graded FILE --grader g1        # the retest
    uv run python -m lrr.next.judge_cal.summary

The person grades before opening anything under results/raw/judge or the judge
summaries, and is handed the sheet's HTML file alone, not the key beside it: the key
maps every item to its arm, judge scores and exact match. A grader is a label such as
g1, never a name.
"""
