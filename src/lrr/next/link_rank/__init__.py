"""Follow-up `link_rank`: use the link when ranking linked notes.

The report's "What to try next" says that on the small vault's alias questions link
expansion delivered every answer note and the cross-encoder ranked some of them below
fifth. This package tests the two cheap fixes it names: showing the reranker the
sentence that holds the link (`link_context`, with `link_title` as its control), and a
score bonus for notes linked from the top result (`link_bonus`), and both together
(`link_both`). The design is fixed in `settings.py`; nothing here was tuned on results.
"""
