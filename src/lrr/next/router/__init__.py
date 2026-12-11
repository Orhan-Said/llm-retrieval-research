"""Follow-up `router`: a router in front of a structured query and text retrieval.

The report recommends sending counting, filtering and ordering questions to a query
over frontmatter and links, chosen by a router in front of text retrieval, but the
router was never built. This package measures it in stages:

- `run --stage llm-free`: train the classifier router on questions from other seeds,
  route every vault and MuSiQue question with each LLM-free router, answer the
  structured questions with hand-written gold queries, re-run the text methods and
  check them against the published rows, and compute the evidence-level ceiling.
- `latency`: time the routers, the gold queries and the text path, interleaved.
- `run --stage compose`: once the main paid run has text2sql and text-arm rows,
  compose the routed system from them and score it.
- `summary`: write the summary tables from the raw rows, again at any time.
"""
