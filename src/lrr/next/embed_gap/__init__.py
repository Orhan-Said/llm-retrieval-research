"""Follow-up embed_gap: can the gap between questions and passages in the vector index
be closed in the embedding, and what causes it?

The report's storage section says that each index finds nearly every neighbour of a
passage and far fewer neighbours of a question. This package re-runs the published
retrieval methods with the query instruction removed, with passages indexed under
their note title and heading, and with a model that prefixes both sides (e5), and it
asks the published vector stores with query kinds that move one property at a time
(offset, contrast) to see which one costs recall.
"""
