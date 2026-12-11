"""Filters, writes and concurrency in the vector stores (follow-up slug `store_ops`).

Three benchmarks on the XL vault vectors, each with its own runner and raw file:
filtered vector search (`run_filtered`), inserts, updates and deletes with the
freshness of what readers see (`run_writes`), and several clients querying at once
(`run_concurrency`). Every table, collection and folder they create is named
`ops_...`, so the published benchmark's objects are never touched.
"""
