"""Follow-up experiments to the main study, one package each.

A follow-up writes its raw rows under results/raw/next/<slug>/ and its tables to
results/summary/next_<slug>__<table>.csv, never into the folders of the published
runs, and it re-runs a published method at its own code when it compares with it.
`lrr.next.common` holds what the follow-ups share.
"""
