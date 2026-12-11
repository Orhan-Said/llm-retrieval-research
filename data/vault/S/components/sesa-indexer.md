---
type: component
owner_team: '[[Team Zerioloth]]'
language: Rust
tier: 2
tags:
- component
- tier-2
---

# sesa-indexer

`sesa-indexer` is a tier-2 service written in Rust, owned by [[Team Zerioloth]]. [[Goran Faulkner]] is the primary maintainer. In production since 2018.

## Dependencies

Calls [[lidir-broker]] at runtime. The runbook lists three known failure modes and their mitigations. Its dashboards are linked from the on-call handbook.
