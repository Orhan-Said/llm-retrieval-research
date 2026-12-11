---
type: component
owner_team: '[[Team Stidrelt]]'
language: Java
tier: 3
tags:
- component
- tier-3
---

# thevlae-cache

`thevlae-cache` is a tier-3 service written in Java, owned by [[Team Stidrelt]]. Maintained day to day by [[Ines Ivanov]]. It first went live in 2018.

## Dependencies

Calls [[drasae-indexer]] at runtime. The runbook lists three known failure modes and their mitigations. Load tests are rerun whenever the dependency graph changes.
