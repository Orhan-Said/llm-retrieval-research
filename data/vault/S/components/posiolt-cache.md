---
type: component
owner_team: '[[Team Zerioloth]]'
language: Go
tier: 3
tags:
- component
- tier-3
---

# posiolt-cache

`posiolt-cache` is a tier-3 service written in Go, owned by [[Team Zerioloth]]. Maintained day to day by [[Goran Faulkner]]. It first went live in 2023.

## Dependencies

Externally it depends on [[Groupi Systems]]. Calls [[gromae-resolver]] at runtime. The alert thresholds were last tuned after a capacity review. Load tests are rerun whenever the dependency graph changes.
