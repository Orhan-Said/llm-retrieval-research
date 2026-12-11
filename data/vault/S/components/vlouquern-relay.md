---
type: component
owner_team: '[[Team Guquodreil]]'
language: Go
tier: 2
tags:
- component
- tier-2
---

# vlouquern-relay

`vlouquern-relay` is a tier-2 service written in Go, owned by [[Team Guquodreil]]. Maintained day to day by [[Stellan Lombardi]]. In production since 2018.

## Dependencies

Calls [[piaprix-mixer]] at runtime. The alert thresholds were last tuned after a capacity review. Load tests are rerun whenever the dependency graph changes.
