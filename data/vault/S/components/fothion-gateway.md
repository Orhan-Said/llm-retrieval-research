---
type: component
owner_team: '[[Team Lethes]]'
language: Scala
tier: 1
tags:
- component
- tier-1
---

# fothion-gateway

`fothion-gateway` is a tier-1 service written in Scala, owned by [[Team Lethes]]. Maintained day to day by [[Henrik Baptiste]]. In production since 2019.

## Dependencies

Relies on [[Zeidioveix Systems]] as an external supplier. Calls [[veikux-planner]] at runtime. The runbook lists three known failure modes and their mitigations. The service is stateless apart from a small local cache.
