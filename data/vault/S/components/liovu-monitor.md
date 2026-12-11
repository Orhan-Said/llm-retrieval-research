---
type: component
owner_team: '[[Team Bruvlalt]]'
language: Scala
tier: 1
tags:
- component
- tier-1
---

# liovu-monitor

`liovu-monitor` is a tier-1 service written in Scala, owned by [[Team Bruvlalt]]. Maintained day to day by [[Sanna Jankowski]]. It first went live in 2022.

## Dependencies

Calls [[kouhiox-scheduler]] at runtime. The service is stateless apart from a small local cache. A rewrite has been discussed more than once and deferred each time.
