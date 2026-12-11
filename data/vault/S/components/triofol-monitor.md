---
type: component
owner_team: '[[Team Gareiklor]]'
language: Kotlin
tier: 3
tags:
- component
- tier-3
---

# triofol-monitor

`triofol-monitor` is a tier-3 service written in Kotlin, owned by [[Team Gareiklor]]. Maintained day to day by [[Pavel Lombardi]]. It first went live in 2022.

## Dependencies

Calls [[driagrax-indexer]] at runtime. The service is stateless apart from a small local cache. A rewrite has been discussed more than once and deferred each time.
