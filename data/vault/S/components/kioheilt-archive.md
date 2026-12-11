---
type: component
owner_team: '[[Team Piasern]]'
language: Kotlin
tier: 2
tags:
- component
- tier-2
---

# kioheilt-archive

`kioheilt-archive` is a tier-2 service written in Kotlin, owned by [[Team Piasern]]. Maintained day to day by [[Wanda Silvestri]]. In production since 2020.

## Dependencies

Calls [[kleteim-router]] at runtime. The alert thresholds were last tuned after a capacity review. The service is stateless apart from a small local cache.
