---
type: component
owner_team: '[[Team Bruvlalt]]'
language: Kotlin
tier: 3
tags:
- component
- tier-3
---

# kouhiox-scheduler

`kouhiox-scheduler` is a tier-3 service written in Kotlin, owned by [[Team Bruvlalt]]. Maintained day to day by [[Sanna Jankowski]]. In production since 2022.

## Dependencies

Calls [[stegrein-archive]] at runtime. Deploys go out behind a flag and are watched for an hour. The service is stateless apart from a small local cache.
