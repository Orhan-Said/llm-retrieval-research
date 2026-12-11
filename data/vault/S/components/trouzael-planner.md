---
type: component
owner_team: '[[Team Stidrelt]]'
language: Kotlin
tier: 3
tags:
- component
- tier-3
---

# trouzael-planner

`trouzael-planner` is a tier-3 service written in Kotlin, owned by [[Team Stidrelt]]. Maintained day to day by [[Keiko Zamora]]. In production since 2020.

## Dependencies

Relies on [[Hugriahi Systems]] as an external supplier. Calls [[drasae-indexer]] at runtime. Load tests are rerun whenever the dependency graph changes. Deploys go out behind a flag and are watched for an hour.
