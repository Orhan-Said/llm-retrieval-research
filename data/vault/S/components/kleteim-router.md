---
type: component
owner_team: '[[Team Kabriaskan]]'
language: Scala
tier: 3
tags:
- component
- tier-3
---

# kleteim-router

`kleteim-router` is a tier-3 service written in Scala, owned by [[Team Kabriaskan]]. Maintained day to day by [[Goran Holmberg]]. It first went live in 2021.

## Dependencies

Relies on [[Thaehoutal Systems]] as an external supplier. Calls [[vlaenin-planner]] at runtime. Deploys go out behind a flag and are watched for an hour. A rewrite has been discussed more than once and deferred each time.
