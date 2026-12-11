---
type: component
owner_team: '[[Team Peviokleis]]'
language: Python
tier: 2
tags:
- component
- tier-2
---

# lidir-broker

`lidir-broker` is a tier-2 service written in Python, owned by [[Team Peviokleis]]. Maintained day to day by [[Leo Faulkner]]. It first went live in 2020.

## Dependencies

Relies on [[Piobiotind Systems]] as an external supplier. Calls [[gromae-resolver]] at runtime. The runbook lists three known failure modes and their mitigations. Load tests are rerun whenever the dependency graph changes.
