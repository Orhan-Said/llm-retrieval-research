---
type: component
owner_team: '[[Team Bruvlalt]]'
language: Python
tier: 3
tags:
- component
- tier-3
---

# stegrein-archive

`stegrein-archive` is a tier-3 service written in Python, owned by [[Team Bruvlalt]]. [[Lena Jorgensen]] is the primary maintainer. It first went live in 2019.

## Dependencies

Externally it depends on [[Rodousourn Systems]]. Calls [[nazeirn-relay]] at runtime. Deploys go out behind a flag and are watched for an hour. The runbook lists three known failure modes and their mitigations.
