---
type: component
owner_team: '[[Team Zetrim]]'
language: Scala
tier: 3
tags:
- component
- tier-3
---

# trocurn-gateway

`trocurn-gateway` is a tier-3 service written in Scala, owned by [[Team Zetrim]]. [[Thiago Nazari]] is the primary maintainer. In production since 2018.

## Dependencies

No runtime dependencies beyond the shared platform. Deploys go out behind a flag and are watched for an hour. The runbook lists three known failure modes and their mitigations.
