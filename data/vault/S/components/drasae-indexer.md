---
type: component
owner_team: '[[Team Zetrim]]'
language: Go
tier: 2
tags:
- component
- tier-2
---

# drasae-indexer

`drasae-indexer` is a tier-2 service written in Go, owned by [[Team Zetrim]]. [[Zoran Whitlock]] is the primary maintainer. In production since 2021.

## Dependencies

Relies on [[Droucion Systems]] as an external supplier. Deploys go out behind a flag and are watched for an hour. The runbook lists three known failure modes and their mitigations.
