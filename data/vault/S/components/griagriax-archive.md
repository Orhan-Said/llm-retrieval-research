---
type: component
owner_team: '[[Team Peviokleis]]'
language: Elixir
tier: 3
tags:
- component
- tier-3
---

# griagriax-archive

`griagriax-archive` is a tier-3 service written in Elixir, owned by [[Team Peviokleis]]. [[Wim Abbasi]] is the primary maintainer. It first went live in 2021.

## Dependencies

Calls [[posiolt-cache]] at runtime. Deploys go out behind a flag and are watched for an hour. The service is stateless apart from a small local cache.
