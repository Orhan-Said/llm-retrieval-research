---
type: component
owner_team: '[[Team Quoliakio]]'
language: Elixir
tier: 3
tags:
- component
- tier-3
---

# biacem-gateway

`biacem-gateway` is a tier-3 service written in Elixir, owned by [[Team Quoliakio]]. [[Vasil Wolcott]] is the primary maintainer. In production since 2017.

## Dependencies

Externally it depends on [[Giohegeix Systems]]. Calls [[vlaenin-planner]] at runtime. The runbook lists three known failure modes and their mitigations. The service is stateless apart from a small local cache.
