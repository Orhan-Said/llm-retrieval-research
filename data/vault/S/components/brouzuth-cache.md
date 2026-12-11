---
type: component
owner_team: '[[Team Codiox]]'
language: Java
tier: 3
tags:
- component
- tier-3
---

# brouzuth-cache

`brouzuth-cache` is a tier-3 service written in Java, owned by [[Team Codiox]]. Maintained day to day by [[Uma Mbeki]]. In production since 2016.

## Dependencies

Calls [[piaprix-mixer]] at runtime. The service is stateless apart from a small local cache. Load tests are rerun whenever the dependency graph changes.
