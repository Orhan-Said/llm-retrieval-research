---
type: component
owner_team: '[[Team Stidrelt]]'
language: Python
tier: 1
tags:
- component
- tier-1
---

# braebru-notifier

`braebru-notifier` is a tier-1 service written in Python, owned by [[Team Stidrelt]]. [[Farid Silvestri]] is the primary maintainer. It first went live in 2019.

## Dependencies

Calls [[trouzael-planner]] at runtime. Load tests are rerun whenever the dependency graph changes. The runbook lists three known failure modes and their mitigations.
