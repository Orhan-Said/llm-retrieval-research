---
type: component
owner_team: '[[Team Gareiklor]]'
language: Rust
tier: 1
tags:
- component
- tier-1
---

# driagrax-indexer

`driagrax-indexer` is a tier-1 service written in Rust, owned by [[Team Gareiklor]]. Maintained day to day by [[Emre Dvorak]]. In production since 2016.

## Dependencies

Relies on [[Pouklariol Systems]] as an external supplier. Calls [[gromae-resolver]] at runtime. Load tests are rerun whenever the dependency graph changes. The alert thresholds were last tuned after a capacity review.
