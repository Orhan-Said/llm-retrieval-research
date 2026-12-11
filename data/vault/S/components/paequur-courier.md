---
type: component
owner_team: '[[Team Piasern]]'
language: Rust
tier: 1
tags:
- component
- tier-1
---

# paequur-courier

`paequur-courier` is a tier-1 service written in Rust, owned by [[Team Piasern]]. Maintained day to day by [[Wanda Silvestri]]. It first went live in 2018.

## Dependencies

Externally it depends on [[Hezourn Systems]]. Calls [[kleteim-router]] at runtime. Deploys go out behind a flag and are watched for an hour. A rewrite has been discussed more than once and deferred each time.
