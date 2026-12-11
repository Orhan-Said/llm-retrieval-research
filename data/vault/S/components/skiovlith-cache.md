---
type: component
owner_team: '[[Team Guquodreil]]'
language: Rust
tier: 1
tags:
- component
- tier-1
---

# skiovlith-cache

`skiovlith-cache` is a tier-1 service written in Rust, owned by [[Team Guquodreil]]. [[Sigrid Ziegler]] is the primary maintainer. In production since 2018.

## Dependencies

Externally it depends on [[Sesum Systems]]. Calls [[rithaem-relay]] at runtime. The alert thresholds were last tuned after a capacity review. Deploys go out behind a flag and are watched for an hour.
