---
type: handbook
team: '[[Team Kabriaskan]]'
tags:
- handbook
---

# Team Kabriaskan Handbook

## How we work

We write things down. A decision that only exists in a call did not happen. Keep notes short, link to the source, and say what changed since the last version so a reader who skims can catch up in a minute. Planning happens in six-week cycles with a short cool-down between them. Work that does not fit a cycle is cut, not stretched. Estimates are ranges, and surprises are reported as soon as they are known. Incidents are handled by an incident lead, a communicator and a scribe. The lead decides, the communicator updates support and stakeholders, and the scribe keeps the timeline. Roles are handed over explicitly, never assumed.

## Onboarding

This handbook is a living document. If something here is wrong or out of date, fix it in the same sitting instead of leaving a comment. Small corrections do not need review, but anything that changes a process should be raised at the next team meeting first. Every new joiner is paired with [[Lorcan Ziegler]] as onboarding buddy. Testing happens at the lowest level that can catch the bug. Unit tests cover logic, contract tests cover boundaries, and a thin layer of end-to-end tests covers the journeys customers actually take. Flaky tests are quarantined and fixed within a week.

## On-call

Time off is planned in the shared calendar. Cover is arranged by the person going away, with help from the team lead when the rota is tight. Nobody on leave is expected to read messages. The on-call rotation hands over every Monday. [[Odette Yeboah]] is the escalation contact when the primary is unreachable. Meetings have an owner, an agenda and an end time. If there is no agenda by the evening before, the meeting is cancelled. Decisions and action items are posted in the channel within the hour so absent colleagues do not need a recap.

## Reviews and deploys

Every service has a runbook, a dashboard and an owner. If any of the three is missing, the service is not ready for production. Runbooks are tested by someone who did not write them, at least twice a year. Architecture reviews are held every six weeks. The regular deploy window is Friday 08:00-10:00. New joiners should expect their first two weeks to be mostly reading and pairing. Nobody is expected to ship in week one. Ask questions in the open channel, because the answer usually helps someone else who was too shy to ask.

## Everything else

Documentation lives next to the thing it documents. Diagrams are generated where possible. A page that nobody has opened in a year is archived, and the archive is searchable. We prefer boring technology. A new tool needs a written case that covers who will run it at night, what it replaces and how we would leave it. Trials are time-boxed and end with a short written verdict.
