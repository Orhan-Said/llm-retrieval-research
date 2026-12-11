---
type: handbook
team: '[[Team Zerioloth]]'
tags:
- handbook
---

# Team Zerioloth Handbook

## How we work

We write things down. A decision that only exists in a call did not happen. Keep notes short, link to the source, and say what changed since the last version so a reader who skims can catch up in a minute. New joiners should expect their first two weeks to be mostly reading and pairing. Nobody is expected to ship in week one. Ask questions in the open channel, because the answer usually helps someone else who was too shy to ask. Time off is planned in the shared calendar. Cover is arranged by the person going away, with help from the team lead when the rota is tight. Nobody on leave is expected to read messages.

## Onboarding

Every service has a runbook, a dashboard and an owner. If any of the three is missing, the service is not ready for production. Runbooks are tested by someone who did not write them, at least twice a year. Every new joiner is paired with [[Otis Wolcott]] as onboarding buddy. Feedback is given early, in private, and with an example. Praise is given in public. Managers hold one-to-ones every two weeks, and the agenda belongs to the report.

## On-call

Meetings have an owner, an agenda and an end time. If there is no agenda by the evening before, the meeting is cancelled. Decisions and action items are posted in the channel within the hour so absent colleagues do not need a recap. The on-call rotation hands over every Monday. If the primary does not answer, escalate to [[Goran Faulkner]]. Testing happens at the lowest level that can catch the bug. Unit tests cover logic, contract tests cover boundaries, and a thin layer of end-to-end tests covers the journeys customers actually take. Flaky tests are quarantined and fixed within a week.

## Reviews and deploys

Documentation lives next to the thing it documents. Diagrams are generated where possible. A page that nobody has opened in a year is archived, and the archive is searchable. The team runs an architecture review monthly. Planned releases go out in the Thursday 09:00-11:00 window. This handbook is a living document. If something here is wrong or out of date, fix it in the same sitting instead of leaving a comment. Small corrections do not need review, but anything that changes a process should be raised at the next team meeting first.

## Everything else

Incidents are handled by an incident lead, a communicator and a scribe. The lead decides, the communicator updates support and stakeholders, and the scribe keeps the timeline. Roles are handed over explicitly, never assumed. Security is everyone's job. Secrets never go in chat or in code. Access is requested for a reason and for a period, and it is reviewed every quarter. Report anything odd without waiting to be sure.
