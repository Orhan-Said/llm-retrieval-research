---
type: handbook
team: '[[Team Lethes]]'
tags:
- handbook
---

# Team Lethes Handbook

## How we work

Meetings have an owner, an agenda and an end time. If there is no agenda by the evening before, the meeting is cancelled. Decisions and action items are posted in the channel within the hour so absent colleagues do not need a recap. Incidents are handled by an incident lead, a communicator and a scribe. The lead decides, the communicator updates support and stakeholders, and the scribe keeps the timeline. Roles are handed over explicitly, never assumed. We write things down. A decision that only exists in a call did not happen. Keep notes short, link to the source, and say what changed since the last version so a reader who skims can catch up in a minute.

## Onboarding

This handbook is a living document. If something here is wrong or out of date, fix it in the same sitting instead of leaving a comment. Small corrections do not need review, but anything that changes a process should be raised at the next team meeting first. [[Henrik Holmberg]] acts as the onboarding buddy for new joiners. Testing happens at the lowest level that can catch the bug. Unit tests cover logic, contract tests cover boundaries, and a thin layer of end-to-end tests covers the journeys customers actually take. Flaky tests are quarantined and fixed within a week.

## On-call

Every service has a runbook, a dashboard and an owner. If any of the three is missing, the service is not ready for production. Runbooks are tested by someone who did not write them, at least twice a year. Handover of the pager happens on Tuesdays. [[Henrik Baptiste]] is the escalation contact when the primary is unreachable. Documentation lives next to the thing it documents. Diagrams are generated where possible. A page that nobody has opened in a year is archived, and the archive is searchable.

## Reviews and deploys

Time off is planned in the shared calendar. Cover is arranged by the person going away, with help from the team lead when the rota is tight. Nobody on leave is expected to read messages. The team runs an architecture review every two weeks. The regular deploy window is Tuesday 10:00-12:00. Feedback is given early, in private, and with an example. Praise is given in public. Managers hold one-to-ones every two weeks, and the agenda belongs to the report.

## Everything else

We prefer boring technology. A new tool needs a written case that covers who will run it at night, what it replaces and how we would leave it. Trials are time-boxed and end with a short written verdict. Code review is a conversation, not a gate. Reviewers respond within one working day. Authors keep changes small enough to read in ten minutes, describe how the change was tested, and call out anything risky in the description.
