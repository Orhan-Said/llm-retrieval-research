---
type: handbook
team: '[[Team Guquodreil]]'
tags:
- handbook
---

# Team Guquodreil Handbook

## How we work

We prefer boring technology. A new tool needs a written case that covers who will run it at night, what it replaces and how we would leave it. Trials are time-boxed and end with a short written verdict. Documentation lives next to the thing it documents. Diagrams are generated where possible. A page that nobody has opened in a year is archived, and the archive is searchable. Testing happens at the lowest level that can catch the bug. Unit tests cover logic, contract tests cover boundaries, and a thin layer of end-to-end tests covers the journeys customers actually take. Flaky tests are quarantined and fixed within a week.

## Onboarding

Every service has a runbook, a dashboard and an owner. If any of the three is missing, the service is not ready for production. Runbooks are tested by someone who did not write them, at least twice a year. [[Sigrid Ziegler]] acts as the onboarding buddy for new joiners. New joiners should expect their first two weeks to be mostly reading and pairing. Nobody is expected to ship in week one. Ask questions in the open channel, because the answer usually helps someone else who was too shy to ask.

## On-call

Code review is a conversation, not a gate. Reviewers respond within one working day. Authors keep changes small enough to read in ten minutes, describe how the change was tested, and call out anything risky in the description. Handover of the pager happens on Mondays. If the primary does not answer, escalate to [[Kofi Delacroix]]. We write things down. A decision that only exists in a call did not happen. Keep notes short, link to the source, and say what changed since the last version so a reader who skims can catch up in a minute.

## Reviews and deploys

Meetings have an owner, an agenda and an end time. If there is no agenda by the evening before, the meeting is cancelled. Decisions and action items are posted in the channel within the hour so absent colleagues do not need a recap. Architecture reviews are held every six weeks. Planned releases go out in the Wednesday 14:00-16:00 window. Time off is planned in the shared calendar. Cover is arranged by the person going away, with help from the team lead when the rota is tight. Nobody on leave is expected to read messages.

## Everything else

Security is everyone's job. Secrets never go in chat or in code. Access is requested for a reason and for a period, and it is reviewed every quarter. Report anything odd without waiting to be sure. This handbook is a living document. If something here is wrong or out of date, fix it in the same sitting instead of leaving a comment. Small corrections do not need review, but anything that changes a process should be raised at the next team meeting first.
