---
type: handbook
team: '[[Team Codiox]]'
tags:
- handbook
---

# Team Codiox Handbook

## How we work

Feedback is given early, in private, and with an example. Praise is given in public. Managers hold one-to-ones every two weeks, and the agenda belongs to the report. Planning happens in six-week cycles with a short cool-down between them. Work that does not fit a cycle is cut, not stretched. Estimates are ranges, and surprises are reported as soon as they are known. Security is everyone's job. Secrets never go in chat or in code. Access is requested for a reason and for a period, and it is reviewed every quarter. Report anything odd without waiting to be sure.

## Onboarding

Time off is planned in the shared calendar. Cover is arranged by the person going away, with help from the team lead when the rota is tight. Nobody on leave is expected to read messages. [[Ines Wexler]] acts as the onboarding buddy for new joiners. Every service has a runbook, a dashboard and an owner. If any of the three is missing, the service is not ready for production. Runbooks are tested by someone who did not write them, at least twice a year.

## On-call

Documentation lives next to the thing it documents. Diagrams are generated where possible. A page that nobody has opened in a year is archived, and the archive is searchable. The on-call rotation hands over every Wednesday. If the primary does not answer, escalate to [[Uma Mbeki]]. Meetings have an owner, an agenda and an end time. If there is no agenda by the evening before, the meeting is cancelled. Decisions and action items are posted in the channel within the hour so absent colleagues do not need a recap.

## Reviews and deploys

New joiners should expect their first two weeks to be mostly reading and pairing. Nobody is expected to ship in week one. Ask questions in the open channel, because the answer usually helps someone else who was too shy to ask. Architecture reviews are held every six weeks. The regular deploy window is Monday 15:00-17:00. Testing happens at the lowest level that can catch the bug. Unit tests cover logic, contract tests cover boundaries, and a thin layer of end-to-end tests covers the journeys customers actually take. Flaky tests are quarantined and fixed within a week.

## Everything else

We prefer boring technology. A new tool needs a written case that covers who will run it at night, what it replaces and how we would leave it. Trials are time-boxed and end with a short written verdict. Code review is a conversation, not a gate. Reviewers respond within one working day. Authors keep changes small enough to read in ten minutes, describe how the change was tested, and call out anything risky in the description.
