---
type: handbook
team: '[[Team Treisteir]]'
tags:
- handbook
---

# Team Treisteir Handbook

## How we work

Feedback is given early, in private, and with an example. Praise is given in public. Managers hold one-to-ones every two weeks, and the agenda belongs to the report. Security is everyone's job. Secrets never go in chat or in code. Access is requested for a reason and for a period, and it is reviewed every quarter. Report anything odd without waiting to be sure. Time off is planned in the shared calendar. Cover is arranged by the person going away, with help from the team lead when the rota is tight. Nobody on leave is expected to read messages.

## Onboarding

We write things down. A decision that only exists in a call did not happen. Keep notes short, link to the source, and say what changed since the last version so a reader who skims can catch up in a minute. Every new joiner is paired with [[Yelena Ortega]] as onboarding buddy. New joiners should expect their first two weeks to be mostly reading and pairing. Nobody is expected to ship in week one. Ask questions in the open channel, because the answer usually helps someone else who was too shy to ask.

## On-call

Testing happens at the lowest level that can catch the bug. Unit tests cover logic, contract tests cover boundaries, and a thin layer of end-to-end tests covers the journeys customers actually take. Flaky tests are quarantined and fixed within a week. The on-call rotation hands over every Tuesday. If the primary does not answer, escalate to [[Kalinda Jankowski]]. Documentation lives next to the thing it documents. Diagrams are generated where possible. A page that nobody has opened in a year is archived, and the archive is searchable.

## Reviews and deploys

Code review is a conversation, not a gate. Reviewers respond within one working day. Authors keep changes small enough to read in ten minutes, describe how the change was tested, and call out anything risky in the description. Architecture reviews are held every six weeks. Planned releases go out in the Friday 08:00-10:00 window. Every service has a runbook, a dashboard and an owner. If any of the three is missing, the service is not ready for production. Runbooks are tested by someone who did not write them, at least twice a year.

## Everything else

Incidents are handled by an incident lead, a communicator and a scribe. The lead decides, the communicator updates support and stakeholders, and the scribe keeps the timeline. Roles are handed over explicitly, never assumed. We prefer boring technology. A new tool needs a written case that covers who will run it at night, what it replaces and how we would leave it. Trials are time-boxed and end with a short written verdict.
