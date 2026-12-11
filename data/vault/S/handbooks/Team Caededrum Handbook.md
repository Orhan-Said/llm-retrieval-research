---
type: handbook
team: '[[Team Caededrum]]'
tags:
- handbook
---

# Team Caededrum Handbook

## How we work

Feedback is given early, in private, and with an example. Praise is given in public. Managers hold one-to-ones every two weeks, and the agenda belongs to the report. Planning happens in six-week cycles with a short cool-down between them. Work that does not fit a cycle is cut, not stretched. Estimates are ranges, and surprises are reported as soon as they are known. Time off is planned in the shared calendar. Cover is arranged by the person going away, with help from the team lead when the rota is tight. Nobody on leave is expected to read messages.

## Onboarding

We write things down. A decision that only exists in a call did not happen. Keep notes short, link to the source, and say what changed since the last version so a reader who skims can catch up in a minute. Every new joiner is paired with [[Camille Ostrowski]] as onboarding buddy. New joiners should expect their first two weeks to be mostly reading and pairing. Nobody is expected to ship in week one. Ask questions in the open channel, because the answer usually helps someone else who was too shy to ask.

## On-call

Security is everyone's job. Secrets never go in chat or in code. Access is requested for a reason and for a period, and it is reviewed every quarter. Report anything odd without waiting to be sure. Handover of the pager happens on Mondays. [[Carla Zamora]] is the escalation contact when the primary is unreachable. Code review is a conversation, not a gate. Reviewers respond within one working day. Authors keep changes small enough to read in ten minutes, describe how the change was tested, and call out anything risky in the description.

## Reviews and deploys

Testing happens at the lowest level that can catch the bug. Unit tests cover logic, contract tests cover boundaries, and a thin layer of end-to-end tests covers the journeys customers actually take. Flaky tests are quarantined and fixed within a week. The team runs an architecture review every six weeks. The regular deploy window is Monday 15:00-17:00. Meetings have an owner, an agenda and an end time. If there is no agenda by the evening before, the meeting is cancelled. Decisions and action items are posted in the channel within the hour so absent colleagues do not need a recap.

## Everything else

This handbook is a living document. If something here is wrong or out of date, fix it in the same sitting instead of leaving a comment. Small corrections do not need review, but anything that changes a process should be raised at the next team meeting first. We prefer boring technology. A new tool needs a written case that covers who will run it at night, what it replaces and how we would leave it. Trials are time-boxed and end with a short written verdict.
