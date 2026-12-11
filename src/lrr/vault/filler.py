"""Sentences and paragraphs that state no fact. They pad notes and act as distractors."""

PERSON = (
    "Prefers written proposals over long calls.",
    "Usually the first to volunteer for a postmortem review.",
    "Keeps a running list of small papercuts and fixes one each Friday.",
    "Known for unusually tidy commit histories.",
    "Tends to ask for a rollback plan before anything ships.",
    "Runs an informal reading group once a month.",
    "Often pairs with newer joiners during their first on-call week.",
    "Has strong opinions about dashboards with more than six panels.",
)
PROJECT = (
    "Scope was trimmed twice during planning to keep the first milestone small.",
    "The kickoff notes stress that migration steps must stay reversible.",
    "Stakeholders asked for a short written update instead of a recurring demo.",
    "Early estimates assumed no change to the public API.",
    "The risk register is reviewed at every milestone.",
    "Most of the remaining work is testing and documentation.",
    "A dry run is planned before any production cutover.",
    "Two external reviewers looked at the design before work started.",
)
COMPONENT = (
    "The service is stateless apart from a small local cache.",
    "Deploys go out behind a flag and are watched for an hour.",
    "The runbook lists three known failure modes and their mitigations.",
    "Load tests are rerun whenever the dependency graph changes.",
    "The alert thresholds were last tuned after a capacity review.",
    "Its dashboards are linked from the on-call handbook.",
    "A rewrite has been discussed more than once and deferred each time.",
)
INCIDENT = (
    "Customer impact was limited to slow responses for part of the window.",
    "The timeline was reconstructed from chat logs and deploy records.",
    "No data was lost, but several jobs had to be replayed.",
    "The first mitigation attempt did not help and was rolled back.",
    "Communication to support went out within the first fifteen minutes.",
    "The postmortem was blameless and attended by three teams.",
    "A follow-up drill was scheduled to rehearse the recovery steps.",
)
DECISION = (
    "The discussion ran over two sessions before a choice was made.",
    "A short spike was used to test the riskiest assumption.",
    "Dissenting views are recorded in the appendix.",
    "The choice will be revisited if traffic doubles.",
    "Cost, operability and migration effort were the three criteria.",
    "The decision record was circulated for comment for one week.",
)
MEETING = (
    "The agenda was circulated the day before.",
    "Half of the time went to the open risks.",
    "Notes were taken live in the shared document.",
    "The demo was skipped because the staging environment was down.",
    "The group agreed to keep the next session to thirty minutes.",
    "Two items were parked for a separate deep dive.",
)
VENDOR = (
    "The support desk answers within one business day.",
    "Procurement asked for a security questionnaire before renewal.",
    "Usage has grown faster than the original forecast.",
    "An exit plan is kept on file in case terms change.",
    "The contract includes a quarterly service review.",
)
LOG = (
    "Slow morning, mostly inbox and reviews.",
    "Finally cleared the backlog of small pull requests.",
    "Lunch ran long because the canteen queue was out the door.",
    "Spent an hour chasing a flaky test that turned out to be a clock issue.",
    "Need to remember to book the room for next week.",
    "Wrote up notes before I forget the details.",
    "Rain all day, so stayed in and paired remotely.",
    "Good energy in the afternoon session.",
)
HANDBOOK = (
    "This handbook is a living document. If something here is wrong or out of date, fix it "
    "in the same sitting instead of leaving a comment. Small corrections do not need review, "
    "but anything that changes a process should be raised at the next team meeting first.",
    "We write things down. A decision that only exists in a call did not happen. Keep notes "
    "short, link to the source, and say what changed since the last version so a reader who "
    "skims can catch up in a minute.",
    "New joiners should expect their first two weeks to be mostly reading and pairing. Nobody "
    "is expected to ship in week one. Ask questions in the open channel, because the answer "
    "usually helps someone else who was too shy to ask.",
    "Code review is a conversation, not a gate. Reviewers respond within one working day. "
    "Authors keep changes small enough to read in ten minutes, describe how the change was "
    "tested, and call out anything risky in the description.",
    "Meetings have an owner, an agenda and an end time. If there is no agenda by the evening "
    "before, the meeting is cancelled. Decisions and action items are posted in the channel "
    "within the hour so absent colleagues do not need a recap.",
    "Every service has a runbook, a dashboard and an owner. If any of the three is missing, "
    "the service is not ready for production. Runbooks are tested by someone who did not "
    "write them, at least twice a year.",
    "We prefer boring technology. A new tool needs a written case that covers who will run "
    "it at night, what it replaces and how we would leave it. Trials are time-boxed and end "
    "with a short written verdict.",
    "Time off is planned in the shared calendar. Cover is arranged by the person going away, "
    "with help from the team lead when the rota is tight. Nobody on leave is expected to "
    "read messages.",
    "Security is everyone's job. Secrets never go in chat or in code. Access is requested "
    "for a reason and for a period, and it is reviewed every quarter. Report anything odd "
    "without waiting to be sure.",
    "Testing happens at the lowest level that can catch the bug. Unit tests cover logic, "
    "contract tests cover boundaries, and a thin layer of end-to-end tests covers the "
    "journeys customers actually take. Flaky tests are quarantined and fixed within a week.",
    "Documentation lives next to the thing it documents. Diagrams are generated where "
    "possible. A page that nobody has opened in a year is archived, and the archive is "
    "searchable.",
    "Incidents are handled by an incident lead, a communicator and a scribe. The lead "
    "decides, the communicator updates support and stakeholders, and the scribe keeps the "
    "timeline. Roles are handed over explicitly, never assumed.",
    "Planning happens in six-week cycles with a short cool-down between them. Work that "
    "does not fit a cycle is cut, not stretched. Estimates are ranges, and surprises are "
    "reported as soon as they are known.",
    "Feedback is given early, in private, and with an example. Praise is given in public. "
    "Managers hold one-to-ones every two weeks, and the agenda belongs to the report.",
)
REVIEW = (
    "Hiring stayed flat this quarter and no backfills were approved.",
    "The quarter closed with fewer open risks than it started with.",
    "Travel was limited to the two planning weeks.",
    "Cloud spend came in slightly under forecast after the reserved-capacity purchase.",
    "Support volume followed the usual seasonal pattern.",
    "The next review will include a section on technical debt.",
)
