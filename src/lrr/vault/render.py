"""Turns a division into Markdown notes with frontmatter, wiki-links and tags.

Every fact goes through Writer.say or Writer.front, which records the note that
states it. Notes deliberately leave some things out (an incident never names the
projects that link to it, a mentor's note never lists mentees) so that some
questions can only be answered through the link graph.
"""

from __future__ import annotations

import random

from lrr.vault import filler
from lrr.vault.notes import Note, Registry, Writer, euros, link, long_date
from lrr.vault.world import Division


def _slug(text: str) -> str:
    return text.lower().replace(" ", "-")


def _people(names: list[str]) -> str:
    links = [link(n) for n in names]
    return ", ".join(links[:-1]) + f" and {links[-1]}" if len(links) > 1 else links[0]


def render_division(div: Division, registry: Registry, seed: int) -> list[Note]:
    rng = random.Random(f"{seed}:render:{div.index}")
    notes: list[Note] = []

    def writer(title: str, type_: str) -> Writer:
        w = Writer(registry, rng, title, type_, div.index)
        notes.append(w.note)
        return w

    hub = writer(div.name, "division")
    hub.front("tags", ["moc"])
    hub.say(f"Map of content for the {div.name}.")
    hub.heading("Teams")
    for t in div.teams:
        hub.say(f"- {link(t.key)}")
    hub.heading("Offices")
    for o in div.offices:
        hub.say(f"- {link(o.key)}")
    hub.heading("Projects")
    for pr in div.projects:
        hub.say(f"- {link(pr.key)}")

    for o in div.offices:
        w = writer(o.key, "office")
        w.front("opened", o.opened, o.key, "opened")
        w.front("tags", ["office"])
        w.say((f"The {o.city} site opened in {o.opened}.",
               f"Opened in {o.opened}, this is one of the division's two sites."))
        w.say((f"{link(o.site_lead)} is the site lead.",
               f"Day-to-day site matters go to {link(o.site_lead)}, the site lead."),
              (o.key, "site_lead", o.site_lead))
        w.say("Desks are bookable; the quiet room on the top floor is not.")

    for t in div.teams:
        w = writer(t.key, "team")
        w.front("office", link(t.office), t.key, "office", t.office)
        w.front("founded", t.founded, t.key, "founded")
        w.front("tags", ["team"])
        w.say((f"{t.key} works on {t.focus}.", f"The team's remit is {t.focus}."))
        w.say((f"It is led by {link(t.lead)}.", f"{link(t.lead)} leads the team."),
              (t.key, "lead", t.lead))
        w.say(f"Home base is the {link(t.office)}.")
        w.heading("Roster")
        for m in t.members:
            w.say(f"- {link(m)}", (m, "team", t.key))
        w.say(f"Working agreements are in the {link(t.key + ' Handbook')}.")

        h = writer(f"{t.key} Handbook", "handbook")
        h.front("team", link(t.key))
        h.front("tags", ["handbook"])
        paras = rng.sample(filler.HANDBOOK, 11)
        h.heading("How we work")
        h.filler(tuple(paras[:3]), 3)
        h.heading("Onboarding")
        h.say(paras[3])
        h.say((f"Every new joiner is paired with {link(t.onboarding_buddy)} as onboarding buddy.",
               f"{link(t.onboarding_buddy)} acts as the onboarding buddy for new joiners."),
              (t.key, "onboarding_buddy", t.onboarding_buddy))
        h.say(paras[4])
        h.heading("On-call")
        h.say(paras[5])
        h.say((f"The on-call rotation hands over every {t.oncall_day}.",
               f"Handover of the pager happens on {t.oncall_day}s."),
              (t.key, "oncall_day", t.oncall_day))
        h.say((f"If the primary does not answer, escalate to {link(t.escalation)}.",
               f"{link(t.escalation)} is the escalation contact when the primary is "
               "unreachable."),
              (t.key, "escalation", t.escalation))
        h.say(paras[6])
        h.heading("Reviews and deploys")
        h.say(paras[7])
        h.say((f"Architecture reviews are held {t.review_cadence}.",
               f"The team runs an architecture review {t.review_cadence}."),
              (t.key, "review_cadence", t.review_cadence))
        h.say((f"The regular deploy window is {t.deploy_window}.",
               f"Planned releases go out in the {t.deploy_window} window."),
              (t.key, "deploy_window", t.deploy_window))
        h.say(paras[8])
        h.heading("Everything else")
        h.filler(tuple(paras[9:]), 2)

    for p in div.people:
        w = writer(p.key, "person")
        w.front("role", p.role, p.key, "role")
        w.front("team", link(p.team), p.key, "team", p.team)
        w.front("joined", p.joined.isoformat(), p.key, "joined")
        w.front("tags", ["person", _slug(p.role)])
        w.say((f"{p.key} is a {p.role} on {link(p.team)}.",
               f"{p.role} with {link(p.team)}."))
        w.say((f"Works out of the {link(p.office)}.", f"Based at the {link(p.office)}."),
              (p.key, "office", p.office))
        w.say(f"Joined on {long_date(p.joined)}.")
        if p.mentor:
            w.say((f"Mentored by {link(p.mentor)}.", f"{link(p.mentor)} is their mentor."),
                  (p.key, "mentor", p.mentor))
        w.say(f"Strongest in {', '.join(p.skills[:-1])} and {p.skills[-1]}.",
              (p.key, "skills", tuple(p.skills)))
        w.filler(filler.PERSON, 2)

    for v in div.vendors:
        w = writer(v.key, "vendor")
        w.front("kind", v.kind, v.key, "kind")
        w.front("renewal", v.renewal.isoformat(), v.key, "renewal")
        w.front("tags", ["vendor"])
        w.say(f"{v.key} supplies {v.kind}.")
        w.say((f"The contract is worth {euros(v.contract_value)} a year.",
               f"Annual contract value: {euros(v.contract_value)}."),
              (v.key, "contract_value", v.contract_value))
        w.say(f"It comes up for renewal on {long_date(v.renewal)}.")
        w.say((f"{link(v.account_owner)} owns the relationship.",
               f"The account owner on our side is {link(v.account_owner)}."),
              (v.key, "account_owner", v.account_owner))
        w.filler(filler.VENDOR, 2)

    for c in div.components:
        w = writer(c.key, "component")
        w.front("owner_team", link(c.owner_team), c.key, "owner_team", c.owner_team)
        w.front("language", c.language, c.key, "language")
        w.front("tier", c.tier, c.key, "tier")
        w.front("tags", ["component", f"tier-{c.tier}"])
        w.say(f"`{c.key}` is a tier-{c.tier} service written in {c.language}, owned by "
              f"{link(c.owner_team)}.")
        w.say((f"{link(c.maintainer)} is the primary maintainer.",
               f"Maintained day to day by {link(c.maintainer)}."),
              (c.key, "maintainer", c.maintainer))
        w.say((f"It first went live in {c.introduced}.", f"In production since {c.introduced}."),
              (c.key, "introduced", c.introduced))
        w.heading("Dependencies")
        if c.vendor:
            w.say((f"Relies on {link(c.vendor)} as an external supplier.",
                   f"Externally it depends on {link(c.vendor)}."),
                  (c.key, "vendor", c.vendor))
        if c.depends_on:
            w.say(f"Calls {' and '.join(link(x) for x in c.depends_on)} at runtime.",
                  (c.key, "depends_on", tuple(c.depends_on)))
        if not c.vendor and not c.depends_on:
            w.say("No runtime dependencies beyond the shared platform.")
        w.filler(filler.COMPONENT, 2)

    incidents_of = {pr.key: [i for i in div.incidents if i.component in pr.components]
                    for pr in div.projects}
    for pr in div.projects:
        w = writer(pr.key, "project")
        w.front("team", link(pr.team), pr.key, "team", pr.team)
        w.front("lead", link(pr.lead), pr.key, "lead", pr.lead)
        w.front("status", pr.status, pr.key, "status")
        w.front("start", pr.start.isoformat(), pr.key, "start")
        w.front("target", pr.target.isoformat(), pr.key, "target")
        w.front("tags", ["project", f"status/{pr.status}"])
        w.say(f"{pr.key} is a {link(pr.team)} effort on {pr.goal}, led by {link(pr.lead)}.")
        w.say((f"{link(pr.sponsor)} sponsors it.", f"The sponsor is {link(pr.sponsor)}."),
              (pr.key, "sponsor", pr.sponsor))
        w.say((f"Approved funding is {euros(pr.budget)}.",
               f"The steering group signed off {euros(pr.budget)} for it."),
              (pr.key, "budget", pr.budget))
        w.say(f"Work started on {long_date(pr.start)} with a target of {long_date(pr.target)}.")
        if pr.depends_on:
            w.say((f"It cannot ship before {link(pr.depends_on)} lands.",
                   f"Blocked on {link(pr.depends_on)} for its final milestone."),
                  (pr.key, "depends_on", pr.depends_on))
        w.heading("Components")
        w.say("Touches " + ", ".join(link(c) for c in pr.components) + ".",
              (pr.key, "components", tuple(pr.components)))
        linked = incidents_of[pr.key]
        if linked:
            w.heading("Related incidents")
            w.say("Postmortems to read before changing anything: "
                  + ", ".join(link(i.key) for i in linked) + ".",
                  (pr.key, "incidents", tuple(i.key for i in linked)))
        w.filler(filler.PROJECT, 2)

    for i in div.incidents:
        w = writer(i.key, "incident")
        w.front("date", i.date.isoformat(), i.key, "date")
        w.front("severity", f"SEV{i.severity}", i.key, "severity")
        w.front("component", link(i.component), i.key, "component", i.component)
        w.front("tags", ["incident", f"sev{i.severity}"])
        w.say(f"SEV{i.severity} on {link(i.component)}, {long_date(i.date)}.")
        w.say((f"The outage lasted {i.duration} minutes.",
               f"Time to recovery was {i.duration} minutes."),
              (i.key, "duration", i.duration))
        w.say((f"It was first noticed through {i.detected_by}.",
               f"Detection came from {i.detected_by}."),
              (i.key, "detected_by", i.detected_by))
        w.heading("Root cause")
        w.say((f"The root cause was {i.root_cause}.",
               f"Investigation traced the failure to {i.root_cause}."),
              (i.key, "root_cause", i.root_cause))
        w.say((f"{link(i.resolved_by)} resolved it.",
               f"The fix was applied by {link(i.resolved_by)}."),
              (i.key, "resolved_by", i.resolved_by))
        if i.follow_up:
            w.say(f"The follow-up decision is recorded in {link(i.follow_up)}.",
                  (i.key, "follow_up", i.follow_up))
        w.filler(filler.INCIDENT, 2)

    superseded = {d.supersedes for d in div.decisions if d.supersedes}
    for d in div.decisions:
        w = writer(d.key, "decision")
        status = "superseded" if d.key in superseded else "accepted"
        w.front("date", d.date.isoformat(), d.key, "date")
        w.front("project", link(d.project), d.key, "project", d.project)
        w.front("status", status, d.key, "status")
        w.front("tags", ["decision", f"adr/{status}"])
        w.say(f"Decision record for {link(d.project)}: {d.title.split(' ', 1)[1]}.")
        w.heading("Decision")
        w.say((f"We will use {d.chosen}.", f"The team settled on {d.chosen}."),
              (d.key, "chosen", d.chosen))
        w.say((f"The alternative considered and turned down was {d.rejected}.",
               f"{d.rejected[0].upper()}{d.rejected[1:]} was evaluated and rejected."),
              (d.key, "rejected", d.rejected))
        w.say(f"The deciding argument: {d.rationale}.", (d.key, "rationale", d.rationale))
        w.say((f"Signed off by {link(d.decided_by)} on {long_date(d.date)}.",
               f"{link(d.decided_by)} made the call on {long_date(d.date)}."),
              (d.key, "decided_by", d.decided_by))
        if d.supersedes:
            w.say(f"This replaces {link(d.supersedes)}.", (d.key, "supersedes", d.supersedes))
        if d.follows_incident:
            w.say(f"It was prompted by {link(d.follows_incident)}.",
                  (d.key, "follows_incident", d.follows_incident))
        w.filler(filler.DECISION, 2)

    for m in div.meetings:
        w = writer(m.key, "meeting")
        w.front("date", m.date.isoformat(), m.key, "date")
        w.front("project", link(m.project), m.key, "project", m.project)
        w.front("tags", ["meeting"])
        w.say(f"Sync for {link(m.project)} on {long_date(m.date)}.")
        w.say((f"{link(m.facilitator)} ran the session.",
               f"Facilitated by {link(m.facilitator)}."),
              (m.key, "facilitator", m.facilitator))
        w.say(f"Present: {_people(m.attendees)}.", (m.key, "attendees", tuple(m.attendees)))
        if m.decisions:
            w.say("Decisions revisited: " + ", ".join(link(x) for x in m.decisions) + ".",
                  (m.key, "decisions", tuple(m.decisions)))
        w.filler(filler.MEETING, 2)
        w.heading("Actions")
        for owner, task, due in m.actions:
            w.say(f"- {link(owner)} to {task} by {long_date(due)}.",
                  (m.key, f"action:{task}", (owner, due.isoformat())))

    for g in div.logs:
        w = writer(g.key, "log")
        w.front("date", g.date.isoformat())
        w.front("author", link(g.author))
        w.front("tags", ["journal"])
        chatter = rng.sample(filler.LOG, 3)
        w.say(chatter[0])
        w.say(chatter[1])
        w.say(f"Sat in on {link(g.meeting)}.", (g.key, "meeting", g.meeting))
        if g.alias and g.alias_target:
            w.say((f"Still thinking about {link(g.alias_target, g.alias)}.",
                   f"Spent a while rereading {link(g.alias_target, g.alias)}."),
                  (g.key, "alias", (g.alias, g.alias_target)))
        w.say(f"Caught up with {_people(g.people)} afterwards.",
              (g.key, "people", tuple(g.people)))
        w.say(chatter[2])

    r = writer(f"Q3 2024 review ({div.name})", "review")
    r.front("quarter", "2024-Q3")
    r.front("tags", ["review"])
    r.say(f"Quarterly review for the {link(div.name)}.")
    remarks = rng.sample(filler.REVIEW, 5)
    asides = rng.sample(filler.PROJECT, len(div.projects))
    r.say(remarks[0])
    r.say(remarks[1])
    for pr, aside in zip(div.projects, asides, strict=True):
        r.heading(pr.key.removeprefix("Project "))
        r.say(f"{link(pr.key)} closed the quarter with its status at {pr.status}.",
              (pr.key, "status", pr.status))
        r.say((f"Measured uptime for the quarter was {pr.uptime}%.",
               f"Its services held {pr.uptime}% uptime over the quarter."),
              (pr.key, "uptime", pr.uptime))
        r.say((f"The team closed {pr.tickets_closed} tickets.",
               f"{pr.tickets_closed} tickets were closed."),
              (pr.key, "tickets_closed", pr.tickets_closed))
        r.say(aside)
    r.heading("Other notes")
    for remark in remarks[2:]:
        r.say(remark)
    return notes
