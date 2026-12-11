"""The seeded world behind the vault: divisions of people, projects, incidents...

A division is a closed cluster. Nothing in one division refers to another, so a
larger vault is the small vault plus distractor divisions and every question
keeps its ground truth at every vault size.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass, field

from lrr.vault.names import Namer

ROLES = (
    "Staff Engineer|Senior Engineer|Engineer|Site Reliability Engineer|Data Engineer|"
    "Engineering Manager|Product Manager|QA Engineer|Security Engineer|Technical Writer"
).split("|")
SKILLS = (
    "Rust|Go|Python|TypeScript|Kotlin|PostgreSQL|Kafka|Terraform|Kubernetes|gRPC|GraphQL|"
    "observability|capacity planning|threat modelling|load testing|data modelling|"
    "incident command|technical writing|accessibility|release engineering"
).split("|")
LANGUAGES = "Rust|Go|Python|TypeScript|Kotlin|Java|Elixir|Scala".split("|")
STATUSES = "active|paused|completed|at-risk".split("|")
FOCUS = (
    "payments reliability|search relevance|data platform|developer tooling|identity and access|"
    "mobile clients|billing and invoicing|logistics routing|fraud detection|content delivery|"
    "analytics pipelines|partner integrations|notification delivery|pricing experiments"
).split("|")
ROOT_CAUSES = (
    "an expired TLS certificate|a misconfigured feature flag|a full disk on the primary node|"
    "a schema migration that locked a hot table|a retry storm after a dependency timeout|"
    "a stale DNS record|clock drift between replicas|an unbounded queue consumer|"
    "a leaked database connection pool|a bad canary threshold|a mistyped firewall rule|"
    "an exhausted file-descriptor limit|a cache stampede after a cold start|"
    "a dependency upgrade that changed a default timeout|a failed leader election|"
    "an out-of-date runbook step|a corrupted index segment|a rate limiter set ten times too low|"
    "a memory leak in a JSON parser|a certificate pinned to the wrong region|"
    "a batch job that overlapped with peak traffic|an unindexed query introduced in a release|"
    "a load balancer health check pointed at the wrong port|a secret rotated in only one region|"
    "a time-zone bug in a scheduling rule|a partial network partition|"
    "a deploy that skipped a config reload|an overflowing 32-bit counter"
).split("|")
MONITORS = (
    "a latency SLO burn alert|a synthetic checkout probe|a customer support escalation|"
    "an error-budget dashboard|a queue-depth alarm|an on-call engineer's manual check|"
    "a canary comparison job|a partner's status email"
).split("|")
OPTIONS = (
    ("PostgreSQL", "DynamoDB"), ("Kafka", "RabbitMQ"), ("gRPC", "REST over HTTP"),
    ("a monorepo", "per-service repositories"), ("blue-green deploys", "rolling deploys"),
    ("server-side rendering", "a static export"), ("event sourcing", "a CRUD data model"),
    ("OpenTelemetry", "a vendor agent"), ("feature flags", "long-lived release branches"),
    ("a managed queue", "a self-hosted queue"), ("row-level security", "application-level checks"),
    ("nightly batch loads", "change data capture"), ("Terraform", "hand-written scripts"),
    ("a write-through cache", "a read-aside cache"), ("trunk-based development", "git flow"),
    ("contract tests", "end-to-end tests only"), ("a single region", "active-active regions"),
    ("ULIDs", "auto-increment ids"),
)
RATIONALES = (
    "it cut the on-call load the most|the team already had operational experience with it|"
    "it was the only option that met the audit requirement|it kept the migration reversible|"
    "it halved the projected hosting bill|it removed a single point of failure|"
    "it shortened the release cycle from weeks to days|the benchmark showed it held under peak load|"
    "it needed no new vendor contract|it made the failure mode visible instead of silent"
).split("|")
VENDOR_KINDS = (
    "log analytics|managed Postgres|SMS delivery|map tiles|payment processing|feature flags|"
    "error tracking|CDN|identity provider|data warehouse"
).split("|")
WEEKDAYS = "Monday|Tuesday|Wednesday|Thursday|Friday".split("|")
CADENCES = "weekly|every two weeks|monthly|every six weeks".split("|")
WINDOWS = (
    "Tuesday 10:00-12:00|Wednesday 14:00-16:00|Thursday 09:00-11:00|Monday 15:00-17:00|"
    "Friday 08:00-10:00"
).split("|")
ALIASES = (
    "the long night|the Tuesday mess|that pager storm|the quiet fix|the big rethink|"
    "the awkward one|the marathon session|the one with the cake|the fire drill|the slow burn|"
    "the surprise visit|the short straw|the weekend special|the coffee-machine summit|"
    "the green-light moment|the rain-check|the second attempt|the photo finish"
).split("|")
TASKS = (
    "draft the rollback plan|update the capacity forecast|write the customer notice|"
    "add the missing dashboard|review the access list|pair on the flaky test|"
    "schedule the load test|close out the audit findings|refresh the runbook|"
    "collect the vendor quotes|profile the slow endpoint|document the data contract"
).split("|")


@dataclass
class Office:
    key: str
    city: str
    opened: int
    site_lead: str = ""


@dataclass
class Team:
    key: str
    name: str
    focus: str
    office: str
    founded: int
    lead: str = ""
    members: list[str] = field(default_factory=list)
    oncall_day: str = ""
    escalation: str = ""
    review_cadence: str = ""
    deploy_window: str = ""
    onboarding_buddy: str = ""


@dataclass
class Person:
    key: str
    name: str
    role: str
    team: str
    office: str
    joined: dt.date
    skills: list[str]
    mentor: str | None = None


@dataclass
class Project:
    key: str
    name: str
    team: str
    lead: str
    sponsor: str
    status: str
    start: dt.date
    target: dt.date
    budget: int
    goal: str
    components: list[str]
    depends_on: str | None = None
    uptime: float = 0.0
    tickets_closed: int = 0


@dataclass
class Component:
    key: str
    name: str
    owner_team: str
    maintainer: str
    language: str
    tier: int
    introduced: int
    vendor: str | None = None
    depends_on: list[str] = field(default_factory=list)


@dataclass
class Incident:
    key: str
    component: str
    date: dt.date
    severity: int
    duration: int
    root_cause: str
    resolved_by: str
    detected_by: str
    follow_up: str | None = None


@dataclass
class Decision:
    key: str
    title: str
    project: str
    date: dt.date
    decided_by: str
    chosen: str
    rejected: str
    rationale: str
    supersedes: str | None = None
    follows_incident: str | None = None


@dataclass
class Meeting:
    key: str
    title: str
    project: str
    date: dt.date
    facilitator: str
    attendees: list[str]
    decisions: list[str]
    actions: list[tuple[str, str, dt.date]]


@dataclass
class Vendor:
    key: str
    name: str
    kind: str
    contract_value: int
    renewal: dt.date
    account_owner: str


@dataclass
class DailyLog:
    key: str
    title: str
    author: str
    date: dt.date
    meeting: str
    people: list[str]
    alias: str | None = None
    alias_target: str | None = None


@dataclass
class Division:
    index: int
    name: str
    offices: list[Office]
    teams: list[Team]
    people: list[Person]
    projects: list[Project]
    components: list[Component]
    incidents: list[Incident]
    decisions: list[Decision]
    meetings: list[Meeting]
    vendors: list[Vendor]
    logs: list[DailyLog]


def _date(rng: random.Random, start: dt.date, end: dt.date) -> dt.date:
    return start + dt.timedelta(days=rng.randrange((end - start).days + 1))


def _unique_dates(rng: random.Random, n: int, start: dt.date, end: dt.date) -> list[dt.date]:
    seen: set[dt.date] = set()
    while len(seen) < n:
        seen.add(_date(rng, start, end))
    return sorted(seen)


def build_division(rng: random.Random, namer: Namer, index: int) -> Division:
    """One closed cluster. Every key is the title of the note that describes it."""
    d0, d1 = dt.date(2022, 1, 10), dt.date(2025, 6, 30)
    name = f"{namer.word()} Division"

    offices = [Office(f"{namer.word()} Office", "", rng.randint(2009, 2021)) for _ in range(2)]
    for o in offices:
        o.city = o.key.removesuffix(" Office")

    teams = [
        Team(f"Team {namer.word()}", "", focus, rng.choice(offices).key, rng.randint(2015, 2022))
        for focus in rng.sample(FOCUS, 3)
    ]
    for t in teams:
        t.name = t.key

    join_dates = _unique_dates(rng, 14, dt.date(2016, 2, 1), dt.date(2024, 11, 30))
    rng.shuffle(join_dates)
    people: list[Person] = []
    for i in range(14):
        team = teams[i % 3]
        office = team.office if rng.random() < 0.65 else rng.choice(offices).key
        p = Person(namer.person(), "", rng.choice(ROLES), team.key, office, join_dates[i],
                   rng.sample(SKILLS, 3))
        p.name = p.key
        people.append(p)
        team.members.append(p.key)
    by_name = {p.key: p for p in people}
    for t in teams:
        t.lead = min(t.members, key=lambda m: by_name[m].joined)
        others = [m for m in t.members if m != t.lead]
        t.escalation, t.onboarding_buddy = rng.sample(others, 2)
        t.oncall_day = rng.choice(WEEKDAYS)
        t.review_cadence = rng.choice(CADENCES)
        t.deploy_window = rng.choice(WINDOWS)
    leads = {t.lead for t in teams}
    for p in people:
        earlier = [q.key for q in people if q.joined < p.joined]
        if p.key not in leads and earlier:
            p.mentor = rng.choice(earlier)
    for o in offices:
        o.site_lead = rng.choice([p.key for p in people if p.office == o.key] or
                                 [p.key for p in people])

    vendors = [
        Vendor(f"{namer.word()} Systems", "", kind, rng.randrange(40, 900) * 1000,
               _date(rng, dt.date(2025, 7, 1), dt.date(2027, 6, 30)), rng.choice(people).key)
        for kind in rng.sample(VENDOR_KINDS, 4)
    ]
    for v in vendors:
        v.name = v.key

    components: list[Component] = []
    for i in range(8):
        team = teams[i % 3]
        c = Component(namer.component(), "", team.key, rng.choice(team.members),
                      rng.choice(LANGUAGES), rng.randint(1, 3), rng.randint(2016, 2023))
        c.name = c.key
        if i < 4:
            c.vendor = vendors[i].key
        if components and rng.random() < 0.6:
            c.depends_on = rng.sample([x.key for x in components], min(len(components), 1))
        components.append(c)

    projects: list[Project] = []
    starts = _unique_dates(rng, 6, d0, dt.date(2024, 12, 15))
    budgets = rng.sample(range(120, 2400, 5), 6)
    for i in range(6):
        team = teams[i % 3]
        outsiders = [p.key for p in people if p.team != team.key]
        start = starts[i]
        pr = Project(f"Project {namer.word()}", "", team.key, rng.choice(team.members),
                     rng.choice(outsiders), rng.choice(STATUSES), start,
                     start + dt.timedelta(days=rng.randint(120, 540)), budgets[i] * 1000,
                     rng.choice(FOCUS), rng.sample([c.key for c in components], 3),
                     uptime=round(rng.uniform(97.0, 99.99), 2),
                     tickets_closed=rng.randint(12, 240))
        pr.name = pr.key
        if projects and i % 2 == 1:
            pr.depends_on = rng.choice(projects).key
        projects.append(pr)

    decisions: list[Decision] = []
    option_pairs = rng.sample(OPTIONS, 8)
    for i, date in enumerate(_unique_dates(rng, 8, d0, d1)):
        pr = projects[i % 6]
        chosen, rejected = option_pairs[i] if rng.random() < 0.5 else option_pairs[i][::-1]
        key = namer.serial("ADR")
        decisions.append(Decision(key, f"{key} {chosen} for {pr.key.removeprefix('Project ')}",
                                  pr.key, date, rng.choice(people).key, chosen, rejected,
                                  rng.choice(RATIONALES)))
    for later in decisions[6:]:
        prior = [x for x in decisions if x.project == later.project and x.date < later.date]
        if prior:
            later.supersedes = prior[0].key

    incidents: list[Incident] = []
    causes = rng.sample(ROOT_CAUSES, 9)
    durations = rng.sample(range(9, 420), 9)
    for i, date in enumerate(_unique_dates(rng, 9, d0, d1)):
        incidents.append(Incident(namer.serial("INC"), components[i % 8].key, date,
                                  rng.choice((1, 2, 2, 3)), durations[i], causes[i],
                                  rng.choice(people).key, rng.choice(MONITORS)))
    for inc, dec in zip(rng.sample(incidents, 4), rng.sample(decisions, 4), strict=True):
        if dec.date > inc.date:
            inc.follow_up, dec.follows_incident = dec.key, inc.key

    meetings: list[Meeting] = []
    for i, date in enumerate(_unique_dates(rng, 10, d0, d1)):
        pr = projects[i % 6]
        attendees = rng.sample([p.key for p in people], rng.randint(3, 5))
        cited = [x.key for x in decisions if x.project == pr.key and x.date <= date]
        actions = [(rng.choice(attendees), task, date + dt.timedelta(days=rng.randint(3, 30)))
                   for task in rng.sample(TASKS, 2)]
        meetings.append(Meeting(f"{date.isoformat()} {pr.key.removeprefix('Project ')} sync", "",
                                pr.key, date, attendees[0], attendees,
                                rng.sample(cited, min(len(cited), rng.randint(0, 2))), actions))
    for m in meetings:
        m.title = m.key

    logs: list[DailyLog] = []
    authors = rng.sample([p.key for p in people], 2)
    aliases = rng.sample(ALIASES, 10)
    dated = [(x.key, x.date) for x in (*incidents, *decisions, *meetings)]
    taken: set[dt.date] = set()
    for i, m in enumerate(rng.sample(meetings, 10)):
        author = authors[i % 2]
        date = m.date + dt.timedelta(days=rng.randint(0, 2))
        while date in taken:
            date += dt.timedelta(days=1)
        taken.add(date)
        earlier = [key for key, when in dated if when <= date and key != m.key]
        target = rng.choice(earlier) if i % 2 == 0 and earlier else None
        log = DailyLog(f"Log {date.isoformat()} ({author})", "", author, date, m.key,
                       rng.sample([p.key for p in people if p.key != author], 2),
                       aliases[i] if target else None, target)
        log.title = log.key
        logs.append(log)

    return Division(index, name, offices, teams, people, projects, components, incidents,
                    decisions, meetings, vendors, logs)


def build_world(seed: int, divisions: int) -> list[Division]:
    """Division i is the same in every world that has at least i+1 divisions."""
    rng = random.Random(seed)
    namer = Namer(rng)
    return [build_division(rng, namer, i) for i in range(divisions)]
