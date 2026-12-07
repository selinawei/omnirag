"""Seeded synthetic corpora of the all-format set (8 held-out formats) and of the dev formats (H4).

Every `generate_<fmt>(files_dir)` writes the files of one corpus and returns its *facts*: the generator's own records
with every value exactly as written to the files (after rounding), from which `questions.py` computes the gold
answers. `reference_parsers.py` reads the values back from the files, an independent path; `build.verify` requires the
two to agree on every question.

Corpora (fictional people, organisations and places; no third-party data):

- `eml`: 3 monthly MIME digests (multipart/digest of message/rfc822 parts) of a team mailing list, an invoice email
  (multipart/alternative, HTML line-item table) and an email with a base64 CSV attachment (on-call roster);
- `gpx`: 4 monthly GPX 1.1 activity exports (tracks with segments, elevation, time, Garmin heart-rate/cadence
  extensions; waypoints);
- `slack`: 2 Slack workspace exports (zip: `channels.json`, `users.json`, `integration_logs.json`,
  `<channel>/<YYYY-MM-DD>.json`), one per quarter. The router sees each zip as one file;
- `health`: 2 Apple Health `export.xml` files (DTD, `Me`, `Record` with `MetadataEntry`, `Workout` with
  `WorkoutStatistics`/`WorkoutRoute`, `ActivitySummary`), local times with the UTC offset in force (DST changes);
- `parquet`: 3 monthly trip-record files (TLC yellow-taxi schema) plus a zone lookup file;
- `pptx`: 4 decks (two quarterly business reviews, a roadmap, an all-hands) with tables and speaker notes;
- `epub`: a novel (12 chapters) and a field guide whose chapters contain species tables;
- `ipynb`: 4 notebooks with stream, execute_result (text/plain + text/html DataFrames), display_data (PNG) and error
  outputs.

Dev formats (2-3 files each, one malformed): `ics`, `vcf`, `srt`, `bib`.

Determinism: all randomness comes from `random.Random(f"{SEED}:{fmt}")`; timestamps inside files are fixed; zip
containers (pptx, epub, Slack) are rewritten with fixed entry times; nothing iterates over a set.
"""

from __future__ import annotations

import base64
import calendar
import json
import math
import random
import struct
import unicodedata
import uuid
import warnings
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from email.charset import QP, Charset
from email.mime.base import MIMEBase
from email.mime.message import MIMEMessage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.policy import compat32
from email.utils import format_datetime, formataddr
from html import escape as html_escape
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr
from zoneinfo import ZoneInfo

SEED = "allformat-2026"
FORMATS = ("eml", "gpx", "slack", "health", "parquet", "pptx", "epub", "ipynb")
DEV_FORMATS = ("ics", "vcf", "srt", "bib")
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)
EARTH_RADIUS_KM = 6371.0

FIRST_NAMES = (
    "Priya", "Tomasz", "Aiko", "Mateo", "Zoë", "Kwame", "Ingrid", "Rafael", "Leila", "Oskar", "Nadia", "Elias", "Mei",
    "Callum", "Sofia", "Dmitri", "Amara", "Jonas", "Yara", "Felix", "Hana", "Luca", "Imani", "Theo", "Saanvi", "Bruno",
    "Freya", "Omar", "Clara", "Kenji",
)  # fmt: skip
LAST_NAMES = (
    "Raman", "Kowalski", "Tanaka", "Ibarra", "Laurent", "Mensah", "Halvorsen", "Duarte", "Haddad", "Lindqvist",
    "Petrova", "Brandt", "Chen", "MacLeod", "Rossi", "Volkov", "Okafor", "Weber", "Nasser", "Schulz", "Sato",
    "Bianchi", "Njoroge", "Fischer", "Iyer", "Costa", "Eriksen", "Farouk", "Moreau", "Okada",
)  # fmt: skip


def corpus_name(fmt: str) -> str:
    """`allformat_<fmt>` for a held-out format, `devformat_<fmt>` for a dev format."""
    if fmt in FORMATS:
        return f"allformat_{fmt}"
    if fmt in DEV_FORMATS:
        return f"devformat_{fmt}"
    raise KeyError(f"unknown format {fmt!r}")


def rng_for(fmt: str) -> random.Random:
    return random.Random(f"{SEED}:{fmt}")


def pick_people(rng: random.Random, n: int) -> list[str]:
    """`n` distinct full names (distinct first and last names)."""
    firsts, lasts = list(FIRST_NAMES), list(LAST_NAMES)
    rng.shuffle(firsts)
    rng.shuffle(lasts)
    return [f"{f} {last}" for f, last in zip(firsts, lasts, strict=True)][:n]


def ascii_handle(name: str, sep: str = ".") -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return sep.join(plain.lower().split())


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def write_zip(path: Path, members: list[tuple[str, bytes]], stored: tuple[str, ...] = ()) -> None:
    """A zip whose bytes depend only on the members: fixed entry times, Unix creator, deflate except `stored`."""
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members:
            info = zipfile.ZipInfo(name, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED if name in stored else zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            info.create_system = 3
            z.writestr(info, data)


def rezip(path: Path, stored: tuple[str, ...] = ()) -> None:
    with zipfile.ZipFile(path) as z:
        members = [(i.filename, z.read(i)) for i in z.infolist()]
    write_zip(path, members, stored)


def poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def fmt_num(x: float, digits: int) -> str:
    """A float rounded to `digits` decimals, written the way Python prints it (no trailing zeros beyond one)."""
    return repr(round(x, digits))


def tiny_png(rng: random.Random, width: int = 32, height: int = 20) -> bytes:
    """A small valid PNG (grey noise), deterministic for a given rng state."""
    raw = b"".join(b"\x00" + bytes(rng.randrange(120, 230) for _ in range(width)) for _ in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


# ================================================================================================================ GPX
GPX_TPX_NS = "http://www.garmin.com/xmlschemas/TrackPointExtension/v1"
GPX_MONTHS = ((2026, 3), (2026, 4), (2026, 5), (2026, 6))
GPX_ATHLETE = "Lena Hartmann"
GPX_ORIGIN = (46.9480, 7.4474)
GPX_HIKES = (
    ("Grauhorn Ridge Traverse", "Grauhorn"), ("Lake Selm Circuit", "Selmkopf"), ("Falkenstein Summit", "Falkenstein"),
    ("Birchwood Gorge Trail", "Birchwood Lookout"), ("Kessel Pass Loop", "Kessel Pass"),
    ("Hollow Pine Ascent", "Hollow Pine Crest"), ("Seealp Panorama Trail", "Seealp Ridge"),
)  # fmt: skip
GPX_DT = {"running": 10, "cycling": 15, "hiking": 20}  # seconds between track points


@dataclass(frozen=True)
class TrackPoint:
    lat: float
    lon: float
    ele: float
    time: datetime
    hr: int | None
    cad: int | None


@dataclass
class Track:
    file: str
    index: int  # 1-based position among the tracks of its file
    name: str
    kind: str  # GPX <type>
    segments: list[list[TrackPoint]]

    @property
    def points(self) -> list[TrackPoint]:
        return [p for seg in self.segments for p in seg]

    @property
    def start(self) -> datetime:
        return self.segments[0][0].time

    @property
    def end(self) -> datetime:
        return self.segments[-1][-1].time

    @property
    def date(self) -> str:
        return self.start.date().isoformat()


@dataclass
class GpxWaypoint:
    file: str
    name: str
    lat: float
    lon: float
    ele: float
    sym: str
    kind: str
    desc: str


@dataclass
class GpxFacts:
    athlete: str
    files: list[str]
    tracks: list[Track]
    waypoints: list[GpxWaypoint]
    double_ride_date: str
    long_run_date: str


def _gpx_plan(rng: random.Random, year: int, month: int, *, hikes: int, double_ride: bool, long_run: bool) -> list:
    """(kind, day, start hour, variant) of every activity of a month; variant is 'long' for the long run."""
    days = [date(year, month, d) for d in range(1, calendar.monthrange(year, month)[1] + 1)]
    saturdays = [d for d in days if d.weekday() == 5]
    hike_days = sorted(rng.sample(saturdays, hikes))
    ride_day = rng.choice([d for d in saturdays if d not in hike_days]) if double_ride else None
    long_day = rng.choice([d for d in days if d.weekday() == 6]) if long_run else None
    plan = []
    for d in days:
        weekday = d.weekday()
        if d in hike_days:
            plan.append(("hiking", d, 8.0 + rng.random() * 1.5, ""))
        elif d == ride_day:
            plan.append(("cycling", d, 7.0 + rng.random(), ""))
            plan.append(("cycling", d, 16.0 + rng.random(), ""))
        elif d == long_day:
            plan.append(("running", d, 7.5 + rng.random(), "long"))
        elif weekday in (1, 3) and rng.random() < 0.85:
            plan.append(("running", d, rng.choice((6.25, 12.1, 17.4)) + rng.random() * 0.6, ""))
        elif weekday == 6 and rng.random() < 0.85:
            plan.append(("cycling", d, 8.5 + rng.random() * 2, ""))
        elif weekday == 5 and rng.random() < 0.4:
            plan.append(("running", d, 9.0 + rng.random(), ""))
    return plan


def _gpx_minutes(rng: random.Random, kind: str, variant: str) -> float:
    if variant == "long":
        return rng.uniform(112, 121)
    if kind == "running":  # never within 3.5 minutes of 45 (question gpx-02 counts runs longer than 45 minutes)
        return rng.uniform(26, 41.5) if rng.random() < 0.5 else rng.uniform(48.5, 72)
    if kind == "cycling":
        return rng.uniform(55, 140)
    return rng.uniform(160, 300)


def _gpx_points(rng: random.Random, kind: str, variant: str, start: datetime, minutes: float) -> list[TrackPoint]:
    dt = GPX_DT[kind]
    n = int(minutes * 60 // dt) + 1
    speed = {"running": rng.uniform(2.6, 3.3), "cycling": rng.uniform(6.0, 8.0), "hiking": rng.uniform(1.0, 1.3)}[kind]
    if variant == "long":
        speed = rng.uniform(2.9, 3.1)
    heading = rng.uniform(0, 2 * math.pi)
    lat, lon = GPX_ORIGIN[0] + rng.uniform(-0.03, 0.03), GPX_ORIGIN[1] + rng.uniform(-0.03, 0.03)
    base = rng.uniform(850, 1100) if kind == "hiking" else rng.uniform(520, 580)
    climb = {"hiking": rng.uniform(600, 1100), "cycling": rng.uniform(20, 70), "running": rng.uniform(5, 15)}[kind]
    hr0 = {"running": 148, "cycling": 130, "hiking": 104}[kind] + rng.uniform(-6, 6)
    points = []
    for i in range(n):
        frac = i / (n - 1)
        if i:
            heading += rng.gauss(0, 0.12)
            step = speed * dt * max(0.3, 1 + rng.gauss(0, 0.1))
            lat += step * math.cos(heading) / 111_195.0
            lon += step * math.sin(heading) / (111_195.0 * math.cos(math.radians(lat)))
        ele = base + climb * math.sin(math.pi * frac) + rng.gauss(0, 0.5)
        hr = None if rng.random() < 0.03 else round(hr0 + 14 * math.sin(math.pi * frac) + rng.gauss(0, 4))
        cad = None if kind == "hiking" or hr is None else round((86 if kind == "running" else 84) + rng.gauss(0, 3))
        points.append(TrackPoint(round(lat, 6), round(lon, 6), round(ele, 1), start + timedelta(seconds=i * dt), hr, cad))
    return points


def _gpx_segments(rng: random.Random, kind: str, points: list[TrackPoint]) -> list[list[TrackPoint]]:
    """Rides may pause: the second segment resumes at the last point's place and elevation (no distance or gain)."""
    if kind != "cycling" or rng.random() >= 0.4:
        return [points]
    k = rng.randint(len(points) // 3, 2 * len(points) // 3)
    pause = timedelta(seconds=rng.randint(120, 480))
    last = points[k - 1]
    resumed = [replace(last, time=last.time + pause)] + [replace(p, time=p.time + pause) for p in points[k:]]
    return [points[:k], resumed]


def _gpx_name(kind: str, variant: str, hour: float, hikes: list[tuple[str, str]]) -> str:
    if variant == "long":
        return "Long Run"
    if kind == "running":
        return "Morning Run" if hour < 11 else "Lunch Run" if hour < 14 else "Evening Run"
    if kind == "cycling":
        return "Morning Ride" if hour < 11 else "Afternoon Ride" if hour < 15 else "Evening Ride"
    return hikes.pop(0)[0]


def _gpx_write(path: Path, title: str, export_time: datetime, tracks: list[Track], waypoints: list[GpxWaypoint]) -> None:
    from xml.etree import ElementTree as ET

    import gpxpy.gpx

    g = gpxpy.gpx.GPX()
    g.creator = "Wayfarer Sync 4.2"
    g.name = title
    g.author_name = GPX_ATHLETE
    g.time = export_time
    g.nsmap["gpxtpx"] = GPX_TPX_NS
    for w in waypoints:
        g.waypoints.append(
            gpxpy.gpx.GPXWaypoint(w.lat, w.lon, elevation=w.ele, name=w.name, description=w.desc, symbol=w.sym,
                                  type=w.kind)
        )  # fmt: skip
    for t in tracks:
        trk = gpxpy.gpx.GPXTrack(name=t.name)
        trk.type = t.kind
        for seg in t.segments:
            out = gpxpy.gpx.GPXTrackSegment()
            for p in seg:
                q = gpxpy.gpx.GPXTrackPoint(p.lat, p.lon, elevation=p.ele, time=p.time)
                if p.hr is not None or p.cad is not None:
                    ext = ET.Element(f"{{{GPX_TPX_NS}}}TrackPointExtension")
                    if p.hr is not None:
                        ET.SubElement(ext, f"{{{GPX_TPX_NS}}}hr").text = str(p.hr)
                    if p.cad is not None:
                        ET.SubElement(ext, f"{{{GPX_TPX_NS}}}cad").text = str(p.cad)
                    q.extensions.append(ext)
                out.points.append(q)
            trk.segments.append(out)
        g.tracks.append(trk)
    path.write_bytes(g.to_xml(version="1.1").encode("utf-8"))


def generate_gpx(files_dir: Path) -> GpxFacts:
    rng = rng_for("gpx")
    hikes = list(GPX_HIKES)
    rng.shuffle(hikes)
    summits = dict(GPX_HIKES)
    long_month = rng.choice([m for _, m in GPX_MONTHS])
    tracks: list[Track] = []
    waypoints: list[GpxWaypoint] = []
    files = []
    for year, month in GPX_MONTHS:
        file = f"activities_{year}-{month:02d}.gpx"
        files.append(file)
        plan = _gpx_plan(rng, year, month, hikes=2 if month in (4, 6) else 1, double_ride=month == 4,
                         long_run=month == long_month)  # fmt: skip
        month_tracks, month_wpts = [], []
        fountain = (round(GPX_ORIGIN[0] + rng.uniform(-0.01, 0.01), 6), round(GPX_ORIGIN[1] + rng.uniform(-0.01, 0.01), 6))
        month_wpts.append(GpxWaypoint(file, "Water fountain", fountain[0], fountain[1], round(rng.uniform(530, 560), 1),
                                      "Drinking Water", "water", "Refill point on the riverside path"))  # fmt: skip
        for kind, day, hour, variant in plan:
            start = datetime(day.year, day.month, day.day, tzinfo=UTC) + timedelta(seconds=int(hour * 3600))
            name = _gpx_name(kind, variant, hour, hikes)
            points = _gpx_points(rng, kind, variant, start, _gpx_minutes(rng, kind, variant))
            track = Track(file, len(month_tracks) + 1, name, kind, _gpx_segments(rng, kind, points))
            month_tracks.append(track)
            if kind == "hiking":
                first = track.points[0]
                top = max(track.points, key=lambda p: p.ele)
                month_wpts.append(GpxWaypoint(file, f"{name} trailhead", first.lat, first.lon, first.ele,
                                              "Parking Area", "parking", f"Start of the {name}"))  # fmt: skip
                month_wpts.append(GpxWaypoint(file, f"{summits[name]} summit", top.lat, top.lon, top.ele, "Summit",
                                              "peak", f"Highest point of the {name}"))  # fmt: skip
        export = datetime(year, month, calendar.monthrange(year, month)[1], 21, 0, tzinfo=UTC)
        _gpx_write(files_dir / file, f"Activities {calendar.month_name[month]} {year}", export, month_tracks, month_wpts)
        tracks += month_tracks
        waypoints += month_wpts
    double = [t.date for t in tracks if t.kind == "cycling" and sum(u.date == t.date for u in tracks) == 2]
    long_run = next(t for t in tracks if t.name == "Long Run")
    return GpxFacts(GPX_ATHLETE, files, tracks, waypoints, double[0], long_run.date)


# ============================================================================================================== Slack
SLACK_WORKSPACE = "Kestrel Labs"
SLACK_TEAM_ID = "T05KSTRL9A"
SLACK_QUARTERS = ((date(2026, 1, 1), date(2026, 3, 31)), (date(2026, 4, 1), date(2026, 6, 30)))
SLACK_TZ = {
    "Europe/Berlin": ("Central European Time", 3600), "Europe/London": ("Greenwich Mean Time", 0),
    "America/New_York": ("Eastern Standard Time", -18000), "Asia/Kolkata": ("India Standard Time", 19800),
}  # fmt: skip
SLACK_TITLES = (
    "Chief Executive Officer", "Chief Operating Officer", "Head of People", "Staff Engineer", "Backend Engineer",
    "Backend Engineer", "Frontend Engineer", "Site Reliability Engineer", "Data Engineer", "Product Designer",
    "UX Researcher", "Design Lead", "Platform Engineer", "Mobile Engineer",
)  # fmt: skip
# name, purpose, topic, weekday rate, weekend rate, thread probability, reaction probability
SLACK_CHANNELS = (
    ("general", "Company-wide announcements and work-based matters", "Office hours 9-17 CET", 1.6, 0.2, 0.15, 0.25),
    ("engineering", "Build, deploy and code review chatter", "Release train: Thursdays", 4.5, 0.3, 0.3, 0.2),
    ("help-desk", "Ask IT and tooling questions here", "Tag the IT on-call for urgent issues", 2.6, 0.1, 0.55, 0.15),
    ("announcements", "Official announcements (posting restricted)", "", 0.45, 0.0, 0.1, 0.85),
    ("design", "Design critiques and research readouts", "Crit every Wednesday 14:00", 1.8, 0.1, 0.35, 0.3),
    ("random", "Non-work banter and water cooler conversation", "", 1.2, 0.4, 0.1, 0.45),
)
SLACK_WORDS = {
    "service": ("billing-api", "ingest-worker", "search-gateway", "auth-service", "notifier", "ledger-sync"),
    "tool": ("Figma", "Jira", "Grafana", "1Password", "Zoom", "Confluence"),
    "feature": ("onboarding flow", "invoice export", "team dashboard", "mobile settings", "audit log view"),
    "place": ("noodle bar", "food trucks", "rooftop cafe", "falafel place"),
    "book": ("The Overstory", "Project Hail Mary", "Klara and the Sun", "The Ministry for the Future"),
    "team": ("platform", "design", "data", "mobile"),
    "room": ("3.14", "2.07", "4.01", "1.22"),
}
SLACK_TEXT = {
    "general": (
        "The coffee machine on the third floor is fixed again",
        "Visitors from a partner company are in the office tomorrow, please keep room {room} free",
        "Please update your profile photos for the new directory",
        "Reminder that the bike room closes at 20:00 this week",
        "Lost and found: a blue umbrella in room {room}",
        "{mention} thanks for organising the offsite logistics!",
    ),
    "engineering": (
        "PR #{n} for {service} is ready for review",
        "Merged #{n}, {service} tests are green again",
        "Heads up: the {service} build is flaky on CI today",
        "Who owns the {service} alerts this week?",
        "I'll pair with {mention} on the {service} migration",
        "Rolling back {service} {version}, seeing elevated 5xx",
        "Benchmarks for {service}: p95 went from {a} ms to {b} ms",
        "{mention} can you take a look at the {service} schema change?",
    ),
    "help-desk": (
        "My VPN keeps dropping since this morning, anyone else?",
        "How do I request access to the {tool} workspace?",
        "Laptop won't pick up the external monitor in room {room}",
        "Password reset for {tool} isn't sending the email",
        "{mention} is the printer on the second floor out of toner again?",
        "Is there a licence available for {tool}?",
    ),
    "announcements": (
        "Reminder: all-hands on Thursday at 16:00 in the atrium",
        "Please welcome {mention} to the {team} team!",
        "The Q2 OKRs are published in the wiki",
        "The office will be closed next Friday for the public holiday",
        "Congrats to the {team} team on shipping the {feature}!",
        "Benefits enrolment closes at the end of the month",
    ),
    "design": (
        "New crit deck for the {feature} is up",
        "Research readout: {n} interviews on the {feature}",
        "{mention} could you review the {feature} empty states?",
        "Updated the icon set in {tool}",
        "Accessibility pass on the {feature} is done",
    ),
    "random": (
        "Who's in for lunch at the {place}?",
        "Photo of the office plant, it's thriving",
        "Book club picks {book} for next month",
        "{mention} congrats on the half marathon!",
        "Anyone selling a used standing desk?",
    ),
}
SLACK_REPLIES = (
    "Thanks!", "Looking into it now", "+1, same here", "Fixed, can you try again?", "I think {mention} knows more",
    "Done", "Great work, congrats!", "Can we sync on this tomorrow?", "Works for me now", "Approved",
)  # fmt: skip
SLACK_REACTIONS = ("+1", "tada", "eyes", "heart", "rocket", "white_check_mark", "joy")


@dataclass
class SlackUser:
    id: str
    name: str
    real_name: str
    display_name: str
    title: str
    tz: str
    is_bot: bool = False
    joined: date | None = None  # account created in 2026 (None: before)
    left: date | None = None  # account deactivated (deleted) on this day


@dataclass
class SlackChannel:
    id: str
    name: str
    purpose: str
    topic: str
    created: int
    creator: str
    members: list[str]


@dataclass
class SlackMessage:
    channel: str
    ts: str
    user: str | None
    text: str
    subtype: str | None = None
    thread_ts: str | None = None  # parents (== ts) and replies
    parent_user: str | None = None  # replies
    reactions: list[tuple[str, list[str]]] = field(default_factory=list)
    bot_id: str | None = None
    username: str | None = None
    client_msg_id: str | None = None

    @property
    def time(self) -> datetime:
        return datetime.fromtimestamp(int(self.ts.split(".")[0]), UTC)

    @property
    def day(self) -> str:
        return self.time.date().isoformat()

    @property
    def is_reply(self) -> bool:
        return self.thread_ts is not None and self.thread_ts != self.ts


@dataclass
class SlackFacts:
    workspace: str
    users: list[SlackUser]
    channels: list[SlackChannel]
    messages: list[SlackMessage]  # all generated; replies to late-June threads fall after the last export window
    files: list[str]  # one export zip per quarter

    def user(self, uid: str) -> SlackUser:
        return next(u for u in self.users if u.id == uid)


def _slack_id(rng: random.Random, prefix: str, used: set[str]) -> str:
    while True:
        out = prefix + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789") for _ in range(9))
        if out not in used:
            used.add(out)
            return out


def _slack_fill(rng: random.Random, template: str, mention: str | None) -> str:
    out = template
    for key, words in SLACK_WORDS.items():
        out = out.replace("{" + key + "}", rng.choice(words))
    a = rng.randint(180, 900)
    out = out.replace("{n}", str(rng.randint(1200, 4800))).replace("{version}", f"v{rng.randint(1, 4)}.{rng.randint(0, 30)}")
    out = out.replace("{a}", str(a)).replace("{b}", str(int(a * rng.uniform(0.5, 0.9))))
    return out.replace("{mention}", f"<@{mention}>" if mention else "someone")


def generate_slack(files_dir: Path) -> SlackFacts:
    rng = rng_for("slack")
    used: set[str] = set()
    names = pick_people(rng, 14)
    users = [
        SlackUser(_slack_id(rng, "U0", used), ascii_handle(n), n, ascii_handle(n.split()[0]), SLACK_TITLES[i],
                  rng.choice(list(SLACK_TZ)))
        for i, n in enumerate(names)
    ]  # fmt: skip
    users[12].left = date(2026, 2, 13)
    users[13].joined = date(2026, 4, 6)
    bot = SlackUser(_slack_id(rng, "U0", used), "deploybot", "deploybot", "", "", "Europe/Berlin", is_bot=True)
    bot_id = _slack_id(rng, "B0", used)
    humans = [u.id for u in users]
    members = {
        "general": humans, "help-desk": humans, "announcements": humans,
        "engineering": [users[i].id for i in (3, 4, 5, 6, 7, 8, 12, 13)],
        "design": [users[i].id for i in (1, 8, 9, 10, 11)],
        "random": [users[i].id for i in (0, 2, 4, 6, 7, 9, 10, 11, 13)],
    }  # fmt: skip
    posters = {**members, "announcements": [users[i].id for i in (0, 1, 2)]}
    channels = [
        SlackChannel(_slack_id(rng, "C0", used), name, purpose, topic, 1609459200 + 86400 * i, users[0].id,
                     members[name])
        for i, (name, purpose, topic, *_rest) in enumerate(SLACK_CHANNELS)
    ]  # fmt: skip
    weight = {u.id: rng.uniform(0.3, 2.0) for u in users}
    by_id = {u.id: u for u in users}
    ts_used: set[str] = set()

    def active(uid: str, day: date) -> bool:
        u = by_id[uid]
        return (u.joined is None or day >= u.joined) and (u.left is None or day < u.left)

    def new_ts(when: datetime) -> str:
        while True:
            ts = f"{int(when.timestamp())}.{rng.randint(0, 999_999):06d}"
            if ts not in ts_used:
                ts_used.add(ts)
                return ts

    def mention_for(channel: str, author: str, day: date) -> str | None:
        others = [m for m in members[channel] if m != author and active(m, day)]
        return rng.choice(others) if others else None

    def reactions_for(channel: str, author: str | None, day: date, prob: float) -> list[tuple[str, list[str]]]:
        if rng.random() >= prob:
            return []
        out = []
        for name in rng.sample(SLACK_REACTIONS, rng.randint(1, 3)):
            pool = [m for m in members[channel] if m != author and active(m, day)]
            out.append((name, rng.sample(pool, min(len(pool), rng.randint(1, 6)))))
        return out

    messages: list[SlackMessage] = []
    day = SLACK_QUARTERS[0][0]
    while day <= SLACK_QUARTERS[-1][1]:
        weekend = day.weekday() >= 5
        midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
        if day == users[13].joined:
            for k, ch in enumerate(c for c in channels if users[13].id in c.members):
                when = midnight + timedelta(hours=9, seconds=7 * k + 3)
                messages.append(SlackMessage(ch.name, new_ts(when), users[13].id,
                                             f"<@{users[13].id}> has joined the channel", subtype="channel_join"))  # fmt: skip
        for name, _purpose, _topic, rate, weekend_rate, thread_p, react_p in SLACK_CHANNELS:
            for _ in range(poisson(rng, weekend_rate if weekend else rate)):
                who = [m for m in posters[name] if active(m, day)]
                author = rng.choices(who, weights=[weight[m] for m in who])[0]
                when = midnight + timedelta(seconds=rng.randint(7 * 3600 + 1800, 18 * 3600 + 1800))
                template = rng.choice(SLACK_TEXT[name])
                mention = mention_for(name, author, day) if "{mention}" in template else None
                msg = SlackMessage(name, new_ts(when), author, _slack_fill(rng, template, mention),
                                   reactions=reactions_for(name, author, day, react_p),
                                   client_msg_id=str(uuid.UUID(int=rng.getrandbits(128), version=4)))  # fmt: skip
                messages.append(msg)
                if rng.random() < thread_p:
                    msg.thread_ts = msg.ts
                    t = when
                    for _ in range(rng.randint(1, 5)):
                        t += timedelta(minutes=rng.randint(3, 240))
                        rday = t.date()
                        pool = [m for m in members[name] if active(m, rday)]
                        replier = rng.choices(pool, weights=[weight[m] for m in pool])[0]
                        text = rng.choice(SLACK_REPLIES)
                        mention = mention_for(name, replier, rday) if "{mention}" in text else None
                        messages.append(
                            SlackMessage(name, new_ts(t), replier, _slack_fill(rng, text, mention), thread_ts=msg.ts,
                                         parent_user=author, reactions=reactions_for(name, replier, rday, 0.1),
                                         client_msg_id=str(uuid.UUID(int=rng.getrandbits(128), version=4)))
                        )  # fmt: skip
            if name == "engineering" and not weekend and rng.random() < 0.7:
                when = midnight + timedelta(seconds=rng.randint(10 * 3600, 17 * 3600))
                text = (f"Deploy of {rng.choice(SLACK_WORDS['service'])} v{rng.randint(1, 4)}.{rng.randint(0, 30)} "
                        "to production succeeded :white_check_mark:")  # fmt: skip
                messages.append(SlackMessage(name, new_ts(when), None, text, subtype="bot_message", bot_id=bot_id,
                                             username="deploybot"))  # fmt: skip
        day += timedelta(days=1)
    messages.sort(key=lambda m: (m.channel, float(m.ts)))
    facts = SlackFacts(SLACK_WORKSPACE, users + [bot], channels, messages, [])
    for start, end in SLACK_QUARTERS:
        file = f"kestrel-labs_slack_export_{start.isoformat()}_{end.isoformat()}.zip"
        facts.files.append(file)
        _slack_write(files_dir / file, facts, start, end, bot_id)
    return facts


def _slack_profile(u: SlackUser) -> dict[str, Any]:
    first, _, _last = u.real_name.partition(" ")
    avatar = ascii_handle(u.real_name, "")[:12].ljust(12, "0")
    return {
        "avatar_hash": f"g{avatar[:11]}", "image_72": f"https://avatars.slack-edge.example/{u.id}_72.png",
        "first_name": first, "real_name": u.real_name, "display_name": u.display_name, "team": SLACK_TEAM_ID,
        "name": u.name, "is_restricted": False, "is_ultra_restricted": False,
    }  # fmt: skip


def _slack_blocks(m: SlackMessage) -> list[dict]:
    elements: list[dict] = []
    rest = m.text
    while "<@" in rest:
        before, _, after = rest.partition("<@")
        uid, _, rest = after.partition(">")
        if before:
            elements.append({"type": "text", "text": before})
        elements.append({"type": "user", "user_id": uid})
    if rest:
        elements.append({"type": "text", "text": rest})
    block_id = format(zlib.crc32(m.ts.encode()), "08x")[:5]
    return [{"type": "rich_text", "block_id": block_id,
             "elements": [{"type": "rich_text_section", "elements": elements}]}]  # fmt: skip


def _slack_message_json(m: SlackMessage, facts: SlackFacts, replies: list[SlackMessage]) -> dict[str, Any]:
    if m.subtype == "bot_message":
        out: dict[str, Any] = {"type": "message", "subtype": "bot_message", "text": m.text, "ts": m.ts,
                               "bot_id": m.bot_id, "username": m.username}  # fmt: skip
    elif m.subtype == "channel_join":
        out = {"type": "message", "subtype": "channel_join", "ts": m.ts, "user": m.user, "text": m.text}
    else:
        assert m.user is not None
        out = {
            "client_msg_id": m.client_msg_id, "type": "message", "text": m.text, "user": m.user, "ts": m.ts,
            "blocks": _slack_blocks(m), "team": SLACK_TEAM_ID, "user_team": SLACK_TEAM_ID,
            "source_team": SLACK_TEAM_ID, "user_profile": _slack_profile(facts.user(m.user)),
        }  # fmt: skip
        if m.thread_ts:
            out["thread_ts"] = m.thread_ts
        if m.thread_ts == m.ts:
            reply_users = list(dict.fromkeys(r.user for r in replies if r.user))
            out.update({
                "reply_count": len(replies), "reply_users_count": len(reply_users),
                "latest_reply": replies[-1].ts if replies else m.ts, "reply_users": reply_users,
                "replies": [{"user": r.user, "ts": r.ts} for r in replies], "is_locked": False, "subscribed": False,
            })  # fmt: skip
        if m.parent_user:
            out["parent_user_id"] = m.parent_user
    if m.reactions:
        out["reactions"] = [{"name": n, "users": us, "count": len(us)} for n, us in m.reactions]
    return out


def _slack_user_json(u: SlackUser, end: date) -> dict[str, Any]:
    first, _, last = u.real_name.partition(" ")
    label, offset = SLACK_TZ[u.tz]
    profile = {
        "title": u.title, "phone": "", "skype": "", "real_name": u.real_name, "real_name_normalized": u.real_name,
        "display_name": u.display_name, "display_name_normalized": u.display_name, "fields": None,
        "status_text": "", "status_emoji": "", "first_name": first if not u.is_bot else "",
        "last_name": last if not u.is_bot else "", "image_72": f"https://avatars.slack-edge.example/{u.id}_72.png",
        "team": SLACK_TEAM_ID,
    }  # fmt: skip
    if u.is_bot:
        profile["bot_id"] = "deploybot"
    return {
        "id": u.id, "team_id": SLACK_TEAM_ID, "name": u.name, "deleted": u.left is not None and u.left <= end,
        "color": format(zlib.crc32(u.id.encode()) & 0xFFFFFF, "06x"), "real_name": u.real_name, "tz": u.tz,
        "tz_label": label, "tz_offset": offset, "profile": profile, "is_admin": u.title.startswith("Chief"),
        "is_owner": u.title == "Chief Executive Officer", "is_primary_owner": u.title == "Chief Executive Officer",
        "is_restricted": False, "is_ultra_restricted": False, "is_bot": u.is_bot, "is_app_user": False,
        "updated": 1767225600 + (zlib.crc32(u.name.encode()) % 7_000_000),
    }  # fmt: skip


def _slack_write(path: Path, facts: SlackFacts, start: date, end: date, bot_id: str) -> None:
    users = [u for u in facts.users if u.joined is None or u.joined <= end]
    uids = {u.id for u in users}
    channels = [
        {
            "id": c.id, "name": c.name, "created": c.created, "creator": c.creator, "is_archived": False,
            "is_general": c.name == "general", "members": [m for m in c.members if m in uids],
            "topic": {"value": c.topic, "creator": c.creator if c.topic else "", "last_set": c.created if c.topic else 0},
            "purpose": {"value": c.purpose, "creator": c.creator, "last_set": c.created},
        }
        for c in facts.channels
    ]  # fmt: skip
    logs = [{"service_id": "B0DEPLOYAPP", "service_type": "Bot", "user_id": facts.users[3].id,
             "user_name": facts.users[3].name, "date": "1764590400", "change_type": "added", "scope": "chat:write",
             "bot_id": bot_id, "reason": "deploy notifications for #engineering"}]  # fmt: skip
    members: list[tuple[str, bytes]] = []
    for name, data in (("channels.json", channels), ("integration_logs.json", logs),
                       ("users.json", [_slack_user_json(u, end) for u in users])):  # fmt: skip
        members.append((name, json.dumps(data, indent=4, ensure_ascii=False).encode("utf-8")))
    replies: dict[str, list[SlackMessage]] = {}
    for m in facts.messages:
        if m.is_reply:
            replies.setdefault(f"{m.channel}:{m.thread_ts}", []).append(m)
    days: dict[tuple[str, str], list[dict]] = {}
    for m in facts.messages:
        if start.isoformat() <= m.day <= end.isoformat():
            days.setdefault((m.channel, m.day), []).append(
                _slack_message_json(m, facts, replies.get(f"{m.channel}:{m.ts}", []))
            )
    for (channel, day), msgs in sorted(days.items()):
        members.append((f"{channel}/{day}.json", json.dumps(msgs, indent=4, ensure_ascii=False).encode("utf-8")))
    write_zip(path, members)


# ======================================================================================================= Apple Health
HEALTH_START = date(2026, 3, 1)
HEALTH_END = date(2026, 5, 31)
HEALTH_DTD = """<!DOCTYPE HealthData [
<!-- HealthKit Export Version: 13 -->
<!ELEMENT HealthData (ExportDate,Me,(Record|Correlation|Workout|ActivitySummary|ClinicalRecord|Audiogram)*)>
<!ATTLIST HealthData
  locale CDATA #REQUIRED
>
<!ELEMENT ExportDate EMPTY>
<!ATTLIST ExportDate
  value CDATA #REQUIRED
>
<!ELEMENT Me EMPTY>
<!ATTLIST Me
  HKCharacteristicTypeIdentifierDateOfBirth                 CDATA #REQUIRED
  HKCharacteristicTypeIdentifierBiologicalSex               CDATA #REQUIRED
  HKCharacteristicTypeIdentifierBloodType                   CDATA #REQUIRED
  HKCharacteristicTypeIdentifierFitzpatrickSkinType         CDATA #REQUIRED
  HKCharacteristicTypeIdentifierCardioFitnessMedicationsUse CDATA #REQUIRED
>
<!ELEMENT Record ((MetadataEntry|HeartRateVariabilityMetadataList)*)>
<!ATTLIST Record
  type          CDATA #REQUIRED
  unit          CDATA #IMPLIED
  value         CDATA #IMPLIED
  sourceName    CDATA #REQUIRED
  sourceVersion CDATA #IMPLIED
  device        CDATA #IMPLIED
  creationDate  CDATA #IMPLIED
  startDate     CDATA #REQUIRED
  endDate       CDATA #REQUIRED
>
<!-- Note: Any Records that appear as children of a correlation also appear as top-level records in this document. -->
<!ELEMENT Correlation ((MetadataEntry|Record)*)>
<!ATTLIST Correlation
  type          CDATA #REQUIRED
  sourceName    CDATA #REQUIRED
  sourceVersion CDATA #IMPLIED
  device        CDATA #IMPLIED
  creationDate  CDATA #IMPLIED
  startDate     CDATA #REQUIRED
  endDate       CDATA #REQUIRED
>
<!ELEMENT Workout ((MetadataEntry|WorkoutEvent|WorkoutRoute|WorkoutStatistics)*)>
<!ATTLIST Workout
  workoutActivityType   CDATA #REQUIRED
  duration              CDATA #IMPLIED
  durationUnit          CDATA #IMPLIED
  totalDistance         CDATA #IMPLIED
  totalDistanceUnit     CDATA #IMPLIED
  totalEnergyBurned     CDATA #IMPLIED
  totalEnergyBurnedUnit CDATA #IMPLIED
  sourceName            CDATA #REQUIRED
  sourceVersion         CDATA #IMPLIED
  device                CDATA #IMPLIED
  creationDate          CDATA #IMPLIED
  startDate             CDATA #REQUIRED
  endDate               CDATA #REQUIRED
>
<!ELEMENT WorkoutEvent ((MetadataEntry)*)>
<!ATTLIST WorkoutEvent
  type         CDATA #REQUIRED
  date         CDATA #REQUIRED
  duration     CDATA #IMPLIED
  durationUnit CDATA #IMPLIED
>
<!ELEMENT WorkoutStatistics EMPTY>
<!ATTLIST WorkoutStatistics
  type      CDATA #REQUIRED
  startDate CDATA #REQUIRED
  endDate   CDATA #REQUIRED
  average   CDATA #IMPLIED
  minimum   CDATA #IMPLIED
  maximum   CDATA #IMPLIED
  sum       CDATA #IMPLIED
  unit      CDATA #IMPLIED
>
<!ELEMENT WorkoutRoute ((MetadataEntry|FileReference)*)>
<!ATTLIST WorkoutRoute
  sourceName    CDATA #REQUIRED
  sourceVersion CDATA #IMPLIED
  device        CDATA #IMPLIED
  creationDate  CDATA #IMPLIED
  startDate     CDATA #REQUIRED
  endDate       CDATA #REQUIRED
>
<!ELEMENT FileReference EMPTY>
<!ATTLIST FileReference
  path CDATA #REQUIRED
>
<!ELEMENT ActivitySummary EMPTY>
<!ATTLIST ActivitySummary
  dateComponents           CDATA #IMPLIED
  activeEnergyBurned       CDATA #IMPLIED
  activeEnergyBurnedGoal   CDATA #IMPLIED
  activeEnergyBurnedUnit   CDATA #IMPLIED
  appleMoveTime            CDATA #IMPLIED
  appleMoveTimeGoal        CDATA #IMPLIED
  appleExerciseTime        CDATA #IMPLIED
  appleExerciseTimeGoal    CDATA #IMPLIED
  appleStandHours          CDATA #IMPLIED
  appleStandHoursGoal      CDATA #IMPLIED
>
<!ELEMENT MetadataEntry EMPTY>
<!ATTLIST MetadataEntry
  key   CDATA #REQUIRED
  value CDATA #REQUIRED
>
]>"""
HK = "HKQuantityTypeIdentifier"
HK_SLEEP = "HKCategoryTypeIdentifierSleepAnalysis"
SLEEP_VALUE = "HKCategoryValueSleepAnalysis"
RECORD_ORDER = (f"{HK}StepCount", f"{HK}HeartRate", f"{HK}RestingHeartRate", f"{HK}BodyMass", HK_SLEEP)


@dataclass
class HealthRecord:
    type: str
    source: str
    source_version: str
    device: str | None
    unit: str | None
    creation: datetime  # UTC; written in the person's local time with its offset
    start: datetime
    end: datetime
    value: str
    metadata: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class WorkoutStat:
    type: str
    average: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    sum: float | None = None
    unit: str = ""


@dataclass
class HealthWorkout:
    activity: str  # e.g. HKWorkoutActivityTypeRunning
    duration_min: float
    source: str
    source_version: str
    device: str
    creation: datetime
    start: datetime
    end: datetime
    stats: list[WorkoutStat]
    metadata: list[tuple[str, str]]
    route: str | None


@dataclass
class ActivityDay:
    day: date
    active_energy: float
    active_goal: int
    exercise: int
    exercise_goal: int
    stand: int
    stand_goal: int


@dataclass
class HealthPerson:
    key: str
    name: str
    file: str
    tz: ZoneInfo
    phone: str
    watch: str
    distance_unit: str
    records: list[HealthRecord]
    workouts: list[HealthWorkout]
    summaries: list[ActivityDay]
    me: dict[str, str]
    export_date: datetime

    def local(self, t: datetime) -> datetime:
        return t.astimezone(self.tz)


@dataclass
class HealthFacts:
    people: dict[str, HealthPerson]


# key, name, time zone, mass unit, distance unit, temperature unit, sex, birth date, active-energy goal, plan
HEALTH_PEOPLE = (
    ("alex", "Alex Moreau", "Europe/Berlin", "kg", "km", "degC", "HKBiologicalSexFemale", "1991-06-23", 480,
     {1: "Running", 3: "Running", 5: "Running", 0: "Yoga", 2: "TraditionalStrengthTraining"}),
    ("jordan", "Jordan Ellis", "America/New_York", "lb", "mi", "degF", "HKBiologicalSexMale", "1986-11-02", 620,
     {1: "Cycling", 3: "Cycling", 6: "Cycling", 5: "TraditionalStrengthTraining", 0: "Walking", 4: "Walking"}),
)  # fmt: skip
WORKOUT_MINUTES = {"Running": (24, 62), "Cycling": (40, 125), "Walking": (20, 55), "Yoga": (28, 48),
                   "TraditionalStrengthTraining": (32, 58)}  # fmt: skip
WORKOUT_KCAL_PER_MIN = {"Running": (10.0, 12.5), "Cycling": (8.0, 10.5), "Walking": (4.0, 5.2), "Yoga": (2.8, 3.6),
                        "TraditionalStrengthTraining": (5.0, 6.4)}  # fmt: skip
WORKOUT_HR = {"Running": 152, "Cycling": 138, "Walking": 104, "Yoga": 92, "TraditionalStrengthTraining": 118}
WORKOUT_SPEED_KMH = {"Running": (9.6, 11.6), "Cycling": (18.0, 26.0), "Walking": (4.4, 5.6)}
EXERCISE_CREDIT = {"Running": 1.0, "Cycling": 1.0, "Walking": 0.9, "Yoga": 0.5, "TraditionalStrengthTraining": 0.8}


def hk_time(t: datetime, tz: ZoneInfo) -> str:
    return t.astimezone(tz).strftime("%Y-%m-%d %H:%M:%S %z")


def _hk_local(day: date, minutes: float, tz: ZoneInfo) -> datetime:
    """UTC instant of a local wall time `minutes` after local midnight of `day` (seconds resolution)."""
    local = datetime(day.year, day.month, day.day, tzinfo=tz) + timedelta(seconds=int(minutes * 60))
    return local.astimezone(UTC)


def _hk_device(rng: random.Random, kind: str) -> str:
    addr = f"0x{rng.getrandbits(36):09x}"
    if kind == "watch":
        return (f"<<HKDevice: {addr}>, name:Apple Watch, manufacturer:Apple Inc., model:Watch, hardware:Watch6,14, "
                "software:10.4, creation date:2025-11-02 18:21:07 +0000>")  # fmt: skip
    return (f"<<HKDevice: {addr}>, name:iPhone, manufacturer:Apple Inc., model:iPhone, hardware:iPhone15,2, "
            "software:17.4.1, creation date:2025-10-12 09:15:44 +0000>")  # fmt: skip


def _health_person(rng: random.Random, spec: tuple) -> HealthPerson:
    key, name, tzname, mass_unit, dist_unit, temp_unit, sex, dob, energy_goal, plan = spec
    tz = ZoneInfo(tzname)
    first = name.split()[0]
    phone, watch = f"{first}’s iPhone", f"{first}’s Apple Watch"
    phone_dev, watch_dev = _hk_device(rng, "phone"), _hk_device(rng, "watch")
    records: list[HealthRecord] = []
    workouts: list[HealthWorkout] = []
    summaries: list[ActivityDay] = []
    n_days = (HEALTH_END - HEALTH_START).days + 1
    days = [HEALTH_START + timedelta(days=i) for i in range(n_days + 1)]  # + the morning after the last night
    wake = {d: _hk_local(d, 390 + rng.uniform(0, 75), tz) for d in days}
    bed = {d: _hk_local(d, 1335 + rng.uniform(0, 95), tz) for d in days}

    def rec(type_: str, source: str, unit: str | None, start: datetime, end: datetime, value: str,
            metadata: list[tuple[str, str]] | None = None) -> None:  # fmt: skip
        on_watch = source == watch
        records.append(HealthRecord(type_, source, "10.4" if on_watch else "17.4.1",
                                    watch_dev if on_watch else phone_dev if source == phone else None, unit,
                                    end + timedelta(seconds=rng.randint(20, 1800)), start, end, value,
                                    metadata or []))  # fmt: skip

    for d in days[:-1]:
        # steps: iPhone and Watch record separate chunks
        for source, gap, length, rate in ((phone, (25, 110), (3, 22), (20, 95)), (watch, (20, 60), (1, 10), (15, 80))):
            t = wake[d] + timedelta(minutes=rng.uniform(5, 40))
            while t < bed[d] - timedelta(minutes=30):
                minutes = rng.uniform(*length)
                end = t + timedelta(seconds=int(minutes * 60))
                rec(f"{HK}StepCount", source, "count", t, end, str(int(minutes * rng.uniform(*rate))))
                t = end + timedelta(seconds=int(rng.uniform(*gap) * 60))
        t = wake[d] + timedelta(minutes=rng.uniform(2, 20))
        while t < bed[d]:
            ctx = "1" if rng.random() < 0.3 else "0"
            rec(f"{HK}HeartRate", watch, "count/min", t, t, str(round(rng.uniform(58, 92))),
                [("HKMetadataKeyHeartRateMotionContext", ctx)])
            t += timedelta(seconds=int(rng.uniform(12, 35) * 60))
        rec(f"{HK}RestingHeartRate", watch, "count/min", _hk_local(d, 3 + rng.uniform(0, 20), tz),
            _hk_local(d, 1430 + rng.uniform(0, 8), tz), str(rng.randint(51, 64)))
        if d.weekday() == 0:
            mass = rng.uniform(61, 63) if mass_unit == "kg" else rng.uniform(178, 184)
            t = wake[d] + timedelta(minutes=rng.uniform(5, 25))
            records.append(HealthRecord(f"{HK}BodyMass", "Health Mate", "6.3.1", None, mass_unit,
                                        t + timedelta(seconds=40), t, t, fmt_num(mass, 1)))  # fmt: skip
        # the night that starts on d
        in_bed_start, in_bed_end = bed[d], wake[d + timedelta(days=1)]
        rec(HK_SLEEP, phone, None, in_bed_start, in_bed_end, f"{SLEEP_VALUE}InBed")
        t = in_bed_start + timedelta(minutes=rng.uniform(5, 25))
        stop = in_bed_end - timedelta(minutes=rng.uniform(0, 10))
        cycle = (("AsleepCore", (20, 55)), ("AsleepDeep", (10, 40)), ("AsleepCore", (15, 40)), ("AsleepREM", (10, 35)))
        k = 0
        while t < stop:
            stage, span = cycle[k % len(cycle)]
            if stage == "AsleepCore" and k % 4 == 0 and k and rng.random() < 0.35:
                stage, span = "Awake", (1, 6)
            end = min(stop, t + timedelta(seconds=int(rng.uniform(*span) * 60)))
            rec(HK_SLEEP, watch, None, t, end, f"{SLEEP_VALUE}{stage}")
            t = end
            k += 1
        # workouts
        exercise = rng.randint(3, 22)
        energy = rng.uniform(220, 420)
        activity = plan.get(d.weekday())
        if activity and rng.random() < 0.85:
            w, samples = _health_workout(rng, d, activity, tz, watch, watch_dev, dist_unit, temp_unit, tzname)
            workouts.append(w)
            for sample_t, bpm in samples:
                rec(f"{HK}HeartRate", watch, "count/min", sample_t, sample_t, str(bpm),
                    [("HKMetadataKeyHeartRateMotionContext", "2")])
            exercise += round(w.duration_min * EXERCISE_CREDIT[activity])
            energy += next(s.sum for s in w.stats if s.type == f"{HK}ActiveEnergyBurned") or 0
        summaries.append(ActivityDay(d, round(energy, 3), energy_goal, exercise, 30, rng.randint(8, 14), 12))
    order = {t: i for i, t in enumerate(RECORD_ORDER)}
    records.sort(key=lambda r: (order[r.type], r.start, r.source))
    me = {
        "HKCharacteristicTypeIdentifierDateOfBirth": dob, "HKCharacteristicTypeIdentifierBiologicalSex": sex,
        "HKCharacteristicTypeIdentifierBloodType": "HKBloodTypeNotSet",
        "HKCharacteristicTypeIdentifierFitzpatrickSkinType": "HKFitzpatrickSkinTypeNotSet",
        "HKCharacteristicTypeIdentifierCardioFitnessMedicationsUse": "None",
    }  # fmt: skip
    export = _hk_local(HEALTH_END + timedelta(days=1), 8 * 60 + 12.5, tz)
    return HealthPerson(key, name, f"{key}_export.xml", tz, phone, watch, dist_unit, records, workouts, summaries, me,
                        export)  # fmt: skip


def _health_workout(rng: random.Random, d: date, activity: str, tz: ZoneInfo, watch: str, device: str,
                    dist_unit: str, temp_unit: str, tzname: str) -> tuple[HealthWorkout, list]:  # fmt: skip
    """A workout and its heart-rate samples (written as HeartRate records; the statistics are computed from them)."""
    weekend = d.weekday() >= 5
    start = _hk_local(d, (510 + rng.uniform(0, 90)) if weekend else (1065 + rng.uniform(0, 90)), tz)
    minutes = rng.uniform(*WORKOUT_MINUTES[activity])
    end = start + timedelta(seconds=int(minutes * 60))
    minutes = (end - start).total_seconds() / 60
    samples = []
    t = start + timedelta(seconds=rng.randint(20, 60))
    base = WORKOUT_HR[activity] + rng.uniform(-6, 6)
    while t < end:
        samples.append((t, round(base + rng.gauss(0, 7))))
        t += timedelta(seconds=rng.randint(45, 110))
    bpms = [b for _, b in samples]
    stats = [WorkoutStat(f"{HK}HeartRate", average=round(sum(bpms) / len(bpms), 4), minimum=min(bpms),
                         maximum=max(bpms), unit="count/min")]  # fmt: skip
    stats.append(WorkoutStat(f"{HK}ActiveEnergyBurned", sum=round(minutes * rng.uniform(*WORKOUT_KCAL_PER_MIN[activity]),
                                                                    3), unit="kcal"))  # fmt: skip
    stats.append(WorkoutStat(f"{HK}BasalEnergyBurned", sum=round(minutes * rng.uniform(1.0, 1.2), 3), unit="kcal"))
    if activity in WORKOUT_SPEED_KMH:
        km = minutes / 60 * rng.uniform(*WORKOUT_SPEED_KMH[activity])
        dist = km if dist_unit == "km" else km / 1.609344
        kind = "DistanceCycling" if activity == "Cycling" else "DistanceWalkingRunning"
        stats.append(WorkoutStat(f"{HK}{kind}", sum=round(dist, 5), unit=dist_unit))
        if activity != "Cycling":
            stats.append(WorkoutStat(f"{HK}StepCount", sum=float(int(km * rng.uniform(1250, 1450))), unit="count"))
    indoor = activity in ("Yoga", "TraditionalStrengthTraining")
    metadata = [("HKIndoorWorkout", "1" if indoor else "0"), ("HKTimeZone", tzname)]
    if not indoor:
        temp = rng.uniform(4, 19)
        metadata.append(("HKWeatherTemperature", (f"{fmt_num(temp if temp_unit == 'degC' else temp * 1.8 + 32, 1)} "
                                                 f"{temp_unit}")))  # fmt: skip
    route = None
    if activity in ("Running", "Cycling"):
        local = start.astimezone(tz)
        hour12 = local.hour % 12 or 12
        route = f"/workout-routes/route_{local:%Y-%m-%d}_{hour12}.{local:%M}{'am' if local.hour < 12 else 'pm'}.gpx"
    w = HealthWorkout(f"HKWorkoutActivityType{activity}", round(minutes, 6), watch, "10.4", device,
                      end + timedelta(seconds=rng.randint(5, 90)), start, end, stats, metadata, route)  # fmt: skip
    return w, samples


def _attrs(pairs: list[tuple[str, Any]]) -> str:
    return " ".join(f"{k}={quoteattr(str(v))}" for k, v in pairs if v is not None)


def _health_write(path: Path, p: HealthPerson) -> None:
    tz = p.tz
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', HEALTH_DTD, '<HealthData locale="en_US">',
             f" <ExportDate value={quoteattr(hk_time(p.export_date, tz))}/>", f" <Me {_attrs(list(p.me.items()))}/>"]  # fmt: skip
    for r in p.records:
        attrs = _attrs([("type", r.type), ("sourceName", r.source), ("sourceVersion", r.source_version),
                        ("device", r.device), ("unit", r.unit), ("creationDate", hk_time(r.creation, tz)),
                        ("startDate", hk_time(r.start, tz)), ("endDate", hk_time(r.end, tz)), ("value", r.value)])  # fmt: skip
        if r.metadata:
            lines.append(f" <Record {attrs}>")
            lines += [f"  <MetadataEntry {_attrs([('key', k), ('value', v)])}/>" for k, v in r.metadata]
            lines.append(" </Record>")
        else:
            lines.append(f" <Record {attrs}/>")
    for w in p.workouts:
        lines.append(" <Workout " + _attrs([
            ("workoutActivityType", w.activity), ("duration", repr(w.duration_min)), ("durationUnit", "min"),
            ("sourceName", w.source), ("sourceVersion", w.source_version), ("device", w.device),
            ("creationDate", hk_time(w.creation, tz)), ("startDate", hk_time(w.start, tz)),
            ("endDate", hk_time(w.end, tz))]) + ">")  # fmt: skip
        lines += [f"  <MetadataEntry {_attrs([('key', k), ('value', v)])}/>" for k, v in w.metadata]
        for s in w.stats:
            lines.append("  <WorkoutStatistics " + _attrs([
                ("type", s.type), ("startDate", hk_time(w.start, tz)), ("endDate", hk_time(w.end, tz)),
                ("average", None if s.average is None else repr(s.average)),
                ("minimum", None if s.minimum is None else repr(s.minimum)),
                ("maximum", None if s.maximum is None else repr(s.maximum)),
                ("sum", None if s.sum is None else repr(s.sum)), ("unit", s.unit)]) + "/>")  # fmt: skip
        if w.route:
            lines.append("  <WorkoutRoute " + _attrs([
                ("sourceName", w.source), ("sourceVersion", w.source_version),
                ("creationDate", hk_time(w.creation, tz)), ("startDate", hk_time(w.start, tz)),
                ("endDate", hk_time(w.end, tz))]) + ">")  # fmt: skip
            lines.append('   <MetadataEntry key="HKMetadataKeySyncVersion" value="2"/>')
            lines.append(f"   <FileReference path={quoteattr(w.route)}/>")
            lines.append("  </WorkoutRoute>")
        lines.append(" </Workout>")
    for s in p.summaries:
        lines.append(" <ActivitySummary " + _attrs([
            ("dateComponents", s.day.isoformat()), ("activeEnergyBurned", repr(s.active_energy)),
            ("activeEnergyBurnedGoal", s.active_goal), ("activeEnergyBurnedUnit", "Cal"), ("appleMoveTime", 0),
            ("appleMoveTimeGoal", 0), ("appleExerciseTime", s.exercise), ("appleExerciseTimeGoal", s.exercise_goal),
            ("appleStandHours", s.stand), ("appleStandHoursGoal", s.stand_goal)]) + "/>")  # fmt: skip
    lines.append("</HealthData>")
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def generate_health(files_dir: Path) -> HealthFacts:
    rng = rng_for("health")
    people = {}
    for spec in HEALTH_PEOPLE:
        person = _health_person(rng, spec)
        _health_write(files_dir / person.file, person)
        people[person.key] = person
    return HealthFacts(people)


# ============================================================================================================ Parquet
PARQUET_MONTHS = ((2026, 1), (2026, 2), (2026, 3))
PARQUET_BOROUGHS = {
    "Northshore": ("Harbor Point", "Gull Terrace", "Mill Creek", "Northshore Heights", "Pine Landing"),
    "Eastgate": ("Eastgate Market", "Foundry Row", "Linden Park", "Quarry Hill", "Riverside East"),
    "Old Harbor": ("Customs Quay", "Lantern Square", "Old Harbor Center", "Ropewalk", "Saltmarket"),
    "Westmere": ("Westmere Commons", "Cedar Flats", "Kingsbridge", "Orchard Vale", "Westmere Station"),
    "Airport": ("Calder Airport",),
}
PARQUET_CENTRES = {"Northshore": (2.0, 6.0), "Eastgate": (6.5, 1.5), "Old Harbor": (1.5, 1.0),
                   "Westmere": (-3.5, 2.5), "Airport": (9.0, -4.0)}  # fmt: skip
TRIP_COLUMNS = (
    "VendorID", "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count", "trip_distance", "RatecodeID",
    "store_and_fwd_flag", "PULocationID", "DOLocationID", "payment_type", "fare_amount", "extra", "mta_tax",
    "tip_amount", "tolls_amount", "improvement_surcharge", "total_amount", "congestion_surcharge", "airport_fee",
)  # fmt: skip


@dataclass
class Zone:
    location_id: int
    borough: str
    zone: str
    service_zone: str


@dataclass
class Trip:
    file: str
    vendor: int
    pickup: datetime  # naive local time, as in TLC files
    dropoff: datetime
    passengers: int | None
    distance: float
    ratecode: int | None
    store_fwd: str | None
    pu: int
    do: int
    payment: int
    fare: float
    extra: float
    mta_tax: float
    tip: float
    tolls: float
    improvement: float
    total: float
    congestion: float
    airport_fee: float

    def values(self) -> list:
        return [self.vendor, self.pickup, self.dropoff, self.passengers, self.distance, self.ratecode, self.store_fwd,
                self.pu, self.do, self.payment, self.fare, self.extra, self.mta_tax, self.tip, self.tolls,
                self.improvement, self.total, self.congestion, self.airport_fee]  # fmt: skip


@dataclass
class ParquetFacts:
    zones: list[Zone]
    trips: list[Trip]
    files: list[str]
    zones_file: str

    def zone(self, location_id: int) -> Zone:
        return next(z for z in self.zones if z.location_id == location_id)


def generate_parquet(files_dir: Path) -> ParquetFacts:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = rng_for("parquet")
    names = [(b, z) for b, zs in PARQUET_BOROUGHS.items() for z in zs]
    ids = list(range(1, len(names) + 1))
    rng.shuffle(ids)
    zones = sorted(
        (Zone(i, b, z, "Airports" if b == "Airport" else "Yellow Zone" if b == "Old Harbor" else "Boro Zone")
         for i, (b, z) in zip(ids, names, strict=True)),
        key=lambda z: z.location_id,
    )  # fmt: skip
    pos = {z.location_id: (PARQUET_CENTRES[z.borough][0] + rng.uniform(-1.5, 1.5),
                           PARQUET_CENTRES[z.borough][1] + rng.uniform(-1.5, 1.5)) for z in zones}  # fmt: skip
    weight = {z.location_id: rng.uniform(1.0, 6.0) for z in zones}
    centre = next(z for z in zones if z.zone == "Old Harbor Center")
    weight[centre.location_id] = 9.0
    airport = next(z for z in zones if z.borough == "Airport")
    weight[airport.location_id] = 2.5
    zone_ids = [z.location_id for z in zones]
    by_id = {z.location_id: z for z in zones}
    zone_schema = pa.schema([("LocationID", pa.int32()), ("Borough", pa.string()), ("Zone", pa.string()),
                             ("service_zone", pa.string())])  # fmt: skip
    zones_file = "taxi_zone_lookup.parquet"
    pq.write_table(pa.table({"LocationID": [z.location_id for z in zones], "Borough": [z.borough for z in zones],
                             "Zone": [z.zone for z in zones], "service_zone": [z.service_zone for z in zones]},
                            schema=zone_schema), files_dir / zones_file)  # fmt: skip
    trips: list[Trip] = []
    files = []
    hour_w = [0.3, 0.2, 0.15, 0.1, 0.1, 0.3, 0.8, 1.6, 2.0, 1.4, 1.1, 1.1, 1.3, 1.2, 1.1, 1.3, 1.6, 2.0, 2.0, 1.6, 1.2,
              1.0, 0.8, 0.5]  # fmt: skip
    for year, month in PARQUET_MONTHS:
        file = f"yellow_tripdata_{year}-{month:02d}.parquet"
        files.append(file)
        ndays = calendar.monthrange(year, month)[1]
        month_trips = []
        for _ in range(rng.randint(3600, 4200)):
            day = rng.randint(1, ndays)
            hour = rng.choices(range(24), weights=hour_w)[0]
            pickup = datetime(year, month, day, hour) + timedelta(seconds=rng.randint(0, 3599))
            pu = rng.choices(zone_ids, weights=[weight[i] for i in zone_ids])[0]
            do = rng.choices(zone_ids, weights=[weight[i] for i in zone_ids])[0]
            (x1, y1), (x2, y2) = pos[pu], pos[do]
            miles = round(max(0.3, math.hypot(x2 - x1, y2 - y1) * 1.25 + rng.uniform(0.1, 1.2)), 2)
            minutes = miles / rng.uniform(9, 22) * 60 + rng.uniform(1, 4)
            dropoff = pickup + timedelta(seconds=int(minutes * 60))
            if rng.random() < 0.003:  # data-quality noise: drop-off before pick-up
                dropoff = pickup - timedelta(seconds=rng.randint(60, 1800))
            to_airport = by_id[pu].borough == "Airport" or by_id[do].borough == "Airport"
            missing = rng.random() < 0.03
            passengers = None if missing else rng.choices((1, 2, 3, 4, 5, 6), weights=(70, 15, 5, 3, 4, 3))[0]
            ratecode = None if missing else 2 if to_airport else rng.choices((1, 5), weights=(98, 2))[0]
            fare = 52.0 if ratecode == 2 else round(3.0 + 2.5 * miles + 0.35 * minutes, 2)
            payment = rng.choices((1, 2, 3, 4), weights=(72, 25, 1.5, 1.5))[0]
            tip = round(fare * rng.uniform(0.10, 0.25), 2) if payment == 1 and rng.random() < 0.9 else 0.0
            extra = 1.0 if 16 <= hour <= 19 else 0.5 if hour >= 20 or hour < 6 else 0.0
            tolls = 6.94 if rng.random() < 0.05 else 0.0
            congestion = 2.5 if "Old Harbor" in (by_id[pu].borough, by_id[do].borough) else 0.0
            airport_fee = 1.75 if by_id[pu].borough == "Airport" else 0.0
            total = round(fare + extra + 0.5 + tip + tolls + 1.0 + congestion + airport_fee, 2)
            month_trips.append(Trip(file, rng.choices((1, 2), weights=(35, 65))[0], pickup, dropoff, passengers, miles,
                                    ratecode, None if missing else "Y" if rng.random() < 0.01 else "N", pu, do,
                                    payment, fare, extra, 0.5, tip, tolls, 1.0, total, congestion, airport_fee))  # fmt: skip
        month_trips.sort(key=lambda t: (t.pickup, t.pu, t.do))
        schema = pa.schema([
            ("VendorID", pa.int32()), ("tpep_pickup_datetime", pa.timestamp("us")),
            ("tpep_dropoff_datetime", pa.timestamp("us")), ("passenger_count", pa.int64()),
            ("trip_distance", pa.float64()), ("RatecodeID", pa.int64()), ("store_and_fwd_flag", pa.string()),
            ("PULocationID", pa.int32()), ("DOLocationID", pa.int32()), ("payment_type", pa.int64()),
            *[(c, pa.float64()) for c in TRIP_COLUMNS[10:]],
        ])  # fmt: skip
        columns = list(zip(*(t.values() for t in month_trips), strict=True))
        table = pa.table({name: list(col) for name, col in zip(TRIP_COLUMNS, columns, strict=True)}, schema=schema)
        pq.write_table(table, files_dir / file, row_group_size=2000, compression="snappy")
        trips += month_trips
    return ParquetFacts(zones, trips, files, zones_file)


# =============================================================================================================== PPTX
PPTX_COMPANY = "Brightwater Analytics"
PPTX_REGIONS = {
    "NA-East": ("US East", "Canada"), "NA-West": ("US West",), "EMEA-North": ("United Kingdom", "Germany", "Nordics"),
    "EMEA-South": ("France", "Spain", "Italy"), "APAC": ("Japan", "Australia", "Singapore"),
    "LATAM": ("Brazil", "Mexico"),
}  # fmt: skip
PPTX_PRODUCTS = ("Atlas", "Beacon", "Cirrus", "Delta Sync", "Ember")
PPTX_TEAMS = ("Engineering", "Data Science", "Sales", "Customer Success", "Operations")
PPTX_MILESTONES = (
    ("Atlas 2.0 GA", "Atlas"), ("Atlas usage-based billing", "Atlas"), ("Beacon SSO", "Beacon"),
    ("Beacon audit log", "Beacon"), ("Cirrus EU region", "Cirrus"), ("Cirrus autoscaling", "Cirrus"),
    ("Delta Sync offline mode", "Delta Sync"), ("Delta Sync conflict resolver", "Delta Sync"),
    ("Ember mobile beta", "Ember"), ("Ember Android GA", "Ember"), ("Shared design system v3", "Atlas"),
    ("SOC 2 Type II report", "Beacon"), ("Data residency controls", "Cirrus"), ("Partner API v2", "Delta Sync"),
    ("Ember offline maps", "Ember"), ("Atlas forecasting module", "Atlas"), ("Beacon role templates", "Beacon"),
    ("Cirrus cost explorer", "Cirrus"), ("Delta Sync webhooks", "Delta Sync"), ("Ember widgets", "Ember"),
    ("Beacon mobile push", "Beacon"),
)  # fmt: skip


@dataclass
class PptSlide:
    title: str
    bullets: list[str] = field(default_factory=list)
    table: tuple[list[str], list[list[str]]] | None = None  # (header, rows) exactly as written in the cells
    notes: str | None = None
    subtitle: str | None = None


@dataclass
class PptDeck:
    file: str
    title: str
    slides: list[PptSlide]


@dataclass
class PptxFacts:
    decks: list[PptDeck]
    revenue: dict[str, dict[str, int]]  # quarter -> region -> revenue (USD k)
    mau: dict[str, dict[str, float]]  # quarter -> product -> MAU (thousands)
    milestones: list[tuple[str, str, str, str, str, int]]  # (milestone, product, owner, target, status, slide no.)
    presenters: dict[str, str]  # all-hands slide title -> presenter


def _ppt_bullets(rng: random.Random, pool: tuple[str, ...], n: int) -> list[str]:
    return rng.sample(list(pool), n)


def _qbr_deck(rng: random.Random, quarter: str, people: list[str], revenue: dict[str, int], mau: dict[str, float],
              prev: dict[str, float] | None) -> PptDeck:  # fmt: skip
    q = quarter[-2:]
    slides = [PptSlide(f"{PPTX_COMPANY} — {q} 2026 Business Review",
                       subtitle=f"Prepared by Strategy & Operations · {people[0]}", notes=f"Presenter: {people[0]}.")]  # fmt: skip
    slides.append(PptSlide("Agenda", ["Executive summary", "Regional revenue", "Product metrics", "Hiring",
                                      "Risks and mitigations", "Priorities for next quarter"]))  # fmt: skip
    slides.append(PptSlide("Executive summary", _ppt_bullets(rng, (
        "Revenue grew in five of six regions", "Net retention above 110 % for the third quarter running",
        "Two enterprise renewals closed early", "Gross margin stable despite infrastructure migration",
        "Support backlog cut by a third", "Pipeline coverage at 3.1x for next quarter"), 4),
        notes=f"Presenter: {people[0]}. Keep this to two minutes."))  # fmt: skip
    rows = []
    for region in PPTX_REGIONS:
        rows.append([region, f"{revenue[region]:,}", f"{rng.uniform(-3, 9):+.1f}", str(rng.randint(40, 420))])
    slides.append(PptSlide("Regional revenue", table=(["Region", "Revenue (USD k)", "QoQ growth (%)", "Customers"], rows),
                           notes=f"Presenter: {people[1]}. Revenue is recognised revenue, not bookings."))  # fmt: skip
    prows = []
    for product in PPTX_PRODUCTS:
        prows.append([product, f"{mau[product]:.1f}", str(rng.randint(18, 62)), f"{rng.uniform(0.8, 4.5):.1f}"])
    slides.append(PptSlide("Product metrics", table=(["Product", "MAU (k)", "NPS", "Monthly churn (%)"], prows),
                           notes=f"Presenter: {people[2]}." + (" MAU compared with last quarter's review." if prev else "")))  # fmt: skip
    slides.append(PptSlide("Pipeline", _ppt_bullets(rng, (
        "Enterprise pipeline concentrated in EMEA-North", "Mid-market deals shortening to 41 days",
        "Partner-sourced deals up from 12 % to 19 %", "Three public-sector tenders in evaluation",
        "Expansion revenue led by Cirrus add-ons"), 3)))  # fmt: skip
    hrows = []
    for team in PPTX_TEAMS:
        hrows.append([team, str(rng.randint(8, 64)), str(rng.randint(0, 7)), str(rng.randint(0, 6))])
    slides.append(PptSlide("Hiring", table=(["Team", "Headcount", "Open roles", "Hires this quarter"], hrows),
                           notes=f"Presenter: {people[3]}."))  # fmt: skip
    slides.append(PptSlide("Risks and mitigations", _ppt_bullets(rng, (
        "Cloud cost growth outpacing revenue in APAC: reserved capacity purchase planned",
        "Key-person dependency in the data platform team: pairing rotation started",
        "Currency exposure in LATAM contracts: quarterly repricing clause",
        "Delayed SOC 2 audit evidence: dedicated owner assigned"), 3), notes=f"Presenter: {people[1]}."))  # fmt: skip
    if q == "Q2":
        wins = [[f"{name} {suffix}", rng.choice(list(PPTX_REGIONS)), f"{rng.randint(80, 640):,}"]
                for name, suffix in zip(("Northwind", "Halvard", "Orchid", "Tessaline"),
                                        ("Logistics", "Bank", "Health", "Energy"), strict=True)]  # fmt: skip
        slides.append(PptSlide("Customer wins", table=(["Customer", "Region", "ACV (USD k)"], wins),
                               notes=f"Presenter: {people[2]}."))  # fmt: skip
    slides.append(PptSlide("Priorities for next quarter", _ppt_bullets(rng, (
        "Launch Atlas forecasting to all enterprise tenants", "Hire a regional lead for APAC",
        "Consolidate the billing stack", "Cut onboarding time below ten days",
        "Publish the public roadmap"), 3), notes=f"Presenter: {people[0]}."))  # fmt: skip
    detail = []
    for region, countries in PPTX_REGIONS.items():
        split = [rng.uniform(1, 3) for _ in countries]
        parts = [int(revenue[region] * s / sum(split)) for s in split]
        parts[-1] = revenue[region] - sum(parts[:-1])
        detail += [[region, country, f"{v:,}"] for country, v in zip(countries, parts, strict=True)]
    slides.append(PptSlide("Appendix: regional detail", table=(["Region", "Country", "Revenue (USD k)"], detail)))
    return PptDeck(f"qbr_2026_{q.lower()}.pptx", f"{q} 2026 Business Review", slides)


def _roadmap_deck(rng: random.Random, people: list[str]) -> tuple[PptDeck, list]:
    ms = list(PPTX_MILESTONES)
    rng.shuffle(ms)
    slides = [PptSlide(f"{PPTX_COMPANY} Product Roadmap 2026", subtitle="Version 3 · Product Council",
                       notes=f"Presenter: {people[4]}.")]  # fmt: skip
    slides.append(PptSlide("Vision", ["One analytics workspace for every operations team",
                                      "Ship smaller, more often", "Trust and compliance as product features"]))  # fmt: skip
    status_w = {1: (("Done",), (1,)), 2: (("Done", "On track", "At risk"), (3, 4, 3)),
                3: (("On track", "At risk", "Not started"), (4, 4, 2)), 4: (("Not started", "On track"), (6, 3))}  # fmt: skip
    milestones = []
    for q in (1, 2, 3, 4):
        rows = []
        for _ in range(5):
            name, product = ms.pop(0)
            month = rng.choice((3 * q - 2, 3 * q - 1, 3 * q))
            target = date(2026, month, rng.randint(1, 28))
            statuses, weights = status_w[q]
            status = rng.choices(statuses, weights=weights)[0]
            rows.append([name, product, rng.choice(people), target.isoformat(), status])
        if q == 3 and all(r[4] != "At risk" for r in rows):  # at least one Q3 milestone at risk on its own slide
            rows[rng.randrange(len(rows))][4] = "At risk"
        if q == 2:  # a slipped milestone: listed under Q2, now targeting Q3 and at risk
            name, product = ms.pop(0)
            rows.append([name, product, rng.choice(people), date(2026, 7, rng.randint(6, 24)).isoformat(), "At risk"])
        slide_no = len(slides) + 1
        slides.append(PptSlide(f"Q{q} 2026 milestones", table=(["Milestone", "Product", "Owner", "Target date",
                                                                 "Status"], rows),
                               notes=f"Presenter: {people[4]}. Status as of the June product council."))  # fmt: skip
        milestones += [(*r, slide_no) for r in rows]
    slides.append(PptSlide("Dependencies", ["Cirrus EU region blocks data residency controls",
                                            "Partner API v2 needs the new auth gateway",
                                            "Ember widgets reuse the shared design system"]))  # fmt: skip
    slides.append(PptSlide("Open questions", ["Do we sunset the legacy Beacon exports in Q4?",
                                              "Which regions get the forecasting beta first?"]))  # fmt: skip
    return PptDeck("product_roadmap_2026.pptx", "Product Roadmap 2026", slides), milestones


def _allhands_deck(rng: random.Random, people: list[str]) -> tuple[PptDeck, dict[str, str]]:
    titles = ["Welcome", "Company update", "Hiring plan", "Product launches", "Culture survey results",
              "Office move", "Q&A"]  # fmt: skip
    order = list(people[:6])
    rng.shuffle(order)
    presenters = {t: order[i % len(order)] for i, t in enumerate(titles)}
    slides = [PptSlide(f"{PPTX_COMPANY} All-Hands", subtitle="June 2026",
                       notes=f"Presenter: {presenters['Welcome']}. Start on time.")]  # fmt: skip
    slides.append(PptSlide("Company update", ["Revenue ahead of plan for the first half",
                                              "Two new enterprise logos in EMEA", "Runway extended to 30 months"],
                           notes=f"Presenter: {presenters['Company update']}. Mention the board meeting date."))  # fmt: skip
    slides.append(PptSlide("Hiring plan", ["14 open roles across engineering and sales",
                                           "Referral bonus doubled until September", "New APAC lead starts in August"],
                           notes=f"Presenter: {presenters['Hiring plan']}. Point people to the internal jobs page."))  # fmt: skip
    slides.append(PptSlide("Product launches", ["Atlas forecasting beta", "Beacon SSO generally available",
                                                "Ember mobile beta opens to 50 customers"],
                           notes=f"Presenter: {presenters['Product launches']}."))  # fmt: skip
    survey = [[q, f"{rng.randint(58, 92)}", f"{rng.randint(-6, 9):+d}"] for q in (
        "I understand our strategy", "I have the tools I need", "My workload is sustainable",
        "I would recommend working here")]  # fmt: skip
    slides.append(PptSlide("Culture survey results", table=(["Statement", "Agree (%)", "Change (pts)"], survey),
                           notes=f"Presenter: {presenters['Culture survey results']}. Response rate 87 %."))  # fmt: skip
    slides.append(PptSlide("Office move", ["Move to the Canal Street office on 14 September",
                                           "Desk booking opens in August"],
                           notes=f"Presenter: {presenters['Office move']}."))  # fmt: skip
    slides.append(PptSlide("Q&A", ["Questions from the anonymous form first"],
                           notes=f"Presenter: {presenters['Q&A']}. Moderated by the people team."))  # fmt: skip
    return PptDeck("all_hands_2026-06.pptx", "All-Hands June 2026", slides), presenters


def _pptx_write(path: Path, deck: PptDeck, created: datetime) -> None:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    cp = prs.core_properties
    cp.title, cp.author, cp.last_modified_by = deck.title, "Strategy & Operations", "Strategy & Operations"
    cp.created = cp.modified = created
    cp.revision = 4
    for s in deck.slides:
        if s.subtitle is not None:
            slide = prs.slides.add_slide(prs.slide_layouts[0])
            slide.shapes.title.text = s.title
            slide.placeholders[1].text = s.subtitle
        elif s.table is not None:
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            slide.shapes.title.text = s.title
            header, rows = s.table
            shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(0.5), Inches(1.6), Inches(9.0),
                                           Inches(0.4) * (len(rows) + 1))  # fmt: skip
            for j, h in enumerate(header):
                shape.table.cell(0, j).text = h
            for i, row in enumerate(rows, start=1):
                for j, v in enumerate(row):
                    cell = shape.table.cell(i, j)
                    cell.text = v
                    cell.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
        else:
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            slide.shapes.title.text = s.title
            body = slide.placeholders[1].text_frame
            body.text = s.bullets[0]
            for b in s.bullets[1:]:
                body.add_paragraph().text = b
        if s.notes:
            slide.notes_slide.notes_text_frame.text = s.notes
    prs.save(str(path))
    rezip(path)


def generate_pptx(files_dir: Path) -> PptxFacts:
    rng = rng_for("pptx")
    people = pick_people(rng, 8)
    revenue: dict[str, dict[str, int]] = {}
    mau: dict[str, dict[str, float]] = {}
    revenue["Q1"] = {r: rng.randint(800, 4200) for r in PPTX_REGIONS}
    revenue["Q2"] = {r: int(v * rng.uniform(0.95, 1.12)) for r, v in revenue["Q1"].items()}
    mau["Q1"] = {p: round(rng.uniform(12, 95), 1) for p in PPTX_PRODUCTS}
    growth = {p: rng.uniform(-2.0, 6.0) for p in PPTX_PRODUCTS}
    growth[rng.choice(PPTX_PRODUCTS)] = rng.uniform(11.0, 14.0)  # one clear leader in MAU increase
    mau["Q2"] = {p: round(mau["Q1"][p] + growth[p], 1) for p in PPTX_PRODUCTS}
    decks = [
        _qbr_deck(rng, "Q1", people, revenue["Q1"], mau["Q1"], None),
        _qbr_deck(rng, "Q2", people, revenue["Q2"], mau["Q2"], mau["Q1"]),
    ]
    roadmap, milestones = _roadmap_deck(rng, people)
    allhands, presenters = _allhands_deck(rng, people)
    decks += [roadmap, allhands]
    created = {"qbr_2026_q1.pptx": datetime(2026, 4, 8, 9, 30), "qbr_2026_q2.pptx": datetime(2026, 7, 7, 10, 0),
               "product_roadmap_2026.pptx": datetime(2026, 6, 18, 14, 0),
               "all_hands_2026-06.pptx": datetime(2026, 6, 25, 16, 45)}  # fmt: skip
    for deck in decks:
        _pptx_write(files_dir / deck.file, deck, created[deck.file])
    return PptxFacts(decks, revenue, mau, milestones, presenters)


# =============================================================================================================== EPUB
NOVEL_TITLE = "The Salt Road"
NOVEL_AUTHOR = "Imogen Vale"
NOVEL_CHAPTERS = ("The Ledger", "Low Tide", "Salt and Iron", "The Keeper's Lamp", "A Ship Without Lights",
                  "The Customs House", "Winter Accounts", "The Reef", "Storm Signals", "The Ropewalk",
                  "Harbour Fires", "The Road Home")  # fmt: skip
NOVEL_CAST = ("Ada Merrow", "Tobias Fenn", "Mira Okonkwo", "Silas Hale", "Ines Calder", "Bram Cotter")
NOVEL_PLACES = ("the harbour wall", "the salt flats", "the lighthouse stair", "the ropewalk", "the chapel yard",
                "the fish market", "the long jetty", "the cliff path", "the boathouse", "the customs office")  # fmt: skip
NOVEL_OPENERS = ("A cold wind came off the water.", "Rain had settled over the town.", "The tide was turning.",
                 "Fog lay thick across the bay.", "The morning was bright and still.",
                 "Gulls quarrelled over the nets.", "Somewhere a bell was ringing.")  # fmt: skip
NOVEL_SOLO = ("{a} walked along {place} without saying a word.", "{a} counted the crates twice and still found one missing.",
              "{a} remembered the winter when the salt road had flooded.", "For a long time {a} watched the lamps along {place}.",
              "{a} folded the letter and put it away.", "Nobody at {place} had seen {a} since the bells rang.",
              "{a} wrote the figures into the ledger in a small, careful hand.",
              "{a} stood at {place} until the light went grey.")  # fmt: skip
NOVEL_PAIR = ("{a} asked {b} whether the boats would sail before the storm.",
              "{b} laughed at something {a} had said about the old ledger.",
              "{a} and {b} argued quietly about the price of the cargo.",
              "{b} told {a} that the keeper had seen lights out past the reef.",
              "{a} waited for {b} at {place}, but the evening came first.",
              "{b} handed {a} a lantern and said nothing more.")  # fmt: skip
NOVEL_FILLER = ("The road was white with salt.", "Nothing about it felt like an accident.",
                "Out on the water the light turned once, then again.", "The town kept its secrets the way it kept its boats.",
                "It was the third time that week.", "The ledger did not lie, but it did not tell everything either.",
                "Smoke rose from the chimneys along the quay.")  # fmt: skip
GUIDE_TITLE = "Birds of the Merrow Coast: A Field Guide"
GUIDE_AUTHOR = "Hollis Grant"
# chapter -> species (name, length cm, wingspan cm, status)
GUIDE_SPECIES = {
    "Gulls": (("Herring Gull", 60, 144, "Least concern"), ("Great Black-backed Gull", 71, 158, "Least concern"),
              ("Black-legged Kittiwake", 40, 98, "Vulnerable"), ("Black-headed Gull", 37, 104, "Least concern"),
              ("Common Gull", 42, 115, "Least concern")),
    "Terns": (("Sandwich Tern", 40, 100, "Least concern"), ("Common Tern", 34, 88, "Least concern"),
              ("Arctic Tern", 34, 80, "Least concern"), ("Little Tern", 23, 52, "Least concern"),
              ("Roseate Tern", 36, 75, "Vulnerable")),
    "Waders": (("Eurasian Oystercatcher", 42, 83, "Near threatened"), ("Eurasian Curlew", 55, 89, "Near threatened"),
               ("Bar-tailed Godwit", 38, 75, "Near threatened"), ("Common Redshank", 28, 62, "Least concern"),
               ("Ruddy Turnstone", 23, 54, "Least concern"), ("Dunlin", 18, 40, "Least concern"),
               ("Common Ringed Plover", 19, 52, "Least concern")),
    "Auks": (("Atlantic Puffin", 30, 55, "Vulnerable"), ("Razorbill", 40, 66, "Near threatened"),
             ("Common Guillemot", 42, 68, "Least concern"), ("Black Guillemot", 32, 55, "Least concern")),
    "Raptors": (("Peregrine Falcon", 42, 102, "Least concern"), ("White-tailed Eagle", 85, 220, "Least concern"),
                ("Common Kestrel", 34, 76, "Least concern"), ("Western Marsh Harrier", 52, 125, "Least concern"),
                ("Merlin", 28, 60, "Least concern")),
    "Seaducks": (("Common Eider", 60, 100, "Near threatened"), ("Long-tailed Duck", 48, 76, "Vulnerable"),
                 ("Common Scoter", 49, 84, "Least concern"), ("Velvet Scoter", 55, 96, "Vulnerable"),
                 ("Red-breasted Merganser", 55, 80, "Least concern")),
}  # fmt: skip
GUIDE_SITES = ("Merrow Point", "Gannet Head", "the Saltings", "Fenwick Bay", "the outer skerries", "Cotter's Marsh")


@dataclass
class EpubChapter:
    number: int
    title: str
    paragraphs: list[str]
    tables: list[tuple[str, list[str], list[list[str]]]] = field(default_factory=list)  # (caption, header, rows)
    cast: list[str] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return sum(len(p.split()) for p in self.paragraphs)


@dataclass
class EpubBook:
    file: str
    title: str
    author: str
    chapters: list[EpubChapter]


@dataclass
class EpubFacts:
    novel: EpubBook
    guide: EpubBook
    sightings: dict[str, int]  # species -> sightings 2025


def _novel(rng: random.Random) -> EpubBook:
    first = {"Ada Merrow": 1, "Tobias Fenn": 2, "Silas Hale": 1, "Ines Calder": 3, "Bram Cotter": 2,
             "Mira Okonkwo": rng.randint(5, 8)}  # fmt: skip
    long_chapter = rng.choice([n for n in range(3, 12) if n != first["Mira Okonkwo"]])
    chapters = []
    for n, title in enumerate(NOVEL_CHAPTERS, start=1):
        cast = ["Ada Merrow"]
        for person in NOVEL_CAST[1:]:
            if n == first[person] or (n > first[person] and rng.random() < 0.55):
                cast.append(person)
        named: set[str] = set()

        def ref(person: str, named: set[str] = named) -> str:  # full name at a chapter's first mention
            if person in named:
                return person.split()[0]
            named.add(person)
            return person

        paragraphs = []
        n_par = rng.randint(34, 38) if n == long_chapter else rng.randint(18, 24)
        for _ in range(n_par):
            sentences = [rng.choice(NOVEL_OPENERS)] if rng.random() < 0.3 else []
            for _ in range(rng.randint(3, 5)):
                r = rng.random()
                place = rng.choice(NOVEL_PLACES)
                if r < 0.45 or len(cast) == 1:
                    sentences.append(rng.choice(NOVEL_SOLO).format(a=ref(rng.choice(cast)), place=place))
                elif r < 0.8:
                    a, b = rng.sample(cast, 2)
                    sentences.append(rng.choice(NOVEL_PAIR).format(a=ref(a), b=ref(b), place=place))
                else:
                    sentences.append(rng.choice(NOVEL_FILLER))
            text = " ".join(sentences)
            paragraphs.append(text[0].upper() + text[1:])
        chapters.append(EpubChapter(n, title, paragraphs, cast=cast))
    return EpubBook("the_salt_road.epub", NOVEL_TITLE, NOVEL_AUTHOR, chapters)


def _guide(rng: random.Random) -> tuple[EpubBook, dict[str, int]]:
    sightings: dict[str, int] = {}
    chapters = [EpubChapter(1, "Introduction", [
        ("This guide covers the breeding and wintering birds of the Merrow Coast, from Merrow Point to the outer "
        "skerries. Each family chapter ends with a table of the species described, their size, their conservation "
        "status and the number of individuals reported to the coastal survey in 2025."),
        ("Lengths and wingspans are typical adult values in centimetres. Conservation status follows the regional "
        "red list used by the survey.")])]  # fmt: skip
    for family, species in GUIDE_SPECIES.items():
        paragraphs = [(f"The {family.lower()} of the Merrow Coast are best seen from {rng.choice(GUIDE_SITES)} in "
                      f"{rng.choice(('spring', 'late summer', 'autumn', 'winter'))}.")]  # fmt: skip
        rows = []
        for name, length, wingspan, status in species:
            count = rng.randint(12, 2400)
            sightings[name] = count
            paragraphs.append(f"{name}. Length {length} cm, wingspan {wingspan} cm. Most often recorded at "
                              f"{rng.choice(GUIDE_SITES)}; {rng.choice(('common', 'scarce', 'local', 'regular'))} "
                              f"in {rng.choice(('summer', 'winter', 'passage seasons'))}.")  # fmt: skip
            rows.append([name, str(length), str(wingspan), status, f"{count:,}"])
        header = ["Species", "Length (cm)", "Wingspan (cm)", "Status", "Sightings 2025"]
        chapters.append(EpubChapter(len(chapters) + 1, family, paragraphs,
                                    tables=[(f"{family} of the Merrow Coast", header, rows)]))  # fmt: skip
    return EpubBook("birds_of_the_merrow_coast.epub", GUIDE_TITLE, GUIDE_AUTHOR, chapters), sightings


def _epub_write(path: Path, book: EpubBook, ident: str, pub_date: str, publisher: str) -> None:
    from ebooklib import epub

    out = epub.EpubBook()
    out.set_identifier(ident)
    out.set_title(book.title)
    out.set_language("en")
    out.add_author(book.author)
    out.add_metadata("DC", "date", pub_date)
    out.add_metadata("DC", "publisher", publisher)
    css = epub.EpubItem(uid="style", file_name="style/main.css", media_type="text/css",
                        content=b"body { font-family: serif; } table { border-collapse: collapse; }")  # fmt: skip
    out.add_item(css)
    items = []
    for ch in book.chapters:
        item = epub.EpubHtml(title=ch.title, file_name=f"text/chapter_{ch.number:02d}.xhtml", lang="en")
        body = [f"<h1>Chapter {ch.number}: {html_escape(ch.title)}</h1>"]
        body += [f"<p>{html_escape(p)}</p>" for p in ch.paragraphs]
        for caption, header, rows in ch.tables:
            body.append(f"<table><caption>{html_escape(caption)}</caption><thead><tr>"
                        + "".join(f"<th>{html_escape(h)}</th>" for h in header) + "</tr></thead><tbody>"
                        + "".join("<tr>" + "".join(f"<td>{html_escape(v)}</td>" for v in row) + "</tr>" for row in rows)
                        + "</tbody></table>")  # fmt: skip
        item.content = "\n".join(body)
        item.add_item(css)
        out.add_item(item)
        items.append(item)
    out.toc = items
    out.add_item(epub.EpubNcx())
    out.add_item(epub.EpubNav())
    out.spine = ["nav", *items]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        epub.write_epub(str(path), out, {"mtime": datetime(2026, 2, 14, tzinfo=UTC)})
    rezip(path, stored=("mimetype",))


def generate_epub(files_dir: Path) -> EpubFacts:
    rng = rng_for("epub")
    novel = _novel(rng)
    guide, sightings = _guide(rng)
    _epub_write(files_dir / novel.file, novel, "urn:uuid:5f0c3a52-8d1e-4b7a-9c61-2a4e7d0b1f33", "2025-10-02",
                "Harrow & Finch")  # fmt: skip
    _epub_write(files_dir / guide.file, guide, "urn:uuid:a7d2e9c4-1b3f-4e58-8a90-6c5d4f3e2b17", "2026-03-20",
                "Merrow Field Studies Trust")  # fmt: skip
    return EpubFacts(novel, guide, sightings)


# ============================================================================================================== IPYNB
@dataclass
class IpynbFacts:
    files: list[str]
    ab: dict[str, Any]  # control/treatment counts, z, p_value
    churn: list[dict[str, Any]]  # segment rows as printed
    runs: list[dict[str, Any]]  # training log lines: run, lr, epoch, train_loss, val_loss
    sensors: list[dict[str, Any]]  # sensor, rack, offset_mv, drift


def _nb(cells: list, kernel: str = "python3") -> Any:
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": kernel},
        "language_info": {"name": "python", "version": "3.11.9", "mimetype": "text/x-python",
                          "file_extension": ".py", "pygments_lexer": "ipython3", "nbconvert_exporter": "python",
                          "codemirror_mode": {"name": "ipython", "version": 3}},
    }  # fmt: skip
    nb.cells = cells
    return nb


def _frame_text(header: list[str], rows: list[list[str]]) -> str:
    """A pandas-style text rendering with an index column."""
    cols = [[""] + [str(i) for i in range(len(rows))]] + [[h] + [r[j] for r in rows] for j, h in enumerate(header)]
    widths = [max(len(v) for v in col) for col in cols]
    lines = []
    for i in range(len(rows) + 1):
        parts = [cols[0][i].ljust(widths[0])] + [cols[j][i].rjust(widths[j]) for j in range(1, len(cols))]
        lines.append("  ".join(parts))
    return "\n".join(lines)


def _frame_html(header: list[str], rows: list[list[str]]) -> str:
    out = ['<div>', '<style scoped>', '    .dataframe tbody tr th:only-of-type {', '        vertical-align: middle;',
           '    }', '</style>', '<table border="1" class="dataframe">', '  <thead>',
           '    <tr style="text-align: right;">', '      <th></th>']  # fmt: skip
    out += [f"      <th>{html_escape(h)}</th>" for h in header]
    out += ["    </tr>", "  </thead>", "  <tbody>"]
    for i, row in enumerate(rows):
        out += ["    <tr>", f"      <th>{i}</th>"] + [f"      <td>{html_escape(v)}</td>" for v in row] + ["    </tr>"]
    out += ["  </tbody>", "</table>", f"<p>{len(rows)} rows × {len(header)} columns</p>", "</div>"]
    return "\n".join(out)


def _cells(prefix: str) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Factories of markdown and code cells with deterministic ids and execution counts."""
    from nbformat import v4

    counter = {"n": 0, "id": 0}

    def next_id() -> str:
        counter["id"] += 1
        return f"{prefix}-{counter['id']:02d}"

    def md(text: str):
        return v4.new_markdown_cell(text, id=next_id())

    def code(source: str, outputs: list | None = None, run: bool = True):
        if run:
            counter["n"] += 1
        cell = v4.new_code_cell(source, id=next_id(), execution_count=counter["n"] if run else None)
        cell.outputs = []
        for out in outputs or []:
            kind = out[0]
            if kind == "stream":
                cell.outputs.append(v4.new_output("stream", name="stdout", text=out[1]))
            elif kind == "result":
                cell.outputs.append(v4.new_output("execute_result", data=out[1], execution_count=counter["n"]))
            elif kind == "display":
                cell.outputs.append(v4.new_output("display_data", data=out[1]))
            elif kind == "error":
                cell.outputs.append(v4.new_output("error", ename=out[1], evalue=out[2], traceback=out[3]))
        return cell

    return md, code


def _nb_ab(rng: random.Random) -> tuple[Any, dict[str, Any]]:
    md, code = _cells("ab")
    n_c, n_t = rng.randint(11800, 12900), rng.randint(11800, 12900)
    rate_c = rng.uniform(0.078, 0.084)
    conv_c, conv_t = int(n_c * rate_c), int(n_t * rate_c * rng.uniform(1.09, 1.14))
    p_c, p_t = conv_c / n_c, conv_t / n_t
    pooled = (conv_c + conv_t) / (n_c + n_t)
    z = (p_t - p_c) / math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    p_value = math.erfc(abs(z) / math.sqrt(2))
    facts = {"n_control": n_c, "conv_control": conv_c, "n_treatment": n_t, "conv_treatment": conv_t,
             "z": round(z, 3), "p_value": round(p_value, 4)}  # fmt: skip
    daily_header = ["date", "variant", "visitors", "conversions"]
    daily = []
    for d in range(1, 8):
        for variant, n, conv in (("control", n_c, conv_c), ("treatment", n_t, conv_t)):
            daily.append([f"2026-04-{d + 6:02d}", variant, str(n // 7 + rng.randint(-40, 40)),
                          str(conv // 7 + rng.randint(-6, 6))])  # fmt: skip
    png = base64.b64encode(tiny_png(rng)).decode()
    cells = [
        md("# Checkout redesign A/B test\n\nExperiment `checkout-v2`, 7 to 13 April 2026. Primary metric: order "
           "conversion. Two-sided two-proportion z-test at alpha = 0.05."),
        code("import math\nimport pandas as pd\nevents = pd.read_parquet('checkout_v2_events.parquet')\n"
             "daily = events.groupby(['date', 'variant']).agg(visitors=('visitor_id', 'nunique'),\n"
             "                                                conversions=('ordered', 'sum')).reset_index()\n"
             "daily.head(14)",
             [("result", {"text/plain": _frame_text(daily_header, daily), "text/html": _frame_html(daily_header, daily)})]),
        code("totals = daily.groupby('variant')[['visitors', 'conversions']].sum()\nfor v, row in totals.iterrows():\n"
             "    print(f\"{v:<10} n={row.visitors:,}  conversions={row.conversions:,}  "
             "rate={row.conversions / row.visitors:.2%}\")",
             [("stream", (f"control    n={n_c:,}  conversions={conv_c:,}  rate={p_c:.2%}\n"
                         f"treatment  n={n_t:,}  conversions={conv_t:,}  rate={p_t:.2%}\n"))]),
        code("def two_proportion_z(c1, n1, c2, n2):\n    p = (c1 + c2) / (n1 + n2)\n"
             "    z = (c2 / n2 - c1 / n1) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))\n"
             "    return z, math.erfc(abs(z) / math.sqrt(2))\n\n"
             "z, p_value = two_proportion_z(*totals.loc['control'][::-1], *totals.loc['treatment'][::-1])\n"
             "print(f'z = {z:.3f}, p-value = {p_value:.4f}')",
             [("stream", f"z = {z:.3f}, p-value = {p_value:.4f}\n")]),
        code("ax = daily.pivot(index='date', columns='variant', values='conversions').plot(title='Daily conversions')",
             [("display", {"image/png": png, "text/plain": "<Figure size 640x480 with 1 Axes>"})]),
        md("**Decision:** ship the redesign to 100 % of traffic; monitor refunds for two weeks."),
    ]
    return _nb(cells), facts


def _nb_churn(rng: random.Random) -> tuple[Any, list[dict[str, Any]]]:
    md, code = _cells("churn")
    segments = ("Enterprise", "Mid-market", "SMB", "Startup", "Education", "Non-profit")
    rows, facts = [], []
    for s in segments:
        n = rng.randint(180, 4200)
        rate = rng.uniform(2.5, 9.4) if rng.random() < 0.5 else rng.uniform(10.6, 18.0)  # clear of the 10 % cut
        churned = int(n * rate / 100)
        pct = round(100 * churned / n, 2)
        facts.append({"segment": s, "n_customers": n, "churned": churned, "churn_rate_pct": pct})
        rows.append([s, str(n), str(churned), f"{pct:.2f}"])
    header = ["segment", "n_customers", "churned", "churn_rate_pct"]
    cells = [
        md("# Customer churn by segment, Q1 2026\n\nChurn = customers active on 1 January 2026 who cancelled before "
           "1 April 2026."),
        code("import pandas as pd\ncustomers = pd.read_csv('customers_2026q1.csv', parse_dates=['cancelled_at'])\n"
             "len(customers)", [("result", {"text/plain": str(sum(f['n_customers'] for f in facts))})]),
        code("summary = (customers.assign(churned=customers.cancelled_at.notna())\n"
             "           .groupby('segment', sort=False)\n"
             "           .agg(n_customers=('customer_id', 'size'), churned=('churned', 'sum')))\n"
             "summary['churn_rate_pct'] = (100 * summary.churned / summary.n_customers).round(2)\n"
             "summary.reset_index()",
             [("result", {"text/plain": _frame_text(header, rows), "text/html": _frame_html(header, rows)})]),
        code("summary.churn_rate_pct.plot.bar()  # TODO: label axes", [("error", "NameError", "name 'summmary' is not defined",
              ["\u001b[0;31mNameError\u001b[0m: name 'summmary' is not defined"])], run=True),
        md("Segments above 10 % churn get a retention playbook in Q2."),
    ]
    return _nb(cells), facts


def _nb_training(rng: random.Random) -> tuple[Any, list[dict[str, Any]]]:
    md, code = _cells("train")
    lrs = (("A", 0.003), ("B", 0.001), ("C", 0.0005), ("D", 0.0001))
    best = rng.choice(lrs)[0]
    logs, lines = [], []
    for run, lr in lrs:
        floor = 0.31 if run == best else rng.uniform(0.345, 0.42)
        train = rng.uniform(1.1, 1.4)
        for epoch in range(1, 13):
            train = train * rng.uniform(0.82, 0.9)
            val = floor + (1.2 - floor) * math.exp(-epoch / rng.uniform(2.2, 3.2)) + rng.uniform(0, 0.012)
            entry = {"run": run, "lr": lr, "epoch": epoch, "train_loss": round(train, 4), "val_loss": round(val, 4)}
            logs.append(entry)
            lines.append(f"run={run} lr={lr:g} epoch={epoch:02d} train_loss={train:.4f} val_loss={val:.4f}")
    cells = [
        md("# Learning-rate sweep for the intent classifier\n\nFour runs, 12 epochs each, batch size 64."),
        code("from sweep import train_run\nfor run, lr in [('A', 3e-3), ('B', 1e-3), ('C', 5e-4), ('D', 1e-4)]:\n"
             "    train_run(run, lr=lr, epochs=12, log=print)", [("stream", "\n".join(lines) + "\n")]),
        md("Pick the checkpoint with the lowest validation loss for the release candidate."),
    ]
    return _nb(cells), logs


def _nb_sensors(rng: random.Random) -> tuple[Any, list[dict[str, Any]]]:
    md, code = _cells("cal")
    sensors = []
    for i in range(1, 19):
        rack = rng.choice("ABC")
        sensors.append({"sensor": f"S-{i:02d}", "rack": rack, "offset_mv": round(rng.uniform(-0.25, 0.3), 3),
                        "drift": round(rng.uniform(-0.006, 0.006), 4)})  # fmt: skip
    lines = [f"{s['sensor']}  rack={s['rack']}  offset={s['offset_mv']:+.3f} mV  drift={s['drift']:+.4f} mV/day"
             for s in sensors]  # fmt: skip
    cells = [
        md("# Thermocouple calibration, bench run 2026-05-19\n\nOffsets against the reference probe at 25.0 °C."),
        code("readings = load_bench('bench_2026-05-19.h5')\nreadings['sensor_19'].mean()",
             [("error", "KeyError", "'sensor_19'", ["\u001b[0;31mKeyError\u001b[0m: 'sensor_19'"])]),
        code("cal = calibrate(readings, reference='ref_probe')\nfor s in cal:\n"
             "    print(f\"{s.name}  rack={s.rack}  offset={s.offset:+.3f} mV  drift={s.drift:+.4f} mV/day\")",
             [("stream", "\n".join(lines) + "\n")]),
        code("cal.to_csv('offsets_2026-05-19.csv')", run=False),
    ]
    return _nb(cells), sensors


def generate_ipynb(files_dir: Path) -> IpynbFacts:
    import nbformat

    rng = rng_for("ipynb")
    ab_nb, ab = _nb_ab(rng)
    churn_nb, churn = _nb_churn(rng)
    train_nb, runs = _nb_training(rng)
    cal_nb, sensors = _nb_sensors(rng)
    files = ["checkout_ab_test.ipynb", "churn_by_segment.ipynb", "lr_sweep.ipynb", "thermocouple_calibration.ipynb"]
    for name, nb in zip(files, (ab_nb, churn_nb, train_nb, cal_nb), strict=True):
        nbformat.validate(nb)
        (files_dir / name).write_text(nbformat.writes(nb) + "\n", encoding="utf-8")
    return IpynbFacts(files, ab, churn, runs, sensors)


# ================================================================================================================ EML
EML_LIST = "ops-team@lists.fernhill.example"
EML_PEOPLE = (
    ("Priya Raman", "priya.raman@fernhill.example", "Europe/London"),
    ("Tomasz Kowalski", "tomasz.kowalski@fernhill.example", "Europe/Warsaw"),
    ("Aiko Tanaka", "aiko.tanaka@fernhill.example", "Asia/Tokyo"),
    ("Mateo Ibarra", "mateo.ibarra@fernhill.example", "America/Mexico_City"),
    ("Zoë Laurent", "zoe.laurent@fernhill.example", "Europe/Paris"),
    ("Kwame Mensah", "kwame.mensah@fernhill.example", "Africa/Accra"),
    ("Ingrid Halvorsen", "ingrid.halvorsen@fernhill.example", "Europe/Oslo"),
    ("Rafael Duarte", "rafael.duarte@fernhill.example", "America/Sao_Paulo"),
)
EML_MONTHS = ((2026, 3), (2026, 4), (2026, 5))
EML_INCIDENTS = {3: "Incident 2026-03-04: primary DB failover", 4: "Incident 2026-04-16: certificate expiry on the API gateway",
                 5: "Incident 2026-05-07: queue backlog in the ingest pipeline"}  # fmt: skip
EML_TOPICS = (
    "Change request: rotate TLS certificates on the edge proxies", "Disk usage alerts on build agents",
    "Runbook update: Kafka partition reassignment", "Postgres minor upgrade window",
    "Proposal: retire the legacy bastion host", "Flaky health checks on the payments service",
    "Backup restore drill results", "Terraform state lock errors", "DNS TTLs for the status page",
    "Capacity planning for the summer peak", "Grafana dashboard cleanup", "Access review for production databases",
    "Log retention policy draft", "Upgrade of the CI runners to the new image", "Pager rotation swap requests",
)  # fmt: skip
EML_SENTENCES = (
    "I have updated the runbook with the steps we agreed on.", "Can someone from the platform side double-check this?",
    "The change is scheduled for Thursday after the release freeze.", "Metrics look normal since the rollback.",
    "We should add an alert for this before the next on-call week.", "I opened a ticket with the vendor.",
    "No customer impact so far.", "Let's discuss it at the Monday sync.", "Draft is in the shared folder.",
    "The dashboard now shows p99 latency per region.", "I will take the follow-up actions.",
    "Please review before Friday.", "This should reduce the noise from the disk alerts.",
)  # fmt: skip
EML_INVOICE_LINES = (
    ("Compute", "General purpose VMs (gp4.large)", "vCPU-hours", 0.0416), ("Compute", "GPU instances (g6.xlarge)", "hours", 1.21),
    ("Compute", "Managed Kubernetes control plane", "cluster-hours", 0.10), ("Compute", "Serverless functions", "GB-seconds", 0.0000167),
    ("Storage", "Block storage (SSD)", "GB-months", 0.08), ("Storage", "Object storage (standard)", "GB-months", 0.023),
    ("Storage", "Snapshots", "GB-months", 0.05), ("Network", "Data transfer out", "GB", 0.09),
    ("Network", "Load balancer hours", "hours", 0.0225), ("Network", "NAT gateway processing", "GB", 0.045),
    ("Database", "Managed Postgres (db.r7.large)", "instance-hours", 0.24), ("Database", "Database backup storage", "GB-months", 0.095),
    ("Support", "Business support plan", "month", 1.0),
)  # fmt: skip


@dataclass
class EmlMessage:
    file: str
    position: int  # 1-based position of the message in its file
    message_id: str
    in_reply_to: str | None
    references: list[str]
    date: datetime  # aware, sender's local time
    from_name: str
    from_addr: str
    to: str
    cc: str | None
    subject: str
    body: str
    html: bool = False


@dataclass
class EmlFacts:
    files: list[str]
    messages: list[EmlMessage]  # list messages (digests) and the two standalone messages
    invoice_file: str
    invoice_lines: list[tuple[str, str, float, str, float, float]]  # category, service, usage, unit, price, amount
    roster_file: str
    roster: list[tuple[str, str, str, str]]  # week_start, primary, secondary, escalation
    threads: dict[str, str]  # root message-id -> thread subject


def _eml_text(rng: random.Random, sender: str, quote: EmlMessage | None) -> str:
    lines = ["Hi all,", "", " ".join(rng.sample(EML_SENTENCES, rng.randint(2, 4)))]
    if rng.random() < 0.3:
        lines += ["", " ".join(rng.sample(EML_SENTENCES, 2))]
    lines += ["", "Thanks,", sender.split()[0]]
    if quote is not None:
        when = format_datetime(quote.date)
        lines += ["", f"On {when}, {quote.from_name} <{quote.from_addr}> wrote:"]
        lines += [f"> {ln}" if ln else ">" for ln in quote.body.split("\n")[:6]]
    return "\n".join(lines)


def _eml_mime(m: EmlMessage, boundary: str) -> MIMEText | MIMEMultipart:
    ascii_body = all(ord(c) < 128 for c in m.body)
    if ascii_body:
        plain = MIMEText(m.body, "plain", "us-ascii")
    else:
        cs = Charset("utf-8")
        cs.body_encoding = QP
        plain = MIMEText(m.body, "plain", cs)
    if m.html:
        paras = "".join(f"<p>{html_escape(p).replace(chr(10), '<br>')}</p>" for p in m.body.split("\n\n"))
        msg: MIMEText | MIMEMultipart = MIMEMultipart("alternative", boundary=boundary)
        msg.attach(plain)
        msg.attach(MIMEText(f"<html><body>{paras}</body></html>", "html", "utf-8"))
    else:
        msg = plain
    msg["From"] = formataddr((m.from_name, m.from_addr), charset="utf-8")
    msg["To"] = m.to
    if m.cc:
        msg["Cc"] = m.cc
    msg["Subject"] = m.subject
    msg["Date"] = format_datetime(m.date)
    msg["Message-ID"] = m.message_id
    if m.in_reply_to:
        msg["In-Reply-To"] = m.in_reply_to
        msg["References"] = " ".join(m.references)
    msg["X-Mailer"] = "Fernhill Webmail 3.2"
    return msg


def _eml_month(rng: random.Random, year: int, month: int, file: str, pending: list) -> list[EmlMessage]:
    """The list messages of one month (dated on days 2-27, so no time zone moves one across a month boundary)."""
    people = list(EML_PEOPLE)
    weight = [rng.uniform(0.4, 2.2) for _ in people]
    out: list[EmlMessage] = []

    def when(day_lo: int = 2, day_hi: int = 27) -> tuple[datetime, int]:
        k = rng.choices(range(len(people)), weights=weight)[0]
        tz = ZoneInfo(people[k][2])
        day = rng.randint(day_lo, day_hi)
        local = datetime(year, month, day, rng.randint(8, 18), rng.randint(0, 59), rng.randint(0, 59), tzinfo=tz)
        return local, k

    def message(local: datetime, k: int, subject: str, parent: EmlMessage | None) -> EmlMessage:
        name, addr, _ = people[k]
        mid = f"<{local.astimezone(UTC):%Y%m%d%H%M%S}.{rng.randint(1000, 9999)}@mail.fernhill.example>"
        refs = ([*parent.references, parent.message_id] if parent else [])
        body = _eml_text(rng, name, parent)
        cc = rng.choice((None, None, "ops-leads@fernhill.example"))
        return EmlMessage(file, 0, mid, parent.message_id if parent else None, refs, local, name, addr, EML_LIST, cc,
                          subject, body, html=rng.random() < 0.2)  # fmt: skip

    def thread(subject: str, replies: int, day_lo: int = 2, day_hi: int = 20) -> None:
        local, k = when(day_lo, day_hi)
        root = message(local, k, f"[ops-team] {subject}", None)
        out.append(root)
        parent, t = root, local
        for _ in range(replies):
            t = t + timedelta(hours=rng.uniform(1, 30))
            if t.astimezone(UTC).day > 27:
                break
            _, k = when()
            local = t.astimezone(ZoneInfo(people[k][2]))
            reply = message(local, k, f"Re: [ops-team] {subject}", parent if rng.random() < 0.7 else root)
            out.append(reply)
            parent = reply

    # carried-over follow-ups to last month's incident thread
    for root, subject in pending:
        _, k = when()
        local = datetime(year, month, rng.randint(2, 6), rng.randint(9, 17), rng.randint(0, 59),
                         tzinfo=ZoneInfo(people[k][2]))  # fmt: skip
        out.append(message(local, k, f"Re: {subject}", root))
    pending.clear()
    incident_day = int(EML_INCIDENTS[month].split(":")[0][-2:])
    thread(EML_INCIDENTS[month], rng.randint(5, 7), day_lo=incident_day, day_hi=incident_day)
    pending.append((out[-1], out[-1].subject.removeprefix("Re: ")))  # next month's follow-up to this incident
    for week_monday in (d for d in range(2, 27) if date(year, month, d).weekday() == 0):
        k = rng.randrange(len(people))
        tz = ZoneInfo(people[k][2])
        local = datetime(year, month, week_monday, 9, rng.randint(0, 50), tzinfo=tz)
        iso_week = date(year, month, week_monday).isocalendar().week
        out.append(message(local, k, f"[ops-team] Weekly ops status - week {iso_week}", None))
    topics = list(EML_TOPICS)
    rng.shuffle(topics)
    for subject in topics[: rng.randint(7, 9)]:
        thread(subject, rng.choice((0, 1, 1, 2, 3, 4)))
    out.sort(key=lambda m: m.date.astimezone(UTC))
    for i, m in enumerate(out, start=1):
        m.position = i
    return out


def _eml_digest(path: Path, year: int, month: int, issue: int, messages: list[EmlMessage]) -> None:
    toc = [
        "Send ops-team mailing list submissions to", f"\t{EML_LIST}", "",
        "To subscribe or unsubscribe via the World Wide Web, visit",
        "\thttps://lists.fernhill.example/mailman/listinfo/ops-team", ("or, via email, send a message with subject or "
        "body 'help' to"), "\tops-team-request@lists.fernhill.example", "",
        "You can reach the person managing the list at", "\tops-team-owner@lists.fernhill.example", "",
        "When replying, please edit your Subject line so it is more specific", ('than "Re: Contents of ops-team '
        'digest..."'), "", "", "Today's Topics:", "",
    ]  # fmt: skip
    toc += [f"  {m.position:>3}. {m.subject.replace('[ops-team] ', '')} ({m.from_name})" for m in messages]
    cs = Charset("utf-8")
    cs.body_encoding = QP
    outer = MIMEMultipart("mixed", boundary=f"===============digest{year}{month:02d}mixed==")
    head = MIMEText("\n".join(toc) + "\n", "plain", cs)
    head["Content-Description"] = f"ops-team Digest, Vol 4, Issue {issue}"
    outer.attach(head)
    digest = MIMEMultipart("digest", boundary=f"===============digest{year}{month:02d}parts==")
    for m in messages:
        digest.attach(MIMEMessage(_eml_mime(m, f"----=_Part_{m.position:03d}_{year}{month:02d}")))
    outer.attach(digest)
    foot = MIMEText("_______________________________________________\nops-team mailing list\n"
                    f"{EML_LIST}\nhttps://lists.fernhill.example/mailman/listinfo/ops-team\n", "plain", "us-ascii")  # fmt: skip
    foot["Content-Description"] = "Digest Footer"
    outer.attach(foot)
    outer["From"] = "ops-team-request@lists.fernhill.example"
    outer["Subject"] = f"ops-team Digest, Vol 4, Issue {issue}"
    outer["To"] = EML_LIST
    last = calendar.monthrange(year, month)[1]
    outer["Date"] = format_datetime(datetime(year, month, last, 23, 0, tzinfo=UTC))
    outer["Message-ID"] = f"<mailman.{year}{month:02d}.digest@lists.fernhill.example>"
    outer["X-BeenThere"] = EML_LIST
    outer["List-Id"] = "Fernhill operations team <ops-team.lists.fernhill.example>"
    path.write_bytes(outer.as_bytes(policy=compat32.clone(linesep="\r\n")))


def _eml_invoice(rng: random.Random, path: Path) -> tuple[EmlMessage, list]:
    lines = []
    for category, service, unit, price in EML_INVOICE_LINES:
        usage = {"month": 1.0}.get(unit, round(rng.uniform(40, 9000), 1))
        if unit == "GB-seconds":
            usage = float(rng.randint(2_000_000, 9_000_000))
        amount = round(usage * price, 2) if unit != "month" else round(rng.uniform(700, 900), 2)
        price_out = price if unit != "month" else amount
        lines.append((category, service, usage, unit, price_out, amount))
    total = round(sum(x[5] for x in lines), 2)
    header = ["Service", "Category", "Usage", "Unit", "Unit price (USD)", "Amount (USD)"]
    rows = [[s, c, f"{u:,.1f}", un, f"{p:g}", f"{a:,.2f}"] for c, s, u, un, p, a in lines]
    widths = [max(len(header[j]), *(len(r[j]) for r in rows)) for j in range(len(header))]
    plain = ["CloudNimbus invoice INV-2026-04-1187", "Billing period: 1-30 April 2026", "Account: Fernhill Ltd (FH-20931)",
             "", "  ".join(h.ljust(w) for h, w in zip(header, widths, strict=True))]  # fmt: skip
    plain += ["  ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)) for r in rows]
    plain += ["", f"Total due: USD {total:,.2f}", "Payment terms: 30 days. Thank you for choosing CloudNimbus."]
    html = ["<html><body>", "<h2>CloudNimbus invoice INV-2026-04-1187</h2>",
            "<p>Billing period: 1&#8211;30 April 2026<br>Account: Fernhill Ltd (FH-20931)</p>",
            '<table class="lines" border="1" cellpadding="4">', "<thead><tr>"
            + "".join(f"<th>{html_escape(h)}</th>" for h in header) + "</tr></thead>", "<tbody>"]  # fmt: skip
    html += ["<tr>" + "".join(f"<td>{html_escape(v)}</td>" for v in r) + "</tr>" for r in rows]
    html += ["</tbody>", "</table>", f"<p><b>Total due: USD {total:,.2f}</b></p>",
             "<p>Payment terms: 30 days. Thank you for choosing CloudNimbus.</p>", "</body></html>"]  # fmt: skip
    msg = MIMEMultipart("alternative", boundary="----=_NimbusInvoice_20260502")
    msg.attach(MIMEText("\n".join(plain) + "\n", "plain", "us-ascii"))
    msg.attach(MIMEText("\n".join(html) + "\n", "html", "utf-8"))
    when = datetime(2026, 5, 2, 6, 15, 3, tzinfo=ZoneInfo("America/Los_Angeles"))
    facts = EmlMessage(path.name, 1, "<inv-2026-04-1187.20260502@billing.cloudnimbus.example>", None, [], when,
                       "CloudNimbus Billing", "billing@cloudnimbus.example", "ops-finance@fernhill.example", None,
                       "Your CloudNimbus invoice INV-2026-04-1187 for April 2026", "\n".join(plain) + "\n", html=True)  # fmt: skip
    msg["From"] = formataddr((facts.from_name, facts.from_addr))
    msg["To"] = facts.to
    msg["Subject"] = facts.subject
    msg["Date"] = format_datetime(when)
    msg["Message-ID"] = facts.message_id
    path.write_bytes(msg.as_bytes(policy=compat32.clone(linesep="\r\n")))
    return facts, lines


def _eml_roster(rng: random.Random, path: Path) -> tuple[EmlMessage, list]:
    names = [p[0] for p in EML_PEOPLE]
    roster = []
    week = date(2026, 4, 6)
    while week <= date(2026, 6, 29):
        primary, secondary = rng.sample(names, 2)
        roster.append((week.isoformat(), primary, secondary, rng.choice(("Ingrid Halvorsen", "Priya Raman"))))
        week += timedelta(days=7)
    csv_text = "week_start,primary,secondary,escalation_manager\r\n" + "".join(",".join(r) + "\r\n" for r in roster)
    body = ("Hi team,\n\nAttached is the on-call roster for Q2 2026 (weeks start on Monday at 09:00 local time).\n"
            "Swaps go through the pager rotation thread as usual.\n\nThanks,\nIngrid\n")  # fmt: skip
    msg = MIMEMultipart("mixed", boundary="===============roster2026q2==")
    msg.attach(MIMEText(body, "plain", "us-ascii"))
    att = MIMEBase("text", "csv", charset="utf-8", name="oncall_roster_2026Q2.csv")
    att.set_payload(base64.encodebytes(csv_text.encode("utf-8")).decode("ascii"))
    att["Content-Transfer-Encoding"] = "base64"
    att["Content-Disposition"] = 'attachment; filename="oncall_roster_2026Q2.csv"'
    msg.attach(att)
    when = datetime(2026, 3, 30, 10, 4, 51, tzinfo=ZoneInfo("Europe/Oslo"))
    facts = EmlMessage(path.name, 1, "<20260330080451.7731@mail.fernhill.example>", None, [], when, "Ingrid Halvorsen",
                       "ingrid.halvorsen@fernhill.example", EML_LIST, None, "[ops-team] On-call roster Q2 2026", body)  # fmt: skip
    msg["From"] = formataddr((facts.from_name, facts.from_addr))
    msg["To"] = facts.to
    msg["Subject"] = facts.subject
    msg["Date"] = format_datetime(when)
    msg["Message-ID"] = facts.message_id
    path.write_bytes(msg.as_bytes(policy=compat32.clone(linesep="\r\n")))
    return facts, roster


def generate_eml(files_dir: Path) -> EmlFacts:
    rng = rng_for("eml")
    files, messages = [], []
    pending: list = []
    for issue, (year, month) in enumerate(EML_MONTHS, start=3):
        file = f"ops-team_digest_{year}-{month:02d}.eml"
        month_msgs = _eml_month(rng, year, month, file, pending)
        _eml_digest(files_dir / file, year, month, issue, month_msgs)
        files.append(file)
        messages += month_msgs
    invoice, lines = _eml_invoice(rng, files_dir / "cloudnimbus_invoice_2026-04.eml")
    roster_msg, roster = _eml_roster(rng, files_dir / "oncall_roster_q2.eml")
    files += [invoice.file, roster_msg.file]
    messages += [invoice, roster_msg]
    threads = {m.message_id: m.subject.removeprefix("[ops-team] ") for m in messages if m.in_reply_to is None}
    return EmlFacts(files, messages, invoice.file, lines, roster_msg.file, roster, threads)


# ========================================================================================================= dev: .ics
ICS_TEAM = ("Dana Whitfield", "Arjun Mehta", "Lotte Visser", "Samuel Adeyemi", "Chiara Russo", "Ben Kaplan")
ICS_LOCATIONS = ("Room 4B", "Room 4B", "Room 2A", "Zoom", "Atrium")
ICS_EVENTS = ("Daily standup", "Sprint planning", "Design review", "1:1", "Incident review", "Architecture sync",
              "Backlog refinement", "Demo day prep")  # fmt: skip


@dataclass
class IcsEvent:
    file: str
    uid: str
    summary: str
    location: str
    start: datetime
    end: datetime
    organizer: str
    attendees: list[str]


@dataclass
class IcsFacts:
    files: list[str]
    malformed: list[str]
    calendar: str
    events: list[IcsEvent]  # the well-formed team calendar


def _fold(line: str) -> list[str]:
    """RFC 5545 line folding at 75 octets."""
    out, cur = [], ""
    for ch in line:
        if len((cur + ch).encode("utf-8")) > (75 if not out else 74):
            out.append(cur)
            cur = ""
        cur += ch
    out.append(cur)
    return [out[0]] + [" " + x for x in out[1:]]


def _ics_text(lines: list[str]) -> bytes:
    return "".join(f + "\r\n" for line in lines for f in _fold(line)).encode("utf-8")


ICS_TZ_BERLIN = ["BEGIN:VTIMEZONE", "TZID:Europe/Berlin", "BEGIN:DAYLIGHT", "TZOFFSETFROM:+0100", "TZOFFSETTO:+0200",
                 "TZNAME:CEST", "DTSTART:19700329T020000", "RRULE:FREQ=YEARLY;BYMONTH=3;BYDAY=-1SU", "END:DAYLIGHT",
                 "BEGIN:STANDARD", "TZOFFSETFROM:+0200", "TZOFFSETTO:+0100", "TZNAME:CET", "DTSTART:19701025T030000",
                 "RRULE:FREQ=YEARLY;BYMONTH=10;BYDAY=-1SU", "END:STANDARD", "END:VTIMEZONE"]  # fmt: skip


def _ics_mail(name: str) -> str:
    return f"mailto:{ascii_handle(name)}@kestrel.example"


def generate_ics(files_dir: Path) -> IcsFacts:
    rng = rng_for("ics")
    tz = ZoneInfo("Europe/Berlin")
    events = []
    day = date(2026, 3, 2)
    while day <= date(2026, 4, 30):
        if day.weekday() < 5:
            for _ in range(rng.choice((1, 1, 2, 2, 3))):
                summary = rng.choice(ICS_EVENTS)
                start = datetime(day.year, day.month, day.day, rng.randint(9, 16), rng.choice((0, 15, 30, 45)),
                                 tzinfo=tz)  # fmt: skip
                minutes = 15 if summary == "Daily standup" else rng.choice((30, 45, 60, 90, 120))
                attendees = rng.sample(ICS_TEAM, 2 if summary == "1:1" else rng.randint(3, 6))
                organizer = attendees[0]
                uid = f"{uuid.UUID(int=rng.getrandbits(128), version=4)}@kestrel.example"
                events.append(IcsEvent("team_calendar.ics", uid, summary, rng.choice(ICS_LOCATIONS), start,
                                       start + timedelta(minutes=minutes), organizer, attendees[1:]))  # fmt: skip
        day += timedelta(days=1)
    events.sort(key=lambda e: (e.start, e.uid))
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Kestrel Groupware//Calendar 8.1//EN", "CALSCALE:GREGORIAN",
             "METHOD:PUBLISH", "X-WR-CALNAME:Platform Team", "X-WR-TIMEZONE:Europe/Berlin", *ICS_TZ_BERLIN]  # fmt: skip
    for e in events:
        lines += ["BEGIN:VEVENT", f"UID:{e.uid}", "DTSTAMP:20260301T080000Z",
                  f"DTSTART;TZID=Europe/Berlin:{e.start:%Y%m%dT%H%M%S}", f"DTEND;TZID=Europe/Berlin:{e.end:%Y%m%dT%H%M%S}",
                  f"SUMMARY:{e.summary}", f"LOCATION:{e.location}",
                  f"ORGANIZER;CN={e.organizer}:{_ics_mail(e.organizer)}"]  # fmt: skip
        lines += [f"ATTENDEE;CN={a};ROLE=REQ-PARTICIPANT;PARTSTAT=ACCEPTED:{_ics_mail(a)}" for a in e.attendees]
        lines += [(f"DESCRIPTION:Agenda and notes for {e.summary.lower()} are in the team wiki under Platform/"
                  f"{e.start:%Y}/{e.start:%m}. Please add discussion points beforehand."), "END:VEVENT"]  # fmt: skip
    lines.append("END:VCALENDAR")
    (files_dir / "team_calendar.ics").write_bytes(_ics_text(lines))
    conf = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//DataConf//Schedule Export 2.4//EN", "X-WR-CALNAME:DataConf 2026"]
    for k in range(24):
        day_ = 12 + k // 12
        start = datetime(2026, 5, day_, 7 + (k % 12) // 2 * 1, 30 * (k % 2), tzinfo=UTC)
        speaker = rng.choice(("M. Adler", "K. Osei", "R. Lindgren", "T. Nakamura", "S. Duval", "P. Herrera"))
        conf += ["BEGIN:VEVENT", f"UID:dataconf26-{k:03d}@dataconf.example", "DTSTAMP:20260415T120000Z",
                 f"DTSTART:{start:%Y%m%dT%H%M%SZ}", f"DTEND:{start + timedelta(minutes=25):%Y%m%dT%H%M%SZ}",
                 f"SUMMARY:Talk {k + 1}: {rng.choice(('Streaming joins', 'Lakehouse costs', 'Vector search', 'Data contracts', 'Testing pipelines'))}",
                 f"LOCATION:Hall {rng.choice('ABC')}", f"DESCRIPTION:Speaker: {speaker}", "END:VEVENT"]  # fmt: skip
    conf.append("END:VCALENDAR")
    (files_dir / "dataconf_2026.ics").write_bytes(_ics_text(conf))
    broken = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Facilities//Rooms 1.0//EN", "X-WR-CALNAME:Facilities",
              "BEGIN:VEVENT", "UID:fac-001@kestrel.example", "DTSTART;TZID=Europe/Berlin:2026-03-0",
              "SUMMARY:Fire drill", "LOCATION:Building C", "BEGIN:VEVENT", "UID:fac-002@kestrel.example",
              "DTSTART:20260318T090000Z", "SUMMARY:Elevator maintenance"]  # fmt: skip
    (files_dir / "facilities_export.ics").write_bytes(_ics_text(broken))
    return IcsFacts(["dataconf_2026.ics", "facilities_export.ics", "team_calendar.ics"], ["facilities_export.ics"],
                    "Platform Team", events)  # fmt: skip


# ========================================================================================================= dev: .vcf
VCF_VENDORS = ("Lumen Freight", "Orbis Office Supply", "Quillon Legal", "Tandem Facilities", "Corvid Security")


@dataclass
class VcfContact:
    file: str
    fn: str
    org: str
    title: str
    email: str
    phone: str
    bday: date | None


@dataclass
class VcfFacts:
    files: list[str]
    malformed: list[str]
    contacts: list[VcfContact]


def generate_vcf(files_dir: Path) -> VcfFacts:
    rng = rng_for("vcf")
    contacts = []
    titles = ("Engineering Manager", "Product Manager", "Data Analyst", "Site Reliability Engineer", "Recruiter",
              "Office Manager", "Account Executive", "Designer")  # fmt: skip
    team_lines = []
    for i in range(30):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        fn = f"{first} {last}"
        bday = date(rng.randint(1972, 2001), rng.randint(1, 12), rng.randint(1, 28))
        c = VcfContact("team_contacts.vcf", fn, "Kestrel Labs", rng.choice(titles), f"{ascii_handle(fn)}@kestrel.example",
                       f"+49 30 {rng.randint(1000000, 9999999)}", bday)  # fmt: skip
        contacts.append(c)
        team_lines += ["BEGIN:VCARD", "VERSION:3.0", f"N:{last};{first};;;", f"FN:{fn}", "ORG:Kestrel Labs;Platform",
                       f"TITLE:{c.title}", f"TEL;TYPE=WORK,VOICE:{c.phone}",
                       f"TEL;TYPE=CELL:+49 15{rng.randint(10, 99)} {rng.randint(1000000, 9999999)}",
                       f"EMAIL;TYPE=INTERNET,WORK:{c.email}", f"BDAY:{bday.isoformat()}",
                       f"ADR;TYPE=WORK:;;Kanalstrasse {rng.randint(1, 90)};Berlin;;10{rng.randint(100, 999)};Germany",
                       "END:VCARD"]  # fmt: skip
    (files_dir / "team_contacts.vcf").write_bytes(_ics_text(team_lines))
    vendor_lines = []
    for i in range(18):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        fn = f"{first} {last}"
        org = rng.choice(VCF_VENDORS)
        c = VcfContact("vendors.vcf", fn, org, rng.choice(("Account Manager", "Support Lead", "Partner", "Dispatcher")),
                       f"{ascii_handle(first)}@{ascii_handle(org, '')}.example", f"+1-555-{rng.randint(1000, 9999)}",
                       None)  # fmt: skip
        contacts.append(c)
        vendor_lines += ["BEGIN:VCARD", "VERSION:4.0", f"FN:{fn}", f"N:{last};{first};;;", f"ORG:{org}",
                         f"TITLE:{c.title}", f"TEL;TYPE=work;VALUE=uri:tel:{c.phone}", f"EMAIL;TYPE=work:{c.email}",
                         (f"NOTE:Preferred contact for {org} escalations. Reachable on weekdays between 08:00 and 17:00 "
                         "Pacific time; for urgent matters use the shared support line."), "END:VCARD"]  # fmt: skip
    (files_dir / "vendors.vcf").write_bytes(_ics_text(vendor_lines))
    broken = ["BEGIN:VCARD", "VERSION:3.0", "FN:Old Contact", "ORG:Legacy CRM", "TEL;TYPE=WORK 030 5550100",
              "BEGIN:VCARD", "VERSION:3.0", "FN:Second Contact", "EMAIL:second@legacy.example"]  # fmt: skip
    (files_dir / "legacy_crm_export.vcf").write_bytes(_ics_text(broken))
    return VcfFacts(["legacy_crm_export.vcf", "team_contacts.vcf", "vendors.vcf"], ["legacy_crm_export.vcf"], contacts)


# ========================================================================================================= dev: .srt
SRT_LINES = ("Did you hear that?", "We should go back.", "The signal is getting weaker.", "Not now.",
             "I told you this would happen.", "Keep the lights off.", "How long until sunrise?", "Listen to me.",
             "Where did you find this?", "It wasn't here yesterday.", "Hand me the radio.", "Something's wrong.")  # fmt: skip
SRT_SPEAKERS = ("MARA", "JONAH", "ELI", "RUTH")
SRT_SOUNDS = ("[THUNDER]", "[DOOR SLAMS]", "[STATIC]", "[FOOTSTEPS APPROACHING]")


@dataclass
class SrtCue:
    file: str
    index: int
    start_ms: int
    end_ms: int
    text: str


@dataclass
class SrtFacts:
    files: list[str]
    malformed: list[str]
    cues: list[SrtCue]


def srt_time(ms: int) -> str:
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms_ = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms_:03d}"


def generate_srt(files_dir: Path) -> SrtFacts:
    rng = rng_for("srt")
    cues = []
    for file, minutes in (("pilot_episode.srt", 26), ("episode_02.srt", 24)):
        t = rng.randint(2000, 6000)
        out = []
        while t < minutes * 60_000:
            r = rng.random()
            if r < 0.12:
                text = rng.choice(SRT_SOUNDS)
            elif r < 0.65:
                text = f"{rng.choice(SRT_SPEAKERS)}: {rng.choice(SRT_LINES)}"
            else:
                text = rng.choice(SRT_LINES)
            if rng.random() < 0.2:
                text += "\n" + rng.choice(SRT_LINES)
            dur = rng.randint(900, 4200)
            cue = SrtCue(file, len(out) + 1, t, t + dur, text)
            out.append(cue)
            t += dur + rng.randint(200, 6000)
        cues += out
        (files_dir / file).write_bytes("".join(f"{c.index}\r\n{srt_time(c.start_ms)} --> {srt_time(c.end_ms)}\r\n"
                                               f"{c.text.replace(chr(10), chr(13) + chr(10))}\r\n\r\n"
                                               for c in out).encode("utf-8"))  # fmt: skip
    broken = "1\r\n00:00:01,200 --> 00:00:03,900\r\nMARA: Hello?\r\n\r\n2\r\n00:00:05,1 -> 00:0:07\r\nNo one there.\r\n3\r\n"
    (files_dir / "episode_03_draft.srt").write_bytes(broken.encode("utf-8"))
    return SrtFacts(["episode_02.srt", "episode_03_draft.srt", "pilot_episode.srt"], ["episode_03_draft.srt"], cues)


# ========================================================================================================= dev: .bib
BIB_VENUES = ("Proceedings of the VLDB Endowment Workshops", "International Conference on Data Engineering",
              "Conference on Information and Knowledge Management", "ACM SIGMOD Conference",
              "Empirical Methods in Natural Language Processing")  # fmt: skip
BIB_JOURNALS = ("Journal of Data Systems", "Transactions on Information Retrieval", "Computational Linguistics Review")
BIB_WORDS = ("Retrieval", "Tables", "Agents", "Verification", "Parsing", "Documents", "Benchmarks", "Provenance",
             "Long Context", "Question Answering", "Schemas", "Evidence")  # fmt: skip


@dataclass
class BibEntry:
    file: str
    key: str
    entry_type: str
    authors: list[str]
    title: str
    year: int
    venue: str  # journal or booktitle or publisher


@dataclass
class BibFacts:
    files: list[str]
    malformed: list[str]
    entries: list[BibEntry]


def generate_bib(files_dir: Path) -> BibFacts:
    rng = rng_for("bib")
    entries = []
    venue_w = [5, 3, 2, 2, 1]
    for file, n in (("references.bib", 40), ("thesis_refs.bib", 24)):
        chunks = []
        keys: set[str] = set()
        for _ in range(n):
            kind = rng.choices(("inproceedings", "article", "book", "misc"), weights=(55, 30, 8, 7))[0]
            authors = [f"{rng.choice(LAST_NAMES)}, {rng.choice(FIRST_NAMES)}" for _ in range(rng.randint(1, 4))]
            year = rng.randint(2016, 2026)
            title = f"{rng.choice(BIB_WORDS)} for {rng.choice(BIB_WORDS)}: {rng.choice(('A Study', 'Methods and Limits', 'Lessons Learned', 'An Evaluation'))}"
            base = ascii_handle(authors[0].split(",")[0], "") + str(year)
            key = base
            while key in keys:
                key = base + "abcdefgh"[len([k for k in keys if k.startswith(base)]) - 1]
            keys.add(key)
            if kind == "inproceedings":
                venue = rng.choices(BIB_VENUES, weights=venue_w)[0]
                fields = [("booktitle", venue), ("pages", f"{rng.randint(1, 400)}--{rng.randint(401, 420)}")]
            elif kind == "article":
                venue = rng.choice(BIB_JOURNALS)
                fields = [("journal", venue), ("volume", str(rng.randint(3, 40))), ("number", str(rng.randint(1, 6)))]
            elif kind == "book":
                venue = rng.choice(("MIT Press", "Cambridge University Press", "O'Reilly Media"))
                fields = [("publisher", venue)]
            else:
                venue = "arXiv"
                fields = [("howpublished", "arXiv preprint"), ("note", f"arXiv:{year % 100:02d}{rng.randint(1, 12):02d}.{rng.randint(10000, 29999)}")]
            entries.append(BibEntry(file, key, kind, authors, title, year, venue))
            body = [("author", " and ".join(authors)), ("title", "{" + title + "}"), *fields, ("year", str(year))]
            if rng.random() < 0.5:
                body.append(("doi", f"10.{rng.randint(1000, 9999)}/{rng.randint(100000, 999999)}"))
            chunks.append(f"@{kind}{{{key},\n" + ",\n".join(f"  {k} = {{{v}}}" for k, v in body) + "\n}\n")
        (files_dir / file).write_text("\n".join(chunks), encoding="utf-8")
    broken = ("@article{brokenentry2020,\n  author = {Doe, Jane},\n  title = {{Unbalanced braces in a title},\n"
              "  year = {2020}\n\n@inproceedings{second2021\n  title = {Missing comma after the key},\n}\n")  # fmt: skip
    (files_dir / "zotero_export_partial.bib").write_text(broken, encoding="utf-8")
    return BibFacts(["references.bib", "thesis_refs.bib", "zotero_export_partial.bib"], ["zotero_export_partial.bib"],
                    entries)  # fmt: skip


GENERATORS: dict[str, Callable[[Path], Any]] = {
    "eml": generate_eml, "gpx": generate_gpx, "slack": generate_slack, "health": generate_health,
    "parquet": generate_parquet, "pptx": generate_pptx, "epub": generate_epub, "ipynb": generate_ipynb,
    "ics": generate_ics, "vcf": generate_vcf, "srt": generate_srt, "bib": generate_bib,
}  # fmt: skip


def generate(fmt: str, files_dir: Path) -> Any:
    """Write the corpus files of `fmt` into `files_dir` (created) and return the generator's facts."""
    files_dir = Path(files_dir)
    files_dir.mkdir(parents=True, exist_ok=True)
    return GENERATORS[fmt](files_dir)
