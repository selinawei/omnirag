"""Questions and gold answers of the all-format set (40) and of the dev formats (8).

Every question needs structure that a plain-text rendering of the file loses or makes hard: aggregates over records,
joins of fields or files, values inside nested structures, units and time zones carried by attributes. All questions
are answerable (no abstention gold): Table 2 / ablation 4 measure whether unseen formats become usable, and an
abstain-gold question would reward a system that fails to read the file.

Two independent paths reach each answer:

- `gold`: computed from the generator's facts (Python objects holding the values exactly as written);
- `RECOMPUTE[template](parsed, params)`: computed from the reference parsers' `ParsedSource` output of the corpus
  files, using only the question's `params`.

`build.verify` requires them to agree on every question. Records follow `eval/gold/core_easy.jsonl`:

- question `{id, set, corpus, question}`;
- gold `{id, template, difficulty, answer, evidence, recompute, note, params, format, requires}`, with
  `recompute = "reference_parser"`, `difficulty` = `easy` (filter and aggregate over one record type) or `hard`
  (a join across record types or files, or a quantity derived from several fields such as a distance or a duration),
  and `requires` naming the structure a parser must preserve.
"""

from __future__ import annotations

import calendar
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from eval.allformat.generate import (
    DEV_FORMATS,
    FORMATS,
    SEED,
    BibFacts,
    EmlFacts,
    EpubFacts,
    GpxFacts,
    HealthFacts,
    IcsFacts,
    IpynbFacts,
    ParquetFacts,
    PptxFacts,
    SlackFacts,
    SrtFacts,
    Track,
    VcfFacts,
    corpus_name,
    haversine_km,
)
from eval.allformat.reference_parsers import ics_datetime
from omnirag.ingest.contract import ParsedSource

MONEY_REL_TOL = 0.005
MEASURE_REL_TOL = 0.01
LIST_ADDRESS = "ops-team@lists.fernhill.example"


@dataclass
class Question:
    fmt: str
    template: str
    text: str
    answer: dict[str, Any]
    evidence: list[dict[str, str]]
    note: str
    params: dict[str, Any]
    requires: list[str]
    difficulty: str


def set_of(fmt: str) -> str:
    return "allformat" if fmt in FORMATS else "dev_formats"


def number(value: float, unit: str | None, rel_tol: float, decimals: int) -> dict[str, Any]:
    v = round(value, decimals)
    return {"type": "number", "value": int(v) if decimals == 0 else v, "unit": unit, "rel_tol": rel_tol}


def count(value: int, unit: str) -> dict[str, Any]:
    return {"type": "number", "value": int(value), "unit": unit, "rel_tol": 0}


def text(value: str, aliases: Sequence[str] = ()) -> dict[str, Any]:
    return {"type": "text", "value": value, "aliases": list(aliases)}


def human_date(d: date) -> str:
    return f"{d.day} {calendar.month_name[d.month]} {d.year}"


def date_aliases(d: date) -> list[str]:
    return [human_date(d), f"{calendar.month_name[d.month]} {d.day}, {d.year}"]


def month_name(month: str) -> str:
    y, m = month.split("-")
    return f"{calendar.month_name[int(m)]} {y}"


def ev(file: str, locator: str) -> dict[str, str]:
    return {"file": file, "locator": locator}


def winner(scores: dict[str, float]) -> tuple[str, float]:
    """(key with the highest score, margin over the runner-up)."""
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[0][0], ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0)


# --------------------------------------------------------------------------------------- reading reference output
def table_rows(parsed: dict[str, ParsedSource], sub: str | None = None, *, file: str | None = None,
               caption: str | None = None, has: str | None = None) -> list[dict[str, Any]]:  # fmt: skip
    """Rows (as dicts, plus `_file` and `_origin`) of the tables matching `sub` / `file` / `caption` / a column name."""
    out = []
    for rel, src in parsed.items():
        if file is not None and rel != file:
            continue
        for t in src.tables:
            names = [c.name for c in t.columns]
            if (sub is not None and t.sub != sub) or (caption is not None and t.caption != caption):
                continue
            if has is not None and has not in names:
                continue
            out += [{**dict(zip(names, row, strict=True)), "_file": rel, "_origin": t.origin} for row in t.rows]
    return out


def texts_of(parsed: dict[str, ParsedSource], file: str) -> list[Any]:
    return list(parsed[file].texts)


def _hk(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S %z")


def _utc(s: str) -> datetime:
    return datetime.fromisoformat(s).astimezone(UTC)


# ================================================================================================================ GPX
def _track_km(track: Track) -> float:
    return sum(haversine_km(a.lat, a.lon, b.lat, b.lon) for seg in track.segments for a, b in itertools.pairwise(seg))


def _track_gain(track: Track) -> float:
    return sum(max(0.0, b.ele - a.ele) for seg in track.segments for a, b in itertools.pairwise(seg))


def _gpx_tracks(parsed: dict[str, ParsedSource]) -> dict[tuple[str, int], dict[str, Any]]:
    """(file, track) -> {name, type, segments: [[point rows]]} from the reference output."""
    tracks = {(r["_file"], r["track"]): {**r, "segments": defaultdict(list)} for r in table_rows(parsed, "tracks")}
    for p in table_rows(parsed, "trackpoints"):
        tracks[(p["_file"], p["track"])]["segments"][p["segment"]].append(p)
    for t in tracks.values():
        t["segments"] = [t["segments"][k] for k in sorted(t["segments"])]
        t["start"] = t["segments"][0][0]["time"]
        t["end"] = t["segments"][-1][-1]["time"]
    return tracks


def _seg_km(t: dict[str, Any]) -> float:
    return sum(haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) for s in t["segments"] for a, b in itertools.pairwise(s))


def _gpx_questions(f: GpxFacts, rng: random.Random) -> list[Question]:
    qs = []
    day = f.double_ride_date
    rides = [t for t in f.tracks if t.kind == "cycling" and t.date == day]
    qs.append(Question(
        "gpx", "gpx_distance_on_day",
        f"What was the total distance, in kilometres, of all cycling activities that started on "
        f"{human_date(date.fromisoformat(day))} (UTC) in {f.athlete}'s GPX activity exports? Measure each activity "
        "along its recorded track points.",
        number(sum(_track_km(t) for t in rides), "km", MEASURE_REL_TOL, 2),
        [ev(t.file, f"trk {t.index} '{t.name}' (type cycling, first point {t.start:%Y-%m-%dT%H:%M:%SZ})")
         for t in rides],
        f"{len(rides)} cycling tracks starting that day; great-circle distance (R = 6371 km) summed over consecutive "
        "track points within each segment (a pause starts a new segment at the same place).",
        {"date": day, "type": "cycling", "decimals": 2}, ["nested records (trk/trkseg/trkpt)", "aggregate"], "hard",
    ))  # fmt: skip
    month, limit = "2026-05", 45
    runs = [t for t in f.tracks if t.kind == "running" and t.date.startswith(month)]
    longer = [t for t in runs if (t.end - t.start).total_seconds() > limit * 60]
    qs.append(Question(
        "gpx", "gpx_runs_longer_than",
        f"How many running activities that started in {month_name(month)} lasted longer than {limit} minutes from "
        "their first to their last track point?",
        count(len(longer), "activities"),
        [ev(runs[0].file, f"trk elements with type running ({len(runs)} runs); longer than {limit} min: "
            + ", ".join(f"trk {t.index} ({t.date})" for t in longer))],
        f"Elapsed time = time of the last track point - time of the first; {len(longer)} of {len(runs)} runs exceed "
        f"{limit} min (no run is within 3 minutes of the threshold).",
        {"month": month, "type": "running", "minutes": limit, "decimals": 0}, ["nested records", "time arithmetic"],
        "hard",
    ))  # fmt: skip
    all_runs = sorted((t for t in f.tracks if t.kind == "running"), key=_track_km, reverse=True)
    best = all_runs[0]
    assert _track_km(best) > 1.1 * _track_km(all_runs[1])
    qs.append(Question(
        "gpx", "gpx_longest_run_date",
        f"On which date (UTC) did {f.athlete} record her longest running activity by distance between March and "
        "June 2026?",
        text(best.date, date_aliases(date.fromisoformat(best.date))),
        [ev(best.file, f"trk {best.index} '{best.name}' ({_track_km(best):.2f} km)"),
         *(ev(fl, "all trk elements with type running") for fl in f.files)],
        f"Longest of {len(all_runs)} runs: {_track_km(best):.2f} km vs {_track_km(all_runs[1]):.2f} km for the next.",
        {"type": "running", "months": ["2026-03", "2026-04", "2026-05", "2026-06"]}, ["nested records", "argmax"],
        "hard",
    ))  # fmt: skip
    month = "2026-06"
    hikes = [t for t in f.tracks if t.kind == "hiking" and t.date.startswith(month)]
    hrs = [p.hr for t in hikes for p in t.points if p.hr is not None]
    qs.append(Question(
        "gpx", "gpx_hike_mean_hr",
        f"What was the average heart rate, in bpm, over all heart-rate readings recorded at the track points of the "
        f"hiking activities in {month_name(month)}?",
        number(sum(hrs) / len(hrs), "bpm", MEASURE_REL_TOL, 1),
        [ev(hikes[0].file, ", ".join(f"trk {t.index} '{t.name}'" for t in hikes)
            + " - gpxtpx:TrackPointExtension/gpxtpx:hr of every trkpt")],
        f"Mean of {len(hrs)} hr extension values over {len(hikes)} hikes (points without a reading are skipped).",
        {"month": month, "type": "hiking", "decimals": 1}, ["extension elements", "aggregate"], "hard",
    ))  # fmt: skip
    candidates = [t for t in f.tracks if t.kind == "hiking" and t.date < "2026-05"]
    hike = rng.choice(candidates)
    qs.append(Question(
        "gpx", "gpx_elevation_gain",
        f"What is the total elevation gain, in metres, of the hike '{hike.name}', adding up every increase in "
        "elevation between consecutive track points?",
        number(_track_gain(hike), "m", MEASURE_REL_TOL, 1),
        [ev(hike.file, f"trk {hike.index} '{hike.name}', <ele> of its {len(hike.points)} trkpt elements")],
        "Sum of the positive differences between consecutive <ele> values within the track's segments.",
        {"track": hike.name, "decimals": 1}, ["ordered nested records", "aggregate"], "easy",
    ))  # fmt: skip
    return qs


def _rc_gpx_distance(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    return sum(_seg_km(t) for t in _gpx_tracks(parsed).values() if t["type"] == p["type"]
               and t["start"][:10] == p["date"])  # fmt: skip


def _rc_gpx_runs_longer(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    n = 0
    for t in _gpx_tracks(parsed).values():
        if t["type"] == p["type"] and t["start"][:7] == p["month"]:
            n += (_utc(t["end"].replace("Z", "+00:00")) - _utc(t["start"].replace("Z", "+00:00"))).total_seconds() \
                > p["minutes"] * 60
    return n


def _rc_gpx_longest(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> str:
    runs = [t for t in _gpx_tracks(parsed).values() if t["type"] == p["type"]]
    return max(runs, key=_seg_km)["start"][:10]


def _rc_gpx_hr(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    hrs = [pt["hr"] for t in _gpx_tracks(parsed).values() if t["type"] == p["type"] and t["start"][:7] == p["month"]
           for s in t["segments"] for pt in s if pt["hr"] is not None]  # fmt: skip
    return sum(hrs) / len(hrs)


def _rc_gpx_gain(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    (t,) = [t for t in _gpx_tracks(parsed).values() if t["name"] == p["track"]]
    return sum(max(0.0, b["ele"] - a["ele"]) for s in t["segments"] for a, b in itertools.pairwise(s))


# ============================================================================================================== Slack
def _slack_questions(f: SlackFacts, rng: random.Random) -> list[Question]:
    qs = []
    human = [u for u in f.users if not u.is_bot]
    posts = [m for m in f.messages if m.subtype is None]
    # S1: one user's messages in one channel in one week
    combos = Counter()
    for m in posts:
        d = m.time.date()
        if "2026-02-01" <= m.day <= "2026-03-29":
            combos[(m.user, m.channel, (d - timedelta(days=d.weekday())).isoformat())] += 1
    options = sorted(k for k, v in combos.items() if 4 <= v <= 9)
    uid, channel, monday = rng.choice(options)
    sunday = (date.fromisoformat(monday) + timedelta(days=6)).isoformat()
    user = f.user(uid)
    qs.append(Question(
        "slack", "slack_user_channel_week",
        f"How many messages did {user.real_name} post in #{channel} from Monday {human_date(date.fromisoformat(monday))} "
        f"to Sunday {human_date(date.fromisoformat(sunday))} (UTC), counting thread replies but not channel-join "
        "notices?",
        count(combos[(uid, channel, monday)], "messages"),
        [ev(f.files[0], f"users.json: {user.real_name} = {uid}"),
         ev(f.files[0], f"{channel}/{monday}.json .. {channel}/{sunday}.json, messages with user {uid}")],
        "Messages are attributed by user id (users.json gives the real name); day files are UTC dates.",
        {"user": user.real_name, "channel": channel, "from": monday, "to": sunday, "decimals": 0},
        ["join users.json", "per-day files", "filter"], "hard",
    ))  # fmt: skip
    # S2: most reactions of one kind received in #announcements in Q2
    q2 = [m for m in posts if m.channel == "announcements" and m.day >= "2026-04-01"]
    contests = []  # emojis with a clear winner (margin >= 2), the most contested (strongest runner-up) first
    for emoji in ("tada", "rocket", "heart", "+1", "eyes"):
        got: Counter = Counter()
        for m in q2:
            got[m.user] += sum(len(us) for n, us in m.reactions if n == emoji)
        lead, margin = winner(dict(got))
        if margin >= 2:
            contests.append((-(got[lead] - margin), emoji, lead, got))
    assert contests
    _, emoji, lead, got = min(contests, key=lambda c: c[0])
    qs.append(Question(
        "slack", "slack_reaction_leader",
        f"Whose messages in #announcements received the most :{emoji}: reactions between April and June 2026? Count "
        "one reaction per reacting user.",
        text(f.user(lead).real_name, [f.user(lead).name, f.user(lead).display_name]),
        [ev(f.files[1], f"announcements/*.json: reactions named {emoji} on messages, by message author"),
         ev(f.files[1], f"users.json: {lead} = {f.user(lead).real_name}")],
        f"{f.user(lead).real_name}: {got[lead]} :{emoji}: reactions on own messages; the next author has "
        f"{got[lead] - winner(dict(got))[1]:g}.",
        {"channel": "announcements", "emoji": emoji, "from": "2026-04-01", "to": "2026-06-30"},
        ["nested reactions", "join users.json", "argmax"], "hard",
    ))  # fmt: skip
    # S3: thread replies in #help-desk in March
    replies = [m for m in posts if m.channel == "help-desk" and m.is_reply and m.day.startswith("2026-03")]
    qs.append(Question(
        "slack", "slack_thread_replies",
        "How many thread replies were posted in #help-desk in March 2026 (UTC)?",
        count(len(replies), "replies"),
        [ev(f.files[0], "help-desk/2026-03-*.json: messages whose thread_ts differs from their ts")],
        "A reply has thread_ts set to its parent's ts; it is stored in the day file of the reply's own date.",
        {"channel": "help-desk", "month": "2026-03", "decimals": 0}, ["thread structure", "per-day files"], "easy",
    ))  # fmt: skip
    # S4: top poster of a channel over both exports
    chosen4 = None
    for channel in ("design", "random", "help-desk", "general", "engineering"):
        by: Counter = Counter(m.user for m in posts if m.channel == channel)
        lead4, margin = winner(dict(by))
        if margin >= 2:
            chosen4 = (channel, lead4, by)
            break
    assert chosen4 is not None
    channel, lead4, by = chosen4
    qs.append(Question(
        "slack", "slack_top_poster",
        f"Who posted the most messages in #{channel} between January and June 2026, counting thread replies?",
        text(f.user(lead4).real_name, [f.user(lead4).name, f.user(lead4).display_name]),
        [ev(f.files[0], f"{channel}/*.json"), ev(f.files[1], f"{channel}/*.json"),
         ev(f.files[1], f"users.json: {lead4} = {f.user(lead4).real_name}")],
        f"Counted over both quarterly exports: {by[lead4]} messages, next {by.most_common(2)[1][1]}.",
        {"channel": channel, "from": "2026-01-01", "to": "2026-06-30"}, ["two archives", "join users.json", "argmax"],
        "hard",
    ))  # fmt: skip
    # S5: distinct users who @-mentioned someone in Q1
    mentioners: dict[str, set[str]] = defaultdict(set)
    for m in posts:
        if m.day < "2026-04-01":
            for target in re.findall(r"<@(U\w+)>", m.text):
                if target != m.user:
                    mentioners[target].add(m.user or "")
    options5 = sorted(u.id for u in human if len(mentioners[u.id]) >= 3)
    target = f.user(rng.choice(options5))
    qs.append(Question(
        "slack", "slack_distinct_mentioners",
        f"How many different people @-mentioned {target.real_name} in Slack messages posted between January and "
        "March 2026?",
        count(len(mentioners[target.id]), "people"),
        [ev(f.files[0], f"users.json: {target.real_name} = {target.id}"),
         ev(f.files[0], f"*/2026-0[1-3]-*.json: messages whose text contains <@{target.id}>")],
        "Mentions are user ids inside the message text (<@U...>); authors counted once each, the person excluded.",
        {"user": target.real_name, "from": "2026-01-01", "to": "2026-03-31", "decimals": 0},
        ["ids inside text", "join users.json", "distinct count"], "hard",
    ))  # fmt: skip
    return qs


def _slack_users(parsed: dict[str, ParsedSource]) -> dict[str, dict[str, Any]]:
    return {u["id"]: u for u in table_rows(parsed, "users")}


def _slack_id(parsed: dict[str, ParsedSource], real_name: str) -> str:
    (uid,) = {u["id"] for u in _slack_users(parsed).values() if u["real_name"] == real_name}
    return uid


def _slack_posts(parsed: dict[str, ParsedSource]) -> list[dict[str, Any]]:
    return [m for m in table_rows(parsed, "messages") if m["subtype"] is None]


def _rc_slack_week(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    uid = _slack_id(parsed, p["user"])
    return sum(1 for m in _slack_posts(parsed) if m["user"] == uid and m["channel"] == p["channel"]
               and p["from"] <= m["day"] <= p["to"])  # fmt: skip


def _rc_slack_reactions(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> str:
    author = {(m["channel"], m["ts"]): m["user"] for m in _slack_posts(parsed)
              if m["channel"] == p["channel"] and p["from"] <= m["day"] <= p["to"]}  # fmt: skip
    got = Counter(author[(r["channel"], r["ts"])] for r in table_rows(parsed, "reactions")
                  if r["name"] == p["emoji"] and (r["channel"], r["ts"]) in author)  # fmt: skip
    return _slack_users(parsed)[winner(dict(got))[0]]["real_name"]


def _rc_slack_replies(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(1 for m in _slack_posts(parsed) if m["channel"] == p["channel"] and m["day"].startswith(p["month"])
               and m["thread_ts"] and m["thread_ts"] != m["ts"])  # fmt: skip


def _rc_slack_top(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> str:
    by = Counter(m["user"] for m in _slack_posts(parsed) if m["channel"] == p["channel"]
                 and p["from"] <= m["day"] <= p["to"])  # fmt: skip
    return _slack_users(parsed)[winner(dict(by))[0]]["real_name"]


def _rc_slack_mentioners(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    uid = _slack_id(parsed, p["user"])
    return len({m["user"] for m in _slack_posts(parsed) if p["from"] <= m["day"] <= p["to"]
                and f"<@{uid}>" in (m["text"] or "") and m["user"] != uid})  # fmt: skip


# ======================================================================================================= Apple Health
def _health_questions(f: HealthFacts, rng: random.Random) -> list[Question]:
    qs = []
    alex, jordan = f.people["alex"], f.people["jordan"]
    hr = "HKQuantityTypeIdentifierHeartRate"
    runs = [w for w in alex.workouts if w.activity == "HKWorkoutActivityTypeRunning"
            and alex.local(w.start).strftime("%Y-%m") == "2026-04"]  # fmt: skip
    avgs = [next(s.average for s in w.stats if s.type == hr) for w in runs]
    qs.append(Question(
        "health", "health_workout_mean_hr",
        "Across Alex's running workouts that started in April 2026, what was the mean of the workouts' average heart "
        "rates, in bpm, as recorded in the workout statistics?",
        number(sum(avgs) / len(avgs), "bpm", MEASURE_REL_TOL, 2),
        [ev(alex.file, f"Workout workoutActivityType=HKWorkoutActivityTypeRunning, startDate 2026-04 ({len(runs)} "
            "workouts), child WorkoutStatistics type=HKQuantityTypeIdentifierHeartRate @average")],
        f"Unweighted mean of {len(runs)} per-workout averages (local start dates).",
        {"file": alex.file, "activity": "HKWorkoutActivityTypeRunning", "month": "2026-04", "decimals": 2},
        ["nested statistics", "attribute values", "aggregate"], "hard",
    ))  # fmt: skip
    phone_days = Counter(jordan.local(r.start).date().isoformat() for r in jordan.records
                         if r.type.endswith("StepCount") and r.source == jordan.phone)  # fmt: skip
    day = rng.choice(sorted(d for d, n in phone_days.items() if d.startswith("2026-04") and n >= 8))
    steps = [r for r in jordan.records if r.type.endswith("StepCount") and r.source == jordan.phone
             and jordan.local(r.start).date().isoformat() == day]  # fmt: skip
    qs.append(Question(
        "health", "health_source_steps",
        f"How many steps did Jordan's iPhone record on {human_date(date.fromisoformat(day))} (local time), adding up "
        "the step-count samples from that device only?",
        count(sum(int(r.value) for r in steps), "steps"),
        [ev(jordan.file, f"Record type=HKQuantityTypeIdentifierStepCount sourceName='{jordan.phone}' startDate {day} "
            f"({len(steps)} records)")],
        "The Watch records separate step samples for the same hours; only the iPhone source is counted.",
        {"file": jordan.file, "source": jordan.phone, "date": day, "decimals": 0},
        ["attribute filter (source)", "aggregate"], "easy",
    ))  # fmt: skip
    night = date.fromisoformat(rng.choice([f"2026-03-{d:02d}" for d in range(2, 27)]))
    lo = datetime(night.year, night.month, night.day, 18, tzinfo=alex.tz)
    hi = lo + timedelta(hours=18)
    stages = [r for r in alex.records if r.type.endswith("SleepAnalysis") and r.value.split("Asleep")[-1] in
              ("Core", "Deep", "REM") and "Asleep" in r.value and lo <= r.start < hi]  # fmt: skip
    hours = sum((r.end - r.start).total_seconds() for r in stages) / 3600
    qs.append(Question(
        "health", "health_sleep_hours",
        f"How many hours was Alex asleep during the night from {human_date(night)} to "
        f"{human_date(night + timedelta(days=1))}, adding up the core, deep and REM sleep-stage samples?",
        number(hours, "hours", MEASURE_REL_TOL, 2),
        [ev(alex.file, f"Record type=HKCategoryTypeIdentifierSleepAnalysis value AsleepCore/AsleepDeep/AsleepREM, "
            f"startDate {night} 18:00 to {night + timedelta(days=1)} 12:00 ({len(stages)} records)")],
        "Durations endDate - startDate (local times with offsets); in-bed and awake samples are not sleep.",
        {"file": alex.file, "night": night.isoformat(), "decimals": 2}, ["category values", "time arithmetic"], "hard",
    ))  # fmt: skip
    rides = [w for w in jordan.workouts if w.activity == "HKWorkoutActivityTypeCycling"
             and jordan.local(w.start).strftime("%Y-%m") == "2026-05"]  # fmt: skip
    miles = sum(next(s.sum for s in w.stats if s.type.endswith("DistanceCycling")) for w in rides)
    qs.append(Question(
        "health", "health_cycling_distance",
        "What was the total distance of Jordan's cycling workouts that started in May 2026, in miles, according to "
        "the workout statistics?",
        number(miles, "mi", MONEY_REL_TOL, 2),
        [ev(jordan.file, f"Workout type Cycling, startDate 2026-05 ({len(rides)} workouts), WorkoutStatistics "
            "type=HKQuantityTypeIdentifierDistanceCycling @sum (unit mi)")],
        f"Sum over {len(rides)} workouts.",
        {"file": jordan.file, "activity": "HKWorkoutActivityTypeCycling", "month": "2026-05", "decimals": 2},
        ["nested statistics", "aggregate"], "easy",
    ))  # fmt: skip
    met = [s for s in alex.summaries if s.day.strftime("%Y-%m") == "2026-04" and s.exercise >= s.exercise_goal]
    qs.append(Question(
        "health", "health_exercise_goal_days",
        "On how many days in April 2026 did Alex meet the exercise goal, that is, Apple exercise minutes at or above "
        "the exercise goal in the daily activity summary?",
        count(len(met), "days"),
        [ev(alex.file, "ActivitySummary dateComponents 2026-04-*: appleExerciseTime >= appleExerciseTimeGoal")],
        f"{len(met)} of 30 April activity summaries.",
        {"file": alex.file, "month": "2026-04", "decimals": 0}, ["attribute comparison", "count"], "easy",
    ))  # fmt: skip
    return qs


def _workout_starts(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> set[str]:
    return {w["start_date"] for w in table_rows(parsed, "workouts", file=p["file"])
            if w["workout_activity_type"] == p["activity"] and w["start_date"][:7] == p["month"]}  # fmt: skip


def _rc_health_hr(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    ids = _workout_starts(parsed, p)
    avgs = [s["average"] for s in table_rows(parsed, "workout_statistics", file=p["file"])
            if s["workout_start"] in ids and s["type"] == "HKQuantityTypeIdentifierHeartRate"]  # fmt: skip
    return sum(avgs) / len(avgs)


def _rc_health_steps(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(int(r["value"]) for r in table_rows(parsed, "records", file=p["file"])
               if r["type"] == "HKQuantityTypeIdentifierStepCount" and r["source_name"] == p["source"]
               and r["start_date"][:10] == p["date"])  # fmt: skip


def _rc_health_sleep(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    night = date.fromisoformat(p["night"])
    lo, hi = f"{night} 18:00:00", f"{night + timedelta(days=1)} 12:00:00"
    stages = ("HKCategoryValueSleepAnalysisAsleepCore", "HKCategoryValueSleepAnalysisAsleepDeep",
              "HKCategoryValueSleepAnalysisAsleepREM")  # fmt: skip
    secs = sum((_hk(r["end_date"]) - _hk(r["start_date"])).total_seconds()
               for r in table_rows(parsed, "records", file=p["file"])
               if r["value"] in stages and lo <= r["start_date"][:19] < hi)  # fmt: skip
    return secs / 3600


def _rc_health_distance(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    ids = _workout_starts(parsed, p)
    return sum(s["sum"] for s in table_rows(parsed, "workout_statistics", file=p["file"])
               if s["workout_start"] in ids and s["type"] == "HKQuantityTypeIdentifierDistanceCycling")  # fmt: skip


def _rc_health_goal(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(1 for s in table_rows(parsed, "activity_summaries", file=p["file"])
               if s["date_components"][:7] == p["month"] and s["apple_exercise_time"] >= s["apple_exercise_time_goal"])  # fmt: skip


# ============================================================================================================ Parquet
def _parquet_questions(f: ParquetFacts, rng: random.Random) -> list[Question]:
    qs = []
    fares: dict[str, float] = defaultdict(float)
    for t in f.trips:
        fares[f.zone(t.pu).zone] += t.fare
    top, margin = winner(fares)  # the answer of parquet_top_fare_zone, not reused as a parameter here
    feb = [t for t in f.trips if t.pickup.strftime("%Y-%m") == "2026-02"]
    busy = Counter(t.pu for t in feb)
    zone = f.zone(rng.choice(sorted(i for i, n in busy.items() if n >= 150 and f.zone(i).borough != "Airport"
                                    and f.zone(i).zone != top)))
    tips = [t for t in feb if t.pu == zone.location_id and t.payment == 1]
    qs.append(Question(
        "parquet", "parquet_tip_sum",
        f"What was the total tip amount, in USD, of credit-card trips (payment type 1) picked up in the {zone.zone} "
        "zone in February 2026?",
        number(sum(t.tip for t in tips), "USD", MONEY_REL_TOL, 2),
        [ev(f.zones_file, f"LocationID {zone.location_id} = {zone.zone}"),
         ev("yellow_tripdata_2026-02.parquet", f"PULocationID = {zone.location_id}, payment_type = 1 "
            f"({len(tips)} rows), column tip_amount")],
        "Zone name resolved through the zone lookup file; trips by pick-up month.",
        {"zone": zone.zone, "month": "2026-02", "payment_type": 1, "decimals": 2}, ["join lookup file", "filtered sum"],
        "hard",
    ))  # fmt: skip
    jan = [t for t in f.trips if t.pickup.strftime("%Y-%m") == "2026-01"]
    big = [t for t in jan if t.passengers is not None and t.passengers > 4]
    qs.append(Question(
        "parquet", "parquet_large_groups",
        "How many trips picked up in January 2026 carried more than four passengers?",
        count(len(big), "trips"),
        [ev("yellow_tripdata_2026-01.parquet", f"passenger_count > 4 ({len(big)} rows; null passenger counts excluded)")],
        "Rows with a null passenger_count are not counted.",
        {"month": "2026-01", "min_exclusive": 4, "decimals": 0}, ["typed columns with nulls", "count"], "easy",
    ))  # fmt: skip
    airport = next(z for z in f.zones if z.borough == "Airport")
    mar = [t for t in f.trips if t.pickup.strftime("%Y-%m") == "2026-03"]
    east = {z.location_id for z in f.zones if z.borough == "Eastgate"}
    legs = [t for t in mar if t.pu in east and t.do == airport.location_id]
    assert len(legs) >= 10
    qs.append(Question(
        "parquet", "parquet_borough_to_airport",
        f"What was the average trip distance, in miles, of trips from the Eastgate borough to {airport.zone} that "
        "were picked up in March 2026?",
        number(sum(t.distance for t in legs) / len(legs), "miles", MEASURE_REL_TOL, 2),
        [ev(f.zones_file, f"Borough = Eastgate (LocationIDs {sorted(east)}), Zone = {airport.zone} "
            f"(LocationID {airport.location_id})"),
         ev("yellow_tripdata_2026-03.parquet", f"PULocationID in Eastgate, DOLocationID = {airport.location_id} "
            f"({len(legs)} rows), column trip_distance")],
        f"Mean trip_distance of {len(legs)} trips.",
        {"borough": "Eastgate", "zone": airport.zone, "month": "2026-03", "decimals": 2},
        ["join lookup file on both ends", "mean"], "hard",
    ))  # fmt: skip
    assert margin > 0.01 * fares[top]
    qs.append(Question(
        "parquet", "parquet_top_fare_zone",
        "Which pick-up zone had the highest total fare amount over January to March 2026?",
        text(top),
        [ev(f.zones_file, "LocationID -> Zone"), *(ev(fl, "PULocationID, fare_amount (all rows)") for fl in f.files)],
        f"{top}: USD {fares[top]:,.2f}, ahead of the next zone by USD {margin:,.2f}.",
        {"months": ["2026-01", "2026-02", "2026-03"]}, ["three files", "join lookup file", "group and argmax"], "hard",
    ))  # fmt: skip
    day = rng.choice([f"2026-03-{d:02d}" for d in range(2, 29)])
    legs5 = [t for t in f.trips if t.vendor == 2 and t.pickup.date().isoformat() == day and t.dropoff > t.pickup]
    minutes = sum((t.dropoff - t.pickup).total_seconds() for t in legs5) / 60 / len(legs5)
    qs.append(Question(
        "parquet", "parquet_vendor_duration",
        f"What was the average trip duration, in minutes, of VendorID 2 trips picked up on "
        f"{human_date(date.fromisoformat(day))}, excluding records whose drop-off time is not after the pick-up time?",
        number(minutes, "minutes", MEASURE_REL_TOL, 2),
        [ev("yellow_tripdata_2026-03.parquet", f"VendorID = 2, tpep_pickup_datetime on {day} ({len(legs5)} valid rows)")],
        "Duration = tpep_dropoff_datetime - tpep_pickup_datetime.",
        {"vendor": 2, "date": day, "decimals": 2}, ["timestamp columns", "derived duration", "mean"], "hard",
    ))  # fmt: skip
    return qs


def _trip_rows(parsed: dict[str, ParsedSource]) -> list[dict[str, Any]]:
    return table_rows(parsed, has="tpep_pickup_datetime")


def _zones(parsed: dict[str, ParsedSource]) -> list[dict[str, Any]]:
    return table_rows(parsed, has="service_zone")


def _rc_parquet_tips(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    (zid,) = [z["LocationID"] for z in _zones(parsed) if z["Zone"] == p["zone"]]
    return sum(t["tip_amount"] for t in _trip_rows(parsed) if t["PULocationID"] == zid
               and t["payment_type"] == p["payment_type"] and t["tpep_pickup_datetime"][:7] == p["month"])  # fmt: skip


def _rc_parquet_groups(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(1 for t in _trip_rows(parsed) if t["tpep_pickup_datetime"][:7] == p["month"]
               and t["passenger_count"] is not None and t["passenger_count"] > p["min_exclusive"])  # fmt: skip


def _rc_parquet_airport(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    zones = _zones(parsed)
    east = {z["LocationID"] for z in zones if z["Borough"] == p["borough"]}
    (dest,) = [z["LocationID"] for z in zones if z["Zone"] == p["zone"]]
    d = [t["trip_distance"] for t in _trip_rows(parsed) if t["PULocationID"] in east and t["DOLocationID"] == dest
         and t["tpep_pickup_datetime"][:7] == p["month"]]  # fmt: skip
    return sum(d) / len(d)


def _rc_parquet_top(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> str:
    names = {z["LocationID"]: z["Zone"] for z in _zones(parsed)}
    fares: dict[str, float] = defaultdict(float)
    for t in _trip_rows(parsed):
        if t["tpep_pickup_datetime"][:7] in p["months"]:
            fares[names[t["PULocationID"]]] += t["fare_amount"]
    return winner(fares)[0]


def _rc_parquet_duration(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    secs = []
    for t in _trip_rows(parsed):
        if t["VendorID"] == p["vendor"] and t["tpep_pickup_datetime"][:10] == p["date"]:
            delta = (datetime.fromisoformat(t["tpep_dropoff_datetime"])
                     - datetime.fromisoformat(t["tpep_pickup_datetime"])).total_seconds()  # fmt: skip
            if delta > 0:
                secs.append(delta)
    return sum(secs) / 60 / len(secs)


# =============================================================================================================== PPTX
def _pptx_questions(f: PptxFacts, rng: random.Random) -> list[Question]:
    qs = []
    qbr = [d for d in f.decks if d.file.startswith("qbr_")]
    with_table = [(d.file, i) for d in qbr for i, s in enumerate(d.slides, start=1) if s.table is not None]
    qs.append(Question(
        "pptx", "pptx_table_slides",
        "How many slides in the Q1 and Q2 2026 business review decks contain a table?",
        count(len(with_table), "slides"),
        [ev(fl, "slides " + ", ".join(str(i) for g, i in with_table if g == fl) + " (graphicFrame with a:tbl)")
         for fl in (d.file for d in qbr)],
        "Tables are graphic frames holding a:tbl; slides with bullet lists only do not count.",
        {"files": [d.file for d in qbr], "decimals": 0}, ["slide structure", "count"], "easy",
    ))  # fmt: skip
    regions = ["EMEA-North", "EMEA-South"]
    qs.append(Question(
        "pptx", "pptx_region_revenue",
        "According to the regional revenue table of the Q2 2026 business review, what was the combined revenue of the "
        "EMEA-North and EMEA-South regions, in thousands of USD?",
        number(sum(f.revenue["Q2"][r] for r in regions), "USD k", MONEY_REL_TOL, 0),
        [ev("qbr_2026_q2.pptx", "slide 'Regional revenue', table rows EMEA-North and EMEA-South, column "
            "'Revenue (USD k)'")],
        "Sum of two cells of the slide table (the appendix table splits the same totals by country).",
        {"file": "qbr_2026_q2.pptx", "slide": "Regional revenue", "regions": regions, "decimals": 0},
        ["table cells", "sum"], "easy",
    ))  # fmt: skip
    growth = {p: f.mau["Q2"][p] - f.mau["Q1"][p] for p in f.mau["Q1"]}
    lead, margin = winner(growth)
    assert margin >= 3
    qs.append(Question(
        "pptx", "pptx_mau_growth",
        "Which product's monthly active users grew the most between the product metrics tables of the Q1 and Q2 "
        "2026 business reviews?",
        text(lead),
        [ev("qbr_2026_q1.pptx", "slide 'Product metrics', column 'MAU (k)'"),
         ev("qbr_2026_q2.pptx", "slide 'Product metrics', column 'MAU (k)'")],
        f"{lead}: +{growth[lead]:.1f}k MAU, {margin:.1f}k more than the next product.",
        {"files": ["qbr_2026_q1.pptx", "qbr_2026_q2.pptx"], "slide": "Product metrics"},
        ["tables in two files", "join on product", "argmax"], "hard",
    ))  # fmt: skip
    presenter = f.presenters["Hiring plan"]
    qs.append(Question(
        "pptx", "pptx_notes_presenter",
        "According to the speaker notes of the June 2026 all-hands deck, who presents the 'Hiring plan' slide?",
        text(presenter, [presenter.split()[0]]),
        [ev("all_hands_2026-06.pptx", "notes page of the slide titled 'Hiring plan' ('Presenter: ...')")],
        "Every slide's notes name a different presenter; the notes live in separate notesSlide parts.",
        {"file": "all_hands_2026-06.pptx", "slide": "Hiring plan"}, ["notes linked to slides"], "easy",
    ))  # fmt: skip
    at_risk = [m for m in f.milestones if m[4] == "At risk" and "2026-07-01" <= m[3] <= "2026-09-30"]
    assert len(at_risk) >= 2 and any(m[5] != 5 for m in at_risk)
    qs.append(Question(
        "pptx", "pptx_at_risk_q3",
        "In the 2026 product roadmap deck, how many milestones are marked 'At risk' and have a target date in the "
        "third quarter of 2026 (July to September)?",
        count(len(at_risk), "milestones"),
        [ev("product_roadmap_2026.pptx", "milestone tables on slides 3-6, columns 'Target date' and 'Status': "
            + ", ".join(f"{m[0]} (slide {m[5]})" for m in at_risk))],
        "Filtered by the target date, not by the quarter slide a milestone is listed on (a slipped Q2 milestone "
        "now targets July).",
        {"file": "product_roadmap_2026.pptx", "status": "At risk", "from": "2026-07-01", "to": "2026-09-30",
         "decimals": 0}, ["tables across slides", "filter on two columns"], "hard",
    ))  # fmt: skip
    return qs


def _rc_pptx_slides(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return len({(fl, t.origin.split(":")[1]) for fl in p["files"] for t in parsed[fl].tables})


def _rc_pptx_revenue(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    rows = table_rows(parsed, file=p["file"], caption=p["slide"])
    return sum(r["Revenue (USD k)"] for r in rows if r["Region"] in p["regions"])


def _rc_pptx_growth(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> str:
    q1, q2 = ({r["Product"]: r["MAU (k)"] for r in table_rows(parsed, file=fl, caption=p["slide"])}
              for fl in p["files"])  # fmt: skip
    return winner({k: q2[k] - q1[k] for k in q1})[0]


def _rc_pptx_presenter(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> str:
    (note,) = [t.text for t in parsed[p["file"]].texts if t.section == f"{p['slide']} (speaker notes)"]
    m = re.search(r"Presenter: ([^.]+)\.", note)
    assert m is not None
    return m.group(1)


def _rc_pptx_at_risk(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    rows = table_rows(parsed, file=p["file"], has="Status")
    return sum(1 for r in rows if r["Status"] == p["status"] and p["from"] <= r["Target date"] <= p["to"])


# =============================================================================================================== EPUB
def _epub_questions(f: EpubFacts, rng: random.Random) -> list[Question]:
    qs = []
    novel, guide = f.novel, f.guide
    name = "Mira Okonkwo"
    first = next(c for c in novel.chapters if any(name.split()[0] in p for p in c.paragraphs))
    qs.append(Question(
        "epub", "epub_first_mention",
        f"In which chapter of '{novel.title}' by {novel.author} is the character {name} first mentioned? Give the "
        "chapter number.",
        number(first.number, "chapter", 0, 0),
        [ev(novel.file, f"spine document {first.number} ('Chapter {first.number}: {first.title}'), first mention "
            f"of {name}")],
        "Chapters in spine (reading) order; the navigation document is not a chapter.",
        {"file": novel.file, "name": name, "decimals": 0}, ["chapter boundaries (spine order)"], "easy",
    ))  # fmt: skip
    name2 = "Tobias"
    chapters = [c.number for c in novel.chapters if any(name2 in p for p in c.paragraphs)]
    qs.append(Question(
        "epub", "epub_chapters_mentioning",
        f"In how many chapters of '{novel.title}' is Tobias Fenn mentioned, by first or full name?",
        count(len(chapters), "chapters"),
        [ev(novel.file, f"chapters {', '.join(map(str, chapters))} mention {name2}")],
        "Counted per chapter (spine document), not per mention.",
        {"file": novel.file, "name": name2, "decimals": 0}, ["chapter boundaries", "distinct count"], "easy",
    ))  # fmt: skip
    vulnerable = [(row[0], ch.number) for ch in guide.chapters for _, _, rows in ch.tables for row in rows
                  if row[3] == "Vulnerable"]  # fmt: skip
    qs.append(Question(
        "epub", "epub_status_sightings",
        f"According to the species tables in '{guide.title}', what is the total number of 2025 sightings of all "
        "species with conservation status 'Vulnerable'?",
        count(sum(f.sightings[s] for s, _ in vulnerable), "sightings"),
        [ev(guide.file, "species tables, column 'Sightings 2025' where Status = Vulnerable: "
            + ", ".join(f"{s} (chapter {n})" for s, n in vulnerable))],
        f"{len(vulnerable)} species across the family chapters' tables.",
        {"file": guide.file, "status": "Vulnerable", "decimals": 0}, ["tables across chapters", "filtered sum"],
        "hard",
    ))  # fmt: skip
    waders = next(c for c in guide.chapters if c.title == "Waders")
    spans = {row[0]: int(row[2]) for _, _, rows in waders.tables for row in rows}
    widest, margin = winner(spans)
    assert margin >= 3
    qs.append(Question(
        "epub", "epub_widest_species",
        f"Which species in the waders chapter of '{guide.title}' has the largest wingspan?",
        text(widest, [widest.split()[-1]]),
        [ev(guide.file, f"chapter {waders.number} (Waders), table column 'Wingspan (cm)'")],
        f"{widest}: {spans[widest]} cm, {margin} cm more than the next species.",
        {"file": guide.file, "chapter": "Waders"}, ["table within a chapter", "argmax"], "easy",
    ))  # fmt: skip
    words = {c.number: c.word_count for c in novel.chapters}
    longest, margin = winner(words)
    assert margin > 0.1 * words[longest]
    qs.append(Question(
        "epub", "epub_longest_chapter",
        f"Which chapter of '{novel.title}' is the longest by word count? Give the chapter number.",
        number(longest, "chapter", 0, 0),
        [ev(novel.file, f"chapter {longest}: {words[longest]} words of body text; next longest {words[longest] - margin}")],
        "Word counts of the chapters' paragraphs (headings excluded); the margin is over 10 %.",
        {"file": novel.file, "decimals": 0}, ["chapter boundaries", "argmax"], "easy",
    ))  # fmt: skip
    return qs


def _rc_epub_first(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    first = p["name"].split()[0]
    return min(t.page for t in parsed[p["file"]].texts if first in t.text)


def _rc_epub_count(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return len({t.page for t in parsed[p["file"]].texts if p["name"] in t.text})


def _rc_epub_status(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(r["Sightings 2025"] for r in table_rows(parsed, file=p["file"], has="Status") if r["Status"] == p["status"])


def _rc_epub_widest(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> str:
    (chapter,) = [t.page for t in parsed[p["file"]].texts if (t.section or "").endswith(p["chapter"])]
    rows = [r for r in table_rows(parsed, file=p["file"]) if r["_origin"].startswith(f"chapter:{chapter}:")]
    return winner({r["Species"]: r["Wingspan (cm)"] for r in rows})[0]


def _rc_epub_longest(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return int(winner({t.page: len(t.text.split()) for t in parsed[p["file"]].texts})[0])


# ============================================================================================================== IPYNB
_P_VALUE = re.compile(r"p-value = ([0-9.]+)")
_LOG = re.compile(r"run=(\w+) lr=([0-9.e-]+) epoch=(\d+) train_loss=([0-9.]+) val_loss=([0-9.]+)")
_OFFSET = re.compile(r"(S-\d+)\s+rack=(\w)\s+offset=([+-][0-9.]+) mV")


def _ipynb_questions(f: IpynbFacts, rng: random.Random) -> list[Question]:
    qs = []
    qs.append(Question(
        "ipynb", "ipynb_printed_value",
        "What p-value does the checkout A/B test notebook report for its two-proportion z-test?",
        number(f.ab["p_value"], None, MONEY_REL_TOL, 4),
        [ev("checkout_ab_test.ipynb", "stream output of the cell defining two_proportion_z ('z = ..., p-value = ...')")],
        "Printed in a stream output, not in the code.",
        {"file": "checkout_ab_test.ipynb", "decimals": 4}, ["cell outputs"], "easy",
    ))  # fmt: skip
    seg = next(r for r in f.churn if r["segment"] == "Enterprise")
    qs.append(Question(
        "ipynb", "ipynb_table_cell",
        "In the churn-by-segment notebook's summary table, what is the churn rate of the Enterprise segment, in "
        "percent?",
        number(seg["churn_rate_pct"], "%", MONEY_REL_TOL, 2),
        [ev("churn_by_segment.ipynb", "execute_result of the summary cell (text/html DataFrame), row Enterprise, "
            "column churn_rate_pct")],
        "Read from the DataFrame output (text/html and text/plain renderings agree).",
        {"file": "churn_by_segment.ipynb", "segment": "Enterprise", "decimals": 2}, ["table inside an output"], "easy",
    ))  # fmt: skip
    best = min(f.runs, key=lambda r: r["val_loss"])
    second = min((r for r in f.runs if r["run"] != best["run"]), key=lambda r: r["val_loss"])
    assert second["val_loss"] - best["val_loss"] > 0.01
    qs.append(Question(
        "ipynb", "ipynb_log_argmin",
        "In the learning-rate sweep notebook, which learning rate produced the lowest validation loss at any epoch?",
        number(best["lr"], None, 0, 6),
        [ev("lr_sweep.ipynb", f"stream output of the sweep cell, line run={best['run']} epoch={best['epoch']:02d} "
            f"val_loss={best['val_loss']:.4f}")],
        f"Minimum over {len(f.runs)} printed log lines; next best run {second['run']} at {second['val_loss']:.4f}.",
        {"file": "lr_sweep.ipynb", "decimals": 6}, ["records printed inside an output", "argmin"], "hard",
    ))  # fmt: skip
    high = [r for r in f.churn if r["churn_rate_pct"] > 10]
    assert all(abs(r["churn_rate_pct"] - 10) > 0.3 for r in f.churn)
    qs.append(Question(
        "ipynb", "ipynb_table_filter_sum",
        "In the churn-by-segment notebook, how many customers in total are in segments whose churn rate is above "
        "10 %?",
        count(sum(r["n_customers"] for r in high), "customers"),
        [ev("churn_by_segment.ipynb", "summary DataFrame output, column n_customers where churn_rate_pct > 10: "
            + ", ".join(r["segment"] for r in high))],
        f"{len(high)} segments above 10 %.",
        {"file": "churn_by_segment.ipynb", "threshold": 10, "decimals": 0}, ["table inside an output", "filtered sum"],
        "easy",
    ))  # fmt: skip
    means = {}
    for rack in "ABC":
        vals = [s["offset_mv"] for s in f.sensors if s["rack"] == rack]
        if len(vals) >= 3:
            means[rack] = sum(vals) / len(vals)
    rack = max(sorted(means), key=lambda r: abs(means[r]))
    assert abs(means[rack]) >= 0.03
    n = sum(1 for s in f.sensors if s["rack"] == rack)
    qs.append(Question(
        "ipynb", "ipynb_log_mean",
        f"In the thermocouple calibration notebook, what is the mean calibrated offset, in mV, of the sensors in rack "
        f"{rack}?",
        number(means[rack], "mV", MEASURE_REL_TOL, 4),
        [ev("thermocouple_calibration.ipynb", f"stream output of the calibrate cell, lines with rack={rack} ({n} "
            "sensors)")],
        "Mean of the printed offsets; the earlier cell's KeyError output carries no data.",
        {"file": "thermocouple_calibration.ipynb", "rack": rack, "decimals": 4},
        ["records printed inside an output", "filtered mean"], "hard",
    ))  # fmt: skip
    return qs


def _nb_text(parsed: dict[str, ParsedSource], file: str) -> str:
    return "\n".join(t.text for t in parsed[file].texts if (t.section or "").startswith("Out"))


def _rc_nb_pvalue(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    m = _P_VALUE.search(_nb_text(parsed, p["file"]))
    assert m is not None
    return float(m.group(1))


def _rc_nb_cell(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    (row,) = [r for r in table_rows(parsed, file=p["file"], has="segment") if r["segment"] == p["segment"]]
    return row["churn_rate_pct"]


def _rc_nb_best_lr(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    lines = _LOG.findall(_nb_text(parsed, p["file"]))
    return float(min(lines, key=lambda g: float(g[4]))[1])


def _rc_nb_filter_sum(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(r["n_customers"] for r in table_rows(parsed, file=p["file"], has="segment")
               if r["churn_rate_pct"] > p["threshold"])  # fmt: skip


def _rc_nb_rack(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    vals = [float(v) for _, rack, v in _OFFSET.findall(_nb_text(parsed, p["file"])) if rack == p["rack"]]
    return sum(vals) / len(vals)


# ================================================================================================================ EML
def _eml_questions(f: EmlFacts, rng: random.Random) -> list[Question]:
    qs = []
    listed = [m for m in f.messages if m.to == LIST_ADDRESS]

    def month_of(m: Any) -> str:
        return m.date.astimezone(UTC).strftime("%Y-%m")

    april = Counter(m.from_name for m in listed if month_of(m) == "2026-04")
    sender = rng.choice(sorted(n for n, c in april.items() if c >= 3))
    files = sorted({m.file for m in listed if month_of(m) == "2026-04"})
    qs.append(Question(
        "eml", "eml_sender_month_count",
        f"How many messages did {sender} send to the ops-team mailing list in April 2026?",
        count(april[sender], "messages"),
        [ev(fl, f"message/rfc822 parts From {sender}, Date in April 2026") for fl in files],
        "Each digest part is one message; dates compared in UTC (no message is near a month boundary).",
        {"sender": sender, "month": "2026-04", "decimals": 0}, ["messages inside a MIME digest", "header filter"],
        "easy",
    ))  # fmt: skip
    subject = "Incident 2026-03-04: primary DB failover"
    root = next(m for m in f.messages if m.in_reply_to is None and m.subject == f"[ops-team] {subject}")
    by_id = {m.message_id: m for m in f.messages}

    def reaches(m: Any) -> bool:
        while m.in_reply_to:
            if m.in_reply_to == root.message_id:
                return True
            m = by_id[m.in_reply_to]
        return False

    replies = [m for m in f.messages if reaches(m)]
    qs.append(Question(
        "eml", "eml_thread_replies",
        f"How many replies did the ops-team thread '{subject}' receive in total, including follow-ups that arrived in "
        "later digests?",
        count(len(replies), "replies"),
        [ev(root.file, f"root message {root.message_id}")]
        + [ev(fl, f"messages whose In-Reply-To chain leads to {root.message_id}")
           for fl in sorted({m.file for m in replies})],
        "Replies are linked through In-Reply-To chains, across digest files; the root message is not counted.",
        {"subject": subject, "decimals": 0}, ["reply chains across files", "count"], "hard",
    ))  # fmt: skip
    category = "Compute"
    lines = [x for x in f.invoice_lines if x[0] == category]
    qs.append(Question(
        "eml", "eml_invoice_category",
        f"What is the total amount, in USD, of the {category} line items on the CloudNimbus invoice for April 2026?",
        number(sum(x[5] for x in lines), "USD", MONEY_REL_TOL, 2),
        [ev(f.invoice_file, f"text/html part, line-item table rows with Category = {category} ({len(lines)} rows), "
            "column 'Amount (USD)'")],
        "Sum of the category's line items; the invoice total covers all categories.",
        {"file": f.invoice_file, "category": category, "decimals": 2}, ["HTML table in a MIME part", "filtered sum"],
        "easy",
    ))  # fmt: skip
    chosen = None
    for month in ("2026-05", "2026-03"):
        senders = Counter(m.from_name for m in listed if month_of(m) == month)
        lead, margin = winner(dict(senders))
        if margin >= 2:
            chosen = (month, lead, senders)
            break
    assert chosen is not None
    month, lead, senders = chosen
    qs.append(Question(
        "eml", "eml_top_sender",
        f"Who sent the most messages to the ops-team mailing list in {month_name(month)}?",
        text(lead, [lead.split()[0]]),
        [ev(m_file, f"From headers of messages dated {month}") for m_file in sorted({m.file for m in listed
                                                                                   if month_of(m) == month})],
        f"{lead}: {senders[lead]} messages, next {senders.most_common(2)[1][1]}.",
        {"month": month}, ["messages inside a MIME digest", "group and argmax"], "easy",
    ))  # fmt: skip
    weeks = Counter(r[1] for r in f.roster)
    person = rng.choice(sorted(n for n, c in weeks.items() if c >= 2))
    qs.append(Question(
        "eml", "eml_attachment_count",
        f"According to the Q2 2026 on-call roster attached to the ops-team email, for how many weeks is {person} the "
        "primary on-call engineer?",
        count(weeks[person], "weeks"),
        [ev(f.roster_file, "base64 attachment oncall_roster_2026Q2.csv, column primary")],
        f"{len(f.roster)} roster weeks; the CSV attachment is base64-encoded.",
        {"file": f.roster_file, "person": person, "decimals": 0}, ["encoded attachment", "CSV table", "count"], "easy",
    ))  # fmt: skip
    return qs


def _eml_messages(parsed: dict[str, ParsedSource]) -> list[dict[str, Any]]:
    return table_rows(parsed, "messages")


def _rc_eml_sender(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(1 for m in _eml_messages(parsed) if m["from_name"] == p["sender"] and LIST_ADDRESS in (m["to"] or "")
               and _utc(m["date"]).strftime("%Y-%m") == p["month"])  # fmt: skip


def _rc_eml_thread(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    msgs = _eml_messages(parsed)
    parent = {m["message_id"]: m["in_reply_to"] for m in msgs}
    (root,) = [m["message_id"] for m in msgs if not m["in_reply_to"] and m["subject"] == f"[ops-team] {p['subject']}"]
    n = 0
    for cur in parent.values():
        while cur:
            if cur == root:
                n += 1
                break
            cur = parent.get(cur)
    return n


def _rc_eml_invoice(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    return sum(r["Amount (USD)"] for r in table_rows(parsed, file=p["file"], has="Category")
               if r["Category"] == p["category"])  # fmt: skip


def _rc_eml_top(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> str:
    by = Counter(m["from_name"] for m in _eml_messages(parsed) if LIST_ADDRESS in (m["to"] or "")
                 and _utc(m["date"]).strftime("%Y-%m") == p["month"])  # fmt: skip
    return winner(dict(by))[0]


def _rc_eml_roster(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(1 for r in table_rows(parsed, file=p["file"], has="primary") if r["primary"] == p["person"])


# ========================================================================================================= dev formats
def _ics_questions(f: IcsFacts, rng: random.Random) -> list[Question]:
    room = [e for e in f.events if e.location == "Room 4B" and e.start.strftime("%Y-%m") == "2026-03"]
    hours = sum((e.end - e.start).total_seconds() for e in room) / 3600
    dana = [e for e in f.events if "Dana Whitfield" in e.attendees and e.start.strftime("%Y-%m") == "2026-04"]
    return [
        Question("ics", "ics_location_hours",
                 f"In the {f.calendar} calendar (team_calendar.ics), how many hours of events took place in Room 4B "
                 "in March 2026?",
                 number(hours, "hours", MEASURE_REL_TOL, 2),
                 [ev("team_calendar.ics", f"VEVENT with LOCATION:Room 4B and DTSTART in March 2026 ({len(room)} events)")],
                 "Duration = DTEND - DTSTART (both in Europe/Berlin).",
                 {"file": "team_calendar.ics", "location": "Room 4B", "month": "2026-03", "decimals": 2},
                 ["folded content lines", "time arithmetic", "filtered sum"], "hard"),
        Question("ics", "ics_attendee_count",
                 f"How many events in April 2026 in the {f.calendar} calendar (team_calendar.ics) list Dana Whitfield "
                 "as an attendee (not as the organizer)?",
                 count(len(dana), "events"),
                 [ev("team_calendar.ics", "VEVENT ATTENDEE;CN=Dana Whitfield, DTSTART in April 2026")],
                 "ATTENDEE parameters carry the name (CN); ORGANIZER lines are not attendees.",
                 {"file": "team_calendar.ics", "name": "Dana Whitfield", "month": "2026-04", "decimals": 0},
                 ["property parameters", "count"], "easy"),
    ]  # fmt: skip


def _ics_month(e: dict[str, Any]) -> str:
    return ics_datetime(e["dtstart"], e["tzid"]).strftime("%Y-%m")


def _rc_ics_hours(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    rows = [e for e in table_rows(parsed, "events", file=p["file"]) if e["location"] == p["location"]
            and _ics_month(e) == p["month"]]  # fmt: skip
    return sum((ics_datetime(e["dtend"], e["tzid"]) - ics_datetime(e["dtstart"], e["tzid"])).total_seconds()
               for e in rows) / 3600  # fmt: skip


def _rc_ics_attendee(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    april = {e["uid"] for e in table_rows(parsed, "events", file=p["file"]) if _ics_month(e) == p["month"]}
    return len({a["uid"] for a in table_rows(parsed, "attendees", file=p["file"])
                if a["name"] == p["name"] and a["uid"] in april})  # fmt: skip


def _vcf_questions(f: VcfFacts, rng: random.Random) -> list[Question]:
    org = "Lumen Freight"
    vendors = [c for c in f.contacts if c.file == "vendors.vcf" and c.org == org]
    team = [c for c in f.contacts if c.file == "team_contacts.vcf" and c.bday is not None]
    by_month = Counter(c.bday.month for c in team if c.bday is not None)
    month = rng.choice(sorted(m for m, n in by_month.items() if n >= 3))
    born = [c for c in team if c.bday is not None and c.bday.month == month]
    return [
        Question("vcf", "vcf_org_count", f"How many contacts in vendors.vcf work for {org}?",
                 count(len(vendors), "contacts"), [ev("vendors.vcf", f"vCards with ORG:{org}")],
                 "One vCard per contact (vCard 4.0).", {"file": "vendors.vcf", "org": org, "decimals": 0},
                 ["record boundaries", "count"], "easy"),
        Question("vcf", "vcf_birthday_month",
                 f"How many contacts in team_contacts.vcf have their birthday in {calendar.month_name[month]}?",
                 count(len(born), "contacts"), [ev("team_contacts.vcf", f"BDAY properties with month {month:02d}")],
                 "BDAY values are ISO dates.", {"file": "team_contacts.vcf", "month": month, "decimals": 0},
                 ["record boundaries", "date field", "count"], "easy"),
    ]  # fmt: skip


def _rc_vcf_org(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(1 for c in table_rows(parsed, "contacts", file=p["file"]) if c["org"] == p["org"])


def _rc_vcf_bday(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(1 for c in table_rows(parsed, "contacts", file=p["file"]) if c["bday"] and int(c["bday"][5:7]) == p["month"])


def _srt_questions(f: SrtFacts, rng: random.Random) -> list[Question]:
    mara = [c for c in f.cues if c.file == "pilot_episode.srt" and c.text.startswith("MARA:")]
    window = [c for c in f.cues if c.file == "episode_02.srt" and 600_000 <= c.start_ms < 1_200_000]
    secs = sum(c.end_ms - c.start_ms for c in window) / 1000
    return [
        Question("srt", "srt_speaker_cues",
                 "How many subtitle cues in pilot_episode.srt are spoken by MARA (the cue text starts with 'MARA:')?",
                 count(len(mara), "cues"), [ev("pilot_episode.srt", "cues whose first text line starts with MARA:")],
                 "One cue per numbered block.", {"file": "pilot_episode.srt", "speaker": "MARA", "decimals": 0},
                 ["cue boundaries", "count"], "easy"),
        Question("srt", "srt_display_time",
                 "What is the total on-screen time, in seconds, of the subtitle cues in episode_02.srt that start at "
                 "or after 00:10:00 and before 00:20:00?",
                 number(secs, "s", MEASURE_REL_TOL, 3),
                 [ev("episode_02.srt", f"cues starting in [00:10:00,000, 00:20:00,000) ({len(window)} cues)")],
                 "Sum of end - start of each cue.", {"file": "episode_02.srt", "from_s": 600, "to_s": 1200,
                                                      "decimals": 3},
                 ["timing lines", "time arithmetic", "filtered sum"], "hard"),
    ]  # fmt: skip


def _rc_srt_speaker(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(1 for c in table_rows(parsed, "cues", file=p["file"]) if c["text"].startswith(f"{p['speaker']}:"))


def _srt_seconds(stamp: str) -> float:
    hms, ms = stamp.split(",")
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 3600 + m * 60 + s + int(ms) / 1000


def _rc_srt_time(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> float:
    return sum(_srt_seconds(c["end"]) - _srt_seconds(c["start"]) for c in table_rows(parsed, "cues", file=p["file"])
               if p["from_s"] <= _srt_seconds(c["start"]) < p["to_s"])  # fmt: skip


def _bib_questions(f: BibFacts, rng: random.Random) -> list[Question]:
    refs = [e for e in f.entries if e.file == "references.bib"]
    recent = [e for e in refs if e.entry_type == "inproceedings" and e.year >= 2021]
    venues = Counter(e.venue for e in refs if e.entry_type == "inproceedings")
    top, margin = winner(dict(venues))
    assert margin >= 2
    return [
        Question("bib", "bib_type_year_count",
                 "How many @inproceedings entries in references.bib were published in 2021 or later?",
                 count(len(recent), "entries"), [ev("references.bib", "@inproceedings entries with year >= 2021")],
                 "Entry type from the @type, year from the year field.",
                 {"file": "references.bib", "entry_type": "inproceedings", "min_year": 2021, "decimals": 0},
                 ["entry boundaries", "filtered count"], "easy"),
        Question("bib", "bib_top_venue",
                 "Which conference (booktitle) appears most often among the @inproceedings entries of references.bib?",
                 text(top), [ev("references.bib", "booktitle fields of @inproceedings entries")],
                 f"{top}: {venues[top]} entries, next {venues.most_common(2)[1][1]}.",
                 {"file": "references.bib", "entry_type": "inproceedings"}, ["braced field values", "argmax"], "easy"),
    ]  # fmt: skip


def _rc_bib_count(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> int:
    return sum(1 for e in table_rows(parsed, "entries", file=p["file"]) if e["entry_type"] == p["entry_type"]
               and e["year"] >= p["min_year"])  # fmt: skip


def _rc_bib_venue(parsed: dict[str, ParsedSource], p: dict[str, Any]) -> str:
    by = Counter(e["booktitle"] for e in table_rows(parsed, "entries", file=p["file"])
                 if e["entry_type"] == p["entry_type"])  # fmt: skip
    return winner(dict(by))[0]


# ============================================================================================================ registry
QUESTION_BUILDERS: dict[str, Callable[[Any, random.Random], list[Question]]] = {
    "eml": _eml_questions, "gpx": _gpx_questions, "slack": _slack_questions, "health": _health_questions,
    "parquet": _parquet_questions, "pptx": _pptx_questions, "epub": _epub_questions, "ipynb": _ipynb_questions,
    "ics": _ics_questions, "vcf": _vcf_questions, "srt": _srt_questions, "bib": _bib_questions,
}  # fmt: skip
RECOMPUTE: dict[str, Callable[[dict[str, ParsedSource], dict[str, Any]], Any]] = {
    "gpx_distance_on_day": _rc_gpx_distance, "gpx_runs_longer_than": _rc_gpx_runs_longer,
    "gpx_longest_run_date": _rc_gpx_longest, "gpx_hike_mean_hr": _rc_gpx_hr, "gpx_elevation_gain": _rc_gpx_gain,
    "slack_user_channel_week": _rc_slack_week, "slack_reaction_leader": _rc_slack_reactions,
    "slack_thread_replies": _rc_slack_replies, "slack_top_poster": _rc_slack_top,
    "slack_distinct_mentioners": _rc_slack_mentioners,
    "health_workout_mean_hr": _rc_health_hr, "health_source_steps": _rc_health_steps,
    "health_sleep_hours": _rc_health_sleep, "health_cycling_distance": _rc_health_distance,
    "health_exercise_goal_days": _rc_health_goal,
    "parquet_tip_sum": _rc_parquet_tips, "parquet_large_groups": _rc_parquet_groups,
    "parquet_borough_to_airport": _rc_parquet_airport, "parquet_top_fare_zone": _rc_parquet_top,
    "parquet_vendor_duration": _rc_parquet_duration,
    "pptx_table_slides": _rc_pptx_slides, "pptx_region_revenue": _rc_pptx_revenue, "pptx_mau_growth": _rc_pptx_growth,
    "pptx_notes_presenter": _rc_pptx_presenter, "pptx_at_risk_q3": _rc_pptx_at_risk,
    "epub_first_mention": _rc_epub_first, "epub_chapters_mentioning": _rc_epub_count,
    "epub_status_sightings": _rc_epub_status, "epub_widest_species": _rc_epub_widest,
    "epub_longest_chapter": _rc_epub_longest,
    "ipynb_printed_value": _rc_nb_pvalue, "ipynb_table_cell": _rc_nb_cell, "ipynb_log_argmin": _rc_nb_best_lr,
    "ipynb_table_filter_sum": _rc_nb_filter_sum, "ipynb_log_mean": _rc_nb_rack,
    "eml_sender_month_count": _rc_eml_sender, "eml_thread_replies": _rc_eml_thread,
    "eml_invoice_category": _rc_eml_invoice, "eml_top_sender": _rc_eml_top, "eml_attachment_count": _rc_eml_roster,
    "ics_location_hours": _rc_ics_hours, "ics_attendee_count": _rc_ics_attendee,
    "vcf_org_count": _rc_vcf_org, "vcf_birthday_month": _rc_vcf_bday,
    "srt_speaker_cues": _rc_srt_speaker, "srt_display_time": _rc_srt_time,
    "bib_type_year_count": _rc_bib_count, "bib_top_venue": _rc_bib_venue,
}  # fmt: skip
QUESTIONS_PER_FORMAT = {**dict.fromkeys(FORMATS, 5), **dict.fromkeys(DEV_FORMATS, 2)}


def questions_for(fmt: str, facts: Any) -> list[Question]:
    qs = QUESTION_BUILDERS[fmt](facts, random.Random(f"{SEED}:questions:{fmt}"))
    assert len(qs) == QUESTIONS_PER_FORMAT[fmt], (fmt, len(qs))
    return qs


def records(fmt: str, questions: list[Question]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(question records, gold records) of one format; ids `<set prefix>-<fmt>-NN`."""
    prefix = "allformat" if fmt in FORMATS else "devformat"
    qrecs, grecs = [], []
    for i, q in enumerate(questions, start=1):
        qid = f"{prefix}-{fmt}-{i:02d}"
        qrecs.append({"id": qid, "set": set_of(fmt), "corpus": corpus_name(fmt), "question": q.text})
        grecs.append({"id": qid, "template": q.template, "difficulty": q.difficulty, "answer": q.answer,
                      "evidence": q.evidence, "recompute": "reference_parser", "note": q.note, "params": q.params,
                      "format": fmt, "requires": q.requires})  # fmt: skip
    return qrecs, grecs


def to_jsonl(recs: Sequence[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)


def agrees(answer: dict[str, Any], value: Any, params: dict[str, Any]) -> bool:
    """True if a recomputed value matches the gold answer (numbers within half a unit of the gold's last decimal)."""
    if answer["type"] == "number":
        tol = 0.5 * 10 ** -params.get("decimals", 0) + 1e-9
        return abs(float(value) - float(answer["value"])) <= tol
    if answer["type"] == "list":
        return sorted(map(str, value)) == sorted(map(str, answer["value"]))
    return str(value) == str(answer["value"])
