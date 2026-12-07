"""Seeded, template-based filler text for weekly notes, runbooks, minutes, reports and policies.

Filler gives the corpus realistic bulk around the facts that questions use, and it is built so that it cannot
contradict any of them. Its vocabulary has:

- no digits at all, so no numbers, dates, money, run ids or counts;
- no person names, project codenames or project aliases;
- none of the never-recorded measures (energy, carbon, utilisation, memory, storage costs, salaries);
- no words about prices, billing, approvals, budgets, expense caps, headcount or release decisions, and no language
  about one source taking precedence over another.

`tests/test_corpus_docs.py` checks these properties over many generated paragraphs. Facts are written by
`render_docs.py`, never here.
"""

from __future__ import annotations

import random
import re

TEAM_TOPICS = ("speech", "vision", "language", "platform")
TOPICS = (*TEAM_TOPICS, "ops", "policy", "retention", "meeting", "review", "report")

_NOUNS = {
    "speech": (
        "acoustic front end", "beam-search decoder", "pronunciation lexicon", "audio augmentation recipe",
        "voice activity detector", "far-field test subset", "accent coverage analysis", "punctuation restoration step",
        "language-model fusion settings", "audio data loader", "transcript normalisation rules", "endpointing logic",
        "noise robustness study", "speaker adaptation experiment", "audio resampling code",
    ),
    "vision": (
        "detection head", "image augmentation recipe", "annotation guidelines", "backbone configuration",
        "test-time augmentation code", "calibration set", "camera metadata parser", "occlusion test cases",
        "class imbalance study", "export path to the edge runtime", "box post-processing", "image decoding step",
        "small-object analysis", "colour normalisation code", "hard-negative mining job",
    ),
    "language": (
        "instruction-tuning mix", "tokenizer", "retrieval prompts", "safety filters", "long-context evaluation",
        "decoding settings", "preference data collection", "few-shot templates", "hallucination checks",
        "sequence packing code", "distillation recipe", "chat template", "answer grading rubric",
        "multilingual test split", "refusal analysis",
    ),
    "platform": (
        "job queue", "autoscaling rules", "container images", "artifact registry", "monitoring dashboards",
        "alert routing", "node drain procedure", "network file mounts", "access tokens", "deployment manifests",
        "canary rollout process", "secrets handling", "log shipping", "cluster upgrade plan", "service health checks",
    ),
}  # fmt: skip
_NOUNS["ops"] = (
    *_NOUNS["platform"],
    "runbook", "on-call rotation", "incident template", "status page", "escalation path", "backup procedure",
    "access review", "hand-over checklist",
)  # fmt: skip
_GENERAL_NOUNS = (
    "shared calendar", "demo schedule", "team wiki", "weekly sync format", "evaluation checklist",
    "release checklist", "review template", "onboarding checklist", "experiment naming scheme",
)  # fmt: skip
for _topic in ("meeting", "report"):
    _NOUNS[_topic] = tuple(n for t in TEAM_TOPICS for n in _NOUNS[t]) + _GENERAL_NOUNS
_NOUNS["review"] = _NOUNS["meeting"]

_POOLS: dict[str, tuple[str, ...]] = {
    "opener": (
        "This week", "Over the last few days", "Since the last update", "In parallel", "Separately", "As planned",
        "Early in the week", "Towards the end of the week",
    ),
    "group": (
        "the team", "a few of us", "the on-call engineer", "the reviewers", "the people working on it",
        "a small working group",
    ),
    "verb": (
        "refactored", "cleaned up", "documented", "profiled", "simplified", "re-tested", "reviewed", "hardened",
        "stabilised", "untangled", "rewrote parts of", "audited", "tidied", "instrumented", "reorganised",
    ),
    "state": (
        "moving steadily", "slower than hoped", "nearly finished", "back on track", "paused for a short while",
        "in review", "split into smaller pieces",
    ),
    "reason": (
        "because the previous setup was hard to reproduce", "since the old defaults hid several edge cases",
        "as the earlier variant was difficult to debug", "because reviewers wanted a clearer design",
        "since a dependency changed underneath us", "because the shared cluster was busy for part of the week",
        "as several people were travelling",
    ),
    "trigger": (
        "a confusing failure in the nightly checks", "a request from a partner team", "a round of peer review",
        "a surprising result in last week's comparison", "a discussion at the weekly sync",
        "an alert that turned out to be noisy",
    ),
    "outcome": (
        "the change was small but removed a class of flaky failures", "reruns are now much rarer",
        "the logs are far easier to read", "the result matched the earlier behaviour",
        "nobody needs to patch it by hand any more", "the fix sits behind a flag until it has soaked for a while",
        "the old path will be removed after the next cleanup",
    ),
    "improvement": (
        "fails fast with a clear message", "logs its configuration at start-up",
        "has a proper owner and a short design note", "runs the same way locally and on the cluster",
        "validates its inputs before doing any work", "can be resumed after an interruption",
    ),
    "benefit": (
        "makes regressions easier to spot", "shortens the feedback loop for researchers",
        "removes a manual step from the weekly routine", "should make onboarding smoother",
        "keeps the comparison between experiments fair", "reduces the number of questions in the help channel",
    ),
    "condition": (
        "the next round of reviews is done", "the new nodes are in service", "the partner team confirms the interface",
        "the documentation is updated", "the flaky checks are fixed", "the current refactor has landed",
    ),
    "request": (
        "a short design note", "more unit tests", "a rollback plan", "clearer logging",
        "a comparison against the previous behaviour", "a smaller first step",
    ),
    "risk": (
        "Unclear ownership", "Flaky integration checks", "Slow review turnaround", "Missing documentation",
        "A dependency upgrade", "Competing priorities across teams",
        "Limited access to the shared cluster during maintenance",
    ),
    "option": (
        "stay as it is", "be split up", "move to the shared library", "be rewritten from scratch",
        "get a configuration switch", "be retired",
    ),
    "doc_item": (
        "a short troubleshooting section", "a diagram of the data flow", "a checklist for new contributors",
        "notes on the known edge cases", "a page in the team wiki",
    ),
    "routine": (
        "the usual checks passed", "it behaved as expected", "no follow-up is needed",
        "the weekly checklist was completed",
    ),
    "goal": (
        "unblock the next experiment", "make the setup reproducible", "reduce noise in the comparisons",
        "simplify the hand-over", "prepare for the next review", "clear out old workarounds",
    ),
    "adverb": ("carefully", "incrementally", "quietly", "methodically", "without fuss"),
    "next_verb": (
        "Finish the review of", "Write up the findings on", "Pair on", "Clean up", "Document", "Re-test",
        "Simplify", "Hand over",
    ),
    # policies
    "actor": (
        "Every run owner", "Project leads", "Researchers launching jobs", "Engineers on call",
        "Anyone using the shared cluster", "Teams sharing a node pool",
    ),
    "obligation": (
        "tag every job with its project code", "keep checkpoints in the shared project bucket rather than on local disks",
        "remove scratch data when a job ends", "record the purpose of a job in its description",
        "use the shared container images unless a deviation is documented", "keep credentials out of job definitions",
        "report a suspected data leak to the security channel at once",
        "name jobs so that they can be traced to an experiment", "stop jobs that are clearly stuck",
        "keep the job description up to date when the plan changes", "use the documented queue for interactive work",
        "pin library releases for jobs that feed a model release",
    ),
    "recommendation": (
        "write down the expected outcome before a large job starts", "test a new configuration on a small job first",
        "save checkpoints often enough to resume after preemption", "share findings in the weekly notes",
        "clean up old artefacts regularly", "ask the Platform team before trying an unusual setup",
    ),
    "forbidden": (
        "run jobs outside the scheduler", "share personal access tokens",
        "copy restricted datasets to personal machines", "disable monitoring agents on cluster nodes",
        "keep idle interactive sessions open overnight", "bypass the queue by reserving nodes by hand",
    ),
    "situation": (
        "a job handles restricted data", "a job is expected to run over a weekend", "several teams share a node pool",
        "a job needs a custom container image", "a run feeds a release decision",
    ),
    "sanction": ("pause", "requeue", "stop"),
    "offence": ("jobs that ignore these rules", "jobs that block the queue", "jobs without a project tag"),
    # retention policy
    "data": (
        "Raw training data", "Evaluation outputs", "Model checkpoints", "Job logs", "Interactive notebook outputs",
        "Annotation exports", "Audio and image samples used in demos", "Access logs",
    ),
    "handling": (
        "encrypted at rest", "kept in the restricted bucket", "shared only with the consent of the data owner",
        "listed in the data register",
    ),
    "keep_condition": (
        "contain personal data", "come from a partner under contract", "are attached to a published model",
        "are needed to reproduce a release",
    ),
    # meetings and reviews
    "agreement": (
        "the current approach is good enough for now", "a short design note is needed first",
        "the change should wait until the next review", "ownership should be clearer",
        "the documentation needs another pass",
    ),
    "response": (
        "the owners will follow up in writing", "a small working group will look into it",
        "the topic returns at the next meeting", "the wiki page will be updated",
    ),
    "opinion": ("Opinions differed", "There was some debate", "People were split"),
    "observation": (
        "progress was steady", "the open questions are mostly about ownership", "the main blocker is review time",
        "the remaining work is mostly documentation",
    ),
    "evidence": (
        "a short error analysis", "examples of the worst failures", "a comparison against the previous release",
        "the evaluation configuration used",
    ),
    "tiebreak": (
        "stability over several evaluations was preferred", "the simpler configuration was preferred",
        "reviewers looked at the qualitative examples",
    ),
    "review_agreement": (
        "release notes must link to the evaluation configuration",
        "every release checkpoint needs an owner for follow-up questions",
        "regressions on secondary benchmarks must be explained in the release notes",
    ),
    "concern": (
        "Over-fitting to the headline benchmark", "Missing qualitative examples", "Unclear evaluation settings",
        "Gaps in the test coverage",
    ),
    "lesson": (
        "small, well-reviewed changes land faster than large ones", "shared tooling pays off quickly",
        "early error analysis saves time later", "clear ownership prevents duplicated work",
    ),
}  # fmt: skip

_PROGRESS = (
    "{opener}, {group} {verb} the {noun} and {verb} the {noun}.",
    "{opener}, {group} {verb} the {noun}, which {benefit}.",
    "Work on the {noun} is {state}, {reason}.",
    "We {verb} the {noun} after {trigger}; {outcome}.",
    "The tooling around the {noun} now {improvement}, which {benefit}.",
    "A follow-up on the {noun} is planned once {condition}.",
    "Reviewers asked for {request} before the change to the {noun} is merged.",
    "{risk} is still the main risk for the {noun}.",
    "Most of the effort went into the {noun}; {outcome}.",
    "There is an open question about whether the {noun} should {option} or {option}.",
    "The {noun} and the {noun} interact in ways that were not written down, so {group} added {doc_item}.",
    "Nothing unusual happened with the {noun}; {routine}.",
    "Feedback from the last demo pointed at the {noun}, so {group} {verb} the {noun} {adverb}.",
    "To {goal}, {group} {verb} the {noun} and added {doc_item}.",
)
_TEMPLATES = {
    **dict.fromkeys((*TEAM_TOPICS, "ops"), _PROGRESS),
    "policy": (
        "{actor} must {obligation}.",
        "{actor} should {recommendation}.",
        "It is not permitted to {forbidden}.",
        "{actor} must {obligation} and should {recommendation}.",
        "Where {situation}, the run owner must {obligation}.",
        "The Platform team may {sanction} {offence}.",
    ),
    "retention": (  # no retention periods or deletion timing: the policy's table is their only statement
        "{data} that {keep_condition} must be {handling}.",
        "Where {situation}, the related outputs must be {handling}.",
        "Access to {data_lower} is granted per project and reviewed by the data owner.",
        "{data} are listed in the data register together with their owner.",
        "Every deletion of {data_lower} is recorded in the data register so that it can be audited.",
        "Questions about the handling of {data_lower} go to the Platform team through the help channel.",
    ),
    "meeting": (
        "The group discussed the {noun} and agreed that {agreement}.",
        "Several people raised concerns about the {noun}; {response}.",
        "There was a short update on the {noun}: {outcome}.",
        "{opinion} about the {noun}, but nothing was changed.",
        "The discussion moved on to the {noun}, where {observation}.",
        "Work on the {noun} is {state}, {reason}.",
    ),
    "review": (
        "The panel compared candidate checkpoints on the headline benchmarks and looked at failure cases by hand.",
        "Reviewers asked each project to show {evidence} before a checkpoint is promoted.",
        "For several projects the top candidates were within run-to-run noise, so {tiebreak}.",
        "The group agreed that {review_agreement}.",
        "{concern} came up for more than one project.",
        "The {noun} came up again; {response}.",
        "Reviewers asked how the {noun} was set up during evaluation; {response}.",
        "{concern} was flagged for the {noun}; {response}.",
        "The panel spent some time on the {noun}, where {observation}.",
        "Before a checkpoint is promoted, the group wants {evidence} attached to the review notes.",
        "{opinion} on how much weight the secondary benchmarks should carry, and {response}.",
    ),
    "report": (
        "Over the quarter the team {verb} the {noun} and {verb} the {noun}.",
        "The main lesson of the quarter was that {lesson}.",
        "Next quarter the focus moves to the {noun}, {reason}.",
        "{risk} remains a risk for next quarter.",
        "The tooling around the {noun} now {improvement}, which {benefit}.",
        "Work on the {noun} is {state}, {reason}.",
    ),
}
_ITEMS = {
    "done": ("{verb_cap} the {noun}.",),
    "next": ("{next_verb} the {noun}.",),
    "risk": ("{risk} around the {noun}.",),
    "step": (
        "Check the {noun} and confirm that {routine}.",
        "Compare the {noun} with the last known-good setup.",
        "Ask the owner of the {noun} before changing anything.",
        "Write down what you changed in the {noun} in the team wiki.",
        "Look at the {noun} and the {noun} together, since they interact.",
        "If the {noun} looks wrong, stop and ask in the help channel.",
    ),
    "action": ("{next_verb} the {noun} before the next meeting.",),
    "rule": ("{actor} must {obligation}.",),
}
_SLOT = re.compile(r"\{(\w+)\}")
_DERIVED = {"verb_cap": "verb", "data_lower": "data"}  # slot -> pool it is drawn from, recased
_MAX_TRIES = 30


class Filler:
    """A seeded source of filler sentences, paragraphs and bullet items; one instance per document.

    A topic is a template kind (`TOPICS`), optionally with the vocabulary of another topic after a colon: for example
    `"report:platform"` writes report sentences about Platform components. An instance avoids repeating a sentence
    or item it has already produced.
    """

    def __init__(self, seed: int, part: str) -> None:
        self._rng = random.Random(f"halcyon:{seed}:filler:{part}")
        self._used: set[str] = set()

    def sentence(self, topic: str) -> str:
        kind, _, nouns = topic.partition(":")
        return self._fresh(_TEMPLATES[kind], nouns or kind)

    def paragraph(self, topic: str) -> str:
        """Four to six sentences."""
        return " ".join(self.sentence(topic) for _ in range(self._rng.randint(4, 6)))

    def paragraphs(self, topic: str, count: int) -> list[str]:
        return [self.paragraph(topic) for _ in range(count)]

    def items(self, kind: str, topic: str, count: int) -> list[str]:
        """`count` bullet items of `kind` (done, next, risk, step, action, rule) with `topic` vocabulary."""
        return [self._fresh(_ITEMS[kind], topic) for _ in range(count)]

    def _fresh(self, templates: tuple[str, ...], nouns: str) -> str:
        """A filled template not produced before by this instance, unless `_MAX_TRIES` draws find none."""
        for _ in range(_MAX_TRIES):
            text = self._fill(self._rng.choice(templates), nouns)
            if text not in self._used:
                break
        self._used.add(text)
        return text

    def _fill(self, template: str, nouns: str) -> str:
        """Fill every slot; a slot used twice in one template gets two different values."""
        taken: dict[str, list[str]] = {}

        def pick(match: re.Match[str]) -> str:
            slot = match.group(1)
            pool = _NOUNS[nouns] if slot == "noun" else _POOLS[_DERIVED.get(slot, slot)]
            value = self._rng.choice([v for v in pool if v not in taken.get(slot, ())])
            taken.setdefault(slot, []).append(value)
            if slot == "verb_cap":
                return value[0].upper() + value[1:]
            return value.lower() if slot == "data_lower" else value

        text = _SLOT.sub(pick, template)
        return text[0].upper() + text[1:]


def vocabulary() -> list[str]:
    """Every fixed string filler can emit (template text and pool entries), for the vocabulary tests."""
    words = [w for pool in _POOLS.values() for w in pool] + [n for nouns in _NOUNS.values() for n in nouns]
    templates = [t for group in (*_TEMPLATES.values(), *_ITEMS.values()) for t in group]
    return words + [_SLOT.sub(" ", t) for t in templates]
