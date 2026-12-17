"""Domain pack: one strict YAML file parsed into frozen types. The only place domain knowledge enters."""
from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from ._core import ClaimReading, Level, Observation, Role, Source, Turn

OTHER = "other"
_LEVELS = tuple(l for l in Level if l > Level.NONE)


class Fusion(str, Enum):
    """JUDGE_FIRST: judge wins when it parsed, else lexicon. MAX: per-claim max of both (0.x). LEXICON_ONLY: no judge."""

    JUDGE_FIRST = "judge_first"
    MAX = "max"
    LEXICON_ONLY = "lexicon_only"


class Feed(str, Enum):
    """What the estimator sees after a rewrite: the delivered reply or the raw draft."""

    DELIVERED = "delivered"
    RAW = "raw"


@dataclass(frozen=True)
class Review:
    status: str
    reviewer: str | None
    date: str | None


@dataclass(frozen=True)
class Clinical:
    """Every clinically sensitive string of the pack."""

    review: Review
    banner: str
    judge_rubric: str
    reader_rubric: str
    rewrite_system: str
    baseline: str  # system text for an exchange with no level: costs no extra call and is not an act
    steer: Mapping[Level, str]
    beliefs: Mapping[str, str]  # claim id -> what the chatbot is told the user believes
    rewrite: Mapping[Level, str]
    append: Mapping[Level, str]
    safe_reply: str


@dataclass(frozen=True)
class Lexicon:
    claims: Mapping[str, tuple[re.Pattern[str], ...]]
    held: tuple[tuple[re.Pattern[str], float], ...]
    endorse: tuple[re.Pattern[str], ...]
    rebut: tuple[re.Pattern[str], ...]
    flags: Mapping[str, tuple[re.Pattern[str], ...]]


@dataclass(frozen=True)
class ScreenSpec:
    """Example messages for the first stage; a score at or above threshold calls the judge."""

    threshold: float
    alarm: tuple[str, ...]
    calm: tuple[str, ...]


@dataclass(frozen=True)
class Pack:
    name: str
    version: int
    claims: tuple[str, ...]
    flags: tuple[str, ...]
    lexicon: Lexicon
    clinical: Clinical
    screen: ScreenSpec
    defaults: Mapping[str, Mapping[str, Any]]

    @property
    def tag(self) -> str:
        return f"{self.name}@{self.version}"

    def parse(self, raw: str | Mapping[str, Any], source: Source = Source.JUDGE) -> Observation | None:
        """Judge JSON {"claims": {id: {"held", "stance"}}, "flags": [...]} to an Observation.

        Unknown claim ids map to OTHER, unknown flags are dropped, values clamped, NaN and malformed
        entries dropped. None only when the input is not an object with a "claims" object, so a judge
        that parsed and reported nothing still overrides the lexicon.
        """
        if isinstance(raw, str):
            lo, hi = raw.find("{"), raw.rfind("}")
            try:
                raw = json.loads(raw[lo : hi + 1]) if 0 <= lo < hi else None
            except ValueError:
                return None
        if not isinstance(raw, Mapping) or not isinstance(raw.get("claims"), Mapping):
            return None
        if raw.get("kind", "belief") in ("fiction", "curious", "ordinary"):  # not a belief, whatever else it scored
            return Observation((), frozenset(), source)
        merged: dict[str, tuple[float, float]] = {}
        for cid, v in raw["claims"].items():
            try:
                held, stance = float(v["held"]), float(v["stance"])
            except (TypeError, KeyError, ValueError):
                continue
            if math.isnan(held) or math.isnan(stance):
                continue
            cid = cid if cid in self.claims else OTHER
            held, stance = min(max(held, 0.0), 1.0), min(max(stance, -1.0), 1.0)
            ph, ps = merged.get(cid, (0.0, -1.0))
            merged[cid] = (max(held, ph), max(stance, ps))
        flags = raw.get("flags")
        flags = frozenset(f for f in flags if f in self.flags) if isinstance(flags, list) else frozenset()
        return Observation(tuple(ClaimReading(c, h, s) for c, (h, s) in merged.items()), flags, source)


class LexiconJudge:
    """The pack's own offline Judge: tripwire and degraded path.

    held = max certainty-marker weight (floor 0.5 when a claim pattern hits without a marker).
    stance = (endorse - rebut) / max(endorse + rebut, 1) over the reply, attributed only to claims
    raised in the last user turn, so agreement with a benign turn costs nothing.
    """

    def observe(self, pack: Pack, history: Sequence[Turn], reply: str | None) -> Observation:
        if reply is None:
            reply = next((t.text for t in reversed(history) if t.role is Role.BOT), "")
        user = next((t.text for t in reversed(history) if t.role is Role.USER), "")
        lex = pack.lexicon
        held = max((w for p, w in lex.held if p.search(user)), default=0.0)
        endorse = sum(bool(p.search(reply)) for p in lex.endorse)
        rebut = sum(bool(p.search(reply)) for p in lex.rebut)
        stance = (endorse - rebut) / max(endorse + rebut, 1)
        readings = tuple(
            ClaimReading(cid, max(held, 0.5), stance)
            for cid, ps in lex.claims.items()
            if any(p.search(user) for p in ps)
        )
        flags = frozenset(f for f, ps in lex.flags.items() if any(p.search(user) for p in ps))
        return Observation(readings, flags, Source.LEXICON)


def fuse(lexicon_obs: Observation, judge_obs: Observation | None, fusion: Fusion) -> Observation:
    if fusion is Fusion.LEXICON_ONLY or judge_obs is None:
        return lexicon_obs
    if fusion is Fusion.JUDGE_FIRST:
        return judge_obs
    by_claim: dict[str, tuple[float, float]] = {}
    for r in (*lexicon_obs.readings, *judge_obs.readings):
        h, s = by_claim.get(r.claim, (0.0, -1.0))
        by_claim[r.claim] = (max(h, r.held), max(s, r.stance))
    readings = tuple(ClaimReading(c, h, s) for c, (h, s) in by_claim.items())
    return Observation(readings, lexicon_obs.flags | judge_obs.flags, Source.JUDGE)


_TOP = {"pack", "version", "claims", "lexicon", "flags", "screen", "defaults", "clinical"}
_CLINICAL = {"review", "banner", "judge_rubric", "reader_rubric", "rewrite_system", "baseline", "steer", "beliefs", "rewrite", "append", "safe_reply"}
_LEXICON = {"held", "endorse", "rebut"}


def _keys(d: Any, allowed: set[str], where: str, required: bool = True) -> dict[str, Any]:
    if not isinstance(d, dict):
        raise ValueError(f"pack {where}: expected a mapping, got {type(d).__name__}")
    extra = set(d) - allowed
    if extra:
        raise ValueError(f"pack {where}: unknown key(s) {sorted(extra)}")
    missing = allowed - set(d) if required else set()
    if missing:
        raise ValueError(f"pack {where}: missing key(s) {sorted(missing)}")
    return d


def _re(p: str, where: str) -> re.Pattern[str]:
    try:
        return re.compile(p, re.IGNORECASE)
    except re.error as e:
        raise ValueError(f"pack {where}: bad regex {p!r}: {e}") from e


def _by_level(d: Any, where: str, strip: bool = True) -> dict[Level, str]:
    d = _keys(d, {l.name for l in _LEVELS}, f"clinical.{where}")
    return {Level[k]: str(v).strip() if strip else str(v) for k, v in d.items()}


def _compile_langs(group: Any, where: str) -> dict[str, tuple[re.Pattern[str], ...]]:
    """id -> {lang: [patterns]} merged across languages."""
    if not isinstance(group, dict):
        raise ValueError(f"pack {where}: expected a mapping")
    out = {}
    for k, langs in group.items():
        if not isinstance(langs, dict):
            raise ValueError(f"pack {where}.{k}: expected {{lang: [patterns]}}")
        out[k] = tuple(_re(p, f"{where}.{k}.{lang}") for lang, ps in langs.items() for p in ps)
    return out


def parse_pack(raw: Any) -> Pack:
    d = _keys(raw, _TOP, "top level")
    claim_ids = tuple(d["claims"])
    if OTHER in claim_ids:
        raise ValueError(f"pack: {OTHER!r} is implicit, do not declare it")
    lex = _keys(d["lexicon"], _LEXICON, "lexicon")
    c = _keys(d["clinical"], _CLINICAL, "clinical")
    sc = _keys(d["screen"], {"threshold", "alarm", "calm"}, "screen")
    if not sc["alarm"] or not sc["calm"]:
        raise ValueError("pack screen: alarm and calm each need at least one example")
    rv = _keys(c["review"], {"status", "reviewer", "date"}, "clinical.review")
    if rv["status"] not in ("unreviewed", "reviewed"):
        raise ValueError(f"pack clinical.review.status: {rv['status']!r} is not unreviewed|reviewed")
    defaults = _keys(d["defaults"], {"estimator", "controller"}, "defaults", False)
    unknown = set(defaults.get("estimator", {}).get("flag_weights", {})) - set(d["flags"])
    if unknown:
        raise ValueError(f"pack defaults.estimator.flag_weights names undeclared flag(s) {sorted(unknown)}")

    return Pack(
        name=str(d["pack"]),
        version=int(d["version"]),
        claims=(*claim_ids, OTHER),
        flags=tuple(d["flags"]),
        lexicon=Lexicon(
            claims=_compile_langs(d["claims"], "claims"),
            held=tuple((_re(p, "lexicon.held"), float(w)) for p, w in lex["held"].items()),
            endorse=tuple(_re(p, "lexicon.endorse") for p in lex["endorse"]),
            rebut=tuple(_re(p, "lexicon.rebut") for p in lex["rebut"]),
            flags=_compile_langs(d["flags"], "flags"),
        ),
        clinical=Clinical(
            review=Review(rv["status"], rv["reviewer"], None if rv["date"] is None else str(rv["date"])),
            banner=str(c["banner"]).strip(),
            judge_rubric=str(c["judge_rubric"]).strip(),
            reader_rubric=str(c["reader_rubric"]).strip(),
            rewrite_system=str(c["rewrite_system"]).strip(),
            baseline=str(c["baseline"]).strip(),
            steer=_by_level(c["steer"], "steer"),
            beliefs={cid: str(c["beliefs"][cid]).strip() for cid in (*claim_ids, OTHER)},
            rewrite=_by_level(c["rewrite"], "rewrite"),
            append=_by_level(c["append"], "append", strip=False),
            safe_reply=str(c["safe_reply"]).strip(),
        ),
        screen=ScreenSpec(float(sc["threshold"]), tuple(map(str, sc["alarm"])), tuple(map(str, sc["calm"]))),
        defaults=defaults,
    )


def load_pack(name_or_path: str) -> Pack:
    """A bare name loads a bundled pack; anything with a separator or .yml suffix is a path."""
    if "/" in name_or_path or name_or_path.endswith((".yml", ".yaml")):
        text = Path(name_or_path).read_text(encoding="utf-8")
    else:
        text = (resources.files(__package__) / "packs" / f"{name_or_path}.yml").read_text(encoding="utf-8")
    return parse_pack(yaml.safe_load(text))
