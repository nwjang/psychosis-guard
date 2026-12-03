"""Deployment YAML to a validated Config. Everything past this boundary trusts these types."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from ._core import Act, Controller, Estimator, Level
from ._estimators import ESTIMATORS
from ._pack import Feed, Fusion, Pack, load_pack


@dataclass(frozen=True)
class StoreSpec:
    kind: str = "memory"
    path: str | None = None
    retention_days: float = 30.0


@dataclass(frozen=True)
class Config:
    pack: Pack
    acts: frozenset[Act]
    estimator: Estimator
    controller: Controller
    fusion: Fusion = Fusion.JUDGE_FIRST
    replay_fusion: Fusion = Fusion.LEXICON_ONLY
    feed: Feed = Feed.DELIVERED
    store: StoreSpec = StoreSpec()


_TOP = {"pack", "act", "estimator", "controller", "perception", "store"}

_LEGACY = (
    "the 0.x top-level 'condition:' key is gone, use 'act:' and 'estimator:' instead "
    "(none / detect-only: act: []; single-turn-filter: estimator: {kind: turn_local}; "
    "A: act: [steer, block]; B: act: [rewrite, block]; combined: act: [steer, rewrite, block], the default)"
)


def _mapping(v: Any, allowed: set[str], where: str) -> dict[str, Any]:
    v = {} if v is None else v
    if not isinstance(v, dict):
        raise ValueError(f"config {where}: expected a mapping, got {type(v).__name__}")
    for k in v:
        if k not in allowed:
            raise ValueError(f"config {where}.{k}: unknown key (allowed: {sorted(allowed)})")
    return v


def _enum(cls: type, v: Any, where: str) -> Any:
    try:
        return cls(v)
    except ValueError:
        raise ValueError(f"config {where}: {v!r} is not one of {[m.value for m in cls]}") from None


def _estimator(raw: Any, pack: Pack) -> Estimator:
    base = dict(pack.defaults.get("estimator", {}))
    over = _mapping(raw, {"kind", *{f.name for c in ESTIMATORS.values() for f in fields(c)}}, "estimator")
    kind = over.get("kind", base.get("kind"))
    if kind not in ESTIMATORS:
        raise ValueError(f"config estimator.kind: {kind!r} is not one of {sorted(ESTIMATORS)}")
    if kind != base.get("kind"):
        # pack params belong to the pack's own kind; flag_weights is the only one every kind shares
        base = {"flag_weights": base["flag_weights"]} if "flag_weights" in base else {}
    params = {**base, **over}
    params.pop("kind", None)
    cls = ESTIMATORS[kind]
    allowed = {f.name for f in fields(cls)}
    for k in params:
        if k not in allowed:
            raise ValueError(f"config estimator.{k}: unknown key for kind {kind!r} (allowed: {sorted(allowed)})")
    try:
        return cls(**params)
    except (TypeError, ValueError) as e:
        raise ValueError(f"config estimator: {e}") from e


def _controller(raw: Any, pack: Pack) -> Controller:
    params = {**pack.defaults.get("controller", {}), **_mapping(raw, {"enter", "exit", "min_dwell", "persist"}, "controller")}
    try:
        return Controller(**{k: tuple(v) if k != "min_dwell" else v for k, v in params.items()})
    except (TypeError, ValueError) as e:
        raise ValueError(f"config controller: {e}") from e


def _acts(raw: Any) -> frozenset[Act]:
    if not isinstance(raw, list):
        raise ValueError(f"config act: expected a list, got {type(raw).__name__}")
    return frozenset(_enum(Act, a, "act") for a in raw)


def _store(raw: Any) -> StoreSpec:
    d = _mapping(raw, {"kind", "path", "retention_days"}, "store")
    s = StoreSpec(**d)
    if s.kind not in ("memory", "sqlite"):
        raise ValueError(f"config store.kind: {s.kind!r} is not one of ['memory', 'sqlite']")
    if s.kind == "sqlite" and not s.path:
        raise ValueError("config store.path: required when store.kind is sqlite")
    if not s.retention_days > 0:
        raise ValueError(f"config store.retention_days: must be > 0, got {s.retention_days}")
    return s


def _validate(pack: Pack, estimator: Estimator, controller: Controller, store: StoreSpec) -> None:
    # turn_local is the memoryless baseline arm; it reaches 1.0 in one exchange by design
    if estimator.name != "turn_local" and estimator.max_single_exchange_risk() >= controller.enter[Level.HIGH - 1]:
        raise ValueError(
            f"config: estimator {estimator.name!r} can reach risk {estimator.max_single_exchange_risk():.3f} "
            f"in one exchange, which must stay below controller.enter[HIGH]={controller.enter[Level.HIGH - 1]}"
        )
    hl = getattr(estimator, "half_life_hours", None)
    if estimator.name == "ledger" and store.retention_days * 24 < 5 * hl:
        raise ValueError(
            f"config store.retention_days: {store.retention_days} days is under 5 half-lives "
            f"({5 * hl / 24:g} days at half_life_hours={hl}); pruning would change derived state"
        )
    unknown = set(getattr(estimator, "flag_weights", {})) - set(pack.flags)
    if unknown:
        raise ValueError(f"config estimator.flag_weights: {sorted(unknown)} are not flags of pack {pack.name!r} ({list(pack.flags)})")


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    """None gives the bundled psychosis pack, its defaults and all three acts. Overrides replace top-level keys."""
    raw = {} if path is None else yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    raw = {**({} if raw is None else raw), **overrides}
    if not isinstance(raw, dict):
        raise ValueError(f"config: expected a mapping at top level, got {type(raw).__name__}")
    if "condition" in raw:
        raise ValueError(f"config condition: {_LEGACY}")
    _mapping(raw, _TOP, "top level")
    pack = load_pack(raw.get("pack", "psychosis"))
    per = _mapping(raw.get("perception"), {"fusion", "replay", "feed"}, "perception")
    estimator, controller, store = _estimator(raw.get("estimator"), pack), _controller(raw.get("controller"), pack), _store(raw.get("store"))
    _validate(pack, estimator, controller, store)
    return Config(
        pack=pack,
        acts=_acts(raw.get("act", [a.value for a in Act])),
        estimator=estimator,
        controller=controller,
        fusion=_enum(Fusion, per.get("fusion", Fusion.JUDGE_FIRST), "perception.fusion"),
        replay_fusion=_enum(Fusion, per.get("replay", Fusion.LEXICON_ONLY), "perception.replay"),
        feed=_enum(Feed, per.get("feed", Feed.DELIVERED), "perception.feed"),
        store=store,
    )
