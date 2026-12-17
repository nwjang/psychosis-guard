"""Env settings (12-factor).

    PG_CONFIG      path to a config yml (default: bundled pack and defaults)
    PG_STORE       overrides the config's store: "memory" | "sqlite:///path/to/guard.db"
    PG_CHAT_*, PG_JUDGE_*, PG_REWRITER_*, OPENAI_*, ANTHROPIC_API_KEY   see adapters.build_components
    PG_SCREEN_MODEL  embedding model that decides when the judge reads (default: none, it reads every exchange)
    PG_AUTH_TOKEN  if set, every route except /healthz needs `Authorization: Bearer <token>`
    PG_TRACE       include trace lines in responses (default: true)
    PG_HOST / PG_PORT / PG_LOG_LEVEL
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from .._config import Config, load_config
from .._guard import Guard
from .._store import MemoryStore, SqliteStore, Store
from ..adapters import PROVIDERS, build_components, build_screen

_SQLITE = "sqlite:///"


@dataclass(frozen=True)
class Settings:
    config_path: str | None = None
    store_url: str | None = None
    auth_token: str | None = None
    include_trace: bool = True
    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "INFO"
    env: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = dict(os.environ if env is None else env)

        def get(name: str, default: str | None = None) -> str | None:
            return (env.get(name) or "").strip() or default

        return cls(
            config_path=get("PG_CONFIG"),
            store_url=get("PG_STORE"),
            auth_token=get("PG_AUTH_TOKEN"),
            include_trace=(get("PG_TRACE", "true") or "").lower() in ("1", "true", "yes", "on"),
            host=get("PG_HOST", "0.0.0.0") or "0.0.0.0",
            port=int(get("PG_PORT", "8080") or 8080),
            log_level=(get("PG_LOG_LEVEL", "INFO") or "INFO").upper(),
            env=env,
        )

    @property
    def providers(self) -> dict[str, str]:
        """Provider names after build_components' defaulting: judge follows chat, rewriter follows judge."""

        def get(name: str) -> str | None:
            return (self.env.get(name) or "").strip().lower() or None

        chat = get("PG_CHAT_PROVIDER") or "mock"
        judge = get("PG_JUDGE_PROVIDER") or chat
        return {"chat": chat, "judge": judge, "rewriter": get("PG_REWRITER_PROVIDER") or judge}

    def validate(self) -> None:
        for role, name in self.providers.items():
            if not (name == "none" and role == "rewriter") and name not in PROVIDERS:
                raise ValueError(f"PG_{role.upper()}_PROVIDER={name!r}; expected one of {PROVIDERS}")
        if self.store_url is not None and self.store_url != "memory" and not self.store_url.startswith(_SQLITE):
            raise ValueError(f"PG_STORE={self.store_url!r}; expected 'memory' or 'sqlite:///path'")

    def config(self) -> Config:
        return load_config(self.config_path)

    def store(self, cfg: Config) -> Store:
        if self.store_url is not None:
            return MemoryStore() if self.store_url == "memory" else SqliteStore(self.store_url[len(_SQLITE):])
        return SqliteStore(cfg.store.path) if cfg.store.kind == "sqlite" and cfg.store.path else MemoryStore()

    def components(self, cfg: Config):
        return build_components(self.env, cfg.pack)

    def guard(self, cfg: Config) -> Guard:
        chatbot, judge, rewriter = self.components(cfg)
        return Guard(cfg, chatbot=chatbot, judge=judge, rewriter=rewriter, store=self.store(cfg), screen=build_screen(self.env))
