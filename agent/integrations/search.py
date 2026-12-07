"""Run-scoped RedNote query selection and automatic note-read deduplication."""

from __future__ import annotations

import random
import re
import secrets
from dataclasses import dataclass, field
from typing import Any

from agent.integrations.content import note_identity_from_url
from agent.planning.intent import parse_intent
from agent.planning.requests import search_keyword_candidates

_RELATED = (
    ("美食", "本地美食", "特色美食"),
    ("小吃", "本地小吃", "特色小吃"),
    ("风景", "风光", "景色"),
    ("特色", "当地特色", "城市特色"),
    ("景点", "好去处", "游玩推荐"),
    ("攻略", "旅行攻略", "旅游攻略"),
)


def _variants(candidate: str) -> list[str]:
    city, separator, intent = candidate.partition(" ")
    if not separator:
        return [candidate]
    for group in _RELATED:
        if intent in group:
            return [f"{city} {word}" for word in group]
    tour = re.fullmatch(r"([一二两三四五六七八九十\d]{1,3})(?:天|日)(?:游)?(?:规划|攻略|行程|路线)?", intent)
    if tour:
        return [candidate, *(f"{city} {tour[1]}日游{suffix}" for suffix in ("", "攻略", "规划"))]
    return [candidate]


@dataclass
class SearchSession:
    seed: int = field(default_factory=lambda: secrets.randbits(64))
    used_queries: set[str] = field(default_factory=set)
    seen_notes: set[str] = field(default_factory=set)
    detail_notes: set[str] = field(default_factory=set)
    completed_detail_notes: set[str] = field(default_factory=set)
    verified_detail_notes: set[str] = field(default_factory=set)
    reference_note_ids: set[str] = field(default_factory=set)
    reference_query: str | None = None
    replacement_used: bool = False
    no_gain: int = 0
    observations: int = 0
    stop_reason: str | None = None
    _random: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._random = random.Random(self.seed)

    def choose(self, keywords: str, *, query: str = "", destination: str = "") -> str | None:
        """Prefer new goals, then choose a related unused wording without replacement."""
        if self.stop_reason or self.no_gain >= 2:
            return None
        candidates = search_keyword_candidates(keywords, query=query, destination=destination)
        if not candidates[0]:
            return None
        if candidates == [destination] or (len(candidates) == 1 and " " not in candidates[0]):
            city = candidates[0]
            candidates = [f"{city} {word}" for word in ("特色", "景点", "风景", "攻略")]
            days = parse_intent(query).get("days") if query else None
            if isinstance(days, int) and 1 <= days <= 30:
                candidates.insert(0, f"{city} {days}日游规划")
            self._random.shuffle(candidates)
        return self.choose_candidates(candidates)

    def choose_candidates(self, candidates: list[str]) -> str | None:
        if self.stop_reason or self.no_gain >= 2:
            return None
        fresh = [candidate for candidate in candidates if not any(
            variant in self.used_queries for variant in _variants(candidate)
        )]
        for candidate in [*fresh, *candidates]:
            variants = [value for value in dict.fromkeys(_variants(candidate)) if value not in self.used_queries]
            if variants:
                selected = self._random.choice(variants)
                self.used_queries.add(selected)
                return selected
        return None

    def has_uncovered(self, keywords: str, *, query: str = "", destination: str = "") -> bool:
        return self.has_uncovered_candidates(search_keyword_candidates(keywords, query=query, destination=destination))

    def has_uncovered_candidates(self, candidates: list[str]) -> bool:
        return any(not any(variant in self.used_queries for variant in _variants(candidate)) for candidate in candidates)

    def choose_reference(self) -> str | None:
        """Use one source-focused query, while preserving normal run deduplication."""
        candidate, self.reference_query = self.reference_query, None
        if not candidate or candidate in self.used_queries or self.stop_reason or self.no_gain >= 2:
            return None
        self.used_queries.add(candidate)
        return candidate

    def observe(self, cards: list[dict[str, Any]]) -> None:
        self.observations += 1
        identities = {identity for card in cards if (identity := self.identity(card))}
        self.no_gain = 0 if identities - self.seen_notes else self.no_gain + 1
        self.seen_notes.update(identities)

    @staticmethod
    def identity(card: dict[str, Any]) -> str | None:
        # A URL-derived identity ignores tracking tokens and is validated by
        # the same parser used to bind real search/detail evidence.
        return note_identity_from_url(card.get("url"))

    def claim_detail(self, card: dict[str, Any], *, replacement: bool = False) -> bool:
        identity = self.identity(card)
        pending = self.detail_notes - self.completed_detail_notes
        if (
            self.stop_reason or not identity or identity in self.detail_notes
            or len(self.verified_detail_notes) + len(pending) >= 4
            or replacement and self.replacement_used
            or len(self.detail_notes) >= 4 + int(self.replacement_used or replacement)
        ):
            return False
        if replacement:
            self.replacement_used = True
        self.detail_notes.add(identity)
        return True

    def complete_detail(self, card: dict[str, Any], *, evidence_bound: bool, error_code: str | None = None) -> None:
        identity = self.identity(card)
        if identity is not None and identity in self.detail_notes:
            self.completed_detail_notes.add(identity)
            if evidence_bound:
                self.verified_detail_notes.add(identity)
        if error_code and error_code not in {
            "REDNOTE_DETAIL_UNAVAILABLE", "RESEARCH_TIMEOUT", "OPTIONAL_DETAIL_TIMEOUT",
        }:
            self.stop_reason = self.stop_reason or error_code

    def select_details(self, cards: list[dict[str, Any]], *, limit: int = 2) -> list[dict[str, Any]]:
        selected = []
        for card in cards:
            if len(selected) >= limit:
                break
            if self.claim_detail(card):
                selected.append(card)
        return selected
