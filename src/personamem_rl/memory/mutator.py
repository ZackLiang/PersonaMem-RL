"""Temporal mutating memory store with conflict supersession and active decay."""

from __future__ import annotations

import re
from typing import Optional

from personamem_rl.memory.schema import (
    MemoryActionType,
    MemoryEntry,
    MemoryMutation,
    MemoryValidity,
)


def _estimate_tokens(text: str) -> int:
    """Conservatively estimate token count for mixed CJK/English text."""
    return max(1, (len(text) + 1) // 2)


_BILINGUAL_CONCEPTS: dict[str, set[str]] = {
    "city": {"城市", "住", "搬"},
    "城市": {"city", "live", "moved"},
    "budget": {"预算", "钱", "块", "元"},
    "预算": {"budget"},
    "allergy": {"过敏", "忌口", "不吃"},
    "过敏": {"allergy", "dietary"},
}


def _tokenize_for_match(text: str) -> set[str]:
    """Extract lowercase alphanumeric words, CJK characters, and bilingual bridges."""
    lower = text.lower()
    ascii_tokens = set(re.findall(r"[a-z0-9]+", lower))
    cjk_chars = set(re.findall(r"[\u4e00-\u9fff]", text))
    expanded = ascii_tokens | cjk_chars
    for key, synonyms in _BILINGUAL_CONCEPTS.items():
        if key in lower:
            expanded |= synonyms | {key}
    return expanded


class TemporalMemoryStore:
    """Maintains evolving personal memories without stale-fact leakage."""

    def __init__(self, default_transient_ttl: int = 1) -> None:
        self._entries: dict[str, MemoryEntry] = {}
        self._counter: int = 0
        self.current_turn: int = 0
        self.default_transient_ttl: int = default_transient_ttl
        self.audit_log: list[dict] = []

    def _next_id(self) -> str:
        self._counter += 1
        return f"mem_{self._counter:04d}"

    def _normalize_key(self, entity: str, attribute: str) -> tuple[str, str]:
        return entity.strip().lower(), attribute.strip().lower()

    def _supersede_conflicts(
        self,
        entity: str,
        attribute: str,
        new_id: str,
        target_id: Optional[str] = None,
    ) -> list[str]:
        """Mark target_id and active permanent entries sharing (entity, attribute) as superseded."""
        superseded_ids: list[str] = []
        norm_key = self._normalize_key(entity, attribute)

        for entry_id, entry in self._entries.items():
            if entry_id == new_id or not entry.is_active(self.current_turn):
                continue
            explicit_match = target_id is not None and entry_id == target_id
            same_permanent_slot = (
                self._normalize_key(entry.entity, entry.attribute) == norm_key
                and entry.validity == MemoryValidity.PERMANENT_ROUTINE
            )
            if explicit_match or same_permanent_slot:
                entry.superseded = True
                entry.superseded_by = new_id
                entry.updated_turn = self.current_turn
                superseded_ids.append(entry_id)

        return superseded_ids

    def apply_mutation(self, mutation: MemoryMutation) -> Optional[MemoryEntry]:
        """Execute one atomic memory mutation and record an audit event."""
        if mutation.action == MemoryActionType.NO_OP:
            return None

        if mutation.action == MemoryActionType.ARCHIVE:
            archived_ids = self._archive_matching(mutation)
            self.audit_log.append(
                {
                    "turn": self.current_turn,
                    "action": mutation.action.value,
                    "archived_ids": archived_ids,
                }
            )
            return None

        validity = mutation.validity
        ttl_turns = mutation.ttl_turns
        if mutation.action == MemoryActionType.DECAY:
            validity = MemoryValidity.TRANSIENT_EVENT
            ttl_turns = ttl_turns or self.default_transient_ttl
        elif validity == MemoryValidity.TRANSIENT_EVENT and ttl_turns is None:
            ttl_turns = self.default_transient_ttl

        new_id = self._next_id()
        entry = MemoryEntry(
            id=new_id,
            entity=mutation.entity.strip(),
            attribute=mutation.attribute.strip(),
            value=mutation.value.strip(),
            validity=validity,
            is_hard_constraint=mutation.is_hard_constraint,
            created_turn=self.current_turn,
            updated_turn=self.current_turn,
            ttl_turns=ttl_turns,
            confidence=mutation.confidence,
            timestamp=mutation.timestamp,
            source_utterance=mutation.source_utterance,
        )
        self._entries[new_id] = entry

        superseded_ids: list[str] = []
        # Transient exceptions coexist temporarily without erasing permanent routines.
        if validity == MemoryValidity.PERMANENT_ROUTINE and mutation.action in {
            MemoryActionType.ADD,
            MemoryActionType.OVERWRITE,
        }:
            superseded_ids = self._supersede_conflicts(
                entry.entity,
                entry.attribute,
                new_id=new_id,
                target_id=mutation.target_id,
            )

        self.audit_log.append(
            {
                "turn": self.current_turn,
                "action": mutation.action.value,
                "entry_id": new_id,
                "superseded_ids": superseded_ids,
            }
        )
        return entry

    def _archive_matching(self, mutation: MemoryMutation) -> list[str]:
        archived_ids: list[str] = []
        norm_key = self._normalize_key(mutation.entity, mutation.attribute)
        for entry_id, entry in self._entries.items():
            if not entry.is_active(self.current_turn):
                continue
            if (
                mutation.target_id == entry_id
                or self._normalize_key(entry.entity, entry.attribute) == norm_key
            ):
                entry.archived = True
                entry.updated_turn = self.current_turn
                archived_ids.append(entry_id)
        return archived_ids

    def advance_turn(self, steps: int = 1) -> list[str]:
        """Advance logical turn clock and archive newly expired transient memories."""
        if steps < 1:
            raise ValueError("steps must be >= 1")
        self.current_turn += steps
        expired_ids: list[str] = []
        for entry_id, entry in self._entries.items():
            if not entry.archived and entry.is_expired(self.current_turn):
                entry.archived = True
                entry.updated_turn = self.current_turn
                expired_ids.append(entry_id)
        if expired_ids:
            self.audit_log.append(
                {
                    "turn": self.current_turn,
                    "action": "auto_expire",
                    "expired_ids": expired_ids,
                }
            )
        return expired_ids

    def active_entries(self) -> list[MemoryEntry]:
        """Return all non-superseded, non-archived, non-expired entries."""
        return [
            entry
            for entry in self._entries.values()
            if entry.is_active(self.current_turn)
        ]

    def all_entries(self) -> list[MemoryEntry]:
        """Return all historical and active entries for inspection/auditing."""
        return list(self._entries.values())

    def retrieve(
        self,
        query: str = "",
        entity_filter: Optional[str] = None,
        max_tokens: int = 2000,
    ) -> list[MemoryEntry]:
        """Retrieve active memories under a fixed token budget, prioritizing hard constraints."""
        candidates = self.active_entries()
        if entity_filter is not None:
            norm_entity = entity_filter.strip().lower()
            candidates = [
                e for e in candidates if e.entity.strip().lower() == norm_entity
            ]

        query_tokens = _tokenize_for_match(query)

        def _score(entry: MemoryEntry) -> tuple[int, int, int, float, int]:
            text_tokens = _tokenize_for_match(
                f"{entry.entity} {entry.attribute} {entry.value}"
            )
            overlap = len(query_tokens & text_tokens) if query_tokens else 0
            is_transient_active = int(
                entry.validity == MemoryValidity.TRANSIENT_EVENT
            )
            return (
                int(entry.is_hard_constraint),
                is_transient_active,
                overlap,
                entry.confidence,
                entry.updated_turn,
            )

        ranked = sorted(candidates, key=_score, reverse=True)
        selected: list[MemoryEntry] = []
        used_tokens = 0
        for entry in ranked:
            line = self._format_entry(entry)
            cost = _estimate_tokens(line)
            if used_tokens + cost > max_tokens:
                continue
            selected.append(entry)
            used_tokens += cost
        return selected

    @staticmethod
    def _format_entry(entry: MemoryEntry) -> str:
        tag = "HARD_CONSTRAINT" if entry.is_hard_constraint else entry.validity.value.upper()
        ts = f" @ {entry.timestamp}" if entry.timestamp else ""
        return f"[{entry.id} | {tag}{ts}] {entry.entity}.{entry.attribute} = {entry.value}"

    def render_context(
        self,
        query: str = "",
        entity_filter: Optional[str] = None,
        max_tokens: int = 2000,
    ) -> str:
        """Render selected active memories as a compact prompt block."""
        entries = self.retrieve(
            query=query, entity_filter=entity_filter, max_tokens=max_tokens
        )
        if not entries:
            return "(no active personal memories)"
        return "\n".join(self._format_entry(e) for e in entries)
