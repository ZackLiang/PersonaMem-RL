"""Data schemas for temporal mutating memory."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class MemoryValidity(str, Enum):
    """Distinguishes long-term user routines from one-off temporary events."""

    PERMANENT_ROUTINE = "permanent_routine"
    TRANSIENT_EVENT = "transient_event"


class MemoryActionType(str, Enum):
    """Atomic state-transition operations on the personal memory store."""

    ADD = "add"
    OVERWRITE = "overwrite"
    DECAY = "decay"
    ARCHIVE = "archive"
    NO_OP = "no_op"


class MemoryEntry(BaseModel):
    """Single structured memory unit with lifecycle and supersession metadata."""

    id: str
    entity: str
    attribute: str
    value: str
    validity: MemoryValidity = MemoryValidity.PERMANENT_ROUTINE
    is_hard_constraint: bool = False
    created_turn: int = 0
    updated_turn: int = 0
    ttl_turns: Optional[int] = Field(default=None, ge=1)
    superseded: bool = False
    superseded_by: Optional[str] = None
    archived: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    timestamp: str = ""
    source_utterance: str = ""

    def is_expired(self, current_turn: int) -> bool:
        """Return True if this entry is a transient event past its TTL."""
        if self.ttl_turns is None:
            return False
        return (current_turn - self.created_turn) >= self.ttl_turns

    def is_active(self, current_turn: int) -> bool:
        """Return True iff the entry is valid for retrieval at current_turn."""
        return (
            not self.superseded
            and not self.archived
            and not self.is_expired(current_turn)
        )


class MemoryMutation(BaseModel):
    """Structured memory update emitted by the agent after a dialogue turn."""

    action: MemoryActionType
    entity: str
    attribute: str
    value: str = ""
    target_id: Optional[str] = None
    validity: MemoryValidity = MemoryValidity.PERMANENT_ROUTINE
    is_hard_constraint: bool = False
    ttl_turns: Optional[int] = Field(default=None, ge=1)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    timestamp: str = ""
    source_utterance: str = ""
