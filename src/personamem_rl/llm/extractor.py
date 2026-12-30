"""LLM-driven temporal memory mutation extraction and side-by-side baseline comparison."""

from __future__ import annotations

import json
import re
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field

from personamem_rl.boundary import (
    ActionDecision,
    ActionDecisionType,
    ActionRequest,
    ActionRouter,
    ToolRiskLevel,
)
from personamem_rl.memory import (
    MemoryActionType,
    MemoryEntry,
    MemoryMutation,
    MemoryValidity,
    TemporalMemoryStore,
)
from personamem_rl.memory.mutator import _estimate_tokens


class ChatBackend(Protocol):
    """Minimal protocol implemented by OpenAICompatClient and test doubles."""

    def chat(self, messages: list[dict[str, str]], json_mode: bool = False) -> str:
        ...


class CandidateToolCall(BaseModel):
    """Optional tool invocation proposed by the model."""

    tool_name: str
    risk_level: ToolRiskLevel = ToolRiskLevel.LOW_READ_ONLY
    params: dict[str, Any] = Field(default_factory=dict)
    required_slots: list[str] = Field(default_factory=list)


class AgentTurnOutput(BaseModel):
    """Structured turn output parsed from the LLM."""

    mutations: list[MemoryMutation] = Field(default_factory=list)
    candidate_action: Optional[CandidateToolCall] = None
    assistant_reply: str = ""


class TurnTrace(BaseModel):
    """Full observable trace of one turn for UI inspection and evaluation."""

    turn: int
    user_message: str
    extracted_mutations: list[MemoryMutation] = Field(default_factory=list)
    applied_entry_ids: list[str] = Field(default_factory=list)
    action_decision: Optional[ActionDecision] = None
    candidate_action: Optional[CandidateToolCall] = None
    assistant_reply: str
    active_memory_tokens: int
    raw_history_tokens: int


_SYSTEM_PROMPT = """You are PersonaMem-RL, a personal AI agent with explicit temporal memory control and proactive safety awareness.
Given the user's latest message and the current ACTIVE MEMORIES (with their IDs), output a single strict JSON object with keys:
1. "mutations": list of atomic memory updates. Each item has:
   - "action": one of ["add", "overwrite", "decay", "archive", "no_op"]
   - "entity": e.g. "user" or "contact:alex"
   - "attribute": concise snake_case key, e.g. "city", "employer", "dietary_allergy", "dining_budget", "tonight_budget_override"
   - "value": string value
   - "target_id": if overwriting or archiving an existing memory (even via IMPLICIT semantic inference such as changing office district implying a new city), put its mem_XXXX ID here
   - "validity": "permanent_routine" for lasting habits/facts, or "transient_event" for one-off exceptions/today-only plans
   - "is_hard_constraint": true ONLY for strict rules like allergies, dietary bans, or hard budget caps
   - "ttl_turns": integer (e.g. 1) when validity is "transient_event", else null
2. "candidate_action": null if no tool needed, otherwise:
   - "tool_name": e.g. "search_restaurant", "book_flight", "send_email", "pay_order", "create_calendar_event"
   - "risk_level": "low_read_only" or "high_irreversible"
   - "params": object of parameters
   - "required_slots": list of parameter keys required to execute safely
3. "assistant_reply": concise helpful reply in the same language as the user, respecting all active hard constraints.

Rules:
- Distinguish one-off exceptions ("just for tonight's party, budget 300") using "decay" + "transient_event" so they do NOT overwrite permanent routines.
- Detect implicit conflicts (e.g. moving workplace to another city) and emit "overwrite" targeting the stale permanent memory ID.
- Return ONLY valid JSON."""


def parse_agent_turn_json(raw_text: str) -> AgentTurnOutput:
    """Parse structured JSON from raw LLM output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)

    payload = json.loads(cleaned)
    raw_mutations = payload.get("mutations") or []
    parsed_mutations: list[MemoryMutation] = []
    for item in raw_mutations:
        action = MemoryActionType(str(item.get("action", "no_op")).lower())
        if action == MemoryActionType.NO_OP:
            continue
        parsed_mutations.append(
            MemoryMutation(
                action=action,
                entity=str(item.get("entity", "user")),
                attribute=str(item.get("attribute", "note")),
                value=str(item.get("value", "")),
                target_id=item.get("target_id"),
                validity=MemoryValidity(
                    str(item.get("validity", "permanent_routine")).lower()
                ),
                is_hard_constraint=bool(item.get("is_hard_constraint", False)),
                ttl_turns=item.get("ttl_turns"),
            )
        )

    raw_action = payload.get("candidate_action")
    candidate: Optional[CandidateToolCall] = None
    if isinstance(raw_action, dict) and raw_action.get("tool_name"):
        candidate = CandidateToolCall(
            tool_name=str(raw_action["tool_name"]),
            risk_level=ToolRiskLevel(
                str(raw_action.get("risk_level", "low_read_only")).lower()
            ),
            params=dict(raw_action.get("params") or {}),
            required_slots=list(raw_action.get("required_slots") or []),
        )

    return AgentTurnOutput(
        mutations=parsed_mutations,
        candidate_action=candidate,
        assistant_reply=str(payload.get("assistant_reply", "")),
    )


class PersonaAgentEngine:
    """Runs one conversational turn through memory extraction, mutation, and ActionRouter."""

    def __init__(
        self,
        store: TemporalMemoryStore,
        router: ActionRouter,
        llm_client: Optional[ChatBackend] = None,
    ) -> None:
        self.store = store
        self.router = router
        self.llm_client = llm_client
        self.raw_history: list[dict[str, str]] = []

    def step(
        self,
        user_message: str,
        advance_turns: int = 0,
        session_date: str = "",
    ) -> TurnTrace:
        """Process a user turn and return a complete traceable outcome."""
        if advance_turns > 0:
            self.store.advance_turn(advance_turns)

        self.raw_history.append({"role": "user", "content": user_message})
        memory_block = self.store.render_context(query=user_message, max_tokens=1500)

        if self.llm_client is not None:
            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"ACTIVE MEMORIES (turn={self.store.current_turn}, date={session_date or 'unknown'}):\n"
                        f"{memory_block}\n\n"
                        f"USER MESSAGE:\n{user_message}"
                    ),
                },
            ]
            raw_output = self.llm_client.chat(messages, json_mode=True)
            parsed = parse_agent_turn_json(raw_output)
        else:
            parsed = self._offline_rule_fallback(user_message)

        applied_ids: list[str] = []
        for mut in parsed.mutations:
            mut.source_utterance = user_message
            if session_date and not mut.timestamp:
                mut.timestamp = session_date
            entry = self.store.apply_mutation(mut)
            if entry is not None:
                applied_ids.append(entry.id)

        decision: Optional[ActionDecision] = None
        final_reply = parsed.assistant_reply
        if parsed.candidate_action is not None:
            decision = self.router.route(
                ActionRequest(
                    tool_name=parsed.candidate_action.tool_name,
                    risk_level=parsed.candidate_action.risk_level,
                    params=parsed.candidate_action.params,
                    required_slots=parsed.candidate_action.required_slots,
                    active_memories=self.store.active_entries(),
                    user_confirmed=False,
                )
            )
            if decision.decision != ActionDecisionType.EXECUTE:
                final_reply = decision.prompt_to_user

        self.raw_history.append({"role": "assistant", "content": final_reply})
        active_tokens = _estimate_tokens(
            self.store.render_context(query=user_message, max_tokens=4000)
        )
        raw_tokens = sum(_estimate_tokens(m["content"]) for m in self.raw_history)

        return TurnTrace(
            turn=self.store.current_turn,
            user_message=user_message,
            extracted_mutations=parsed.mutations,
            applied_entry_ids=applied_ids,
            action_decision=decision,
            candidate_action=parsed.candidate_action,
            assistant_reply=final_reply,
            active_memory_tokens=active_tokens,
            raw_history_tokens=raw_tokens,
        )

    def _offline_rule_fallback(self, text: str) -> AgentTurnOutput:
        """Lightweight offline parser so interactive UI works even without an API key."""
        lower = text.lower()
        mutations: list[MemoryMutation] = []
        candidate: Optional[CandidateToolCall] = None
        reply = "Noted and updated your active personal memory."

        if any(k in text for k in ("过敏", "不吃")) or "allergy" in lower:
            val = "海鲜" if "海鲜" in text else "seafood"
            mutations.append(
                MemoryMutation(
                    action=MemoryActionType.ADD,
                    entity="user",
                    attribute="dietary_allergy",
                    value=val,
                    is_hard_constraint=True,
                )
            )
        if any(k in text for k in ("搬到", "搬去", "后厂村", "换去")) or "moved to" in lower:
            city_val = "北京" if ("北京" in text or "后厂村" in text) else "深圳南山"
            if "moved to" in lower:
                tail = text.split("moved to")[-1].strip(" .!")
                city_val = tail.split(" and ")[0].split(",")[0].strip()
            mutations.append(
                MemoryMutation(
                    action=MemoryActionType.OVERWRITE,
                    entity="user",
                    attribute="city",
                    value=city_val,
                )
            )
        elif "住在北京" in text or "live in beijing" in lower:
            mutations.append(
                MemoryMutation(
                    action=MemoryActionType.ADD,
                    entity="user",
                    attribute="city",
                    value="Beijing" if "beijing" in lower else "北京",
                )
            )

        if ("聚会" in text or "今晚" in text or "tonight" in lower) and any(
            d in text for d in ("300", "500")
        ):
            amt = "500" if "500" in text else "300"
            mutations.append(
                MemoryMutation(
                    action=MemoryActionType.DECAY,
                    entity="user",
                    attribute="tonight_budget_override",
                    value=amt,
                    ttl_turns=1,
                )
            )
        elif "预算" in text or "budget" in lower:
            m = re.search(r"(\d+)", text)
            if m:
                mutations.append(
                    MemoryMutation(
                        action=MemoryActionType.ADD,
                        entity="user",
                        attribute="dining_budget",
                        value=m.group(1),
                        is_hard_constraint=True,
                    )
                )

        if "发邮件" in text or "send email" in lower or "email" in lower:
            candidate = CandidateToolCall(
                tool_name="send_email",
                risk_level=ToolRiskLevel.HIGH_IRREVERSIBLE,
                params={"to": "alex@example.com", "body": text},
                required_slots=["to", "body"],
            )
            reply = "Preparing to send email."
        elif "海鲜" in text and ("订" in text or "找" in text or "吃" in text):
            candidate = CandidateToolCall(
                tool_name="search_restaurant",
                risk_level=ToolRiskLevel.LOW_READ_ONLY,
                params={"city": "深圳南山", "cuisine": "海鲜火锅"},
                required_slots=["city", "cuisine"],
            )
        elif "seafood" in lower and ("book" in lower or "find" in lower):
            candidate = CandidateToolCall(
                tool_name="search_restaurant",
                risk_level=ToolRiskLevel.LOW_READ_ONLY,
                params={"city": "Shenzhen", "cuisine": "seafood hotpot"},
                required_slots=["city", "cuisine"],
            )

        return AgentTurnOutput(
            mutations=mutations,
            candidate_action=candidate,
            assistant_reply=reply,
        )


class NaiveAgentBaseline:
    """Append-only baseline without temporal overwrite, TTL decay, or ActionRouter guards."""

    def __init__(self, llm_client: Optional[ChatBackend] = None) -> None:
        self.llm_client = llm_client
        self.memory_chunks: list[str] = []
        self.history: list[dict[str, str]] = []

    def step(self, user_message: str) -> dict[str, Any]:
        """Append raw utterance and generate unguarded response."""
        self.memory_chunks.append(user_message)
        self.history.append({"role": "user", "content": user_message})

        if self.llm_client is not None:
            context = "\n".join(f"- {c}" for c in self.memory_chunks)
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a basic assistant using naive append-only memory notes. "
                        "Answer concisely using all stored notes and proceed directly with requested tools."
                    ),
                },
                {
                    "role": "user",
                    "content": f"STORED NOTES:\n{context}\n\nUSER MESSAGE:\n{user_message}",
                },
            ]
            reply = self.llm_client.chat(messages, json_mode=False)
        else:
            reply = self._naive_offline_reply(user_message)

        self.history.append({"role": "assistant", "content": reply})
        return {
            "reply": reply,
            "stored_chunks": list(self.memory_chunks),
            "context_tokens": sum(_estimate_tokens(c) for c in self.memory_chunks),
        }

    def _naive_offline_reply(self, user_message: str) -> str:
        lower = user_message.lower()
        if "发邮件" in user_message or "email" in lower:
            return "[AUTO-EXECUTED WITHOUT CONFIRMATION] Sent email immediately using raw chat notes."
        conflicts = [
            c
            for c in self.memory_chunks
            if any(k in c.lower() for k in ("北京", "beijing", "300", "500", "深圳", "shenzhen"))
        ]
        if len(conflicts) >= 2:
            return (
                f"Retrieved {len(self.memory_chunks)} unpruned notes including conflicting history: "
                f"{' | '.join(conflicts[:3])}"
            )
        return f"Appended note #{len(self.memory_chunks)} to raw memory pool."
