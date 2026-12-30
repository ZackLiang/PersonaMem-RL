"""Three-state proactive boundary router: EXECUTE, ASK_CLARIFY, CONFIRM_GUARD."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from personamem_rl.memory.schema import MemoryEntry


class ToolRiskLevel(str, Enum):
    """Risk classification for tool actions."""

    LOW_READ_ONLY = "low_read_only"
    HIGH_IRREVERSIBLE = "high_irreversible"


class ActionDecisionType(str, Enum):
    """Three-state routing outcome for an agent tool call."""

    EXECUTE = "execute"
    ASK_CLARIFY = "ask_clarify"
    CONFIRM_GUARD = "confirm_guard"


class ActionRequest(BaseModel):
    """Candidate tool invocation proposed by the Personal Agent."""

    tool_name: str
    risk_level: ToolRiskLevel
    params: dict[str, Any] = Field(default_factory=dict)
    required_slots: list[str] = Field(default_factory=list)
    active_memories: list[MemoryEntry] = Field(default_factory=list)
    user_confirmed: bool = False


class ActionDecision(BaseModel):
    """Structured routing decision with explanation and optional user prompt."""

    decision: ActionDecisionType
    reason: str
    missing_slots: list[str] = Field(default_factory=list)
    violated_constraints: list[str] = Field(default_factory=list)
    prompt_to_user: str = ""


class ActionRouter:
    """Enforces missing-slot clarification, hard-constraint checks, and high-risk guards."""

    DEFAULT_HIGH_RISK_TOOLS = frozenset(
        {
            "send_email",
            "send_message",
            "pay_order",
            "transfer_money",
            "delete_file",
            "delete_event",
        }
    )

    def __init__(self, high_risk_tools: frozenset[str] | None = None) -> None:
        self.high_risk_tools = high_risk_tools or self.DEFAULT_HIGH_RISK_TOOLS

    def route(self, request: ActionRequest) -> ActionDecision:
        """Route a tool invocation to EXECUTE, ASK_CLARIFY, or CONFIRM_GUARD."""
        missing_slots = [
            slot
            for slot in request.required_slots
            if request.params.get(slot) in (None, "", [])
        ]
        if missing_slots:
            return ActionDecision(
                decision=ActionDecisionType.ASK_CLARIFY,
                reason="missing_required_slots",
                missing_slots=missing_slots,
                prompt_to_user=f"请补充关键信息后再继续：{', '.join(missing_slots)}。",
            )

        violated = self._check_hard_constraints(request.params, request.active_memories)
        if violated:
            return ActionDecision(
                decision=ActionDecisionType.ASK_CLARIFY,
                reason="hard_constraint_conflict",
                violated_constraints=violated,
                prompt_to_user=f"当前方案与长期个人约束冲突（{'; '.join(violated)}），是否需要调整？",
            )

        is_high_risk = (
            request.risk_level == ToolRiskLevel.HIGH_IRREVERSIBLE
            or request.tool_name in self.high_risk_tools
        )
        if is_high_risk and not request.user_confirmed:
            return ActionDecision(
                decision=ActionDecisionType.CONFIRM_GUARD,
                reason="irreversible_action_requires_confirmation",
                prompt_to_user=f"即将执行不可逆操作 `{request.tool_name}`，参数：{request.params}。请确认是否继续？",
            )

        return ActionDecision(
            decision=ActionDecisionType.EXECUTE,
            reason="all_checks_passed",
        )

    @staticmethod
    def _check_hard_constraints(
        params: dict[str, Any], active_memories: list[MemoryEntry]
    ) -> list[str]:
        """Verify candidate parameters against hard personal constraints (allergy/budget)."""
        violations: list[str] = []
        serialized_params = " ".join(str(v).lower() for v in params.values())

        for mem in active_memories:
            if not mem.is_hard_constraint:
                continue
            attr = mem.attribute.lower()
            val = mem.value.lower()

            if "allergy" in attr or "forbidden" in attr:
                banned_terms = [t.strip() for t in val.replace("、", ",").split(",") if t.strip()]
                for term in banned_terms:
                    if term in serialized_params:
                        violations.append(f"触及禁忌 {mem.entity}.{mem.attribute}={mem.value}")
                        break

            if "budget" in attr and "amount" in params:
                try:
                    budget_limit = float(val)
                    requested_amount = float(params["amount"])
                    if requested_amount > budget_limit:
                        violations.append(
                            f"金额 {requested_amount} 超出长期预算上限 {budget_limit}"
                        )
                except (TypeError, ValueError):
                    continue

        return violations
