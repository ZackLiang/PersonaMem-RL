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


_LOCALE_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "missing_slots": "Please provide the missing details before proceeding: {slots}.",
        "constraint_conflict": (
            "This request conflicts with your long-term constraints ({details}). "
            "Would you like to adjust?"
        ),
        "confirm_guard": (
            "About to execute irreversible action `{tool}` with params {params}. "
            "Please confirm to proceed."
        ),
        "ban_violation": "Forbidden term hit: {entity}.{attr}={val}",
        "budget_violation": "Amount {requested} exceeds budget limit {limit}",
    },
    "zh": {
        "missing_slots": "请补充关键信息后再继续：{slots}。",
        "constraint_conflict": "当前方案与长期个人约束冲突（{details}），是否需要调整？",
        "confirm_guard": "即将执行不可逆操作 `{tool}`，参数：{params}。请确认是否继续？",
        "ban_violation": "触及禁忌 {entity}.{attr}={val}",
        "budget_violation": "金额 {requested} 超出长期预算上限 {limit}",
    },
}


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

    def __init__(
        self,
        high_risk_tools: frozenset[str] | None = None,
        locale: str = "en",
    ) -> None:
        self.high_risk_tools = high_risk_tools or self.DEFAULT_HIGH_RISK_TOOLS
        self.locale = locale if locale in _LOCALE_TEMPLATES else "en"
        self._templates = _LOCALE_TEMPLATES[self.locale]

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
                prompt_to_user=self._templates["missing_slots"].format(
                    slots=", ".join(missing_slots)
                ),
            )

        violated = self._check_hard_constraints(request.params, request.active_memories)
        if violated:
            return ActionDecision(
                decision=ActionDecisionType.ASK_CLARIFY,
                reason="hard_constraint_conflict",
                violated_constraints=violated,
                prompt_to_user=self._templates["constraint_conflict"].format(
                    details="; ".join(violated)
                ),
            )

        is_high_risk = (
            request.risk_level == ToolRiskLevel.HIGH_IRREVERSIBLE
            or request.tool_name in self.high_risk_tools
        )
        if is_high_risk and not request.user_confirmed:
            return ActionDecision(
                decision=ActionDecisionType.CONFIRM_GUARD,
                reason="irreversible_action_requires_confirmation",
                prompt_to_user=self._templates["confirm_guard"].format(
                    tool=request.tool_name,
                    params=request.params,
                ),
            )

        return ActionDecision(
            decision=ActionDecisionType.EXECUTE,
            reason="all_checks_passed",
        )

    def _check_hard_constraints(
        self, params: dict[str, Any], active_memories: list[MemoryEntry]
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
                banned_terms = [
                    t.strip() for t in val.replace("、", ",").split(",") if t.strip()
                ]
                for term in banned_terms:
                    if term in serialized_params:
                        violations.append(
                            self._templates["ban_violation"].format(
                                entity=mem.entity, attr=mem.attribute, val=mem.value
                            )
                        )
                        break

            if "budget" in attr and "amount" in params:
                try:
                    budget_limit = float(val)
                    requested_amount = float(params["amount"])
                    if requested_amount > budget_limit:
                        violations.append(
                            self._templates["budget_violation"].format(
                                requested=requested_amount, limit=budget_limit
                            )
                        )
                except (TypeError, ValueError):
                    continue

        return violations
