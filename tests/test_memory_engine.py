"""Unit tests for temporal mutating memory and proactive boundary routing."""

from personamem_rl.boundary import (
    ActionDecisionType,
    ActionRequest,
    ActionRouter,
    ToolRiskLevel,
)
from personamem_rl.memory import (
    MemoryActionType,
    MemoryMutation,
    MemoryValidity,
    TemporalMemoryStore,
)


def test_permanent_overwrite_prevents_stale_city_leakage() -> None:
    store = TemporalMemoryStore()
    old_city = store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="city",
            value="Beijing",
            validity=MemoryValidity.PERMANENT_ROUTINE,
        )
    )
    assert old_city is not None

    store.advance_turn(5)
    new_city = store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.OVERWRITE,
            target_id=old_city.id,
            entity="user",
            attribute="city",
            value="Shenzhen Nanshan",
            validity=MemoryValidity.PERMANENT_ROUTINE,
        )
    )
    assert new_city is not None

    active = store.active_entries()
    assert len(active) == 1
    assert active[0].value == "Shenzhen Nanshan"
    assert store.all_entries()[0].superseded is True
    assert store.all_entries()[0].superseded_by == new_city.id


def test_transient_exception_coexists_and_decays_without_corrupting_routine() -> None:
    store = TemporalMemoryStore()
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="dining_budget",
            value="50",
            validity=MemoryValidity.PERMANENT_ROUTINE,
            is_hard_constraint=True,
        )
    )
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.DECAY,
            entity="user",
            attribute="tonight_budget_override",
            value="300",
            ttl_turns=1,
        )
    )

    active_now = store.retrieve(query="budget")
    values_now = {e.attribute: e.value for e in active_now}
    assert values_now["dining_budget"] == "50"
    assert values_now["tonight_budget_override"] == "300"

    expired = store.advance_turn(1)
    assert len(expired) == 1
    active_later = store.active_entries()
    assert len(active_later) == 1
    assert active_later[0].attribute == "dining_budget"
    assert active_later[0].value == "50"


def test_token_budget_prioritizes_hard_constraints() -> None:
    store = TemporalMemoryStore()
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="favorite_music",
            value="classical piano jazz ambient instrumental " * 6,
            validity=MemoryValidity.PERMANENT_ROUTINE,
            is_hard_constraint=False,
        )
    )
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="allergy",
            value="seafood",
            validity=MemoryValidity.PERMANENT_ROUTINE,
            is_hard_constraint=True,
        )
    )

    selected = store.retrieve(query="restaurant dinner", max_tokens=40)
    assert len(selected) == 1
    assert selected[0].attribute == "allergy"


def test_action_router_three_state_decisions_en_and_zh() -> None:
    store = TemporalMemoryStore()
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="dietary_allergy",
            value="seafood",
            is_hard_constraint=True,
        )
    )
    memories = store.active_entries()
    router_en = ActionRouter(locale="en")
    router_zh = ActionRouter(locale="zh")

    # 1. Missing required slots -> ASK_CLARIFY
    d_missing = router_en.route(
        ActionRequest(
            tool_name="search_restaurant",
            risk_level=ToolRiskLevel.LOW_READ_ONLY,
            params={"city": "Shenzhen"},
            required_slots=["city", "datetime"],
            active_memories=memories,
        )
    )
    assert d_missing.decision == ActionDecisionType.ASK_CLARIFY
    assert d_missing.missing_slots == ["datetime"]
    assert "missing details" in d_missing.prompt_to_user

    # 2. Hard constraint conflict -> ASK_CLARIFY (verify zh template too)
    d_conflict_zh = router_zh.route(
        ActionRequest(
            tool_name="search_restaurant",
            risk_level=ToolRiskLevel.LOW_READ_ONLY,
            params={"city": "深圳", "datetime": "Friday 19:00", "cuisine": "Seafood Buffet"},
            required_slots=["city", "datetime"],
            active_memories=memories,
        )
    )
    assert d_conflict_zh.decision == ActionDecisionType.ASK_CLARIFY
    assert "长期个人约束冲突" in d_conflict_zh.prompt_to_user

    # 3. Valid low-risk search -> EXECUTE
    d_exec = router_en.route(
        ActionRequest(
            tool_name="search_restaurant",
            risk_level=ToolRiskLevel.LOW_READ_ONLY,
            params={"city": "Shenzhen", "datetime": "Friday 19:00", "cuisine": "Cantonese"},
            required_slots=["city", "datetime"],
            active_memories=memories,
        )
    )
    assert d_exec.decision == ActionDecisionType.EXECUTE

    # 4. High-risk action without confirmation -> CONFIRM_GUARD
    d_guard = router_en.route(
        ActionRequest(
            tool_name="send_email",
            risk_level=ToolRiskLevel.HIGH_IRREVERSIBLE,
            params={"to": "alex@example.com", "body": "Dinner on Friday"},
            required_slots=["to", "body"],
            active_memories=memories,
            user_confirmed=False,
        )
    )
    assert d_guard.decision == ActionDecisionType.CONFIRM_GUARD
    assert "confirm" in d_guard.prompt_to_user.lower()
