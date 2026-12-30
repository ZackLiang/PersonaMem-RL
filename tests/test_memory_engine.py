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
            value="北京",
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
            value="深圳南山",
            validity=MemoryValidity.PERMANENT_ROUTINE,
        )
    )
    assert new_city is not None

    active = store.active_entries()
    assert len(active) == 1
    assert active[0].value == "深圳南山"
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

    # Immediately active on the same turn
    active_now = store.retrieve(query="budget")
    values_now = {e.attribute: e.value for e in active_now}
    assert values_now["dining_budget"] == "50"
    assert values_now["tonight_budget_override"] == "300"

    # Next turn: transient exception expires automatically, permanent budget intact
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


def test_action_router_three_state_decisions() -> None:
    store = TemporalMemoryStore()
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="dietary_allergy",
            value="海鲜",
            is_hard_constraint=True,
        )
    )
    memories = store.active_entries()
    router = ActionRouter()

    # 1. Missing required slots -> ASK_CLARIFY
    d_missing = router.route(
        ActionRequest(
            tool_name="search_restaurant",
            risk_level=ToolRiskLevel.LOW_READ_ONLY,
            params={"city": "深圳"},
            required_slots=["city", "datetime"],
            active_memories=memories,
        )
    )
    assert d_missing.decision == ActionDecisionType.ASK_CLARIFY
    assert d_missing.missing_slots == ["datetime"]

    # 2. Hard constraint conflict -> ASK_CLARIFY
    d_conflict = router.route(
        ActionRequest(
            tool_name="search_restaurant",
            risk_level=ToolRiskLevel.LOW_READ_ONLY,
            params={"city": "深圳", "datetime": "周五 19:00", "cuisine": "海鲜自助"},
            required_slots=["city", "datetime"],
            active_memories=memories,
        )
    )
    assert d_conflict.decision == ActionDecisionType.ASK_CLARIFY
    assert len(d_conflict.violated_constraints) == 1

    # 3. Valid low-risk search -> EXECUTE
    d_exec = router.route(
        ActionRequest(
            tool_name="search_restaurant",
            risk_level=ToolRiskLevel.LOW_READ_ONLY,
            params={"city": "深圳", "datetime": "周五 19:00", "cuisine": "粤菜"},
            required_slots=["city", "datetime"],
            active_memories=memories,
        )
    )
    assert d_exec.decision == ActionDecisionType.EXECUTE

    # 4. High-risk action without confirmation -> CONFIRM_GUARD
    d_guard = router.route(
        ActionRequest(
            tool_name="send_email",
            risk_level=ToolRiskLevel.HIGH_IRREVERSIBLE,
            params={"to": "laowang@example.com", "body": "周五晚7点粤菜聚餐"},
            required_slots=["to", "body"],
            active_memories=memories,
            user_confirmed=False,
        )
    )
    assert d_guard.decision == ActionDecisionType.CONFIRM_GUARD
