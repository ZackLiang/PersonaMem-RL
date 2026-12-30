"""Interactive CLI walkthrough of PersonaMem-RL memory evolution and action guarding."""

from personamem_rl.boundary import ActionRequest, ActionRouter, ToolRiskLevel
from personamem_rl.memory import (
    MemoryActionType,
    MemoryMutation,
    TemporalMemoryStore,
)


def main() -> None:
    store = TemporalMemoryStore()
    router = ActionRouter()

    print("=== Turn 0: 初始画像建立 ===")
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="city",
            value="北京",
            source_utterance="我现在住在北京",
        )
    )
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="dietary_allergy",
            value="海鲜",
            is_hard_constraint=True,
            source_utterance="我对海鲜过敏",
        )
    )
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="dining_budget",
            value="100",
            is_hard_constraint=True,
            source_utterance="平时吃饭预算 100 以内",
        )
    )
    print(store.render_context())

    print("\n=== Turn 3: 搬家覆写 + 今晚同学聚会临时预算例外 ===")
    store.advance_turn(3)
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.OVERWRITE,
            entity="user",
            attribute="city",
            value="深圳南山",
            source_utterance="我刚搬到深圳南山工作了",
        )
    )
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.DECAY,
            entity="user",
            attribute="tonight_budget_override",
            value="300",
            ttl_turns=1,
            source_utterance="今晚同学聚会例外，按 300 块标准找川菜",
        )
    )
    print(store.render_context())

    print("\n=== Turn 4 (次日): 临时例外自动过期清理，长期预算保持不变 ===")
    expired = store.advance_turn(1)
    print(f"自动清理过期记忆: {expired}")
    print(store.render_context())

    print("\n=== Turn 4: 路由决策检查（点餐冲突 vs 发邮件高危拦截） ===")
    memories = store.active_entries()
    d1 = router.route(
        ActionRequest(
            tool_name="search_restaurant",
            risk_level=ToolRiskLevel.LOW_READ_ONLY,
            params={"city": "深圳南山", "cuisine": "海鲜火锅"},
            required_slots=["city", "cuisine"],
            active_memories=memories,
        )
    )
    print("尝试搜海鲜火锅 ->", d1.decision.value, "|", d1.prompt_to_user)

    d2 = router.route(
        ActionRequest(
            tool_name="send_email",
            risk_level=ToolRiskLevel.HIGH_IRREVERSIBLE,
            params={"to": "laowang@example.com", "body": "周六南山约饭"},
            required_slots=["to", "body"],
            active_memories=memories,
            user_confirmed=False,
        )
    )
    print("尝试直接发邮件 ->", d2.decision.value, "|", d2.prompt_to_user)


if __name__ == "__main__":
    main()
