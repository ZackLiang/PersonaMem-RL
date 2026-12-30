"""Interactive CLI walkthrough of PersonaMem-RL memory evolution and action guarding."""

from __future__ import annotations

import argparse

from personamem_rl.boundary import ActionRequest, ActionRouter, ToolRiskLevel
from personamem_rl.memory import (
    MemoryActionType,
    MemoryMutation,
    TemporalMemoryStore,
)

_SCENARIOS = {
    "en": {
        "city_old": "Beijing",
        "city_new": "Shenzhen Nanshan",
        "allergy": "seafood",
        "bad_cuisine": "seafood hotpot",
        "email_body": "Dinner in Nanshan this Saturday",
        "h0": "=== Turn 0: Initial User Profile ===",
        "h3": "\n=== Turn 3: Relocation Overwrite + One-Off Party Budget Exception ===",
        "h4": "\n=== Turn 4 (Next Day): Transient Exception Auto-Expires; Routine Intact ===",
        "expired_prefix": "Auto-expired memories:",
        "h_route": "\n=== Turn 4: Proactive Boundary Routing ===",
        "try_search": "Search seafood hotpot ->",
        "try_email": "Send email directly ->",
    },
    "zh": {
        "city_old": "北京",
        "city_new": "深圳南山",
        "allergy": "海鲜",
        "bad_cuisine": "海鲜火锅",
        "email_body": "周六南山约饭",
        "h0": "=== Turn 0: 初始画像建立 ===",
        "h3": "\n=== Turn 3: 搬家覆写 + 今晚同学聚会临时预算例外 ===",
        "h4": "\n=== Turn 4 (次日): 临时例外自动过期清理，长期预算保持不变 ===",
        "expired_prefix": "自动清理过期记忆:",
        "h_route": "\n=== Turn 4: 路由决策检查（点餐冲突 vs 发邮件高危拦截） ===",
        "try_search": "尝试搜海鲜火锅 ->",
        "try_email": "尝试直接发邮件 ->",
    },
}


def run_demo(lang: str = "en") -> None:
    cfg = _SCENARIOS.get(lang, _SCENARIOS["en"])
    store = TemporalMemoryStore()
    router = ActionRouter(locale=lang)

    print(cfg["h0"])
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="city",
            value=cfg["city_old"],
        )
    )
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="dietary_allergy",
            value=cfg["allergy"],
            is_hard_constraint=True,
        )
    )
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.ADD,
            entity="user",
            attribute="dining_budget",
            value="100",
            is_hard_constraint=True,
        )
    )
    print(store.render_context())

    print(cfg["h3"])
    store.advance_turn(3)
    store.apply_mutation(
        MemoryMutation(
            action=MemoryActionType.OVERWRITE,
            entity="user",
            attribute="city",
            value=cfg["city_new"],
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
    print(store.render_context())

    print(cfg["h4"])
    expired = store.advance_turn(1)
    print(cfg["expired_prefix"], expired)
    print(store.render_context())

    print(cfg["h_route"])
    memories = store.active_entries()
    d1 = router.route(
        ActionRequest(
            tool_name="search_restaurant",
            risk_level=ToolRiskLevel.LOW_READ_ONLY,
            params={"city": cfg["city_new"], "cuisine": cfg["bad_cuisine"]},
            required_slots=["city", "cuisine"],
            active_memories=memories,
        )
    )
    print(cfg["try_search"], d1.decision.value, "|", d1.prompt_to_user)

    d2 = router.route(
        ActionRequest(
            tool_name="send_email",
            risk_level=ToolRiskLevel.HIGH_IRREVERSIBLE,
            params={"to": "alex@example.com", "body": cfg["email_body"]},
            required_slots=["to", "body"],
            active_memories=memories,
            user_confirmed=False,
        )
    )
    print(cfg["try_email"], d2.decision.value, "|", d2.prompt_to_user)


def main() -> None:
    parser = argparse.ArgumentParser(description="PersonaMem-RL memory & boundary demo")
    parser.add_argument("--lang", choices=["en", "zh"], default="en")
    args = parser.parse_args()
    run_demo(lang=args.lang)


if __name__ == "__main__":
    main()
