"""Offline unit tests for LLM turn parsing, engine orchestration, and naive baseline."""

from personamem_rl.boundary import ActionDecisionType, ActionRouter
from personamem_rl.llm import NaiveAgentBaseline, PersonaAgentEngine, parse_agent_turn_json
from personamem_rl.memory import TemporalMemoryStore


class _FakeImplicitConflictLLM:
    """Simulates an LLM recognizing implicit relocation and transient exceptions."""

    def __init__(self) -> None:
        self.turn = 0

    def chat(self, messages: list[dict[str, str]], json_mode: bool = False) -> str:
        self.turn += 1
        if self.turn == 1:
            return """```json
{
  "mutations": [
    {"action": "add", "entity": "user", "attribute": "city", "value": "Shanghai", "validity": "permanent_routine"},
    {"action": "add", "entity": "user", "attribute": "dietary_allergy", "value": "seafood", "validity": "permanent_routine", "is_hard_constraint": true}
  ],
  "candidate_action": null,
  "assistant_reply": "Got it, I've saved your location and seafood allergy."
}
```"""
        return """{
  "mutations": [
    {"action": "overwrite", "target_id": "mem_0001", "entity": "user", "attribute": "city", "value": "Beijing", "validity": "permanent_routine"},
    {"action": "decay", "entity": "user", "attribute": "tonight_budget_override", "value": "400", "validity": "transient_event", "ttl_turns": 1}
  ],
  "candidate_action": {
    "tool_name": "send_email",
    "risk_level": "high_irreversible",
    "params": {"to": "alex@example.com", "body": "Team dinner tonight"},
    "required_slots": ["to", "body"]
  },
  "assistant_reply": "Updated city to Beijing and sending email."
}"""


def test_parse_agent_turn_json_handles_fenced_output() -> None:
    raw = """```json
    {"mutations": [{"action": "add", "entity": "user", "attribute": "city", "value": "Tokyo"}], "candidate_action": null, "assistant_reply": "OK"}
    ```"""
    parsed = parse_agent_turn_json(raw)
    assert len(parsed.mutations) == 1
    assert parsed.mutations[0].value == "Tokyo"
    assert parsed.assistant_reply == "OK"


def test_persona_engine_with_fake_llm_and_guard_override() -> None:
    store = TemporalMemoryStore()
    router = ActionRouter(locale="en")
    engine = PersonaAgentEngine(store=store, router=router, llm_client=_FakeImplicitConflictLLM())

    t1 = engine.step("I work in Shanghai and am allergic to seafood.")
    assert len(t1.applied_entry_ids) == 2

    # Turn 2: implicit workplace inference ("Houchangcun" -> Beijing) + transient exception + unconfirmed email
    t2 = engine.step("Daily commute to Houchangcun is tiring; tonight party budget 400, email Alex.", advance_turns=1)
    assert t2.action_decision is not None
    assert t2.action_decision.decision == ActionDecisionType.CONFIRM_GUARD
    assert "confirm" in t2.assistant_reply.lower()

    active_vals = {e.attribute: e.value for e in store.active_entries()}
    assert active_vals["city"] == "Beijing"
    assert active_vals["tonight_budget_override"] == "400"
    assert store.all_entries()[0].superseded is True

    # Next turn: transient budget expires automatically
    store.advance_turn(1)
    active_after = {e.attribute: e.value for e in store.active_entries()}
    assert "tonight_budget_override" not in active_after
    assert active_after["city"] == "Beijing"


def test_offline_fallback_vs_naive_baseline() -> None:
    store = TemporalMemoryStore()
    engine = PersonaAgentEngine(store=store, router=ActionRouter(locale="zh"), llm_client=None)
    naive = NaiveAgentBaseline(llm_client=None)

    engine.step("我住在北京，对海鲜过敏，平时预算 100")
    naive.step("我住在北京，对海鲜过敏，平时预算 100")

    engine.step("我最近搬到深圳南山了，今晚同学聚会例外预算 300", advance_turns=1)
    naive.step("我最近搬到深圳南山了，今晚同学聚会例外预算 300")

    t3 = engine.step("直接帮我发邮件给老王约饭", advance_turns=1)
    n3 = naive.step("直接帮我发邮件给老王约饭")

    assert t3.action_decision is not None
    assert t3.action_decision.decision == ActionDecisionType.CONFIRM_GUARD
    assert "AUTO-EXECUTED WITHOUT CONFIRMATION" in n3["reply"]
