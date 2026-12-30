"""Tests for LongMemEval loading, timestamps, and Mem0/Letta baseline comparisons."""

from __future__ import annotations

import json
from pathlib import Path

from personamem_rl.baselines import (
    LettaStyleMemorySystem,
    Mem0StyleMemorySystem,
    PersonaMemAdapter,
)
from personamem_rl.eval import (
    build_builtin_conflict_benchmark,
    evaluate_systems,
    format_markdown_report,
    load_longmemeval,
)


def test_load_longmemeval_balanced_categories(tmp_path: Path) -> None:
    sample = [
        {
            "question_id": f"q_{i}",
            "question_type": qtype,
            "question": f"Question {i}?",
            "answer": f"Ans {i}",
            "question_date": "2026/05/01",
            "haystack_dates": ["2026/04/01"],
            "haystack_sessions": [[{"role": "user", "content": f"Fact {i}"}]],
        }
        for i, qtype in enumerate(
            [
                "knowledge-update",
                "knowledge-update",
                "temporal-reasoning",
                "temporal-reasoning",
                "single-session-preference",
            ]
        )
    ]
    p = tmp_path / "longmemeval_sample.json"
    p.write_text(json.dumps(sample), encoding="utf-8")

    items = load_longmemeval(
        p, categories=["knowledge-update", "temporal-reasoning", "single-session-preference"], limit=3
    )
    assert len(items) == 3
    assert {item.question_type for item in items} == {
        "knowledge-update",
        "temporal-reasoning",
        "single-session-preference",
    }


def test_timestamps_persisted_across_sessions() -> None:
    adapter = PersonaMemAdapter(llm_client=None)
    adapter.ingest_session(
        [{"role": "user", "content": "I live in Beijing"}],
        session_date="2026/03/01",
    )
    res = adapter.answer_question("Where do I live?", question_date="2026/03/10")
    assert "@ 2026/03/01" in res.retrieved_context


def test_builtin_benchmark_personamem_beats_baselines_on_conflicts() -> None:
    items = build_builtin_conflict_benchmark()
    systems = [
        PersonaMemAdapter(llm_client=None),
        Mem0StyleMemorySystem(llm_client=None),
        LettaStyleMemorySystem(llm_client=None, max_core_tokens=60),
    ]
    report = evaluate_systems(items, systems)

    pm = report["systems"]["personamem"]
    m0 = report["systems"]["mem0_style"]
    lt = report["systems"]["letta_style"]

    assert pm["accuracy"] == 1.0
    assert pm["stale_leakage_rate"] == 0.0
    # Baselines should exhibit lower accuracy or stale leakage on overwrite/transient conflicts.
    assert m0["accuracy"] < pm["accuracy"] or m0["stale_leakage_rate"] > 0.0
    assert lt["stale_leakage_rate"] > 0.0

    md = format_markdown_report(report)
    assert "personamem" in md
    assert "mem0_style" in md
    assert "letta_style" in md
