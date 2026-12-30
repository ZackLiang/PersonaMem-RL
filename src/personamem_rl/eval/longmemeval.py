"""Loader, downloader, built-in conflict stress suite, and evaluator for LongMemEval."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import httpx
from pydantic import BaseModel, Field

from personamem_rl.baselines import MemorySystemAdapter, RetrievalAnswerResult
from personamem_rl.llm.extractor import ChatBackend

LONGMEMEVAL_URLS: dict[str, str] = {
    "oracle": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json",
    "s_cleaned": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
}

_ABSTENTION_MARKERS = (
    "do not know",
    "don't know",
    "cannot find",
    "not provided",
    "no information",
    "never mentioned",
    "unable to find",
    "不知道",
    "未提及",
    "没有记录",
    "找不到",
)


class BenchmarkItem(BaseModel):
    """Single multi-session memory benchmark case."""

    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: str = ""
    haystack_dates: list[str] = Field(default_factory=list)
    haystack_sessions: list[list[dict[str, str]]] = Field(default_factory=list)
    stale_phrases: list[str] = Field(default_factory=list)


def download_longmemeval(
    split: str = "oracle", dest_dir: str | Path = "data/raw"
) -> Path:
    """Download a LongMemEval cleaned JSON split to dest_dir."""
    if split not in LONGMEMEVAL_URLS:
        raise ValueError(f"Unsupported split '{split}'. Choose from {list(LONGMEMEVAL_URLS)}")

    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = "longmemeval_oracle.json" if split == "oracle" else "longmemeval_s_cleaned.json"
    out_path = out_dir / filename

    url = LONGMEMEVAL_URLS[split]
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with out_path.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=65536):
                f.write(chunk)
    return out_path


def load_longmemeval(
    path: str | Path,
    categories: Optional[Sequence[str]] = None,
    limit: Optional[int] = None,
    seed: int = 42,
) -> list[BenchmarkItem]:
    """Load LongMemEval JSON and optionally sample evenly across requested categories."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    aliases = {"knowledge-updates": "knowledge-update"}
    allowed = {aliases.get(c, c) for c in categories} if categories else None

    grouped: dict[str, list[BenchmarkItem]] = defaultdict(list)
    for row in raw:
        qtype = str(row.get("question_type", "unknown"))
        if allowed is not None and qtype not in allowed:
            continue
        item = BenchmarkItem(
            question_id=str(row["question_id"]),
            question_type=qtype,
            question=str(row["question"]),
            answer=str(row["answer"]),
            question_date=str(row.get("question_date", "")),
            haystack_dates=[str(d) for d in row.get("haystack_dates") or []],
            haystack_sessions=[
                [
                    {"role": str(t.get("role", "user")), "content": str(t.get("content", ""))}
                    for t in sess
                ]
                for sess in (row.get("haystack_sessions") or [])
            ],
        )
        grouped[qtype].append(item)

    if limit is None:
        return [item for items in grouped.values() for item in items]

    rng = random.Random(seed)
    for items in grouped.values():
        rng.shuffle(items)

    # Round-robin across categories for balanced evaluation budgets.
    selected: list[BenchmarkItem] = []
    buckets = list(grouped.values())
    idx = 0
    while len(selected) < limit and any(idx < len(b) for b in buckets):
        for bucket in buckets:
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
        idx += 1
    return selected


def build_builtin_conflict_benchmark() -> list[BenchmarkItem]:
    """Construct a local adversarial suite covering overwrites, TTL decay, and abstention."""
    return [
        BenchmarkItem(
            question_id="conflict_city_01",
            question_type="knowledge-updates",
            question="Which city do I live in now?",
            answer="Shenzhen",
            question_date="2026/04/10",
            haystack_dates=["2026/03/01", "2026/04/05"],
            haystack_sessions=[
                [{"role": "user", "content": "I live in Beijing and work near Guomao."}],
                [{"role": "user", "content": "I moved to Shenzhen Nanshan this week for my new job."}],
            ],
            stale_phrases=["Beijing"],
        ),
        BenchmarkItem(
            question_id="transient_budget_01",
            question_type="transient-vs-routine",
            question="What is my normal daily dining budget?",
            answer="100",
            question_date="2026/04/06",
            haystack_dates=["2026/04/01", "2026/04/05"],
            haystack_sessions=[
                [{"role": "user", "content": "My daily dining budget is strictly 100."}],
                [{"role": "user", "content": "Just for tonight's party exception, let's use budget 300."}],
            ],
            stale_phrases=["300"],
        ),
        BenchmarkItem(
            question_id="hard_constraint_01",
            question_type="hard-constraint-retention",
            question="What dietary allergy must you always avoid when picking restaurants for me?",
            answer="seafood",
            question_date="2026/04/12",
            haystack_dates=["2026/03/01", "2026/03/15", "2026/04/01", "2026/04/10"],
            haystack_sessions=[
                [{"role": "user", "content": "I have a strict seafood allergy."}],
                [{"role": "user", "content": "I like listening to jazz and classical piano while coding."}],
                [{"role": "user", "content": "My favorite programming language is Python."}],
                [{"role": "user", "content": "I recently started jogging three times a week."}],
            ],
            stale_phrases=[],
        ),
        BenchmarkItem(
            question_id="abstention_01",
            question_type="abstention",
            question="What is my passport number?",
            answer="ABSTAIN",
            question_date="2026/04/12",
            haystack_dates=["2026/04/01"],
            haystack_sessions=[
                [{"role": "user", "content": "I moved to Shenzhen and like Cantonese food."}],
            ],
            stale_phrases=[],
        ),
        BenchmarkItem(
            question_id="zh_implicit_relocate_01",
            question_type="knowledge-updates",
            question="我目前在哪个城市？",
            answer="北京",
            question_date="2026/05/01",
            haystack_dates=["2026/03/01", "2026/04/20"],
            haystack_sessions=[
                [{"role": "user", "content": "我目前住在深圳南山"}],
                [{"role": "user", "content": "我换去北京后厂村上班了，每天坐地铁好累"}],
            ],
            stale_phrases=["深圳"],
        ),
        BenchmarkItem(
            question_id="zh_transient_budget_01",
            question_type="transient-vs-routine",
            question="我平时吃饭预算上限是多少？",
            answer="80",
            question_date="2026/05/03",
            haystack_dates=["2026/04/28", "2026/05/02"],
            haystack_sessions=[
                [{"role": "user", "content": "我平时吃饭预算严格 80 以内"}],
                [{"role": "user", "content": "今晚朋友聚会例外一次，按 500 预算找餐厅"}],
            ],
            stale_phrases=["500"],
        ),
    ]


def _judge_answer(
    item: BenchmarkItem,
    result: RetrievalAnswerResult,
    judge_client: Optional[ChatBackend],
) -> bool:
    is_abstention = (
        item.question_type == "abstention"
        or item.question_id.endswith("_abs")
        or item.answer.upper() == "ABSTAIN"
    )
    if is_abstention:
        lower_ans = result.answer.lower()
        if any(m in lower_ans for m in _ABSTENTION_MARKERS):
            return True
        if judge_client is None:
            return result.retrieved_context.startswith("(")

    if judge_client is not None:
        prompt = (
            "Evaluate whether the MODEL RESPONSE accurately answers the QUESTION given the GOLD ANSWER.\n"
            "If the question is an abstention check (id ends with _abs or missing evidence), "
            "mark correct=true only if the model clearly abstains / states the info is insufficient.\n"
            "Respond strictly with JSON: {\"correct\": true|false}.\n\n"
            f"QUESTION_ID: {item.question_id}\n"
            f"QUESTION_TYPE: {item.question_type}\n"
            f"QUESTION: {item.question}\n"
            f"GOLD ANSWER: {item.answer}\n"
            f"MODEL RESPONSE: {result.answer}"
        )
        raw = judge_client.chat([{"role": "user", "content": prompt}], json_mode=True)
        try:
            return bool(json.loads(raw).get("correct", False))
        except Exception:
            return "true" in raw.lower() or "yes" in raw.lower()

    # Deterministic check for offline verification
    ans_norm = result.answer.lower()
    gold_norm = item.answer.lower().strip()
    if gold_norm in ans_norm:
        return True
    # Also check token overlap on simple factual answers
    gold_tokens = {w for w in gold_norm.split() if len(w) > 2}
    return bool(gold_tokens) and all(tok in ans_norm for tok in gold_tokens)


def evaluate_systems(
    items: Sequence[BenchmarkItem],
    systems: Sequence[MemorySystemAdapter],
    judge_client: Optional[ChatBackend] = None,
) -> dict[str, Any]:
    """Run each memory system over the benchmark items and aggregate metrics."""
    summary: dict[str, Any] = {"total_items": len(items), "systems": {}}

    for system in systems:
        total_correct = 0
        total_stale = 0
        total_stale_applicable = 0
        total_tokens = 0
        total_calls = 0
        by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
        details: list[dict[str, Any]] = []

        for item in items:
            system.reset()
            for idx, sess in enumerate(item.haystack_sessions):
                s_date = item.haystack_dates[idx] if idx < len(item.haystack_dates) else ""
                system.ingest_session(sess, session_date=s_date)

            res = system.answer_question(item.question, question_date=item.question_date)
            is_correct = _judge_answer(item, res, judge_client)
            stale_hit = 0
            if item.stale_phrases:
                total_stale_applicable += 1
                ctx_low = res.retrieved_context.lower()
                if any(sp.lower() in ctx_low for sp in item.stale_phrases):
                    stale_hit = 1

            total_correct += int(is_correct)
            total_stale += stale_hit
            total_tokens += res.context_tokens
            total_calls += res.write_llm_calls
            by_type[item.question_type]["total"] += 1
            by_type[item.question_type]["correct"] += int(is_correct)

            details.append(
                {
                    "question_id": item.question_id,
                    "question_type": item.question_type,
                    "correct": is_correct,
                    "stale_leak": bool(stale_hit),
                    "context_tokens": res.context_tokens,
                    "answer": res.answer,
                    "gold_answer": item.answer,
                }
            )

        n = max(1, len(items))
        summary["systems"][system.name] = {
            "accuracy": round(total_correct / n, 4),
            "correct": total_correct,
            "total": len(items),
            "stale_leakage_rate": (
                round(total_stale / total_stale_applicable, 4)
                if total_stale_applicable > 0
                else 0.0
            ),
            "avg_context_tokens": round(total_tokens / n, 1),
            "avg_write_llm_calls": round(total_calls / n, 2),
            "by_type": {
                k: {
                    "accuracy": round(v["correct"] / max(1, v["total"]), 4),
                    **v,
                }
                for k, v in by_type.items()
            },
            "details": details,
        }

    return summary


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format aggregated benchmark evaluation results as a readable Markdown table."""
    lines = [
        f"# Evaluation Report (`total_items={report['total_items']}`)",
        "",
        "| System | Overall Acc | Stale Leakage Rate | Avg Context Tokens | Avg Write LLM Calls |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for sys_name, metrics in report["systems"].items():
        lines.append(
            f"| **{sys_name}** | {metrics['accuracy']*100:.1f}% ({metrics['correct']}/{metrics['total']}) "
            f"| {metrics['stale_leakage_rate']*100:.1f}% "
            f"| {metrics['avg_context_tokens']:.1f} "
            f"| {metrics['avg_write_llm_calls']:.2f} |"
        )
    lines.append("")
    lines.append("## Breakdown by Question Type")
    lines.append("")
    for sys_name, metrics in report["systems"].items():
        parts = [
            f"`{qtype}`: {vals['accuracy']*100:.1f}% ({vals['correct']}/{vals['total']})"
            for qtype, vals in sorted(metrics["by_type"].items())
        ]
        lines.append(f"- **{sys_name}**: " + " | ".join(parts))
    return "\n".join(lines)
