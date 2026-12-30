"""CLI runner for LongMemEval and built-in temporal-conflict benchmark comparisons."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from personamem_rl.baselines import (
    LettaStyleMemorySystem,
    Mem0StyleMemorySystem,
    PersonaMemAdapter,
)
from personamem_rl.eval import (
    build_builtin_conflict_benchmark,
    download_longmemeval,
    evaluate_systems,
    format_markdown_report,
    load_longmemeval,
)
from personamem_rl.llm import LLMConfig, OpenAICompatClient


def _build_client(args: argparse.Namespace) -> OpenAICompatClient | None:
    if args.offline:
        return None
    env_fallbacks = {
        "gemini": "GEMINI_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "qwen": "DASHSCOPE_API_KEY",
        "openai": "OPENAI_API_KEY",
    }
    api_key = args.api_key or os.getenv(env_fallbacks.get(args.provider, "OPENAI_API_KEY"), "")
    if not api_key:
        raise SystemExit(
            f"Missing API key for provider '{args.provider}'. "
            "Pass --api-key, set the provider env var, or use --offline."
        )
    return OpenAICompatClient(
        LLMConfig(
            provider=args.provider,
            api_key=api_key,
            model=args.model,
            base_url=args.base_url,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PersonaMem-RL vs Mem0 & Letta baselines")
    parser.add_argument("--download", choices=["oracle", "s_cleaned"], default=None)
    parser.add_argument("--dataset", type=str, default=None, help="Path to LongMemEval JSON")
    parser.add_argument("--builtin", action="store_true", help="Run built-in temporal conflict suite")
    parser.add_argument(
        "--categories",
        nargs="*",
        default=["knowledge-update", "temporal-reasoning", "single-session-preference"],
    )
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=["personamem", "mem0", "letta"],
        default=["personamem", "mem0", "letta"],
    )
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--offline", action="store_true", help="Run offline deterministic check")
    parser.add_argument("--judge", action="store_true", help="Use LLM-as-a-Judge scoring")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    if args.download:
        dest = download_longmemeval(split=args.download)
        print(f"Downloaded LongMemEval split '{args.download}' to: {dest}")
        if not args.dataset and not args.builtin:
            args.dataset = str(dest)

    if args.builtin or not args.dataset:
        items = build_builtin_conflict_benchmark()
    else:
        items = load_longmemeval(
            args.dataset,
            categories=args.categories or None,
            limit=args.limit,
        )

    client = _build_client(args)
    registry = {
        "personamem": PersonaMemAdapter(llm_client=client),
        "mem0": Mem0StyleMemorySystem(llm_client=client),
        "letta": LettaStyleMemorySystem(llm_client=client),
    }
    selected_systems = [registry[name] for name in args.systems]
    judge_client = client if (args.judge and client is not None) else None

    report = evaluate_systems(items, selected_systems, judge_client=judge_client)
    md = format_markdown_report(report)
    print(md)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "eval_report.md").write_text(md, encoding="utf-8")
    print(f"\nSaved full reports to {out_dir / 'eval_report.json'} and {out_dir / 'eval_report.md'}")


if __name__ == "__main__":
    main()
