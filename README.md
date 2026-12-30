<div align="center">

# PersonaMem-RL

**A Lightweight Personal Agent Framework with Temporal Mutating Memory, Proactive Safety Boundaries & Verifiable Multi-Turn RLVR**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/Code%20Style-Ruff-black.svg)](https://github.com/astral-sh/ruff)

**English** | [简体中文](README_zh.md) | [日本語](README_ja.md) | [한국어](README_ko.md)

</div>

---

## Why PersonaMem-RL? (vs. Existing Personal Agents)

Existing Personal Agent and agent-memory frameworks (**Mem0**, **Letta / MemGPT**, **Zep / Graphiti**, **LangMem**) have made major strides beyond naive RAG, yet real-world multi-week deployment on lightweight models still hits three structural bottlenecks:

1. **Routine vs. Transient Confusion & In-Place Overwrite Blind Spots**
   - Systems like **Mem0** rely on prompt-driven LLM extraction at write time and often update facts in place—meaning one-off exceptions (e.g., *"splurge $300 for tonight's party"*) can overwrite long-term budgets, or historical audit trails are lost.
   - **Zep / Graphiti** handle bi-temporal fact invalidation via Temporal Knowledge Graphs, but require heavy graph extraction/infrastructure overhead that is costly for edge/local 2B–9B deployment.
2. **Small-Model Fragility in Autonomous Memory Editing & Action Boundaries**
   - **Letta (MemGPT)** lets agents autonomously edit core/archival memory via prompting, which requires a heavy runtime and easily suffers from **Misevolution / core-memory corruption** when driven by 2B–9B models without RL alignment.
   - Moreover, pure memory layers (**Mem0 / LangMem / Zep**) leave **proactive clarification vs. irreversible-action guarding** uncoupled from memory state.
3. **Lack of End-to-End RLVR over Memory + Multi-App Execution**
   - Most personal-agent memory stacks optimize extraction prompts heuristically instead of training compact models end-to-end with **verifiable rewards** across memory updates, hard user constraints, and state-backed tool execution.

### How PersonaMem-RL Compares

| Capability | Mem0 / LangMem | Zep / Graphiti | Letta (MemGPT) | **PersonaMem-RL (Ours)** |
| :--- | :--- | :--- | :--- | :--- |
| **Core Mechanism** | Vector + optional graph extraction | Bi-temporal Knowledge Graph | OS-style virtual memory runtime | **Typed atomic mutator + RLVR policy** |
| **Routine vs. Transient Separation** | Prompt-dependent; risk of in-place overwrite | Temporal edges, heavy ingestion | Manual paging by agent prompt | **Explicit `PERMANENT_ROUTINE` vs. `TRANSIENT_EVENT` + auto-TTL** |
| **Stale Fact & Audit Control** | Update-in-place may lose history | Strong edge invalidation | Agent-managed, prone to drift on small LLMs | **Non-destructive `superseded` links + audit log** |
| **Proactive Safety Boundary** | Out of scope (memory layer only) | Out of scope (memory layer only) | Tool-level only | **Coupled `EXECUTE / ASK_CLARIFY / CONFIRM_GUARD` router** |
| **Small-Model (2B–9B) Alignment** | Relies on strong LLM APIs | High extraction token overhead | Sensitive to prompt compliance | **Two-stage Cascaded RLVR (`verl-agent` + `SGLang`)** |

---

## Architecture

```text
User / Environment
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│  Three-State Proactive Boundary (ActionRouter)           │
│  EXECUTE  │  ASK_CLARIFY (Slots/Conflict)  │  CONFIRM_GUARD
└──────┬───────────────────────────────────────────▲───────┘
       │                                           │
       ▼                                           │ Active Memories
┌──────────────────────────────────────────────────┴───────┐
│  Temporal Mutating Memory Engine (TemporalMemoryStore)   │
│  • ADD / OVERWRITE (supersedes stale permanent facts)    │
│  • DECAY / TTL (transient exceptions auto-expire)        │
│  • Hard-Constraint Priority & Token-Budget Retrieval     │
└──────────────────────────────────────────────────────────┘
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/ZackLiang/PersonaMem-RL.git
cd PersonaMem-RL

# 2. Install in editable mode with dev dependencies
pip install -e ".[dev]"

# 3. Run unit tests
pytest -v

# 4. Run the interactive multi-turn memory & safety demo (English or Chinese)
python examples/demo_memory_evolution.py --lang en
python examples/demo_memory_evolution.py --lang zh

# 5. Launch the interactive side-by-side Streamlit Inspector UI
pip install -e ".[inspector]"
streamlit run app/inspector.py

# 6. Run automated baseline comparison (built-in conflict suite or LongMemEval)
python scripts/run_longmemeval.py --builtin --offline
# With Gemini API on LongMemEval:
# python scripts/run_longmemeval.py --download oracle --limit 30 --provider gemini --judge
```

---

## Project Structure

```text
PersonaMem-RL/
├── app/
│   └── inspector.py       # Interactive side-by-side Streamlit inspector UI
├── src/personamem_rl/
│   ├── memory/            # Schema, temporal mutator & conflict-free retriever
│   ├── boundary/          # Three-state proactive clarification & safety router
│   ├── llm/               # OpenAI/Gemini-compatible client, extractor & baseline
│   ├── baselines/         # Mem0-style & Letta-style memory adapters
│   └── eval/              # LongMemEval loader, built-in conflict suite & scorer
├── scripts/               # Evaluation CLI runners (`run_longmemeval.py`)
├── tests/                 # Unit tests for memory evolution, extractor, baselines & eval
├── examples/              # Bilingual CLI walkthrough (--lang en / zh)
├── LICENSE
├── pyproject.toml
├── README.md
├── README_zh.md
├── README_ja.md
└── README_ko.md
```

---

## Roadmap

- [x] **Step 1**: Temporal mutating memory (`ADD / OVERWRITE / DECAY / ARCHIVE`), conflict-free retrieval & unit tests
- [x] **Step 1.5**: Three-state proactive boundary router (`EXECUTE / ASK_CLARIFY / CONFIRM_GUARD`) with bilingual support
- [x] **Step 2a**: OpenAI/Gemini-compatible memory extractor + side-by-side Streamlit inspector UI
- [x] **Step 2b**: `LongMemEval` evaluator + `Mem0`-style & `Letta`-style baseline adapters (`scripts/run_longmemeval.py`)
- [ ] **Step 3**: `AppWorld` containerized multi-app integration + lightweight `UserSimulator`
- [ ] **Step 3**: `AppWorld` containerized multi-app integration + lightweight `UserSimulator`
- [ ] **Step 4**: Two-stage Cascaded RLVR (`Qwen3.5-4B` via `verl-agent` + `SGLang`)
