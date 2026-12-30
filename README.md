<div align="center">

# PersonaMem-RL

**A Lightweight Personal Agent Framework with Temporal Mutating Memory, Proactive Safety Boundaries & Verifiable Multi-Turn RLVR**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/Code%20Style-Ruff-black.svg)](https://github.com/astral-sh/ruff)

**English** | [简体中文](README_zh.md) | [日本語](README_ja.md) | [한국어](README_ko.md)

</div>

---

## Why PersonaMem-RL?

Real-world Personal AI Agents operate across weeks and months rather than single turns, where naive RAG + prompt-only assistants frequently break down:

1. **The Stale Memory Trap**: Appending chat chunks causes old preferences (e.g., an outdated city or budget) to collide with updated facts, and one-off exceptions pollute long-term user profiles.
2. **Uncalibrated Proactivity**: Agents either execute irreversible actions (`send_email`, `pay_order`, `delete_file`) without confirmation, or bother users with unnecessary questions.
3. **Edge & Privacy Constraints**: Personal context should stay compact and verifiable so lightweight 2B–9B models can execute safely and affordably.

`PersonaMem-RL` solves these with three tightly coupled layers:

- **Temporal Mutating Memory (`src/personamem_rl/memory/`)**: Separates `PERMANENT_ROUTINE` preferences from `TRANSIENT_EVENT` exceptions via atomic `ADD / OVERWRITE / DECAY / ARCHIVE` operations, automatic supersession of stale facts, TTL expiration, and hard-constraint-first token-budgeted retrieval.
- **Three-State Proactive Boundary (`src/personamem_rl/boundary/`)**: Deterministically gates tool calls across `EXECUTE`, `ASK_CLARIFY` (missing slots or constraint conflict), and `CONFIRM_GUARD` (irreversible high-risk actions), supporting configurable locales (`en` / `zh`).
- **Verifiable Multi-Turn RLVR (Roadmap)**: Connecting `LongMemEval` + `AppWorld` state-backed environments with two-stage cascaded RLVR (`verl-agent` + `SGLang`).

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
```

---

## Project Structure

```text
PersonaMem-RL/
├── src/personamem_rl/
│   ├── memory/            # Schema, temporal mutator & conflict-free retriever
│   └── boundary/          # Three-state proactive clarification & safety router
├── tests/                 # Unit tests for memory evolution, TTL decay & boundary gating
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
- [ ] **Step 2**: `LongMemEval` knowledge-update evaluator + Streamlit memory-evolution inspector UI
- [ ] **Step 3**: `AppWorld` containerized multi-app integration + lightweight `UserSimulator`
- [ ] **Step 4**: Two-stage Cascaded RLVR (`Qwen3.5-4B` via `verl-agent` + `SGLang`)
