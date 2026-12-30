# PersonaMem-RL

> A lightweight Personal Agent framework featuring **Temporal Mutating Memory** (anti-stale overwrite & active forgetting), **Proactive Safety/Clarification Boundaries**, and **Verifiable Multi-Turn RLVR**.

## Overview

Modern Personal Agents often fail over multi-week conversations due to three bottlenecks:
1. **The Stale Memory Trap**: Naive RAG retrieves conflicting historical facts (e.g., an old home address alongside a new one) or confuses one-off exceptions with permanent user habits.
2. **Uncalibrated Proactivity**: Agents either execute high-risk actions (sending emails, making payments) without confirmation, or repeatedly ask unnecessary clarifying questions.
3. **Privacy & Edge Compute Constraints**: Personal workflows need reliable execution on lightweight 2B–9B models without leaking full raw histories.

`PersonaMem-RL` addresses these through:
- **Temporal Mutating Memory (`src/personamem_rl/memory/`)**: Structured `ADD / OVERWRITE / DECAY / ARCHIVE` memory operations separating `PERMANENT_ROUTINE` preferences from `TRANSIENT_EVENT` exceptions, paired with hard-constraint prioritization and token-budgeted retrieval.
- **Three-State Proactive Boundary (`src/personamem_rl/boundary/`)**: Routes tool actions across `EXECUTE`, `ASK_CLARIFY`, and `CONFIRM_GUARD`.
- **Multi-App Verifiable Sandbox & RLVR (Planned)**: Integration with `AppWorld` (containerized state-backed apps) + `LongMemEval` and two-stage cascaded GRPO via `verl-agent` + `SGLang`.

## Project Structure

```text
PersonaMem-RL/
├── src/personamem_rl/
│   ├── memory/            # Temporal mutating memory schema, mutator & conflict-free retriever
│   └── boundary/          # Proactive clarification & irreversible-action confirmation guard
├── tests/                 # Unit tests for memory evolution, decay & boundary routing
├── examples/              # Runnable CLI simulation demos
├── pyproject.toml
└── README.md
```

## Quick Start

```bash
# 1. Create virtual environment & install editable package with dev tools
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run unit tests
pytest

# 3. Run interactive multi-week memory evolution demo
python examples/demo_memory_evolution.py
```

## Roadmap

- [x] **Step 1**: Temporal mutating memory engine (`ADD / OVERWRITE / DECAY / ARCHIVE`), conflict-free retrieval & unit tests
- [x] **Step 1.5**: Three-state proactive/safety action router (`EXECUTE / ASK_CLARIFY / CONFIRM_GUARD`)
- [ ] **Step 2**: `LongMemEval` evaluation adapter + Streamlit memory-evolution inspector UI
- [ ] **Step 3**: `AppWorld` Docker API integration + lightweight `UserSimulator`
- [ ] **Step 4**: Two-stage Cascaded RLVR (`Qwen3.5-4B` via `verl-agent` + `SGLang`)
