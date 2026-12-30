<div align="center">

# PersonaMem-RL

**具备时序演化记忆、主动安全边界与可验证多轮强化学习（RLVR）的轻量化 Personal Agent 框架**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/Code%20Style-Ruff-black.svg)](https://github.com/astral-sh/ruff)

[English](README.md) | **简体中文** | [日本語](README_ja.md) | [한국어](README_ko.md)

</div>

---

## 为什么做 PersonaMem-RL？

真实的个人助理（Personal Agent）需要在跨周、跨月的长周期对话中稳定服务，而传统的“普通 RAG + 纯 Prompt”方案通常会遇到三大瓶颈：

1. **陈旧记忆陷阱（Stale Memory Trap）**：只增不删的聊天切片会导致旧偏好（如旧住址、旧预算）与最新状态打架，同时容易把“一次性例外”误固化为“长期习惯”。
2. **主动性与安全边界失衡**：面对缺失信息或高危不可逆操作（如发邮件、付款、删文件），模型要么静默越权闯祸，要么步步反问打扰用户。
3. **端侧与隐私算力约束**：个人私密上下文应保持精简、结构化、可验证，让 2B~9B 轻量级模型也能低成本安全执行。

`PersonaMem-RL` 通过三层核心设计解决上述问题：

- **时序演化记忆引擎（`src/personamem_rl/memory/`）**：显式区分 `PERMANENT_ROUTINE`（长期习惯）与 `TRANSIENT_EVENT`（临时事件），通过 `ADD / OVERWRITE / DECAY / ARCHIVE` 原子操作实现旧事实自动覆盖标记、临时例外到期自动衰减遗忘，以及硬约束优先的固定 Token 预算检索。
- **三态主动安全护栏（`src/personamem_rl/boundary/`）**：将工具调用路由至 `EXECUTE`（放行执行）、`ASK_CLARIFY`（缺失关键槽位或触及禁忌冲突时主动追问）与 `CONFIRM_GUARD`（高危不可逆动作人工确认拦截），支持中英文双语提示配置（`en` / `zh`）。
- **可验证多轮 RLVR（规划中）**：接入 `LongMemEval` 与 `AppWorld` 真实状态数据库环境，基于 `verl-agent` + `SGLang` 运行两阶段级联强化学习。

---

## 核心架构

```text
用户 / 外部环境
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│  三态主动安全边界路由器 (ActionRouter)                      │
│  EXECUTE (放行) │ ASK_CLARIFY (追问/冲突) │ CONFIRM_GUARD │
└──────┬───────────────────────────────────────────▲───────┘
       │                                           │
       ▼                                           │ 活跃记忆注入
┌──────────────────────────────────────────────────┴───────┐
│  时序演化记忆引擎 (TemporalMemoryStore)                    │
│  • ADD / OVERWRITE（新状态自动覆写屏蔽旧长期事实）           │
│  • DECAY / TTL（一次性临时例外到期自动过期归档）              │
│  • 硬约束优先（Hard Constraint First）与固定 Token 预算裁剪  │
└──────────────────────────────────────────────────────────┘
```

---

## 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/ZackLiang/PersonaMem-RL.git
cd PersonaMem-RL

# 2. 安装可编辑包及测试依赖
pip install -e ".[dev]"

# 3. 运行单元测试
pytest -v

# 4. 运行双语记忆演化与边界拦截演示
python examples/demo_memory_evolution.py --lang zh
python examples/demo_memory_evolution.py --lang en
```

---

## 项目结构

```text
PersonaMem-RL/
├── src/personamem_rl/
│   ├── memory/            # 记忆数据结构、时序覆写器与无冲突检索器
│   └── boundary/          # 三态主动追问与高危操作拦截护栏
├── tests/                 # 覆盖记忆覆写、TTL 衰减、预算裁剪与三态路由的单元测试
├── examples/              # 支持 --lang en / zh 的交互式命令行演示
├── LICENSE
├── pyproject.toml
├── README.md
├── README_zh.md
├── README_ja.md
└── README_ko.md
```

---

## 开发路线图

- [x] **Step 1**：时序演化记忆引擎（`ADD / OVERWRITE / DECAY / ARCHIVE`）、无冲突检索与单元测试
- [x] **Step 1.5**：三态主动边界路由器（`EXECUTE / ASK_CLARIFY / CONFIRM_GUARD`）与双语本地化支持
- [ ] **Step 2**：接入 `LongMemEval` 知识更新评测 + Streamlit 记忆演化透视界面
- [ ] **Step 3**：Docker 容器化接入 `AppWorld` 多应用沙箱 + 轻量 `UserSimulator`
- [ ] **Step 4**：基于 `verl-agent` + `SGLang` 的 `Qwen3.5-4B` 两阶段级联 RLVR 训练闭环
