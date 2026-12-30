<div align="center">

# PersonaMem-RL

**具备时序演化记忆、主动安全边界与可验证多轮强化学习（RLVR）的轻量化 Personal Agent 框架**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/Code%20Style-Ruff-black.svg)](https://github.com/astral-sh/ruff)

[English](README.md) | **简体中文** | [日本語](README_ja.md) | [한국어](README_ko.md)

</div>

---

## 为什么做 PersonaMem-RL？（对比现有 Personal Agent 方案）

当前的个人助理与 Agent 记忆系统（如 **Mem0**、**Letta / MemGPT**、**Zep / Graphiti**、**LangMem**）已经远远超越了早期的简单 RAG，但在端侧轻量模型（2B~9B）和跨周长周期实战中，依然存在三个结构性痛点：

1. **长期习惯与瞬时例外混淆、以及原地覆写盲区**
   - 以 **Mem0** 为代表的抽取式记忆层依赖写入时调强模型做 Prompt 提取并就地更新（Update-in-place），容易把“今晚朋友聚会例外吃 300 块”直接覆写进长期预算，或丢失旧状态演化审计链；
   - **Zep / Graphiti** 通过双时态知识图谱（Temporal KG）追踪事实失效，但每轮都拆解实体与关系边带来了高昂的图谱基建与 Token 写入成本，不适合轻量本地部署。
2. **小模型自编辑记忆易“错进化”，且记忆与安全决策脱节**
   - **Letta (MemGPT)** 让 Agent 靠提示词自主读写 Core/Archival Memory，Runtime 较重，且脱离强闭源模型后，4B~9B 小模型极易**误删硬约束或将幻觉固化进记忆（Misevolution）**；
   - 同时，**Mem0 / LangMem / Zep** 等纯记忆中间件不负责工具执行前的“缺槽追问 vs 不可逆高危确认”边界控制。
3. **缺少“记忆更新 + 主动边界 + 多 App 执行”的端到端 RLVR 闭环**
   - 现有方案大多停留在启发式 Prompt 调优，缺乏基于真实状态环境的可验证奖励（RLVR）来端到端约束轻量模型。

### 与现有主流 Personal Agent / 记忆框架对比

| 维度 | Mem0 / LangMem | Zep / Graphiti | Letta (MemGPT) | **PersonaMem-RL（本项目）** |
| :--- | :--- | :--- | :--- | :--- |
| **核心机制** | 向量 + 可选图谱抽取 | 双时态知识图谱 | 类 OS 虚拟内存运行时 | **强类型原子记忆变异 + RLVR 策略** |
| **长期习惯 vs 瞬时例外** | 依赖 Prompt，易就地误覆盖 | 时态边追踪，但写入重 | Agent 自主分页，易混淆 | **显式区分 `PERMANENT_ROUTINE` 与 `TRANSIENT_EVENT` + 自动 TTL** |
| **陈旧事实与审计追踪** | 就地更新易丢失变化历史 | 边失效机制较强 | 自主覆写易在小模型上出错 | **无损 `superseded` 链式标记 + 完整审计日志** |
| **主动追问与安全护栏** | 不涉及（仅做记忆存储层） | 不涉及（仅做记忆存储层） | 仅偏工具调用层面 | **记忆联动 `EXECUTE / ASK_CLARIFY / CONFIRM_GUARD` 三态路由** |
| **轻量模型（2B~9B）适配** | 强依赖外部强模型抽取 | 写入端实体抽取 Token 开销高 | 强依赖指令遵循稳定性 | **两阶段级联 RLVR（`verl-agent` + `SGLang`）专门对齐小模型** |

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

# 5. 启动左右对照版 Streamlit 实时记忆透视台
pip install -e ".[inspector]"
streamlit run app/inspector.py

# 6. 运行自动化对比评测（内置冲突集或 LongMemEval）
python scripts/run_longmemeval.py --builtin --offline
# 使用 Gemini API 跑 LongMemEval（需设置 GEMINI_API_KEY）：
# python scripts/run_longmemeval.py --download oracle --limit 30 --provider gemini --judge
```

---

## 项目结构

```text
PersonaMem-RL/
├── app/
│   └── inspector.py       # 左右对照版 Streamlit 实时记忆演化透视台
├── src/personamem_rl/
│   ├── memory/            # 记忆数据结构、时序覆写器与无冲突检索器
│   ├── boundary/          # 三态主动追问与高危操作拦截护栏
│   ├── llm/               # 兼容 Gemini/DeepSeek/Qwen 的抽取器与基线对照
│   ├── baselines/         # Mem0 风格与 Letta 风格对照适配器
│   └── eval/              # LongMemEval 加载器、内置冲突集与自动化打分器
├── scripts/               # 批量评测脚本（`run_longmemeval.py`）
├── tests/                 # 覆盖记忆覆写、LLM 解析、基线评测与三态路由的单元测试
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
- [x] **Step 2a**：兼容 Gemini/OpenAI 的自动记忆抽取器 + 左右对照版 Streamlit 实时透视界面
- [x] **Step 2b**：接入 `LongMemEval` 与 `Mem0` / `Letta` 风格基线对照评测脚本（`scripts/run_longmemeval.py`）
- [ ] **Step 3**：云端/Docker 接入 `AppWorld` 多应用沙箱 + 轻量 `UserSimulator`
- [ ] **Step 3**：Docker 容器化接入 `AppWorld` 多应用沙箱 + 轻量 `UserSimulator`
- [ ] **Step 4**：基于 `verl-agent` + `SGLang` 的 `Qwen3.5-4B` 两阶段级联 RLVR 训练闭环
