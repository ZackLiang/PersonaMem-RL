<div align="center">

# PersonaMem-RL

**時間的記憶更新・能動的セーフティ境界・検証可能マルチターン強化学習（RLVR）を備えた軽量パーソナルエージェントフレームワーク**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/Code%20Style-Ruff-black.svg)](https://github.com/astral-sh/ruff)

[English](README.md) | [简体中文](README_zh.md) | **日本語** | [한국어](README_ko.md)

</div>

---

## PersonaMem-RL について

長期間（数週間〜数ヶ月）にわたって動作するパーソナル AI エージェントでは、従来の単純な RAG やプロンプト制御だけでは次の問題が発生します。

1. **古い記憶の罠（Stale Memory Trap）**：会話履歴を追記し続けると、古い情報（旧住所・旧予算など）と最新情報が競合し、一時的な例外が長期的な習慣を汚染します。
2. **能動性と安全境界の不均衡**：不足情報の確認や高リスク操作（メール送信・決済・ファイル削除）において、確認なしで実行してしまったり、逆に不要な質問を繰り返したりします。
3. **エッジ・プライバシー制約**：個人データはコンパクトかつ検証可能な状態に保ち、2B〜9B クラスの軽量モデルでも安全に動作させる必要があります。

`PersonaMem-RL` は以下の 3 つのレイヤーでこれらを解決します：

- **時間的記憶更新エンジン（`src/personamem_rl/memory/`）**：長期習慣（`PERMANENT_ROUTINE`）と一時的イベント（`TRANSIENT_EVENT`）を明確に分離し、`ADD / OVERWRITE / DECAY / ARCHIVE` による上書き管理、TTL による自動忘却、ハード制約優先のトークン予算付き検索を提供します。
- **3状態の能動的境界ルーター（`src/personamem_rl/boundary/`）**：ツール呼び出しを `EXECUTE`（実行）、`ASK_CLARIFY`（不足情報・制約違反の確認）、`CONFIRM_GUARD`（不可逆操作の承認ガード）へ制御します（`en` / `zh` ロケール対応）。
- **検証可能マルチターン RLVR（予定）**：`LongMemEval` および `AppWorld` 環境と接続し、`verl-agent` + `SGLang` による 2 段階カスケード RLVR を統合します。

---

## クイックスタート

```bash
git clone https://github.com/ZackLiang/PersonaMem-RL.git
cd PersonaMem-RL

pip install -e ".[dev]"
pytest -v

python examples/demo_memory_evolution.py --lang en
python examples/demo_memory_evolution.py --lang zh
```

---

## ロードマップ

- [x] **Step 1**：時間的記憶更新エンジン（`ADD / OVERWRITE / DECAY / ARCHIVE`）と単体テスト
- [x] **Step 1.5**：3状態境界ルーター（`EXECUTE / ASK_CLARIFY / CONFIRM_GUARD`）と多言語対応
- [ ] **Step 2**：`LongMemEval` 評価アダプタ + Streamlit 記憶可視化インスペクタ
- [ ] **Step 3**：`AppWorld` Docker 環境統合 + 軽量 `UserSimulator`
- [ ] **Step 4**：`verl-agent` + `SGLang` による `Qwen3.5-4B` 2段階カスケード RLVR
