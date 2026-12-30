<div align="center">

# PersonaMem-RL

**時間的記憶更新・能動的セーフティ境界・検証可能マルチターン強化学習（RLVR）を備えた軽量パーソナルエージェントフレームワーク**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/Code%20Style-Ruff-black.svg)](https://github.com/astral-sh/ruff)

[English](README.md) | [简体中文](README_zh.md) | **日本語** | [한국어](README_ko.md)

</div>

---

## なぜ PersonaMem-RL なのか？（既存の Personal Agent との比較）

既存のパーソナルエージェントやメモリ層（**Mem0**、**Letta / MemGPT**、**Zep / Graphiti**、**LangMem**）は初期の単純な RAG を大きく超えていますが、軽量モデル（2B〜9B）や数週間にわたる実運用では依然として次の課題が残っています。

1. **長期習慣と一時的例外の混同・インプレース上書きの盲点**
   - **Mem0** などは書き込み時のプロンプト抽出・上書きに依存するため、「今夜の飲み会だけ例外」といった一時的な発話が長期予算を上書きしたり、更新履歴が失われたりしやすい問題があります。
   - **Zep / Graphiti** は Temporal KG で時系列の無効化を扱えますが、全会話をエンティティとエッジに分解するため運用コストとトークン消費が大きく、軽量なローカル環境には不向きです。
2. **軽量モデルにおける自己編集の不安定さと安全境界の分断**
   - **Letta (MemGPT)** はエージェント自身がプロンプトでメモリを書き換える構造上、ランタイムが重く、2B〜9B クラスの小規模モデルでは重要な制約を誤って消去・改変するリスク（Misevolution）が高まります。
   - また **Mem0 / LangMem / Zep** はメモリ管理層に特化しており、実行前の「不足情報の確認 vs 不可逆アクションの承認ガード」と連動していません。
3. **記憶更新とマルチアプリ実行をつなぐエンドツーエンド RLVR の不在**
   - 既存システムの多くはプロンプト設計に依存しており、実環境の状態検証を報酬とする強化学習（RLVR）で軽量モデルを直接最適化する仕組みが不足しています。

### 既存フレームワークとの比較

| 比較項目 | Mem0 / LangMem | Zep / Graphiti | Letta (MemGPT) | **PersonaMem-RL（本プロジェクト）** |
| :--- | :--- | :--- | :--- | :--- |
| **コア機構** | ベクトル + グラフ抽出 | 双時間ナレッジグラフ | OS 型仮想メモリランタイム | **型付き原子メモリ更新 + RLVR 最適化** |
| **長期習慣 vs 一時的例外** | プロンプト依存・誤上書きリスク | 時間エッジ管理（高コスト） | 自律ページング依存 | **`PERMANENT_ROUTINE` と `TRANSIENT_EVENT` の明示分離 + TTL** |
| **古い事実の無効化と監査** | インプレース更新で履歴喪失の恐れ | 強力なエッジ無効化 | 小規模モデルでは破損リスク | **非破壊 `superseded` リンク + 監査ログ** |
| **能動的確認と安全境界** | 対象外（メモリ層のみ） | 対象外（メモリ層のみ） | ツール層のみ | **記憶連動 `EXECUTE / ASK_CLARIFY / CONFIRM_GUARD` ルーター** |
| **軽量モデル（2B〜9B）適合性** | 高性能 LLM API に依存 | 抽出時トークン負荷が高い | 指示追従の安定性に依存 | **2段階カスケード RLVR（`verl-agent` + `SGLang`）** |

---

## クイックスタート

```bash
git clone https://github.com/ZackLiang/PersonaMem-RL.git
cd PersonaMem-RL

pip install -e ".[dev]"
pytest -v

python examples/demo_memory_evolution.py --lang en
python examples/demo_memory_evolution.py --lang zh

# Launch side-by-side Streamlit Inspector UI
pip install -e ".[inspector]"
streamlit run app/inspector.py

# Run baseline comparison benchmark (built-in suite or LongMemEval)
python scripts/run_longmemeval.py --builtin --offline
```

---

## ロードマップ

- [x] **Step 1**：時間的記憶更新エンジン（`ADD / OVERWRITE / DECAY / ARCHIVE`）と単体テスト
- [x] **Step 1.5**：3状態境界ルーター（`EXECUTE / ASK_CLARIFY / CONFIRM_GUARD`）と多言語対応
- [x] **Step 2a**：Gemini/OpenAI 互換メモリ抽出器 + Streamlit リアルタイム比較インスペクタ UI
- [x] **Step 2b**：`LongMemEval` 評価器 + `Mem0` / `Letta` 系ベースライン比較ランナー（`scripts/run_longmemeval.py`）
- [ ] **Step 3**：`AppWorld` Docker 環境統合 + 軽量 `UserSimulator`
- [ ] **Step 3**：`AppWorld` Docker 環境統合 + 軽量 `UserSimulator`
- [ ] **Step 4**：`verl-agent` + `SGLang` による `Qwen3.5-4B` 2段階カスケード RLVR
