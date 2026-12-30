<div align="center">

# PersonaMem-RL

**시간적 변이 메모리, 능동적 안전 경계 및 검증 가능한 멀티턴 강화학습(RLVR)을 갖춘 경량 퍼스널 에이전트 프레임워크**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/Code%20Style-Ruff-black.svg)](https://github.com/astral-sh/ruff)

[English](README.md) | [简体中文](README_zh.md) | [日本語](README_ja.md) | **한국어**

</div>

---

## 왜 PersonaMem-RL 인가요? (기존 Personal Agent 프레임워크와의 비교)

기존의 퍼스널 에이전트 및 메모리 프레임워크(**Mem0**, **Letta / MemGPT**, **Zep / Graphiti**, **LangMem**)는 초기 단순 RAG를 넘어 큰 발전을 이루었지만, 2B~9B 경량 모델 기반의 수주~수개월 장기 운용에서는 여전히 다음과 같은 구조적 한계가 존재합니다.

1. **장기 습관과 일시적 예외의 혼동 및 덮어쓰기 맹점**
   - **Mem0** 등은 기록 시점의 LLM 프롬프트 추출 및 제자리 갱신(Update-in-place)에 의존하므로, *"오늘 저녁 회식만 예외로 300위안"* 같은 일회성 발화가 장기 예산을 덮어쓰거나 변경 이력이 유실되기 쉽습니다.
   - **Zep / Graphiti**는 시간 인식 지식 그래프(Temporal KG)로 모순을 무효화하지만, 모든 대화를 엔티티·관계로 분해하는 인프라 및 토큰 비용이 커서 로컬 경량 배포에 부담이 큽니다.
2. **소형 모델에서의 자율 메모리 편집 불안정성 및 실행 경계 분리**
   - **Letta (MemGPT)**는 에이전트가 프롬프트로 직접 Core/Archival 메모리를 수정하는 무거운 런타임 구조로, 2B~9B 모델에서는 핵심 제약을 잘못 삭제·변조하는 오진화(Misevolution) 위험이 높습니다.
   - 또한 **Mem0 / LangMem / Zep** 등은 메모리 저장소에 집중할 뿐, 도구 실행 전 **누락 정보 되묻기 vs 비가역적 고위험 작업 차단**을 메모리 상태와 통합 제어하지 않습니다.
3. **메모리 업데이트와 멀티앱 실행을 연결하는 RLVR 최적화 부재**
   - 대부분 휴리스틱 프롬프트에 의존하며, 실제 환경 상태 검증을 보상으로 삼아 경량 모델을 엔드투엔드로 정렬하는 강화학습(RLVR) 폐루프가 부족합니다.

### 기존 프레임워크와의 비교

| 비교 항목 | Mem0 / LangMem | Zep / Graphiti | Letta (MemGPT) | **PersonaMem-RL (본 프로젝트)** |
| :--- | :--- | :--- | :--- | :--- |
| **핵심 메커니즘** | 벡터 + 선택적 그래프 추출 | 이중 시간 지식 그래프 | OS 가상 메모리 런타임 | **강타입 원자 메모리 변이 + RLVR 정책** |
| **장기 습관 vs 일시 예외** | 프롬프트 의존, 오덮어쓰기 위험 | 시간 엣지 관리 (고비용) | 에이전트 자율 페이징 | **`PERMANENT_ROUTINE` / `TRANSIENT_EVENT` 명시 분리 + 자동 TTL** |
| **구형 사실 무효화 및 감사** | 제자리 갱신 시 이력 유실 가능 | 강력한 엣지 무효화 | 소형 모델에서 손상 위험 | **비파괴 `superseded` 링크 + 감사 로그** |
| **능동적 확인 및 안전 가드** | 미포함 (메모리 계층 전용) | 미포함 (메모리 계층 전용) | 도구 계층 일부만 지원 | **메모리 연동 `EXECUTE / ASK_CLARIFY / CONFIRM_GUARD` 라우터** |
| **경량 모델(2B~9B) 적합성** | 고성능 LLM API 의존 | 추출 시 토큰 오버헤드 큼 | 지시 이행 안정성 의존 | **2단계 캐스케이드 RLVR (`verl-agent` + `SGLang`)** |

---

## 빠른 시작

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

## 로드맵

- [x] **Step 1**：시간적 변이 메모리 엔진(`ADD / OVERWRITE / DECAY / ARCHIVE`) 및 단위 테스트
- [x] **Step 1.5**：3상태 안전 경계 라우터(`EXECUTE / ASK_CLARIFY / CONFIRM_GUARD`) 및 다국어 지원
- [x] **Step 2a**：Gemini/OpenAI 호환 메모리 추출기 + Streamlit 실시간 비교 인스펙터 UI
- [x] **Step 2b**：`LongMemEval` 평가기 + `Mem0` / `Letta` 계열 베이스라인 비교 러너 (`scripts/run_longmemeval.py`)
- [ ] **Step 3**：`AppWorld` Docker 멀티앱 연동 + 경량 `UserSimulator`
- [ ] **Step 3**：`AppWorld` Docker 멀티앱 연동 + 경량 `UserSimulator`
- [ ] **Step 4**：`verl-agent` + `SGLang` 기반 `Qwen3.5-4B` 2단계 캐스케이드 RLVR
