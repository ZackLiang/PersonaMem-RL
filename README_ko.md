<div align="center">

# PersonaMem-RL

**시간적 변이 메모리, 능동적 안전 경계 및 검증 가능한 멀티턴 강화학습(RLVR)을 갖춘 경량 퍼스널 에이전트 프레임워크**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/Code%20Style-Ruff-black.svg)](https://github.com/astral-sh/ruff)

[English](README.md) | [简体中文](README_zh.md) | [日本語](README_ja.md) | **한국어**

</div>

---

## 왜 PersonaMem-RL 인가요?

수주에서 수개월에 걸친 장기 대화에서 동작하는 퍼스널 AI 에이전트는 기존 단순 RAG 방식만으로는 다음과 같은 한계를 보입니다.

1. **오래된 기억의 함정 (Stale Memory Trap)**：대화 기록을 누적하기만 하면 과거 정보(이전 거주지, 이전 예산)와 최신 정보가 충돌하고, 일회성 예외가 장기 선호도를 오염시킵니다.
2. **능동성과 안전 경계의 불균형**：이메일 전송·결제·삭제와 같은 비가역적 고위험 작업에서 사용자 확인 없이 실행하거나, 반대로 불필요한 되묻기를 반복합니다.
3. **온디바이스 및 프라이버시 제약**：개인 컨텍스트는 작고 검증 가능하게 유지되어야 2B~9B 경량 모델에서도 안전하게 동작할 수 있습니다.

`PersonaMem-RL`은 세 가지 핵심 계층으로 이를 해결합니다:

- **시간적 변이 메모리 엔진 (`src/personamem_rl/memory/`)**：장기 습관(`PERMANENT_ROUTINE`)과 일시적 이벤트(`TRANSIENT_EVENT`)를 분리하고 `ADD / OVERWRITE / DECAY / ARCHIVE` 연산, TTL 기반 자동 망각, 핵심 제약 우선 토큰 예산 검색을 제공합니다.
- **3상태 능동 안전 라우터 (`src/personamem_rl/boundary/`)**：도구 호출을 `EXECUTE`(실행), `ASK_CLARIFY`(누락 슬롯/제약 충돌 확인), `CONFIRM_GUARD`(고위험 작업 승인 차단)로 라우팅하며 다국어 프롬프트(`en` / `zh`)를 지원합니다.
- **검증 가능한 멀티턴 RLVR (예정)**：`LongMemEval` 및 `AppWorld` 환경과 연동해 `verl-agent` + `SGLang` 기반 2단계 캐스케이드 RLVR을 적용합니다.

---

## 빠른 시작

```bash
git clone https://github.com/ZackLiang/PersonaMem-RL.git
cd PersonaMem-RL

pip install -e ".[dev]"
pytest -v

python examples/demo_memory_evolution.py --lang en
python examples/demo_memory_evolution.py --lang zh
```

---

## 로드맵

- [x] **Step 1**：시간적 변이 메모리 엔진(`ADD / OVERWRITE / DECAY / ARCHIVE`) 및 단위 테스트
- [x] **Step 1.5**：3상태 안전 경계 라우터(`EXECUTE / ASK_CLARIFY / CONFIRM_GUARD`) 및 다국어 지원
- [ ] **Step 2**：`LongMemEval` 평가 어댑터 + Streamlit 메모리 진화 인스펙터 UI
- [ ] **Step 3**：`AppWorld` Docker 멀티앱 연동 + 경량 `UserSimulator`
- [ ] **Step 4**：`verl-agent` + `SGLang` 기반 `Qwen3.5-4B` 2단계 캐스케이드 RLVR
