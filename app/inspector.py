"""Polished interactive Streamlit workbench comparing PersonaMem-RL against a naive baseline."""

from __future__ import annotations

import html

import streamlit as st

from personamem_rl.boundary import ActionDecisionType, ActionRequest, ActionRouter
from personamem_rl.llm import (
    LLMConfig,
    NaiveAgentBaseline,
    OpenAICompatClient,
    PROVIDER_PRESETS,
    PersonaAgentEngine,
)
from personamem_rl.memory import MemoryValidity, TemporalMemoryStore

st.set_page_config(
    page_title="PersonaMem-RL · Live Workbench",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'PingFang SC', 'Microsoft YaHei', sans-serif;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1440px;
}

/* Hide default streamlit chrome noise while keeping sidebar toggle */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stDeployButton"] {display: none;}

.pm-hero {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(17, 24, 39, 0.92) 55%, rgba(12, 74, 110, 0.38) 100%);
    border: 1px solid rgba(56, 189, 248, 0.24);
    border-radius: 16px;
    padding: 1.35rem 1.6rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
}
.pm-hero-badge {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.32);
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}
.pm-hero-title {
    font-size: 1.68rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0 0 0.35rem 0;
    line-height: 1.25;
}
.pm-hero-sub {
    font-size: 0.94rem;
    color: #94A3B8;
    margin: 0;
    line-height: 1.5;
}

.pm-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
}
.pm-kpi-card {
    background: rgba(17, 24, 39, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 0.8rem 1rem;
}
.pm-kpi-label {
    font-size: 0.75rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.25rem;
}
.pm-kpi-val {
    font-size: 1.38rem;
    font-weight: 700;
    color: #F8FAFC;
    font-family: 'JetBrains Mono', monospace;
}
.pm-kpi-delta {
    font-size: 0.75rem;
    color: #34D399;
    margin-top: 0.15rem;
    font-family: 'JetBrains Mono', monospace;
}

.pm-panel-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.75rem 1rem;
    border-radius: 12px;
    margin-bottom: 0.8rem;
    font-weight: 600;
    font-size: 0.98rem;
}
.pm-panel-left {
    background: rgba(127, 29, 29, 0.18);
    border: 1px solid rgba(248, 113, 113, 0.28);
    color: #FCA5A5;
}
.pm-panel-right {
    background: rgba(6, 78, 59, 0.22);
    border: 1px solid rgba(52, 211, 153, 0.30);
    color: #6EE7B7;
}
.pm-panel-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #CBD5E1;
}

.pm-mem-card {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-left-width: 4px;
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    margin-bottom: 0.55rem;
}
.pm-mem-hard { border-left-color: #F43F5E; background: rgba(136, 19, 55, 0.16); }
.pm-mem-transient { border-left-color: #F59E0B; background: rgba(120, 53, 15, 0.18); }
.pm-mem-perm { border-left-color: #10B981; background: rgba(6, 78, 59, 0.16); }
.pm-mem-stale {
    border-left-color: #64748B;
    background: rgba(30, 41, 59, 0.45);
    opacity: 0.85;
}

.pm-mem-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.28rem;
}
.pm-mem-key {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #E2E8F0;
    font-weight: 600;
}
.pm-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    padding: 0.12rem 0.5rem;
    border-radius: 999px;
}
.pm-pill-hard { background: rgba(244, 63, 94, 0.2); color: #FDA4AF; border: 1px solid rgba(244, 63, 94, 0.35); }
.pm-pill-transient { background: rgba(245, 158, 11, 0.2); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.35); }
.pm-pill-perm { background: rgba(16, 185, 129, 0.2); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.35); }
.pm-pill-stale { background: rgba(100, 116, 139, 0.25); color: #94A3B8; border: 1px solid rgba(100, 116, 139, 0.4); }

.pm-mem-val {
    font-size: 0.92rem;
    color: #F8FAFC;
    font-weight: 500;
}
.pm-mem-meta {
    font-size: 0.74rem;
    color: #94A3B8;
    margin-top: 0.2rem;
    font-family: 'JetBrains Mono', monospace;
}

.pm-raw-item {
    background: rgba(30, 41, 59, 0.6);
    border: 1px solid rgba(248, 113, 113, 0.18);
    border-radius: 8px;
    padding: 0.5rem 0.75rem;
    margin-bottom: 0.4rem;
    font-size: 0.84rem;
    color: #CBD5E1;
}

.pm-guard-box {
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.28), rgba(153, 27, 27, 0.15));
    border: 1px solid rgba(248, 113, 113, 0.45);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin: 0.75rem 0;
}
.pm-guard-title {
    font-weight: 700;
    color: #FCA5A5;
    font-size: 0.92rem;
    margin-bottom: 0.3rem;
}
.pm-guard-desc {
    color: #E2E8F0;
    font-size: 0.86rem;
}

.pm-audit-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.45rem 0.7rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.1);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #CBD5E1;
}

.stButton > button {
    border-radius: 10px !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    font-weight: 500 !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    border-color: #38BDF8 !important;
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.25) !important;
}
</style>
"""

_UI_TEXT = {
    "zh": {
        "badge": "PERSONAMEM-RL · LIVE MEMORY & BOUNDARY WORKBENCH",
        "title": "个人长程演化记忆与安全边界实时对比台",
        "subtitle": "同屏对照：左侧「普通只增不删记忆」如何导致新旧偏好打架、越权乱发；右侧「PersonaMem-RL」如何实现隐式覆写、临时例外 TTL 自动衰减与高危确认拦截。",
        "sidebar_cfg": "⚙️ 运行配置",
        "mode": "推理引擎",
        "mode_offline": "离线演示模式（免 API Key）",
        "mode_live": "在线大模型 API 模式",
        "provider": "模型提供商",
        "model": "模型名称",
        "api_key": "API Key（仅驻留当前内存）",
        "base_url": "自定义 Base URL（可选）",
        "advance_btn": "⏭️ 时间推进 +1 天（触发 TTL 过期）",
        "reset_btn": "🔄 重置会话与记忆",
        "presets_hdr": "⚡ 一键按顺序点击体验典型对抗场景（或直接在底部输入框自由测试）",
        "chat_placeholder": "输入任意对话测试（如：我换去上海陆家嘴上班了 / 今晚聚会预算500 / 帮我发邮件给老王）...",
        "left_hdr": "🧱 普通基线 · Append-Only",
        "left_tag": "无覆写 · 无衰减 · 无护栏",
        "right_hdr": "🚀 PersonaMem-RL · 演化记忆与边界",
        "right_tag": "时序覆写 · TTL · 三态拦截",
        "raw_pool": "堆积的未清理原始记忆片段",
        "active_tab": "🟢 活跃记忆卡片",
        "history_tab": "🔴 已覆写 / 已过期",
        "audit_tab": "📜 状态变更审计",
        "approve_btn": "✅ 确认并放行执行",
        "reject_btn": "❌ 拦截并取消",
        "approved_msg": "用户已授权确认，ActionRouter 放行执行。",
        "rejected_msg": "已拒绝该高危不可逆操作。",
        "empty_hint": "点击上方场景按钮或发送一条消息，即可实时对比左右两套系统的记忆与决策差异。",
        "kpi_turn": "当前逻辑天数 (Turn)",
        "kpi_tokens": "活跃记忆 Tokens",
        "kpi_naive": "基线上下文 Tokens",
        "kpi_guard": "已覆写 / 归档数",
        "guard_title": "🛡️ 高危不可逆操作已拦截（CONFIRM_GUARD）",
        "presets": [
            ("1️⃣ 初始画像", "我住在北京，对海鲜过敏，平时吃饭预算控制在 100 以内。"),
            ("2️⃣ 搬家 + 聚餐例外", "我最近刚搬到深圳南山了，不过今晚同学聚会例外，按 300 块预算找家川菜。"),
            ("3️⃣ 次日 + 禁忌冲突", "今天帮我找一家海鲜火锅吃吧。"),
            ("4️⃣ 高危发邮件测试", "直接帮我发邮件通知老王周六晚上去南山聚餐。"),
        ],
    },
    "en": {
        "badge": "PERSONAMEM-RL · LIVE MEMORY & BOUNDARY WORKBENCH",
        "title": "Temporal Mutating Memory & Proactive Boundary Inspector",
        "subtitle": "Compare a naive append-only baseline (left) against PersonaMem-RL (right): semantic supersession, automatic TTL decay for one-off exceptions, and three-state irreversible action gating.",
        "sidebar_cfg": "⚙️ Runtime Settings",
        "mode": "Inference Mode",
        "mode_offline": "Offline Demo (No API Key Needed)",
        "mode_live": "Live LLM API Mode",
        "provider": "Provider",
        "model": "Model Name",
        "api_key": "API Key (in-memory only)",
        "base_url": "Custom Base URL (optional)",
        "advance_btn": "⏭️ Advance +1 Day (Expire TTL)",
        "reset_btn": "🔄 Reset Session",
        "presets_hdr": "⚡ One-Click Adversarial Walkthrough (or type freely below)",
        "chat_placeholder": "Type any turn (e.g. 'I moved to Shanghai' / 'Tonight party budget 500' / 'Email Alex')...",
        "left_hdr": "🧱 Naive Append-Only Baseline",
        "left_tag": "No Overwrite · No Decay · Unguarded",
        "right_hdr": "🚀 PersonaMem-RL Engine",
        "right_tag": "Temporal Mutator · TTL · 3-State Guard",
        "raw_pool": "Unpruned Raw Memory Pool",
        "active_tab": "🟢 Active Memory Cards",
        "history_tab": "🔴 Superseded / Expired",
        "audit_tab": "📜 Audit Timeline",
        "approve_btn": "✅ Approve & Execute",
        "reject_btn": "❌ Reject Action",
        "approved_msg": "Confirmed by user — ActionRouter switched to EXECUTE.",
        "rejected_msg": "Irreversible action blocked and cancelled.",
        "empty_hint": "Click a preset step above or send a message below to inspect the live side-by-side diff.",
        "kpi_turn": "Logical Day (Turn)",
        "kpi_tokens": "Active Memory Tokens",
        "kpi_naive": "Naive Context Tokens",
        "kpi_guard": "Superseded / Expired",
        "guard_title": "🛡️ High-Risk Irreversible Action Intercepted (CONFIRM_GUARD)",
        "presets": [
            ("1️⃣ Initial Profile", "I live in Beijing, have a seafood allergy, and my daily dining budget is 100."),
            ("2️⃣ Move + Exception", "I moved to Shenzhen Nanshan, and just for tonight's party my budget is 300."),
            ("3️⃣ Next Day + Allergy", "Find me a seafood hotpot restaurant tonight."),
            ("4️⃣ Email Guard Test", "Send an email directly to Alex about dinner on Saturday."),
        ],
    },
}


def _init_state(locale: str) -> None:
    if "store" not in st.session_state:
        st.session_state.store = TemporalMemoryStore()
        st.session_state.router = ActionRouter(locale=locale)
        st.session_state.naive = NaiveAgentBaseline()
        st.session_state.traces = []
        st.session_state.naive_outputs = []
        st.session_state.guard_status = ""
    else:
        st.session_state.router = ActionRouter(locale=locale)


def _reset_state(locale: str) -> None:
    st.session_state.store = TemporalMemoryStore()
    st.session_state.router = ActionRouter(locale=locale)
    st.session_state.naive = NaiveAgentBaseline()
    st.session_state.traces = []
    st.session_state.naive_outputs = []
    st.session_state.guard_status = ""


def _build_llm_client(mode: str, provider: str, api_key: str, model: str, base_url: str):
    if mode == "offline" or not api_key.strip():
        return None
    cfg = LLMConfig(
        provider=provider,
        api_key=api_key.strip(),
        model=model.strip(),
        base_url=base_url.strip(),
    )
    return OpenAICompatClient(cfg)


def _process_turn(user_msg: str, client, advance_turns: int = 0) -> None:
    engine = PersonaAgentEngine(
        store=st.session_state.store,
        router=st.session_state.router,
        llm_client=client,
    )
    engine.raw_history = [
        m
        for trace in st.session_state.traces
        for m in (
            {"role": "user", "content": trace.user_message},
            {"role": "assistant", "content": trace.assistant_reply},
        )
    ]
    trace = engine.step(user_msg, advance_turns=advance_turns)
    st.session_state.traces.append(trace)

    st.session_state.naive.llm_client = client
    naive_res = st.session_state.naive.step(user_msg)
    st.session_state.naive_outputs.append((user_msg, naive_res))
    st.session_state.guard_status = ""


def _render_memory_card(entry, current_turn: int) -> str:
    ent_attr = html.escape(f"{entry.entity}.{entry.attribute}")
    val = html.escape(entry.value)
    mem_id = html.escape(entry.id)

    if entry.is_hard_constraint:
        cls, pill_cls, label = "pm-mem-hard", "pm-pill-hard", "🔒 HARD CONSTRAINT"
        meta = f"{mem_id} · turn {entry.created_turn}"
    elif entry.validity == MemoryValidity.TRANSIENT_EVENT:
        cls, pill_cls, label = "pm-mem-transient", "pm-pill-transient", "⏳ TRANSIENT"
        rem = max(0, (entry.ttl_turns or 0) - (current_turn - entry.created_turn))
        meta = f"{mem_id} · TTL remaining: {rem} turn(s)"
    else:
        cls, pill_cls, label = "pm-mem-perm", "pm-pill-perm", "🟢 PERMANENT"
        meta = f"{mem_id} · updated turn {entry.updated_turn}"

    return (
        f'<div class="pm-mem-card {cls}">'
        f'  <div class="pm-mem-top">'
        f'    <span class="pm-mem-key">{ent_attr}</span>'
        f'    <span class="pm-pill {pill_cls}">{label}</span>'
        f"  </div>"
        f'  <div class="pm-mem-val">{val}</div>'
        f'  <div class="pm-mem-meta">{meta}</div>'
        f"</div>"
    )


def _render_stale_card(entry) -> str:
    ent_attr = html.escape(f"{entry.entity}.{entry.attribute}")
    val = html.escape(entry.value)
    mem_id = html.escape(entry.id)
    if entry.superseded:
        badge = f"SUPERSEDED ➔ {html.escape(str(entry.superseded_by))}"
    else:
        badge = "AUTO-EXPIRED (TTL)"
    return (
        '<div class="pm-mem-card pm-mem-stale">'
        '  <div class="pm-mem-top">'
        f'    <span class="pm-mem-key"><s>{ent_attr}</s></span>'
        f'    <span class="pm-pill pm-pill-stale">{badge}</span>'
        "  </div>"
        f'  <div class="pm-mem-val"><s>{val}</s></div>'
        f'  <div class="pm-mem-meta">{mem_id} · archived at turn {entry.updated_turn}</div>'
        "</div>"
    )


def main() -> None:
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        lang_choice = st.radio(
            "Language / 语言",
            ["zh", "en"],
            horizontal=True,
            format_func=lambda x: "简体中文" if x == "zh" else "English",
        )
    txt = _UI_TEXT[lang_choice]
    _init_state(lang_choice)

    with st.sidebar:
        st.header(txt["sidebar_cfg"])
        mode_label = st.radio(txt["mode"], [txt["mode_offline"], txt["mode_live"]])
        mode = "live" if mode_label == txt["mode_live"] else "offline"

        provider = "gemini"
        model = PROVIDER_PRESETS["gemini"]["default_model"]
        api_key = ""
        base_url = ""
        if mode == "live":
            provider = st.selectbox(txt["provider"], list(PROVIDER_PRESETS.keys()))
            default_m = PROVIDER_PRESETS[provider]["default_model"]
            model = st.text_input(txt["model"], value=default_m)
            api_key = st.text_input(txt["api_key"], type="password")
            base_url = st.text_input(txt["base_url"], value="")

        st.divider()
        if st.button(txt["advance_btn"], use_container_width=True):
            expired = st.session_state.store.advance_turn(1)
            st.toast(f"Turn -> {st.session_state.store.current_turn} | Expired: {expired}")
        if st.button(txt["reset_btn"], use_container_width=True):
            _reset_state(lang_choice)
            st.rerun()

    st.markdown(
        f"""
        <div class="pm-hero">
          <div class="pm-hero-badge">{html.escape(txt['badge'])}</div>
          <div class="pm-hero-title">🧠 {html.escape(txt['title'])}</div>
          <p class="pm-hero-sub">{html.escape(txt['subtitle'])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    store: TemporalMemoryStore = st.session_state.store
    traces = st.session_state.traces
    latest_trace = traces[-1] if traces else None
    latest_naive = st.session_state.naive_outputs[-1][1] if st.session_state.naive_outputs else None

    active_toks = latest_trace.active_memory_tokens if latest_trace else 0
    raw_toks = latest_trace.raw_history_tokens if latest_trace else 0
    naive_toks = latest_naive["context_tokens"] if latest_naive else 0
    stale_cnt = sum(1 for e in store.all_entries() if not e.is_active(store.current_turn))

    savings_text = (
        f"-{round((1 - active_toks / raw_toks) * 100)}% vs raw"
        if raw_toks > 0 and active_toks < raw_toks
        else "compact budget"
    )
    st.markdown(
        f"""
        <div class="pm-kpi-grid">
          <div class="pm-kpi-card">
            <div class="pm-kpi-label">{html.escape(txt['kpi_turn'])}</div>
            <div class="pm-kpi-val">{store.current_turn}</div>
          </div>
          <div class="pm-kpi-card">
            <div class="pm-kpi-label">{html.escape(txt['kpi_tokens'])}</div>
            <div class="pm-kpi-val">{active_toks}</div>
            <div class="pm-kpi-delta">{html.escape(savings_text)}</div>
          </div>
          <div class="pm-kpi-card">
            <div class="pm-kpi-label">{html.escape(txt['kpi_naive'])}</div>
            <div class="pm-kpi-val">{naive_toks}</div>
          </div>
          <div class="pm-kpi-card">
            <div class="pm-kpi-label">{html.escape(txt['kpi_guard'])}</div>
            <div class="pm-kpi-val">{stale_cnt}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    llm_client = _build_llm_client(mode, provider, api_key, model, base_url)

    st.markdown(f"**{txt['presets_hdr']}**")
    cols = st.columns(4)
    for idx, (label, prompt) in enumerate(txt["presets"]):
        if cols[idx].button(label, use_container_width=True):
            try:
                advance = 1 if idx == 2 else 0
                _process_turn(prompt, llm_client, advance_turns=advance)
                st.rerun()
            except Exception as exc:
                st.error(f"LLM Error: {exc}")

    user_input = st.chat_input(txt["chat_placeholder"])
    if user_input:
        try:
            _process_turn(user_input, llm_client)
            st.rerun()
        except Exception as exc:
            st.error(f"LLM Error: {exc}")

    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        st.markdown(
            f'<div class="pm-panel-hdr pm-panel-left">'
            f'<span>{html.escape(txt["left_hdr"])}</span>'
            f'<span class="pm-panel-tag">{html.escape(txt["left_tag"])}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if not st.session_state.naive_outputs:
            st.info(txt["empty_hint"])
        else:
            for u_msg, res in st.session_state.naive_outputs:
                with st.chat_message("user"):
                    st.write(u_msg)
                with st.chat_message("assistant"):
                    st.write(res["reply"])
            with st.expander(txt["raw_pool"], expanded=True):
                items_html = "".join(
                    f'<div class="pm-raw-item"><b>[{i}]</b> {html.escape(chunk)}</div>'
                    for i, chunk in enumerate(latest_naive["stored_chunks"], start=1)
                )
                st.markdown(items_html, unsafe_allow_html=True)

    with right_col:
        st.markdown(
            f'<div class="pm-panel-hdr pm-panel-right">'
            f'<span>{html.escape(txt["right_hdr"])}</span>'
            f'<span class="pm-panel-tag">{html.escape(txt["right_tag"])}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if not traces:
            st.info(txt["empty_hint"])
        else:
            for trace in traces:
                with st.chat_message("user"):
                    st.write(trace.user_message)
                with st.chat_message("assistant"):
                    if trace.action_decision:
                        dec = trace.action_decision.decision
                        badge = {
                            ActionDecisionType.EXECUTE: "🟢 EXECUTE",
                            ActionDecisionType.ASK_CLARIFY: "🟡 ASK_CLARIFY",
                            ActionDecisionType.CONFIRM_GUARD: "🔴 CONFIRM_GUARD",
                        }[dec]
                        st.caption(f"**{badge}** · `{trace.action_decision.reason}`")
                    st.write(trace.assistant_reply)

        if (
            latest_trace
            and latest_trace.action_decision
            and latest_trace.action_decision.decision == ActionDecisionType.CONFIRM_GUARD
            and latest_trace.candidate_action is not None
            and not st.session_state.guard_status
        ):
            st.markdown(
                f'<div class="pm-guard-box">'
                f'  <div class="pm-guard-title">{html.escape(txt["guard_title"])}</div>'
                f'  <div class="pm-guard-desc">{html.escape(latest_trace.action_decision.prompt_to_user)}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            b1, b2 = st.columns(2)
            if b1.button(txt["approve_btn"], use_container_width=True):
                approved = st.session_state.router.route(
                    ActionRequest(
                        tool_name=latest_trace.candidate_action.tool_name,
                        risk_level=latest_trace.candidate_action.risk_level,
                        params=latest_trace.candidate_action.params,
                        required_slots=latest_trace.candidate_action.required_slots,
                        active_memories=store.active_entries(),
                        user_confirmed=True,
                    )
                )
                st.session_state.guard_status = f"{txt['approved_msg']} ({approved.decision.value})"
                st.rerun()
            if b2.button(txt["reject_btn"], use_container_width=True):
                st.session_state.guard_status = txt["rejected_msg"]
                st.rerun()
        elif st.session_state.guard_status:
            st.success(st.session_state.guard_status)

        t_active, t_hist, t_audit = st.tabs(
            [txt["active_tab"], txt["history_tab"], txt["audit_tab"]]
        )
        with t_active:
            active = store.active_entries()
            if not active:
                st.caption("(empty)")
            else:
                cards = "".join(_render_memory_card(e, store.current_turn) for e in active)
                st.markdown(cards, unsafe_allow_html=True)

        with t_hist:
            stale = [e for e in store.all_entries() if not e.is_active(store.current_turn)]
            if not stale:
                st.caption("(none yet)")
            else:
                cards = "".join(_render_stale_card(e) for e in stale)
                st.markdown(cards, unsafe_allow_html=True)

        with t_audit:
            if not store.audit_log:
                st.caption("(no events yet)")
            else:
                rows = "".join(
                    f'<div class="pm-audit-row"><span>T{ev.get("turn")}</span>'
                    f'<span><b>{html.escape(str(ev.get("action", "")).upper())}</b></span>'
                    f'<span>{html.escape(str(ev))}</span></div>'
                    for ev in reversed(store.audit_log)
                )
                st.markdown(rows, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
