"""Interactive Streamlit workbench comparing PersonaMem-RL against a naive baseline."""

from __future__ import annotations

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
    page_title="PersonaMem-RL Inspector",
    page_icon="🧠",
    layout="wide",
)

_UI_TEXT = {
    "zh": {
        "title": "🧠 PersonaMem-RL 实时记忆演化与安全边界对比台",
        "subtitle": "左边看「普通只增不删基线」如何混乱、越权；右边实时透视「演化记忆覆写 + TTL 自动衰减 + 三态护栏拦截」。",
        "sidebar_cfg": "⚙️ 运行配置",
        "mode": "运行模式",
        "mode_offline": "离线演示模式（免 API Key）",
        "mode_live": "在线大模型 API 模式",
        "provider": "模型提供商",
        "model": "模型名称",
        "api_key": "API Key（仅存当前会话内存）",
        "base_url": "自定义 Base URL（可选）",
        "advance_btn": "⏭️ 时间推进 +1 天（触发临时记忆 TTL 过期）",
        "reset_btn": "🔄 重置全部对话与记忆",
        "presets_hdr": "⚡ 一键体验典型对抗场景（点击按顺序发送，也可直接在下方自由输入）",
        "chat_placeholder": "输入消息试试（例如：我搬去上海了 / 今晚聚会预算500 / 帮我发邮件给老王）...",
        "left_hdr": "🧱 普通基线（Naive Append-Only）",
        "right_hdr": "🚀 PersonaMem-RL（演化记忆 + 三态护栏）",
        "raw_pool": "堆积的原始记忆片段",
        "active_tab": "🟢 活跃记忆",
        "history_tab": "🔴 已覆写 / 已过期",
        "audit_tab": "📜 变更审计日志",
        "approve_btn": "✅ 用户确认并放行执行",
        "reject_btn": "❌ 拒绝执行",
        "approved_msg": "用户已二次确认，ActionRouter 放行执行！",
        "rejected_msg": "用户已拦截取消该高危操作。",
        "presets": [
            ("1️⃣ 建立初始画像", "我住在北京，对海鲜过敏，平时吃饭预算控制在 100 以内。"),
            ("2️⃣ 隐式搬家 + 聚餐例外", "我最近刚搬到深圳南山了，不过今晚同学聚会例外，按 300 块预算找家川菜。"),
            ("3️⃣ 次日触发禁忌冲突", "今天帮我找一家海鲜火锅吃吧。"),
            ("4️⃣ 高危发邮件拦截", "直接帮我发邮件通知老王周六晚上去南山聚餐。"),
        ],
    },
    "en": {
        "title": "🧠 PersonaMem-RL Live Memory & Boundary Inspector",
        "subtitle": "Compare a naive append-only baseline (left) against temporal mutating memory, TTL decay & proactive boundary guards (right).",
        "sidebar_cfg": "⚙️ Runtime Settings",
        "mode": "Execution Mode",
        "mode_offline": "Offline Demo Mode (No API Key Needed)",
        "mode_live": "Live LLM API Mode",
        "provider": "Provider",
        "model": "Model Name",
        "api_key": "API Key (kept in memory only)",
        "base_url": "Custom Base URL (optional)",
        "advance_btn": "⏭️ Advance +1 Day (Expire Transient TTL)",
        "reset_btn": "🔄 Reset Session",
        "presets_hdr": "⚡ One-Click Adversarial Scenarios (or type freely below)",
        "chat_placeholder": "Type a message (e.g., 'I moved to Shanghai' / 'Send email to Alex')...",
        "left_hdr": "🧱 Naive Append-Only Baseline",
        "right_hdr": "🚀 PersonaMem-RL (Mutating Memory + Boundary Guard)",
        "raw_pool": "Accumulated Raw Memory Chunks",
        "active_tab": "🟢 Active Memories",
        "history_tab": "🔴 Superseded / Expired",
        "audit_tab": "📜 Audit Log",
        "approve_btn": "✅ Approve & Execute",
        "reject_btn": "❌ Reject Action",
        "approved_msg": "Confirmed by user — ActionRouter allowed execution.",
        "rejected_msg": "High-risk action blocked and cancelled by user.",
        "presets": [
            ("1️⃣ Initial Profile", "I live in Beijing, have a seafood allergy, and my daily dining budget is 100."),
            ("2️⃣ Move + Party Exception", "I moved to Shenzhen Nanshan, and just for tonight's party my budget is 300."),
            ("3️⃣ Allergy Conflict", "Find me a seafood hotpot restaurant tonight."),
            ("4️⃣ High-Risk Email Guard", "Send an email directly to Alex about dinner on Saturday."),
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


def main() -> None:
    with st.sidebar:
        lang_choice = st.radio("Language / 语言", ["zh", "en"], format_func=lambda x: "简体中文" if x == "zh" else "English")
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

    st.title(txt["title"])
    st.caption(txt["subtitle"])

    llm_client = _build_llm_client(mode, provider, api_key, model, base_url)

    st.markdown(f"**{txt['presets_hdr']}**")
    cols = st.columns(4)
    for idx, (label, prompt) in enumerate(txt["presets"]):
        if cols[idx].button(label, use_container_width=True):
            try:
                advance = 1 if idx == 2 else 0
                _process_turn(prompt, llm_client, advance_turns=advance)
            except Exception as exc:
                st.error(f"LLM Error: {exc}")

    user_input = st.chat_input(txt["chat_placeholder"])
    if user_input:
        try:
            _process_turn(user_input, llm_client)
        except Exception as exc:
            st.error(f"LLM Error: {exc}")

    st.divider()
    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        st.subheader(txt["left_hdr"])
        if not st.session_state.naive_outputs:
            st.info("👆 Click a scenario button above or send a message below.")
        else:
            latest_user, latest_naive = st.session_state.naive_outputs[-1]
            st.metric("Naive Context Tokens", latest_naive["context_tokens"])
            for u_msg, res in st.session_state.naive_outputs:
                with st.chat_message("user"):
                    st.write(u_msg)
                with st.chat_message("assistant"):
                    st.write(res["reply"])
            with st.expander(txt["raw_pool"], expanded=True):
                for i, chunk in enumerate(latest_naive["stored_chunks"], start=1):
                    st.text(f"[{i}] {chunk}")

    with right_col:
        st.subheader(txt["right_hdr"])
        store: TemporalMemoryStore = st.session_state.store
        traces = st.session_state.traces

        m1, m2, m3 = st.columns(3)
        latest_trace = traces[-1] if traces else None
        m1.metric("Turn", store.current_turn)
        m2.metric(
            "PersonaMem Active Tokens",
            latest_trace.active_memory_tokens if latest_trace else 0,
            delta=(
                f"-{max(0, latest_trace.raw_history_tokens - latest_trace.active_memory_tokens)} vs raw"
                if latest_trace
                else None
            ),
        )
        superseded_cnt = sum(1 for e in store.all_entries() if e.superseded)
        m3.metric("Superseded / Guarded", superseded_cnt)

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
                    st.caption(f"Boundary Decision: **{badge}** (`{trace.action_decision.reason}`)")
                st.write(trace.assistant_reply)

        if (
            latest_trace
            and latest_trace.action_decision
            and latest_trace.action_decision.decision == ActionDecisionType.CONFIRM_GUARD
            and latest_trace.candidate_action is not None
            and not st.session_state.guard_status
        ):
            st.warning(latest_trace.action_decision.prompt_to_user)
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
            for e in active:
                if e.is_hard_constraint:
                    st.error(f"🔒 `{e.id}` **{e.entity}.{e.attribute}** = `{e.value}` (HARD CONSTRAINT)")
                elif e.validity == MemoryValidity.TRANSIENT_EVENT:
                    rem = max(0, (e.ttl_turns or 0) - (store.current_turn - e.created_turn))
                    st.warning(f"⏳ `{e.id}` **{e.entity}.{e.attribute}** = `{e.value}` (Transient, TTL left: {rem} turn)")
                else:
                    st.success(f"🟢 `{e.id}` **{e.entity}.{e.attribute}** = `{e.value}`")

        with t_hist:
            stale = [e for e in store.all_entries() if not e.is_active(store.current_turn)]
            if not stale:
                st.caption("(none yet)")
            for e in stale:
                if e.superseded:
                    st.markdown(f"- ~~`{e.id}` {e.entity}.{e.attribute} = {e.value}~~ *(superseded by `{e.superseded_by}`)*")
                else:
                    st.markdown(f"- ~~`{e.id}` {e.entity}.{e.attribute} = {e.value}~~ *(expired / archived)*")

        with t_audit:
            st.json(store.audit_log)


if __name__ == "__main__":
    main()
