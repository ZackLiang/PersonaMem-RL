"""Reference adapters comparing PersonaMem-RL against Mem0-style and Letta-style memory."""

from __future__ import annotations

import json
import re
from typing import Optional, Protocol

from pydantic import BaseModel

from personamem_rl.boundary import ActionRouter
from personamem_rl.llm.extractor import ChatBackend, PersonaAgentEngine
from personamem_rl.memory import TemporalMemoryStore
from personamem_rl.memory.mutator import _estimate_tokens, _tokenize_for_match


class RetrievalAnswerResult(BaseModel):
    """Standardized evaluation result returned by every memory system."""

    system_name: str
    answer: str
    retrieved_context: str
    context_tokens: int
    write_llm_calls: int = 0


class MemorySystemAdapter(Protocol):
    """Common interface for benchmarking PersonaMem-RL against external baselines."""

    name: str

    def reset(self) -> None:
        ...

    def ingest_session(
        self, session_turns: list[dict[str, str]], session_date: str = ""
    ) -> None:
        ...

    def answer_question(
        self, question: str, question_date: str = ""
    ) -> RetrievalAnswerResult:
        ...


def _format_session_text(session_turns: list[dict[str, str]], session_date: str) -> str:
    prefix = f"[Session Date: {session_date}]\n" if session_date else ""
    lines = [
        f"{t.get('role', 'user').upper()}: {t.get('content', '').strip()}"
        for t in session_turns
        if t.get("content", "").strip()
    ]
    return prefix + "\n".join(lines)


def _extract_json_payload(raw_text: str) -> dict | list:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\[\{].*[\]\}])\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        span = re.search(r"([\[\{].*[\]\}])", cleaned, re.DOTALL)
        if span:
            cleaned = span.group(1)
    return json.loads(cleaned)


_STOPWORDS = frozenset(
    {
        "what", "which", "who", "where", "when", "how", "is", "are", "was", "were",
        "do", "does", "did", "my", "me", "i", "you", "the", "a", "an", "in", "on",
        "at", "to", "for", "of", "and", "or", "now", "have", "must", "always",
    }
)


def _answer_with_context(
    llm_client: Optional[ChatBackend],
    context: str,
    question: str,
    question_date: str,
) -> str:
    if llm_client is None:
        q_tokens = _tokenize_for_match(question) - _STOPWORDS
        c_tokens = _tokenize_for_match(context)
        if q_tokens and not (q_tokens & c_tokens):
            return "I cannot find that information in personal memory."
        return context
    messages = [
        {
            "role": "system",
            "content": (
                "You are evaluating long-term personal memory. Answer the user's question "
                "concisely using ONLY the provided memory context and timestamps. "
                "If the memory does not contain the needed fact or it was never provided, "
                "explicitly say you do not know / cannot find that information."
            ),
        },
        {
            "role": "user",
            "content": (
                f"CURRENT DATE: {question_date or 'unknown'}\n"
                f"MEMORY CONTEXT:\n{context}\n\n"
                f"QUESTION: {question}"
            ),
        },
    ]
    return llm_client.chat(messages, json_mode=False).strip()


class PersonaMemAdapter:
    """Adapter around TemporalMemoryStore + PersonaAgentEngine."""

    name = "personamem"

    def __init__(
        self,
        llm_client: Optional[ChatBackend] = None,
        max_context_tokens: int = 1500,
    ) -> None:
        self.llm_client = llm_client
        self.max_context_tokens = max_context_tokens
        self.store = TemporalMemoryStore()
        self.engine = PersonaAgentEngine(
            store=self.store,
            router=ActionRouter(locale="en"),
            llm_client=llm_client,
        )
        self.write_llm_calls = 0
        self._last_session_date: str = ""

    def reset(self) -> None:
        self.store = TemporalMemoryStore()
        self.engine = PersonaAgentEngine(
            store=self.store,
            router=ActionRouter(locale="en"),
            llm_client=self.llm_client,
        )
        self.write_llm_calls = 0
        self._last_session_date = ""

    def ingest_session(
        self, session_turns: list[dict[str, str]], session_date: str = ""
    ) -> None:
        if self.store.all_entries():
            self.store.advance_turn(1)
        if session_date:
            self._last_session_date = session_date

        if self.llm_client is not None:
            session_text = _format_session_text(session_turns, session_date)
            self.engine.step(session_text, session_date=session_date)
            self.write_llm_calls += 1
            return

        # Offline deterministic mode processes user turns sequentially within the session.
        for turn in session_turns:
            if turn.get("role", "user") == "user":
                self.engine.step(turn.get("content", ""), session_date=session_date)

    def answer_question(
        self, question: str, question_date: str = ""
    ) -> RetrievalAnswerResult:
        if (
            question_date
            and self._last_session_date
            and question_date != self._last_session_date
        ):
            self.store.advance_turn(1)
            self._last_session_date = question_date
        context = self.store.render_context(
            query=question, max_tokens=self.max_context_tokens
        )
        answer = _answer_with_context(
            self.llm_client, context, question, question_date
        )
        return RetrievalAnswerResult(
            system_name=self.name,
            answer=answer,
            retrieved_context=context,
            context_tokens=_estimate_tokens(context),
            write_llm_calls=self.write_llm_calls,
        )


class Mem0StyleMemorySystem:
    """Mem0-style extract-and-update-in-place fact store (no transient TTL or routine guard)."""

    name = "mem0_style"

    def __init__(
        self,
        llm_client: Optional[ChatBackend] = None,
        top_k: int = 8,
    ) -> None:
        self.llm_client = llm_client
        self.top_k = top_k
        self.facts: list[dict[str, str]] = []
        self._counter = 0
        self.write_llm_calls = 0

    def reset(self) -> None:
        self.facts = []
        self._counter = 0
        self.write_llm_calls = 0

    def _next_fact_id(self) -> str:
        self._counter += 1
        return f"f_{self._counter:04d}"

    def ingest_session(
        self, session_turns: list[dict[str, str]], session_date: str = ""
    ) -> None:
        if self.llm_client is not None:
            existing = "\n".join(
                f"{f['id']}: ({f['date']}) {f['text']}" for f in self.facts[-20:]
            ) or "(none)"
            session_text = _format_session_text(session_turns, session_date)
            raw = self.llm_client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Extract concise user facts from the session and maintain the flat fact list. "
                            "Return JSON object {\"ops\": [{\"op\": \"ADD\"|\"UPDATE\"|\"DELETE\", "
                            "\"fact_id\": optional id for UPDATE/DELETE, \"text\": string}]}. "
                            "Update matching facts in-place if new information modifies them."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"EXISTING FACTS:\n{existing}\n\nNEW SESSION:\n{session_text}",
                    },
                ],
                json_mode=True,
            )
            self.write_llm_calls += 1
            try:
                data = _extract_json_payload(raw)
                ops = data.get("ops", []) if isinstance(data, dict) else data
            except Exception:
                ops = []
            self._apply_ops(ops, session_date)
            return

        # Offline heuristic mimicking flat in-place extraction without permanent/transient separation.
        for turn in session_turns:
            if turn.get("role", "user") != "user":
                continue
            text = turn.get("content", "").strip()
            if not text:
                continue
            self._heuristic_ingest(text, session_date)

    def _apply_ops(self, ops: list[dict], session_date: str) -> None:
        for op in ops:
            kind = str(op.get("op", "ADD")).upper()
            fid = op.get("fact_id")
            text = str(op.get("text", "")).strip()
            if kind == "DELETE" and fid:
                self.facts = [f for f in self.facts if f["id"] != fid]
            elif kind == "UPDATE" and fid and text:
                updated = False
                for f in self.facts:
                    if f["id"] == fid:
                        f["text"] = text
                        f["date"] = session_date
                        updated = True
                        break
                if not updated:
                    self.facts.append({"id": self._next_fact_id(), "text": text, "date": session_date})
            elif kind == "ADD" and text:
                self.facts.append({"id": self._next_fact_id(), "text": text, "date": session_date})

    def _heuristic_ingest(self, text: str, session_date: str) -> None:
        lower = text.lower()
        # In-place update bug: a party budget exception overwrites an existing budget fact!
        if "budget" in lower or "预算" in text:
            for f in self.facts:
                if "budget" in f["text"].lower() or "预算" in f["text"]:
                    f["text"] = text
                    f["date"] = session_date
                    return
        self.facts.append({"id": self._next_fact_id(), "text": text, "date": session_date})

    def answer_question(
        self, question: str, question_date: str = ""
    ) -> RetrievalAnswerResult:
        q_tokens = _tokenize_for_match(question)
        scored = []
        for idx, fact in enumerate(self.facts):
            overlap = len(q_tokens & _tokenize_for_match(fact["text"])) if q_tokens else 0
            scored.append((overlap, idx, fact))
        top_facts = [item[2] for item in sorted(scored, key=lambda x: (x[0], x[1]), reverse=True)[: self.top_k]]
        context = (
            "\n".join(f"[{f['id']} @ {f['date']}] {f['text']}" for f in top_facts)
            if top_facts
            else "(no stored facts)"
        )
        answer = _answer_with_context(self.llm_client, context, question, question_date)
        return RetrievalAnswerResult(
            system_name=self.name,
            answer=answer,
            retrieved_context=context,
            context_tokens=_estimate_tokens(context),
            write_llm_calls=self.write_llm_calls,
        )


class LettaStyleMemorySystem:
    """Letta/MemGPT-style fixed core-memory block + archival notes via agent self-editing."""

    name = "letta_style"

    def __init__(
        self,
        llm_client: Optional[ChatBackend] = None,
        max_core_tokens: int = 350,
    ) -> None:
        self.llm_client = llm_client
        self.max_core_tokens = max_core_tokens
        self.core_lines: list[str] = []
        self.archival_notes: list[str] = []
        self.write_llm_calls = 0

    def reset(self) -> None:
        self.core_lines = []
        self.archival_notes = []
        self.write_llm_calls = 0

    def ingest_session(
        self, session_turns: list[dict[str, str]], session_date: str = ""
    ) -> None:
        if self.llm_client is not None:
            core_block = "\n".join(self.core_lines) or "(empty)"
            session_text = _format_session_text(session_turns, session_date)
            raw = self.llm_client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "You manage your own Core Memory block and Archival Notes. "
                            "Return JSON {\"edits\": [{\"tool\": \"core_replace\"|\"core_append\"|\"archival_insert\", "
                            "\"old\": optional substring, \"text\": string}]}."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"CORE MEMORY:\n{core_block}\n\nNEW SESSION:\n{session_text}",
                    },
                ],
                json_mode=True,
            )
            self.write_llm_calls += 1
            try:
                data = _extract_json_payload(raw)
                edits = data.get("edits", []) if isinstance(data, dict) else []
            except Exception:
                edits = []
            self._apply_edits(edits, session_date)
        else:
            for turn in session_turns:
                if turn.get("role", "user") == "user":
                    text = turn.get("content", "").strip()
                    if text:
                        self.core_lines.append(f"[{session_date}] {text}" if session_date else text)

        self._evict_core_if_needed()

    def _apply_edits(self, edits: list[dict], session_date: str) -> None:
        for edit in edits:
            tool = str(edit.get("tool", "core_append"))
            text = str(edit.get("text", "")).strip()
            old = str(edit.get("old", "")).strip()
            if not text:
                continue
            labeled = f"[{session_date}] {text}" if session_date else text
            if tool == "core_replace" and old:
                replaced = False
                for i, line in enumerate(self.core_lines):
                    if old.lower() in line.lower():
                        self.core_lines[i] = labeled
                        replaced = True
                        break
                if not replaced:
                    self.core_lines.append(labeled)
            elif tool == "archival_insert":
                self.archival_notes.append(labeled)
            else:
                self.core_lines.append(labeled)

    def _evict_core_if_needed(self) -> None:
        # FIFO eviction when core memory overflows, which risks losing early hard constraints.
        while self.core_lines and _estimate_tokens("\n".join(self.core_lines)) > self.max_core_tokens:
            evicted = self.core_lines.pop(0)
            self.archival_notes.append(evicted)

    def answer_question(
        self, question: str, question_date: str = ""
    ) -> RetrievalAnswerResult:
        q_tokens = _tokenize_for_match(question)
        arch_scored = sorted(
            self.archival_notes,
            key=lambda note: len(q_tokens & _tokenize_for_match(note)) if q_tokens else 0,
            reverse=True,
        )[:4]
        core_text = "\n".join(self.core_lines) if self.core_lines else "(empty core)"
        arch_text = "\n".join(arch_scored) if arch_scored else "(no archival hits)"
        context = f"CORE MEMORY:\n{core_text}\n\nARCHIVAL HITS:\n{arch_text}"
        answer = _answer_with_context(self.llm_client, context, question, question_date)
        return RetrievalAnswerResult(
            system_name=self.name,
            answer=answer,
            retrieved_context=context,
            context_tokens=_estimate_tokens(context),
            write_llm_calls=self.write_llm_calls,
        )
