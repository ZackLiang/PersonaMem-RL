"""Minimal httpx-based OpenAI-compatible client supporting Gemini, DeepSeek, Qwen, and OpenAI."""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.5-flash",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
    },
}


class LLMConfig(BaseModel):
    """Configuration for calling any OpenAI-compatible Chat Completions endpoint."""

    provider: str = "gemini"
    api_key: str
    base_url: str = ""
    model: str = ""
    temperature: float = 0.2
    timeout_seconds: float = 45.0

    def resolved_base_url(self) -> str:
        if self.base_url.strip():
            return self.base_url.strip().rstrip("/")
        preset = PROVIDER_PRESETS.get(self.provider, PROVIDER_PRESETS["openai"])
        return preset["base_url"].rstrip("/")

    def resolved_model(self) -> str:
        if self.model.strip():
            return self.model.strip()
        preset = PROVIDER_PRESETS.get(self.provider, PROVIDER_PRESETS["openai"])
        return preset["default_model"]


class OpenAICompatClient:
    """Thin synchronous wrapper over /chat/completions via httpx."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._url = f"{config.resolved_base_url()}/chat/completions"

    def chat(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = False,
    ) -> str:
        """Send chat messages and return assistant text content."""
        payload: dict[str, Any] = {
            "model": self.config.resolved_model(),
            "messages": messages,
            "temperature": self.config.temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            resp = client.post(self._url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"Empty choices in LLM response: {data}")
        return str(choices[0]["message"]["content"])
