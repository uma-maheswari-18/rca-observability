"""
LLM Router
==========
Works with any LLM provider — just set env vars.
Supports: groq, openai, anthropic (easily extendable)

Usage:
    llm = LLMRouter()
    for token in llm.stream(system_prompt, user_prompt):
        ...
"""

import os
from typing import Generator


class LLMRouter:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "groq").lower()
        self.model    = self._get_model()
        self.client   = self._init_client()
        print(f"[LLMRouter] ✅ Provider={self.provider}  Model={self.model}")

    def _get_model(self) -> str:
        defaults = {
            "groq":      "llama-3.3-70b-versatile",
            "openai":    "gpt-4o-mini",
            "anthropic": "claude-3-haiku-20240307",
        }
        return os.getenv("LLM_MODEL", defaults.get(self.provider, "llama-3.3-70b-versatile"))

    def _init_client(self):
        if self.provider == "groq":
            from groq import Groq
            return Groq(api_key=os.getenv("GROQ_API_KEY"))

        elif self.provider == "openai":
            from openai import OpenAI
            return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        elif self.provider == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}. Use groq/openai/anthropic")

    def stream(self, system_prompt: str, user_prompt: str) -> Generator[str, None, None]:
        """Stream tokens. Works the same regardless of provider."""

        if self.provider == "groq":
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system",  "content": system_prompt},
                    {"role": "user",    "content": user_prompt},
                ],
                stream=True,
                temperature=0.1,
            )
            for chunk in stream:
                token = chunk.choices[0].delta.content or ""
                if token:
                    yield token

        elif self.provider == "openai":
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                stream=True,
            )
            for chunk in stream:
                token = chunk.choices[0].delta.content or ""
                if token:
                    yield token

        elif self.provider == "anthropic":
            with self.client.messages.stream(
                model=self.model,
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            ) as stream:
                for token in stream.text_stream:
                    yield token