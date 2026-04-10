"""
Configuration and Groq LLM utilities.
"""

import os
from typing import Any, List, Optional

from groq import Groq
from groq import AuthenticationError
from langchain.llms.base import LLM
from dotenv import load_dotenv


load_dotenv()

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


def get_api_key() -> str:
    """Read Groq API key from environment."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if (
        not api_key
        or api_key.lower() in {"your_groq_api_key_here", "your_actual_groq_api_key"}
    ):
        raise ValueError(
            "Invalid GROQ_API_KEY. Put your real Groq key in .env "
            "(GROQ_API_KEY=gsk_...)."
        )
    return api_key


def get_groq_client() -> Groq:
    """Create Groq SDK client."""
    return Groq(api_key=get_api_key())


def call_groq(
    prompt: str,
    system_prompt: Optional[str] = None,
    model: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> str:
    """Call Groq chat completion and return plain text."""
    client = get_groq_client()
    messages: List[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()
    except AuthenticationError as exc:
        raise ValueError(
            "Groq authentication failed (401 invalid_api_key). "
            "Update GROQ_API_KEY in .env with a valid key."
        ) from exc


class GroqLLM(LLM):
    """
    Minimal LangChain LLM wrapper over Groq.
    Used by AgentExecutor in agent.py.
    """

    model_name: str = DEFAULT_GROQ_MODEL
    temperature: float = 0.0
    max_tokens: int = 1024

    @property
    def _llm_type(self) -> str:
        return "groq"

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> str:
        text = call_groq(
            prompt=prompt,
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if stop:
            for token in stop:
                if token in text:
                    text = text.split(token)[0]
        return text.strip()
