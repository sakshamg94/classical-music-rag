"""Provider-agnostic configuration.

All credentials and endpoints are read from environment variables so that no
secret ever lives in source control. Copy ``.env.example`` to ``.env`` and fill
in your own values, or export the variables directly.

The defaults target any OpenAI-compatible gateway (the OpenAI client, a
self-hosted vLLM server, or a hosted gateway). Nothing here is tied to a
specific vendor.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    base_url: str | None
    llm_model: str
    embed_model: str
    # Optional extra headers some gateways require, supplied as a JSON string.
    extra_headers_json: str

    @property
    def has_credentials(self) -> bool:
        """True when an API key is present.

        The library is designed so that ingestion, chunking, BM25 retrieval and
        every metric computation run *without* credentials; only the embedding,
        generation and LLM-judge paths require a key. This keeps the repo
        runnable (and reviewable) out of the box.
        """
        return bool(self.api_key)


def load_settings() -> Settings:
    return Settings(
        api_key=os.getenv("RAG_API_KEY"),
        base_url=os.getenv("RAG_BASE_URL"),  # e.g. https://api.openai.com/v1
        llm_model=os.getenv("RAG_LLM_MODEL", "gpt-4o-mini"),
        embed_model=os.getenv("RAG_EMBED_MODEL", "text-embedding-3-small"),
        extra_headers_json=os.getenv("RAG_EXTRA_HEADERS", "{}"),
    )
