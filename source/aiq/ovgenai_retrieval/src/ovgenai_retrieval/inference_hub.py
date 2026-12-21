# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embedder and reranker clients for NVIDIA Inference Hub (``inference-api.nvidia.com``).

kit-usd-agents-only addition (allowlisted in ``_vendor_drift_check.py``), used when
``KIT_EMBEDDER_BACKEND=inference_hub`` / ``OVAI_RERANK_BACKEND=inference_hub``.

Inference Hub differs from the hosted NVIDIA API in three ways that matter here:

* Model IDs carry a provider segment: ``nvidia/nemotron-3-embed-1b`` is served as
  ``nvidia/nvidia/nemotron-3-embed-1b``. The bundled FAISS manifests record the plain
  NVIDIA name, so :class:`InferenceHubEmbedder` keeps that name in ``model`` (read by
  the FAISS provenance checks) and sends the hub name in requests.
* Reranking is served at ``/v1/rerank`` with a ``query`` string and ``documents`` list,
  not the NIM ``/v1/ranking`` shape ``NVIDIARerank`` speaks.
* Keys are Inference Hub keys, not ``nvapi-`` keys, so they are read from
  ``INFERENCE_HUB_API_KEY`` rather than ``NVIDIA_API_KEY``.

Environment variables:

- ``INFERENCE_HUB_API_KEY`` (required)
- ``INFERENCE_HUB_BASE_URL`` (default ``https://inference-api.nvidia.com/v1``)
- ``INFERENCE_HUB_EMBEDDING_MODEL`` / ``INFERENCE_HUB_RERANK_MODEL``: hub model IDs;
  default to ``nvidia/<model>``.
"""

from __future__ import annotations

import os
from typing import Any

import requests
from langchain_core.embeddings import Embeddings
from ovgenai_retrieval.models import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANK_MODEL

ENV_API_KEY = "INFERENCE_HUB_API_KEY"
ENV_BASE_URL = "INFERENCE_HUB_BASE_URL"
ENV_EMBEDDING_MODEL = "INFERENCE_HUB_EMBEDDING_MODEL"
ENV_RERANK_MODEL = "INFERENCE_HUB_RERANK_MODEL"

DEFAULT_BASE_URL = "https://inference-api.nvidia.com/v1"

# (connect, read) seconds. requests has no default timeout, and a hung call would
# block the MCP tool invocation indefinitely.
_TIMEOUT = (10.0, 60.0)

# The hub rejects the whole rerank request when any query + document pair exceeds
# the model's 10240-token context (it ignores ``truncate``), and bundled knowledge
# chunks reach ~18k tokens. Capping documents leaves room for long queries.
_RERANK_MAX_TOKENS_PER_DOC = 4096


def hub_model_name(model: str, override_env: str) -> str:
    """Return the Inference Hub ID for ``model``, honoring the ``override_env`` variable."""
    override = os.environ.get(override_env, "").strip()
    if override:
        return override
    if model.count("/") >= 2:
        return model
    return f"nvidia/{model}"


class _HubClient:
    def __init__(self, api_key: str | None, base_url: str | None):
        key = api_key or os.environ.get(ENV_API_KEY, "").strip()
        if not key:
            raise RuntimeError(f"{ENV_API_KEY} is not set; the Inference Hub backend requires it.")
        url = (base_url or os.environ.get(ENV_BASE_URL, "").strip() or DEFAULT_BASE_URL).rstrip("/")
        self.base_url = url if url.endswith("/v1") else f"{url}/v1"
        self._headers = {
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = requests.post(f"{self.base_url}{path}", json=payload, headers=self._headers, timeout=_TIMEOUT)
        if not response.ok:
            # The hub's error body names the actual problem (unknown model, model not
            # enabled for this key, ...); requests' default message drops it.
            raise requests.HTTPError(
                f"Inference Hub {path} returned HTTP {response.status_code}: {response.text[:500]}",
                response=response,
            )
        return response.json()


class InferenceHubEmbedder(Embeddings):
    """LangChain embeddings backed by Inference Hub's ``/v1/embeddings``."""

    def __init__(
        self,
        model: str = DEFAULT_EMBEDDING_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model
        self.api_model = hub_model_name(model, ENV_EMBEDDING_MODEL)
        self._client = _HubClient(api_key, base_url)

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        data = self._client.post(
            "/embeddings",
            {
                "model": self.api_model,
                "input": texts,
                "input_type": input_type,
                "encoding_format": "float",
                "truncate": "END",
            },
        )
        rows = sorted(data["data"], key=lambda row: row.get("index", 0))
        return [row["embedding"] for row in rows]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed(list(texts), "passage")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


class InferenceHubReranker:
    """``score(query, candidates)`` reranker for :class:`~ovgenai_retrieval.hybrid.HybridRetriever`.

    Inference Hub returns relevance as a probability in ``[0, 1]`` rather than the raw
    logit the NIM ranking API returns. HybridRetriever only sorts by the score, so the
    resulting order is the same.
    """

    def __init__(
        self,
        model: str = DEFAULT_RERANK_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model
        self.api_model = hub_model_name(model, ENV_RERANK_MODEL)
        self._client = _HubClient(api_key, base_url)

    def score(self, query: str, candidates: list[str]) -> list[float]:
        if not candidates:
            return []
        data = self._client.post(
            "/rerank",
            {
                "model": self.api_model,
                "query": query,
                "documents": list(candidates),
                "top_n": len(candidates),
                "max_tokens_per_doc": _RERANK_MAX_TOKENS_PER_DOC,
            },
        )
        scores = [0.0] * len(candidates)
        for result in data.get("results", []):
            index = result.get("index")
            if isinstance(index, int) and 0 <= index < len(scores):
                scores[index] = float(result.get("relevance_score", 0.0))
        return scores
