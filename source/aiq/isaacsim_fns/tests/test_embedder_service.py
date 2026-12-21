# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from isaacsim_fns.config import DEFAULT_EMBEDDING_ENDPOINT
from isaacsim_fns.services.embedder_service import (
    EmbedderFactory,
    EmbeddingBackendError,
    LocalEmbedder,
    guard_backend_errors,
)


class _Response:
    def __init__(self, embeddings):
        self._embeddings = embeddings

    def raise_for_status(self):
        return None

    def json(self):
        return {"data": [{"embedding": embedding} for embedding in self._embeddings]}


class _Requests:
    def __init__(self):
        self.calls = []

    def post(self, url, *, json, headers, timeout):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return _Response([[float(i)] for i, _ in enumerate(json["input"])])


def test_hosted_embedding_endpoint_uses_integrate_api():
    assert DEFAULT_EMBEDDING_ENDPOINT == "https://integrate.api.nvidia.com/v1"


def test_local_embedder_uses_supported_input_types():
    embedder = LocalEmbedder("https://embedder", model="nvidia/nemotron-3-embed-1b")
    requests = _Requests()
    embedder._requests = requests

    assert embedder.embed_documents(["one", "two"]) == [[0.0], [1.0]]
    assert embedder.embed_query("three") == [0.0]

    document_call, query_call = requests.calls
    assert document_call["url"] == "https://embedder/v1/embeddings"
    assert document_call["json"]["input_type"] == "passage"
    assert query_call["json"]["input_type"] == "query"


class _RaisingEmbedder:
    model = "nvidia/retired-model"

    def embed_query(self, text):
        raise Exception("[410] Gone")

    def embed_documents(self, texts):
        raise Exception("[410] Gone")


def test_guarded_embedder_exposes_model_and_names_it_in_errors():
    wrapped = guard_backend_errors(_RaisingEmbedder())
    # load_faiss_safe reads ``embeddings.model`` for its provenance check.
    assert wrapped.model == "nvidia/retired-model"

    with pytest.raises(EmbeddingBackendError, match=r"model: nvidia/retired-model.*\[410\] Gone"):
        wrapped.embed_query("q")


def test_inference_hub_backend_uses_hub_key_and_keeps_index_model_name(monkeypatch):
    from ovgenai_retrieval.inference_hub import InferenceHubEmbedder

    monkeypatch.setenv("KIT_EMBEDDER_BACKEND", "inference_hub")
    monkeypatch.setenv("INFERENCE_HUB_API_KEY", "sk-hub-test")
    monkeypatch.delenv("INFERENCE_HUB_EMBEDDING_MODEL", raising=False)

    embedder = EmbedderFactory.create(api_key="nvapi-not-for-the-hub", model="nvidia/nemotron-3-embed-1b")

    assert isinstance(embedder, InferenceHubEmbedder)
    assert embedder.model == "nvidia/nemotron-3-embed-1b"
    assert embedder.api_model == "nvidia/nvidia/nemotron-3-embed-1b"
    assert embedder._client._headers["Authorization"] == "Bearer sk-hub-test"


def test_inference_hub_backend_without_key_fails_at_creation(monkeypatch):
    monkeypatch.delenv("INFERENCE_HUB_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="INFERENCE_HUB_API_KEY"):
        EmbedderFactory.create(backend="inference_hub")
