# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from kit_fns.services.embedder_service import EmbedderFactory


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


def test_unknown_backend_lists_inference_hub():
    with pytest.raises(ValueError, match="inference_hub"):
        EmbedderFactory.create(backend="bogus")
