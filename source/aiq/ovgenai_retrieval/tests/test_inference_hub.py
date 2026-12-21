# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`ovgenai_retrieval.inference_hub`."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import requests
from ovgenai_retrieval.inference_hub import (
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_EMBEDDING_MODEL,
    ENV_RERANK_MODEL,
    InferenceHubEmbedder,
    InferenceHubReranker,
    hub_model_name,
)


@pytest.fixture(autouse=True)
def _hub_env(monkeypatch):
    for var in (ENV_BASE_URL, ENV_EMBEDDING_MODEL, ENV_RERANK_MODEL):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(ENV_API_KEY, "sk-hub-test")


def _response(payload, status=200, text=""):
    resp = MagicMock()
    resp.ok = status < 400
    resp.status_code = status
    resp.text = text
    resp.json.return_value = payload
    return resp


def test_hub_model_name_prefixes_nvidia_provider():
    assert hub_model_name("nvidia/nemotron-3-embed-1b", ENV_EMBEDDING_MODEL) == "nvidia/nvidia/nemotron-3-embed-1b"


def test_hub_model_name_keeps_ids_that_already_name_a_provider():
    assert hub_model_name("nvidia/qwen/qwen3-embedding-8b", ENV_EMBEDDING_MODEL) == "nvidia/qwen/qwen3-embedding-8b"


def test_hub_model_name_env_override_wins(monkeypatch):
    monkeypatch.setenv(ENV_RERANK_MODEL, "nvidia/nvidia/nemotron-3.5-rerank-8b-bf16")
    assert hub_model_name("nvidia/llama-nemotron-rerank-vl-1b-v2", ENV_RERANK_MODEL) == (
        "nvidia/nvidia/nemotron-3.5-rerank-8b-bf16"
    )


def test_missing_key_raises_at_construction(monkeypatch):
    monkeypatch.delenv(ENV_API_KEY, raising=False)
    with pytest.raises(RuntimeError, match=ENV_API_KEY):
        InferenceHubEmbedder()
    with pytest.raises(RuntimeError, match=ENV_API_KEY):
        InferenceHubReranker()


def test_embedder_keeps_index_model_name_and_sends_hub_name():
    """``model`` must stay the name recorded in FAISS manifests (load_faiss_safe
    compares them); only the request uses the hub ID."""
    payload = {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}
    with patch("requests.post", return_value=_response(payload)) as post:
        emb = InferenceHubEmbedder(model="nvidia/nemotron-3-embed-1b")
        assert emb.embed_query("q") == [0.1, 0.2]

    assert emb.model == "nvidia/nemotron-3-embed-1b"
    assert emb.api_model == "nvidia/nvidia/nemotron-3-embed-1b"
    url = post.call_args.args[0]
    kwargs = post.call_args.kwargs
    assert url == "https://inference-api.nvidia.com/v1/embeddings"
    assert kwargs["headers"]["Authorization"] == "Bearer sk-hub-test"
    assert kwargs["json"] == {
        "model": "nvidia/nvidia/nemotron-3-embed-1b",
        "input": ["q"],
        "input_type": "query",
        "encoding_format": "float",
        "truncate": "END",
    }
    assert kwargs["timeout"]


def test_embedder_documents_use_passage_input_type_and_index_order():
    payload = {"data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]}
    with patch("requests.post", return_value=_response(payload)) as post:
        emb = InferenceHubEmbedder()
        assert emb.embed_documents(["a", "b"]) == [[1.0], [2.0]]
    assert post.call_args.kwargs["json"]["input_type"] == "passage"


def test_embedder_empty_documents_skip_request():
    with patch("requests.post") as post:
        assert InferenceHubEmbedder().embed_documents([]) == []
    post.assert_not_called()


@pytest.mark.parametrize(
    "base_url",
    ["https://hub.example", "https://hub.example/", "https://hub.example/v1", "https://hub.example/v1/"],
)
def test_base_url_env_normalized_to_v1(monkeypatch, base_url):
    monkeypatch.setenv(ENV_BASE_URL, base_url)
    with patch("requests.post", return_value=_response({"data": [{"embedding": [0.0]}]})) as post:
        InferenceHubEmbedder().embed_query("q")
    assert post.call_args.args[0] == "https://hub.example/v1/embeddings"


def test_http_error_includes_status_and_hub_message():
    body = '{"error":{"message":"model is not available for this API key"}}'
    with patch("requests.post", return_value=_response({}, status=403, text=body)):
        emb = InferenceHubEmbedder()
        with pytest.raises(requests.HTTPError, match="HTTP 403.*not available for this API key") as excinfo:
            emb.embed_query("q")
    assert excinfo.value.response.status_code == 403


def test_reranker_maps_scores_back_to_candidate_order():
    payload = {
        "results": [
            {"index": 2, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.5},
        ]
    }
    with patch("requests.post", return_value=_response(payload)) as post:
        rr = InferenceHubReranker()
        assert rr.score("q", ["a", "b", "c"]) == [0.5, 0.0, 0.9]

    assert post.call_args.args[0] == "https://inference-api.nvidia.com/v1/rerank"
    sent = post.call_args.kwargs["json"]
    assert sent["model"] == "nvidia/nvidia/llama-nemotron-rerank-vl-1b-v2"
    assert sent["query"] == "q"
    assert sent["documents"] == ["a", "b", "c"]
    assert sent["top_n"] == 3
    assert sent["max_tokens_per_doc"] > 0


def test_reranker_ignores_out_of_range_indices():
    payload = {"results": [{"index": 7, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4}]}
    with patch("requests.post", return_value=_response(payload)):
        assert InferenceHubReranker().score("q", ["a"]) == [0.4]


def test_reranker_empty_candidates_skip_request():
    with patch("requests.post") as post:
        assert InferenceHubReranker().score("q", []) == []
    post.assert_not_called()
