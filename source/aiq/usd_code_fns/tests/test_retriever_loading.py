# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrievers load each FAISS bundle once per process and keep a single copy of it."""

import json
import sys
import types

import pytest
from omni_aiq_usd_code.functions import get_usd_code_example, get_usd_knowledge
from omni_aiq_usd_code.services import retrieval


class _Embedder:
    model = "test/embedder"


class _Store:
    def as_retriever(self, **_kwargs):
        return "langchain-retriever"


def _write_bundle(path, model="test/embedder"):
    path.mkdir(exist_ok=True)
    (path / "index.faiss").write_bytes(b"")
    (path / "index.json").write_text("{}", encoding="utf-8")
    (path / "manifest.json").write_text(json.dumps({"embeddings": {"model": model, "dim": 3}}), encoding="utf-8")


def _stub_loaders(monkeypatch, hybrid):
    """Stub the hybrid shim and the LangChain loader; return the LangChain load calls."""
    shim = types.ModuleType("omni_aiq_usd_code.utils.hybrid_shim")
    shim.maybe_load_hybrid = lambda *_args, **_kwargs: hybrid
    monkeypatch.setitem(sys.modules, "omni_aiq_usd_code.utils.hybrid_shim", shim)
    langchain_loads = []
    monkeypatch.setattr(
        "omni_aiq_usd_code.utils.faiss_safe.load_faiss_safe",
        lambda path, _embedder: langchain_loads.append(path) or _Store(),
    )
    monkeypatch.setattr(retrieval, "create_embeddings", lambda *_args, **_kwargs: _Embedder())
    return langchain_loads


@pytest.mark.parametrize(
    "module, retriever_attr, path_attr",
    [
        (get_usd_code_example, "_code_retriever", "FAISS_CODE_INDEX_PATH"),
        (get_usd_knowledge, "_knowledge_retriever", "FAISS_KNOWLEDGE_INDEX_PATH"),
    ],
)
def test_initialize_retriever_loads_once_per_embedding_config(monkeypatch, tmp_path, module, retriever_attr, path_attr):
    built = []
    monkeypatch.setattr(module, "Retriever", lambda **kwargs: built.append(kwargs) or object())
    monkeypatch.setattr(module, path_attr, tmp_path)
    monkeypatch.setattr(module, retriever_attr, None)
    monkeypatch.setattr(module, "_retriever_initialized", False)
    monkeypatch.setattr(module, "_retriever_config_key", None)
    config = {"model": "nvidia/nemotron-3-embed-1b", "endpoint": None, "api_key": "key"}

    module._initialize_retriever(config)
    module._initialize_retriever(dict(config))
    assert len(built) == 1

    module._initialize_retriever({**config, "model": "other/model"})
    assert len(built) == 2
    assert getattr(module, retriever_attr) is not None


def test_retriever_skips_langchain_copy_when_hybrid_loads(monkeypatch, tmp_path):
    hybrid = object()
    langchain_loads = _stub_loaders(monkeypatch, hybrid)
    _write_bundle(tmp_path)

    retriever = retrieval.Retriever(load_path=str(tmp_path))

    assert retriever._hybrid is hybrid
    assert retriever.vectordb is None
    assert langchain_loads == []


def test_retriever_loads_langchain_store_when_hybrid_is_off(monkeypatch, tmp_path):
    langchain_loads = _stub_loaders(monkeypatch, None)
    _write_bundle(tmp_path)

    retriever = retrieval.Retriever(load_path=str(tmp_path))

    assert retriever._hybrid is None
    assert langchain_loads == [str(tmp_path)]
    assert retriever.retriever == "langchain-retriever"


def test_retriever_rejects_embedding_model_mismatch_on_hybrid_path(monkeypatch, tmp_path):
    _stub_loaders(monkeypatch, object())
    _write_bundle(tmp_path, model="other/embedder")

    with pytest.raises(ValueError, match="Embedding model mismatch"):
        retrieval.Retriever(load_path=str(tmp_path))
