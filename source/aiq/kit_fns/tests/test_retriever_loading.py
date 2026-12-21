"""Kit retrievers load each FAISS bundle once per process and keep a single copy of it."""

import sys
import types

import pytest
from kit_fns.functions import search_knowledge
from kit_fns.services import code_search_service


class _Embedder:
    model = "nvidia/nemotron-3-embed-1b"


def test_initialize_knowledge_retriever_loads_once_per_embedding_config(monkeypatch, tmp_path):
    built = []
    monkeypatch.setattr(search_knowledge, "KnowledgeRetriever", lambda **kwargs: built.append(kwargs) or object())
    monkeypatch.setattr(search_knowledge, "KNOWLEDGE_INDEX_PATH", tmp_path)
    monkeypatch.setattr(search_knowledge, "_knowledge_retriever", None)
    monkeypatch.setattr(search_knowledge, "_retriever_initialized", False)
    monkeypatch.setattr(search_knowledge, "_retriever_config_key", None)
    config = {"model": "nvidia/nemotron-3-embed-1b", "endpoint": None, "api_key": "key"}

    search_knowledge._initialize_retriever(config)
    search_knowledge._initialize_retriever(dict(config))
    assert len(built) == 1

    search_knowledge._initialize_retriever({**config, "model": "other/model"})
    assert len(built) == 2


@pytest.fixture
def shared_bundle(monkeypatch, tmp_path):
    """Point code and test search at one bundle directory, as the shipped data layout does."""
    bundle = tmp_path / "code_examples_faiss"
    bundle.mkdir()
    monkeypatch.setattr(
        code_search_service, "CODE_EXAMPLES_FAISS_PATHS", dict.fromkeys(("regular", "tests", "all"), bundle)
    )
    monkeypatch.setattr(code_search_service, "LEGACY_CODE_EXAMPLES_FAISS_PATH", bundle)
    missing = tmp_path / "missing"
    monkeypatch.setattr(
        code_search_service, "EXTRACTED_METHODS_PATHS", dict.fromkeys(("regular", "tests", "all"), missing)
    )
    monkeypatch.setattr(code_search_service, "LEGACY_EXTRACTED_METHODS_PATH", missing)
    monkeypatch.setattr(code_search_service, "FAISS_AVAILABLE", True)
    monkeypatch.setattr(code_search_service.EmbedderFactory, "create", lambda **_kwargs: _Embedder())
    return bundle


def _stub_loaders(monkeypatch, hybrid):
    """Stub the hybrid shim and the LangChain loader; return the (hybrid, LangChain) load calls."""
    hybrid_loads, langchain_loads = [], []
    shim = types.ModuleType("kit_fns.utils.hybrid_shim")
    shim.maybe_load_hybrid = lambda path, *_args, **_kwargs: hybrid_loads.append(path) or hybrid
    monkeypatch.setitem(sys.modules, "kit_fns.utils.hybrid_shim", shim)
    monkeypatch.setattr(
        "kit_fns.utils.faiss_safe.load_faiss_safe", lambda path, _embedder: langchain_loads.append(path) or object()
    )
    return hybrid_loads, langchain_loads


def test_code_and_test_search_share_one_hybrid_load(monkeypatch, shared_bundle):
    hybrid_loads, langchain_loads = _stub_loaders(monkeypatch, object())

    service = code_search_service.CodeSearchService()

    assert hybrid_loads == [str(shared_bundle)]
    assert langchain_loads == []
    assert service._hybrid_code is not None
    assert service._hybrid_test is service._hybrid_code
    # Test results stay unfiltered, as they were when the shared bundle was loaded twice.
    assert service._has_test_index
    assert service.is_available()


def test_code_and_test_search_share_one_langchain_load_when_hybrid_is_off(monkeypatch, shared_bundle):
    hybrid_loads, langchain_loads = _stub_loaders(monkeypatch, None)

    service = code_search_service.CodeSearchService()

    assert hybrid_loads == [str(shared_bundle)]
    assert langchain_loads == [str(shared_bundle)]
    assert service.code_vectorstore is not None
    assert service.test_vectorstore is service.code_vectorstore
    assert service._has_test_index
