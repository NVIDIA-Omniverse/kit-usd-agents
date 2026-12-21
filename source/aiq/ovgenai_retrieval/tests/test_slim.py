from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from ovgenai_retrieval._compat import load_json_docstore
from ovgenai_retrieval.semantic import SemanticSearcher
from ovgenai_retrieval.slim import main, slim_bundle


def _write_bundle(bundle: Path, metadata: dict, n: int = 64, dim: int = 32) -> np.ndarray:
    bundle.mkdir(parents=True)
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(n, dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)
    faiss.write_index(index, str(bundle / "index.faiss"))
    docstore = {
        f"d{i}": {"page_content": f"doc {i} \U0001f680", "metadata": {**metadata, "index_text": f"title {i}"}}
        for i in range(n)
    }
    payload = {
        "format_version": 1,
        "docstore": docstore,
        "index_to_docstore_id": {str(i): f"d{i}" for i in range(n)},
    }
    (bundle / "index.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    manifest = {"bundle_id": bundle.name, "chunks": {"count": n, "metadata_fields": sorted([*metadata, "index_text"])}}
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return vectors


def _records(bundle: Path) -> list[tuple]:
    store = load_json_docstore(bundle / "index.json")
    return [(r.doc_id, r.content, r.index_text, r.metadata) for r in store.records]


def test_flat_index_is_reencoded_as_fp16_with_the_same_ranking(tmp_path: Path):
    bundle = tmp_path / "bundle"
    vectors = _write_bundle(bundle, {"url": "u"})
    queries = vectors[:10] + np.random.default_rng(1).normal(scale=0.05, size=vectors[:10].shape).astype(np.float32)
    _, before = faiss.read_index(str(bundle / "index.faiss")).search(queries, 10)

    assert slim_bundle(bundle) == ["index.faiss", "index.json"]

    compact = faiss.read_index(str(bundle / "index.faiss"))
    assert isinstance(compact, faiss.IndexScalarQuantizer)
    assert (compact.d, compact.ntotal, compact.metric_type) == (32, 64, faiss.METRIC_L2)
    _, after = compact.search(queries, 10)
    np.testing.assert_array_equal(before, after)


def test_docstore_is_rewritten_ascii_only_with_identical_records(tmp_path: Path):
    bundle = tmp_path / "bundle"
    _write_bundle(bundle, {"url": "u"})
    before = _records(bundle)

    slim_bundle(bundle)

    assert (bundle / "index.json").read_bytes().isascii()
    assert _records(bundle) == before


def test_unused_usd_code_fields_are_dropped_from_docstore_and_manifest(tmp_path: Path):
    bundle = tmp_path / "omni_aiq_usd_code" / "data" / "v25.11" / "code_rag"
    _write_bundle(bundle, {"class_code": "class A: ...", "method_description": "does A", "url": "u"})

    slim_bundle(bundle)

    assert {k for _, _, _, metadata in _records(bundle) for k in metadata} == {"url"}
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["chunks"]["metadata_fields"] == ["index_text", "url"]


def test_fields_are_kept_for_bundles_of_other_packages(tmp_path: Path):
    bundle = tmp_path / "kit_fns" / "data" / "110.1" / "code_rag"
    _write_bundle(bundle, {"class_code": "class A: ...", "url": "u"})

    slim_bundle(bundle)

    assert {k for _, _, _, metadata in _records(bundle) for k in metadata} == {"class_code", "url"}


def test_second_run_changes_nothing(tmp_path: Path):
    bundle = tmp_path / "omni_aiq_usd_code" / "code_rag"
    _write_bundle(bundle, {"class_code": "class A: ..."})
    slim_bundle(bundle)
    contents = {f.name: f.read_bytes() for f in bundle.iterdir()}

    assert slim_bundle(bundle) == []
    assert {f.name: f.read_bytes() for f in bundle.iterdir()} == contents


def test_main_slims_legacy_bundles_and_they_still_serve(tiny_text_bundle: Path, stub_embedder, tmp_path: Path):
    queries = ["how to duplicate", "create an extension", "treeview model", "hydra delegate"]
    before = SemanticSearcher(tiny_text_bundle / "index.faiss", stub_embedder)
    expected = [[i for i, _ in before.top_k(q, k=3)] for q in queries]
    no_docstore = tmp_path / "no_docstore"
    no_docstore.mkdir()
    faiss.write_index(faiss.IndexFlatL2(4), str(no_docstore / "index.faiss"))

    assert main([str(tmp_path)]) == 0

    after = SemanticSearcher(tiny_text_bundle / "index.faiss", stub_embedder)
    assert isinstance(after._index, faiss.IndexScalarQuantizer)
    assert [[i for i, _ in after.top_k(q, k=3)] for q in queries] == expected
    assert isinstance(faiss.read_index(str(no_docstore / "index.faiss")), faiss.IndexFlat)
