# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shrink the FAISS bundles installed in an image so the MCP server fits its pod memory.

kit-usd-agents-only addition (allowlisted in ``_vendor_drift_check.py``). The MaaS
Dockerfiles run it once at build time::

    python -m ovgenai_retrieval.slim /usr/local/lib/python3.13/site-packages

Every directory under the given roots holding ``index.faiss`` plus a faiss-safe
``index.json`` is rewritten in place:

* A flat float32 index becomes an ``IndexScalarQuantizer`` storing 16-bit floats.
  Vector memory halves, at a precision loss too small to reorder results in practice.
* ``index.json`` is re-serialized ASCII-only. A single character outside the Basic
  Multilingual Plane makes Python decode the whole file at 4 bytes per character,
  so parsing USD's 222 MB docstore briefly took more than 1 GB.
* Metadata fields listed in :data:`UNUSED_METADATA_FIELDS` are dropped.

Running it again on an already slim bundle changes nothing.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

# (package directory, bundle directory) -> metadata fields that no MCP tool reads.
UNUSED_METADATA_FIELDS: dict[tuple[str, str], tuple[str, ...]] = {
    # get_rag_context_code formats only index_text, page_content and the token counts.
    # class_code repeats the full class source on every one of its methods (99 MB in v25.11).
    ("omni_aiq_usd_code", "code_rag"): ("class_code", "method_description"),
}


def unused_fields_for(bundle: Path) -> tuple[str, ...]:
    for (package, name), fields in UNUSED_METADATA_FIELDS.items():
        if bundle.name == name and package in bundle.parts:
            return fields
    return ()


def _replace(path: Path, write: Callable[[Path], None]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def slim_faiss(path: Path) -> bool:
    """Re-encode a flat float32 index with 16-bit floats. Returns False if it was not flat."""
    import faiss

    index = faiss.read_index(str(path))
    if not isinstance(index, faiss.IndexFlat):
        return False
    vectors = index.reconstruct_n(0, index.ntotal)
    compact = faiss.IndexScalarQuantizer(index.d, faiss.ScalarQuantizer.QT_fp16, index.metric_type)
    del index
    compact.add(vectors)
    _replace(path, lambda tmp: faiss.write_index(compact, str(tmp)))
    return True


def slim_docstore(path: Path, drop: tuple[str, ...] = ()) -> bool:
    """Drop ``drop`` metadata fields and rewrite as ASCII. Returns False if nothing changed."""
    raw = path.read_bytes()
    data = json.loads(raw)
    docs = data.get("docstore") or data.get("documents") or {}
    dropped = False
    for doc in docs.values():
        metadata = doc.get("metadata") or {}
        for field in drop:
            if field in metadata:
                del metadata[field]
                dropped = True
    if raw.isascii() and not dropped:
        return False
    _replace(path, lambda tmp: tmp.write_text(json.dumps(data, ensure_ascii=True), encoding="ascii"))
    return True


def _drop_from_manifest(path: Path, drop: tuple[str, ...]) -> None:
    if not path.exists():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    chunks = manifest.get("chunks") or {}
    if "metadata_fields" not in chunks:
        return
    chunks["metadata_fields"] = [f for f in chunks["metadata_fields"] if f not in drop]
    _replace(path, lambda tmp: tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8"))


def slim_bundle(bundle: Path) -> list[str]:
    """Slim one bundle directory in place and return the names of the files rewritten."""
    changed = []
    if slim_faiss(bundle / "index.faiss"):
        changed.append("index.faiss")
    drop = unused_fields_for(bundle)
    if slim_docstore(bundle / "index.json", drop):
        changed.append("index.json")
        if drop:
            _drop_from_manifest(bundle / "manifest.json", drop)
    return changed


def _size_mb(bundle: Path) -> int:
    return sum(f.stat().st_size for f in bundle.iterdir() if f.is_file()) >> 20


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shrink FAISS bundles in place (fp16 vectors, ASCII docstore).")
    parser.add_argument("roots", nargs="+", type=Path, help="Directories to search for bundles.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    for root in args.roots:
        for faiss_path in sorted(root.rglob("index.faiss")):
            bundle = faiss_path.parent
            if not (bundle / "index.json").exists():
                continue
            before = _size_mb(bundle)
            changed = slim_bundle(bundle)
            logger.info(f"{bundle}: {before} MB -> {_size_mb(bundle)} MB ({', '.join(changed) or 'already slim'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
