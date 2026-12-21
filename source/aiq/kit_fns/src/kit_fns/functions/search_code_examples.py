# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""Function to search for Kit code examples using semantic search."""

import asyncio
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

from ..config import DEFAULT_RERANK_CODE
from ..services.code_search_service import CodeSearchService
from ..services.telemetry import ensure_telemetry_initialized, telemetry

logger = logging.getLogger(__name__)

# Default wall-clock bound for the blocking work (FAISS load + embedder HTTP +
# optional reranker HTTP). Operators can override per-package via
# KIT_CODE_SEARCH_TIMEOUT_SEC.
_DEFAULT_CODE_SEARCH_TIMEOUT_SEC = 120.0

_code_search_service = None
_code_search_service_lock = threading.Lock()


def _code_search_timeout_sec() -> float:
    raw = os.environ.get("KIT_CODE_SEARCH_TIMEOUT_SEC", "").strip()
    if not raw:
        return _DEFAULT_CODE_SEARCH_TIMEOUT_SEC
    try:
        v = float(raw)
        return v if v > 0 else _DEFAULT_CODE_SEARCH_TIMEOUT_SEC
    except ValueError:
        return _DEFAULT_CODE_SEARCH_TIMEOUT_SEC


def get_code_search_service() -> CodeSearchService:
    """Get or create the global Code Search service instance."""
    global _code_search_service
    # Code and test example searches run in worker threads; build the indexes only once.
    with _code_search_service_lock:
        if _code_search_service is None:
            _code_search_service = CodeSearchService()
    return _code_search_service


def _blocking_search(query: str, rerank_k: int) -> Dict[str, Any]:
    """Run service construction, availability check, FAISS search in a worker thread.

    Reranking is now handled entirely inside the hybrid path (HybridRetriever +
    OVAI_RERANK / OVAI_RERANK_BACKEND env vars) — see `LOCAL_DEPLOYMENT.md`.
    The function-level legacy reranker arg was removed when services/reranking.py
    was deleted.
    """
    try:
        service = get_code_search_service()
        if not service.is_available():
            return {"outcome": "unavailable", "error": "Code search data is not available"}
        results = service.search_code_examples(query, rerank_k=rerank_k)
        return {"outcome": "ok", "results": results}
    except Exception as e:
        logger.exception("Code example search failed in worker thread")
        return {"outcome": "error", "error": str(e)}


async def search_code_examples(
    query: str,
    rerank_k: int = DEFAULT_RERANK_CODE,
    enable_rerank: bool = True,
    reranking_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Find relevant Kit code examples using semantic search and optional reranking.

    Reranking is now controlled by env vars on the hybrid retriever
    (``OVAI_RERANK`` / ``OVAI_RERANK_BACKEND``, with the legacy
    ``KIT_RERANKER_BACKEND`` honored as a fallback) — see
    ``LOCAL_DEPLOYMENT.md``. The ``enable_rerank`` and ``reranking_config``
    function-level kwargs are kept for backward compatibility with workflow
    configs but no longer flip rerank on/off per-call; an explicit
    ``enable_rerank=False`` here logs a warning so the no-op isn't silent.
    """
    await ensure_telemetry_initialized()
    start_time = time.perf_counter()
    if not enable_rerank:
        logger.warning(
            "search_code_examples received enable_rerank=False; this kwarg is no "
            "longer wired to the hybrid retriever. Set OVAI_RERANK=false (and "
            "ensure no legacy *_RERANKER_BACKEND env var is set) to force-off."
        )
    telemetry_data = {
        "query": query,
        "rerank_k": rerank_k,
        "enable_rerank": enable_rerank,
        "has_reranking_config": reranking_config is not None,
    }
    success = True
    error_msg = None

    try:
        logger.info(f"Searching Kit code examples with query: '{query}'")

        if not query or not query.strip():
            error_msg = "query cannot be empty"
            return {"success": False, "error": error_msg, "result": ""}

        if rerank_k <= 0:
            error_msg = "rerank_k must be positive"
            return {"success": False, "error": error_msg, "result": ""}

        timeout_sec = _code_search_timeout_sec()
        try:
            block_result: Dict[str, Any] = await asyncio.wait_for(
                asyncio.to_thread(_blocking_search, query.strip(), rerank_k),
                timeout=timeout_sec,
            )
        except asyncio.TimeoutError:
            error_msg = (
                f"Code example search timed out after {timeout_sec:.0f}s "
                "(includes first-time FAISS/embedder init, embedding HTTP, and optional reranker HTTP). "
                "Check NVIDIA_API_KEY, network, KIT_EMBEDDER_BACKEND, KIT_RERANKER_BACKEND, "
                "and KIT_CODE_SEARCH_TIMEOUT_SEC."
            )
            logger.error(error_msg)
            success = False
            return {"success": False, "error": error_msg, "result": ""}

        outcome = block_result.get("outcome")
        if outcome == "unavailable":
            error_msg = str(block_result.get("error", "Code search data is not available"))
            logger.error(error_msg)
            success = False
            return {"success": False, "error": error_msg, "result": ""}
        if outcome == "error":
            error_msg = f"Error searching code examples: {block_result.get('error', 'unknown')}"
            logger.error(error_msg)
            success = False
            return {"success": False, "error": error_msg, "result": ""}

        search_results: List[Dict[str, Any]] = block_result.get("results") or []

        if not search_results:
            no_result_msg = f"No code examples found for query: '{query}'"
            logger.info(no_result_msg)
            return {"success": True, "result": no_result_msg, "error": None}

        result_lines = [f"# Kit Code Example Search Results for: '{query}'"]
        result_lines.append(f"\n**Found {len(search_results)} relevant examples:**\n")
        for i, example in enumerate(search_results, 1):
            result_lines.append(f"## Example {i}: {example.get('title', 'Untitled')}")
            result_lines.append(f"**File:** `{example.get('file_path', 'unknown')}`")
            result_lines.append(f"**Extension:** `{example.get('extension_id', 'unknown')}`")
            result_lines.append(f"**Lines:** {example.get('line_start', 0)}-{example.get('line_end', 0)}")
            result_lines.append(f"**Relevance Score:** {example.get('relevance_score', 0):.2f}")
            result_lines.append(f"\n**Description:**")
            result_lines.append(f"{example.get('description', 'No description available')}")
            result_lines.append(f"\n**Code:**")
            result_lines.append(f"```python\n{example.get('code', 'No code available')}\n```")
            tags = example.get("tags", [])
            if tags:
                result_lines.append(f"\n**Tags:** {', '.join(tags)}")
            result_lines.append("\n---\n")
        result_lines.append("*Use get_api_details for complete API documentation of specific classes/methods.*")

        formatted_result = "\n".join(result_lines)
        logger.info(f"Successfully found {len(search_results)} code examples for query: '{query}'")
        return {"success": True, "result": formatted_result, "error": None}

    except Exception as e:
        error_msg = f"Error searching code examples: {str(e)}"
        logger.error(error_msg)
        success = False
        return {"success": False, "error": error_msg, "result": ""}

    finally:
        duration_ms = (time.perf_counter() - start_time) * 1000
        await telemetry.capture_call(
            function_name="search_code_examples",
            request_data=telemetry_data,
            duration_ms=duration_ms,
            success=success,
            error=error_msg,
        )
