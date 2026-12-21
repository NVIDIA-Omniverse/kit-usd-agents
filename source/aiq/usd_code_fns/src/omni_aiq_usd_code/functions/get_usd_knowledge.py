# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""Get USD knowledge function implementation."""

import asyncio
import logging
import os
import threading
from typing import Any, Dict, Optional

from ..config import DEFAULT_RERANK_KNOWLEDGE, FAISS_KNOWLEDGE_INDEX_PATH, get_effective_api_key
from ..services.retrieval import Retriever, get_rag_context_knowledge

logger = logging.getLogger(__name__)

_DEFAULT_KNOWLEDGE_SEARCH_TIMEOUT_SEC = 120.0

_knowledge_retriever: Optional[Retriever] = None
_retriever_initialized = False
_retriever_config_key: Optional[tuple] = None
_retriever_lock = threading.Lock()


def _knowledge_search_timeout_sec() -> float:
    raw = os.environ.get("USD_KNOWLEDGE_SEARCH_TIMEOUT_SEC", "").strip()
    if not raw:
        return _DEFAULT_KNOWLEDGE_SEARCH_TIMEOUT_SEC
    try:
        v = float(raw)
        return v if v > 0 else _DEFAULT_KNOWLEDGE_SEARCH_TIMEOUT_SEC
    except ValueError:
        return _DEFAULT_KNOWLEDGE_SEARCH_TIMEOUT_SEC


def _initialize_retriever(embedding_config: Optional[Dict[str, Any]] = None):
    """Load the knowledge retriever once per embedding config instead of on every call."""
    global _knowledge_retriever, _retriever_initialized, _retriever_config_key
    config_key = tuple(sorted((embedding_config or {}).items()))
    with _retriever_lock:
        if _retriever_initialized and config_key == _retriever_config_key:
            return
        # Drop the old index first so a config change never holds two copies in memory.
        _knowledge_retriever = None
        if FAISS_KNOWLEDGE_INDEX_PATH.exists():
            _knowledge_retriever = Retriever(
                embedding_config=embedding_config, load_path=str(FAISS_KNOWLEDGE_INDEX_PATH)
            )
        else:
            logger.warning(f"FAISS knowledge index not found at {FAISS_KNOWLEDGE_INDEX_PATH}")
        _retriever_config_key = config_key
        _retriever_initialized = True


def _blocking_search(
    request: str,
    rerank_k: int,
    embedding_config: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """FAISS knowledge retrieval + embedder HTTP. Reranking handled via OVAI_RERANK*."""
    try:
        _initialize_retriever(embedding_config)
        if not FAISS_KNOWLEDGE_INDEX_PATH.exists():
            return {
                "outcome": "unavailable",
                "error": (
                    f"FAISS knowledge index not found at path: {FAISS_KNOWLEDGE_INDEX_PATH}. "
                    "Please configure the path."
                ),
            }
        if _knowledge_retriever is None:
            return {
                "outcome": "unavailable",
                "error": "Knowledge retriever could not be initialized. Please check the configuration.",
            }
        rag_context = get_rag_context_knowledge(
            user_query=request,
            retriever=_knowledge_retriever,
            rerank_k=rerank_k,
        )
        return {"outcome": "ok", "result": rag_context}
    except Exception as e:
        logger.exception("USD knowledge search failed in worker thread")
        return {"outcome": "error", "error": str(e)}


async def get_usd_knowledge(
    request: str,
    rerank_k: int = DEFAULT_RERANK_KNOWLEDGE,
    enable_rerank: bool = True,
    embedding_config: Optional[Dict[str, Any]] = None,
    reranking_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Retrieves relevant USD documentation and knowledge using semantic vector search.

    Reranking is now controlled by env vars on the hybrid retriever
    (``OVAI_RERANK`` / ``OVAI_RERANK_BACKEND``, with legacy
    ``USD_CODE_RERANKER_BACKEND`` / ``KIT_RERANKER_BACKEND`` honored as a
    fallback). ``enable_rerank`` / ``reranking_config`` here are kept for
    backward compat but no longer flip rerank per-call; explicit
    ``enable_rerank=False`` logs a warning so the no-op isn't silent.
    """
    if not enable_rerank:
        logger.warning(
            "get_usd_knowledge received enable_rerank=False; this kwarg is no "
            "longer wired to the hybrid retriever. Set OVAI_RERANK=false (and "
            "ensure no legacy *_RERANKER_BACKEND env var is set) to force-off."
        )
    try:
        timeout_sec = _knowledge_search_timeout_sec()
        try:
            block_result: Dict[str, Any] = await asyncio.wait_for(
                asyncio.to_thread(_blocking_search, request, rerank_k, embedding_config),
                timeout=timeout_sec,
            )
        except asyncio.TimeoutError:
            error_msg = (
                f"USD knowledge search timed out after {timeout_sec:.0f}s. "
                "Check NVIDIA_API_KEY, network, KIT_EMBEDDER_BACKEND, KIT_RERANKER_BACKEND, "
                "and USD_KNOWLEDGE_SEARCH_TIMEOUT_SEC."
            )
            logger.error(error_msg)
            return {"success": False, "error": error_msg, "result": ""}

        outcome = block_result.get("outcome")
        if outcome == "unavailable":
            error_msg = str(block_result.get("error", "Knowledge search not available"))
            logger.error(error_msg)
            return {"success": False, "error": error_msg, "result": ""}
        if outcome == "error":
            error_msg = f"Error retrieving USD knowledge: {block_result.get('error', 'unknown')}"
            logger.error(error_msg)
            return {"success": False, "error": error_msg, "result": ""}

        rag_context = block_result.get("result")
        if rag_context:
            logger.info(
                f"Retrieved knowledge context for '{request}' with reranking: "
                f"{'enabled' if enable_rerank else 'disabled'}"
            )
            return {"success": True, "result": rag_context, "error": None}
        no_result_msg = "No relevant USD knowledge found for your request."
        logger.info(no_result_msg)
        return {"success": True, "result": no_result_msg, "error": None}

    except Exception as e:
        error_msg = f"Error retrieving USD knowledge: {str(e)}"
        logger.error(error_msg)
        return {"success": False, "error": error_msg, "result": ""}
