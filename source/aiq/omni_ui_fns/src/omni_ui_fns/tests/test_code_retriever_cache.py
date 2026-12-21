# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The OmniUI code retriever loads its FAISS bundle once per embedding config."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from omni_ui_fns.functions import get_code_examples  # noqa: E402


def test_initialize_retriever_loads_once_per_embedding_config(monkeypatch, tmp_path):
    built = []
    monkeypatch.setattr(get_code_examples, "Retriever", lambda **kwargs: built.append(kwargs) or object())
    monkeypatch.setattr(get_code_examples, "FAISS_CODE_INDEX_PATH", tmp_path)
    monkeypatch.setattr(get_code_examples, "_code_retriever", None)
    monkeypatch.setattr(get_code_examples, "_retriever_initialized", False)
    monkeypatch.setattr(get_code_examples, "_retriever_config_key", None)
    config = {"model": "nvidia/nemotron-3-embed-1b", "endpoint": None, "api_key": "key"}

    get_code_examples._initialize_retriever(config)
    get_code_examples._initialize_retriever(dict(config))
    assert len(built) == 1

    get_code_examples._initialize_retriever({**config, "model": "other/model"})
    assert len(built) == 2
