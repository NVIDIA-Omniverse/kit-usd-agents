# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for Isaac Sim MCP search validation."""

from unittest.mock import AsyncMock

import pytest
from isaacsim_fns import register_search_isaac_sim_code_examples as code_examples
from isaacsim_fns import register_search_isaac_sim_extensions as extensions
from isaacsim_fns import register_search_isaac_sim_settings as settings
from isaacsim_fns.services.embedder_service import EmbedderFactory


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("module", "register", "config", "input_type", "search_name"),
    [
        (
            extensions,
            extensions.register_search_isaac_sim_extensions,
            extensions.SearchIsaacSimExtensionsConfig,
            extensions.SearchIsaacSimExtensionsInput,
            "search_extensions",
        ),
        (
            code_examples,
            code_examples.register_search_isaac_sim_code_examples,
            code_examples.SearchIsaacSimCodeExamplesConfig,
            code_examples.SearchIsaacSimCodeExamplesInput,
            "search_code_examples",
        ),
        (
            settings,
            settings.register_search_isaac_sim_settings,
            settings.SearchIsaacSimSettingsConfig,
            settings.SearchIsaacSimSettingsInput,
            "search_settings",
        ),
    ],
)
async def test_search_failure_raises_for_mcp(monkeypatch, module, register, config, input_type, search_name):
    search = AsyncMock(return_value={"success": True, "result": "Search result", "error": None})
    monkeypatch.setattr(module, search_name, search)
    monkeypatch.setattr(module, "get_usage_logger", lambda: None)
    async with register(config(), None) as function:
        request = input_type(query="camera")
        assert await function.single_fn(request) == "Search result"

        search.return_value = {"success": False, "result": "", "error": "Embedding backend returned 410 Gone"}
        with pytest.raises(RuntimeError, match="Embedding backend returned 410 Gone"):
            await function.single_fn(request)


def test_default_embedder_matches_bundled_index_model(monkeypatch):
    from ovgenai_retrieval.inference_hub import InferenceHubEmbedder

    monkeypatch.delenv("KIT_EMBEDDER_BACKEND", raising=False)
    monkeypatch.delenv("INFERENCE_HUB_EMBEDDING_MODEL", raising=False)
    monkeypatch.setenv("INFERENCE_HUB_API_KEY", "sk-hub-test")

    embedder = EmbedderFactory.create()

    assert isinstance(embedder, InferenceHubEmbedder)
    assert embedder.model == "nvidia/nemotron-3-embed-1b"
    assert embedder.api_model == "nvidia/nvidia/nemotron-3-embed-1b"
