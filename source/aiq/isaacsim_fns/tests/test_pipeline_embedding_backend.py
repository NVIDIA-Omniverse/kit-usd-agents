# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Offline tests for the data collection pipeline's embedding backend switch."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "data_collection"))

import embedding_backend as eb  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(eb.ENV_BACKEND, raising=False)


def test_defaults_to_inference_hub():
    # nvidia/nemotron-3-embed-1b is retired on the hosted NVIDIA API (HTTP 410).
    assert eb.resolve_backend() == "inference_hub"
    assert eb.resolve_backend(None) == "inference_hub"
    assert eb.api_key_env("inference_hub") == "INFERENCE_HUB_API_KEY"


def test_env_overrides_config(monkeypatch):
    assert eb.resolve_backend("nvidia_api") == "nvidia_api"
    monkeypatch.setenv(eb.ENV_BACKEND, "inference_hub")
    assert eb.resolve_backend("nvidia_api") == "inference_hub"


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError):
        eb.resolve_backend("local")


def test_hub_embedder_keeps_canonical_model_name():
    embedder = eb.create_embedder("sk-test", None, "nvidia/nemotron-3-embed-1b")
    # The FAISS manifests record the plain name; requests go to the hub's prefixed ID.
    assert embedder.model == "nvidia/nemotron-3-embed-1b"
    assert embedder.api_model == "nvidia/nvidia/nemotron-3-embed-1b"


def test_hub_embedder_sends_passage_for_documents(monkeypatch):
    embedder = eb.create_embedder("sk-test", None, "nvidia/nemotron-3-embed-1b")
    sent = []

    def fake_post(path, payload):
        sent.append(payload)
        return {"data": [{"index": i, "embedding": [float(i)]} for i in range(len(payload["input"]))]}

    monkeypatch.setattr(embedder._client, "post", fake_post)
    # A batch of one must still be a passage: the generators used to send it via embed_query.
    assert embedder.embed_documents(["only one"]) == [[0.0]]
    assert sent[0]["input_type"] == "passage"


@pytest.mark.parametrize(
    "script",
    [
        "extension_data/generate_extension_embeddings.py",
        "code_example_pipeline/generate_code_examples_embeddings.py",
        "settings_pipeline/generate_settings_embeddings.py",
    ],
)
def test_generators_never_embed_documents_as_queries(script):
    source = (ROOT / "data_collection" / script).read_text(encoding="utf-8")
    assert ".embed_query(" not in source
    assert "create_embedder(" in source


def test_every_prebundle_is_excluded_not_only_pip(tmp_path):
    pytest.importorskip("toml")  # pipeline-only dependency
    from extension_data.build_extension_database import with_prebundle_exclusions

    for ext, child in [
        ("isaacsim.asset.importer.urdf", "urdf_prebundle"),
        ("isaacsim.robot_motion.leapp_deploy", "leapp_prebundle"),
        ("isaacsim.asset.retrieve", "pip_prebundle"),
        ("isaacsim.ros2.core", "isaacsim"),
    ]:
        (tmp_path / ext / child).mkdir(parents=True)

    excluded, added = with_prebundle_exclusions(tmp_path.iterdir(), ["ogn", "pip_prebundle"])
    assert set(excluded) == {"ogn", "pip_prebundle", "urdf_prebundle", "leapp_prebundle"}
    assert sorted(added) == [
        "isaacsim.asset.importer.urdf/urdf_prebundle",
        "isaacsim.robot_motion.leapp_deploy/leapp_prebundle",
    ]


def test_code_examples_stage_applies_prebundle_exclusions():
    # The stage used to pass the config list straight through, so only the
    # extension-data stage skipped vendored *_prebundle code.
    source = (ROOT / "data_collection" / "data_collection_pipeline.py").read_text(encoding="utf-8")
    stage = source.split("class CodeExamplesStage", 1)[1].split("\nclass ", 1)[0]
    assert "with_prebundle_exclusions(" in stage
