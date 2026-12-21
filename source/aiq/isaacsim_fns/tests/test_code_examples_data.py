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

"""Offline checks on the bundled code-examples index."""

import ast
import json
import textwrap
import warnings
from pathlib import Path

import pytest

DATA = Path(__file__).parent.parent / "src" / "isaacsim_fns" / "data"


# Versions built after the builder stopped dropping source over 5 KB. Older
# versions keep only a 200-character preview for their largest methods.
@pytest.mark.parametrize("version", ["6.3"])
def test_every_code_example_has_full_parseable_source(version):
    index = DATA / version / "code_examples" / "code_examples_faiss" / "index.json"
    if not index.is_file() or index.read_bytes()[:40].startswith(b"version https://git-lfs"):
        pytest.skip("code-examples index not pulled from Git LFS")

    docstore = json.loads(index.read_text(encoding="utf-8"))["docstore"]
    entries = docstore.values() if isinstance(docstore, dict) else docstore

    missing, unparseable = [], []
    for entry in entries:
        key = entry["metadata"].get("method_key", "?")
        source = entry["metadata"].get("source_code")
        if not source:
            missing.append(key)
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                ast.parse(textwrap.dedent(source))
        except SyntaxError:
            unparseable.append(key)

    assert not missing, f"{len(missing)} entries without source_code, e.g. {missing[:3]}"
    assert not unparseable, f"{len(unparseable)} entries with unparseable source, e.g. {unparseable[:3]}"
