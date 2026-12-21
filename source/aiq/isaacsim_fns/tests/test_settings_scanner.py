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

"""Offline tests for the settings scanner and the shipped settings data."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
DATA = ROOT / "src" / "isaacsim_fns" / "data"
SCANNER = ROOT / "data_collection" / "settings_pipeline" / "scan_extension_settings.py"


@pytest.fixture
def scanner_cls(monkeypatch):
    try:
        import toml  # noqa: F401
    except ImportError:  # toml is a data_collection dependency, not an isaacsim_fns one
        import tomllib

        # Scoped to this test: a global stand-in would defeat other tests' importorskip("toml").
        monkeypatch.setitem(sys.modules, "toml", types.SimpleNamespace(loads=tomllib.loads))
    spec = importlib.util.spec_from_file_location("scan_extension_settings", SCANNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ExtensionSettingsScanner


def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_scanner_skips_bundled_packages_and_plain_dict_keys(tmp_path, scanner_cls):
    ext = tmp_path / "isaacsim.example"
    _write(ext / "config" / "extension.toml", '[settings]\nexts."isaacsim.example".enabled = true\n')
    _write(
        ext / "isaacsim" / "example" / "runtime.py",
        "w = settings.get('/app/window/width')\n"
        "settings.set('/rtx/ecoMode/enabled', False)\n"
        "link = settings.get('ee_link')\n",
    )
    _write(
        ext / "pip_prebundle" / "sympy" / "printing" / "str.py",
        "self._settings.get('abbrev')\nsettings.get('/app/fromPip')\n",
    )
    _write(ext / "pip_prebundle_simready" / "worker.py", "settings.get('/rtx/hydra/engine')\n")
    _write(ext / "urdf_prebundle" / "parser.py", "settings.get('/app/fromUrdf')\n")

    scanner = scanner_cls(str(tmp_path))
    scanner.scan_all_extensions()

    assert set(scanner.prepare_output()) == {
        "/exts/isaacsim.example/enabled",
        "/app/window/width",
        "/rtx/ecoMode/enabled",
    }


@pytest.mark.parametrize("version", ["6.0", "6.1", "6.2", "6.3"])
def test_shipped_settings_come_from_isaac_sim_code(version):
    summary = DATA / version / "settings" / "setting_summary.json"
    if not summary.is_file() or summary.read_bytes()[:40].startswith(b"version https://git-lfs"):
        pytest.skip("settings summary not pulled from Git LFS")

    settings = json.loads(summary.read_text(encoding="utf-8"))["settings"]
    bundled = [k for k, v in settings.items() if any("pip_prebundle" in ref for ref in v["found_in"])]
    not_paths = [k for k in settings if "/" not in k[1:]]
    assert not bundled, f"settings found only in bundled third-party packages: {bundled}"
    assert not not_paths, f"settings that are plain dict keys, not paths: {not_paths}"
