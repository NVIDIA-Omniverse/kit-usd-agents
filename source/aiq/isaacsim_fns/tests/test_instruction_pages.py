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

"""Serving large instruction sets page by page, so clients that cap tool output still reach every page."""

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data_collection"))

import isaacsim_fns.functions.get_instructions as gi
from instructions_pipeline.build_instructions import PAGE_MARKER, page_title
from isaacsim_fns.functions.instruction_pages import select_units, split_pages, split_units

VERSIONS = ("6.0", "6.1", "6.2", "6.3")
# Typical MCP client cap on tool output; every response must fit under it.
CLIENT_CAP = 100_000


def _page(docname, title, body):
    return PAGE_MARKER.format(docname=docname, title=title) + "\n\n" + body


def _file(*pages):
    return "# Topic\n\nSource: docs\n\n- toc\n\n" + "\n---\n\n".join(pages)


def test_generator_marker_round_trips_through_the_runtime_parser():
    content = _file(_page("a/one", "One | with pipe", "# One\n\nBody one.\n"), _page("b/two", "Two", "# Two\n\nx\n"))
    pages = split_pages(content)
    assert [(p.key, p.name) for p in pages] == [("a/one", "One | with pipe"), ("b/two", "Two")]
    assert pages[0].text == "# One\n\nBody one.\n"
    assert "---" not in pages[0].text


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, "dir/doc"),
        ("<no title>", "dir/doc"),
        ("A --> B", "A -> B"),
        ("Two\n  lines", "Two lines"),
        ("Arm > Gripper | Setup", "Arm > Gripper | Setup"),
    ],
)
def test_generator_titles_survive_the_marker(raw, expected):
    title = page_title("dir/doc", raw)
    assert title == expected
    (page,) = split_pages(_file(_page("dir/doc", title, "# T\n\nbody\n")))
    assert (page.key, page.name) == ("dir/doc", expected)
    assert select_units([page], [expected])[0] == [page]


def test_repeated_headings_get_distinct_names():
    body = (
        "# P\n\nintro\n\n## Introduction\n\n" + "a" * 40 + "\n\n## Steps\n\n" + "b" * 40 + "\n\n## Steps\n\n" + "c" * 40
    )
    units = split_units(_file(_page("p", "P", body)), limit=60)
    assert [u.name for u in units] == ["P > Introduction", "P > Introduction (2)", "P > Steps", "P > Steps (2)"]
    assert [u.name for u in select_units(units, ["p > steps"])[0]] == ["P > Steps"]


def test_page_title_with_separator_still_selects_the_whole_page():
    body = "# A\n\n## X\n\n" + "x" * 50 + "\n\n## Y\n\n" + "y" * 50 + "\n"
    other = _page("b", "Arm > Gripper Extras", "# E\n")  # would also match a substring search
    units = split_units(_file(_page("a", "Arm > Gripper", body), other), limit=60)
    assert len(units) == 4
    assert select_units(units, ["arm > gripper"])[0] == units[:3]


def test_large_page_splits_at_headings_outside_code_fences():
    big = "x" * 40
    body = f"# Big\n\nintro\n\n## A\n\n{big}\n\n```python\n## not a heading\n```\n\n## [B](Other.md)\n\n{big}\n"
    units = split_units(_file(_page("big", "Big", body), _page("small", "Small", "# Small\n")), limit=90)
    assert [u.name for u in units] == ["Big > Introduction", "Big > A", "Big > B", "Small"]
    assert "## not a heading" in units[1].text
    assert all(u.page == "big" for u in units[:3])


def test_section_without_headings_is_cut_into_parts_at_blank_lines():
    body = "# Notes\n\n" + "\n\n".join(f"- item {i} " + "z" * 20 for i in range(6)) + "\n\n```\na\n\nb\n```\n"
    units = split_units(_file(_page("notes", "Notes", body)), limit=70)
    assert len(units) > 1 and all(u.name.startswith("Notes > ") or "(part " in u.name for u in units)
    assert "".join(u.text for u in units).replace("\n", "") == body.replace("\n", "")
    assert any("```\na\n\nb\n```" in u.text for u in units)  # fence kept whole


def test_select_prefers_exact_unit_then_whole_page_then_substring():
    body = "# Big\n\n## A\n\n" + "x" * 50 + "\n\n## B\n\n" + "y" * 50 + "\n"
    units = split_units(_file(_page("big", "Big", body), _page("dir/small", "Small Big", "# S\n")), limit=60)
    names = lambda req: [u.name for u in select_units(units, req)[0]]
    assert names(["big > a"]) == ["Big > A"]
    assert names(["Big"]) == ["Big > Introduction", "Big > A", "Big > B"]  # whole split page
    assert names(["dir/small"]) == ["Small Big"]
    assert names(["small"]) == ["Small Big"]  # substring fallback
    assert select_units(units, ["nope"]) == ([], ["nope"])


@pytest.fixture(params=VERSIONS)
def version(request, monkeypatch):
    monkeypatch.setattr(gi, "ISAACSIM_VERSION", request.param)
    return request.param


def _get(*args, **kwargs):
    return asyncio.run(gi.get_instructions(*args, **kwargs))


def test_every_set_fits_under_a_client_cap_without_pages(version):
    for name in gi.INSTRUCTION_FILES:
        result = _get([name])
        assert result["success"], (name, result.get("error"))
        assert len(result["result"]) < CLIENT_CAP, (version, name, result["metadata"]["modes"])


def test_ros2_returns_an_index_that_leads_to_the_sil_tutorial(version):
    """6884230: on 6.0 the tutorial sat at 86% of a 392 KB ROS_2.md, past a 100 KB cap."""
    index = _get(["ros_2"])
    assert index["metadata"]["modes"] == {"ros_2": "index"}
    assert "ROS 2 Putting It All Together —" in index["result"]

    page = _get(["ros_2"], pages=["ROS 2 Putting It All Together"])
    assert page["success"] and page["metadata"]["modes"] == {"ros_2": "pages"}
    assert "# ROS 2 Putting It All Together" in page["result"]
    assert "microScan3" in page["result"]
    assert len(page["result"]) < CLIENT_CAP


@pytest.mark.parametrize("name", ["synthetic_data_generation", "release_notes", "ros_2"])
def test_every_indexed_entry_can_be_fetched_under_the_cap(version, name):
    for unit in split_units(gi._read_instruction_file(name)):
        result = _get([name], pages=[unit.key])
        assert result["success"], unit.key
        assert len(result["result"]) < CLIENT_CAP, unit.key


def test_small_sets_are_returned_whole():
    result = _get(["glossary"])
    assert result["metadata"]["modes"] == {"glossary": "full"}
    assert "<!-- page: " in result["result"]


def test_single_string_input_reads_the_versioned_data(version):
    result = _get("installation")
    assert result["success"], result.get("error")
    assert result["metadata"]["mode"] in ("full", "index")


def test_pages_errors():
    assert "requires instruction_sets" in _get(None, pages=["x"])["error"]
    missing = _get(["ros_2"], pages=["ROS 2 Putting It All Together", "no such page"])
    assert not missing["success"] and "no such page" in missing["error"]
    # A page only has to exist in one of the requested sets.
    both = _get(["ros_2", "glossary"], pages=["ROS 2 Putting It All Together"])
    assert both["success"] and both["metadata"]["instruction_sets"] == ["ros_2"]


def test_pages_on_a_set_without_page_markers_is_an_error(monkeypatch):
    """A file with no page markers has no pages to match; it must not mask a missing page."""
    monkeypatch.setattr(gi, "_read_instruction_file", lambda name: "# Hand-written\n\nno markers\n")
    alone = _get("glossary", pages=["anything"])
    assert not alone["success"] and "anything" in alone["error"]
    assert _get(["glossary"])["metadata"]["modes"] == {"glossary": "full"}


def test_pages_missing_from_every_set_is_reported_with_an_unmarked_set(version):
    result = _get(["ros_2", "application_template"], pages=["no such page"])
    assert not result["success"] and "no such page" in result["error"]


def test_a_single_oversized_unit_is_still_served(monkeypatch):
    code = "```\n" + "\n\n".join(["x" * 50] * 4) + "\n```\n"
    content = _file(_page("big", "Big", code), _page("s", "Small", "# S\n"))  # one block, no headings
    monkeypatch.setattr(gi, "MAX_INLINE_CHARS", 100)
    monkeypatch.setattr(gi, "split_units", lambda c: split_units(c, limit=100))
    monkeypatch.setattr(gi, "_read_instruction_file", lambda name: content)
    result = _get(["glossary"], pages=["Big"])
    assert result["metadata"]["modes"] == {"glossary": "pages"}
    assert code.strip() in result["result"]


def test_multi_set_responses_fit_under_the_cap(version):
    everything = _get(list(gi.INSTRUCTION_FILES))
    assert everything["success"] and len(everything["result"]) < CLIENT_CAP

    big = sorted(gi.INSTRUCTION_FILES, key=lambda n: -len(gi._read_instruction_file(n)))
    small_big = [n for n in big if _get([n])["metadata"]["modes"][n] == "full"][:3]
    result = _get(small_big)
    assert len(result["result"]) < CLIENT_CAP
    modes = result["metadata"]["modes"]
    assert "full" in modes.values() and "index" in modes.values()  # shrinks only what it must
    shrunk = next(n for n, m in modes.items() if m == "index")
    assert f'Request "{shrunk}" on its own' in result["result"]


def test_wrapper_parses_pages_without_splitting_on_commas():
    reg = pytest.importorskip("isaacsim_fns.register_get_isaac_sim_instructions")
    assert reg._parse_pages_input("Motion Blur, Advanced") == ["Motion Blur, Advanced"]
    assert reg._parse_pages_input('["a", " b "]') == ["a", "b"]
    assert reg._parse_pages_input(["a", ""]) == ["a"]
    assert reg._parse_pages_input("  ") is None
    with pytest.raises(ValueError):
        reg._parse_pages_input([1])
