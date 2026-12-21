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

"""Offline tests for the docs -> instructions generator and the shipped instruction sets."""

import http.client
import io
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data_collection"))

from instructions_pipeline import build_instructions as bi
from instructions_pipeline.build_instructions import STATIC_FILES, docs_version_for, parse_search_index, sidebar_order
from instructions_pipeline.html_to_markdown import extract_article, html_to_markdown, resolve_relative
from instructions_pipeline.sections import TITLES, section_for
from isaacsim_fns.functions.get_instructions import INSTRUCTION_FILES

DATA_DIR = ROOT / "src" / "isaacsim_fns" / "data"


def test_every_registered_file_is_generated_or_static():
    generated = {f"{stem}.md" for stem in TITLES}
    static = set(STATIC_FILES)
    registered = {info["filename"] for info in INSTRUCTION_FILES.values()}
    assert registered <= generated | static, registered - generated - static


def test_section_rules_put_specific_pages_before_their_directory():
    assert section_for("installation/quick-install") == "Quick_Install"
    assert section_for("installation/requirements") == "Installation"
    assert section_for("robot_setup/asset_structure") == "Asset_Structure"
    assert section_for("robot_setup/robot_poser") == "Robot_Setup"
    assert section_for("migration_guides/isaac_sim_4_5/extensions_renaming") == "Renaming_Extensions_in_Isaac_Sim_4_5"
    assert section_for("migration_guides/isaac_sim_6_0/index") == "Release_Notes"
    assert section_for("ros2_tutorials/tutorial_series/tutorial_ros2_putting_it_all_together") == "ROS_2"
    assert section_for("index") == "What_Is_Isaac_Sim"
    assert section_for("brand_new_top_level/page") is None


def test_docs_version_strips_prerelease():
    assert docs_version_for("6.0.0-rc.22") == "6.0.0"
    assert docs_version_for("6.2.0") == "6.2.0"


def test_parse_search_index_reads_nvidia_theme_payload():
    text = (
        'const searchData = {"envversion": {}, "data": ['
        '{"docname": "a/b", "type": "section", "display_name": "Sub"},'
        '{"docname": "a/b", "type": "doc", "display_name": "Page B"},'
        '{"docname": "c", "type": "section", "display_name": "Only sections"}]};'
    )
    assert parse_search_index(text) == {"a/b": "Page B", "c": ""}


def test_sidebar_order_resolves_relative_hrefs():
    html = (
        '<nav class="bd-sidenav"><a class="reference internal" href="installation/index.html">I</a>'
        '<a class="reference internal" href="ros2_tutorials/index.html#x">R</a>'
        '<a class="reference internal" href="installation/index.html">dup</a></nav>'
    )
    assert sidebar_order(html) == ["installation/index", "ros2_tutorials/index"]


def test_resolve_relative():
    assert resolve_relative("ros2_tutorials/tutorial_series/x", "../../physics/newton.html#a") == "physics/newton"
    assert resolve_relative("installation/index", "#anchor") == "installation/index"
    assert resolve_relative("installation/index", "https://example.com/a.html") == ""
    assert resolve_relative("installation/index", "../_images/a.png") == ""


def test_html_to_markdown_converts_sphinx_constructs():
    page = """<html><body><nav>sidebar</nav><article class="bd-article">
<section id="t"><h1>Title<a class="headerlink" href="#t">#</a></h1>
<p>See <a class="reference internal" href="../physics/newton.html#x"><span>Newton</span></a> and
<a class="reference external" href="https://example.com">site</a>, run <code class="docutils literal"><span>ls</span></code>.</p>
<div class="admonition warning"><p class="admonition-title">Warning</p><p>Careful.</p></div>
<div class="sd-tab-set"><input type="radio"><label class="sd-tab-label">Linux</label>
<div class="sd-tab-content"><div class="highlight-bash notranslate"><div class="highlight"><pre><span></span>echo<span class="w"> </span>&quot;hi&quot;
</pre></div></div></div></div>
<ol><li><p>First</p><p>More</p></li><li><p>Second</p><ul><li>nested</li></ul></li></ol>
<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td>x | y</td></tr></tbody></table>
</section></article></body></html>"""
    article = extract_article(page)
    assert "sidebar" not in article
    md = html_to_markdown(article, lambda href: "Physics.md" if "newton" in href else href)
    assert md.startswith("# Title\n")
    assert "[Newton](Physics.md)" in md
    assert "[site](https://example.com)" in md
    assert "`ls`" in md
    assert "**Warning**\n\nCareful." in md
    assert '**Linux**\n\n```bash\necho "hi"\n```' in md
    assert "1. First\n\n   More\n\n2. Second\n   - nested" in md
    assert "| A | B |\n| --- | --- |\n| 1 | x \\| y |" in md
    assert "#</a>" not in md and "](#t)" not in md


def test_shipped_instructions_are_not_the_stale_5_1_snapshot():
    """6884229/6884230: every version used to ship the same 5.1-era install docs."""
    for version in ("6.1", "6.2", "6.3"):
        installation = (DATA_DIR / version / "instructions" / "Installation.md").read_text(encoding="utf-8")
        assert "running Isaac Sim 5.1 on DGX Spark" not in installation
        assert f"Isaac Sim {version}.0 documentation" in installation
        ros2 = (DATA_DIR / version / "instructions" / "ROS_2.md").read_text(encoding="utf-8")
        assert "# ROS 2 Putting It All Together" in ros2


def test_shipped_licenses_skip_the_third_party_dump():
    """The multi-MB third-party license list is linked, not inlined; the EULA pages stay."""
    for version in ("6.0", "6.1", "6.2", "6.3"):
        licenses = DATA_DIR / version / "instructions" / "Licenses.md"
        assert licenses.stat().st_size < 500_000
        # The 6.3 docs changed this heading from uppercase to title case.
        assert "# nvidia omniverse licensing" in licenses.read_text(encoding="utf-8").casefold()


def test_html_to_markdown_keeps_list_order_code_blank_lines_and_drops_linenos():
    md = html_to_markdown(
        "<ul><li><p>a</p><ul><li>x</li></ul><p>b</p></li></ul>"
        '<div class="highlight-python"><pre><span class="linenos">1</span>def f():\n    pass\n\n\n'
        '<span class="linenos">5</span>def g():\n    pass</pre></div>',
        lambda href: href,
    )
    assert "- a\n  - x\n\n  b" in md
    assert "```python\ndef f():\n    pass\n\n\ndef g():\n    pass\n```" in md


def test_extract_article_tolerates_attribute_order():
    assert extract_article('<article role="main" class="x bd-article">body</article>') == "body"
    assert extract_article("<article>body</article>") is None


BASE = "https://docs.example/{version}/"


def _search_index(*docnames):
    return 'Search.setIndex({"docnames": %s, "titles": %s});' % (
        str(list(docnames)).replace("'", '"'),
        str([d.title() for d in docnames]).replace("'", '"'),
    )


ROOT_PAGE = (
    '<nav class="bd-sidenav"><a class="reference internal" href="installation/index.html">I</a></nav>'
    '<article class="bd-article"><h1>Home</h1><p><a href="installation/index.html#req">install</a> '
    '<a href="py/api.html#cls">api</a> <a href="common/feedback-form.html">form</a></p></article>'
)


def _fake_fetch(pages):
    def fetch(url, *args, **kwargs):
        path = url.split("/9.9.9/", 1)[1]
        if path not in pages:
            raise bi.DocsFetchError(f"Docs page not found: {url}")
        return pages[path]

    return fetch


def _site(**extra):
    pages = {
        "searchindex.js": _search_index("index", "installation/index", "common/feedback-form"),
        "index.html": ROOT_PAGE,
        "installation/index.html": '<article class="bd-article"><h1>Install</h1><p>Steps.</p></article>',
    }
    pages.update(extra)
    return pages


def test_build_instructions_rewrites_links_and_writes_every_file(tmp_path, monkeypatch):
    monkeypatch.setattr(bi, "_fetch", _fake_fetch(_site()))
    out = tmp_path / "out"
    counts = bi.build_instructions("9.9.9", out, BASE)

    assert counts["What_Is_Isaac_Sim"] == 1 and counts["Installation"] == 1 and counts["Physics"] == 0
    home = (out / "What_Is_Isaac_Sim.md").read_text(encoding="utf-8")
    assert "[install](Installation.md)" in home
    # Unmapped and excluded targets link to the published page, not to a relative path or a wrong file.
    assert "[api](https://docs.example/9.9.9/py/api.html#cls)" in home
    assert "[form](https://docs.example/9.9.9/common/feedback-form.html)" in home
    assert "has no documentation page" in (out / "Physics.md").read_text(encoding="utf-8")
    assert {f"{stem}.md" for stem in TITLES} <= {p.name for p in out.iterdir()}
    assert (out / "Isaacsim_system.md").is_file() and not (out / "README.md").exists()


def test_build_instructions_reads_a_local_build_but_links_the_published_site(tmp_path):
    # Before a release's docs are published they are built locally from the Isaac Sim
    # branch; the generated files must still point readers at the published URL.
    site = tmp_path / "html"
    for rel, text in _site().items():
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_text(text, encoding="utf-8")
    out = tmp_path / "out"
    counts = bi.build_instructions("9.9.9", out, BASE, workers=2, docs_source=str(site))

    assert counts["Installation"] == 1
    home = (out / "What_Is_Isaac_Sim.md").read_text(encoding="utf-8")
    assert "Source: Isaac Sim 9.9.9 documentation (https://docs.example/9.9.9/)" in home
    assert "[api](https://docs.example/9.9.9/py/api.html#cls)" in home
    assert "file:" not in home and str(site) not in home


def test_docs_source_must_be_a_built_sphinx_tree(tmp_path):
    with pytest.raises(bi.DocsFetchError, match="searchindex.js"):
        bi.build_instructions("9.9.9", tmp_path / "out", BASE, docs_source=str(tmp_path))


def test_missing_local_page_is_not_found_without_retrying(tmp_path, monkeypatch):
    monkeypatch.setattr(bi.time, "sleep", lambda s: pytest.fail("retried a missing local file"))
    with pytest.raises(bi.DocsFetchError, match="not found"):
        bi._fetch((tmp_path / "nope.html").as_uri())


def test_build_instructions_fails_on_unmapped_page_without_touching_output(tmp_path, monkeypatch):
    pages = _site(**{"searchindex.js": _search_index("index", "brand_new_top_level/page")})
    monkeypatch.setattr(bi, "_fetch", _fake_fetch(pages))
    with pytest.raises(bi.SectionMappingError, match="brand_new_top_level/page"):
        bi.build_instructions("9.9.9", tmp_path / "out", BASE)
    assert not (tmp_path / "out").exists()


def test_build_instructions_fails_when_no_page_has_an_article(tmp_path, monkeypatch):
    pages = _site(**{"index.html": "<html>new theme</html>", "installation/index.html": "<html></html>"})
    monkeypatch.setattr(bi, "_fetch", _fake_fetch(pages))
    with pytest.raises(bi.DocsFetchError, match="article body"):
        bi.build_instructions("9.9.9", tmp_path / "out", BASE)


def test_build_instructions_refuses_to_delete_a_non_instructions_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(bi, "_fetch", _fake_fetch(_site()))
    (tmp_path / "keep").mkdir()
    with pytest.raises(bi.InstructionsBuildError, match="Refusing"):
        bi.build_instructions("9.9.9", tmp_path, BASE)
    assert (tmp_path / "keep").is_dir()
    assert bi.main(["--docs-version", "9.9.9", "--output", str(tmp_path), "--docs-base-url", BASE]) == 1


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_maps_not_found_and_retries_transient_errors(monkeypatch):
    monkeypatch.setattr(bi.time, "sleep", lambda s: None)
    outcomes = []

    def urlopen(url, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _Response(outcome.encode())

    monkeypatch.setattr(bi.urllib.request, "urlopen", urlopen)

    outcomes[:] = [http.client.IncompleteRead(b""), urllib.error.URLError("reset"), "ok"]
    assert bi._fetch("u") == "ok" and not outcomes

    outcomes[:] = [urllib.error.HTTPError("u", 404, "nf", None, None)]
    with pytest.raises(bi.DocsFetchError, match="not found"):
        bi._fetch("u")

    outcomes[:] = ["<html><title>Page not found.</title></html>"]
    with pytest.raises(bi.DocsFetchError, match="not found"):
        bi._fetch("u")

    outcomes[:] = [urllib.error.URLError("down")] * 3
    with pytest.raises(bi.DocsFetchError, match="Failed to fetch"):
        bi._fetch("u")


# --- data_collection_pipeline wiring (needs the data-collection venv's ``toml``) ---------------


class _FakeConfig:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def _pipeline_module():
    pytest.importorskip("toml")
    import data_collection_pipeline

    return data_collection_pipeline


def _stage(cls, values):
    import logging

    return cls("test", _FakeConfig(values), logging.getLogger("test_instructions_stage"))


def test_instructions_stage_requires_isaacsim_version(tmp_path, monkeypatch):
    dcp = _pipeline_module()
    monkeypatch.setattr(bi, "build_instructions", lambda *a, **k: pytest.fail("must not fetch without a version"))
    stage = _stage(dcp.InstructionsStage, {"output.work_dir": str(tmp_path)})
    assert stage._execute() is False
    assert not (tmp_path / dcp.INSTRUCTIONS_STAMP).exists()


def test_instructions_stage_stamps_release_and_honours_docs_version_override(tmp_path, monkeypatch):
    dcp = _pipeline_module()
    calls = []

    def fake_build(docs_version, output_dir, base_url, docs_source=None):
        calls.append((docs_version, Path(output_dir), base_url, docs_source))
        return {"ROS_2": 3}

    monkeypatch.setattr(bi, "build_instructions", fake_build)
    values = {
        "output.work_dir": str(tmp_path),
        "input.isaacsim_version": "6.2.0-rc.14",
        "instructions.docs_version": "6.1.0",
    }
    assert _stage(dcp.InstructionsStage, values)._execute() is True
    assert calls == [("6.1.0", tmp_path / "instructions", bi.DEFAULT_DOCS_BASE_URL, None)]

    values["instructions.docs_source"] = "/local/html"
    assert _stage(dcp.InstructionsStage, values)._execute() is True
    assert calls[-1] == ("6.1.0", tmp_path / "instructions", bi.DEFAULT_DOCS_BASE_URL, "/local/html")
    assert (tmp_path / dcp.INSTRUCTIONS_STAMP).read_text(encoding="utf-8").strip() == "6.2"


def test_instructions_stage_fetch_error_fails_and_clears_stale_stamp(tmp_path, monkeypatch):
    dcp = _pipeline_module()
    (tmp_path / dcp.INSTRUCTIONS_STAMP).write_text("6.2\n", encoding="utf-8")

    def failing_build(*_args, **_kwargs):
        raise bi.DocsFetchError("Docs page not found")

    monkeypatch.setattr(bi, "build_instructions", failing_build)
    values = {"output.work_dir": str(tmp_path), "input.isaacsim_version": "6.2.0"}
    assert _stage(dcp.InstructionsStage, values)._execute() is False
    assert not (tmp_path / dcp.INSTRUCTIONS_STAMP).exists()


@pytest.mark.parametrize("stamp", [None, "6.1"])
def test_final_assembly_refuses_instructions_for_another_release(tmp_path, stamp):
    dcp = _pipeline_module()
    work_dir, target_dir = tmp_path / "work", tmp_path / "target"
    (work_dir / "instructions").mkdir(parents=True)
    (work_dir / "instructions" / "ROS_2.md").write_text("# ROS 2\n", encoding="utf-8")
    if stamp:
        (work_dir / dcp.INSTRUCTIONS_STAMP).write_text(stamp + "\n", encoding="utf-8")
    values = {"output.work_dir": str(work_dir), "output.target_dir": str(target_dir), "input.isaacsim_version": "6.2.0"}
    assert _stage(dcp.FinalAssemblyStage, values)._execute() is False
    assert not (target_dir / "6.2" / "instructions").exists()


def test_final_assembly_requires_generated_instructions(tmp_path):
    dcp = _pipeline_module()
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    values = {
        "output.work_dir": str(work_dir),
        "output.target_dir": str(tmp_path / "target"),
        "input.isaacsim_version": "6.2.0",
    }
    assert _stage(dcp.FinalAssemblyStage, values)._execute() is False


def test_ordered_list_start_attribute_is_kept():
    md = html_to_markdown('<ol start="3"><li><p>third</p></li><li><p>fourth</p></li></ol>', lambda h: h)
    assert md.splitlines()[:2] == ["3. third", "4. fourth"]


def test_inline_code_with_edge_backtick_does_not_open_a_fence():
    md = html_to_markdown("<p><code>`x</code> and <code>y`</code></p>", lambda h: h)
    assert md.strip() == "`` `x `` and `` y` ``"
