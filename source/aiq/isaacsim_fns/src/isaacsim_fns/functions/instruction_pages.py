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

"""Split generated instruction files into pages so large sets can be served piecemeal.

The data pipeline starts every docs page in an instruction file with
``<!-- page: <docname> | <title> -->`` (instructions_pipeline/build_instructions.py
PAGE_MARKER). A page larger than the inline limit is further split at its section
headings, so every unit an agent can request fits under the limit where the docs allow.
"""

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

# Largest content returned in one piece. MCP clients commonly cap tool output around
# 100 KB; this leaves room for the tool's headers. Multi-set responses are capped by
# MAX_RESPONSE_CHARS.
MAX_INLINE_CHARS = 60_000
# Largest combined response when several sets are requested at once; sets are shrunk to
# their page index (largest first) to stay under it.
MAX_RESPONSE_CHARS = 90_000

PAGE_MARKER = re.compile(r"^<!-- page: (?P<docname>[^|\n]+?) \| (?P<title>[^\n]*?) -->\n", re.M)
_DEEPEST_SPLIT_LEVEL = 4
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")


@dataclass
class Unit:
    """One requestable piece: a whole docs page, or a section of a large one."""

    name: str  # "Page Title" or "Page Title > Section"
    key: str  # "docname" or "docname > Section"
    page: str  # docname of the page this unit belongs to
    text: str
    page_title: str = ""  # title of that page (``name`` up to the first " > ", unless the title has one)


def has_pages(content: str) -> bool:
    return PAGE_MARKER.search(content) is not None


def split_pages(content: str) -> List[Unit]:
    """Split a generated file into its docs pages (no sections), in file order."""
    matches = list(PAGE_MARKER.finditer(content))
    pages = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        text = content[m.end() : end].strip("\n")
        if text.endswith("\n---"):  # separator the generator puts between pages
            text = text[: -len("\n---")].rstrip("\n")
        docname, title = m.group("docname").strip(), m.group("title").strip()
        pages.append(Unit(name=title, key=docname, page=docname, text=text + "\n", page_title=title))
    return pages


def split_units(content: str, limit: int = MAX_INLINE_CHARS) -> List[Unit]:
    """Pages of ``content``, with any page over ``limit`` replaced by its sections."""
    units: List[Unit] = []
    for page in split_pages(content):
        units.extend(_split_unit(page, limit, level=2))
    return units


def _split_unit(unit: Unit, limit: int, level: int) -> List[Unit]:
    if len(unit.text) <= limit:
        return [unit]
    if level > _DEEPEST_SPLIT_LEVEL:
        return _split_into_parts(unit, limit)
    pieces = _split_at_headings(unit.text, level)
    if len(pieces) <= 1:
        return _split_unit(unit, limit, level + 1)
    out: List[Unit] = []
    seen = {}
    for heading, text in pieces:
        # Text before the first heading gets its own name, so the parent's name keeps
        # meaning "the whole page" when it is requested.
        heading = heading or "Introduction"
        # Repeated headings (or a real "Introduction") would give two units one name, and
        # requesting it would always return both; number the repeats instead.
        seen[heading.casefold()] = seen.get(heading.casefold(), 0) + 1
        if seen[heading.casefold()] > 1:
            heading = f"{heading} ({seen[heading.casefold()]})"
        piece = Unit(f"{unit.name} > {heading}", f"{unit.key} > {heading}", unit.page, text, unit.page_title)
        out.extend(_split_unit(piece, limit, level + 1))
    return out


def _split_into_parts(unit: Unit, limit: int) -> List[Unit]:
    """Last resort for a section with no headings left: cut at blank lines outside code fences."""
    blocks: List[str] = []
    current: List[str] = []
    fence = ""
    for line in unit.text.split("\n"):
        stripped = line.lstrip()
        if fence:
            if stripped.rstrip() == fence:
                fence = ""
        elif stripped.startswith("```"):
            fence = stripped[: len(stripped) - len(stripped.lstrip("`"))]
        elif not stripped and current:
            blocks.append("\n".join(current))
            current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current))

    parts: List[str] = []
    for block in blocks:
        # A single block larger than the limit (e.g. one huge code fence) stays whole.
        if parts and len(parts[-1]) + len(block) + 2 <= limit:
            parts[-1] += "\n\n" + block
        else:
            parts.append(block)
    if len(parts) <= 1:
        return [unit]
    n = len(parts)
    return [
        Unit(
            f"{unit.name} (part {i}/{n})",
            f"{unit.key} (part {i}/{n})",
            unit.page,
            text.strip("\n") + "\n",
            unit.page_title,
        )
        for i, text in enumerate(parts, 1)
    ]


def _split_at_headings(text: str, level: int) -> List[Tuple[Optional[str], str]]:
    """Split markdown at ``level`` headings outside code fences; returns (heading, text) pairs."""
    prefix = "#" * level + " "
    pieces: List[Tuple[Optional[str], List[str]]] = [(None, [])]
    fence = ""
    for line in text.split("\n"):
        stripped = line.lstrip()
        if fence:
            if stripped.rstrip() == fence:
                fence = ""
        elif stripped.startswith("```"):
            fence = stripped[: len(stripped) - len(stripped.lstrip("`"))]
        elif line.startswith(prefix):
            pieces.append((_plain(line[len(prefix) :]), []))
        pieces[-1][1].append(line)
    result = [(h, "\n".join(lines).strip("\n") + "\n") for h, lines in pieces]
    return [(h, t) for h, t in result if h is not None or t.strip()]


def _plain(heading: str) -> str:
    return " ".join(_LINK.sub(r"\1", heading).replace(">", "-").split())


def select_units(units: List[Unit], requests: List[str]) -> Tuple[List[Unit], List[str]]:
    """Resolve requested page names to units; returns (matched units in file order, unmatched requests).

    Each request matches, in order of preference: a unit's name or key exactly; every
    unit of a page whose title or docname it equals; otherwise every unit whose name
    or key contains it. Matching ignores case.
    """
    chosen = set()
    missing = []
    for request in requests:
        q = request.strip().casefold()
        hits = [i for i, u in enumerate(units) if q in (u.name.casefold(), u.key.casefold())]
        if not hits:
            pages = {u.page for u in units if q in (u.page.casefold(), u.page_title.casefold())}
            hits = [i for i, u in enumerate(units) if u.page in pages]
        if not hits:
            hits = [i for i, u in enumerate(units) if q in u.name.casefold() or q in u.key.casefold()]
        if hits:
            chosen.update(hits)
        else:
            missing.append(request)
    return [units[i] for i in sorted(chosen)], missing


def format_index(units: List[Unit]) -> str:
    """One line per unit: name, docs path, and size."""
    return "\n".join(f"- {u.name} — `{u.key}` ({_kb(len(u.text))})" for u in units)


def _kb(n: int) -> str:
    return f"{max(1, round(n / 1024))} KB"
