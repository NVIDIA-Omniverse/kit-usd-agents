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

"""Registration wrapper for search_settings function."""

import logging
from typing import Optional

from isaacsim_fns.utils._retrieval_compat import empty_result_sentinel as _empty_result_sentinel
from isaacsim_fns.utils._retrieval_compat import sanitize_query
from isaacsim_fns.utils._retrieval_compat import truncate_text_with_guidance as _truncate_text
from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig
from pydantic import BaseModel, Field

from .functions.search_settings import search_settings
from .utils.usage_logging import get_usage_logger


# Audit R4/R5: strip CR/LF and cap length on user-provided strings before
# embedding them in log lines or MCP error responses, so a query with
# ``\r\n`` can't forge structured-log records or leak arbitrary text
# back to the caller. Not a sanitizer for search purposes — only for
# *rendering* into logs/errors.
def _sanitize_log(s: object, *, cap: int = 200) -> str:
    text = str(s if s is not None else "")
    return text.replace("\r", " ").replace("\n", " ")[:cap]


logger = logging.getLogger(__name__)


# Define input schema for search_settings function
class SearchIsaacSimSettingsInput(BaseModel):
    """Input for search_settings function."""

    query: str = Field(description="Search query for finding relevant Isaac Sim configuration settings")
    top_k: int = Field(default=20, description="Number of setting results to return (default: 20)")
    prefix_filter: Optional[str] = Field(
        None,
        description="Filter by setting prefix: 'exts' (extension settings), 'app' (application settings), 'persistent' (saved settings), 'rtx' (rendering settings)",
    )
    type_filter: Optional[str] = Field(
        None, description="Filter by setting type: 'bool', 'int', 'float', 'string', 'array', 'object'"
    )


# Tool description
SEARCH_ISAAC_SIM_SETTINGS_DESCRIPTION = """Look up a specific Isaac Sim configuration setting path (Carbonite settings, 1,000+ across 400+ extensions).

WHEN TO USE THIS TOOL:
- You need the exact dotted-slash path of an Isaac Sim setting (e.g. /exts/omni.isaac.sensor/enabled, /rtx/rendermode, /physics/).
- You need a setting's type, default, or documentation.
- You need to find which extensions own or read a given setting.

SETTING PREFIXES you can filter by:
- /exts/       extension-specific settings
- /app/        application-level settings
- /persistent/ settings saved between sessions
- /rtx/        RTX rendering settings

ARGUMENTS:
- query (str): name or purpose of the setting.
- top_k (int, default 20): number of candidates to return.
- prefix_filter (str, optional): 'exts' | 'app' | 'persistent' | 'rtx'.
- type_filter (str, optional): 'bool' | 'int' | 'float' | 'string' | 'array' | 'object'.

RETURNS:
Matching setting paths with types, defaults, documentation, owning extensions, usage counts, and source file locations.

USAGE EXAMPLES:
search_isaac_sim_settings "viewport rendering"
search_isaac_sim_settings "enable debug mode" type_filter="bool"
search_isaac_sim_settings "ray tracing quality" prefix_filter="rtx"

WHEN TO USE A DIFFERENT TOOL INSTEAD:
- General "how does Isaac Sim do X?" → use get_isaac_sim_instructions or search_isaac_sim_code_examples.
- Extension discovery / metadata → use search_isaac_sim_extensions or get_isaac_sim_extension_details.
- Kit-only settings (non-Isaac) → use the Kit MCP's search_kit_settings.

Abbreviation tip: the retriever auto-expands common Omniverse abbreviations (SSS, PBR, DLSS, LIVRPS, Gf/Sdf/UsdGeom, etc.). Write the natural term — you don't have to pre-expand."""


class SearchIsaacSimSettingsConfig(FunctionBaseConfig, name="search_isaac_sim_settings"):
    """Configuration for search_settings function."""

    name: str = "search_isaac_sim_settings"
    verbose: bool = Field(default=False, description="Enable detailed logging")


@register_function(config_type=SearchIsaacSimSettingsConfig, framework_wrappers=[])
async def register_search_isaac_sim_settings(config: SearchIsaacSimSettingsConfig, builder: Builder):
    """Register search_settings function with AIQ."""

    # Use config directly
    verbose = config.verbose

    # Access config fields here
    if verbose:
        logger.info(f"Registering search_isaac_sim_settings in verbose mode")

    async def search_isaac_sim_settings_wrapper(input: SearchIsaacSimSettingsInput) -> str:
        """Search for Isaac Sim configuration settings using semantic search."""
        import time

        usage_logger = get_usage_logger()
        start_time = time.time()
        parameters = {
            "query": input.query,
            "top_k": input.top_k,
            "prefix_filter": input.prefix_filter,
            "type_filter": input.type_filter,
        }
        error_msg = None
        success = True

        try:
            # Sanitize user input before sending to external APIs

            sanitized_query = sanitize_query(input.query)

            # Call the async function directly
            result = await search_settings(
                query=sanitized_query,
                top_k=input.top_k or 20,
                prefix_filter=input.prefix_filter,
                type_filter=input.type_filter,
            )

            # Use config fields to modify behavior
            if verbose:
                logger.debug(
                    f"Searched settings for query: '{input.query}', "
                    f"top_k: {input.top_k}, prefix: {input.prefix_filter}, type: {input.type_filter}"
                )

            if result["success"]:
                text = result["result"] or ""
                if not text.strip():
                    return _empty_result_sentinel()
                # R6: the hint is appended onto the returned string. Reserve
                # its length inside the 12 000-char cap so the final body +
                # hint together stay within the intended budget.
                _hint = "[Results truncated. Use prefix_filter or type_filter to narrow your search.]"
                _separator = "\n\n"
                text, hint = _truncate_text(
                    text,
                    max(0, 12000 - len(_hint) - len(_separator)),
                    _hint,
                )
                if hint:
                    text = f"{text}{_separator}{hint}"
                return text
            else:
                error_msg = result.get("error", "Unknown error")
                success = False

        except Exception as e:
            error_msg = f"Failed to search settings: {e}"
            success = False
        finally:
            # Log usage if enabled
            if usage_logger and usage_logger.enabled:
                try:
                    execution_time = time.time() - start_time
                    usage_logger.log_tool_call(
                        tool_name="search_isaac_sim_settings",
                        parameters=parameters,
                        success=success,
                        error_msg=error_msg,
                        execution_time=execution_time,
                    )
                except Exception as log_error:
                    logger.warning(f"Failed to log usage for search_settings: {log_error}")

        # NAT turns a raised exception into an MCP tool error.
        raise RuntimeError(_sanitize_log(error_msg or "Unknown error", cap=500))

    # Create function info
    function_info = FunctionInfo.from_fn(
        search_isaac_sim_settings_wrapper,
        description=SEARCH_ISAAC_SIM_SETTINGS_DESCRIPTION,
        input_schema=SearchIsaacSimSettingsInput,
    )

    # Mark this as an MCP-exposed tool (not a workflow)
    function_info.metadata = {"mcp_exposed": True}

    yield function_info
