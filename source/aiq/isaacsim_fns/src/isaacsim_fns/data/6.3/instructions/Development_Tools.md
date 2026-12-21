# Development Tools

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Simulation development tips
- Development Tools
- Visual Studio Code (VS Code)
- Python Server (Remote Code Execution)
- Jupyter Notebook
- Omniverse Script Editor
- Isaac Sim MCP Server
- Agent Skills
- Modify Carb Settings

<!-- page: development_tools/simulation_tips | Simulation development tips -->

# Simulation development tips

Developer Reference

## Improve Simulation Performance

- You can speed up the simulation by reducing the number of objects in the scene, reducing the complexity of the objects in the scene, or reducing the number of simulation steps. For more information, see [Isaac Sim Performance Optimization Handbook](Isaac_Sim_Performance_Optimization_Handbook.md) for more details.
- Alternatively, you can reduce the number of sensors, or reduce the resolution of sensors in the scene. See [Isaac Sim Benchmarks](Isaac_Sim_Benchmarks.md) for more performance benchmarks.

## Simulation Time Stepping and Rendering Rate

- Adjust the physics step rate and the application’s loop / timeline rate. The physics step rate is set independently on the Physics Scene (or via `isaacsim.core.simulation_manager.SimulationManager.setup_simulation()`); lowering the application’s render rate via `isaacsim.core.rendering_manager.RenderingManager.set_dt()` does **not** automatically increase the number of physics substeps per frame. If you want more physics resolution, raise the Physics Scene’s `timeStepsPerSecond` (equivalently `SimulationManager.setup_simulation(dt=...)`); if you want fewer, lower it.
- For an end-to-end coherent rate change, call `SimulationManager.setup_simulation(dt=...)` and `RenderingManager.set_dt(...)` with the same `dt` so the three rate clocks stay aligned. See [Architecture: Timeline, Physics, and the Renderer](Sensors.md) for the relationship between the clocks.

### Alternatives to Animated USD with a Fixed Manual Step Size

The full Isaac Sim experience (`isaacsim.exp.full.kit`) enables Fixed Time Stepping by default so that `SimulationApp` and other scripted workflows step the timeline deterministically. Under Fixed Time Stepping, the timeline advances by a fixed `dt` per loop tick rather than by wall-clock time, so USD scenes that drive motion through time-sampled (`timeSample`) keyframes will appear to play back slower than real time whenever the renderer cannot sustain the target rate. The same content plays smoothly in USD Composer or in the Isaac Sim Base experience (`isaacsim.exp.base.kit`), both of which default to Variable stepping.

If you are authoring or simulating a scene where moving parts are driven by USD keyframes, prefer one of the following over leaving the content as an animated USD that relies on the default fixed manual step:

- **Drive the transforms procedurally each simulation tick.** Replace the time-sampled attributes on the moving prims with a per-step callback. The current API is `SimulationManager.register_callback(fn, event=SimulationEvent.PHYSICS_POST_STEP)` from `isaacsim.core.simulation_manager`; `add_physics_callback` on `SimulationContext` / `World` from the deprecated `isaacsim.core.api` namespace works equivalently for existing code. An OmniGraph triggered by the `OnPhysicsStep` node is the visual-scripting equivalent. Compute the pose from your own time variable — wall-clock `dt` for smooth GUI playback, simulation `dt` for determinism. This is the recommended pattern for scripted scenarios: it keeps determinism for `SimulationApp` and stays correct under any time-stepping mode.
- **Author the motion as articulated joints or rigid-body kinematics** rather than as keyframed transforms. Joint targets and kinematic bodies are advanced by the physics step, so the motion stays synchronized with simulation time regardless of render rate. This is also the right choice when other simulated objects need to interact with the moving parts.
- **Tune the loop rate to match the authored animation’s sample rate.** If you must keep the content as a keyframed USD and you are running interactively, set the main loop rate so that one fixed `dt` corresponds to one keyframe interval (for example, `--/app/runLoops/main/rateLimitFrequency=60` for a 60 FPS authored animation), and reduce scene cost (LODs, lighting, viewport resolution) until the renderer can hit that rate. While the renderer falls behind, timeline time will continue to lag wall-clock.
- **Switch the GUI to Variable stepping for review and authoring.** For animation review or content-authoring sessions where determinism is not required, launch with the flags listed in [Choppy or Slow Animation Playback (Fixed Time Stepping)](Help_FAQ.md) to opt the experience into Variable stepping. Do not use these flags for `SimulationApp` jobs that depend on a fixed per-step `dt`.

## Adjusting friction for wheeled robots

- add and adjust friction parameters to both the wheels and the ground. See [Adding Contact and Friction Parameters](Robot_Setup.md) for instructions.
- The coefficient of dynamic friction is the ratio of sliding friction force to normal force; the coefficient of static friction sets the maximum friction force before sliding begins. Increasing either coefficient increases the corresponding friction force or limit for the same normal force. Choose values that match the contacting materials; coefficients greater than 1.0 are valid.
- modify the frictiion combine mode to adjust how friction is computed between two objects.

---

<!-- page: development_tools/index | Development Tools -->

# Development Tools

Developer Reference

The development tools tutorials series is for intermediate users who wants to create Python and C++ extensions, use Jupyter notebooks, debug Python scripts, and create OmniGraph nodes.

## Tools

- [Visual Studio Code (VS Code)](Development_Tools.md)
- [Python Server (Remote Code Execution)](Development_Tools.md)
- [Jupyter Notebook](Development_Tools.md)
- [Omniverse Script Editor](Development_Tools.md)
- [Isaac Sim MCP Server](Development_Tools.md)
- [Agent Skills](Development_Tools.md)

## Tutorials

- [Modify Carb Settings](Development_Tools.md)

---

<!-- page: development_tools/vscode | Visual Studio Code (VS Code) -->

# Visual Studio Code (VS Code)

Developer Reference

## Isaac Sim VS Code Edition

*Isaac Sim VS Code Edition* is an extension for Visual Studio Code that provides development support for NVIDIA Omniverse in general and Isaac Sim in particular.

Key Features:

- Execute Python code, in the Python environment of a running application, locally or remotely from VS Code and show the output in the *Isaac Sim VS Code Edition* panel.
- Browse and insert snippets of code related to Isaac Sim, Omniverse Kit and Universal Scene Description (USD).
- Create templates for Omniverse/Isaac Sim extensions and other development approaches.
- Quick access to the most relevant Omniverse/Isaac Sim documentation sources and resources without leaving the editor.

**Install it now to get started** from the [VisualStudio Marketplace](https://marketplace.visualstudio.com/items?itemName=NVIDIA.isaacsim-vscode-edition) or the [Open VSX Registry](https://open-vsx.org/extension/NVIDIA/isaacsim-vscode-edition):

## Interactive Scripting

The `isaacsim.code_editor.vscode` extension adds VS Code launcher and menu integration to Isaac Sim. It depends on the `isaacsim.code_editor.python_server` extension which provides the TCP server for remote Python code execution (see [Python Server (Remote Code Execution)](Development_Tools.md) for full protocol details and usage examples).

Both extensions can be enabled or disabled using the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.code_editor.vscode`. Enabling the VS Code extension automatically enables the Python server.

**Note**

This extension requires its Visual Studio Code pair extension: *Isaac Sim VS Code Edition* to be installed (from the [VisualStudio Marketplace](https://marketplace.visualstudio.com/items?itemName=NVIDIA.isaacsim-vscode-edition) or the [Open VSX Registry](https://open-vsx.org/extension/NVIDIA/isaacsim-vscode-edition)) and enabled, in the VS Code editor, in order to execute Python scripts on a running Isaac Sim instance.

1. To begin, enable this extension using the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.code_editor.vscode`.
2. Once the extension is enabled, go to the top menu bar and click on *Window > VS Code* to open the Isaac Sim folder in a VS Code application.
3. Open a stored file or write the code you want to run in a VS Code editor tab.
4. From the VS Code editor, click on the *Isaac Sim VS Code Edition* container in the Activity Bar (the one with the Isaac Sim logo) to open it. Then, click on *Run* (or *Run selected text* if you have selected code statements), in the *Commands* tree view, to execute it.
5. Inspect the execution output, if any, in the *Isaac Sim VS Code Edition* output panel.

**Tip**

The Python server can also be used independently of VS Code, for example by LLM agents or custom scripts. See [Python Server (Remote Code Execution)](Development_Tools.md) for details on the wire protocol and programmatic usage.

## VS Code Configuration Files

The Isaac Sim installation provides a `.vscode` workspace with a pre-configured environment under the following three files:

```bash
.vscode/launch.json
.vscode/settings.json
.vscode/tasks.json
```

### launch.json

This file provides three different configurations that can be executed using the `Run & Debug` section in VSCode.

- **Python: Current File**: Debug the currently open standalone Python file, should not be used with extension examples/code.
- **Python: Attach**: Attach to a running Isaac Sim application for debugging purposes, most useful when running an interactive GUI application. See [Attaching the Debugger to a Running App](Debugging_Profiling.md) for usage information.
- **(Linux) isaac-sim** Run the main Isaac Sim application with an attached debugger.

### settings.json

This file sets the default Python executable that comes with Isaac Sim:

```python
# "python.pythonPath": "${workspaceFolder}/kit/python/bin/python3",
```

As well as a configuration for `"python.analysis.extraPaths"` which by default includes all of the extensions that are provided by default. You can add additional paths here if needed.

### tasks.json

This is a helper file that contains a task used to automatically setup the Python environment when using the `Python: Current File` option in `Run & Debug`.

```python
# "tasks": [
#     {
#         "label": "setup_python_env",
#         "type": "shell",
#         "linux": {
#             "command": "source ${workspaceFolder}/setup_python_env.sh && printenv >${workspaceFolder}/.vscode/.standalone_examples.env"
#         }
#     }
# ]
```

Once executed, the task generates the `.standalone_examples.env` file used by VS Code to launch the Python debug process. Refer to [Debugging With Visual Studio Code](Debugging_Profiling.md) for more details.

---

<!-- page: development_tools/python_server | Python Server (Remote Code Execution) -->

# Python Server (Remote Code Execution)

Developer Reference

## Overview

The `isaacsim.code_editor.python_server` extension provides a TCP socket server that enables remote Python code execution within a running Isaac Sim instance. Any client — VS Code, LLM agents, custom automation scripts — can connect over TCP, send Python source code, and receive structured JSON results.

The extension is automatically loaded as a dependency of `isaacsim.code_editor.vscode`, but it can also be enabled independently for headless or programmatic workflows. Its optional UI is provided by `isaacsim.code_editor.python_server.ui`.

## Enabling the Extension

Enable the extension using the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.code_editor.python_server`.

By default the server listens on `127.0.0.1:8226`. These values can be changed through the Carbonite settings (see [Settings](Development_Tools.md) below).

## Status Indicator and Runtime Controls

Enable `isaacsim.code_editor.python_server.ui` in a headed application to add a `PY Server` indicator at the right side of the application menu beside the LIVE and CACHE widgets. Its colored status dot and tooltip report the listener state; the tooltip and modal show the actual bound endpoint. Click the indicator to open a modal with the endpoint, connection count, and security state.

The modal can stop and start the listener for the current session without disabling the extension. It can also apply a new IPv4 host and port using a transactional restart: if the new endpoint cannot bind, the previous working listener is kept or restored. Authentication status is visible but read-only.

The UI requires confirmation for non-loopback changes and before interrupting active connections. Temporary stopped state is not persisted. The core server has no UI dependency and can run independently in headless applications.

Other extensions can read the same immutable status snapshot with `isaacsim.code_editor.python_server.get_server_status()`.

## Wire Protocol

The wire protocol is intentionally simple so that any TCP client can use it:

**Request**

Send raw UTF-8 Python source code over a TCP connection to the configured host and port. After sending all code, the client **must** signal end-of-input by performing a TCP half-close (`write_eof()` in Python, `shutdown(SHUT_WR)` at the socket level, or `-q 0` with netcat). The server buffers incoming data until EOF is received, ensuring that TCP-fragmented payloads are fully reassembled before execution.

**Warning**

If the client does not signal EOF, the server will wait indefinitely for more data and the connection will hang until the client disconnects or a timeout occurs.

**Response**

A single JSON object is returned, then the connection is closed by the server.

| Field | Description |
| --- | --- |
| `status` | `"ok"` on success, `"error"` on failure. |
| `output` | Captured standard output (`stdout`) from the executed code. |
| `result` | *(present only for expression evaluation)* The evaluated expression value. JSON-native types (`str`, `int`, `float`, `bool`, `None`, `list`, `dict`) are returned directly. Non-serializable objects fall back to their `repr()` string. |
| `traceback` | *(present only on error)* List of traceback strings. |
| `ename` | *(present only on error)* Exception class name. |
| `evalue` | *(present only on error)* Exception message string. |

## Usage Examples

### Python Client

Connect from any Python script or LLM tool to execute code in the running Isaac Sim instance:

```python
import asyncio
import json


async def execute_in_isaac(source: str, host: str = "127.0.0.1", port: int = 8226) -> dict:
    """Send Python source to a running Isaac Sim instance and return the result."""
    reader, writer = await asyncio.open_connection(host, port)
    writer.write(source.encode())
    writer.write_eof()
    data = await reader.read()
    writer.close()
    await writer.wait_closed()
    return json.loads(data.decode())


def main() -> None:
    # Execute a statement
    result = asyncio.run(execute_in_isaac('print("Hello from Isaac Sim!")'))
    print(result)
    # {'status': 'ok', 'output': 'Hello from Isaac Sim!'}

    # Evaluate an expression
    result = asyncio.run(execute_in_isaac("1 + 1"))
    print(result)
    # {'status': 'ok', 'output': '', 'result': 2}

    # Handle errors
    result = asyncio.run(execute_in_isaac("1 / 0"))
    print(result["status"])  # 'error'
    print(result["ename"])  # 'ZeroDivisionError'


if __name__ == "__main__":
    main()
```

### Command-line (netcat)

For quick testing, use `netcat` or similar tools:

```bash
echo 'print("Hello")' | nc 127.0.0.1 8226
```

## Async Code Support

The server supports top-level `await` expressions. When submitted code contains `await`, the server compiles it as an async coroutine, schedules it on the Kit event loop, and awaits the result before sending the JSON response.

```python
import asyncio


async def run_async_example() -> None:
    """Example body that can be sent to the Python server with top-level await."""
    await asyncio.sleep(0.1)
    print("this output is captured")


if __name__ == "__main__":
    asyncio.run(run_async_example())
```

Standard output from `print()` calls inside awaited coroutines is captured and included in the JSON response `output` field, just like synchronous code.

## State Persistence

The server maintains a shared Python globals dictionary across all connections within a session. Variables, imports, and function definitions from one request are available in subsequent requests. This enables incremental workflows such as building a scene step by step:

```python
import asyncio


async def first_request() -> None:
    """Create a stage and leave ``stage_utils`` in the shared request context."""
    global stage_utils
    import isaacsim.core.experimental.utils.stage as stage_utils

    await stage_utils.create_new_stage_async(template="empty")


def second_request() -> None:
    """Reuse the import retained from the first request."""
    stage_utils.define_prim("/World", "Xform")


async def main() -> None:
    await first_request()
    second_request()


if __name__ == "__main__":
    asyncio.run(main())
```

Each new TCP connection reuses the same globals, so there is no need to re-import modules or re-define variables between calls.

## LLM Integration

The Python server is designed to be easy for LLM agents to use. An LLM tool implementation needs only to:

1. Open a TCP connection to the configured host and port.
2. Send the Python code as UTF-8 bytes.
3. Signal end-of-input by calling `write_eof()` (required — the server buffers until EOF).
4. Read the JSON response.
5. Parse `status` to determine success or failure, `output` for printed text, and `result` for expression values.

Because the protocol is a single request/response per connection, there is no connection-level state to manage. However, Python-level state (variables, imports) persists across connections within a session (see [State Persistence](Development_Tools.md) above).

## Settings

The extension is configured through Carbonite settings under `/exts/isaacsim.code_editor.python_server/`.

| Setting | Default | Description |
| --- | --- | --- |
| `host` | `"127.0.0.1"` | IP address the server listens on. Set to `"0.0.0.0"` to accept remote connections. |
| `port` | `8226` | TCP port number. |
| `require_auth` | `false` | Require a bearer token before executing requests. |
| `auth_token` | `""` | Token accepted when authentication is required. An empty token is generated at startup. |
| `carb_logs` | `false` | Enable UDP broadcasting of Carbonite log messages to connected clients. May cause the application to freeze in certain circumstances. |

**Warning**

Setting `host` to `"0.0.0.0"` allows **any** machine on the network to execute arbitrary Python code in your Isaac Sim session. Only do this in trusted network environments.

## Carbonite Log Broadcasting (UDP)

When `carb_logs` is enabled, the extension opens a UDP socket on the same host and port. Clients register by sending any datagram to that address, after which all Carbonite log messages (Info, Warning, Error, Fatal) are broadcast to registered clients as UTF-8 strings in the format:

```text
[Level][Source] Message
```

This is primarily used by the [Isaac Sim VS Code Edition](https://marketplace.visualstudio.com/items?itemName=NVIDIA.isaacsim-vscode-edition) extension to display Isaac Sim logs in the VS Code output panel.

---

<!-- page: development_tools/jupyter_notebook | Jupyter Notebook -->

# Jupyter Notebook

Developer Reference

## Interactive Scripting

The `isaacsim.code_editor.jupyter` extension allows you to to open a [JupyterLab](https://jupyter.org) (or [Jupyter Notebook](https://jupyter.org)) app in the current Isaac Sim application scope and edit and execute Python code interactively.

1. To begin, enable this extension using the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.code_editor.jupyter`.

   **Note**

   This may take several seconds (and Isaac Sim will freeze) if this is the first time the `isaacsim.code_editor.jupyter` is enabled. Several Python dependencies will be installed.

2. Once the extension is enabled, go to the top menu bar and click on *Window > Jupyter Notebook* to open a Jupyter app in the default web browser.

3. In the Jupyter app, click on the *Omniverse (Python 3)* kernel (the one with the Omniverse logo) to create a new Untitled notebook.

4. Execute code by clicking the *Run* button at the top of the notebook. Try it yourself with the same code snippet from above!

   **Warning**

   - The *Omniverse (Python 3)* kernel is designed to run Python code, via the `isaacsim.code_editor.jupyter` extension, on a running Isaac Sim instance (where the Kit application has control over the update/simulation loop).
   - The *Isaac Sim Python 3* kernel is used to run standalone applications (see [Running Standalone Isaac Sim from Jupyter Notebook](Development_Tools.md) for more details).

**Warning**

Execution of blocking code freezes Isaac Sim.

**Hint**

- Use the Tab key for code autocompletion.
- Use the Ctrl + I keys for code introspection (display docstring if available).

**Note**

The notebooks are saved, by default, in a folder within the extension itself: `exts/isaacsim.code_editor.jupyter/data/notebooks`. See the location for Isaac Sim packages/extensions in [Location for Isaac Sim app](Installation.md).

**Limitations**

- IPython magic commands are not available.
- Matplotlib plotting is not available in the notebooks.
- Printing, inside callbacks, is not displayed in the notebooks but in the Omniverse terminal.

## Running Standalone Isaac Sim from Jupyter Notebook

**Warning**

- This workflow is only supported on Linux.

### Configuration Files

In order for Isaac Sim to work inside of a Jupyter Notebook we provide a custom Jupyter kernel that is installed the first time you run `./jupyter_notebook.sh`. The kernel.json itself is fairly simple:

```json
{
    "argv": ["AUTOMATICALLY_REPLACED", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
    "display_name": "Isaac Sim Python 3",
    "language": "python",
    "env": {"ISAAC_JUPYTER_KERNEL": "1"},
    "metadata": {"debugger": true}
}
```

The important part is that `AUTOMATICALLY_REPLACED` gets replaced by `jupyter_notebook.sh` with the absolute path to the Python executable that is located in the kit/python directory at runtime. Once the variable is replaced, the kernel is installed and the notebook is started. There is an extra variable `ISAAC_JUPYTER_KERNEL` that is used inside of Isaac Sim to setup for notebook usage properly.

Because notebooks require asyncio support, and Isaac Sim itself uses asyncio internally, we automatically execute the following two lines when loading the `isaacsim` module (or the `isaacsim.simulation_app` extension) which provides the `SimulationApp` class:

```python
import nest_asyncio

nest_asyncio.apply()
```

This ensures that asyncio calls can be nested inside of the Jupyter Notebook properly.

When writing code in notebooks, it is necessary to first instantiate the `SimulationApp` class (from `isaacsim` or `isaacsim.simulation_app`) after perform any Isaac Sim / Omniverse imports:

```python
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})
# perform any Isaac Sim / Omniverse imports after instantiating the class
```

Then, to run the notebook just execute the following commands and play the notebook cells:

```bash
./jupyter_notebook.sh PATH_TO_NOTEBOOK.ipynb
```

---

<!-- page: development_tools/omniverse_script_editor | Omniverse Script Editor -->

# Omniverse Script Editor

Developer Reference

Script Editor is a Python editing environment internal to Omniverse Kit. It can be used to run snippets of Python code to interact with the stage.

1. To open the Script Editor window, go to the Menu Bar and click *Window > Script Editor*.
2. Open multiple tabs by going to the *Tab* Menu in the Script Editor window. All the tabs share the same environment, so libraries that are imported or variables defined in one environment can be accessed and used in other environments.

Refer to [Script Editor](https://docs.omniverse.nvidia.com/extensions/latest/ext_script-editor.html) in the Omniverse docs for more details.

---

<!-- page: development_tools/isaac_sim_mcp | Isaac Sim MCP Server -->

# Isaac Sim MCP Server

Developer Reference

The Isaac Sim MCP Server is a Model Context Protocol (MCP) server that gives AI coding assistants deep knowledge of NVIDIA Isaac Sim — extensions, code examples, settings, and developer instructions — via semantic search.

For installation, MCP client setup, deployment options, and troubleshooting, see the [Isaac Sim MCP Server README](https://github.com/NVIDIA-Omniverse/kit-usd-agents/blob/main/source/mcp/isaacsim_mcp/README.md).

For developer documentation — key concepts, integration examples, performance notes, and pointers to the architecture and prompt-design references — see the [Isaac Sim MCP Server docs README](https://github.com/NVIDIA-Omniverse/kit-usd-agents/blob/main/source/mcp/isaacsim_mcp/docs/README.md).

For robot policy deployment, use the installed `isaac-sim-robot-navigation` skill’s `references/policy-deployment.md` workflow and [Deploy with Python scripting](Isaac_Lab.md). The skill covers artifact discovery and export, direct `env.yaml` reuse, launch commands, expected output, failure checks, and teardown. Unitree H2 is a worked example in the skill and [Option 1: Python deployment](Robot_Setup.md). Search MCP for `RobotPolicyRunner`, `PolicyArtifact`, and `IO_descriptors.yaml`. If the index does not return the workflow, inspect the installed skill and example, and record the MCP version and query with the missing result.

---

<!-- page: development_tools/agent_skills | Agent Skills -->

# Agent Skills

Developer Reference

Agent skills are version-controlled workflow guides that teach AI coding agents — such as Cursor, Claude Code, and Codex Command-Line Interface (CLI) — how to perform Isaac Sim tasks: importing robots, configuring physics, generating synthetic data, rendering, driving a running instance, and more. Each skill is a Markdown file (`SKILL.md`) that an agent loads on demand when your request matches the skill’s subject.

The skills ship with Isaac Sim in the `skills/` directory, so you do not need to clone the source repository to use them. They are present in the source tree and are bundled into both the pip packages and the binary package. When a skill-aware agent can see the `skills/` directory, the agent follows the same procedures and avoids the same pitfalls that the Isaac Sim team encoded.

## How Skills Work

A skill is a directory that contains a `SKILL.md` file plus optional `scripts/` and `references/` subdirectories:

- The `SKILL.md` frontmatter holds a `name` and a `description`. The agent reads the description to decide *when* to load the skill.
- The Markdown body holds the procedure, code snippets, reference tables, and known gotchas. The agent reads the body only when your task matches the description.
- `scripts/` holds runnable helper scripts the skill invokes; `references/` holds longer reference material the skill links to.

Skill-aware agents discover skills through pointer files at the repository root:

| Agent | Discovery mechanism |
| --- | --- |
| Cursor | `.cursor/rules/agent_skills.mdc` points the agent at every `SKILL.md` under `skills/`. |
| Claude Code | `CLAUDE.md` and the symlinks under `.claude/skills/` expose the same skills to native skill discovery. |
| Codex CLI and other `AGENTS.md`-aware tools | `AGENTS.md` instructs the agent to read every `SKILL.md` under `skills/` at session start. |

The library is organized in two layers:

| Layer | Purpose |
| --- | --- |
| Repo-native | Build, test, debug, and profile this Isaac Sim source repository. These skills call in-repo tooling (build scripts, `tools/`, benchmark scripts, and the `python_server` socket), so they are most useful in the source-build workflow. |
| Robotics-sim | Build, render, and validate Isaac Sim simulations as a downstream user. These skills drive a built Isaac Sim from a Python script (`SimulationApp`, `isaacsim.core.experimental.*`, USD authoring), so they apply to all three workflows below. |

## Available Skills

The following tables list the skills shipped with Isaac Sim. The categorized index, with the composition order between skills, is in `skills/SKILLS.md` ([view on GitHub](https://github.com/isaac-sim/IsaacSim/blob/main/skills/SKILLS.md)).

### Repo-native skills

| Skill | What it does |
| --- | --- |
| `isaac-sim-installation` | Install public Isaac Sim builds from a standalone archive, Docker image, or Python package with system preflight, compatibility, approval, and warmup gates. Reports the installed location without launching the main application. |
| `isaac-sim-remote` | Drive a running Isaac Sim over the `isaacsim.code_editor.python_server` Transmission Control Protocol (TCP) socket: run code, open stages, inspect or modify prims, take screenshots, step physics, and read console logs. Works headless. |
| `isaac-sim-web-viewer` | Stream a containerized Isaac Sim to a Chromium browser using Docker Compose and a prebuilt NVIDIA GPU Cloud (NGC) image. Use when the user asks for the web viewer, the Web Real-Time Communication (WebRTC) client, or the Uniform Resource Locator (URL) that opens Isaac Sim in a browser. |
| `profile-isaac-sim` | Profile and optimize Isaac Sim with the in-repo benchmark scripts and Tracy. Compare runs, diff frame times, and isolate hot zones. |
| `validation-diff-gifs` | Build pixel-difference GIFs comparing a validation capture against its golden data — the fastest way to triage benchmark image failures. |

### Foundations and operating loop

| Skill | What it does |
| --- | --- |
| `isaac-sim-orchestrator` | Top-level dispatcher that turns a natural-language request into a runnable simulation and declares the environment-variable contract every other skill assumes. |
| `meta-skills` | Composition patterns and the Meta-Skilling Framework. Read first to learn how to navigate, compose, and author skills. |
| `skill-distillation` | The final step of every request: capture what you learned before delivering. |
| `isaac-sim-validator` | Final quality gate before delivery. Rejects black frames, hardcoded user paths, deprecated imports, and missing lights. |
| `isaac-sim-troubleshooting` | Hang, freeze, and performance reference for large Universal Scene Description (USD) stages. |

### Robot asset pipeline

| Skill | What it does |
| --- | --- |
| `urdf-mjcf-to-usd-conversion` | Convert Unified Robot Description Format (URDF) and MuJoCo XML (MJCF) descriptions to USD for Isaac Sim and Isaac Lab. Every new robot starts here. |
| `physx-to-newton-conversion` | Convert an existing PhysX-only USD asset into a variant package that also runs under Newton, and audit the converted actuators for missing gains. |
| `usd-articulation` | Validate and assemble multi-link and multi-arm articulations, and flatten them before deployment. |

### Physics simulation

| Skill | What it does |
| --- | --- |
| `physics-simulation` | Single source of truth for physics scene configuration and per-prim setup: rigid bodies, collisions, joint drives, contact materials, and Newton-versus-PhysX solver selection. |

### Mobile robot navigation

| Skill | What it does |
| --- | --- |
| `navigation-primitives` | Shared substrate for mobile-robot work: occupancy maps, A* planning, robot footprints, and chase-camera math. Read first. |
| `occupancy-map` | Generate Robot Operating System (ROS)-compatible occupancy maps from USD warehouses. |
| `isaac-sim-robot-navigation` | Runtime navigation in custom scripts, including reinforcement-learning policies and large-stage memory management. |
| `mobility-gen` | Two-phase synthetic-data generation for mobile robots: record trajectories, then replay and render sensors. |

### Manipulation

| Skill | What it does |
| --- | --- |
| `manipulation-ik` | Differential inverse kinematics, grasp frames, and hybrid inverse-kinematics with joint-space control. |

### Sensors and perception

| Skill | What it does |
| --- | --- |
| `isaac-sim-sensor` | Replicator sensor suite (RGB, depth, segmentation, LiDAR, Inertial Measurement Unit (IMU), contact) plus the vendor LiDAR and radar catalog. |
| `isaac-camera` | Camera setup, render products, intrinsics, annotators, and lens distortion. |
| `place-camera-aim-at` | Place cameras ringing a single target object so each has an unoccluded view of it, using the circular placement solver in the Real-Time Ray Tracing (RTX) sensor placement extension. |
| `place-camera-max-coverage` | Lay out infrastructure cameras across a floor area until a target coverage ratio is met, using the coverage solver in the Real-Time Ray Tracing (RTX) sensor placement extension. |
| `calibrate-metropolis-camera` | Extract per-camera intrinsics, extrinsics, homography, and field-of-view polygons for already-placed cameras into a calibration file, together with an orthographic top-view reference image. |

### Synthetic data generation

| Skill | What it does |
| --- | --- |
| `actor-sdg-sweep-config` | Generate deterministic, schema-validated Actor SDG configuration variants and optionally preview or run them as a sequential batch. |
| `data-collection-sim` | Static-scene Replicator synthetic-data generation with the standard writers. |
| `action-and-event-data-generation` | Entry point for the Action and Event Data Generation reference application: the extension stack, launcher, configuration version rules, stage ordering, and routing to each focused sub-skill. |
| `vlm-scene-captioning` | Generate image-caption pairs and scene graphs for vision-language model (VLM) training with the Isaac Sim Replicator Caption (IRC) extension — standalone, through the `CaptionAPI` Python interface, or as a per-frame writer in an actor or object synthetic-data run. |
| `behavior-tree-generation` | Turn a natural-language scenario into behavior-tree output with the large language model (LLM)-driven `omni.ai.behavior_tree_gen` planner, from the user interface or the scripted application programming interface (API). |
| `generate-incident-config` | Author and validate the Isaac Sim Replicator Incident (IRI) event configuration file that defines topple, fire, and spill incidents, their target items, and their triggers. |
| `run-incident-events` | Tag scene items and drive IRI incidents on a loaded stage through the `isaacsim.replicator.incident.core` Python application programming interface (API), then record the incident report. |
| `object-bin-packing` | Densely pack boxes, parcels, and cartons into a bin, pallet, or container and render the result, using the `bin_pack` harmonizer of Isaac Sim Replicator Object (IRO). Places items gravity-stable so none float, and supports partially loaded bins. |

### Rendering and lighting

| Skill | What it does |
| --- | --- |
| `actor-sdg-generate-lighting-variations` | Generate deterministic USD lighting override sublayers for Actor SDG without changing the base stage. |
| `isaac-sim-rendering` | Headless production rendering: Replicator capture, ray-traced versus path-traced modes, tone mapping, and lighting recipes. |
| `isaac-sim-headless-deployment` | Headless `--no-window` usage: launch modes, CLI flags, and the `SimulationApp` batch pattern. |

### USD pipeline

| Skill | What it does |
| --- | --- |
| `spatial-reasoning` | Transform math: meters-per-unit conversion, bounding boxes, placement ordering, look-at, and collision-free grids. |
| `usd-pipeline` | Asset discovery, measurement, placeholder-to-asset placement, and headless render compatibility. |
| `usd-composition-architecture` | NVIDIA’s layered USD pattern (root plus physics plus appearance payloads) and load-time optimization. |

### ROS 2 integration

| Skill | What it does |
| --- | --- |
| `isaac-sim-ros-workspaces` | Clone, configure, and build IsaacSim-ros_workspaces with native ROS, Docker, custom interfaces, or Pixi. |
| `isaac-sim-ros2-bridge` | OmniGraph ROS 2 nodes, Nav2 integration, and multi-robot namespacing. |

## Configure Your Environment

Setup has two parts: make the skills visible to your agent, and define the environment-variable contract the skills rely on.

### Step 1: Locate the skills and expose them to your agent

The skills ship with every install. Their location depends on your workflow:

| Workflow | Skills location |
| --- | --- |
| Source build | `<repo>/skills/` (and mirrored into the build output at `$ISAAC_SIM_DIR/skills`). |
| Pip package | `<isaacsim package>/skills/`. Find the package directory with `pip show isaacsim`. |
| Binary package | `$ISAAC_SIM_DIR/skills/` under the install root. |

Every install also bundles the `AGENTS.md` and `CLAUDE.md` pointer guides next to `skills/` (at the repository root, the install root, or the `isaacsim` package directory). These guides instruct an agent to read the `SKILL.md` files under `skills/`.

Expose the skills to your agent in one of the following ways:

- **Source build** — Open the repository as your agent’s workspace root. The pointer files (`AGENTS.md`, `CLAUDE.md`, and `.cursor/rules/agent_skills.mdc`) load the skills automatically.
- **Pip or binary install** — Open the directory that holds `skills/`, `AGENTS.md`, and `CLAUDE.md` as your agent’s workspace root: Cursor and Codex CLI read `AGENTS.md`, and Claude Code reads `CLAUDE.md`. Alternatively, copy or symlink `skills/` into your own project, link it into your agent’s skills directory (for example `~/.claude/skills/`), or instruct the agent to read the `SKILL.md` files under that path.

**Note**

Published packages include the public skill directories, the `SKILLS.md` index, and the public `AGENTS.md` and `CLAUDE.md` guides. The Cursor rules under `.cursor/rules/` are not bundled, but `AGENTS.md` is sufficient for Cursor. Dev-only skills under `skills/_internal` are not packaged.

### Step 2: Set the environment-variable contract

Skills reference these shell variables instead of hardcoding paths. Set them in your agent configuration or your shell profile so the skills resolve to your install:

| Variable | Purpose | Example |
| --- | --- | --- |
| `ISAAC_SIM_DIR` | Isaac Sim install root or built repository path. | The build output directory (source) or the install root (pip or binary). |
| `ISAAC_LAB_DIR` | Isaac Lab checkout, when present. | `$ISAAC_SIM_DIR/IsaacLab` |
| `WORKSPACE_DIR` | Per-agent outputs, scratch, and caches. | A project-local path or `~/.cache/isaacsim`. |
| `CIP_ROOT` (Windows) | Content-pipeline install, when used. | `C:\_Data` |

**Note**

Several skills, including `isaac-sim-remote`, drive a running Isaac Sim over the `isaacsim.code_editor.python_server` socket on port `8226`. Enable that extension before using those skills. See [Python Server (Remote Code Execution)](Development_Tools.md).

## Workflows

The skills are the same across all three workflows. What differs is where the bundled `skills/` directory lives, where `ISAAC_SIM_DIR` points, and how you launch Isaac Sim.

|  | Source build | Pip package | Binary package |
| --- | --- | --- | --- |
| Skills location | `<repo>/skills` | `<isaacsim package>/skills` | `$ISAAC_SIM_DIR/skills` |
| `ISAAC_SIM_DIR` | Platform-specific build output directory | Pip install location | Install root |
| Launch and Python | Bundled Python launcher or `python_server` | `isaacsim` entry point or venv `python` | Bundled app or Python launcher |

### Build from source

Use this workflow when you develop Isaac Sim itself or need the repo-native skills.

1. Clone the repository. From its root directory, build it and set `ISAAC_SIM_DIR` to the build output directory.

   **Linux**

   ```bash
   ./build.sh
   export ISAAC_SIM_DIR="$PWD/_build/linux-x86_64/release"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   build.bat
   set "ISAAC_SIM_DIR=%CD%\_build\windows-x86_64\release"
   ```

2. Open the repository in your agent. All skills load, including the repo-native `profile-isaac-sim` and `validation-diff-gifs` skills, which depend on the in-repo benchmark and validation tooling.

3. From the build output directory, use the bundled Python launcher. Replace the example path with your script.

   **Linux**

   ```bash
   ./python.sh path/to/script.py
   ```

   **Windows (Command Prompt)**

   ```winbatch
   .\python.bat path\to\script.py
   ```

   You can also drive a running instance over the [Python server](Development_Tools.md).

### Pip package

Use this workflow when you install Isaac Sim as Python packages into a virtual environment.

1. Install the packages as described in [Install Isaac Sim using PIP](Installation.md), for example `pip install "isaacsim[all,extscache]==6.3.0.0" --extra-index-url https://pypi.nvidia.com`. The `isaacsim` package bundles the `skills/` directory.
2. Set `ISAAC_SIM_DIR` to the pip install location. Query it with `pip show isaacsim`. The skills are at `$ISAAC_SIM_DIR/skills`.
3. Expose the bundled skills to your agent as described in [Configure Your Environment](Development_Tools.md).
4. Run scripts with the virtual environment’s `python`, or launch experiences with the `isaacsim` entry point. The robotics-sim skills apply directly; the repo-native profiling and validation skills are limited because they expect the source tree.

### Binary package

Use this workflow when you install the prepackaged binary build.

1. Download and install the binary as described in [Download Isaac Sim](Installation.md) and [Workstation Installation](Installation.md). The binary bundles the `skills/` directory at the install root.

2. Set `ISAAC_SIM_DIR` to the install root (for example, `~/isaacsim`). The skills are at `$ISAAC_SIM_DIR/skills`.

3. Expose the bundled skills to your agent as described in [Configure Your Environment](Development_Tools.md).

4. From the installation directory, use the bundled app or Python launcher. Replace the example path with your script.

   **Linux**

   To open the app, run the following command.

   ```bash
   ./isaac-sim.sh
   ```

   To run a script, use the Python launcher.

   ```bash
   ./python.sh path/to/script.py
   ```

   **Windows (Command Prompt)**

   To open the app, run the following command.

   ```winbatch
   .\isaac-sim.bat
   ```

   To run a script, use the Python launcher.

   ```winbatch
   .\python.bat path\to\script.py
   ```

   The robotics-sim skills apply directly. The repo-native profiling and validation skills expect the source tree.

## Security

Skills such as `isaac-sim-remote` execute arbitrary Python inside the running Kit process, which has full filesystem and network access. The agent’s tool allow-list shapes only the agent’s own file tools; it does not contain the Python that runs in-process.

- Run a skill-driven agent only in an environment you would trust the agent to act in. An operating-system sandbox (restricted filesystem and network egress) around the Isaac Sim process is the real security boundary.
- Keep the `isaacsim.code_editor.python_server` `host` setting bound to `127.0.0.1`. Binding it to `0.0.0.0` lets any machine on the network execute arbitrary Python in your session. See [Python Server (Remote Code Execution)](Development_Tools.md).

## See Also

- [Python Server (Remote Code Execution)](Development_Tools.md) — the socket many skills use to drive a running instance.
- [Isaac Sim MCP Server](Development_Tools.md) — Model Context Protocol server that gives AI assistants semantic search over Isaac Sim knowledge.
- [Install Isaac Sim using PIP](Installation.md) — install Isaac Sim as Python packages.
- [Workstation Installation](Installation.md) — install the binary build on a workstation.

---

<!-- page: development_tools/carb_settings | Modify Carb Settings -->

# Modify Carb Settings

Developer Reference

[Carbonite (carb)](Glossary.md) settings are used to configure default behaviors of Omniverse and Isaac Sim. They can control a wide ranges of features, such as window properties, ROS versions, browser folders, and more. You may wish to change these settings to suit your needs. Here we show the four ways to change the Carb settings in Isaac Sim.

For this tutorial, we will set a parameter inside extension `isaacsim.code_editor.python_server` named `keepalive_interval` to the value `5`. Replace these with your actual extension name, setting parameter, and value when you are working with your project.

## Script Editor Snippet

You can temporarily and quickly change the Carb settings in the [Script Editor](https://docs.omniverse.nvidia.com/extensions/latest/ext_script-editor.html). This is useful for testing and debugging, and can be done while Isaac Sim is open. The changes made this way will not be saved after you close the application, and relaunching the simulator will reset the settings.

```python
import carb.settings
import omni.kit

## Set Carb Setting
settings = carb.settings.get_settings()
settings.set("/exts/isaacsim.code_editor.python_server/keepalive_interval", 5)

## Restart Extension to Apply Changes
extension_manager = omni.kit.app.get_app().get_extension_manager()
extension_manager.set_extension_enabled_immediate("isaacsim.code_editor.python_server", False)
extension_manager.set_extension_enabled_immediate("isaacsim.code_editor.python_server", True)
```

## Command-Line Argument

You can launch Isaac Sim with a command-line argument to change the Carb settings. The changes made this way will not be saved after you close the application, and relaunching the simulator without the arguments will reset the settings.

At the root of your Isaac Sim installation, run the following command:

**Linux**

```bash
./isaac-sim.sh --/exts/isaacsim.code_editor.python_server/keepalive_interval=5
```

**Windows**

```bash
.\isaac-sim.bat --/exts/isaacsim.code_editor.python_server/keepalive_interval=5
```

## Edit .toml File

For more permanent changes, you can edit the extension’s *.toml* file. The changes made this way will persist after you close the application.

1. Navigate to the extension’s folder. For example, if you are changing the settings for the `isaacsim.code_editor.python_server` extension, navigate to `<isaac-sim-root_dir>/exts/isaacsim.code_editor.python_server/config`.

2. Open the *.toml* file with a text editor, and add the following line to the file:

   ```c++
   [settings]
   exts."isaacsim.code_editor.python_server".keepalive_interval = 5
   ```

3. Launch Isaac Sim to see the changes.

## Customize .kit File

If you have multiple settings in multiple extensions that you want to change, you can edit the *.kit* file for your application. The changes made this way will persist after you close the application.

1. From the root of your Isaac Sim installation, navigate to *<isaac-sim-root_dir>/apps/*. Locate the Kit experience app file you are using in this folder. By default, it is the *isaacsim.exp.full.kit*.

2. Open the app file and add the following line to the file:

   ```c++
   [settings]
   exts."isaacsim.code_editor.python_server".keepalive_interval = 5
   ```

3. Launch Isaac Sim to see the changes.
