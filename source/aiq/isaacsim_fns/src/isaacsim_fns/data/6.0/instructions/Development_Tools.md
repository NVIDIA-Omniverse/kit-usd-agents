# Development Tools

Source: Isaac Sim 6.0.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.0.0/)

- Development Tools
- Visual Studio Code (VS Code)
- Python Server (Remote Code Execution)
- Jupyter Notebook
- Omniverse Script Editor
- Isaac Sim MCP Server
- Modify Carb Settings

<!-- page: development_tools/index | Development Tools -->

# Development Tools

The development tools tutorials series is for intermediate users who wants to create Python and C++ extensions, use Jupyter notebooks, debug Python scripts, and create OmniGraph nodes.

## Tools

## Tutorials

---

<!-- page: development_tools/vscode | Visual Studio Code (VS Code) -->

# Visual Studio Code (VS Code)

## Isaac Sim VS Code Edition

[Isaac Sim VS Code Edition](https://marketplace.visualstudio.com/items?itemName=NVIDIA.isaacsim-vscode-edition) is an extension for Visual Studio Code that provides development support for NVIDIA Omniverse in general and Isaac Sim in particular.

Key Features:

- Execute Python code, in the Python environment of a running application, locally or remotely from VS Code and show the output in the *Isaac Sim VS Code Edition* panel.
- Browse and insert snippets of code related to Isaac Sim, Omniverse Kit and Universal Scene Description (USD).
- Create templates for Omniverse/Isaac Sim extensions and other development approaches.
- Quick access to the most relevant Omniverse/Isaac Sim documentation sources and resources without leaving the editor.

**Install it now to get started**: [Isaac Sim VS Code Edition](https://marketplace.visualstudio.com/items?itemName=NVIDIA.isaacsim-vscode-edition)

## Interactive Scripting

The `isaacsim.code_editor.vscode` extension adds VS Code launcher and menu integration to Isaac Sim. It depends on the `isaacsim.code_editor.python_server` extension which provides the TCP server for remote Python code execution (see [Python Server (Remote Code Execution)](Development_Tools.md) for full protocol details and usage examples).

Both extensions can be enabled or disabled using the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.code_editor.vscode`. Enabling the VS Code extension automatically enables the Python server.

**Note**

This extension requires its Visual Studio Code pair extension: [Isaac Sim VS Code Edition](https://marketplace.visualstudio.com/items?itemName=NVIDIA.isaacsim-vscode-edition) to be installed and enabled, in the VS Code editor, in order to execute Python scripts on a running Isaac Sim instance.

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

## Overview

The `isaacsim.code_editor.python_server` extension provides a TCP socket server that enables remote Python code execution within a running Isaac Sim instance. Any client — VS Code, LLM agents, custom automation scripts — can connect over TCP, send Python source code, and receive structured JSON results.

The extension is automatically loaded as a dependency of `isaacsim.code_editor.vscode`, but it can also be enabled independently for headless or programmatic workflows.

## Enabling the Extension

Enable the extension using the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.code_editor.python_server`.

By default the server listens on `127.0.0.1:8226`. These values can be changed through the Carbonite settings (see [Settings](Development_Tools.md) below).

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
    return json.loads(data.decode())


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
print(result["status"])   # 'error'
print(result["ename"])    # 'ZeroDivisionError'
```

### Command-line (netcat)

For quick testing, use `netcat` or similar tools:

```bash
echo 'print("Hello")' | nc 127.0.0.1 8226
```

## Async Code Support

The server supports top-level `await` expressions. When submitted code contains `await`, the server compiles it as an async coroutine, schedules it on the Kit event loop, and awaits the result before sending the JSON response.

```python
# Top-level await is supported
import asyncio
await asyncio.sleep(0.1)
print("this output is captured")
```

Standard output from `print()` calls inside awaited coroutines is captured and included in the JSON response `output` field, just like synchronous code.

## State Persistence

The server maintains a shared Python globals dictionary across all connections within a session. Variables, imports, and function definitions from one request are available in subsequent requests. This enables incremental workflows such as building a scene step by step:

```python
# Request 1: Create a stage
import isaacsim.core.experimental.utils.stage as stage_utils
await stage_utils.create_new_stage_async(template="empty")

# Request 2: Uses stage_utils from the previous request
stage_utils.define_prim("/World", "Xform")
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

Script Editor is a Python editing environment internal to Omniverse Kit. It can be used to run snippets of Python code to interact with the stage.

1. To open the Script Editor window, go to the Menu Bar and click *Window > Script Editor*.
2. Open multiple tabs by going to the *Tab* Menu in the Script Editor window. All the tabs share the same environment, so libraries that are imported or variables defined in one environment can be accessed and used in other environments.

Refer to [Script Editor](https://docs.omniverse.nvidia.com/extensions/latest/ext_script-editor.html) in the Omniverse docs for more details.

---

<!-- page: development_tools/isaac_sim_mcp | Isaac Sim MCP Server -->

# Isaac Sim MCP Server

The Isaac Sim MCP Server is a Model Context Protocol (MCP) server that gives AI coding assistants deep knowledge of NVIDIA Isaac Sim — extensions, code examples, settings, and developer instructions — via semantic search.

For installation, MCP client setup, deployment options, and troubleshooting, see the [Isaac Sim MCP Server README](https://github.com/NVIDIA-Omniverse/kit-usd-agents/blob/main/source/mcp/isaacsim_mcp/README.md).

For developer documentation — key concepts, integration examples, performance notes, and pointers to the architecture and prompt-design references — see the [Isaac Sim MCP Server docs README](https://github.com/NVIDIA-Omniverse/kit-usd-agents/blob/main/source/mcp/isaacsim_mcp/docs/README.md).

---

<!-- page: development_tools/carb_settings | Modify Carb Settings -->

# Modify Carb Settings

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
