# Templates

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Templates
- CLI extension templates
- Advanced Extension Template Generator from VS Code

<!-- page: utilities/templates_index | Templates -->

# Templates

Developer Reference

We have many templates and template generator tools to help you get started with your projects.

- To scaffold a new extension from the terminal, use the [CLI Extension Templates](Templates.md). These cover Python, UI (with scene management and Examples Browser), C++, and OmniGraph extensions.
- For extension using any combinations of C++, Python, OmniGraph, GUI elements, and more, refer to the [Advanced Extension Template Generator from VS Code](Templates.md).

- [CLI extension templates](Templates.md)
- [Advanced Extension Template Generator from VS Code](Templates.md)

These are all for Extension-based projects. For standalone projects, simply browse through our Standalone Examples folder (`PATH_TO_ISAAC_SIM/standalone_examples`), and use them as a starting point.

---

<!-- page: utilities/cli_extension_templates | CLI extension templates -->

# CLI extension templates

Developer Reference

The command-line interface (CLI) extension templates allow you to scaffold new Isaac Sim extensions from the terminal. Four templates cover the most common extension patterns:

- **Python extension** — Minimal Python-only extension with `extension.py`, docs, and test scaffolding.
- **UI extension** — Python extension with **Examples Browser** integration, **Load World**/**Reset** controls, physics callbacks, and custom UI using the experimental `BaseSample` and `BaseSampleUITemplate` classes.
- **C++ extension** — Extension with a Carbonite C++ plugin, pybind11 Python bindings, and a Python wrapper.
- **OmniGraph extension** — Extension with C++ and Python OmniGraph Node (OGN) definitions, a Carbonite plugin, pybind11 bindings, and OGN build integration.

The generator places all extensions in `source/extensions/`, and the build system discovers them automatically — no manual registration required.

## Prerequisites

The template generator runs from the Isaac Sim source tree. If you have not already cloned the open-source repository, do so first:

```bash
git clone -b main https://github.com/isaac-sim/IsaacSim.git isaacsim
cd isaacsim
```

Run the remaining commands from the repository root (the directory that contains the repository and build scripts and the `templates/` directory).

The first build prompts you to accept the [NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/), [Product-Specific Terms for NVIDIA AI Products](https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/), and [NVIDIA Isaac Sim Asset License](Licenses.md). After acceptance, a marker file `.eula_accepted` is written to the repository root and the prompt does not appear again. The template generator has its own EULA prompt that writes `.omniverse_eula_accepted.txt`. Both files must exist for a fully non-interactive workflow. See [Non-interactive usage (CI)](Templates.md) below for how to pre-accept the EULA in non-interactive (CI) environments.

For the full list of platform requirements (OS, GPU, driver, build tools), see the project [README](https://github.com/isaac-sim/IsaacSim#prerequisites-and-environment-setup).

## Getting started

To create a new extension:

**Linux**

```bash
./repo.sh template new
```

**Windows**

```bat
.\repo.bat template new
```

Follow the interactive prompts to select a template and configure your extension name, title, and other variables.

## Available templates

### Python extension

A minimal Python-only extension. Use this when you need a lightweight extension without UI, scene management, or C++ code.

Generated structure:

```text
source/extensions/isaacsim.my.extension/
├── config/extension.toml
├── data/icon.png, preview.png
├── docs/Overview.md, CHANGELOG.md
├── isaacsim/my/extension/
│   ├── __init__.py
│   ├── extension.py
│   └── tests/__init__.py, test_extension.py
└── premake5.lua
```

**Key files to modify:**

- `extension.py` — Add your startup/shutdown logic in `on_startup()` and `on_shutdown()`.

### UI extension

A Python extension with full UI and scene management. This template provides:

- **Examples Browser integration** — Your extension appears under your chosen category in **Window > Browsers > Robotics Examples**.
- **Load/Reset world controls** — Pre-built **Load World** and **Reset** buttons that manage the simulation lifecycle.
- **Physics callbacks** — A `scenario.py` with `on_physics_step()` called every simulation step via `SimulationManager`.
- **Custom UI** — A `ui.py` with an **Actions** frame where you add your own buttons and controls using `btn_builder` and other `UIElementWrapper` utilities.

The template uses the experimental APIs:

- `isaacsim.examples.base.base_sample_experimental.BaseSample` for scene lifecycle
- `isaacsim.examples.base.base_sample_extension_experimental.BaseSampleUITemplate` for UI
- `isaacsim.core.simulation_manager.SimulationManager` for physics callbacks
- `isaacsim.core.experimental.utils` for stage and app utilities

Generated structure:

```text
source/extensions/isaacsim.my.example/
├── config/extension.toml
├── data/icon.png, preview.png
├── docs/Overview.md, CHANGELOG.md
├── isaacsim/my/example/
│   ├── __init__.py
│   ├── extension.py   ← Examples Browser registration
│   ├── scenario.py    ← BaseSample with physics callbacks
│   ├── ui.py          ← BaseSampleUITemplate with custom controls
│   └── tests/__init__.py, test_extension.py
└── premake5.lua
```

**Key files to modify:**

- `scenario.py` — Add your simulation assets in `setup_scene()` and logic in `on_physics_step()`.
- `ui.py` — Add custom buttons and controls in `build_extra_frames()`.

### C++ extension

An extension with a Carbonite C++ plugin and pybind11 Python bindings. The plugin implements a Carbonite interface (`IExample`) and the bindings expose `acquire_example_interface()` / `release_example_interface()` to Python. The Python `extension.py` acquires the interface on startup, which triggers the Carbonite plugin to load.

Generated structure:

```text
source/extensions/isaacsim.my.extension/
├── config/extension.toml
├── data/icon.png, preview.png
├── docs/api.rst, Overview.md, CHANGELOG.md
├── include/isaacsim/my/extension/IExample.h       ← Carbonite interface
├── plugins/isaacsim.my.extension/ExamplePlugin.cpp ← Plugin implementation
├── bindings/isaacsim.my.extension/Bindings.cpp     ← pybind11 bindings
├── python/
│   ├── __init__.py
│   ├── impl/__init__.py, extension.py
│   └── tests/__init__.py, test_extension.py
└── premake5.lua
```

The `binding_module` variable controls the pybind11 module name (e.g., `my_extension` produces `_my_extension.so`).

**Key files to modify:**

- `IExample.hpp` — Define your Carbonite interface methods.
- `ExamplePlugin.cpp` — Implement the interface.
- `Bindings.cpp` — Expose additional methods to Python via pybind11.
- `extension.py` — The interface is already acquired on startup; add your Python-side logic.

### OmniGraph extension

An extension with both C++ and Python OmniGraph node definitions, a Carbonite plugin for C++ node registration, pybind11 bindings, and full OGN build integration.

The C++ nodes are defined by `.ogn` + `.cpp` pairs in `nodes/`. The Python nodes are defined by `.ogn` + `.py` pairs in `python/nodes/`. The OGN build system auto-generates database classes and test scaffolding for both.

The Carbonite plugin implements `INITIALIZE_OGN_NODES()` / `RELEASE_OGN_NODES()` in `carbOnPluginStartup()` / `carbOnPluginShutdown()`. The pybind11 bindings expose `acquire_example_nodes_interface()` which `extension.py` calls on startup — this triggers the plugin to load and register the C++ OGN nodes.

Generated structure:

```text
source/extensions/isaacsim.my.nodes/
├── config/extension.toml
├── data/icon.png, preview.png
├── docs/api.rst, Overview.md, CHANGELOG.md
├── include/isaacsim/my/nodes/IExampleNodes.h          ← Carbonite interface
├── nodes/
│   ├── OgnExampleCpp.ogn, OgnExampleCpp.cpp           ← C++ OGN node
│   ├── config/CategoryDefinition.json
│   └── icons/isaac-sim.svg
├── plugins/isaacsim.my.nodes/PluginInterface.cpp       ← Plugin with OGN macros
├── bindings/isaacsim.my.nodes/Bindings.cpp             ← pybind11 bindings
├── python/
│   ├── __init__.py
│   ├── impl/__init__.py, extension.py
│   ├── nodes/
│   │   ├── OgnExamplePython.ogn, OgnExamplePython.py   ← Python OGN node
│   │   ├── config/CategoryDefinition.json
│   │   └── icons/isaac-sim.svg
│   └── tests/__init__.py, test_extension.py
└── premake5.lua
```

Unlike the C++ template, the OGN template does not use a separate `binding_module` variable. The OGN build system automatically derives the bindings module name from the extension name (e.g., `isaacsim.my.nodes` → `_isaacsim_my_nodes`).

**Key files to modify:**

- `.ogn` files — Define node inputs, outputs, and metadata (JSON format).
- `OgnExampleCpp.cpp` — Implement the `compute()` method for the C++ node.
- `OgnExamplePython.py` — Implement the `compute()` method for the Python node.
- To add more nodes, create new `.ogn` + `.cpp`/`.py` pairs in the appropriate `nodes/` directory.

## Tutorial: Creating and testing an extension

This tutorial walks through creating a Python extension, building it, and verifying it works.

### Step 1: Generate the extension

Run the template generator:

**Linux**

```bash
./repo.sh template new
```

**Windows**

```bat
.\repo.bat template new
```

Select the **Python extension** template and enter values when prompted:

- Extension name: `isaacsim.my.hello`
- Title: `Hello World`
- Version: `0.1.0`
- Description: `A hello world extension.`
- Category: `Examples`

You should see:

```text
Extension 'isaacsim.my.hello' created successfully in
source/extensions/isaacsim.my.hello
```

### Step 2: Build

Rebuild the project so the new extension is included:

**Linux**

```bash
./build.sh
```

**Windows**

```bat
.\build.bat
```

The build system discovers the extension automatically — no manual registration required. A successful build ends with a summary similar to:

```text
BUILD (release) SUCCEEDED (Took NN.NN seconds)
```

After the build, find the staged extension in `_build/linux-x86_64/release/exts/isaacsim.my.hello/` on Linux or `_build\windows-x86_64\release\exts\isaacsim.my.hello\` on Windows.

If the build fails, rerun the build with verbose output and inspect the first error message. Subsequent errors are usually consequences of the first.

**Linux**

```bash
./build.sh -v
```

**Windows**

```bat
.\build.bat -v
```

### Step 3: Run the startup test

Every generated extension includes a startup test. From the repository root, run the generated wrapper for your platform:

**Linux**

```bash
./_build/linux-x86_64/release/tests/tests-isaacsim.my.hello.sh
```

**Windows**

```bat
.\_build\windows-x86_64\release\tests\tests-isaacsim.my.hello.bat
```

This runs two test suites:

- A **startup test** that loads Kit with the extension enabled and verifies it starts and shuts down cleanly.
- The **unit tests** in `isaacsim/my/hello/tests/test_extension.py`.

A successful run ends with the standard `unittest` summary lines:

```text
Ran N tests in N.NNs

OK
```

If a test fails, the failing test name and traceback are printed above the summary. Kit log files written during the run can be found under `~/.nvidia-omniverse/logs/` for deeper inspection.

### Step 4: Verify in Isaac Sim

Launch Isaac Sim with your extension enabled:

**Linux**

```bash
./_build/linux-x86_64/release/isaac-sim.sh --enable isaacsim.my.hello
```

**Windows**

```bat
.\_build\windows-x86_64\release\isaac-sim.bat --enable isaacsim.my.hello
```

**Extension Manager check**

Open the **Extensions Manager** (**Window > Extensions**) and search for `isaacsim.my.hello`. The extension should appear in the list with its status toggle set to **enabled** (green) and the title and description from your `extension.toml`.

**Script Editor check**

From **Window > Script Editor**, run:

```python
import omni.kit.app
ext_mgr = omni.kit.app.get_app().get_extension_manager()
print(ext_mgr.is_extension_enabled("isaacsim.my.hello"))
# Expected: True
```

### Step 5: Customize

Open `source/extensions/isaacsim.my.hello/isaacsim/my/hello/extension.py` and modify the `on_startup` and `on_shutdown` methods to add your custom logic. Rebuild and re-test.

### Verifying UI, C++, and OmniGraph extensions

The verification flow is the same for every template (build → run startup test → launch and check in the **Extensions Manager**); the additional checks below confirm the template-specific surfaces.

**UI extension**

After enabling the extension, open **Window > Browsers > Robotics Examples**. Your extension should appear under the category you selected at generation time (e.g., `Examples`). Selecting it opens a panel with **Load World** and **Reset** buttons:

- Click **Load World** — the simulation should load the default scene defined in `scenario.py::setup_scene()` (a grid ground plane referenced from `Isaac/Environments/Grid/default_environment.usd`) and physics callbacks become active.
- Click **Reset** — the world should return to its initial state and physics callbacks stop.

Replace the body of `setup_scene()` and `on_physics_step()` to drive your own simulation.

**C++ extension**

Verify the bindings work after building:

**Linux**

```bash
./_build/linux-x86_64/release/tests/tests-isaacsim.my.extension.sh
```

**Windows**

```bat
.\_build\windows-x86_64\release\tests\tests-isaacsim.my.extension.bat
```

The unit tests import the bindings module and call the `greet()` method on the Carbonite interface. You can repeat the check interactively from the **Script Editor** (substituting your own `extension_name` and `binding_module`):

```python
from isaacsim.my.extension.bindings._my_extension import acquire_example_interface
iface = acquire_example_interface()
print(iface.greet())
# Expected: a non-empty greeting string
```

**OmniGraph extension**

Verify both C++ and Python nodes are registered:

**Linux**

```bash
./_build/linux-x86_64/release/tests/tests-isaacsim.my.nodes.sh
```

**Windows**

```bat
.\_build\windows-x86_64\release\tests\tests-isaacsim.my.nodes.bat
```

The unit tests check that both node types appear in `og.get_registered_nodes()` and that their `compute()` methods produce correct results.

You can also verify OGN nodes interactively via the **Script Editor**:

```python
import omni.graph.core as og
nodes = og.get_registered_nodes()
print([n for n in nodes if "my.nodes" in n])
# Expected: ['isaacsim.my.nodes.ExampleCpp', 'isaacsim.my.nodes.ExamplePython']
```

To exercise the nodes graphically, open **Window > Graph Editors > Action Graph**, create a new graph, and search the node palette for `ExampleCpp` / `ExamplePython`. Both should appear under the category named after the first segment of your extension name (e.g., `isaacsim`), as defined in the generated `CategoryDefinition.json` files.

## Non-interactive usage (CI)

For Continuous Integration (CI) automation, the full pipeline is:

1. **Record license acceptance.** Review the [build license terms](Templates.md) and the separate template generator terms before running a non-interactive job. If you accept both, create both marker files during CI setup to prevent the prompts from blocking the job.

   **Linux**

   ```bash
   touch .eula_accepted
   touch .omniverse_eula_accepted.txt
   ```

   **Windows (Command Prompt)**

   ```bat
   type nul > .eula_accepted
   type nul > .omniverse_eula_accepted.txt
   ```
   - `.eula_accepted` is checked by the build script.
   - `.omniverse_eula_accepted.txt` is checked by the template generator during creation and replay.

   Both are empty files that persist across builds, so creating them once at the start of the job is sufficient.

   **Note**

   If only `.eula_accepted` is present, the build can run. Template replay fails with an unhandled exception in the EULA prompt because the playback frontend cannot answer interactive prompts.

2. **Generate a playback file once, interactively.** This step records the template selection and variable values into a TOML file:

   **Linux**

   ```bash
   ./repo.sh template new --generate-playback my_extension.toml
   ```

   **Windows**

   ```bat
   .\repo.bat template new --generate-playback my_extension.toml
   ```

3. **Replay non-interactively in CI.** The replay command consumes the playback file and produces the extension without prompting:

   **Linux**

   ```bash
   ./repo.sh template replay my_extension.toml
   ```

   **Windows (Command Prompt)**

   ```bat
   call .\repo.bat template replay my_extension.toml
   ```

4. **Build and run the startup tests.** Replace `isaacsim.my.hello` with your extension name:

   **Linux**

   ```bash
   ./build.sh
   ./_build/linux-x86_64/release/tests/tests-isaacsim.my.hello.sh
   ```

   **Windows (Command Prompt)**

   ```bat
   call .\build.bat
   call .\_build\windows-x86_64\release\tests\tests-isaacsim.my.hello.bat
   ```

Playback files use TOML (Tom’s Obvious, Minimal Language) format to specify the template and variable values. The section header names the template (one of `isaacsim-python-extension`, `isaacsim-ui-extension`, `isaacsim-cpp-extension`, `isaacsim-omnigraph-extension`):

```toml
[isaacsim-python-extension]
extension_name = "isaacsim.sensors.lidar"
title = "Lidar Sensor"
version = "0.1.0"
description = "Provides lidar sensor simulation."
category = "Sensors"
```

The `templates/tests/` directory contains pre-defined playback files (`test_python_extension.toml`, `test_ui_extension.toml`, `test_cpp_extension.toml`, `test_omnigraph_extension.toml`) used for CI build verification — copy one as a starting point when wiring up your own pipeline.

## Template variables

All templates share a common set of variables:

| Variable | Source | Description |
| --- | --- | --- |
| `extension_name` | User input | Dotted extension name (e.g., `isaacsim.sensors.lidar`) |
| `title` | User input | Human-readable title |
| `version` | User input | Semantic version (e.g., `0.1.0`) |
| `description` | User input | Short description of the extension |
| `category` | User input | Extension category (e.g., `Simulation`, `Sensors`) |
| `binding_module` | User input (C++ only) | pybind11 module name (e.g., `my_extension` → `_my_extension.so`) |
| `python_module` | Auto-derived | Same as `extension_name` |
| `python_module_path` | Auto-derived | Dots replaced with slashes (e.g., `isaacsim/sensors/lidar`) |
| `python_module_toplevel` | Auto-derived | First segment of `extension_name` (e.g., `isaacsim`) |
| `current_date` | Auto-generated | Today’s date |

**Note**

The OmniGraph template does not use `binding_module`. The OGN build system automatically derives the pybind11 module name from `extension_name`.

## Build and verification checklist

After generating an extension, always:

1. Build the project.

   **Linux**

   ```bash
   ./build.sh
   ```

   **Windows**

   ```bat
   .\build.bat
   ```

2. Run the generated startup test for your platform as shown in [Non-interactive usage (CI)](Templates.md).

For C++ and OmniGraph templates, the build compiles the Carbonite plugin and pybind11 bindings. If the build fails, check that the `premake5.lua` include paths match your extension’s directory layout.

## Troubleshooting

****Extension not loading at runtime****

Check that the extension name in `config/extension.toml` matches the directory name under `source/extensions/`. Verify the extension is enabled with `--enable <extension_name>` on the command line or through the **Extensions Manager**.

****C++ plugin not loading****

Ensure the `[[native.plugin]]` section in `extension.toml` includes `path = "bin/*.plugin"`. Without this, Kit cannot find the `.so` plugin file in the extension’s `bin/` directory.

****C++ OGN nodes not registering****

The Carbonite plugin must be started for `INITIALIZE_OGN_NODES()` to run. This happens when `acquire_example_nodes_interface()` is called from the pybind11 bindings in `extension.py`. If the C++ nodes don’t appear in `og.get_registered_nodes()`, verify that:

- `Bindings.cpp` has a `defineInterfaceClass<IExampleNodes>` call
- `extension.py` imports and calls `acquire_example_nodes_interface()` in `on_startup()`
- `PluginInterface.cpp` does **not** have `CARB_PLUGIN_IMPL_DEPS` (this can prevent the plugin from loading)

****Build errors with OmniGraph nodes****

Verify that `.ogn` files are valid JSON and that each C++ `.ogn` has a matching `.cpp` file with the `REGISTER_OGN_NODE()` macro. Python `.ogn` files need `"language": "Python"` and a matching `.py` file with a `compute()` method.

****Stubgen failure during build****

The stubgen step may fail with `generic_type: type "X" is already registered` errors. This is a known issue with the pybind11 stub generator when multiple extensions share type names. The build itself succeeds — only the `.pyi` stub generation fails, which does not affect runtime.

****Template replay fails with “This should not be encountered”****

This means `.omniverse_eula_accepted.txt` is missing from the repository root. The template generator’s playback frontend cannot answer the EULA prompt interactively, so it raises an exception in its `select()` method. Fix by creating the file:

```bash
touch .omniverse_eula_accepted.txt
```

This is a separate file from `.eula_accepted` (which the build script checks). Both must exist for fully non-interactive CI pipelines.

---

<!-- page: utilities/vscode_extension_template_generator | Advanced Extension Template Generator from VS Code -->

# Advanced Extension Template Generator from VS Code

Developer Reference

The [Isaac Sim VS Code Edition](https://marketplace.visualstudio.com/items?itemName=NVIDIA.isaacsim-vscode-edition) is a Visual Studio Code extension that provides development support for NVIDIA Omniverse in general and Isaac Sim in particular. One of its features is the generation of advanced extension templates.

**Isaac Sim VS Code Edition’s Extension template generator wizard**

Extension templates can be generated in the following forms:

- Ready-to-use extensions (**Python**)
- Extensions requiring a Kit-based build system (**C++** and/or **Python**)

The following table list the extension components that can be generated by the template as well as their availability according to the programming language to be used.

| Component | Python | C++ | Description |
| --- | --- | --- | --- |
| Extension | yes | yes | Define an extension class that derives from `omni.ext.IExt` |
| API | yes | yes | Define/expose codebase Application Programming Interface (API) |
| OmniGraph | yes | yes | Create nodes using the OmniGraph framework for visual scripting |
| Pybind | no | yes | Reflect C++ code using `pybind11` so that it can be called from Python |
| UI | yes | no | Create Graphical User Interfaces (GUI) using Omniverse UI framework |
| Tests | yes | yes | Create test cases for the extension |

## Ready-To-Use Extensions

A ready-to-use extension (**Python**), as the name suggests, is an extension that can be used as-is once created without the need for any extra configuration or build system.

The subsequent subsections describe how to generate and run this type of extensions.

### Creating the Extension

**Note**

The folder containing the extension to be created had to be listed in the Isaac Sim extension search path in order to be discoverable.

If this is not the case, you can use the Isaac Sim’s Extensions Manager (*Window > Extensions* menu) to add it. Click on the hamburger icon in the Extensions Manager, and then *Settings* in the sub-menu, to add the path to the folder containing your extensions.

**Hint**

For convenience, the `extsUser` folder at the root of the Isaac Sim installation is listed in the extension search path, so it is recommended to create the extension in that folder.

Open, in the VS Code Editor, the *Isaac Sim VS Code Edition*’s extension template generator wizard (*Templates > Extension*) and fill/check, at least, the following fields:

- **Ext. name**: Given extension name. E.g. `my.custom.extension`.
- **Ext. path**: Folder path that will contain the extension. E.g.: `PATH_TO_ISAAC_SIM/extsUser`.
- Enable the **Ready-to-use extension** checkbox.
- Enable the specific component(s) to generate.

Then, press *Create* to generate the extension. Check that the generated extension exists in the specified path. At this point, the extension is ready to be modified with your own code.

### Running the Extension

Launch Isaac Sim, then search and enable the created extension in the Extension Manager (using the given extension name). Depending on the component(s) created, the following can be expected (without additional modification):

- Extension/API: Simply, the extension is enabled.

- OmniGraph: The node `OgnMyCustomExtensionPy` can be instantiated in an Action Graph (e.g.: through *Create > Visual Scripting > Action Graph*).

- UI: A sample window can be opened when clicking on the *Window > My Custom Extension* menu.

- Tests: The tests can be run from an opened terminal in the root directory of Isaac Sim as follows:

  **Linux**

  ```bash
  ./kit/kit --empty --enable omni.kit.test --/exts/omni.kit.test/runTestsAndQuit=true --/exts/omni.kit.test/testExts/0='my.custom.extension' --ext-folder "extsUser" --no-window --allow-root
  ```

  **Windows**

  ```batch
  .\kit\kit --empty --enable omni.kit.test --/exts/omni.kit.test/runTestsAndQuit=true --/exts/omni.kit.test/testExts/0='my.custom.extension' --ext-folder "extsUser" --no-window --allow-root
  ```

## Extensions Requiring a Kit-based Build System

Extensions (**C++** and/or **Python**) requiring Kit-based build system, as the name suggests, need to be configured as part of a Kit SDK-based application (such as the [Isaac Sim Open-Source Application](https://github.com/isaac-sim/IsaacSim) or the [Omniverse Kit App Template](https://github.com/NVIDIA-Omniverse/kit-app-template)) in order to be compiled.

The subsequent subsections describe how to generate and run this type of extensions.

### Building the Open-Source Application

Get the [Isaac Sim Open-Source Application](https://github.com/isaac-sim/IsaacSim), and setup and build it according to its documentation.

### Creating the Extension

**Hint**

For convenience, the `source/extensions` folder at the root of the Isaac Sim Open-Source Application is configured, in the build system, as a place to search for the extensions’ source code. Therefore, it is recommended to create the extension there. **Create it if the folder doesn’t exist**.

Open, in the VS Code Editor, the *Isaac Sim VS Code Edition*’s extension template generator wizard (*Templates > Extension*) and fill/check, at least, the following fields:

- **Ext. name**: Given extension name. E.g. `my.custom.extension`.
- **Ext. path**: Folder path that will contain the extension source code. E.g.: `PATH_TO_ISAAC_SIM_APPLICATION/source/extensions`.
- Disable the *Ready-to-use extension* checkbox (if it is already enabled).
- Enable the specific component(s) to generate.

Then, press *Create* to generate the extension. Check that the generated extension exists in the specified path.

### Configuring the Build System

Depending on the component(s) created, the following configuration is necessary:

- OmniGraph: Edit the `kit-sdk-deps.packman.xml` file (in the `deps/` or `tools/deps/` folder, according to the application) to include the USD dependency, if it is not already present:

  ```xml
  <import path="...all-deps.packman.xml">
      <!-- JUST ADD THE NEXT LINE -->
      <filter include="usd-${config}"/>
  </import>
  
  <!-- JUST ADD THE NEXT LINE -->
  <!-- use ../ for deps/ folder, or ../../ for tools/deps/ folder -->
  <dependency name="usd-${config}" linkPath="../_build/target-deps/usd/${config}"/>
  ```

- Tests: Edit the `kit-sdk-deps.packman.xml` file (in the `deps/` or `tools/deps/` folder, according to the application) to include the `doctest` dependency, if it is not already present:

  ```xml
  <import path="...all-deps.packman.xml">
      <!-- JUST ADD THE NEXT LINE -->
      <filter include="doctest"/>
  </import>
  
  <!-- JUST ADD THE NEXT LINE -->
  <!-- use ../ for deps/ folder, or ../../ for tools/deps/ folder -->
  <dependency name="doctest" linkPath="../_build/target-deps/doctest">
      <package name="doctest" version="2.4.5+nv1-3" />
  </dependency>
  ```

### Building the Extension

To build the extension, simply run the following command from an opened terminal in the root directory of the Isaac Sim Open-Source Application:

**Linux**

```bash
./build.sh  # or ./repo.sh build
```

**Windows**

```batch
build.bat  :: or .\repo.bat build
```

### Running the Extension

Launch Isaac Sim, then search and enable the created extension in the Extension Manager (using the given extension name). Depending on the component(s) created, the following can be expected (without additional modification):

- Extension/API: Simply, the extension is enabled.

- OmniGraph: The node `OgnMyCustomExtensionPy` (Python) and/or `OgnMyCustomExtensionCpp` (C++) can be instantiated in an Action Graph (e.g.: through *Create > Visual Scripting > Action Graph*).

- Pybind (C++ only): The exposed C++ API via `pybind11` can be called from Python.

  For example, execute the following code in the *Script Editor* (*Window > Script Editor* menu):

  ```python
  import my.custom.extension
  
  interface = my.custom.extension.acquire_extension_interface()
  my.custom.extension.set_default_status("custom status")
  interface.register_object(10)
  my.custom.extension.release_extension_interface()
  ```

- UI (Python only): A sample window can be opened when clicking on the *Window > My Custom Extension* menu.

- Tests: The tests can be run from an opened terminal in the root directory of the Isaac Sim Open-Source Application as follows:

  **Linux**

  ```bash
  ./_build/linux-x86_64/release/tests-my.custom.extension.sh
  ```

  **Windows**

  ```batch
  .\_build\windows-x86_64\release\tests-my.custom.extension.bat
  ```
