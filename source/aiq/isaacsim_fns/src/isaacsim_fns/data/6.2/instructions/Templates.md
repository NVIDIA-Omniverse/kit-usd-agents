# Templates

Source: Isaac Sim 6.2.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.2.0/)

- Templates
- CLI extension templates
- Extension Template Generator
- Extension Template Generator Explained
- Advanced Extension Template Generator from VS Code

<!-- page: utilities/templates_index | Templates -->

# Templates

Developer Reference

We have many templates and template generator tools to help you get started with your projects.

- To scaffold a new extension from the terminal, use the [CLI Extension Templates](Templates.md). These cover Python, UI (with scene management and Examples Browser), C++, and OmniGraph extensions.
- You can use the Extension Template Generator to create a new extension projects: [Extension Template Generator](Templates.md). These templates are structured to utilize Isaac Sim libraries and built with robotics applications in mind.
- For extension using any combinations of C++, Python, OmniGraph, GUI elements, and more, refer to the [Advanced Extension Template Generator from VS Code](Templates.md).

- [CLI extension templates](Templates.md)
- [Extension Template Generator](Templates.md)
- [Advanced Extension Template Generator from VS Code](Templates.md)

These are all for Extension-based projects. For standalone projects, simply browse through our Standalone Examples folder (`PATH_TO_ISAAC_SIM/standalone_examples`), and use them as a starting point.

---

<!-- page: utilities/cli_extension_templates | CLI extension templates -->

# CLI extension templates

Developer Reference

The command-line interface (CLI) extension templates allow you to scaffold new Isaac Sim extensions from the terminal using `./repo.sh template new`. Four templates cover the most common extension patterns:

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

All commands shown in this guide are run from the repository root (the directory that contains `repo.sh`, `build.sh`, and `templates/`). On Windows, substitute `./repo.sh` with `.\repo.bat` and `./build.sh` with `.\build.bat`.

The first invocation of `./build.sh` prompts you to accept the **NVIDIA Software License Agreement**. After acceptance, a marker file `.eula_accepted` is written to the repository root and the prompt does not appear again. Similarly, `./repo.sh template new` has its own EULA prompt that writes `.omniverse_eula_accepted.txt`. Both files must exist for a fully non-interactive workflow. See [Non-interactive usage (CI)](Templates.md) below for how to pre-accept the EULA in non-interactive (CI) environments.

For the full list of platform requirements (OS, GPU, driver, build tools), see the project [README](https://github.com/isaac-sim/IsaacSim#prerequisites-and-environment-setup).

## Getting started

To create a new extension:

```bash
./repo.sh template new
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

- **Examples Browser integration** — Your extension appears under your chosen category in **Window > Examples Browser**.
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

```bash
./repo.sh template new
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

```bash
./build.sh
```

The build system discovers the extension automatically — no manual registration required. A successful build ends with a summary similar to:

```text
BUILD (release) SUCCEEDED (Took NN.NN seconds)
```

After the build, the extension is staged at:

```text
_build/linux-x86_64/release/exts/isaacsim.my.hello/
```

If the build fails, re-run with `./build.sh -v` for verbose output and inspect the first error message — subsequent errors are usually cascading consequences of the first.

### Step 3: Run the startup test

Every generated extension includes a startup test. Run it from the build directory:

```bash
cd _build/linux-x86_64/release
./tests/tests-isaacsim.my.hello.sh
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

```bash
./_build/linux-x86_64/release/isaac-sim.sh --enable isaacsim.my.hello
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

After enabling the extension, open **Window > Examples Browser**. Your extension should appear under the category you selected at generation time (e.g., `Examples`). Selecting it opens a panel with **Load World** and **Reset** buttons:

- Click **Load World** — the simulation should load the default scene defined in `scenario.py::setup_scene()` (a grid ground plane referenced from `Isaac/Environments/Grid/default_environment.usd`) and physics callbacks become active.
- Click **Reset** — the world should return to its initial state and physics callbacks stop.

Replace the body of `setup_scene()` and `on_physics_step()` to drive your own simulation.

**C++ extension**

Verify the bindings work after building:

```bash
cd _build/linux-x86_64/release
./tests/tests-isaacsim.my.extension.sh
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

```bash
cd _build/linux-x86_64/release
./tests/tests-isaacsim.my.nodes.sh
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

1. **Pre-accept the EULA.** Both `./build.sh` and `./repo.sh template` prompt on first use; in a non-interactive job the prompt blocks execution. Create **both** marker files in your CI setup step:

   ```bash
   touch .eula_accepted
   touch .omniverse_eula_accepted.txt
   ```
   - `.eula_accepted` is checked by `tools/eula_check.sh` (used by `./build.sh`).
   - `.omniverse_eula_accepted.txt` is checked by the template generator (used by `./repo.sh template new` and `./repo.sh template replay`).

   Both are empty files that persist across builds, so creating them once at the start of the job is sufficient.

   **Note**

   If only `.eula_accepted` is present, `./build.sh` will work but `./repo.sh template replay` will fail with an unhandled exception in the EULA prompt because the playback frontend cannot answer interactive prompts.

2. **Generate a playback file once, interactively.** This step records the template selection and variable values into a TOML file:

   ```bash
   ./repo.sh template new --generate-playback my_extension.toml
   ```

3. **Replay non-interactively in CI.** The replay command consumes the playback file and produces the extension without prompting:

   ```bash
   ./repo.sh template replay my_extension.toml
   ```

4. **Build and run the startup tests** as in the tutorial above:

   ```bash
   ./build.sh
   cd _build/linux-x86_64/release
   ./tests/tests-<extension_name>.sh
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

1. **Build** — `./build.sh`
2. **Test** — `cd _build/linux-x86_64/release && ./tests/tests-<extension_name>.sh`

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

This is a separate file from `.eula_accepted` (which is used by `./build.sh`). Both must exist for fully non-interactive CI pipelines.

---

<!-- page: utilities/extension_template_generator | Extension Template Generator -->

# Extension Template Generator

Developer Reference

Deprecated since version 6.0.0: The UI-based Extension Template Generator (`isaacsim.examples.extension`) is deprecated. Use the [CLI Extension Templates](Templates.md) instead, which provide the same scaffolding capabilities with better maintainability, no runtime dependencies, and support for the latest extension conventions.

The Extension Template Generator populated UI-based extensions on your local machine. The available extension templates gave a useful starting point for many Isaac Sim applications and were structured to help you learn how to build a custom UI tool that meets your needs.

## Getting Started

To create and enable a new extension using the Extension Template Generator, follow these steps:

1. Open the extension generator by going to **Utilities > Generate Extension Templates** in the menu bar.

2. Select the [types of templates](Templates.md) to expand the corresponding window. Fill in the fields as follow:

   - Extension Path: `<Extension_Host_Dir>/my.extension.name`
   - Extension Name: `my.extension.name`
   - Extension Description: `My Extension Description`

3. Click Generate Extension.

4. Navigate to **Window > Extensions** in the toolbar to open the Extensions Manager. Click the hamburger icon to the right of search bar, and then *Settings* in the sub-menu to open up the path table. If your selected `<Extension_Host_Dir>` is not already on the list, then scroll all the way down to the end in the “Extension Search Path”. Click on the “+” button in the last row in the “edit” column, and type in the full path to the `<Extension_Host_Dir>`.

5. Search for your new extension.

   - If your chosen `<Extension_Host_Dir>` was one of the default Extension Search Paths, you should find your extension under **NVIDIA** tab.
   - If you added a new Extension Search Path, you should find your extension under the **Third Party** tab.

6. Enable the extension. Verify that it appears in the menu bar on the top in Isaac Sim.

7. Alternatively, you can enable extensions by command-line arguments when running Isaac Sim from the terminal: `./isaac-sim.sh --ext-folder {path_to_user_ext_folder} --enable {ext_directory_name}`. On Windows use `python.bat` instead of `python.sh`.

8. Get familiar with the template code by reading the `README.md` file in the provided Python module.

## Template Options

- **Load Scenario Template**: The [Loaded Scenario Template](Templates.md) starts the user off with a simple UI that contains three buttons: *Load*, *Reset*, and *Run*. This is meant to provide as clear a pathway as possible for the user to start writing code to directly affect the USD stage without having to understand much about the internal workings of the underlying simulator.
- **Scripting Template**: The [Scripting Template](Templates.md) demonstrates the implementation of a more advanced framework for programming script-like behavior from a UI-based extension in NVIDIA Isaac Sim. This template uses the same mechanics for loading and resetting the robot position as the “Load Scenario Template”, but it implements the *Run* button as a script.
- **Configuration Tooling Template**: The [Configuration Tooling Template](Templates.md) templates provides fundamental tools for asset configuration, such as finding `Articulation` on the stage and dynamically creates a UI frame through which the user may control each joint in the selected `Articulation`.
- **UI Component Library Template**: The [UI Component Library](Templates.md) template demonstrate the usage of each `UIElementWrapper`, such as the type of arguments and return values required for each callback function that can be attached to each `UIElementWrapper`.

## More Resources

For more detailed explanation regarding the template generator and each template can be found in [Extension Template Generator Explained](Templates.md).

---

<!-- page: utilities/extension_templates_tutorial | Extension Template Generator Explained -->

# Extension Template Generator Explained

Deprecated since version 6.0.0: The UI-based Extension Template Generator (`isaacsim.examples.extension`) is deprecated. Use the [CLI Extension Templates](Templates.md) instead.

## General Concepts

Each template provided by the *Extension Template Generator* has a common underlying structure with a thin layer of implementation on top. In each template root directory, there is a folder called `./scripts` where all Python code supporting the extension is stored. Inside `./scripts`, there are three common Python files:

- **global_variables.py**

  A script that stores the global variables that the user specified when creating their extension in the *Extension Template Generator* such as the Title and Description.

- **extension.py**

  A class containing the standard boilerplate necessary to have the user extension show up on the Toolbar. This class is meant to fulfill most use-cases without modification. In extension.py, useful standard callback functions are created that the user may complete in ui_builder.py.

- **ui_builder.py**

  This file is the user’s main entrypoint into the template. Here, the user can see useful callback functions that have been set up for them, and they may also create UI elements that are hooked up to user-defined callback functions. This file is the most thoroughly documented, and the user should read through it before making serious modification.

A typical user will only need to modify `./scripts/ui_builder.py` to get their extension working the way they want. Inside `./scripts/ui_builder.py`, the user will find a set of standard callback functions that connect them to the simulator:

- on_menu_callback(): Called when extension is opened
- on_timeline_event(): Called when timeline is stopped, paused, or played
- on_physics_step(): Called on every physics step. Physics steps only happen while the timeline is playing.
- on_stage_event(): Called when stage is opened or closed
- cleanup(): Called when resources such as physics subscriptions should be cleaned up because the extension is being closed
- build_ui(): User function that creates the UI they want.

In the provided extension templates, most of the implementation is in the `build_ui()` function. The extension templates utilize a set of wrapper classes around `omni.ui` elements that allow the user to easily create and manage a variety of UI elements. These are referred to in this tutorial as `UIElementWrappers`. Each wrapper is meant to provide the user with the most common-sense way of interacting with a UI element. For example, the user can create a `FloatField` UI element; any time the user modifies the `FloatField` in the UI, a user callback function will be called with the new `float` value passed in.

Each extension template builds a UI with a set of governing callback functions in `build_ui()`. These callback functions contain all of the logic to make the UI run smoothly and make it easy to connect user code for a custom application.

## Loaded Scenario Template

The *Loaded Scenario Template* starts the user off with a simple UI that contains three buttons: *Load*, *Reset*, and *Run*. This is meant to provide as clear a pathway as possible for the user to start writing code to directly affect the USD stage without having to understand much about the internal workings of the underlying simulator. There user only needs to know the following simple concepts.

### Important Concepts

In Omniverse Kit Applications, there is a simulation timeline that can be directly stopped, paused, and played on the left-hand side toolbar. Physics is only running while the timeline is active (not stopped). As such, the user cannot control a robot `Articulation` while the timeline is stopped, and initialization needs to be performed on certain assets such as an `Articulation` when the timeline goes from stopped to playing. The purpose of the *Loaded Scenario Template* is to make it easier for the user to interact with the simulator without having to handle things like initialization.

In `isaacsim.core.api.world` there is a singleton class `World` that is designed to set up and properly manage the simulation with simple and clear user-interaction. In this template, the `World` is managed by the *Load* and *Reset* buttons, leaving the user with clear guarantees about the state of the simulator at the time that their callback functions are called. The user interaction with the `World` is minimized to the point that they their only interaction with the `World` takes the form `world.scene.add(user_object)` where `user_object` is any object from `isaacsim.core.api`.

To ensure proper functionality, all manipulation of the timeline should be done by the *Load* and *Reset* buttons. I.e. the user is able to cause trouble by pressing the *Stop* and *Play* buttons on the left-hand toolbar outside of this UI. For this reason, the template directly handles the cases where the user messes with the timeline outside of the template UI by resetting the UI when necessary to maintain assumptions on user callback functions.

### Implementation Details

The *Load* button has two callback functions:

- **def setup_scene_fn():**

  On pressing the *Load* button, a new instance of `World` is created and then this function is called. The user should now load their assets onto the stage and add them to the `World` with `world.scene.add()`.

- **def setup_post_load_fn():**

  The user may assume that their assets have been loaded by their setup_scene_fn callback, that their objects are properly initialized, and that the timeline is paused on timestep 0.

The *Reset* button has two callback functions:

- **pre_reset_fn():**

  This function is called before the `World` is reset, so there are no guarantees on the state of the simulator.

- **post_reset_fn():**

  The user may assume that their objects are properly initialized, and that the timeline is paused on timestep 0.

  They may also assume that objects that were added to the `World` have been moved to their default positions. I.e. a cube prim will move back to the position it was in when it was created in setup_scene_fn().

The *Run* button is not connected to the `World`. It is a `StateButton`, which means that it will switch between two states: *Run* and *Stop*. A `StateButton` can have three callback functions:

- **on_a_click():**

  Function called when the `StateButton` is showing its a_text

- **on_b_click():**

  Function called when the `StateButton` is showing its b_text

- **physics_callback_fn():**

  If specified, the `StateButton` will call this function on every physics step while the state button is in its B state, and it will cancel the physics subscription whenever the state button is in its A state.

**Note**

You can see how these functions are called in the `UIBuilder` class (`template_source_files/loaded_scenario_workflow/ui_builder.py` file in the `isaacsim.examples.extension` extension).

To try it, open the Template Generator (*Utilities > Generate Extension Templates* menu) and create a new extension under the *Loaded Scenario Template* section. Then, enable the extension (*Window > Extensions* menu, search for the given extension name) and click on the toolbar entry with the same name.

## Scripting Template

The *Scripting Template* is a natural extension of the *Loaded Scenario Template* that demonstrates the implementation of a more advanced framework for programming script-like behavior from a UI-based extension in NVIDIA Isaac Sim. This template uses the same mechanics for loading and resetting the robot position, but it implements the *Run* button as a script.

Using the pattern demonstrated in this template, the user can program script-like behavior by implementing long-running functions that check in on every physics step to send a new command or determine that it is time to return. The *Scripting Template* contains an implementation of the functions `goto_position()`, `open_gripper_franka()` and `close_gripper_franka()`. These functions are used in series in order to script the simple pick-and-place task shown below.

### Implementation Details

The implementation details of the UI match the *Loaded Scenario Template*, and so this section focuses on the implementation of script-like behavior. Long-running functions that check in on every frame can be written using Python’s yield/generator framework. A function `my_script()` is implemented in the file `scenario.py` that contains the sequence of `goto_position()`, `open_gripper_franka()`, and `close_gripper_franka()` function calls. The `my_script()` function makes use of `yield` and `yield from` statements. This allows `my_script()` to be wrapped in a generator with `self._script_generator = self.my_script()`. Then, on every physics step, `next(self._script_generator)` is called to step the generator and execute code until the next `yield` statement is encountered (in either `my_script()` or a nested function).

Take the function `open_gripper_franka()` as an example:

```python
def open_gripper_franka(self, articulation):
    open_gripper_action = ArticulationAction(np.array([0.04, 0.04]), joint_indices=np.array([7, 8]))
    articulation.apply_action(open_gripper_action)

    # Check in once a frame until the gripper has been successfully opened.
    while not np.allclose(articulation.get_joint_positions()[7:], np.array([0.04, 0.04]), atol=0.001):
        yield ()

    return True
```

`my_script()` calls `yield from open_gripper_franka()`. The function `open_gripper_franka()` sends a single command to the Franka `Articulation` that the grippers should open, and then on every subsequent physics step, it checks if the gripper has made it to the target position. Once the gripper has reached the target position, the function stops calling `yield` and instead calls `return True` to signal a success. The control flow goes back to `my_script()` and the next function in the sequence gets called.

To try it, open the Template Generator (*Utilities > Generate Extension Templates* menu) and create a new extension under the *Scripting Template* section. Then, enable the extension (*Window > Extensions* menu, search for the given extension name) and click on the toolbar entry with the same name.

## Configuration Tooling Template

The *Configuration Tooling Template* provides a simple template that serves as a solid foundation for building tools for asset configuration. The provided implementation creates a drop-down menu that finds any `Articulation` on the stage and dynamically creates a UI frame through which the user may control each joint in the selected `Articulation`.

Unlike the *Loaded Scenario Template* this extension assumes no control over the timeline or the stage. Instead, it allows the user to select whatever is there and start reading and writing its state. Building asset configuration tools is a more advanced use-case, and as such, it requires a better internal model of the Simulation timeline. For example, because an `Articulation` is only accessible while the timeline is playing, the provided template only allows the user to attempt to modify their selected `Articulation` while the timeline is playing.

### Implementation Details

The `DropDown` is populated by a function that searches the USD stage for all objects of the specified type. This is provided as a convenience function directly in the `DropDown` UI wrapper, but a version of the function it is using is left at the bottom of the template to allow the user further customization.

Whenever a new item is selected from the `DropDown`, the *Robot Control Frame* is rebuilt using a builder function. This is a powerful paradigm for creating robust dynamic UI tools. In this template, the frame can either report to the user that no robot could be selected, or it can list every joint in the selected robot if everything went well.

To try it, open the Template Generator (*Utilities > Generate Extension Templates* menu) and create a new extension under the *Configuration Tooling Template* section. Then, enable the extension (*Window > Extensions* menu, search for the given extension name) and click on the toolbar entry with the same name. Finally, in a new stage (*File > New* menu), add the Franka robot (*Create > Robots > Franka Emika Panda Arm* menu) and play with it.

## UI Component Library

The *UI Component Library* template demonstrates the usage of each `UIElementWrapper` that has been created. This should be used as a reference when setting up a custom UI tool. Most importantly, this template shows the specific type of arguments and return values required for each callback function that can be attached to each `UIElementWrapper`. This template omits the *Load* and *Reset* buttons, as these are special case buttons that are demonstrated in the *Loaded Scenario Template*. None of the UI components shown in this template directly impact the simulation; they only call user callback functions.

The components in the *UI Component Library* template wrap a subset of the elements in `omni.ui`, and each wrapper is opinionated about how the UI component should be placed and labeled so that it will look good next to other wrapped components. An advanced user may start adding `omni.ui` components next to wrapped components without issue.

To see the UI elements demonstrated by the template, open the Template Generator (*Utilities > Generate Extension Templates* menu) and create a new extension under the *UI Component Library* section. Then, enable the extension (*Window > Extensions* menu, search for the given extension name) and click on the toolbar entry with the same name. The full set of UI elements is demonstrated in the newly opened window.

## Summary

This tutorial covered the templates provided in the NVIDIA Isaac Sim *Extension Template Generator*. Each template has a common underlying structure with a thin layer of implementation to show a different use-case. The user will be able to reference one or more of these templates to get started building a highly customized UI-based extension in NVIDIA Isaac Sim without having to build a detailed knowledge of the internal simulator mechanics.

### Further Learning

In conjunction with these templates, the user will want to reference the [API documentation](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/extensions/isaacsim.gui.components/docs/index.html#ui-element-wrappers) for the `UIElementWrapper` objects.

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
