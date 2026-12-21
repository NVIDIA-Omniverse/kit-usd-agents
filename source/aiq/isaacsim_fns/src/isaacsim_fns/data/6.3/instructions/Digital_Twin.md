# Digital Twin

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Asset Utilities
- Warehouse Creator Extension
- Conveyor Belt Utility
- Static Warehouse Assets
- Other Tools
- NVIDIA cuOpt
- Occupancy Map
- Live Camera Streaming over RTSP
- Digital Twin troubleshooting moved

<!-- page: assets/asset_utilities/index | Asset Utilities -->

# Asset Utilities

Learn OpenUSD foundations, manage USD paths and variants, build warehouse layouts, generate conveyor systems, and prepare static assets for simulation.

OpenUSD Fundamentals

USD foundation

Learn USD composition, properties, units, and Python authoring patterns used by Isaac Sim assets.

[OpenUSD Fundamentals](Omniverse_and_USD.md)

USD Tools

Asset utility

Manage asset paths and variants with USD Paths, Variant Presenter, and Variant Editor.

[USD Tools](Omniverse_and_USD.md)

Warehouse Creator

Layout utility

Draw, edit, and assemble warehouse layouts from modular tiles.

[Warehouse Creator Extension](Digital_Twin.md)

Conveyor Belt Utility

Generator

Build configurable conveyor tracks from the included conveyor assets.

[Conveyor Belt Utility](Digital_Twin.md)

Static Warehouse Assets

Tutorial

Download warehouse props and test their supplied physics in Isaac Sim.

[Static Warehouse Assets](Digital_Twin.md)

---

<!-- page: assets/asset_utilities/ext_omni_warehouse_creator | Warehouse Creator Extension -->

# Warehouse Creator Extension

The Warehouse Creator is an interactive plan builder that converts a 2D grid layout into a USD warehouse built from the Modular Warehouse asset pack. Sketch the floor plan in a top-down editor, place tiles from a block library, and generate the corresponding USD prims on the active stage.

The feature ships as two extensions:

- `omni.warehouse.creator.api` — headless logic (grid engine, auto-tiling, plan-to-stage sync, and the column editing controller). Use it from scripts and tests with no UI dependency.
- `omni.warehouse.creator.ui` — the **Warehouse Builder** window, toolbar, block library palette, variant property widget, and column placement workflow.

## Installing and enabling the extension

1. Open **Window > Extensions** from the top menu.
2. Search for `omni.warehouse.creator.ui` in the **Extension Manager** window.
3. Click **Install** or **Update** if needed.
4. Toggle the extension on. Enable **Autoload** to start it on every launch.

The UI extension pulls in `omni.warehouse.creator.api` automatically. Enabling the API extension on its own is supported for headless / scripted workflows.

## Opening the editor

Open **Window > Warehouse Creator** to show the **Warehouse Builder** window. The window contains:

- An **overhead 2D viewport** centered on the grid origin.
- A **floating toolbar** along the bottom of the viewport with all editing tools.
- A **block library palette** docked to the side of the window.
- A **Warehouse Creator** panel with the **Generate Warehouse** button and the collapsible **Column Editor** section.

The window builds on first open and stays in memory after you close it, so reopening is instantaneous.

## Configuring the dataset source

Configure asset paths from **Edit > Preferences > Warehouse Creator**. The page exposes:

| Setting | Purpose |
| --- | --- |
| **Cell Size (world units)** | World-space size of a single grid cell. Controls both the editor grid and the generated tile spacing. |
| **Wall Height (world units)** | Height applied to the wall asset preset. |
| **Center (floor) Asset** | File name of the center/floor USD asset relative to the asset root. |
| **Wall Asset** | File name of the wall USD asset relative to the asset root. |
| **Asset Root Path** | Local or Nucleus root folder containing the warehouse tile assets. |
| **Cloud Assets URL** | HTTPS fallback used when **Asset Root Path** is unset or unreachable. |

**Note**

The **Cell Size**, **Wall Height**, and asset name settings depend on the asset pack you use. The default values match the tile pack at **Cloud Assets URL**. For a custom pack, set the values manually. An asset pack is a collection of Center/Floor and Wall assets that share a variant system exposing every available option of each asset type as a reference. See the Modular Warehouse pack for an example of how to structure one.

For local use, copy the tile pack specified by **Cloud Assets URL** and point **Asset Root Path** at the directory containing the Center and Wall assets. The block library palette and the warehouse generator both read from that directory.

## Editor workflow

The editor operates on a logical grid. At generation time, each occupied cell becomes a center/floor prim and each exposed cell edge becomes a wall prim. The generator omits walls between two adjacent occupied cells.

The toolbar uses three categories of buttons:

- **Modal tools** — mutually exclusive. Activating one deactivates the previously active modal tool.
  - **Select**
  - **Move**
  - **Rotate**
  - **Draw**
  - **Line**
  - **Box**
  - **Erase**
- **Toggles** — coexist with any modal tool. Activating symmetry mirrors every drawing or erasing action across the chosen axis.
  - **Symmetry Horizontal**
  - **Symmetry Vertical**
- **Immediate actions** — one-shot operations. They execute on click without becoming the active tool.
  - **Flip Horizontal**
  - **Flip Vertical**
  - **Group**
  - **Ungroup**
  - **Merge**
  - **Subtract**
  - **Zoom In**
  - **Zoom Out**

Selection-dependent actions ( **Flip**, **Group**, **Ungroup**, **Merge**, and **Subtract**) are disabled in the toolbar when the current selection does not meet their requirements.

### Drawing tiles

1. Pick an asset in the **Block Library Palette**. The next drawing operation places this asset as the manual tile.
2. Activate **Draw** for free-form painting, **Line** for a straight-line drag, or **Box** for filled rectangles.
3. Click and drag inside the viewport to add cells. **Erase** removes cells with the same gestures.

To drop a single tile at the cursor without changing the active tool, drag a palette card directly onto the viewport.

**Symmetry Horizontal** and **Symmetry Vertical** mirror every drawing or erasing action across the world origin on the selected axis. Toggle them at any time without leaving the active drawing tool.

### Selecting and editing

- **Select** — click a cell to select it. Click and drag to draw a selection box. Selecting a grouped cell selects the entire group.
- **Move** — drag selected cells or groups to a new grid location.
- **Rotate** — click to rotate the selection 90 degrees clockwise. Use the keyboard shortcuts below for finer control.
- **Flip Horizontal** / **Flip Vertical** — mirror the selection across the corresponding axis in place.

### Hotkeys

The window owns its hotkey scope, so the shortcuts only fire while the cursor is over the **Warehouse Builder** window.

| Shortcut | Action |
| --- | --- |
| `Delete` / `Backspace` | Delete the current selection (cells and groups). |
| `Esc` | Clear the current selection. |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo the last grid command. |
| `Left` / `Right` | Rotate the selected cells 90 degrees counter-clockwise / clockwise. Hold `Shift` to rotate in place. |
| `Space` | Cycle to the next tool (when `enable_hotkeys` is enabled in the extension settings). |

### Grouping cells

A group treats a set of cells as a single floating object. You can move, rotate, and flip a group as a unit, and the generator emits each group as a separate warehouse root prim.

- **Group** — combine the selection into a new group. Requires at least two ungrouped cells or existing groups.
- **Ungroup** — stamp a selected group’s cells back onto the grid as ungrouped cells.
- **Merge** — combine two or more selected groups into one.
- **Subtract** — remove the cells of later-selected groups from the first-selected group.

At generation time, each group becomes its own `/Warehouse_group_<id>` root prim with walls derived from its boundary. Adjacent groups can sit next to ungrouped cells without sharing walls.

### Variant property widget

The generator emits two tile types — **Wall** and **Center** — and each tile ships with a set of visual variants such as a loading dock, an access panel, or a window. After generation, select one or more tile prims in the stage and use the **Warehouse Tiles** section of the **Property** panel to switch the variant on every selected tile of that type.

**Tip**

In the viewport, set **Select Mode** to **Component** (right-click the toolbar) so individual tiles are selectable instead of the whole warehouse hierarchy.

## Generating the warehouse

The **Generate Warehouse** button in the **Warehouse Creator** panel converts the current plan into USD prims on the active stage:

- All ungrouped cells go under `/Warehouse`.
- Each group goes under its own `/Warehouse_group_<id>`.
- A center/floor prim is placed at every occupied cell, and a wall prim is added on every exposed edge, rotated to face outward.

A modal **Generating Warehouse** popup blocks input until the USD layers settle. This keeps the editor responsive while large layouts stream in.

Re-running **Generate Warehouse** replaces the existing root prims with a fresh layout, so you can iterate on the plan and regenerate without manual cleanup.

## Editing column placement

Each warehouse block carries a quarter-column at every corner. Adjacent blocks combine their quarter-columns into a single full column. The **Column Editor** toggles individual full columns on or off after the warehouse is generated, without manually authoring per-block variants.

1. Generate the warehouse, then select any prim under one of the warehouse roots. The **Edit Column Placement** button becomes available when the selection sits under a generated warehouse.
2. Click **Edit Column Placement** to enter edit mode. The editor hides the ceiling and non-column geometry, highlights each column (green for kept, red for pending removal), and forces the viewport outline overlay on so the highlights remain visible.
3. Click columns in the viewport to toggle each between **Enabled** (green) and **Disabled** (red). Drag a marquee to toggle multiple at once. Use the **Enable All**, **Disable All**, and **Flip All** buttons for bulk operations.
4. Click **Confirm** to author the variant selections on the root layer, or **Cancel** to discard the pending changes. Both actions exit edit mode and clear the temporary visibility overrides.

## Headless API

For scripts, batch jobs, and tests, `omni.warehouse.creator.api` exposes the same generation pipeline without any UI:

```python
import omni.usd
from omni.warehouse.creator.api import CellData, GridConfig, GridEngine, StageSyncer

cells = {
    (0, 0): CellData(),
    (1, 0): CellData(),
    (1, 1): CellData(),
}

engine = GridEngine(GridConfig(cell_size=10.0))
stage = omni.usd.get_context().get_stage()

placed = StageSyncer().sync(cells, engine, stage)
```

The `ColumnEditorController` mirrors the **Column Editor** workflow for headless use. Call `enter()` to begin a session, mutate the pending-disabled set with `set_all()`, `flip_all()`, or `toggle_keys()`, then call `leave()` with `commit=True` to author the selections.

---

<!-- page: assets/asset_utilities/ext_isaacsim_asset_gen_conveyor | Conveyor Belt Utility -->

# Conveyor Belt Utility

## About

The Conveyor Belt Utility extension turns rigid bodies into conveyors in NVIDIA Isaac Sim.

**Note**

For a more customizable approach to conveyor belt simulation, see [Custom conveyor belt simulation](Digital_Twin.md).

## Usage

To enable the extension:

1. Select **Window > Extensions**.
2. Search for `conveyor`.
3. Select `isaacsim.asset.gen.conveyor.ui` and click **Enable**. This enables both the extension and its UI.

To load the extension automatically on startup, click **Autoload** near the top of the `isaacsim.asset.gen.conveyor.ui` information pane in the extension manager.

To create a conveyor:

1. Select a rigid body or a mesh in the stage.
2. Choose **Create > Isaac Sim > Warehouse Items > Conveyor** to create an Omniverse OmniGraph node that drives conveyor speed and animation. The node exposes the following properties:
   - **conveyorPrim**: The target prim that receives the conveyor velocity. If the prim is not a rigid body, it is configured as one automatically with default collision models. Only a single prim is allowed per `ConveyorNode`.
   - **Animate Direction**: Texture animation direction in the UV map.
   - **Animate Scale**: Ratio between conveyor velocity and texture animation speed.
   - **Animate Texture**: Enables texture animation.
   - **Curved**: Marks the conveyor as curved. When set, the node applies angular velocity instead of linear velocity. The angular velocity is applied along the **Direction** vector, which acts as the rotation axis. Scaling the **Direction** vector adjusts the velocity: values greater than 1 increase the effective curvature radius and values less than 1 decrease it. For example, `(0, 0, 1)` rotates about the Z axis.
   - **Direction**: Conveyor velocity direction in local coordinates.
   - **Enabled**: Enables or disables the conveyor.
   - **Velocity**: Conveyor velocity.

The generated Omniverse OmniGraph is preconfigured with a velocity variable that you can edit by selecting the Omniverse OmniGraph prim. To synchronize multiple conveyors in a scene, point each conveyor’s read-variable node (`read_speed`) at the same Omniverse OmniGraph variable.

To emulate belt motion visually, apply a tiled texture and set the **Animate** properties so the texture translates along the same direction as the conveyor and at a matching speed.

Alternatively, define your own Omniverse OmniGraph and add `ConveyorNode` instances to it. This lets you manage multiple conveyors from a single graph.

For convenience, the Isaac Sim assets package includes prebuilt conveyor pieces at `Isaac/Props/Conveyors`.

When authoring conveyor behavior for these assets, select the `Belt` or `Rollers` prim. Those prims contain the meshes that define the conveyor surface.

## Troubleshooting

- For non-functioning conveyors, ensure the physics settings are correctly applied
- If objects fall through conveyors, adjust collision settings and physics parameters
- Animation speed issues can be resolved by checking the conveyor speed settings

## Digital twin library conveyor system generator

To support digital twin authoring, a conveyor system generator is available at **Tools > Conveyor Track Builder**. The utility ships with the Digital Twin asset pack for conveyors, and it also accepts custom datasets by pointing the configuration file at a different asset folder.

When the current selection is a component from the conveyor dataset, the builder attempts to connect the new piece to one of the existing conveyor endpoints defined by the configuration. Otherwise, it parents the new piece under the current selection.

The builder integrates loosely with the assets to keep system creation flexible while applying a minimal rule set. As a tradeoff, completed systems may require small manual cleanup, but the loose coupling lets you fully customize each track after it has been placed.

### User interface

| Ref # | Option | Description |
| --- | --- | --- |
| 1 | Conveyor Style | Available conveyor styles: Roller, Belt, or Dual. |
| 2 | Track Type | Available track types: Start, straight, T-split, Y-split, or end. |
| 3 | Curvature | Track curvature: None, Half (typically 90 degrees), or Full (typically 180 degrees), to the left or right. |
| 4 | Elevation | Track elevation, measured in levels relative to the entry point, either up or down. |
| 5 | Selected Track | Shows the currently selected track, its endpoints, and a Delete button that removes the track from the system. |
| 6 | New Track | Shows the piece queued for insertion. Lets you choose the input endpoint and the track variant, and, when applicable, mirror the piece. |
| 7 | Track Variants | Shows additional variants matching the current filter selection. |
| 8 | Selected Endpoint | Each option corresponds to one of the track’s endpoints. Endpoints that are already in use are hidden unless all endpoints are connected. |
| 9 | Mirror | Mirrors the selected piece along the primary belt direction. |

### Dataset

The dataset is a collection of USD files used to assemble conveyor systems. Each USD file must:

- Define a default prim. That prim and all of its children load when the asset is referenced.
- Use an identity transform on the default prim (translate and rotate components set to zero).
- Define each conveyor track as an `Xform` prim, with all visual and collision meshes parented under it.
- Place the track’s entry point at the origin, aligned with the X axis, centered on the Y axis.
- Place anchor points at the end of the track at `Z = 0`, centered on the Y axis. The X axis must be aligned with the base direction of the track.
- Assign individual materials per track. Meshes that share the same conveyor base prim may share materials.
- Live under a single base folder. Assets may still reference files outside that folder.

A JSON file accompanies the asset dataset. It provides the metadata required by the UI workflow and the parameters used to configure conveyor physics when the source assets do not already embed them.

```json
{
    "assets": {
        "ConveyorBelt_A01": {  // File name of the asset, without the extension.
            "style": "DUAL",  // Conveyor style, can be ROLLER, BELT, or DUAL
            "start_level": 0,  // Conveyor level for the track, can be any positive number
            "angle": "HALF",  // Conveyor turn type, can be NONE, HALF, FULL"
            "curvature": "SMALL",  // Conveyor radius of curvature, can be NONE, SMALL, MEDIUM, LARGE. Currently not used by the filter.
            "ramp": "FLAT",  // Ramp level. How many levels it increases or decreases start level, can be FLAT, ONE, TWO, THREE, FOUR.
            "type": "STRAIGHT",  // Track Type, can be START, STRAIGHT (used for all single track types, including curves and ramps), Y_MERGE, T_MERGE, FORK_MERGE, END.
            "anchors": [  // All Prim children paths that correspond to  endpoints on the asset.
                "",  // This is the root of the conveyor, which is also an endpoint.
                "/Anchorpoint"  // For all the other anchors, keep the trailing / on the child prim name
            ],
            "conveyor_nodes": {  // All Child Prims to be configured as conveyors using the OmniGraph node. Each track should have its own configuration (in the case of merge and splits), even if it's of the same style
                "Rollers": {
                    "animate_scale": 0.01,
                    "animate_direction": [0.0, 1.0],
                    "direction": [1.0, 0.0, -37.0],
                    "curved": true
                },
                "Belt": {
                    "animate_scale": 0.5,
                    "animate_direction": [1.0, 0.0],
                    "direction": [0, 0.0, -37.0],
                    "curved": true
                }
            }
        }
    }
}
```

**Note**

Strict JSON does not allow comments. The snippet above includes inline comments only to explain each field. Remove the comments before using the file, otherwise the extension will fail to load it. For a complete reference, see the JSON file in the extension’s `data` folder.

### Changing the configuration and dataset source

To replace the dataset and configuration file with your own:

1. Go to **Edit > Preferences > Conveyor Builder**.
2. Set the configuration file path and the **Conveyor Assets Location**. The assets must reside directly inside the folder listed in **Conveyor Assets Location**.

To restore the original settings, click **Reset To Default**.

### Improving load time

By default, the tool reads assets from the cloud-hosted assets folder and downloads each asset the first time it is used. This can introduce noticeable load times. To reduce them, download the assets locally and point the **Conveyor Assets Location** at the local folder.

#### Available tracks

|  |  |  |
| --- | --- | --- |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |

## Custom conveyor belt simulation

As an alternative to the built-in physics simulation, you can compute the friction forces between conveyor belt surfaces and the rigid bodies they transport with custom logic. This approach gives you direct control over the friction model and makes it easier to handle cases where a rigid body contacts multiple conveyor belts running at different speeds.

The conveyor belt standalone example demonstrates one such implementation. It is located in `standalone_examples/conveyor_belt`. Run the sample from the Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/conveyor_belt/cb_app.py
```

**Windows**

```bat
.\python.bat standalone_examples\conveyor_belt\cb_app.py
```

The sample registers transported rigid bodies and conveyor belt sections up front. Two helper classes manage the registration: `BodyManager` and `ConveyorBeltManager`. Once all rigid bodies and conveyor belt sections are registered, these classes allocate the data buffers required for the custom force computation. The registration sequence is shown in `cb_scene.py`, which builds the conveyor belt circuit and the transported rigid bodies.

Register a rigid body to be transported by the conveyor belts as follows:

```c++
body_manager.add_body(
    "/World/body0",
    body_material0_index
)
```

The method takes the rigid body’s USD prim path and a material index. Material indices come from another helper class, `MaterialPairManager`. Because the sample computes friction forces itself, the physics materials used by the built-in simulation must use a friction coefficient of zero. Otherwise, the built-in friction forces would compound with the custom forces. The sample sidesteps this by defining its own material system and assigning friction coefficients to material pairs:

```c++
body_material0_index = material_pair_manager.add_transported_body_material_index()

conveyor_belt_material0_index = material_pair_manager.add_conveyor_belt_material_index()

material_pair_manager.set_material_pair_friction(body_material0_index, conveyor_belt_material0_index, 0.9)
```

Belt motion is described by velocity fields. The sample implements two field types:

- A constant velocity field for straight conveyor belt sections.
- A pivot-point velocity field for curved (turning) conveyor belt sections.

The helper class `VelocityFieldActuator` creates these fields. Given a velocity field, register a conveyor belt section as follows:

```c++
target_velocity = wp.vec3(0.0, 0.5, 0.0)

velocity_field_id = velocity_field_actuator.add_constant_velocity_field(
    target_velocity,
)

surface_normal = wp.vec3(0.0, 0.0, 1.0)

conveyor_belt_manager.add_conveyor_belt(
    "/World/conveyor_belt0",
    VELOCITY_FIELD_TYPE_CONSTANT_VELOCITY,
    velocity_field_id,
    surface_normal,
    conveyor_belt_contact_processing_threshold,
    conveyor_belt_material0_index,
)
```

This call requires the USD path of the geometry prim representing the conveyor belt section, the velocity field type, and the velocity field ID. As with rigid body registration, a material index is required. See the sample source for details on the remaining parameters.

After all rigid bodies and conveyor belt sections are registered, the helper classes allocate the buffers used to compute the friction forces. The full set of registered prims is also used to construct an `isaacsim.core.prims.RigidPrim` view. This view exposes the rigid body simulation state and, in particular, the detailed contact information needed to derive the custom friction forces. The sample uses Omniverse Warp to implement the force computation, which keeps most of the data on the GPU.

For a deeper walkthrough, including a per-file summary, advantages, disadvantages, current limitations, and proposed extensions, see `standalone_examples/conveyor_belt/README.md`.

---

<!-- page: assets/asset_utilities/tutorial_static_assets | Static Warehouse Assets -->

# Static Warehouse Assets

For everyday asset browsing and loading, use the [Content Browser](Browsers.md). The walkthrough below covers the SimReady Central download workflow; the [Script Editor workflow](Digital_Twin.md) also supports an optional optimization profile during retrieval.

Use [SimReady Central](https://huggingface.co/spaces/nvidia/simready-central) to find warehouse props, inspect their simulation properties, and download them for Isaac Sim. This tutorial takes a cardboard box from the catalog into your scene, then tests it in simulation.

## Find a warehouse prop

1. In the **Library** sidebar, expand **ISVs > NVIDIA > Industrial > Warehouse > Containers**, then select **Cardboard Box**.
2. Under **Refine by**, set **Profile** to **Robotics-Prop** and **Rigid bodies** to **Single body**.
3. Select the **Cardboard box** result with the asset ID `sm_box_cardboard_a01_01`.

Orbit the preview to inspect the box. Under **Details**, check its **Dimensions**, **Rigid bodies**, **Colliders**, and **SimReady profile**. The box is approximately 0.70 × 0.52 × 0.51 meters and has one rigid body and one collider.

## Download the package

Click **Download** in the asset details panel to save `box_cardboard_a01.zip`. Extract the ZIP to a local folder. Keep the extracted package together because its USD file references textures and physics payloads.

## Load it in Isaac Sim

1. Create a new stage. Open **Window > Browsers > Content** and navigate to the folder where you extracted the ZIP.
2. Open `box_cardboard_a01/simready_usd` and drag `sm_box_cardboard_a01_01.usd` onto **/World** in the **Stage** panel.
3. Select the imported prim and press **F** over the viewport to frame it. In **Property**, set the **PhysX** variant to **Enabled** for PhysX simulation; leave the **Newton** and **MuJoCo** variants disabled.

**The downloaded USD is referenced into the stage, with its materials and physics available.**

## Simulate the boxes

The **PhysX** variant supplies this box’s rigid body and collider. Use those existing properties; adding another rigid body to the imported root would create nested rigid bodies.

1. Add **Create > Physics > Ground Plane** and **Create > Physics > Physics Scene**. Leave the ground plane at the origin.
2. Select the imported box’s root prim. In **Property > Transform**, click **Add Transforms** if needed, then set **Translate** to **(0, 0, 1)** to lift it one meter above the plane.
3. Click **Play**. The box falls under gravity and rests on the ground plane. Click **Stop** to restore its starting position.
4. With the box’s root selected in **Stage**, press **Ctrl+D** to duplicate it. Set the duplicate’s **Translate** to **(0.15, 0, 2)**.
5. Click **Play** again. The boxes fall and collide, with the second box landing on the first. Click **Pause** to inspect the result, or **Stop** to reset both boxes.

**The boxes collide with each other and the ground plane using their supplied physics properties.**

For assets that need physics authoring, see [Physics Simulation Fundamentals](Physics.md).

Save your stage to preserve its reference to the downloaded package. Keep that package at the same location, or update the reference if you move it. This asset uses meters; check units when importing other assets rather than applying a fixed scale to every download.

To add shelving or building components, return to SimReady Central, clear the previous filters, and browse **Industrial > Warehouse > Racks** or **Structures**. For scene assembly, see [Warehouse Creator Extension](Digital_Twin.md).

## Retrieve assets from the Script Editor

You can also download a SimReady Central asset directly from the Script Editor. The `isaacsim.asset.retrieve` extension is enabled in the NVIDIA Isaac Sim Full application on Linux x86-64 and Windows x86-64. It provides the asynchronous `isaacsim.asset.retrieve.fetch` API; see the [isaacsim.asset.retrieve API reference](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.asset.retrieve/docs/index.html). Retrieval and optimization run in a headless worker, keeping the interactive app responsive and its validation rules unchanged.

**Note**

The USD Ingest version bundled with Isaac Sim 6.3 requires x86-64 for Script Editor retrieval and optimization. Windows on Arm is unsupported in this release.

On Linux Arm64, download the published package from SimReady Central and open it in Isaac Sim. See [Download the package](Digital_Twin.md) and [Load it in Isaac Sim](Digital_Twin.md).

1. Save your current scene. The example below opens the downloaded asset as a new stage.
2. Open **Window > Script Editor**.
3. Paste the following example and click **Run**. It downloads the cardboard box, including its referenced layers and textures, derives an optimized copy, and opens it.

```python
import asyncio

import omni.usd
from isaacsim.asset.retrieve import fetch

# Use a dataset commit to retrieve the same asset revision on each run.
DATASET_REVISION = "7879e0e50423290300ac20ecd6e727325f680b60"
ASSET_URI = f"hf://nvidia/simready-assets/box_cardboard_a01@{DATASET_REVISION}"
# Derive an optimized copy; the downloaded package is left unchanged.
PROFILE = "Asset-Optimization@1.1.0"


async def retrieve_and_open() -> None:
    """Download and optimize the asset, then open it in place of the current stage."""
    try:
        local_path = await fetch(ASSET_URI, profile=PROFILE)
    except Exception as error:
        # Print failures here; an exception raised in a background task is not shown in the Script Editor.
        print(f"Asset: {ASSET_URI}\nProfile: {PROFILE}\n{error}")
        return
    print(f"Asset saved to: {local_path}")
    success, error = await omni.usd.get_context().open_stage_async(local_path)
    if not success:
        print(f"Could not open the downloaded asset: {error}")


retrieve_task = asyncio.ensure_future(retrieve_and_open())
```

The `profile` argument takes an installed profile in `PROFILE@VERSION` form. `Asset-Optimization@1.1.0` merges the visual meshes of each rigid body, collapses rigid bodies joined by fixed joints, removes inactive collision schemas from render-only prims, and removes MaterialX shaders, then validates the result. The optimized copy is written to a separate folder and the downloaded package is left unchanged. To open the asset as published, set `PROFILE = None` and run the example again.

**Note**

If the optimization profile stops, use the error message to identify which step failed.

- **Fixed-joint collapse.** An open or inconsistently wound collision mesh prevents the optimizer from calculating the mass properties it needs to merge the bodies. Repair the collider named in the error, or specify the mass, center of mass, diagonal inertia, and principal axes on its rigid body.
- **MaterialX removal.** A material with a connected MaterialX output must be editable. Removal stops if the material is a USD instance, lies inside an instance, or uses an instanced shader that the optimizer needs to remove. Run MaterialX removal on an editable copy of the source asset before instancing it. Verify that the converted material has a connected USD Preview Surface, point the instance at the converted copy, and rerun the profile.

Retrieval runs asynchronously. Wait for the asset to appear in the Stage window; the Script Editor prints its local path. Downloads and optimized copies are stored under `~/.cache/simready/retrieve`. Keep the package directory together so its texture and layer references continue to resolve.

In Isaac Sim 6.3, the HTTPS file link from SimReady Central’s **Copy URL** requires conversion before you use it as `ASSET_URI`. Use the package URI format `hf://<organization>/<dataset>/<asset-folder>@<commit>`.

For example, **Copy URL** for the cardboard box can return this link.

```text
https://huggingface.co/datasets/nvidia/simready-assets/blob/653d91e182011f357cf1644013cc94ddf194d349/box_cardboard_a01/simready_usd/sm_box_cardboard_a01_01.usd
```

Use `nvidia/simready-assets` as the dataset, the value after `/blob/` as the commit, and `box_cardboard_a01` as the asset folder. Omit `simready_usd/<filename>.usd` so retrieval starts at the package folder and includes the asset’s dependencies. Set `ASSET_URI` to the resulting URI.

```text
hf://nvidia/simready-assets/box_cardboard_a01@653d91e182011f357cf1644013cc94ddf194d349
```

You can also get these values from the **Download with hf** command. Use the dataset argument, the `--revision` value, and the `--include` path without its trailing `/*`.

For a gated dataset, accept its access terms on the dataset’s Hugging Face page, then authenticate before launching NVIDIA Isaac Sim in one of these ways:

- Set the `HF_TOKEN` environment variable to a Hugging Face access token.
- Sign in once with the Hugging Face CLI (`hf auth login`). The retrieval worker reads the cached token.

If retrieval fails, the Script Editor prints the error. Resolve it before using the result. After the cardboard box opens, select its root prim, `/RootNode`, in the **Stage** window. In **Property**, verify that the **PhysX** variant is **Enabled** and that the **Newton** and **MuJoCo** variants are **Disabled**.

---

<!-- page: digital_twin/index | Other Tools -->

# Other Tools

Tool Reference

## Warehouse Logistics

The warehouse logistics section covers using NVIDIA cuOpt for routing optimization. For tools to build warehouses and generate conveyor belt and static assets, see [Asset Utilities](Digital_Twin.md).

- [NVIDIA cuOpt](Digital_Twin.md)

## Occupancy Map

- [Occupancy Map](Digital_Twin.md)

## Live Camera Streaming

The live camera streaming section covers publishing camera render products from NVIDIA Isaac Sim over standard streaming protocols, so external clients and analytics pipelines can consume simulated video in real time.

- [Live Camera Streaming over RTSP](Digital_Twin.md)

---

<!-- page: digital_twin/warehouse_logistics/logistics_tutorial_cuopt | NVIDIA cuOpt -->

# NVIDIA cuOpt

Tool Reference

## Learning Objectives

Demonstrate and provide a reference for the use of [NVIDIA cuOpt](https://developer.nvidia.com/cuopt-logistics-optimization) to solve routing optimization problems in simulation.

**Topics include:**

- Creation of waypoint network
- Basic interaction with the cuOpt service
- Visualization and processing of optimization specific data
- Intra-warehouse transport use case demonstration

*15-20 Minute Tutorial*

## Getting Started

**Prerequisites**

- Access to the NVIDIA [cuOpt server](https://docs.nvidia.com/cuopt/user-guide/latest/cuopt-server/index.html) and follow the [cuOpt Quickstart Guide](https://docs.nvidia.com/cuopt/user-guide/latest/cuopt-server/quick-start.html) to setup the cuOpt server.
- Review the Core API [Hello World](Python_Scripting_and_Tutorials.md) and introductory Tutorial series [Robot Setup Tutorials Series](Robot_Setup.md).
- NVIDIA cuOpt sample extensions are disabled by default. Enable the extensions required for this tutorial from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `omni.cuopt.examples`. Enabling `omni.cuopt.examples` will automatically enable `omni.cuopt.service` and `omni.cuopt.visualization`

## NVIDIA cuOpt Examples

This tutorial is based around a set of three examples from the `omni.cuopt.examples` extension. These examples are arranged in increasing fidelity from simple randomized routing problems with only basic visualization, to an intra-warehouse transport scenario complete with high fidelity warehouse assets. Each example leverages supporting extensions in order to interact with the cuOpt service and visualize optimization data. The code for all examples and supporting extensions is available and can be extended for use in other applications.

### Example Overview

- **Create Network** : An example demonstrating use of visualization tools to create a network. This network can be saved and re-used to represent the waypoint graph for optimization problems. Utilities from the `omni.cuopt.visualization` extension are used to create and display the waypoint graph.
- **Simple Cost Matrix** : A minimal example using simple primitives to represent a depot based fleet routing problem where vehicles start from a depot (Cone) and must fulfill the demand across all locations (Spheres). A cost Matrix representing the cost of travel between locations is created by measuring Euclidean distance between points. `omni.cuopt.service` is used for communication between scene data and a running cuOpt service instance.
- **Simple Waypoint Graph** : cuOpt also supports a weighted waypoint graph representation of the optimization environment, which is the focus of this example. Waypoint graphs are a common representation for interior environments where the cost between locations might not be predetermined and straight line distance is not sufficient. Here the waypoint graph represents the travel network, and target locations (a subset of graph nodes) represent the locations to be visited and the location of the fleet. In addition to using `omni.cuopt.service`, utilities from the `omni.cuopt.visualization` extension are used to process and display the waypoint graph as well as the resulting optimized routes. The waypoint graph, order data, and vehicle data are all loaded from JSON files that exist alongside the source code for this example and can be modified as needed.
- **Intra-warehouse Transport Demo** : In this example a more complex waypoint graph is generated to represent the transportation network for a warehouse environment. You are able to create and place semantic zones to denote high cost areas of travel to be avoided. In addition to the utilities used in the Simple Waypoint Graph example, additional functionality from the `omni.cuopt.visualization` extension is used to generate the warehouse environment from a JSON configuration files alongside the source code for the example.

### Supporting Extension Overview

- `omni.cuopt.service`: This extension contains a thin wrapper around the cuOpt service that is used for preprocessing scene data as well as formatting and sending requests to the cuOpt service. This extension also contains utilities for representing the optimization data and formatting text results to be displayed in the UI for the examples.
- `omni.cuopt.visualization`: This extension contains utilities for generating scene data including the waypoint graph, semantics zones and the warehouse environment. This extension also contains helper functions for adjusting the weight of graph edges based on proximity to a given semantic zone.

## Running cuOpt Examples

### Create Network

1. Starting from a New Isaac Sim Session (`CTRL + N`) navigate to the cuOpt menu item now present in the Isaac Sim interface and select Create Network.
2. In the Create Node section, click CREATE NODE:
   - **Create Node**: Creates a network node at default location. Move the node around to desired position. Multiple network nodes can be created one by one.
3. In the Create Edge section, click CREATE EDGE:
   - **Create Edge**: Creates an edge between two nodes. Select two nodes and click on create edge. Multiple edges between nodes can be created in the network one by one.
4. The created network will have Nodes and Edges that looks like:
5. Save the network file as USD for future use in optimization problems.
6. Click **Open Source Code** to view the reference implementation.

### Simple Cost Matrix

1. Starting from a New Isaac Sim Session (`CTRL + N`) navigate to the cuOpt menu item now present in the Isaac Sim interface and select Simple Cost Matrix.

2. Enter the credentials assigned to you for the NVIDIA cuOpt managed service.

   See [Running cuOpt Examples](Digital_Twin.md).

3. In the Optimization Problem Setup section, select values (or use defaults) for the following, then click SETUP PROBLEM:
   - **Fleet Size**: The maximum number of vehicles available. **Note** If a solution can be found using fewer vehicles that solution will be returned.
   - **Vehicle Capacity**: The number of stops (of demand=1) each vehicle can visit.
   - **Number of Locations**: The number of non-depot locations that must be visited.
   - **Solver Time Limit**: The amount of time the cuOpt solver is given to find an optimized solution. **Note** To maintain solution quality additional time should be given for larger problems.

4. In the Run cuOpt section, click SOLVE to return optimized routes. A text representation of the routes is displayed in the UI and results are also shown in the viewport.

5. Click **Open Source Code** to view the reference implementation.

### Simple Waypoint Graph

1. Starting from a New Isaac Sim Session (`CTRL + N`) navigate to the cuOpt menu item now present in the Isaac Sim interface and select Simple Waypoint Graph.

2. Enter the credentials assigned to you for the NVIDIA cuOpt managed service.

   See [Running cuOpt Examples](Digital_Twin.md).

3. In the Optimization Problem Setup section, click the LOAD buttons from top to bottom (Waypoint Graph, Orders, Vehicles) to setup the problem:
   - **Load Waypoint Graph** Clicking LOAD JSON loads a sample waypoint graph from `/extension_data/waypoint_graph.json`, which exists alongside the source code for this example. To load a network from a USD file created using the Create Network tools, drop the file into Stage window and click LOAD SCENE. A sample Network.usda is provided in `/extension_data/Network.usda`, which exists alongside the source code for this example.
   - **Load Orders** loads sample order data from `/extension_data/order_data.json`, which exists alongside the source code for this example. Order locations now appear in green.
   - **Load Vehicles** loads sample vehicle data from `/extension_data/vehicle_data.json`, which exists alongside the source code for this example. **Note** Vehicles are assigned to start from Node_0 position, but are not shown in the viewport.

4. In the Run cuOpt section, click SOLVE to return optimized routes. A text representation of the routes is displayed in the UI and results are also shown in the viewport.

5. Click **Open Source Code** to view the reference implementation.

### Intra-warehouse Transport Demo

1. Starting from a New Isaac Sim Session (`CTRL + N`), navigate to the cuOpt menu item now present in the Isaac Sim interface and select Intra-warehouse Transport Demo.

2. Enter the credentials assigned to you for the NVIDIA cuOpt managed service.

   See [Running cuOpt Examples](Digital_Twin.md).

3. In the Optimization Problem Setup section, click the LOAD buttons from top to bottom (Sample Warehouse, Waypoint Graph, Orders, Vehicles, Semantic Zone) to setup the problem:
   - **Load Sample Warehouse** loads a sample warehouse defined by `/extension_data/warehouse_building_data.json`, conveyors defined by `/extension_data/warehouse_conveyors_data.json` and shelves defined by `/extension_data/warehouse_shelves_data.json`. All JSON files can be found alongside the source code for this example.
   - **Load Waypoint Graph** loads a sample waypoint graph from `/extension_data/waypoint_graph.json`, which exists alongside the source code for this example.
   - **Load Orders** loads sample order data from `/extension_data/order_data.json`, which exists alongside the source code for this example. Order locations now appear in green.
   - **Load Vehicles** loads sample vehicle data from `/extension_data/vehicle_data.json`, which exists alongside the source code for this example. **Note** Vehicles are assigned to start from Node_0 position but are not shown in the viewport.
   - **(OPTIONAL) Create Semantic Zone** creates a semantic zone of user defined size starting at location `(0,0,0)`. If the generated semantic zone is placed over one or more edges in the waypoint graph, the edge within that semantic zone is assigned a very high travel cost. cuOpt attempts to avoid these edges if possible in the optimized solution. **Note** Each time the Generate button is clicked a new semantic zone is created.

4. In the Run cuOpt section, if a semantic zone has been created or moved, click UPDATE to capture the current weights. Then click SOLVE to return optimized routes. A text representation of the routes is displayed in the UI and results is also shown in the viewport.

5. Click **Open Source Code** to view the reference implementation.

## Additional Information

The examples shown here demonstrate only a small subset of cuOpt functionality. For additional features and advanced usage see the [cuOpt Documentation](https://docs.nvidia.com/cuopt/) and the [cuOpt-Resources Repository](https://github.com/NVIDIA/cuOpt-Resources).

---

<!-- page: digital_twin/ext_isaacsim_asset_generator_occupancy_map | Occupancy Map -->

# Occupancy Map

Tool Reference

NVIDIA Isaac Sim mapping extension supports 2D occupancy map generation for a specified height.

## Occupancy Map Generator

The [Occupancy Map](Digital_Twin.md) Extension is used to generate a binary map of whether or not an area in the scene is occupied at a given height. It uses physics collision geometry in the [Stage](Glossary.md) to determine if a location is occupied or not.

This extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.asset.gen.omap`.

To access this Extension, go to the *top menu bar* and click **Tools** > **Robotics** > **Occupancy Map**.

### Conventions

- All geometry must have *Collisions Enabled* to be detected by the Occupancy Map Generator. Otherwise the geometry will not appear in the final map.
- The *Start* location of the map cannot be occupied.

**Note**

If mapping does not work correctly make sure the start location is not occupied. You can view the physics geometry by clicking the Show/Hide (eye icon) in the viewport window and selecting **Show By Type** > **Physics Mesh** > **All**.

### API Documentation

See the [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.asset.gen.omap/docs/index.html) for usage information.

### User Interface

The user interface is composed of two parts, the configuration window (named *Occupancy Map*) and the *Occupancy Map Visualization* window.

#### Occupancy Map window

- **Origin**: An open location inside of the area you wish to map.

- **Lower/Upper Bound**: Areas outside of these bounds will not be mapped. These are maximal bounds, the mapped area may be smaller than these limits.

- **Positioning**:

  - **CENTER TO SELECTION**: The origin will be moved to the center of a selected prim or prims.
  - **BOUND SELECTION**: The bounds will updated to incorporate the selected prim or prims.

- **Cell Size**: The number of meters each pixel in the final image represents.

- **Occupancy Map**:

  - **CALCULATE**: Compute the occupancy map.
  - **VISUALIZE IMAGE**: Open a new window to preview and save the resulting map as an image.

- **Use PhysX Collision Geometry**: When set to True (default), the current collision approximations are used by the PhysX based Lidar to generate the occupancy map. If set to False, the collision approximations are temporarily removed and the RTX Lidar uses the original triangle meshes to generate the occupancy map.

**Example:**

The following steps show how to create and visualize an occupancy map of a certain scene:

1. Create a new Cone shape (**Create > Shape > Cone** menu) and add the physics Collision property to it (right click and **Add > Physics > Collider Preset**, or in the *Property* panel).
2. Translate the shape 0.3 meters in the X-axis and orient it 90º in the X-axis Euler angles by modifying its *Transform* in the *Property* panel.
3. Click on the **Tools > Robotics > Occupancy Map** menu to open the *Occupancy Map* window docked to the *Property* panel.
4. Set the Occupancy Map’s Origin Z-axis value to 0.1 meters to map the area at that height
5. Click on **CALCULATE** followed by **VISUALIZE IMAGE**. The *Occupancy Map Visualization* window will appear as shown in the image in the next subsection.
6. Leave **Rotate Image** at its default of **180**. This orientation matches the source stage when the map is loaded back into the [Heightmap Importer](Digital_Twin.md).
7. In **Map Name**, enter a name for the map, for example `cone_map`. It defaults to the stage name.
8. Finally, click **Save Image** to save the map as `cone_map.png` to an easily accessible location, and optionally click **Save YAML** to save the matching `cone_map.yaml` in the same directory. You can load them into the Heightmap Importer, as shown in [Heightmap Usage Example](Digital_Twin.md).

#### Occupancy Map Visualization window

- **Occupied Color**: The color chosen to represent space that is “occupied”.
- **Freespace Color**: The color chosen to represent space that is “free”.
- **Unknown Color**: The color chosen to represent space that is interstitial or “unknown”.
- **Rotate Image**: Clockwise rotation of the image, in degrees. Options are **180** (default), **0**, **-90**, and **90**. Keep the default of \(\text{180}^{\circ}\) so that a terrain generated by the [Heightmap Importer](Digital_Twin.md) has the same orientation as the source stage of the occupancy map.
- **Coordinate Type**: Determines the format of the output in the information window. Stage Space coordinates reports values in the space of the stage, while the “ROS Occupancy Map Parameters File” returns the needed parameters for the ROS Occupancy Map.
- **Map Name**: Base name used when saving the PNG image or YAML file, and written into the YAML `image` field. Defaults to the stage name.
- **RE-GENERATE IMAGE**: Regenerate the image and information window after changing colors or rotation. After changing scene geometry, click **CALCULATE** in the *Occupancy Map* window, then click **VISUALIZE IMAGE** to reopen the visualization.
- **Save Image**: Opens a file dialog pre-filled with the Map Name to save the occupancy map as a `.png` file.
- **Save YAML**: Opens a file dialog pre-filled with the Map Name to save the ROS occupancy map parameters as a `.yaml` file.

### Troubleshooting

- If occupancy maps fail to generate, ensure the scene has proper collision geometry
- For inaccurate maps, adjust the resolution and sensor parameters
- Missing areas in the map may indicate occlusion issues or raycast failures

For conveyor belt issues, see [Troubleshooting](Digital_Twin.md).

## Heightmap Importer

### Heightmap Importer

The Heightmap Importer Extension converts a 2D occupancy map into a 3D heightmap terrain. You can load a PNG image directly or load a local ROS occupancy-map YAML file that references an image and defines its scale and placement. For direct image imports, black pixels are considered occupied and white pixels are considered free space. The generated 3D terrain automatically has a collision mesh applied for all the occupied pixels.

To access this Extension, go to the *top menu bar* and click **Tools** > **Robotics** > **Heightmap Importer**.

- **Cell Size**: Meters represented by a single pixel in the 2D occupancy image. Loading ROS YAML sets this field to the YAML `resolution`, which takes precedence over manual edits while that map is loaded.
- **Add to Current Stage** (default: on): Add the generated terrain to the current stage. When off, **GENERATE** replaces the stage and discards all existing content.
- **Overwrite Existing** (default: off): Replace whatever is already at the generated prim paths. When off and **Add to Current Stage** is on, existing content is preserved: each **GENERATE** builds a new terrain at the next free path, and the ground plane and light are skipped if their paths are already taken. This option does not prevent the stage replacement that happens when **Add to Current Stage** is off.
- **Create Ground Plane** (default: on): Add a ground plane sized to the generated terrain. Turn it off for a scene that already has a floor.
- **Create Lighting** (default: on): Add a distant light for the generated terrain. Turn it off to keep the lighting the scene already has.
- **Image / ROS YAML > LOAD**: Load a PNG image or a local `.yaml` or `.yml` map. The **Image Preview** window shows the occupied cells.
- **Heightmap > GENERATE**: Generate the 3D heightmap terrain. This button is enabled after a valid image or YAML file is loaded.

### Import a ROS occupancy-map YAML file

Load a ROS YAML map to apply its image, resolution, and origin together. For example, save the following as `warehouse.yaml` with `warehouse.png` in the same directory:

```yaml
image: warehouse.png
resolution: 0.05
origin: [-10.0, -5.0, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.196
mode: trinary
```

1. Open **Tools > Robotics > Heightmap Importer**.
2. Press **Image / ROS YAML > LOAD** and select `warehouse.yaml`.
3. Review the occupied cells in **Image Preview**, then press **GENERATE**.

All fields except `mode` are required:

| Field | Description |
| --- | --- |
| `image` | Local image path, such as PNG or PGM. Relative paths resolve from the YAML file’s directory. Absolute paths are also supported. |
| `resolution` | Positive, finite cell size in meters per pixel. |
| `origin` | `[x, y, yaw]` for the map’s lower-left corner. X and Y are in meters; yaw is a rotation about Z in radians. Values must be finite. |
| `negate` | `0` for dark pixels as occupied, or `1` for light pixels as occupied. |
| `occupied_thresh`, `free_thresh` | Occupancy thresholds satisfying `0 <= free_thresh < occupied_thresh <= 1`. |
| `mode` | Only `trinary` is supported. Omitting this field selects `trinary`. |

The importer converts the image to grayscale intensity in the range [0, 1]. Occupancy is `1 - intensity` when `negate` is `0`, and `intensity` when it is `1`. Only fully opaque pixels with occupancy strictly greater than `occupied_thresh` create obstacles. Free, unknown, and transparent pixels create no geometry. Use opaque grayscale images for consistent results across ROS versions.

The importer places cell centers relative to the lower-left origin and rotates the obstacles by yaw. It converts the resolution and origin translation to the stage’s units. Terrain is generated in the XY plane, so use a Z-up stage or rotate the generated terrain to suit your scene. Obstacles have a fixed height; YAML does not define terrain elevation.

Remote image URLs and the `scale` and `raw` modes are unsupported. Invalid metadata or missing or unreadable images produce an error in the Console and disable **GENERATE** until you load a valid input.

Loading a PNG directly clears the YAML metadata. Set **Cell Size** manually for that image; the importer uses its existing image threshold and top-left placement without applying an accompanying YAML file.

### Heightmap Usage Example

To run the Example:

1. Save the following image to disk:

2. Go to the top menu bar and click **Tools** > **Robotics** > **Heightmap Importer**.
3. Press **Image / ROS YAML > LOAD** and open the saved image. A window titled **Image Preview** appears.
4. Set **Cell Size**, then press **GENERATE** to create geometry corresponding to the input occupancy map in the [Stage](Glossary.md).

To use the map saved in the Occupancy Map example instead, load `cone_map.png` in step 3 and set **Cell Size** to the cell size it was generated with (0.05 by default). Alternatively, load `cone_map.yaml`, which sets **Cell Size** and places the terrain from the YAML `resolution` and `origin`.

---

<!-- page: digital_twin/rtsp_camera_streaming | Live Camera Streaming over RTSP -->

# Live Camera Streaming over RTSP

Tool Reference

NVIDIA Isaac Sim can publish a live video feed of a camera in the scene over the Real Time Streaming Protocol (RTSP). Frames captured from a render product are encoded with NVIDIA’s hardware video encoder (NVENC) and pushed to an in-process RTSP server, which any standard client (VLC, `ffplay`, GStreamer, OpenCV) can connect to. This is the recommended path for piping simulated camera output into perception stacks, recording rigs, broadcast pipelines, or downstream analytics services that already speak RTSP.

The streaming pipeline ships in the `isaacsim.streaming.rtsp` extension. Enable the extension when you need RTSP streaming. It exposes two entry points: an OmniGraph node for declarative scene-graph authoring, and a Replicator writer for fully programmatic setups.

## Prerequisites

Ensure you have the following:

- An NVIDIA GPU with NVENC support (required for H.264 encoding).
- Enable the `isaacsim.streaming.rtsp` extension in the **Extension Manager** window by navigating to **Window** > **Extensions**, or launch NVIDIA Isaac Sim with `--enable isaacsim.streaming.rtsp`.

## Streaming a Camera

The `isaacsim.streaming.rtsp.RTSPCameraHelper` OmniGraph node publishes a camera’s render product over RTSP. A complete pipeline consists of this node and two supporting nodes wired in a single execution chain:

- `OnPlaybackTick` — runs the graph once per timeline frame while playback is running.
- `IsaacCreateRenderProduct` — creates (or reuses) a render product for the target camera at the requested resolution and emits its USD path on `renderProductPath`.
- `RTSPCameraHelper` — attaches the streaming writer to that render product and brings up the RTSP server on the configured port and mount path.

### Building the Graph in the Editor

The recommended way to author the pipeline is the OmniGraph editor. To build the graph:

1. Open **Window > Graph Editors > Action Graph** and click **New Action Graph**.
2. Add the three nodes listed above. To find them, search for `RTSP`, `Isaac Create Render Product`, and `On Playback Tick`.
3. Connect `OnPlaybackTick.tick` to `IsaacCreateRenderProduct.execIn`, then `IsaacCreateRenderProduct.execOut` to `RTSPCameraHelper.execIn`.
4. Connect `IsaacCreateRenderProduct.renderProductPath` to `RTSPCameraHelper.renderProductPath` so the helper attaches to the render product the previous node created.
5. On the `IsaacCreateRenderProduct` node, set **cameraPrim** to the camera you want to stream.
6. On the `RTSPCameraHelper` node, set **port** (default `8554`) and **mountPath** (default `/stream`).
7. Press **Play** in the timeline. The RTSP server starts lazily on the first rendered frame and the stream becomes available at `rtsp://localhost:8554/<mountPath>`. The server shuts down cleanly when you press **Stop**.

Refer to [Stream Parameters](Digital_Twin.md) for the full set of node inputs. The screencast below shows the full sequence end-to-end:

### Building the Graph from a Script

The same pipeline can be authored programmatically using `omni.graph.core.Controller`. This is useful for headless setups, batch jobs, and tests. The snippet below builds the equivalent graph against a camera at `/Camera` and configures the stream at `rtsp://localhost:8554/stream`. Press **Play** or start Replicator capture to produce frames and start the RTSP server.

```python
import omni.graph.core as og
import omni.kit.app
import omni.usd
from pxr import UsdGeom

ext_mgr = omni.kit.app.get_app().get_extension_manager()
ext_mgr.set_extension_enabled_immediate("isaacsim.core.nodes", True)
ext_mgr.set_extension_enabled_immediate("isaacsim.streaming.rtsp", True)

stage = omni.usd.get_context().get_stage()
UsdGeom.Camera.Define(stage, "/Camera")

og.Controller.edit(
    {"graph_path": "/RTSPGraph", "evaluator_name": "execution"},
    {
        og.Controller.Keys.CREATE_NODES: [
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("CreateRenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("RTSPHelper", "isaacsim.streaming.rtsp.RTSPCameraHelper"),
        ],
        og.Controller.Keys.SET_VALUES: [
            ("CreateRenderProduct.inputs:cameraPrim", "/Camera"),
            ("CreateRenderProduct.inputs:width", 1280),
            ("CreateRenderProduct.inputs:height", 720),
            ("RTSPHelper.inputs:port", 8554),
            ("RTSPHelper.inputs:mountPath", "/stream"),
            ("RTSPHelper.inputs:useRawEncoding", False),
        ],
        og.Controller.Keys.CONNECT: [
            ("OnPlaybackTick.outputs:tick", "CreateRenderProduct.inputs:execIn"),
            ("CreateRenderProduct.outputs:execOut", "RTSPHelper.inputs:execIn"),
            ("CreateRenderProduct.outputs:renderProductPath", "RTSPHelper.inputs:renderProductPath"),
        ],
    },
)
```

### Connecting a Client

Any standard RTSP client (such as VLC, `ffplay`, or GStreamer) can subscribe to the stream at `rtsp://<host>:<port><mountPath>`.

When connecting from another machine, replace `localhost` with the simulator host’s IP and make sure the port is reachable through any firewalls.

## Stream Parameters

The `RTSPCameraHelper` node exposes the following inputs:

| Input | Default | Description |
| --- | --- | --- |
| `renderProductPath` | — | Path of the render product whose `LdrColor` Arbitrary Output Variable (AOV) is streamed. Wire it to the `renderProductPath` output of `IsaacCreateRenderProduct` or set it to a pre-authored render product prim. |
| `port` | `8554` | TCP port the RTSP server listens on. Must be in `1`–`65535`. Each simultaneous stream needs a unique port. |
| `mountPath` | `/stream` | Path appended to the server URL (for example `/front`, `/cam_1`). Must start with `/`. |
| `useRawEncoding` | `false` | When `false`, frames are pre-encoded as H.264 in the render pipeline (NVENC) and Supplemental Enhancement Information (SEI) metadata is injected per frame. When `true`, raw RGBA CUDA buffers are streamed and the RTSP server encodes them. Refer to [Encoding Modes](Digital_Twin.md). |
| `enabled` | `true` | Toggle the stream at runtime. Setting it to `false` after attachment tears down the server and releases the port. |

## Encoding Modes

The writer supports two encoding paths, controlled by `useRawEncoding`:

### H.264 (Default, Recommended)

The render pipeline produces H.264-encoded bytes directly using NVENC and hands them to the RTSP server already compressed. This mode:

- Minimizes copies (no CPU readback, no double-encode).
- Supports per-frame SEI metadata. Refer to [Frame Metadata](Digital_Twin.md).
- Sends the simulation timestamp with each streamed frame so downstream consumers can align frames to the sim time.

Use this mode unless you have a specific reason to bypass NVENC.

### Raw

The writer streams uncompressed RGBA CUDA buffers and lets the RTSP server encode them internally.

The render product’s resolution is read from the CUDA buffer shape on the first frame. SEI metadata injection is **not** supported in raw mode.

## Streaming Multiple Cameras

To publish several cameras simultaneously, instantiate one `RTSPCameraHelper` per camera and give each helper a unique `port`. The `mountPath` can be shared across streams, but using a descriptive mount path per camera (such as `/front` and `/rear`) makes the URLs self-documenting:

```python
import omni.graph.core as og
import omni.kit.app
import omni.usd
from pxr import UsdGeom

ext_mgr = omni.kit.app.get_app().get_extension_manager()
ext_mgr.set_extension_enabled_immediate("isaacsim.core.nodes", True)
ext_mgr.set_extension_enabled_immediate("isaacsim.streaming.rtsp", True)

stage = omni.usd.get_context().get_stage()
UsdGeom.Camera.Define(stage, "/CameraFront")
UsdGeom.Camera.Define(stage, "/CameraRear")

og.Controller.edit(
    {"graph_path": "/MultiStreamGraph", "evaluator_name": "execution"},
    {
        og.Controller.Keys.CREATE_NODES: [
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("FrontRP", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("RearRP", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("FrontRTSP", "isaacsim.streaming.rtsp.RTSPCameraHelper"),
            ("RearRTSP", "isaacsim.streaming.rtsp.RTSPCameraHelper"),
        ],
        og.Controller.Keys.SET_VALUES: [
            ("FrontRP.inputs:cameraPrim", "/CameraFront"),
            ("FrontRP.inputs:width", 1280),
            ("FrontRP.inputs:height", 720),
            ("RearRP.inputs:cameraPrim", "/CameraRear"),
            ("RearRP.inputs:width", 1280),
            ("RearRP.inputs:height", 720),
            ("FrontRTSP.inputs:port", 8554),
            ("FrontRTSP.inputs:mountPath", "/front"),
            ("RearRTSP.inputs:port", 8555),
            ("RearRTSP.inputs:mountPath", "/rear"),
        ],
        og.Controller.Keys.CONNECT: [
            ("OnPlaybackTick.outputs:tick", "FrontRP.inputs:execIn"),
            ("OnPlaybackTick.outputs:tick", "RearRP.inputs:execIn"),
            ("FrontRP.outputs:execOut", "FrontRTSP.inputs:execIn"),
            ("RearRP.outputs:execOut", "RearRTSP.inputs:execIn"),
            ("FrontRP.outputs:renderProductPath", "FrontRTSP.inputs:renderProductPath"),
            ("RearRP.outputs:renderProductPath", "RearRTSP.inputs:renderProductPath"),
        ],
    },
)
```

The two streams above are addressable as `rtsp://localhost:8554/front` and `rtsp://localhost:8555/rear`. Each helper owns its own RTSP server, so a client connecting to one stream does not affect the other.

## Frame Metadata

In H.264 mode, each frame carries a Supplemental Enhancement Information (SEI) Network Abstraction Layer (NAL) unit with a JSON payload. The payload uses the fixed UUID `aa71e48f-0711-5d80-a247-cd31ca6fa49c`, derived from `isaacsim.streaming.rtsp.sei_metadata`, so consumers can identify and filter the metadata stream. The schema is:

```json
{
    "publish_sim_time_ns": 1500000000,
    "timestamp_iso8601": "2026-01-01T12:00:01.500Z",
    "timestamp": 1767268801500000000,
    "frame_num": 42
}
```

- `publish_sim_time_ns` — simulation time at frame capture, in nanoseconds. Reset to zero when the timeline stops and restarts.
- `timestamp_iso8601` — wall-clock timestamp anchored to the moment the RTSP server started, advanced by `publish_sim_time_ns`. Useful for correlating with logs and other wall-clock-stamped streams.
- `timestamp` — the same instant as `timestamp_iso8601`, expressed as nanoseconds since the Unix epoch.
- `frame_num` — monotonically increasing frame counter, starting at `1` and reset on detach.

Downstream tools that parse SEI NAL units (for example a custom `rtspsrc` callback in GStreamer, or NVIDIA DeepStream’s metadata API) can recover the payload by matching the UUID and decoding the JSON bytes.

## Attaching the Writer Directly

For workflows that already drive Replicator from Python and don’t need the OmniGraph layer (custom SDG scripts, batch jobs, headless services), `isaacsim.streaming.rtsp.RTSPStreamWriter` can be attached to a render product directly. The writer is registered with Replicator’s `WriterRegistry` on extension startup and accepts `port`, `mountPath`, `encoding`, `width`, and `height` parameters. Author the SRTX `LdrColor` `RenderVar` on the render product first via `isaacsim.streaming.rtsp.impl.render_var_utils.ensure_render_var_on_product`, then attach the writer:

```python
import omni.kit.app
import omni.replicator.core as rep
import omni.usd
from pxr import UsdGeom

ext_mgr = omni.kit.app.get_app().get_extension_manager()
ext_mgr.set_extension_enabled_immediate("isaacsim.core.nodes", True)
ext_mgr.set_extension_enabled_immediate("isaacsim.streaming.rtsp", True)

from isaacsim.streaming.rtsp import RTSPStreamWriter
from isaacsim.streaming.rtsp.impl.render_var_utils import ensure_render_var_on_product

stage = omni.usd.get_context().get_stage()
UsdGeom.Camera.Define(stage, "/Camera")

render_product = rep.create.render_product("/Camera", (1280, 720))

success, _rv_path = ensure_render_var_on_product(stage, render_product.path, "LdrColor", "h264")
if not success:
    raise RuntimeError(f"Failed to create LdrColor render var on {render_product.path}")

writer = RTSPStreamWriter(
    port=8554,
    mountPath="/stream",
    encoding="h264",
    width=1280,
    height=720,
)
writer.attach([render_product])
```

After attaching the writer, start Replicator capture or play the timeline to produce frames. The RTSP server starts when the writer receives the first frame.

## Server Lifecycle

The RTSP server starts the first time the writer receives a frame and stops when the writer detaches. `RTSPCameraHelper` ties this lifecycle to the timeline:

- **Play** — the action graph runs, the writer attaches to the render product, and the server starts on the first frame.
- **Stop** — the writer detaches, the server is torn down, and the port is released.
- **Setting** `enabled` **to** `false` — same effect as **Stop** for that helper.

If the RTSP server encounters an unrecoverable error during streaming (for example a connection failure or NVENC error), the writer logs the error, shuts down its server, and silently skips subsequent frames until the timeline restarts. This prevents a broken stream from spamming the log or blocking the simulation loop.

## Troubleshooting

**The stream URL refuses connections**

The RTSP server starts only after the first rendered frame. Press **Play** and confirm the timeline is advancing. If the writer logged a setup error (for example “render product has no resolution attribute”), the server never started. Check the carb log for details.

**Port already in use**

Another process (or another `RTSPCameraHelper` in the same scene) is already bound to the port. Pick a unique port per helper and verify that nothing else is listening with `ss -ltnp | grep 8554`.

**Stream stops mid-run and never recovers**

The writer enters a “failed” state on the first encoder or transport error, drops further frames silently, and waits for the timeline to restart. Stop and restart the timeline (or toggle `enabled`) to retry it.

**SEI metadata is missing**

SEI metadata is only injected in H.264 mode. Set `useRawEncoding` to `false` (the default).

---

<!-- page: digital_twin/troubleshooting | Digital Twin troubleshooting moved -->

# Digital Twin troubleshooting moved

The troubleshooting guidance from this page now lives with the tools it describes:

- [Occupancy Map troubleshooting](Digital_Twin.md).
- [Conveyor Belt troubleshooting](Digital_Twin.md).
