# Digital Twin

Source: Isaac Sim 6.1.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.1.0/)

- Asset Utilities
- Warehouse Creator Extension
- Conveyor Belt Utility
- Static Warehouse Assets
- Other Tools
- NVIDIA cuOpt
- Isaac Cortex: Overview
- Decider networks
- Behavior Examples: Peck Games
- Walkthrough: Franka Block Stacking
- Walkthrough: UR10 Bin Stacking
- Building Cortex Based Extensions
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

Add colliders and rigid-body properties to static warehouse assets.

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
| **Asset Root Path** | Local or Nucleus root folder containing the warehouse assets. Point this at your downloaded Isaac Sim assets folder for the fastest editor and generation experience. |
| **Cloud Assets URL** | HTTPS fallback used when **Asset Root Path** is unset or unreachable. |

**Note**

The **Cell Size**, **Wall Height**, and asset name settings depend on the asset pack you use. The default values match the Isaac Sim assets pack; for a custom pack, set the values manually. An asset pack is a collection of Center/Floor and Wall assets that share a variant system exposing every available option of each asset type as a reference. See the Modular Warehouse pack for an example of how to structure one.

For local performance, download the Isaac Sim assets pack (see [Latest Release](Installation.md)) and point **Asset Root Path** at `[Isaac Sim Assets Path]/Isaac/Environments/Modular_Warehouse_New/`. The block library palette and the warehouse generator both read from this location.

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

The conveyor belt standalone example demonstrates one such implementation. It is located in `standalone_examples/conveyor_belt`. To run the sample, use the NVIDIA Isaac Sim Python launcher (`python.sh` on Linux or `python.bat` on Windows). The entry point is `cb_app.py`:

```c++
./python.sh ./standalone_examples/conveyor_belt/cb_app.py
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

Isaac Sim comes with a multitude of assets for you to build your own application. Additionally, there are extra asset libraries provided by NVIDIA that you can use. Open **Window** > **Browsers** > **NVIDIA Assets**, and the window **NVIDIA Assets** will show, where you can browse for all content to build your environment.

Let’s start by setting up the warehouse building. click on the **+** Icon next to **Industrial**, then on **Buildings**, and select **Warehouse**. By dragging **Warehouse01** to the scene, you’ll load a reference to the asset on your stage. Alternatively, you can also [build a custom warehouse](Digital_Twin.md).

**Note**

If you drag on the viewport window, it will let you place it at an arbitrary position, If instead you want it placed at the origin or on a given xform, drag it into the *Stage* window on top of the desired Prim.

Depending on which assets you goals, you may find **NVIDIA Assets** that are currently on a centimeter scale. This is because **NVIDIA Assets** are created by our art team, while **Isaac Sim Assets** have been curated with intent. Be mindful of the units! When importing certain assets, you may need to manually scale them down to units of 0.01. To do this, select the asset prim, click on “Add Transform” on the Properties pane, and set the scale to 0.01 on all directions.

**Note**

You can add a 0.01 scale on the parent prim you are adding the assets to instead (for example create a prim at */World/Warehouse_Import* and always drag the assets into it), and then all assets will be imported already scaled.

Now you can add some shelves for empty shelves, or racks for shelves filled with boxes.

Any asset in **NVIDIA Assets** can be used to compose your scene, browse around the categories to find the asset you need, or search by name.

## Simulation Needs

These assets are purely visual, so any simulation needs you may have need to be authored on top of it. In that case, the recommendation is to create a new stage, and drag one single asset to it and perform the desired authoring as a variation of the original asset, and save it on your nucleus. Then, on your environment, drag the asset you saved that contains the modifications.

## SimReady Assets

Omniverse also contains a suite of [SimReady Assets](https://docs.omniverse.nvidia.com/simready/latest/index.html), which are assets curated for machine learning and digital twins. These assets come fully annotated for Semantic Labeling, and also contains a preset physics setup so you can get started with your digital twin operation. For more details, visit the [NVIDIA On Demand session: SimReady Specification](https://www.nvidia.com/en-us/on-demand/session/omniverse2020-om1742/?playlistId=playList-63b157fe-95fe-4b93-8b9b-d731be32ec29)

### Example

Let’s make a variation of WarehousePile_A04 that contains physics properties, with boxes being individual rigid bodies.

We start with a brand new Stage, and create an Xform under World with the name “Import”, and set its scale to 0.01

Then we drag the WarehousePile_A04 into it.

To simplify the tree, we can bring the imported prim at the root. Click on the Option button on the stage, and select Show Root, then drag WareHousePile_A04 on the Root, then right-click it, and select *Set as Default Prim*. Delete */World* and */Environment*. Next, select all children of */WareHousePile_A04*, and on the Properties pane, press **Add** > **Physics** > **Rigid Body with Colliders preset**. To see the effect of the rigid body API, add a ground plane by going to **Create** > **Physics** > **Ground Plane**, and start simulation. Try shift-click to drag one of the lower boxes, they should all fall over each other.

You can now go back to the previously saved asset to customize it to contain physics material properties, different mass properties, and so on. All changes will be stored locally and be applied on top of the original asset. To see the local changes, you can go to the Layer tab, right click the Root layer, and click on Edit.

You will see that the USD file opens in edit mode on your text editor, containing the reference to the original asset, and all “deltas” that are being applied to it.

---

<!-- page: digital_twin/index | Other Tools -->

# Other Tools

Tool Reference

## Warehouse Logistics

The warehouse logistics section covers using NVIDIA cuOpt for routing optimization. For tools to build warehouses and generate conveyor belt and static assets, see [Asset Utilities](Digital_Twin.md).

- [NVIDIA cuOpt](Digital_Twin.md)

## Cortex (deprecated)

**Warning**

[DEPRECATED]: The Cortex framework has been deprecated as of Isaac Sim 6.0.0 and will be removed in a future release. For behavior programming, migrate to open-source libraries such as [py_trees](https://py-trees.readthedocs.io/en/devel/) for behavior trees or [transitions](https://github.com/pytransitions/transitions) for finite state machines. See [State Machines for Robot Behavior](Robot_Simulation.md) for the replacement tutorials.

Cortex ties the robotics tooling of Isaac Sim together into a cohesive collaborative robotic system. The Cortex tutorials start with an overview of the core concepts and then steps through a series of examples of increasing sophistication.

- [Isaac Cortex: Overview](Digital_Twin.md)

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

<!-- page: cortex_tutorials/tutorial_cortex_1_overview | Isaac Cortex: Overview -->

# Isaac Cortex: Overview

Tutorial

**Warning**

[DEPRECATED]: The Cortex framework has been deprecated as of Isaac Sim 6.0.0 and will be removed in a future release. For behavior programming, migrate to open-source libraries such as [py_trees](https://py-trees.readthedocs.io/en/devel/) for behavior trees or [transitions](https://github.com/pytransitions/transitions) for finite state machines. See [State Machines for Robot Behavior](Robot_Simulation.md) for the replacement tutorials.

Cortex ties the robotics tooling of Isaac Sim together into a cohesive collaborative robotic system. Collaborative robotic systems are complex and it will take some iteration for us to get this right. We provide these tools to demonstrate where we’re headed and to give a sneak peak at the behavior programming model we’re developing.

## Tutorial Sequence

The Cortex tutorials start with an overview of the core concepts (this tutorial), and then step through a series of examples of increasing sophistication.

It’s best to step through the tutorials in order.

For more information, see Nathan Ratliff’s [Isaac Cortex GTC22 talk](https://www.nvidia.com/en-us/on-demand/session/gtcspring22-s42693/)

## Overview of Cortex

Industrial robots do productive work by leveraging the robot’s speed and repeatability. Integrators structure the world around the robots so highly scripted behavior becomes a useful part of the workcell and assembly line. But these robots are often programmed only to move through their joint motions, and are generally unaware of their surroundings. That makes them easy to script, but also extremely unsafe to be around. These fast moving, dangerous, machines usually live in cages for safety to separate them from human workers.

Collaborative robotic systems are fundamentally different. These robots are designed to work in close proximity with people, uncaged, on the long tail of problems that require more intelligence and dexterity than can be addressed currently by scripted industrial robots. They need to be inherently reactive and adapt quickly to their surroundings (especially when human co-workers are nearby). But at the same time, we need them to remain easily programmable since their value is in the diversity of applications they can support. Cortex is a framework built atop Isaac Sim designed to address these issues. Cortex aims to make developing intelligent collaborative robotic systems as easy as game development.

Collaborative robotic systems typically have perception modules streaming information into a world model, and the robot must decide which skills to execute at any given moment to progress toward accomplishing its task. Often there are many skills to choose from. The robot must decide when to pick up an object, when to open a door, when to press a button, and ultimately which skills or sequence of skills are most suited to accomplish these steps. We’re, therefore, faced with the problem of organizing the available policies and controllers into an easily accessible API, and enabling straightforward programming of these decisions. Additionally, we want to do this in a way that enables users to develop first in simulation, then straightforwardly connect to perception and real-robot controllers for controlling physical robots.

The Cortex pipeline (detailed in the next section) revolves around leveraging the simulator as the world model. Isaac Sim has an expressive world representation based on USD with PhysX built on it, so this world model is both a detailed database of state information and physically realistic.

To easily switch between simulation and reality, we need to be able to modularly remove the perception component and operate directly on simulated ground truth during development. We also need to easily switch between controlling just the simulated robot and streaming commands to an external robot. Moreover, the decision framework should support reactivity as a first class citizen. All of these requirements are innately supported by Cortex as described below.

**Advanced note**

Modern deep learning techniques often learn abstract latent spaces encoding world information, but that doesn’t remove the need for a central database of information. We’re still a ways away from end-to-end trained systems that are robust and transparent enough to be deployed in production as holistic solutions. Until then, real-world systems will have many parts including perception modules and many policies representing skills that we need to orchestrate into a complete system. Even if each of these individual parts benefit from abstract latent spaces and its own perceptual streams (for example, specialized skills with feedback), they still must be organized into a programmable coordinated system. Cortex is where the parts come together into a complete system.

### The Cortex Pipeline

Cortex centers around a 6 stage processing pipeline which is stepped every cycle at 60hz (see also the diagram in the figure above):

1. **Perception:** Sensory streams enter the perception module and are processed into information about both what is in the world and where those objects are.
2. **World modeling:** This information is written into our USD database. USD represents our world belief capturing all available information. Importantly, this world model is visualizable, giving a window into the robot’s mind.
3. **Logical state monitoring:** A collection of logical state monitors monitor the world and record the current logical state of the environment. Logical state includes discrete information such as whether a door is open or closed or whether a particular object is currently in the gripper.
4. **Decision making:** Based on the world model and logical state, the system needs to decide what to do. What to do is defined by what commands are available through the exposed command API (see next item and below). The most basic form of decision model is a state machine. We build state machines into a new form of hierarchical decision data structure called a Decider Network which is based on years of research into collaborative robotics system programming at NVIDIA.
5. **Command API (policies):** Behavior is driven by policies, and each policy is governed by a set of parameters. For example, motion with collision avoidance, is governed by sophisticated motion generation algorithms, but parameterized by motion commands that specify the target end-effector pose and the direction along which the end-effector should approach. Developers can expose custom command API for available policies to be accessed by the decision layer.
6. **Control:** And finally, low-level control synchronizes the internal robotic state with the physical robot for real time execution.

Layers 2 through 5 (world, logical, decisions, commands) operate on the belief model (the simulation running in the mind of the robot) and can be used entirely in simulation atop the Isaac Sim core API without any notion of physical (or simulated) reality. They enable complex systems to be designed in simulation first, focusing first on shaping the system’s behavior, before connecting to a physical (or simulated) world. Then perception can be added connecting into the world model via ROS and control can be added again connecting to the physical robot via ROS. Both of these stages can (and arguably should) be tested in simulation using simulated perception and control. For that purpose, we can use entirely separate simulated models with synthetic sensor data feeding into a real perception and control modules which will be running in practice. That allows us to adjust the noise characteristics, delays, and other real-world artifacts to profile and debug the end-to-end system thoroughly entirely before trying it in the physical world.

This concept of separate belief and sim (or real) worlds is fundamental to Cortex. Cortex operates on a simulation known as the belief (the mind of the robot). There may be a separate “external” simulation running as well which simulates the real world. Or (equivalently, as far as the belief simulation is concerned), the belief could be operating alongside the real physical world. Often we depict these two worlds with one robot in front of the other (see the figure above): the robot in front is the belief and the robot in back is the reality simulation.

There are two extensions associated with Cortex:

1. `Isaacsim.cortex.framework`: This extension handles the Cortex framework and base classes.
2. `isaacsim.cortex.behavior`: This extension handles the sample behaviors constructed with the framework.

Currently, the Cortex programming model works only with the standalone Python app workflow.

### A Basic Example

As an example, imagine you would like to have a robot arm follow a magical floating ball. In the world there is the robot, the ball, and a camera. Here is how the 6 stages of processing map to this robotics problem and world for each cycle:

1. **Perception:** An image is captured from the camera streamed and processed into the ball’s world transform, streamed as a `tf` via ROS to Cortex.
2. **World modeling:** The world is modeled in USD. The measured ball’s transform is recorded and made available to logical state monitors and behaviors which choose when and how frequently to synchronize the internal world model.
3. **Logical state monitoring:** A monitor is used to determine if the robot is gripping the ball. If the robot is gripping the ball the `has_ball` state is set to `True`, otherwise it is set to `False`.
4. **Decision making:** The ball’s current location, the robot’s current state, and the `has_ball` state are used in state machine to determine what the robot should do, either move towards the ball or do nothing.
5. **Command API:** If the robot should move towards the ball, the move towards the ball command is sent.
6. **Control:** Based on the commands received from the command API, low-level control commands are sent to the real robot via ROS.

## Command API

PhysX represents robots in generalized coordinates as what are called articulations. In Isaac Sim, we wrap those into an `Articulation` class which provides a nice API for commanding the joints of the articulation. Those joint commands correspond to low-level control commands. But often *policies* will govern subsets of those joints to provide skills. For instance, a Franka arm’s articulation has 9 degrees of freedom, 7 for the arm and one for each of the two fingers. However, arm control on the physical robot is separate from the gripper control, with the gripper commands being discrete (move to position at a given velocity, close until the fingers feel a force).

Cortex provides a `Commander` abstraction which operates on a subset of the articulation’s joints and exposes an interface to sending higher-level commands to a policy governing those joints. A robot in the Cortex model is an articulation which has an associated collection of commanders governing the joints. For instance, a `CortexFranka` robot has a `MotionCommander` encapsulating the RMPflow algorithm governing the arm joints and a `FrankaGripper` commander governing the hand joints. Commands can be sent to commanders either discretely or at every cycle, and they’re processed by the commander into low-level joint commands every cycle. For example, for the Franka, we can send a motion command (target pose with approach direction) and the commander will incrementally move the joints until it reaches that target. That target can either be changed every cycle (adapting to moving objects) or set just once; in either case, the motion commander will incrementally move the joints to the latest command.

The commanders along with their commands constitute the *command API* exposed for a given robot. For instance, if `robot` is a `CortexFranka` object, the two above mentioned commanders are exposed as `robot.arm` (the `MotionCommander`) and `robot.gripper` (the `FrankaGripper`), so anyone holding the `robot` object has access to the command APIs exposed by those commander objects. For instance, we can call `robot.arm.send(MotionCommand(target_pose))` or its convenience method `robot.arm.send_end_effector(target_pose)` to command the arm, and we can call methods such as `robot.gripper.close()` to command the gripper.

Information about the latest command and the latest articulation action (low-level joint command) is cached off in the commander and accessible by modules in the **control** layer for translating those commands to the physical robot.

See `CortexFranka` in `isaacsim.cortex.framework/isaacsim/cortex/framework/robot.py` as an example of how these tools come together.

## Note on Rotation Matrix Calculations

In many of the examples, especially the complete examples stepped through in [Walkthrough: Franka Block Stacking](Digital_Twin.md) and [Walkthrough: UR10 Bin Stacking](Digital_Twin.md) we perform calculations on the end-effector or block transforms to calculate targets. To understand those blocks of code, note that a rotation matrix can be interpreted as a frame in a particulate coordinate system. Specifically, each column of the rotation matrix is an axis of the frame.

This is convenient when the axes have semantic meaning, such as for the end-effector. The Franka’s end-effector frame is as shown in the following figure with the x-, y-, and z-axes depicted in red, green, and blue, respectively.

These x-, y-, and z-axes, as vectors in world coordinates, form the column vectors of the end-effector’s rotation matrix in world coordinates.

For instance, we might retrieve the end-effector’s rotation matrix and extract the corresponding axes using using:

```python
import isaacsim.cortex.framework.math_util as math_util

R = robot.arm.get_fk_R()
ax, ay, az = math_util.unpack_R(R)
```

And we can compute the rotation matrix (target) that has the z-axis pointing down and maintains the most similar y-axis using:

```python
import numpy as np

# Start with a z-axis pointing down. Project the end-effector's y-axis orthogonal to it (and
# normalize). Then construct the x-axis as the cross product.
target_az = np.array([0.0, 0.0, -1.0])
target_ay = math_util.normalized(math_util.proj_orth(ay, target_az))
target_ax = np.cross(target_ay, target_az)

# Pack the axes into the columns of a rotation matrix.
target_R = math_util.pack_R(target_ax, target_ay, target_az)
```

This type of math is common and can be understood as basic geometric manipulations to an orthogonal frame.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: cortex_tutorials/tutorial_cortex_2_decider_networks | Decider networks -->

# Decider networks

Tutorial

**Warning**

[DEPRECATED]: The Cortex framework has been deprecated as of Isaac Sim 6.0.0 and will be removed in a future release. For behavior programming, migrate to open-source libraries such as [py_trees](https://py-trees.readthedocs.io/en/devel/) for behavior trees or [transitions](https://github.com/pytransitions/transitions) for finite state machines. See [State Machines for Robot Behavior](Robot_Simulation.md) for the replacement tutorials.

This tutorial steps through the basics of decider networks and demonstrates the concepts with some simple examples. Decider networks, as a class of decision tools, include state machines, and we include some examples of how to construct state machines using our built in tooling.

In all command line examples, we use the abbreviation `isaac_python` for the Isaac Sim python script (`<isaac_sim_root>/python.sh` on Linux and `<isaac_sim_root>\python.bat` on Windows). The command lines are written relative to the working directory `standalone_examples/deprecated/api/isaacsim.cortex.framework`.

Each example will launch Isaac Sim without playing the simulation. Press play to run the simulation and behavior.

Related tutorials: [Behavior Examples: Peck Games](Digital_Twin.md) steps through scripting a series of simple games for the Franka robot, building off the concepts presented here. The tutorial emphasizes some of the limitations of state machines and illustrates how decider networks simplify the development of reactive behaviors. Likewise, [Walkthrough: Franka Block Stacking](Digital_Twin.md) walks through a complete demo of how decider networks and state machines are used to develop an interactive block stacking behavior for the Franka.

## Basics of decider networks

All behaviors in Cortex are decider networks. This section describes decider networks and covers the basics of the framework tooling for implementing them. We also show how to implement state machines using the framework.

### Decision framework tooling

A decider network is similar to a decision tree (although not strictly a tree, as described below), but with a notion of statefulness. The full *decision framework* is implemented in `isaacsim.cortex.framework/isaacsim/cortex/framework/df.py`. The decider network is represented by the `DfNetwork` class.

Decider networks are formally directed acyclic graphs of `DfDecider` nodes. One node is designated the *root*, and *leaf* nodes are nodes with no children. Each decider node’s job is to choose among its children. This choice is made by the decider node’s `decide()` method. Every step of the behavior (generally at 60hz, one step per physics step) the decider network algorithm traces from the root down to a leaf following the sequence of decisions made by the decider nodes encountered along the way.

The decider network is represented by the `DfNetwork` class. The root is passed into the `DfNetwork` object on construction along with a custom *context* object which handles monitoring logical state and gives each decider node access to the command API. Each decider node can access the context object as `self.context` during execution.

Context objects derive from `DfLogicalState` which provides an API for adding logical state monitors. Logical state monitors are simply functions that take the context object as input (e.g. member functions of the context object are common); they’re called once every cycle in the order they’re added. The context object also generally provides access to the robot’s command API. See for instance `DfContext` the behavior tools in the module `isaacsim.cortex.framework/isaacsim/cortex/framework/dfb.py`. The `DfContext` is a common base class which additionally provides access to the robot along with its command API.

Here’s a simple example:

```python
import time

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

from isaacsim.cortex.framework.cortex_world import CortexWorld
from isaacsim.cortex.framework.df import DfDecider, DfDecision, DfNetwork
from isaacsim.cortex.framework.dfb import DfBasicContext
from isaacsim.cortex.framework.robot import add_franka_to_stage


class CustomContext(DfBasicContext):
    def __init__(self, robot):
        super().__init__(robot)

    def reset(self):
        # Called before the behavior is run. This is where logical state can be initialized.
        self.has_work = False

    def monitor_work(self):
        # Set the self.has_work logical state member if there's currently work to do.
        pass


class GoHome(DfDecider):
    def __init__(self):
        pass


class DoWork(DfDecider):
    def __init__(self):
        pass


class Dispatch(DfDecider):
    def __init__(self):
        super().__init__()
        self.add_child("go_home", GoHome())
        self.add_child("do_work", DoWork())

    def decide(self):
        # The decide method has access to the context object
        if self.context.has_work:
            return DfDecision("do_work")
        else:
            return DfDecision("go_home")


world = CortexWorld()
robot = world.add_robot(add_franka_to_stage(name="franka", prim_path="/World/franka"))
world.scene.add_default_ground_plane()

decider_network = DfNetwork(Dispatch(), context=CustomContext(robot))
world.add_decider_network(decider_network)

start_time = time.time()
world.run(simulation_app, is_done_cb=lambda: time.time() - start_time > 10)
simulation_app.close()
```

The section at the bottom illustrates how to create a world, add a robot and behavior, and run it. See `isaacsim.cortex.framework/isaacsim/cortex/framework/cortex_world.py` for more information on the cortex world and its API. Its stepped automatically from `world.run(simulation_app)` in a standard loop runner. Stepping the world processes the logical state, decision (behavior), and command API (policy) layers of the Cortex pipeline:

```python
def step(self, render: bool = True, step_sim: bool = True) -> None:
    if self._task_scene_built:
        ...
        if self.is_playing():
            # Cortex pipeline: Process logical state monitors, then make decisions based on that
            # logical state (sends commands to the robot's commanders), and finally step the
            # robot's commanders to handle those commands.
            for ls_monitor in self._logical_state_monitors.values():
                ls_monitor.pre_step()
            for behavior in self._behaviors.values():
                behavior.pre_step()
            for robot in self._robots.values():
                robot.pre_step()
        ...
```

The `world.add_decider_network(decider_network)` automatically adds a logical state monitor which calls the context object’s monitors and adds a behavior which steps the decider network. More generally, logical state monitors can be added using `world.add_logical_state_monitor(...)` and behaviors can be added using `world.add_behavior(...)`.

### Statefulness of decider nodes and state machines

Every cycle, the decider network algorithm traces from the root to a leaf creating an execution path (the sequence of decider nodes visited). (See the above figure.) From cycle to cycle it keeps track of the execution path and uses the previous path to determine whether the decider nodes are making the same decisions as before, or making different decisions. Each decide node has an `enter()` and `exit()` method, and every time a new branch to a leaf is chosen, `exit()` is called on the branch no longer taken in reverse order from the leaf to the branching point, and `enter()` is called along the new branch in the order the new decider nodes are visited. The full decider node API is

```python
class DfDecider(DfBindable):
    ...

    def enter(self):
        pass

    def decide(self):
        pass

    def exit(self):
        pass
```

`enter()` is called (along with `decide()`) only when the decider node is entered in the sense defined above. As long as the execution path to this node remains consistent from step to step, only `decide()` is called. Once it’s no longer reached, `exit()` is called. (`DfBindable` indicates that objects of this type will be able to access the custom context object as `self.context` during execution.)

These concepts are analogous to the entry and exit concepts of state machines. The decision framework provides a `DfState` base class for defining state machines with an analogous API:

```python
class DfState(DfBindable):
    ...

    def enter(self):
        pass

    def step(self):
        pass

    def exit(self):
        pass
```

`enter()` is called on entry to the state, `step()` is called while in the state, and `exit()` is called when the state is exited. The `step()` method indicates the state machine transition through its return value. E.g. returning `self` will transition back to itself, and returning `None` will transition to the terminal “do nothing” state. More generally, state transitions to new states are implemented by returning a reference to that state object.

Since the concepts of entry, step/decide, and exit align between state machines and decider nodes they are compatible within the decision framework. A `DfStateMachineDecider` is a decider node which takes a start state of a state machine on construction and runs the state machine. The decider node’s `enter()` method resets the state machine to the start state and the `decide()` method steps the state machine.

One common use case is the sequential state machine. If `State1`, `State2`, and `State3` are each `DfState` objects which transition to themselves while doing work and terminate (transition to `None`) when finished, we can string them together into a sequential state machine using `DfStateSequence([State1(), State2(), State3()])`. A `DfStateSequence` is itself a `DfState` object which transitions back to itself, making it a hierarchical state machine. Internally, it runs the states in sequence, transitioning to the next state whenever a state terminates. We can loop the sequence using `DfStateSequence([State1(), State2(), State3()], loop=True)`

We can create a decider network that runs this state machine using:

```python
state = DfStateSequence([State1(), State2(), State3()], loop=True)
decider_network = DfNetwork(DfStateMachineDecider(state), context=DfContext(robot))
```

To see a complete example of using a looping sequential state machine run:

```bash
isaac_python example_command_api_main.py
```

The robot will move the end-effector to a fixed target and maintain that target while changing the nullspace arm configuration and opening and closing the gripper.

## Simple follow example

Run the follow example:

```bash
isaac_python follow_example_main.py
```

It’ll launch the robot with a sphere at the end-effector. Select the sphere and drag it around with the Move gizmo.

We’ll modify this simple example below. The final modified code is shown in `follow_example_modified_main.py` for reference.

### Add an end-effector monitor

Currently, the decider network is created with just the default context object `DfContext`. We’ll modify it to include a logical state monitor that monitors whether the end-effector has converged.

Add the following code

```python
class FollowContext(DfContext):
    def __init__(self, robot):
        super().__init__(robot)
        self.reset()

        self.add_monitors([FollowContext.monitor_end_effector, FollowContext.monitor_diagnostics])

    def reset(self):
        self.is_target_reached = False

    def monitor_end_effector(self):
        eff_p = self.robot.arm.get_fk_p()
        target_p, _ = self.robot.follow_sphere.get_world_pose()
        self.is_target_reached = np.linalg.norm(target_p - eff_p) < 0.01

    def monitor_diagnostics(self):
        print("is_target_reached: {}".format(self.is_target_reached))
```

Then modify the creation of the decider network to use this context object.

```python
# It used to have context=DfContext(robot). Now we use the custom FollowContext class.
world.add_decider_network(DfNetwork(DfStateMachineDecider(FollowState()), context=FollowContext(robot)))
```

Run the example again, and you’ll see `is_target_reached: <val>` printed out where `<val>` is `False` when the end-effector is away from the target and `True` when it reaches the target.

### Setup automatic action on the monitored logical state

Adding the end-effector monitor toggles the `is_target_reached` logical state, but doesn’t do anything with it. Now we’ll add a second monitor to the `FollowContext` class to automatically open and close the gripper based on whether the end-effector is at the target.

```python
class FollowContext(DfContext):
    def __init__(self, robot):
        super().__init__(robot)
        self.reset()

        # New: add FollowContext.monitor_gripper to the monitor list
        self.add_monitors(
            [FollowContext.monitor_end_effector, FollowContext.monitor_gripper, FollowContext.monitor_diagnostics]
        )

    def reset(self):
        self.is_target_reached = False

    def monitor_end_effector(self):
        eff_p = self.robot.arm.get_fk_p()
        target_p, _ = self.robot.follow_sphere.get_world_pose()
        self.is_target_reached = np.linalg.norm(target_p - eff_p) < 0.01

    # New: Implement monitor_gripper()
    def monitor_gripper(self):
        if self.context.is_target_reached:
            self.robot.gripper.close()
        else:
            self.robot.gripper.open()

    def monitor_diagnostics(self):
        print("is_target_reached: {}".format(self.is_target_reached))
```

This will close the gripper once the target’s been reached and open it when it’s not.

Run the example again and play with the sphere target. If you move the target away from the end-effector, you’ll see the gripper open and the end-effector each toward the target. Once the target is reached, the gripper will close.

## Simple state machine

Run the following to launch an example of a simple state machine.

```bash
isaac_python franka_examples_main.py --behavior=simple_state_machine
```

You’ll see the robot move its end-effector up and down moving between two pre-specified points.

## Simple decider network

Run the following to launch an example of a simple state machine.

```bash
isaac_python franka_examples_main.py --behavior=simple_decider_network
```

You’ll see “<middle>” printed in the console. Select the `/World/motion_commander_target` prim in the stage listing and select the Move gizmo. Move the end-effector to the left and right. When it enters the left region (from the user’s perspective) it’ll print out “<left>”; when it moves back into the middle region it’ll print out “<middle>”; and when it moves into the right region it’ll print out “<right>”.

Note that this example additionally demonstrates passing parameters to a decider node.

```python
class Dispatch(DfDecider):
    def __init__(self):
        super().__init__()
        self.add_child("print_left", PrintAction("<left>"))
        self.add_child("print_right", PrintAction("<right>"))
        self.add_child("print", PrintAction())

    def decide(self):
        if self.context.is_middle:
            return DfDecision("print", "<middle>")  # Send parameters down to generic print.

        if self.context.is_left:
            return DfDecision("print_left")
        else:
            return DfDecision("print_right")
```

## Running other behaviors

Any of the behaviors listed in `isaacsim.cortex.behaviors/isaacsim/cortex/behaviors/franka` can be loaded with this `franka_examples_main.py` example.

The full command line is

```bash
isaac_python franka_examples_main.py --behavior=<behavior_name>
```

with `<behavior_name>` set to any of the following

```bash
block_stacking_behavior
peck_state_machine
peck_decider_network
peck_game
simple_state_machine
simple_decider_network
```

Alternatively, you can load behaviors directly from their Python module:

```bash
isaac_python franka_examples_main.py --behavior=<path_to_behavior>
```

This tutorial stepped through the last two “simple” behaviors. The `peck_state_machine`, `peck_decider_network` and `peck_game` behaviors will be covered in [Behavior Examples: Peck Games](Digital_Twin.md), and the `block_stacking_behavior` is walked through in detail in [Walkthrough: Franka Block Stacking](Digital_Twin.md).

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: cortex_tutorials/tutorial_cortex_3_example_peck_games | Behavior Examples: Peck Games -->

# Behavior Examples: Peck Games

Tutorial

**Warning**

[DEPRECATED]: The Cortex framework has been deprecated as of Isaac Sim 6.0.0 and will be removed in a future release. For behavior programming, migrate to open-source libraries such as [py_trees](https://py-trees.readthedocs.io/en/devel/) for behavior trees or [transitions](https://github.com/pytransitions/transitions) for finite state machines. See [State Machines for Robot Behavior](Robot_Simulation.md) for the replacement tutorials.

This tutorial shows how to design simple behaviors and explores the tradeoffs between state machines and decider networks. It steps through two implementations of a simple ground-pecking behavior with the Franka robot where the robot must peck around the blocks. The first implementation uses a state machine and is unable to react to blocks moved in front of its path. We fix that issue in the second implementation with a simple decider network that internally leverages parts of the original state machine. The state machine is effectively the same, but the higher-level decider can preempt the state machine as needed for reactivity. Finally, we implement a reactive pick game using a pure decider network. In that final example, we demonstrate the utility of the custom context object and its monitors.

In all command line examples, we use the abbreviation `isaac_python` for the Isaac Sim python script (`<isaac_sim_root>/python.sh` on Linux and `<isaac_sim_root>\python.bat` on Windows). The command lines are written relative to the working directory `standalone_examples/deprecated/api/isaacsim.cortex.framework`.

Each example will launch Isaac Sim without playing the simulation. Press play to run the simulation and behavior.

## Designing reactivity using decider networks

We start with a simple behavior that has the robot peck at the ground avoiding regions occupied by blocks.

### State machine implementation

The `peck_state_machine` module implements this simple peck behavior as a state machine. Run the behavior using:

```bash
isaac_python franka_examples_main.py --behavior=peck_state_machine
```

The Franka robot will peck at the ground avoiding the blocks. You can move the blocks around to see how that affects where the robot chooses to peck.

The implementation is straightforward:

```python
class PeckState(DfState):
    ...

    def enter(self):
        # On entry, sample a target.
        target_p = self.sample_target_p_away_from_obs()
        target_q = make_target_rotation(target_p)
        self.target = PosePq(target_p, target_q)
        approach_params = ApproachParams(direction=np.array([0.0, 0.0, -0.1]), std_dev=0.04)
        self.context.robot.arm.send_end_effector(self.target, approach_params=approach_params)

    def step(self):
        target_dist = np.linalg.norm(self.context.robot.arm.get_fk_p() - self.target.p)
        if target_dist < 0.01:
            return None  # Exit
        return self  # Keep going


def make_decider_network(robot):
    root = DfStateMachineDecider(
        DfStateSequence(
            [DfCloseGripper(width=0.0), PeckState(), DfTimedDeciderState(DfLift(height=0.05), activity_duration=0.25)],
            loop=True,
        )
    )
    return DfNetwork(root, context=PeckContext(robot))
```

With the simple state machine implementation, however, there’s an error case in reactivity. Try moving a block directly into the path of a current peck. The behavior will hang trying unsuccessfully to get the end-effector to the target.

The state machine chooses the target on entry and keeps it fixed throughout the behavior. It, therefore, doesn’t react to the changing environment. State machines, by themselves, aren’t great at modeling reactive behavior. We’ll use decider networks to fix this problem.

### Decider network implementation

The `peck_decider_network` module augments this simple peck behavior by adding a reactive `Dispatch` decider node. Run the behavior using:

```bash
isaac_python franka_examples_main.py --behavior=peck_decider_network
```

The decider network uses a logical state monitor to monitor whether there’s a block that would prevent the end-effector from reaching the current peck target. If there is, it triggers the system to re-choose the target.

```python
class PeckContext(DfContext):
    def __init__(self, robot):
        super().__init__(robot)
        self.robot = robot
        self.reset()
        self.add_monitors([PeckContext.monitor_active_target_p])

        def reset(self):
            self.is_done = True
            self.active_target_p = None

        # Monitor whether a block is too close to the active target.
        def monitor_active_target_p(self):
            if self.active_target_p is not None and self.is_near_obs(self.active_target_p):
                self.is_done = True

        # Called by a special state at the end of the peck behavior.
        def set_is_done(self):
            self.is_done = True

    ...


class PeckState(DfState):
    def enter(self):
        target_p = self.context.active_target_p
        target_q = make_target_rotation(target_p)
        self.target = PosePq(target_p, target_q)
        approach_params = ApproachParams(direction=np.array([0.0, 0.0, -0.1]), std_dev=0.04)
        self.context.robot.arm.send_end_effector(self.target, approach_params=approach_params)

    def step(self):
        # Send the command each cycle so exponential smoothing will converge.
        target_dist = np.linalg.norm(self.context.robot.arm.get_fk_p() - self.target.p)
        if target_dist < 0.01:
            return None  # Exit
        return self  # Keep going


class Dispatch(DfDecider):
    def __init__(self):
        super().__init__()

        self.add_child("choose_target", ChooseTarget())
        self.add_child(
            "peck",
            DfStateMachineDecider(
                DfStateSequence(
                    [
                        CloseGripper(),
                        PeckState(),
                        DfTimedDeciderState(DfLift(height=0.05), activity_duration=0.25),
                        DfWriteContextState(lambda context: context.set_is_done()),
                    ]
                )
            ),
        )

    def decide(self):
        if self.context.is_done:
            return DfDecision("choose_target")
        else:
            return DfDecision("peck")


def make_decider_network(robot):
    return DfNetwork(Dispatch(), context=PeckContext(robot))
```

Note that the top-level `Dispatch()` decider can immediately preempt the sequential “peck” state machine if the monitor `monitor_active_target_p()` detects a block to close to the target.

Try moving the block under the end-effector. This time, every time the block gets too close to the end-effector’s target, it immediately chooses a different target.

## Designing logical state contexts

Now let’s implement a simple game where the robot pecks the block that’s most recently been moved. We use decider networks to make it simple to program reactivity to the block movements. This example demonstrates how simple behaviors can be when the logical state is sufficiently modeled by the context object.

The behavior is implemented in `peck_game`. Run the behavior using:

```bash
isaac_python franka_examples_main.py --behavior=peck_game
```

The `PeckContext` class handles monitoring block movement and setting the latest active target accordingly. It also monitors whether the end-effector is close to the block which is useful in deciding whether the robot needs to lift away from the block before moving to it’s next target.

```python
class PeckContext(DfLogicalState):
    def __init__(self, robot):
        super().__init__()
        self.robot = robot

        self.monitors = [
            PeckContext.monitor_block_movement,
            PeckContext.monitor_active_target_p,
            PeckContext.monitor_active_block,
            PeckContext.monitor_eff_block_proximity,
            PeckContext.monitor_diagnostics,
        ]
```

Given the logical state monitored by the context object, the main logic can be concisely written as the following `Dispatch` decider node:

```python
class Dispatch(DfDecider):
    def enter(self):
        self.add_child("peck", PeckAction())
        self.add_child("lift", DfLift(height=0.1))
        self.add_child("go_home", make_go_home())

    def decide(self):
        if self.context.is_eff_close_to_inactive_block:
            return DfDecision("lift")

        if self.context.has_active_block:
            return DfDecision("peck")

        # If we aren't doing anything else, always just go home.
        return DfDecision("go_home")
```

In words, it reasons according to the following rules: If the end-effector is close to an inactive block, we need to just lift away from it (it’s too close). Otherwise, if there’s an active block, move to peck it. If no block is active, go home. This `decide()` method is ticked every cycle so immediately once the active block monitor notices a block has moved, it acts on it.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: cortex_tutorials/tutorial_cortex_4_franka_block_stacking | Walkthrough: Franka Block Stacking -->

# Walkthrough: Franka Block Stacking

Tutorial

**Warning**

[DEPRECATED]: The Cortex framework has been deprecated as of Isaac Sim 6.0.0 and will be removed in a future release. For behavior programming, migrate to open-source libraries such as [py_trees](https://py-trees.readthedocs.io/en/devel/) for behavior trees or [transitions](https://github.com/pytransitions/transitions) for finite state machines. See [State Machines for Robot Behavior](Robot_Simulation.md) for the replacement tutorials.

This tutorial walks through a complete reactive block stacking application. This example builds the scene entirely using the Isaac Sim core Python API and runs the behavior. See [Walkthrough: UR10 Bin Stacking](Digital_Twin.md) for an example of designing a behavior for an existing USD environment.

In all command line examples, we use the abbreviation `isaac_python` for the Isaac Sim python script (`<isaac_sim_root>/python.sh` on Linux and `<isaac_sim_root>\python.bat` on Windows). The command lines are written relative to the working directory `standalone_examplesomni/api/isaacsim.cortex.framework`.

Run the following demo

```bash
isaac_python franka_examples_main.py --behavior=block_stacking_behavior
```

Press play once Isaac Sim has started up. You’ll see the Franka block stacking demo running.

This tutorial will step through the demo.

The environment has a Franka robot with a set of 4 blocks of different colors. Its goal is to stack the blocks into a tower in a pre-defined order. This behavior is reactive and robust to user interaction. Users can move the blocks as shown in the video and the robot will adapt as needed to continue progressing toward its goal.

## Block stacking decider network

The decider network is shown in the figure below.

In words, the dispatch revolves around the state of the tower and the gripper. If the tower’s done, then go home. If there’s more work to do, if there’s a block in the gripper, place it somewhere. Otherwise, if there’s no block in the gripper, acquire a block. At the next level down, it decides where to place the block and which block to acquire. The pick block and place at target decider nodes (action nodes) are the same in all cases and key off parameters passed in from the decider nodes one level up.

## Top-level dispatch

The behavior is constructed as a decider network:

```python
def make_decider_network(robot):
    return DfNetwork(
        BlockPickAndPlaceDispatch(), context=BuildTowerContext(robot, tower_position=np.array([0.25, 0.3, 0.0]))
    )
```

with top-level dispatch decider node `BlockPickAndPlaceDispatch`. The dispatch decider node’s implementation is simple, directly modeling the logic shown in the above diagram:

```python
class BlockPickAndPlaceDispatch(DfDecider):
    def __init__(self):
        super().__init__()
        self.add_child("pick", make_pick_rlds())
        self.add_child("place", make_place_rlds())
        self.add_child("go_home", GoHome())

    def decide(self):
        ct = self.context
        if ct.block_tower.is_complete:
            return DfDecision("go_home")

        if ct.is_gripper_clear:
            return DfDecision("pick")
        else:
            return DfDecision("place")
```

If the tower’s complete, then go home. Otherwise, there’s more to do with the tower. If there’s nothing in the gripper (gripper clear) then pick up a block. Otherwise, there’s a block in the gripper, and place it somewhere. The rest is about both choosing what to pick or where to place the current block, and how to perform this specific action.

Each of these decisions map to the children setup on construction. Both the pick and place behaviors are modeled as `DfRldsDecider` nodes as described next.

## Robust Logical Dynamical Systems (RLDS)

Both the pick and place behaviors are modeled as Robust Logical Dynamical Systems (RLDS). See the [RLDS paper on ArXiv](https://arxiv.org/abs/1908.01896). An RLDS is a sequence of behaviors, each of which has a entry condition on the logical state defining whether it’s runnable. The RLDS algorithm steps backward from the last behavior in the sequence checking each node’s runnability condition. It executes the first (most distal) behavior that says it’s runnable. In that sense, the more distal the behavior, the higher the priority. The sequence is known as its *priority sequence*.

See `class DfRldsDecider` for the RLDS implementation as a decider node. The `decide()` method implements the reverse sweep through the RLDS sequence. See also Nathan Ratliff’s [Isaac Cortex GTC22 talk](https://www.nvidia.com/en-us/on-demand/session/gtcspring22-s42693/) for additional details on RLDSs.

### The pick RLDS decider

The pick RLDS decider has three behaviors in its priority sequence.

```python
def make_pick_rlds():
    rlds = DfRldsDecider()
    ...
    rlds.append_rlds_node("reach_to_block", reach_to_block_rd)
    rlds.append_rlds_node("pick_block", PickBlockRd())
    rlds.append_rlds_node("open_gripper", open_gripper_rd)  # Always open the gripper if it's not.

    return rlds
```

It’s most intuitive to read these nodes in reverse since that’s the order they’re processed by the RLDS algorithm. In order of highest priority to lowest priority (reverse order) we have:

1. **Open gripper:** If the gripper isn’t open, the highest priority action is to open the gripper.
2. **Pick block:** To get here, the gripper must be open. If the block is between the fingers, pick it.
3. **Reach to block:** To get here, the gripper is open but not at the block yet. Reach toward the block.

Each node in the sequence executes an action designed to drive the system toward satisfying the runnable condition of the next behavior in the sequence.

The decision of which block to pick is handled by the `reach_to_block_rd` node. It’s constructed in the section of code hidden by the `...` above:

```python
open_gripper_rd = OpenGripperRd(dist_thresh_for_open=0.15)
reach_to_block_rd = ReachToBlockRd()
choose_block = ChooseNextBlock()
approach_grasp = DfApproachGrasp()

reach_to_block_rd.link_to("choose_block", choose_block)
choose_block.link_to("approach_grasp", approach_grasp)
```

It first chooses the block in a `choose_block` node, then passes the chosen block as parameters down to `approach_grasp`. `ChooseNextBlock` itself has two possible children `ChooseNextBlockForTowerBuildUp` and `ChooseNextBlockForTowerTeardown`, and the decision is made based on whether the stack is currently in the right order.

### The place RLDS decider

The place RLDS decider is similar in nature to the pick decider:

```python
def make_place_rlds():
    rlds = DfRldsDecider()
    rlds.append_rlds_node("reach_to_placement", ReachToPlacementRd())
    rlds.append_rlds_node("place_block", PlaceBlockRd())
    return rlds
```

Again, `ReachToPlacementRd` itself decides where to place base on the current logical state of the tower.

### Pick and place atomic actions

The `pick_block` node is itself an state machine implemented by the `PickBlockRd` node. Its state sequence is built on construction:

```python
class PickBlockRd(DfStateMachineDecider, DfRldsNode):
    def __init__(self):
        # This behavior uses the locking feature of the decision framework to run a state machine
        # sequence as an atomic unit.
        super().__init__(
            DfStateSequence(
                [
                    DfSetLockState(set_locked_to=True, decider=self),
                    DfTimedDeciderState(DfCloseGripper(), activity_duration=0.5),
                    DfTimedDeciderState(Lift(0.1), activity_duration=0.25),
                    DfWriteContextState(lambda ctx: ctx.mark_block_in_gripper()),
                    DfSetLockState(set_locked_to=False, decider=self),
                ]
            )
        )

    ...
```

The state machine shouldn’t be interrupted to ensure successful grasps, so we make it atomic, by locking the decider network in the beginning and unlocking it in the end. Locking the decider network ensures that the decision path from the root to this node remain the same until it’s unlocked. If we didn’t do that, the higher-level dispatch could preempt this node half way through and prevent a successful pick. This model is the reverse of most other frameworks to promote reactivity. Everything is preemptable unless it’s specifically locked.

The full sequence for a pick is

1. Lock the decider network so the pick behavior is atomic.
2. Close the gripper for .5 seconds.
3. Lift for .25 seconds.
4. Mark the block as being in the gripper.
5. Unlock the decider network.

Much of this behavior is simply a timed sequence. If for any reason it’s unsuccessful, the decider network will be reactive to that at a higher level and recover. So we can model this behavior as simply a blind behavior that executes at the right time. It records its belief (that the block is in the gripper), but the context will continue to monitor whether that’s true.

The `PlaceBlockRd` is another atomic sequential state machine similar to the pick state machine:

```python
class PlaceBlockRd(DfStateMachineDecider, DfRldsNode):
    def __init__(self):
        # This behavior uses the locking feature of the decision framework to run a state machine
        # sequence as an atomic unit.
        super().__init__(
            DfStateSequence(
                [
                    DfSetLockState(set_locked_to=True, decider=self),
                    DfTimedDeciderState(DfOpenGripper(), activity_duration=0.5),
                    DfTimedDeciderState(Lift(0.15), activity_duration=0.35),
                    DfWriteContextState(lambda ctx: ctx.clear_gripper()),
                    DfWriteContextState(set_top_block_aligned),
                    DfTimedDeciderState(DfCloseGripper(), activity_duration=0.25),
                    DfSetLockState(set_locked_to=False, decider=self),
                ]
            )
        )
```

This state sequence includes opening, lifting, writing logical state, and closing the gripper. Note that `set_top_block_aligned` marks an `is_aligned` flag in the block. In this demo we don’t do anything with that flag, but in a real-world system implementation, we would likely have two behaviors, a place behavior, then an align behavior. Placement might be inaccurate, so on initial placement the `is_aligned` flag is `False`. Then the decider would see that and run a pinch alignment behavior which results in `is_aligned` being set to `True`. This a good example of logical state that’s unobservable. Perception modules might not be accurate enough to fully detect whether the block is misaligned, but pinching the block we know will align it to higher precision. So we can run that behavior, and simply mark that it’s been run.

In this example, keep the `is_aligned` logical state in there, but for brevity we don’t implement the pinch alignment behavior.

## Logical state context

All of these behaviors are supported by the logical state information extracted by the `BuildTowerContext`. The easiest way to understand what information the context extracts as logical state is to look at the collection of logical state monitors it uses:

```python
class BuildTowerContext(DfContext):
    ...

    def __init__(self, robot, tower_position):
        ...
        self.monitors = [
            BuildTowerContext.monitor_perception,
            BuildTowerContext.monitor_block_tower,
            BuildTowerContext.monitor_gripper_has_block,
            BuildTowerContext.monitor_suppression_requirements,
            BuildTowerContext.monitor_diagnostics,
        ]
```

In order, the set of monitors are:

1. **Monitor perception:** Periodically sync measured block transforms to the belief blocks. Syncing is suppressed when the block is in the end-effector and the measured transform is within a radius of the belief. Since the block is moving, we expect the belief to be more accurate during this period than perception, but it’s still reactive to the block falling from the gripper.
2. **Monitor block tower:** Based on the positions of the blocks, it infers what the current state of the block tower is and populates the `block_tower` data structure appropriately. Decider nodes can query the state of the block tower using that data structure and it will always reflect the current state.
3. **Monitor gripper has block:** Monitors whether there’s a block in the gripper. There’s an interaction between this monitor and the pick behavior. The pick behavior will seed the belief that there’s a block in the gripper since that was the intent, and this monitor simply verifies that it’s true.
4. **Monitor suppression requirements:** Generally, collision avoidance is active between the robot and the blocks (especially important to avoid knocking the tower down). But the robot needs to interact with the blocks when picking and placing. This monitor automatically suppresses collisions when interaction with blocks is expected.
5. **Monitor diagnostics:** Prints some information about the logical state at a readable (throttled) rate.

The information collected by the logical state monitors is everything needed for the decider network to make robust reactive decisions.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: cortex_tutorials/tutorial_cortex_5_ur10_bin_stacking | Walkthrough: UR10 Bin Stacking -->

# Walkthrough: UR10 Bin Stacking

Tutorial

**Warning**

[DEPRECATED]: The Cortex framework has been deprecated as of Isaac Sim 6.0.0 and will be removed in a future release. For behavior programming, migrate to open-source libraries such as [py_trees](https://py-trees.readthedocs.io/en/devel/) for behavior trees or [transitions](https://github.com/pytransitions/transitions) for finite state machines. See [State Machines for Robot Behavior](Robot_Simulation.md) for the replacement tutorials.

This tutorial walks through a complete bin stacking application using the UR10 robot. In this example, we use a pre-designed USD environment containing a conveyor belt, a pallet where the bins should be stacked, and a UR10 robot with a suction gripper. Our application doesn’t add to the scene (aside from invisible collision obstacles), and instead controls the existing USD elements in the pre-designed USD environment.

In all command line examples, we use the abbreviation `isaac_python` for the Isaac Sim python script (`<isaac_sim_root>/python.sh` on Linux and `<isaac_sim_root>\python.bat` on Windows). The command lines are written relative to the working directory `standalone_examples/deprecated/api/isaacsim.cortex.framework`.

Run the following demo

```bash
isaac_python demo_ur10_conveyor_main.py
```

Press play once Isaac Sim has started up. You’ll see the bin stacking demo running.

This tutorial will step through the demo.

The setting is a UR10 robot with a suction gripper moving bins from a conveyor to a pallet. Bins need to be stacked upside down, so any bin that that comes right-side up is flipped at a flip station before stacking.

This demo uses a shallow decider network with a top-level dispatch node choosing among multiple sequential state machines.

The individual behaviors demonstrate a common RMPflow programming technique where obstacle regions are automatically toggled on and off strategically to shape the motion behavior. These obstacle regions are modeled in the scene USD but are invisible by default. Try toggling their visibility. Go to `World/Ur10Table/Obstacles` and toggle the visibility of the `FlipStationSphere`, `NavigationDome`, `NavigationBarrier`, and `NavigationFlipStation` to see them.

The bin placement behavior also leverages the reactivity of RMPflow in conjunction with its approach direction parameters to create an automatic adjustment behavior to correct on the fly for misalignment between bins.

## Top-level dispatch

The entry point to the decider network is the `Dispatch` node as we can see in the construction. `DfNetwork` is the decider network structure; it’s passed the root (the `Dispatch` node) and the context object that will be available as a member within every decider/state node:

```python
def make_decider_network(robot):
    return DfNetwork(Dispatch(), context=BinStackingContext(robot))
```

The context object gives each node access to the robot’s command API as well as any logical state extracted by its monitors. The `Dispatch` node’s `decide()` logic is pretty simple given the logical state.

```python
class Dispatch(DfDecider):
    def __init__(self):
        super().__init__()

        self.add_child("flip_bin", FlipBin())
        self.add_child("pick_bin", PickBin())
        self.add_child("place_bin", PlaceBin())
        self.add_child("go_home", make_go_home())
        self.add_child("do_nothing", DfStateMachineDecider(DoNothing()))

    def decide(self):
        if self.context.stack_complete:
            return DfDecision("go_home")

        if self.context.has_active_bin:
            if not self.context.active_bin.is_attached:
                return DfDecision("pick_bin")
            elif self.context.active_bin.needs_flip:
                return DfDecision("flip_bin")
            else:
                return DfDecision("place_bin")
        else:
            return DfDecision("go_home")
```

The logical state includes:

- **stack_complete:** Notes whether all bins are on the pallet.
- **active_bin:** The bin that’s currently in play. The bin remains active until it’s been placed on the stack. Then a new bin is selected from the bins at the end of the conveyor.
- **active_bin.is_attached:** Indicates whether the active bin is attached to the end-effector via the suction gripper.
- **active_bin.needs_flip:** Indicates whether the bin attached to the end-effector is right-side-up (needs flip) or up-side-down (doesn’t need flip).

The decision logic becomes simply: If the stack is complete or there’s no active bin, then go home. Otherwise, if there’s an active bin, pick the bin if it’s not already in the gripper, and flip it if it needs to be flipped. Then place the bin on the stack. Decider networks make it easy to write this decision logic in a readable form.

## Sequential state machines

The sequential state machines that implement the pick, flip and place behaviors are each similar in structure.

```python
class PickBin(DfStateMachineDecider):
    def __init__(self):
        super().__init__(
            DfStateSequence(
                [
                    ReachToPick(),
                    DfWaitState(wait_time=0.5),
                    DfSetLockState(set_locked_to=True, decider=self),
                    CloseSuctionGripper(),
                    DfTimedDeciderState(DfLift(0.3), activity_duration=0.4),
                    DfSetLockState(set_locked_to=False, decider=self),
                ],
            )
        )


class FlipBin(DfStateMachineDecider):
    def __init__(self):
        super().__init__(
            DfStateSequence(
                [
                    LiftAndTurn(),
                    MoveToFlipStation(),
                    DfSetLockState(set_locked_to=True, decider=self),
                    OpenSuctionGripper(),
                    ReleaseFlipStationBin(duration=0.65),
                    DfSetLockState(set_locked_to=False, decider=self),
                ]
            )
        )


class PlaceBin(DfStateMachineDecider):
    def __init__(self):
        super().__init__(
            DfStateSequence(
                [
                    ReachToPlace(),
                    DfWaitState(wait_time=0.5),
                    DfSetLockState(set_locked_to=True, decider=self),
                    OpenSuctionGripper(),
                    DfTimedDeciderState(DfLift(0.1), activity_duration=0.25),
                    DfWriteContextState(lambda ctx: ctx.mark_active_bin_as_complete()),
                    DfSetLockState(set_locked_to=False, decider=self),
                ],
            )
        )
```

One feature to note is the use of locking and unlocking the decider network. Decider networks are reactive by nature, so atomic state machine behaviors that shouldn’t be preempted need to be explicitly locked. The sequential state machines make use of `DfSetLockState` to lock and unlock the decider network. Additionally, `PlaceBin` uses `DfWriteContextState` to call a context function which marks the active bin as complete once it’s performed the placement procedure.

## Navigation obstacle monitors

The underlying motion generator for the `MotionCommander` is `RMPflow` which will automatically avoid registered obstacles. However, there are times where those obstacles need to be turned off to enable interaction. E.g. en route we want to avoid a manipulable object as obstacle, but once we’re there we should grab it. The `ObstacleMonitor` and `ObstacleMonitorContext` classes of `isaacsim.cortex.framework/isaacsim/cortex/framework/obstacle_monitor_context.py` facilitate developing obstacle monitors which automatically toggle obstacles on and off based on programmed conditions.

Take a look at the `ObstacleMonitor` implementation in the file listed above. On construction it takes a set of obstacles which it will monitor as well as the context object, and the API requires deriving classes to implement `is_obstacle_required()` to define when the obstacles should be enabled and disabled based on information accessible from the context object. The method has access to the context as `self.context` similar to the decider / state objects. The API also supplies `activate_autotoggle()` and `deactivate_autotoggle()` to activate and deactivate the monitor. When active, it’ll automatically enable and disable the obstacles based on the truth value of `is_obstacle_required()`. When deactivated, the obstacles will be disabled and remain disabled until the monitor is reactivated.

`ObstacleMonitorContext` is a convenient base class which adds a `monitor_obstacles` logical state monitor automatically, so deriving classes only need to add the obstacle monitor objects using `add_obstacle_monitors()`.

The `BinStackingContext` object derives from `ObstacleMonitorContext` and adds two obstacle monitors which it uses to shape both the navigation behavior moving between the pallet and the conveyor and the navigation around the bin flip station while flipping the bin. They’re constructed and added in the `BinStackingContext` constructor:

```python
class BinStackingContext(ObstacleMonitorContext):
    def __init__(self, robot):
        super().__init__()

        ...

        self.flip_station_obs_monitor = FlipStationObstacleMonitor(self)
        self.navigation_obs_monitor = NavigationObstacleMonitor(self)
        self.add_obstacle_monitors([self.flip_station_obs_monitor, self.navigation_obs_monitor])
```

Both monitors have simple logic:

```python
class FlipStationObstacleMonitor(ObstacleMonitor):
    def __init__(self, context):
        super().__init__(context, [context.world.scene.get_object("flip_station_sphere")])

    def is_obstacle_required(self):
        eff_T = self.context.robot.arm.get_fk_T()
        eff_R, eff_p = math_util.unpack_T(eff_T)
        eff_ax, _, _ = math_util.unpack_R(eff_R)

        grasp_p = self.context.active_bin.grasp_T[:3, 3]
        grasp_ax = self.context.active_bin.grasp_T[:3, 0]
        v = eff_p - grasp_p
        dist = v.dot(grasp_ax)
        orth_dist = np.linalg.norm(v - dist * grasp_ax)
        return not (dist < 0.02 and grasp_ax.dot(eff_ax) > 0.75 and orth_dist < 0.03)


class NavigationObstacleMonitor(ObstacleMonitor):
    def __init__(self, context):
        obstacles = [
            context.world.scene.get_object("navigation_dome_obs"),
            context.world.scene.get_object("navigation_barrier_obs"),
            context.world.scene.get_object("navigation_flip_station_obs"),
        ]
        super().__init__(context, obstacles)

    def is_obstacle_required(self):
        target_p, _ = self.context.robot.arm.target_prim.get_world_pose()

        ref_p = np.array([0.6, 0.37, -0.99])
        eff_p = self.context.robot.arm.get_fk_p()

        ref_p[2] = 0.0
        eff_p[2] = 0.0
        target_p[2] = 0.0

        s_target = np.sign(np.cross(target_p, ref_p)[2])
        s_eff = np.sign(np.cross(eff_p, ref_p)[2])
        is_required = s_target * s_eff < 0.0
        return is_required
```

The `FlipStationObstacleMonitor` monitors the `flip_station_sphere` which is a spherical obstacle around the flip station. When active, it’ll enable the obstacle until the end-effector is descending along the approach direction of its motion command toward the pose target. The monitor is used to avoid the flip station and bin (resting on the station) after releasing it from the bottom and moving to pick it from the top. It’s activated on entry to the `ReachToPick` class (used any time the bin needs to be picked, independent of whether the bin is on the flip station) and deactivated on exit.

```python
class ReachToPick(MoveWithNavObs):
    ...

    def enter(self):
        super().enter()
        self.context.flip_station_obs_monitor.activate_autotoggle()

    def step(self): ...

    def exit(self):
        super().exit()
        self.context.flip_station_obs_monitor.deactivate_autotoggle()
```

Similarly, the `NavigationObstacleMonitor` monitors a collection of obstacles which shape the navigation behavior between the pallet and conveyor (both directions) to avoid the robot base and current bin stack in transit. They’re needed while moving from one to the other, but not needed once the arm reaches the region of its destination (either the pallet or conveyor).

The `MoveWithNavObs` state object extends the `Move` state with entry and exit conditions that automatically toggle the navigation obstacle:

```python
class MoveWithNavObs(Move):
    def enter(self):
        super().enter()
        self.context.navigation_obs_monitor.activate_autotoggle()

    def exit(self):
        super().exit()
        self.context.navigation_obs_monitor.deactivate_autotoggle()
```

This class is the base class for both the `ReachToPick` state and the `ReachToPlace` state used by `PickBin` and `PlaceBin` listed above.

## Robustness reactivity on placement

The bin attachment to the end-effector and the stacking alignment of the bins are both physically simulated. Just blindly grasping and moving the bin to a target without adjusting for errors will result in slightly misaligned bins which don’t rest against each other correctly. Since we’re using a reactive motion generator (RMPflow), implementing reactive adjustments is straightforward. In `ReachToPlace` the adjustments are made every cycle in the `step()` method:

```python
class ReachToPlace(MoveWithNavObs):
    ...

    def step(self):
        if self.bin_under is not None:
            bin_under_p, _ = self.bin_under.bin_obj.get_world_pose()
            bin_grasped_p, _ = self.context.active_bin.bin_obj.get_world_pose()
            xy_err = bin_under_p[:2] - bin_grasped_p[:2]
            if np.linalg.norm(xy_err) < 0.02:
                self.target_p[:2] += 0.1 * (bin_under_p[:2] - bin_grasped_p[:2])

        target_pose = PosePq(self.target_p, math_util.matrix_to_quat(self.target_R))

        approach_params = ApproachParams(direction=0.15 * np.array([0.0, 0.0, -1.0]), std_dev=0.005)
        posture_config = self.context.robot.default_config
        self.update_command(
            MotionCommand(target_pose=target_pose, approach_params=approach_params, posture_config=posture_config)
        )
```

If we’re placing a bin on top of another bin (`bin_under`) this code adjusts the end-effector target based on the xy position alignment error between the bin in the gripper and the bin under it. (The orientational alignment generally is already sufficient for successful placement.)

Additionally, RMPflow is configured to take reactive state feedback from the simulator, and we use tight approach parameters for reaching the target (`std_dev=0.005`) so it needs to follow a narrow funnel on approach. If the bin is misaligned on first approach, the bin physics will shove the end-effector out of that funnel and it’ll attempt the approach again.

In combination, this gets the robot to reactively adjust the positioning of the bin and retry the approach (repeatedly if needed) until it gets it right. Often the adjustment process is sufficient, but periodically it needs to retry the approach. Usually a single retry suffices. This is a subtle behavior and the code is concise, but it’s the difference between approximately 85% successful bin placement and 100% success.

## Logical state context

The `BinStackingContext` object additionally monitors all logical state needed to support the above behaviors. These monitors are set up in the constructor and the logical state is reset/initialized in the `reset()` method:

```python
class BinStackingContext(ObstacleMonitorContext):
    def __init__(self, robot):
        super().__init__()
        ...

        self.add_monitors(
            [
                BinStackingContext.monitor_bins,
                BinStackingContext.monitor_active_bin,
                BinStackingContext.monitor_active_bin_grasp_T,
                BinStackingContext.monitor_active_bin_grasp_reached,
                self.diagnostics_monitor.monitor,
            ]
        )

        def reset(self):
            super().reset()

            # Find the collection of bins in the world scene.
            self.bins = []
            i = 0
            while True:
                name = "bin_{}".format(i)
                bin_obj = self.world.scene.get_object(name)
                if bin_obj is None:
                    break
                self.bins.append(BinState(bin_obj))
                i += 1

            self.active_bin = None
            self.stacked_bins.clear()
```

These monitors perform the following:

1. **Monitor bins:** If there’s no active bin, it checks whether there’s a bin at the end of the conveyor and activates it if so.
2. **Monitor the active bin:** Deactivates a bin if it’s dropped on the floor.
3. **Monitor the grasp transform of the active bin:** Monitors the best grasp for the current active bin.
4. **Monitor whether the active bin is reached:** Sets the `active_bin.{is_grasp_reached,is_attached}` flags based on the proximity between the end-effector and desired grasp transform, and whether the suction gripper is “closed”.
5. **Monitor diagnostics:** Prints some information about the logical state at a readable (throttled) rate.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: cortex_tutorials/tutorial_cortex_7_cortex_extension | Building Cortex Based Extensions -->

# Building Cortex Based Extensions

Tutorial

**Warning**

[DEPRECATED]: The Cortex framework has been deprecated as of Isaac Sim 6.0.0 and will be removed in a future release. For behavior programming, migrate to open-source libraries such as [py_trees](https://py-trees.readthedocs.io/en/devel/) for behavior trees or [transitions](https://github.com/pytransitions/transitions) for finite state machines. See [State Machines for Robot Behavior](Robot_Simulation.md) for the replacement tutorials.

This tutorial covers the use of Cortex in a custom extension running directly on Isaac Sim App instead of the Python SimulationApp. For this we use the same behaviors from [Walkthrough: Franka Block Stacking](Digital_Twin.md) and [Walkthrough: UR10 Bin Stacking](Digital_Twin.md). To use Cortex, similar to [Hello Robot](Python_Scripting_and_Tutorials.md), but we create a modified version of the Base Sample that replaces the Core World with a Cortex World:

```python
import gc
from abc import abstractmethod

from isaacsim.core.api import World
from isaacsim.core.api.scenes.scene import Scene
from isaacsim.core.api.tasks.base_task import BaseTask
from isaacsim.core.utils.stage import create_new_stage_async, update_stage_async
from isaacsim.cortex.framework.cortex_world import CortexWorld
from isaacsim.examples.interactive import base_sample


class CortexBase(base_sample.BaseSample):
    async def load_world_async(self):
        """
        Function called when clicking load buttton.
        The difference between this class and Base Sample is that we initialize a CortexWorld specialization.
        """
        if CortexWorld.instance() is None:
            await create_new_stage_async()
            self._world = CortexWorld(**self._world_settings)
            await self._world.initialize_simulation_context_async()
            self.setup_scene()
        else:
            self._world = CortexWorld.instance()
        self._current_tasks = self._world.get_current_tasks()
        await self._world.reset_async()
        await self._world.pause_async()
        await self.setup_post_load()
        if len(self._current_tasks) > 0:
            self._world.add_physics_callback("tasks_step", self._world.step_async)
        return
```

Now, we need to define the world Task, to define how the world behaves, and the Robot Cortex task. That code is equivalent to the standalone examples, except that the functions to step, start and reset the simulation are moved on the callbacks for the task step, and reset callbacks.

## Franka Cortex Examples

The UI is defined in the `exts/isaacsim.examples.interactive/isaacsim/examples/interactive/franka_cortex/franka_cortex_extension.py`, This sample shows how to load many different decider networks for Franka.

First activate **Windows** > **Examples** > **Robotics Examples** which will open the `Robotics Examples` tab. To load the sample navigate to *Robotics Examples* > *Cortex* > *Franka Cortex Examples*.

First, select the behavior you want from the drop-down, then click on *LOAD*. To begin the decider network, click on *START*.

On the Diagnostic monitor, you can check the decision stack. Due to the different nature of the tasks, the task diagnostics is showed as a diagnostic message, containing the important information for each task.

**Note**

Pressing **STOP**, then **PLAY** in this workflow might not reset the world properly. Use the **RESET** button instead.

### Hot-Swapping Behaviors

Cortex allows you to select different behavior policies to run on your robot. In this example you can select which policy is running on the robot, even while it’s executing the previous policy. It will change the behavior to conform to the new policy. To do so, choose a new behavior in the drop-down.

## UR10 Palletizing Example

The UI is defined in the `exts/isaacsim.examples.interactive/isaacsim/examples/interactive/ur10_palletizing/ur10_palletizing_extension.py`.

To load the sample navigate to *Robotics Examples* > *Cortex* > *UR10 Palletizing*.

Click on *LOAD* to load all the assets and setup the scene. Then, Click on *START PALLETIZING* to begin the task.

On the Diagnostics section, you can inspect the Cortex Decision stack for the robot, and the flags used by the decision network to move forward to the next steps.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: digital_twin/ext_isaacsim_asset_generator_occupancy_map | Occupancy Map -->

# Occupancy Map

Tool Reference

NVIDIA Isaac Sim mapping extension supports 2D occupancy map generation for a specified height.

## Occupancy Map Generator

The [Occupancy Map](Digital_Twin.md) Extension is used to generate a binary map of whether or not an area in the scene is occupied at a given height. It uses physics collision geometry in the [Stage](Glossary.md) to determine if a location is occupied or not.

This extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.asset.gen.omap`.

To access this Extension, go to the *top menu bar* and click **Tools** > **Robotics** >> **Occupancy Map**.

### Conventions

- All geometry must have *Collisions Enabled* to be detected by the Occupancy Map Generator. Otherwise the geometry will not appear in the final map.
- The *Start* location of the map cannot be occupied.

**Note**

If mapping does not work correctly make sure the start location is not occupied. You can view the physics geometry by clicking the Show/Hide (eye icon) in the viewport window and selecting **Show By Type** > **Physics Mesh** > **All**.

### API Documentation

See the [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/py/source/extensions/isaacsim.asset.gen.omap/docs/index.html) for usage information.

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
6. Finally, click **Save Image** to save the map to an easily accessible location. You will need it for later steps in this guide!

#### Occupancy Map Visualization window

- **Occupied Color**: The color chosen to represent space that is “occupied”.
- **Freespace Color**: The color chosen to represent space that is “free”.
- **Unknown Color**: The color chosen to represent space that is interstitial or “unknown”.
- **Rotate Image**: Rotates the coordinates of the image space. A rotation of \(\text{180}^{\circ}\) will result in a Heightmap orientation that matches that of the original source stage of the occupancy map.
- **Coordinate Type**: Determines the format of the output in the information window. Stage Space coordinates reports values in the space of the stage, while the “ROS Occupancy Map Parameters File” returns the needed parameters for the ROS Occupancy Map.
- **Filename**: Base name used when saving the PNG image or YAML file, and written into the YAML `image` field. Defaults to the stage name.
- **RE-GENERATE IMAGE**: This will regenerate the image and information window if you changed the stage.
- **Save Image**: Opens a file dialog pre-filled with the Filename to save the occupancy map as a `.png` file.
- **Save YAML**: Opens a file dialog pre-filled with the Filename to save the ROS occupancy map parameters as a `.yaml` file.

### Troubleshooting

- If occupancy maps fail to generate, ensure the scene has proper collision geometry
- For inaccurate maps, adjust the resolution and sensor parameters
- Missing areas in the map may indicate occlusion issues or raycast failures

For conveyor belt issues, see [Troubleshooting](Digital_Twin.md).

## Heightmap Importer

### Heightmap Importer

The Heightmap Importer Extension converts a 2D occupancy map into a 3D heightmap terrain. In this extension black pixels in the occupancy map are considered occupied and white pixels are considered free space. The generated 3D terrain automatically has a collision mesh applied for all the occupied pixels.

To access this Extension, go to the *top menu bar* and click **Tools** > **Robotics** > **Heightmap Importer**.

- **Cell Size**: Real-world units represented by a single pixel in the 2D occupancy image. The default unit in Isaac Sim is in meters.
- **Load** : Load the desired occupancy image.
- **Generate**: Button to generate the 3D heightmap terrain.

### Heightmap Usage Example

To run the Example:

1. Save the following image to disk:

2. Go to the top menu bar and click **Tools** > **Robotics** > **Heightmap Importer**.
3. Press the **Load Image** button and open the saved image. A window titled **Visualization** will appear.
4. Press the **Generate Heightmap** button to create geometry corresponding to the input occupancy map in the [Stage](Glossary.md).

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
