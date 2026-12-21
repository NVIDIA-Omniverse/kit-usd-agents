# Release Notes

Source: Isaac Sim 6.2.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.2.0/)

- Release notes
- Known Issues
- Migration Guides
- Isaac Sim 6.1
- Robot Policy Examples Extension 7.0.0
- Isaac Sim 6.0
- Isaac Sim 6.0 Migration Strategy
- Project Migration Audit
- Core API to Core Experimental API
- Sensor Timing and RTX Lidar Asset Migration
- Camera Sensors
- RTX Sensors
- Physics Sensors
- PhysX Lidar
- PhysX Generic Sensor
- PhysX Lightbeam
- Replicator Domain Randomization Extension
- MobilityGen Package and Recordings
- Manipulator and Wheeled Robot Extension Split
- Robot Motion Generation APIs
- Robot Wizard and Mesh Merge Tool Migration
- Robot Asset Path Migration
- URDF, MJCF, and Robot Asset Pipeline Changes
- ROS 2 OmniGraph Nodes
- ROS 2 Sensor Graph Migration
- ROS 2 Workspace Package Migration
- Benchmark Services Migration
- Removed Tools and Replacements
- Extension Template Generator to CLI Templates
- Replicator Agent (IRA)
- Surface Gripper Bindings

<!-- page: overview/release_notes | Release notes -->

# Release notes

## 6.2.0

### Release highlights

#### General

- Updated Isaac Sim to Kit SDK 110.4.0.
- Updated the default asset root, regional asset roots, and asset-pack downloads to the Isaac Sim 6.2 catalog.
- Ubuntu 22.04 support is planned for removal in a future release.
- Removed Cortex from the Isaac Sim build and documentation.
- Fixed charset-normalizer imports during startup.
- Bounded startup asset checks so a slow asset server cannot hang launch.
- Documented the libstdc++ `CXXABI_1.3.15` requirement for conda setups.
- Added the `physx-to-newton-conversion` skill.

#### PhysX and Newton

- Updated Newton to 1.6.1, with MuJoCo and MuJoCo Warp 3.12.0, mujoco-usd-converter 0.6.1, newton-usd-schemas 0.5.0, and Warp 1.17.0.
- Added Newton 1.6 drive-class support in the actuator API and grouped compatible USD-authored actuators for batched execution.
- Added `NewtonSolverOutputConfig` for contact-force and articulation solver outputs before physics initialization.
- Added an optional `MuJoCoSolverConfig.cone` override.
- Added joint-friction getters and setters to the Newton articulation view.
- Added Newton inverse-dynamics gravity and Coriolis compensation forces on CPU and GPU.
- Added Newton queries for incoming joint wrenches and projected DOF forces.
- Fixed Newton state-buffer handling for all substep counts, including CUDA graph capture. Even substep counts no longer lose a simulation substep or tensor-view writes.
- Stopped allocating `NewtonStage.state_temp`.
- Fixed boolean masks on articulation and rigid-body setters.
- Fixed world-space conversion of body-local Newton rigid-contact points.
- Fixed coordinate-layout position targets, including floating-base robots.
- Rigid-body, articulation, and rigid-contact views now return `False` from `check()` after Newton rebuilds its model. Recreate these views before using them again.

#### Synthetic data generation

##### Perception data generation (Replicator)

- Updated Replicator to 1.13.38.
- `OgnIntervalFiltering` now writes a flat index array and clears `outputs:indices` when no environment matches.
- Material-property bucket ranges now use the normal distribution’s standard deviation directly.
- Grasp YAML loading skips malformed `grasp_phases` entries and reports unknown component names.
- Added deformable synthetic data generation (SDG) examples with 3D bounding boxes.
- Fixed cloner orientation precision.

##### Action and event data generation

- **Flexible AI model setup:** Added automatic model selection, local model configuration, and in-app credential updates.
- **Improved generation reliability:** Fixed behavior planning, scene captioning, empty-view exports, and Chat IRO issues on Windows.

##### Mobility generation

- Separated instance ID segmentation from semantic segmentation, including readers, storage, and legacy recording.
- NuRec replay keeps the requested RGB and depth flags instead of forcing RGB-only output.

##### Teleoperation synthetic data generation

- Updated to Isaac Teleop 1.4.145.
- Added curated floating-gripper scenes and profiles for Robotiq 2F-85 and Hand-E, in addition to the existing xArm example.
- Added definition-relative grasp maps and gripper-asset resolution from asset-root fragments, URIs, absolute paths, or definition-relative files.
- Added a single-arm inverse kinematics (IK) profile with velocity-driven base locomotion.
- IK now resolves arm joints by name so gripper degrees of freedom are not overwritten.

#### Robots

- **URDF exporter**
  - Added UDIM texture export support.
  - Fixed texture-name resolution.
  - Fixed collision-geometry filtering and prevented shared visual-collision meshes from applying scale twice during URDF export.
- **Asset Transformer**
  - Preserve mimic metadata and report conversion readiness.
- **Robot policy examples**
  - Preserve authored MuJoCo joint-limit solver references when Newton defaults are applied.
- **Heightmap importer**
  - **Generate** adds terrain to the current stage by default, with explicit options for a ground plane, lighting, and overwriting existing terrain.
  - Added overwrite warnings and protection for content that the current layer cannot clear.
- **Gain Tuner**
  - Can disable articulation self-collision for a test run on PhysX and Newton without modifying the asset.
  - Reads `robotJoints` and `robotLinks`, including nested robots named by those relationships.
- **System identification**
  - Added paired untuned and tuned validation replays, capability checks for PhysX, Isaac-hosted Newton, standalone Newton MuJoCo, and differentiable Featherstone, and transactional USD and live PhysX writeback.
  - Added `simulation.newton.mujoco_substeps` for stiff drives.
  - Headless command-lag estimation is single-pass, and high-rate telemetry no longer stalls the solve before the first iteration.
  - Kept differentiable Featherstone gradients finite with high joint friction and varying link mass, center of mass, and inertia.

#### Sensors

##### Cameras and depth sensors

- `RtxCamera` can wrap or create multiple Camera prims from a path list or regular expression.
- `TiledCameraSensor` accepts `tick_rate`, schemas, and attributes, and authors cameras through `RtxCamera`.
- Fixed stereo `CameraInfo` extrinsics for verged and tilted rigs. Relative rotation is no longer round-tripped through Euler angles.

##### RTX non-visual sensors and physics sensors

- Added read-only, zero-copy live raycast and joint-state buffers through `get_sensor_reading_view()`. `get_sensor_reading()` now returns an owned snapshot.
- Fixed the lidar JSON converter when a sensor uses multiple emitter states.
- Fixed the `Pose` annotator to return an empty result for empty semantic types and accept extent records with trailing metadata.

##### UCX

- UCX nodes now use pinned Holoscan sensor schemas and shared tensor joint definitions (protocol 2). This does not interoperate with the legacy Isaac OS wire codecs.
- `UCXSubscribeJointCommand` receives asynchronously and no longer hangs the application when a peer is connected but no message is waiting.

#### Bridges

##### ROS 2

- Auto-generated simulation-interface names use absolute USD prim paths.
- ROS 2 simulation control prefers robot-schema joint names. The legacy fallback remains, with a deprecation warning.
- ROS 2 message imports wait until a simulation-control helper is called, so extension discovery works when the ROS 2 bridge is unavailable.
- Documented Isaac ROS 5.0 compatibility.
- Clarified Nova Carter Nav2 launch commands.
- Fixed Windows xacro prerequisite setup.
- Fixed Franka gripper variants in the standalone MoveIt example.
- Updated the bundled Windows ROS 2 Humble and Jazzy packages to the October 1, 2026 builds.

#### Docker and live streaming

- Documented custom WebRTC signaling and media ports, separately from the browser viewer’s HTTP port.
- Added a Newton WebRTC streaming launcher and Docker Compose backend selection through `ISAACSIM_PHYSICS_ENGINE=newton`; PhysX remains the default.
- Fixed CloudXR native-library loading failures in Linux standalone and container packages by preserving the libraries during packaging.
- Added the `isaac-sim-web-viewer` agent skill for launching browser-based WebRTC streaming from a prebuilt NGC image without an Isaac Sim source checkout.

#### Motion generation

- The holonomic controller accepts `None` for unlimited speed, validates explicit limits, and derives solver conditioning from the commanded speed.

#### SimReady asset catalog

- Asset roots and downloadable asset packs were updated for the 6.2 catalog.
- `_collect_assets` no longer overwrites assets that were already collected.
- Included SimReady asset-transformer rule fixes in the independently packaged asset library.
- The **Open requirement docs** link points at SimReady Foundation 2026.06.0.
- Fixed robot and sensor USD paths in the asset documentation.

#### Common changes

- The URDF exporter and URDF/MJCF importers now load from the independently built `isaacsim-asset` wheel. Controllers, cuMotion, and experimental motion generation ship through the `isaacsim-robot-motion` wheel, with their public APIs and import paths preserved.
- Core includes, core nodes, and ROS 2 simulation control now prefer robot-schema joint names. The legacy fallback is deprecated; link names are unchanged.
- Preserved non-unit scale in USDRT pose updates across experimental prims and utilities.
- Improved regression coverage, test isolation, asynchronous cleanup, and ROS 2 publisher and UI readiness checks across extensions, and clarified API documentation.

#### Breaking changes and deprecations

| Change | Action required | Changed or removed in |
| --- | --- | --- |
| Cortex extensions and docs were removed. | Remove Cortex imports, samples, and menu flows. | 6.2.0 |
| The decision-framework `RMPflowCortex` registrations and their dedicated motion-policy configurations were removed. | Stop requesting `RMPflowCortex`. Use a supported policy such as `RMPflow` or the UR10 `RMPflowSuction` policy, and provide application-level sequencing. | 6.2.0 |
| `HolonomicController` speed limits now default to `None` (unlimited) instead of `1.0e20`. | Handle `None` when inspecting limits. Pass explicit non-negative, finite limits when saturation is required. | 6.2.0 |
| `get_sensor_reading()` returns an owned snapshot instead of a live sensor buffer. | Request a fresh snapshot for updated readings, or use the read-only `get_sensor_reading_view()` API for live data. | 6.2.0 |
| Newton rigid-body, articulation, and rigid-contact views become invalid after a model rebuild. | Check `check()` and recreate invalid views before querying them. | 6.2.0 |
| `MaterialsRoutingRule` defaults to a lowercase `textures` folder. | Set the texture-folder option explicitly if downstream tools require different casing. Existing directory casing and explicit folder settings are preserved. | 6.2.0 |
| The default asset-root check timeout increases from 5 to 10 seconds. | Set `/persistent/isaac/asset_root/timeout` explicitly if your application requires the previous wait limit. | 6.2.0 |
| `ArticulationActuators.from_actuators` preserves supplied group order instead of sorting by DOF order. | Use the supplied group order when interpreting actuator batches; reorder inputs explicitly if your application requires DOF order. | 6.2.0 |
| `NonVisualMaterial` no longer authors a `UsdPreviewSurface` when the material has no shader. | Author a visual material (PreviewSurface, OmniPBR, or OmniGlass) before wrapping it if the prim must render. | 6.2.0 |
| UCX nodes use Holoscan protocol 2. | Update peers to Holoscan protocol 2; the legacy Isaac OS wire codecs are incompatible. | 6.2.0 |
| UCX core `timeoutMs=0` now polls once; publisher-node timeouts of `0` are clamped to 100 ms. | Use `g_kUcxInfiniteTimeout` for indefinite waits in the core API. Set an explicit publisher timeout; subscriber-node `timeoutMs=0` still keeps a receive outstanding. | 6.2.0 |
| URDF export validates required joint limits before writing and raises `ValueError` for invalid limits. | Author required velocity and position limits. Set explicit force limits if synthesized effort values are unsuitable: eligible actuated joints without authored force limits export effort=1e6, and passive mimic followers can export zero independent effort. Continuous joints may omit both effort and velocity limits; passive mimic bounds can be inferred from their source joint. | 6.2.0 |
| The bundled `aioboto3` dependency was removed. | Declare and install `aioboto3` in your own environment if your application uses it. | 6.2.0 |
| System identification no longer ships a standalone pip wheel. `runtime.CarbLogHandler` and the Carb logging install helpers were removed. | Run system identification inside the Isaac Sim Python environment. | 6.2.0 |
| `JointStateSensorReading` attributes are read-only. | Construct a new reading instead of assigning attributes such as `reading.time`. | 6.2.0 |
| `TiledCameraSensor.authoring_object` now returns the `RtxCamera` wrapper. Single-prim sensor runtimes reject multi-prim inputs. | Use the `RtxCamera` wrapper, and pass one prim to single-prim runtimes. | 6.2.0 |
| `NewtonStage.state_temp` is no longer allocated and stays `None`. | Stop reading `state_temp`. | 6.2.0 |
| Heightmap **Generate** adds terrain to the current stage instead of replacing it. | Enable **Overwrite Existing** when you need to replace existing terrain. | 6.2.0 |
| ROS 2 simulation control prefers robot-schema joint names. The legacy name fallback warns. | Replace the legacy `isaac:nameOverride` attribute with the robot-schema `isaac:NameOverride` attribute. Attribute names are case-sensitive. | Future release |
| Ubuntu 22.04 support is marked for removal. | Plan to migrate to a supported newer Ubuntu release. Ubuntu 22.04 remains supported in 6.2. | Future release |

#### Known issues

Camera gizmos can block RTX sensor rendering. Turn off **Show By Type > Cameras** before simulation, or launch with `--/persistent/app/viewport/Viewport/Viewport0/scene/cameras/visible=false`. This setting persists in `user.config.json`.

For the complete list, see [Known Issues](Release_Notes.md).

### Kit SDK version

Changed: `110.3.0` -> `110.4.0`.

Kit package: `110.4.0+feature`.

### Kit SDK dependency version changes

#### Changed

- isaacsim.anim.robot.bt_nodes: 0.1.1 -> 0.1.2
- isaacsim.anim.robot.core: 1.4.4 -> 1.4.5
- isaacsim.exp.full: 6.1.0 -> 6.2.0
- isaacsim.replicator.agent.core: 1.7.9 -> 1.7.10
- isaacsim.replicator.agent.schema: 0.1.1 -> 0.1.2
- isaacsim.replicator.agent.ui: 1.2.0 -> 1.2.1
- isaacsim.replicator.caption.core: 0.7.13 -> 0.7.15
- isaacsim.replicator.incident.core: 0.11.11 -> 0.11.12
- isaacsim.replicator.incident.ui: 0.6.4 -> 0.6.5
- isaacsim.replicator.object.core: 0.11.16 -> 0.11.17
- isaacsim.replicator.object.ui: 0.11.5 -> 0.11.6
- isaacsim.sensors.rtx.placement: 0.16.14 -> 0.16.15
- isaacsim.util.debug_draw: 3.2.6 -> 3.2.8
- omni.ai.behavior_tree_gen.bridge: 1.0.8 -> 1.0.10
- omni.ai.behavior_tree_gen.core: 1.0.6 -> 1.0.8
- omni.ai.langchain.agent.chat_iro: 2.2.15 -> 2.2.17
- omni.ai.langchain.core: 2.3.1 -> 2.3.5
- omni.anim.asset: 110.3.0 -> 110.4.0
- omni.anim.behavior.bundle: 110.3.0 -> 110.4.0
- omni.anim.behavior.core: 110.3.5 -> 110.4.0
- omni.anim.behavior.schema: 110.3.0 -> 110.4.0
- omni.anim.behavior.tree: 110.3.0 -> 110.4.0
- omni.anim.behavior.ui: 110.3.0 -> 110.4.0
- omni.anim.curve_editor: 110.0.0 -> 110.0.1
- omni.anim.graph.bundle: 110.3.0 -> 110.4.0
- omni.anim.graph.core: 110.3.0 -> 110.4.0
- omni.anim.graph.schema: 110.3.0 -> 110.4.0
- omni.anim.graph.ui: 110.3.0 -> 110.4.0
- omni.anim.navigation.bundle: 110.3.0 -> 110.4.0
- omni.anim.navigation.core: 110.3.0 -> 110.4.0
- omni.anim.navigation.schema: 110.3.0 -> 110.4.0
- omni.anim.navigation.ui: 110.3.0 -> 110.4.0
- omni.anim.retarget.bundle: 110.3.0 -> 110.4.0
- omni.anim.retarget.core: 110.3.0 -> 110.4.0
- omni.anim.retarget.preview: 110.3.1 -> 110.4.0
- omni.anim.retarget.ui: 110.3.0 -> 110.4.0
- omni.anim.skelJoint: 110.3.1 -> 110.4.0
- omni.asset_validator.core: 1.20.1 -> 1.22.0
- omni.asset_validator.ui: 1.20.1 -> 1.22.0
- omni.behavior.scripting.bundle: 110.3.0 -> 110.4.0
- omni.behavior.scripting.core: 110.3.0 -> 110.4.0
- omni.behavior.scripting.ui: 110.3.0 -> 110.4.0
- omni.behavior.tree.bundle: 110.3.0 -> 110.4.0
- omni.behavior.tree.core: 110.3.0 -> 110.4.0
- omni.behavior.tree.schema: 110.3.0 -> 110.4.0
- omni.behavior.tree.ui: 110.3.0 -> 110.4.0
- omni.cip.core: 2.1.5 -> 2.1.6
- omni.cip.mega: 2.1.4 -> 2.1.5
- omni.cip.mega.mcp: 2.1.4 -> 2.1.5
- omni.cip.mega.mcp.pip_prebundle: 0.1.0 -> 0.1.1
- omni.cip.mega.ui: 2.1.4 -> 2.1.5
- omni.cip.mega.waypoints_ui: 2.1.4 -> 2.1.5
- omni.cip.pip: 2.1.2 -> 2.1.3
- omni.cip.waypoints: 2.1.4 -> 2.1.5
- omni.convexdecomposition: 110.3.2 -> 110.4.4
- omni.cuopt.service: 1.3.5 -> 1.3.6
- omni.graph.nodes: 2.12.0 -> 2.12.1
- omni.graph.ui: 2.10.3 -> 2.10.7
- omni.graph.ui_nodes: 2.11.1 -> 2.11.2
- omni.graph.window.core: 3.10.5 -> 3.10.6
- omni.kit.asset_converter: 6.0.5 -> 6.1.0
- omni.kit.browser.material: 1.6.6 -> 1.7.0
- omni.kit.converter.cad: 209.5.2 -> 209.7.1
- omni.kit.converter.common: 511.0.0 -> 511.1.1
- omni.kit.converter.dgn: 510.1.7 -> 511.0.0
- omni.kit.converter.dgn_core: 513.0.0 -> 514.0.0
- omni.kit.converter.gsplat: 0.1.16 -> 0.1.26
- omni.kit.converter.hoops: 510.4.1 -> 510.6.0
- omni.kit.converter.hoops_core: 512.0.0 -> 512.2.1
- omni.kit.converter.jt: 509.1.4 -> 509.2.0
- omni.kit.converter.jt_core: 511.0.0 -> 511.1.1
- omni.kit.environment.core: 1.4.3 -> 1.4.4
- omni.kit.livestream.app: 10.3.1 -> 10.4.1
- omni.kit.livestream.core: 10.4.0 -> 10.5.0
- omni.kit.livestream.messaging: 1.3.3 -> 1.3.5
- omni.kit.livestream.rtsp: 10.4.1 -> 10.4.5
- omni.kit.livestream.webrtc: 10.7.0 -> 10.7.3
- omni.kit.pointclouds: 1.6.15 -> 1.6.18
- omni.kit.property.physics: 110.3.2 -> 110.4.4
- omni.kit.sequencer.core: 110.0.0 -> 110.0.1
- omni.kit.sequencer.usd: 110.0.0 -> 110.0.1
- omni.kit.tool.asset_importer: 6.0.2 -> 6.0.4
- omni.kit.tool.measure: 200.0.14 -> 200.1.5
- omni.kit.variant.editor: 107.5.10 -> 107.5.12
- omni.kit.variant.presenter: 107.1.6 -> 107.1.7
- omni.kit.viewport.menubar.lighting: 107.3.2 -> 107.3.4
- omni.kit.widget.material_preview: 1.1.3 -> 1.1.4
- omni.kit.widgets.custom: 1.1.3 -> 1.1.4
- omni.kit.window.material: 1.8.0 -> 1.9.0
- omni.kit.window.material_graph: 2.2.1 -> 2.3.1
- omni.kit.window.movie_capture: 3.0.9 -> 3.0.10
- omni.kit.window.usddebug: 1.1.4 -> 1.1.5
- omni.metropolis.pipeline: 0.0.9 -> 0.0.10
- omni.metropolis.utils: 1.1.3 -> 1.2.1
- omni.physics: 110.3.2 -> 110.4.4
- omni.physics.isaacsimready: 110.3.2 -> 110.4.4
- omni.physics.physx: 110.3.2 -> 110.4.4
- omni.physics.physx.ui: 110.3.2 -> 110.4.4
- omni.physics.stageupdate: 110.3.2 -> 110.4.4
- omni.physics.tensors: 110.3.2 -> 110.4.4
- omni.physics.ui: 110.3.2 -> 110.4.4
- omni.physx: 110.3.2 -> 110.4.4
- omni.physx.asset_validator: 110.3.2 -> 110.4.4
- omni.physx.bundle: 110.3.2 -> 110.4.4
- omni.physx.camera: 110.3.2 -> 110.4.4
- omni.physx.cct: 110.3.2 -> 110.4.4
- omni.physx.commands: 110.3.2 -> 110.4.4
- omni.physx.cooking: 110.3.2 -> 110.4.4
- omni.physx.demos: 110.3.2 -> 110.4.4
- omni.physx.fabric: 110.3.2 -> 110.4.4
- omni.physx.foundation: 110.3.2 -> 110.4.4
- omni.physx.gpu: 110.3.2 -> 110.4.4
- omni.physx.graph: 110.3.2 -> 110.4.4
- omni.physx.pvd: 110.3.2 -> 110.4.4
- omni.physx.supportui: 110.3.2 -> 110.4.4
- omni.physx.tensors: 110.3.2 -> 110.4.4
- omni.physx.tests: 110.3.2 -> 110.4.4
- omni.physx.tests.visual: 110.3.2 -> 110.4.4
- omni.physx.ui: 110.3.2 -> 110.4.4
- omni.physx.vehicle: 110.3.2 -> 110.4.4
- omni.replicator.core: 1.13.36 -> 1.13.38
- omni.replicator.nv: 1.1.6 -> 1.1.7
- omni.scene.optimizer.analysis: 110.2.1 -> 110.3.1
- omni.scene.optimizer.bundle: 110.2.1 -> 110.3.1
- omni.scene.optimizer.core: 110.2.1 -> 110.3.1
- omni.scene.optimizer.ui: 110.2.1 -> 110.3.1
- omni.scene.optimizer.validators: 110.2.1 -> 110.3.1
- omni.services.convert.asset: 510.0.4 -> 510.1.0
- omni.services.convert.cad: 508.0.6 -> 508.1.1
- omni.services.pip_archive: 0.18.14 -> 0.18.15
- omni.simready.content.browser: 0.3.8 -> 0.3.10
- omni.usd.fileformat.e57: 1.7.4 -> 1.7.6
- omni.usd.fileformat.pts: 110.0.3 -> 110.0.4
- omni.usd.metrics.assembler.physics: 110.3.2 -> 110.4.4
- omni.usd.metrics.assembler.ui: 110.1.1 -> 110.1.3
- omni.usd.schema.metrics.assembler: 110.1.0 -> 110.1.1
- omni.usd.schema.physx: 110.3.2 -> 110.4.4
- omni.usd.schema.sequence: 3.2.0 -> 3.2.1
- omni.usdex.libs: 2.3.0 -> 3.0.0
- omni.usdphysics: 110.3.2 -> 110.4.4
- omni.usdphysics.ui: 110.3.2 -> 110.4.4
- omni.warp.core: 1.16.0 -> 1.17.0
- omni.wrapp.package_explorer: 2.4.3 -> 2.4.4

### Extensions

This section lists notable functional changes—new APIs, behavior changes, deprecations, removals, and bug fixes that affect users. All new extensions are listed; internal maintenance, documentation-only changes, and test-only changes to existing extensions are omitted.

The changes listed for `isaacsim.robot.schema` (7.0.2) and `isaacsim.asset.importer.utils` (1.9.1) ship in Isaac Sim 6.2 through their shared library wheels; their extension manifest versions are unchanged from 6.1.

- **isaacsim.asset.exporter.urdf** (2.2.6 -> 2.2.10)

  - Changed
    - Validate joint limits before replacing an existing URDF file. Reject required limits that remain missing or non-finite after supported fallback and mimic-limit inference, and reject one-sided position bounds. Continuous joints may omit both effort and velocity limits.
    - Export effort=1e6 for eligible actuated joints without authored force limits and record the unauthored state for reimport. Export zero independent effort for passive mimic followers with missing or unbounded effort; preserve authored finite limits.
    - Load `isaacsim.asset.exporter.urdf` from the independently built `isaacsim-asset` wheel.
  - Fixed
    - Convert geometry, joint offsets, inertia, and drive quantities consistently to SI units for stages authored in centimeters or millimeters.
    - Infer missing passive mimic velocity and position limits through source-joint chains, including negative ratios, offsets, and mixed angular/linear units. Reject unresolved or cyclic references, and preserve explicitly edited URDF limits on reimport.
    - Preserve PhysX mimic coupling direction and convert mimic offsets to URDF radians or meters.
    - Preserve authored effort and velocity limits on expanded multi-DOF axes.
    - Prefer canonical robot-schema joint names during export, with a warning for legacy-name fallback.
    - Export UDIM textures with constant, uniform, and varying texture-coordinate primvars, and deliver concrete tiles for OBJ and MTL exports.
    - Keep invisible and guide collision geometry out of visuals unless explicitly requested.
    - Prevent shared visual-collision primitives from applying composed scale twice.
    - Assign unique filenames to different texture payloads with the same name, and reuse identical payloads without overwriting unrelated textures.
  - Security
    - Reject remote texture filenames that decode to paths outside the export directory.

- **isaacsim.asset.gen.conveyor.ui** (2.3.1 -> 2.3.3)

  - Fixed
    - Handle default and root-level track placement and allow deleting tracks loaded from existing stages.
    - Initialize the default conveyor assets directory without probing the asset server or changing the global asset timeout.

- **isaacsim.asset.importer.heightmap** (2.3.5 -> 2.4.0)

  - Added
    - Add **Create Ground Plane** and **Create Lighting** options.
    - Add **Add to Current Stage**, enabled by default, and **Overwrite Existing**, disabled by default.
    - Add `configure_stage_metadata` and `overwrite_existing` arguments to `HeightmapImporter.create_heightmap()` and a `terrain_path` property reporting the last successful output path.
  - Changed
    - Add terrain without discarding existing stage content or changing its meters-per-unit, up-axis, or default prim. Use `occupancyMap_NN` when `/World/occupancyMap` is already taken.
    - Protect content hidden by variants, muted layers, references, or payloads. Reject generated paths hidden by inactive or unloaded prims and paths the current layer cannot clear.
    - Skip existing ground-plane and lighting paths unless overwriting is enabled.
    - Warn before replacing the stage or overwriting content, and warn on non-Z-up stages because terrain is generated in the XY plane.
  - Fixed
    - Honor cell size in meters regardless of stage units and resize the ground plane when regenerating with **Overwrite Existing**.
    - Prevent concurrent generation, cancel pending generation on shutdown, and remove partially authored terrain after a failed run.
    - Replace existing ground-plane and lighting content when overwriting is enabled.

- **isaacsim.asset.importer.mjcf** (3.12.1 -> 3.13.0)

  - Changed
    - Load `isaacsim.asset.importer.mjcf` from the independently built `isaacsim-asset` wheel.
    - Update MuJoCo to 3.12.0, mujoco-usd-converter to 0.6.1, and newton-usd-schemas to 0.5.0.

- **isaacsim.asset.importer.urdf** (3.11.10 -> 3.11.12)

  - Changed
    - Load `isaacsim.asset.importer.urdf` from the independently built `isaacsim-asset` wheel.
  - Fixed
    - Honor declared XML encodings and byte-order marks when reconstructing UDIM materials, and preserve input-validation errors.
    - Restore unauthored independent mimic limits from exporter metadata while preserving explicitly authored limits. Remove synthesized force limits when verified metadata records an unauthored source limit.
    - Preserve UDIM materials when importing URDF files exported with tiled textures.
  - Security
    - Bound XML-prefix scanning during UDIM material reconstruction to prevent excessive parsing time on long whitespace or comment prefixes.

- **isaacsim.asset.importer.utils** (1.9.1)

  - Fixed
    - In the shared asset wheel, stop copying PhysX drive `targetPosition` to MuJoCo `mjc:ref` during conversion. The joint zero point is not a drive target, and interpreting copied degrees as radians could destabilize Newton robots.
    - Raise an error with optimizer diagnostics when mesh cleanup, normal or UV generation, or merging fails, or when USD Optimize is unavailable.
    - Pin the asset wheel’s USD Optimize dependency to a version compatible with its OpenUSD runtime.

- **isaacsim.asset.transformer** (6.1.0 -> 6.2.1)

  - Added
    - `ExecutionReport.composition_errors` reports unresolved composition arcs on the output stage; `composition_errors_truncated` flags an incomplete search.
  - Fixed
    - Isolate exports from stale output files and cached layers, preserve unrelated files, and roll back failed publication.
    - Release USD stage owners before cleaning up failed exports so Windows file locks do not hide the execution report.
    - `_collect_assets` preserves existing same-named assets, reuses identical files, and numbers different payloads.
    - A failed source-stage export now fails the transform instead of transforming a stale base layer.
    - Content composed through sublayers, references, and payloads is no longer dropped when `flatten_source` is `false`; the output is not relocatable.

- **isaacsim.asset.transformer.rules** (1.7.18 -> 1.7.25)

  - Added
    - `MaterialsRoutingRule`: add `mdl_folder` for bundling local MDL modules and sibling imports, including bundled copies of built-in modules.
  - Changed
    - `MaterialsRoutingRule`: default to lowercase `textures`, preserving existing directory casing and explicit folder settings.
  - Fixed
    - Avoid creating an empty Physics `none.usda` payload when converting a packaged asset again.
    - Keep Newton mimic targets and coefficients available in both packaged physics variants.
    - Keep shared Newton joint properties in `physics.usda` when MuJoCo schemas inherit `NewtonJointAPI`.
    - Preserve routed physics edits when applying robot schemas and generating the interface layer.
    - Report newly converted MuJoCo actuators whose source drives provide no gain parameters.
    - `FlattenRule`: retarget `assetInfo:identifier` to the package-local interface layer, preventing source-path leaks.
    - `GeometriesRoutingRule`: resolve inherited and collection physics bindings before instancing, preserving binding strength without promoting all-purpose visual bindings.
    - `JointStateAPIRule`: author joint-state schemas in standalone USD without requiring registered PhysX schemas.
    - `RemoveSchemaRule`: remove same-layer prepended schemas without dropping unrelated schemas.

- **isaacsim.asset.transformer.ui** (1.1.2 -> 1.1.5)

  - Fixed
    - Give each rule action an independent copy of mutable parameter defaults.
    - Keep dictionary parameters synchronized after repeated key renames, value edits, and row removal.
    - Show a gain-review notice when a successful PhysX conversion creates actuators without authored gains.

- **isaacsim.asset.validation** (2.2.0 -> 2.3.0)

  - Added
    - Add SimReady feature and capability definitions for authored RTX camera, depth, lens calibration, ISP, SPG, Lidar, and Radar sensor assets.
    - Register independently selectable checkers for 372 sensor requirements, including warnings where authored USD cannot establish the result.
  - Changed
    - Consolidate the six Lidar rule groups into the 75-requirement RTX Lidar Core capability and organize rule implementations by capability.
    - Exclude permissive SPG statements from validation, warn for legacy parameters and duplicate SPG output names, and refine Shader eligibility and Lua launch-argument checks.
    - Remove duplicate Radar requirements, read only OpenEXR headers for LUT metadata, and share SPG output-port traversal.
    - Require at least one RenderProduct for a sensor asset and warn about individual sensor prims without one.
    - Validate sensor definitions within the default-prim or explicitly selected prim subtree, including composed variant selections, without checking unrelated stage prims.

- **isaacsim.asset.validation.ui** (1.0.0 -> 1.0.2)

  - Fixed
    - Discover Isaac validation profiles correctly in packaged containers.

- **isaacsim.benchmark.services** (4.2.4 -> 4.2.5)

  - Fixed
    - `BaseIsaacBenchmark.fully_load_stage`: raise `RuntimeError` instead of continuing silently when the stage fails to open.

- **isaacsim.code_editor.python_server.ui** (0.1.0 -> 0.1.1)

  - Fixed
    - Fix extension startup failing with “no running event loop” when enabled from the Extension Manager.

- **isaacsim.core.cloner** (1.7.5 -> 1.7.6)

  - Fixed
    - Preserve source orientation precision when cloning `quatd`, `quatf`, and `quath` values.

- **isaacsim.core.deprecation_manager** (0.4.4 -> 0.4.5)

  - Fixed
    - Stop matching a node type against multiple deprecation entries, which could crash the OmniGraph migration on stage open.
    - Stop rewriting `omni.isaac.wheeled_robots.AckermannController` nodes to an incompatible type; report them for manual migration instead.

- **isaacsim.core.experimental.actuators** (0.1.6 -> 0.2.1)

  - Added
    - `ArticulationActuators.from_actuators`: optionally accept a list of DOF names per `ActuatorConfig` to build one grouped actuator.
  - Changed
    - Batch compatible USD-authored actuators across degrees of freedom (DOFs) and robot instances.
    - `ArticulationActuators.from_actuators`: preserve supplied group order instead of DOF order.
  - Fixed
    - Support Newton 1.6 drive classes throughout the actuator API.

- **isaacsim.core.experimental.materials** (0.10.0 -> 0.11.1)

  - Fixed
    - `VisualMaterial`: handle shaderless USD materials in discovery APIs without raising an exception.
  - Removed
    - `NonVisualMaterial` no longer creates a `UsdPreviewSurface` on shaderless materials. Author a visual material before wrapping a prim that must render.

- **isaacsim.core.experimental.objects** (0.9.0 -> 0.9.1)

  - Fixed
    - `Mesh.get_normals()` returns an empty array when normals are unauthored.

- **isaacsim.core.experimental.prims** (1.10.8 -> 1.12.1)

  - Added
    - Support Newton gravity and Coriolis compensation forces.
    - Support Newton incoming joint wrench and projected DOF force queries.
    - Add Newton joint-friction getters and setters.
  - Fixed
    - `RigidPrim.get_masses` no longer authors mass properties on prims without an authored mass.
    - `Prim.ensure_api` supports multi-apply API schemas.
    - Coordinate shared prim-data reader initialization across wrappers.
    - Preserve non-unit scale when setting USDRT poses.
    - Preserve regex views when unrelated prims are deleted.
    - Preserve root-wrench and all joint compensation forces for floating articulations; reject unexpected backend tensor layouts.
    - Report invalidated physics simulation views as invalid.
    - Return independent arrays from no-index articulation DOF getters.
    - Support one-sided Fabric local-pose updates.

- **isaacsim.core.experimental.utils** (0.23.0 -> 0.23.3)

  - Fixed
    - Preserve non-unit scale when setting USDRT poses.
    - Validate empty prim-path expressions, honor stage overrides for prim mutations, and support saving opened stages in place.
    - `update_app`: reject UI and asynchronous contexts that would re-enter the Kit update loop.

- **isaacsim.core.includes** (2.9.4 -> 2.9.5)

  - Fixed
    - Prefer robot-schema joint names, retaining legacy fallback with a deprecation warning and preserving link names.

- **isaacsim.core.nodes** (5.10.13 -> 5.10.15)

  - Fixed
    - Prefer robot-schema joint names, retaining legacy fallback with a deprecation warning and preserving link names.
    - `OnPhysicsStep` keeps graph-level physics callbacks valid when one of multiple nodes is deleted.

- **isaacsim.core.rendering_manager** (0.5.1 -> 0.5.3)

  - Fixed
    - Use world-space eye and up vectors when positioning a parented camera.
    - `ViewportManager.set_camera_view`: preserve the camera-local center of interest while accepting world-space targets.

- **isaacsim.core.simulation_manager** (1.17.1 -> 1.17.4)

  - Fixed
    - Avoid simulation-manager crashes when USD notices or physics-scene APIs run without an active USD context or stage.
    - Initialize native `PhysicsScene` objects constructed from `SdfPath` or `UsdPrim` inputs.
    - Preserve omitted default callback settings when updating selected simulation lifecycle callbacks.

- **isaacsim.core.telemetry** (2.0.2 -> 2.0.3)

  - Fixed
    - Register common telemetry schemas when telemetry is enabled at runtime.

- **isaacsim.cortex.behaviors** (2.0.18 -> removed)

  - Removed
    - Remove the deprecated Cortex behaviors extension.

- **isaacsim.cortex.examples** (0.2.8 -> removed)

  - Removed
    - Remove the deprecated Cortex examples extension.

- **isaacsim.cortex.framework** (1.0.20 -> removed)

  - Removed
    - Remove the deprecated Cortex framework extension.

- **isaacsim.physics.newton** (1.0.6 -> 1.1.1)

  - Added
    - Add `NewtonSolverOutputConfig` for configuring contact-force and articulation solver outputs before physics initialization.
    - Add an optional `MuJoCoSolverConfig.cone` override.
  - Changed
    - Update Newton to 1.6.1, MuJoCo and MuJoCo Warp to 3.12.0, newton-usd-schemas to 0.5.0, and Warp to 1.17.0.
    - `NewtonStage.state_temp` is no longer allocated and stays `None`.
  - Fixed
    - Stabilize the nut-and-bolt example with elliptic friction cones and stiffer contacts, and reject nonfinite poses.
    - Use coordinate-layout indices for Newton position targets, including floating-base robots.
    - `NewtonStage.simulate`: keep `state_0` on one buffer for any `num_substeps`, with or without CUDA graph capture. Even substep counts with the graph ran physics at (N-1)/N speed and dropped tensor-view writes; odd counts without it made tensor views read a stale state every other step.
    - `NewtonStage.step_sim`: recapture the CUDA graph when `num_substeps` changes on the live configuration; the old graph kept replaying the captured substep count.

- **isaacsim.physics.newton.tensors** (0.6.4 -> 0.8.1)

  - Added
    - Add joint-friction getters and setters to the articulation view.
    - Compute articulation gravity and Coriolis compensation forces using Newton inverse dynamics on CPU and GPU.
  - Changed
    - Update Newton to 1.6.1.
  - Fixed
    - Honor boolean masks in articulation and rigid-body masked setters.
    - Preserve articulation indices when gathering batched dynamics tensors.
    - Rigid body, articulation and rigid contact views report `check() == False` and fail their queries once Newton re-initializes and rebuilds its model and `state_0`, instead of reading released buffers; recreate the views.
    - Transform body-local Newton rigid-contact points into world space correctly on CPU and GPU.
    - Use coordinate-layout indices for Newton position targets, including floating-base robots.

- **isaacsim.physics.newton.ui** (1.6.1 -> 1.7.0)

  - Added
    - Add UI widgets for Newton MPM and deformable schemas.
  - Changed
    - Update Newton USD schema compatibility to 0.5.0.

- **isaacsim.pip.newton** (0.11.0 -> 0.12.1)

  - Changed
    - Update Newton to 1.6.1, MuJoCo and MuJoCo Warp to 3.12.0, mujoco-usd-converter to 0.6.1, newton-usd-schemas to 0.5.0, and Warp to 1.17.0.

- **isaacsim.replicator.experimental.domain_randomization** (1.2.10 -> 1.2.12)

  - Fixed
    - Use the normal distribution’s standard deviation directly when deriving material-property bucket ranges.
    - `OgnIntervalFiltering`: emit a flat index array and always write `outputs:indices`, so frames with no matching environment clear the previous selection.

- **isaacsim.replicator.experimental.mobility_gen** (0.3.0 -> 0.5.0)

  - Added
    - Separate instance-ID segmentation from semantic segmentation in readers, storage, and legacy recording.
    - Add replay write-interval tracking and separate rendered and written frame counts.
  - Fixed
    - Preserve 32-bit instance IDs losslessly, clear stale instance-ID data during replay, and load only common non-image state so recorded images do not overwrite newly rendered outputs.
    - NuRec replay preserves requested RGB and depth flags instead of forcing RGB-only output.

- **isaacsim.replicator.grasping** (1.1.6 -> 1.1.7)

  - Fixed
    - `load_config` reports unknown component names as failed; `save_config` warns about them.
    - `load_config` skips malformed `grasp_phases` entries with a warning instead of raising `TypeError`.

- **isaacsim.replicator.nurec_utils** (0.1.2 -> 0.1.3)

  - Changed
    - Enable Gaussian accumulated depth and albedo in the default Sensor Processing Graph (SPG) render configuration, with a maximum of 360 Gaussians to accumulate.

- **isaacsim.replicator.teleop** (0.4.3 -> 0.5.0)

  - Added
    - Add a single-arm IK profile with velocity-driven base locomotion.
    - Add curated floating-gripper scene specifications and matching profiles for Robotiq 2F-85 and Hand-E, alongside the existing xArm example.
    - Resolve gripper assets from asset-root fragments, URIs, absolute local files, or definition-relative files through `resolve_floating_gripper_asset_path_async`.
    - Support definition-relative grasp maps alongside portable gripper overlays.
  - Changed
    - Bundle Isaac Teleop 1.4.145.
  - Fixed
    - Check CloudXR IPC liveness before connecting; preserve callbacks after failed connections and reject duplicate providers.
    - Keep rigid-body velocity commands independent of the transform backend and clear stage-bound input state on reset.
    - Load explicit gripper locations without asset-root discovery and validate asset accessibility before modifying the stage.
    - Resolve arm IK joints by name so gripper DOFs are not overwritten; correct LM joint-limit indexing and avoid division by zero at singularities.
    - `VisualCuesManager`: a stage that disappears after an update callback starts no longer logs an uncaught error.

- **isaacsim.replicator.teleop.ui** (0.4.4 -> 0.4.5)

  - Changed
    - Rename Write Backend to Transform Backend to clarify its scope.
    - Require a stopped timeline to load profiles or enable Debug Mode; disabling Debug Mode remains available during playback.
  - Fixed
    - Reset Debug Mode, input sliders, and profile validation status when the stage closes.

- **isaacsim.replicator.writers** (1.5.6 -> 1.5.7)

  - Fixed
    - `Pose` annotator: emit an empty result for empty semantic types and accept extent records with trailing metadata.

- **isaacsim.robot.experimental.wheeled_robots** (0.2.14 -> 0.2.17)

  - Changed
    - `HolonomicController`’s `max_linear_speed`, `max_angular_speed`, and `max_wheel_speed` now default to `None` (no limit) instead of `1.0e20`, and the solver’s internal conditioning scale is derived from the commanded speed instead of from the saturation limit.
  - Fixed
    - Fix Stanley-controller steering when cross-track distance exceeds pi meters; linear distance is no longer normalized as an angle.
    - Restrict mecanum angles to the range (0, 180) degrees so the Kaya example no longer drives backward.
    - Raise a clear error when a robot has no mecanum wheel joints.
    - Verify that `HolonomicController`’s max limits are non-negative and finite when provided.

- **isaacsim.robot.policy.examples** (7.2.0 -> 7.2.3)

  - Changed
    - Build one grouped Newton actuator per exported actuator group instead of one per joint.
  - Fixed
    - Defer policy sample construction until an example is selected so asset-server authentication cannot block application startup during browser registration.
    - Preserve authored MuJoCo joint-limit solver references when applying Newton defaults.

- **isaacsim.robot.poser** (2.0.0 -> 2.0.1)

  - Fixed
    - Adapt the spatial Jacobian to end-effector point velocity in the LM solver.
    - Invalidate articulation handles after stage and topology changes without retaining the USD stage.
    - Keep scaled-robot FK and IK consistent with posed joint distances and orientations.
    - Preserve uniform authored scale and coincident joint anchors while posing; support matrix, Euler, pivot, and units-resolution stacks while rejecting nonuniform scale and shear before editing.
    - Validate pose imports and native joint-value representability before USD writes.

- **isaacsim.robot.poser.ui** (1.1.4 -> 1.1.5)

  - Fixed
    - Report unsupported pose transforms at UI callback boundaries and stop failed tracking initialization.

- **isaacsim.robot.schema** (7.0.2)

  - Fixed
    - In the shared schema wheel, migrate legacy joint-name overrides only in the edit-target layer. Preserve canonical names, referenced assets, and stronger-layer values.

- **isaacsim.robot.schema.ui** (0.3.7 -> 0.4.1)

  - Added
    - Add an independent Show connections preference to the Inspector toolbar, enabled by default.
  - Fixed
    - Coalesce hierarchy changes during an active worker and apply only the latest generation.
    - Discard deferred results when the stage, robot selection, view mode, or window visibility changes.
    - Preserve existing masking-layer mute state.
    - Preserve independent joint masks and bypass reparenting when the other Robot Inspector control is cleared.
    - Resolve hierarchy joint positions from the supplied source stage.
    - Stop cancelled hierarchy refreshes from consuming replacement requests after the Inspector reopens.

- **isaacsim.robot.surface_gripper** (3.6.3 -> 3.7.1)

  - Added
    - Add undoable `CreateSurfaceGripperPrim` command.
  - Fixed
    - Accept NumPy and Warp property arrays and validate batches before writing.
    - Avoid blocking main-thread gripper calls on the asynchronous simulation completion notification.
    - Handle reentrant prim notifications safely and allow other Python threads to run during native gripper operations.
    - Parallelize distinct batch paths while preserving repeated-path order and safe result writes.
    - Reject non-gripper prims and diagnose removed or changed prims.
    - Remove invalid active attachments even when force limits are disabled or joints are settling.
    - Support root-level gripper creation and correct command redo placement.
    - Synchronize API batches with physics and lifecycle callbacks while retaining independent-path parallelism.

- **isaacsim.robot.surface_gripper.ui** (3.1.4 -> 3.1.5)

  - Fixed
    - Create grippers on stages without a default prim, with undo and redo support.

- **isaacsim.robot.wheeled_robots.nodes** (0.1.12 -> 0.1.14)

  - Fixed
    - `DifferentialController`: warn only once per reset for zero-delta updates while retaining invalid-step skipping and negative-delta warnings.

- **isaacsim.robot_motion.controllers** (0.3.2 -> 0.4.0)

  - Changed
    - Load controllers from the independently built `isaacsim-robot-motion` wheel, preserving public imports.

- **isaacsim.robot_motion.cumotion** (1.4.0 -> 1.5.0)

  - Changed
    - Load cuMotion from the independently built `isaacsim-robot-motion` wheel, preserving public imports.

- **isaacsim.robot_motion.cumotion.examples** (0.5.1 -> 0.5.2)

  - Fixed
    - Complete timeline stop processing before re-enabling RMPflow controls after reset.

- **isaacsim.robot_motion.experimental.motion_generation** (7.1.2 -> 7.2.0)

  - Changed
    - Load experimental motion generation from the independently built `isaacsim-robot-motion` wheel, preserving the `isaacsim.robot_motion.experimental.motion_generation` import path and public API.
  - Fixed
    - Preserve authored transforms during world binding and use composed world scales, allowing uniformly scaled ancestors.

- **isaacsim.robot_motion.motion_generation** (8.2.9 -> 9.0.0)

  - Removed
    - Remove the decision-framework `RMPflowCortex` registrations for Franka and UR10 and their dedicated policy configuration files. Use a supported motion policy and provide application-level sequencing.

- **isaacsim.robot_setup.assembler** (3.3.6 -> 3.3.9)

  - Added
    - `RobotAssembler.resolve_joint_body_path()` returns the rigid body a joint body target binds to.
  - Fixed
    - An empty mount frame is now rejected with an explanatory error; automatic mount frame creation was never implemented.
    - Assembling onto a mount frame with no rigid body at or above it now raises `ValueError` instead of producing an articulation that silently exposes only the base robot’s degrees of freedom.
    - Author saved assembly payloads in the requested variant even when the session overrides its selection.
    - Await durable saves, report failures in the UI, and retain failed sessions for retry or cancellation.
    - Hide previous assembly variants only for the active session and restore them on cancellation.
    - Keep finalization and rollback in one event-loop turn to preserve unrelated queued stage edits on save failure.
    - Preserve saved assembly payloads when a new assembly is cancelled or fails to begin.
    - Reject articulated attachments without a base articulation before editing the stage, excluding the attachment subtree from base-root lookup.
    - Report validation errors from Assemble and Simulate while preserving editable assembly controls.
    - `begin_assembly()` validates both mount frames before editing the stage, so a rejected assembly leaves no session sublayer behind.

- **isaacsim.robot_setup.collision_detector** (0.2.2 -> 0.2.3)

  - Fixed
    - Reuse viewport selection groups instead of registering new ones after each teardown, which drained the 255-group pool.
    - Skip highlighting a body when no selection group is available, instead of colouring the viewport’s default group.
    - Use the group that already holds a body’s colour when its focal icon is clicked, so the highlight no longer shows a stale colour or none.

- **isaacsim.robot_setup.gain_tuner** (3.10.0 -> 3.11.0)

  - Added
    - `GainTuner.apply_self_collision_override` / `restore_self_collision_override` / `self_collision_override_active`: disable articulation self-collisions under PhysX and Newton for a test run, without modifying the asset. Applying reports when a stronger opinion on the stage keeps them enabled.
  - Changed
    - Joint setup and the inertia link tree read the robot’s `robotJoints` and `robotLinks` relationships, including nested robots those relationships name.
  - Fixed
    - Joint setup names the articulation DOFs missing from the robot schema.
    - Joints listed after a DOF the robot schema does not cover no longer show another joint’s name and type.

- **isaacsim.robot_setup.gain_tuner.ui** (2.2.0 -> 2.2.1)

  - Fixed
    - Apply **Disable self collisions** under PhysX and Newton, including robots with only the base `UsdPhysics` articulation schema, and report when the override cannot take effect.
    - Restore self-collisions on stop or interrupted runs without modifying the asset or leaving unsaved stage edits.
    - The timeline no longer restarts every frame when a robot reports DOFs but no tunable joints.

- **isaacsim.robot_setup.sysid** (2.2.3 -> 3.2.0)

  - Added
    - Add paired untuned and tuned validation replays, sample-weighted root mean square error (RMSE), and grouped validation plots.
    - Add configurable absolute and relative validation thresholds and schema-version-4 run reports with regression assessments.
    - Check parameter and residual support for PhysX, Isaac-hosted Newton, standalone Newton MuJoCo, and differentiable Featherstone.
    - Accept schema-version-3 run reports with a warning, without requiring fields introduced in version 4.
    - Headless jobs report their stage, telemetry, preflight, and preparation phases through the progress callback.
    - Note during quick-start synthesis when backend capabilities are unknown and parameter support could not be checked.
    - Report sample counts for each pooled validation channel so differences between untuned and tuned coverage are visible.
    - The pre-solve check logs the elapsed time of each phase.
    - `SysIdPreparedRun.telemetry_quality` exposes the assessment made during preparation.
    - `default_bounds_for_type`: expose default parameter search bounds.
    - `simulation.newton.mujoco_substeps`: support MuJoCo substeps for stiff drives.
  - Changed
    - Make USD and live PhysX writeback transactional, defer persistence until validation completes, and verify composed USD on the selected instance before refreshing live parameters. Reports distinguish authored USD changes from verified live application.
    - Use Newton and automatic explicit actuators for differentiable Featherstone recipes.
    - Batch paired validation on bridges that support cloning and reduce rollout-cache hashing and tensor transfers.
    - Backend diagnostics are logged through `carb.log_*` under each module’s channel instead of standard Python logging.
    - Bump the tuning-assessment payload to schema version 2, which adds unpaired-channel reporting.
    - Differentiable runs automatically increase Featherstone substeps up to 16 and report friction adjustments or failures with remediation guidance.
    - Evaluate the paired validation comparison before USD writeback. A regression is logged and remains advisory; it does not block the write.
    - Headless job outcomes, solve and analysis outputs report telemetry quality for the chunks the solve used.
  - Removed
    - Remove the standalone pip wheel. Run system identification in the Isaac Sim Python environment.
    - `runtime.CarbLogHandler`, `runtime.install_carb_logging`, and `runtime.remove_carb_logging`. The backend logs through Carbonite directly.
  - Fixed
    - Do not classify training replay as successful holdout validation.
    - Keep authored launch parameters separate from analytical presolve seeds.
    - Improve command-lag estimation and headless solve startup with high-rate telemetry. Headless solves and `headless_sysid_analyze.py` assess telemetry quality once per run.
    - Honor the minimum chunk duration when splitting pre-tagged excitation phases, and return chunks in start order from both split paths.
    - Keep differentiable Featherstone gradients finite with high joint friction and varying link mass, center of mass, and inertia.
    - Keep the “no selected parameter was written” diagnostic visible when the follow-up rollback also fails.
    - Map explicit PD actuators to DOFs from their target indices so grouped `ArticulationActuators` batches resolve correctly.
    - Plot the untuned validation overlay against its own timestamps rather than the tuned pass’s.
    - Preserve Newton friction and armature on USD reload and avoid applying drive damping twice.
    - Preserve multi-physics USD composition when persisting promoted actuators, and stop discarding the only copy when the promotions already live in the write-target layer.
    - Protect the session layer during writeback rollback when it is the write target, and fail the run when a target layer cannot be snapshotted rather than leaving the write silently unprotected.
    - Recognize Newton 1.6 neural-drive metadata and prefer `Drive*` classes in standalone rollouts.
    - Remove the emptied temporary actuator scope when promotions are discarded.
    - Report no validation verdict when a solve diverges on a held-out chunk. Each RMSE channel is now pooled over the chunks that both the untuned and tuned passes completed, so a chunk that blows up only after tuning can no longer drop out of one pool and leave a confident improvement.
    - Reset diverged MuJoCo worlds to prevent CUDA crashes and report a failure with substep guidance when all worlds diverge.
    - Resolve differently-cased engine, physics-backend, actuator-runtime, and solver selections to the same backend.
    - Return nonzero exit statuses from headless tools when runs fail.
    - Stop overwriting authored USD joint friction with a fabricated value of 1.0 when joint friction is not a selected parameter.
    - Stop reusing a cached bridge setup between trajectory chunks that share a leading prefix but differ later, which could replay a chunk at the wrong physics substep rate.
    - Support fully locked D6 root joints in gravity and inverse-dynamics feedforward and clarify unsupported-joint errors.
    - Use coordinate-layout position targets for standalone Newton rollouts with floating-base robots.
    - Warn in the tuning assessment when a validation channel diverged on a chunk in exactly one pass, instead of reporting a clean pass.

- **isaacsim.robot_setup.sysid.ui** (1.2.2 -> 1.5.0)

  - Added
    - Show untuned and tuned RMSE in Results, and label fallback comparisons that do not use holdout data.
    - **MuJoCo substeps** setting under Newton (MuJoCo) advanced simulation settings.
  - Changed
    - Expose backend, actuator runtime, and promotion-policy choices without silently changing them on an engine switch. Export these choices and invalidate prior capability checks when they change.
    - Verify writeback on the selected instance before refreshing live parameters.
    - Replace draggable numeric controls with bounded exact-entry fields and organize Data controls for analysis windows, holdouts, manual chunks, and previews.
    - Avoid duplicate run-state notifications when loading telemetry or applying recipes through exact-entry numeric fields.
    - Telemetry preview messages are logged through `carb.log_*` instead of standard Python logging.
  - Fixed
    - Clamp a recipe-supplied automatic-holdout training share to the same 5-95 range the field accepts.
    - Deliver exact-entry value-changed and end-edit callbacks consistently, and re-clamp the displayed value when a bound changes.
    - Exporting a run report assesses telemetry quality once instead of twice.
    - Read parameter baselines from the selected physics backend, refresh on engine or backend changes, and retry failed reads.
    - Honor the requested decimal precision in exact-entry float fields.

- **isaacsim.robot_setup.virtual_gantry** (0.3.0 -> 0.3.1)

  - Fixed
    - Resetting an empty gantry manager no longer modifies global debug-draw state.

- **isaacsim.ros2.core** (1.11.0 -> 1.11.2)

  - Fixed
    - Handle unavailable render-product and OS metadata in ROS 2 helper APIs.
    - `camera_info_utils.compute_relative_pose`: fix stereo `CameraInfo` extrinsics for verged and tilted rigs by reading relative rotation directly, avoiding an incorrect degrees-to-radians conversion.

- **isaacsim.ros2.sim_control** (1.6.8 -> 1.6.12)

  - Fixed
    - Auto-generated entity names now use absolute USD prim paths.
    - Defer ROS 2 message imports until simulation-control helpers are called so extension discovery succeeds when the ROS 2 bridge is unavailable.
    - Prefer robot-schema joint names, retaining legacy fallback with a deprecation warning and preserving link names.
    - `SetEntityState` reports an unavailable stage instead of logging an error before a stage is open.

- **isaacsim.ros2.urdf** (2.3.9 -> 2.3.11)

  - Fixed
    - Serialize robot-description requests so rapid node changes cannot leave a replacement request pending.

- **isaacsim.sensors.experimental.physics** (3.3.0 -> 4.0.0)

  - Added
    - Add `get_sensor_reading_view()` for read-only, zero-copy live raycast and joint-state buffers with dynamic validity.
  - Changed
    - `get_sensor_reading()` returns an owned snapshot independent of later updates or sensor destruction.
    - `JointStateSensorReading` attributes are read-only; its owned arrays and DOF-name list remain mutable in place. Construct a new reading to replace captured scalar values.
  - Fixed
    - Keep existing raycast hit-path buffers valid when a physics step writes a longer prim path.

- **isaacsim.sensors.experimental.rtx** (1.9.0 -> 2.0.1)

  - Added
    - Allow `RtxCamera` to wrap or create multiple camera prims from a path list or regular expression.
    - Allow `TiledCameraSensor` to accept `tick_rate`, `schemas`, and `attributes` when authoring cameras.
  - Changed
    - `TiledCameraSensor.authoring_object` returns the `RtxCamera` wrapper.
    - Warn before replacing a shared prim’s authored tick rate and when tiled cameras use different rates; the first camera controls the batch.
    - Mark Orbbec Gemini 335 as a regular camera until its asset supports the single-view depth-sensor APIs.
  - Fixed
    - Reject multi-prim inputs to single-prim runtimes before modifying the stage.

- **isaacsim.storage.native** (1.11.0 -> 1.12.2)

  - Changed
    - Update the default, US, and China asset roots to Isaac Sim 6.2.
    - `persistent.isaac.asset_root.timeout`: increase the default asset-root check timeout from 5 to 10 seconds.
  - Fixed
    - Enforce the timeout for synchronous asset-server checks and cancel unresponsive requests.

- **isaacsim.test.utils** (0.14.8 -> 0.15.0)

  - Added
    - Add `trigger_menu_item` and `MenuUITestCase.trigger_menu_item` for headless-safe menu action testing.

- **isaacsim.ucx.core** (1.4.6 -> 1.5.0)

  - Added
    - Add `tagReceiveWithRequest` for request-based receives.
  - Changed
    - A `timeoutMs` value of `0` polls once. Use `g_kUcxInfiniteTimeout` for an indefinite wait.

- **isaacsim.ucx.nodes** (1.6.10 -> 1.8.1)

  - Changed
    - Use Holoscan sensor schemas and shared tensor joint definitions (protocol 2), breaking compatibility with legacy Isaac OS wire codecs.
    - Store capture timestamps in `Header.capture_timestamp_ns` and IMU orientation as an `xyzw` quaternion with validity flags.
    - Expose optional joint-command stiffness and damping outputs, and preserve image tensor element types and layouts, including planar metadata.
    - `UCXSubscribeJointCommand` receives asynchronously. `inputs:timeoutMs` bounds the pending request; `0` leaves it outstanding.
    - Publisher `inputs:timeoutMs` defaults to 100 ms. A value of `0` is clamped to 100 ms with a one-time warning.
  - Fixed
    - Avoid application hangs when a peer is connected but no message is pending.
    - Keep cancelled-request buffers alive until completion and drain in-flight image sends during teardown.
    - Repost receives when the subscriber port or tag changes.
    - Validate required joint-command arrays and accept empty optional gain tensors as absent.

- **isaacsim.util.debug_draw** (3.2.6 -> 3.2.8)

  - Fixed
    - Avoid crashes when drawing during stage close or reopen, or when drawing a spline with an empty point list.

- **omni.cuopt.service** (1.3.5 -> 1.3.6)

  - Security
    - Reject authentication and function-list redirects before sending a request to another endpoint.

- **omni.isaac.core_archive** (5.4.0 -> 5.4.1)

  - Fixed
    - Prevent charset-normalizer import failures caused by mixed native and Python module implementations during startup.

- **omni.pip.cloud** (1.5.5 -> 1.5.7)

  - Changed
    - Update bundled `boto3` and `botocore` to 1.41.5 and `s3transfer` to 0.15.0.
  - Removed
    - Remove the unused bundled `aioboto3` dependency.

- **omni.pip.compute** (1.9.5 -> 1.9.7)

  - Changed
    - Update opencv-python-headless-noffmpeg to 4.14.0.94rc3 for bundled image-codec security fixes.

- **omni.usd.schema.newton** (1.4.0 -> 1.5.0)

  - Changed
    - Update newton-usd-schemas to 0.5.0.

---

<!-- page: overview/known_issues | Known Issues -->

# Known Issues

## General

1. On some Windows systems, you may encounter an error like the following:

   ```bash
   OSError: [WinError 126] The specified module could not be found. Error loading "C:\path\to\omni.isaac.ml_archive\pip_prebundle\torch\lib\fbgemm.dll" or one of its dependencies.
   ```

   This issue is caused by missing build tools. To resolve it, install Visual Studio 2022 and then install `MSVC v143 - VS 2022 c++ x64/86 build tools` through the Visual Studio interface.

2. The replicator *Scatter3D* OmniGraph node breaks physics when called on a stage using *world*.

3. If exiting standalone Python scripts with `Ctrl-C`, it may need to be done twice to exit.

4. If more than one asset in URDF contains the same material name, only one material is created. Regardless if the parameters in the material are different. For example, if two meshes have materials with the name “material”, one is blue and the other is red, both meshes will be either red or blue. This also applies for textured materials.

5. When using `World` or `SimulationContext` from `isaacsim.core.api` with OmniGraph, make sure the graphs are created before the World or SimulationContext are initialized.

6. Using [replicator](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/basic_functionalities.html)’s `rep.new_layer()` functionality, which creates a new layer in which to place and randomize assets, may lead to issues in simulation scenarios where these assets are used. In such cases the use of `rep.new_layer()` can be omitted.

7. Dragging and dropping an asset with default values in OmniGraph nodes should be saved with scene and reloaded before hitting `Play` to make sure all values are correctly set.

8. If randomized materials are not loaded on time for synthetic data generation the [rt_subframes](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/subframes_examples.html#subframes-examples) must be set to be at least 2.

9. [Multiple Robot ROS 2 Navigation](ROS_2.md) tutorial has high CPU usage. If you observe instances of robots colliding or experiencing localization issues, it’s likely because the Nav2 stack is unable to properly synchronize with sensor data, resulting in missed controller commands.

10. There can be many warnings and other messages when running Isaac Sim. The amount of log output can be reduced by using the following command line arguments:

    ```bash
    --/log/level=error --/log/fileLogLevel=error --/log/outputStreamLevel=error
    ```

11. Using Replicator to write to S3 buckets with the built-in backend in Windows may require setting the credentials in the environment variables instead of the AWS config files. This is because of a possible path parsing error in boto3 on Windows.

12. When running standalone examples in Windows, in some scenarios, threads may not be properly cleaned up when the application is closed. This can usually be ignored because the application will still successfully close. As a workaround, you can add multiple `standalone_app.update()` calls before calling `standalone_app.close()`.

    ```bash
    Windows fatal exception: access violation
    
    Thread 0x00000634 (most recent call first):
    ```

13. The ROS 2 QoS Profile OmniGraph node is unable to save custom profiles unless you manually change the *createProfile* input to “Custom” first before updating the other fields.

14. In builds where ROS 2 joint-name override resolution does not honor `IsaacJointAPI` `isaac:NameOverride`, custom joint names might not appear on `/joint_states` or might not resolve through the **Isaac Joint Name Resolver** node. Use the authored USD joint prim names for control, or as a temporary legacy compatibility workaround only, author `isaac:nameOverride` on the affected joint prims. New joint assets should continue to use `IsaacJointAPI` `isaac:NameOverride`. Reserve lowercase `isaac:nameOverride` for non-joint prims and legacy compatibility. See [NameOverride Attribute](ROS_2.md).

15. **USD to URDF Exporter:**

    - The Collider meshes may be improperly included in the visuals. They can be manually removed from the URDF file.
    - The Body and Joints are authored in the URDF file in alphabetical order. They can be manually reordered in the URDF file.
    - Depending on the robot structure, some body names may be overriden due to the merging of different frames. Review the output and verify that it’s accurate.
    - The URDF exporter adds joint effort and velocity limits as *inf* when unbounded. This may make the URDF not import correctly if the URDF parser does not support *inf* values in Float.

16. The Isaac Sim asset path does not work directly with the Omniverse Kit file picker dialog. As a workaround, when using an S3 asset path with the Omniverse Kit file picker, copy and paste the path and hit `enter` instead of clicking **Select**.

17. Replicator synthetic data generation may require more subframes to be rendered for scenes with significant changes (e.g. moving objects or changing lighting conditions). See [RT Subframes Parameter](Synthetic_Data_Generation.md) and [subframes examples](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/subframes_examples.html#subframes-examples) for more information.

18. Franka Open Drawer example is not able to open the drawer by default on Blackwell GPU, increase the `self._physics_rate` to 600 will work correctly. The issue is currently under investigation.

19. When running in standalone mode, the Replicator `CosmosWriter` might skip generating videos from the recorded frames. In this case, run a few app updates before detaching the writer to make sure the videos will be generated.

20. When using Replicator for synthetic data generation (SDG) workflows, it is recommended to set the DLSS model to Quality mode to avoid rendering artifacts. At lower resolutions (especially below 600x600), the default Performance mode may cause issues such as transparent or incorrectly rendered edges in the generated images.

    ```python
    import carb.settings
    
    # Set DLSS to Quality mode (2) for best SDG results (Options: 0 (Performance), 1 (Balanced), 2 (Quality), 3 (Auto)
    carb.settings.get_settings().set("/rtx/post/dlss/execMode", 2)
    ```

21. Starting in Isaac Sim 5.0, the full Isaac Sim experience (`isaacsim.exp.full.kit`) enables Fixed Time Stepping by default so that `SimulationApp` workflows step the timeline deterministically. As a side effect, USD scenes that contain keyframe animations and that render below the target rate (typically 60 Hz) will appear slow or choppy in the GUI, because the timeline advances by a fixed `dt` per loop tick rather than by wall-clock time. The same scenes play back smoothly in USD Composer and in Isaac Sim 4.5, which use Variable stepping. To opt the GUI into Variable stepping for animation review/authoring, launch with all three of the following flags (the third prevents the `isaacsim.core.throttling` extension from re-enabling manual mode on every Play); see [Choppy or Slow Animation Playback (Fixed Time Stepping)](Help_FAQ.md) for the full discussion.

    ```bash
    ./isaac-sim.sh \
        --/app/player/useFixedTimeStepping=false \
        --/app/runLoops/main/manualModeEnabled=false \
        --/exts/isaacsim.core.throttling/enable_manualmode=false
    ```

22. The DL denoiser (DLSS Ray Reconstruction) can leave white-noise speckles on materials in simple scenes, for example purple floors in the [object reconstruction assets SDG example](Synthetic_Data_Generation.md). Disable `/rtx/dldenoiser/responsiveDenoising` to switch to a different, more temporally stable RR model; the denoiser stays on. Disabling it can introduce ghosting; for SDG that randomizes materials, wait additional subframes or reset DLSS history. See [White noise on materials with the DL denoiser](Synthetic_Data_Generation.md).

    ```python
    import carb.settings
    
    carb.settings.get_settings().set("/rtx/dldenoiser/responsiveDenoising", False)
    ```

23. In Isaac Sim 6.0 and 6.1, the RTX Lidar `echoId` field is always `0`, even for multi-echo Lidar profiles that report more than one return per emitted ray. This affects the `GenericModelOutput` buffer and every consumer that forwards the field, including the RTX sensor annotators and the ROS 2 point cloud publisher. Other per-return fields such as range and intensity are unaffected. There is no workaround; a fix is planned for a later release. See [Known issue: RTX Lidar echoId is always zero](Sensors.md).

24. Camera gizmos can block RTX sensor rendering. They are controlled by selecting **Show By Type > Cameras** in the viewport **eye** menu, which sets `/persistent/app/viewport/Viewport/Viewport0/scene/cameras/visible`. This setting is saved in `user.config.json`, so it persists across sessions. To work around this issue, turn off **Show By Type > Cameras** before you start the simulation, or launch Isaac Sim with `--/persistent/app/viewport/Viewport/Viewport0/scene/cameras/visible=false`.

25. Renaming or reparenting a render product, or one of its ancestor prims, after rendering starts can produce the following error:

    ```bash
    ValueError: Invalid object in Py_Graph in getWrappedGraphFromNode
    ```

    To avoid this error, finalize the prim hierarchy before rendering starts. Do not rename or reparent render products or their ancestor prims after they start rendering.

## Warnings

1. Warnings similar to the following can be ignored:

   - `[Warning] [omni.usd] Warning (secondary thread)`
   - `[Warning] [carb.tasking.plugin] Counter 0x7f25e002f8d0`
   - `[Warning] [rtx.neuraylib.plugin] [MDLC:COMPILER] 1.0 MDLC comp warn`
   - `[Warning] [rtx.mdltranslator.plugin] Unable to resolve`
   - `[Warning] [omni.tagging.plugin] Failed to discover tagging service`
   - `[Warning] [omni.isaac.dynamic_control.plugin] DcFindArticulationDof: Function called while not simulating`
   - `[Warning] [omni.isaac.dynamic_control.plugin] DcSetDofProperties: Function called while not simulating`
   - `[Warning] [omni.client.plugin] Tick: authentication: Could not connect to discovery service at "wss://...`

2. If there is unwanted noise in simulated depth images, disable anti-aliasing under the **Render Settings > Ray Tracing > Anti-Aliasing** tab by setting the `Algorithm` to `None`.

3. Pyperclip is used to copy text in some extensions, if you see the following message refer to the link to install a supported copy/paste mechanism:

   ```bash
   Pyperclip could not find a copy/paste mechanism for your system.
   For more information, see https://pyperclip.readthedocs.io/en/latest/index.html#not-implemented-error
   ```

4. If you see warnings similar to the following, they can be ignored:

   ```bash
   [Warning] [omni.client.python] Detected a blocking function. This will cause hitches or hangs in the UI. Please switch to the async version
   ```

   Make sure you have access to the Internet or a Nucleus server.

## Errors

1. These errors can be ignored while running the Omniverse Streaming Remote Client, if the client works as normal:

   ```bash
   ERROR [BifrostClient: Streamer] {2B436200} -  updateVideoSettingsForNVbProfile: profile 8 is not handled
   ERROR [NVST:ClientSession] {1E8D2700} -  Number of channels(2) is not valid for surround configuration
   ERROR [NVST:ClientSession] {1E8D2700} -  Either in stereo or error in receiving opus information from server
   
   ERROR [LAVCDecoder] {FC4A0700} - GERONIMO_ERROR 0xC0040006 GERONIMO_LAVCDECODER_DECODE: Packet decode failure.
   ERROR [GIOInterface] {DAFFD700} - GERONIMO_ERROR 0xC0020003 GERONIMO_IOINTERFACE_INVALID_AUDIO_FUNC: Audio Renderer is NULL.
   ERROR [NVST:ClientLibraryWrapper] {1E8D2700} -  Cannot find streamEventRaised for stream.media type 1
   ERROR [NVST:ClientLibraryWrapper] {1E8D2700} -  Cannot find streamEventRaised for stream.media type 2
   
   ERROR [NVST:RtspSessionPocoBase] {FB280700} -  perform() failed: 0
   ERROR [NVST:RtspPocoEvent] {FB280700} -  RTSP-XNvEvent Polling failed: 0, rc: 408
   
   ERROR [NVST:UdpRtpSource] {F9A7D700} -  UDP RTP Source: failed to receive data (Error: 0x80000013)
   ERROR [NVST:RtpSourceQueue] {F9A7D700} -  RtpSourceQueue: failed to read RTP packet (Result: 0X80000013)
   ERROR [BifrostClient: NvscWrapper] {1D0CF700} - Received old frame - current 7536 received 0
   ERROR [BifrostClient: Interface] {2B436200} - nvbSendInputEvent(). SessionIdentifier is ''
   ```

   ```bash
   ERROR [Geronimo::Analytics] {875D4140} - Failed to load dll with error: /../..//NvTelemetryAPI.so: cannot open shared object file: No such file or directory
   ERROR [BifrostClient: Streamer] {875D4140} - updateVideoSettingsForNVbProfile: profile 8 is not handled
   ERROR [NVST:ClientSession] {7EC38640} - Number of channels(2) is not valid for surround configuration
   ERROR [NVST:ServerControl] {4BFFF640} - Unknown server notification
   ERROR [GIOInterface] {49FFB640} - GERONIMO_ERROR 0xC0020003 GERONIMO_IOINTERFACE_INVALID_AUDIO_FUNC: Audio Renderer is NULL.
   ERROR [NVST:ClientLibraryWrapper] {7EC38640} - Cannot find streamEventRaised for stream.media type 1
   ERROR [NVST:ClientLibraryWrapper] {7EC38640} - Cannot find streamEventRaised for stream.media type 2
   [h264 @ 0x55580065b160] Cannot parallelize slice decoding with deblocking filter type 1, decoding such frames in sequential order
   To parallelize slice decoding you need video encoded with disable_deblocking_filter_idc set to 2 (deblock only edges that do not cross slices).
   Setting the flags2 libavcodec option to +fast (-flags2 +fast) will disable deblocking across slices and enable parallel slice decoding but will generate non-standard-compliant output.
   ERROR [BifrostClient: Streamer] {875D4140} - Sending Input event failed: Nvsc Error: NVST_R_GENERIC_ERROR (0x800b0000)
   ```

2. Error similar to the following happens when STOPPING and STARTING simulation again when using Isaac core world class. To stop the error trail, Reset the scene with one of the `world.reset` methods (in the core samples, this happen when pressing the RESET button on the UI).

   ```bash
   2021-06-01 19:16:51 [65,842ms] [Error] [omni.kit.app._impl] [py stderr]: AttributeError: 'NoneType' object has no attribute '<...>'
   
   At:
   <...>
   ```

3. If an asset contains an Action Graph and the Action Graph window is closed before re-opening the same asset, the following errors may appear and can be ignored:

   ```bash
   [Error] [omni.usd] TF_PYTHON_EXCEPTION (secondary thread): in TfPyConvertPythonExceptionToTfErrors at line 114 of /buildAgent/work/ca6c508eae419cf8/USD/pxr/base/tf/pyError.cpp -- Tf Python Exception
   
   [Error] [omni.kit.app.impl] [py stderr]: sys:1: RuntimeWarning: coroutine 'OmniGraphModel.__delayed_prim_changed' was never awaited
   RuntimeWarning: Enable tracemalloc to get the object allocation traceback
   
   [Error] [omni.graph] Invalid GraphObj object in Py_Graph in getNode
   ```

4. Errors when converting ShapeNet models may appear from the `omni.kit.asset_converter` extension when textures for the target model are missing from the input dataset. These errors can be ignored.

   ```bash
   [Error] [omni.kit.asset_converter.impl.omni_client_wrapper] Cannot copy from */images/texture2.jpg to */textures/texture2.jpg, error code: Result.ERROR_NOT_FOUND.
   ```

5. Errors when livestreaming. These errors can be ignored.

   ```bash
   [Error] [carb.livestream.plugin] nvstPushStreamData timeout for eye 0, stream (nil).
   [Error] [omni.kit.livestream.webrtc.plugin] NVST Error: NVST_R_FRAME_DROPPED
   [Error] [omni.kit.livestream.webrtc.plugin] NVST Error: NVST_R_BUSY
   ```

   If the stream remains connected and interactive, these messages do not require action. `NVST_R_BUSY` can appear while disconnecting one WebRTC client and reconnecting another; close the existing client session or reload the browser-based viewer before reconnecting.

6. Errors when using a Jupyter notebook. These errors can be ignored.

   ```bash
   [Error] [omni.kit.app.plugin] Can`t delay app ready event, it was already sent. Requester name: omni.usd
   ```

7. Errors while generating samples with `flying_things_4d.yaml` for larger value of `--num-scenes` (specially when running for stress test):

   ```bash
   [Error] [omni.physicsschema.plugin] Rigid Body of (/Replicator/SampledAssets/Population_9658d6d1/Ref_Xform_05/Ref) missing xformstack reset when child of rigid body (/Replicator/SampledAssets/Population_9658d6d1/Ref_Xform_05) in hierarchy. Simulation of multiple RigidBodyAPIs in a hierarchy will cause unpredicted results. Please fix the hierarchy or use XformStack reset.
   ```

8. Error like this when running Composer can be ignored.

   ```bash
   [Error] [omni.graph.core.plugin] /Replicator/SDGPipeline/OgnSampleCombine_03: [/Replicator/SDGPipeline] Assertion raised in compute - AttributeData 'OgnSampleCombine_03.outputs:samples' of type 'float3[]' required array of elements of length 3, got array with elements of size 1
   ```

9. When using the surface gripper between two objects that contain articulation root, the following error may appear and the surface Gripper won’t work. To avoid it, disable the Articulation API from the picked object.

   ```bash
   [Error] [omni.physx.plugin] PhysX error: PxD6JointCreate: actors must be different
   ```

10. Fatal error regarding `omni.sensors` plugin when running RTX Radar. Unless you have manually disabled Vulkan and MotionBVH, this error appears if you are using a below-minimum-spec GPU. Your GPU must be Ampere architecture or newer.

    ```bash
    [Warning] [omni.sensors.nv.radar.wpm_dmatapprox.plugin] MotionBVH activation state 0 doesn\'t match requested state 1
    [Fatal] [omni.sensors.nv.radar.wpm_dmatapprox.plugin] Running radar without MotionBVH is disallowed, to force it use --/app/sensors/nv/radar/runWithoutMBVH=true
    If you are running on Windows and have motionBVH enabled, be sure to enable Vulkan as well by passing --vulkan
    ```

11. Error regarding failure to process writer attach request when playing scene containing an OmniGraph, after changing *timeCodesPerSecond* setting. To resolve, save the scene, reopen it, then play it again.

    ```bash
    [Error] [omni.graph] Invalid Node object passed to Graph.get_graph_from_node
    [Error] [isaacsim.core.nodes.impl.base_writer_node] Could not process writer attach request (<omni.replicator.core.scripts.writers.NodeWriter object at 0x7355b3d175b0>, None), Invalid NodeObj object in Py_Node in getAttributes
    ```

12. In `omni.replicator.object`, the description file `demo_shader_attributes_diffuse.yaml` can have a corrupted JPEG error that the picture is not written before it’s used. We are looking into fixing it.

    ```bash
    [Error] [gpu.foundation.plugin] Couldn\'t process /tmp/carb.F3srY8/randomized_output.jpg, it might not have written completely. Reason: Failed to load image: Corrupt JPEG
    ```

13. omni.usd LoadModule errors can be ignored.

    ```bash
    [Error] [omni.usd] USD_MDL: in LoadModule ...
    ```

14. Following errors can be ignored when running ROS 2 Navigation and ROS_Nav2_Waypoint_Follower ActionGraph. These errors occur when starting and stopping simulation without ticking the impulse node inside the ROS_Nav2_Waypoint_Follower ActionGraph. The prim attribute for OrientReadPrimAttribute and TranslateReadPrimAttribute nodes will be set after ticking this graph.

    ```bash
    [Error] [omni.graph.core.plugin] /Graph/ROS_Nav2_Waypoint_Follower/OrientReadPrimAttribute: [/Graph/ROS_Nav2_Waypoint_Follower] Prim has not been set
    [Error] [omni.graph.core.plugin] /Graph/ROS_Nav2_Waypoint_Follower/TranslateReadPrimAttribute: [/Graph/ROS_Nav2_Waypoint_Follower] Prim has not been set
    ```

15. When `aux_output_level` is set on an RTX sensor authoring class (`isaacsim.sensors.experimental.rtx.Lidar`, `isaacsim.sensors.experimental.rtx.Radar`, or `isaacsim.sensors.experimental.rtx.Acoustic`), the following warning may appear in the log. This is harmless — the `usdrt` Fabric cache does not mirror `VtArray<std::string>` attributes, but the attribute is correctly set on the USD prim and read by the Replicator pipeline.

    ```bash
    [Warning] [usdrt.population.plugin] [UsdNoticeHandler] Unhandled attribute type VtArray<std::string> (prim attribute: _replicator:rendervar:GenericModelOutput:channels)
    ```

16. CUDA driver failures from the `omni.sensors.nv.lidar.lidar_core.plugin` (example below) on Ubuntu may be due to a system-level CUDA installation mismatch with the `omni.sensors` runtime-compiled libraries.

    ```bash
    [Error] [omni.sensors.nv.lidar.lidar_core.plugin] CUDA Driver CALL FAILED at line 522: the provided PTX was compiled with an unsupported toolchain.
    [Error] [omni.sensors.nv.lidar.lidar_core.plugin] CUDA Driver CALL FAILED at line 548: named symbol not found
    ```

    One workaround may be to set the `LD_LIBRARY_PATH` enviroment variable as follows, where `</path/to/isaac_sim_installation>` should be replaced with the path to your local Isaac Sim installation.

    ```bash
    export LD_LIBRARY_PATH=</path/to/isaac_sim_installation>/extscache/omni.sensors.nv.common-2.5.0-coreapi+lx64.r.cp310/bin:$LD_LIBRARY_PATH
    ```

17. Physics Inspector “failed to find internal joint” errors for robots with mimic joints does not affect the functionality of the mimic joints and can be ignored.

    ```bash
    [Error] [omni.physx.plugin] Usd Physics: failed to find internal joint object for PhysxMimicJointAPI at /Franka/panda_hand/panda_finger_joint2. Please ensure that the prim is a supported joint type and is part of an articulation.
    ```

18. The `omni.kit.telemetry` extension startup error with code `(error = 206)` on Windows is caused by a file path exceeding the length limit. Verify that the file path of `omni.telemetry.transmitter.exe` does not exceed 260 characters.

19. Python errors related to `tkinter` like the following indicate the user is attempting to use `tkinter` with the Python distribution shipped with Isaac Sim. This is not supported.

    ```bash
    File "/path/to/isaac_sim/installation/kit/python/lib/python3.11/tkinter/__init__.py", line 38, in <module>
        import _tkinter # If this fails your Python may not be configured for Tk
        ^^^^^^^^^^^^^^^
    ModuleNotFoundError: No module named '_tkinter'
    ```

20. Error when using [depth sensor AOVs](Sensors.md). The AOV number (eg. *38* below) may change, depending on the selected AOV.

    ```bash
    [Error] [rtx.postprocessing.plugin] DepthSensor: Texture sizes do not match: inColorTexDesc 1920x1080x1:11@0 inDepthTexDesc 1500x843x1:33@0
    [Error] [rtx.postprocessing.plugin] DepthSensor: Failed to allocate view resources for view 1 device 0
    [Error] [carb.scenerenderer-rtx.plugin] Failed to export AOV 38 to render product. The renderer did not generate the AOV texture
    ```

## Hang

1. On windows, when using the extension manager, clicking on the dependencies window will cause the viewport to go black and hang.
2. The WebRTC Client on Firefox may appear to hang after a few seconds when clicking the Play button. Using the Google Chrome or Chromium browser is recommended.

## Crash

1. Using compound nodes in OmniGraph may lead to a crash, we do not recommend using compound nodes in OmniGraph.

2. On multi-GPU systems, building a [MobilityGen](Synthetic_Data_Generation.md) scenario and then closing the stage (`File > New` / `Open` / `Exit`) can cause a fatal crash during teardown. As a workaround, pin CUDA work and rendering to the GPU that drives your display. Set `CUDA_VISIBLE_DEVICES` to its physical GPU index, then select CUDA device index 0 for rendering:

   ```bash
   CUDA_VISIBLE_DEVICES=<physical_render_gpu_index> ./isaac-sim.sh --/renderer/multiGpu/activeCudaGpus=0,
   ```

   For standalone `SimulationApp` workflows, pass `"active_cuda_gpus": [0]` in the launch configuration. See [Multi-GPU](Installation.md) for details about physical and CUDA GPU indexing.

---

<!-- page: migration_guides/index | Migration Guides -->

# Migration Guides

This section collects migration guides for upgrading existing Isaac Sim workflows to newer releases. Guides are grouped by the target Isaac Sim release version they help you migrate to.

---

<!-- page: migration_guides/isaac_sim_6_1/index | Isaac Sim 6.1 -->

# Isaac Sim 6.1

Migration guides for upgrading to Isaac Sim 6.1.

---

<!-- page: migration_guides/isaac_sim_6_1/robot_policy_examples | Robot Policy Examples Extension 7.0.0 -->

# Robot Policy Examples Extension 7.0.0

Isaac Sim 6.1 includes version 7.0.0 of the `isaacsim.robot.policy.examples` extension. The extension replaces `PolicyController` and its articulation-owning robot policy classes with `RobotPolicyRunner`, `PolicySpec`, and `PolicyArtifact`. The 7.0.0 version number belongs to the extension; it is not an Isaac Sim product version.

The old import paths remain available as migration shims. Importing a removed class succeeds, but constructing it raises a `RuntimeError` with replacement code for that class.

## Shipped Policies

Use the bundled specification that matches the old policy class:

| Extension 6.x class | Extension 7.0.0 construction |
| --- | --- |
| `AnymalFlatTerrainPolicy` | `RobotPolicyRunner(get_anymal_spec(), prim_path=...)` |
| `SpotFlatTerrainPolicy` | `RobotPolicyRunner(get_spot_spec(), prim_path=...)` |
| `Go2FlatTerrainPolicy` | `RobotPolicyRunner(get_go2_spec(), prim_path=...)` |
| `H1FlatTerrainPolicy` | `RobotPolicyRunner(get_h1_spec(), prim_path=...)` |
| `CartpolePolicy` | `RobotPolicyRunner(get_cartpole_spec(), prim_path=...)` |
| `FrankaOpenDrawerPolicy` | `RobotPolicyRunner(get_franka_spec(), prim_path=..., task_state_provider=make_franka_task_state_provider(cabinet))` |

For example:

```python
from isaacsim.robot.policy.examples import RobotPolicyRunner, get_spot_spec

runner = RobotPolicyRunner(
    get_spot_spec(),
    prim_path="/World/Spot",
    position=[0.0, 0.0, 0.8],
)
runner.spawn()  # While the timeline is stopped.

# After physics starts:
runner.initialize()

def on_physics_step(dt):
    runner.step(dt, command)
```

Call `step()` once per physics tick. The runner owns policy decimation, so do not add another decimation counter around it. Use `runner.articulation` in place of the old `policy.robot` property. Before replay, reset or teleport the articulation and then call `runner.initialize()`. Call `runner.close()` during teardown.

## Non-Shipped Policies

A non-shipped policy does not use a bundled `get_<robot>_spec()` factory. Group the policy files in a `PolicyArtifact`, create a `PolicySpec` for the robot, and pass that spec to `RobotPolicyRunner`:

```python
from isaacsim.robot.policy.examples import PolicyArtifact, PolicySpec, RobotPolicyRunner

artifact = PolicyArtifact.from_files(
    model_path="/path/to/policy.pt",
    env_config_path="/path/to/env.yaml",
    descriptor_path="/path/to/IO_descriptors.yaml",
)
spec = PolicySpec(
    name="my_policy",
    usd_path="/path/to/robot.usd",
    engines={"physx": artifact},
)
runner = RobotPolicyRunner(spec, prim_path="/World/Robot", training_engine="physx")
runner.spawn()
```

`model_path` must identify an exported TorchScript `.pt` or ONNX `.onnx` model, not a raw training checkpoint. `env_config_path` must identify the exported `env.yaml` from the same training configuration.

`descriptor_path` is the local path or `omniverse://` URL of the exported Isaac Lab `IO_descriptors.yaml` file for the same task configuration used to train the model. It is not another copy of `env.yaml`. The descriptor records the ordered policy observations and actions, their shapes, joint names, and authored scales, offsets, and clipping. The runner uses it to reconstruct the model input and output interface without robot-specific Python code.

For an already-defined manager-based Isaac Lab task, export the file from the Isaac Lab checkout:

```bash
./isaaclab.sh -p scripts/environments/export_io_descriptors.py \
    --task <task_name> --output_dir <output_dir>
```

This writes `<output_dir>/IO_descriptors.yaml`. You can instead request the descriptor when training by adding `--export_io_descriptors` to the Isaac Lab training command, for example:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task <task_name> --export_io_descriptors
```

See [Isaac Lab IO Descriptors 101](https://isaac-sim.github.io/IsaacLab/main/source/policy_deployment/01_io_descriptors/io_descriptors_101.html) for the export workflow and for attaching descriptors to custom observation and action terms. IO-descriptor export is available for manager-based environments.

Use `PolicyArtifact.from_training_run(run_dir)` when the run contains `exported/policy.pt`, `params/env.yaml`, and `io_descriptors/IO_descriptors.yaml`. Use `PolicyArtifact.from_bundle(bundle_dir)` for a flat directory containing `policy.pt` or `policy.onnx`, `env.yaml`, and `IO_descriptors.yaml`.

The automatic binding supports the observation and joint-action terms implemented by the extension. If a custom term cannot be reconstructed from its descriptor, provide `PolicySpec.binding` explicitly and, when the policy reads task-owned state outside the robot articulation, provide a `task_state_provider` to `RobotPolicyRunner`. The explicit binding must preserve the trained observation/action order and preprocessing exactly; an IO descriptor alone does not make an unsupported custom term executable.

## Related Topics

- [Reinforcement Learning Policies Examples in Isaac Sim](Robot_Simulation.md)

---

<!-- page: migration_guides/isaac_sim_6_0/index | Isaac Sim 6.0 -->

# Isaac Sim 6.0

Migration guides for upgrading to Isaac Sim 6.0.

---

<!-- page: migration_guides/isaac_sim_6_0/migration_strategy | Isaac Sim 6.0 Migration Strategy -->

# Isaac Sim 6.0 Migration Strategy

Use this page to plan a migration from Isaac Sim 5.x to Isaac Sim 6.0 before editing code. Isaac Sim 6.0 removes older compatibility shims, moves several runtime APIs to experimental packages, and deprecates some monolithic tools in favor of focused extensions or app-owned workflows.

## Python Runtime

Isaac Sim 5.1 bundles Python 3.11.13. Isaac Sim 6.0 bundles Python 3.12.13. Rebuild the following against the 6.0 Python runtime:

- Project virtual environments
- Compiled wheels
- Native Python extensions
- ROS 2 Python packages
- Custom message workspaces
- Machine learning (ML) dependencies

Do not copy a 5.x `site-packages` directory into a 6.0 installation, even when imports appear to resolve.

## Migration Order

Complete these steps in order:

1. Inventory your project.

   Run [Project Migration Audit](Release_Notes.md) or an equivalent project-owned inventory. Search the following for deprecated packages and workflow patterns:
   - Extension manifests
   - App `.kit` files
   - Python imports
   - Saved Universal Scene Description (USD) Action Graphs
   - ROS workspaces
   - Generated assets
   - Benchmark scripts
   - Continuous integration (CI) smoke tests

2. Remove the old `omni.isaac.*` compatibility layer first.

   If the project still uses `omni.isaac.*` extension names, migrate those names with [Renaming Extensions in Isaac Sim 4.5](Renaming_Extensions_in_Isaac_Sim_4_5.md) before applying the 6.0 guides.

3. Migrate runtime APIs by workflow.

   Do not replace all imports mechanically. Validate the lifecycle of each workflow: stage creation, simulation step, rendering, graph execution, writer output, and asset save/load.

4. Open saved USD stages in Isaac Sim 6.0 and save migrated copies.

   The deprecation manager handles some Action Graph and node namespace migrations when the stage opens. Save the stage after migration so future runs do not depend on compatibility bridges.

5. Keep deprecated extensions enabled only as a short transition aid.

   A migrated project should not enable deprecated packages unless the remaining dependency is intentional, documented, and scheduled for removal.

## Coverage Matrix

| 6.0 change area | Migration action | Validation target |
| --- | --- | --- |
| Removed `omni.isaac.*` compatibility shims | Migrate extension dependencies and imports to `isaacsim.*` using [Renaming Extensions in Isaac Sim 4.5](Renaming_Extensions_in_Isaac_Sim_4_5.md). | App starts without `omni.isaac.*` extension names. |
| Project-wide migration inventory | Run [Project Migration Audit](Release_Notes.md) and assign every required finding to a workflow owner before editing code. | Audit findings have owners and map to runtime validation tasks. |
| Core API, prim wrappers, and utilities | Use [Core API to Core Experimental API](Release_Notes.md) and replace `World`-centric code with explicit stage, simulation, and rendering managers. | One reset, step, render, and callback cycle succeeds. |
| Camera, RTX, and physics sensors | Use the sensor migration guides in this section and move authoring to `isaacsim.sensors.experimental.*` APIs. | Sensor prims load, render or simulate, and publish expected data. |
| Sensor timing, external simulation time, and RTX Lidar assets | Use [Sensor Timing and RTX Lidar Asset Migration](Release_Notes.md) to replace helper-node frame skipping with sensor `tickRate` and convert legacy Camera-prim RTX Lidar JSON assets. | Observed sensor cadence, timestamps, and converted OmniLidar assets match the project baseline. |
| ROS 2 OmniGraph publisher node inputs | Use [ROS 2 OmniGraph Nodes](Release_Notes.md) and feed publisher nodes from dedicated source nodes. | Saved graphs load without deprecated prim-path inputs. |
| ROS 2 sensor helper and point-cloud graphs | Use [ROS 2 Sensor Graph Migration](Release_Notes.md) for CameraInfo calibration, RTX helper scheduling, and PointCloud2 metadata flags. | ROS image, CameraInfo, Lidar, Radar, and PointCloud2 messages match the expected fields and cadence. |
| Isaac Sim ROS workspace package layout | Use [ROS 2 Workspace Package Migration](Release_Notes.md) for the `isaacsim` to `isaacsim_bringup` rename and `ament_python` package layout. | `colcon build` and the project launch files pass. |
| ROS 2 `URDFImportFromROS2Node` command | Replace the deprecated Kit command with `RobotDefinitionReader` and `URDFImporter`. | Imported robot USDs load with the expected articulation and assets. |
| URDF, MJCF, exporter, and robot asset pipeline | Use [URDF, MJCF, and Robot Asset Pipeline Changes](Release_Notes.md) for importer APIs, tri-state base type, ROS 2 robot descriptions, exporter checks, and Asset Transformer workflows. | Imported and exported robot assets preserve joints, drives, materials, references, and base behavior. |
| Robot asset paths and multiphysics variants | Use [Robot Asset Path Migration](Release_Notes.md) to review `/Isaac/Robots` references and move to `/Isaac/Robots_Multiphysics` only when a catalog entry exists and validation status is acceptable. | Migrated robot paths load, reset or step, initialize controllers, and preserve the workflow’s expected prim, joint, sensor, and material assumptions. |
| Replicator domain randomization | Use [Replicator Domain Randomization Extension](Release_Notes.md) and enable `isaacsim.replicator.experimental.domain_randomization`. | Randomization triggers and writer outputs still occur. |
| MobilityGen package and recordings | Use [MobilityGen Package and Recordings](Release_Notes.md) and convert old `state/common/*.npy` recordings to `*.npz`. | Replayed recordings produce nonzero steps. |
| Manipulator and wheeled robot packages | Use [Manipulator and Wheeled Robot Extension Split](Release_Notes.md) and split Python APIs, examples, and OmniGraph nodes into the new packages. | Robot commands and graph nodes execute during playback. |
| Robot motion generation | Use [Robot Motion Generation APIs](Release_Notes.md) and move to the experimental motion-generation API plus cuMotion or PINK. | Known start and goal states still satisfy error and collision checks. |
| Extension Template Generator | Use [Extension Template Generator to CLI Templates](Release_Notes.md) and generate new extensions with `./repo.sh template new`. | Generated extension builds and its startup test passes. |
| Robot Wizard and mesh merge | Use [Robot Wizard and Mesh Merge Tool Migration](Release_Notes.md); split the old wizard workflow across importers, robot setup tools, XRDF editor, Robot Schema, Asset Transformer, and Scene Optimizer. | Saved robot assets reload with valid schema, joints, drives, and mesh optimization. |
| `isaacsim.replicator.agent` 0.x | Use [Replicator Agent (IRA)](Release_Notes.md). | Existing actor SDG configs load through the 1.x schema. |
| Surface gripper compiled-binding imports | Use [Surface Gripper Bindings](Release_Notes.md); update deep imports of `_surface_gripper` to the `bindings` submodule or the package-root re-export. | Migrated imports resolve and the gripper interface acquires. |
| Benchmark services | Use [Benchmark Services Migration](Release_Notes.md) and replace constructor flags such as `gpu_frametime=True` with explicit recorder lists. | Benchmark output still contains every KPI consumed by dashboards and CI. |
| `isaacsim.asset.browser` | Use `omni.simready.content.browser` and update app dependencies. | **Content Browser** opens the expected SimReady folders. |
| `omni.isaac.ml_archive` | Install PyTorch and related ML dependencies directly, or explicitly enable the deprecated extension only for a legacy workflow. | ML imports resolve from the project environment. |
| Removed app selector, benchmark examples, Scene Blox, asset browser, and ML archive | Use [Removed Tools and Replacements](Release_Notes.md). Remove no-replacement dependencies, migrate asset browser usage to `omni.simready.content.browser`, and install ML dependencies directly. | App manifests no longer enable removed extensions, and startup logs have no missing-extension errors. |

## Validation Plan

Use a layered validation pass after each migrated workflow:

- Static inventory: search manifests, imports, launch files, and saved graph assets for deprecated extension names.
- Startup smoke test: start the app or extension with the migrated dependency set and fail on missing-extension, missing-node, or import errors.
- Runtime smoke test: run at least one reset, one simulation step, and any workflow-specific output path such as render products, ROS messages, writers, robot commands, or saved USD assets.
- Data compatibility test: replay or convert representative saved artifacts, including MobilityGen recordings, USD Action Graphs, robot USDs, and ROS launch files.
- Regression comparison: compare a small known scene against the 5.x baseline using the project metric that matters: joint error, transform count, sensor frames, annotations, writer rows, or launch success.

Do not consider a migration complete because imports resolve. Many 6.0 changes affect lifecycle ownership, graph data flow, USD authoring, and package layout, so the migrated path must run through the same state transitions used by the customer workflow.

---

<!-- page: migration_guides/isaac_sim_6_0/project_migration_audit | Project Migration Audit -->

# Project Migration Audit

Before editing code, run an inventory over the project. Isaac Sim 6.0 introduces changes in the following areas:

- Extension names
- Python APIs
- Saved Action Graph inputs
- ROS workspace package layout
- Sensor timing behavior
- Robot import/export APIs
- Benchmark recorders
- No-replacement tools

A static audit does not prove that the migration is complete, but it identifies the workflows that need runtime validation.

## Audit Scope

Include all project-owned files that can reference Isaac Sim behavior:

- App `.kit` files and extension `extension.toml` files
- Python scripts, tests, notebooks converted to scripts, benchmark entry points, and continuous integration (CI) smoke tests
- Universal Scene Description (USD) and USDA stages that contain saved Action Graphs
- ROS 2 launch files, package manifests, `setup.py` files, and `CMakeLists.txt` files in downstream workspaces
- Robot assets and import scripts that use URDF, MJCF, mesh merge, or robot setup tools
- Synthetic data and sensor configs, including MobilityGen recordings, RTX Lidar JSON configs, Replicator writers, and benchmark scripts

## Static Audit Helper

Use the helper from the Isaac Sim source repository (`source/tools/isaac_sim_migration`). It scans a project root for patterns that usually require manual 6.0 migration review.

**Note**

The Isaac Sim source repository also includes an agent-facing migration skill at `skills/isaac-sim-migration/SKILL.md`. The skill is part of the source checkout, not the installed Isaac Sim package. If you work from a source checkout and use an agent that supports `SKILL.md` workflows, load that skill before running this audit. The skill is aware of this script and gives the agent a concise workflow for running it, triaging findings, and planning follow-up runtime validation.

**Note**

This helper is not a complete migration analyzer. It can miss Isaac Sim usage hidden behind project wrappers, generated files, binary USD layers, dynamic imports, custom OmniGraph nodes, extension settings, or behavior that only appears at runtime. Treat a clean report as a starting point for manual review and runtime validation, not as proof that the project is fully migrated.

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static inventory helper for Isaac Sim 6.0 migration planning.

Run this script against a project checkout before editing code. It reports
imports, extension dependencies, saved graph tokens, ROS workspace files, and
benchmark patterns that usually need manual migration review.

This script is not a complete migration analyzer. It can miss project wrappers,
generated files, binary USD layers, dynamic imports, custom OmniGraph nodes,
extension settings, and behavior that only appears at runtime.

By default, findings are reported as migration inventory and the script exits
successfully. Use ``--fail-on required`` or ``--fail-on any`` only when a CI
job intentionally gates on unresolved migration findings.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

SKIP_DIRS = {
    ".git",
    ".hg",
    ".mypy_cache",
    ".ruff_cache",
    ".svn",
    ".venv",
    "__pycache__",
    "_build",
    "build",
    "dist",
    "install",
    "node_modules",
}

TEXT_SUFFIXES = {
    ".cfg",
    ".ini",
    ".json",
    ".kit",
    ".md",
    ".ogn",
    ".py",
    ".rst",
    ".toml",
    ".usda",
    ".usd",
    ".xml",
    ".yaml",
    ".yml",
}


@dataclass(frozen=True)
class Rule:
    category: str
    pattern: str
    message: str
    guide: str
    severity: str = "review"
    file_patterns: tuple[str, ...] = ()


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    category: str
    severity: str
    match: str
    message: str
    guide: str


RULES = [
    Rule(
        "Extension namespace",
        r"\bomni\.isaac\.[A-Za-z0-9_.]*",
        "Migrate old omni.isaac extension names and imports to isaacsim names before applying the 6.0 guides.",
        "isaac_sim_4_5/extensions_renaming",
        "required",
    ),
    Rule(
        "Python runtime",
        r"\b(python_requires|requires-python|python3\.11|Python 3\.11|cp311|py311|3\.11\.13)\b",
        "Review Python runtime pins and rebuild project environments, compiled wheels, ROS Python packages, and ML dependencies for Isaac Sim 6.0's Python 3.12 runtime.",
        "isaac_sim_6_0/migration_strategy",
    ),
    Rule(
        "Core API",
        r"\bisaacsim\.core\.(api|prims|utils)\b",
        "Move Core API, prim wrappers, and utilities to isaacsim.core.experimental.* or explicit managers.",
        "isaac_sim_6_0/core_api_to_core_experimental",
        "required",
    ),
    Rule(
        "Sensor API",
        r"\bisaacsim\.sensors\.(camera|rtx|physics|physx)\b",
        "Review sensor package migration, including RTX sensor authoring, physics sensors, and OmniGraph node namespaces.",
        "isaac_sim_6_0/sensors_camera_to_experimental_rtx",
        "required",
    ),
    Rule(
        "Camera prim RTX lidar",
        r"\b(RtxLidar|IsaacRtxLidarSensorAPI|lidar_config|json_config|config_file_name|Camera[^\n]{0,80}RTX|RTX[^\n]{0,80}Camera|OmniSensorGenericLidarCoreAPI)\b",
        "If this file configures RTX lidar assets, verify Camera-prim JSON sensors were converted to OmniSensor/OmniLidar assets.",
        "isaac_sim_6_0/sensor_timing_and_rtx_lidar_asset_migration",
    ),
    Rule(
        "RTX lidar tool path",
        r"\bsource/tools/isaacsim\.sensors\.rtx\b|convert_lidar_json_to_usda\.py|set_lidar_tick_rates\.py",
        "Use the packaged 6.0 lidar conversion tools under tools/isaacsim.sensors.rtx and validate converted OmniSensor/OmniLidar assets.",
        "isaac_sim_6_0/sensor_timing_and_rtx_lidar_asset_migration",
    ),
    Rule(
        "PhysX raycast sensor",
        r"\b(_range_sensor|get_linear_depth_data|get_point_cloud_data|get_prim_data|send_next_batch|set_next_batch_rays|sensor_pattern|origin_offsets|rotationRate|curtainLength|curtainAxis|numRays|forwardAxis)\b",
        "Migrate deprecated PhysX generic, lidar, or lightbeam raycast sensors to isaacsim.sensors.experimental.physics.RaycastSensor.",
        "isaac_sim_6_0/sensors_physx_lidar_to_physics_raycast",
        "required",
    ),
    Rule(
        "ROS 2 publisher graph",
        r"\b(ROS2PublishTransformTree|ROS2PublishJointState|ROS2PublishOdometry|IsaacComputeOdometry)\b",
        "Audit saved Action Graphs for deprecated prim-resolving ROS 2 publisher inputs.",
        "isaac_sim_6_0/ros2_omnigraph_migration",
        "required",
    ),
    Rule(
        "ROS 2 publisher graph prim inputs",
        r"\b(targetPrim|targetPrims)\b",
        "Review saved USD Action Graphs for deprecated prim-resolving ROS 2 publisher inputs.",
        "isaac_sim_6_0/ros2_omnigraph_migration",
        "review",
        ("*.usd", "*.usda"),
    ),
    Rule(
        "ROS 2 sensor graph",
        r"\b(frameSkipCount|fullScan|outputNormal|outputIntensity|outputTimestamp|outputObjectId)\b",
        "Review ROS 2 sensor helper, point-cloud, and metadata-output migration.",
        "isaac_sim_6_0/ros2_sensor_graph_migration",
        "required",
    ),
    Rule(
        "Multitick timing",
        r"\bomni:sensor:tickRate\b",
        "Review multitick and external simulation time ownership; sensor tick timing changed in 6.0.",
        "isaac_sim_6_0/sensor_timing_and_rtx_lidar_asset_migration",
        "review",
    ),
    Rule(
        "ROS 2 workspace",
        r"\b(isaacsim_bringup|cmdvel_to_ackermann|h1_fullbody_controller|isaac_moveit|ament_cmake|ament_python|run_isaacsim\.launch\.py|dds_type|use_internal_libs)\b",
        "Review ROS workspace package rename, ament_python layout, launcher parameters, and distro-specific validation.",
        "isaac_sim_6_0/ros2_workspace_package_migration",
    ),
    Rule(
        "Old ROS package name",
        r"<name>\s*isaacsim\s*</name>|\bget_package_share_directory\([\"']isaacsim[\"']\)|\bros2\s+launch\s+isaacsim\b",
        "Rename downstream references from the old isaacsim ROS package to isaacsim_bringup.",
        "isaac_sim_6_0/ros2_workspace_package_migration",
        "required",
    ),
    Rule(
        "Robot asset path",
        r"/Isaac/Robots/",
        "Review robot asset references for available /Isaac/Robots_Multiphysics catalog entries and validation status.",
        "isaac_sim_6_0/robot_asset_path_migration",
    ),
    Rule(
        "URDF importer API",
        r"\b(URDFImportFromROS2Node|URDFCreateImportConfig|URDFParseText|URDFParseFile|URDFParseAndImportFile|URDFImportRobot|acquire_urdf_interface|fix_base|merge_mesh)\b|_urdf\.ImportConfig|_mjcf\.ImportConfig",
        "Review URDF importer API changes, ROS 2 robot-description import, and tri-state base behavior.",
        "isaac_sim_6_0/urdf_mjcf_importer_exporter_pipeline",
        "required",
    ),
    Rule(
        "URDF mimic joint schema",
        r"\b(PhysxMimicJointAPI|PhysxSchema\.PhysxMimicJointAPI|physxMimicJoint|PhysxMimic|physx:mimic)\b",
        "Update mimic-joint validators and exporters for NewtonMimicAPI and newton:mimicJoint/newton:mimicCoef0/newton:mimicCoef1 attributes.",
        "isaac_sim_6_0/urdf_mjcf_importer_exporter_pipeline",
        "required",
    ),
    Rule(
        "Robot setup",
        r"\b(isaacsim\.robot_setup\.wizard|isaacsim\.util\.merge_mesh|MergeMeshRule|omni\.scene\.optimizer\.core)\b",
        "Split Robot Wizard and mesh-merge workflows across supported robot setup and Scene Optimizer tools.",
        "isaac_sim_6_0/robot_setup_wizard_and_mesh_merge",
        "required",
    ),
    Rule(
        "Robot control",
        r"\bisaacsim\.robot\.(manipulators|wheeled_robots)\b",
        "Migrate robot control packages to the experimental manipulator or wheeled robot packages.",
        "isaac_sim_6_0/robot_control_extensions_to_experimental",
        "required",
    ),
    Rule(
        "Robot motion",
        r"\bisaacsim\.robot_motion\.(lula|motion_generation|lula_test_widget)\b",
        "Migrate motion-generation code to experimental motion generation, cuMotion, or PINK.",
        "isaac_sim_6_0/robot_motion_to_experimental_motion_generation",
        "required",
    ),
    Rule(
        "Replicator",
        r"\bisaacsim\.replicator\.(domain_randomization|mobility_gen|scene_blox|agent)\b|state/common/.*\.npy",
        "Review Replicator domain randomization, MobilityGen recordings, Scene Blox removal, and Agent 1.x migration.",
        "isaac_sim_6_0/replicator_domain_randomization_to_experimental",
        "required",
    ),
    Rule(
        "Domain randomization registration",
        r"\bregister_(rigid_prim|articulation)_view\s*\(",
        'In Isaac Sim 6.0, register_rigid_prim_view and register_articulation_view require an explicit name argument, e.g. register_rigid_prim_view(view, "object_view").',
        "isaac_sim_6_0/replicator_domain_randomization_to_experimental",
        "required",
    ),
    Rule(
        "Replicator Agent config",
        r"\b(scene\.asset_path|nova_carter_num|iw_hub_num|camera_num|camera_list|command_file)\b",
        "Review Isaac Replicator Agent 0.x configs for the 1.x schema, including environment.base_stage_asset_path, named actor groups, and inline routines/triggers.",
        "isaac_sim_6_0/ext_isaacsim_replicator_agent_migration_guide",
    ),
    Rule(
        "Replicator Agent config",
        r"^\s{0,4}(response|incident):\s*(?:#.*)?$",
        "Review Isaac Replicator Agent 0.x response or incident config sections for the 1.x routine and trigger schema.",
        "isaac_sim_6_0/ext_isaacsim_replicator_agent_migration_guide",
        file_patterns=("*.yaml", "*.yml"),
    ),
    Rule(
        "Benchmark services",
        r"\b(gpu_frametime\s*=|IsaacUpdateFrametimeCollector)\b",
        "Remove removed gpu_frametime constructor arguments and legacy frame-time collectors.",
        "isaac_sim_6_0/benchmark_services_migration",
        "required",
    ),
    Rule(
        "Benchmark registry import",
        r"from\s+isaacsim\.benchmark\.services\s+import[^\n]*MeasurementDataRecorderRegistry",
        "Import MeasurementDataRecorderRegistry from isaacsim.benchmark.services.datarecorders.",
        "isaac_sim_6_0/benchmark_services_migration",
        "required",
    ),
    Rule(
        "Benchmark services inventory",
        r"\b(DEFAULT_RECORDERS|MeasurementDataRecorderRegistry|BaseIsaacBenchmark)\b|\brecorders\s*=",
        "Review benchmark recorder selection and custom recorder registration during migration.",
        "isaac_sim_6_0/benchmark_services_migration",
    ),
    Rule(
        "Removed tools",
        r"\b(isaacsim\.app\.selector|isaacsim\.benchmark\.examples|isaacsim\.replicator\.scene_blox|isaacsim\.asset\.browser|omni\.isaac\.ml_archive)\b",
        "Remove no-replacement tools or migrate to the documented replacement dependency.",
        "isaac_sim_6_0/removed_tools_and_replacements",
        "required",
    ),
    Rule(
        "Extension templates",
        r"\bisaacsim\.examples\.extension\b|Extension Template Generator",
        "Generate new extensions with ./repo.sh template new instead of the deprecated extension template UI.",
        "isaac_sim_6_0/extension_template_generator_to_cli_templates",
        "required",
    ),
]


def is_binary_usd_crate(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            return stream.read(8) == b"PXR-USDC"
    except OSError:
        return False


def should_scan(path: Path, relative_parts: tuple[str, ...]) -> bool:
    if any(part in SKIP_DIRS for part in relative_parts):
        return False
    if path.suffix == ".usd" and is_binary_usd_crate(path):
        return False
    return path.suffix in TEXT_SUFFIXES


def iter_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and should_scan(path, path.relative_to(root).parts):
            yield path


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def scan_file(root: Path, path: Path, rules: list[tuple[Rule, re.Pattern[str]]]) -> list[Finding]:
    relative = path.relative_to(root).as_posix()
    try:
        text = read_text(path)
    except OSError:
        return []

    findings: list[Finding] = []
    applicable_rules = [
        (rule, regex)
        for rule, regex in rules
        if not rule.file_patterns or any(path.match(pattern) for pattern in rule.file_patterns)
    ]
    for line_number, line in enumerate(text.splitlines(), start=1):
        for rule, regex in applicable_rules:
            match = regex.search(line)
            if match:
                findings.append(
                    Finding(
                        file=relative,
                        line=line_number,
                        category=rule.category,
                        severity=rule.severity,
                        match=match.group(0),
                        message=rule.message,
                        guide=rule.guide,
                    )
                )
    return findings


def scan(root: Path) -> list[Finding]:
    compiled = [(rule, re.compile(rule.pattern)) for rule in RULES]
    findings: list[Finding] = []
    for path in iter_files(root):
        findings.extend(scan_file(root, path, compiled))
    return findings


def print_text(findings: list[Finding], max_results: int) -> None:
    shown = findings if max_results == 0 else findings[:max_results]
    if not findings:
        print("No Isaac Sim 6.0 migration patterns were found.")
        return

    for finding in shown:
        print(f"{finding.severity.upper()}: {finding.file}:{finding.line}: {finding.category}")
        print(f"  match: {finding.match}")
        print(f"  action: {finding.message}")
        print(f"  guide: {finding.guide}")

    hidden = len(findings) - len(shown)
    if hidden > 0:
        print(f"\n{hidden} additional findings hidden. Re-run with --max-results 0 to show all findings.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Project root to scan.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    parser.add_argument("--max-results", type=int, default=200, help="Maximum findings to print; use 0 for all.")
    parser.add_argument(
        "--fail-on",
        choices=("none", "required", "any"),
        default="none",
        help=(
            "Exit nonzero for matching findings. The default, 'none', treats "
            "the report as migration inventory rather than a CI gate."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"Path does not exist: {root}")
    if not root.is_dir():
        raise SystemExit(f"Path is not a directory: {root}")

    findings = scan(root)
    findings.sort(key=lambda item: (item.severity != "required", item.file, item.line, item.category))
    if args.json:
        print(json.dumps([asdict(finding) for finding in findings], indent=2))
    else:
        print_text(findings, args.max_results)
    if args.fail_on == "any" and findings:
        return 1
    if args.fail_on == "required" and any(finding.severity == "required" for finding in findings):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Run it from a source checkout:

```bash
python source/tools/isaac_sim_migration/audit_isaac_sim_6_0.py /path/to/project --max-results 0
```

The Isaac Sim 6.0.0 package does not bundle `tools/isaac_sim_migration/`. When no source checkout is available, copy `audit_isaac_sim_6_0.py` from the Isaac Sim repository into the project and run it with any Python 3; the script has no dependencies beyond the Python standard library.

Use `--json` when wiring the audit into CI. The default exit code is success so a raw audit run serves as migration inventory. Do not gate CI on `review` findings; inspect them manually. Treat `required` findings as workflow owners to investigate, not as automatic replacements. If a project intentionally wants CI to fail on unresolved migration inventory, pass `--fail-on required` or `--fail-on any` explicitly.

## Finding Triage

| Finding class | What to inspect | Primary guide |
| --- | --- | --- |
| `omni.isaac.*` extension names | App manifests, extension dependencies, imports, and tests that still use the old compatibility layer. | [Renaming Extensions in Isaac Sim 4.5](Renaming_Extensions_in_Isaac_Sim_4_5.md) |
| Python runtime pins | Project virtual environments, compiled wheels, native extensions, ROS 2 Python packages, custom message workspaces, and ML dependencies pinned to Python 3.11. | [Isaac Sim 6.0 Migration Strategy](Release_Notes.md) |
| Core API, prim wrappers, or utilities | Code that owns stages, simulation steps, render products, callbacks, semantics, rotations, and object helpers. | [Core API to Core Experimental API](Release_Notes.md) |
| Camera, RTX, physics, or PhysX sensor packages | Sensor authoring APIs, saved sensor prims, OmniGraph nodes, PhysX raycast sensors, RTX Lidar conversion tools, and runtime read loops. | [Sensor Timing and RTX Lidar Asset Migration](Release_Notes.md) |
| ROS 2 publisher Action Graphs | Saved graphs that connect prim paths directly to ROS publisher nodes. | [ROS 2 OmniGraph Nodes](Release_Notes.md) |
| ROS 2 camera, Lidar, Radar, or point-cloud graphs | `frameSkipCount`, `fullScan`, point-cloud metadata, CameraInfo calibration, and render-product sizing. | [ROS 2 Sensor Graph Migration](Release_Notes.md) |
| ROS 2 workspaces | Package names, `ament_python` conversion, console scripts, launcher parameters, and distro-specific dependencies. | [ROS 2 Workspace Package Migration](Release_Notes.md) |
| URDF, MJCF, and robot asset pipeline | Importer/exporter scripts, ROS 2 robot-description import, base-type behavior, mimic joints, mesh merge, and Asset Transformer profiles. | [URDF, MJCF, and Robot Asset Pipeline Changes](Release_Notes.md) |
| Robot asset paths | Hardcoded or configured `/Isaac/Robots` references that might have a multiphysics catalog replacement. | [Robot Asset Path Migration](Release_Notes.md) |
| Robot control and motion packages | Manipulator, wheeled robot, motion-generation, and Lula dependencies that moved to experimental packages. | [Manipulator and Wheeled Robot Extension Split](Release_Notes.md), [Robot Motion Generation APIs](Release_Notes.md) |
| Replicator workflows | Domain randomization registration, MobilityGen recordings, Replicator Agent 0.x configs, Scene Blox removal, and Agent 1.x migration. | [Replicator Domain Randomization Extension](Release_Notes.md), [Replicator Agent (IRA)](Release_Notes.md) |
| Benchmark scripts | `gpu_frametime=True`, recorder selection, warmup frames, and custom collectors. | [Benchmark Services Migration](Release_Notes.md) |
| Removed tools | Dependencies on app selector, benchmark examples, Scene Blox, asset browser, and `omni.isaac.ml_archive`. | [Removed Tools and Replacements](Release_Notes.md) |
| Extension templates | Dependencies on the deprecated extension template UI or sample extension package. | [Extension Template Generator to CLI Templates](Release_Notes.md) |

## Validation Gate

The static audit is only the first gate. For every finding that maps to a customer workflow, run a matching runtime smoke test:

- Extension or app startup with the migrated dependency set
- One stage load, one reset if applicable, one simulation step, and one render when the workflow uses render products or RTX sensors
- Saved USD graph open and save after deprecation-manager migration
- ROS 2 message publication or launch validation for ROS workflows
- Asset import/export round-trip for robot assets
- Benchmark phase collection for performance workflows
- Comparison against a small 5.x baseline metric, such as joint names, frame IDs, sensor frame cadence, PointCloud2 fields, writer rows, or KPI names

Do not clear a finding because imports resolve. Many 6.0 changes affect data flow, timing ownership, file layout, and generated USD authoring.

Record the validation evidence with the migration merge request (MR) or customer project:

- Isaac Sim build or public release version used for the smoke test
- Launch command, app experience, ROS environment, and any explicit launcher parameters
- Input asset, scene, graph, or package under test
- Expected 5.x behavior and observed 6.0 behavior
- Pass/fail result, error log path, and owner for any remaining gap

---

<!-- page: migration_guides/isaac_sim_6_0/core_api_to_core_experimental | Core API to Core Experimental API -->

# Core API to Core Experimental API

Isaac Sim 6.0 deprecates the `isaacsim.core.api`, `isaacsim.core.prims`, and `isaacsim.core.utils` extensions. Use the `isaacsim.core.experimental.*` extensions for new simulation code.

## Concept Mapping

| Deprecated extension or concept | Replacement |
| --- | --- |
| `isaacsim.core.api` | Use the focused `isaacsim.core.experimental.*` extensions plus `isaacsim.core.simulation_manager` for simulation lifecycle callbacks. |
| `World` and `SimulationContext` helper workflows | Create or open stages with `isaacsim.core.experimental.utils.stage` and coordinate stepping, timeline, and callbacks with `SimulationManager`. |
| `isaacsim.core.prims` | Use `isaacsim.core.experimental.prims` for `Articulation`, `RigidPrim`, `XformPrim`, and related prim wrappers. |
| `isaacsim.core.utils` | Use `isaacsim.core.experimental.utils` for stage, prim, transform, app, and physics-scene utility functions. |
| Legacy object helpers under `isaacsim.core.api.objects` | Use `isaacsim.core.experimental.objects` and the lower-level Universal Scene Description (USD) APIs when authoring prims directly. |
| Legacy material helpers | Use `isaacsim.core.experimental.materials`. |

## Migration Approach

Follow these steps to migrate from the deprecated extensions:

1. Replace imports from the deprecated extensions with the matching `isaacsim.core.experimental` module.
2. Replace `World`-centric lifecycle code with explicit stage creation, timeline control, and `SimulationManager` callbacks.
3. Replace legacy prim views with the experimental prim wrappers. These wrappers are designed to work across USD, Fabric, PhysX tensors, and Newton tensors.
4. Remove code that uses APIs listed in [Removed APIs and APIs Without a Direct Replacement](Release_Notes.md). Isaac Sim 6.0 removed some of those APIs because the underlying PhysX feature no longer exists, so there is no drop-in replacement.
5. Run one initialization/reset/step/render loop and verify that callbacks, robot commands, contact queries, and render-product creation still occur in the expected order.

## Import Replacements

| 5.x import | 6.0 import or action |
| --- | --- |
| `from isaacsim.core.api import World, SimulationContext` | Use `isaacsim.core.experimental.utils.stage` for stage creation, `isaacsim.core.simulation_manager.SimulationManager` for stepping and callbacks, and `isaacsim.core.rendering_manager.RenderingManager` for rendering. |
| `from isaacsim.core.prims import RigidPrim, XFormPrim, Articulation` | Use `from isaacsim.core.experimental.prims import RigidPrim, XformPrim, Articulation`. |
| `from isaacsim.core.api.objects import DynamicCuboid` and similar helpers | Use objects from `isaacsim.core.experimental.objects` such as `Cube`, `Sphere`, `GroundPlane`, and lower-level USD authoring where there is no object helper. |
| `from isaacsim.core.api.materials import PhysicsMaterial` and material subclasses | Use `isaacsim.core.experimental.materials`, which provides separate `SurfaceDeformableMaterial` and `VolumeDeformableMaterial` classes. The legacy `DeformableMaterial` raises `NotImplementedError` in 6.0. |
| `from isaacsim.core.utils import nucleus` | Use `isaacsim.storage.native`. For newly authored code, prefer the sync/async `resolve_asset_path` helpers when resolving asset URLs. |
| `isaacsim.core.utils.semantics` helpers using `Semantics.SemanticsAPI` | Use `isaacsim.core.experimental.utils.semantics` and `UsdSemantics.LabelsAPI` helpers such as `add_labels()`, `get_labels()`, `remove_labels()`, and `upgrade_prim_semantics_to_labels()`. |
| `isaacsim.core.utils.rotations` euler helpers such as `euler_angles_to_quat(..., extrinsic=...)` | Use `isaacsim.core.experimental.utils.transform`; for example, `from isaacsim.core.experimental.utils import transform as transform_utils`. **Breaking:** `euler_angles_to_quaternion` and `euler_angles_to_rotation_matrix` now expect `[roll, pitch, yaw]` (XYZ) input order for both extrinsic and intrinsic conventions. Code that relied on the old ZYX `extrinsic=True` ordering will silently produce wrong rotations unless you update the input order. |

## Removed APIs and APIs Without a Direct Replacement

| Removed or non-drop-in API | Migration guidance |
| --- | --- |
| `World`, `Scene`, `SceneRegistry`, `BaseTask`, and `DataLogger` as an application framework | There is no single replacement object that owns stage lifecycle, task registry, scene registry, and logging. Split the code by responsibility: create/open stages with stage utilities, step and subscribe through `SimulationManager`, render with `RenderingManager`, and keep any task registry or logging state in your application. |
| `PhysicsContext.enable_residual_reporting()`, `PhysicsContext.get_solver_velocity_residual()`, and `PhysicsContext.get_solver_position_residual()` | Isaac Sim 6.0 no longer exposes PhysX residual-reporting access through these Core APIs. Remove these calls and validate solver behavior through simulation stability, contacts, and application-specific metrics. |
| The `enable_residual_reports` constructor argument of `Articulation` / `SingleArticulation`, `Articulation.get_position_residuals()` / `Articulation.get_velocity_residuals()`, and `SingleArticulation.get_position_residual()` / `SingleArticulation.get_velocity_residual()` | Isaac Sim 6.0 removes these APIs with no direct equivalent in `isaacsim.core.experimental.prims`. Remove residual-reporting logic when migrating articulation wrappers. |
| Legacy `ClothPrim` / `SingleClothPrim` and legacy `DeformablePrim` / `SingleDeformablePrim` implementations | Error stubs replace the deprecated PhysX particle cloth and old deformable-body wrappers. Rewrite new deformable workflows around `isaacsim.core.experimental.prims.DeformablePrim` and the experimental deformable material classes. There is no drop-in cloth wrapper. |
| `ParticleMaterial` lift/drag properties | These produce deprecation warnings and have no effect because PhysX removed the `physxPBDMaterial:lift` and `physxPBDMaterial:drag` attributes. Delete code that sets or reads them. |
| `isaacsim.core.utils.render_product.create_hydra_texture` | Isaac Sim 6.0 removes this helper. Use `omni.replicator.core.create.render_product` for render product creation. |
| Old semantics helpers `add_update_semantics()`, `remove_all_semantics()`, `get_semantics()`, `check_missing_semantics()`, `check_incorrect_semantics()`, and `count_semantics_in_scene()` | Use the new label helpers in `isaacsim.core.experimental.utils.semantics`. Run `upgrade_prim_semantics_to_labels()` on existing assets that still use `Semantics.SemanticsAPI`. |
| `SimulationManager` non-multitick stepping path | Isaac Sim 6.0 removes this path. `SimulationManager` now operates in multi-tick mode. The packaged 6.0 `SimulationApp` default has `/rtx/hydra/supportMultiTickRate` set to `true`; apps and tests with custom Kit settings should verify they do not override it to `false` and only set it explicitly when they do. |

## Validation Checklist

After migration, verify the following before deleting the old dependency:

- Your extension or app no longer enables `isaacsim.core.api`, `isaacsim.core.prims`, or `isaacsim.core.utils` unless it intentionally depends on deprecated compatibility behavior.
- The first simulation step succeeds after a new stage is created and after an existing stage is opened.
- Simulation callbacks are registered through `SimulationManager` and still fire after timeline stop/start.
- Rendering code uses `RenderingManager` or Replicator render products instead of legacy Hydra texture helpers.
- Existing semantic labels were migrated to `UsdSemantics.LabelsAPI` and are still visible to Replicator or downstream consumers.
- Code that steps through `SimulationManager` verifies `/rtx/hydra/supportMultiTickRate` remains `true`. Set it explicitly only when a custom app or test configuration overrides the 6.0 default.
- Calls migrated to `isaacsim.core.experimental.utils.transform` euler helpers pass angles in `[roll, pitch, yaw]` (XYZ) order.

## Example

Old code:

```python
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid

world = World()
world.scene.add(DynamicCuboid(prim_path="/World/Cube", position=[0.0, 0.0, 1.0], scale=[0.5, 0.5, 0.5]))
world.reset()
world.step(render=True)
```

New code:

```python
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager

stage_utils.create_new_stage()
Cube("/World/Cube", sizes=0.5, positions=np.array([[0.0, 0.0, 1.0]]))
cube = RigidPrim("/World/Cube", masses=np.array([1.0]))
SimulationManager.step()
RenderingManager.render()
```

## Related Topics

- [Core API Overview](Python_Scripting_and_Tutorials.md)
- [Physics Data Flow and Engine Integration](Physics.md)
- [Newton Physics Backend](Physics.md)

---

<!-- page: migration_guides/isaac_sim_6_0/sensor_timing_and_rtx_lidar_asset_migration | Sensor Timing and RTX Lidar Asset Migration -->

# Sensor Timing and RTX Lidar Asset Migration

Isaac Sim 6.0 removes the non-multitick simulation path and makes sensor scheduling simulation-time based. This affects cameras, RTX Lidars, RTX Radars, ROS 2 helper nodes, UCX camera helpers (new in 6.0), external simulation time integrations, and saved sensor assets.

## Timing Model

Isaac Sim simulation time is driven by physics steps, and the renderer uses rational time for exact timestamps without drift.

Use the sensor prim’s `omni:sensor:tickRate` to control sensor cadence. For RTX Lidar, set `omni:sensor:tickRate` equivalent to `omni:sensor:Core:scanRateBaseHz`, and use the sensor’s scan pattern to control scan generation. Do not use ROS or UCX helper `frameSkipCount` inputs as the primary scheduler for migrated workflows.

| 5.x behavior | 6.0 migration |
| --- | --- |
| App or test code assumes a non-multitick stepping path | Verify the multitick path remains enabled. The packaged 6.0 `SimulationApp` default has `/rtx/hydra/supportMultiTickRate` set to `true`; set it explicitly only when a custom app or test configuration overrides the default. |
| ROS 2 helpers use nonzero `frameSkipCount` | Set helper `frameSkipCount` to `0` and set `omni:sensor:tickRate` on the sensor prim. The same applies to the UCX camera helper, which is new in 6.0 and ships with `frameSkipCount` already deprecated. |
| External simulator drives Isaac Sim with custom timestamps | Use the `/ExternalSimulationTime` Fabric prim. Validate the time seen by render products, sensor nodes, ROS stamps, and external consumers. |

## Validation Formulas

For each sensor workflow, measure the observed output rate instead of assuming that a parameter migrated correctly:

- Camera or CameraInfo expected rate: no more than the lower of render cadence and `omni:sensor:tickRate`.
- RTX Lidar expected scan cadence: sensor tick behavior plus the OmniLidar scan configuration. Validate both message count and scan completeness.
- ROS 2 or UCX expected publish rate: sensor cadence after helper-node scheduling is removed from the path.
- External simulation expected time: monotonic simulation timestamps that match the external simulator’s fixed-step contract.

## Physics Sensor Runtime

Physics sensors also changed runtime behavior in 6.0:

- Do not use deprecated `sensorPeriod` and `frequency` style controls as migrated timing controls. Physics sensors read on physics steps.
- Gate reads with the sensor reading’s validity flag before using data.
- Start or play the timeline before assuming raycast sensors have captured all authored attributes.
- Replace old rotating or generic PhysX Lidar assumptions with physics-raycast schemas and ray time offsets when the scan pattern matters.

## RTX Lidar JSON and Camera-Prim Assets

Isaac Sim 6.0 removes Camera prims used as RTX sensors with JSON configs. Migrate custom RTX Lidar assets to OmniLidar Universal Scene Description (USD) assets.

Migration actions:

1. Convert legacy JSON configs to USD assets with the RTX Lidar conversion tooling under `tools/isaacsim.sensors.rtx` in the Isaac Sim 6.0 package. The directory contains helpers such as `convert_lidar_json_to_usda.py` and `set_lidar_tick_rates.py`.
2. Open the converted asset in Isaac Sim 6.0 and verify that it is an OmniLidar prim with the expected OmniSensor schemas.
3. Set `omni:sensor:tickRate` and, when needed, run the Lidar tick-rate helper tool on converted assets.
4. Reconnect saved graphs to the OmniLidar prim. Do not keep Camera prim RTX Lidar paths in project assets.

## Radar Caveats

RTX Radar users should add a separate validation pass:

- Always enable Motion BVH.
- RTX Radar is not multitick-aware and does not honor `omni:sensor:tickRate`.
- Run a warmup period before asserting nonempty Radar or Radar-plus-Lidar output at startup.

## Validation Checklist

Verify the following after migrating each sensor workflow:

- App startup and tests verify that the multitick path used by `SimulationManager` remains enabled; set `/rtx/hydra/supportMultiTickRate` only when custom settings override the 6.0 default.
- No migrated graph depends on nonzero helper `frameSkipCount` as the publish scheduler.
- `/ExternalSimulationTime` is the source of externally driven simulation time when an external simulator owns the clock.
- The test suite validates camera, Lidar, Radar, and physics sensor outputs by observed frame count, timestamp cadence, and data validity.
- Converted RTX Lidar assets no longer use Camera prim RTX sensor schemas or JSON config paths.
- Radar workflows enable Motion BVH and validate warmup behavior and observed cadence.

## Related Topics

- [Multi-Tick Rendering](Sensors.md)
- [RTX Sensors](Sensors.md)
- [Camera Sensors](Release_Notes.md)
- [RTX Sensors](Release_Notes.md)
- [Physics Sensors](Release_Notes.md)
- [ROS 2 Sensor Graph Migration](Release_Notes.md)

---

<!-- page: migration_guides/isaac_sim_6_0/sensors_camera_to_experimental_rtx | Camera Sensors -->

# Camera Sensors

The deprecated `isaacsim.sensors.camera` extension is replaced by `isaacsim.sensors.experimental.rtx`. The replacement keeps the same camera concepts (single camera, batched camera views, single-view depth sensor) but reshapes the Python API to mirror `isaacsim.sensors.experimental.physics` — array-form transforms, no command-based creation, and a split between authoring (`RtxCamera`) and runtime (`CameraSensor`, `TiledCameraSensor`, `SingleViewDepthCameraSensor`) classes.

## Concept mapping

| `isaacsim.sensors.camera` (deprecated) | `isaacsim.sensors.experimental.rtx` |
| --- | --- |
| `Camera(prim_path, name, frequency, dt, resolution, position, orientation, translation, render_product_path, annotator_device)` | `CameraSensor(RtxCamera(path, ...), resolution=(W, H), annotators=[...])`. The `frequency` / `dt` knobs map to `RtxCamera(tick_rate=...)` (Hz). `annotator_device` maps to the CPU vs CUDA selection `CameraSensor` performs in `attach_annotators`. |
| Singular `position=` / `orientation=` / `translation=` constructor args | Plural `positions=[[...]]` / `orientations=[[...]]` / `translations=[[...]]` arrays on `RtxCamera`. Shape `(N, 3)` / `(N, 4)`; only `N=1` is supported per camera. |
| `name=` constructor parameter | Removed (was unused). |
| `Camera.add_*_to_frame()` / `Camera.get_current_frame()` (legacy frame-dict APIs) | `CameraSensor(annotators=[...])` plus `CameraSensor.get_data("annotator-name")`. Each annotator is requested explicitly; data is returned per annotator instead of as a frame dict. |
| `Camera` `fisheyePolynomial` distortion APIs | `RtxCamera(schemas=["OmniLensDistortionOpenCvFisheyeAPI"], attributes={...})` (or the OpenCV pinhole equivalent). See [Calibration and Camera Lens Distortion Models](Sensors.md) for the supported schemas and the deprecation note on the legacy distortion attributes. |
| `CameraView(prim_paths_expr, name, camera_resolution, output_annotators, positions, translations, orientations, scales, visibilities, reset_xform_properties)` | `TiledCameraSensor(paths=[...], resolution=(W, H), annotators=[...])`. The `prim_paths_expr` regex selection becomes a regex, an explicit list of camera prim paths, an `RtxCamera`, or an `isaacsim.core.experimental.objects.Camera` instance. Optional `tick_rate` maps onto `RtxCamera`. `output_annotators` maps directly to `annotators=`. |
| `SingleViewDepthSensor(prim_path, asset_path, position, translation, orientation)` | `SingleViewDepthCameraSensor(RtxCamera.create(path, usd_path=asset_path, translations=[[...]], orientations=[[...]]), resolution=(W, H), annotators=["depth_sensor_distance", "depth_sensor_imager", "depth_sensor_point_cloud_color", "depth_sensor_point_cloud_position"])`. Post-processing setters (`set_sensor_baseline`, `set_sensor_disparity_confidence`, etc.) keep the same names. |

**Note**

`TiledCameraSensor.authoring_object` returns the `RtxCamera` authoring wrapper. Use `TiledCameraSensor.camera` for optical camera properties.

## Code examples

**Camera — create and read RGB**

Old (`isaacsim.sensors.camera`):

```python
from isaacsim.sensors.camera import Camera

camera = Camera(
    prim_path="/World/Camera",
    resolution=(640, 480),
    frequency=30,
    position=[0.0, 0.0, 1.0],
)
camera.initialize()
camera.add_rgb_to_frame()
frame = camera.get_current_frame()
```

New (`isaacsim.sensors.experimental.rtx`):

```python
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

sensor = CameraSensor(
    RtxCamera(
        "/World/Camera",
        tick_rate=30.0,
        translations=[[0.0, 0.0, 1.0]],
    ),
    resolution=(640, 480),
    annotators=["rgb"],
)
data, info = sensor.get_data("rgb")
```

**CameraView → TiledCameraSensor — batched read**

Old (`isaacsim.sensors.camera`):

```python
from isaacsim.sensors.camera import Camera, CameraView

# CameraView wraps existing camera prims, so author them first.
Camera(prim_path="/World/env_0/Camera", position=[0.0, 0.0, 5.0])
Camera(prim_path="/World/env_1/Camera", position=[2.0, 0.0, 5.0])

view = CameraView(
    prim_paths_expr="/World/env_*/Camera",
    camera_resolution=(256, 256),
    output_annotators=["rgb"],
)
```

New (`isaacsim.sensors.experimental.rtx` — explicit path list, or pass a `Camera` object):

```python
import numpy as np
from isaacsim.core.experimental.objects import Cube
from isaacsim.sensors.experimental.rtx import RtxCamera, TiledCameraSensor

# Author two camera prims (the explicit-list replacement for `prim_paths_expr="..."`).
RtxCamera("/World/env_0/Camera", positions=np.array([[0.0, 0.0, 5.0]]))
RtxCamera("/World/env_1/Camera", positions=np.array([[2.0, 0.0, 5.0]]))

# Optional reference geometry so the cameras have something to render.
Cube("/World/env_0/cube", positions=np.array([[0.0, 0.0, 0.0]]))
Cube("/World/env_1/cube", positions=np.array([[2.0, 0.0, 0.0]]))

tiled = TiledCameraSensor(
    paths=["/World/env_0/Camera", "/World/env_1/Camera"],
    resolution=(256, 256),
    annotators=["rgb"],
)
data, info = tiled.get_data("rgb", tiled=True)
```

For the per-class API surface, see the **Overview** and **How to Collect Data from a Camera** sections in [Camera Sensors](Sensors.md). For the broader RTX-sensor migration (`isaacsim.sensors.rtx` → `isaacsim.sensors.experimental.rtx` for Lidar / Radar / Acoustic), see [RTX Sensors](Release_Notes.md).

---

<!-- page: migration_guides/isaac_sim_6_0/sensors_rtx_to_experimental_rtx | RTX Sensors -->

# RTX Sensors

`isaacsim.sensors.experimental.rtx` replaces the deprecated `isaacsim.sensors.rtx` extension. The replacement keeps the same sensor concepts (RTX Lidar, RTX Radar) but reshapes the Python application programming interface (API) to mirror `isaacsim.sensors.experimental.physics` — array-form transforms, no command-based creation, and a split between authoring (`Lidar`/`Radar`/`Acoustic`) and runtime (`LidarSensor`/`RadarSensor`/`AcousticSensor`) classes. The previously named “Ultrasonic” plugin now uses the name `Acoustic`/`AcousticSensor`.

## Concept Mapping

| `isaacsim.sensors.rtx` (deprecated) | `isaacsim.sensors.experimental.rtx` |
| --- | --- |
| `omni.kit.commands.execute("IsaacSensorCreateRtxLidar", path=..., parent=..., config=..., translation=..., orientation=..., variant=...)` | `Lidar.create(path, config=..., translations=..., orientations=..., variant=...)` (no command registration; authoring class only). Wrap with the runtime: `LidarSensor(Lidar.create(...))`. |
| `omni.kit.commands.execute("IsaacSensorCreateRtxRadar", ...)` | `Radar.create(path, ...)` and wrap with `RadarSensor(...)`. |
| `omni.kit.commands.execute("IsaacSensorCreateRtxUltrasonic", ...)` | `Acoustic.create(path, ...)` and wrap with `AcousticSensor(...)`. Isaac Sim 6.0 renames the Omniverse plugin from “Ultrasonic”/”USS” to “Acoustic” (refer to [RTX Acoustic Sensor](Sensors.md)); the new class authors `OmniAcoustic` prims with the `OmniSensorGenericAcousticWpmAPI` schema. |
| `omni.kit.commands.execute("IsaacSensorCreateRtxIDS", ...)` | **No equivalent in ``isaacsim.sensors.experimental.rtx`` today; may be supported in a future release.** In the meantime, continue to use the deprecated command or author the IDS occupancy prim directly in USD. |
| `LidarRtx(prim_path, name=..., position=..., orientation=..., config_file_name=...)` | `LidarSensor(Lidar.create(path, config=..., translations=[[...]], orientations=[[...]]))`. |
| Singular `position=`, `orientation=`, `translation=` constructor args | Plural `positions=[[...]]`, `translations=[[...]]`, `orientations=[[...]]` arrays. Shape `(N, 3)` / `(N, 4)`; only `N=1` is supported per sensor. |
| `name=` constructor parameter | Isaac Sim 6.0 removes this parameter (unused). |
| `LidarRtx.get_current_frame()` | `LidarSensor.get_data("generic-model-output")` (returns `(wp.array, dict)`). |
| `LidarRtx.attach_annotator("IsaacComputeRTXLidarFlatScan" / "IsaacExtractRTXSensorPointCloudNoAccumulator" / "IsaacCreateRTXLidarScanBuffer" / "StableIdMap" / "GenericModelOutput")` | `LidarSensor(..., annotators=[...])` with short names `"generic-model-output"` / `"stable-id-map"`. The deprecated Replicator annotators `IsaacCreateRTXLidarScanBuffer` and `IsaacComputeRTXLidarFlatScan` ship with the deprecated `isaacsim.sensors.rtx` extension; the active replacement annotator `IsaacExtractRTXSensorPointCloud` ships with the still-active `isaacsim.sensors.rtx.nodes` extension and is what `LidarSensor` / `RadarSensor` use under the hood. See [RTX Sensor Annotators](Sensors.md). |
| `LidarRtx.initialize() / pause() / resume() / is_paused()` | Driven by `omni.timeline.get_timeline_interface()`; not duplicated on `LidarSensor`. |
| `LidarRtx.enable_visualization() / disable_visualization()` | `LidarSensor.attach_writer("draw-point-cloud")` / `LidarSensor.detach_writer("draw-point-cloud")` (registered by `isaacsim.sensors.rtx.nodes`). |
| `LidarRtx.decode_stable_id_mapping()` / `LidarRtx.get_object_ids()` (static) | `parse_stable_id_map_data(...)` and `parse_object_ids(...)` from `isaacsim.sensors.experimental.rtx`. |
| `from isaacsim.sensors.rtx import get_gmo_data; gmo = get_gmo_data(rawPtr)` | `data, info = sensor.get_data("generic-model-output"); gmo = parse_generic_model_output_data(data)`. |
| `isaacsim.sensors.rtx.nonvisual_materials` helpers (`apply_nonvisual_material`, `get_material_id`, `decode_material_id`), which authored `omni:simready:nonvisual:*` USD attributes | `isaacsim.core.experimental.materials.NonVisualMaterial`. The `omni:simready:nonvisual:*` USD attributes are unchanged from Isaac Sim 5.1; only the helper module moved to the deprecated extension. See [RTX Sensor Non-Visual Materials](Sensors.md). |

## Code Examples

**RTX Lidar — create and read**

Old (`isaacsim.sensors.rtx`):

```python
import numpy as np
from isaacsim.sensors.rtx import LidarRtx

sensor = LidarRtx(
    prim_path="/World/Lidar",
    config_file_name="Example_Rotary",
    orientation=np.array([1.0, 0.0, 0.0, 0.0]),
)
frame = sensor.get_current_frame()
```

New (`isaacsim.sensors.experimental.rtx`):

```python
import numpy as np
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

sensor = LidarSensor(
    Lidar.create(
        "/World/Lidar",
        config="Example_Rotary",
        orientations=np.array([[1.0, 0.0, 0.0, 0.0]]),
    ),
    annotators=["generic-model-output"],
)
data, info = sensor.get_data("generic-model-output")
```

**RTX Radar — replace the create command**

Old:

```python
import omni.kit.commands
from pxr import Gf

omni.kit.commands.execute(
    "IsaacSensorCreateRtxRadar",
    path="/Radar",
    parent="/World/Robot",
    config="Example_Radar",
    translation=Gf.Vec3d(0.0, 0.0, 0.0),
)
```

New:

```python
import carb
from isaacsim.sensors.experimental.rtx import Radar, RadarSensor

# RTX Radar requires Motion BVH to be enabled.
settings = carb.settings.get_settings()
settings.set("/renderer/raytracingMotion/enabled", True)
settings.set("/renderer/raytracingMotion/enableHydraEngineMasking", True)
settings.set("/renderer/raytracingMotion/enabledForHydraEngines", "0,1,2,3,4")

sensor = RadarSensor(
    Radar.create(
        "/World/Radar",
        translations=[[0.0, 0.0, 0.0]],
    ),
    annotators=["generic-model-output"],
)
data, info = sensor.get_data("generic-model-output")
```

**Ultrasonic → Acoustic**

Old (Ultrasonic plugin):

```python
import omni.kit.commands
from pxr import Gf

omni.kit.commands.execute(
    "IsaacSensorCreateRtxUltrasonic",
    path="/Ultrasonic",
    parent="/World/Robot",
    translation=Gf.Vec3d(0.0, 0.0, 0.0),
)
```

New (`Acoustic` class authors an `OmniAcoustic` prim with the WPM schema):

```python
from isaacsim.sensors.experimental.rtx import Acoustic, AcousticSensor

sensor = AcousticSensor(
    Acoustic.create(
        "/World/Acoustic",
        translations=[[0.0, 0.0, 0.0]],
    ),
    annotators=["generic-model-output"],
)
data, info = sensor.get_data("generic-model-output")
```

**Reading raw GMO data**

Old (helper that took a raw GMO pointer):

```python
from isaacsim.sensors.rtx import get_gmo_data

# rawPtr is a raw GMO buffer pointer obtained from a deprecated
# OgnIsaacReadRTXLidarData OmniGraph node (removed in Isaac Sim 5.0).
gmo = get_gmo_data(rawPtr)  # noqa: F821
```

New (runtime sensor owns the buffer; `parse_*` helpers are module-level):

```python
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data

sensor = LidarSensor(
    Lidar.create("/World/Lidar", config="Example_Rotary"),
    annotators=["generic-model-output"],
)
data, info = sensor.get_data("generic-model-output")
gmo = parse_generic_model_output_data(data)
```

For timing, RTX Lidar JSON, and Camera-prim asset migration guidance, refer to [Sensor Timing and RTX Lidar Asset Migration](Release_Notes.md). For the per-sensor APIs, refer to [RTX Lidar Sensor](Sensors.md), [RTX Radar Sensor](Sensors.md), and [RTX Acoustic Sensor](Sensors.md). For the non-visual materials migration (CSV → USD attributes), refer to [RTX Sensor Non-Visual Materials](Sensors.md). For the camera migration (deprecated `isaacsim.sensors.camera` → `RtxCamera`/`CameraSensor`), refer to [Camera Sensors](Release_Notes.md).

---

<!-- page: migration_guides/isaac_sim_6_0/sensors_physics_to_experimental_physics | Physics Sensors -->

# Physics Sensors

`isaacsim.sensors.experimental.physics` replaces the deprecated `isaacsim.sensors.physics` extension. The replacement keeps the same sensor concepts (`ContactSensor`, `IMUSensor`, `EffortSensor`), adds two new sensors (`RaycastSensor`, `JointStateSensor`), and reshapes the Python application programming interface (API) to mirror `isaacsim.sensors.experimental.rtx` — array-form transforms, no command-based creation, and a single runtime class per sensor.

## Concept Mapping

| `isaacsim.sensors.physics` (deprecated) | `isaacsim.sensors.experimental.physics` |
| --- | --- |
| `omni.kit.commands.execute("IsaacSensorCreateImuSensor", ...)` (and the contact equivalent, `IsaacSensorCreateContactSensor`) | `IMU.create(path, ...)`, `Contact.create(...)`, `Raycast.create(...)` authoring class methods, then wrap with the runtime: `IMUSensor(IMU.create(...))`. No command registration. Mirrors `isaacsim.sensors.experimental.rtx` where `create()` lives only on authoring classes. |
| Singular `translation=Gf.Vec3d(x, y, z)`, `orientation=Gf.Quatd(w, x, y, z)` constructor args | Plural `translations=[[x, y, z]]` (or `positions=...` for world-frame), `orientations=[[w, x, y, z]]` arrays. Shape `(N, 3)` / `(N, 4)`; only `N=1` is supported per sensor. |
| `position` (world-frame) or `translation` (local-frame) — passing both raised a generic `Exception` | `positions` and `translations` remain mutually exclusive — passing both raises `ValueError`. |
| `name=` constructor parameter | Isaac Sim 6.0 removes this parameter (unused). |
| `sensor.get_current_frame()` | `sensor.get_data()`. Version 3.0.0 removed `get_current_frame()`. Contact sensor dict keys are unchanged; the IMU dict renames `lin_acc` to `linear_acceleration` and `ang_vel` to `angular_velocity`. |
| `_sensor.acquire_imu_sensor_interface().get_sensor_reading(path, ...)` (and the contact/effort equivalents) — raw readings via the acquired Carbonite interface | Construct the runtime sensor directly: `IMUSensor(path)`, `ContactSensor(path)`, `RaycastSensor(path)`, `EffortSensor(path)`, `JointStateSensor(path)`. Each runtime owns the C++ interface and exposes both `get_data()` (dict) and `get_sensor_reading()` (raw C++ struct). |
| `ContactSensor.set_min_threshold(v)` / `set_max_threshold(v)` / `set_radius(v)` (and matching getters) | Version 3.0.0 removes these methods. Use the authoring object: `sensor.contact.set_min_threshold(v)`, `sensor.contact.get_radius()`, etc. |

## Runtime Behavior

Physics sensor migration is not complete when constructors import. Validate the runtime loop as well:

- Do not use deprecated `sensorPeriod` and frequency-style controls as migrated timing controls. Physics sensors read on physics steps.
- Gate reads with the returned reading’s validity flag before consuming data.
- Start or play the timeline before assuming raycast sensors have captured all authored attributes.
- Re-author old rotating or generic PhysX Lidar behavior with the physics raycast schemas and ray time offsets when the scan pattern affects the downstream result.
- Validate one physics step with known gravity, known contact, or known raycast geometry before comparing application-level outputs.

## Code Examples

**IMU sensor — create and read**

Isaac Sim 5.x:

```python
import omni.kit.commands
from isaacsim.sensors.physics import IMUSensor
from pxr import Gf

omni.kit.commands.execute(
    "IsaacSensorCreateImuSensor",
    path="/Imu_Sensor",
    parent="/World/Cube",
    translation=Gf.Vec3d(0, 0, 0),
    orientation=Gf.Quatd(1, 0, 0, 0),
    linear_acceleration_filter_size=10,
)

sensor = IMUSensor(prim_path="/World/Cube/Imu_Sensor")
frame = sensor.get_current_frame()
```

Isaac Sim 6.0:

```python
import numpy as np
from isaacsim.sensors.experimental.physics import IMU, IMUSensor

sensor = IMUSensor(
    IMU.create(
        "/World/Cube/Imu_Sensor",
        translations=np.array([[0.0, 0.0, 0.0]]),
        orientations=np.array([[1.0, 0.0, 0.0, 0.0]]),
        linear_acceleration_filter_size=10,
    )
)

frame = sensor.get_data()
```

**Contact sensor — create**

Isaac Sim 5.x:

```python
import omni.kit.commands
from pxr import Gf

omni.kit.commands.execute(
    "IsaacSensorCreateContactSensor",
    path="/Contact_Sensor",
    parent="/World/Cube",
    min_threshold=0.0,
    max_threshold=100000.0,
    translation=Gf.Vec3d(0, 0, 0),
)
```

Isaac Sim 6.0:

```python
from isaacsim.sensors.experimental.physics import Contact

Contact.create(
    "/World/Cube/Contact_Sensor",
    min_threshold=0.0,
    max_threshold=100000.0,
    translations=[[0.0, 0.0, 0.0]],
)
```

**Reading raw sensor data**

Isaac Sim 5.x (raw readings come from the `_sensor` Carbonite interface):

```python
from isaacsim.sensors.physics import _sensor

imu_interface = _sensor.acquire_imu_sensor_interface()
reading = imu_interface.get_sensor_reading("/World/Cube/Imu_Sensor", read_gravity=True)
```

Isaac Sim 6.0:

```python
from isaacsim.sensors.experimental.physics import IMUSensor

sensor = IMUSensor("/World/Cube/Imu")
reading = sensor.get_sensor_reading(read_gravity=True)
frame = sensor.get_data(read_gravity=True)
```

For the full per-sensor API, refer to [IMU sensor](Sensors.md), [Contact sensor](Sensors.md), [Physics raycast sensor](Sensors.md), [Effort sensor](Sensors.md), and [Joint state sensor](Sensors.md). For migrating from the older PhysX SDK raycast sensors (`isaacsim.sensors.physx`), see [PhysX Lidar](Release_Notes.md), [PhysX Generic Sensor](Release_Notes.md), and [PhysX Lightbeam](Release_Notes.md). For timing guidance across sensor families, see [Sensor Timing and RTX Lidar Asset Migration](Release_Notes.md).

---

<!-- page: migration_guides/isaac_sim_6_0/sensors_physx_lidar_to_physics_raycast | PhysX Lidar -->

# PhysX Lidar

The PhysX SDK Lidar sensor is deprecated. Use the [Physics Raycast Sensor](Sensors.md) (`isaacsim.sensors.experimental.physics.RaycastSensor`) as the replacement for rotating raycast-based Lidar.

## Concept mapping

| PhysX SDK Lidar | Physics Raycast Sensor |
| --- | --- |
| `rotationRate` | `rayTimeOffsets`. Distribute rays across azimuthal columns and assign each column a time offset within the sweep period (`1.0 / rotation_rate`). The sensor fires only the rays whose offsets fall within the current physics step. |
| Horizontal / vertical resolution | `rayDirections`. Compute Cartesian direction vectors for each beam at the desired azimuth and elevation angles. |
| `minRange` / `maxRange` | `minRange` / `maxRange`. Same semantics. |
| `drawLines` | Use the **Debug Draw RayCast** OmniGraph node connected to the **Isaac Read Physics Raycast Sensor** node outputs. |
| `_range_sensor` Python interface (`get_linear_depth_data`, `get_point_cloud_data`) | `RaycastSensor.get_sensor_reading()` returns depths, hit positions, hit normals, and optionally hit prim paths. |
| `enable_semantics` / `get_prim_data` | `reportHitPrimPaths` attribute. When enabled, the sensor reading includes the USD prim path of each hit surface. |
| Setting `rotationRate` to `0.0` (fire all rays every step) | Omit `rayTimeOffsets`. Without time offsets all rays fire every physics step. |

## Interactive example

The **Physics Raycast Sensor** example includes a rotating sensor configuration with time offsets that produces a 360-degree sweep:

- **GUI**: Open **Robotics Examples > Sensors > Physics Raycast Sensor** and click **Load Scene**.
- **Source code**: `source/extensions/isaacsim.sensors.physics.examples/isaacsim/sensors/physics/examples/raycast_sensor.py`

See [Physics raycast sensor](Sensors.md) for the full documentation, including Python API usage and OmniGraph workflows.

---

<!-- page: migration_guides/isaac_sim_6_0/sensors_physx_generic_to_physics_raycast | PhysX Generic Sensor -->

# PhysX Generic Sensor

The PhysX SDK generic sensor is deprecated. Use the [Physics Raycast Sensor](Sensors.md) (`isaacsim.sensors.experimental.physics.RaycastSensor`) as the replacement. The raycast sensor accepts explicit per-ray origin offsets and direction vectors, making it a direct replacement for custom scanning patterns.

## Concept mapping

| PhysX SDK Generic Sensor | Physics Raycast Sensor |
| --- | --- |
| `sensor_pattern` (Nx2 azimuth/zenith array) | `rayDirections` (Nx3 Cartesian direction vectors). Convert azimuth/zenith to Cartesian: `dx = cos(zenith) * cos(azimuth)`, `dy = cos(zenith) * sin(azimuth)`, `dz = sin(zenith)`. |
| `origin_offsets` (Nx3 array) | `rayOrigins` (Nx3 array). Same semantics. |
| `batch_size` / `sampling_rate` / streaming mode | `rayTimeOffsets` (per-ray time offsets in seconds). The sensor fires only rays whose time offsets fall within the current physics step, producing a sweeping pattern without manual batching. |
| `_range_sensor` Python interface | `RaycastSensor` class. |
| `send_next_batch()` / `set_next_batch_rays()` | Not needed. All rays are defined at creation time and the sensor handles timing internally via `rayTimeOffsets`. |

## Interactive example

The **Physics Raycast Sensor** example demonstrates all three sensor configurations (solid state, rotating, and beam curtain) in a single scene:

- **GUI**: Open **Robotics Examples > Sensors > Physics Raycast Sensor** and click **Load Scene**.
- **Source code**: `source/extensions/isaacsim.sensors.physics.examples/isaacsim/sensors/physics/examples/raycast_sensor.py`

See [Physics raycast sensor](Sensors.md) for the full documentation, including Python API usage and OmniGraph workflows.

---

<!-- page: migration_guides/isaac_sim_6_0/sensors_physx_lightbeam_to_physics_raycast | PhysX Lightbeam -->

# PhysX Lightbeam

The PhysX SDK lightbeam sensor is deprecated. Use the [Physics Raycast Sensor](Sensors.md) (`isaacsim.sensors.experimental.physics.RaycastSensor`) configured as a beam curtain to achieve the same functionality.

## Concept mapping

| PhysX SDK Lightbeam Sensor | Physics Raycast Sensor |
| --- | --- |
| `numRays` | Length of the `rayOrigins` / `rayDirections` arrays. Create one entry per beam. |
| `curtainLength` / `curtainAxis` | `rayOrigins`. Spread ray origins along the curtain axis. For a vertical curtain of height *h* with *N* ≥ 2 beams: `origins[i] = [0, 0, -h/2 + h * i / (N-1)]`. For the single-beam case (`N == 1`, the legacy default in `SensorSchema.usda`) use `origins = [[0, 0, 0]]`. |
| `forwardAxis` | `rayDirections`. Set all direction vectors to the forward axis. For example, `[1, 0, 0]` for a curtain firing along the X axis. |
| `minRange` / `maxRange` | `minRange` / `maxRange`. Same semantics. |
| Per-beam hit / depth / position data | `RaycastSensor.get_sensor_reading()` returns per-ray depths, hit positions, and hit normals. |

## Interactive example

The **Physics Raycast Sensor** example includes a beam curtain sensor configuration with parallel vertical rays:

- **GUI**: Open **Robotics Examples > Sensors > Physics Raycast Sensor** and click **Load Scene**.
- **Source code**: `source/extensions/isaacsim.sensors.physics.examples/isaacsim/sensors/physics/examples/raycast_sensor.py`

See [Physics raycast sensor](Sensors.md) for the full documentation, including Python API usage and OmniGraph workflows.

---

<!-- page: migration_guides/isaac_sim_6_0/replicator_domain_randomization_to_experimental | Replicator Domain Randomization Extension -->

# Replicator Domain Randomization Extension

Isaac Sim 6.0 deprecates the `isaacsim.replicator.domain_randomization` extension. Use `isaacsim.replicator.experimental.domain_randomization` for new domain-randomization workflows.

## Concept Mapping

| Deprecated extension | Replacement |
| --- | --- |
| `isaacsim.replicator.domain_randomization` | `isaacsim.replicator.experimental.domain_randomization` |

## Migration Approach

Follow these steps to migrate:

1. Enable `isaacsim.replicator.experimental.domain_randomization` instead of `isaacsim.replicator.domain_randomization`.

2. Update extension dependencies to the experimental package and update Python imports to the new namespace. The experimental package re-exports most top-level modules (`context`, `gate`, `physics_view`, `trigger`, `utils`) and attribute constants, but this is not a pure namespace rename. In particular, `physics_view.register_rigid_prim_view` now takes a `RigidPrim` view plus an explicit registration name:

   Isaac Sim 5.x:

   ```python
   import isaacsim.replicator.domain_randomization as dr
   from isaacsim.core.prims import RigidPrim
   
   object_view = RigidPrim(prim_paths_expr="/World/Objects/*", name="objects")
   dr.physics_view.register_rigid_prim_view(object_view)
   ```

   Isaac Sim 6.0:

   ```python
   import isaacsim.replicator.experimental.domain_randomization as dr
   from isaacsim.core.experimental.prims import RigidPrim
   
   object_view = RigidPrim("/World/Objects/.*")
   dr.physics_view.register_rigid_prim_view(object_view, name="objects")
   ```

   Calls such as `dr.trigger.on_rl_frame(...)` and `dr.gate.on_interval(...)` keep the same general usage pattern. Physics view registration changed: create the experimental `RigidPrim` view first, then call `dr.physics_view.register_rigid_prim_view(object_view, name="...")`. See `standalone_examples/api/isaacsim.replicator.experimental.domain_randomization/randomization_demo.py` for a complete working example.

3. Run the scenario once with a small frame count and verify that randomization triggers, writer output, and physics stepping still occur in the expected order.

## Dependency Changes

Update extension dependencies from:

```toml
"isaacsim.replicator.domain_randomization" = {}
```

to:

```toml
"isaacsim.replicator.experimental.domain_randomization" = {}
```

If your 5.x app still depends on the historical `omni.replicator.isaac` umbrella compatibility extension, remove that dependency and enable the current packages you actually use, such as `isaacsim.replicator.experimental.domain_randomization`, `isaacsim.replicator.examples`, and `isaacsim.replicator.writers`.

## Removed APIs and APIs Without a Direct Replacement

| Removed or non-drop-in API | Migration guidance |
| --- | --- |
| Direct `impl` / private-submodule imports | Import through the package namespace (`isaacsim.replicator.experimental.domain_randomization`) and its documented top-level modules (`context`, `gate`, `physics_view`, `trigger`, `utils`) rather than reaching into `impl` or other private submodules, whose internal layout may change between releases. |
| `omni.replicator.isaac` umbrella dependency | Isaac Sim 6.0 removes this umbrella dependency. Enable the focused Replicator extensions directly. |
| `PytorchWriter` and `PytorchListener` (`isaacsim.replicator.writers`) | Isaac Sim 6.0 deprecates these classes with no direct replacement. Retrieve tensor data through the standard Replicator writer and annotator APIs in `omni.replicator.core` (for example, attach annotators to render products and read device-resident data with `get_data(device="cuda")`). |

## Validation Checklist

Verify the following after migration:

- Action Graphs load without missing-node errors.
- Randomization triggers still fire on the intended frame, interval, or reset.
- For physics randomization, articulation and rigid-prim targets are registered through the experimental core prim APIs.

---

<!-- page: migration_guides/isaac_sim_6_0/mobility_gen_recordings_migration | MobilityGen Package and Recordings -->

# MobilityGen Package and Recordings

Isaac Sim 6.0 deprecates the `isaacsim.replicator.mobility_gen` extension. Enable and import `isaacsim.replicator.experimental.mobility_gen` for new code. The examples extension remains `isaacsim.replicator.mobility_gen.examples` and now depends on the experimental MobilityGen package.

Update extension dependencies or command-line enables from:

```toml
"isaacsim.replicator.mobility_gen" = {}
```

to:

```toml
"isaacsim.replicator.experimental.mobility_gen" = {}
```

Update Python imports in scripts and custom robot/scenario implementations:

Isaac Sim 5.x:

```python
from isaacsim.replicator.mobility_gen.impl.writer import MobilityGenWriter

writer = MobilityGenWriter("/tmp/mobility_gen_recording")
```

Isaac Sim 6.0:

```python
from isaacsim.replicator.experimental.mobility_gen import MobilityGenWriter

writer = MobilityGenWriter("/tmp/mobility_gen_recording")
```

If your robot classes use the packaged examples, continue enabling `isaacsim.replicator.mobility_gen.examples` alongside the experimental core extension.

Recordings made with Isaac Sim 5.x store robot state in `state/common/*.npy` files (pickled Python dicts). Starting with Isaac Sim 6.0, MobilityGen switched to `state/common/*.npz` (named NumPy arrays). The reader only supports the new format, so convert older recordings before replay.

To convert all recordings in a directory tree in-place, run:

```bash
./python.sh \
    standalone_examples/replicator/mobility_gen/migrate_recordings.py \
    ~/MobilityGenData/recordings --recursive
```

The script takes a positional recording path; pass `--recursive` when the path is a parent directory containing multiple recordings.

If a recording still uses the old format, the reader logs an error and produces zero steps — convert it with the script above before replaying.

## Validation Checklist

Verify the following after converting recordings:

- Run the migration script on a copy of representative recordings before deleting the original data.
- Confirm that `*.npz` files exist for every old `state/common/*.npy` file.
- Replay at least one converted recording and verify that the reader produces nonzero steps.
- Verify that custom robot or scenario classes import from `isaacsim.replicator.experimental.mobility_gen`.
- Re-run the downstream writer or SDG pipeline that consumes the recording.

For the MobilityGen tutorial, see [Data Generation with MobilityGen](Synthetic_Data_Generation.md).

---

<!-- page: migration_guides/isaac_sim_6_0/robot_control_extensions_to_experimental | Manipulator and Wheeled Robot Extension Split -->

# Manipulator and Wheeled Robot Extension Split

Isaac Sim 6.0 deprecates the `isaacsim.robot.manipulators`, `isaacsim.robot.manipulators.examples`, `isaacsim.robot.manipulators.ui`, and `isaacsim.robot.wheeled_robots` extensions. Manipulator examples use `isaacsim.robot_motion.examples`. Wheeled-robot APIs and nodes use the new experimental robot extensions and node packages.

## Concept Mapping

| Deprecated extension | Replacement |
| --- | --- |
| `isaacsim.robot.manipulators` | Prefer `isaacsim.robot_motion.examples` and the current motion-generation APIs. |
| `isaacsim.robot.manipulators.examples` | `isaacsim.robot_motion.examples`. |
| `isaacsim.robot.manipulators.ui` | No direct UI package replacement; use the experimental examples and supported robot setup tools. |
| `isaacsim.robot.wheeled_robots` | `isaacsim.robot.experimental.wheeled_robots` for Python APIs and `isaacsim.robot.wheeled_robots.nodes` for OmniGraph nodes. |

## Migration Approach

Follow these steps to migrate each extension:

1. Replace extension dependencies on deprecated packages with the matching replacement extension.
2. Move manipulator example imports to `isaacsim.robot_motion.examples`.
3. For wheeled-robot OmniGraph workflows, enable `isaacsim.robot.wheeled_robots.nodes` and update graph node references.
4. Re-run robot examples after migration and verify joint commands, controller output, and graph execution during timeline playback.

## Dependency Changes

Manipulator examples:

```toml
# Isaac Sim 5.x
"isaacsim.robot.manipulators.examples" = {}

# Isaac Sim 6.0
"isaacsim.robot_motion.examples" = {}
```

Wheeled robot Python APIs and OmniGraph nodes are split:

```toml
# Isaac Sim 5.x
"isaacsim.robot.wheeled_robots" = {}

# Isaac Sim 6.0
"isaacsim.robot.experimental.wheeled_robots" = {}  # Python controllers/robots
"isaacsim.robot.wheeled_robots.nodes" = {}         # OmniGraph nodes
```

## Removed APIs and APIs Without a Direct Replacement

| Removed or non-drop-in API | Migration guidance |
| --- | --- |
| `isaacsim.robot.manipulators.ui` | No standalone UI package replaces it. The interactive pick-place and follow-target examples now live in `isaacsim.robot_motion.examples`. Custom apps that embedded the old UI need to provide their own panel or use the examples as reference code. |
| Legacy manipulator example module paths | Franka and UR10 follow-target, pick-place, and stacking examples moved to `isaacsim.robot_motion.examples`. Update imports and extension dependencies instead of enabling the deprecated examples package. |
| OmniGraph nodes formerly bundled in `isaacsim.robot.wheeled_robots` | Isaac Sim 6.0 moves these nodes from the deprecated monolithic extension to `isaacsim.robot.wheeled_robots.nodes`. Enable that package for graphs. |
| `AckermannControllerDeprecated` node and `ackermann_controller_deprecated.py` | Isaac Sim 6.0 removes this node. Use the current Ackermann controller node from `isaacsim.robot.wheeled_robots.nodes` or the experimental Python controller API. |
| `isaacsim.robot.experimental.wheeled_robots` OmniGraph nodes | The experimental Python API package does not include nodes; it is Python-only. Use `isaacsim.robot.wheeled_robots.nodes` for graph-based workflows. |

## Notes

The experimental robot extensions intentionally split Python APIs, examples, and OmniGraph nodes into separate packages. This keeps runtime dependencies smaller, but it means custom apps should explicitly enable the packages they use instead of relying on a monolithic legacy extension.

## Validation Checklist

Verify the following before merging the migration:

- Custom apps enable separate Python API and node packages where needed.
- Saved Action Graphs no longer reference removed deprecated Ackermann nodes.
- Wheeled robot controllers still use the same wheel radius, wheel base, and wheel DOF names/indices after import updates.
- Manipulator examples still load the intended robot assets and execute follow-target or pick-place controllers after timeline stop/start.
- Any old embedded manipulator UI usage is replaced by an app-owned panel or by running the migrated examples directly.

## Related Topics

- [Motion Generation (Deprecated)](Robot_Simulation.md)
- [Robot Motion (Experimental)](Robot_Simulation.md)
- [Controllers and the RobotState](Robot_Simulation.md)

---

<!-- page: migration_guides/isaac_sim_6_0/robot_motion_to_experimental_motion_generation | Robot Motion Generation APIs -->

# Robot Motion Generation APIs

Isaac Sim 6.0 deprecates the `isaacsim.robot_motion.lula`, `isaacsim.robot_motion.motion_generation`, and related example/test-widget extensions. Use `isaacsim.robot_motion.experimental.motion_generation` together with the `isaacsim.robot_motion.cumotion` and `isaacsim.robot_motion.pink` integrations for new motion-generation work. cuMotion is the updated version of Lula, and most Lula algorithms have an equivalent in the new `isaacsim.robot_motion.cumotion` extension.

## Concept Mapping

| Deprecated extension or workflow | Replacement |
| --- | --- |
| `isaacsim.robot_motion.lula` | Use `isaacsim.robot_motion.experimental.motion_generation` as the common API layer. Use `isaacsim.robot_motion.cumotion` for GPU-accelerated planning/control and `isaacsim.robot_motion.pink` for differential inverse kinematics. |
| `isaacsim.robot_motion.motion_generation` | `isaacsim.robot_motion.experimental.motion_generation`. |
| `isaacsim.robot_motion.motion_generation.lula` | `isaacsim.robot_motion.cumotion`. cuMotion is the updated version of Lula. |
| Motion-generation examples (in 5.1, the *Follow Target* and *Path Planning* samples in `isaacsim.examples.interactive`; in 6.0 also the deprecated `isaacsim.robot_motion.motion_generation.examples` extension) | `isaacsim.robot_motion.cumotion.examples`, `isaacsim.robot_motion.pink.examples`, and the tutorials under the Robot Motion Experimental, cuMotion, and PINK doc sections. |
| `isaacsim.robot_motion.lula_test_widget` | No direct widget replacement; use the current examples and Python APIs. |

## Migration Approach

Follow these steps to migrate each workflow:

1. Replace direct dependencies on Lula and legacy motion-generation extensions with `isaacsim.robot_motion.experimental.motion_generation` and the integration package required by the algorithm you use.
2. Move controller code to the common `RobotState` and `BaseController` interfaces documented in the experimental motion-generation API.
3. For collision-aware planning, generate or update XRDF robot configuration files and use the cuMotion tutorials.
4. For reactive inverse kinematics (IK), use the PINK integration and load supported or custom robot configurations through the PINK helper APIs.

## Dependency Changes

Choose the common API plus the solver integration you use:

```toml
# Common motion-generation state, controller, trajectory, and world APIs
"isaacsim.robot_motion.experimental.motion_generation" = {}

# GPU-accelerated planning/control integration
"isaacsim.robot_motion.cumotion" = {}

# Reactive differential IK integration
"isaacsim.robot_motion.pink" = {}
```

## Validation Checklist

Verify the following before merging the migration:

- The migrated code checks controller `reset()` return values before calling `forward()`.
- Controller and trajectory `forward()` / `get_target_state()` callers handle `None` results as invalid or unavailable output.
- Collision-aware planning passes with the updated XRDF configuration and world-interface synchronization path.

## Related Topics

- [Robot Motion (Experimental)](Robot_Simulation.md)
- [cuMotion Integration](Robot_Simulation.md)
- [PINK Integration](Robot_Simulation.md)
- [Motion Generation (Deprecated)](Robot_Simulation.md)

---

<!-- page: migration_guides/isaac_sim_6_0/robot_setup_wizard_and_mesh_merge | Robot Wizard and Mesh Merge Tool Migration -->

# Robot Wizard and Mesh Merge Tool Migration

Isaac Sim 6.0 deprecates the `isaacsim.robot_setup.wizard` extension and the standalone `isaacsim.util.merge_mesh` extension. There is no single replacement for the Robot Wizard. Split the workflow across the current robot setup tools, importers, Robot Schema, XRDF editor, Asset Transformer, and Scene Optimizer.

## Replacement Workflow

| Deprecated workflow step | 6.0 replacement |
| --- | --- |
| Import a URDF or MJCF robot | Use the URDF or MJCF importer. Enable the importer’s **Merge Mesh** option when import-time mesh merging is appropriate. |
| Organize robot hierarchy and files | Follow the robot asset-structure guidance and the robot setup tutorials. Use Asset Transformer profiles for repeatable restructuring. |
| Inspect links and joints | Use [Robot Inspector Window](Robot_Setup.md) for kinematic inspection and temporary masking. |
| Add or validate collision filtering | Use [Robot Self-Collision Detector](Robot_Setup.md) and save the resulting `UsdPhysics.FilteredPairsAPI` opinions to the intended layer. |
| Tune joint drives | Use [Gain Tuner Extension](Robot_Setup.md). |
| Author named robot poses | Use [Robot Poser](Robot_Setup.md). |
| Generate robot configuration files for motion generation | Use the Robot Description Editor workflow in [Tutorial 8: Generate Robot Configuration File](Robot_Setup.md). |
| Merge visual meshes after import | Use [Mesh merge tool](Robot_Setup.md), which routes mesh merging through `omni.scene.optimizer.core`. |

## Mesh Merge Migration

For existing uses of `isaacsim.util.merge_mesh`, migrate to one of these Scene Optimizer entry points:

- URDF or MJCF importer **Merge Mesh** option for one-shot import-time merging.
- **Window > Utilities > Scene Optimizer** for interactive merging.
- [Asset Transformer](Robot_Setup.md) with `MergeMeshRule` for repeatable, version-controlled asset processing.
- `isaacsim.asset.importer.utils.merge_mesh_utils` or `omni.scene.optimizer.core` for headless Python workflows.

The legacy **Combine Materials** option maps to Scene Optimizer `considerMaterials = True`. The legacy **Deactivate source assets** option maps to Scene Optimizer `originalGeomOption`.

## Validation Checklist

Verify the following before merging the migration:

- Imported or migrated robot assets reload from disk without depending on the deprecated Robot Wizard extension.
- The robot carries the expected Robot Schema, articulation, joint, drive, collider, and material opinions in the intended layers.
- Robot Inspector shows the expected kinematic tree.
- Collision Detector reports only intentional filtered pairs.
- Gain Tuner tests pass for the joints that must track commands.
- Scene Optimizer mesh merges preserve material assignments and do not remove collision or physics authoring.
- The project regenerates or revalidates motion-generation configuration files when link names, collision meshes, or tool frames change.

## Related Topics

- [URDF, MJCF, and Robot Asset Pipeline Changes](Release_Notes.md)
- [Robot Setup](Robot_Setup.md)
- [Mesh merge tool](Robot_Setup.md)
- [Asset Transformer](Robot_Setup.md)
- [Asset Transformer Rules Reference](Robot_Setup.md)
- [Robot Setup Tutorials Series](Robot_Setup.md)

---

<!-- page: migration_guides/isaac_sim_6_0/robot_asset_path_migration | Robot Asset Path Migration -->

# Robot Asset Path Migration

Isaac Sim 6.0 includes the original robot assets under `/Isaac/Robots` and a parallel set of multiphysics-ready variants under `/Isaac/Robots_Multiphysics`. Use the multiphysics variants when a catalog entry exists and the validation status is acceptable for the workflow you are migrating.

Do not replace robot asset paths mechanically. The 6.0 examples, tests, and some project workflows can still reference `/Isaac/Robots`. Migrate user code to `/Isaac/Robots_Multiphysics` only after checking the robot catalog and running a small workflow smoke test.

## Catalog-Driven Migration

Use the [Multiphysics Robots](Isaac_Sim_Assets.md) catalog as the source of truth:

- A **Multiphysics USD Path** means a transformed asset exists under `/Isaac/Robots_Multiphysics`.
- The `|validated|` marker means testing confirms the transformed asset behaves like the original catalog entry.
- An unmarked **Multiphysics USD Path** indicates a transformed asset that still requires validation. Treat it as a review candidate, not as a production-ready replacement, until your project smoke test passes.

Example path update:

| 5.x or legacy 6.0 path | Catalog-driven 6.0 path |
| --- | --- |
| `/Isaac/Robots/UniversalRobots/ur20/ur20.usd` | `/Isaac/Robots_Multiphysics/UniversalRobots/ur20/ur20.usda` |

## Migration Approach

Follow these steps to migrate each robot asset:

1. Inventory code, configuration files, launch files, and saved scenes that reference `/Isaac/Robots`.
2. For each robot, look up the corresponding **Multiphysics USD Path** in the [Multiphysics Robots](Isaac_Sim_Assets.md) catalog.
3. Prefer entries marked with `|validated|` when migrating production workflows. For unmarked entries, keep the legacy asset or run project-owned validation before switching.
4. Update the path root to `/Isaac/Robots_Multiphysics` and use the exact relative path and extension from the catalog.
5. Re-run the workflow that owns the asset: one load, one reset or simulation step if applicable, controller initialization, sensor attachment, and any benchmark or ROS launch that consumes the robot.

## Validation Checklist

Verify the following before merging the migration:

- The migrated path exists in the robot asset catalog under **Multiphysics USD Path**.
- The catalog entry is marked `|validated|` or the project records its own smoke-test evidence for the unmarked entry.
- Link names, joint names, articulation root, drives, limits, collision meshes, materials, and sensors match the assumptions of the migrated workflow.
- Controllers, motion-generation configs, ROS frame names, and benchmark scenarios reflect any prim layout changes in the transformed asset.
- Any remaining `/Isaac/Robots` references are intentional because no suitable multiphysics asset is available or validated for that workflow.

## Related Topics

- [Multiphysics Robots](Isaac_Sim_Assets.md)
- [URDF, MJCF, and Robot Asset Pipeline Changes](Release_Notes.md)

---

<!-- page: migration_guides/isaac_sim_6_0/urdf_mjcf_importer_exporter_pipeline | URDF, MJCF, and Robot Asset Pipeline Changes -->

# URDF, MJCF, and Robot Asset Pipeline Changes

Isaac Sim 6.0 updates the URDF and MJCF importer behavior, URDF exporter implementation, robot asset processing tools, and ROS 2 robot-description import path. Treat robot asset migration as an import/export validation problem, not only as a Python import replacement.

## URDF Importer API

New code should use `URDFImporter` and `URDFImporterConfig` directly. Deprecated Kit commands and interface helpers remain only as transition aids.

| Deprecated pattern | Migration |
| --- | --- |
| `URDFCreateImportConfig` | Instantiate `URDFImporterConfig` directly. |
| `URDFParseText` | Write a URDF file and import by file path. The new workflow does not accept URDF strings directly. |
| `URDFParseAndImportFile` | Removed in 6.0 with no deprecated shim; calls to `omni.kit.commands.execute("URDFParseAndImportFile", ...)` fail immediately. Set `urdf_path` (and optionally `usd_path`) on `URDFImporterConfig` and call `URDFImporter(config).import_urdf()`. |
| `URDFParseFile` and `URDFImportRobot` | Use `URDFImporter(config).import_urdf()`. |
| `acquire_urdf_interface` and `ImportConfig` | Use `URDFImporter` and `URDFImporterConfig`. |
| Implicit output next to source URDF | Pass `usd_path` explicitly when the source tree is read-only or when CI should keep generated assets out of source directories. |

Example:

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

config = URDFImporterConfig(
    urdf_path="/path/to/robot.urdf",
    usd_path="/path/to/output",
    fix_base=None,  # None = Source, True = Fixed, False = Mobile.
    merge_fixed_joints=False,
    merge_mesh=False,
)

usd_path = URDFImporter(config).import_urdf()
print(f"Imported robot to {usd_path}")
```

## Base Type

`URDFImporterConfig.fix_base` and `MJCFImporterConfig.fix_base` are tri-state values in 6.0:

| Value | Behavior |
| --- | --- |
| `None` | Source. Preserve the source asset’s base authoring. |
| `True` | Fixed. Add a fixed joint from the world to the root rigid body and place articulation authoring on the correct ancestor. |
| `False` | Mobile. Remove an existing world-to-root fixed joint so the robot is floating-base. |

Do not carry forward old boolean defaults blindly. Re-import one representative fixed-base robot and one mobile robot, then inspect the articulation root, world-to-root fixed joint, initial pose, and controller assumptions.

## ROS 2 Robot-Description Import

Isaac Sim 6.0 deprecates the `URDFImportFromROS2Node` Kit command. Use `RobotDefinitionReader` to fetch the ROS 2 `robot_description` parameter and `URDFImporter` to convert the resulting URDF.

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import tempfile
from pathlib import Path

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
from isaacsim.ros2.urdf import RobotDefinitionReader


def import_from_ros2_node(node_name: str, output_dir: str) -> None:
    reader = RobotDefinitionReader()

    def on_description_received(urdf_text: str, package_found: bool) -> None:
        del package_found
        with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as urdf_file:
            urdf_file.write(urdf_text)
            urdf_path = urdf_file.name

        config = URDFImporterConfig(
            urdf_path=urdf_path,
            usd_path=output_dir,
            fix_base=None,
        )
        usd_path = URDFImporter(config).import_urdf()
        print(f"Imported ROS 2 robot_description to {usd_path}")
        Path(urdf_path).unlink(missing_ok=True)

    reader.description_received_fn = on_description_received
    reader.start_get_robot_description(node_name)
```

Validate `package://` URL resolution in the sourced ROS workspace. If package resolution fails, fix the workspace environment before debugging the importer.

## MJCF and Mimic Joints

Review MJCF imports that depend on mimic joints, fixed-base behavior, or multi-DOF joint conversion:

- Validate `MJCFImporterConfig.fix_base` with the same Source, Fixed, and Mobile expectations as URDF.
- Update mimic-joint validators/exporters. Isaac Sim 5.1 URDF imports authored `PhysxMimicJointAPI`; Isaac Sim 6.0 imports author `NewtonMimicAPI` and do not author the PhysX mimic API. Check `newton:mimicJoint`, `newton:mimicCoef0`, and `newton:mimicCoef1` on imported mimic joints.
- Re-run controller tests for multi-DOF joints and tendon or equality constraints; there is no reliable static check for these behaviors.

## Exporter and Asset Processing

Isaac Sim 6.0 updates the URDF exporter and robot asset pipeline. For project pipelines that export, re-import, or optimize robot assets:

- Export a representative robot, re-import it, and compare link names, joint names, drives, limits, inertias, materials, and mesh references.
- Use Asset Transformer profiles for repeatable restructuring and mesh processing. Keep input stages read-only and write transformed results to a separate output tree.
- Use Scene Optimizer or Asset Transformer `MergeMeshRule` for post-import mesh merges. For import-time merging, use the URDF or MJCF importer option.
- Re-run motion-generation config generation if link names, collision meshes, or tool frames change.

## Validation Checklist

Verify the following after migration:

- Import scripts call `URDFImporter` or the current MJCF importer APIs directly.
- A minimal one-link URDF import writes a USD file with `URDFImporterConfig` and `URDFImporter(config).import_urdf()` before a customer robot is migrated.
- Each robot class explicitly sets `fix_base` rather than inheriting old boolean assumptions.
- Mimic-joint validators and exporters accept `NewtonMimicAPI` and `newton:*` attributes, not only the PhysX mimic schema.
- Generated USD assets load without missing references when the source URDF or ROS package workspace is read-only.
- Imported robots have the expected articulation root, world joint behavior, collision meshes, drives, and units.
- Export/re-import round trips preserve the fields used by downstream control, motion generation, or validation jobs.
- Asset Transformer and Scene Optimizer operations write to expected layers and preserve physics authoring.

## Related Topics

- [Robot Wizard and Mesh Merge Tool Migration](Release_Notes.md)
- [ROS 2 Workspace Package Migration](Release_Notes.md)
- [URDF Importer Extension](Importers_and_Exporters.md)
- [MJCF Importer Extension](Importers_and_Exporters.md)
- [USD to URDF Exporter Extension](Importers_and_Exporters.md)

---

<!-- page: migration_guides/isaac_sim_6_0/ros2_omnigraph_migration | ROS 2 OmniGraph Nodes -->

# ROS 2 OmniGraph Nodes

This guide covers migrating Action Graphs from Isaac Sim 5.1 and earlier to Isaac Sim 6.0 and later. Two ROS 2 OmniGraph publisher nodes now accept pre-computed data from dedicated source nodes rather than resolving Universal Scene Description (USD) prims internally. Isaac Sim 6.0 deprecates the direct prim inputs on these nodes (`targetPrims` on **ROS2 Publish Transform Tree** and `targetPrim` on **ROS2 Publish Joint State**) and will remove them in a future release.

The following nodes require migration:

- [ROS2 Publish Transform Tree](Release_Notes.md)
- [ROS2 Publish Joint State](Release_Notes.md)

## Migrating ROS2 Publish Transform Tree

1. Add an **Isaac Compute Transform Tree** node (`isaacsim.core.nodes`) to your Action Graph and set its **targetPrims** input to the prims you want to publish. For an articulation root, the full link tree is expanded automatically. Set **parentPrim** if you need transforms relative to a specific frame rather than the world.

2. Connect the outputs of **Isaac Compute Transform Tree** to **ROS2 Publish Transform Tree** as follows:

   | Isaac Compute Transform Tree output | ROS2 Publish Transform Tree input |
   | --- | --- |
   | `execOut` | `execIn` |
   | `parentFrames` | `parentFrames` |
   | `childFrames` | `childFrames` |
   | `translations` | `translations` |
   | `orientations` | `orientations` |

   Any inputs on **ROS2 Publish Transform Tree** not listed in the table above can remain connected to their existing upstream nodes.

## Migrating ROS2 Publish Joint State

1. Add an **Isaac Read Joint State** node (`isaacsim.sensors.physics.nodes`) to your Action Graph and set its **prim** input to the articulation root prim.

2. Connect the outputs of **Isaac Read Joint State** to **ROS2 Publish Joint State** as follows:

   | Isaac Read Joint State output | ROS2 Publish Joint State input |
   | --- | --- |
   | `execOut` | `execIn` |
   | `jointNames` | `jointNames` |
   | `jointPositions` | `jointPositions` |
   | `jointVelocities` | `jointVelocities` |
   | `jointEfforts` | `jointEfforts` |
   | `jointDofTypes` | `jointDofTypes` |
   | `stageMetersPerUnit` | `stageMetersPerUnit` |
   | `sensorTime` | `sensorTime` |

   Any inputs on **ROS2 Publish Joint State** not listed in the table above can remain connected to their existing upstream nodes.

## Validation Checklist

Verify the following after migrating each graph:

- Saved Action Graphs no longer connect deprecated prim-path inputs directly to the publisher nodes.
- **ROS2 Publish Transform Tree** receives transform arrays from **Isaac Compute Transform Tree**.
- **ROS2 Publish Joint State** receives joint state arrays from **Isaac Read Joint State**.
- The stage opens in Isaac Sim 6.0 without missing-node or deprecation errors for these migrated graph paths.
- ROS 2 subscribers receive the same frame names, joint names, odometry topic data, and update rate expected by the downstream stack.
- The saved USD stage includes all graph updates so future runs do not depend on compatibility migration at load time.

## Related Topics

- [ROS 2 Sensor Graph Migration](Release_Notes.md)
- [Sensor Timing and RTX Lidar Asset Migration](Release_Notes.md)

---

<!-- page: migration_guides/isaac_sim_6_0/ros2_sensor_graph_migration | ROS 2 Sensor Graph Migration -->

# ROS 2 Sensor Graph Migration

Isaac Sim 6.0 changes several ROS 2 sensor helper and publisher node contracts. This guide covers Camera, CameraInfo, RTX Lidar, RTX Radar, and PointCloud2 graph migration. For TF, JointState, and Odometry publisher graph changes, use [ROS 2 OmniGraph Nodes](Release_Notes.md).

Isaac Sim 6.0 deprecates `frameSkipCount` on the ROS 2 camera, Camera Info, and RTX Lidar helper nodes, and `fullScan` on the RTX Lidar helper node. Leave those inputs at their defaults and control publish rate with the sensor prim’s `omni:sensor:tickRate` attribute; see [Sensor Timing and RTX Lidar Asset Migration](Release_Notes.md) for the timing model. Prefer sensor-side `tickRate` when the Isaac Sim render/sensor cadence is part of the simulation contract, and keep downstream ROS-node throttling only for application-level bandwidth control.

## Camera and CameraInfo

Set `frameSkipCount` to `0` on `ROS2 Camera Helper` and `ROS2 Camera Info Helper`, and set `omni:sensor:tickRate` on the camera sensor prim to the desired publish rate.

The ROS 2 CameraInfo path now reads lens distortion from OpenCV lens schemas authored on the camera prim. The CameraInfo path no longer reads legacy `physicalDistortionModel` and `physicalDistortionCoefficients` values. When the camera prim has no OpenCV lens schema, 6.0 computes pinhole intrinsics from the USD camera and publishes zero distortion coefficients instead of reading the legacy physical attributes.

Migration actions:

- Author pinhole or fisheye calibration with the relevant `OmniLensDistortionOpenCv*API` schema on the camera prim.
- Validate that CameraInfo `width` and `height` match the render-product resolution, not only the camera prim’s nominal resolution.
- Validate that intrinsics are scaled when the render product resolution differs from the authored calibration resolution.
- Update tests that checked legacy physical distortion attributes to subscribe to CameraInfo and assert the ROS `K`, `D`, `R`, and `P` values.

## RTX Lidar and Radar Helpers

Saved graphs that use RTX Lidar or Radar should be validated against OmniSensor prims. Isaac Sim 6.0 no longer supports Camera prims used as RTX sensors with JSON configs. Convert those assets before validating ROS output. Refer to [RTX Lidar JSON and Camera-Prim Assets](Release_Notes.md).

For RTX Lidar:

- Use an OmniLidar prim, not a Camera prim with RTX Lidar schemas.
- Set `frameSkipCount` to `0` on `ROS2 RTX Lidar Helper` and set `omni:sensor:tickRate` on the OmniLidar prim.
- Do not use `fullScan` as the scheduler. To publish accumulated full scans, set `omni:sensor:Core:accumulateOutputs` on the OmniLidar prim directly.
- Validate whether the downstream stack expects one message per completed scan or can consume partial scans.
- Validate `LaserScan` angle bins and timestamps after migration. The 6.0 publisher bins rays into LaserScan slots by azimuth in float32 directly from the sensor output buffer, instead of consuming a precomputed flat scan, and can expose small (±1 bin) binning differences relative to old tests.

For RTX Radar:

- Always enable Motion BVH.
- RTX Radar is not multitick-aware and does not honor `omni:sensor:tickRate`. Validate the observed message cadence with the target build.
- When a workflow runs Radar and Lidar together at startup, include a warmup period before asserting nonempty detections.

## PointCloud2 Metadata

In Isaac Sim 5.1, `ROS2 Publish Point Cloud` consumed a single XYZ point buffer through the `data`/`dataPtr`/`bufferSize` inputs, with no per-field metadata. In 6.0, point-cloud publishing consumes per-field pointer inputs (`intensityPtr`, `timestampPtr`, `hitNormalPtr`, `objectIdPtr`, and so on) populated by `IsaacExtractRTXSensorPointCloud`.

Metadata fields are opt-in. Supplying a pointer is not sufficient; the matching `output*` boolean must also be enabled.

| Desired PointCloud2 field | Migration action |
| --- | --- |
| `intensity` | Connect the intensity pointer and enable `outputIntensity`. |
| `timestamp` | Connect the timestamp pointer and enable `outputTimestamp`. |
| `objectId` or material IDs | Connect the ID pointer and enable the matching `output*` flag. Verify the ID map in the downstream consumer. |
| Hit normals | Use `outputHitNormal`. Treat old `outputNormal` usage as deprecated. |

Point frame of reference is not a publisher `output*` boolean. It is the sensor-prim attribute `omni:sensor:Core:outputFrameOfReference` (for Lidar) or `omni:sensor:WpmDmat:outputFrameOfReference` (for Radar), whose value is an enum such as `WORLD` or `SENSOR`. Set it on the sensor prim when the published point coordinates must be in a specific frame, and verify the subscriber’s `frame_id` and TF expectations. The ROS helper also uses this attribute for debug-draw setup: `WORLD` output disables an extra sensor-to-world transform, while `SENSOR` output enables it for visualization.

## Validation Checklist

Verify the following after migrating each sensor graph:

- Saved USD Action Graphs open in Isaac Sim 6.0 without missing ROS 2 sensor node inputs.
- Migrated helper nodes no longer use `frameSkipCount` or `fullScan` as runtime publish-rate controls.
- CameraInfo subscribers receive the expected resolution, intrinsics, and distortion coefficients for each render product.
- RTX Lidar and Radar publishers attach to OmniSensor prims and produce nonempty messages after warmup.
- PointCloud2 fields match the enabled `output*` booleans, and disabled fields do not appear in the ROS message.
- ROS `header.stamp` values advance with the simulation cadence expected by the application.

## Related Topics

- [Sensor Timing and RTX Lidar Asset Migration](Release_Notes.md)
- [ROS 2 OmniGraph Nodes](Release_Notes.md)
- [ROS 2 Setting Publish Rates](ROS_2.md)
- [ROS 2 Cameras](ROS_2.md)
- [RTX Lidar Sensors](ROS_2.md)
- [RTX Radar Sensors](ROS_2.md)

---

<!-- page: migration_guides/isaac_sim_6_0/ros2_workspace_package_migration | ROS 2 Workspace Package Migration -->

# ROS 2 Workspace Package Migration

Isaac Sim 6.0 updates the ROS Workspaces package layout, renames the `isaacsim` ROS package to `isaacsim_bringup`, and converts several packages from `ament_cmake` to `ament_python`:

- `isaacsim` / `isaacsim_bringup`
- `cmdvel_to_ackermann`
- `h1_fullbody_controller`
- `isaac_moveit`

This guide covers workspace package changes. For Action Graph changes inside Isaac Sim, use [ROS 2 OmniGraph Nodes](Release_Notes.md) and [ROS 2 Sensor Graph Migration](Release_Notes.md).

## Migration Approach

Follow these steps to migrate each workspace package:

1. Update package references from `isaacsim` to `isaacsim_bringup`.

   Check launch files, README commands, CI scripts, package dependencies, `get_package_share_directory(...)` calls, and any package-specific namespace assumptions.

2. Re-test launch behavior on each supported ROS distro and platform.

   For Windows workflows, Isaac Sim 6.0 deprecates Windows Subsystem for Linux 2 (WSL2) and supports only Jazzy. The current Windows workflow uses Pixi-managed dependencies.

## Launcher Parameters

Review every downstream launch file that wraps `isaacsim_bringup/run_isaacsim.launch.py`:

- `use_internal_libs` defaults to `true` for Humble and `false` for Jazzy. Pass it explicitly when CI or deployment environments require a particular library source.
- `dds_type` is opt-in. Leave it empty to keep the surrounding `RMW_IMPLEMENTATION`. Pass `dds_type:=fastdds`, `dds_type:=cyclonedds`, or `dds_type:=zenoh` only when the workflow must override the environment.
- ROS 2 library selection must happen before Isaac Sim starts. If a script enables ROS 2 extensions from inside an already running `SimulationApp` without the matching `ROS_DISTRO`, `RMW_IMPLEMENTATION`, and `LD_LIBRARY_PATH`, Python modules may import while the ROS 2 bridge backend still fails to load its dynamic libraries.
- Isaac Sim supports ROS 2 Launch on Linux and Windows with the Pixi-based installation. `isaacsim_bringup` does not support WSL2.

## Package Layout Mapping

| 5.x workspace pattern | 6.0 workspace pattern |
| --- | --- |
| ROS package named `isaacsim` | ROS package named `isaacsim_bringup`. |
| `find_package(ament_cmake)` and CMake install rules | `ament_python` package export plus `setup.py` / `setup.cfg`. |
| `scripts/<tool>.py` | `<package>/<tool>.py` inside the package module. |
| CMake-installed launch and config files | `setup.py` `data_files` entries. |
| Direct `__file__` path resolution inside installed packages | `ament_index_python.packages.get_package_share_directory`. |
| Jazzy `use_internal_libs` defaulting to enabled | Jazzy defaults to external/system ROS libraries. Pass `use_internal_libs:=True` only when the workflow requires internal libraries. |
| `run_isaacsim.py` forcing a DDS implementation by default | `dds_type` is opt-in. Leave it empty to preserve the surrounding `RMW_IMPLEMENTATION`. |

## Validation Checklist

Verify the following after migrating each workspace package:

- `colcon build` completes for the migrated workspace.
- `ros2 pkg list` shows `isaacsim_bringup` and does not require the old `isaacsim` package name.
- Launch files resolve package shares through `get_package_share_directory`.
- Console scripts installed by `setup.py` can be invoked with `ros2 run`.
- Existing launch workflows pass on the target distro. Test Humble and Jazzy separately when both are supported.
- Jazzy workflows that rely on internal Isaac Sim libraries pass `use_internal_libs:=True` explicitly.
- Migrated launch files pass explicit DDS choices through `dds_type:=fastdds`, `dds_type:=cyclonedds`, or `dds_type:=zenoh` only when required.
- Standalone `SimulationApp` smoke tests start with the same ROS environment that production launch files use, instead of enabling the ROS 2 bridge after process startup.

## Related Topics

- [ROS 2 OmniGraph Nodes](Release_Notes.md)
- [ROS 2 Sensor Graph Migration](Release_Notes.md)
- [ROS 2 installation](Installation.md)

---

<!-- page: migration_guides/isaac_sim_6_0/benchmark_services_migration | Benchmark Services Migration -->

# Benchmark Services Migration

Isaac Sim 6.0 changes benchmark recorder selection. Benchmark scripts that track any of the following should migrate to explicit recorder lists and warmup phases:

- Startup
- Scene loading
- Render time
- Physics time
- GPU frame time
- Workflow key performance indicators (KPIs)

## Recorder Selection

`BaseIsaacBenchmark` no longer accepts `gpu_frametime=True`. Build a recorder list from `DEFAULT_RECORDERS` and append `"gpu_frametime"` when the benchmark needs GPU frame metrics.

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from isaacsim.benchmark.services import DEFAULT_RECORDERS, BaseIsaacBenchmark

enable_gpu_frametime = True

recorders = list(DEFAULT_RECORDERS)
if enable_gpu_frametime:
    recorders.append("gpu_frametime")

benchmark = BaseIsaacBenchmark(
    benchmark_name="my_workflow",
    workflow_metadata={"metadata": [{"name": "scene", "data": "warehouse.usd"}]},
    recorders=recorders,
)

benchmark.set_phase("loading", start_recording_frametime=False, start_recording_runtime=True)
# Load the stage or initialize the workflow here.
benchmark.store_measurements()

benchmark.set_phase("benchmark", warmup_frames=15)
# Step or render the workflow under test here.
benchmark.store_measurements()
benchmark.stop()
```

Use the recorder registry for custom collectors. Import `MeasurementDataRecorderRegistry` from `isaacsim.benchmark.services.datarecorders`, not from `isaacsim.benchmark.services`. Do not depend on removed collector classes or private attributes in `BaseIsaacBenchmark`.

## Warmup and Phase Validation

6.0 benchmark services support warmup frames on benchmark phases. Add warmup when the workflow measures any of the following:

- Steady-state rendering
- Physics
- Sensors
- ROS
- Synthetic data generation

Migration actions:

- Call `store_measurements()` before starting a new phase.
- Use `set_phase(..., warmup_frames=N)` for steady-state phases that should exclude renderer, shader, asset-load, ROS graph, or sensor startup costs.
- Use `start_recording_frametime=False` on loading phases when loading time is the metric and frame time would add noise.
- Validate output KPI names after changing recorder lists. Dashboards and CI parsers can silently miss renamed or removed measurements.

## Removed Examples Extension

Isaac Sim 6.0 removes `isaacsim.benchmark.examples` with no drop-in replacement extension. Use the maintained standalone benchmark scripts in the source tree as implementation references, then keep project benchmarks under project ownership.

## Validation Checklist

Verify the following before merging:

- No benchmark constructs `BaseIsaacBenchmark(..., gpu_frametime=True)`.
- Required recorder names are passed through `recorders=[...]`.
- Custom recorders are registered through `MeasurementDataRecorderRegistry` imported from `isaacsim.benchmark.services.datarecorders`.
- Each phase calls `store_measurements()` before the benchmark stops or a new phase starts.
- KPI output contains every metric consumed by dashboards, release gates, or performance comparisons.
- Delete removed benchmark example extension dependencies from app and extension manifests.

## Related Topics

- [Removed Tools and Replacements](Release_Notes.md)

---

<!-- page: migration_guides/isaac_sim_6_0/removed_tools_and_replacements | Removed Tools and Replacements -->

# Removed Tools and Replacements

Some Isaac Sim 6.0 changes do not have a drop-in migration API. For these dependencies, remove the extension, move the workflow into project-owned code, or adopt the listed replacement.

## Removed or Deprecated Tools

| Tool or extension | Migration decision | Replacement |
| --- | --- | --- |
| `isaacsim.app.selector` | Isaac Sim 6.0 removes this tool. Delete dependencies and launch the intended app directly from the project workflow. | None. |
| `isaacsim.benchmark.examples` | Isaac Sim 6.0 removes this extension. Move any copied sample logic into project-owned benchmark scripts and migrate to benchmark services recorders. | [Benchmark Services Migration](Release_Notes.md) |
| `isaacsim.replicator.scene_blox` | Isaac Sim 6.0 removes this extension. Keep generated assets under project ownership or rebuild the workflow with supported Replicator APIs. | None. |
| `isaacsim.replicator.object` | Isaac Sim 6.0 splits this extension into separate core and UI extensions. Update `.kit` file dependencies and `enable_extension()` calls to reference the new extension IDs. | `isaacsim.replicator.object.core` and `isaacsim.replicator.object.ui` |
| `isaacsim.replicator.incident` | Isaac Sim 6.0 splits this extension into separate core and UI extensions. Replace the dependency with `isaacsim.replicator.incident.core` and add `isaacsim.replicator.incident.ui` where the UI is needed. | `isaacsim.replicator.incident.core` and `isaacsim.replicator.incident.ui` |
| `isaacsim.asset.browser` | Isaac Sim 6.0 removes this extension. Update app dependencies and user instructions to use the SimReady content browser. | `omni.simready.content.browser` |
| `isaacsim.xr.openxr` | Isaac Sim 6.0 removes this extension and the `isaacsim.exp.base.xr.openxr.kit` experience app. Launch the `isaacsim.exp.base.xr.vr.kit` experience instead, which enables `omni.kit.xr.system.openxr` directly, and use `isaacsim.xr.input_devices` for XR device input. | `omni.kit.xr.system.openxr` |
| `omni.isaac.ml_archive` | Isaac Sim 6.0 deprecates this extension with no replacement package. Install PyTorch and related ML dependencies directly in the project environment. Enable the deprecated extension only as a temporary legacy bridge. | Project-owned Python environment. |
| `isaacsim.examples.extension` | Isaac Sim 6.0 deprecates this extension. Generate new extensions from repo templates. | [Extension Template Generator to CLI Templates](Release_Notes.md) |
| `isaacsim.robot_setup.wizard` | Isaac Sim 6.0 deprecates this extension. Split the workflow across supported robot setup tools. | [Robot Wizard and Mesh Merge Tool Migration](Release_Notes.md) |
| `CreateConveyorBelt` command (`isaacsim.asset.gen.conveyor`) | Isaac Sim 6.0 deprecates this Kit command. Replace `omni.kit.commands.execute("CreateConveyorBelt", ...)` calls with a direct call to the module function, passing the stage and the rigid body prim. | `isaacsim.asset.gen.conveyor.create_conveyor_belt(stage, conveyor_prim, prim_name)` |

## Manifest Migration

Search every app and extension manifest for these dependency names. A migrated manifest should either delete the dependency or replace it with a documented replacement. Do not keep a removed extension in a dependency list because a local checkout still has stale generated files; the extension is not available in the 6.0 package.

## Validation Checklist

Verify the following after updating manifests:

- App and extension manifests do not enable removed extensions.
- Startup logs do not contain missing-extension errors for removed tools.
- Any project workflow that copied behavior from a removed example has an owner, tests, and CI coverage in the project repository.
- Project documentation does not reference the removed app selector, asset browser, benchmark example extension, or Scene Blox extension.
- ML dependencies resolve from the project Python environment without relying on `omni.isaac.ml_archive`.

## Related Topics

- [Project Migration Audit](Release_Notes.md)
- [Benchmark Services Migration](Release_Notes.md)
- [Robot Wizard and Mesh Merge Tool Migration](Release_Notes.md)

---

<!-- page: migration_guides/isaac_sim_6_0/extension_template_generator_to_cli_templates | Extension Template Generator to CLI Templates -->

# Extension Template Generator to CLI Templates

Isaac Sim 6.0 deprecates the UI-based Extension Template Generator extension (`isaacsim.examples.extension`). Use the command-line interface (CLI) repo template system instead:

```bash
./repo.sh template new
```

On Windows, use `.\repo.bat template new`.

## Migration Approach

Follow these steps to replace the deprecated generator:

1. Generate a new extension with `./repo.sh template new` from the repository root.
2. Choose the template that matches the old generated extension’s intent.
3. Move project logic into the generated files instead of keeping a dependency on `isaacsim.examples.extension`.
4. Remove imports from `isaacsim.examples.extension` and update extension dependencies.
5. Build the repo and run the generated extension test before deleting the old generated scaffold.

## Concept Mapping

| Deprecated generator workflow | CLI template workflow |
| --- | --- |
| Loaded Scenario Template | Use the **UI extension** template. Move scene setup to `scenario.py` and custom controls to `ui.py`. |
| Scripting Template | Use the **UI extension** template and keep script-like actions behind explicit UI callbacks. |
| Configuration Tooling Template | Use the **UI extension** template for Python UI tooling, or the **OmniGraph extension** template when the tool needs custom nodes. |
| UI Component Library Template | Use the generated `ui.py` and the current UI wrapper utilities as reference code. |
| Direct `TemplateGenerator` API usage | No direct replacement. Record template answers with `./repo.sh template new --generate-playback answers.toml` and replay them with `./repo.sh template replay answers.toml` for automation. |

## Dependency Changes

Remove deprecated dependencies such as:

```toml
"isaacsim.examples.extension" = {}
```

Generated extensions go into `source/extensions/`, where the build system discovers them automatically. Do not add an app dependency on the generator extension.

## Validation Checklist

Verify the following before removing the old scaffold:

- `./repo.sh template new` generates the selected template without manually editing generated paths.
- The generated extension builds with `./build.sh`.
- The generated startup test under the build output passes.
- The extension can be enabled without `isaacsim.examples.extension`.
- UI workflows still load, reset, and stop cleanly after simulation playback.

## Related Topics

- [CLI extension templates](Templates.md)
- [Non-interactive usage (CI)](Templates.md)

---

<!-- page: migration_guides/isaac_sim_6_0/ext_isaacsim_replicator_agent_migration_guide | Replicator Agent (IRA) -->

# Replicator Agent (IRA)

This guide covers breaking changes and migration steps for users upgrading from IRA 0.x.x (shipped with Isaac Sim 5.1 and before) to IRA 1.x.x (Isaac Sim 6.0 and after).

IRA 1.0.0 is a **complete architectural overhaul**. The configuration schema, Python API, dependency graph, and internal module layout have all changed. Existing 0.x configs and code will **not** work without modification.

## What Changed at a Glance

IRA 1.x retains all core capabilities of 0.x, including:

- environment loading
- character and robot spawning
- sensor placement
- synthetic data generation

While it redesigns how each of those areas is configured and executed. The table below summarizes every major feature area, including, the version that supports it and what has changed:

| Feature | 0.x | 1.x | Notes |
| --- | --- | --- | --- |
| **Environment / Scene Loading** | Yes | Yes | `scene.asset_path` renamed to `environment.base_stage_asset_path` (now required). Path can be relative to Isaac Sim assets, a URL, or an absolute path. |
| **Environment Prop Sublayers** | – | New | `prop_asset_paths` lets you layer additional USD assets into the base stage. |
| **Human Character Spawning** | Yes | Yes | Flat `character` section replaced by `character.groups` with named groups. |
| **Robot Spawning (Nova Carter, iw.hub)** | Yes | Yes | `nova_carter_num` and `iw_hub_num` replaced by named groups with `config_file_path` pointing to IAR configs. |
| **Character Behavior Control** | Yes | Yes | External `.txt` command files replaced by inline `routines` in YAML. |
| **Robot Behavior Control** | Yes | Yes | Same change: external command files replaced by inline `routines`. |
| **Named Actor Groups** | – | New | Characters, robots, and sensors are organized into independently configured named groups. |
| **Routine-trigger Behavior Loop** | – | New | Actors continuously pick weighted behaviors; triggers interrupt routines with priority-queued sequences. Replaces the old `response`, `event`, and `incident` model. |
| **Behavior Types (wander, patrol, stop/halt)** | Yes | Yes | 0.x supported GoTo, Idle, and Patrol-like commands through text files. 1.x formalizes these as typed behaviors (`wander`, `patrol`, `stop`, `halt`) with rich inline parameters. |
| **Behavior Tree Groups** | – | New | A character or robot group can use `behavior_tree` + `overrides` instead of `routines`/`triggers`, delegating all logic to the referenced JSON tree. Review the Configuration File Guide sections “Behavior Tree Character Group” and “Behavior Tree Robot Group”. |
| **Event and Time Triggers** | Yes | Yes | 0.x used `response`, `event`, and `incident` config sections. 1.x replaces them with first-class `event_trigger` and `time_trigger` types with priority queuing. |
| **USD Schema Integration** | – | New | Actor config is persisted in USD API schemas (`IRACharacterAPI`, `AnimRobotAPI`). Behaviors and triggers become individual USD prims for inspection and editing. |
| **Per-actor Deterministic Seed** | – | New | Each actor’s seed is derived from its name, group, and the global seed, enabling reproducible yet independent randomization. |
| **Sensor and Camera Placement** | Yes | Yes | `camera_num` and `camera_list` replaced by named sensor groups with pluggable placement strategies. |
| **Sensor Placement Strategies** | – | New | `aim_at_targets` and `maximum_coverage` algorithms; `num: -1` auto-calculates camera count for target coverage. |
| **Camera Randomization Parameters** | Yes | Yes | Height, angle, focal length, and distance ranges moved from extension settings into the per-group YAML config. |
| **Single Data Writer** | Yes | Yes | `IRABasicWriter` is available in both versions. |
| **Multiple Concurrent Writers** | – | New | `replicator.writers` dict supports multiple writers running simultaneously. |
| **Per-writer Timing Control** | – | New | `start_frame` and `end_frame` or `start_time` and `end_time` per writer. |
| **Per-writer Sensor Selection** | – | New | `sensor_prim_list` selects specific cameras for each writer. |
| **Additional Writers** | – | New | `CosmosIRAWriter`, `SceneGraphWriter`, `CustomWriter`. (`BasicWriter` is accessible via `CustomWriter` with `writer_name: "BasicWriter"`.) |
| **Semantic Labels on Actors** | – | New | `semantic_labels` field per character/robot group. |
| **Character Colliders** | – | New | Optional cylinder or box collision shapes per character group. |
| **Robot Onboard Camera Selection** | – | New | `camera_prim_paths` specifies which onboard robot cameras to use for data generation. |
| **Pydantic Config Validation** | – | New | Config files are validated with Pydantic v2 models providing clear, actionable error messages. |
| **Simulation Duration in Seconds** | – | New | `simulation_duration` specified in seconds. 0.x used `simulation_length` in frames (assuming 30 FPS). |
| **UI Workflow** | Yes | Yes | Simplified from 5 steps to 3. The **Generate Random Commands** and **Save Commands** steps are removed. |
| **Headless and Script-based Generation** | Yes | Yes | `sdg_scheduler.py` replaced by `actor_sdg.py`. |
| **Animation Backend** | Yes | Yes | `omni.anim.people` replaced by `omni.anim.behavior.core`. |
| Command Files (`.txt`) and Transition Maps (`.json`) | Yes | Removed | Replaced entirely by inline `routines` and `triggers` in YAML. |
| `response`, `event`, and `incident` config Sections | Yes | Removed | Replaced by `triggers` on individual actor groups. |
| `filters` Field on Characters | Yes | Removed | No longer supported. |

## Workflow and UI Changes

The end-to-end workflow for running IRA has changed significantly.

### UI Workflow

The UI workflow has been simplified. The biggest change is the removal of the **Generate Random Commands** step.

| Step | 0.x Workflow | 1.x Workflow |
| --- | --- | --- |
| 1 | Load config file | Load config file (default minimal config loads automatically) |
| 2 | Click **Set Up Simulation** | Click **Set Up Simulation** |
| 3 | Click **Generate Random Commands** for characters | *(removed – behaviors are defined in config)* |
| 4 | Click **Save Commands** (disk icon) | *(removed – no command files)* |
| 5 | Click **Start Data Generation** | Click **Start Data Generation** |

In 0.x, command generation and saving were separate manual steps. In 1.x, all actor behavior is pre-defined in the YAML config using `routines` and `triggers`, so the setup-to-generation flow is two clicks.

### Default Config File Location

| Version | Location |
| --- | --- |
| 0.x | `[ext-path]/config/default_config.yaml` (auto-loaded on startup) |
| 1.x | `[ext-path]/data/sample_configs/` (refer to [Sample Configs](Synthetic_Data_Generation.md) for the bundled samples) |

In 1.x, `minimal.yaml` is loaded by default. For a full example with characters, cameras, and writers, use `full_pipeline.yaml`.

### Headless or Script-Based Data Generation

The script entry point has changed:

```bash
# OLD (0.x)
./python.sh tools/actor_sdg/sdg_scheduler.py -c [config file path]

# NEW (1.x)
./python.sh tools/actor_sdg/actor_sdg.py -c [config file path]
```

The `sdg_scheduler.py` script is replaced by `actor_sdg.py`. The `--save_usd` flag from the old script is no longer documented as a script argument.

### Simulation Duration

In 0.x, `simulation_length` was specified in **frames** (assuming 30 FPS). Users had to mentally convert: 300 frames = 10 seconds.

In 1.x, `simulation_duration` is specified in **seconds** directly (for example, `60.0`). The simulation still runs at a fixed 30 FPS internally.

## Configuration File Changes

The YAML configuration schema has been redesigned from scratch.

### Version Field

The `version` field now tracks the extension version and must have a `1.x.x` major version.

```yaml
# 0.x
isaacsim.replicator.agent:
  version: 0.7.0

# 1.x
isaacsim.replicator.agent:
  version: 1.6.0
```

### Top-Level Structure

| 0.x Field | 1.x Replacement | Notes |
| --- | --- | --- |
| `global.seed` | `seed` | Moved to root level. Now a 32-bit uint (0..4294967295). Auto-generated from system time if omitted. |
| `global.simulation_length` | `simulation_duration` | Renamed. Was in **frames** (at 30 FPS), now in **seconds**. A value of `1800` frames = `60.0` seconds. |
| `scene.asset_path` | `environment.base_stage_asset_path` | Section renamed from `scene` to `environment`. |
| `sensor` | `sensor` | Completely restructured (refer below). |
| `character` | `character` | Completely restructured (refer below). |
| `robot` | `robot` | Completely restructured (refer below). |
| `replicator` | `replicator` | Completely restructured (refer below). |
| `response` | *(removed)* | Response section no longer exists. Use triggers instead. |
| `event` | *(removed)* | Event section no longer exists. Use triggers instead. |

**Example of top-level migration:**

```yaml
# OLD (0.x)
isaacsim.replicator.agent:
  version: 0.7.0
  global:
    seed: 123456789
    simulation_length: 1800

# NEW (1.x)
isaacsim.replicator.agent:
  version: 1.6.0
  seed: 123456789           # optional, auto-generated if omitted
  simulation_duration: 60.0  # 1800 frames / 30 FPS = 60 seconds
  environment:
    base_stage_asset_path: "Isaac/Environments/Simple_Warehouse/full_warehouse.usd"  # now required
```

### Environment (was `scene`)

The `scene` section has been renamed to `environment` and expanded.

```yaml
# OLD (0.x)
# scene.asset_path was defined in the config, OR fell back to settings

# NEW (1.x)
environment:
  base_stage_asset_path: "Isaac/Environments/Simple_Warehouse/full_warehouse.usd"
  prop_asset_paths: []  # optional: additional USD assets loaded as sublayers
```

Key differences:

- `base_stage_asset_path` is **required** (no more fallback to extension settings).
- Supports relative paths that resolve against the Isaac Sim asset root, full URLs, and absolute filesystem paths.
- New `prop_asset_paths` field for layering additional assets into the stage.

### Character Section

The character section now uses a **named groups** system with inline behavior definitions (routines), replacing the old flat structure with external command files.

```yaml
# OLD (0.x)
character:
  asset_path: ""                       # single path for all characters
  command_file: default_command.txt     # external text file for commands
  num: 8
  filters: []
  spawn_area: []
  navigation_area: []

# NEW (1.x)
character:
  root_prim_path: "/World/Characters"   # optional, defaults to /World/Characters
  motion_library_path: ""                # optional; 1.4.0+ moved this to character root (was per-group)
  groups:
    warehouse_workers:                   # named group
      num: 10
      asset_path: "Isaac/People/Characters/"
      spawn_areas: []                    # renamed from spawn_area
      semantic_labels: [["class", "character"]]
      routines:                          # replaces command_file
        - wander:
            weight: 1.0
            repeat: 1
            walk:
              speed_range: [0.8, 1.5]
              distance_range: [5.0, 10.0]
              navigation_areas: []       # renamed from navigation_area
            idle:
              - animation: idle
                weight: 1.0
                time_range: [2.0, 5.0]
      triggers: []                       # new: event-driven behavior interrupts
      colliders: null                    # new: optional collision shapes
```

Key differences:

- **Named groups**: Characters are now organized into named groups under `character.groups`, each with independent settings.
- **No more command files**: The `command_file` field and external `.txt` command files are gone. Behaviors are defined inline using `routines`.
- **Routines replace commands**: Each routine entry is a behavior type (`wander`, `patrol`, `stop`, `custom_behavior`) with inline parameters.
- `filters` field is removed.
- `spawn_area` renamed to `spawn_areas`.
- `navigation_area` is now per-behavior under `walk.navigation_areas`.
- New `semantic_labels`, `triggers`, and `colliders` fields on character groups. `motion_library_path` is also new but lives at the `character:` root (not inside a group) as of IRA 1.4.0; placing it inside a group now fails validation.

### Robot Section

Similar to characters, robots now use named groups with inline routines.

```yaml
# OLD (0.x)
robot:
  command_file: default_robot_command.txt
  nova_carter_num: 0
  iw_hub_num: 0
  write_data: false
  spawn_area: []
  navigation_area: []

# NEW (1.x)
robot:
  root_prim_path: "/World/Robots"
  groups:
    carters:
      num: 2
      config_file_path: "nova_carter.yaml"   # IAR robot config file
      spawn_areas: []
      agent_radius: null                      # optional NavMesh agent radius
      write_data: false
      camera_prim_paths: []                   # optional: specific cameras for data
      semantic_labels: [["class", "robot"]]
      routines:
        - wander:
            move:
              distance_range: [10.0, 15.0]
              navigation_areas: []
            idle:
              time_range: [2.0, 5.0]
      triggers: []
```

Key differences:

- `nova_carter_num` / `iw_hub_num` are gone. Use named groups with `num` and `config_file_path` pointing to the appropriate IAR config.
- `command_file` replaced by inline `routines` (same as characters).
- New `config_file_path` field references the robot’s Isaac Anim Robot (IAR) configuration.
- New `camera_prim_paths` for specifying which onboard cameras to use for data generation.
- `spawn_area` renamed to `spawn_areas`.

### Sensor Section

The sensor section has been redesigned to support named groups and pluggable placement strategies.

```yaml
# OLD (0.x)
sensor:
  camera_num: 4
  # OR
  camera_list: ["/World/Camera1", "/World/Camera2"]

# NEW (1.x)
sensor:
  root_prim_path: "/World/Cameras"
  groups:
    ceiling_cameras:
      num: 6
      aim_at_targets:           # placement strategy
        height_range: [7.0, 10.0]
        look_down_angle_range: [30.0, 45.0]
        focal_length_range: [10.0, 15.0]
        distance_range: [5.0, 10.0]
    coverage_cameras:
      num: -1                   # auto-calculate for maximum coverage
      maximum_coverage:
        target_coverage_ratio: 0.8
        height_range: [2.0, 5.0]
```

Key differences:

- `camera_num` / `camera_list` replaced by named groups under `sensor.groups`.
- Each group specifies a **placement strategy**: `aim_at_targets` or `maximum_coverage`.
- Camera randomization parameters (height, angle, focal length, distance) that were in extension settings are now in the config YAML per sensor group.
- `num: -1` with `maximum_coverage` triggers automatic camera count calculation.

### Replicator Section

The replicator section now supports **multiple concurrent writers** with per-writer timing control.

```yaml
# OLD (0.x)
replicator:
  writer: IRABasicWriter          # single writer, selected by name
  parameters:                     # flat parameter dict
    object_info_bounding_box_2d_tight: false
    object_info_bounding_box_2d_loose: false
    semantic_filter_predicate: "class:character|robot;id:*"
    rgb: true
    camera_params: true

# NEW (1.x)
replicator:
  hide_debug_visualization: true  # new: hides NavMesh/skeleton debug viz
  writers:
    IRABasicWriter:               # writer name is the dict key
      rgb: true
      camera_params: true
      object_info_bounding_box_2d_tight: true
      object_info_bounding_box_2d_loose: true
      semantic_filter_predicate: "class:character|robot;id:*"
      start_frame: 30             # new: per-writer frame control
      # OR use time-based:
      # start_time: 1.0
      # end_time: 50.0
      # sensor_prim_list: []      # new: optional per-writer sensor selection
```

Key differences:

- `writer` + `parameters` replaced by `writers` dict. The key is the writer name, and the value contains the parameters directly (no nesting under `parameters`).
- **Multiple writers**: You can define multiple writers in a single config (for example, `IRABasicWriter` + `CosmosIRAWriter`).
- Per-writer `start_frame` and `end_frame` or `start_time` and `end_time` for timing control.
- Per-writer `sensor_prim_list` for selecting specific cameras.
- Default `start_frame` is `30` (skips initial settling frames).
- New writers: `CosmosIRAWriter`, `SceneGraphWriter`, `CustomWriter`. The stock Replicator `BasicWriter` can be used via `CustomWriter` with `writer_name: "BasicWriter"`.
- `IRABasicWriter` defaults changed: `object_info_bounding_box_2d_tight`, `object_info_bounding_box_2d_loose`, and `object_info_bounding_box_3d` now default to `true`.

## Behavior System Architecture Changes

The actor behavior system has been fundamentally redesigned.

### Old System (0.x): Command Files + `omni.anim.people`

In 0.x, actor behavior was controlled by **external command files** (`.txt`):

- Characters were driven by `omni.anim.people` which read a text-based command file line-by-line.
- Robots were driven by `isaacsim.anim.robot` with a similar command file.
- A **Generate Random Commands** button in the UI created these command files based on randomization settings stored in the extension settings.
- Command transition maps (`.json`) controlled probabilistic transitions between commands.

### New System (1.x): Routine-Trigger Loop + `omni.anim.behavior`

In 1.x, actor behavior uses a **routine-trigger loop** backed by `omni.anim.behavior.core`:

1. **Routines**: A list of weighted behaviors defined in the YAML config. Actors repeatedly pick a behavior from their routine pool based on probability weights, using the actor’s individual seed.
2. **Triggers**: Event-driven or time-driven interrupts. When activated, the actor pauses its routine and executes the trigger’s behavior sequence. Higher-priority triggers can preempt running triggers.
3. **USD Schema**: After loading, each actor’s configuration is embedded in **USD API schemas** (`IRACharacterAPI` on SkelRoot for characters, `AnimRobotAPI` on robot root prims). Behaviors and triggers become individual USD prims referenced by the actor.

| Aspect | 0.x | 1.x |
| --- | --- | --- |
| Behavior source | External `.txt` command file | Inline YAML `routines` list |
| Randomization | UI button + extension settings | Per-behavior `weight`, `repeat`, range params in YAML |
| Transition logic | Transition map JSON file | Weighted random selection from routine pool |
| Interrupts | `response` + `incident` sections | `triggers` (time-based or event-based) |
| Animation backend | `omni.anim.people` and `omni.anim.graph` | `omni.anim.behavior.core` (v110+) |
| Determinism seed | Global seed | Per-actor seed (name + group + global seed hashed) |
| Stage representation | Runtime only | Persisted in USD prims and schemas |

### Available Behavior Types

**Character behaviors:**

- `wander` – random walk and idle cycles with configurable speed, distance, idle animations
- `patrol` – follow a path defined by 3D points or target prims
- `stop` – remain stationary for a configurable time

**Robot behaviors:**

- `wander` – random movement and idle with configurable distance and wait time
- `patrol` – follow a path defined by 3D points or target prims
- `halt` – stop for a configurable duration

**Trigger types (shared by characters and robots):**

- `event_trigger` – fires on a named event
- `time_trigger` – fires after a specified time (in seconds)
- `collision_trigger` – fires when a named collider on the actor begins or ends overlapping with another named collider

### Behavior Tree Groups (alternative to routines/triggers)

Starting in IRA 1.3.0 (characters) and 1.5.0 (robots), a group may opt out of the routine-trigger system by declaring a `behavior_tree` JSON asset and an optional `overrides` block at the group level. All behavior logic is then authored inside the referenced tree; `routines`, `triggers`, and `colliders` are not applied. Review the Configuration File Guide sections “Behavior Tree Character Group (Experimental)” and “Behavior Tree Robot Group (Experimental)” for the full schema and examples.

## Step-by-Step Migration Checklist

### Config File Migration

1. Change `version` to `1.x.x` (for example, `1.5.0`).
2. Move `global.seed` to root-level `seed`.
3. Convert `global.simulation_length` (frames) to `simulation_duration` (seconds) at root level.
   - Formula: `simulation_duration = simulation_length / 30.0`
4. Rename `scene.asset_path` to `environment.base_stage_asset_path` (this field is now **required**).
5. Restructure `character` into `character.groups.<group_name>` with `num`, `asset_path`, and inline `routines`.
6. Convert external command files (`.txt`) to inline `routines` entries. Map old commands to new behavior types:
   - GoTo commands -> `wander` behavior with `distance_range`
   - Idle commands -> `wander` behavior with `idle` list
   - Patrol-like sequences -> `patrol` behavior with `path_points` or `target_prims`
   - Review the [Configuration File Guide](Synthetic_Data_Generation.md) for full behavior type documentation.
7. Restructure `robot` into `robot.groups.<group_name>` with `num`, `config_file_path`, and inline `routines`.
   - Replace `nova_carter_num: N` with a group entry using `config_file_path: "nova_carter.yaml"`.
   - Replace `iw_hub_num: N` similarly with the appropriate IAR config.
8. Replace `sensor.camera_num` and `camera_list` with `sensor.groups.<group_name>` using a placement strategy (`aim_at_targets` or `maximum_coverage`).
9. Move camera randomization settings (height, angle, focal length, distance ranges) from extension settings into the sensor group config.
10. Replace `replicator.writer` + `replicator.parameters` with `replicator.writers.<WriterName>: { ... }`.
11. Remove `response`, `event`, and `incident` sections. Replace with `triggers` on individual character/robot groups.

### Quick Config Conversion Example

**Old (0.x):**

```yaml
isaacsim.replicator.agent:
  version: 0.7.0
  global:
    seed: 123456789
    simulation_length: 1800
  sensor:
    camera_num: 4
  character:
    asset_path: ""
    command_file: default_command.txt
    num: 8
  robot:
    command_file: default_robot_command.txt
    nova_carter_num: 2
    iw_hub_num: 0
    write_data: false
  replicator:
    writer: IRABasicWriter
    parameters:
      semantic_filter_predicate: "class:character|robot;id:*"
      rgb: true
      camera_params: true
```

**New (1.x):**

```yaml
isaacsim.replicator.agent:
  version: 1.6.0
  seed: 123456789
  simulation_duration: 60.0
  environment:
    base_stage_asset_path: "Isaac/Environments/Simple_Warehouse/full_warehouse.usd"
  sensor:
    groups:
      default_cameras:
        num: 4
        aim_at_targets:
          height_range: [2.0, 3.0]
          look_down_angle_range: [0.0, 60.0]
          focal_length_range: [13.0, 23.0]
          distance_range: [6.5, 14.0]
  character:
    groups:
      default_characters:
        num: 8
        asset_path: "Isaac/People/Characters/"
        routines:
          - wander:
              walk:
                speed_range: [1.0, 1.0]
                distance_range: [5.0, 15.0]
              idle:
                - animation: idle
                  time_range: [2.0, 5.0]
  robot:
    groups:
      nova_carters:
        num: 2
        config_file_path: "nova_carter.yaml"
        routines:
          - wander:
              move:
                distance_range: [10.0, 15.0]
              idle:
                time_range: [2.0, 5.0]
  replicator:
    writers:
      IRABasicWriter:
        semantic_filter_predicate: "class:character|robot;id:*"
        rgb: true
        camera_params: true
        start_frame: 30
```

---

<!-- page: migration_guides/isaac_sim_6_0/surface_gripper_bindings_import | Surface Gripper Bindings -->

# Surface Gripper Bindings

The compiled Surface Gripper binding module (`_surface_gripper`) moved from the `isaacsim.robot.surface_gripper` package root into the `bindings` subpackage. This matches the Isaac Sim packaging convention, where compiled pybind11 modules live under `<package>/bindings/`.

Scripts that import the binding through its old submodule path fail at import time:

```python
import isaacsim.robot.surface_gripper._surface_gripper
# ModuleNotFoundError: No module named 'isaacsim.robot.surface_gripper._surface_gripper'
```

The interface is otherwise unchanged. `acquire_surface_gripper_interface()`, `release_surface_gripper_interface()`, `GripperStatus`, and `SurfaceGripperInterface` behave exactly as before — only the import path changed. Update your imports as described below.

**Note**

The `bindings` relocation applies to every Isaac Sim extension with compiled pybind11 modules, not only Surface Gripper. For example, `import isaacsim.sensors.physics._sensor`, `import isaacsim.sensors.physx._range_sensor`, and `import isaacsim.core.simulation_manager._simulation_manager` fail the same way in 6.0, while the package-root re-export form (`from isaacsim.sensors.physics import _sensor`) keeps working. Apply the same import mapping shown below to any deep binding import in your project.

## Import mapping

The binding is available in two equivalent ways. Use the package-root re-export when you want the module as a namespace, and the direct `bindings` submodule import when you only need specific symbols.

| Old import (Isaac Sim 5.x and earlier) | New import (Isaac Sim 6.0 and later) |
| --- | --- |
| `import isaacsim.robot.surface_gripper._surface_gripper as sg` | `from isaacsim.robot.surface_gripper import _surface_gripper as sg` |
| `from isaacsim.robot.surface_gripper._surface_gripper import acquire_surface_gripper_interface, GripperStatus` | `from isaacsim.robot.surface_gripper.bindings._surface_gripper import acquire_surface_gripper_interface, GripperStatus` |

## Code examples

**Acquire the interface and query gripper status**

```python
# Old (Isaac Sim 5.x and earlier)
import isaacsim.robot.surface_gripper._surface_gripper as surface_gripper

gripper = surface_gripper.acquire_surface_gripper_interface()
status = gripper.get_gripper_status("/World/SurfaceGripper")
is_closed = status == surface_gripper.GripperStatus.Closed
```

```python
# New (Isaac Sim 6.0 and later)
from isaacsim.robot.surface_gripper import _surface_gripper as surface_gripper

gripper = surface_gripper.acquire_surface_gripper_interface()
status = gripper.get_gripper_status("/World/SurfaceGripper")
is_closed = status == surface_gripper.GripperStatus.Closed
```

**Import specific symbols**

```python
# Old (Isaac Sim 5.x and earlier)
from isaacsim.robot.surface_gripper._surface_gripper import (
    acquire_surface_gripper_interface,
    GripperStatus,
)
```

```python
# New (Isaac Sim 6.0 and later)
from isaacsim.robot.surface_gripper.bindings._surface_gripper import (
    acquire_surface_gripper_interface,
    GripperStatus,
)
```

## Deprecated `CreateSurfaceGripper` Command

The `CreateSurfaceGripper` Kit command is deprecated in Isaac Sim 6.0 and will be removed in a future release. It still works but logs a deprecation warning. Call `isaacsim.robot.surface_gripper.create_surface_gripper` instead. As with the old command, pass the *parent* prim path — the function creates a child prim named `SurfaceGripper` (`SurfaceGripper_01`, and so on, if the name is taken) and returns the created `Usd.Prim`.

```python
# Old (Isaac Sim 5.x and earlier) — deprecated in 6.0
import omni.kit.commands

result, prim = omni.kit.commands.execute(
    "CreateSurfaceGripper",
    prim_path="/World/Robot",
)
```

```python
# New (Isaac Sim 6.0 and later)
import omni.usd
from isaacsim.robot.surface_gripper import create_surface_gripper

stage = omni.usd.get_context().get_stage()
prim = create_surface_gripper(stage, "/World/Robot")
```
