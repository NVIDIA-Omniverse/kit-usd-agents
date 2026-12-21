# Release Notes

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Release Notes
- Known Issues
- Migration Guides
- Isaac Sim 6.3
- Migrate from ROS 2 Humble to Jazzy or Lyrical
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
- Replicator Agent (IRA)
- Surface Gripper Bindings

<!-- page: overview/release_notes | Release Notes -->

# Release Notes

## 6.3.0

### Release highlights

#### General

- Updated Kit SDK to 110.4.2 and `omni.physics` to 110.4.8.
- Added Ubuntu 26.04 support and updated the container base operating system to Ubuntu 26.04.
- Replaced the NVIDIA Isaac Sim Additional Software and Materials License with the [NVIDIA Isaac Sim Asset License](Licenses.md) for NVIDIA-provided assets. The Isaac Sim WebRTC Streaming Client is now governed by the NVIDIA Software License Agreement and the Product-Specific Terms for NVIDIA AI Products. See [NVIDIA Isaac Sim WebRTC Streaming Client License Agreement](Licenses.md).

#### PhysX and Newton

- Updated Newton to 1.9, Newton USD schemas to 0.9.0, MuJoCo Core and MuJoCo Warp to 4.1, and Warp to 1.20.1.
- Added UI controls for configuring the Vertex Block Descent (VBD), Material Point Method (MPM), and Kamino SCC solvers.
- Added Kamino closed-loop solver configuration, selectable dynamics, and a closed-loop robot example.
- Added Shift-drag picking and gizmos for translating and rotating Newton bodies and articulations in the viewport during playback.
- Updated Newton actuator stepping to reuse CUDA graphs for graph-compatible actuators and read articulation state without per-step array copies.
- Fixed Y-up scene coordinates, gravity, and pose writeback, including retaining simulated rigid-body poses when reset-on-stop is disabled.

#### Synthetic data generation

##### Perception data generation (Replicator)

- Updated the autonomous mobile robot and Cosmos warehouse examples to use Clearpath Dingo-D (DD100) and ZED X cameras.
- Updated NuRec workflows with guidance for inspecting PPISP sensor outputs and validating Gaussian reconstruction rendering, including with Motion BVH enabled.
- Added [Render Outputs](Sensors.md) to inspect sensor outputs in the viewport. Select a render product and one of its render variables from the camera menu or use the Python API.
- Added an example using Sensor Processing Graph (SPG) to capture a monochrome image and a color-coded semantic segmentation mask from the same camera.

##### Teleoperation synthetic data generation

- Added **Teleop Setup** checks for controllers, articulation structure, and arm and gripper attachment. The checks suggest fixes without modifying the stage.
- Added live inverse kinematics (IK) tracking diagnostics and reorganized controller, profile, and manual-control workflows.
- Updated teleoperation to Isaac Capture 1.7.135 with CloudXR 6.4.1.

#### Robots

##### URDF and MJCF importers

- Updated asset import, export, and transformation extensions to bundle their implementations while preserving public import paths.
- The URDF importer now preserves named child coordinate frames, accumulated transforms, and joint-level exclusions when merging fixed joints.
- Fixed geometry and downstream joint orientations when merging fixed joints with pitch near −π/2.
- Added optional mesh decimation to the URDF and MJCF importers.
- Added an option to generate thumbnails for imported USD assets in the background.
- For Python workflows without Kit, use `isaacsim-asset==7.0.0` or `isaacsim-asset-isolated==7.0.0`. NVIDIA will not publish `isaacsim-asset-isolated==6.3.0`.

##### Asset authoring

- Added a **Layer Stack** inspector and profile-guided **Save Review** with per-field layer destinations, comparisons between source and destination layers, and undo.
- Added optional SimReady validation of saved assets, with selectable profiles and configurable JSON reports.
- Added [Thumbnail Generator](Robot_Setup.md) for USD assets. Adjust the camera and lighting in **Thumbnail Studio**, reuse saved looks, or generate thumbnails in batches with Python.

##### System identification

- Redesigned [System Identification](Robot_Setup.md) to guide you through selecting a robot and parameters, loading motion data, solving, and reviewing results.
- Added checks before solving, a live cost chart, and the option to cancel a solve. You can validate the fitted parameters on held-out data and export the run report and configuration.

##### Robot policy inference

- The Franka cabinet example now defaults to CUDA in the Examples Browser and uses the same cabinet settings on PhysX and Newton.

#### Sensors

- Added the `IsaacExtractRaycastSensorPointCloud` OmniGraph node to extract organized point clouds from PhysX raycast sensors.
- PhysX raycast sensors now cast rays in parallel.
- Fixed RTX annotator image drawing with NumPy 2.4.
- Fixed IMU acceleration readings for sensors mounted away from the center of mass. Readings now include the centripetal and tangential acceleration of the sensor mount.
- Invalid RTX lidar returns now have zero coordinates in point clouds, preserving the size, shape, and point indices across frames.

#### Bridges

##### ROS 2

- Added ROS 2 Lyrical support, including native `rosidl::Buffer` support for publishing `Image` and `PointCloud2` messages.
- Added ROS Layer Setup and viewport stage-variable controls for enabling optional ROS graph layers with undo and redo.
- Added raw NV12, NV21, and NV24 color-image publishing through the ROS 2 Camera Helper and camera graph shortcut.
- Added configurable height and width for organized `PointCloud2` publishing on host and CUDA paths.
- Added a configurable simulation-time origin used consistently by simulation-time outputs, ROS clock publishing, and sensor-fed joint-state timestamps.
- Added **Manual** mode to `ROS2PublishTransformTree` for publishing transforms between explicitly named frames.
- Updated ROS 2 navigation tutorials to use the Clearpath Dingo-D (DD100) as the primary mobile robot instead of Nova Carter.

##### Isaac Sim ROS workspaces

- Added a ROS 2 Lyrical workspace with Python 3.12, cross-platform Pixi support, and Docker builds for Ubuntu 24.04 and 26.04.
- Added single-robot and multi-robot DD100 navigation examples with integrated Isaac Sim launches, maps, and RViz configurations.
- Added a rosidl buffer benchmark comparing CPU and CUDA image transport with Greenwave Monitor.
- Added `isaac_image_converter` to convert raw NV12, NV21, and NV24 images to RGB8 for RViz2 visualization.
- Added a ROS 2 Lyrical MoveIt example using the official `joint_state_topic_hardware_interface`.

#### Motion generation

- Added three controllers to `isaacsim.robot_motion.controllers` for differential inverse kinematics, operational space control, and joint impedance control.
- Added a Run Robot Policy OmniGraph node and authoring helper for deploying policies on existing robots and saving policy-enabled USD assets.
- Added a MicroDuck goal-navigation example with viewport goal selection, obstacle navigation, and fall recovery on Newton.
- Added deployment of exported LEAPP policies through `LeappController` and a robot specification generated from the exported policy description.
- Updated Franka policy bundles for PhysX and Newton and added optional SHA-256 integrity checks for ONNX policy artifacts.

#### SimReady asset catalog

- Updated the default and regional asset roots to the Isaac Sim 6.3 catalog, with versioned asset packages under `Isaac/SimReady`.
- Updated SimReady Asset Search to support natural-language searches across the 6.3 catalog, filtering by latest asset version, and viewing SimReady metadata directly in the Content Browser.
- Added the `isaacsim.asset.retrieve` Python API to download assets from SimReady Central and optionally generate optimized, validated copies directly from the Script Editor.

#### Compatibility and platform support

- Supported x86-64 operating systems are Ubuntu 24.04, Ubuntu 26.04, and Windows 11.
- Isaac Sim containers require a Linux host.
- Linux Arm64 builds are supported on NVIDIA DGX Spark with DGX OS 7.
- SimReady asset retrieval and optimization through `isaacsim.asset.retrieve` require x86-64. On Linux Arm64, download asset packages from SimReady Central and open them locally.

#### Breaking changes and deprecations

| Change | Action required | Changed or removed in |
| --- | --- | --- |
| Ubuntu 22.04 support ended. | Use Ubuntu 24.04 or 26.04. | 6.3.0 |
| The ROS 2 runtime, ROS 2 Control, and TF Viewer no longer include the Humble backend. | Move to Jazzy or Lyrical and rebuild any custom ROS 2 packages for the target distribution. | 6.3.0 |
| The dedicated Newton desktop and streaming applications were removed. | Select Newton in the standard Isaac Sim launcher. | 6.3.0 |
| SimReady Explorer, NVIDIA Assets, and the legacy Isaac Sim Assets browser integrations were removed. | Use the Content and Materials windows. | 6.3.0 |
| The `isaacsim.common` extension is deprecated. Its math, CUDA, frames, system, and interfaces packages, native libraries, and legacy profiling collector were removed. | Migrate calls to the removed APIs and logging configuration. Follow the migration guidance below for Carbonite logging and profiling and built-in exceptions. | 6.3.0 |
| System Identification reorganized its Python modules, removed the previous UI modules, and updated run reports to schema version 6. | Update imports and report parsers. Use `get_evaluator()` for optimizer evaluation and the guided workflow for interactive runs. | 6.3.0 |
| Isaac Capture replaced Isaac Teleop. The `isaacteleop` import alias is deprecated. | Import `isaaccapture` and start CloudXR with `python -m isaaccapture.cloudxr.service`. | 6.3.0 |
| Teleoperation profiles require `schema_version: 2`. Step-based controller timing APIs were removed. | Update profiles to schema version 2. Use `IKTiming` and specify controller settings in physical units. | 6.3.0 |
| Policy controllers share a `RobotSpec` and use the named base site in place of `RootState`. | Update custom policy bindings, controller signatures, and root-state observations and commands. | 6.3.0 |
| `ROS2PublishRawTransformTree` is deprecated. | Use `ROS2PublishTransformTree` with `mode` set to `Manual`. | Deprecated in 6.3.0. Removal date unspecified. |
| The `carter_stereo.py` and `carter_multiple_robot_navigation.py` examples were removed. | Use `dd100_stereo.py` and `dd100_navigation.py`, respectively. | 6.3.0 |

#### Known issues

See [Known Issues](Release_Notes.md).

### Migration

- **isaacsim.common** (6.2.0 -> 8.0.0) is deprecated and kept only for downstream code. No Isaac Sim extension or app depends on it, and no app loads it. An extension that pins `isaacsim.common` 7.x resolves to a native 7.x extension, not this compatibility version, and only if one is installed locally or available from an enabled registry; otherwise the dependent extension does not load.

  - Each of `isaacsim.common.logging`, `isaacsim.common.profiling.ovpc` and `isaacsim.common.exceptions` logs one warning the first time a process imports it:
    - `isaacsim.common.logging is deprecated and will be removed in a future release. Use carb.log_verbose, carb.log_info, carb.log_warn or carb.log_error instead.`
    - `isaacsim.common.profiling.ovpc is deprecated and will be removed in a future release. Use carb.profiler.profile(zone_name=...) instead.`
    - `isaacsim.common.exceptions is deprecated and will be removed in a future release. Use the built-in exception classes instead.`

    Test suites that fail on warnings fail until they migrate. To keep such a suite passing meanwhile, exclude the pattern `*isaacsim.common* is deprecated and will be removed in a future release*`, for example in the extension’s `[[test]] stdoutFailPatterns.exclude`.

  - Replace `Logger(channel).warning(message)` and the other `Logger` methods with `carb.log_verbose`, `carb.log_info`, `carb.log_warn` and `carb.log_error`. Replace `@ovpc.profile(name=...)` with `@carb.profiler.profile(zone_name=...)`. Derive exceptions from the built-in exception classes instead of `IsaacSimException`.

  - `Logger` records now go through Kit’s Carbonite logging with the logger’s channel as their source. Logging outside Kit is no longer supported. `Logger.is_enabled` and the records follow only the global `/log/level` setting; per-channel `/log/channels/<name>` thresholds no longer apply. `flush()` returns at once.

  - The logging configuration names (`configure_global`, `GlobalLoggingConfig`, `ChannelLoggingConfig`, `ChannelSettingBehavior`, `ConfigureResult`, `ElapsedTimeUnit` and `OutputStream`) can still be imported but raise `NotImplementedError` when used. Configure logging with Kit’s `/log/*` settings.

  - `isaacsim.common.profiling.ovpc` provides only `profile`, which returns the decorated function unchanged, and `InstrumentationMode`. The `ovperf_collector` module is removed.

  - The `isaacsim.common.math`, `cuda`, `frames`, `system` and `interfaces` packages, the other `isaacsim.common.exceptions` names, and the native libraries and plug-in are removed. Isaac Sim no longer installs the `isaacsim-common` wheel, its SDK or `ovperf-collector`.

### Kit SDK version

Kit SDK changed from `110.4.0` to `110.4.2`.

### Kit SDK dependency version changes

#### Removed

- omni.kit.browser.asset: 1.3.16
- omni.simready.explorer: 1.1.4

#### Changed

- isaacsim.app.compatibility_check: 1.1.6 -> 1.1.9
- isaacsim.exp.full: 6.2.0 -> 6.3.0
- isaacsim.replicator.caption.core: 0.7.15 -> 0.8.0
- omni.ai.langchain.core: 2.3.5 -> 2.3.10
- omni.anim.behavior.core: 110.4.0 -> 110.4.7
- omni.anim.behavior.tree: 110.4.0 -> 110.4.1
- omni.anim.behavior.ui: 110.4.0 -> 110.4.1
- omni.anim.navigation.core: 110.4.0 -> 110.4.4
- omni.anim.skelJoint: 110.4.0 -> 110.4.1
- omni.anim.timeline: 110.0.0 -> 110.0.1
- omni.asset_validator.core: 1.22.0 -> 1.24.1
- omni.asset_validator.ui: 1.22.0 -> 1.24.1
- omni.behavior.tree.core: 110.4.0 -> 110.4.1
- omni.behavior.tree.ui: 110.4.0 -> 110.4.2
- omni.cip.core: 2.1.6 -> 2.2.3
- omni.cip.deploy.ui: 1.3.1 -> 2.2.3
- omni.cip.mega: 2.1.5 -> 2.2.3
- omni.cip.mega.deploy.ui: 1.1.2 -> 2.2.3
- omni.cip.mega.mcp: 2.1.5 -> 2.2.3
- omni.cip.mega.mcp.pip_prebundle: 0.1.1 -> 2.2.3
- omni.cip.mega.occupancy_map_ui: 2.1.2 -> 2.2.3
- omni.cip.mega.scenario_payload_ui: 2.1.1 -> 2.2.3
- omni.cip.mega.ui: 2.1.5 -> 2.2.3
- omni.cip.mega.waypoints_ui: 2.1.5 -> 2.2.3
- omni.cip.pip: 2.1.3 -> 2.2.3
- omni.cip.ui: 2.1.2 -> 2.2.3
- omni.cip.waypoints: 2.1.5 -> 2.2.3
- omni.cip.workspace: 2.1.2 -> 2.2.3
- omni.cip.wrapp_ui: 2.1.1 -> 2.2.3
- omni.convexdecomposition: 110.4.4 -> 110.4.8
- omni.curve.manipulator: 110.0.0 -> 110.0.1
- omni.importer.onshape: 2.0.3 -> 2.0.5
- omni.kit.asset_converter: 6.1.0 -> 6.2.0
- omni.kit.converter.cad: 209.7.1 -> 209.11.0
- omni.kit.converter.common: 511.1.1 -> 512.0.1
- omni.kit.converter.dgn: 511.0.0 -> 511.2.1
- omni.kit.converter.dgn_core: 514.0.0 -> 515.2.1
- omni.kit.converter.gsplat: 0.1.26 -> 0.2.2
- omni.kit.converter.hoops: 510.6.0 -> 510.8.0
- omni.kit.converter.hoops_core: 512.2.1 -> 512.6.0
- omni.kit.converter.jt: 509.2.0 -> 509.3.0
- omni.kit.converter.jt_core: 511.1.1 -> 511.2.2
- omni.kit.livestream.webrtc: 10.7.3 -> 10.7.5
- omni.kit.pointclouds: 1.6.18 -> 1.6.19
- omni.kit.property.physics: 110.4.4 -> 110.4.8
- omni.kit.stagerecorder.bundle: 110.0.2 -> 110.0.3
- omni.kit.stagerecorder.core: 110.0.14 -> 110.0.16
- omni.kit.stagerecorder.ui: 110.0.2 -> 110.0.4
- omni.kit.tool.asset_exporter: 5.0.1 -> 5.0.2
- omni.kit.tool.asset_importer: 6.0.4 -> 6.1.0
- omni.kit.tool.measure: 200.1.5 -> 200.2.1
- omni.kit.waypoint.core: 1.6.10 -> 1.6.12
- omni.mega.schema: 2.1.0 -> 2.2.3
- omni.physics: 110.4.4 -> 110.4.8
- omni.physics.isaacsimready: 110.4.4 -> 110.4.8
- omni.physics.physx: 110.4.4 -> 110.4.8
- omni.physics.physx.ui: 110.4.4 -> 110.4.8
- omni.physics.stageupdate: 110.4.4 -> 110.4.8
- omni.physics.tensors: 110.4.4 -> 110.4.8
- omni.physics.ui: 110.4.4 -> 110.4.8
- omni.physx: 110.4.4 -> 110.4.8
- omni.physx.asset_validator: 110.4.4 -> 110.4.8
- omni.physx.bundle: 110.4.4 -> 110.4.8
- omni.physx.camera: 110.4.4 -> 110.4.8
- omni.physx.cct: 110.4.4 -> 110.4.8
- omni.physx.commands: 110.4.4 -> 110.4.8
- omni.physx.cooking: 110.4.4 -> 110.4.8
- omni.physx.demos: 110.4.4 -> 110.4.8
- omni.physx.fabric: 110.4.4 -> 110.4.8
- omni.physx.foundation: 110.4.4 -> 110.4.8
- omni.physx.gpu: 110.4.4 -> 110.4.8
- omni.physx.graph: 110.4.4 -> 110.4.8
- omni.physx.pvd: 110.4.4 -> 110.4.8
- omni.physx.supportui: 110.4.4 -> 110.4.8
- omni.physx.tensors: 110.4.4 -> 110.4.8
- omni.physx.tests: 110.4.4 -> 110.4.8
- omni.physx.tests.visual: 110.4.4 -> 110.4.8
- omni.physx.ui: 110.4.4 -> 110.4.8
- omni.physx.vehicle: 110.4.4 -> 110.4.8
- omni.replicator.core: 1.13.38 -> 1.13.43
- omni.replicator.nv: 1.1.7 -> 1.2.3
- omni.scene.optimizer.analysis: 110.3.1 -> 110.5.0
- omni.scene.optimizer.bundle: 110.3.1 -> 110.5.0
- omni.scene.optimizer.core: 110.3.1 -> 110.5.0
- omni.scene.optimizer.ui: 110.3.1 -> 110.5.0
- omni.scene.optimizer.validators: 110.3.1 -> 110.5.0
- omni.services.convert.asset: 510.1.0 -> 510.1.1
- omni.services.convert.cad: 508.1.1 -> 508.3.0
- omni.services.core: 1.12.0 -> 1.12.2
- omni.services.pip_archive: 0.18.15 -> 0.18.19
- omni.simready.content.browser: 0.3.10 -> 0.6.0
- omni.usd.fileformat.e57: 1.7.6 -> 1.7.7
- omni.usd.fileformat.pts: 110.0.4 -> 110.0.5
- omni.usd.metrics.assembler.physics: 110.4.4 -> 110.4.8
- omni.usd.schema.physx: 110.4.4 -> 110.4.8
- omni.usdex.libs: 3.0.0 -> 3.0.1
- omni.usdphysics: 110.4.4 -> 110.4.8
- omni.usdphysics.ui: 110.4.4 -> 110.4.8
- omni.warp.core: 1.17.0 -> 1.20.1
- omni.wrapp.package_explorer: 2.4.4 -> 2.4.5

### Extensions

#### Common changes

##### Assets and simulation

- The URDF importer and exporter, MJCF importer, asset importer utilities, and Asset Transformer now ship their implementations directly. Public imports stay the same. These extensions use `carb.log_*` with module names as sources and `carb.profiler.profile` for profiling. The previous per-channel logging thresholds no longer apply. Enable the Kit profiler before loading them to record profiling zones.
- The MJCF and URDF importers can generate thumbnails in the background and simplify meshes. Set the maximum mean error in millimeters to control mesh decimation.
- Thumbnail Generator and Thumbnail Studio open the guide for the installed Isaac Sim release.
- The benchmark `set_sync_mode` method and the SimulationApp `sync_loads` option now set `/omni.kit.plugin/syncUsdLoads`. Kit ignored the previous path.
- Simulation Manager, Newton, and the Newton property panel support the material point method (MPM) and vertex block descent (VBD) solvers.
- With Newton active, hold **Shift** and drag a rigid body in the viewport. Picking uses collision shapes, so visual meshes do not block selection. The grab line and markers match PhysX.
- Newton and its tensor API use observables for force reports.
- The experimental actuators and System Identification use Newton 1.9 command delays without triggering deprecation warnings.

##### Robotics and data collection

- The robot motion controllers, cuMotion, and experimental motion generation ship Python sources directly and run their API tests in Kit. These extensions and LEAPP Deploy log warnings with `carb.log_warn`. The calling module is the source, so overrides for the former extension channels no longer apply.
- The motion controller API, cuMotion, PINK, and the policy and motion examples accept an absent estimated state. Pass the state argument explicitly to `reset()` and `forward()`. Controllers still reject missing feedback when they require it.
- The controller API and Gain Tuner support bounded gain comparisons with shared controller adapters, raw samples, readback checks, and reproducible metrics.
- MobilityGen, its examples, and its interface support the Clearpath DD100 tutorial with the existing ZED X sensor rig.
- Both the experimental and legacy MobilityGen writers save semantic IDs and inverse depth as 16-bit PNGs with Pillow 13.

##### Menus and windows

- Open Asset Transformer, the manipulator and wheeled robot tools, and Robot Self Collision Detector directly from **Tools > Robotics**.
- Menu check marks now track window visibility in the heightmap importer, Examples browser, Robot Poser, Robot Assembler, Gain Tuner, Grasp Editor, Robot Description Editor, Camera Inspector, and Physics API Editor.

##### Packaging and tests

- The robot, robot motion, and virtual gantry extensions generate their own schemas during the extension build.
- Coverage runs no longer patch NumPy. Extensions that used `isaacsim.test.utils` only for that workaround have dropped the test dependency.
- The Linux ARM64 packages for 29 extensions now include third-party license notices. The HSB core and node packages include the notices on Linux, and the experimental RTX sensor extension includes them in its archives.

#### Shared changes by extension

- Importer options
  - **isaacsim.asset.importer.mjcf.ui** (1.4.7 -> 1.6.0)
  - **isaacsim.asset.importer.urdf.ui** (1.4.6 -> 1.6.0)
- License notices
  - **isaacsim.core.utils** (4.1.9 -> 4.1.10)
  - **isaacsim.examples.ipc** (1.0.4 -> 1.0.5)
  - **isaacsim.hsb.core** (1.2.0 -> 1.2.1)
  - **isaacsim.robot.wheeled_robots.nodes** (0.1.14 -> 0.1.15)
  - **isaacsim.sensors.physics** (1.1.10 -> 1.1.11)
  - **isaacsim.sensors.physx** (2.5.7 -> 2.5.8)
  - **isaacsim.sensors.rtx** (15.17.5 -> 15.17.6)
  - **isaacsim.util.debug_draw** (3.2.8 -> 3.2.9)
  - **isaacsim.zmq.core** (1.2.1 -> 1.2.2)
- MobilityGen
  - **isaacsim.replicator.experimental.mobility_gen** (0.5.0 -> 0.5.4)
  - **isaacsim.replicator.mobility_gen** (0.3.1 -> 0.3.4)
- Robotics menu
  - **isaacsim.robot.manipulators.ui** (2.2.2 -> 2.2.3)
  - **isaacsim.robot.wheeled_robots.ui** (2.3.5 -> 2.3.6)
  - **isaacsim.robot_setup.collision_detector** (0.2.3 -> 0.2.4)
- Schema generation
  - **isaacsim.robot_motion.schema** (0.2.2 -> 0.2.3)
  - **isaacsim.robot_setup.virtual_gantry_schema** (1.0.1 -> 1.0.2)
- Window visibility
  - **isaacsim.robot.poser.ui** (1.1.5 -> 1.1.6)
  - **isaacsim.robot_setup.grasp_editor** (2.3.5 -> 2.3.6)
  - **isaacsim.util.camera_inspector** (1.2.5 -> 1.2.6)
  - **isaacsim.util.physics** (1.2.5 -> 1.2.6)

#### Extension-specific changes

- **isaacsim.app.compatibility_check** (1.1.6 -> 1.1.9)

  - Changed
    - The compatibility checker recognizes Ubuntu 24.04 and 26.04.

- **isaacsim.app.setup** (1.12.0 -> 1.12.1)

  - Changed
    - Focus Content instead of the retired Isaac Sim Assets browser in the default docking layout.

- **isaacsim.asset.exporter.urdf** (2.2.10 -> 2.5.0)

  - Added
    - Allow variant selection from a configurable root prim while preserving the articulation root as the Python API fallback. The UI defaults its independent variant root to the stage default prim.
  - Changed
    - Speed up OBJ mesh export with batched NumPy formatting; depend on omni.kit.pip_archive for NumPy.
    - Add selectable URDF 1.0 compatibility output with capsule approximation and required effort and velocity placeholders.
    - Export to the URDF 1.2 standard.
    - Export native URDF 1.2 capsules and authored acceleration, deceleration, and jerk limits.
    - Retain RPY origins for broad compatibility with existing URDF consumers.
    - Omit unavailable effort and velocity limits as unbounded.
    - Respect current stage variants, load explicit or fallback payloads, and restore temporary selections and load rules.
  - Fixed
    - Resolve nested variant-set requests independently of request order, reject unresolved requests, and load selected payloads even when the selection already matches.
    - Orient reversed USD joint body relationships away from the articulation root before URDF export.
    - Keep geometry below nested rigid bodies and joints out of the parent URDF link.
    - Preserve rigid links connected through joint targets on non-rigid descendant frames.
    - Preserve colors and scalar properties connected through USD material-interface inputs.
    - Generate unique UDIM material variants when authored material names collide.

- **isaacsim.asset.exporter.urdf.ui** (1.0.6 -> 1.1.0)

  - Added
    - Add dropdowns for every root variant set, each defaulting to its current stage selection.
    - Add a **Variant Root Prim Path** option that defaults to the stage default prim independently of the articulation root.
  - Changed
    - Add a **Make URDF 1.0 Compatible** export option while keeping URDF 1.2 as the recommended default.
  - Fixed
    - Preserve selected variants when the root field reports the unchanged default root.
    - Refresh variant dropdowns when parent selections expose nested variant sets.
    - Compute PhysX mass properties after the selected variants are composed.

- **isaacsim.asset.gen.conveyor** (1.2.4 -> 1.2.6)

  - Fixed
    - Keep newly created conveyor bodies kinematic to prevent falling belts and support child triangle-mesh colliders.

- **isaacsim.asset.gen.omap** (2.3.5 -> 2.3.7)

  - Fixed
    - Make occupancy map API examples self-contained.

- **isaacsim.asset.gen.omap.ui** (2.6.5 -> 2.6.6)

  - Fixed
    - Remove the retired Isaac Sim Assets window from the occupancy-map layout.

- **isaacsim.asset.importer.heightmap** (2.4.0 -> 2.5.2)

  - Added
    - Import ROS occupancy-map YAML with automatic image loading, resolution, origin, and yaw through the panel and Python API.
    - Validate map metadata and report malformed YAML, unsupported modes, and missing images before generating terrain.
  - Changed
    - Speed up heightmap generation by building instancer positions and indices with NumPy.
  - Fixed
    - Provide an in-memory stage and a generated image for the heightmap API example.

- **isaacsim.asset.importer.mjcf** (3.13.0 -> 3.15.0)

  - Changed
    - Imported visual materials include OpenPBR shaders and use `color` and `ColorTexture` material inputs.

- **isaacsim.asset.importer.urdf** (3.11.12 -> 3.12.0)

  - Fixed
    - Preserve merged fixed-child links as named coordinate frames, including accumulated chain transforms, and honor joint-level `dont_collapse` exclusions while merging neighboring links. Merging now keeps the emptied child links and their fixed joints, so `merge_fixed_joints` output lists them.
    - Preserve geometry and downstream joint orientations when merging fixed joints with pitch near negative pi/2.
    - Use URDF USD Converter 0.4.0 and preserve parent-body inertia for KDL dummy-inertia links.

- **isaacsim.asset.importer.utils** (1.9.1 -> 1.10.2)

  - Fixed
    - Preserve MJCF actuator gains, force limits, and shared-joint drives during conversion.
    - Preserve D6 joint axes, local frames, limits, and passive dynamics.
    - Keep existing fixed anchors fixed when importing with `fix_base=True`.

- **isaacsim.asset.retrieve** (1.0.6)

  - New extension
  - Added
    - Retrieve assets from SimReady Central using the asynchronous SimReady Python API.
    - Derive and validate optimized copies with the installed profiles.
    - Package the client and isolated worker together in one extension.
  - Changed
    - Update the worker’s loop runner dependency to match Isaac Sim.
    - Stop locking `omni.usd.schema.physx` to an exact version in the worker app, so the worker uses the physics schema Isaac Sim ships instead of caching an older copy.
  - Fixed
    - Align the worker robot schema version lock with the bundled extension so application precaching succeeds.
    - Update the bundled Asset Retrieve worker lock for the repackaged Isaac Sim loop extension.
  - Security
    - Use the OpenCV rc4 compute prebundle in the asset retrieval worker.

- **isaacsim.asset.thumbnail** (0.1.3)

  - New extension
  - Added
    - Add opt-in phase diagnostics for background thumbnail workers.
    - Add RTX asset thumbnail rendering, background workers, reusable looks, and Python APIs for batch and importer workflows.
  - Fixed
    - Wait for the main viewport before thumbnail capture to avoid hangs with a cold shader cache.

- **isaacsim.asset.thumbnail.ui** (0.1.2)

  - New extension
  - Added
    - Add Thumbnail Generator with image previews and an interactive Thumbnail Studio with live image settings, camera and lighting edits, reusable looks, and stage restoration.
  - Fixed
    - Fix the Thumbnail Studio asset lights option having no effect when the host loaded the capture stub under a different path spelling, such as a Windows short temp path.

- **isaacsim.asset.transformer** (6.2.1 -> 6.3.1)

  - Removed
    - Remove the `isaacsim.common` dependency. `ValueEditError`, `EditConflictError` and `SaveConflictError` keep their names and their `ValueError` or `RuntimeError` base but no longer derive from `IsaacSimException`.
  - Fixed
    - `AuthoringBaseline.capture_live` captures the stage’s used layers and already loaded declared destinations instead of every loaded layer in the process.

- **isaacsim.asset.transformer.rules** (1.7.25 -> 1.9.3)

  - Added
    - Derive missing Newton and PhysX mimic follower limits and disable conflicting angular drives, including inactive variant payloads.
    - `DecimateMeshRule`: simplify meshes within a configurable maximum mean error in millimeters.
  - Changed
    - Check PhysX-to-MJC conversion warnings through Carbonite log records.
    - Share regex and applied API property matching with the Kit-independent asset authoring library, so profile-guided routing uses the same predicates as batch transformation.
  - Fixed
    - Resolve and collect `ovstorage://` asset dependencies without corrupting remote URLs.
    - Preserve schema removals and existing destination APIs when repeatedly routing schemas or whole prims.
    - Remove empty override scaffolding while preserving authored payload opinions and default prim anchors.
    - Registered API schemas route only their declared properties; namespace fallback remains for schemas without registry properties, so excluding PhysicsCollisionAPI no longer lets PhysicsMassAPI claim collision fields.
    - Cached output layers now refresh when Windows uses both short and long paths for the same file.

- **isaacsim.asset.transformer.ui** (1.1.5 -> 1.3.3)

  - Added
    - Add optional persisted-asset SimReady validation with profile selection and configurable JSON reports after reviewed saves.
    - Feature-agnostic Layer Stack inspector with source-aware inline edits, mapped move/copy, Clear Opinion and undo.
    - Interactive profile-guided Save review with per-field destinations, compatible bulk choices, source/destination comparisons and guarded partial-save recovery.
    - Host adapters for Nucleus persistence and Kit Save dispatch, including save confirmations before stage replacement or shutdown, over the Kit-independent authoring library.
    - Stage Save options for profile-driven or direct native File Save, with a conditional default save profile setting.
  - Changed
    - Use the renamed SimReady `Robot-Body` and `Robotics-Prop` profiles in save-validation tests.
    - Review data edits in a resizable prim tree with shared readable property labels, one Save to column and conditional Needs attention disclosure.
    - Preserve an unmatched field’s original layer across profile changes; new fields fall back to the profile base. Omit metadata-only and proven unchanged data while carrying metadata with changed attribute specs.
    - Keep layer selection and edits responsive through incremental row refresh and batched Save preparation.
    - Guard in-place Needs attention saves against storage revisions changed since review.
    - Close completed Save reviews after preserving Needs attention edits, including when the transaction has already written their source layer.
    - Hold stage replacement and shutdown until layered review and remaining native saves succeed; cancelling review or a failed save preserves the active stage.
    - Finish confirmed lifecycle saves without another Kit layer-save confirmation, and reuse the modal window between preparation and review.
    - Allow filtered-empty reviews to save retained edits on their authored layers and close after successful persistence.
    - Refresh Layer Stack details and selection when entering an editor from a different property.
    - Synchronize main-layer saves with Kit’s unsaved status while preserving pending edits in other asset layers.
  - Fixed
    - Retain nested inactive destinations resolved during Save Review when refreshing the live baseline.
    - Keep Review Save centered inside the application, including missing-profile and preparation-error states.
    - Keep the Needs attention filter visible below SimReady Validation in Review Save.
    - Open the report picker in the configured report folder and preserve that location when applying it.
    - Keep saved-asset validation running through Kit viewport relationship updates while cancelling on asset edits.

- **isaacsim.asset.validation** (2.3.0 -> 2.3.2)

  - Changed
    - Update the SimReady core and Isaac tier rules; require Asset Validator 1.23.0 or newer.
  - Fixed
    - Validate collisions on instanced rigid bodies and recognize adjacent links connected by standard USD joints.
    - Restore SimReady tier and authored sensor rules after Asset Validator initializes its registry without duplicating rules on extension reload.
    - Allow ordinary joint and actuator definitions under the RobotCore NoOverrides rule; authored attribute overrides still fail.

- **isaacsim.asset.validation.ui** (1.0.2 -> 1.2.1)

  - Added
    - Expose shared profile selection and isolated saved-asset validation with configurable automatic JSON reports.
    - Add attached profile search, live validation progress, status icons, and a dedicated result details panel.
    - Use shared Kit glyphs and native controls for profile search, browsing, status, and validation actions.
  - Changed
    - Resolve selector-based SimReady profiles, features, and capabilities with the tier contract resolver.
    - Offer the `Robot-Body` and `Robotics-Prop` profiles as Robot Assets and Props, and show the robotics profiles by default.
  - Fixed
    - Retain validation-worker process ownership until process-group cleanup completes.
    - Hide profile versions whose required contracts come from tiers that are not installed.
    - Scroll long optional-feature lists so they cannot push the results and details panels out of the window.
    - Label the validate button **Validate Props** for the `Robotics-Prop` profile.
    - Keep worker request and report files private, and validate owned process groups before bounded tree shutdown.
    - Fit the initial floating window inside the application and default to Robot Assets when available.
    - Refresh feature counts when switching profiles with no optional controls.
    - Dismiss the profile popup on outside clicks inside a modal Save review.

- **isaacsim.benchmark.services** (4.2.5 -> 4.4.7)

  - Added
    - `validation_report`: `finish_validation` and `run_validation` check each benchmark after measurement and write `validation.json`. Only the status scalars are uploaded as KPIs; arrays and images are artifacts.
    - `validation_capture`: paused end-state capture of robot endpoints, PhysX raycasts, camera RGB, depth, and instance coverage, and RTX lidar and radar scans pinned to the measurement end.
    - `validation_references`: hardware-agnostic comparison with the references that ship with the benchmarks (`standalone_examples/benchmarks/references/<benchmark>/<variant>/`), and calibration with per-metric limit floors and CPU-model and GPU-architecture groups. References are versioned with the scripts; to change them, regenerate and commit. A canonical variant fails without a matching reference; custom configurations report “configuration not referenced”.
    - `begin_validation` on the benchmark classes, and `validation_checks`, named canonical `variants`, `reference_parts`, and `render_sharing_split` in `data/benchmark_profiles.json`. `render_sharing_split` is the one documented exception to hardware-agnostic references: benchmark_camera keeps separate `alone` and `shared` goldens for camera 0, selected from the recorded per-product device masks, because the RTX Real-Time 2.0 radiance cache darkens indirect light for a render product that shares its GPU with another, until RTX fixes it.
    - `capture_images(..., reference_products=...)`: reference artifacts for a fixed subset of cameras; benchmark_camera keeps a golden image only for camera 0.
    - `tools/isaac/update_benchmark_references.py`: regenerates the references from CI pipelines or local runs and prints the changes and source runs.
    - `finish_loading` (sync and async): paused loading readiness followed by a fixed, verified warmup, so every machine starts measurement in the same simulation state. Writes a per-run loading audit and fails on loading errors or physics stepping while paused.
    - `fixed_step_start`: `initialize_simulation`, `play_fixed_updates`, and the start policy and verification helpers.
    - `data/benchmark_profiles.json`: per-benchmark `start_mode` and `warmup_updates`.
    - `workload_setup`: `viewport_products`, `set_articulation_defaults`, `read_graph_render_products`, `sequence_drive_graph`, and `prime_twist_command` setup helpers.
  - Changed
    - Loading readiness defers the renderer streaming drain to the boundary after the fixed warmup when no declared product renders while paused (only RTX lidar and radar), as it already did for tick-rate cameras. Such products render nothing at a held time, so their streaming could not drain while paused. Sets with a camera or viewport product keep the paused drain.
    - `data/benchmark_profiles.json`: canonical `default` variants for `benchmark_sim_stability_nova_carter`, `benchmark_workflow_manipulation_vision_cumotion`, `benchmark_workflow_sdg_cosmos_writer`, and `benchmark_workflow_sdg_physics_randomization`, matching their new CI benchmark tests.
    - `validation_report.RUNNER_FLAGS`: `--keep-data` (keeps a workflow benchmark’s written data) no longer makes a run non-canonical.
    - Loading readiness hides the viewport overlays that RTX draws into every render product (grid, selection outline, light and camera gizmos, physics colliders), as Replicator does for a capture, and records them in the loading audit (`viewport_overlays`). Render products and validation captures show only scene content; the camera and scene_loading golden images no longer contain the grid.
    - Timeline play, pause, and state queries use `isaacsim.core.experimental.utils.app` (new dependency) instead of `omni.timeline`; behavior is unchanged.
    - Standalone benchmarks start through `finish_loading`. Warmup that ran inside the measured phase now runs in loading, so benchmark-phase frame times drop (sharply for sensor benchmarks in short runs) and loading times rise; re-baseline KPI series.
    - Benchmarks require synchronous rendering and the fixed-timestep run loop at the measurement boundary. Renderer streaming still busy after the warmup finishes with the timeline paused and physics held.
    - `fully_load_stage` waits for USD loading to report idle instead of a frame-time heuristic.
  - Removed
    - `validation.Validator` and `validation.CoordinateValidator` (golden-image and historical-coordinate comparison), whose only user was the removed `benchmark_robots_nova_carter_ros2_validation.py` script. Benchmarks validate through `finish_validation` and the references that ship with them: robot end-state poses and joints, RTX lidar range statistics, and golden RGB only for the camera and scene-loading benchmarks.
    - The `benchmark_robots_nova_carter_ros2_async` and `benchmark_async_handshake_validation` tests and the `--async-render-handshake` benchmark option; async rendering during playback is unsupported.
  - Fixed
    - Loading readiness waits, up to 120 s or half its timeout, for the asynchronously initialized RTX renderer to attach and for the material library to finish its MDL cache, including when no render product is declared, then continues with a warning. This work no longer lands in the fixed warmup or in measurement.
    - The boundary streaming drain no longer fails after 300 s when no declared product renders while paused (tick-rate sensors only): it waits up to 10 s, then records the unsettled boundary with a warning.
    - Keep texture streaming active while rendered benchmarks wait for loading with physics paused.
    - `capture_point_clouds` no longer waits for a render on each paused update. RTX lidar products render no frame while time is held, so without another rendering product, such as a viewport, the capture hit Replicator’s 300 s render-wait limit and logged an error.
    - `validation_references`: artifact paths read from a validation report, and the reference and golden image paths a comparison opens, must resolve inside their run or reference directory; a `..` component, an absolute path, or a link that leads elsewhere is refused (`contained_path`). The reference update tool no longer copies files from outside a run into the repository.
    - `tools/isaac/update_benchmark_references.py` writes each reference through an exclusively created temporary file and removes it if the write fails.
    - Overview now says that earlier versions started measuring after a short, unverified warmup, or none.
    - `PhysicsFrametimeRecorder`: exclude physics steps buffered before a phase (such as warmup steps) from its first measured sample.

- **isaacsim.code_editor.python_server** (1.4.0 -> 1.4.2)

  - Fixed
    - Keep authenticated task-result polling responsive during blocking Kit updates. Scene operations continue to execute on the Kit thread.
    - Cancel asynchronous code when its execution timeout expires, as `asyncio.Task.cancel()` does, instead of letting it resume after the `TimeoutError` reply.
    - Store the `TimeoutError` result of a fire-and-forget request as soon as its timeout expires, even while the awaited operation is still pending.
    - Report `CancelledError` when other code cancels an operation that an async request awaits, instead of sending no reply or storing no result.
    - Allow several async requests to await the same pending future.

- **isaacsim.code_editor.python_server.ui** (0.1.1 -> 0.1.2)

  - Fixed
    - Fit the Python server indicator to the menu bar height.

- **isaacsim.core.cloner** (1.7.6 -> 1.7.8)

  - Fixed
    - Create source prims in the Cloner and GridCloner examples and clarify collision-filter scene prerequisites.

- **isaacsim.core.experimental.actuators** (0.2.1 -> 0.3.2)

  - Changed
    - Update real-model actuator fixtures for Newton 1.9’s target-index validation.
    - `ArticulationActuators`: replay graphable actuators with cached graphs to reduce per-step launch overhead.
    - Read articulation DOF state from the physics view in `step_actuators` to avoid per-step array copies.
  - Fixed
    - Use final Newton actuator controls, bias attributes, and effort-speed clamping while preserving Isaac Sim configuration fields.
    - Preserve configured delay capacity in USD-built actuator groups.
    - `add_actuator`: require exactly one target joint to prevent target loss during USD parsing.
    - Use drive and drive-state accessors in actuator authoring, parsing, and PID reset tests.

- **isaacsim.core.experimental.materials** (0.11.1 -> 0.11.3)

  - Changed
    - `RigidBodyMaterial.set_enabled_compliant_contacts` and `get_enabled_compliant_contacts` docstrings: document the spring mode switch (force-based vs acceleration-based gains) instead of enable/disable semantics, and note that compliant contacts are active only for a stiffness greater than 0.
  - Fixed
    - `OmniPbrMaterial` and `OmniGlassMaterial` tests: wait for the core MDL search paths to reach the asset resolver before checking the resolved MDL path, which is empty for a few frames after a cold start.

- **isaacsim.core.experimental.primdata** (0.3.6 -> 0.4.4)

  - Added
    - PhysX rigid body views expose the engine’s centre of mass in the body frame, including one computed from collision geometry.
  - Fixed
    - Crash after a structural USD edit during play, such as a deleted prim or a new sublayer, invalidated the reader’s tensor views.
    - Views of an invalidated simulation view no longer call the tensor API on every read. They keep their last values, and the reader warns once to restart the simulation or create the views again.
    - A view created under an existing ID replaces that view instead of inheriting its fields.
    - The C++ test suite no longer fails on the out-of-memory error that the unbacked-buffer test triggers on purpose.
    - Skip rigid-body and articulation field callbacks when a field’s buffer could not be allocated (for example on a machine without a usable CUDA device) instead of dereferencing a null pointer. Affected host reads now return null.
    - Articulation views expose `dof_efforts` on Newton as the projected joint forces, as on PhysX.

- **isaacsim.core.experimental.prims** (1.12.1 -> 1.14.4)

  - Added
    - `IRigidBodyDataView::getCenterOfMassPositionsHost` and its Python binding.
  - Changed
    - `IPrimDataReader`: creating a view under an existing ID replaces that view.
    - `Articulation` and `RigidPrim` getters read USD API schemas without applying them, returning USD defaults when a schema is absent.
  - Fixed
    - Read and write live Newton world poses in `XformPrim` when Fabric Scene Delegate is enabled. Preserve authored USD poses when resetting transform ops.
    - Dropped prim wrappers are garbage collected and no longer handle physics events after release
    - Report projected joint forces and DOF metadata consistently in Newton C++ articulation data views.
    - Report every joint axis and retain valid USD joint paths before and during simulation.
    - Exclude unsupported Kamino cases before creating Franka metadata subtests to avoid false CI failure reports.
    - Document Kamino support for Newton joint friction.

- **isaacsim.core.experimental.utils** (0.23.3 -> 0.25.0)

  - Added
    - `prim.get_api`: get an already applied API schema instance without applying it.
    - Add `rotation_vector_to_matrix`, `rotation_between_vectors`, and `rotation_matrix_distance` with single and batched CPU/CUDA support.
  - Fixed
    - `quaternion_to_rotation_matrix`: return identity for a zero quaternion instead of dividing by zero.

- **isaacsim.core.nodes** (5.10.15 -> 5.13.3)

  - Added
    - Added `IsaacConvertRGBAToYUV` and render-product annotators for limited-range BT.601 NV12, NV21, and NV24. NV12 and NV21 require even dimensions. NV24 preserves full-resolution chroma and accepts odd dimensions.
    - `IsaacComputeTransformTree`: optional `parentFrameName` and `childFrameNames` inputs replace the published name of the parent frame and of individual target prims.
    - `IsaacArticulationController`: optional per-joint scale, offset, and limits for position, velocity, and effort commands.
    - `IsaacReadSimulationTime` and `IsaacReadSimulationTimeAnnotator` add the simulation time origin set through `SimulationManager.set_simulation_time_origin` to their `simulationTime` output.
  - Changed
    - `DistanceToImagePlaneSDIsaacPassthroughImagePtr`: hide the internal pointer annotator from `get_registered_annotators()`; writers still use it by name.
  - Fixed
    - The RGB camera annotator skips empty frames during viewport startup. NV12, NV21, and NV24 conversion now checks its own CUDA launch and waits for it to finish before releasing the render texture.
    - Fixed documentation which claimed that Articulation nodes used SI units, when they actually use stage units.
    - Color and depth image annotators now honor the simulation gate when playback pauses or skips frames.

- **isaacsim.core.simulation_manager** (1.17.4 -> 1.21.2)

  - Added
    - Add explicit PADMM/SCC dynamics selection to `NewtonKaminoScene` and `switch_newton_solver`.
    - Add a configurable simulation time origin through `set_simulation_time_origin` and `get_simulation_time_origin` (`ISimulationManager` 2.1), and the global `exts."isaacsim.core.simulation_manager".simulation_time_origin` Carb setting.
    - Set the origin in the range `[0, 2^31)` while stopped. It persists across stops and stage changes. Internal clocks stay zero-based.
    - Add NewtonKaminoScene for Kamino scene configuration and scene-object resolution.
  - Changed
    - Newton solvers use `newton:timeStepsPerSecond` to determine the time step.
  - Fixed
    - Complete scene-wrapper and simulation-manager API documentation and refresh settings defaults.
    - Reconcile derived SCC scene APIs and their bases on solver and physics engine changes, including SCC-only stages switching to PADMM.
    - Reject invalid solver/dynamics combinations before editing the scene.
    - Release stage update callbacks and physics event subscriptions before Kit unloads their plugins during graceful shutdown.
    - `SimulationManager.register_callback`: bound-method callbacks no longer keep their owner alive, so dropped prim wrappers are garbage collected and stop receiving physics events
    - Stop and commit a playing or paused timeline before switching physics engines; invalid engine requests preserve playback.
    - Stop playback on viewport backend activation changes through the simulation registry callback, and log engine transitions.
    - Preserve playback when an unselected backend is registered and left inactive.
    - Reconcile Newton scene solver APIs without importing the physics runtime.

- **isaacsim.core.telemetry** (2.0.3 -> 2.0.4)

  - Fixed
    - Keep telemetry name conversion linear for long uppercase names.

- **isaacsim.examples.browser** (0.3.4 -> 0.3.6)

  - Fixed
    - Release the Robotics Examples show-window callback on shutdown, while Python is still running. A callback left in `omni.ui.Workspace` makes a graceful shutdown (`fast_shutdown=False`) abort with `Fatal Python error: gilstate_tss_set` at process exit.

- **isaacsim.examples.interactive** (4.16.8 -> 4.16.10)

  - Changed
    - Use the Clearpath DD100 and named front wheel joints in Getting Started Part II.
  - Fixed
    - Share each RoboParty robot’s RobotSpec between its controller and states.

- **isaacsim.examples.ui** (1.2.3 -> 1.2.4)

  - Fixed
    - Correct the documented GUI Templates menu path to Window > Browsers.

- **isaacsim.gui.components** (1.8.9 -> 1.9.0)

  - Added
    - Allow menu helpers to show a check mark based on window visibility.

- **isaacsim.gui.content_browser** (0.5.1 -> 0.5.2)

  - Fixed
    - Restore the Isaac Sim collection when the Content Browser is rebuilt after startup.

- **isaacsim.gui.menu** (2.10.12 -> 2.14.2)

  - Added
    - Group the Motion Generation Controller preset with the other OmniGraph Controllers.
    - Add compact Play Controls when Replicator is enabled, backed by Kit actions.
    - Allow asynchronous post-save completion work before continuing reviewed stage transitions.
    - Added a lifecycle-managed Save handler shared by File Save, Ctrl+S, and Kit’s save confirmations before stage replacement or shutdown, with native fallback and independent Save As/options actions.
    - Complete an already-reviewed lifecycle save through Kit’s layer-save API without prompting for confirmation again.
  - Changed
    - Replace the Nova Carter Create action with the Clearpath DD100 sensor-equipped robot.
    - Group example windows in Browsers and flatten Robotics tool sections.
  - Fixed
    - Show the documentation URL in a warning when a Linux Help link cannot find xdg-open.
    - Keep the Visual Scripting layout entry from matching graph editor submenus when the layout action is unavailable.
    - Show ROS Layer Setup in the Robotics tools menu when its extension is enabled.
    - Keep menu widths stable after refresh and window checks synchronized.
    - Use native Kit menu titles and consistent separator spacing.
    - File menu: replace its items on every stage close instead of re-adding them, so repeated stage creation no longer slows down.

- **isaacsim.gui.stage_variables** (1.1.2)

  - New extension
  - Added
    - Add ROS Layer Setup to configure an existing graph layer as an optional ROS stage feature with undo and redo.
    - Curated boolean stage-variable toggles beside the viewport’s physics selector, with Python registration and undoable root-layer edits.
    - Discover registered variables used in expressions, including undefined variables guarded by `defined()`.
  - Fixed
    - Avoid rescanning layers for stage variables when physics updates numeric attribute values.
    - Normalize expected paths in stage-variable tests on Windows and release command-history stage references before deleting temporary USD files.
    - Hide stage-variable controls while the viewport stage has no root layer during stage replacement.
    - Use shared timeline utilities to require stopped simulation for stage-variable edits and prepare graphs before USD recomposition.
    - Isolate the temporary USD recomposition repair, covering mixed defaults, undo/redo, and same-count sublayer replacements.
    - Refresh available controls after payload loading/unloading and layer muting changes.

- **isaacsim.hsb.nodes** (1.1.0 -> 1.1.2)

  - Fixed
    - `HSBCameraHelper`: detach Replicator writers when the node or its graph is removed during playback.

- **isaacsim.physics.newton** (1.1.1 -> 2.1.5)

  - Added
    - Allow MPM scene to be authored on a prim on an existing path but not defined.
    - Add optional Kamino dynamics selection to the re-exported `switch_newton_solver` API.
    - Cover Kamino SCC schema import, PGS/APGD loop stepping, contact forces, tensor edits, reset, and CUDA graph replay.
    - Extend the closed-loop DR Legs example and tutorial with selectable PADMM/SCC dynamics and a dedicated SCC validation target.
    - Enable incoming joint-force observables on first query through `NewtonStage.ensure_joint_force_output()`.
    - `NewtonPhysicsInterface.subscribe_pre_solver_events()` supports contact edits before every solver substep, including CUDA graph replay.
    - `acquire_interaction()` exposes the Newton interaction provider shared by physics callbacks and viewport tools.
    - Add Kamino solver selection, USD configuration, reset handling, and contact-force export.
    - Export Kamino tree joint wrenches and accelerations, preserve tensor joint coordinates, and rebuild changed constraint layouts.
    - Translate SDK gain changes into Kamino actuation modes.
  - Changed
    - Adapt Kamino mimic validation and VBD/hydroelastic configuration to Newton 1.9.
    - Enable Kamino FK only for closed-loop models, allowing general D6 joints in tree-only models.
    - Retain on-demand joint-force output across stage reinitialization while preserving existing observable buffers.
    - Update Newton solver configs to match USD/Newton default
    - Isolate picking, collision filtering, and feedback from `NewtonStage`; allocate picking resources on first use and recapture the physics graph.
    - Isolate solver lifecycle and contact handling in adapters; tensor views call adapters directly for synchronization.
  - Removed
    - Remove obsolete `HydroelasticConfig.margin_contact_area`.
    - Remove `VBDSolverConfig.rigid_avbd_beta`, `rigid_avbd_linear_beta`, `rigid_avbd_angular_beta`, `rigid_contact_hard`, `rigid_contact_k_start`, and `rigid_compliant_alm`.
  - Fixed
    - Preserve stopped poses for referenced rigid bodies that need a new matrix transform op.
    - Preserve Newton Stop poses for static transform stacks so saved stages reopen at the simulated pose.
    - Limit Newton timeline subscriptions to attached stages, preventing stale-pose warnings when another engine is active.
    - Complete solver-adapter API documentation and preserve compatibility reexports during lint cleanup.
    - Warn instead of logging an error when the scene has no rigid bodies or particles. Scenes that contain simulation objects but invalid constraints still report an error.
    - Enable runtime control changes for initially inactive MuJoCo drive inputs without changing existing drive behavior.
    - Preserve ball-joint PD torque limits and intentionally disabled inputs during drive reservation.
    - Preserve stage coordinates when importing Y-up scenes, preventing rotated Fabric poses and inconsistent gravity and USD writeback.
    - Keep pre-play and live closed-loop metadata paired by imported tree topology.
    - Use the public picking feedback and force APIs while preserving collision filtering and CUDA graph replay.
    - Account for mass, impedance, and friction-cone scaling when checking contact material callbacks.
    - Cancel API-driven picks on pause, stop, and model replacement independently of viewport gestures.
    - Exclude loop-closing joints from pre-play and legacy tensor articulation metadata.
    - Log solver initialization warnings at warning severity while preserving construction errors.
    - Keep Newton inactive when automatic startup selection is disabled, allowing the default application to load Newton with PhysX selected.
    - Use the physics registry directly for startup selection and shutdown fallback instead of calling SimulationManager.
    - Preserve the selected engine when unloading inactive Newton and stop the timeline before unloading active Newton.
    - Preserve playback when loading Newton; skip automatic selection while playing or paused.
    - Handle failed registration without changing engines.
    - Preserve queued external forces during Kamino state synchronization and constraint-layout rebuilds.
    - Keep independent tree articulation setters and dynamics available alongside closed-loop mechanisms.
    - Preserve Kamino simulated poses in USD when reset-on-stop is disabled.
    - Allow tensor gain updates to activate initially passive MuJoCo joints without rebuilding the solver.

- **isaacsim.physics.newton.tensors** (0.8.1 -> 0.9.6)

  - Added
    - Support Kamino tensor state setters and propagate body inertial property changes to the solver.
    - Run existing tensor suites with Kamino across CPU and GPU device combinations, including CPU actuation.
  - Changed
    - Check disabled contact-force outputs through Newton 1.9 solver observables.
    - Call solver adapters directly for tensor synchronization, sharing graph invalidation and solver-reference updates.
  - Fixed
    - Enable incoming joint wrench and projected DOF force queries on first use, including previously created tensor views.
    - Expose unique multi-axis DOF paths and correct linear/angular axis metadata.
    - Exclude loop-closing joints from articulation degrees of freedom, links, and body classification.
    - Report failed solver property notifications through tensor setters instead of returning success.
    - Apply runtime gravity and inertia changes to solver dynamics without replacing shared buffers.
    - Exclude fixed-root Jacobian rows and scope closed-loop restrictions to the queried articulations.

- **isaacsim.physics.newton.ui** (1.7.0 -> 1.11.3)

  - Added
    - Expose SCC scene properties through a dedicated Kamino SCC authoring entry with undoable dynamics selection.
    - Translate and rotate Newton bodies during playback with viewport gizmos; selected articulation links move the whole robot.
    - Resolve articulation targets by their registered labels, including container and fixed-joint roots.
    - Add Kamino to solver selection and synchronize scene schema application with solver selection.
  - Changed
    - Route viewport interaction through the shared Newton interaction provider instead of the simulation stage.
  - Fixed
    - Support Newton schemas 0.9 actuator authoring and exclude abstract schema bases from widgets and capabilities.
    - Complete UI command documentation, publish manipulator settings, and align tests with standard application arguments.
    - Validate actuator targets and drive, delay, and clamping settings before creation to prevent missing-drive initialization errors.
    - Remove derived schema providers with their base API through both Newton property-panel removal paths.
    - Reject invalid dynamics selections without changing scene opinions.
    - Label rows distinctly when a schema section has properties with the same name, such as the Newton and MuJoCo armature and damping in the MuJoCo Joint section.
    - Show Newton and MuJoCo schema sections without writing display names to the stage.
    - Keep later edits to the physics scene and its children when a solver switch is undone.
    - Remove `mjc:option:times` from UI newton, so mjc always uses `newton:timeStepsPerSecond`
    - End active drags when interaction is disabled, the backend changes, or the simulation cancels the input session.
    - Undo solver dropdown token and schema changes together, including after closing the widget.

- **isaacsim.pip.newton** (0.12.1 -> 0.14.2)

  - Changed
    - Bundle Newton 1.9.0, Newton USD schemas 0.9.0, MuJoCo Core and MuJoCo Warp 4.1.0, MuJoCo USD Converter 0.11.0, and `websockets` 17.4. Use `omni.warp.core` 1.20.1.

- **isaacsim.replicator.behavior** (1.6.2 -> 1.6.5)

  - Added
    - Accept an optional seed in randomizer `set_rng` methods for reproducible injected generators.
  - Fixed
    - Clamp `TextureRandomizer` `projectUvwProbability` to [0, 1] so out-of-range values no longer raise during randomization.
    - Location, rotation, and look-at behaviors now transform descendants of referenced assets without USD `AddXformOp` coding errors.

- **isaacsim.replicator.episode_recorder** (0.1.6 -> 0.2.0)

  - Added
    - Add lightweight live recording-status summaries for contributed input tracks.
  - Changed
    - **Breaking:** Require positive integer sampling decimation; booleans, floats such as `2.0`, and nonfinite values are rejected before recording.
    - Subscribe to sampling callbacks only during active capture, releasing them between episodes and while paused.
  - Fixed
    - Snapshot validated sampling settings so caller mutations cannot alter capture cadence or contradict the manifest.
    - Release replay bindings and restore the stage edit target when episode preparation fails.

- **isaacsim.replicator.episode_recorder.ui** (0.1.5 -> 0.2.0)

  - Added
    - Show recorded channels, live input availability, frame counts, and the full output path.
  - Changed
    - Use shared Isaac Sim controls, clearer recording actions, and a separate Advanced section for backend settings.
    - Separate recording and replay resource ownership from widget rendering, including cancellation and stale-event handling.
  - Fixed
    - Count episodes from recorder events and ignore updates that arrive after the window is destroyed; log, rather than swallow, replay and recorder cleanup failures.
    - Dispatch recorder lifecycle updates to the UI loop even when events arrive from worker threads.

- **isaacsim.replicator.examples** (1.12.4 -> 1.12.7)

  - Changed
    - Use Clearpath Dingo-D (DD100) and its ZED X left camera in the Cosmos warehouse example and tutorial.
    - Regenerate the Cosmos warehouse RGB and depth golden images for DD100.
    - Use Clearpath Dingo-D (DD100) navigation and ZED X stereo cameras in the AMR synthetic data example.
    - Regenerate the AMR navigation stereo golden images for DD100.
  - Fixed
    - Use canonical `/Isaac` sky and material paths in Replicator example tests.

- **isaacsim.replicator.mobility_gen.examples** (0.4.1 -> 0.4.3)

  - Fixed
    - Attach the H1 stereo camera to the torso when the robot’s D435 mount is parented there.
    - Disable bundled ROS drive control in both DD100 builders while keeping sensors enabled.

- **isaacsim.replicator.mobility_gen.ui** (0.4.8 -> 0.5.3)

  - Added
    - **Use Current Stage**, an editable output directory, occupancy map preview before a build, and build progress reporting.
  - Changed
    - Reduced frame-time spikes when updating the live occupancy map preview.
    - The `MobilityGen` and `MobilityGen - Occupancy Map` windows are now one window with **Setup**, **Occupancy Map**, and **Record** tabs, docked next to Property and reopened from *Tools > Robotics > MobilityGen*.
  - Fixed
    - Editing **Output Directory** after a build now redirects the next recording, instead of writing to the directory the build started with.
    - Only a stage copy this session made counts as a stage cache, so a stage the user keeps under the system temp directory can be built from.

- **isaacsim.replicator.nurec_utils** (0.1.3 -> 0.1.4)

  - Fixed
    - Default SPG render config now enables accumulated depth through `/rtx/rtpt/gaussian/accumulatedDepth/enabled`.

- **isaacsim.replicator.synthetic_recorder** (2.4.7 -> 2.4.9)

  - Fixed
    - Save recorder configurations in the user data directory when the installation is read-only.
    - Use the canonical `/Isaac/People` Worker asset in recorder output tests.

- **isaacsim.replicator.teleop** (0.5.0 -> 0.7.2)

  - Added
    - Add read-only stage assessment and stale-result tracking.
    - Add typed scripted reports and a shared interactive runtime with transactional profile configuration.
    - Support controller-local position offsets and record resolved world input poses with validity and frame provenance.
    - Add arm and gripper inspection, definition derivation, repair overlays, and readiness checks for scripted setup and future wizard workflows.
    - Add scripted arm control, integrated grippers, workspace diagnostics, and grasp verification, with UR3e, Franka, iiwa, and Gen3 definitions.
    - Support custom hardware registries with persistent search paths and stage construction from profiles.
    - Add controller meshes from installed Kit assets and mobile-base capability checks.
  - Changed
    - Isaac Capture 1.7.135 includes CloudXR 6.4.1. Use the Isaac Capture 1.7 web client.
    - Import from `isaaccapture` instead of the deprecated `isaacteleop` alias, and start CloudXR with `python -m isaaccapture.cloudxr.service`.
    - Apply input before physics steps and express IK filtering, target rates, PINK response, locomotion, and replay timing in physical units.
    - Validate profiles before loading and atomic saving; check only enabled controllers and cues, with tutorial TCP cues enabled.
    - Use consistent stage-check terminology and preserve original input-mesh materials.
    - Retain controller configuration after disconnect; separate marker visibility from tracking and create marker axes without remote assets.
    - Reject unsupported explicit Velocity locomotion requests and invalidate workspace diagnostics when the arm base moves or rotates.
  - Removed
    - **Breaking:** Remove step-based timing APIs: `RobotIKController.set_vr_target_filter`, `set_max_joint_step`, `set_pink_task_gain` / `get_pink_task_gain`; the `vr_target_filter` and `max_joint_step_rad` solver arguments and properties; and `LocomotionController.linear_step` / `angular_step`, `set_linear_step` / `set_angular_step`, `DEFAULT_LINEAR_STEP` / `DEFAULT_ANGULAR_STEP`. Use `IKTiming` and the physical-unit setters.
    - **Breaking:** Reject profiles without `schema_version: 2` or with legacy step-based settings. See the Overview for replacement names, units, and defaults.
  - Fixed
    - Restore omitted controller defaults and failed profile changes; support configuration before a stage opens.
    - Resolve assembled-robot ownership and repeated joint names consistently; group equivalent roots in structural checks and isolate live binding failures.
    - Retain controller lifecycle observers across stage replacement, activate late input, and prepare generated locomotion origins before profile binding.
    - Correct IK Jacobian frames, nonlinear iteration, rotation errors, target filtering, velocity feedforward, and live solver tuning.
    - Drive free articulation roots with root velocities while preserving gravity and tilt during planar locomotion.
    - Invalidate stale stage findings and restore failed profile applications without removing user content.
    - Keep inspection read-only and validate finite controller settings consistently.
    - Preserve explicit IK disable across Play and stop floating tracking without commanding a new pose.
    - Preserve both USD joint frames in PINK exports; reject unsupported joints on the EE chain and ambiguous IK names.
    - `setup_floating_gripper_controllers_async`: release the markers, manager subscriptions, and controllers it created when setup fails.
    - Normalize Windows separators when resolving asset-root fragments.
    - Stop scripted base velocity on cancellation or errors.
    - Hold the other arm during bimanual probes and resolve local arm assets without requiring an asset server.
    - Require position and yaw convergence for base moves; restrict profile cleanup to an exclusively owned root on its original stage.
    - Prevent transform feedback when selecting the generated XR anchor as a custom tracking source.
    - Export floating-root PINK articulations from the correct robot subtree.

- **isaacsim.replicator.teleop.ui** (0.4.5 -> 0.6.1)

  - Added
    - Add independent, read-only Teleop Setup checks for controllers, articulation structure, and arm/gripper attachment.
    - Document each stage check with sample paths, expected findings, and native UI screenshots.
    - Show live IK tracking diagnostics with measured evidence.
  - Changed
    - Use native Teleop controls, clear target labels and tooltips, sentence-case actions, and reset-to-default indicators in stage checks.
    - Explain checked connections, equivalent root annotations, and actionable failures in the window and terminal; retain loaded paths and invalidate stale findings.
    - Use schema 2 profiles with physical-unit controller settings and tutorial TCP cues in Teleop.
    - Share manual controller offset controls and preserve original input-mesh materials.
    - Reorganize Session and Controllers into persistent workflow navigation with compact settings and per-side controller configuration.
    - Simplify connection, Manual Control, profile management, tracking-space, and visual-cue controls; add controller-mesh visibility and default-value indicators.
    - Preserve inactive profile configuration across stage replacement and require validation before reuse.
    - Suspend hidden IK diagnostics and skip unchanged status updates.
  - Removed
    - Remove obsolete reachability callbacks and marker-button handlers; TeleopWindow reads per-arm diagnostics directly.
  - Fixed
    - Keep stage replacement, profile loading, manual input, and workspace locomotion consistent across the shared session.
    - Show side-specific grasp failures and keep stage checks independent of Teleop input-session resources.
    - Restore default hand-marker drop lines from older profiles with enabled cues and empty source paths.
    - Declare the property-window dependency used by panel layout constants.
    - Release manual movement inputs when controls become inactive; prevent visual cues from recreating geometry after stage replacement.
    - Restore the built-in tracking origin when clearing a custom anchor.

- **isaacsim.replicator.writers** (1.5.7 -> 1.5.10)

  - Fixed
    - `YCBVideoWriter`: write frames when attached to multiple render products instead of skipping every frame as occluded.
    - `YCBVideoWriter`: skip poses without a mapped `class` label instead of raising `KeyError` during capture.
    - `YCBVideoWriter`: document that multiple render products are not fully supported.
    - `DOPEWriter`, `YCBVideoWriter`: stop logging illegal cycle connection warnings from the pose annotator sync gate.
    - `DOPEWriter`: write frames when attached to multiple render products instead of skipping every frame as occluded.
    - `DOPEWriter`: read object labels from the `bounding_box_3d` annotator instead of failing on empty `dope` labels.

- **isaacsim.robot.policy.examples** (7.2.3 -> 8.5.3)

  - Added
    - Support position actions scaled to soft joint limits, with exponential smoothing initialized from joint feedback on reset.
    - Add the `model_sha256` argument to `OnnxPolicyModel`.
    - `PolicyEnvConfig.policy_observation_clip` to read exported policy observation clipping bounds.
    - `RobotPolicyRunner` accepts an existing articulation for policy deployment without spawning another robot.
    - `Run Robot Policy` OmniGraph node and graph authoring helper for existing robots and saved USD assets.
    - Standalone policy graph launcher example for the bundled H1, Go2, Spot, and ANYmal-C presets.
    - Policy deployment guides and video walkthroughs for example graphs, custom policies, and the OmniGraph standalone launcher.
    - Add a MicroDuck goal-navigation example: the public Isaac Lab velocity policy runs on Newton, and a motion-generation navigator plans around props, holds at the goal, and recovers from falls. Click the floor in the viewport to set the goal.
    - Add `get_microduck_spec` and `disable_usd_actuators`; the spec exports the public MicroDuck checkpoint to TorchScript once per process.
    - Add a `ui_class` attribute to `PolicyExampleExtension` so examples can extend the sample UI.
    - Link the MicroDuck example’s docs button to its section of the policy examples documentation.
  - Changed
    - Load the Franka policy models, environment configurations, and IO descriptors of both engines from the configured asset collection; the Newton policy no longer ships inside the extension.
    - Verify ONNX models against `PolicyArtifact.model_sha256` when the artifact carries a digest, as TorchScript models already were. An ONNX artifact with a digest that does not match its model file now fails to load.
    - Refresh both Franka policy bundles with Isaac Lab ONNX and TorchScript exports, environment configurations, and IO descriptors.
    - Deploy Franka with `franka_panda.usda`, exported collider variants and solver settings, the cabinet’s `Isaac_Lab_Settings` profile on both engines, and 16-second episodes.
    - Default the Franka browser example to CUDA, as standalone playback already did, and run both with 60 Hz viewport rendering and engine-specific physics timesteps.
    - Share one `RobotSpec` across policy bindings, controllers, and states.
    - Represent articulation-root observations and commands through the named `base` site instead of `RootState`.
  - Fixed
    - Use canonical Newton 1.9 actuator control and effort-speed clamping classes.
    - Avoid deprecated Newton delay components when deploying delayed actuator policies.
    - Validate downloaded ONNX model filenames before writing the model and its optional external data file.
    - Preserve asset-authored actuator gains when the exported configuration leaves them unset; `JointProperties.stiffness` and `JointProperties.damping` report such gains as `None`.
    - Resolve the hand frame in both legacy and current Franka asset hierarchies.
    - Honor the requested PhysX device before articulation queries during Franka scene setup.
    - Apply exported PhysX force-integration settings through `RobotPolicyRunner.apply_scene_properties`. Scenes that already use the exported value are left unchanged; changing the value requires a single physics scene.
    - Restore the physics device and Fabric state when the Franka browser example is cleared.
    - Support current Isaac Lab actuator limit names and write configured joint limits on both engines; Newton MuJoCo does not enforce velocity limits.
    - Preserve the active engine’s physics variant when deploying cross-engine policies and existing-robot graphs.
    - Preserve passive cabinet drives and drawer friction for the PhysX Franka policy.
    - Keep the Franka open-drawer example’s drawer open on Newton by removing the closing spring and damping rebound at the joint stops.
    - Bind the exported static friction range as the Newton sliding friction in policy example materials.
    - Reload the Franka example environment configuration when the physics engine changes.
    - Reset the standalone Franka example at the same simulation-time interval as the interactive example.
    - Re-initialize the Franka policy runner across timeline restarts and stop the policy on runtime failures.
    - Resolve bundled Cartpole and Franka assets from the configured asset root and honor caller-supplied asset paths.
    - Use the published versioned SimReady asset paths in the MicroDuck navigation scene.
    - Use available Isaac material and studio lighting assets in the MicroDuck navigation example.
    - Convert legacy TorchScript actuator checkpoints to Newton 1.7 exports while preserving network metadata and CPU/GPU inference for bundled ANYmal policies.

- **isaacsim.robot.schema** (7.0.2 -> 7.1.0)

  - Added
    - Expose `GetJointLocalTransform` for reading either joint body frame with validated body indices.
  - Fixed
    - Start articulation discovery at the rigid endpoint when a root joint also targets a non-rigid world prim.
    - Restore legacy sensor schema imports when Kit’s fast importer is enabled.

- **isaacsim.robot.schema.ui** (0.4.1 -> 0.4.3)

  - Added
    - Two-tone viewport outline for selected rigid body links (OMPE-100493): the meshes owned directly by a selected link (`PhysicsRigidBodyAPI` or `IsaacLinkAPI`) get the solid selection orange and the rest of the prim structure under the link a light translucent outline, so the selected link stands out in nested rigid body assets. Settings live under `/persistent/exts/isaacsim.robot.schema.ui/linkSelectionOutline/` (`enabled`, `solidColor`, `width`, `subtreeWidth`, `protectCustomGroups`).
    - On Kit builds with the OMPE-100493 per-group outline features (`UsdContext.set_selection_group_outline_width/_priority/_union_flag` and `/app/viewport/outline/protectCustomGroups`), the outline renders the design mockup’s double line: a narrow, high-priority solid outline over a wide, light structure band, with the solid outline continuous across occluding child links. Older Kit builds keep the legacy workaround path (hidden group 255, raised global width, default-look parking group). Kit ships `protectCustomGroups` opt-in, so the extension enables it for the session before registering its groups and restores it on shutdown; set `linkSelectionOutline/protectCustomGroups` to false to stay on the legacy path.
    - Leaving link mode restores the user’s global outline width (group 255’s width on Kit production/110.4) and removes the extension’s per-group priorities, union flags and width overrides, so later non-link selections keep the stock outline and its GPU cost. Changing `linkSelectionOutline/enabled` applies to the current selection at once, so the outline can be switched off at runtime without a new selection.
    - The link outline only applies in edit mode: playing or pausing the timeline switches it off for the current selection, so a simulation keeps the stock outline and its GPU cost, and stopping the timeline brings it back.
  - Fixed
    - Robot Inspector hierarchy workers now read a private flattened snapshot of the active robot, built on the main thread, instead of opening a second stage on the live root layer. That stage shared layers with the context stage and was read and released off the main thread, which could crash the application while the stage was being edited (bugs 6535199, 6535187).
    - Robot Inspector snapshots exclude unrelated collision-filter, material-binding, and attribute-connection targets to keep hierarchy refreshes responsive in large scenes.

- **isaacsim.robot.surface_gripper** (3.7.1 -> 3.7.4)

  - Fixed
    - Perform worker-requested close attempts during the physics step to avoid accessing joints during teardown.
    - Resolve joints during the physics step when opening surface grippers from a worker thread.
    - Keep queued gripper actions bound to the accepted joint, including when closing on a replacement attachment.

- **isaacsim.robot.wheeled_robots** (5.2.5 -> 5.2.7)

  - Fixed
    - `HolonomicController.forward`: fix `TypeError` with NumPy 2.4 for any nonzero command.

- **isaacsim.robot_motion.controllers** (0.4.0 -> 2.0.4)

  - Added
    - `OperationalSpaceController` with hybrid pose/wrench control, sensor-frame feedback, null-space posture control, USD factories, and CPU/CUDA graph capture.
    - Constant-or-`SignalKey` stiffness and damping for `JointImpedanceController` and its USD factories.
    - `DifferentialIKController` with joint position and velocity targets, configurable solver methods, joint-limit avoidance, and null-space posture control.
    - `JointImpedanceController` with configurable controlled joints, stiffness and damping gains, gravity and Coriolis compensation, inertia decoupling, and CUDA graph capture of the dynamics step.
  - Changed
    - Update controller gravity checks for Newton 1.9 local/global world storage.
    - Expose explicit, typed `DifferentialIKController` and `OperationalSpaceController` options in both USD factories for autocomplete.
    - Accept constants or caller-created `SignalKey` arguments for Differential IK gains and operational-space gains and frames.
    - Replace Differential IK’s `None`-selected live gains and per-step gain keyword arguments with declared signals: pass a `SignalKey` to the constructor, declare it in `RobotSpec.signals`, and supply its value in every setpoint state. `None` remains valid only where an optional input is unused.
    - Retain unused `forward()` and `reset()` keyword arguments for `BaseController` compatibility; they do not set live inputs.
    - Read Ackermann direct commands from typed setpoint signals instead of runtime kwargs.
  - Fixed
    - Accept non-contiguous live signal views in `DifferentialIKController`, `JointImpedanceController`, and `OperationalSpaceController`, including updated values during CPU/CUDA graph replay.
    - Snapshot constant operational-frame arrays so caller mutations cannot separate motion and wrench frames.

- **isaacsim.robot_motion.cumotion** (1.5.0 -> 1.6.5)

  - Fixed
    - Preserve the Kit initializer during staging so Windows DLL lookup is configured before importing cuMotion.

- **isaacsim.robot_motion.cumotion.examples** (0.5.2 -> 0.5.3)

  - Changed
    - Use shared `RobotSpec` layouts for controllers, trajectories, and states.

- **isaacsim.robot_motion.examples** (0.2.6 -> 1.1.1)

  - Changed
    - Share `RobotSpec` across manipulation controllers, observations, and named goal sites.
  - Fixed
    - Provide independent fixtures for the manipulation controller and scenario API examples.

- **isaacsim.robot_motion.experimental.motion_generation** (7.2.0 -> 10.0.7)

  - Added
    - Add forces, moments, and force application positions to `SpatialState`, `RobotSpec.spatial_state()`, and state combination.
    - Add RobotSpec state helpers with shared names, optional state wrapping, and signal keywords or mappings.
    - Allow `SelectableController` to read a configured integer selection signal from its setpoint state.
    - Add typed `SignalKey` declarations to `RobotSpec` and validated, optional signal arrays to `RobotState`.
    - Accept `int` and `float` signal dtypes as aliases for `wp.int32` and `wp.float32`.
    - Add `RobotSpec` to share ordered joint and site layouts across states, controllers, and trajectories.
  - Changed
    - Require force, moment, and force-position arrays in the raw `SpatialState` constructor; expand validity masks from four to seven columns.
    - Require a boolean completion signal for `TrajectoryFollower`; report persistent completion instead of returning None or exposing `has_trajectory()`.
    - Include signal names, dtypes, and shapes in `RobotSpec` equality; signal declaration order does not matter.
    - Require keyword arguments for `RobotSpec` joint and site declarations.
    - Keep `Trajectory` interface-only; concrete trajectories own and validate their specs.
    - Keep `BaseController` abstract; concrete controllers own specs and use `check_robot_state_specs` for shared validation.
    - Require concrete controllers to implement the `robot_spec` property.
    - Compare ordered spec layouts when composing controllers, assigning trajectories, or combining states.
    - Require `RobotState` joint and site layouts to match its spec; partial data remains supported.
  - Removed
    - Remove the private `impl._logging` module and its `configure_logging_channel`; the Kit extension no longer configures a logging channel.
    - Remove `RootState` and `RobotState.root`/`links`. Represent root and link frames as named sites.
  - Fixed
    - Synchronize planning obstacles with live rigid-body poses during Newton simulation.
    - Correct import paths in the bounding geometry, bounds, mesh triangulation, and prim shape type examples.
    - Provide robot and child controller fixtures for the controller API examples.

- **isaacsim.robot_motion.leapp_deploy** (0.1.4)

  - New extension
  - Added
    - Dependencies added for aarch.
    - Deploy exported LEAPP policies through LeappController using RobotState inputs and outputs.
    - Create a minimal RobotSpec from an exported policy’s YAML description.
  - Changed
    - Package the LEAPP controller implementation from this extension.
  - Fixed
    - Correct LEAPP console severity, deduplicate CPU fallback warnings, and suppress harmless PyTorch diagnostics.

- **isaacsim.robot_motion.nodes** (0.1.0)

  - New extension
  - Added
    - Create wired controller graphs for existing articulations with joint or spatial goals and optional joint feedback.
    - Construct built-in or registered controllers with `CreateController`, and use `ControllerRuntime` to run them. The `combined` factory runs a `CombinedController` tree through one runtime.
    - Read articulation feedback and compose or merge joint and site states, with timestamp checks for measured and merged data.
    - Submit joint drive targets and efforts with `ApplyJointState`, or expose command arrays with `RobotStateToJointCommands`.

- **isaacsim.robot_motion.nodes.ui** (0.1.0)

  - New extension
  - Added
    - Create wired Motion Generation controller graphs from the Robotics menu.

- **isaacsim.robot_motion.pink** (0.1.7 -> 1.1.1)

  - Changed
    - Stage robot configurations from the cuMotion extension.
    - Require a shared `RobotSpec` for `PinkIKController` and its input/output states.

- **isaacsim.robot_motion.pink.examples** (0.2.0 -> 0.2.1)

  - Changed
    - Share `RobotSpec` between PINK controllers and their states.

- **isaacsim.robot_setup.assembler** (3.3.9 -> 3.3.11)

  - Fixed
    - Create the scene assembly working layer in a private temporary directory so assembling works when the current working directory is read-only.

- **isaacsim.robot_setup.gain_tuner** (3.11.0 -> 3.13.2)

  - Added
    - `format_gain_report` exposes compact measured counts, readbacks, bounds and teardown status alongside raw comparison artifacts.
    - Editable test-home positions with explicit USD storage, identified by joint path and DOF.
  - Fixed
    - Correct the `JointParamSpec.engine_default` example and the `NEWTON_DEFAULT_ARMATURE` description: an unauthored armature is 0.0 under Newton, the same as under PhysX.
    - Provide tuner and joint fixtures for the Gain Tuner API examples.
    - Reject candidate comparisons with unequal per-step target trajectories.
    - Update NEWTON_DEFAULT_ARMATURE to match the USD/Newton default.
    - Match PhysX read precedence for axis overrides and legacy armature/velocity settings while retaining shared writes.
    - Retain the selected home across reinitialization and engine changes, and reset positions, velocities, and efforts before tests read their starting state.
    - Use shared single-axis joint parameters and independent rotational D6 axis parameters, preserving PhysX compatibility mirrors, legacy settings, and unequal friction efforts.
    - Save authored axis parameters with their API instances to the appropriate physics layers.
    - Initialize the test home when a multi-axis joint is missing from the robot schema.
    - Clamp a captured test home to joint limits so each position can be corrected independently.

- **isaacsim.robot_setup.gain_tuner.ui** (2.2.1 -> 2.3.5)

  - Added
    - Test-home controls for capture, editing, application, and USD storage; collapsed by default, with warnings for homes outside test travel.
  - Fixed
    - Allow horizontal scrolling to reach the rightmost Test Gains joint table columns at narrow panel widths.
    - Allow horizontal scrolling to reach the rightmost Gain Settings columns at narrow panel widths.
    - Provide USD joint fixtures for the gain display API examples.
    - Editing a gain cell in an unselected row edits only that joint and selects it.
    - Stop Gain Settings from scrolling into an empty gray page after viewing long Test Gains results.
    - Scroll the Gain Settings and Test Gains tables horizontally when the panel is too narrow for their columns.
    - Keep Test Gains values, units and column headers readable at narrow panel widths.
    - Populate home controls after Play and preserve unstored edits when rebinding the same robot.
    - Keep table and detail values synchronized for shared joint parameters and D6 axes; explain authored overrides and runtime armature mismatches.
    - Reset page scroll on tab changes and resize chart time controls without changing their values or selected range.
    - Load UI input helpers during startup-test discovery.

- **isaacsim.robot_setup.sysid** (3.2.0 -> 5.0.2)

  - Changed
    - System Identification supports the bundled Newton and MuJoCo versions.
    - Breaking: organize modules into `contracts/`, `calibration/`, `ingest/`, `usd/`, `runtimes/`, and `host/`. Modules are importable only from their new paths, optimizers expose evaluation through `get_evaluator()`, and the run report is schema version 6.
    - `run_sysid` and headless jobs refuse a run before a simulation bridge is acquired: preflight errors raise `ValueError`, and Check blockers raise `SysIdCheckBlockedError` unless `solver.ignore_check_blockers` is set.
    - Advance Newton MuJoCo rollouts and explicit actuators at the physics timestep between recorded samples.
    - Reuse captured MuJoCo interval graphs so graph construction does not expand with trajectory length.
    - Preserve source physics variants and relative asset references when creating a candidate USD.
    - Preserve drive-damping ownership when writing Newton candidates instead of adding passive joint damping.
    - Match rollout float32 gain scaling before converting optimized drive gains to USD angular units.
    - Store headless validation plots in a directory named for each result report to preserve earlier phases.
    - Moved optimizer creation to `optimizers.create_optimizer`, plot payloads to `rollout_result`, and provenance constants to `provenance`.
    - Use `OptimizerConfig.training_segments` for weighted training chunks; removed legacy chunks, weights, and labels fields.
    - Derive validation field names from shared dataclasses and consolidate Newton trajectory feedforward caching.
    - Share optimizer configuration conversions and numeric validation between serialized and interactive run settings.
    - Run report schema 5 and tuning assessment schema 3 retain measured diagnostics without canned recommendations.
    - Reused shared stage/report helpers in headless tools and removed legacy optimizer cleanup fallbacks.
    - Kept direct Newton MuJoCo and differentiable Featherstone backends and their numerical tests in Kit.
    - Focused tests on numerical correctness, telemetry ingestion, rollout execution, and writeback; removed duplicate and implementation-detail regressions.
  - Removed
    - Defer population benchmarking until library migration and remove command-shifting CLI; use `telemetry.command_alignment_seconds`.
    - Removed unused legacy bridge stepping, raw inertia regressors, and runtime logging helpers; use rollout and inverse-dynamics APIs.
    - Removed duplicate configuration examples and the unused `ParameterPreset.recommended_scenes` field.
    - Removed unfinished calibration scene scaffolds.
    - Removed legacy optimizer aliases; use `optimizers.create_optimizer`, `optimizer_base.OptimizerConfig`, and `optimizer_base.OptimizationIterationStatus`.
    - Removed unused parameter-space, CSV, configuration-loading, check-report validation, and single-trajectory analysis wrappers.
    - Defer standalone Python execution until library migration; remove the import gate and Kit-free fallbacks. Run through Isaac Sim.
    - Removed ignored Featherstone `num_links` and `baseline_link_inertia_lc` constructor arguments; unsupported keyword arguments now raise.
    - Removed unused resource-loading wrappers, clone debug plots, and schematic validation animation settings and artifacts.
  - Fixed
    - Use canonical Newton actuator controls, bias, and effort-speed clamping while retaining legacy USD input support.
    - Fix Newton MuJoCo solves on epoch-stamped recordings, writeback to referenced assets, cancellation reporting, and the default provenance sidecar of headless runs.
    - Resample irregular MuJoCo telemetry before rollout; reject nonuniform timestamps when sampling is disabled.
    - Honor both resampling and solver limits so generated residual weights match the rollout horizon.

- **isaacsim.robot_setup.sysid.ui** (1.5.0 -> 3.0.0)

  - Added
    - Per-step validation, a readiness check before the solve, a cancellable solve with a cost chart, held-out validation results, and run report and run specification exports.
  - Changed
    - Breaking: replace the panel-based UI with a guided Robot, Parameters, Motion Data, Solve, and Results workflow, opened from **Tools > Robotics > Asset Editors > System Identification**. The previous UI modules are removed.
    - Newton - Featherstone (Differentiable) setups are exported for a headless run; they are not solved in the window.
  - Fixed
    - Toggle System Identification from its menu entry and reflect window visibility with a check mark.
  - General
    - Moved optimizer settings persistence from core into `ui.settings`, preserving the existing Carbonite settings keys.
    - Removed unused panel setters, parameter-vector accessors, and numeric-field mutators; configure fields through their constructors.
    - Removed the ignored numeric-field `step` and chart-reset joint-count arguments, stale optimizer hooks, and duplicate baseline loading.
    - Removed stale workflow state, unused widget references, and redundant numeric-input examples.
    - Reused the core USD joint representation for telemetry previews and removed the unused local joint-tree reader.
    - Preserve individual parameter selections when synchronizing section checkboxes.
    - Removed the fixed Results completion badge, which could appear after cancelled or failed runs.
    - Focused tests on telemetry, run readiness, results, cancellation, and transient previews; removed label, layout, and callback-only checks.

- **isaacsim.robot_setup.virtual_gantry** (0.3.1 -> 0.4.0)

  - Changed
    - Discover gantries only while inactive and admit enabled, wired ropes at Play/resume; new or re-enabled ropes wait for the next start boundary.
    - Document PhysX and Newton selection through the standard Isaac Sim application.
  - Fixed
    - Release the physics callback when no ropes remain, and avoid disabled/unwired resource construction and repeated failed builds.
    - Isolate rope overlays in owned viewport scenes so cleanup preserves other extensions’ drawings.

- **isaacsim.robot_setup.virtual_gantry.ui** (1.0.0 -> 1.0.1)

  - Changed
    - Document gantry admission at Play/resume and hotkey behavior during playback.

- **isaacsim.robot_setup.wizard** (0.3.1 -> 0.3.2)

  - Fixed
    - Open Content Browser from the robot inspection step.

- **isaacsim.robot_setup.xrdf_editor** (3.7.0 -> 3.7.2)

  - Fixed
    - `CollisionSphereEditor.save_spheres`: fix `TypeError` when saving collision spheres with NumPy 2.4, which no longer converts one-element arrays to Python floats.

- **isaacsim.ros2.bridge** (5.1.4 -> 5.2.0)

  - Removed
    - Remove `carter_stereo.py` and `carter_multiple_robot_navigation.py`; use `dd100_stereo.py` and `dd100_navigation.py` instead.

- **isaacsim.ros2.control** (0.1.6 -> 0.2.6)

  - Added
    - Add a ROS 2 Lyrical backend using the bundled Lyrical ros2_control packages.
  - Fixed
    - Preserve fixed mounts between controlled joints so arm and gripper links share one root in the synthesized URDF.
    - Let idle PhysX articulations sleep and clear controller effort when the manager is removed during playback.
    - Keep per-prim URDF exports in private temporary directories with stable paths between exports.
    - Preserve the active physics scene while exporting the controller’s robot description.
    - Export Jazzy ROS 2 Control robot descriptions as URDF 1.0 while retaining URDF 1.2 for Lyrical.
    - Build the ROS 2 Lyrical control backend on Windows.

- **isaacsim.ros2.core** (1.11.2 -> 1.15.5)

  - Added
    - Point-cloud messages support organized dimensions on host and CUDA publishing paths.
    - Point-cloud messages support setting `is_dense` when retaining invalid returns.
    - Image messages support the `nv12` encoding: `step` is the width and data is `width * height * 3 / 2` bytes.
    - Native ROSIDL buffer support for Lyrical Image and PointCloud2 publication, with CUDA synchronization, serialized delivery to standard subscribers, and CPU allocation fallback.
  - Changed
    - Image `nv21` data is now sized at 1.5 bytes per pixel and `nv24` at 3 bytes per pixel, matching their semi-planar layouts.
    - `nv12` and `nv21` images with an odd width or height are rejected.
    - `ros2_image_to_buffer`: report `nv12` as unsupported multi-plane YUV.
    - Build and stage the Lyrical backend from `nv_ros2_lyrical` and use Python 3.12 headers.
    - Preserve a normally sourced Lyrical Python 3.12 environment and select the staged Lyrical runtime when `ROS_DISTRO=lyrical` is set explicitly.
    - When `ROS_DISTRO` is unset, Isaac Sim now selects Jazzy on Ubuntu releases before 26.04 and Lyrical on Ubuntu 26.04 or newer and other Linux releases.
  - Fixed
    - Dynamic messages with `wstring` fields no longer crash on write; values are written and read as UTF-8 strings.
    - Windows ROS 2 recovery instructions use the bundled extension path and omit commands when Kit cannot resolve that path.
    - Fixed the fallback path used to load bundled ROS 2 libraries when the system lookup fails.
    - Lyrical publishers now log a ROS warning when CUDA buffer setup fails and publication falls back to CPU storage.
    - Image messages with an unsupported encoding or dimensions are rejected with an error on stderr, and `step`, size, and data are reset instead of keeping the previous frame’s layout.
    - Build Windows ROS 2 checks with generated interface include paths and preserve the selected ROS distribution when launching tests.
    - Preserve nanosecond timestamps when converting floating-point seconds into ROS 2 message headers and clock messages.
  - Security
    - Updated the bundled Windows Jazzy and Lyrical runtimes with security fixes for OpenSSL, SQLite, and Python packaging dependencies.

- **isaacsim.ros2.examples** (1.2.9 -> 1.3.0)

  - Added
    - Added the Clearpath Dingo-D (DD100) warehouse navigation sample and the Dingo-D hospital and office multi-robot navigation samples.
  - Changed
    - Document the DD100 sample, navigation, joint-state, hospital and office workflows while preserving the independent Isaac ROS Sample Scene and IW Hub Perceptor sample.
  - Removed
    - Removed the Nova Carter Joint States sample. The Clearpath Dingo-D sample publishes joint states for `robot_state_publisher`.

- **isaacsim.ros2.nodes** (1.22.9 -> 1.29.2)

  - Added
    - The ROS 2 Camera Helper and camera graph shortcut can publish raw NV12, NV21, and NV24 color images from a render product.
    - The ROS 2 image publisher’s encoding dropdown includes NV21 and NV24 for preformatted buffers.
    - A Lyrical camera regression test verifies that a separate subscriber process receives CUDA-backed 1920×1080 images starting with the first frame.
    - `ROS2PublishPointCloud`: configurable height and width preserve organized clouds on host and CUDA paths.
    - ROS tests cover organized raycast point clouds.
    - Differential base tests for the Clearpath Dingo-D (DD100) ROS 2 sample.
    - RTX lidar helpers automatically publish `is_dense=false` when the sensor retains invalid returns.
    - Point-cloud publishers expose `isDense` to describe clouds containing invalid points.
    - `ROS2PublishTransformTree`: `mode` input. `Computed` (default) publishes the transforms from `parentFrames`/`childFrames`/`translations`/`orientations` or `targetPrims`, as before. `Manual` publishes one transform from the new `manualParentFrameId`, `manualChildFrameId`, `manualTranslation` (meters, not scaled by the stage units), and `manualRotation` inputs, which are read every tick.
    - `ROS2PublishTransformTree` warns once when inputs that belong to the other mode are set, and reports an error when `Manual` mode is missing a frame ID.
    - `ROS2PublishImage`: add `nv12` to the encoding choices; publish tightly packed NV12 buffers (`width * height * 3 / 2` bytes).
    - Add `test_sim_clock_time_origin` covering the simulation time origin in the ROS 2 `/clock` publisher.
    - `ROS2PublishJointState` adds the simulation time origin to sensor-fed (`sensorTime`) stamps so `/joint_states` agrees with `/clock`.
    - Add tests covering the simulation time origin in `/joint_states` stamps.
    - Publish GPU images and point clouds through Lyrical CUDA buffers with volatile QoS, retaining CPU fallback and per-frame ownership.
  - Changed
    - Use the DD100 ZED X left camera and a native 1920×1200 golden for ROS RGB and compressed-image comparisons.
    - `create_ros2_odometry_graph` publishes odometry transforms with `ROS2PublishTransformTree` nodes in `Manual` mode.
    - `ROS2Context` shares the global context by default when the effective domain matches its actual domain; set `useGlobalContext=false` to force a private context.
  - Deprecated
    - `ROS2PublishRawTransformTree`; use `ROS2PublishTransformTree` with `mode` set to `Manual` instead.
  - Fixed
    - The ROS system clock test checks that the published timestamp falls within the playback interval, including when message delivery takes more than half a second.
    - The OpenCV pinhole camera test waits for ROS publisher discovery before checking the first camera info message.
    - Typed ROS 2 subscriber queue tests keep playback from looping while they read queued messages.
    - Color, depth, and camera info writers now read the timestamp when a frame is ready, avoiding writer sync gate cycles while the viewport renders during paused playback.
    - The SRTX Camera Helper publishes three-channel `rgb8` when RGB8 is selected. Helpers sharing a color render product can disconnect independently while the remaining topics continue publishing.
    - Add a ground plane to the DD100 ROS 2 drive tests so the robot does not fall.
    - Prevent timeline wraps during the large ROS 2 JointState subscriber queue test.
    - Allow ROS 2 camera semantic-label tests to wait for DDS discovery and message delivery.
    - `ROS2RtxLidarHelper` warns and retries on the next tick when its render product or camera is unavailable.
    - Typed ROS 2 subscriber queue tests sample one message per playback tick.
    - ROS 2 Publish Joint State publishes GPU articulation data when an existing graph uses `targetPrim`.
    - Prevent the large ROS 2 Clock subscriber queue test from missing samples between playback ticks.
    - Release cached compressed camera annotators and their writers when the stage closes so they do not accumulate across stage loads.
    - Publish the stereo `CameraInfo` baseline in meters regardless of stage units.
    - `ROS2Publisher` reports an error instead of crashing when a message type is set after ROS 2 bridge startup fails.
    - `ROS2Subscriber` now reports an error when a message type is configured after ROS 2 bridge startup fails.
    - `ROS2CameraHelper`, `ROS2CameraInfoHelper`, `ROS2RtxLidarHelper`, `ROS2RtxRadarHelper`: detach Replicator writers when the node or its graph is removed during playback.
    - `ROS2SubscribeAckermannDrive`: prevent crashes when deleting initialized nodes with unavailable output buffers.
    - `ROS2PublishImage`: report unsupported encodings explicitly; a rejected frame no longer disables the NITROS bridge publisher.
    - SRTX image publisher and `ImagePublisher`: skip frames with a rejected encoding or a buffer size that does not match the image layout instead of publishing an empty or truncated message.
    - Solid-state RTX LaserScan uses inclusive endpoint counts and maps rounded emitter angles to the nearest sample, preserving rotary scan counts and avoiding duplicate full-circle endpoints.
    - RTX LaserScan publishers use positive infinity for scan bins without a return, following REP 117.
    - Clean up TF subscribers when simulation stops early.

- **isaacsim.ros2.sim_control** (1.6.12 -> 1.6.14)

  - Fixed
    - Cancel pending ROS 2 simulation-control requests before waiting for executor workers during shutdown.
    - Support the nested resource fields used by Lyrical simulation interfaces while retaining compatibility with earlier flat URI fields.

- **isaacsim.ros2.tf_viewer** (2.3.8 -> 2.4.2)

  - Added
    - Build the TF Viewer backend for ROS 2 Lyrical.
  - Changed
    - Accept both the current TF2 `.hpp` headers and legacy `.h` headers.
  - Fixed
    - Release both TF subscribers before destroying their ROS 2 node.

- **isaacsim.ros2.ui** (1.9.3 -> 1.11.0)

  - Added
    - The Camera OmniGraph shortcut exposes separate **Pixel format** and **Compression** controls under **Color image**. RGB8 supports H.264 or HEVC through Replicator. NV12, NV21, and NV24 publish uncompressed. The default is uncompressed RGB8 on `/rgb`.
    - Added `Create > ROS 2 Assets > Clearpath Dingo-D`, which adds the DD100 ROS 2 robot.
  - Changed
    - The Camera shortcut groups each output with its ROS topic. Turning an output off disables its topic field and preserves the entered name.
    - Use the real DD100 articulation, chassis, ZED X camera, planar RTX lidar and driven wheel names in graph shortcut tests.
  - Fixed
    - Require an articulation root for Joint States graphs that publish or control a robot, and for the default dialog.

- **isaacsim.ros2.urdf** (2.3.11 -> 2.4.0)

  - Added
    - Match standard URDF options, including stage references and mesh decimation, when importing from ROS 2 nodes.
  - Fixed
    - Preserve the current stage when a ROS 2 URDF conversion fails.
    - Isolate robot-description requests and their executor from the process-wide ROS 2 context.

- **isaacsim.sensors.camera** (1.7.13 -> 1.7.14)

  - Fixed
    - `CameraView` tests wait until every annotator has data after the warm-up frames, so they no longer fail when the first render arrives after the warm-up.

- **isaacsim.sensors.experimental.physics** (4.0.0 -> 4.0.5)

  - Changed
    - Raycast sensors cast rays in parallel with carb tasking. Hit prim paths are set in a serial pass after the parallel cast.
  - Fixed
    - `create()` on `IMU`, `Contact` and `Raycast` is typed to return the calling class instead of the shared authoring base class.
    - IMU acceleration tests tolerate near-zero solver residuals while rejecting invalid readings and missing acceleration responses.
    - `IMUSensor` acceleration now includes the rigid-body term `omega x r` over the lever arm from the parent body’s centre of mass to the sensor mount. A sensor mounted off the centre of mass previously lost the centripetal and tangential acceleration of its own mount.

- **isaacsim.sensors.experimental.rtx** (2.0.1 -> 2.0.5)

  - Changed
    - `CameraSensor.get_data` and `TiledCameraSensor.get_data`: document that CUDA image arrays require `data.numpy()` before NumPy use.
  - Fixed
    - Link custom AOV registration guidance directly to the Replicator API method reference.
    - `draw_annotator_data_to_image`: fix `TypeError` with NumPy 2.4, which removed the `newshape` keyword of `np.reshape`.

- **isaacsim.sensors.physics.nodes** (1.6.2 -> 1.7.1)

  - Added
    - `IsaacExtractRaycastSensorPointCloud`: exposes organized raycast hits in meters for ROS publishing, preserving missed rays as zero points.

- **isaacsim.sensors.rtx.nodes** (0.1.7 -> 0.1.10)

  - Added
    - Added regression tests for writer/annotator unregistration on re-registration and extension reload.
  - Fixed
    - Unregister writers with `WriterRegistry.unregister`; `WriterRegistry.unregister_writer` does not exist and raised `AttributeError` on shutdown and when re-registering the scalar-colored point-cloud writer.
    - Point-cloud extraction sets invalid lidar returns to zero XYZ while retaining their scan positions and metadata.

- **isaacsim.simulation_app** (2.19.0 -> 2.19.2)

  - Fixed
    - Keep a SIGINT handler or `SIG_IGN` that the caller installs before constructing `SimulationApp`. Under fast shutdown, Ctrl+C with the default handler now exits with status 130 instead of 0.
    - Exit with status 1 instead of 0 under fast shutdown when the script ends with an uncaught exception, including one raised in `SimulationApp.__init__` after Kit starts.

- **isaacsim.storage.native** (1.12.2 -> 1.14.1)

  - Added
    - Authenticate Storage reads from an explicitly configured private token file and deliver refreshed tokens to the running client.
  - Changed
    - Update the default, US, and China asset roots to Isaac Sim 6.3.
  - Fixed
    - Fix recursive asset reference audits for a single asset directory.
    - Classify Storage URLs as remote paths for source resolution and offline asset discovery.
    - Accept Storage URLs in server-root discovery helpers.
    - Retain Storage registrations when token-delivery shutdown exceeds its deadline.
    - Use canonical `/Isaac/Materials` paths in native storage tests.

- **isaacsim.streaming.rtsp** (0.1.5 -> 0.1.6)

  - Fixed
    - `RTSPCameraHelper`: detach the RTSP writer and stop its server when the node or its graph is removed during playback.

- **isaacsim.test.action_event_sdg** (1.0.1 -> 1.0.2)

  - Fixed
    - Isolate writer initialization tests in a private temporary output directory.

- **isaacsim.test.docstring** (1.3.2 -> 1.4.0)

  - Added
    - `AsyncDocTestCase.assertDocTestAsync` and `assertDocTests` support top-level await in docstring examples.

- **isaacsim.test.utils** (0.15.0 -> 0.15.5)

  - Fixed
    - `menu_click_with_retry`: navigate menus by polling by default instead of trying `omni.kit.ui_test.menu_click` first, which logs an error that fails the test when the menubar is rebuilt during the click. Pass `use_direct_click=True` to restore the old order.
    - Use valid camera, file, and UI fixtures in async capture and menu examples.
    - Run the 12 async utility docstrings as packaged extension tests.
    - Provide temporary image files and widget fixtures for test utility API examples.
    - Fix the `save_depth_image` grayscale success message to match its documented example.

- **isaacsim.ucx.core** (1.5.0 -> 1.5.1)

  - Fixed
    - UCX no longer logs an “unused environment variable: UCX_MODULE_DIR” warning when the first listener is created.

- **isaacsim.ucx.nodes** (1.8.1 -> 1.8.3)

  - Fixed
    - `UCXCameraHelper`: detach Replicator writers when the node or its graph is removed during playback.

- **isaacsim.zmq.nodes** (1.1.1 -> 1.1.4)

  - Changed
    - Test the DD100 warehouse ZMQ scene and its camera, wheel joints, and articulation bindings.
  - Fixed
    - `ZMQCameraHelper`: detach Replicator writers when the node or its graph is removed during playback.

- **isaacsim.zmq.protos** (1.0.0 -> 1.0.1)

  - Fixed
    - Bundle zlib 1.3.2 (`cmeel-zlib`) in the extension’s pip prebundle. The extension previously copied zlib from the USD dependency, which no longer ships it, and failed to start.

- **omni.cuopt.examples** (1.4.4 -> 1.4.5)

  - Fixed
    - Resolve warehouse demo assets through the configured Isaac asset root.
    - Preserve conveyor placement when using the current meter-based conveyor models.

- **omni.isaac.ml_archive** (3.4.0 -> 3.4.3)

  - Security
    - Remove the legacy zlib DLL from the Windows Torch prebundle.
    - Remove the duplicate Python DLL from the Windows TorchVision prebundle.
    - Update filelock to 4.2.10 and fsspec to 2026.9.0.

- **omni.kit.loop-isaac** (1.6.2 -> 1.7.1)

  - Added
    - Add `app.runLoopsGlobal.capAsyncRenderingToMainRate` to cap timer-paced async render loops at the main loop’s rate.
  - Fixed
    - Reduce idle CPU in Isaac Sim Full when editing with a main-loop rate below the render loop’s rate.

- **omni.kit.render.outputs** (0.1.0)

  - New extension
  - Added
    - Initial release: select an authored RenderProduct and connected RenderVar from the viewport camera menu’s **Products** submenu, and return to camera view.
    - `set_render_output`, `clear_render_output`, `get_render_output`, and `get_render_output_status` for scripted selection.

- **omni.pip.cloud** (1.5.7 -> 1.5.11)

  - Security
    - Omit Pythonwin’s Scintilla editor DLL from the Windows Cloud prebundle.
    - Update OAuthLib to 4.0.1.
    - Bundle PyJWT 2.15.1 for MSAL and require patched PyJWT versions in pip installations.

- **omni.pip.compute** (1.9.7 -> 1.9.9)

  - Changed
    - Update scipy to 1.18.0 for the bundled OpenBLAS fixes to crashes in forked child processes.
  - Security
    - Update opencv-python-headless-noffmpeg to 4.14.0.94rc4 with libpng 1.6.59 and zlib 1.4.

- **omni.usd.schema.mujoco** (1.1.4 -> 2.0.0)

  - Changed
    - Update bundled MuJoCo schemas from MJCF converter 0.11.0 for MuJoCo 4.1.
  - Removed
    - Remove `mjc:solmix` from `MjcCollisionAPI`, matching MuJoCo 4.1; use collider priority to select contact parameters.

- **omni.usd.schema.newton** (1.5.0 -> 1.7.0)

  - Changed
    - Update bundled Newton USD schemas to 0.9.0, including actuator motors and power supplies.
  - Fixed
    - Exclude abstract Newton schema bases from PhysX property widgets while preserving their inherited properties.

---

<!-- page: overview/known_issues | Known Issues -->

# Known Issues

## General

1. On Linux, **Help** menu links may fail to open if `xdg-open` is missing. Open the URL shown in the warning in your browser. On Ubuntu, install `xdg-utils` to enable **Help** menu links.

2. On some Windows systems, you may encounter an error like the following:

   ```bash
   OSError: [WinError 126] The specified module could not be found. Error loading "C:\path\to\omni.isaac.ml_archive\pip_prebundle\torch\lib\fbgemm.dll" or one of its dependencies.
   ```

   This issue is caused by missing build tools. To resolve it, install Visual Studio 2022 and then install `MSVC v143 - VS 2022 c++ x64/86 build tools` through the Visual Studio interface.

3. The replicator *Scatter3D* OmniGraph node breaks physics when called on a stage using *world*.

4. If exiting standalone Python scripts with `Ctrl-C`, it may need to be done twice to exit.

5. If more than one asset in URDF contains the same material name, only one material is created. Regardless if the parameters in the material are different. For example, if two meshes have materials with the name “material”, one is blue and the other is red, both meshes will be either red or blue. This also applies for textured materials.

6. When using `World` or `SimulationContext` from `isaacsim.core.api` with OmniGraph, make sure the graphs are created before the World or SimulationContext are initialized.

7. Using [replicator](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/basic_functionalities.html)’s `rep.new_layer()` functionality, which creates a new layer in which to place and randomize assets, may lead to issues in simulation scenarios where these assets are used. In such cases the use of `rep.new_layer()` can be omitted.

8. Dragging and dropping an asset with default values in OmniGraph nodes should be saved with scene and reloaded before hitting `Play` to make sure all values are correctly set.

9. If randomized materials are not loaded on time for synthetic data generation the [rt_subframes](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/subframes_examples.html#subframes-examples) must be set to be at least 2.

10. [Multiple Robot ROS 2 Navigation](ROS_2.md) tutorial has high CPU usage. If you observe instances of robots colliding or experiencing localization issues, it’s likely because the Nav2 stack is unable to properly synchronize with sensor data, resulting in missed controller commands.

11. There can be many warnings and other messages when running Isaac Sim. The amount of log output can be reduced by using the following command line arguments:

    ```bash
    --/log/level=error --/log/fileLogLevel=error --/log/outputStreamLevel=error
    ```

12. Using Replicator to write to S3 buckets with the built-in backend in Windows may require setting the credentials in the environment variables instead of the AWS config files. This is because of a possible path parsing error in boto3 on Windows.

13. When running standalone examples in Windows, in some scenarios, threads may not be properly cleaned up when the application is closed. This can usually be ignored because the application will still successfully close. As a workaround, you can add multiple `standalone_app.update()` calls before calling `standalone_app.close()`.

    ```bash
    Windows fatal exception: access violation
    
    Thread 0x00000634 (most recent call first):
    ```

14. On Ubuntu 26.04, installing the native ROS 2 Lyrical CUDA buffer backend can replace NVIDIA server driver libraries. If the new libraries differ from the loaded driver, `nvidia-smi` reports a driver/library version mismatch. Before installing the backend, [preview the APT changes](ROS_2.md).

15. The ROS 2 QoS Profile OmniGraph node is unable to save custom profiles unless you manually change the *createProfile* input to “Custom” first before updating the other fields.

16. RViz2 can show black silhouettes instead of color or depth images when the **TF** display is enabled. To restore the images, turn off **TF** in the **Displays** panel.

17. In builds where ROS 2 joint-name override resolution does not honor `IsaacJointAPI` `isaac:NameOverride`, custom joint names might not appear on `/joint_states` or might not resolve through the **Isaac Joint Name Resolver** node. Use the authored USD joint prim names for control, or as a temporary legacy compatibility workaround only, author `isaac:nameOverride` on the affected joint prims. New joint assets should continue to use `IsaacJointAPI` `isaac:NameOverride`. Reserve lowercase `isaac:nameOverride` for non-joint prims and legacy compatibility. See [NameOverride Attribute](ROS_2.md).

18. **USD to URDF Exporter:**

    - The Collider meshes may be improperly included in the visuals. They can be manually removed from the URDF file.
    - The Body and Joints are authored in the URDF file in alphabetical order. They can be manually reordered in the URDF file.
    - Depending on the robot structure, some body names may be overriden due to the merging of different frames. Review the output and verify that it’s accurate.
    - The URDF exporter adds joint effort and velocity limits as *inf* when unbounded. This may make the URDF not import correctly if the URDF parser does not support *inf* values in Float.

19. The Isaac Sim asset path does not work directly with the Omniverse Kit file picker dialog. As a workaround, when using an S3 asset path with the Omniverse Kit file picker, copy and paste the path and hit `enter` instead of clicking **Select**.

20. Replicator synthetic data generation may require more subframes to be rendered for scenes with significant changes (e.g. moving objects or changing lighting conditions). See [RT Subframes Parameter](Synthetic_Data_Generation.md) and [subframes examples](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/subframes_examples.html#subframes-examples) for more information.

21. The Replicator `omni.replicator.nv.BoundingBox3D` node reports version 1 even though its inputs differ between builds. Check which inputs are available instead of relying on the node version.

22. Franka Open Drawer example is not able to open the drawer by default on Blackwell GPU, increase the `self._physics_rate` to 600 will work correctly. The issue is currently under investigation.

23. When running in standalone mode, the Replicator `CosmosWriter` might skip generating videos from the recorded frames. In this case, run a few app updates before detaching the writer to make sure the videos will be generated.

24. When using Replicator for synthetic data generation (SDG) workflows, it is recommended to set the DLSS model to Quality mode to avoid rendering artifacts. At lower resolutions (especially below 600x600), the default Performance mode may cause issues such as transparent or incorrectly rendered edges in the generated images.

    ```python
    import carb.settings
    
    # Set DLSS to Quality mode (2) for best SDG results (Options: 0 (Performance), 1 (Balanced), 2 (Quality), 3 (Auto)
    carb.settings.get_settings().set("/rtx/post/dlss/execMode", 2)
    ```

25. Starting in Isaac Sim 5.0, the full Isaac Sim experience (`isaacsim.exp.full.kit`) enables Fixed Time Stepping by default so that `SimulationApp` workflows step the timeline deterministically. As a side effect, USD scenes that contain keyframe animations and that render below the target rate (typically 60 Hz) will appear slow or choppy in the GUI, because the timeline advances by a fixed `dt` per loop tick rather than by wall-clock time. The same scenes play back smoothly in USD Composer and in Isaac Sim 4.5, which use Variable stepping. To opt the GUI into Variable stepping for animation review/authoring, launch with all three of the following flags (the third prevents the `isaacsim.core.throttling` extension from re-enabling manual mode on every Play); see [Choppy or Slow Animation Playback (Fixed Time Stepping)](Help_FAQ.md) for the full discussion.

    **Linux**

    ```bash
    ./isaac-sim.sh \
        --/app/player/useFixedTimeStepping=false \
        --/app/runLoops/main/manualModeEnabled=false \
        --/exts/isaacsim.core.throttling/enable_manualmode=false
    ```

    **Windows (Command Prompt)**

    ```bat
    .\isaac-sim.bat ^
        --/app/player/useFixedTimeStepping=false ^
        --/app/runLoops/main/manualModeEnabled=false ^
        --/exts/isaacsim.core.throttling/enable_manualmode=false
    ```

26. The DL denoiser (DLSS Ray Reconstruction) can leave white-noise speckles on materials in simple scenes, for example purple floors in the [object reconstruction assets SDG example](Synthetic_Data_Generation.md). Disable `/rtx/dldenoiser/responsiveDenoising` to switch to a different, more temporally stable RR model; the denoiser stays on. Disabling it can introduce ghosting; for SDG that randomizes materials, wait additional subframes or reset DLSS history. See [White noise on materials with the DL denoiser](Synthetic_Data_Generation.md).

    ```python
    import carb.settings
    
    carb.settings.get_settings().set("/rtx/dldenoiser/responsiveDenoising", False)
    ```

27. In Isaac Sim 6.0 and 6.1, the RTX Lidar `echoId` field is always `0`, even for multi-echo Lidar profiles that report more than one return per emitted ray. This affects the `GenericModelOutput` buffer and every consumer that forwards the field, including the RTX sensor annotators and the ROS 2 point cloud publisher. Other per-return fields such as range and intensity are unaffected. There is no workaround; a fix is planned for a later release. See [Known issue: RTX Lidar echoId is always zero](Sensors.md).

28. In Isaac Sim 6.2 and 6.3, a custom Sensor Processing Graph (SPG) node cannot use a depth sensor output as an input. If you connect one of these AOVs to an input of a custom SPG node on the same render product, SPG skips the node, and the output AOV of the node contains no data:
    - `DepthSensorDistance`
    - `DepthSensorPointCloudPosition`
    - `DepthSensorPointCloudColor`
    - `DepthSensorImager`
    - `DepthSensorOutputVisualization`
    - `DepthSensorDistance_deprecated`, `DepthSensorPointCloudPosition_deprecated`, `DepthSensorPointCloudColor_deprecated`, and `DepthSensorImager_deprecated`

    If you launch with `--/log/channels/rtx.spg.core=verbose`, the log shows `Input '<input name>' not available, skipping node '<node name>'` for each frame.

    The depth sensor outputs are correct.

    To work around this issue, read the depth sensor output with an Annotator, and process the data after capture, for example with NumPy or Warp. If the processing must run in an SPG node, use `DistanceToImagePlaneSD` as the input. This AOV does not include the disparity and noise model of the depth sensor.

29. On DGX Spark, Isaac Sim may crash when a stage contains a `RectLight` and an RTX Lidar with `aux_output_level` set to `FULL`. The crash occurs on the first rendered frame if the Lidar’s rays hit the `RectLight` while the light’s `visibleInPrimaryRay` attribute is `true`. The log shows a GPU page fault and `ERROR_DEVICE_LOST`, followed by `A GPU crash occurred. Exiting the application...`. The `BASIC` and `EXTRA` auxiliary output levels are not affected. To avoid the crash, set `aux_output_level` to `BASIC` or `EXTRA`, or set `visibleInPrimaryRay` to `false` on the `RectLight`.

30. Camera gizmos can block RTX sensor rendering. They are controlled by selecting **Show By Type > Cameras** in the viewport **eye** menu, which sets `/persistent/app/viewport/Viewport/Viewport0/scene/cameras/visible`. This setting is saved in `user.config.json`, so it persists across sessions. To work around this issue, turn off **Show By Type > Cameras** before you start the simulation, or launch Isaac Sim with `--/persistent/app/viewport/Viewport/Viewport0/scene/cameras/visible=false`.

31. Renaming or reparenting a render product, or one of its ancestor prims, after rendering starts can produce the following error:

    ```bash
    ValueError: Invalid object in Py_Graph in getWrappedGraphFromNode
    ```

    To avoid this error, finalize the prim hierarchy before rendering starts. Do not rename or reparent render products or their ancestor prims after they start rendering.

32. While the viewport displays a render product’s output (see [View a render product’s outputs in the viewport](Sensors.md)), saving the stage can write the hidden render product that the `omni.kit.render.outputs` extension creates into the stage’s root layer. This happens when `/app/hydra/renderSettings/saveUsdAttributes` is enabled, which is the default in Isaac Sim. To avoid this, select **Products > Return to camera view** before you save. If you already saved it, select **Products > Return to camera view** and save the stage again to remove it from the file.

33. When you use the `sit` behavior in `omni.anim.behavior.core`, the character’s feet may slide across the floor as the character backs up to a chair. After sitting down, the character may shift abruptly and slide backward on the seat toward the `Sit_Hips` target.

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

3. On Windows systems that run physics and rendering on different GPUs, such as DGX Station, the application can crash with `0xC0000005` during the first simulation steps. As a workaround, pass `--/physics/fabricUseGPUInterop=false`. PhysX then copies simulation results to Fabric through the CPU instead of on the GPU.

4. With `"fast_shutdown": False`, `SimulationApp` can abort at exit with `Fatal Python error: gilstate_tss_set`. As a workaround, add `"extra_args": ["--/exts/omni.ui/extensionUsageTelemetry/enabled=false"]` to the launch configuration.

---

<!-- page: migration_guides/index | Migration Guides -->

# Migration Guides

This section collects migration guides for upgrading existing Isaac Sim workflows to newer releases. Guides are grouped by the target Isaac Sim release version they help you migrate to.

---

<!-- page: migration_guides/isaac_sim_6_3/index | Isaac Sim 6.3 -->

# Isaac Sim 6.3

---

<!-- page: migration_guides/isaac_sim_6_3/ros2_humble_migration | Migrate from ROS 2 Humble to Jazzy or Lyrical -->

# Migrate from ROS 2 Humble to Jazzy or Lyrical

Isaac Sim 6.3 no longer supports ROS 2 Humble or Ubuntu 22.04. If you used Humble with 6.2, keep your working environment separate until you verify the new setup. Changing `ROS_DISTRO` alone does not convert packages built for Humble.

## Choose a distribution

- **Ubuntu 24.04:** Use Jazzy and `jazzy_ws` unless your project requires Lyrical. For Lyrical, use `lyrical_ws` with Pixi.
- **Ubuntu 26.04:** Use Lyrical and `lyrical_ws`. Pixi provides Python 3.12 for the simulator. Run native Ubuntu 26.04 ROS packages in separate processes.
- **Windows 11:** Start with Jazzy and `jazzy_ws` in Pixi. If your project requires Lyrical, use `lyrical_ws` in Pixi instead.

## Move your packages

1. Check that your dependencies support the target distribution before you switch.
2. Remove Humble setup commands from the shell startup files and launch scripts for the new environment. Check for `/opt/ros/humble`, `humble_ws`, and explicit `ROS_DISTRO=humble` settings.
3. Open a clean terminal. In [ROS 2 installation](Installation.md), select your platform and target distribution.
4. If you only use default interfaces, you can use the bundled ROS libraries without rebuilding a simulator workspace. Install the target distribution separately for external nodes. If you have no custom packages, skip only the package migration steps below. If you use Pixi, complete [Build the ROS workspace](Installation.md) before you launch, even for default interfaces.
5. For custom packages, start with a fresh checkout of the 6.3 ROS workspaces. Copy only your own package sources from `humble_ws/src` into `jazzy_ws/src` or `lyrical_ws/src`. Do not copy `build`, `install`, or `log` directories. If the destination already contains the package, apply your changes to the new version instead of copying a second package.
6. Update distribution-specific dependencies and paths in your package manifests, launch files, and scripts. For Pixi, run `pixi add <package-name>` in the target workspace for each missing dependency. Replace `<package-name>` with the package name. Pixi updates both `pixi.toml` and `pixi.lock`.
7. Follow [Build the ROS workspace](Installation.md) to rebuild your packages for the target distribution. Custom interfaces loaded by the simulator require Python 3.12. Rebuild the same interface definitions for external nodes.

## Launch and verify

1. Follow [Launch the simulator](Installation.md) for your configuration. With Pixi, wait for `pixi run build` to finish before opening new terminals in the workspace. Keep `pixi run zenoh` running in one terminal and launch `pixi run sim` in another.
2. Follow [Verify the connection](Installation.md). Check that timestamps on `/clock` advance during playback. If no messages arrive, check that the simulator and external nodes use the same middleware and `ROS_DOMAIN_ID`.
3. Run your application and verify that the bridge exchanges messages with your external nodes.

## Example: verify a Humble message in Lyrical

This example uses the `custom_message` package from `humble_ws/src` in 6.2. The 6.3 workspace already includes the same `SampleMsg` definition in `lyrical_ws/src/custom_message/msg/SampleMsg.msg`. If you modified the Humble definition, transfer your field changes before you build.

1. Set up Lyrical with Pixi as described in [ROS 2 installation](Installation.md). From `lyrical_ws`, run `pixi run build` and wait for it to finish.

2. In a new terminal in `lyrical_ws`, check the rebuilt interface:

   ```console
   $ pixi run ros2 interface show custom_message/msg/SampleMsg
   std_msgs/String my_string
       string data
   int64 my_num
   ```

   The output above shows the unmodified message. Check for any fields you added.

3. Start the Zenoh router and simulator as described in [Launch and verify](Release_Notes.md).

4. Create an Action Graph as in [ROS 2 Generic Publisher and Subscriber](ROS_2.md). Connect **On Playback Tick** to **ROS2 Publisher**.

5. Set **messagePackage** to `custom_message`, **messageSubfolder** to `msg`, and **messageName** to `SampleMsg`. Set **topicName** to `/migration_test` and the generated **my_num** input to `42`.

6. Press **Play**. In the external terminal in `lyrical_ws`, run:

   ```text
   pixi run ros2 topic echo /migration_test custom_message/msg/SampleMsg --once
   ```

   Look for `my_num: 42`. This confirms that the external node received the custom message from the bridge.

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
| `FrankaOpenDrawerPolicy` | `RobotPolicyRunner(get_franka_spec(), prim_path=..., task_state_provider=make_franka_task_state_provider(cabinet, env_config))` |

For Franka, load `env_config` with `PolicyEnvConfig.from_file(get_franka_spec().engines[engine].env_config_path)`, where `engine` is `"physx"` or `"newton"`. Create the cabinet with its `Isaac_Lab_Settings` physics variant and create the physics scene before playback. After `runner.spawn()`, call `runner.apply_scene_properties({"cabinet": cabinet})` while stopped to apply the exported startup materials and PhysX force-integration setting. `franka_standalone.py` runs the `FrankaExample` sample; its `setup_scene` and `on_physics_step` methods in `isaacsim/robot/policy/examples/interactive/franka/franka_example.py` show the complete scene setup, including Newton solver configuration and episode resets.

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

Use the Isaac Lab checkout and training environment for your policy. For the Isaac Lab 3.0 CLI workflow, see [Export a policy from Isaac Lab](Isaac_Lab.md).

For an already-defined manager-based Isaac Lab task, run the exporter from the Isaac Lab checkout. Replace `Isaac-Velocity-Flat-Anymal-D-v0` with your task ID and `policy_export` with your output directory.

**Linux**

```bash
./isaaclab.sh -p scripts/environments/export_io_descriptors.py --task Isaac-Velocity-Flat-Anymal-D-v0 --output_dir policy_export
```

**Windows (Command Prompt)**

```winbatch
.\isaaclab.bat -p scripts\environments\export_io_descriptors.py --task Isaac-Velocity-Flat-Anymal-D-v0 --output_dir policy_export
```

The exporter writes `IO_descriptors.yaml` in the output directory. To request the descriptor during training, add `--export_io_descriptors` to your training command.

**Linux**

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Flat-Anymal-D-v0 --export_io_descriptors
```

**Windows (Command Prompt)**

```winbatch
.\isaaclab.bat -p scripts\reinforcement_learning\rsl_rl\train.py --task Isaac-Velocity-Flat-Anymal-D-v0 --export_io_descriptors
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
        "isaac_sim_6_0/removed_tools_and_replacements",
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
from pathlib import Path

from isaacsim.replicator.mobility_gen.impl.writer import MobilityGenWriter

writer = MobilityGenWriter(str(Path.home() / "isaacsim_data" / "mobility_gen_recording"))
```

Isaac Sim 6.0:

```python
from pathlib import Path

from isaacsim.replicator.experimental.mobility_gen import MobilityGenWriter

writer = MobilityGenWriter(str(Path.home() / "isaacsim_data" / "mobility_gen_recording"))
```

If your robot classes use the packaged examples, continue enabling `isaacsim.replicator.mobility_gen.examples` alongside the experimental core extension.

Recordings made with Isaac Sim 5.x store robot state in `state/common/*.npy` files (pickled Python dicts). Starting with Isaac Sim 6.0, MobilityGen switched to `state/common/*.npz` (named NumPy arrays). The reader only supports the new format, so convert older recordings before replay.

Work on a copy of recordings you trust. The converter loads the pickled data and replaces each old state file in place. Run it from the Isaac Sim installation directory, using Command Prompt for the Windows example.

**Linux**

```bash
./python.sh \
    standalone_examples/replicator/mobility_gen/migrate_recordings.py \
    ~/MobilityGenData/recordings --recursive
```

**Windows**

```bat
.\python.bat ^
    standalone_examples\replicator\mobility_gen\migrate_recordings.py ^
    "%USERPROFILE%\MobilityGenData\recordings" --recursive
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

**Note**

This guide covers package changes in 6.0. For the distribution change in 6.3, see [Migrate from ROS 2 Humble to Jazzy or Lyrical](Release_Notes.md).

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

**Note**

Starting with Isaac Sim 6.3, most standalone benchmark scripts end the loading phase with `finish_loading` instead of passing `warmup_frames` to the benchmark phase. `finish_loading` runs a fixed warmup during loading and then starts the benchmark phase. Its own `warmup_frames` argument sets the minimum number of paused updates before paused readiness can complete (default 15), not the warmup length. `set_phase(..., warmup_frames=N)` still works for phases that you start yourself. For details, refer to [How benchmarks start measuring](Isaac_Sim_Benchmarks.md).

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
| `isaacsim.examples.extension` | Isaac Sim 6.0 deprecates this extension. Generate new extensions from repo templates. | [CLI extension templates](Templates.md) |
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

Version 0.x used `sdg_scheduler.py`. Version 1.x uses `actor_sdg.py`. See [Running from Script](Synthetic_Data_Generation.md) for the current Linux and Windows commands and configuration requirements. The `--save_usd` flag from the old script is no longer documented as a script argument.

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
