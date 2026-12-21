# Release Notes

Source: Isaac Sim 6.1.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.1.0/)

- Release Notes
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
- Cortex behavior workflow migration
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

<!-- page: overview/release_notes | Release Notes -->

# Release Notes

## 6.1.0 GA

### Release highlights

#### General

- Updated Isaac Sim to Kit SDK 110.3.0.
- Added `active_cuda_gpus` to `SimulationApp` for selecting renderer GPUs by CUDA device order, and reduced the default CPU thread limit from 32 to 16.

#### PhysX and Newton

- Updated the experimental Newton integration to Newton 1.5.0.
- Added support for Newton solvers, including Vertex Block Descent (VBD) and Extended Position-Based Dynamics (XPBD).
- Added support for hydroelastic contacts.
- Added UI workflows for authoring robots with MuJoCo and Newton schemas.
- Expanded the tensor APIs to improve parity with the PhysX backend and interoperability between PhysX and Newton.
- Fixed usability issues and narrowed behavioral gaps between the Newton and PhysX backends.

#### Synthetic data generation

##### Perception data generation (Replicator)

- Added a synthetic data generation (SDG) example that uses NVIDIA 3D Object Reconstruction assets.
- Migrated the UR10 palletizing and behavior-randomizer examples to Replicator functional APIs and `isaacsim.core` APIs.

##### Action and event data generation

- **Actor simulation and synthetic data generation** (`isaacsim.replicator.agent`)
  - Added explicit spawn positions and orientations for pinning character and robot start poses. You can edit these values in the group panels.
  - Made sensor-group placement optional and added the `push_cart` sample configuration.
  - Added a visual-noise and image-degradation example that uses RTX post-processing.
  - Updated robot animation through Fabric with `isaacsim.anim.robot`.
- **Object simulation and synthetic data generation** (`isaacsim.replicator.object`)
  - Improved bin packing with gravity-stable placement, more diverse layouts, and an optional fill ratio.
  - Improved annotator output stability and compatibility with Kit SDK 110.
- **Physical-space event generation** (`isaacsim.replicator.incident`)
  - Included spill liquids in semantic-segmentation output.
- **Vision language model (VLM) scene captioning** (`isaacsim.replicator.caption`)
  - Improved camera selection and exposed caption-model settings in both the UI and `CaptionAPI`.
- **AI-based behavior tree generation** (`omni.ai.behavior_tree_gen`)
  - Improved scenario-planning and tree-generation accuracy and stability.
- **AI-based scene generation** (`omni.ai.langchain.agent.chat_iro`)
  - Added support for user-supplied models and endpoints, including OpenAI-compatible endpoints and self-hosted NVIDIA NIM deployments.
- **Sensor placement and calibration** (`isaacsim.sensors.rtx.placement` and `isaacsim.sensors.rtx.calibration`)
  - Improved the accuracy of maximum-coverage camera placement.
- Added eleven Action and Event Data Generation agent skills under `skills/` for run planning, configuration sweeps, camera placement, incident events, bin packing, and scene captioning.
- Added telemetry to the Action and Event Data Generation toolsets for monitoring system efficiency and behavioral trends.

##### Teleoperation synthetic data generation

- Added physics-velocity locomotion, MCAP recording and replay, configuration-driven floating grippers, shared Kit OpenXR and CloudXR sessions, and Windows support for non-VR and debug workflows.
- Added typed live and MCAP input providers and cross-platform capability discovery.

#### Robots

- Added the SO-101 System Identification (SysID) and Clearpath A300, J100, and DO100 robots.
- Expanded the URDF and MJCF importers to import additional Newton parameters.
- Improved URDF Exporter reliability through numerous bug fixes.
- Expanded the Gain Tuner to support the PhysX and Newton backends, tune Newton actuators, and edit advanced joint-drive parameters.
- Added beta System Identification tools for headless and interactive optimization of robot simulation parameters.
- Expanded exported robot-policy deployment with ONNX support, exported actuator configurations, observation history, and PhysX and Newton examples.
- Added the Virtual Gantry runtime, schema, and UI for suspending robots during bring-up and policy testing with PhysX or Newton.

#### Sensors

##### Cameras and depth sensors

- Added a camera-authoring tutorial that demonstrates how to create a reusable camera asset with lens distortion, tick rate, resolution, and supported outputs. You can add the resulting asset to robots or environments for synthetic data generation and software-in-the-loop (SIL) workflows.
- Updated `SingleViewDepthSensor` to wrap depth sensors that use existing, user-defined render products.
- Expanded the sensor-catalog documentation for SICK and Luxonis assets.
- Fixed several issues in the `RtxCamera` and `CameraSensor` APIs.

##### RTX non-visual sensors

- Added the Sensor Processing Graph (SPG) authoring API.
- Added viewport coloring of RTX LiDAR and Radar point clouds by metadata, such as intensity and radial velocity.
- Reduced or eliminated CUDA errors when running different sensor modalities or tick rates and during extended simulations.
- Fixed several issues in the `isaacsim.sensors.experimental.rtx` APIs.
- Added Newton support for inertial measurement unit (IMU) and contact sensors and improved the correctness and performance of contact, effort, and inertial sensors.

#### Bridges

##### ROS 2

- Added ROS 2 Control support with the new `isaacsim.ros2.control` extension. Its in-process, physics-driven Controller Manager supports ROS 2 Humble and Jazzy, PhysX and Newton, multiple robots, sensors, mimic joints, and generated URDFs.
- Added aggregation of compatible transform (TF) publishers into a single merged `TFMessage` per frame, reducing the number of ROS 2 publish calls.
- Added automatic bundled ROS 2 environment setup to Python launchers. Use `--no-ros-env` to opt out.
- Added ROS 2 High Efficiency Video Coding (HEVC)/H.265 compressed RGB image publishing with hardware-accelerated encoding.
- Added public point-cloud utilities.

##### Isaac Sim ROS Workspaces repository

- Migrated repository-owned launch files from Python to XML.
- Expanded Pixi support to include ROS 2 Humble, AArch64, example interfaces, and Greenwave Monitor.
- Added ROS 2 Control and MoveIt 2 demos for the UR10 with ROS 2 Humble and Jazzy.
- Added launch-time Isaac Sim Python scripting.
- Added automatic H.264 and HEVC image decoding.
- Fixed Ackermann conversion, H1 IMU integration, ROS 2 Control startup, Windows scripts, and Pixi environment isolation.
- Upgraded Docker builds, ROS key handling, dependencies, and continuous integration coverage across supported ROS and Ubuntu combinations.

##### ZeroMQ

- Added an example extension that demonstrates communication between Isaac Sim and an external process through ZeroMQ.
- Added ZeroMQ OmniGraph publish and subscribe nodes and moved the shared protobuf schemas to `isaacsim.zmq.protos`.

#### Docker

- Added an [opt-in workflow](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_container.html#isaac-sim-container-ext-hot-reload) for hot-reloading bind-mounted Python extensions during container development.
- Added a persistent Kit shader-cache mount across container runs.
- Added guidance for configuring writable host bind mounts for the rootless container user.

#### Live streaming

- Updated the Docker Compose WebRTC viewer to use the React-based Omniverse Web SDK sample.

#### Motion generation

- Ported the differential-drive, Ackermann, and holonomic controllers in `isaacsim.robot_motion.controllers` to the `BaseController` API for a consistent controller interface.
- Added reusable Franka and UR10 manipulation examples.

#### SimReady asset catalog

- Expanded the SimReady asset library to 1,533 assets, including a large collection of hospital assets.
- Added license-attribution files to most assets to define their supported uses.
- Added [Asset Region Profiles](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/accessing_assets.html) for faster and easier access to SimReady assets, and updated the default asset root for the Isaac Sim 6.1 catalog.
- Added license and owner metadata to asset packages.

#### Common changes

The following repository-wide changes affect many extensions and are listed once instead of being repeated in every extension entry:

- Migrated robot asset references from `Isaac/Robots/` to the multiphysics-ready assets under `Isaac/Robots_Multiphysics/`.
- Renamed C++ headers from `.h` to `.hpp`. Update downstream include directives.
- Defined supported package-root Python APIs explicitly, removed lifecycle implementation classes from generated API documentation, and updated cross-extension imports to use supported public entry points.
- Split several reusable components into independently packaged wheels or extensions, including Asset Transformer, robot schemas, robot-motion schemas, Gain Tuner UI, Python Server UI, and ZeroMQ protobuf schemas.

#### Breaking changes and deprecations

| Change | Action required | Removed in |
| --- | --- | --- |
| Renamed C++ headers from `.h` to `.hpp`. | Update downstream include directives. | 6.1.0 |
| Removed Robot Poser kinematics, math, and inverse kinematics APIs from `isaacsim.robot.schema`. | Import these APIs from `isaacsim.robot.poser`. | 6.1.0 |
| Replaced `PolicyController` and the articulation-owning policy classes in `isaacsim.robot.policy.examples`. | Use `PolicySpec`, `RobotPolicyRunner`, and the matching bundled policy specification. The old import paths remain as migration shims, but constructing the classes raises a `RuntimeError` with replacement code. See the [Robot Policy Examples migration guide](https://docs.isaacsim.omniverse.nvidia.com/latest/migration_guides/isaac_sim_6_1/robot_policy_examples.html). | 6.1.0 |
| Moved the physics, joint, drive, robot-schema, and material validation rules out of `isaacsim.asset.validation`. | Use the corresponding SimReady foundation validation tiers, which are now the single source of truth for these rules. | 6.1.0 |
| Changed teleoperation grasp-target units to degrees for revolute joints and stage linear units for prismatic joints. | Convert revolute grasp-target values that previously used radians to degrees. | 6.1.0 |
| Changed the Gain Tuner natural-frequency conversion APIs to require `is_angular` and renamed `*_revolute_position` functions to `*_position_drive`. | Pass the drive’s stored-gain convention through `is_angular` and update calls to use the new function names. | 6.1.0 |
| Moved the ZeroMQ protobuf schemas and generated bindings out of `isaacsim.zmq.core`. | Import message classes from `isaacsim.zmq.protos`. | 6.1.0 |
| Removed the ROS 1 transform listener from `isaacsim.ros2.tf_viewer`. | Use the ROS 2 transform listener. | 6.1.0 |
| Removed schema-backed fields from `MuJoCoSolverConfig` and `XPBDSolverConfig`. | Configure solver properties on the Newton physics scene. | 6.1.0 |
| Deprecated the `read_gravity` argument on `IMUSensor.get_sensor_reading` and `IMUSensor.get_data` and the matching `readGravity` OmniGraph input. | Remove the argument or input and consume the specific force reported by the IMU. | Not specified. |
| Deprecated `EffortSensor.update_dof_name` and `EffortSensor.change_buffer_size`. | Construct a new `EffortSensor` for the target joint path. | 7.0.0 |
| Removed the retired SICK TiM781 sensor asset. | Use the SICK picoScan100 family. | 6.1.0 |

#### Known issues

For known issues, see [Known Issues](https://docs.isaacsim.omniverse.nvidia.com/latest/overview/known_issues.html).

### Kit SDK version

Changed: 110.1.2 -> 110.3.0

### Kit SDK dependency version changes

#### Added

- omni.cip.deploy.ui: 1.3.1
- omni.cip.mega.deploy.ui: 1.1.2
- omni.cip.mega.mcp: 2.1.4
- omni.cip.mega.mcp.pip_prebundle: 0.1.0
- omni.cip.waypoints: 2.1.4

#### Changed

- isaacsim.anim.robot.core: 1.4.2 -> 1.4.4
- isaacsim.app.compatibility_check: 1.1.4 -> 1.1.6
- isaacsim.exp.full: 6.0.1 -> 6.1.0
- isaacsim.kit.xr.teleop.bridge: 1.1.2 -> 1.1.4
- isaacsim.replicator.agent.core: 1.6.8 -> 1.7.9
- isaacsim.replicator.agent.ui: 1.0.36 -> 1.2.0
- isaacsim.replicator.caption.core: 0.7.10 -> 0.7.13
- isaacsim.replicator.incident.core: 0.11.8 -> 0.11.11
- isaacsim.replicator.object.core: 0.11.12 -> 0.11.16
- isaacsim.sensors.rtx.calibration: 0.3.10 -> 0.3.11
- isaacsim.sensors.rtx.placement: 0.16.10 -> 0.16.14
- isaacsim.util.debug_draw: 3.2.3 -> 3.2.6
- isaacsim.xr.input_devices: 1.0.4 -> 1.1.4
- omni.ai.behavior_tree_gen.bridge: 1.0.4 -> 1.0.8
- omni.ai.behavior_tree_gen.core: 1.0.2 -> 1.0.6
- omni.ai.langchain.agent.chat_iro: 2.2.11 -> 2.2.15
- omni.anim.asset: 110.1.0 -> 110.3.0
- omni.anim.behavior.bundle: 110.1.0 -> 110.3.0
- omni.anim.behavior.core: 110.1.4 -> 110.3.5
- omni.anim.behavior.schema: 110.1.0 -> 110.3.0
- omni.anim.behavior.tree: 110.1.3 -> 110.3.0
- omni.anim.behavior.ui: 110.1.4 -> 110.3.0
- omni.anim.curve.core: 1.6.0 -> 1.6.1
- omni.anim.graph.bundle: 110.1.1 -> 110.3.0
- omni.anim.graph.core: 110.1.2 -> 110.3.0
- omni.anim.graph.schema: 110.1.1 -> 110.3.0
- omni.anim.graph.ui: 110.1.2 -> 110.3.0
- omni.anim.navigation.bundle: 110.1.0 -> 110.3.0
- omni.anim.navigation.core: 110.1.4 -> 110.3.0
- omni.anim.navigation.schema: 110.1.0 -> 110.3.0
- omni.anim.navigation.ui: 110.1.1 -> 110.3.0
- omni.anim.retarget.bundle: 110.1.0 -> 110.3.0
- omni.anim.retarget.core: 110.1.0 -> 110.3.0
- omni.anim.retarget.preview: 110.1.0 -> 110.3.1
- omni.anim.retarget.ui: 110.1.0 -> 110.3.0
- omni.anim.skelJoint: 110.1.0 -> 110.3.1
- omni.asset_validator.core: 1.19.3 -> 1.20.1
- omni.asset_validator.ui: 1.19.3 -> 1.20.1
- omni.behavior.scripting.bundle: 110.1.0 -> 110.3.0
- omni.behavior.scripting.core: 110.1.0 -> 110.3.0
- omni.behavior.scripting.ui: 110.1.0 -> 110.3.0
- omni.behavior.tree.bundle: 110.1.0 -> 110.3.0
- omni.behavior.tree.core: 110.1.9 -> 110.3.0
- omni.behavior.tree.schema: 110.1.0 -> 110.3.0
- omni.behavior.tree.ui: 110.1.12 -> 110.3.0
- omni.cip.core: 2.0.23 -> 2.1.5
- omni.cip.mega: 2.0.18 -> 2.1.4
- omni.cip.mega.occupancy_map_ui: 2.0.7 -> 2.1.2
- omni.cip.mega.scenario_payload_ui: 2.0.6 -> 2.1.1
- omni.cip.mega.ui: 2.0.18 -> 2.1.4
- omni.cip.mega.waypoints_ui: 2.0.5 -> 2.1.4
- omni.cip.pip: 2.0.5 -> 2.1.2
- omni.cip.ui: 2.0.5 -> 2.1.2
- omni.cip.workspace: 2.0.3 -> 2.1.2
- omni.cip.wrapp_ui: 2.0.2 -> 2.1.1
- omni.convexdecomposition: 110.1.13 -> 110.3.2
- omni.cuopt.examples: 1.4.2 -> 1.4.4
- omni.cuopt.service: 1.3.3 -> 1.3.5
- omni.cuopt.visualization: 1.4.2 -> 1.4.3
- omni.flowusd: 110.0.3 -> 110.0.4
- omni.graph.window.core: 3.10.4 -> 3.10.5
- omni.kit.asset_converter: 6.0.1 -> 6.0.5
- omni.kit.browser.folder.core: 2.0.2 -> 2.0.3
- omni.kit.browser.material: 1.6.5 -> 1.6.6
- omni.kit.converter.cad: 209.4.0 -> 209.5.2
- omni.kit.converter.common: 510.1.3 -> 511.0.0
- omni.kit.converter.dgn: 510.1.5 -> 510.1.7
- omni.kit.converter.dgn_core: 512.3.3 -> 513.0.0
- omni.kit.converter.gsplat: 0.1.14 -> 0.1.16
- omni.kit.converter.hoops: 510.3.0 -> 510.4.1
- omni.kit.converter.hoops_core: 511.3.2 -> 512.0.0
- omni.kit.converter.jt: 509.1.2 -> 509.1.4
- omni.kit.converter.jt_core: 510.1.1 -> 511.0.0
- omni.kit.environment.core: 1.4.2 -> 1.4.3
- omni.kit.graph.delegate.default: 1.2.5 -> 1.2.6
- omni.kit.livestream.app: 10.1.1 -> 10.3.1
- omni.kit.livestream.core: 10.2.1 -> 10.4.0
- omni.kit.livestream.messaging: 1.3.0 -> 1.3.3
- omni.kit.livestream.rtsp: 10.2.3 -> 10.4.1
- omni.kit.livestream.webrtc: 10.3.2 -> 10.7.0
- omni.kit.pointclouds: 1.6.14 -> 1.6.15
- omni.kit.profiler.tracy: 1.2.0 -> 1.2.1
- omni.kit.property.physics: 110.1.13 -> 110.3.2
- omni.kit.stage_column.variant: 1.0.20 -> 1.0.21
- omni.kit.thumbnails.mdl: 1.0.28 -> 1.2.0
- omni.kit.timeline.minibar: 1.2.13 -> 1.3.1
- omni.kit.tool.asset_importer: 6.0.1 -> 6.0.2
- omni.kit.tool.measure: 200.0.12 -> 200.0.14
- omni.kit.tool.remove_unused.controller: 0.2.0 -> 0.3.1
- omni.kit.variant.editor: 107.5.8 -> 107.5.10
- omni.kit.waypoint.core: 1.6.9 -> 1.6.10
- omni.kit.widget.timeline: 107.0.2 -> 107.0.4
- omni.kit.widgets.custom: 1.1.2 -> 1.1.3
- omni.kit.window.material_graph: 2.2.0 -> 2.2.1
- omni.kit.window.movie_capture: 3.0.1 -> 3.0.9
- omni.kit.window.section: 107.1.4 -> 107.2.0
- omni.mega.schema: 2.0.5 -> 2.1.0
- omni.metropolis.agent_registry: 0.1.2 -> 0.1.4
- omni.metropolis.utils: 1.1.2 -> 1.1.3
- omni.physics: 110.1.13 -> 110.3.2
- omni.physics.isaacsimready: 110.1.13 -> 110.3.2
- omni.physics.physx: 110.1.13 -> 110.3.2
- omni.physics.physx.ui: 110.1.13 -> 110.3.2
- omni.physics.stageupdate: 110.1.13 -> 110.3.2
- omni.physics.tensors: 110.1.13 -> 110.3.2
- omni.physics.ui: 110.1.13 -> 110.3.2
- omni.physx: 110.1.13 -> 110.3.2
- omni.physx.asset_validator: 110.1.13 -> 110.3.2
- omni.physx.bundle: 110.1.13 -> 110.3.2
- omni.physx.camera: 110.1.13 -> 110.3.2
- omni.physx.cct: 110.1.13 -> 110.3.2
- omni.physx.commands: 110.1.13 -> 110.3.2
- omni.physx.cooking: 110.1.13 -> 110.3.2
- omni.physx.demos: 110.1.13 -> 110.3.2
- omni.physx.fabric: 110.1.13 -> 110.3.2
- omni.physx.foundation: 110.1.13 -> 110.3.2
- omni.physx.gpu: 110.1.13 -> 110.3.2
- omni.physx.graph: 110.1.13 -> 110.3.2
- omni.physx.pvd: 110.1.13 -> 110.3.2
- omni.physx.supportui: 110.1.13 -> 110.3.2
- omni.physx.tensors: 110.1.13 -> 110.3.2
- omni.physx.tests: 110.1.13 -> 110.3.2
- omni.physx.tests.visual: 110.1.13 -> 110.3.2
- omni.physx.ui: 110.1.13 -> 110.3.2
- omni.physx.vehicle: 110.1.13 -> 110.3.2
- omni.replicator.core: 1.13.27 -> 1.13.36
- omni.replicator.nv: 1.1.1 -> 1.1.6
- omni.scene.optimizer.analysis: 110.1.0 -> 110.2.1
- omni.scene.optimizer.bundle: 110.1.0 -> 110.2.1
- omni.scene.optimizer.core: 110.1.0 -> 110.2.1
- omni.scene.optimizer.ui: 110.1.0 -> 110.2.1
- omni.scene.optimizer.validators: 110.1.0 -> 110.2.1
- omni.services.client: 0.5.6 -> 0.5.9
- omni.services.convert.asset: 510.0.2 -> 510.0.4
- omni.services.convert.cad: 508.0.4 -> 508.0.6
- omni.services.core: 1.11.0 -> 1.12.0
- omni.services.facilities.monitoring.metrics: 0.3.1 -> 0.3.2
- omni.services.pip_archive: 0.18.7 -> 0.18.14
- omni.simready.content.browser: 0.3.7 -> 0.3.8
- omni.usd.fileformat.pts: 110.0.2 -> 110.0.3
- omni.usd.metrics.assembler.physics: 110.1.13 -> 110.3.2
- omni.usd.schema.physx: 110.1.13 -> 110.3.2
- omni.usdex.libs: 2.2.2 -> 2.3.0
- omni.usdphysics: 110.1.13 -> 110.3.2
- omni.usdphysics.ui: 110.1.13 -> 110.3.2
- omni.warp.core: 1.13.0 -> 1.16.0

### Extensions

This section lists notable functional changes—new APIs, behavior changes, deprecations, removals, and bug fixes that affect users. All new extensions are listed; internal maintenance, documentation-only changes, and test-only changes to existing extensions are omitted.

- **isaacsim.asset.exporter.urdf** (2.0.5 -> 2.2.6)

  - Added
    - Export `NewtonMassAPI` `newton:inertia` tensor directly to URDF `<inertia>`, taking precedence over principal-axis reconstruction.
    - Material export: read OmniPBR/MDL parameters (diffuse, roughness, metallic, emissive) from the `.mdl` source (resolved against its authoring layer) when not authored as USD shader inputs; USD inputs take precedence.
    - Write roughness/metallic to `.mtl` (`Pr`/`Pm`) and bake a diffuse texture’s average color into `Kd`, so material appearance round-trips on reimport.
    - `UsdToUrdfConverter.convert`: add a callback for modifying the completed URDF XML before it is written.
    - `UsdToUrdfConverter`: optionally export colliding site ghost links with numeric suffixes.
  - Changed
    - Pinned `usd-exchange` to 2.3.0 for reproducible standalone installs.
  - Fixed
    - Apply composed parent and robot scale to exported primitive geometry dimensions.
    - Classify visual/collision meshes by computed (inherited) purpose.
    - Export X-axis and Y-axis cylinder and capsule orientations correctly.
    - Export native USD joint effort limits using PhysX DriveAPI `maxForce` when available, falling back to the `urdf:limit:effort` attribute otherwise.
    - Export unbounded USD revolute joints (`±inf` limits) as URDF continuous joints.
    - Ignore unauthored or non-finite PhysX DriveAPI `maxForce` values when exporting URDF joint effort limits.
    - Imported joint friction as `newton:friction` instead of `physxJoint:jointFriction`.
    - Re-apply the root prim’s world **scale** (the component that `GetInverse()` removes) to the frame-relative transforms, so it propagates to all links.
    - Read joint velocity limits from canonical `newton:velocityLimit` metadata while preserving finite legacy `urdf:limit:velocity` values for backward compatibility.
    - Rebase the physical root link’s transform relative to the robot prim so ancestor Xform offsets no longer leak into exported joint origins.
    - Reconstruct products of inertia correctly from rotated USD principal axes.
    - Robustness: strip scale from stored link frames, so an inherited scale cannot cancel the re-applied root scale.
    - Skip geometry-bearing Xforms spuriously tagged `IsaacSiteAPI`.
    - Skip site ghost links whose resolved name matches an existing URDF link (for example, multiphysics UR10e `base_link/base_link`).
    - `_fmt`: use significant-figure formatting so tiny valid inertias (~1e-10) are preserved instead of rounded to `0`.
    - `export_duplicate_ghost_links`: rename site links that collide with their parent link name instead of always skipping them.

- **isaacsim.asset.exporter.urdf.ui** (1.0.2 -> 1.0.6)

  - Fixed
    - Preserve temporary PhysX-computed mass properties until URDF conversion completes.

- **isaacsim.asset.gen.omap** (2.3.3 -> 2.3.5)

  - Fixed
    - Clear the octree before the generation guards so a failed run cannot return the previous run’s data.
    - Log an error instead of crashing when generating a map or updating the visualization with no stage attached.
    - Raise a Python error instead of crashing when constructing a `Generator` with an unknown stage id.
    - Re-resolve the physics scene on each `generate2d`/`generate3d` call so a generator survives stage replacement.
    - Reference count the scripting interface so one holder’s release no longer invalidates others.

- **isaacsim.asset.gen.omap.ui** (2.6.2 -> 2.6.5)

  - Changed
    - Replaced `omni.physx.scripts.utils` (`setCollider`/`removePhysics`) usage with `isaacsim.core.experimental.utils.physics` helpers.
  - Fixed
    - Skip image generation when the occupancy map is empty, so a stale image or ROS config cannot be saved.

- **isaacsim.asset.importer.mjcf** (3.10.1 -> 3.12.1)

  - Changed
    - Updated MuJoCo to 3.11.0, `newton-usd-schemas` to 0.4.1, and `mujoco-usd-converter` to 0.5.0, and pinned `usd-exchange` to 2.3.0.

- **isaacsim.asset.importer.mjcf.ui** (1.4.4 -> 1.4.7)

  - Added
    - Added an option to reference imported USDs into the current stage via `stage_utils.add_reference_to_stage`.

- **isaacsim.asset.importer.urdf** (3.11.2 -> 3.11.10)

  - Changed
    - Updated `urdf-usd-converter` to 0.3.2.
    - Pinned `usd-exchange` to 2.3.0 for reproducible standalone installs.
  - Fixed
    - Author a playback range when an imported robot provides no time-code range.
    - Imported joint friction as `newton:friction` instead of `physxJoint:jointFriction`.
    - Preserve XML comments during fixed-joint merging and relative mesh path rewriting.
    - Removed the standalone dependency on `isaacsim.core.experimental` when authoring default time-code ranges.
    - Resolve package mesh URIs after fixed-joint merging.

- **isaacsim.asset.importer.urdf.ui** (1.4.3 -> 1.4.6)

  - Added
    - Added an option to reference imported USDs into the current stage via `stage_utils.add_reference_to_stage`.

- **isaacsim.asset.importer.utils** (1.8.1 -> 1.9.1)

  - Added
    - Added `MjcJointAPI` support to joints.
    - PhysX-to-MJC conversion now completes joints that already have `MjcJointAPI` applied (previously skipped): it authors the `mjc:*` attributes and (re)creates the `MjcActuator`, keeping re-runs idempotent.
    - `MjcActuator` names no longer collide when joints share a leaf name across the hierarchy (for example `/robot/arm/joint1` and `/robot/leg/joint1`). The colliding actuator is now given a unique full-path-based name with a warning instead of being silently dropped or overwritten.
  - Changed
    - Load `isaacsim.asset.importer.utils` from its own projected prebundle of the shared `isaacsim-asset` wheel.
    - Updated the pip wheel to use `usd-optimize` 1.1 without requiring Kit.
    - Added support for Scene Optimizer Core 110.2.1 when merging meshes.
    - Updated imports from `omni.scene.optimizer` to `usd_optimize`.
  - Removed
    - Removed deprecated `urdf:limit:velocity` to `physxJoint:maxJointVelocity` conversion. The upstream converter now authors `newton:velocityLimit` directly.
  - Fixed
    - Fixed-base detection treats a joint as a world anchor when `body1` is an articulation rigid body and `body0` is unset or non-rigid; joints with `body1` empty are ignored.
    - Preserve inherited collision purposes during mesh merging and use world-anchoring joints (any physics joint type) as fixed-base articulation roots.

- **isaacsim.asset.transformer** (1.2.5 -> 6.1.0)

  - Changed
    - Load `isaacsim.asset.transformer` from the independently built `isaacsim-asset` wheel while preserving existing imports.

- **isaacsim.asset.transformer.rules** (1.7.10 -> 1.7.18)

  - Added
    - New URL-safe path helpers in `utils` for `omniverse://` handling.
    - `InterfaceConnectionRule`: new `clear_default_variant_sets` param to leave listed variant sets unselected. `isaacsim_structure.json` uses it for `Physics`.
    - `PhysxToMjcConversionRule` converts PhysX joints and articulations to MuJoCo/Newton schemas with the `physx_to_mjc_conversion.json` profile. It edits the working stage in place or authors the conversion into a separate overlay layer when `destination` is a USD file.
  - Changed
    - Updated `isaacsim_structure.json` so it does not select a default PhysX variant.
    - Pinned `usd-exchange` to 2.3.0 for reproducible standalone installs.
    - `physx_asset_to_mjc` no longer expands D6/spherical joints; it warns and leaves them untouched to preserve the articulation structure.
  - Fixed
    - Preserve relationship target order during prim routing, keeping MuJoCo fixed-tendon coefficients associated with the correct joints.
    - Removed routed PhysX drive and joint-state schemas from MuJoCo overlays.
    - `FlattenRule` no longer leaks source paths into generated layers.
    - `InterfaceConnectionRule._generate_folder_variants` now only sets a default variant selection when the requested variant exists in the variant set.
    - `MaterialsRoutingRule` now downloads and embeds UDIM texture families locally.
    - `VariantRoutingRule` no longer leaks identity-only Xformable opinions onto targets.
    - `VariantRoutingRule` now resolves variant dependencies from remote Nucleus URLs.
    - `utils.norm_path` and resolution helpers now handle remote URLs safely.

- **isaacsim.asset.validation** (1.3.6 -> 2.2.0)

  - Added
    - Added `RGBSensorUsdRule` for validating authored RGB sensor USD assets.
    - Exposed SimReady foundation tier rules in the Asset Validator interface.
  - Changed
    - Dropped the `omni.asset_validator.core` dependency; physics and robot-schema Kit dependencies are retained for tier validators that need the runtime.
    - The extension now provisions `simready-validate` and the SimReady foundation-tier packages through `[python.pipapi]` instead of registering rules with the Omniverse Asset Validator.
  - Removed
    - Removed the in-extension physics, joint, drive, robot-schema, and material validation rules. Use the corresponding SimReady foundation validation tiers, which are now the single source of truth.
  - Fixed
    - Register `RGBSensorUsdRule` explicitly on startup so it survives the Asset Validator registry reset.

- **isaacsim.asset.validation.ui** (1.0.0)

  - Added
    - Added profile-driven validation for the current stage and selected USD assets.

- **isaacsim.code_editor.python_server** (1.3.1 -> 1.4.0)

  - Added
    - Added a small immutable runtime status API for companion extensions.
    - Added temporary listener stop/start and transactional IPv4 host/port restart with rollback.

- **isaacsim.code_editor.python_server.ui** (0.1.0)

  - Added
    - Added a top-right Python server status indicator with runtime listener controls.

- **isaacsim.code_editor.vscode** (1.2.3 -> 1.2.5)

  - Fixed
    - Resolve the Python server’s live state and bound endpoint when VS Code is launched.

- **isaacsim.common** (6.2.0)

  - Added
    - Added shared Kit-integrated logging services and C, C++, and Python profiling APIs.

- **isaacsim.core.deprecation_manager** (0.4.2 -> 0.4.4)

  - Added
    - Added a public `deprecated` decorator for Python API compatibility shims.
  - Fixed
    - Avoid accessing invalidated prims while migrating deprecated OmniGraph nodes.

- **isaacsim.core.experimental.actuators** (0.1.2 -> 0.1.6)

  - Changed
    - Used `joint_target_q` / `joint_target_qd` on Newton actuator control adapters.
  - Fixed
    - `ArticulationActuators.from_actuators` now accepts device argument instead of using the wp default device.

- **isaacsim.core.experimental.materials** (0.7.1 -> 0.10.0)

  - Added
    - Declare the `rtx.materialDb.nonVisualMaterialSemantics.prefix` setting, defaulting to `omni:simready:nonvisual`.
  - Changed
    - Fixed base material spelling `calibration_lambertion` -> `calibration_lambertian`.
    - `NonVisualMaterial.decode_material_ids`: return the decoded attributes as a list of strings instead of a single string.
    - `NonVisualMaterial`: author a minimal `UsdPreviewSurface` connected to `outputs:surface` when the material has no shader, so non-visual material IDs resolve after a cold stage load (not only when authored live). Materials that already have a shader are left untouched.
    - `NonVisualMaterial`: author attributes using the SimReady spec USD types (`base`/`coating` as `token`, `attributes` as `token[]`), and support multiple attributes per material combined into the material-ID bitfield.
  - Fixed
    - `NonVisualMaterial`: fall back to the default attribute prefix when the RTX setting is unset, instead of building attribute names from `None`.

- **isaacsim.core.experimental.objects** (0.8.1 -> 0.9.0)

  - Added
    - Added `Stage` object.

- **isaacsim.core.experimental.primdata** (0.3.3 -> 0.3.6)

  - Changed
    - Create articulation and rigid-body tensor views for both PhysX and Newton (previously PhysX-only).
    - Gate DOF field callbacks on `maxDofs > 0` so 0-DOF articulations still expose root transforms.
  - Fixed
    - Allocate PhysX rigid-body and articulation field buffers on the simulation view’s resolved device when the reader is initialized with automatic device selection.
    - Detect and recreate invalid simulation views, releasing stale tensor handles on physics reset.
    - Extract DOF names from the tensor-reported path string directly.
    - Leave `dof_efforts` unavailable on Newton since it does not expose `getDofProjectedJointForces`, preventing a semantically different actuation force or valid zero from being reported as measured joint effort.
    - Match `getDofIndex` by exact full path first, then fall back to leaf-name match.

- **isaacsim.core.experimental.prims** (1.8.9 -> 1.10.8)

  - Added
    - Added lateral friction-force support to tensor contact data.
    - `GeomPrim.remove_collision_apis()` to remove the collision APIs (and, for meshes, the mesh-approximation and PhysX cooked-data APIs) applied by `apply_collision_apis()`. Maintained replacement for `omni.physx.scripts.utils.removeCollider`.
    - `RigidPrim.remove_physics_apis()` to remove the `UsdPhysics.RigidBodyAPI` / `PhysxSchema.PhysxRigidBodyAPI` applied at construction. Maintained replacement for `omni.physx.scripts.utils.removePhysics`.
    - `XformPrim.apply_physics_materials()` for binding physics materials at transform roots while controlling descendant binding precedence.
  - Fixed
    - `XformPrim.reset_xform_op_properties`: preserve poses authored with rotation or transform operations.
    - Added `get_world_scales()`.
    - `get_local_scales()` returns unit scaling when the scaling attribute does not exist.

- **isaacsim.core.experimental.utils** (0.17.2 -> 0.23.0)

  - Added
    - Added USD support to `xform.set_local_pose`, including prims with non-canonical transform operation stacks.
    - Added `compute_bound_range` to bounds utils for axis-aligned bound midpoint and size in world, local, or untransformed coordinates.
    - Added `compute_bound_volume` to bounds utils for bound volume via `GetVolume()` in `world`, `local`, or `untransformed` frames.
    - Added `join_prim_paths` to prim utils for joining prim path segments into a single validated (USD-compatible) prim path.
    - Added a `physics` utilities module with `apply_collision`, `remove_collision`, `apply_rigid_body`, and `remove_rigid_body` authoring helpers as maintained replacements for `omni.physx.scripts.utils`.
    - Added `rotate_vectors_by_quaternion` and `transform_local_to_world` to transform utils for frame-aware vector and point transforms.
    - Added `set_prim_attribute_value`, `delete_prim_attribute`, and `is_prim_valid` helpers with USD, USDRT, and Fabric support.
    - Added a `space` parameter to `compute_aabb` for computing bounds in `world`, `local`, or `untransformed` coordinate frames.
    - Added `transform_world_to_local` as the inverse point-frame transform to `transform_local_to_world`.
    - Added a `space` parameter to `compute_obb` for computing bounds in `world`, `local`, or `untransformed` coordinate frames.
    - Added multi-apply schema instance queries to `prim.has_api` through the optional `instance_name` argument.
  - Fixed
    - Align input dtypes in `quaternion_multiplication` when the second quaternion is NumPy float64 and the first is Warp float32.
    - Compute child-inclusive local and untransformed AABBs in the root prim’s coordinate frame.
    - Make `apply_collision` update existing collision enablement and mesh approximation state instead of returning early.

- **isaacsim.core.includes** (2.9.1 -> 2.9.4)

  - Fixed
    - Guard Fabric transform lookups when a prim exists in USD but is missing from USDRT.

- **isaacsim.core.nodes** (5.10.6 -> 5.10.13)

  - Added
    - `IsaacAttachHydraTexture` can optionally define requested RenderVars as direct children of the attached RenderProduct instead of under `/Render/Vars`.
    - `IsaacReadCameraInfo`: added a `cameraIntrinsics` output (3x3 intrinsics matrix) computed from the camera’s focal length, apertures, and resolution.
  - Changed
    - `IsaacMapScalarsToColors`: apply log-scaling to unnormalized inputs, clamping non-positive scalars at bottom of range.
  - Fixed
    - `IsaacArticulationController`: `jointIndices=[0]` no longer broadcasts the command to all DOFs instead of selecting DOF 0.
    - `IsaacGetViewportRenderProduct`: no longer raises `AttributeError` when the named viewport is missing; it now logs the viewport name and reports failure.

- **isaacsim.core.rendering_manager** (0.4.3 -> 0.5.1)

  - Added
    - Added an opt-in `ViewportManager.optimize_render_products()` API to balance camera render products across active GPUs.

- **isaacsim.core.simulation_manager** (1.15.6 -> 1.17.1)

  - Added
    - Added Newton solver-specific physics scene wrappers and scene-object resolution.
    - Added the `enable_default_callbacks` setting to disable default timeline and stage lifecycle callbacks at startup.
  - Changed
    - `onPhysicsStep`: cache the physics steps-per-second value in a single slot keyed by (scene, simulation) instead of querying the physics backend every step. Some backends resolve the query by walking stage prims, which dominated per-step time on large stages; the cache is invalidated on play-state, simulation-registry, and stage attach/detach changes. Interleaved stepping of several (scene, simulation) pairs falls back to the per-step query (the previous behavior).
  - Fixed
    - Avoid repeated errors after Newton initialization fails.
    - Used the supported Carb warning logger when Newton initialization fails.
    - `PhysicsScene.get_gravity`: normalize manually authored gravity directions before computing the gravity vector.
    - `PhysicsScene.get_gravity`: report the effective default gravity for unauthored USD gravity attributes.
    - `SimulationManager.get_device`: use `cuda:0` after recovering from an unset CUDA-device setting.

- **isaacsim.core.throttling** (2.3.5 -> 2.3.7)

  - Added
    - Warn when timeline playback starts without an authored time-code range.

- **isaacsim.examples.base** (1.3.2 -> 1.3.4)

  - Fixed
    - `BaseSampleUITemplate`: cancel in-flight load/reset work on shutdown and skip callbacks after teardown.

- **isaacsim.examples.interactive** (4.16.1 -> 4.16.8)

  - Changed
    - Used `isaacsim.robot_motion.examples` for shared manipulation examples.
    - Used core articulations and robot-motion controllers in RoboParty.
  - Fixed
    - Improve RoboParty spawn layout so Kaya does not drive into the UR10 workspace, and tighten Franka/UR10 cube and place poses.
    - Reset pick/place task state when starting the RoboParty so stacking recovers after Reset.
    - Surface Gripper: raise GPU broadphase `foundLostAggregatePairsCapacity` to avoid dropped contact events.
    - Surface Gripper: release stage reference on reload to prevent resident-stage warnings.
    - Surface Gripper: remove spurious `custom` qualifier from `physics:filteredPairs` on `Gripper_Cones`.

- **isaacsim.gui.components** (1.8.5 -> 1.8.9)

  - Added
    - Added a public `ParamWidget.set_value()` method for programmatic field updates.
  - Fixed
    - Clamps the float input for `combo_floatfield_slider_builder`, as would be expected given the min/max inputs.

- **isaacsim.gui.content_browser** (0.4.3 -> 0.5.1)

  - Added
    - Added the Isaac Sim asset collection to File > Open dialogs.
  - Changed
    - Used the current File Picker collection API without the deprecated protocol argument.
  - Fixed
    - Show configured folders with the same final name in the Isaac Sim collection.

- **isaacsim.gui.menu** (2.10.5 -> 2.10.12)

  - Added
    - Registered System Identification in the Tools menu.
  - Fixed
    - Fixed screenshot capture, missing-path warnings for saved selections, and clipped buttons in the Create Selection Set dialog.

- **isaacsim.gui.sensors.icon** (2.2.1 -> 2.2.4)

  - Fixed
    - Avoid global USDRT sensor-type queries on every frame; refresh cached sensor paths only after structural USD changes.
    - Read the icon label setting from the documented `exts/omni.kit.prim.sensor/showTitle` path instead of the legacy `omni.kit.prim.icon` path.
    - `add_sensor_icon` now applies a custom `icon_url` to auto-discovered sensors and preserves it after viewport refreshes; calls without `icon_url` leave the current icon unchanged.

- **isaacsim.hsb.core** (1.0.1 -> 1.2.0)

  - Added
    - Multi-sensor stereo support: ``HSBSender``s sharing the same ``ipAddress`` now share one underlying `HSBEmulator`, matching real Leopard Eagle topology (one board, multiple VB1940 imagers).
    - VB1940 calibration EEPROM served over I²C from the shared `HSBEmulator` at peripheral `0x51`, so hololink receivers get real intrinsics + stereo extrinsics via the standard code path (no sim-aware fallbacks in the receiver).
    - `CameraCalibration` struct and `HSBSender::setCalibration()` API to stage values from the OGN layer; applied at `connect()`.
    - `HSBSender::~HSBSender` disconnects on destruction.
  - Changed
    - `HSBSender::connect()` rejects duplicate `sensorId` on the same IP, and bumps `hsb_ip_version` past the current hololink `MINIMUM_HSB_IP_VERSION`.

- **isaacsim.hsb.nodes** (1.0.3 -> 1.1.0)

  - Added
    - `OgnHSBCameraHelper.py`: reads the parent USDA Camera prim to compute fx/fy/cx/cy and packs them into the new `OgnHSBSend` inputs, with a default Eagle stereo baseline.
    - `OgnHSBSend`: optional `calibrationIntrinsics` (`double[]`) and `calibrationTranslation` (`double[3]`) inputs, forwarded to `HSBSender::setCalibration` and programmed into the emulated VB1940 rig EEPROM (I²C peripheral `0x51`).

- **isaacsim.physics.newton** (0.8.1 -> 1.0.6)

  - Added
    - Added `CollisionConfig` and `HydroelasticConfig` on `NewtonConfig` for collision pipeline and hydroelastic contact runtime settings.
    - Added `configure_newton()` and `get_newton_config()` Python entry points for runtime configuration before play.
    - Added solver-selection APIs and VBD solver configuration.
    - Build and reuse an explicit `CollisionPipeline` with hydroelastic support when hydroelastic shapes are present.
    - `/exts/isaacsim.physics.newton/load_textures` setting. Enable it when using Newton’s own viewer.
    - `CollisionConfig.rigid_contact_max` to set the contact capacity of the collision pipeline.
    - `HydroelasticConfig.buffer_mult_broad`, `buffer_mult_iso`, and `buffer_mult_contact` to resize the hydroelastic collision buffers reported in overflow warnings.
  - Changed
    - Updated the Newton Python package to 1.5.0, MuJoCo to 3.11.0, `mujoco-warp` to 3.11.0, and `newton-usd-schemas` to 0.4.1.
    - Newton no longer loads material textures by default. They feed only Newton’s viewer, and loading them dominated stage initialization.
    - Removed `MuJoCoSolverConfig.ls_parallel`; Newton 1.5 no longer accepts it.
    - Selected and configured Newton solvers through physics scene schemas.
    - Used `Control.joint_target_q` / `joint_target_qd` (Newton 1.5 rename).
    - Used `ModelFlags` for Newton 1.5 solver refresh notifications.
    - Used pyramidal MuJoCo friction cones for stable policy locomotion with Newton 1.5.
  - Deprecated
    - Stopped exporting the legacy Python tensor implementation as `isaacsim.physics.newton.tensors`; use the dedicated extension instead.
  - Removed
    - Removed schema-backed fields from `MuJoCoSolverConfig` and `XPBDSolverConfig`; configure them on the physics scene.
  - Fixed
    - Cache rigid-body center-of-mass data at view indices to prevent out-of-bounds writes for subset views.
    - Emit an error when the USD stage `metersPerUnit` is not 1.0.
    - Fixed stale XPBD contact data in Newton tensor contact queries.
    - Improve the MuJoCo error for rigid bodies without joints.
    - Initialize from the first physics scene declaring exactly one Newton solver API.
    - Initialize joint coordinates from authored rigid-body poses before forward kinematics, while preserving the nearest equivalent revolute-angle branch.
    - Made Newton respect the `resetOnStop` setting.
    - Pre-play articulation property queries now report link/DOF/joint metadata matching the runtime Newton view regardless of where `ArticulationRootAPI` is authored (rigid-body Xform, fixed root joint, or container).
    - Preserve composed USD world scales when writing Newton body transforms to Fabric.
    - Preserve nested rigid-body transforms when stopping MuJoCo with **Reset Simulation on Stop** disabled by safely authoring the final simulation pose to USD. XPBD and VBD now warn and leave USD unchanged for this unsupported mode.
    - Recapture the simulation CUDA graph when the physics timestep changes, keeping simulation dynamics and reported simulation time consistent.
    - Report Newton USD parser warnings at warning severity in Isaac Sim logs.
    - Scale Newton body transforms to the USD stage units when updating Fabric.
    - Sibling articulations no longer leak into a queried articulation’s results.
    - Used the supported Carb warning logger when Newton initialization is skipped.
    - `omniverse://` texture paths no longer fail to load. Remote URLs resolve through the local cache.

- **isaacsim.physics.newton.tensors** (0.1.9 -> 0.6.4)

  - Added
    - `get_friction_data` support for Newton rigid-contact tensor views.
  - Changed
    - Updated the Newton Python package to 1.5.0.
    - Used `Control.joint_target_q` / `joint_target_qd` (Newton 1.5 rename).
    - Used `ModelFlags` for Newton 1.5 solver refresh notifications.
  - Fixed
    - Added Jacobian and mass-matrix computation to the tensor API.
    - Apply off-center and local-frame rigid-body and articulation wrenches correctly on CPU and GPU.
    - Avoid repeated Newton initialization attempts after failure.
    - Fixed get/set gravity crash with simulation tensor view.
    - Resolve rigid contact sensor body paths with prefix and shape matching, including shapes under the sensor USD path.
    - Return empty raw contact buffers instead of failing when Newton contact forces are not yet available.

- **isaacsim.physics.newton.ui** (1.3.1 -> 1.6.1)

  - Added
    - Added MuJoCo and XPBD solver selection to the Newton scene UI.
    - Added a **Create > Physics > MuJoCo** menu to instantiate the concrete MuJoCo typed prims (`MjcActuator`, `MjcKeyframe`, `MjcTendon`) that are standalone prim types rather than applied API schemas.
    - Added a pop-up array editor for MuJoCo numeric array attributes (keyframe/actuator/tendon vectors) that lists every entry by index, shows the attribute name and a scrollable description, supports per-row remove and a single append control, and commits edits to USD as one undoable change only on **OK** (**Cancel** discards them).
    - Added a type-filtered **Physics > MuJoCo** menu for applying MuJoCo API schemas and their required Newton API dependencies.
    - Enforce MuJoCo’s fixed vector lengths (for example, `mjc:gear` = 6, `mjc:gainPrm`/`mjc:biasPrm`/`mjc:dynPrm` = 10, solver `solref`/`solimp` families) in the array editor: the append control disables at the limit and **OK** pads any removed trailing entries with the attribute’s MuJoCo per-index defaults so the written array stays a valid length.
    - Route every MuJoCo numeric array attribute through the pop-up editor, including joint/tendon solver arrays, scene contact overrides, collision/equality `solimp`/`solref`, and `mjc:springlength`.
  - Changed
    - Hide the MJCF angle conversion setting from USD scene properties.
    - Stopped the PhysX UI from displaying Newton UI schemas.
  - Fixed
    - Added remove-schema controls to Newton Scene, Joint, XPBD, and Kamino property frames.
    - Preserve resolver-aware property builders, property ordering, and private ownership for schemas rendered by custom Apply widgets.
    - Reject invalid unsigned-array values safely and restore unauthored array state on undo.
    - Render the pop-up array editor for MuJoCo arrays on applied API schemas (`MjcJointAPI`, `MjcSceneAPI`, `MjcCollisionAPI`, `MjcEquality*API`), which the custom Apply widgets own and therefore never resolved through the physics property-builder database; they previously fell back to a read-only text field.
    - Added UI menus for applying Newton API schemas.

- **isaacsim.pip.newton** (0.7.0 -> 0.11.0)

  - Changed
    - Updated Newton to 1.5.0, MuJoCo to 3.11.0, `mujoco-warp` to 3.11.0, `mujoco-usd-converter` to 0.5.0, and `newton-usd-schemas` to 0.4.1.

- **isaacsim.pip.nv** (1.0.2)

  - Added
    - Added a Linux-only archive of the `nvidia-*-cu12` CUDA runtime wheels and `cuda-bindings` required by PyTorch.

- **isaacsim.replicator.behavior** (1.5.4 -> 1.6.2)

  - Changed
    - Exposed the documented behavior classes and behavior script helpers from the package root.
    - Migrated behavior scripts toward Replicator functional transforms, attributes, and rigid-body configuration plus `isaacsim.core.experimental` prim, material, object, stage, transform, bounds, and physics APIs.
    - Reduced `scene_utils.py` to PhysX simulation helpers that have no equivalent compatible with the behavior’s manual simulation loop.
  - Fixed
    - Account for asset transform scale when calculating volume-stack drop margins.
    - Clamp `VolumeStackRandomizer` drop area to the surface center when an asset is larger than the target prim.
    - Guard `TextureRandomizer` material teardown when the USD stage is already closed.
    - Guard asset-root resolution in `TextureRandomizer` and `VolumeStackRandomizer` so relative CSV paths skip instead of crashing offline.
    - Recreate the randomizer RNG when the USD seed changes on play, resume, or setup.
    - Skip `LightRandomizer` writes on prims that no longer have `UsdLux.LightAPI`.
    - Skip cached prim handles invalidated when another behavior rebuilds a managed subtree, and avoid stateful tensor wrappers when toggling temporary rigid bodies.
    - Swap inverted min/max range bounds in the location, rotation, light, and texture randomizers.

- **isaacsim.replicator.episode_recorder** (0.1.4 -> 0.1.6)

  - Changed
    - Replay pose writes that fail on a singular transform now report the affected prims and the likely cause (zero scale or malformed xform ops) instead of a bare matrix-inversion error.
  - Fixed
    - Allow recordable classes to re-register after their defining extension is reloaded.

- **isaacsim.replicator.episode_recorder.ui** (0.1.3 -> 0.1.5)

  - Changed
    - Subscribe to stage closing through Events 2.0 instead of the deprecated stage event stream.

- **isaacsim.replicator.examples** (1.11.7 -> 1.12.4)

  - Changed
    - Increase rt subframes to 8 for the sphere scan capture randomizer example.
  - Fixed
    - Make custom sphere randomizer nodes reproducible with the Replicator global seed.

- **isaacsim.replicator.experimental.domain_randomization** (1.2.5 -> 1.2.10)

  - Fixed
    - Connect `numSamples` only when the distribution node exposes that input so sequence distributions can author graphs.
    - Export the extension `IExt` so stage close clears physics-view registries and the randomization context.
    - Skip tendon attribute randomization on reset for articulations with no fixed tendons so later writes on the same view still apply.
    - `get_reset_inds`: raise `RuntimeError` when the domain-randomization context is not initialized.

- **isaacsim.replicator.experimental.mobility_gen** (0.2.10 -> 0.3.0)

  - Added
    - `Module.missing_modalities`, `Module.named_missing_modalities`, and `Module.format_missing_modalities`: report the modalities a module could not capture during the last `update_state()`.
    - Added shared replay-output and dropped-step policy helpers for the replay scripts.
  - Changed
    - `MobilityGenCamera.update_state`: clear the buffers of a modality whose annotator returned no frame, rather than leave the previous one for the writer to re-serialize as a byte-identical duplicate under a moved pose. Applies to RGB, to an RGB buffer in neither layout the camera reads, and to a camera prim that has gone invalid, which clears its pose along with its images.
    - `adding_a_robot.md`: document the `build_policy()` hook that `PolicyMultiSensorRobot` now requires, replacing the removed `policy_class` attribute and its policy-controller classes.
    - `replay_directory.py` / `replay_directory_for_nurec.py`: re-render an incomplete step up to 3 times, then drop it whole — images and common `.npz` — so every recorded step keeps exactly one image per modality. Such a replay is shorter than its source recording (a legal index gap, as with `--render_interval` above 1), logs the dropped step indices, and exits non-zero.
    - `setup_for_replay`: raise when a stage’s launch prerequisites are unmet, rather than returning a flag and letting rendering proceed into a native crash. Callers catch it to decide; `replay_directory.py` and `replay_directory_for_nurec.py` skip that recording and exit non-zero.
  - Fixed
    - Export `Point2d`, already the parameter and return type of `OccupancyMap.pixel_to_world`.
    - Keyboard teleoperation: held movement keys stay held instead of stuttering under X11 key auto-repeat.
    - `MobilityGenRobot.write_replay_data`: name the missing state buffers instead of raising `TypeError`.
    - `OccupancyMap.from_ros_yaml`: name the missing image and the YAML that references it when the map image cannot be opened.
    - `OccupancyMap`: write the ROS YAML `origin` as a sequence, not a tuple repr that reloaded as a string and broke `pixel_to_world_numpy`. `origin` is now normalized at construction.

- **isaacsim.replicator.grasping.ui** (1.1.3 -> 1.1.4)

  - Changed
    - Used experimental stage utils for current-stage access.
  - Fixed
    - Preserve per-phase joint drive targets when loading a grasping configuration.

- **isaacsim.replicator.mobility_gen.examples** (0.3.4 -> 0.4.1)

  - Changed
    - Migrated sensor-rig generation to the current stage utilities.
    - Replaced the local `_join_sdf_paths` helper (and the direct `pxr` import) with `join_prim_paths` from `isaacsim.core.experimental.utils`.
    - Run the H1 and Spot policy robots through `RobotPolicyRunner`; correct Spot’s physics timestep to 0.002 seconds.
    - `PolicyMultiSensorRobot.build_sensor_rig`: mount the configured `front_camera_type` before building the rig, since the H1 and Spot assets carry no cameras to bind.
    - `h1.yaml`, `spot.yaml`: capture a stereo pair, renaming their sensors to `front_camera_left` and `front_camera_right`; `jetbot.yaml`’s is `front_camera`.
  - Fixed
    - Robot classes no longer resolve the Isaac assets root at import time, so an unreachable assets server no longer makes the extension (and the MobilityGen UI) fail to load.
    - `jetbot.yaml`, `h1.yaml`, `spot.yaml`: point each sensor rig at camera prims that exist. The old paths did not, so those robots attached no cameras and recorded no images.

- **isaacsim.replicator.synthetic_recorder** (2.4.5 -> 2.4.7)

  - Fixed
    - Accept `Sdf.Path` camera paths (for example `prim.GetPath()`) when validating render products.
    - Clear the recorder on stage CLOSED instead of CLOSING.
    - Failed recorder start no longer reports a successful write or leaves a partial recorder.
    - Reject writers that do not accept `backend` instead of passing an unsupported argument.

- **isaacsim.replicator.teleop** (0.3.6 -> 0.4.3)

  - Added
    - Added the built-in `floating_xarm_dex3_retargeted.yaml` profile for xArm and Dex3 teleoperation.
    - Config-driven floating-gripper functions that discover xArm and Dex3 YAML definitions, build articulation-safe floating roots, and configure floating, trigger-driven grasp, marker, and visual-cue controllers through an opaque context.
    - Cross-platform capability discovery that keeps debug input, scripted motion, and supported controllers available when the Linux-only Isaac Teleop and PINK packages are absent.
    - Live teleop checks external CloudXR readiness via `prepare_live_cloudxr_env()` before opening an OpenXR session.
    - Pause caller-paced MCAP consumption with the Kit timeline, rewind it on teleop reset, and suppress replayed controller buttons from toggling a new HDF5 recording.
    - Poll Isaac Teleop `DeviceIOSession.update()` unconditionally; its `None` return no longer causes every live input frame to be discarded.
    - Stateless scripted-motion helpers for pose trajectories with quaternion slerp and tolerance-gated execution; these helpers are separate from the live teleop path.
    - Typed `TeleopFrame` input boundary with live OpenXR, debug-marker, and headless MCAP providers. `TeleopManager.connect()` accepts MCAP replay and optional live MCAP recording paths while preserving existing controller/head snapshot observers.
    - `LocomotionController`: velocity drive mode via `LocomotionDriveMode` (`AUTO`/`TELEPORT`/`VELOCITY`). Velocity commands a physics velocity on a dynamic rigid-body base (real contacts; jointed payloads follow); Teleport keeps the kinematic pose writes that carry parented children. `AUTO` picks Velocity for a dynamic non-kinematic rigid body and Teleport otherwise; an incompatible Velocity request falls back to Teleport. New `linear_speed`/`angular_speed` (m/s, rad/s) settings tune Velocity mode.
  - Changed
    - Align the scripted Dex3 grasp center with the marker offset validated by the teleop SDG pick-and-place scenario.
    - Allow optional per-joint grasp drive-property overrides.
    - Anchor scripted visual cues and TCP cameras to the named TCP frame instead of the gripper base link.
    - Grasp configurations now use degrees for revolute targets and stage linear units for prismatic targets. Convert revolute target values that previously used radians to degrees.
    - Create a named, base-link-local TCP Xform for every scripted floating gripper and expose its resolved path.
    - Keep custom tracking-space prims read-only. Locomotion carry is unavailable when a custom prim lacks a safely writable translate/orient/scale xform stack.
    - Load the Isaac Teleop pip prebundle and PINK dependency only on Linux x86_64; live and MCAP connection attempts now report an actionable unavailable-capability status on other platforms.
    - Removed `omni.ui` dependency; UI remains in `isaacsim.replicator.teleop.ui`.
    - Replaced the in-process `CloudXRManager` lifecycle with `cloudxr_env.py` readiness and environment helpers; the CloudXR runtime is started externally.
    - Resolve one canonical anchor transform for Kit XR, teleop head/controller poses, and live frame markers. Fixed rotation now preserves the custom prim’s initial absolute yaw; follow modes use absolute yaw, offsets use anchor-local axes, and fixed height applies to the shared transform.
    - Simplify each visual cue to one shadow-free emissive cylinder with 0.5 default opacity.
    - Subscribe to timeline play/stop through Events 2.0 instead of the deprecated timeline event stream.
    - Treat `TeleopManager.connect()` as the transport-only API; command-driven Connect owns the complete marker, tracking-space, and XR-anchor lifecycle.
  - Fixed
    - Apply XR anchor offset, rotation, smoothing, and fixed-height settings configured before connecting, and preserve them across reconnects.
    - Author generated `/World/XRAnchor` output in an anonymous session layer, reject collisions with user-owned prims, and remove it exactly on disconnect.
    - Convert angular grasp targets from USD degrees to tensor radians when controlling an articulation.
    - Hold the last valid shared anchor pose while a custom prim is temporarily unavailable, and restore the configured XR near plane on disconnect.
    - Honor the full configured rotation-smoothing time constant instead of imposing a per-frame interpolation floor.
    - Keep 2D live controller tracking independent of Kit XR profile settings, and discover XR APIs lazily when the XR experience loads after Teleop.
    - Make the extension discoverable on Windows without the optional Isaac Teleop and PINK backends.
    - Preserve live input status reporting across command-driven disconnect/reconnect cycles.
    - Release visual-cue update state when its USD stage closes or is replaced, preventing stale anonymous-layer edit-target errors.
    - Report actionable retargeting errors when profile aliases do not resolve against TriHand semantics, the grasp config, or controllable USD joints.
    - Roll back partially connected sessions when marker, tracking-space, or XR-profile setup fails.
    - Share Kit’s active OpenXR session through `isaacsim.kit.xr.teleop.bridge` during stereo VR, and fail safely instead of creating a competing session when the bridge is unavailable.
    - Stop velocity-driven locomotion when tracking or the input session is disconnected, and preserve the final physics-integrated base pose when disabling Velocity mode.
    - `get_kit_xr_runtime_state`: try the remaining Kit XR display/enabled probe when the first one raises, instead of reporting `INACTIVE` and letting Teleop open a competing OpenXR session while stereo rendering is actually active.

- **isaacsim.replicator.teleop.ui** (0.3.4 -> 0.4.4)

  - Added
    - **Visual Cues** panel with a single shadow-free cylinder per controller, configurable reference height and appearance, optional prim overrides, and profile persistence.
    - Debug squeeze sliders for controller-driven multi-finger grasp input.
    - Partial-support UI for platforms without Isaac Teleop: live Connect is disabled while frame markers, Debug Mode, profiles, and supported controllers remain available.
  - Changed
    - Live **Connect** expects CloudXR to be started in a separate terminal; there are no in-process CloudXR lifecycle controls.
    - Subscribe to timeline play/stop through Events 2.0 instead of the deprecated timeline event stream.
  - Fixed
    - Loading a teleop profile now clears omitted IK and floating prim paths instead of keeping the previous profile’s values.
    - Make the debug-mode UI discoverable on Windows without the optional Isaac Teleop package.
    - Release the extension instance when the Teleop UI shuts down.
    - Route desktop **Connect** and **Disconnect** through the complete teleop command lifecycle so markers, tracking space, controllers, and the XR anchor are set up and torn down consistently.

- **isaacsim.replicator.writers** (1.5.4 -> 1.5.6)

  - Fixed
    - `PoseWriter`: write frames for non-`class` semantic types in `idToLabels` instead of aborting the capture.

- **isaacsim.robot.experimental.wheeled_robots** (0.2.11 -> 0.2.14)

  - Fixed
    - Reject negative wheel-velocity, steering-angle, acceleration, and steering-rate limits instead of silently converting them to positive values.
    - Reject zero or non-finite `wheel_base` values in `AckermannController`.

- **isaacsim.robot.policy.examples** (5.2.12 -> 7.2.0)

  - Added
    - A standalone and interactive example per shipped robot, and migration shims at the 6.x import paths.
    - Added Franka drawer-policy deployment on Newton using an engine-specific exported policy and task configuration.
    - Added `DelayedDCMotor` actuator composition for exported Isaac Lab policies.
    - Added a standalone Unitree H2 custom-policy deployment example.
    - Added env-config-driven actuator deployment for PhysX and Newton through `isaacsim.core.experimental.actuators`.
    - Added exported observation-history deployment.
    - Added hosted Newton policy and environment configuration files for ANYmal C.
    - Added Cartpole policy-transfer support across PhysX and Newton, CPU and CUDA, and Linux and Windows.
    - Binary joint-position actions that map one policy channel to multiple joints.
    - Support exported `ActuatorNetLSTM`, `ActuatorNetMLP`, `DCMotor`, `IdealPDActuator`, `DelayedPDActuator`, and `RemotizedPDActuator` configurations.
    - `CartpolePolicy`: add Isaac Lab ONNX policy deployment from exported `policy.onnx` and `env.yaml` files.
    - `PolicyController.load_policy`: support ONNX policies and exported env configuration for pre-import rigid-body, articulation, and joint-drive properties.
    - `PolicySpec` and `PolicyArtifact`, with a `get_<robot>_spec` factory per robot in `isaacsim.robot.policy.examples.bundled`.
    - `RobotPolicyRunner`: deploys any bundled robot through one spawn/initialize/step/close lifecycle, driven from the caller’s physics callback.
    - `RobotPolicyRunner.restart_from_default_state()` for atomic policy restarts from the robot’s default state.
    - `derive_binding`/`bind_policy` for non-bundled policies.
    - `get_robot_joint_names_expr()` and `match_joint_names()` in `config_loader` to select a policy’s own joints from a shared articulation.
  - Changed
    - Added physics-engine and simulation-device selection to the H1, ANYmal, and Spot standalone examples.
    - Terms bind by literal joint name, so the Newton H1 example now deploys `h1_minimal.usd`.
    - The exported IO descriptor is the policy-interface source; a deployment must carry `IO_descriptors.yaml` or an explicit binding hook.
    - Update the hosted PhysX and Newton policy and environment configuration files for Spot.
    - Used `isaacsim.pip.onnx` for ONNX Runtime while retaining Torch policy support.
    - `PolicyController.initialize`: replace `set_articulation_props` with `reset_to_default_state`; articulation properties are now authored before articulation creation.
    - `parse_env_config`: preserve tagged YAML values and support exact, regex, glob, and legacy prefix joint-name matching.
  - Removed
    - Removed the legacy `LstmSeaNetwork` helper now that exported actuator configurations use `isaacsim.core.experimental.actuators`.
    - `OnnxRuntimeModel` and the generic ONNX/array utilities, absorbed by `OnnxPolicyModel`.
    - `PolicyController` and the six articulation-owning policy classes; use the matching bundled spec.
    - `controllers.config_loader`, whose parsing helpers live in `env_config`.
  - Fixed
    - Improve Franka drawer-policy deployment parity using exported task state and current physics poses.
    - Improve Go2 and H1 Newton deployment parity with robot-local physics defaults, preserved authored armatures, and clean policy reset and priming after timeline restarts.
    - Make ONNX Runtime and its CUDA library bootstrap available in `isaacsim-robot` pip and source installations.
    - Preserve imported joint effort and velocity limits when an exported actuator config leaves `effort_limit_sim` or `velocity_limit_sim` unset.
    - Support partial initial joint-position maps and policies that reference a subset of the robot’s actuator groups.
    - Used the same ANYmal C, Spot, and Go2 USD assets as the Isaac Lab policy training configurations.
    - `PolicyController.initialize()`: scope all per-DOF configuration, including simulation effort and velocity limits, to the policy’s own joints, fixing the shape-mismatch `ValueError` and misapplied limits when another robot shares the same articulation. No-op for single-robot articulations.
  - Security
    - Require and verify trusted SHA-256 digests before loading TorchScript policy artifacts.

- **isaacsim.robot.poser** (1.1.3 -> 2.0.0)

  - Changed
    - Own the kinematics, math, and IK APIs previously shipped by `isaacsim.robot.schema`.

- **isaacsim.robot.poser.ui** (1.1.1 -> 1.1.4)

  - Changed
    - Used Robot Poser’s public kinematics imports.
  - Fixed
    - Named pose table and property panel no longer log “Widget[] was destroyed during event or draw” errors.

- **isaacsim.robot.schema** (6.3.7 -> 7.0.2)

  - Changed
    - Load the Robot schema Python packages and USD resources from the independently built `isaacsim-robot-schema` wheel.
  - Removed
    - Removed Robot Poser kinematics, math, and IK modules; import them from `isaacsim.robot.poser`.
  - Fixed
    - Recover rigid links and joints from disconnected components behind non-rigid frames.

- **isaacsim.robot.schema.ui** (0.3.5 -> 0.3.7)

  - Fixed
    - Robot Inspector hierarchy generation no longer emits global USD object-change notices for live-stage paths.

- **isaacsim.robot.wheeled_robots.nodes** (0.1.5 -> 0.1.12)

  - Fixed
    - `CheckGoal2D`: compare wrapped yaw error with the target orientation.
    - `QuinticPathPlanner`: extract signed yaw from `targetPrim` instead of the unsigned rotation angle, which mirrored negative or off-axis goal headings.

- **isaacsim.robot_motion.controllers** (0.3.2)

  - Added
    - Added portable differential-drive, Ackermann, and holonomic controllers with configurable robot geometry, command limits, and CUDA graph capture.

- **isaacsim.robot_motion.cumotion** (1.3.1 -> 1.4.0)

  - Changed
    - Added `panda_hand` as a supported Franka tool frame.
    - `CumotionWorldInterface`: replace debug-visualization constructor settings with an injected visualizer.
  - Fixed
    - `TrajectoryGenerator`: return `None` when task-space path conversion fails.

- **isaacsim.robot_motion.cumotion.examples** (0.4.1 -> 0.5.1)

  - Changed
    - Expand the **Run Scenario** panel by default.
    - Move the interactive examples into **Robotics Examples > Motion Generation > cuMotion**.
    - Update collision-debug examples for injected visualizers.

- **isaacsim.robot_motion.examples** (0.2.6)

  - Added
    - Added robot-independent Franka and UR10 manipulation examples, reusable behavior-tree nodes, and feedback-driven pick-and-place controllers.

- **isaacsim.robot_motion.experimental.motion_generation** (6.1.3 -> 7.1.2)

  - Changed
    - Replaced checking local scaling to checking global uniform scaling.
    - Used core experimental bounds utilities for world AABB and untransformed OBB collision approximations.
    - Used core experimental prim helpers for prototype filtering, attribute access, and mesh topology reads.
    - `WorldBinding` reads obstacle geometry, scale, and collision-enabled state during initialization and synchronizes only transforms at runtime.
    - `get_shape_type` and scene-query plane detection use USD `Usd.Prim.IsA(<type name>)` instead of the shape `are_of_type` classifier.
  - Removed
    - Removed USDRT property change tracking and the `WorldBinding.synchronize` and `WorldBinding.synchronize_properties` methods. Use `synchronize_transforms` for runtime pose updates.

- **isaacsim.robot_motion.pink** (0.1.3 -> 0.1.7)

  - Fixed
    - Support continuous revolute joints in Isaac Sim-to-Pinocchio configuration and controller-output mappings.
    - `load_pink_robot`: accept URDF exporter output that omits urdfdom-only joint limit attributes.

- **isaacsim.robot_motion.pink.examples** (0.1.2 -> 0.2.0)

  - Changed
    - Move the interactive examples into **Robotics Examples > Motion Generation > PINK**.

- **isaacsim.robot_motion.schema** (0.2.1 -> 0.2.2)

  - Changed
    - Load the Robot Motion schema Python package and USD resources from the independently built `isaacsim-robot-motion-schema` wheel.

- **isaacsim.robot_setup.collision_detector** (0.2.1 -> 0.2.2)

  - Fixed
    - Halt subtree traversal at nested `RigidBodyAPI` prims so a body’s collision list, viewport highlight, and stage selection no longer include the geometry of child rigid bodies.

- **isaacsim.robot_setup.gain_tuner** (3.5.3 -> 3.10.0)

  - Added
    - Added multi-backend gain sources for PhysX DriveAPI, MuJoCo-native, and Newton actuator gains, with source-aware editing and saving.
    - Added step, sinusoidal, snap-to-limits, stress, and discretization-sweep modes with multi-joint result tables and charts.
    - Added natural-frequency conversions, effective-inertia queries, and backend-aware armature, friction, and velocity-limit controls.
    - Added APIs for ingesting sweep results, clearing results, resolving the selected robot, and snapshotting recorded trajectories.
  - Changed
    - Split the interactive UI into `isaacsim.robot_setup.gain_tuner.ui` so the core tuning library can run headlessly.
    - Backend-specific parameters now write only to the active backend’s schema; you can explicitly copy values between PhysX and Newton.
    - Natural-frequency conversion APIs now require an `is_angular` argument, and the `*_revolute_position` functions are renamed to `*_position_drive`.
    - Re-author gains previously saved through the Natural Frequency or Damping Ratio fields because the angular conversion is now corrected. Importer-authored gains are unaffected.
  - Fixed
    - Corrected stiffness and damping unit conversions for revolute, prismatic, and D6 joints.
    - Saved gains now target the asset layer’s native prim paths and apply the required API schemas.
    - Recognized Newton mimic joints and refreshed backend-specific state when the active physics engine changes.
    - Improved plots for diverging responses, multiple joints, command and observed traces, effort data, and pointer value readouts.

- **isaacsim.robot_setup.gain_tuner.ui** (2.2.0)

  - Added
    - Split the interactive Gain Tuner UI from the headless tuning library.
    - Added a scalable multi-select gain table, per-joint detail editor, backend source selection, and backend-aware save targets.
    - Added step, sinusoidal, snap-to-limits, stress, and discretization-sweep result views with interactive charts.
    - Added controls for comparing and copying advanced actuator parameters between PhysX and Newton.

- **isaacsim.robot_setup.sysid** (2.2.3)

  - Added
    - Added a beta headless system-identification runtime with differentiable and simulation-based rollouts, optimizer services, standalone tools, and USD parameter writeback.

- **isaacsim.robot_setup.sysid.ui** (1.2.2)

  - Added
    - Added a beta interactive System Identification workflow for configuring telemetry, optimization parameters, solver settings, result analysis, and USD writeback.

- **isaacsim.robot_setup.virtual_gantry** (0.3.0)

  - Added
    - Added an engine-agnostic spring-damper rope runtime that suspends an articulation from an anchor prim during robot bring-up and policy testing.

- **isaacsim.robot_setup.virtual_gantry.ui** (1.0.0)

  - Added
    - Added Create menu, property panel, and keyboard controls for Virtual Gantry.

- **isaacsim.robot_setup.virtual_gantry_schema** (1.0.1)

  - Added
    - Added the `IsaacVirtualGantry` USD schema in a dedicated extension.

- **isaacsim.robot_setup.xrdf_editor** (3.6.3 -> 3.7.0)

  - Added
    - Added support for nested links.
  - Fixed
    - Clearing or scaling a link’s collision spheres no longer affects links whose names extend it, such as `link10` or `link1_tip` for `link1`.
    - Exported XRDF and robot description files no longer include spheres from a separate robot whose root path extends the exported robot’s path.
    - Selecting a link no longer highlights the collision spheres of links whose names extend it as belonging to the selection.

- **isaacsim.ros2.bridge** (5.1.2 -> 5.1.4)

  - Fixed
    - `carter_stereo.py`: update Nova Carter stereo camera graph paths and enable separate CameraInfo render products for the current scenario asset layout.

- **isaacsim.ros2.control** (0.1.0 -> 0.1.6)

  - Fixed
    - Avoid a teardown-side update that can deadlock controller switching.
    - Fill effort and velocity limits for continuous joints in synthesized URDF.
    - Load each ROS 2 Control backend only from its distribution-specific `lib` directory, preventing duplicate plugin registration after archive extraction.
    - Propagate controller YAML parameters to dynamically loaded controllers on ROS 2 Humble.
    - Reject unsupported ROS 2 distributions with an explicit diagnostic instead of searching for a nonexistent C++ backend.
    - Replaced non-finite effort and velocity limits in synthesized URDFs so controller initialization succeeds.
    - Stop the idle controller executor when no managers remain, avoiding a race with ROS shutdown.
    - Used the Jazzy controller-manager trigger clock to prevent negative time deltas during controller switching.

- **isaacsim.ros2.core** (1.9.4 -> 1.11.0)

  - Added
    - `Ros2ContextHandle.getDomainId`: add an API for querying the effective ROS domain ID.
    - `python.sh` and `python.bat` now match `isaac-sim.sh` and `isaac-sim.bat` by automatically configuring bundled ROS 2 libraries when no ROS environment is set; pass `--no-ros-env` to disable this behavior.
  - Changed
    - Staged ROS 2 package metadata and vendor libraries required by ros2_control.

- **isaacsim.ros2.examples** (1.2.4 -> 1.2.9)

  - Fixed
    - Updated MoveIt sample with Franka to use new gripper variant.
    - Waypoint follower: preserve waypoint orientation when creating Nav2 goals.

- **isaacsim.ros2.nodes** (1.18.13 -> 1.22.7)

  - Added
    - Added example interface packages to the bundled ROS 2 libraries on Windows.
    - Public Python config helpers for creating ROS 2 clock, generic publisher, joint states, TF, odometry, camera, RTX lidar, and RTX radar action graphs.
    - Shared graph shortcut option constants, warning messages, and `radar_supports_basic_aux_output`.
    - `OgnROS2CameraHelper`: add `rgb_hevc` compressed RGB publishing and pass the selected codec through the compressed image writer.
    - `OgnROS2PublishCompressedImage`: allow `hevc` values for `input_format`.
    - `ROS2ControlManager` OmniGraph node for configuring the in-process ros2_control ControllerManager.
    - `ROS2PublishTransformTree` and `ROS2PublishRawTransformTree`: aggregate TF submissions by ROS domain, topic, static/dynamic mode, and QoS so each group publishes one merged `TFMessage` after OmniGraph evaluation.
    - `exts."isaacsim.ros2.nodes".tfAggregation.enabled`: add a setting for toggling the aggregated TF publisher path.
    - `interleave_point_cloud` / `fill_point_cloud2_message` helpers and `fill_point_cloud_buffer` binding: build `sensor_msgs/PointCloud2` data from separate per-point arrays with the parallel C++ interleave.
    - `set_isaac_namespace` and `set_isaac_name_override` helpers for authoring Isaac robot schema names used by TF frame generation.
  - Changed
    - `fillPointCloudBufferHost`: xyz is now `const float*`, declared in the CUDA-free `FillPointCloudBufferHost.hpp`.
  - Fixed
    - Generic ROS 2 service nodes now fail cleanly when requested dynamic service types or native type-support libraries are unavailable instead of dereferencing invalid messages.
    - Only signal ROS 2 service responses after receiving them.
    - Preserve nested message arrays in ROS 2 service requests and responses.
    - Prevent standard ROS 2 GPU image and point-cloud publishers from reading expired inputs or reusing active message buffers.
    - Respect rotary lidar valid-arc and azimuth-offset attributes when publishing ROS 2 LaserScan messages.
    - Update the Carter stereo ROS 2 example for the current Nova Carter camera and CameraInfo graph layout.
    - `CompressedImageManager` now includes the codec in every compressed image writer name, avoiding writer reuse across codecs with matching annotator template names.
    - `SetPrimAttribute` now rejects invalid matrix JSON values without terminating Isaac Sim.
    - `create_ros2_joint_states_graph` now creates the migrated `IsaacReadJointState` publisher path.
    - `set_rotate` now accepts `Gf.Rotation` values for prims that store transforms in `xformOp:transform`.

- **isaacsim.ros2.tf_viewer** (2.3.3 -> 2.3.8)

  - Removed
    - Removed the ROS 1 transform listener (`transform_listener_ros`) and the ROS-version dispatch; the extension now targets ROS 2 only.

- **isaacsim.ros2.ui** (1.6.5 -> 1.9.2)

  - Added
    - New `Tools > Robotics > ROS 2 OmniGraphs > RTX Radar` menu shortcut that builds an OmniGraph publishing RTX Radar detections as `sensor_msgs/PointCloud2` via `ROS2RtxRadarHelper`. Exposes per-point Radial Velocity, Intensity, and Timestamp metadata as checkboxes; warns when Radial Velocity is selected without the OmniRadar prim advertising the `BASIC` auxiliary output channel.
    - Optional render product prim selection in the ROS 2 camera, RTX lidar, and RTX radar graph shortcut dialogs. When specified, the graph uses `IsaacAttachHydraTexture` instead of `IsaacCreateRenderProduct` and reuses the existing render product path without retargeting its camera, resizing it, or authoring RenderVars on it.
  - Changed
    - Camera graphs include a `ROS2CameraInfoHelper` node when creating a new camera graph.
    - ROS 2 graph shortcut dialogs now delegate graph construction to shared helper code.
    - ROS 2 graph shortcut dialogs now import the public graph construction helpers from `isaacsim.ros2.nodes`.
    - Removed the `isaacsim.ros2.ui` graph helper API; use `isaacsim.ros2.nodes` instead.
    - Sensor graph shortcut dialogs reuse option and warning constants from `isaacsim.ros2.nodes`.
    - `ROS2 Camera Graph` shortcut adds an RGB compression dropdown for raw, H.264, and HEVC publishing.
  - Fixed
    - Errors in the “Add to an existing graph” checkbox selection flow for `Ros2CameraGraph`, `Ros2RtxLidarGraph`, and the new `Ros2RtxRadarGraph` when the existing graph was missing its `IsaacCreateRenderProduct` node or different camera prim is present for existing `IsaacCreateRenderProduct` node: `stage_utils.generate_next_free_path` was called with two positional arguments, but `prepend_default_prim` is keyword-only. The call now passes `prepend_default_prim=False` explicitly, matching every other callsite in `og_rtx_sensors.py`.
    - `ROS 2 OmniGraphs > Joint States` now creates the migrated joint-state publisher graph.
    - `ROS2 Camera Graph` now updates the RGB topic field through the public `ParamWidget.set_value()` API when the compression dropdown changes.

- **isaacsim.ros2.urdf** (2.3.7 -> 2.3.9)

  - Fixed
    - Cancel stale robot description requests when changing ROS 2 nodes.

- **isaacsim.sensors.experimental.physics** (3.0.2 -> 3.3.0)

  - Added
    - Enable IMU sensor support with the Newton physics engine.
  - Changed
    - Bind `IXformDataView` to the parent rigid body and pass the active engine type.
    - Compute radius-filtered sensor position from the parent body’s runtime pose plus a cached local offset.
    - Replaced `IPrimDataReader::getContactReport` with per-sensor `IRigidContactView` from the physics tensor API so the contact sensor works on both PhysX and Newton.
    - Skip `PhysxContactReportAPI` when the active engine is Newton.
    - Used `getNetContactForces` for unfiltered sensors so multi-point contacts report the correct magnitude.
    - `EffortSensor.change_buffer_size` validates its size, rejecting `0` and booleans (previously accepted) and accepting numpy integers.
    - `IMUSensor.get_data` and `ContactSensor.get_data` now return a frame independent of later calls; code that fetched the frame once and re-read it every step must call `get_data` each step.
  - Deprecated
    - The `read_gravity` argument on `IMUSensor.get_sensor_reading` and `IMUSensor.get_data`, still honored, as the IMU settles on the specific force a real accelerometer reports.
    - `EffortSensor.update_dof_name` and `EffortSensor.change_buffer_size`, to be removed in Isaac Sim 7.0. Construct a new `EffortSensor` with the target joint path instead.
  - Fixed
    - Avoid traversing the entire USD stage after every physics step when no contact sensors are present.
    - Cache contact-sensor USD configuration for each simulation run instead of rereading it on every physics step.
    - Convert Newton raw-contact body indices to encoded `SdfPath` tokens via `getOtherActorPathsFromIds`.
    - Prevent native and Python post-step callbacks from sampling the same contact sensor more than once per simulation step.
    - Query raw contact tensors only for radius filtering or explicit raw-data requests, and copy only the populated contact range to the host instead of the full tensor capacity.
    - Recreate raycast sensor physics views after pause/resume so raycast and IMU sensors can share an articulation safely.
    - Refresh effort and joint state sensor prim-data readers before recreating articulation views.
    - Report effort readings as invalid on Newton, which does not expose projected joint forces, instead of returning a semantically misleading valid zero or commanded actuation force.
    - Report radius-filtered contact readings as invalid when the sensor position cannot be reconstructed instead of silently treating every raw contact as in range or reporting a valid no-contact result.
    - `IMUSensor` acceleration now includes the `omega x v` transport term, so a body that rotates while it translates no longer loses its centripetal acceleration.
    - `IMUSensor` now normalizes an authored `gravityDirection` and falls back to the negative stage up axis when it is unauthored, as the USD Physics specification requires; a scene authoring a non-unit direction such as `(0, 0, -2)` previously measured twice gravity and now measures `gravityMagnitude`.

- **isaacsim.sensors.experimental.rtx** (1.4.7 -> 1.9.0)

  - Added
    - Runtime sensors now accept per-annotator initialization parameters via `annotator_init_params` at construction time and `attach_annotators(..., annotator_init_params=...)` after construction.
    - Standalone examples `spg_grayscale.py` and `spg_grayscale_invert.py` demonstrating single-shader and chained SPG authoring, and reading custom output AOVs back via `omni.replicator.core` `register_annotator_from_aov`.
    - `SPGNode` and `SensorAuthoring.author_spg` (for example, `RtxCamera.author_spg`) to author RTX Sensor Processing Graph (SPG) prim structure — one `UsdShade.Shader` per node plus the required `RenderProduct`/`RenderVar` AOVs — from user-authored CUDA kernels and their co-located Lua launch scripts. Wiring uses an `omni.graph`-style declarative `(src, dst)` connection list. Structural validation only; SPG semantics remain owned by `omni.rtx.spg`. An optional `copy_to` vendors the kernel sources alongside a sensor asset.
    - `SensorAuthoring.asset_root_path` exposes the reference root of the USD asset a sensor was loaded from (`None` when not loaded from an asset).
    - `has_data()` on `SensorRuntime`, reporting render completion with annotator output while the render product still exists and annotators are attached. This lets callers bound an annotator warm-up wait without repeatedly fetching data when no render engine could be bound. It is a render-product-level gate, so it does not guarantee that a specific annotator has a frame ready.
  - Changed
    - Depend on `omni.kit.hydra_texture` to observe Hydra render-completion events, which is what lets `has_data()` report readiness without fetching annotator data.
    - Promote `_SensorAuthoring` / `_SensorRuntime` to public abstract bases `SensorAuthoring` / `SensorRuntime` (do not instantiate directly). Shared APIs such as `author_spg` are documented on the public bases.
    - `CameraSensor.get_data` and `TiledCameraSensor.get_data`: information reported alongside an empty warm-up payload (for example, `frameId`) is now preserved instead of being dropped. The payload itself is still `None` during warm-up.
    - `CameraSensor`: disable RTX post anti-aliasing on sensor-owned render products smaller than 300 pixels in either dimension, where DLSS returns buffers that do not match the requested resolution.
    - `RtxCamera`, `Lidar`, `Radar`, `Acoustic` (and their sensor runtime classes): wrapping an existing prim of the expected type that lacks the sensor’s API schema now applies the schema instead of raising `ValueError`.
    - `SUPPORTED_CAMERA_CONFIGS`: prefix the SICK (Inspector83x, InspectorP61x, safeVisionary2, Visionary-T Mini) and Stereolabs (ZED_X) camera `display_name` values with their vendor, so menu labels and derived action IDs are consistent with the other vendors.
    - `SensorAuthoring._create_from_usd` now returns the constructed sensor instance instead of the sensor prim path, and accepts the transform and constructor arguments it forwards. Existing keyword arguments keep their names and meaning; `usd_path` is now optional.
    - `SensorRuntime` subclasses may set `_ALLOW_MULTIPLE_AUTHORING_OBJECTS` to wrap more than one prim, as batched runtimes require.
    - `SingleViewDepthCameraSensor` now attaches to a pre-authored `RenderProduct` in a loaded USD asset when one exists, deriving `resolution` and `annotators` from it (both now optional), instead of always creating a new one. Requires `omni.replicator.core >= 1.13.28`.
    - `TiledCameraSensor` now derives from `SensorRuntime` and shares the annotator and render product lifecycle with the other sensor runtimes instead of duplicating it. The tiled-specific properties are unchanged, and the class additionally exposes the inherited `authoring_object` property, `attach_writer`/`detach_writer`, `annotator_init_params` and `writers` constructor arguments, and an `annotator_init_params` argument on `attach_annotators`. Setting `render_vars` now logs a warning, since tiled render products ignore it.
  - Removed
    - Removed the retired SICK TiM781 asset from `SUPPORTED_LIDAR_CONFIGS`; use the SICK picoScan100 family instead.
  - Fixed
    - Prevent SPG Lua launch scripts from being rejected by the sandbox validator.
    - Retain aliased input buffers for the lifetime of parsed generic model output structures.
    - `CameraSensor.get_data`: raise a descriptive error when an annotator returns an unexpected element count, instead of failing in the reshape.
    - `CameraSensor` and `SingleViewDepthCameraSensor` now attach the `pointcloud` annotator with `includeUnlabelled=True` by default, matching the deprecated camera API and allowing point clouds from unlabeled geometry.
    - `Lidar.create`, `Radar.create`, `Acoustic.create`, `RtxCamera.create`: author `positions` / `translations` / `orientations` / `scales` on the loaded asset’s reference root instead of the sensor prim nested inside it. Previously the transform detached the sensor origin from the housing geometry and overwrote the vendor’s mounting offset (for example, the Ouster OS1 z-offset, the TI IWRL6432AOP three-axis offset). Assets whose sensor prim is the reference root, and sensors created without an asset, are unaffected.
    - `Lidar`, `Radar`, `Acoustic` now record the asset reference root like `RtxCamera` did, so pre-authored render-product discovery is scoped to the asset subtree rather than the whole stage.

- **isaacsim.sensors.physics.examples** (1.2.4 -> 1.2.7)

  - Changed
    - Keep contact reporting active after the ant settles.
    - Updated the `ant_colored` asset path to `isaacsim/Assets/Ant/ant_colored.usd`.
    - Used a compatible ant asset in the contact and IMU sensor examples.

- **isaacsim.sensors.physics.nodes** (1.5.3 -> 1.6.2)

  - Changed
    - Updated the `ant_colored` asset path to `isaacsim/Assets/Ant/ant_colored.usd`.
  - Deprecated
    - The `readGravity` input on `IsaacReadIMU`, still honored, as the IMU settles on the specific force a real accelerometer reports.
  - Fixed
    - Updated the ant asset drives so contact reporting works after the robot settles.

- **isaacsim.sensors.rtx.ui** (1.5.1 -> 1.5.3)

  - Removed
    - Removed the Create menu action for the retired SICK TiM781 asset.
  - Fixed
    - Used USD-authored defaults for Create menu sensor variant selections.

- **isaacsim.simulation_app** (2.18.4 -> 2.19.0)

  - Added
    - Added `active_cuda_gpus` launch option for renderer selection using CUDA device ordering.
  - Changed
    - Default value of `limit_cpu_threads` reduced from 32 to 16. Carbonite’s task scheduler sees diminishing returns beyond 16 threads; users who need more can override explicitly via the `SimulationApp` constructor.
    - `SimulationApp.close(exit_code=...)` now runs the same cleanup regardless of the exit code: the nonzero fast-shutdown path previously exited before any cleanup, while the graceful path always terminated the process with status 0. A nonzero status is now applied where fast shutdown would otherwise exit with 0, so callers no longer have to choose between cleanup and a truthful exit status (for example, SIGTERM-terminated workers reporting success to distributed launchers).
  - Fixed
    - `_flush_stdio()` no longer raises on Windows; it now loads the Universal CRT explicitly and treats the flush as best-effort.
    - `_flush_stdio()` now also flushes the C stdio streams: native output such as `IApp.print_and_log` is buffered on the C/C++ side, which `os._exit` abandons, so the tail of the shutdown log (including the `Simulation App Shutting Down` marker) was lost on every `_exit` path.

- **isaacsim.storage.native** (1.9.3 -> 1.11.0)

  - Added
    - Ship a regional profile that serves reads from a regional CDN while list and stat go direct to object storage, and that sets the asset root and USD Search endpoint.
    - Support selecting an asset region profile via the `ISAACSIM_ASSET_REGION_PROFILE` environment variable.
  - Changed
    - Update the default Isaac Sim asset root to the production 6.1 URL.
    - Update the regional asset profile to the Isaac Sim 6.1 asset root.
    - Adopted Asset Region Profile naming for regional asset routing and added an explicit default profile.
  - Fixed
    - Accept configured asset roots when the Storage provider does not support directory metadata checks.
    - Asset-root validation accepts roots containing either the Isaac or NVIDIA asset tree.
    - `verify_asset_root_path`: validate versioned HTTP asset roots when `version.txt` is unavailable.

- **isaacsim.util.camera_inspector** (1.2.2 -> 1.2.5)

  - Fixed
    - Rebuild the camera list when the selected camera is deleted instead of clearing the dropdown.
    - Reset cached camera wrappers on New Stage so the live stats callback does not raise.

- **isaacsim.util.physics** (1.2.2 -> 1.2.5)

  - Changed
    - Replaced `omni.physx.scripts.utils` (`setCollider`/`removeCollider`/`hasSchema`) usage with `isaacsim.core.experimental.utils.physics` helpers and direct USD schema checks; drop the `omni.physx` dependency.

- **isaacsim.zmq.core** (1.0.0 -> 1.2.1)

  - Added
    - `Pose` proto carrying a prim’s world-space position and orientation.
  - Changed
    - The protobuf message schemas moved to the new `isaacsim.zmq.protos` extension; `isaacsim.zmq.core` is now purely the ZeroMQ socket transport. Import message classes from `isaacsim.zmq.protos` (for example, `from isaacsim.zmq.protos import Clock`) instead of `isaacsim.zmq.core`.
  - Removed
    - Protobuf codegen, the bundled protobuf/pyzmq runtime, and the `Clock`/`Image`/`Pose`/`JointStates`/`JointCommand`/`UpdatePrimAttribute` re-exports (now in `isaacsim.zmq.protos`).
    - `CameraParams` and `Bbox2D`/`BBox2DItem`/`BBox2DInfo` protos — unused by the ZMQ bridge example.

- **isaacsim.zmq.nodes** (1.1.1)

  - Added
    - Added ZeroMQ OmniGraph nodes for publishing clock, image, pose, and joint-state data and subscribing to joint commands and prim-attribute updates.

- **isaacsim.zmq.protos** (1.0.0)

  - Added
    - Added a dedicated extension for the ZeroMQ bridge protobuf schemas and generated C++ and Python bindings.

- **omni.isaac.core_archive** (5.3.1 -> 5.4.0)

  - Added
    - Added py_trees, pydot, and transitions for the state-machine tutorials.

- **omni.pip.cloud** (1.5.4 -> 1.5.5)

  - Security
    - Updated MSAL to 1.38.0.
    - Updated `cryptography` to 50.0.1.

- **omni.pip.compute** (1.9.2 -> 1.9.5)

  - Changed
    - Replaced `opencv-python-headless` 4.13.0.90 with the FFmpeg-free `opencv-python-headless-noffmpeg` 4.14.0.94rc1 package.

- **omni.usd.schema.mujoco** (1.1.1 -> 1.1.4)

  - Fixed
    - Log an error when the `mjcPhysics` plugin fails to register instead of failing silently.
    - Ship the `mjcPhysics` schema resources inside the extension (copy instead of linking to `target-deps`) so the plugin no longer goes missing when the Newton prebundle is refreshed or deployed without `target-deps`.

- **omni.usd.schema.newton** (1.2.1 -> 1.4.0)

  - Changed
    - Updated `newton-usd-schemas` to 0.4.1.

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

8. Cortex samples with ROS synchronization may perform abnormally and not be able to execute the task if the running FPS drops below 25 FPS.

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

14. The ROS 2 QoS Profile OmniGraph node is unable to save custom profiles unless you manually change the *createProfile* input to “Custom” first before updating the other fields.

15. In builds where ROS 2 joint-name override resolution does not honor `IsaacJointAPI` `isaac:NameOverride`, custom joint names might not appear on `/joint_states` or might not resolve through the **Isaac Joint Name Resolver** node. Use the authored USD joint prim names for control, or as a temporary legacy compatibility workaround only, author `isaac:nameOverride` on the affected joint prims. New joint assets should continue to use `IsaacJointAPI` `isaac:NameOverride`. Reserve lowercase `isaac:nameOverride` for non-joint prims and legacy compatibility. See [NameOverride Attribute](ROS_2.md).

16. **USD to URDF Exporter:**

    - The Collider meshes may be improperly included in the visuals. They can be manually removed from the URDF file.
    - The Body and Joints are authored in the URDF file in alphabetical order. They can be manually reordered in the URDF file.
    - Depending on the robot structure, some body names may be overriden due to the merging of different frames. Review the output and verify that it’s accurate.
    - The URDF exporter adds joint effort and velocity limits as *inf* when unbounded. This may make the URDF not import correctly if the URDF parser does not support *inf* values in Float.

17. The Isaac Sim asset path does not work directly with the Omniverse Kit file picker dialog. As a workaround, when using an S3 asset path with the Omniverse Kit file picker, copy and paste the path and hit `enter` instead of clicking **Select**.

18. Replicator synthetic data generation may require more subframes to be rendered for scenes with significant changes (e.g. moving objects or changing lighting conditions). See [RT Subframes Parameter](Synthetic_Data_Generation.md) and [subframes examples](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/subframes_examples.html#subframes-examples) for more information.

19. Franka Open Drawer example is not able to open the drawer by default on Blackwell GPU, increase the `self._physics_rate` to 600 will work correctly. The issue is currently under investigation.

20. When running in standalone mode, the Replicator `CosmosWriter` might skip generating videos from the recorded frames. In this case, run a few app updates before detaching the writer to make sure the videos will be generated.

21. When using Replicator for synthetic data generation (SDG) workflows, it is recommended to set the DLSS model to Quality mode to avoid rendering artifacts. At lower resolutions (especially below 600x600), the default Performance mode may cause issues such as transparent or incorrectly rendered edges in the generated images.

    ```python
    import carb.settings
    
    # Set DLSS to Quality mode (2) for best SDG results (Options: 0 (Performance), 1 (Balanced), 2 (Quality), 3 (Auto)
    carb.settings.get_settings().set("/rtx/post/dlss/execMode", 2)
    ```

22. Starting in Isaac Sim 5.0, the full Isaac Sim experience (`isaacsim.exp.full.kit`) enables Fixed Time Stepping by default so that `SimulationApp` workflows step the timeline deterministically. As a side effect, USD scenes that contain keyframe animations and that render below the target rate (typically 60 Hz) will appear slow or choppy in the GUI, because the timeline advances by a fixed `dt` per loop tick rather than by wall-clock time. The same scenes play back smoothly in USD Composer and in Isaac Sim 4.5, which use Variable stepping. To opt the GUI into Variable stepping for animation review/authoring, launch with all three of the following flags (the third prevents the `isaacsim.core.throttling` extension from re-enabling manual mode on every Play); see [Choppy or Slow Animation Playback (Fixed Time Stepping)](Help_FAQ.md) for the full discussion.

    ```bash
    ./isaac-sim.sh \
        --/app/player/useFixedTimeStepping=false \
        --/app/runLoops/main/manualModeEnabled=false \
        --/exts/isaacsim.core.throttling/enable_manualmode=false
    ```

23. The DL denoiser (DLSS Ray Reconstruction) can leave white-noise speckles on materials in simple scenes, for example purple floors in the [object reconstruction assets SDG example](Synthetic_Data_Generation.md). Disable `/rtx/dldenoiser/responsiveDenoising` to switch to a different, more temporally stable RR model; the denoiser stays on. Disabling it can introduce ghosting; for SDG that randomizes materials, wait additional subframes or reset DLSS history. See [White noise on materials with the DL denoiser](Synthetic_Data_Generation.md).

    ```python
    import carb.settings
    
    carb.settings.get_settings().set("/rtx/dldenoiser/responsiveDenoising", False)
    ```

24. In Isaac Sim 6.0 and 6.1, the RTX Lidar `echoId` field is always `0`, even for multi-echo Lidar profiles that report more than one return per emitted ray. This affects the `GenericModelOutput` buffer and every consumer that forwards the field, including the RTX sensor annotators and the ROS 2 point cloud publisher. Other per-return fields such as range and intensity are unaffected. There is no workaround; a fix is planned for a later release. See [Known issue: RTX Lidar echoId is always zero](Sensors.md).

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
| `CameraView(prim_paths_expr, name, camera_resolution, output_annotators, positions, translations, orientations, scales, visibilities, reset_xform_properties)` | `TiledCameraSensor(paths=[...], resolution=(W, H), annotators=[...])`. The `prim_paths_expr` regex selection becomes an explicit list of camera prim paths (or an `isaacsim.core.experimental.objects.Camera` instance). `output_annotators` maps directly to `annotators=`. |
| `SingleViewDepthSensor(prim_path, asset_path, position, translation, orientation)` | `SingleViewDepthCameraSensor(RtxCamera.create(path, usd_path=asset_path, translations=[[...]], orientations=[[...]]), resolution=(W, H), annotators=["depth_sensor_distance", "depth_sensor_imager", "depth_sensor_point_cloud_color", "depth_sensor_point_cloud_position"])`. Post-processing setters (`set_sensor_baseline`, `set_sensor_disparity_confidence`, etc.) keep the same names. |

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

<!-- page: migration_guides/isaac_sim_6_0/cortex_to_open_source_workflows | Cortex behavior workflow migration -->

# Cortex behavior workflow migration

The `isaacsim.cortex.framework`, `isaacsim.cortex.behaviors`, and `isaacsim.cortex.examples` extensions are deprecated in Isaac Sim 6.0. There is no drop-in replacement package. Treat Cortex as reference material and move project behavior logic into application-owned state machines, behavior trees, or task planners.

## Migration approach

1. Separate the workflow into three parts:
   - Simulation setup: stage, robot asset, world objects, and sensors.
   - Behavior policy: state machine, behavior tree, task planner, or rule loop.
   - Robot command path: inverse kinematics (IK), motion generation, gripper commands, and base commands.

2. Replace `CortexWorld` ownership with explicit application lifecycle code.

   Use `isaacsim.core.experimental.*` and `isaacsim.core.simulation_manager` for stage setup, simulation stepping, callbacks, and rendering lifecycle code. The 6.0 deprecation summary is in [Release Notes](Release_Notes.md).

3. Move behavior logic out of Cortex modules.

   Reimplement decider networks and state machines in project-owned Python, or use an open-source behavior framework such as [py_trees](https://py-trees.readthedocs.io/en/devel/). For examples that replace Cortex-style manipulation behaviors, see [State Machines for Robot Behavior](Robot_Simulation.md).

4. Replace Cortex robot command abstractions with supported robot APIs.

   Use the experimental robot packages for direct manipulator or mobile-robot command paths. For motion generation, cuMotion, and PINK integrations, see [Robot Motion (Experimental)](Robot_Simulation.md).

5. Preserve the behavior tests before deleting the Cortex dependency.

   Keep one small deterministic scene that proves the migrated behavior can initialize, tick, command the robot, recover from a reset, and stop cleanly.

## Concept mapping

| Cortex concept | Migration strategy |
| --- | --- |
| `CortexWorld` | Use explicit stage utilities, `SimulationManager` callbacks, and application-owned scene state. |
| `DfNetwork` / decider network | Reimplement as an application-owned behavior tree, state machine, or scheduler. Keep the original decision priorities as test cases. |
| `DfContext` monitors | Move world-state collection into project-owned callbacks or sensors. Update the logical state once per simulation tick before behavior evaluation. |
| Cortex commanders | Use supported manipulator, wheeled robot, motion-generation, cuMotion, or PINK APIs for command generation. |
| Cortex sample behaviors | Treat as reference implementations only. Port the task logic into your application or replace it with a simpler supported example. |
| Cortex extension samples | Generate new UI or Python extensions with the command-line interface (CLI) template workflow in [CLI extension templates](Templates.md). |

## Validation checklist

- The migrated application no longer enables `isaacsim.cortex.framework`, `isaacsim.cortex.behaviors`, or `isaacsim.cortex.examples`.
- Behavior ticks happen at the intended rate and in the intended order relative to physics callbacks.
- Logical-state monitors still update before decisions are evaluated.
- Robot commands are issued through supported 6.0 APIs and are cleared on reset or stop.
- Representative success and recovery paths from the original Cortex behavior are covered by tests or reproducible smoke scenes.

## See also

- [State Machines for Robot Behavior](Robot_Simulation.md)
- [Robot Motion (Experimental)](Robot_Simulation.md)
- [cuMotion Integration](Robot_Simulation.md)
- [PINK Integration](Robot_Simulation.md)
- [CLI extension templates](Templates.md)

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
- [ROS 2 Installation](Installation.md)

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
