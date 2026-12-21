# Isaac Sim Benchmarks

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

<!-- page: reference_material/benchmarks | Isaac Sim Benchmarks -->

# Isaac Sim Benchmarks

This page contains key performance indicators (KPIs) for Isaac Sim, captured across different reference hardware and measured using the `isaacsim.benchmark.services` extension. It also contains a guide on how to collect the same KPIs on your hardware, to compare to our published performance specs.

## GPU-Independent KPIs

These KPIs measure Isaac Sim performance independent of the GPU on which Isaac Sim is running.

**Note**

These KPIs were measured on a standardized reference machine using an Intel i9-14900k CPU and 32GB of DDR5 RAM.

| Name | Definition | Units | Value |
| --- | --- | --- | --- |
| Binary package size (Windows) | Size of Windows binary package | GB | 9.66 |
| Binary package size (Linux) | Size of Linux binary package | GB | 12.42 |
| Docker container size | Size of Docker container before extraction on [NGC](https://ngc.nvidia.com/catalog/containers/nvidia:isaac-sim) | GB | 9.97 |
| `pip` package size | Size of `pip` package as downloaded | GB |  |
| Startup time (async) | Time from launching Isaac Sim executable to `app ready` appearing in logs | seconds | 31.472 [[1]](Isaac_Sim_Benchmarks.md) 6.31 [[2]](Isaac_Sim_Benchmarks.md) |
| Startup time (non-async) | Time from initializing `SimulationApp` in standalone Python to `app ready` appearing in logs | seconds | 263 [[3]](Isaac_Sim_Benchmarks.md) 4.43 [[4]](Isaac_Sim_Benchmarks.md) |

[[1](Isaac_Sim_Benchmarks.md)]

Includes shader installation, which is typically one-time when shaders are cached.

[[2](Isaac_Sim_Benchmarks.md)]

Startup time (async) using cached shaders.

[[3](Isaac_Sim_Benchmarks.md)]

Includes shader installation, which is typically one-time when shaders are cached.

[[4](Isaac_Sim_Benchmarks.md)]

Startup time (non-async) using cached shaders.

## GPU-Dependent KPIs

These KPIs measure Isaac Sim performance on reference hardware, including frame rate for benchmark scenes and render rate for specific sensor combinations. KPIs are reported as the average KPI value across 600 frames.

**Note**

These KPIs were measured with Isaac Sim 6.3, using the measurement start described in [How benchmarks start measuring](Isaac_Sim_Benchmarks.md). They aren’t comparable with KPIs published for earlier versions; for the differences, refer to [Version 6.3.0](Isaac_Sim_Benchmarks.md). Ubuntu values were measured in the Isaac Sim container with NVIDIA driver 595.58.03, and Windows values on Windows 11 Enterprise with NVIDIA driver 596.68, unless a tab states otherwise.

**Note**

For detailed explanations of each KPI, refer to [Measuring KPIs on Local Hardware](Isaac_Sim_Benchmarks.md). Instructions on how to measure the KPIs on local hardware as well as relevant optimization tips for similar workflows are provided.

### Workstation GPUs

**GeForce RTX 5080**

**Note**

These KPIs were measured on a standardized reference machine using an Intel Core Ultra 9 285K CPU and 64 GB of DDR5 RAM.

| Name | Definition | Units | Windows | Ubuntu |
| --- | --- | --- | --- | --- |
| Full Warehouse Sample Scene Load Time | Wall-clock time to load Full Warehouse Sample Scene | Seconds | 83.61 | 96.36 |
| Full Warehouse Sample Scene FPS | Frame rate of Full Warehouse Sample Scene | Frames per second | 294.99 | 259.74 |
| Physics steps per second | Number of physics steps executed per wall-clock second with 10 O3dyn robots | Hz | 35.29 | 38.45 |
| Isaac ROS Sample Scene FPS | Frame rate of Isaac ROS Sample Scene | Frames per second | 59.84 | 67.84 |
| ROS2 render & publishing speed | Frame rate rendered and published using [ROS2 bridge](ROS_2.md) from Nova Carter ROS asset, per wall-clock second | Frames per second | 28.26 | 33.30 |
| SDG images per second (simple) | Images rendered by SDG per second, with only RGBD annotators enabled, per wall-clock second | Images per second | 37.27 | 50.57 |
| SDG images per second (complex) | Images rendered by SDG per second, with all annotators enabled, per wall-clock second | Images per second | 17.42 | 22.73 |

**RTX PRO 6000 Blackwell**

**Note**

These KPIs were measured on a standardized reference machine using an Intel Core Ultra 9 285K CPU and 64 GB of DDR5 RAM.

| Name | Definition | Units | Windows | Ubuntu |
| --- | --- | --- | --- | --- |
| Full Warehouse Sample Scene Load Time | Wall-clock time to load Full Warehouse Sample Scene | Seconds | 79.50 | 104.75 |
| Full Warehouse Sample Scene FPS | Frame rate of Full Warehouse Sample Scene | Frames per second | 295.86 | 332.23 |
| Physics steps per second | Number of physics steps executed per wall-clock second with 10 O3dyn robots | Hz | 32.30 | 37.49 |
| Isaac ROS Sample Scene FPS | Frame rate of Isaac ROS Sample Scene | Frames per second | 58.38 | 79.18 |
| ROS2 render & publishing speed | Frame rate rendered and published using [ROS2 bridge](ROS_2.md) from Nova Carter ROS asset, per wall-clock second | Frames per second | 40.32 | 46.69 |
| SDG images per second (simple) | Images rendered by SDG per second, with only RGBD annotators enabled, per wall-clock second | Images per second | 38.10 | 47.11 |
| SDG images per second (complex) | Images rendered by SDG per second, with all annotators enabled, per wall-clock second | Images per second | 18.89 | 24.38 |

**RTX 6000D**

**Note**

These KPIs were measured on a standardized reference machine using an Intel Core Ultra 9 285K CPU and 64 GB of DDR5 RAM. The Ubuntu host runs Ubuntu 24.04.2, and the Windows values were measured with NVIDIA driver 621.14.

| Name | Definition | Units | Windows | Ubuntu |
| --- | --- | --- | --- | --- |
| Full Warehouse Sample Scene Load Time | Wall-clock time to load Full Warehouse Sample Scene | Seconds | 88.96 | 107.66 |
| Full Warehouse Sample Scene FPS | Frame rate of Full Warehouse Sample Scene | Frames per second | 268.10 | 286.53 |
| Physics steps per second | Number of physics steps executed per wall-clock second with 10 O3dyn robots | Hz | 32.77 | 34.29 |
| Isaac ROS Sample Scene FPS | Frame rate of Isaac ROS Sample Scene | Frames per second | 65.88 | 67.75 |
| ROS2 render & publishing speed | Frame rate rendered and published using [ROS2 bridge](ROS_2.md) from Nova Carter ROS asset, per wall-clock second | Frames per second | 34.72 | 37.15 |
| SDG images per second (simple) | Images rendered by SDG per second, with only RGBD annotators enabled, per wall-clock second | Images per second | 38.06 | 47.49 |
| SDG images per second (complex) | Images rendered by SDG per second, with all annotators enabled, per wall-clock second | Images per second | 19.45 | 21.99 |

### Server GPUs

**L40**

**Note**

These KPIs were measured on a standardized OVX machine using two Intel Xeon Platinum 8362 CPUs and 1,024 GB of DDR4 RAM on Ubuntu 24.04. Some KPIs are measured on multi-GPU configurations, typically for 1, 4, or 8 GPUs.

| Name | Definition | Units | x1 | x4 | x8 |
| --- | --- | --- | --- | --- | --- |
| Full Warehouse Sample Scene Load Time | Wall-clock time to load Full Warehouse Sample Scene | Seconds | 126.24 | 119.99 | 128.70 |
| Full Warehouse Sample Scene FPS | Frame rate of Full Warehouse Sample Scene | Frames per second | 206.61 | 159.74 | 91.49 |
| Physics steps per second | Number of physics steps executed per wall-clock second with 10 O3dyn robots | Hz | 32.64 | 32.99 | 32.72 |
| Isaac ROS Sample Scene FPS | Frame rate of Isaac ROS Sample Scene | Frames per second | 43.29 | 41.56 | 34.22 |
| ROS2 render & publishing speed | Frame rate rendered and published using [ROS2 bridge](ROS_2.md) from Nova Carter ROS asset, per wall-clock second | Frames per second | 29.00 | 30.13 | 28.68 |
| SDG images per second (simple) | Images rendered by SDG per second, with only RGBD annotators enabled, per wall-clock second | Images per second | 29.55 | 20.53 | 17.70 |
| SDG images per second (complex) | Images rendered by SDG per second, with all annotators enabled, per wall-clock second | Images per second | 13.57 | 12.13 | 10.91 |

**RTX PRO 6000 Blackwell Server Edition**

**Note**

These KPIs were measured on a standardized RTX PRO Server using two Intel Xeon Platinum 8570 CPUs and 1,024 GB of DDR5 RAM on Ubuntu 24.04. Some KPIs are measured on multi-GPU configurations, typically for 1, 4, or 8 GPUs.

| Name | Definition | Units | x1 | x4 | x8 |
| --- | --- | --- | --- | --- | --- |
| Full Warehouse Sample Scene Load Time | Wall-clock time to load Full Warehouse Sample Scene | Seconds | 93.17 | 92.77 | 93.45 |
| Full Warehouse Sample Scene FPS | Frame rate of Full Warehouse Sample Scene | Frames per second | 205.76 | 164.47 | 151.75 |
| Physics steps per second | Number of physics steps executed per wall-clock second with 10 O3dyn robots | Hz | 34.63 | 34.58 | 34.00 |
| Isaac ROS Sample Scene FPS | Frame rate of Isaac ROS Sample Scene | Frames per second | 66.67 | 55.34 | 42.75 |
| ROS2 render & publishing speed | Frame rate rendered and published using [ROS2 bridge](ROS_2.md) from Nova Carter ROS asset, per wall-clock second | Frames per second | 38.17 | 48.24 | 47.06 |
| SDG images per second (simple) | Images rendered by SDG per second, with only RGBD annotators enabled, per wall-clock second | Images per second | 41.73 | 34.08 | 27.15 |
| SDG images per second (complex) | Images rendered by SDG per second, with all annotators enabled, per wall-clock second | Images per second | 20.91 | 17.93 | 15.95 |

## Measuring KPIs on Local Hardware

Isaac Sim KPIs can be measured using the Python scripts provided in `standalone_examples/benchmarks`. Select a category below to review benchmark details, commands, and configuration options as well as optimization tips for similar workflows.

More specific optimization guidance can be found in the [Isaac Sim Performance Optimization Handbook](Isaac_Sim_Performance_Optimization_Handbook.md).

**Note**

Run these commands from the installation directory. Before running the ROS 2 benchmarks, follow the [standalone ROS 2 setup for your platform](Installation.md).

**Startup & Loading**

Benchmarks for measuring application initialization and scene loading performance.

**Startup Time (Async)**

**Purpose:** Measure Isaac Sim initialization time in headless mode without blocking operations.

**What it measures:** Time from application launch to ready state, measured as `Runtime` for `phase: startup` in the logs.

**Command:**

**Linux**

```bash
./isaac-sim.sh --no-window --/app/quitAfter=200 --/app/file/ignoreUnsavedOnExit=1 \
  --enable isaacsim.benchmark.services
```

**Windows PowerShell**

```powershell
.\isaac-sim.bat --no-window --/app/quitAfter=200 --/app/file/ignoreUnsavedOnExit=1 `
  --enable isaacsim.benchmark.services
```

**Interpreting Results:** Look for the following in the console output:

```text
[INFO] Runtime for phase: startup = 15234 ms
```

**Typical Values:** 10-30 seconds depending on hardware and system configuration.

**Startup Time (Non-Async)**

**Purpose:** Measure Isaac Sim initialization time with synchronous loading using the Python API.

**What it measures:** Time for complete application initialization through the Python API.

**Command:**

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.simulation_app/hello_world.py \
  --enable isaacsim.benchmark.services
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.simulation_app\hello_world.py `
  --enable isaacsim.benchmark.services
```

**Interpreting Results:** Look for `Runtime` for `phase: startup` in the logs.

**Comparison:** Non-async startup is typically slower than async due to synchronous loading.

**Full Warehouse Load Time + FPS**

**Purpose:** Measure scene loading performance and rendering FPS for complex warehouse environment.

**What it measures:** Duration of stage loading phase and FPS at runtime for the given stage.

**Command:**

**Linux**

```bash
./python.sh standalone_examples/benchmarks/benchmark_scene_loading.py \
  --env-url /Isaac/Environments/Simple_Warehouse/full_warehouse.usd
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\benchmarks\benchmark_scene_loading.py `
  --env-url /Isaac/Environments/Simple_Warehouse/full_warehouse.usd
```

**Configuration:**

- Environment: full warehouse sample scene

**Interpreting Results:**

```text
[INFO] Runtime for phase: loading = 8123 ms
[INFO] Mean FPS for phase: benchmark = 45.2
```

**Performance Notes:** Loading time depends on asset complexity and storage speed. FPS varies with CPU and GPU capability.

**Optimization Tips:**

1. Use a simpler scene with fewer materials and textures.
2. Disable material loading to reduce initial loading time (`--/app/renderer/skipMaterialLoading=1`).
3. Reduce rendering quality to increase runtime FPS.

**Isaac ROS Sample Scene Load Time + FPS**

**Purpose:** Measure load time and runtime performance in stages with the ROS2 bridge enabled.

**What it measures:** Duration of stage loading phase and FPS at runtime for the given stage with the ROS2 bridge enabled. The stage uses the Nova Carter robot in a warehouse environment with animated human workers.

**Measurement:** Loading time is measure by `Runtime` for `phase: loading`. Runtime FPS is measured as `Mean FPS` for `phase: benchmark`.

**Command:**

**Linux**

```bash
./python.sh standalone_examples/benchmarks/benchmark_scene_loading.py \
  --env-url /Isaac/Samples/ROS2/Scenario/carter_warehouse_apriltags_worker.usd
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\benchmarks\benchmark_scene_loading.py `
  --env-url /Isaac/Samples/ROS2/Scenario/carter_warehouse_apriltags_worker.usd
```

**Interpreting Results:**

```text
[INFO] Runtime for phase: loading = 8556 ms
[INFO] Mean FPS for phase: benchmark = 38.7
```

**Optimization Tips:**

1. Disable material loading to reduce initial loading time (`--/app/renderer/skipMaterialLoading=1`).
2. Reduce rendering quality to increase runtime FPS.
3. Use a simpler scene with fewer materials, textures, and lighting. This will simplify the rendering work done by each render product.

**Multi-GPU:** Loading time is not impacted by the number of GPUs. Runtime FPS for this benchmark scales with GPU count - optimal GPU count is hardware dependent but typically 4 or 8 GPUs.

**Workflow Performance**

Benchmarks for measuring physics computation, rendering speed, and overall simulation performance.

**Physics Steps per Second**

**Purpose:** Measure physics simulation performance and compare CPU vs GPU physics backends for a complex robot.

**What it measures:** How many physics steps are executed per wall-clock second given a fixed step size, robot count, and Physics backend for the O3dyn robot in the full warehouse sample scene.

**Measurement:** Measured as `Mean FPS` for `phase: benchmark` given a physics dt of 1/60s.

**Command:**

**Linux**

```bash
./python.sh standalone_examples/benchmarks/benchmark_robots_o3dyn.py \
  --num-robots 10 --num-gpus 1
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\benchmarks\benchmark_robots_o3dyn.py `
  --num-robots 10 --num-gpus 1
```

**Configurations:**

- Robot Count
- Physics Backend (CPU: numpy, GPU: torch, warp)

**Linux**

```bash
# CPU Physics
./python.sh standalone_examples/benchmarks/benchmark_robots_o3dyn.py \
  --num-robots 2 --physics numpy

# GPU Physics (default: torch)
./python.sh standalone_examples/benchmarks/benchmark_robots_o3dyn.py \
  --num-robots 10 --physics warp
```

**Windows PowerShell**

```powershell
# CPU Physics
.\python.bat standalone_examples\benchmarks\benchmark_robots_o3dyn.py `
  --num-robots 2 --physics numpy

# GPU Physics (default: torch)
.\python.bat standalone_examples\benchmarks\benchmark_robots_o3dyn.py `
  --num-robots 10 --physics warp
```

**Interpreting Results:**

```text
Mean FPS: 51.706 FPS
```

Given a physics dt of `1/60`, the physics steps per second is equivalent to the FPS. A smaller physics dt will result in multiple physics steps per frame, changing the computation to be `FPS * physics steps per frame`.

**Performance Notes:** The O3dyn robot is very complex, particularly due to the simulation of the highly articulated wheels. Simpler robots will achieve faster framerates due to reduced physics computation work. Higher-spec GPUs will enable higher throughput as robot count or physics object count increases.

**Optimization Tips:**

1. Select the appropriate physics backend for the workload. It’s recommended to test with both backends to determine the optimal choice.

- *CPU Physics:* Low robot count and/or low complexity robots + scenes
- *GPU Physics:* Higher robot counts and/or higher complexity robots + scenes

2. Reduce the complexity of the robot by disabling unnecessary colliders, joints, and other components. Similarly decrease the complexity of the scene.

**Performance Scaling:** The O3dyn robot is a good example to review how CPU and GPU physics performance scales with the number of robots and the complexity of the robots.

- 1-4 robots: CPU physics is faster
- ~5 robots: CPU and GPU physics are comparable (hardware-dependent)
- 6+ robots: GPU physics is faster

**Multi-GPU:** GPU physics performance does not scale with GPU count as PhysX runs on a single GPU.

**Rendering Speed**

**Purpose:** Measure pure rendering performance with no additional physics computation.

**What it measures:** The framerate of the simulation when rendering the full warehouse sample scene with a variable number of cameras.

**Measurement:** Measured as `Mean FPS` for `phase: benchmark`

**Command:**

**Linux**

```bash
./python.sh standalone_examples/benchmarks/benchmark_camera.py \
  --num-cameras 2 --resolution 1280 720 --num-gpus 1
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\benchmarks\benchmark_camera.py `
  --num-cameras 2 --resolution 1280 720 --num-gpus 1
```

**Configurations:**

- Camera count
- Camera resolution (default: 1280x720)
- GPU count (default: all available GPUs)

**Interpreting Results:**

```text
Mean FPS: 45.36 FPS
```

**Performance Notes:** Faster GPUs will achieve better performance as camera count and/or resolution increases. GPUs with lower VRAM may struggle to render multiple high resolution cameras or high counts of lower resolution cameras.

**Optimization Tips:**

1. Use minimum number of cameras and resolution to reduce rendering work.
2. Use as many GPUs as cameras to maximize throughput. Very high resolution cameras will also benefit from multiple GPUs due to tiling.
3. If visual quality is not critical, modify render settings to reduce realism of rendered images.
4. Use a simpler scene with fewer materials, textures, and lighting. This will simplify the rendering work done by each render product.

**Multi-GPU:** Camera rendering performance most effectively scales with the number of GPUs. The more GPUs, the more cameras can be rendered in parallel, improving throughput.

**ROS 2 Render & Publishing Speed (Rendering + Physics + ROS2 Workflow)**

**Purpose:** Measure full SIL workflow performance - combining rendering, physics, ROS2 message publishing, and robot control.

**What it measures:** Simulation framerate when publishing using ROS2 bridge using Nova Carter ROS asset, per wall-clock second. A total of 11 sensors are enabled: 3 lidars + 4 stereo camera pairs

**Measurement:** Overall speed is measured as `Mean FPS` for `phase: benchmark`.

**Command:**

**Linux**

```bash
./python.sh standalone_examples/benchmarks/benchmark_robots_nova_carter_ros2.py \
  --num-robots 1 --enable-3d-lidar 1 --enable-2d-lidar 2 --enable-hawks 4
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\benchmarks\benchmark_robots_nova_carter_ros2.py `
  --num-robots 1 --enable-3d-lidar 1 --enable-2d-lidar 2 --enable-hawks 4
```

**Configuration:**

- 1x Nova Carter Robot
  - 1x 3D LiDAR sensor
  - 2x 2D LiDAR sensors
  - 4x Hawk stereo cameras (8x render products at 1920x1200p each)

**Interpreting Results:**

```text
[INFO] Mean FPS for phase: benchmark = 25.3
```

**Performance Notes:** This benchmarks uses a heavy sensor suite by default, reducing the number or resolution of sensors will improve performance. Lower VRAM GPUs (under 12GB) may not be able to render all sensors. Performance with fast CPUs will be limited by rendering speed, performance benefits will be observed with higher-spec GPUs or multi-GPU configurations.

**Optimization Tips:**

1. Reduce the camera count (`--enable-hawks 2`). This command runs 8 render products at 1920x1200p each. Reducing the camera count will reduce the number of render products and improve performance.
2. If visual quality is not critical, modify render settings to reduce accuracy of rendered images.
3. Use a simpler scene with fewer materials, textures, and lighting. This will simplify the rendering work done by each render product.

**Multi-GPU:** Performance scales with the sensor count. The more sensors, the more GPUs will help improve throughput. For server-grade hardware, simulating 4 Nova Carters with full sensor suites is feasible with 4x or 8x GPUs.

**RTX Lidar ROS2 PointCloud2 Metadata Publishing**

**Purpose:** Measure RTX Lidar performance when publishing PointCloud2 messages with configurable metadata fields using ROS2.

**What it measures:** Simulation framerate when creating multiple RTX Lidar sensors, each with their own ROS2 OmniGraph that publishes PointCloud2 messages with configurable metadata fields, in the full warehouse sample scene.

**Measurement:** Overall speed is measured as `Mean FPS` for `phase: benchmark`.

**Command:**

**Linux**

```bash
./python.sh standalone_examples/benchmarks/benchmark_rtx_lidar_ros2_pcl_metadata.py \
  --num-frames 10 --num-sensors 2 --metadata \
  Intensity \
  Timestamp \
  EmitterId \
  ChannelId \
  MaterialId \
  TickId \
  HitNormal \
  Velocity \
  ObjectId \
  EchoId \
  TickState
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\benchmarks\benchmark_rtx_lidar_ros2_pcl_metadata.py `
  --num-frames 10 --num-sensors 2 --metadata `
  Intensity `
  Timestamp `
  EmitterId `
  ChannelId `
  MaterialId `
  TickId `
  HitNormal `
  Velocity `
  ObjectId `
  EchoId `
  TickState
```

**Configuration:**

- 2x RTX Lidar sensors (Example_Rotary)
- All metadata fields enabled (Intensity, Timestamp, EmitterId, ChannelId, MaterialId, TickId, HitNormal, Velocity, ObjectId, EchoId, TickState)
- Full warehouse sample scene
- ROS2 bridge publishing PointCloud2 messages per sensor

**Configuration Options:**

**Linux**

```bash
# Fewer sensors
./python.sh standalone_examples/benchmarks/benchmark_rtx_lidar_ros2_pcl_metadata.py \
  --num-sensors 1 --metadata Intensity ObjectId

# Solid state lidar
./python.sh standalone_examples/benchmarks/benchmark_rtx_lidar_ros2_pcl_metadata.py \
  --num-sensors 2 --lidar-type Solid_State --metadata Intensity ObjectId

# Fewer metadata fields
./python.sh standalone_examples/benchmarks/benchmark_rtx_lidar_ros2_pcl_metadata.py \
  --num-sensors 2 --metadata Intensity ObjectId
```

**Windows PowerShell**

```powershell
# Fewer sensors
.\python.bat standalone_examples\benchmarks\benchmark_rtx_lidar_ros2_pcl_metadata.py `
  --num-sensors 1 --metadata Intensity ObjectId

# Solid state lidar
.\python.bat standalone_examples\benchmarks\benchmark_rtx_lidar_ros2_pcl_metadata.py `
  --num-sensors 2 --lidar-type Solid_State --metadata Intensity ObjectId

# Fewer metadata fields
.\python.bat standalone_examples\benchmarks\benchmark_rtx_lidar_ros2_pcl_metadata.py `
  --num-sensors 2 --metadata Intensity ObjectId
```

**Interpreting Results:**

```text
[INFO] Mean FPS for phase: benchmark = 25.3
```

**Performance Notes:** Enabling more metadata fields increases the amount of data published per PointCloud2 message, which may reduce throughput. Performance depends on sensor count, metadata field count, and GPU capability.

**Optimization Tips:**

1. Reduce the number of metadata fields to only those required for your use case.
2. Reduce the number of sensors to minimize parallel publishing overhead.
3. Use a simpler scene with fewer materials, textures, and lighting to reduce rendering work.

**Synthetic Data Generation**

Benchmarks for measuring synthetic data generation performance and throughput.

**SDG Images per Second (Simple)**

**Purpose:** Measure synthetic data generation performance with basic annotations

**What it measures:** Image generation rate with RGB and depth annotations for 500 prims, randomizing pose/orientation/scale/color per frame.

**Measurement:** Overall speed is measured as `Mean FPS` for `phase: benchmark`. Images generated per second is measured as `Mean FPS * number of cameras`.

**Command:**

**Linux**

```bash
./python.sh standalone_examples/benchmarks/benchmark_sdg.py \
  --num-cameras 2 --resolution 1280 720 --asset-count 100 \
  --annotators rgb distance_to_image_plane --skip-write
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\benchmarks\benchmark_sdg.py `
  --num-cameras 2 --resolution 1280 720 --asset-count 100 `
  --annotators rgb distance_to_image_plane --skip-write
```

**Configuration:**

- 2 cameras at 1280x720 resolution
- 100 count per asset type (5 types for total of 500 prims)
- RGB + depth annotations only
- Skip disk write for pure generation speed

**Interpreting Results:**

```text
[INFO] Mean FPS for phase: benchmark = 15.8
```

The throughput can be calculated as `Mean FPS * number of cameras` to yield the total number of images generated per second.

**Performance Notes:** The usage of the *–skip-write* flag improves performance by skipping the disk write step, which can cause a bottleneck due to IO operations. Randomization of pose/orientation/material are CPU-intensive operations currently.

**Optimization Tips:**

1. If saving to disk, review the I/O Optimization Guide in the Replicator documentation to optimize throughput.
2. Decrease total number of assets in the scene.
3. Minimize randomization operations, review are CPU-intensive.

**Multi-GPU:** Performance scales most effectively based on camera count and resolution. The more cameras, or higher the resolution, in the scene, the more GPUs will help improve throughput. This default benchmark with two 720p cameras does not scale well with more GPUs because it is limited by randomization operations.

**SDG Images per Second (Complex)**

**Purpose:** Measure synthetic data generation performance with full suite of annotators enabled.

**What it measures:** Image generation rate with all annotators enabled for 500 prims, randomizing pose/orientation/scale/color per frame.

**Measurement:** Overall speed is measured as `Mean FPS` for `phase: benchmark`. Images generated per second is measured as `Mean FPS * number of cameras`.

**Command:**

**Linux**

```bash
./python.sh standalone_examples/benchmarks/benchmark_sdg.py \
  --num-cameras 2 --resolution 1280 720 --asset-count 100 \
  --annotators all --skip-write
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\benchmarks\benchmark_sdg.py `
  --num-cameras 2 --resolution 1280 720 --asset-count 100 `
  --annotators all --skip-write
```

**Configuration:**

- 2 cameras at 1280x720 resolution
- 100 count per asset type (5 types for total of 500 prims)
- All available annotators enabled
- Skip disk write for pure generation speed

**Annotators Available:**

- RGB
- Distance to Image Plane
- Distance to Camera
- Bounding Box 2D Tight
- Bounding Box 2D Loose
- Bounding Box 3D
- Semantic Segmentation
- Instance Segmentation
- Occlusion
- Normals
- Motion vectors
- Camera Parameters
- Point Cloud
- Skeleton Data

**Interpreting Results:**

```text
[INFO] Mean FPS for phase: benchmark = 4.2
```

The throughput can be calculated as `Mean FPS * number of cameras` to yield the total number of images generated per second.

**Performance Notes:** The usage of the `--skip-write` flag improves performance by skipping the disk write step review can cause a bottleneck due to IO operations. Randomization of pose/orientation/material are CPU-intensive operations, limiting GPU scaling.

**Optimization Tips:**

1. Disable unneeded annotators to improve performance for specific use cases.
2. If saving to disk, review the I/O Optimization Guide in the Replicator documentation to optimize throughput.
3. Decrease total number of assets in the scene.
4. Minimize randomization operations, review are CPU-intensive.

**Multi-GPU:** Performance scales most effectively based on camera count and resolution. The more cameras, or higher the resolution, in the scene, the more GPUs will help improve throughput. This default benchmark with two 720p cameras does not scale with more GPUs because it is limited by randomization operations rather than rendering.

## How benchmarks start measuring

Each benchmark script on this page starts its `benchmark` phase from the same simulation state on every machine: the same physics step count, simulation time, and body state. Hardware speed affects how long loading takes, but not the state in which measurement starts.

The `loading` phase ends with the following steps:

1. With the timeline paused and physics held, the benchmark hides viewport overlays such as the grid and gizmos, so render products show only scene content. It then waits until USD loading and renderer streaming are idle and every camera without a tick rate delivers a frame.
2. The timeline plays for a fixed number of app updates, called the warmup. If renderer streaming is still busy after the warmup, rendering continues with physics held until streaming is idle. Hardware-dependent waiting happens only while physics is held: in step 1 and in this streaming drain.
3. The benchmark verifies the physics step count, simulation time, and output of time-driven sensors: RTX Lidar, RTX Radar, and cameras with a tick rate. It checks these values once and doesn’t wait for them.
4. The `loading` phase stops, the benchmark writes a loading audit, and the `benchmark` phase starts immediately.

The `data/benchmark_profiles.json` file of the `isaacsim.benchmark.services` extension sets the minimum number of warmup updates for each benchmark:

| Benchmark | Warmup updates | Notes |
| --- | --- | --- |
| `benchmark_workflow_manipulation_vision_cumotion` | 60 |  |
| `benchmark_workflow_sdg_cosmos_writer` and `benchmark_workflow_sdg_physics_randomization` | 0 | Scene settling is part of the measured workload. |
| `benchmark_mobility_gen_recording` | 0 | The benchmark steps physics itself and never plays the timeline. |
| All other benchmarks | 20 | Default. |

When a benchmark has time-driven sensors, the warmup lasts at least two periods of the slowest sensor plus two updates, so a low `--tick-rate` lengthens it. The loading audit records the number of warmup updates used.

Common reasons that a benchmark fails instead of measuring:

- Any code logs an error during loading.
- Physics steps while the timeline is paused.
- USD loading occurs during the warmup.
- The step count, simulation time, or time-driven sensor output at the measurement start doesn’t match the expected value.
- Rendering is asynchronous, or the run loop doesn’t use a fixed timestep, at the measurement start.
- Loading, or the streaming drain after the warmup, doesn’t finish within the timeout (300 seconds by default).

The benchmark script then exits with a nonzero exit code and doesn’t publish its loading results.

Benchmarks run with the base Python app (`SimulationApp`). Asynchronous rendering during playback isn’t supported, so don’t pass `--/app/asyncRendering=true` to a benchmark script.

### Loading audit

Each successful measurement start writes a `loading_<audit-id>.json` file to the metrics output folder and prints the same record to the console on a line that starts with `BENCHMARK_LOADING_AUDIT`. The audit records the loading readiness checks, the state at the measurement start, and any renderer streaming during the warmup. Compare the audits of two runs to confirm that both started from the same state.

### Comparing with earlier results

In earlier versions, the `benchmark` phase started after a short unverified warmup, or none. The `loading` phase now also includes the readiness checks and the verified warmup. This changes the results as follows:

- Benchmark-phase frame times exclude cold first frames, so they decrease. The decrease is largest for sensor benchmarks with few measured frames.
- Loading times, including the Full Warehouse Sample Scene Load Time, increase.

Don’t compare results that use this start with results from earlier versions. Measure a new baseline instead. For the other benchmark changes in 6.3, refer to [Version 6.3.0](Isaac_Sim_Benchmarks.md).

### Custom benchmarks

To start your own benchmark script the same way, call `finish_loading` after the final scene, sensor, and controller setup, instead of calling `store_measurements` and `set_phase` to start the `benchmark` phase. `finish_loading` stores the loading measurements and starts the `benchmark` phase. Call it during a phase whose name starts with `loading`, with the timeline not playing, and pass the absolute paths of every render product that the benchmark uses (an empty list if it renders nothing). A benchmark that isn’t listed in the profile file uses the default of 20 warmup updates. For the required call sequence, refer to the [isaacsim.benchmark.services API documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.benchmark.services/docs/index.html).

## How benchmarks validate their results

After the `benchmark` phase, each benchmark in the following table checks that it did its work, for example that the robots moved and the sensors produced data. The benchmark stores the measured phase before validation starts, so validation doesn’t change the measured KPIs. Validation first records the end state without advancing the simulation; camera and RTX sensor captures and writer drains run with the timeline paused. Afterwards, only `benchmark_rtx_lidar_ros2_pcl_metadata` resumes playback briefly, to confirm that every topic still publishes.

| Benchmark | Checks |
| --- | --- |
| `benchmark_scene_loading` | Each camera delivers a non-empty RGB frame that shows labeled instances. In canonical runs, also a golden RGB image, which is the expected image shipped with the references, and the instance segmentation coverage. Scene loading also checks the composed stage and its resolved dependencies. |
| `benchmark_camera` | Every camera delivers a non-empty RGB frame. The first camera also shows labeled instances and, in canonical runs, matches a golden RGB image and the instance segmentation coverage. Only the first camera has references: the other cameras’ orientations depend on `--num-cameras`, but the first camera’s pose is the same for any camera count. |
| `benchmark_single_view_depth_sensor` | Depth values and instance segmentation coverage. |
| `benchmark_rtx_lidar`, `benchmark_rtx_radar`, and `benchmark_rtx_lidar_ros2_pcl_metadata` | The last scan each sensor completes at the end of measurement: not empty, finite values, and statistics of the return count and range. The ROS 2 benchmark also requires a new message on every topic. |
| `benchmark_physx_lidar` | Finite readings, hits, and ranges. |
| Robot benchmarks (`benchmark_robots_*` and `benchmark_sim_stability_nova_carter`) | The requested robots exist, and their end poses. Some also record wheel tracking or joint-limit metrics. UR10 checks that its controller ran on every measured step. Nova Carter ROS 2 and simulation stability check that physics stepped. Nova Carter ROS 2 also checks that every robot consumed its drive command, and checks its lidar scans. |
| `benchmark_robot_motion_lula_rmpflow` and `benchmark_robot_motion_cumotion_rmpflow` | The controller ran on every measured physics step, and its joint targets are finite and within limits. The benchmarks also record the tool error to the target. |
| `benchmark_mobility_gen_recording` | The robot’s end pose, and one recorded state per measured physics step, ending at the live state. |
| `benchmark_sdg` | One writer callback per measured frame. Without `--skip-write`, also every frame of every annotator and camera in the dataset. |
| `benchmark_workflow_sdg_cosmos_writer` | Exactly *N* + 1 frames per modality for *N* measured frames, because the writer also writes one frame when measurement starts. Also that the bodies moved and that rendered poses match the physics poses. |
| `benchmark_workflow_sdg_physics_randomization` | The bodies moved, and one writer callback per measured frame. With functional randomization (the default), also that rendered poses match the physics poses. Without `--skip-write`, also every dataset frame. |
| `benchmark_workflow_manipulation_vision_cumotion` | Robot end poses, delivered commands, and physics steps. Without `--skip-write`, also at least one frame from each camera. |

The scene loading, camera, depth sensor, RTX sensor, Nova Carter ROS 2, and simulation stability benchmarks also check that each sensor kept its pose, resolution, and output rate from loading, and each camera its calibration. Only canonical runs of the scene loading and camera benchmarks compare golden RGB images, and `benchmark_camera` compares them only for its first camera.

### Validation outputs

Each run writes `<benchmark>/<run-id>/validation.json` and its artifacts, such as captured images, depth arrays, and robot poses, under `_testoutput/benchmark_validation` in the working directory. `<benchmark>` is the benchmark’s `workflow_name`, which is the script name without `.py`, except that `benchmark_robots_o3dyn.py` uses `benchmark_o3dyn_robot` and `benchmark_rtx_lidar_ros2_pcl_metadata.py` uses `benchmark_rtx_lidar_ros2_metadata`. Set `ISAAC_BENCHMARK_VALIDATION_OUTPUT` to write them elsewhere.

The console shows a line that starts with `BENCHMARK_VALIDATION` with the statuses and the report path, a `BENCHMARK_VALIDATION_CHECK` line for each check that didn’t pass, and a `BENCHMARK_VALIDATION_REFERENCE` line with the reason whenever `reference_status` isn’t 1, including “Configuration not referenced” for custom configurations.

The benchmark records five status KPIs with the phase `validation`. The Evobot benchmark uses one phase per robot population, such as `validation_10_robots`. When several populations have the same size, the earlier ones get a `_population_<index>` suffix.

| KPI | Meaning |
| --- | --- |
| `validation_execution_status` | 1 when every capture and structural check passed, otherwise 0. |
| `reference_status` | 1 when the reference matched. 0 when a canonical run doesn’t match its reference: a value is outside its limit or wasn’t recorded, the reference file is missing or invalid, or the reference can’t be selected. -1 for a custom configuration. |
| `correctness_status` | 1 when every check passed and the reference matched. 0 when any check failed or `reference_status` is 0. Otherwise -1, for example for a custom configuration, or when a check couldn’t complete and none failed. |
| `performance_valid` | 1 when every check passed and the reference didn’t fail, otherwise 0. |
| `canonical_configuration` | 1 when the run’s arguments are one of the benchmark’s canonical variants, otherwise 0. |

When validation fails, the benchmark still writes its metrics, then exits with a nonzero exit code.

### References

The expected results ship with the benchmarks, in `standalone_examples/benchmarks/references/<benchmark>/<reference>/reference.json`, where `<reference>` is usually the variant name. Each file lists the expected values, such as poses, joint states, sensor statistics, work and dataset counts, and visible instances, each with its limit. The scene loading and camera references also hold golden PNG images. Open these files to see what a run is expected to produce.

The Evobot benchmark has one reference per robot population, in folders named `population_<index>`. Validation finds the references next to the running benchmark script, in the source tree and in packaged builds. The same reference applies on every machine, whatever the GPU model, GPU count, or CPU, with one exception.

For its canonical `default` variant, `benchmark_camera` has two references for its first camera: `alone`, when no other render product of the benchmark renders on that camera’s GPU, and `shared`, when one does, for example when both cameras run on one GPU. A known RTX issue makes a camera that shares its GPU with another render product render indirect light darker, so the split remains until the issue is fixed. Validation selects the reference from the GPU assignment that the loading audit records. If the assignment isn’t recorded, validation fails with a message that starts with “Reference not selected: render sharing undetermined”. Custom configurations aren’t compared, so the split doesn’t apply to them.

References are versioned with the benchmark scripts: the references in a given version of Isaac Sim are the expected results for that version’s scripts.

Whether a run is compared with a reference depends on its arguments:

- **Canonical variants** are the argument sets listed under `variants` for each benchmark in `data/benchmark_profiles.json` of the `isaacsim.benchmark.services` extension. Examples are `default`, or `rotary` and `solid_state` for RTX Lidar. They are short configurations, such as `benchmark_camera.py --num-frames 10 --num-cameras 2`.
- Matching requires the same arguments, so an extra argument makes the run custom, even if it sets a default value. Matching ignores arguments that don’t change the output, such as `--no-window`, `--backend-type`, and `--gpu-frametime`, and Kit settings that start with `--/`.
- The benchmark compares a canonical run with its variant’s reference. The run fails validation when a value is outside its limit (“Results differ from the shipped reference”) or when no reference file exists (“No reference for <benchmark>/<reference>”).
- Kit settings can still change the results. The benchmark still compares a canonical run that has `--/` settings for rendering or simulation, so the run can fail.
- **Custom configurations** use any other arguments, including the commands on this page. They run every execution check, compare nothing with a reference, and report `reference_status` -1 (“Configuration not referenced”) without failing. Benchmarks without variants, such as the workflow benchmarks, always run as custom configurations.

#### Updating references

If you change a benchmark on purpose in a way that changes its results, its canonical runs fail with “Results differ from the shipped reference”. Regenerate the references and commit them with the change. In the Isaac Sim source repository:

1. Run each affected canonical variant at least three times, ideally on different GPUs and CPUs. Each run writes its report under `_testoutput/benchmark_validation`, or under `ISAAC_BENCHMARK_VALIDATION_OUTPUT` if you set it. For `benchmark_camera`, collect at least three runs for each of its two references: on one GPU for `shared`, and with each camera on its own GPU, such as on two GPUs, for `alone`.
2. Regenerate the references with `tools/isaac/update_benchmark_references.py --from-artifacts <run directories>`. Use `--benchmark` to limit the update to some benchmarks, and `--dry-run` to print the changes without writing them. The tool writes only the references that a benchmark profile declares, in `source/standalone_examples/benchmarks/references`, and skips reports for any other benchmark or variant.
3. Review the changed reference files as a normal diff, and commit them with the change. Golden PNG images are stored with Git LFS, so install Git LFS before you commit them.

For all options, refer to the “Updating benchmark references” section of the [isaacsim.benchmark.services API documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.benchmark.services/docs/index.html).

### Limitations

Validation can’t capture images from cameras that have a tick rate, so `benchmark_camera.py` with `--tick-rate` greater than 0 fails validation. Use the default tick rate of 0, as the commands on this page do.

## Understanding Benchmark Outputs

This section walks through the outputs of the benchmark script to explain the different metrics and how to interpret them.

The benchmark script outputs a summary report and a raw metric file, and writes a validation report as described in [How benchmarks validate their results](Isaac_Sim_Benchmarks.md). The summary report is a concise summary of the benchmark results. The metrics file contains the raw metrics that are parsed into the summary report. The log indicates where the metrics file is stored.

### Summary Report

The summary report is output to the console for every benchmark script. It provides a concise summary of the benchmark results.

**Example Output:**

```text
|----------------------------------------------------|
|                   Summary Report                   |
|----------------------------------------------------|
| workflow_name: benchmark_robots_nova_carter_ros2   |
| num_robots: 2                                      |
| num_gpus: 1                                        |
| num_3d_lidar: 1                                    |
| num_2d_lidar: 2                                    |
| num_hawks: 4                                       |
| num_cpus: 32                                       |
| gpu_device_name: NVIDIA GeForce RTX 4090           |
|----------------------------------------------------|
| Phase: loading                                     |
| System Memory RSS: 17.021 GB                       |
| System Memory VMS: 145.177 GB                      |
| System Memory USS: 16.997 GB                       |
| GPU Memory Tracked: 1.124 GB                       |
| Runtime: 5549.776 ms                               |
|----------------------------------------------------|
| Phase: benchmark                                   |
| System Memory RSS: 17.021 GB                       |
| System Memory VMS: 145.177 GB                      |
| System Memory USS: 16.997 GB                       |
| GPU Memory Tracked: 1.124 GB                       |
| Mean FPS: 51.706 FPS                               |
| Real Time Factor: 0.849                            |
| Runtime: 11772.105 ms                              |
| Frametimes (ms):    mean |  stdev |   min |   max  |
| App_Update         19.34 |   0.39 | 18.92 | 20.42  |
| Physics            17.61 |   0.08 | 17.52 | 17.99  |
|----------------------------------------------------|
```

#### Configuration Section

The first section shows the benchmark configuration and system information.

```text
|----------------------------------------------------|
| workflow_name: benchmark_robots_nova_carter_ros2   |
| num_robots: 2                                      |
| num_gpus: 1                                        |
| num_3d_lidar: 1                                    |
| num_2d_lidar: 2                                    |
| num_hawks: 4                                       |
| num_cpus: 32                                       |
| gpu_device_name: NVIDIA GeForce RTX 4090           |
|----------------------------------------------------|
```

It’s populated with the `workflow_metadata` dictionary passed into the `BaseIsaacBenchmark` object defined in each benchmark script.

#### Loading Phase Metrics

The loading phase measures resource usage during scene loading and other setup steps, including the warmup described in [How benchmarks start measuring](Isaac_Sim_Benchmarks.md):

- **System Memory RSS:** Resident Set Size of the process in GB
- **System Memory VMS:** Virtual Memory Size of the process in GB
- **System Memory USS:** Unique Set Size of the process in GB
- **GPU Memory Tracked:** VRAM utilized by the GPU in GB
- **Runtime:** Wall-clock time in milliseconds

#### Benchmark Phase Metrics

The benchmark phase measures performance during active simulation:

**Performance Metrics:**

- **Mean FPS:** Computed as `1000/mean_app_update_frametime` where `mean_app_update_frametime` is the average frametime of the app update phase in milliseconds.
- **Real Time Factor:** A ratio of how close simulation time is to wall-clock time. Computed as `simulation_time / wall_clock_time` where `simulation_time` is the total time simulated and `wall_clock_time` is the real-world time elapsed.
- **Runtime:** The wall-clock duration in milliseconds of the benchmark phase.

**Frametime Breakdown:**

The frametimes section shows detailed timing for different simulation components:

- **App_Update:** One app update represents one frame of the simulation. In default configurations, this typically involves one physics step and one render step.
- **Physics:** The duration of the physics step. This is a component of the total `app_update` frametime, representing the duration of physics computation work.
- **GPU:** The duration of GPU work. This is a component of the total `app_update` frametime, representing the duration of rendering work. This is only collected when the `--gpu-frametime` flag is enabled.

For further insight into how the frametime breaks down for a specific workflow, refer to [Profiling Performance Using Tracy](Debugging_Profiling.md) for details on using the Tracy profiler to profile the simulation.

**Note**

One app update is characterized by some amount of physics compute and some amount of rendering work for the given frame. The sum of these two components are not expected to equal the app_update frametime due to parallelization, other overhead, and any dedicated per frame compute.

### Interpreting Results

This section details how to interpret some of the key results explained in the previous sections, specifically as they relate to hardware selection.

**Mean FPS:**

The Mean FPS is the key metric to consider when selecting hardware. It is the average frame rate of the simulation over the course of the benchmark. It is a good indicator of the overall performance of the hardware for a given workflow.

**GPU Memory Tracked:**

The GPU Memory Tracked metric indicates the amount of VRAM needed by the workflow. Workflows that involve large scenes, high resolution cameras, or large amounts of sensors will require more VRAM.

**Physics Frametime:**

A Physics Frametime very close to the App Update frametime indicates that the physics computation may be bottlenecking the performance. With GPU Physics, higher-spec GPUs will scale better with more physics objects and/or higher complexity robots.

**GPU Frametime:**

With a GPU frametime very close to the App Update frametime, it indicates that the GPU rendering might be bottlenecking the performance. Adding additional GPUs or using a higher-spec GPU will help improve performance. Otherwise, if the GPU frametime is much lower than the App_Update frametime, it indicates that CPU performance might be the bottleneck.

## Benchmark Methodology Changes

This section tracks changes to benchmark methodologies, measurement scripts, and hardware configurations across Isaac Sim versions to enable accurate version-to-version comparisons.

**Note**

When comparing benchmark results between versions, ensure you account for any methodology or hardware changes listed below.

### Version 6.3.0

Isaac Sim 6.3 changes how the standalone benchmarks load their scenes, start measuring, and check their results. These changes move the KPIs independently of product performance, so the 6.3 KPIs on this page aren’t comparable with the KPIs published for 6.2 and earlier. To compare an earlier version with 6.3, measure both versions with the same method.

#### Why 6.3 results differ from 6.2

In 6.2 and earlier, work that isn’t part of a benchmark’s workload could land in the measured frames, and some benchmarks did work that their names don’t describe. 6.3 moves that work out of the measurement or removes it.

| Change | Effect on results |
| --- | --- |
| Fixed, verified measurement start | Loading, shader compilation, and renderer streaming finish with physics held, and a fixed warmup runs before measurement, so every machine starts measuring from the same simulation state. Benchmark-phase frame times no longer include cold first frames, so FPS increases, most for short sensor benchmarks. Load times increase, because the `loading` phase now includes the readiness checks and the warmup. For details, refer to [How benchmarks start measuring](Isaac_Sim_Benchmarks.md). |
| Synchronous USD loading | In 6.2, the benchmarks requested synchronous USD loading through a setting key that Kit doesn’t read, so assets could still load while frames were measured. 6.3 sets `/omni.kit.plugin/syncUsdLoads`, so the stage finishes loading before measurement. |
| Renderer and material readiness | The `loading` phase waits for the RTX renderer to attach and for the material library to finish building its cache, including in benchmarks without a camera, such as the O3dyn physics benchmark. In 6.2, renderer startup could land in the measured frames and lower the reported FPS. |
| Work outside the workload removed | Headless runs don’t render the viewport. RTX Lidar and RTX Radar debug drawing is opt-in (`--debug-draw`), and so is Python profiling. The Nova Carter ROS 2 benchmark no longer runs image validation. |
| SDG frame accounting | The SDG benchmarks wait inside the `benchmark` phase until every frame reaches the writer, so the reported FPS covers all 600 frames. Earlier versions could report FPS before the last frames were written. |
| Post-run validation | Benchmarks with workload checks validate their results after the `benchmark` phase. Validation doesn’t affect timing. For details, refer to [How benchmarks validate their results](Isaac_Sim_Benchmarks.md). |

The 6.3 KPIs also use different reference hardware:

- The RTX PRO 6000 Blackwell Server Edition KPIs were measured on a server with two Intel Xeon Platinum 8570 CPUs. Earlier KPIs used a server with two Intel Xeon 6 6960P CPUs.
- KPIs for the RTX 6000D were added.

**Measurement Changes:**

- Benchmarks start measuring from a fixed, verified simulation state, and warmup runs in the `loading` phase. Results aren’t comparable with earlier versions. For details, refer to [How benchmarks start measuring](Isaac_Sim_Benchmarks.md).
- Asynchronous rendering during measurement isn’t supported.
- Physics frame times exclude physics steps buffered before the `benchmark` phase, such as warmup steps.

**Script Changes:**

- Removed the `--async-render-handshake` option from `benchmark_robots_nova_carter_ros2.py`, `benchmark_sim_stability_nova_carter.py`, and `validation/benchmark_robots_nova_carter_ros2_validation.py`.
- Removed the `validation/benchmark_async_handshake_validation.py` script.
- `benchmark_workflow_manipulation_vision_cumotion.py` no longer reports a separate `planner_warmup` phase; planner warmup is part of the `loading` phase.
- `benchmark_robot_motion_lula_rmpflow.py` no longer reports the `rmpflow_setup` phase.
- `benchmark_single_view_depth_sensor.py`: the cameras now face the rack rows across the aisle instead of looking along it, so its results aren’t comparable with earlier versions.
- Benchmarks with workload checks validate their results after the `benchmark` phase and record validation status KPIs with the phase `validation`. For details, refer to [How benchmarks validate their results](Isaac_Sim_Benchmarks.md).
- Benchmark scripts exit with a nonzero exit code when the measurement start or validation fails.

### Version 6.0.0

**Measurement Changes:**

- Updated reference hardware CPU for workstation hardware from Intel i9-14900k to Intel Core Ultra 9 285K for workstation GPU KPIs

**Script Changes:**

- No changes to benchmark scripts in this version

### Version 5.1.0

**Measurement Changes:**

- Motion BVH disabled by default (previously enabled) - decreases rendering accuracy for motion-related sensor effects but improves rendering performance

**Script Changes:**

- Disabled default collection of GPU frametime due to slight performance impact on overall benchmark performance. Can be enabled with `--gpu-frametime` flag.

### Version 5.0.0

**Measurement Changes:**

- KPIs measured with Motion BVH (enabled by default in Isaac Sim 5.0.0) - increases rendering accuracy for motion-related sensor effects but decreases overall rendering performance

**Script Changes:**

- Disabled viewport updates by default in headless mode to improve performance (can be enabled with `--viewport-updates`)
- Physics Steps per Second (`benchmark_robots_o3dyn.py`): Added support for both CPU and GPU physics backends (previously CPU only).
  - Backend default changed from CPU to GPU (torch) physics backend
  - Robot count default changed from 2 to 10

### Version 4.5.0

**Measurement Changes:**

- Initial baseline measurements

**Script Changes:**

- Benchmark scripts introduced in `standalone_examples/benchmarks/`
