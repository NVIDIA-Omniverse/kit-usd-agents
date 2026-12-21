# Isaac Sim Performance Optimization Handbook

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Rendering modes
- Isaac Sim Performance Optimization Handbook

<!-- page: reference_material/rendering_modes | Rendering modes -->

# Rendering modes

Isaac Sim uses the NVIDIA Omniverse RTX Renderer for viewport rendering, camera sensors, and synthetic data generation workflows. Select the render mode based on the balance you need between visual fidelity, physical accuracy, latency, and throughput.

For the complete renderer setting reference, see the [Omniverse RTX Renderer documentation](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer.html).

## Rendering mode overview

| Mode | Best used for | Notes | Omniverse docs |
| --- | --- | --- | --- |
| RTX - Real-Time 2.0 | Interactive simulation, robotics workflows, and synthetic data generation where real-time performance is important. | This is the default rendering mode in Isaac Sim. It uses path tracing with NVIDIA DLSS neural rendering technologies to provide a balance of fidelity and real-time performance. | [RTX - Real-Time 2.0 mode](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt.html) |
| RTX - Interactive (Path Tracing) | High-quality still captures, validation images, and workflows that can trade performance for higher physical accuracy. | This mode accumulates samples for higher-fidelity lighting and material results. It is slower than RTX - Real-Time 2.0 and commonly requires more samples per pixel for low-noise output. | [RTX - Interactive (Path Tracing) mode](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_pt.html) |
| RTX - Minimal | Training-in-the-loop and high-throughput workflows where low latency is more important than full light transport. | This mode provides simplified rendering. It disables indirect light transport and uses only the first distant light in the scene, with hard shadows. Ambient lighting can improve visibility. | [RTX - Minimal](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_minimal.html) |

Common RTX renderer features, such as multi-GPU rendering, materials, light types, cameras, post-processing, volume rendering, texture streaming, and debug views, are documented in [RTX - Common](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_common.html).

## Select a rendering mode

For standalone Python workflows, configure the renderer when you create `SimulationApp`:

```python
from isaacsim import SimulationApp

simulation_app = SimulationApp({"renderer": "RealTimePathTracing"})
```

Common `renderer` values include:

- `RealTimePathTracing` for RTX - Real-Time 2.0.
- `PathTracing` for RTX - Interactive (Path Tracing).
- `RaytracedLighting` for RTX Real-Time (Legacy).
- `MinimalRendering` for RTX - Minimal (`Minimal` is also accepted).

For RTX - Minimal, set `minimal_shading_mode` in the `SimulationApp` launch configuration to select the shading behavior. This option maps to `/rtx/minimal/mode`. The default is `0`. Accepted values are:

- `0` — Real-Time 2.0 (reference).
- `1` — Diffuse/Glossy/Emission.
- `2` — Textured Diffuse.
- `3` — Constant Diffuse.
- `4` — No Rendering (black color output; use when only non-color AOVs such as depth or segmentation are needed).

In the Isaac Sim GUI, you can also select RTX - Minimal from the viewport render mode menu and modify shading behavior and other settings in the Rendering Settings panel.

Call `reset_render_settings()` after opening a new stage to re-apply the launch configuration, including the renderer and minimal shading mode.

You can also change the active render mode while Isaac Sim is running by setting `/rtx/rendermode`:

```python
import carb.settings

carb.settings.get_settings().set("/rtx/rendermode", "PathTracing")
```

For RTX - Minimal at runtime, set `/rtx/rendermode` to `MinimalRendering` and adjust `/rtx/minimal/mode` as needed. Other RTX - Minimal carb settings, such as `/rtx/minimal/constantColor` and ambient light options under `/rtx/sceneDb/`, are described in [RTX - Minimal limitations](Isaac_Sim_Performance_Optimization_Handbook.md) and in [RTX - Minimal](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_minimal.html).

## Material translucency and cutout opacity

Some vMaterials use fractional cutout opacity to render fine translucent or cutout details, such as layered composites, fabrics, glass, liquids, plastics, and stones. If this feature is disabled, these materials can render with incorrect opacity, missing cutout detail, or other translucency artifacts.

Set `/rtx/pathtracing/fractionalCutoutOpacity` to `true` when correct vMaterial appearance matters in RTX - Real-Time 2.0 or RTX - Interactive (Path Tracing):

```python
import carb.settings

settings = carb.settings.get_settings()
settings.set("/rtx/pathtracing/fractionalCutoutOpacity", True)
```

This setting can increase render cost. If the workflow does not depend on translucent or cutout material detail, disabling it can improve performance. See [Scene and Rendering Optimizations](Isaac_Sim_Performance_Optimization_Handbook.md) for related performance settings.

## RTX - Minimal limitations

RTX - Minimal is optimized for throughput and latency, not full lighting fidelity. Use it when simplified visual output is acceptable for the workflow.

RTX - Minimal has the following limitations:

- It disables indirect light transport.
- It uses only the first distant light source found in the scene.
- It supports hard shadows only.
- It does not reproduce all material and lighting effects available in RTX - Real-Time 2.0 or RTX - Interactive (Path Tracing).
- The `No Rendering` minimal shading mode outputs black color images and is intended for workflows that only need non-color outputs such as depth, normals, or instance segmentation.

The primary RTX - Minimal settings are `/rtx/minimal/mode`, `/rtx/minimal/constantColor`, `/rtx/sceneDb/ambientLightColor`, and `/rtx/sceneDb/ambientLightIntensity`. In standalone Python workflows, `SimulationApp` applies `/rtx/minimal/mode` from `minimal_shading_mode` when `renderer` is set to `MinimalRendering`. Use `SimulationApp.set_setting()` or carb settings directly for the other values. See [RTX - Minimal](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_minimal.html) for the full setting descriptions.

## Mode selection guidance

Use RTX - Real-Time 2.0 for most interactive robotics and simulation workflows. It provides the best default balance between quality and performance.

Use RTX - Interactive (Path Tracing) when image quality and physically accurate lighting matter more than frame time. This is commonly useful for final captures, quality comparisons, and validation images.

Use RTX - Minimal when throughput or latency is the primary requirement and the workflow does not depend on full light transport, multiple light sources, or high-fidelity material appearance.

---

<!-- page: reference_material/sim_performance_optimization_handbook | Isaac Sim Performance Optimization Handbook -->

# Isaac Sim Performance Optimization Handbook

## Understanding Isaac Sim Performance

The speed of the simulation can be influenced by a variety of factors. The physics step size, complexity of the scene, number of physics objects, and quantity/resolution of cameras and sensors all play a role in simulation performance. The below tips address common performance optimizations for each of these factors.

**Note**

The [Isaac Sim Benchmarks](Isaac_Sim_Benchmarks.md) page contains common workflows to evaluate performance as well as specific optimization recommendations based on the workflow.

**Note**

To identify performance bottlenecks, profiling the simulation can be helpful. See [Profiling Performance Using Tracy](Debugging_Profiling.md) for details on using the Tracy profiler to profile the simulation.

**Note**

For additional agent-assisted benchmarking, profiling, diagnosis, and tuning, see the [OmniPerf agent skills](https://github.com/NVIDIA/omniperf/tree/main/.agents/skills). Those skills cover Isaac Sim install, benchmark scripts, Tracy and Nsight Systems capture, and bottleneck-specific fixes.

## Physics Simulation Optimizations

1. **Physics Step Size**: The physics step size determines the time interval for each physics simulation step.

- A smaller step size will result in a more accurate simulation but will also require more computational resources and thus slow down the simulation.
- A larger step size will speed up the simulation but may result in less accurate physics.

**Note**

Adjust the physics step size in your script using the `SimulationManager.set_physics_dt(dt)` function, where dt is the desired step size in seconds.

2. **PhysX Minimum Frame Rate Clamp** (`--/persistent/simulation/minFrameRate`): caps how many `physics_dt` substeps PhysX will run per app update to catch up after a slow frame. The value represents the target minimum app frame rate; PhysX will not run so many catch-up substeps in one update that the effective frame rate would drop below it. This is a direct performance-vs-accuracy knob:

- **Raising the clamp** (for example to `60`) keeps the app frame rate up under load at the cost of physics-time accuracy: when an app update is slow, PhysX truncates the substep budget, so simulated time falls behind wall-clock and the simulation appears to run in slow motion (or, equivalently, some physics work is effectively dropped). Use this when responsiveness / rendering throughput matters more than 1:1 sim-time-to-wall-time playback.
- **Lowering the clamp** (for example to `15`) lets PhysX run more catch-up substeps after a slow frame, keeping simulated time closer to wall-clock at the cost of further reducing the visible frame rate. Use this when sim-time accuracy or determinism matters more than smoothness.

This setting is **not** the same as the timeline’s `targetFrameRate` (set via `isaacsim.core.rendering_manager.RenderingManager.set_dt()`) or the loop runner’s `/app/runLoops/main/rateLimitFrequency`. See [Architecture: Timeline, Physics, and the Renderer](Sensors.md) for the three-clock architecture.

**Note**

Adjust the PhysX minimum frame rate clamp by modifying the `--/persistent/simulation/minFrameRate=<value>` setting, where `<value>` is the target minimum app frame rate in FPS.

3. **GPU Dynamics**: Enabling GPU dynamics can potentially speed up the simulation by offloading the physics calculations to the GPU.

**Note**

This will only be beneficial if your GPU is powerful enough and not already fully utilized by other tasks. Enable or disable GPU dynamics in your script using the `SimulationManager.set_physics_sim_device(device)` function, where device is a string value of either `cuda` or `cpu`. In multi-GPU setups, a specific device can be specified by passing the device index as part of the string such as `cuda:0`.

4. **Disable Unused Fabric Output**: In standalone, headless GPU tensor workloads without cameras, livestreaming, or XR, publishing physics transforms and velocities to Fabric can add a CPU synchronization cost to every physics fetch. If your workload does not read this Fabric output, set both `/physics/fabricUpdateTransformations` and `/physics/fabricUpdateVelocities` to `false`.

Pass `--/physics/fabricUpdateTransformations=false` and `--/physics/fabricUpdateVelocities=false` through the `SimulationApp` `extra_args` configuration, or set both with Carbonite settings immediately after you create `SimulationApp`.

**Important**

Disable both settings together. Fabric runs the synchronization when either setting is enabled, so disabling only `fabricUpdateTransformations` stops pose updates without removing the synchronization cost. Do not disable these settings if your workload reads transforms or velocities from Fabric.

**Note**

If a direct-GPU workload requires Fabric output, benchmark `/physics/fabricUseGPUInterop=true` with `/physics/suppressReadback=true`. GPU interop can avoid the CPU readback for large scenes, but it can reduce performance for small scenes.

5. **Physics Scene Complexity**: The complexity of the physics objects in the scene will heavily impact the performance of the simulation.

- Simple colliders are typically the most performant. The performance scaling is as follows:

  - Primitive colliders (box, sphere, capsule, plane) are most performant.
  - Convex meshes are the next most performant (Convex Hull or Convex Decomposition approximation)
  - Cylinders are a good choice for smooth, precise rolling behavior but are more expensive than a low-vertex convex mesh approximation.

- Disable or simplify colliders that are not essential for the workflow being simulated. For example, if a robot is not expected to interact with the walls of a room, the wall colliders could be disabled while keeping the floor collider enabled.

  - Similarly, avoid unnecessary collisions. Where possible, reduce the number of object overlaps to reduce the overhead in the collision phase of the simulation.

**Note**

This applies to both the scene as a whole and individual physics objects. Complex colliders on highly-articulated robots as well as many complex collision meshes on walls, tables, etc. all add to the computational cost.

6. **Adjusting PhysX Thread Count**: The number of threads used by PhysX can be adjusted to improve performance depending on the workload.

**Note**

This is specifically applicable for CPU-based physics simulation. Dropping thread count to 0 will run synchronously on the main thread which in some simple scenes can enable speedups. The default thread count is 8. Set the thread count using `--/persistent/physics/numThreads=<value>`.

Checkout the [Physics Simulation Performance](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/guides/physics-performance.html) guide for more optimization tricks!

## Robot Asset Optimizations

A step-by-step tutorial to optimize a sample asset is provided in [Tutorial 12: Asset Optimization](Robot_Setup.md).

1. **Merge Mesh Tool**: Using the Merge Mesh tool at **Tools** > **Robotics** > **Mesh Merge Tool** can allow for a more streamlined asset structure and reduction in total mesh count.
2. **Scenegraph Instancing**: Instancing enables shareable, referenceable prim subgraphs. Using pointers to shared reference assets can reduce total memory usage for assets with repeated, identical meshes (e.g. wheels).
   - An example of instancing is described in [Tutorial 12: Asset Optimization](Robot_Setup.md). A general guide to instanceable assets can be found at [Instanceable Assets](Isaac_Lab.md).

**Note**

Instancing inherently carries some limitations related to attributes as children cannot have modified attributes from the parent reference object.

3. **Simplify Colliders**: Colliders have high computational costs. The simpler, the collision shape, the more performant the simulation behaves.
   - A reduction in contact points brings substantial performance improvements. For wheel colliders, it’s recommended to use a simple cylinder or sphere collider instead of a mesh collider. This greatly simplifies contact with the ground plane, increasing performance and allows the robot to drive smoothly over terrain.
   - For a robot, use the simplest approximations possible that provide the needed level of precision. For example, for a mobile robot, a cube approximation is often sufficient for the body.
   - Reducing the total number of colliders is also beneficial. Consider whether every collider added to the asset needs to be enabled. Selectively disabling/enabling colliders can greatly reduce computational cost.

**Note**

Higher precision applications require using mesh colliders rather than simplified shapes. There are different approximations available and the choice of each one is a tradeoff between performance and precision.

4. **Disable Self Collisions**: Disabling self collisions from an Articulation Root could reduce computational load and create substantial speedups at runtime if not needed.

**Note**

This is highly usecase-dependent. With a complex articulated hand, self collisions are necessary to avoid interpenetrations and provide realistic collisions. For a wheeled mobile robot with some internal geometries, it is likely an unnecessary load to compute any collisions other than those with the external environment.

## Scene and Rendering Optimizations

For an overview of available renderer modes and when to use each one, see [Rendering modes](Isaac_Sim_Performance_Optimization_Handbook.md).

1. **Simplify the Scene**: Reducing the complexity of the scene, implementing level of detail (LOD), culling invisible objects, and optimizing the physics settings.

**Note**

Isaac Sim provides several tools for simplifying your scene

- [Scene Optimizer](https://docs.omniverse.nvidia.com/extensions/latest/ext_scene-optimizer.html): kit extension that performs scene optimization on the USD level
- [Mesh Merge Tool](Robot_Setup.md): Isaac Sim utility to merge multiple meshes to a single mesh

**Note**

During realtime simulation, the gizmos (including floor grids) automatically disappear to optimize performance. They reappear when the simulation is paused or stopped.

2. **Using RTX Real-Time 2.0**: (see [RTX - Real-Time 2.0 mode](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt.html))

   - RT2 is the new default rendering mode in Isaac Sim. It offers both accuracy and performance improvements over the previous RTX Real-Time mode.
   
   - For training-in-the-loop or other workflows that prioritize throughput over full light transport, consider RTX - Minimal for faster performance. In standalone Python, set `renderer` to `MinimalRendering` in the `SimulationApp` launch configuration and use `minimal_shading_mode` to choose the simplified shading behavior. See [Rendering modes](Isaac_Sim_Performance_Optimization_Handbook.md) for mode selection guidance.
   
   - The retrace threshold can be decreased to improve performance at the cost of a slightly more biased result. This will still be comparable in accuracy to the legacy RTX Real-Time mode.
   
     ```bash
     "--/rtx/pathtracing/cached/retrace=0.1"
     ```
   
   - Disabling Fractional Cutout Opacity may also improve performance at the cost of losing accuracy of translucency effects.
   
     ```bash
     "--/rtx/pathtracing/fractionalCutoutOpacity=false"
     ```

**Note**

On some older hardware, specifically in the Ampere generation, performance of RT2 may fall lower than RTX Real-Time mode. Using the Retrace Threshold setting above shoud improve performance of RT2 above that of the legacy mode with comparable accuracy.

3. **Disable Materials and Lights**: (see [RT2 Mode](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt.html) for specific RT2 and Path Tracing settings)

   - Loading time can be drastically slowed down by a large quantity of materials in the scene. Loading materials can be disabled by setting:
   
     ```bash
     "--/app/renderer/skipMaterialLoading=true"
     ```
   
   - Disabling lights can simplify the rendering workload and improve performance.
   
   - Turn off rendering features in the render settings panel (these will also have equivalent carb settings that can be set in python). There is no non-rtx rendering mode in the Isaac Sim GUI application, but you can disable almost everything (reflections, transparency, etc) to increase execution speed. To disable rendering completely unless explicitly needed by a sensor, you can use the headless application workflow.

4. **Adjust DLSS Performance Mode**: DLSS performance mode is toggled by the `--/rtx/post/dlss/execMode=<value>` setting. Values are as follows:

   - Performance (`0`) - the most performant setting, reducing VRAM consumption and rendering time but decreasing render quality. This is the default value in Isaac Sim.
   - Balanced (`1`) - offers both optimized performance and image quality.
   - Quality (`2`) - offers higher image quality than balanced mode, at the cost of increased render time and VRAM consumption.
   - Auto (`3`) - Selects the best DLSS Mode for the current output resolution. When rendering 720p cameras, Auto mode tends to select Quality, so you may see performance impacts by running in Auto mode while rendering cameras at lower resolution.

**Note**

The DLSS mode is currently set to `Performance` by default. `Performance` mode will yield the best performance, but may result in artifacts such as smearing when rendering cameras at lower resolutions (720p or lower).

The anti-aliasing method itself is selected by `--/rtx/post/aa/op=<value>`, where `3` is DLSS and `4` is Deep Learning Anti-Aliasing (DLAA). DLAA runs the same network as DLSS at native resolution instead of upscaling, so it costs more render time but introduces no upscaling artifacts. Prefer DLAA over DLSS `Performance` at low resolutions when image quality matters more than throughput — for example when a render product must preserve high-frequency detail such as a structured-light or infrared dot projector pattern. DLSS `Auto` is a middle ground, since it selects a DLAA-equivalent ratio at those resolutions.

5. **Disabling viewport updates in headless mode**: Running a standalone Python script in headless mode still renders the default viewport. This adds the overhead of rendering a view that may not be needed.

   - To improve performance, viewport updates can be disabled by setting the `SimulationApp` configuration parameter `disable_viewport_updates=True`.
   
     ```python
     from isaacsim import SimulationApp
     
     simulation_app = SimulationApp({"headless": True, "disable_viewport_updates": True})
     ```
   
   - When not using SimulationApp, users can also disable viewport updates with the following code snippet:
   
     ```python
     from omni.kit.viewport.utility import get_active_viewport
     
     viewport = get_active_viewport()
     viewport.updates_enabled = False
     ```

**Note**

Setting `disable_viewport_updates` in SimulationApp is only supported if running in headless mode. For streaming usecases, this option should not be used.

6. **Disabling texture streaming**: Texture streaming is a feature that helps minimize GPU memory consumption, particularly in large scenes.

   - Disabling texture streaming can have positive performance benefits but will result in increased GPU memory consumption. There’s also possible negative UX impacts if memory is running low - leading to crashes or missing some textures.
   
   - To disable texture streaming, modify the value of the `/rtx-transient/resourcemanager/texturestreaming/enabled` setting.
   
     ```bash
     "--/rtx-transient/resourcemanager/texturestreaming/enabled=false"
     ```

**Note**

This is not recommended for all use cases. It should be used on a case-by-case basis and evaluated for each workflow to determine its suitability. This may lead to unintended rendering behavior.

## CPU Thread Count Optimizations

Three settings control the number of CPU threads used by Isaac Sim. When left unset (the default behavior), Isaac Sim will use all available threads on the system. Standalone Python workflows are limited to 16 threads by default and can be modified by changing the `limit_cpu_threads` argument in the `SimulationApp` constructor.

1. `--/plugins/carb.tasking.plugin/threadCount`: Sets Carbonite’s maximum worker thread count.
2. `--/persistent/physics/numThreads`: Sets how many Carbonite worker threads to use for physics simulation.
3. `--/plugins/omni.tbb.globalcontrol/maxThreadCount`: Sets Omniverse TBB scheduler’s maximmum worker thread count.

Spawning too many worker threads may lead to CPU bottlenecking. Consider limiting the number of CPU threads used by Isaac Sim to fewer than the number of virtual cores on the system. Current testing indicates that 16 threads is optimal for most use cases.

Setting the Carbonite worker thread count will also set the following libraries thread counts to the same value:

- OMP_NUM_THREADS
- KMP_NUM_THREADS
- MKL_NUM_THREADS
- OPENBLAS_NUM_THREADS
- VECLIB_MAXIMUM_THREADS
- NUMEXPR_NUM_THREADS

This is done to ensure consistent behavior across different libraries and frameworks, regardless of the specific backend being used.

To limit both thread pools to 16 threads, launch Isaac Sim with these settings:

**Linux**

```bash
./isaac-sim.sh --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16
```

**Windows PowerShell**

```powershell
.\isaac-sim.bat --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16
```

Standalone Python:

```python
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False, "limit_cpu_threads": 16})
```

## CPU Governor Settings on Linux

CPU governors dictate the operating clock frequency range and scaling of the CPU. This can be a limiting factor for Isaac Sim performance. For maximum performance, the CPU governor should be set to `performance`. To modify the CPU governor, run the following commands:

```bash
sudo apt-get install linux-tools-common
cpupower frequency-info # Check available governors
sudo cpupower frequency-set -g performance # Set governor with root permissions
```

**Note**

Not all governors are available on all systems. Governors enabling higher clock speed are typically more performance-centric and can yield substantially better performance for Isaac Sim.

## Asynchronous Rendering

Asynchronous rendering is a feature that allows the rendering to run in a separate thread from the simulation thread. In Isaac Sim, asynchronous rendering is enabled by default whenever Isaac Sim is in a stoppped or paused state. This greatly improves UI responsiveness and viewport FPS, particularly for complex scenes.

Run the commands below from the installation directory.

### Asynchronous Rendering Toggle (Default)

This is set in the isaacsim.core.throttling extension. To disable this feature in the event of unexpected behavior, set the `exts."isaacsim.core.throttling".enable_async` setting to `false` when starting the application.

**Linux**

```bash
./isaac-sim.sh --/exts/isaacsim.core.throttling/enable_async=false
```

**Windows PowerShell**

```powershell
.\isaac-sim.bat --/exts/isaacsim.core.throttling/enable_async=false
```

**Note**

This setting is only set true when running with `isaacsim.exp.full.kit`, not when running via a Python-based workflow. It could be enabled manually using the above setting for other workflows if desired. In certain use cases, particularly with Replicator-based SDG workflows, it may be necessary to disable asynchronous rendering to ensure proper behavior.

While editing, `isaacsim.exp.full.kit` also caps the asynchronous render loop at the main loop’s frame rate. This reduces idle CPU usage when the main loop’s frame-rate limit is lower than the viewport’s render rate. Late main-loop frames can still make the render thread spin for tens of seconds at a time, but never more than without the cap. To keep the render loop at its own rate, disable the cap when starting the application.

**Linux**

```bash
./isaac-sim.sh --/app/runLoopsGlobal/capAsyncRenderingToMainRate=false
```

**Windows PowerShell**

```powershell
.\isaac-sim.bat --/app/runLoopsGlobal/capAsyncRenderingToMainRate=false
```

### Runtime Asynchronous Rendering

Asynchronous rendering is supported during runtime. To enable asynchronous rendering for Python-based workflows, add the below arguments to the run command. For full Isaac Sim workflows, additionally disable the toggle in the *isaacsim.core.throttling* extension so that the application will always run asynchronously.

**Linux**

```bash
./isaac-sim.sh --/exts/isaacsim.core.throttling/enable_async=false --/app/asyncRendering=true --/app/asyncRenderingLowLatency=true --/app/omni.usd/asyncHandshake=true --/omni/replicator/asyncRendering=true

./python.sh script.py --/app/asyncRendering=true --/app/asyncRenderingLowLatency=true --/app/omni.usd/asyncHandshake=true --/omni/replicator/asyncRendering=true
```

**Windows PowerShell**

```powershell
.\isaac-sim.bat --/exts/isaacsim.core.throttling/enable_async=false --/app/asyncRendering=true --/app/asyncRenderingLowLatency=true --/app/omni.usd/asyncHandshake=true --/omni/replicator/asyncRendering=true

.\python.bat script.py --/app/asyncRendering=true --/app/asyncRenderingLowLatency=true --/app/omni.usd/asyncHandshake=true --/omni/replicator/asyncRendering=true
```

**Note**

This feature does not guarantee performance improvement. Testing indicates performance gains for some workflows, but possible speedups will heavily vary based on the use case and hardware. Async rendering also imposes a CPU overhead, which in simple cases, can lead to a net slowdown. Improvements are more likely in heavily CPU-bound workflows.

## Multi-GPU Support

The following rules of thumb may help improve multi-GPU performance, based on our multi-GPU benchmarks.

**Note**

Exact Isaac Sim performance metrics when using multiple data-center-grade GPUs can be found [here](Isaac_Sim_Benchmarks.md).

1. **Add as many GPUs as cameras being rendered - but no more.** When rendering 2 720p cameras with 2 GPUs, we saw a speed up of 72% to 89% compared to single GPU performance, but using 4 GPUs yielded only 61 - 81% improvement.
2. **Performance scales better the more cameras you’re rendering.** Our 4 camera with 4x GPUs test scaled well with an overall speed up of about 213% - 233%, but our 8 camera with 4 GPUs test scaled even better with an overall speedup of 271% - 281%.
3. **Single high-resolution cameras render faster on multiple GPUs.** An exception to our earlier rules - if you are rendering a single high-resolution (4K or higher) camera, multiple GPUs can help accelerate rendering.
4. **Increasing GPU count does not improve scene load time.** GPU count does not influence the amount of time it takes to load a USD, or the maximum USD scene size that can be loaded.
5. **GPU Physics simulation only utilizes 1 GPU.** Increasing GPU count will not improve GPU physics simulation performance.

### Resolution-weighted camera allocation

By default, Kit distributes sensor render products without an explicit GPU assignment across GPUs in round-robin creation order. In workflows with multiple cameras, this order can produce an uneven rendering load when camera resolutions differ or other render products already occupy some GPUs. After you create all camera render products, opt in to resolution-weighted assignment with:

```python
from isaacsim.core.rendering_manager import ViewportManager

# Call after creating all camera render products.
assignments = ViewportManager.optimize_render_products()
```

The operation authors an explicit GPU assignment for each eligible camera render product, overriding its default placement. This can improve rendering throughput when round-robin placement is unbalanced. However, it does not guarantee an improvement because the default placement might already be balanced, and camera resolution does not represent every source of rendering cost.

The method leaves the default renderer behavior unchanged when only one GPU is active or when fewer eligible cameras than GPUs are available. Benchmark the workflow with and without this optimization on the target hardware.

The Nova Carter ROS 2 benchmark exposes this operation through the default-off `--mgpu-optimize` flag.

### Disabling IOMMU On Linux

Per the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html#host-iommu-hardware-pci-access-control-services-and-vms), users on bare-metal Linux should disable the IOMMU to improve multi-GPU performance.

IOMMU may be disabled from system BIOS (exact instructions vary based on motherboard specification), or from the command line via:

```bash
sudo bash -c 'echo GRUB_CMDLINE_LINUX="amd_iommu=off" >> /etc/default/grub'
sudo update-grub
sudo reboot
```

After rebooting, the IOMMU should be disabled.

**Note**

If IOMMU is enabled, you will receive a warning like `IOMMU is enabled.` below the `nvidia-smi` output in the logs when running Isaac Sim.

## Reducing GPU Memory Utilization

These are suggestions to help reduce Isaac Sim GPU memory utilization:

1. Reduce the Texture Streaming Budget. Select the `Render Settings` tab, then select the `Common` settings. Under `Debug` > `Streaming Settings`, reduce `"Texture Streaming Budget (% of GPU memory)"`. By default this value is set to **0.6**, 60% of GPU memory capacity. To reduce GPU memory consumption, the number can be reduced further. For standalone Python workflows, you can modify the value of the `/rtx-transient/resourcemanager/texturestreaming/memoryBudget` setting.
2. Reduce total rendered pixel count by turning off unnecessary viewports or reducing rendered camera resolution, if possible.

## Experimental: Reducing Potential Memory Leaks

Experimental suggestion to help reduce Isaac Sim RAM consumption in the event of memory leaks in long-running workflows:

1. **Adjusting the memory allocator to reduce memory leaks in long running workflows, particularly where stages are loaded and unloaded repeatedly.**

   - To change the allocator configuration, set the following environment variable:
   
     ```bash
     export GLIBC_TUNABLES=glibc.malloc.arena_max=1:glibc.malloc.mmap_max=0:glibc.malloc.mmap_threshold=2147483647
     ```

## Useful Tools

### Windows

Task Manager is a great resource for giving nice clean graphs and can show peak usage on a variety of system information regarding performance.

1. Click on the Start icon
2. Type “Task Manager”
3. In Task Manager, Select the “Performance” Tab

On the left side of this pane you will see various graphs like CPU, Memory and GPU. Select any of these to get a more detailed view of the data. Generally speaking if any of these are spiking and peaking out, you should look into its cause and begin to troubleshoot.

### Linux

`nvidia-smi` is a great resource for giving useful data on Linux.

See these documents for further information:

- [NVIDIA-SMI](https://developer.nvidia.com/nvidia-system-management-interface)
- [NVIDIA-SMI Documentation (PDF)](http://developer.download.nvidia.com/compute/DCGM/docs/nvidia-smi-367.38.pdf)
