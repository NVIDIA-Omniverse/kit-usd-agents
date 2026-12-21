# Sensors

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Camera Sensors
- Depth Sensors
- Structured Light Cameras
- Authoring a Camera Sensor USD Asset
- RTX Sensors
- RTX Lidar Sensor
- RTX Radar Sensor
- RTX Acoustic Sensor
- RTX Sensor Annotators
- RTX Sensor Non-Visual Materials
- Multi-Tick Rendering
- Creating Custom RTX Sensor Profiles
- RTX Lidar parameterization tutorial: Livox Mid-360
- Physics-based sensors
- Articulation joint sensors
- Contact sensor
- Effort sensor
- IMU sensor
- Joint state sensor
- Physics raycast sensor
- PhysX SDK sensors
- PhysX SDK generic sensor
- PhysX SDK lidar
- PhysX SDK lightbeam sensor
- Proximity sensor
- Sensors

<!-- page: sensors/isaacsim_sensors_camera | Camera Sensors -->

# Camera Sensors

Tool Reference

Cameras are modeled using the Camera USD prim type. Camera data is acquired from camera prims using render products, which can be created by multiple different extensions in Omniverse, including the [omni.replicator](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator.html) extension.

**Note**

Isaac Sim camera functionality is based on [Omniverse cameras](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html).

Deprecated since version 6.0: The `isaacsim.sensors.camera` extension is deprecated. Use `isaacsim.sensors.experimental.rtx` instead. The new extension provides `RtxCamera`, `CameraSensor`, `TiledCameraSensor`, `SingleViewDepthCameraSensor`, and `StructuredLightCamera` with a uniform authoring/runtime split. See [Camera Sensors](Release_Notes.md).

## Overview

Isaac Sim cameras are USD `Camera` prims rendered by the RTX renderer. The `isaacsim.sensors.experimental.rtx` extension wraps these prims with two paired classes:

- **Authoring** — `RtxCamera` creates or wraps a USD `Camera` prim, applies the `OmniSensorAPI` schema, and exposes the optical parameters (focal length, aperture, clipping range) through its `.camera` property.
- **Runtime** — `CameraSensor` wraps an `RtxCamera` object, creates a Replicator render product at a specified resolution, attaches annotators (`rgb`, `distance_to_camera`, `semantic_segmentation`, etc.), and provides `get_data()` for retrieving rendered frames as numpy/warp arrays.

Two specialized camera variants extend this base — `SingleViewDepthCameraSensor` for stereoscopic depth simulation and `StructuredLightCamera` for projected-pattern depth recovery. See [Specialized Camera Types](Sensors.md) below.

## How to Create a Camera

Isaac Sim supports creating camera prims through the GUI **Create** menu or programmatically via the `RtxCamera` class.

### Create from the Create Menu

1. Create a cube by selecting **Create > Shape > Cube** and change its location and scale through the property panel as indicated in the screenshot below.
2. Create a camera prim by selecting **Create > Camera** and then select it from the stage window to view its field of view as indicated below.
3. To render the frames from the camera, switch the default viewport (which is a render product itself) to the camera prim that you just created. Select the video icon at the top of the viewport window and then select the camera prim you just created under the `Cameras` menu.

### Create with the `RtxCamera` Class

The `RtxCamera` authoring class creates (or wraps) a `Camera` prim with the `OmniSensorAPI` schema applied, sets transforms via plural-array constructor parameters (`positions`, `translations`, `orientations`, `scales`), and exposes optical parameters through its `.camera` property. The standalone example `standalone_examples/api/isaacsim.sensors.experimental.rtx/create_camera_basic.py` demonstrates the full create-and-read workflow.

Run the standalone examples from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_camera_basic.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_camera_basic.py
```

The example loads a warehouse environment, creates an `RtxCamera` at `/World/camera`, attaches `rgb` and `distance_to_image_plane` annotators via `CameraSensor`, and saves a rendered RGB frame to disk every 100 ticks under `_example_output_isaacsim.sensors.experimental.rtx/create_camera_basic/`. The frame at tick 100 looks like:

**RGB frame saved by `create_camera_basic.py` (tick 100, 480x640).**

### Tick Rate

The `tick_rate` parameter (Hz) on `RtxCamera` controls how frequently the camera renders. A value of `0` (the default) enables autotrigger mode, where the camera renders every simulation frame. Setting a nonzero value causes the camera to render at the specified frequency independently of the simulation step rate. This maps to the `omni:sensor:tickRate` prim attribute and requires the `OmniSensorAPI` schema to be applied to the Camera prim — `RtxCamera` does this automatically.

```python
from isaacsim.sensors.experimental.rtx import RtxCamera

# Render the Camera at 30 Hz independently of the simulation frame rate.
camera = RtxCamera(path="/World/Camera", tick_rate=30.0)
```

`tick_rate` is the recommended replacement for the deprecated `frameSkipCount` input on `ROS2 Camera Helper`, `ROS2 Camera Info Helper`, and `UCX Camera Helper` nodes. See [Multi-Tick Rendering](Sensors.md) for the full migration guide and the list of related known issues.

## View a render product’s outputs in the viewport

A render product (`UsdRender.Product`) defines what a sensor renders: its camera, its resolution, and its outputs, called *RenderVars*. The viewport renders through its own hidden render product, so by default it does not show the outputs that a sensor’s render product authors, such as a depth sensor’s outputs or the Physically-Plausible Image Signal Processing (PPISP) output of a NuRec asset.

The **Render Outputs** extension (`omni.kit.render.outputs`) adds a **Products** submenu to the viewport camera menu. Select a render product and one of its RenderVars, and the viewport displays that output through the product’s own camera and resolution. The extension renders through a hidden copy of the selected product, so it does not modify the authored render product.

Enable the extension:

1. Click **Window > Extensions**.
2. Search for **Render Outputs** and enable it.

To enable the extension at launch, run the following command from your Isaac Sim installation directory.

**Linux**

```bash
./isaac-sim.sh --enable omni.kit.render.outputs
```

**Windows PowerShell**

```powershell
.\isaac-sim.bat --enable omni.kit.render.outputs
```

Display an output:

1. Open a stage that contains authored render products.
2. Click the camera button in the top-left corner of the viewport to open the camera menu.
3. Select **Products**, then a render product, then one of its RenderVars.

**The **Products** submenu with the `LdrGrayscale` RenderVar of `/Render/GrayscaleDemo` selected.**

While an output is displayed, the camera menu button shows the render product and RenderVar names. To return to the previous viewport camera, select **Products > Return to camera view**, or select a camera under **Cameras**.

The extension applies the following behavior while an output is displayed:

- The viewport uses the render product’s resolution and does not resize it to fit the window. Window fitting resumes when you return to camera view.
- RGBA8 outputs, such as `LdrColor`, PPISP output, or a colored depth visualization, display as authored. Other formats, such as HDR color, float depth, or tensors, display without conversion or fall back to color. The **Products** submenu reports these cases.
- Render products whose RenderVars come from a Sensor Processing Graph (SPG) require the `omni.rtx.spg` extension.
- Navigating the viewport moves the camera that the render product references.

## How to Collect Data from a Camera

The recommended method for collecting data from a camera is to use the `CameraSensor` runtime class, which wraps an `RtxCamera` authoring object and manages Replicator annotators on its render product. For batched multi-camera workflows, use `TiledCameraSensor`. For stereoscopic depth simulation, use `SingleViewDepthCameraSensor` (see [Specialized Camera Types](Sensors.md) for the full sub-page).

### Annotators

`CameraSensor` accepts a list of annotator names (`rgb`, `distance_to_camera`, `distance_to_image_plane`, `semantic_segmentation`, `motion_vectors`, etc.) at construction time and exposes the latest data through `get_data("annotator-name")`, which returns a `(warp.array, info_dict)` tuple. Run the basic example to see `rgb` and `distance_to_image_plane` collection end-to-end:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_camera_basic.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_camera_basic.py
```

To select between CPU- and CUDA-resident annotator buffers, see the standalone example `standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_annotator_devices.py`.

For the timestamp of a frame and the typical delay, see [Timing](Sensors.md).

### Tiled / Batched Cameras

`TiledCameraSensor` packs many cameras into a single tiled render product, which is significantly more efficient than one render product per camera for reinforcement-learning and multi-environment workflows. Pass an explicit list of camera prim paths, a regex, an `RtxCamera`, or an `isaacsim.core.experimental.objects.Camera` instance, plus a per-tile `resolution`. `TiledCameraSensor` authors the prims with `RtxCamera`, so you can pass `tick_rate` to apply `OmniSensorAPI` tick-rate control across the batch.

**Note**

The tick rate applies to the batch as a whole. All cameras in a tiled sensor share one render product, and the renderer schedules ticks per render product rather than per tile, so all tiles render together at the shared rate and no tile can be throttled relative to the others. Batching cameras whose `omni:sensor:tickRate` values differ logs a warning: the first camera in the batch sets the rate for the whole render product and the remaining values are ignored, so the resulting rate depends on camera ordering. Cameras that must render at different rates belong to separate sensors. See [Tiled cameras tick as one sensor](Sensors.md) for details.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_tiled.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_tiled.py
```

### Single-View Depth Cameras

`SingleViewDepthCameraSensor` extends `CameraSensor` with stereoscopic-depth simulation post-processing (disparity, baseline, noise, outlier removal). See the [Single-View Post-Processing Pipeline](Sensors.md) sub-page for the full pipeline description. End-to-end example:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_stereoscopic_depth.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_stereoscopic_depth.py
```

## Specialized Camera Types

Two specialized camera sensors build on `RtxCamera` and `CameraSensor` for depth and structured-light workflows:

- [Depth Sensors](Sensors.md)
- [Structured Light Cameras](Sensors.md)

## Advanced Topics

### Calibration and Camera Lens Distortion Models

Omniverse cameras support a variety of lens distortion models, described [here](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html#lens-calibration). The `RtxCamera` class from `isaacsim.sensors.experimental.rtx` supports applying lens distortion schemas (e.g. `OmniLensDistortionOpenCvFisheyeAPI`, `OmniLensDistortionOpenCvPinholeAPI`) via the `schemas` parameter and setting distortion coefficients via the `attributes` parameter.

Calibration toolkits like OpenCV normally provide the calibration parameters as an intrinsic matrix and distortion coefficients. Omniverse includes native renderer support for the OpenCV pinhole and OpenCV fisheye lens distortion models. Isaac Sim provides two standalone examples demonstrating the use of `RtxCamera` with OpenCV lens distortion models, located at `standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_opencv_pinhole.py` and `standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_opencv_fisheye.py`.

**Note**

- Previously, the `Camera` class included APIs to approximate OpenCV pinhole and fisheye models distortion parameters by setting coefficients for the `fisheyePolynomial` distortion model. Now that OpenCV lens distortion models are natively supported, those APIs have been deprecated.
- Omniverse RTX Camera Projection Attributes have been deprecated as of Isaac Sim 5.0, in favor of the `OmniLensDistortion` [schemata](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html#omnilensdistortion-schemata). The deprecated attributes are still visible in the UI in the `Fisheye Lens` panel when selecting a Camera prim, but will be ignored if you have set an `OmniLensDistortion` schema instead. Follow the instructions in [“How To Add Schemata to Cameras”](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html#omnilensdistortion-schemata) to see how to update Camera prim attributes for the new schemata in the UI.

**Warning**

Unlike other USD prim types, certain attributes on `Camera` prims are defined in tenths-of-stage-units rather than stage units. This means if you add a `Camera` to your stage from one defined with different stage units, those attributes (eg. focal length, aperture) will be scaled incorrectly. To address this, you can enable the `omni.usd.metrics.assembler.usdgeom` extension, which will automatically adjust the attributes to the correct units when adding a `Camera` prim to your stage. This extension is enabled by default in the Isaac Sim full app.

#### OpenCV Fisheye

Run the standalone example to create an `RtxCamera` with the `OmniLensDistortionOpenCvFisheyeAPI` schema applied:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_opencv_fisheye.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_opencv_fisheye.py
```

After running the example and setting the viewport to the newly-created camera, validate that you see an image like the one below.

#### OpenCV Pinhole

Run the standalone example to create an `RtxCamera` with the `OmniLensDistortionOpenCvPinholeAPI` schema applied:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_opencv_pinhole.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_opencv_pinhole.py
```

After running the example and setting the viewport to the newly-created camera, you should see an image like the one below.

#### Extrinsic Calibration

Extrinsic calibration parameters are normally provided by the calibration toolkits in a form of a transformation matrix. The convention between the axis and rotation order is important and it varies between the toolkits.

To set the extrinsic parameters for the individual camera sensor, use the following example to convert the transformation matrix from the calibration toolkit to the Isaac Sim units:

```python
# Pseudocode -- adapt axis remapping and quaternion reordering to your calibration toolkit.
import numpy as np
from isaacsim.sensors.experimental.rtx import RtxCamera

dX, dY, dZ = _, _, _  # Extrinsics translation vector from the calibration toolkit
rW, rX, rY, rZ = _, _, _, _  # Note the order of the rotation parameters, it depends on the toolkit

RtxCamera(
    "/rig/camera_color",
    positions=np.array([-dZ, dX, dY]),  # Translation in the local frame of the prim
    orientations=np.array([rW, -rZ, rX, rY]),  # Quaternion orientation (wxyz) in the world/local frame
    # (depends if translations or positions is specified)
)
```

As an alternative, the camera sensor can be attached to a prim. In that case, the camera sensor will inherit the position and orientation from the prim.

```python
from isaacsim.sensors.experimental.rtx import RtxCamera

# Create a camera prim with the OmniSensorAPI schema
cam = RtxCamera(
    "/World/camera",
    # translations = ...
    # orientations = ...
)
```

### Exposing the ISP Camera Pipeline

The `omni.sensors.nv.camera` extension [simulates the camera sensor and Image Signal Processor (ISP) pipeline](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.camera/latest/camera_extension.html#camera-sensor-and-isp-simulation). Isaac Sim includes a standalone example that configures the ISP pipeline via the `OmniSensorGenericCameraCoreAPI` USD schema and saves the introspection output from every pipeline stage as viewable images. You can use these outputs to test your own ISP against images rendered in RTX, or compare them with the Omniverse-simulated ISP output.

Refer to the [extension documentation](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.camera/latest/camera_extension.html#camera-operations-and-their-parameter-settings) for details on individual pipeline stages and schema attributes.

**Note**

The sample ISP program bundled with `omni.sensors.nv.camera` is only available on Linux x86_64. Running the example on any other platform will print an informative message and exit early. If you have your own ISP program for a different platform, update the `_isp_program_path` variable in the script to point to it, and comment-out the platform check.

Run the example on Linux x86_64.

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_isp_pipeline.py
```

The example renders 20 frames and saves output from each ISP stage to the `camera_isp_pipeline_outputs` directory. The pipeline stages, in order, are described below.

**HDR texture read** — the raw HDR radiance buffer read from the renderer before any sensor processing.

**Color correction** — applies black-level subtraction, white-balance gains, a 3x3 color-correction matrix, and sensor-response scaling.

**CFA encoding** — encodes the RGB image into a single-channel Bayer mosaic using the configured Color Filter Array pattern (GRBG in this example).

**Noise simulation** — adds Gaussian and shot noise to the Bayer image to approximate real sensor behavior.

**Companding** — applies a piecewise-linear tone curve that compresses the high-dynamic-range Bayer data into a lower bit depth.

**ISP output** — the fully processed image after the on-chip ISP program runs (demosaic, denoise, tone-map, and color grading).

**YUV conversion** — the final ISP output converted from RGB to YUV color space.

### Camera Sensor Rigs

The camera sensor rig is a collection of camera sensors that are attached to a single prim. It can be assembled from the individual sensors, that are either created manually or derived from the calibration parameters.

This will be a short discussion on how we created a digital twin of the RealSense™ Depth Camera D455. The USD for the camera can be found in the content folder as: `/Isaac/Sensors/RealSense/D455/rsd455.usd`.

There are three visual sensors, and one IMU sensor on the RealSense. Their placement relative to the camera origin was taken from the layout diagram in the [TechSpec document](https://www.realsenseai.com/wp-content/uploads/2023/07/Intel-RealSense-D400-Series-Datasheet-July-2023.pdf) from [RealSense website](https://www.realsenseai.com/products/real-sense-depth-camera-d455f/).

Most camera parameters were also found in the TechSpec, for example, the USD parameter `fStop` is the denominator of the F Number from the TechSpec; the `focalLength` is the Focal Length, and the `ftheatMaxFov` is the Diagonal Field of View. However, some parameters, like the `focusDistance` were estimated by comparing real output and informed guesses.

The `horizontalAperture` and `verticalAperture` in that example are derived from the technical specification. From the TechSpec, the left, right, and color sensors are listed as a OmniVision Technologies OV9782, and the [Tech Spec](https://www.ovt.com/products/ov09782-ga4a/) for that sensor lists the image area as 3896 x 2453 µm. We used that as the aperture sizes.

The resolution for the depth and color cameras are 1280 x 800, but it’s up to you to attach a render product of that size to the outputs.

The `Pseudo Depth` camera is a stand in for the depth image created by the camera’s firmware. We don’t attempt to copy the algorithms that create the image from stereo, but the `Camera_Pseudo_Depth` component is a convenience camera that can return the scene depth as seen from that camera position between the left and right stereo cameras. It would be more accurate to create a depth image from stereo, and if the same algorithm that is used in the RealSense was used then the same results (including artifacts) would be produced.

### Camera Inspector Extension

The Camera Inspector Extension allows you to:

- Create multiple viewports for each camera
- Check camera coverage
- Get and set camera poses in the desired frames

#### Launching Extension

To open the Camera Inspector extension:

1. Go to the Menu Bar.
2. Select **Tools > Sensors > Camera Inspector**.
3. After launching the extension, verify that you can see your camera in the dropdown.
4. When adding a new camera, you must click the Refresh button to ensure that the extension finds this new camera.
5. Select the camera you want to inspect.

#### Camera State Textbox

The **Camera State** textbox near the top of the extension provides a convenient way to copy the position and orientation of your camera directly into code. Click the copy icon on the right of the textbox to copy to your clipboard.

#### Creating a Viewport

With the camera selected, you can create a new viewport for your camera.

1. Click on the **Create Viewport** button to the right of the camera dropdown menu.

   By default, this creates a new viewport and assigns the current selected Camera to it.

2. Assign different cameras to different viewports using the two dropdown menus and buttons in the extension:

3. After launching your viewport, you can change the resolution using the menu in the top left and going to **Viewport**.

   **Note**

   When changing the resolution, Omniverse Kit only supports square pixels. This means that the resolution aspect ratio must be the same as the aperture ratio.

## Standalone Examples

For end-to-end examples of creating and collecting data from camera sensors, refer to the following.

**Basic Creation and Visualization**

**Linux**

```bash
# Basic camera creation with rgb + distance_to_image_plane annotators in a warehouse scene
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_camera_basic.py
```

**Windows PowerShell**

```powershell
# Basic camera creation with rgb + distance_to_image_plane annotators in a warehouse scene
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_camera_basic.py
```

**Specialized Cameras**

**Linux**

```bash
# Single-view stereoscopic depth sensor
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_camera_depth_sensor.py
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_stereoscopic_depth.py

# Structured light camera
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_structured_light.py
```

**Windows PowerShell**

```powershell
# Single-view stereoscopic depth sensor
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_camera_depth_sensor.py
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_stereoscopic_depth.py

# Structured light camera
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_structured_light.py
```

**Batched / Tiled**

**Linux**

```bash
# TiledCameraSensor for multi-camera batched rendering
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_tiled.py
```

**Windows PowerShell**

```powershell
# TiledCameraSensor for multi-camera batched rendering
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_tiled.py
```

**Calibration**

**Linux**

```bash
# OpenCV pinhole and fisheye lens distortion models on RtxCamera
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_opencv_pinhole.py
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_opencv_fisheye.py
```

**Windows PowerShell**

```powershell
# OpenCV pinhole and fisheye lens distortion models on RtxCamera
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_opencv_pinhole.py
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_opencv_fisheye.py
```

**Annotator Device Selection**

**Linux**

```bash
# CPU vs CUDA-resident annotator buffers
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_annotator_devices.py
```

**Windows PowerShell**

```powershell
# CPU vs CUDA-resident annotator buffers
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_annotator_devices.py
```

**ISP Pipeline**

```bash
# Per-stage ISP pipeline introspection (Linux x86_64 only)
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_isp_pipeline.py
```

**ROS camera calibration**

**Linux**

```bash
# Configure a camera with ROS camera_info parameters
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_ros.py
```

**Windows PowerShell**

```powershell
# Configure a camera with ROS camera_info parameters
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_ros.py
```

---

<!-- page: sensors/isaacsim_sensors_camera_depth | Depth Sensors -->

# Depth Sensors

Tool Reference

## Stereoscopic Depth Cameras

### Single-View Post-Processing Pipeline

Isaac Sim models stereoscopic depth cameras using a single camera view through the `isaacsim.sensors.experimental.rtx.SingleViewDepthCameraSensor` class. This class wraps around `isaacsim.sensors.experimental.rtx.RtxCamera`, and includes APIs for configuring a post-processing pipeline for stereoscopic depth estimation from a single Camera prim. The process by which the renderer models disparity and noise from a single camera view is described in detail [here](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.camera/latest/camera_extension.html#single-view-depth-camera).

**Note**

A custom Sensor Processing Graph (SPG) node cannot use a depth sensor output as an input. For the affected AOVs and a workaround, see [Depth sensor outputs cannot be SPG inputs](Release_Notes.md).

#### Standalone Python

Check out the standalone example located at `standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_stereoscopic_depth.py` for an example of how to use the `SingleViewDepthCameraSensor` class from `isaacsim.sensors.experimental.rtx` and the [new Annotators provided in Replicator](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/annotators_details.html).

When running the standalone example, a basic set of colored shapes in the Black Grid environment are in the viewport, like below:

Now, examine the disparity map generated by the depth sensor as follows:

1. Select the *camera* render product in the viewport.
2. Click **Render Settings > Post Processing > Depth Sensor** to examine the depth sensor post-processing pipeline settings.
3. Tick the checkbox for **Depth Sensor**.
4. Select **Disparity** from the **RGB Depth Output Mode** dropdown.

The settings will look like the following:

**Note**

To learn more about these Post Processing settings, visit [Single View Depth Camera documentation](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.camera/latest/camera_extension.html#single-view-depth-camera).

Verify that you see the disparity map in the viewport, like below:

**Note**

Any settings under **Render Settings > Post Processing > Depth Sensor** will be applied to all render products in the scene (including the viewport). The `isaacsim.sensors.experimental.rtx.SingleViewDepthCameraSensor` class enables configuration of individual render products as depth sensors.

**Tip**

To view the outputs of an individual depth sensor’s render product in the viewport, enable the **Render Outputs** extension and select **Products >** *render product* **>** *RenderVar* from the viewport camera menu. Colored depth outputs display as authored; float depth outputs display without conversion. See [View a render product’s outputs in the viewport](Sensors.md).

Close the Isaac Sim UI and run the standalone examples from your installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_stereoscopic_depth.py --test
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_stereoscopic_depth.py --test
```

Isaac Sim will now run the standalone example in headless mode and generate the following output from Annotators attached to the `camera` render product. The first image is output from the `DepthSensorDistance` Annotator (`depth_sensor_distance.png`), and the second image is output from the `DistanceToImagePlane` Annotator (`distance_to_image_plane.png`).

### Depth Camera Asset Wrapper

Isaac Sim supports several official [Depth Sensors](Isaac_Sim_Assets.md). These can be loaded as USD references on a stage using `RtxCamera.create()` from `isaacsim.sensors.experimental.rtx`. When `SingleViewDepthCameraSensor` subsequently wraps the resulting `RtxCamera`, it automatically detects any `RenderProduct` prims embedded in the asset that have `OmniSensorDepthSensorSingleViewAPI` applied and are linked to the loaded camera, then copies their depth sensor attributes onto the dynamically created render product. This gives you full control over the post-processing pipeline for each depth sensor in the asset and allows any number of annotators to be attached through the `SingleViewDepthCameraSensor` API.

**Warning**

Do not rename or reparent UI-created depth sensors. In Python workflows, finalize prim paths before constructing `SingleViewDepthCameraSensor`.

**Note**

Attribute specification for `Camera` prims in the official assets linked above are tentative, and can change in future asset updates or releases.

#### Script Editor

As an example, you can load the Realsense D455 depth camera asset and attach an annotator to the depth sensor by running the following snippet in the Script Editor:

```python
from isaacsim.sensors.experimental.rtx import RtxCamera, SingleViewDepthCameraSensor
from isaacsim.storage.native import get_assets_root_path

assets_root_path = get_assets_root_path()

# Load the Realsense D455 depth camera asset as a USD reference.
# RtxCamera.create() discovers the Camera prim inside the asset automatically.
cam = RtxCamera.create(
    "/World/D455",
    usd_path=assets_root_path + "/Isaac/Sensors/RealSense/D455/rsd455.usd",
)

# Wrap with SingleViewDepthCameraSensor. Depth sensor attributes (baseline,
# focal length, noise, etc.) are automatically copied from the RenderProduct
# prims already embedded in the asset.
sensor = SingleViewDepthCameraSensor(
    cam,
    resolution=(720, 1280),
    annotators=["depth_sensor_distance"],
)
sensor.set_enabled_post_processing(True)
```

Observe the Stage window indicates the Realsense D455 depth camera asset has been loaded.

Next, observer the Layer window indicates the appropriate `RenderProduct` prim has been created, with a HydraTexture and `DepthSensorDistance` `RenderVar` attached:

### Building a Depth Sensor Model in Isaac Sim

#### Updating Existing Assets to Use Depth Sensors

Isaac Sim provides a convenient API to build a depth camera USD asset using `RtxCamera` and `SingleViewDepthCameraSensor.add_template_render_product` from `isaacsim.sensors.experimental.rtx`. The following example creates an `RtxCamera` prim, embeds a template `RenderProduct` with `OmniSensorDepthSensorSingleViewAPI` applied, and exports the result as a USD asset:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_camera_depth_sensor.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_camera_depth_sensor.py
```

Running the example will create a new `example_camera_with_depth_sensor.usd` asset under `_example_output_isaacsim.sensors.experimental.rtx/create_camera_depth_sensor/` in the working directory.

Then, open the new asset in Isaac Sim, and observe the following in the **Stage** window:

Observe the new render product prim has been created and associated to the `Camera` prim, with the custom value set for the `omni:rtx:post:depthSensor:baselineMM` attribute.

Open a new stage, and run the following snippet in the **Script Editor** to load the exported asset as a reference using `RtxCamera.create`. `SingleViewDepthCameraSensor` will automatically detect the embedded template render product and copy its depth sensor attributes onto the dynamically created render product:

```python
import os

from isaacsim.sensors.experimental.rtx import RtxCamera, SingleViewDepthCameraSensor

usd_path = os.path.join(
    os.getcwd(),
    "_example_output_isaacsim.sensors.experimental.rtx",
    "create_camera_depth_sensor",
    "example_camera_with_depth_sensor.usd",
)

cam = RtxCamera.create("/World/depth_sensor", usd_path=usd_path)
sensor = SingleViewDepthCameraSensor(cam, resolution=(720, 1280), annotators=["depth_sensor_distance"])
sensor.set_enabled_post_processing(True)
```

Observe in the Layer window the new render product is appropriately created and named `camera_sensor_[random number]`, with the custom value set for the `omni:rtx:post:depthSensor:baselineMM` attribute.

#### Creating a New Depth Sensor Asset

As noted earlier, the [Single-View Post-Processing Pipeline](Sensors.md) is intended to model stereoscopic depth cameras specifically, not (eg.) time-of-flight sensors or structured light sensors. This section will link to other sections of Isaac Sim documentation to describe a general process for building a new stereoscopic depth sensor model, but should not be used as a template for other types of depth sensors.

1. Use any of the supported Isaac Sim [Importers and Exporters](Importers_and_Exporters.md) to import an existing model of the depth sensor into USD.
2. Add `Camera` prims to appropriate locations in the model and save the asset.
3. Build a test environment in USD, positioning objects and the depth sensor in the environment to accurately model a real-world test rig.
4. If using OpenCV to calibrate the real-world cameras, apply the OpenCV lens distortion schemas to the `Camera` prims, as described in [Calibration and Camera Lens Distortion Models](Sensors.md).
5. Calibrate camera intrinsics and extrinsics for each Camera prim by comparing rendered images to real-world images and tuning Camera prim attributes.
6. When the camera intrinsics and extrinsics are calibrated, refer to examples in [Standalone Python](Sensors.md) to script the post-processing pipeline: apply the depth sensor schema to a render product attached to the depth sensor `Camera` prim, set attributes, render a depth image, and compare the rendered depth image to the real-world depth image. Update depth sensor schema attributes, and repeat the process until the rendered depth image matches the real-world depth image within some acceptable threshold.

---

<!-- page: sensors/isaacsim_sensors_camera_structured_light | Structured Light Cameras -->

# Structured Light Cameras

Tool Reference

Isaac Sim models structured light cameras through the `isaacsim.sensors.experimental.rtx.StructuredLightCamera` class. Structured light imaging works by projecting a known pattern onto a scene and capturing the deformation of that pattern from a camera offset from the projector. Cycling through a sequence of patterns and reconstructing the deformation between projector and camera frames allows fine-grained depth recovery. Real structured light rigs commonly use phase-shifting sinusoids, gray-code stripes, or De Bruijn patterns; the per-pattern exposure is typically on the order of microseconds to milliseconds, which keeps the captured scene effectively static across the pattern sequence.

## Overview

`StructuredLightCamera` is a subclass of `isaacsim.sensors.experimental.rtx.RtxCamera`. In addition to the underlying USD `Camera` prim, it creates a parent `Xform` (default `{path}/projectors`) populated with one `UsdLux.RectLight` per projector pattern. Each `RectLight` has the `ShapingAPI` schema applied, the projector pattern as its `inputs:texture:file`, the projector direction texture as its `projector:directionTexture:file`, `isProjector=True`, and `visibleInPrimaryRay=False`. At any given simulation time exactly one `RectLight` is visible.

Pattern selection is **simulation-time-driven**:

- The constructor accepts a `projector_timestamps` list of rational tuples `(numerator, denominator)`, one per pattern. Each tuple is the simulation time (in seconds) at which that pattern becomes active. The first entry must represent \(t = 0\) (typically `(0, 1)`; any `(0, k)` is accepted), and the list must be strictly increasing. Rational tuples avoid the floating-point precision issues that arise when timestamps span sub-millisecond resolution. If `projector_timestamps` is omitted, the schedule defaults to `[(i, 30) for i in range(N)]` (a 30 Hz uniform cadence).
- On every Kit app-update tick, an observer reads the current timeline value, computes `current_time mod cycle_period`, and selects the pattern whose timestamp is the largest one less than or equal to the resulting phase. The cycle period defaults to `timestamps[-1] + (timestamps[1] - timestamps[0])` for \(N \geq 2\) patterns, or `Fraction(1, 30)` for \(N = 1\). It can be overridden via `projector_cycle_period`.

Because pattern intervals are typically much smaller than a single physics step, the class emits a one-time warning at the first observed simulation `dt` larger than the minimum interval between consecutive patterns (including the wrap-around from the last pattern back to the first), and a per-tick warning whenever a single tick advances the active pattern by more than one index.

## Data acquisition

`StructuredLightCamera` is an authoring class — it creates and manages USD prims but does not retrieve image data on its own. To capture frames, wrap an instance in `isaacsim.sensors.experimental.rtx.CameraSensor`:

```python
from pathlib import Path

import omni.kit.app
from isaacsim.sensors.experimental.rtx import CameraSensor, StructuredLightCamera

# Resolve the bundled structured-light test patterns shipped with the extension.
ext_root = (
    omni.kit.app.get_app().get_extension_manager().get_extension_path_by_module("isaacsim.sensors.experimental.rtx")
)
data_dir = Path(ext_root) / "isaacsim/sensors/experimental/rtx/tests/data/structured_light_camera"
patterns = [data_dir / "patterns" / f"image_{i:02d}.png" for i in range(10)]
direction_texture = data_dir / "projector_opencv_pinhole_4000x2880_2025_10_08_10_51_18.exr"

# 10 patterns spaced over 0 - 2 ms with variable intervals. Rational tuples
# avoid floating-point error at sub-millisecond resolution.
projector_timestamps = [
    (0, 1),
    (19, 100_000),
    (41, 100_000),
    (62, 100_000),
    (4, 5_000),
    (101, 100_000),
    (61, 50_000),
    (141, 100_000),
    (179, 100_000),
    (1, 500),
]

# Create the camera at a root-level path. The projector RectLight prims are
# created at ``/structured_light_camera/projectors`` and cycle automatically
# based on the current simulation time.
cam = StructuredLightCamera(
    "/structured_light_camera",
    projector_light_patterns=patterns,
    projector_direction_texture=direction_texture,
    projector_timestamps=projector_timestamps,
    projector_intensity=150_000.0,
)

# Wrap the camera in a CameraSensor with the rgb annotator to retrieve frames.
sensor = CameraSensor(cam, resolution=(720, 1280), annotators=["rgb"])
```

The `CameraSensor` owns a Replicator render product against the same Camera prim, and there are two complementary ways to get image data out of it:

- **Manual annotator pull** — construct the sensor with the desired annotators (`annotators=["rgb"]` above) and call `sensor.get_data("rgb")` from your own loop. The snippet above uses this pattern.
- **Replicator writer** — leave `annotators=[]` and call `sensor.attach_writer("BasicWriter", output_dir=..., rgb=True)` (or any other Replicator writer). Each `rep.orchestrator.step` then automatically dispatches a write to disk without any custom plumbing in your loop. See the [Standalone Python](Sensors.md) section for an end-to-end example of this pattern.

Drive the capture with `rep.orchestrator.step` rather than a free-running application loop. The orchestrator guarantees that a frame (and every requested `rt_subframes` subframe) completes before the writer is dispatched. Polling annotators directly from a free-running loop can drop frames, because nothing synchronizes the read against renderer completion.

## Render settings

A projected pattern is high-frequency detail, so the anti-aliasing mode materially affects whether the pattern survives into the captured image.

Isaac Sim defaults to Deep Learning Super Sampling (DLSS) in `Performance` mode, which renders below the render product’s resolution and upscales the result with a temporal network. At low render product resolutions, this undersamples a projector pattern: fine detail washes out into a uniform brightening, and the effect is worst when the camera or the projector moves, because the temporal component smears the pattern across frames. At 1280x800 the loss is severe enough to destroy dot-pattern contrast entirely under continuous camera motion.

Choose one of the following when the capture has to preserve the projected pattern:

| Mode | Setting | When to use |
| --- | --- | --- |
| Deep Learning Anti-Aliasing (DLAA) | `/rtx/post/aa/op = 4` | Preferred when image quality matters more than render time. DLAA runs the same network as DLSS at native resolution, so it performs no upscaling and preserves the pattern independently of camera speed. |
| DLSS `Auto` | `/rtx/post/aa/op = 3` and `/rtx/post/dlss/execMode = 3` | Scales the upscaling ratio to the output resolution automatically. At low resolutions it selects a ratio equivalent to DLAA quality, so it is a reasonable default when resolutions vary across a run. |

Set the mode before you create the render product:

```python
import carb.settings

settings = carb.settings.get_settings()

# DLAA runs anti-aliasing at native resolution instead of upscaling, so it preserves
# the high-frequency projected pattern. Set this before creating the render product.
settings.set("/rtx/post/aa/op", 4)
```

For the full list of DLSS execution modes and their performance trade-offs, see [Adjust DLSS Performance Mode](Isaac_Sim_Performance_Optimization_Handbook.md).

## Standalone Python

The standalone example at `standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_structured_light.py` demonstrates capturing a 10-pattern sequence using the Replicator Orchestrator and a `BasicWriter`. The example:

- Loads the bundled structured-light patterns and projector direction texture from the extension’s `tests/data/structured_light_camera/` directory.
- Builds a 1000-unit white PBR cube as an enclosure, with the camera and coincident projector at the origin.
- Drives `rep.orchestrator.step(rt_subframes=32, delta_time=<interval>)` once per pattern, where `<interval>` is the difference between consecutive timestamps. Because `timestamps[0]` is always zero, the first step’s `delta_time` is also zero, so the orchestrator captures pattern 0 at \(t = 0\) before advancing.
- Attaches a `BasicWriter` to the sensor so each step writes one `rgb_NNNN.png` to the example’s output directory.

**Note**

This example demonstrates the API plumbing — pattern cycling, RectLight cluster authoring, calibrated camera intrinsics, and Orchestrator capture. The camera and projector share an origin and so it does **not** model a real depth-recovery rig (which would have a non-zero baseline between camera and projector). For a depth-recovery workflow, position the projector with `projector_position` / `projector_orientation` offset from the camera and adjust the captured-pattern triangulation accordingly.

Run the example from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_structured_light.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\camera_structured_light.py
```

After the script completes, the output directory `_example_output_isaacsim.sensors.experimental.rtx/camera_structured_light/` contains 10 RGB frames named `rgb_0000.png` through `rgb_0009.png`, plus a `metadata.txt` file recording the writer name, version, and Replicator global seed.

**Pattern 0**

**Pattern 1**

**Pattern 2**

**Pattern 3**

**Pattern 4**

**Pattern 5**

**Pattern 6**

**Pattern 7**

**Pattern 8**

**Pattern 9**

**Note**

Your output images may differ from those shown above due to variance in the renderer across different hardware and driver configurations.

---

<!-- page: sensors/isaacsim_sensors_camera_usd_tutorial | Authoring a Camera Sensor USD Asset -->

# Authoring a Camera Sensor USD Asset

Tutorial

This tutorial demonstrates how to author a reusable camera sensor asset in USD for Isaac Sim. The asset can be added to robots, environments, and other scenes in downstream workflows, and is compatible with the sensor authoring APIs in Isaac Sim.

The resulting USD asset will include a Camera prim, a RenderProduct prim, and RenderVar prims. It will define OpenCV fisheye lens distortion, sensor tick rate, supported resolutions and outputs, and a USD variant set for switching tick rate based on the selected resolution.

## Learning Objectives

This tutorial details how to:

- Create a camera, render product, and render var prim.
- Author the camera, render product, and render var relationships.
- Apply and configure the OpenCV fisheye lens distortion API schema.
- Author the sensor tick rate.
- Store multiple sensor configurations in a variant set.
- Save the asset, validate its structure, and verify that it is preserved.

## Prerequisites

- Review the [introduction to camera sensors](Sensors.md).
- Familiarity with the [Script Editor](Development_Tools.md) for running Python APIs inside the GUI.

## Overview

This tutorial is organized as a single workflow with three sequential phases:

1. **Set Up the Camera and Test Environment:** Create the sensor root `Xform`, add the camera, load a test environment, configure the camera’s properties, and apply lens distortion in the GUI.
2. **Author the Sensor in USD:** Use the Script Editor to create the render product, render var, relationships, sensor tick rate, and variants.
3. **Validate and Save the Asset:** Save the asset, run the RGB sensor validator, and verify the result in a new scene.

## Set Up the Camera and Test Environment

### Create the Sensor Root `Xform`

Start from a new, empty stage (**File > New**), then author a single root `Xform` (a transform [prim](Glossary.md)) to contain the whole sensor. Grouping the sensor under one `Xform` and making it the stage’s default prim gives the finished asset a clean entry point when it is referenced into other stages.

1. Right-click inside the **Stage** panel (**Window > Stage** if it is not open) and select **Create > Xform**, or click **Create > Xform** from the top Menu Bar. A new `Xform` is added to the stage, by default under the `/World` prim.
2. Rename the new `Xform` to `CameraSensor`: double-click its name in the **Stage** panel (or right-click it and select **Rename**), then type `CameraSensor`.
3. Make the `Xform` a top-level prim so it is the asset’s root. If it was created under `/World`, select it, open the **Edit** menu, and click **Unparent**. Confirm that its path in the **Property** panel is now `/CameraSensor` rather than `/World/CameraSensor`.
4. Right-click the `/CameraSensor` prim and select **Set as Default Prim**.

All of the sensor prims you create in the following steps are placed under this `Xform`.

**Stage tree showing the top-level `/CameraSensor` `Xform` set as the stage’s default prim.**

### Create a Camera

Add a camera as a child of the sensor root `Xform`. This follows the same workflow as [Tutorial 4: Add Camera and Sensors to a Robot](Robot_Setup.md).

1. In the **Stage** panel, select the `/CameraSensor` `Xform` so the new camera is created underneath it.
2. From the Menu Bar, select **Create > Camera**. A camera appears in the **Stage** panel, and a grey wireframe representing the camera’s view appears in the viewport.
3. Rename the camera to `CameraRGB`. This will help us distinguish between the camera you are authoring and the one loaded from the warehouse scene.

You will aim the camera once the warehouse scene is loaded in the next step.

### Load the Test Environment

This tutorial uses a warehouse USD as a temporary test environment that provides visible geometry for aiming and verifying the camera. It is not part of the final sensor asset and is removed before saving.

1. Open Content Browser if it’s not already open (**Window > Browsers > Content**).
2. In the **Stage** panel, select `/World` or the top-level environment prim where you want to load the warehouse.
3. In the Content Browser, open **Isaac Sim** > **Environments** > **Simple_Warehouse**, then drag `warehouse.usd` into the viewport to add it to the current stage. After it loads, verify that the warehouse is visible in the viewport.
4. Select the `/CameraSensor` root `Xform` and set its transform to point the camera toward the warehouse. Authoring the pose on the root (not the camera) keeps the camera at the asset’s origin, so downstream scenes can place the whole sensor by transforming just the root. For reference, the example images in this tutorial use the following values on the `/CameraSensor` `Xform`:
   - **Translate:** X = `0.0`, Y = `-2.72255`, Z = `1.98124`
   - **Orient:** X = `90.0`, Y = `60.127`, Z = `0.0`
   - **Scale:** X = `1.0`, Y = `1.0`, Z = `1.0`
5. Switch the viewport to look through the camera by clicking **Perspective** at the upper-left of the viewport and selecting **Cameras > CameraRGB**. Confirm that the camera sees the scene.

**Note**

The camera icon is hidden by default in the viewport. To see the camera icon, go to the **eye** menu on the top edge of the viewport, and select **Show By Type > Cameras**.

**Warning**

The camera icon setting is saved across sessions, and camera gizmos can block RTX sensor rendering. Turn off **Show By Type > Cameras** before you simulate RTX sensors. See [Camera gizmos can block RTX sensor rendering](Release_Notes.md).

**Looking through `/CameraSensor/CameraRGB` at the warehouse test environment using the example transform values.**

### Configure Camera Properties

Select the camera prim in the Stage tree. In the **Property** panel, configure the camera attributes needed for the sensor. For this tutorial you can use values such as:

- **Focal Length:** `24`. This controls the field of view; smaller values give a wider view.
- **Horizontal Aperture:** `20.955` and **Vertical Aperture:** `15.2908`. The sensor size and focal length set the field of view.
- **Clipping Range:** `(0.1, 100000)`. These are the near and far distances the camera renders.
- **Projection:** `perspective`.

For this simple demonstration, the values do not match a calibrated physical camera, and were selected to produce clear camera output.

**The **Property** panel showing the configured camera lens, aperture, projection, and clipping values.**

**Note**

On `Camera` prims, focal length and aperture are defined in tenths of stage units rather than stage units. For full detail on these optical parameters, see [Camera Sensors](Sensors.md).

### Add Lens Distortion

Omniverse cameras support modeling several physical lens distortion. See [Calibration and Camera Lens Distortion Models](Sensors.md) for more information about supported lens distortion models. In this example, you will apply an OpenCV fisheye lens distortion model.

In the **Stage** window, select the `/CameraSensor/CameraRGB` prim, then in the **Property** panel click **Add > Edit API Schema** and select `OmniLensDistortionOpenCvFisheyeAPI`. See [How To Add Schemata to Cameras](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/cameras.html#omnilensdistortion-schemata) for the detailed UI workflow. If **Edit API Schema** does not appear as an option, open the **Extensions** window (**Window > Extensions**), search for `omni.kit.widget.schema_api` (**Property Window Edit API Schema**), and enable it.

Once the schema is applied, its attributes appear in the **Property** panel under the **Extra Properties** section. Scroll down to that section to find the distortion attributes (`fx`, `fy`, `cx`, `cy`, and `k1`–`k4`) and edit them there.

For demonstration purposes, set the distortion attributes to values slightly offset from their defaults so the fisheye distortion is applied, for example:

- `fx`: `905` and `fy`: `805`. These are the focal lengths in pixels.
- `cx`: `1030` and `cy`: `515`. This is the principal point in pixels.
- `k1`: `0.00247` (leave `k2`–`k4` at their default `0`). These are the radial distortion coefficients.

For calibrated sensors, use the values from the camera calibration process. Confirm that the distortion appears in the viewport or rendered camera output.

**Camera output after applying the OpenCV fisheye lens distortion.**

## Complete the Sensor Authoring

Three prim types work together to define the sensor and its output, each with a distinct role:

- `Camera` prim: Configures the physical camera being modeled, including its intrinsics (focal length, aperture, and lens distortion), extrinsics (pose in the scene), and tick rate.
- `RenderProduct` prim: Controls how the RTX renderer renders that camera, including the output resolution, and references the `Camera` it draws from.
- `RenderVar` prim: Specifies which outputs the RTX renderer produces for the sensor, such as color, depth, or surface normals.

You already created the `/CameraSensor` root `Xform` and the `CameraRGB` `Camera` prim in the GUI, so the snippets below build on the current stage rather than recreating them.

All code examples come from the complete, runnable file `camera_sensor_usd_tutorial.py`. The full script is provided here as a reference: it contains the complete authoring workflow described in this tutorial and can be pasted into the Script Editor and run in one shot.

**camera_sensor_usd_tutorial.py**

```python
# <start-apply-sensor-api-snippet>
import isaacsim.core.experimental.utils.prim as prim_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import Camera
from pxr import Gf, UsdRender

# Reuse the GUI-authored root, or create it when running the complete script on an empty stage.
sensor_root_path = "/CameraSensor"
root_prim = stage_utils.define_prim(sensor_root_path, type_name="Xform")
stage_utils.get_current_stage(backend="usd").SetDefaultPrim(root_prim)
camera_path = sensor_root_path + "/CameraRGB"
# Preserve the GUI-authored transform when wrapping the camera.
camera = Camera(camera_path, reset_xform_op_properties=False)
camera_prim = camera.prims[0]
# Variants set the tick rate later; the default is 0 Hz (every frame).
# `OmniSensorAPI` has no typed schema for `prim_utils.ensure_api`.
if not prim_utils.has_api(camera_prim, "OmniSensorAPI"):
    camera_prim.ApplyAPI("OmniSensorAPI")
# <end-apply-sensor-api-snippet>

# <start-create-render-product-snippet>
# Variants set the resolution later.
render_product_path = sensor_root_path + "/RenderProduct"
render_product_prim = stage_utils.define_prim(render_product_path, type_name="RenderProduct")
# Render product relationships have no experimental wrapper.
render_product = UsdRender.Product(render_product_prim)
render_product.CreateCameraRel().SetTargets([camera_path])
# <end-create-render-product-snippet>

# <start-add-render-var-snippet>
# `sourceName` selects the output type.
render_var_path = render_product_path + "/RenderVar"
render_var_prim = stage_utils.define_prim(render_var_path, type_name="RenderVar")
source_name_attr = prim_utils.create_prim_attribute(render_var_prim, name="sourceName", type_name="string")
source_name_attr.Set("LdrColor")
# Render product relationships have no experimental wrapper.
render_product.CreateOrderedVarsRel().AddTarget(render_var_path)
# <end-add-render-var-snippet>

# <start-author-variants-snippet>
resolution_attr = prim_utils.create_prim_attribute(render_product_prim, name="resolution", type_name="int2")
tick_rate_attr = prim_utils.create_prim_attribute(camera_prim, name="omni:sensor:tickRate", type_name="float")
# Put variants on the root so they can configure both descendants.
# Experimental APIs cannot create variants or enter edit contexts.
variant_set = root_prim.GetVariantSets().AddVariantSet("SensorConfig")
configs = {
    "HighResolution_60Hz": (Gf.Vec2i(1920, 1080), 60.0),
    "HighSpeed_120Hz": (Gf.Vec2i(1280, 720), 120.0),
}
for variant_name, (resolution, tick_rate) in configs.items():
    variant_set.AddVariant(variant_name)
    prim_utils.set_prim_variants(root_prim, variants=[("SensorConfig", variant_name)])
    # Author values in the selected variant.
    with variant_set.GetVariantEditContext():
        resolution_attr.Set(resolution)
        tick_rate_attr.Set(tick_rate)
# Select the default variant.
prim_utils.set_prim_variants(root_prim, variants=[("SensorConfig", "HighResolution_60Hz")])
# <end-author-variants-snippet>

# <start-visualize-snippet>
import omni.kit.viewport.utility

viewport = omni.kit.viewport.utility.get_active_viewport()
if viewport is None:
    raise RuntimeError("No active viewport is available")

viewport_render_product_path = viewport.render_product_path
viewport.render_product_path = render_product_path
# <end-visualize-snippet>

# <start-restore-viewport-snippet>
viewport.render_product_path = viewport_render_product_path
# <end-restore-viewport-snippet>
```

Open the Script Editor from the top Menu Bar by clicking **Window > Script Editor**, then paste each snippet and click **Run**.

### Apply the Sensor API

Apply the `OmniSensorAPI` schema to the camera so it behaves as a sensor with a **tick rate**, the rate in Hz at which the renderer renders it. This snippet only applies the schema; the variant set in the next step authors the tick rate values. On its own, the tick rate stays at the schema default of 0, the autotrigger mode that renders every frame. For more detail, see [Multi-Tick Rendering](Sensors.md).

```python
import isaacsim.core.experimental.utils.prim as prim_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import Camera
from pxr import Gf, UsdRender

# Reuse the GUI-authored root, or create it when running the complete script on an empty stage.
sensor_root_path = "/CameraSensor"
root_prim = stage_utils.define_prim(sensor_root_path, type_name="Xform")
stage_utils.get_current_stage(backend="usd").SetDefaultPrim(root_prim)
camera_path = sensor_root_path + "/CameraRGB"
# Preserve the GUI-authored transform when wrapping the camera.
camera = Camera(camera_path, reset_xform_op_properties=False)
camera_prim = camera.prims[0]
# Variants set the tick rate later; the default is 0 Hz (every frame).
# `OmniSensorAPI` has no typed schema for `prim_utils.ensure_api`.
if not prim_utils.has_api(camera_prim, "OmniSensorAPI"):
    camera_prim.ApplyAPI("OmniSensorAPI")
```

Confirm that the `OmniSensorAPI` schema is applied to the camera prim.

**The **Property** panel showing `OmniSensorAPI` applied with the `omni:sensor:tickRate` attribute available.**

### Create a Render Product Prim

Create a render product prim and connect it to the existing camera through the `camera` relationship. The render product defines the rendered output associated with the camera. Its resolution is authored later by the variant set, so it is not set here.

```python
# Variants set the resolution later.
render_product_path = sensor_root_path + "/RenderProduct"
render_product_prim = stage_utils.define_prim(render_product_path, type_name="RenderProduct")
# Render product relationships have no experimental wrapper.
render_product = UsdRender.Product(render_product_prim)
render_product.CreateCameraRel().SetTargets([camera_path])
```

After running the script, confirm that the render product prim appears in the Stage tree at `/CameraSensor/RenderProduct` and that its `camera` relationship targets `/CameraSensor/CameraRGB`.

### Create a Render Var Prim and Connect It

Create a render var prim and connect it to the render product. The render var defines the type of output produced by the render product, such as color, depth, or normals.

In this example, the render var is created as a child of the render product and connected through the render product’s `orderedVars` relationship.

```python
# `sourceName` selects the output type.
render_var_path = render_product_path + "/RenderVar"
render_var_prim = stage_utils.define_prim(render_var_path, type_name="RenderVar")
source_name_attr = prim_utils.create_prim_attribute(render_var_prim, name="sourceName", type_name="string")
source_name_attr.Set("LdrColor")
# Render product relationships have no experimental wrapper.
render_product.CreateOrderedVarsRel().AddTarget(render_var_path)
```

After running the script, select the render product prim and verify that it references the camera and the render var.

**The **Property** panel for `/CameraSensor/RenderProduct` showing the `camera` relationship targeting `/CameraSensor/CameraRGB` and the `orderedVars` relationship targeting `/CameraSensor/RenderProduct/RenderVar`.**

**Note**

The resolution is stored on the render product’s `resolution` attribute as an integer pair of width and height. It is authored by the variant set below (1920 x 1080 or 1280 x 720); until then the render product uses USD’s default resolution.

### Point the Viewport to the Authored Render Product

Before adding the optional variant set, redirect the viewport to `/CameraSensor/RenderProduct` so you can see the sensor output as you configure it.

First, enable the viewport’s resolution overlay:

1. Click the **Eye** symbol (Show Settings) in the viewport toolbar.
2. Select **Heads Up Display > Resolution**.

The overlay shows the current viewport resolution (typically 1280×720). This reflects the native resolution Isaac Sim uses for interactive performance, not the resolution authored on `/CameraSensor/RenderProduct`.

To understand why they differ, open the **Layer** window (**Window > Layers**). Under **Root Layer**, expand the `/Render/OmniverseKit/HydraTextures` scope and locate the `omni_kit_widget_viewport` prim. This is a hidden, autogenerated `RenderProduct` that the viewport uses internally. When you select a camera from the viewport’s **Cameras** menu, Isaac Sim redirects this hidden render product to that camera and renders at 1280×720 for performance. You can modify this prim, but because it is autogenerated it cannot be shipped as part of a sensor USD asset.

To visualize the actual output of `/CameraSensor/RenderProduct`, run the following snippet in the **Script Editor** to redirect the active viewport to use the render product you just created:

```python
import omni.kit.viewport.utility

viewport = omni.kit.viewport.utility.get_active_viewport()
if viewport is None:
    raise RuntimeError("No active viewport is available")

viewport_render_product_path = viewport.render_product_path
viewport.render_product_path = render_product_path
```

After running the snippet, the **Resolution** overlay in the viewport will change from the native 1280×720 to match whatever resolution is authored on `/CameraSensor/RenderProduct`. The viewport is now rendering through the authored render product rather than the hidden autogenerated one.

**Note**

When you redirect the viewport to `/CameraSensor/RenderProduct` using the snippet above, the **Resolution** overlay may show an unexpected value. This is a known Kit behavior when switching the active render product at runtime and will be addressed in a future update. The authored render product and its relationships are correct; this only affects the viewport display while using this tutorial’s visualization snippet.

**Tip**

You can also view `/CameraSensor/RenderProduct` without a script. Enable the **Render Outputs** extension and select **Products > /CameraSensor/RenderProduct >** *RenderVar* from the viewport camera menu. The extension uses the authored resolution, does not modify the render product, and **Products > Return to camera view** restores the viewport. See [View a render product’s outputs in the viewport](Sensors.md).

The snippet saves the viewport’s original render product path in `viewport_render_product_path`. Before you delete the warehouse or switch stages, run the following snippet to restore the viewport to its original render product:

```python
viewport.render_product_path = viewport_render_product_path
```

### Add a Sensor Configuration Variant Set (Optional)

Variants can be used to store multiple sensor configurations in a single USD asset. The following snippet creates a `SensorConfig` variant set on the sensor root `Xform` with two variants that switch between a high-resolution mode (`HighResolution_60Hz`, 1920 x 1080 at 60 Hz) and a high-speed mode (`HighSpeed_120Hz`, 1280 x 720 at 120 Hz). Each variant authors both the render product resolution and the camera tick rate, so switching the variant reconfigures the whole sensor at once.

For background on variant sets, see the [OpenUSD Variant Set documentation](https://docs.omniverse.nvidia.com/usd/latest/learn-openusd/terms/variant-set.html). This `SensorConfig` setup is one example of a useful variant set. Developers can vary any attributes on the `Camera` prim and `RenderProduct` prim to match their product specifications.

The variant set is authored on the root `Xform`, not the camera, because a variant can only author opinions on the prim it lives on and that prim’s descendants. Both the camera and the render product are descendants of the root. The earlier steps left the resolution and tick rate unset, so these per-variant opinions are the only ones and take effect directly.

```python
resolution_attr = prim_utils.create_prim_attribute(render_product_prim, name="resolution", type_name="int2")
tick_rate_attr = prim_utils.create_prim_attribute(camera_prim, name="omni:sensor:tickRate", type_name="float")
# Put variants on the root so they can configure both descendants.
# Experimental APIs cannot create variants or enter edit contexts.
variant_set = root_prim.GetVariantSets().AddVariantSet("SensorConfig")
configs = {
    "HighResolution_60Hz": (Gf.Vec2i(1920, 1080), 60.0),
    "HighSpeed_120Hz": (Gf.Vec2i(1280, 720), 120.0),
}
for variant_name, (resolution, tick_rate) in configs.items():
    variant_set.AddVariant(variant_name)
    prim_utils.set_prim_variants(root_prim, variants=[("SensorConfig", variant_name)])
    # Author values in the selected variant.
    with variant_set.GetVariantEditContext():
        resolution_attr.Set(resolution)
        tick_rate_attr.Set(tick_rate)
# Select the default variant.
prim_utils.set_prim_variants(root_prim, variants=[("SensorConfig", "HighResolution_60Hz")])
```

To switch between variants after running the script:

1. Select `/CameraSensor` in the Stage tree.
2. In the **Property** panel, scroll to the top of the panel. Variant sets appear as dropdowns above the prim attributes, in a section labeled **Variants**.
3. Use the **SensorConfig** dropdown to switch between `HighResolution_60Hz` and `HighSpeed_120Hz`.
4. Verify that selecting `HighResolution_60Hz` sets the resolution to 1920 x 1080 and the tick rate to 60, and that selecting `HighSpeed_120Hz` sets the resolution to 1280 x 720 and the tick rate to 120.

**The **Property** panel showing the **SensorConfig** variant set with `HighResolution_60Hz` selected.**

## Validate and Save the Asset

### Save the USD

Before saving, remove the warehouse so the asset contains only the sensor. In the Stage tree, select the warehouse root prim (the prim that was added when you loaded `warehouse.usd`) and delete it. Because `/CameraSensor` is the stage’s default prim, the remaining sensor hierarchy stays intact and becomes the asset’s entry point.

Also zero out any transforms on the `/CameraSensor` root `Xform` and the `CameraRGB` prim beneath it. The pose you set on the root to aim the sensor at the test environment was only for verification; resetting translation and rotation to `0` and scale to `1` in the **Property** panel gives the saved asset a clean origin that downstream scenes can position themselves.

Then save the stage as a USD file. From the top Menu Bar, click **File > Save As**, then choose a file name and location, for example `/path/to/camera_sensor.usd`.

### Validate the Saved USD

Use the Asset Validator window to validate the saved file with the requirement-specific sensor checkers:

1. If it is not already enabled, open **Window > Extensions** and enable `isaacsim.asset.validation`.
2. From the Menu Bar, select **Window > Asset Validator**.
3. Validate the whole saved sensor-only stage or file, not a selected prim or subtree. Default-prim and root-transform checks are skipped for a prim selection, so a restricted run can show no failures for those checks without having evaluated them.
4. Click **Disable All**, then enable the rules in the `IsaacSim.Sensor.Shared` and `IsaacSim.Sensor.Camera` categories. Clear any search filter so all rules in both categories are visible.
5. Click **Analyze**. Review the Results panel, correct any reported failures, and analyze again. Review warnings separately; a warning does not establish that a requirement passed.

**Note**

If **Asset Validator** is not available in the **Window** menu, open **Window > Extensions**, search for `omni.asset_validator.ui`, and enable it.

The shared checkers validate the default `Xform` and its transforms, sensor schema and tick rate, RenderProduct presence and camera targets, positive resolution, and RenderVar connections. The camera checkers require a Camera with `OmniSensorAPI` and one `LdrColor` RenderVar per RGB RenderProduct. Multiple cameras and RenderProducts are allowed. Verify camera optics and lens-distortion calibration in the **Property** panel and rendered output.

**Note**

`RGBSensorUsdRule` was removed in `isaacsim.asset.validation` 2.3.0. Its replacement is a set of independently selectable requirement checkers, including `CameraOutput001Checker` for `CAMERA-OUTPUT-001`. Do not search for or import the removed class. For scripts, select checker classes through `isaacsim.asset.validation.SENSOR_RULES_BY_REQUIREMENT_ID` using requirement IDs.

### Reference the Asset into a New Scene

To confirm the saved asset is reusable, bring it into a fresh scene the way a downstream workflow would, then check that it reproduces the camera output you verified earlier.

1. Create a new stage (**File > New**). Add the warehouse test environment again: in the Content Browser, open **Isaac Sim** > **Environments** > **Simple_Warehouse** and drag `warehouse.usd` into the viewport.
2. Drag the saved `camera_sensor.usd` into the viewport (or right-click it and choose **Add as Reference**) to reference the sensor asset into the stage.
3. In the Stage tree, expand the referenced sensor prim and confirm it contains only the `CameraRGB`, `RenderProduct`, and `RenderVar` prims, with no warehouse geometry.
4. Select the referenced sensor root `Xform` and set its transform to the same example values you used earlier. This re-applies the pose you zeroed out before saving, so the camera points at the warehouse again.
5. Switch the viewport to look through the camera (**Perspective > Cameras > CameraRGB**) and confirm the view matches what you saw before saving, including the fisheye distortion if you configured it.

## Troubleshooting

**Render product does not use the camera.** Verify that the render product’s `camera` relationship points to `/CameraSensor/CameraRGB` and that the camera prim exists.

**Render var output is missing.** Verify that the render product’s `orderedVars` relationship targets the render var prim, and that the selected render var `sourceName` is supported by the current renderer and Isaac Sim version.

**Lens distortion is not visible.** Verify that the `OmniLensDistortionOpenCvFisheyeAPI` schema was applied to the camera, that the distortion attributes were authored, that the `omni:lensdistortion:model` attribute is set to `opencvFisheye`, and that the distortion values are large enough to produce a visible effect.

**Variants do not update values.** Verify that the variant set was authored on the `/CameraSensor` root `Xform`, since a variant can only affect the prim it is defined on and that prim’s descendants. Confirm that the resolution and tick-rate values were authored inside the variant edit context, the intended variant is selected, and the stage was saved after the variants were created. Also verify that there are no direct opinions on those attributes overriding the variant values, since direct opinions are stronger than variant opinions.

**Saved asset still contains the warehouse.** Delete the warehouse root prim before saving, and confirm that `/CameraSensor` is set as the stage’s default prim so the referenced asset contains only the sensor.

## Summary

In this tutorial, you authored a reusable camera sensor USD asset that includes a camera, a render product, a render var, the render relationships, and OpenCV fisheye lens distortion settings. If you completed the optional steps, the asset also includes the sensor tick rate and a variant set for switching between sensor configurations. You can now use this USD asset in other Isaac Sim workflows or as a starting point for building more advanced camera sensor assets.

### Next Steps

- Learn more about camera modeling in [Camera Sensors](Sensors.md).
- Browse the ready-made [camera and depth sensor assets](Isaac_Sim_Assets.md) that ship with Isaac Sim.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: sensors/isaacsim_sensors_rtx | RTX Sensors -->

# RTX Sensors

Tool Reference

RTX sensors in Isaac Sim use the Omniverse RTX Renderer’s RTX Sensor SDK to sense the environment, enabling interaction with materials in visual and non-visual spectra. This means an RTX-based Lidar can model returns from light interaction with transparent or reflective surfaces, and an RTX-based Radar can model returns accounting for material emissivity and reflectivity in the radio spectrum.

Isaac Sim organizes utilities supporting RTX sensors into the `isaacsim.sensors.experimental.rtx` extension.

Deprecated since version 6.0: The `isaacsim.sensors.rtx` extension is deprecated. Use `isaacsim.sensors.experimental.rtx` instead. The new extension provides equivalent sensor classes (`Lidar`/`LidarSensor`, `Radar`/`RadarSensor`, plus the new `Acoustic`/`AcousticSensor`) with a uniform authoring/runtime split. See [RTX Sensors](Release_Notes.md).

## Getting Started

To get started with RTX sensors:

1. **Add a sensor to your scene**: Use **Create** > **Isaac** > **Sensors** > **RTX Lidar** or **RTX Radar** from the menu, or use the Python APIs described in the sensor-specific pages below.
2. **Collect data**: Attach [annotators](Sensors.md) to the sensor to extract point cloud data, scan buffers, or raw `GenericModelOutput` data.
3. **Visualize output**: Use the [Debug Draw Extension](Debugging_Profiling.md) to visualize point clouds, or configure viewport debug views.
4. **Integrate with ROS2**: Follow the [RTX Lidar ROS2 Tutorial](ROS_2.md) to publish sensor data as `PointCloud2` or `LaserScan` messages.

## Sensor Types

- [RTX Lidar Sensor](Sensors.md)
- [RTX Radar Sensor](Sensors.md)
- [RTX Acoustic Sensor](Sensors.md)

## Data Collection and Materials

- [RTX Sensor Annotators](Sensors.md)
- [RTX Sensor Non-Visual Materials](Sensors.md)

## Advanced Topics

- [Multi-Tick Rendering](Sensors.md)
- [Creating Custom RTX Sensor Profiles](Sensors.md)

## Timing

The output of a camera or RTX sensor can arrive one or more physics steps after the step that it shows. Each output has a timestamp, which is the simulation time of the scene in the output. Use this timestamp, not the time at which you receive the output. Physics-based sensors use the same clock. For more information, see [Timing](Sensors.md).

### Camera timestamps

- **Annotators:** Attach the `IsaacReadSimulationTime` annotator to the render product of the camera. Its `simulationTime` output is the timestamp of the frame, in seconds. This value includes the simulation time origin.
- **Replicator Writers:** When multi-tick rendering is enabled (the default), `data["reference_time"]` in `Writer.write(data)` is the timestamp of the frame, as a `(numerator, denominator)` pair. This value does not include the simulation time origin. If multi-tick rendering is disabled, add `IsaacReadSimulationTime` to the annotators of the Writer.

### RTX sensor timestamps

The `GenericModelOutput` AOV of each RTX sensor gives the time span of the output in `frameStart.timestampNs` and `frameEnd.timestampNs`, as simulation time in nanoseconds. The `timeOffsetNs` field gives the time offset of each return. The time of a return is `frameStart + timeOffsetNs`.

For RTX Lidar, the scene in the output is the scene at `frameStart`. If the Lidar accumulates scans (`omni:sensor:Core:accumulateOutputs` is `true`), `frameStart` and `frameEnd` span only the last render of the scan. In this case, the time of a return is `frameEnd - scan period + timeOffsetNs`, where the scan period is `1 / omni:sensor:tickRate`.

### Typical delays

The delay is the number of physics steps from the step that an output shows to the step at which you read the output. For RTX sensors, count from `frameEnd`. The delay changes with the stepping method and the app configuration, and it can change during a run.

The table shows typical delays in Isaac Sim 6.3, with the physics rate equal to the rendering rate.

| Stepping method | Typical delay |
| --- | --- |
| `simulation_app.update()` | 1 to 2 steps, usually 2 |
| `SimulationManager.step()`, then `RenderingManager.render()` | 1 step |
| `rep.orchestrator.step()` | 0 steps |

## Extension Architecture

RTX sensors are built using the `omni.sensors` extension suite. To understand more about how RTX sensors are modeled, and how to build your own, review the following documentation:

- [Omniverse Common Extension](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.common/latest/common_extension.html)
- [Omniverse Lidar Extension](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.lidar/latest/lidar_extension.html)
- [Omniverse Radar Extension](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.radar/latest/radar_extension.html)
- [Omniverse Acoustic Extension](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.acoustic/3.0.0/acoustic_extension.html)
- [Omniverse Materials Extension](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.materials/latest/materials_extension.html)

## Sensor Processing Graphs (SPG)

A **Sensor Processing Graph** (SPG) runs custom GPU code as post-processing passes over a sensor’s render outputs (AOVs). This feature enables users to model sensor effects not currently supported by RTX Sensor, to create custom output AOVs, and to fuse multiple AOVs together. A graph is a set of shader nodes; each node is a `UsdShade.Shader` prim that references a CUDA source (`.cu`) file and an entry-point function (`subIdentifier`) shared by the `extern "C"` kernel and a co-located Lua launch script (`<kernel>.cu.lua`). Kernel compilation, launch configuration, and semantic validation are owned by the `omni.rtx.spg` extension.

**See also**

[omni.rtx.spg documentation](https://docs.omniverse.nvidia.com/kit/docs/omni.rtx.spg/0.2.0/Overview.html) for the graph runtime, kernel and Lua authoring conventions, and semantic details.

The `isaacsim.sensors.experimental.rtx` extension provides authoring helpers to assemble the SPG USD prim structure from kernels you have written offline:

- `SPGNode` describes a single shader node (CUDA kernel path, `sub_identifier`, opaque `inputs`/`outputs`, and typed `params`). Construction validates only that the `.cu` file and its co-located `.cu.lua` launch script exist.
- `author_spg()` (inherited from the authoring base class) authors one shader prim per node onto a render product tied to the sensor, wires the requested connections using an `omni.graph`-style declarative `(source, destination)` list, and ensures the referenced `RenderVar` AOVs exist (creating a missing source AOV with a warning). Its `resolution` argument is `(width, height)` — note this is the opposite order of `CameraSensor.resolution`, which is `(height, width)`. It can optionally copy the kernel sources into a directory (`copy_to`) to help assemble a self-contained sensor asset. `author_spg` authors USD only and performs no CUDA/Lua/SPG semantic validation; the graph is compiled and executed by the `omni.rtx.spg` runtime (pulled in transitively) at render time.

Custom output AOVs authored this way can be read back as arrays — without a viewport — using a Replicator annotator created from the AOV (`omni.replicator.core.AnnotatorRegistry.register_annotator_from_aov` with `is_gpu_enabled=True`), or written to disk with a Replicator `Writer`.

### Standalone examples

Two runnable end-to-end walkthroughs live under `standalone_examples/api/isaacsim.sensors.experimental.rtx/`:

- `spg_grayscale.py` — authors a single-shader SPG that converts the `LdrColor` AOV to grayscale, then writes the `LdrGrayscale` output AOV to disk via a Replicator `Writer`.
- `spg_grayscale_invert.py` — chains two shaders (grayscale, then invert with a typed `strength` parameter) and writes the final `LdrInverted` AOV.

Run either script from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/spg_grayscale.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\spg_grayscale.py
```

Each example renders the bundled Cornell box scene and writes its output AOV to `_example_output_isaacsim.sensors.experimental.rtx/`. The expected results are shown below.

**`spg_grayscale.py` — the `LdrGrayscale` output AOV (`LdrColor` converted to grayscale).**

**`spg_grayscale_invert.py` — the `LdrInverted` output AOV (grayscale, then inverted).**

## Important Settings

The following settings affect RTX sensor behavior and performance:

| Setting | Default | Description |
| --- | --- | --- |
| `--/app/sensors/nv/lidar/outputBufferOnGPU` | `false` | Keep Lidar return buffer on GPU for post-processing. Must be `false` for annotators to work correctly. |
| `--/app/sensors/nv/radar/outputBufferOnGPU` | `false` | Keep Radar return buffer on GPU for post-processing. Must be `false` for annotators to work correctly. |
| `--/app/sensors/nv/lidar/publishNormals` | `false` | Enable hit normal output. Increases VRAM usage. |
| `--/rtx/materialDb/nonVisualMaterialCSV/enabled` | `false` | Enable non-visual materials using USD attributes. |
| `--/rtx/materialDb/nonVisualMaterialSemantics/prefix` | `omni:simready:nonvisual` | Specify the non-visual material USD attribute prefix. |
| `--/rtx/rtxsensor/useHydraTimeAlways` | `true` | Use Hydra time (`omni.timeline`) in RTX sensor models. Applies only if multi-tick rendering is disabled. |
| `--/rtx-transient/stableIds/enabled` | `false` | Enable stable 128-bit object IDs for semantic segmentation. |
| `--/renderer/raytracingMotion/enabled` | `false` | Enable Motion BVH for motion compensation and Doppler effects. |

## Motion BVH

RTX sensors use Motion BVH to improve accuracy when modeling motion-related sensor effects, for example, the motion of objects during sensor exposure, or the motion of the sensor itself as it collects data.

By default, Motion BVH is disabled in Isaac Sim to improve performance. The following RTX Sensor features are affected by Motion BVH:

- RTX Lidar
  - Motion BVH must be enabled for RTX Lidar motion compensation to work correctly.
- RTX Radar
  - Motion BVH must be enabled for the Doppler effect, and therefore RTX Radar entirely, to be modeled correctly.

### How to Enable Motion BVH

**Note**

Enabling Motion BVH can significantly increase rendering time by increasing VRAM usage for all sensors and must be left disabled when not needed.

There are two ways to enable Motion BVH:

1. In standalone Python workflows, you can enable Motion BVH by specifying `enable_motion_bvh` as `True` in the `SimulationApp` constructor:

```python
from isaacsim import SimulationApp

simulation_app = SimulationApp({"enable_motion_bvh": True})

simulation_app.close()
```

2. To enable Motion BVH when launching Isaac Sim from a terminal, run one of the following commands from your installation directory. On Windows, pass `--vulkan` whenever you enable Motion BVH, including in standalone Python workflows.

   **Linux**

   ```bash
   ./isaac-sim.sh \
       --/renderer/raytracingMotion/enabled=true \
       --/renderer/raytracingMotion/enableHydraEngineMasking=true \
       --/renderer/raytracingMotion/enabledForHydraEngines='0,1,2,3,4'
   ```

   **Windows PowerShell**

   ```powershell
   .\isaac-sim.bat --vulkan `
       --/renderer/raytracingMotion/enabled=true `
       --/renderer/raytracingMotion/enableHydraEngineMasking=true `
       "--/renderer/raytracingMotion/enabledForHydraEngines=0,1,2,3,4"
   ```

## Auxiliary Output Level and the GenericModelOutput RenderVar

RTX Lidar, Radar, and Acoustic sensors emit a `GenericModelOutput` (GMO) AOV. The amount of auxiliary data carried in each GMO frame is controlled by the `_replicator:rendervar:GenericModelOutput:channels` attribute on the sensor prim.

### Setting the channels attribute in the UI

To set `_replicator:rendervar:GenericModelOutput:channels` on an OmniRadar prim from the Isaac Sim UI:

1. Select the prim in the **Stage** window.
2. Open the **Property** tab.
3. Expand the **Array Properties** widget.
4. Click **Edit** on the `_replicator:rendervar:GenericModelOutput:channels` row.
5. Set the first field in the dialog to `BASIC`.
6. Close the dialog to save the change.

### How the attribute flows to the RenderVar

When `omni.replicator.core` adds a `GenericModelOutput` RenderVar to a render product that is attached to an RTX sensor prim, it reads `_replicator:rendervar:GenericModelOutput:channels` from the sensor prim and copies the value onto the RenderVar’s `channels` attribute. The RTX Sensor SDK then uses that value to decide which auxiliary fields to populate.

The `aux_output_level` constructor parameter on `isaacsim.sensors.experimental.rtx.Lidar`, `isaacsim.sensors.experimental.rtx.Radar`, and `isaacsim.sensors.experimental.rtx.Acoustic` is a convenience that authors `_replicator:rendervar:GenericModelOutput:channels = [level]` on the sensor prim. The two paths are interchangeable; reading existing USD scenes is easier if you recognize the underlying attribute.

Valid values are modality-specific:

| Modality | Valid values |
| --- | --- |
| Lidar | `NONE` (default), `BASIC`, `EXTRA`, `FULL` |
| Radar | `NONE` (default), `BASIC` |
| Acoustic | `NONE` (default), `BASIC` |

See [RTX Sensor Annotators](Sensors.md) for the per-level field listing.

### Migration from previous releases

Earlier releases used per-modality USD attributes for the same purpose. These attributes have been removed from the schemas:

| Old attribute (removed) | Replacement |
| --- | --- |
| `omni:sensor:Core:auxOutputType` (Lidar) | `_replicator:rendervar:GenericModelOutput:channels` on the `OmniLidar` prim, or `Lidar(..., aux_output_level='FULL')`. |
| `omni:sensor:WpmDmat:auxOutputType` (Radar) | `_replicator:rendervar:GenericModelOutput:channels` on the `OmniRadar` prim, or `Radar(..., aux_output_level='BASIC')`. |

USD assets shipped with Isaac Sim 6.0 have already been updated. Custom USD scenes carrying the old attributes need to be migrated; the old attributes are silently ignored by the new schemas.

**Note**

`RtxCamera` removes `_replicator:rendervar:GenericModelOutput:channels` from the Camera prim during construction because cameras do not produce a GMO AOV. Camera prims therefore do not participate in the propagation behavior described in [Known issue: last-attach-wins propagation of GMO channels](Sensors.md).

## Troubleshooting and Known Issues

### Common Issues

****Annotators return empty data****

Ensure the simulation timeline is playing. RTX Sensor Annotators rely on the timeline to collect data. Also verify that `--/app/sensors/nv/lidar/outputBufferOnGPU` or `--/app/sensors/nv/radar/outputBufferOnGPU` is left at its default value of `false` — annotators read return data from host buffers, so forcing the GPU-resident path will leave the annotator outputs empty.

****Point cloud appears to “drag” behind moving objects****

If the Lidar rotation rate is slower than the frame rate, accumulated scan data may contain returns from multiple frames. This is expected behavior for rotating Lidars. Consider using per-frame output instead of accumulated scans.

****Lidar scans are incomplete****

Ensure `omni:sensor:Core:accumulateOutputs` is set to `true` on the `OmniLidar` prim. `omni:sensor:tickRate` must equal `omni:sensor:Core:scanRateBaseHz` on the `OmniLidar` prim. See [OmniLidar Tick Rate Must Equal scanRateBaseHz](Sensors.md).

****Camera gizmos can block RTX sensor rendering****

RTX sensors may be blocked by camera gizmos (**Show By Type > Cameras** in the viewport **eye** menu). See [Camera gizmos can block RTX sensor rendering](Release_Notes.md).

****Radar simulation does not show Doppler effects****

Motion BVH must be enabled for Doppler effects to be modeled correctly. See [How to Enable Motion BVH](Sensors.md).

****Timestamps are discontinuous after pause/resume****

This should not occur if multi-tick rendering is enabled. If multi-tick rendering is disabled, the `GenericModelOutput` AOV timestamp is independent of the animation timeline and continues to increase even when paused.

### Known issue: last-attach-wins propagation of GMO channels

**Warning**

The `_replicator:rendervar:GenericModelOutput:channels` attribute is currently **effectively global per render-product-attach event**. When two RTX sensors on the same stage author different values, only the **last** sensor to have a render product attached “wins” - every subsequent `GenericModelOutput` RenderVar uses that sensor’s channels value, regardless of which sensor prim it was created from.

Concrete example. Suppose you have one `Lidar` with `aux_output_level="FULL"` and one `Radar` with `aux_output_level="BASIC"` on the same stage:

- If the **Radar** render product is created second, every GMO consumer (Lidar and Radar) sees `BASIC` channels. The Lidar silently loses its `FULL`-level fields.
- If the **Lidar** render product is created second, the Radar GMO RenderVar inherits `FULL`. The Radar pipeline does not recognize `FULL` and produces **no auxiliary data at all** for that Radar (no `rv_ms`, no intensity, etc.).

Recommended workarounds:

- Keep all RTX sensors on a stage at the same `aux_output_level`.
- Order render-product attachment so the sensor whose channels value you want to use is attached last.
- Split sensors with conflicting auxiliary-output requirements across separate stages or `SimulationApp` instances.

This issue is tracked separately and will be addressed in a future release. Cameras are unaffected. See [Auxiliary Output Level and the GenericModelOutput RenderVar](Sensors.md) for how the attribute is authored and how it flows to the RenderVar.

### Known issue: RTX Lidar echoId is always zero

In Isaac Sim 6.0 and 6.1, the RTX Lidar `echoId` field is always `0`, even for multi-echo Lidar profiles that report more than one return per emitted ray. This affects the `echoId` field of the `GenericModelOutput` buffer and every consumer that forwards it, including the `echoId` output of `IsaacExtractRTXSensorPointCloud` and the `echo` field of ROS 2 point cloud messages. There is no workaround, so avoid grouping or filtering returns by `echoId` until this is fixed. A fix is planned for a later release.

### Performance Considerations

- **VRAM Usage**: Each RTX sensor requires GPU memory. Multiple sensors or high-resolution configurations increase VRAM usage.
- **Motion BVH**: Enabling Motion BVH significantly increases VRAM usage and rendering time.
- **Normal Output**: Enabling `--/app/sensors/nv/lidar/publishNormals=true` increases VRAM usage.
- **Stable IDs**: Enabling `--/rtx-transient/stableIds/enabled=true` has minimal performance impact but requires additional processing for object ID resolution.

### Hardware Requirements

RTX sensors require an NVIDIA RTX GPU with ray tracing support. Performance scales with GPU capabilities, particularly:

- VRAM capacity (affects number of sensors and resolution)
- Ray tracing cores (affects simulation speed)

## Related Tutorials

- [RTX Lidar Sensors](ROS_2.md) - Publishing RTX Lidar data to ROS2
- [RTX Radar Sensors](ROS_2.md) - Publishing RTX Radar data to ROS2
- [Multi-Tick Rendering](Sensors.md) - Multi-tick rendering and 5.x → 6.0 migration
- [Debug Drawing Extension API](Debugging_Profiling.md) - Visualizing point clouds and geometry
- [Util Snippets](Python_Scripting_and_Tutorials.md) - Rendering and visualization utilities

---

<!-- page: sensors/isaacsim_sensors_rtx_lidar | RTX Lidar Sensor -->

# RTX Lidar Sensor

Tool Reference

RTX Lidar sensors are simulated at render time on the GPU with RTX hardware. Their results are then copied to the `GenericModelOutput` AOV for use.

## Overview

RTX Lidars are rendered using `OmniLidar` prims, with the `OmniSensorGenericLidarCoreAPI` schema applied, as configured by attributes on the prim. After attaching a render product to the `OmniLidar` prim, and setting the `GenericModelOutput` AOV on the render product, the RTXSensor renderer will write Lidar render results to the AOV.

The `OmniSensorGenericLidarCoreAPI` schema is defined in the `omni.usd.schema.omni_sensors` extension, documented [here](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.omni_sensors/latest/omni_sensors_schema.html).

## How to Create an RTX Lidar

The `isaacsim.sensors.experimental.rtx` extension provides Python APIs for creating RTX Lidars. In addition, the `omni.replicator.core` extension provides even lower-level APIs for creating `OmniLidar` prims (including batch creation) and attaching render products to them.

### Create an RTX Lidar Using the `Lidar` Class

The `Lidar` class provides a high-level Python interface for creating and wrapping `OmniLidar` prims. Use `Lidar.create()` to create a new sensor from a known configuration name or USD file, or `Lidar(path)` to wrap an existing `OmniLidar` prim on the stage.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import numpy as np
from isaacsim.sensors.experimental.rtx import Lidar

# Create an RTX Lidar from a known sensor configuration.
lidar = Lidar.create(
    path="/World/lidar",
    config="Example_Rotary",
    translations=np.array([0.0, 0.0, 1.0]),
    orientations=np.array([1.0, 0.0, 0.0, 0.0]),
    attributes={"omni:sensor:Core:scanRateBaseHz": 20},
)
```

The snippet above creates a reference to `Example_Rotary.usda` as an `OmniLidar` prim in the stage at the specified `translations` with the specified `orientations`, at path `/World/lidar`. The `Example_Rotary` config does not support variant sets, so `variant` is unused. The prim’s `omni:sensor:Core:scanRateBaseHz` attribute is set from 10 Hz (default) to 20 Hz via the `attributes` dictionary.

Review the [OmniSensorGenericLidarCoreAPI](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.omni_sensors/107.3.1/omni_sensors_schema.html#omnisensorgenericlidarcoreapi) schema and [OmniSensorGenericLidarCoreEmitterStateAPI](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.omni_sensors/107.3.1/omni_sensors_schema.html#omnisensorgenericlidarcoreemitterstateapi) schema in the `omni.usd.schema.omni_sensors` extension to learn what attributes can be set on the `OmniLidar` prim.

**Note**

`Lidar.create()` accepts either `config` (a registered configuration name from `isaacsim.sensors.experimental.rtx.SUPPORTED_LIDAR_CONFIGS`) **or** `usd_path` (a direct path to an `OmniLidar` USD asset) — the two are mutually exclusive. Both `Lidar.create()` and `Lidar(...)` accept `schemas` (a list of additional USD schemas to apply) and `attributes` (a dict of prim attributes to author). Transforms are passed as plural arrays (`positions=[[...]]` / `translations=[[...]]` / `orientations=[[...]]` / `scales=[[...]]`); only `N=1` is supported per sensor.

### Tick Rate

The `tick_rate` parameter (Hz) controls how frequently the sensor renders. A value of `0` (the default) enables autotrigger mode, where the sensor renders every simulation frame. Setting a nonzero value causes the sensor to render at the specified frequency independently of the simulation step rate. This maps to the `omni:sensor:tickRate` prim attribute.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
from isaacsim.sensors.experimental.rtx import Lidar

# Render at 10 Hz regardless of simulation frame rate.
lidar = Lidar.create("/World/Lidar", config="Example_Rotary", tick_rate=10.0)
```

**Warning**

For `OmniLidar` prims, `tick_rate` (i.e. `omni:sensor:tickRate`) **must** equal `omni:sensor:Core:scanRateBaseHz` for scan accumulation and multi-tick rendering to behave correctly. Mismatched values cause the Lidar to emit partial scans every frame instead of accumulating to a full scan, which silently breaks LaserScan publishing and any pipeline that expects a full scan per tick. See [OmniLidar Tick Rate Must Equal scanRateBaseHz](Sensors.md) for details.

**Note**

`tick_rate` is the recommended replacement for the deprecated `frameSkipCount` parameter on ROS2 helper nodes. For the full migration story, see [Multi-Tick Rendering](Sensors.md).

### Auxiliary Output Level

RTX Lidar exposes auxiliary data through the `aux_output_level` constructor parameter. Valid values are `"NONE"` (default), `"BASIC"`, `"EXTRA"`, `"FULL"`.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
from isaacsim.sensors.experimental.rtx import Lidar

lidar = Lidar.create("/World/Lidar", config="Example_Rotary", aux_output_level="BASIC")
```

See [Auxiliary Output Level and the GenericModelOutput RenderVar](Sensors.md) for the full attribute-flow explanation and the migration from the removed `omni:sensor:Core:auxOutputType` attribute, and [Known issue: last-attach-wins propagation of GMO channels](Sensors.md) for a known issue when multiple RTX sensors with different auxiliary levels share a stage. See [RTX Sensor Annotators](Sensors.md) for the per-level field listing.

### Scan Accumulation

The `accumulate_outputs` parameter (default `True`) controls the `omni:sensor:Core:accumulateOutputs` prim attribute. When `True`, the Lidar accumulates data over multiple frames until a full scan is complete. For rotary lidars, a full scan corresponds to a 360-degree rotation; for solid-state lidars, a full scan covers the full azimuth sweep.

For the timestamps of accumulated scans, see [Timing](Sensors.md).

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
from isaacsim.sensors.experimental.rtx import Lidar

# Disable accumulation to get per-frame partial scans.
lidar = Lidar.create("/World/Lidar", config="Example_Rotary", accumulate_outputs=False)
```

**Warning**

Scan accumulation only behaves correctly when `omni:sensor:tickRate` equals `omni:sensor:Core:scanRateBaseHz` on the prim. With mismatched values the Lidar produces partial scans every frame regardless of `accumulate_outputs`. See [OmniLidar Tick Rate Must Equal scanRateBaseHz](Sensors.md).

## How to Collect Data from an RTX Lidar

The recommended method for collecting data from an RTX Lidar is to use the `LidarSensor` runtime class, which wraps a `Lidar` authoring object and manages Replicator Annotators.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data

lidar = Lidar.create("/World/Lidar", config="Example_Rotary")

sensor = LidarSensor(lidar, annotators=["generic-model-output"])
data, info = sensor.get_data("generic-model-output")
gmo = parse_generic_model_output_data(data)
```

Isaac Sim also offers lower-level [RTX Sensor Annotators](Sensors.md) that can be attached directly to render products. Refer to [Reading Data from the GenericModelOutput Buffer](Sensors.md) for more details on how to use the `GenericModelOutput` annotator.

## Visualizing RTX Lidar Output

There are several ways to visualize RTX Lidar point cloud data in Isaac Sim:

### Debug Draw

The [Debug Draw Extension](Debugging_Profiling.md) provides a performance-efficient method for visualizing point clouds directly in the viewport. The geometry drawn with Debug Draw remains persistent across frames and does not interact with the physics scene.

Run the standalone commands from your Isaac Sim installation directory.

The standalone example `create_lidar_basic.py` demonstrates using Debug Draw to visualize RTX Lidar output:

**Linux**

```bash
# Basic Lidar creation with debug draw visualization
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_lidar_basic.py
```

**Windows PowerShell**

```powershell
# Basic Lidar creation with debug draw visualization
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_lidar_basic.py
```

For more information on Debug Draw APIs, refer to [Debug Drawing Extension API](Debugging_Profiling.md) and [Util Snippets](Python_Scripting_and_Tutorials.md).

**Coloring points by a scalar field**

Points can be colored in real time by any per-point scalar field (`distance`, `intensity`, etc.) using the `register_scalar_colored_point_cloud_writer` helper, which wires an `IsaacExtractRTXSensorPointCloud` → `IsaacMapScalarsToColors` → `DebugDrawPointCloud` OmniGraph pipeline automatically:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.util.debug_draw/test_lidar_point_cloud_coloring.py \
    --scalar distance
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.util.debug_draw\test_lidar_point_cloud_coloring.py --scalar distance
```

See [Point Cloud Export, Import, and Coloring](Debugging_Profiling.md) for the full export → import → color workflow.

### Viewport Debug Views

You can visualize non-visual material IDs in the viewport by selecting **RTX - Real-Time** > **Debug View** > **Non-Visual Material ID**. This shows how materials appear to RTX sensors, which is useful for debugging material configurations. Refer to [RTX Sensor Non-Visual Materials](Sensors.md) for details.

### RViz2 Visualization

When using ROS2, point cloud data can be visualized in RViz2. Refer to the [ROS2 Integration](Sensors.md) section below.

## ROS2 Integration

Isaac Sim provides full support for publishing RTX Lidar data to ROS2 as standard message types.

### Supported Message Types

- `sensor_msgs/PointCloud2` - Full 3D point cloud data
- `sensor_msgs/LaserScan` - 2D laser scan data (for 2D Lidar configurations)

For a comprehensive guide on integrating RTX Lidar sensors with ROS2, including:

- Adding RTX Lidar ROS2 bridge nodes via OmniGraph
- Publishing LaserScan and PointCloud2 messages
- Using the menu shortcut to create RTX Lidar sensor publishers
- Visualizing multiple sensors in RViz2
- Exposing RTX Lidar metadata (intensity, object IDs) in PointCloud2 messages
- Publishing [organized point clouds with fixed indices and invalid-return placeholders](ROS_2.md)

Refer to the [RTX Lidar ROS2 Tutorial](ROS_2.md).

### Quick Start

To add ROS 2 publishing for an RTX Lidar sensor:

1. Create an RTX Lidar sensor using the methods described above.
2. Select an `OmniLidar` prim in the **Stage** panel.
3. Go to **Tools** > **Robotics** > **ROS 2 OmniGraphs** > **RTX Lidar**. If this menu is unavailable, enable the ROS 2 bridge.
4. Set **Lidar Prim** to the selected sensor’s full path, such as `/World/lidar` for the example above. This field is required; enter the path or use **Add** to select the sensor.
5. For a standalone sensor, keep **Graph Path** at `/Graph/ROS_LidarRTX` and **Frame ID** at `sim_lidar`. Leave **Node Namespace** and **Render Product Prim (Optional)** empty, and **Add to an existing graph?** unchecked.
6. For the `Example_Rotary` 3D sensor above, select **Point Cloud**, keep its topic at `/point_cloud`, and clear **Laser Scan**. For a 2D sensor such as `Example_Rotary_2D`, keep **Laser Scan** selected with its default `/laser_scan` topic. Leave **Point Cloud Metadata** unchecked for a basic point cloud.
7. Click **OK** to create the graph, then press **Play** to begin publishing.

In RViz2, set **Fixed Frame** to the chosen **Frame ID**. For a sensor attached to a robot, use its frame in the robot’s TF tree, such as `base_scan` in the ROS 2 tutorial.

By default, the viewport does not change when publishing starts, because the data goes to ROS 2 topics. To confirm that messages are being published, use `ros2 topic list` and `ros2 topic echo` as described in [Verifying RTX Lidar ROS 2 topics](ROS_2.md), or visualize them in RViz2. Use the topic names selected in the shortcut: the default LaserScan topic is `/laser_scan`, while the manually configured graph in that tutorial uses `/scan`. To draw the Lidar points in the viewport, check **Show Debug View** on the **ROS 2 RTX Lidar Helper** node in the generated graph before pressing **Play**.

## RTX Lidar Asset Library

Isaac Sim includes a library of [RTX Lidar Sensors](Isaac_Sim_Assets.md) that can be loaded onto the stage by specifying the `config` and `variant` parameters of `Lidar.create()`. The `config` parameter can be the following:

- The exact name of a Lidar model USD file without extension, as provided in the *Content Browser* and noted in the [RTX Lidar Sensors](Isaac_Sim_Assets.md) library (for example, `HESAI_XT32_SD10`).
- The exact name of a Lidar model USD file as noted above, omitting the vendor name (for example, `XT32_SD10`).

The optional `variant` parameter selects a specific variant of the provided Lidar configuration. `variant` accepts two forms:

- A flat string for USDs that author a single variant set named `sensor` (most configurations, including the Ouster OS family). The string is applied against that `sensor` set.
- A `dict[str, str]` mapping `{variant_set: variant_name, ...}` for USDs that author multiple variant sets (notably the SICK family, which uses `Product` and `Profile` sets). Pairs are applied in dict insertion order, so outer variant sets must come first.

The full set of supported configs and their variant shapes is exposed via `isaacsim.sensors.experimental.rtx.SUPPORTED_LIDAR_CONFIGS`; iterate over it to enumerate the available `(config, variant)` combinations programmatically.

The snippet below loads a SICK picoScan100 Lidar with the `picoScan150Pro` product and the `Profile11_15Hz_1p0deg` profile selected.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
from isaacsim.sensors.experimental.rtx import Lidar

# The SICK picoScan100 USD authors two variant sets ("Product" and "Profile"),
# so the variant must be passed as a dict mapping each variant set to its
# selection. For configs whose USD authors a single "sensor" variant set
# (e.g. Ouster OS1), pass a flat string instead -- e.g. variant="OS1_REV6_32ch20hz1024res".
lidar = Lidar.create(
    path="/World/lidar",
    config="picoScan100",
    variant={"Product": "picoScan150Pro", "Profile": "Profile11_15Hz_1p0deg"},
)
```

## Sensor Materials

The material system for RTX Lidar allows content creators to assign sensor material types to partial material prim names on a USD stage. Lidar return behavior depends on material properties (for example, emissivity, reflectivity), as described in [RTX Sensor Non-Visual Materials](Sensors.md).

## Standalone Examples

For examples of creating and/or collecting data from a RTX Lidar, refer to the following:

**Basic Creation and Visualization**

**Linux**

```bash
# Basic Lidar creation with debug draw visualization
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_lidar_basic.py

# Lidar with vendor configs (Ouster, SICK, HESAI) and variants
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_lidar_with_config_and_variants.py
```

**Windows PowerShell**

```powershell
# Basic Lidar creation with debug draw visualization
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_lidar_basic.py

# Lidar with vendor configs (Ouster, SICK, HESAI) and variants
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_lidar_with_config_and_variants.py
```

**Point Cloud Export and Visualization**

**Linux**

```bash
# Export the first valid Lidar scan to a .npz file
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/export_point_cloud.py \
    --output-file /tmp/my_cloud.npz

# Import a saved .npz cloud and display it in the viewport
./python.sh standalone_examples/api/isaacsim.util.debug_draw/import_point_cloud.py \
    --input-file /tmp/my_cloud.npz

# Color a live Lidar point cloud by distance or intensity
./python.sh standalone_examples/api/isaacsim.util.debug_draw/test_lidar_point_cloud_coloring.py \
    --scalar distance
```

**Windows PowerShell**

```powershell
# Export the first valid Lidar scan to a .npz file
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\export_point_cloud.py --output-file .\my_cloud.npz

# Import a saved .npz cloud and display it in the viewport
.\python.bat standalone_examples\api\isaacsim.util.debug_draw\import_point_cloud.py --input-file .\my_cloud.npz

# Color a live Lidar point cloud by distance or intensity
.\python.bat standalone_examples\api\isaacsim.util.debug_draw\test_lidar_point_cloud_coloring.py --scalar distance
```

**Data Collection and Inspection**

The `inspect_lidar_gmo.py` example enables Motion BVH and requires `--vulkan` on Windows.

**Linux**

```bash
# Inspect GenericModelOutput (GMO) data at different auxiliary levels
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/inspect_lidar_gmo.py --aux-data-level FULL

# Resolve object IDs to USD prim paths for semantic segmentation
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/resolve_lidar_object_ids.py
```

**Windows PowerShell**

```powershell
# Inspect GenericModelOutput (GMO) data at different auxiliary levels
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\inspect_lidar_gmo.py --aux-data-level FULL --vulkan

# Resolve object IDs to USD prim paths for semantic segmentation
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\resolve_lidar_object_ids.py
```

**Robot Integration**

**Linux**

```bash
# Lidar + LidarSensor integration with a wheeled robot
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/lidar_robot_integration.py
```

**Windows PowerShell**

```powershell
# Lidar + LidarSensor integration with a wheeled robot
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\lidar_robot_integration.py
```

**ROS 2 integration**

Set up your ROS 2 environment before running the example. See [ROS 2 installation](Installation.md).

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.ros2.bridge/rtx_lidar.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.ros2.bridge\rtx_lidar.py
```

**Note**

Refer to the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

---

<!-- page: sensors/isaacsim_sensors_rtx_radar | RTX Radar Sensor -->

# RTX Radar Sensor

Tool Reference

RTX Radar sensors are simulated at render time on the GPU with RTX hardware. Their results are then copied to the `GenericModelOutput` AOV for use.

**Warning**

**Motion BVH Must Be Enabled for RTX Radar**

RTX Radar requires Motion BVH to be enabled for the Doppler effect—and therefore RTX Radar entirely—to be modeled correctly. **Without Motion BVH enabled, RTX Radar will not produce accurate results.**

Motion BVH is disabled by default in Isaac Sim for performance reasons. You must explicitly enable it before using RTX Radar.

To configure the app or standalone Python and enable Vulkan on Windows, see [How to Enable Motion BVH](Sensors.md).

## Overview

RTX Radars are rendered using `OmniRadar` prims, with the `OmniSensorGenericRadarWpmDmatAPI` schema applied, as configured by attributes on the prim. After attaching a render product to the `OmniRadar` prim, and setting the `GenericModelOutput` AOV on the render product, the RTXSensor renderer will write Radar render results to the AOV.

## How to Create an RTX Radar

The `isaacsim.sensors.experimental.rtx` extension provides the `Radar` class for creating RTX Radars. In addition, the `omni.replicator.core` extension provides even lower-level APIs for creating `OmniRadar` prims (including batch creation) and attaching render products to them.

### Create an RTX Radar Using the `Radar` Class

The `Radar` class creates or wraps an `OmniRadar` prim with the appropriate schemas applied.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import carb
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.sensors.experimental.rtx import Radar

# RTX Radar requires Motion BVH to be enabled for Doppler velocity estimation.
settings = carb.settings.get_settings()
settings.set("/renderer/raytracingMotion/enabled", True)
settings.set("/renderer/raytracingMotion/enableHydraEngineMasking", True)
settings.set("/renderer/raytracingMotion/enabledForHydraEngines", "0,1,2,3,4")

# Ensure a /World Xform exists on the stage as the parent for the radar.
stage_utils.define_prim("/World", "Xform")

# Create an RTX Radar with a custom tick rate.
radar = Radar(
    path="/World/radar",
    tick_rate=10,
    translations=np.array([0.0, 0.0, 0.0]),
    orientations=np.array([1.0, 0.0, 0.0, 0.0]),
)
```

The snippet above creates an `OmniRadar` prim at path `/World/radar` with `omni:sensor:tickRate` set to 10 Hz.

Review the [OmniSensorGenericRadarWpmDmatAPI](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.omni_sensors/107.3.1/omni_sensors_schema.html#omnisensorgenericradarwpmdmatapi) schema in the `omni.usd.schema.omni_sensors` extension to learn which attributes can be set on the `OmniRadar` prim.

**Note**

`Radar.create()` accepts `config` (from `isaacsim.sensors.experimental.rtx.SUPPORTED_RADAR_CONFIGS`) or `usd_path` (mutually exclusive), plus `attributes` for prim-attribute overrides and the plural transform arrays (`positions=[[...]]` / `translations=[[...]]` / `orientations=[[...]]` / `scales=[[...]]`; `N=1`). Additional USD schemas via `schemas=[...]` are accepted by the `Radar(...)` constructor — pass them through `Radar(...)` directly if you need them, since `Radar.create()` does not currently forward `schemas`.

Annotators can then be attached to the `OmniRadar` prim to collect and visualize the Radar results. Details about available annotators can be explored [here](Sensors.md).

### Tick Rate

**Warning**

In Isaac Sim 6.0 GA, RTX Radar autotriggers regardless of `omni:sensor:tickRate` attribute. This will be corrected in a future release.

The `tick_rate` parameter (Hz) controls how frequently the sensor renders. A value of `0` (the default) enables autotrigger mode, where the sensor renders every simulation frame. This maps to the `omni:sensor:tickRate` prim attribute.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import carb
from isaacsim.sensors.experimental.rtx import Radar

# RTX Radar requires Motion BVH to be enabled.
settings = carb.settings.get_settings()
settings.set("/renderer/raytracingMotion/enabled", True)
settings.set("/renderer/raytracingMotion/enableHydraEngineMasking", True)
settings.set("/renderer/raytracingMotion/enabledForHydraEngines", "0,1,2,3,4")

# Render at 10 Hz regardless of simulation frame rate.
radar = Radar(path="/Radar", tick_rate=10.0)
```

### Auxiliary Output Level

RTX Radar exposes auxiliary data through the `aux_output_level` constructor parameter. Valid values are `"NONE"` (default) and `"BASIC"`. Setting `"BASIC"` enables radial velocity (`rv_ms`) in the GMO output.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import carb
from isaacsim.sensors.experimental.rtx import Radar

# RTX Radar requires Motion BVH to be enabled.
settings = carb.settings.get_settings()
settings.set("/renderer/raytracingMotion/enabled", True)
settings.set("/renderer/raytracingMotion/enableHydraEngineMasking", True)
settings.set("/renderer/raytracingMotion/enabledForHydraEngines", "0,1,2,3,4")

radar = Radar(path="/Radar", aux_output_level="BASIC")
```

See [Auxiliary Output Level and the GenericModelOutput RenderVar](Sensors.md) for the full attribute-flow explanation and the migration from the removed `omni:sensor:WpmDmat:auxOutputType` attribute, and [Known issue: last-attach-wins propagation of GMO channels](Sensors.md) for a known issue when multiple RTX sensors with different auxiliary levels share a stage. See [RTX Sensor Annotators](Sensors.md) for the per-level field listing.

## How to Collect Data from an RTX Radar

The recommended method for collecting data from an RTX Radar is to use the `RadarSensor` runtime class, which wraps a `Radar` authoring object and manages Replicator Annotators, similar to `LidarSensor`.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import carb
from isaacsim.sensors.experimental.rtx import Radar, RadarSensor, parse_generic_model_output_data

# RTX Radar requires Motion BVH to be enabled.
settings = carb.settings.get_settings()
settings.set("/renderer/raytracingMotion/enabled", True)
settings.set("/renderer/raytracingMotion/enableHydraEngineMasking", True)
settings.set("/renderer/raytracingMotion/enabledForHydraEngines", "0,1,2,3,4")

radar = Radar(path="/Radar")

sensor = RadarSensor(radar, annotators=["generic-model-output"])
data, info = sensor.get_data("generic-model-output")
gmo = parse_generic_model_output_data(data)
```

Refer to [RTX Sensor Annotators](Sensors.md) for the full list of available lower-level annotators.

## Visualizing RTX Radar Output

### Debug Draw

The [Debug Draw Extension](Debugging_Profiling.md) can be used to visualize RTX Radar point cloud output in the viewport.

The standalone example `create_radar_basic.py` demonstrates using Debug Draw to visualize RTX Radar output. Run the standalone examples from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_radar_basic.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_radar_basic.py --vulkan
```

For more information on Debug Draw APIs, refer to [Debug Drawing Extension API](Debugging_Profiling.md) and [Util Snippets](Python_Scripting_and_Tutorials.md).

**Coloring points by radial velocity (Doppler)**

Radar points can be colored by radial velocity in real time using the same `register_scalar_colored_point_cloud_writer` helper used for Lidar. Motion BVH must be enabled so the Radar can estimate Doppler:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.util.debug_draw/test_radar_point_cloud_coloring.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.util.debug_draw\test_radar_point_cloud_coloring.py --vulkan
```

See [Point Cloud Export, Import, and Coloring](Debugging_Profiling.md) for the complete point cloud color workflow.

### Doppler Effects

**Important**

Motion BVH must be enabled for the Doppler effect to be modeled correctly in RTX Radar simulations. Refer to [How to Enable Motion BVH](Sensors.md) for instructions on enabling Motion BVH.

## Sensor Materials

The material system for RTX Radar allows content creators to assign sensor material types to partial material prim names on a USD stage. Radar return behavior depends on material properties (for example, emissivity, reflectivity), as described in [RTX Sensor Non-Visual Materials](Sensors.md).

## Standalone Examples

For examples of creating and collecting data from RTX Radar, refer to the following:

**Basic Creation and Visualization**

**Linux**

```bash
# Basic Radar creation with debug draw visualization
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_radar_basic.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_radar_basic.py --vulkan
```

**Point Cloud Coloring**

**Linux**

```bash
# Color a live Radar point cloud by radial velocity (Doppler)
./python.sh standalone_examples/api/isaacsim.util.debug_draw/test_radar_point_cloud_coloring.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.util.debug_draw\test_radar_point_cloud_coloring.py --vulkan
```

**Data Collection and Inspection**

**Linux**

```bash
# Inspect Radar GenericModelOutput (GMO) data
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/inspect_radar_gmo.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\inspect_radar_gmo.py --vulkan
```

**ROS 2 Integration**

For publishing RTX Radar data to ROS 2 as PointCloud2 messages, see the [RTX Radar Sensors](ROS_2.md) tutorial.

**Note**

Refer to the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

---

<!-- page: sensors/isaacsim_sensors_rtx_acoustic | RTX Acoustic Sensor -->

# RTX Acoustic Sensor

Tool Reference

RTX Acoustic sensors simulate ultrasonic wave propagation at render time on the GPU with RTX hardware. Their results are written to the `GenericModelOutput` AOV, similar to RTX Lidar and Radar sensors.

## Overview

RTX Acoustic sensors are rendered using `OmniAcoustic` prims, with the `OmniSensorGenericAcousticWpmAPI` schema applied. After attaching a render product to the `OmniAcoustic` prim, and setting the `GenericModelOutput` AOV on the render product, the RTXSensor renderer writes acoustic simulation results to the AOV.

For complete documentation on all acoustic schema attributes and the underlying Wave Propagation Model (WPM), see the [Omniverse Acoustic Extension documentation](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.acoustic/3.0.0/acoustic_extension.html).

**Note**

Earlier releases referred to this sensor as the “Ultrasonic” sensor (or “USS”). The Omniverse plugin has been renamed to “Acoustic”; if you previously used `omni.kit.commands.execute("IsaacSensorCreateRtxUltrasonic", ...)` in `isaacsim.sensors.rtx`, see [RTX Sensors](Release_Notes.md) for the migration to `Acoustic` / `AcousticSensor`.

Unlike Lidar and Radar sensors, acoustic sensors do not produce a 3D point cloud. Instead, they produce **signal ways** — amplitude samples for each transmitter–receiver pair on each channel. The `GenericModelOutput` element fields have the following meaning for acoustic sensors:

| Field | Meaning |
| --- | --- |
| `x` | Transmitter sensor mount ID |
| `y` | Receiver sensor mount ID |
| `z` | Channel ID |
| `scalar` | Amplitude sample value |

### Sensor Mounts and Receiver Groups

Acoustic sensors use **multi-apply schemas** to define sensor mounts and receiver groups:

- **Sensor mounts** (`OmniSensorWpmAcousticSensorMountAPI`) define the physical positions and orientations of transducers (transmitters and receivers). Each mount is an instance with a unique name (for example, `m001`, `m002`).
- **Receiver groups** (`OmniSensorWpmAcousticRxGroupAPI`) define logical groupings of receivers by specifying which mount indices belong to the group. Each group is an instance with a unique name (for example, `g001`).

These schemas are applied automatically when the corresponding attribute prefixes are provided in the `attributes` dictionary.

## How to Create an RTX Acoustic Sensor

The `isaacsim.sensors.experimental.rtx` extension provides the `Acoustic` class for creating RTX Acoustic sensors. An equivalent menu entry is also registered by the `isaacsim.sensors.rtx.ui` extension for UI-driven creation.

### Create an RTX Acoustic Sensor From the Create Menu

To create a generic RTX Acoustic sensor from the Isaac Sim UI:

- **Main menu**: *Create > Sensors > RTX Acoustic > NVIDIA > Generic RTX Acoustic*
- **Viewport context menu** (right-click in the viewport): *Create > Isaac > Sensors > RTX Acoustic > NVIDIA > Generic RTX Acoustic*

Both entries create an `OmniAcoustic` prim with the `OmniSensorGenericAcousticWpmAPI` schema applied, at the next available path. If a prim is selected at creation time, the new sensor is parented under the selected prim; otherwise it is created at the stage root.

The menu entry creates a bare prim with no sensor mounts or receiver groups configured. To author the multi-apply schemas (`OmniSensorWpmAcousticSensorMountAPI`, `OmniSensorWpmAcousticRxGroupAPI`) and tune attributes such as `omni:sensor:WpmAcoustic:centerFrequency`, either edit the prim in the property panel after creation, or use the `Acoustic` class for programmatic setup as shown below.

The RTX Acoustic submenu also auto-populates additional vendor entries from the `SUPPORTED_ACOUSTIC_CONFIGS` dict in `isaacsim.sensors.experimental.rtx`, so OEM acoustic asset USDs registered there appear in the menu automatically.

### Create an RTX Acoustic Sensor Using the `Acoustic` Class

The `Acoustic` class creates or wraps an `OmniAcoustic` prim with the appropriate schemas applied.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import numpy as np
from isaacsim.sensors.experimental.rtx import Acoustic

# Create an RTX Acoustic sensor with a center frequency and two sensor mounts.
acoustic = Acoustic(
    path="/World/acoustic",
    tick_rate=20.0,
    translations=np.array([0.0, 0.0, 1.0]),
    attributes={
        "omni:sensor:WpmAcoustic:centerFrequency": 40000.0,
        # Sensor mount positions (transmitter/receiver locations)
        "omni:sensor:WpmAcoustic:sensorMount:m001:position": (0.0, 0.0, 0.0),
        "omni:sensor:WpmAcoustic:sensorMount:m002:position": (0.1, 0.0, 0.0),
        # Receiver group combining both mounts
        "omni:sensor:WpmAcoustic:rxGroup:g001:receiverIndices": [0, 1],
    },
)
```

The snippet above creates an `OmniAcoustic` prim at `/World/acoustic` with:

- A center frequency of 40,000 Hz (ultrasonic)
- Two sensor mounts at positions `(0, 0, 0)` and `(0.1, 0, 0)`
- A receiver group combining both mounts

**Note**

`Acoustic.create()` accepts `config` (from `isaacsim.sensors.experimental.rtx.SUPPORTED_ACOUSTIC_CONFIGS`) or `usd_path` (mutually exclusive), plus `attributes` for prim-attribute overrides — including the multi-apply `OmniSensorWpmAcousticSensorMountAPI` / `OmniSensorWpmAcousticRxGroupAPI` / `OmniSensorWpmAcousticFiringSeqAPI` schema attributes — and the plural transform arrays (`positions=[[...]]` / `translations=[[...]]` / `orientations=[[...]]` / `scales=[[...]]`; `N=1`). Additional USD schemas via `schemas=[...]` are accepted by the `Acoustic(...)` constructor — pass them through `Acoustic(...)` directly if you need them, since `Acoustic.create()` does not currently forward `schemas`.

### Tick Rate

**Warning**

In Isaac Sim 6.0 GA, RTX Acoustic autotriggers regardless of `omni:sensor:tickRate` attribute. This will be corrected in a future release.

The `tick_rate` parameter (Hz) controls how frequently the sensor renders. A value of `0` (the default) enables autotrigger mode, where the sensor renders every simulation frame. This maps to the `omni:sensor:tickRate` prim attribute.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
from isaacsim.sensors.experimental.rtx import Acoustic

# Render at 10 Hz regardless of simulation frame rate.
acoustic = Acoustic.create("/World/Acoustic", tick_rate=10.0)
```

### Auxiliary Output Level

RTX Acoustic exposes auxiliary data through the `aux_output_level` constructor parameter. Valid values are `"NONE"` (default) and `"BASIC"`.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
from isaacsim.sensors.experimental.rtx import Acoustic

acoustic = Acoustic.create("/World/Acoustic", aux_output_level="BASIC")
```

See [Auxiliary Output Level and the GenericModelOutput RenderVar](Sensors.md) for the full attribute-flow explanation and the migration from the removed per-modality `auxOutputType` attribute, and [Known issue: last-attach-wins propagation of GMO channels](Sensors.md) for a known issue when multiple RTX sensors with different auxiliary levels share a stage. See [RTX Sensor Annotators](Sensors.md) for the per-level field listing.

## How to Collect Data from an RTX Acoustic Sensor

Use the `AcousticSensor` runtime class to attach annotators and retrieve data:

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
from isaacsim.sensors.experimental.rtx import Acoustic, AcousticSensor, parse_generic_model_output_data

acoustic = Acoustic.create("/World/Acoustic")

sensor = AcousticSensor(acoustic, annotators=["generic-model-output"])
data, info = sensor.get_data("generic-model-output")
gmo = parse_generic_model_output_data(data)

# gmo.x      -> transmitter mount IDs
# gmo.y      -> receiver mount IDs
# gmo.z      -> channel IDs
# gmo.scalar -> amplitude values
```

Refer to [Reading Data from the GenericModelOutput Buffer](Sensors.md) for more details on the `GenericModelOutput` buffer.

## Standalone Examples

Run the standalone commands from your Isaac Sim installation directory.

**Basic Creation**

**Linux**

```bash
# Create an acoustic sensor with two mounts and a receiver group
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/create_acoustic_basic.py
```

**Windows PowerShell**

```powershell
# Create an acoustic sensor with two mounts and a receiver group
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\create_acoustic_basic.py
```

**Data Inspection**

**Linux**

```bash
# Inspect acoustic GenericModelOutput data and signal ways
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/inspect_acoustic_gmo.py
```

**Windows PowerShell**

```powershell
# Inspect acoustic GenericModelOutput data and signal ways
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\inspect_acoustic_gmo.py
```

**Note**

Refer to the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

---

<!-- page: sensors/isaacsim_sensors_rtx_annotators | RTX Sensor Annotators -->

# RTX Sensor Annotators

Tool Reference

The `isaacsim.sensors.experimental.rtx` and `isaacsim.sensors.rtx.nodes` extensions use Omniverse Replicator to provide Annotators for RTX Lidar and Radar data collection.

The recommended approach is to use the `LidarSensor` or `RadarSensor` classes, which manage annotators and render products automatically:

**Note**

This snippet will not run in the script editor window.

```python
from isaacsim import SimulationApp

kit = SimulationApp()

import numpy as np
import omni
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data

# Create the RTX Lidar.
lidar = Lidar.create(
    path="/World/lidar",
    config="Example_Rotary",
    translations=np.array([0.0, 0.0, 1.0]),
    orientations=np.array([1.0, 0.0, 0.0, 0.0]),
)

# Create a LidarSensor to attach annotators and retrieve data.
sensor = LidarSensor(lidar, annotators=["generic-model-output"])

# Play the timeline to begin collecting data.
timeline = omni.timeline.get_timeline_interface()
timeline.play()

# Collect data from the sensor on each simulation frame.
for _ in range(100):
    kit.update()
    data, info = sensor.get_data("generic-model-output")
    if data is not None:
        gmo = parse_generic_model_output_data(data)
        print(f"Points: {gmo.numElements}")

timeline.stop()
kit.close()
```

## Time Behavior of RTX Sensor Annotators

**Warning**

RTX Sensor Annotators rely on the simulation timeline to collect data. If the timeline is not playing (for example, if the simulation is paused or stopped), the annotators will not collect data.

The `GenericModelOutput` AOV produced by RTX Sensors contains an internal timestamp. When multi-tick rendering is enabled (default behavior), the timestamp advances every time the sensor ticks, and respects `omni.timeline` Play/Pause/Stop controls since those controls affect the physics simulation, which drives the clock the renderer references. Driving the simulation via `omni.kit.app.get_app().update()`, `omni.kit.app.get_app().next_update_async()`, `omni.replicator.core.orchestrator.step()`, or `omni.replicator.core.orchestrator.step_async()` is supported and should result in expected timestamp behavior.

When multi-tick rendering is disabled, the timestamp increases monotonically starting when `App Ready` appears in the simulation logs. This timestamp is independent of the animation timeline (`omni.timeline`), so the sensor timestamp will continue to increase even if the timeline is paused or stopped. This AOV feeds into all other RTX Sensor Annotators. If the user pauses the timeline, then resumes, timestamps in the `GenericModelOutput` point cloud (for example, the `timestamp` field of `IsaacCreateRTXLidarScanBuffer` below) may be discontinuous. This also means the simulation must be stepped using `omni.kit.app.get_app().update` or `omni.kit.app.get_app().next_update_async()` rather than `omni.replicator.core.orchestrator.step()` or `omni.replicator.core.orchestrator.step_async()` when collecting data using these Annotators.

**Note**

The `omni.replicator.core.orchestrator.step()` / `step_async()` methods are preferred when driving the simulation, to guarantee that any Writers attached to OmniSensor prims trigger correctly.

## Annotators

### IsaacExtractRTXSensorPointCloud

The `IsaacExtractRTXSensorPointCloud` Annotator extracts the `GenericModelOutput` buffer’s point cloud data into a Cartesian (x, y, z) buffer every frame. It is provided by the `isaacsim.sensors.rtx.nodes` extension.

This annotator works with both `OmniLidar` (RTX Lidar) and `OmniRadar` (RTX Radar) prims. It performs spherical-to-Cartesian conversion when the `GenericModelOutput` buffer contains spherical coordinates, and outputs a sensor-to-world transform matrix.

The `RtxSensorDebugDrawPointCloud` Replicator Writer (also from `isaacsim.sensors.rtx.nodes`) can be used to visualize the point cloud in the viewport.

**Using with the runtime sensor classes**

When `isaacsim.sensors.rtx.nodes` is enabled, a writer named `"draw-point-cloud"` becomes available on `LidarSensor`, `RadarSensor`, and `AcousticSensor`. Pass `writers=["draw-point-cloud"]` to attach the debug draw writer:

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import omni.kit.app
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

# The "draw-point-cloud" writer is registered by isaacsim.sensors.rtx.nodes.
# Make sure that extension is enabled before constructing the sensor.
omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.rtx.nodes", True)

# Create the underlying lidar prim that the sensor will wrap.
Lidar.create("/World/lidar", config="Example_Rotary")

sensor = LidarSensor("/World/lidar", annotators=[], writers=["draw-point-cloud"])
```

**Using with RTX Radar**

The annotator works identically with `OmniRadar` prims. Remember that Motion BVH must be enabled for RTX Radar:

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import carb
import numpy as np
import omni.kit.app
import omni.replicator.core as rep
from isaacsim.sensors.experimental.rtx import Radar

# RTX Radar requires Motion BVH to be enabled.
settings = carb.settings.get_settings()
settings.set("/renderer/raytracingMotion/enabled", True)
settings.set("/renderer/raytracingMotion/enableHydraEngineMasking", True)
settings.set("/renderer/raytracingMotion/enabledForHydraEngines", "0,1,2,3,4")

# The debug draw writer is registered by isaacsim.sensors.rtx.nodes.
omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.rtx.nodes", True)

radar = Radar(path="/Radar", tick_rate=20, translations=np.array([0, 0, 1.0]))
render_product = rep.create.render_product(radar.paths[0], resolution=(1, 1))

writer = rep.writers.get("RtxSensorDebugDrawPointCloud")
writer.initialize(size=0.2, color=[1.0, 0.3, 0.1, 1.0])  # orange, larger points
writer.attach([render_product.path])
```

**Auxiliary data**

When using the `LidarSensor` or `RadarSensor` classes, auxiliary data (intensity, emitter IDs, material IDs, etc.) is available directly through the `GenericModelOutput` buffer via `parse_generic_model_output_data`. The `_replicator:rendervar:GenericModelOutput:channels` attribute on the sensor prim controls which auxiliary fields are populated:

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import numpy as np
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

# Set aux_output_level to BASIC (or higher) to enable emitterId and other auxiliary fields.
lidar = Lidar.create(
    path="/World/lidar",
    config="Example_Rotary",
    aux_output_level="BASIC",
    translations=np.array([0.0, 0.0, 1.0]),
    orientations=np.array([1.0, 0.0, 0.0, 0.0]),
)

# Create a LidarSensor with the generic-model-output annotator.
# Auxiliary fields are included in the GenericModelOutput buffer based on the aux_output_level.
sensor = LidarSensor(lidar, annotators=["generic-model-output"])
```

## Reading Data from the `GenericModelOutput` Buffer

Deprecated since version 5.0: Isaac Sim 4.5 included the `OgnIsaacReadRTXLidarData` node, which provided an example of reading data from the `GenericModelOutput` buffer in Python. This node was removed in Isaac Sim 5.0 and is replaced by the `parse_generic_model_output_data`, `parse_object_ids`, and `parse_stable_id_map_data` utilities (re-exported from `isaacsim.sensors.experimental.rtx`) described below.

The `isaacsim.sensors.experimental.rtx.generic_model_output` Python module provides APIs for inspecting the `GenericModelOutput` buffer, generated by the `GenericModelOutput` annotator. The `parse_generic_model_output_data` utility function from `isaacsim.sensors.experimental.rtx` provides a convenient way to parse annotator output.

For more information on the `GenericModelOutput` buffer, see [the API documentation.](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/docs/source/generic_model_output/generic_model_output.html).

Run the standalone examples from your Isaac Sim installation directory to read the `GenericModelOutput` buffer.

**Linux**

```bash
# Lidar GMO inspection
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/inspect_lidar_gmo.py --aux-data-level FULL

# Radar GMO inspection
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/inspect_radar_gmo.py
```

**Windows PowerShell**

```powershell
# Lidar GMO inspection
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\inspect_lidar_gmo.py --aux-data-level FULL --vulkan

# Radar GMO inspection
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\inspect_radar_gmo.py --vulkan
```

### Semantic Segmentation with RTX Sensor using Object IDs

The `GenericModelOutput` struct includes an `objId` field containing per-return object identifiers.

The data is provided as a `numpy` array of `dtype` `np.uint8`, and is only populated if `--/rtx-transient/stableIds/enabled=true` is set. This data is meant to be interpreted as a sequence of 128-bit unsigned integers (effectively `stride` 16), which are stable, unique IDs corresponding to unique prim paths in the scene. In other words, the `i`-th 128-bit unsigned integer in the array corresponds to prim generating the `i`-th return from the sensor. This can be used for semantic segmentation of the scene, by mapping the object IDs to prim paths and then retrieving semantic labels from the prims.

The `isaacsim.sensors.experimental.rtx` extension provides two utility functions for resolving object IDs as prim paths.

`parse_stable_id_map_data` resolves the output of the `StableIdMap` AOV (which can be generated from an `OmniLidar` or `OmniRadar` prim) as a Python `dict` mapping stable IDs to prim paths.

`parse_generic_model_output_data` provides access to the `objId` field in the `GenericModelOutput` buffer, which contains 128-bit object IDs.

Refer to `standalone_examples/api/isaacsim.sensors.experimental.rtx/resolve_lidar_object_ids.py` for an example of using these functions to resolve object IDs as prim paths.

**Note**

**Not every returned object ID has a map entry.**

The renderer constructs each 128-bit object ID by combining a per-instance base stable ID with an *upper index* placed in the high 32 bits — the submesh index for mesh geometry, and the per-triangle primitive index for procedural geometry. `StableIdMap` registers per-instance entries (only for instances with a USD prim path) plus per-`GeomSubset` entries when an instance has more than one subset, but it does **not** register per-primitive entries.

As a result, hits on procedural geometry, on submeshes that weren’t expanded into the map, or on renderer-internal instances without a prim path will return object IDs with no map entry. Direct `map[id]` lookups on those IDs raise `KeyError`. Use `map.get(id, "<unknown>")` (as the bundled example does) to handle missing IDs gracefully.

## Deprecated Annotators

Deprecated since version 6.0: The following annotators ship with the deprecated `isaacsim.sensors.rtx` extension and will be removed in a future release: `IsaacCreateRTXLidarScanBuffer`, `IsaacComputeRTXLidarFlatScan`, and `IsaacExtractRTXSensorPointCloudNoAccumulator`.

Use `IsaacExtractRTXSensorPointCloud` from the still-active `isaacsim.sensors.rtx.nodes` extension instead. Most users should consume it indirectly through `LidarSensor` / `RadarSensor` from `isaacsim.sensors.experimental.rtx`, which attach this annotator under the hood. See [RTX Sensors](Release_Notes.md) for the broader migration story.

### IsaacCreateRTXLidarScanBuffer *(deprecated)*

The `IsaacCreateRTXLidarScanBuffer` Annotator accumulates frames of data from an `OmniLidar` prim into a single scan, and provides the accumulated scan data as outputs. It is associated with the [IsaacCreateRTXLidarScanBuffer](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/deprecated/isaacsim.sensors.rtx/docs/ogn/OgnIsaacCreateRTXLidarScanBuffer.html) node.

**Warning**

The `IsaacCreateRTXLidarScanBuffer` Annotator only works with `OmniLidar` prims (RTX Lidar). It does not work with `OmniRadar` prims (RTX Radar).

By default the node outputs a 3D Cartesian point cloud, and can optionally output the following data if the user sets the corresponding input flag to `True` when initializing the Annotator.

If creating the Annotator directly using the Replicator API, this can be done as follows:

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import omni.replicator.core as rep

annotator = rep.AnnotatorRegistry.get_annotator("IsaacCreateRTXLidarScanBuffer")
# Initialize the Annotator with the desired outputs.
# Note: This must be done before attaching the Annotator to a render product.
annotator.initialize(outputTimestamp=True, outputMaterialId=True)
```

The node outputs data as pointers to buffers and the table below specifies the data type of each buffer, as well as any attributes to set on the `OmniLidar` prim or carb settings that are required for the desired output(s). If the user does not set the required attributes or carb settings, the annotator will print a warning and will not output the desired data.

| Output | Type | Description | Notes |
| --- | --- | --- | --- |
| `data` | `float3` | 3D Cartesian point cloud. | Always provided. |
| `azimuth` | `float` | Azimuth of each return, in degrees. | Provided if `outputAzimuth` is set to `true`. |
| `elevation` | `float` | Elevation of each return, in degrees. | Provided if `outputElevation` is set to `true`. |
| `distance` | `float` | Range of each return, in world units (by default, meters). | Provided if `outputDistance` is set to `true`. |
| `intensity` | `float` | Intensity of each return, normalized as described [here](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.lidar/latest/lidar_extension.html#intensity-defining-attributes). | Provided if `outputIntensity` is set to `true`. |
| `timestamp` | `uint64` | Timestamp of each return, in nanoseconds since the start of the simulation. | Provided if `outputTimestamp` is set to `true`. |
| `emitterId` | `uint32` | ID of the emitter that emitted the return. | Provided if `outputEmitterId` is set to `true`, and the OmniLidar’s `aux_output_level` is `BASIC` (or higher). |
| `channelId` | `uint32` | ID of the channel the return was generated on. | Provided if `outputChannelId` is set to `true`, and the OmniLidar’s `aux_output_level` is `BASIC` (or higher). |
| `materialId` | `uint32` | ID of the material of the object that generated the return. | Provided if `outputMaterialId` is set to `true`, and the OmniLidar’s `aux_output_level` is `EXTRA` (or higher). Refer to [RTX Sensor Non-Visual Materials](Sensors.md) for more details on how material IDs are computed. |
| `tickId` | `uint32` | ID of the tick the return was generated on. | Provided if `outputTickId` is set to `true`, and the OmniLidar’s `aux_output_level` is `BASIC` (or higher). |
| `hitNormal` | `float3` | Normal to the surface of the object that generated the return. | Provided if `outputHitNormal` is set to `true`, the OmniLidar’s `aux_output_level` is `FULL`, and `--/app/sensors/nv/lidar/publishNormals=true` is set. |
| `velocity` | `float3` | Velocity of the object that generated the return. | Provided if `outputVelocity` is set to `true`, and the OmniLidar’s `aux_output_level` is `FULL`. |
| `objectId` | `uint8` | ID of the object that generated the return. | Provided if `outputObjectId` is set to `true`, the OmniLidar’s `aux_output_level` is `EXTRA` (or higher), and `--/rtx-transient/stableIds/enabled=true` is set. Object ID is a stable, unique 128-bit unsigned integer mapping to the prim path of the object that generated the corresponding return. See [Semantic Segmentation with RTX Sensor using Object IDs](Sensors.md) for more details. |
| `echoId` | `uint8` | Indicates which echo the return represents in a multi-echo Lidar configuration. | Provided if `outputEchoId` is set to `true`, and the OmniLidar’s `aux_output_level` is `BASIC` (or higher). |
| `tickState` | `uint8` | Indicates the state of the tick the return was generated on. | Provided if `outputTickState` is set to `true`, and the OmniLidar’s `aux_output_level` is `BASIC` (or higher). |

**Note**

`aux_output_level` is a constructor parameter on `isaacsim.sensors.experimental.rtx.Lidar` that authors `_replicator:rendervar:GenericModelOutput:channels` on the prim. See [Auxiliary Output Level and the GenericModelOutput RenderVar](Sensors.md) for the attribute-flow explanation and how to set the channels attribute via the UI.

**Warning**

`echoId` is always `0` in Isaac Sim 6.0 and 6.1, for every Lidar profile. A fix is planned for a later release. See [Known issue: RTX Lidar echoId is always zero](Sensors.md).

**Warning**

Enabling nonzero `normal` output by setting `--/app/sensors/nv/lidar/publishNormals=true` will increase VRAM usage and might negatively impact performance.

### IsaacComputeRTXLidarFlatScan *(deprecated)*

The `IsaacComputeRTXLidarFlatScan` Annotator extracts depth and azimuth data from an accumulated 2D RTX Lidar scan. It is associated with the [IsaacComputeRTXLidarFlatScan](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/deprecated/isaacsim.sensors.rtx/docs/ogn/OgnIsaacComputeRTXLidarFlatScan.html) node.

**Warning**

The `IsaacComputeRTXLidarFlatScan` Annotator only works with `OmniLidar` prims (RTX Lidar) configured as 2D lidars, defined as having emitters only at elevation angle zero (0). It does not work with `OmniRadar` prims (RTX Radar) or 3D Lidars.

### IsaacExtractRTXSensorPointCloudNoAccumulator *(deprecated)*

Per-frame point cloud extraction from the `GenericModelOutput` buffer. Works with `OmniLidar` and `OmniRadar` prims. Replaced by `IsaacExtractRTXSensorPointCloud` from `isaacsim.sensors.rtx.nodes`.

---

<!-- page: sensors/isaacsim_sensors_rtx_materials | RTX Sensor Non-Visual Materials -->

# RTX Sensor Non-Visual Materials

Tool Reference

The `omni.sensors.nv.materials` extension, documented [here](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.materials/latest/materials_extension.html), provides support for rendering materials, which are visible in non-visual spectra for RTX sensors. These materials are referred to as “non-visual materials”.

As described in the extension documentation, non-visual materials are rendered using USD attributes, and can be specified in the USD file. Isaac Sim includes the `isaacsim.core.experimental.materials.NonVisualMaterial` class to simplify setting these attributes on `Material` prims. The renderer will compute a material ID for each non-visual material, based on the combination of provided attributes. This material ID is provided by the `GenericModelOutput` AOV, and is exposed by multiple Annotators. Refer to [RTX Sensor Annotators](Sensors.md) for more details.

## Specifying Non-Visual Material Attributes

Non-visual material attributes are authored following the [SimReady non-visual materials specification](https://nvidia.github.io/simready-foundation/latest/rules_and_reqs/nonvisual_sensors/nonvisual_materials/capability-nonvisual_materials.html), which defines the `omni:simready:nonvisual:base` (`token`), `omni:simready:nonvisual:coating` (`token`), and `omni:simready:nonvisual:attributes` (`token[]`) attributes. The complete set of valid values is listed in the [SimReady non-visual sensor attributes table](https://nvidia.github.io/simready-foundation/latest/rules_and_reqs/nonvisual_sensors/nonvisual_materials/nonvisual_attributes_table.html).

For additional details on how these attributes are rendered, refer to the [Omniverse Kit documentation](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.materials/latest/materials_extension.html#supported-materials-coatings-and-attributes).

### User Interface

Attributes may be added to materials from the UI by right-clicking the material in the **Stage** window, then selecting **Add** > **Attribute**. This will open a new window like the one below, enabling you to specify custom non-visual attributes.

After adding the new attribute, it will appear in the material’s properties, at which point it can be populated:

### Python

The `isaacsim.core.experimental.materials.NonVisualMaterial` class provides a Python API to simplify setting non-visual material attributes on `Material` prims. The following standalone example demonstrates how to use this API, and how non-visual material selection affects RTX Lidar return intensities. Examine the source code to learn more.

Run the example from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.sensors.experimental.rtx/apply_nonvisual_materials.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.sensors.experimental.rtx\apply_nonvisual_materials.py
```

After running this example, verify that you receive the following:

Observe each cube is colored differently in the visual spectrum. Select the `Non-Visual Material ID` Debug View in the viewport by selecting **RTX - Real-Time** > **Debug View** > **Non-Visual Material ID**. The following image shows the menu selection:

After selecting the Debug View, verify that you receive the following:

The `Non-Visual Material ID` Debug View colors each prim by its `omni:simready:nonvisual:base` attribute, which can be used to identify the material in the scene.

## Mapping Visual Materials to RTX Sensor Non-Visual Materials (Removed)

Deprecated since version 5.1: Mapping visual materials to RTX Sensor non-visual materials via a CSV specification (the `RtxSensorMaterialMap.csv` workflow paired with the `rtx.materialDb.rtSensorNameToIdMap` and `rtx.materialDb.rtSensorMaterialLogs` carb settings) is no longer supported — those settings and the CSV file are now ignored. Specify non-visual materials via USD attributes instead — see [Specifying Non-Visual Material Attributes](Sensors.md) above.

---

<!-- page: sensors/isaacsim_sensors_multitick_rendering | Multi-Tick Rendering -->

# Multi-Tick Rendering

Tool Reference

Multi-tick rendering decouples each sensor’s render rate from the main simulation frame rate. Instead of rendering every sensor every frame, each sensor ticks independently at its own configurable rate. This significantly improves performance in scenes with many sensors by avoiding redundant rendering work.

Multi-tick rendering is **enabled by default** in Isaac Sim 6.0 and later.

On this page

- [Overview](Sensors.md)
  - [Performance Benefits](Sensors.md)
- [Configuring Per-Sensor Tick Rates](Sensors.md)
  - [Using the Isaac Sim Extension API](Sensors.md)
  - [Using OmniGraph](Sensors.md)
  - [Tiled cameras tick as one sensor](Sensors.md)
  - [OmniLidar Tick Rate Must Equal `scanRateBaseHz`](Sensors.md)
- [Architecture: Timeline, Physics, and the Renderer](Sensors.md)
  - [The three clocks](Sensors.md)
  - [Per-frame ordering](Sensors.md)
  - [Behavior depends on the ratio of `physics_dt` to `loop_dt`](Sensors.md)
  - [When `useFixedTimeStepping=true` (the full Isaac Sim GUI default)](Sensors.md)
  - [Practical implications](Sensors.md)
- [Settings Reference](Sensors.md)
- [Migration from Previous Releases](Sensors.md)
  - [General changes](Sensors.md)
  - [frameSkipCount Deprecation](Sensors.md)
  - [Multi-tick scheduling migration](Sensors.md)
- [Known Issues](Sensors.md)
  - [RTX Radar autotriggers in 6.0 GA](Sensors.md)
  - [OmniLidar partial-scan fallback](Sensors.md)

## [Overview](Sensors.md)

Before Isaac Sim-6.0, every camera and RTX sensor rendered at the simulation frame rate. With multi-tick rendering enabled, the renderer maintains independent tick counters for each sensor and only renders a sensor when its tick interval has elapsed.

The `omni:sensor:tickRate` attribute on each sensor prim controls the render frequency in Hz. A value of `0` (the default) puts the sensor in *autotrigger* mode, where it renders every frame, as if multi-tick rendering was disabled.

### [Performance Benefits](Sensors.md)

- **Reduced GPU load**: Sensors that do not need to update every frame skip rendering entirely, freeing GPU resources for other sensors or simulation work.
- **Independent rates**: A stereoscopic depth camera running at 60 Hz no longer forces a 30 Hz RGB camera to also render at the same rate.
- **Better scaling**: Scenes with many sensors (for example multi-robot fleets) see proportionally larger improvements because each sensor only consumes GPU time when it actually ticks.

## [Configuring Per-Sensor Tick Rates](Sensors.md)

Sensor tick rates are controlled by the `omni::sensor::tickRate` attribute in the `OmniSensorAPI` USD schema, which is applied to Camera and OmniLidar prims. The shipped USD assets in Isaac Sim 6.0 already have this schema applied with appropriate default tick rates.

**Note**

The `OmniSensorAPI` schema is also applied to `OmniRadar` prims, but in Isaac Sim 6.0 GA the RTX Radar renderer ignores `omni:sensor:tickRate` and always autotriggers. See [RTX Radar autotriggers in 6.0 GA](Sensors.md).

### [Using the Isaac Sim Extension API](Sensors.md)

The `isaacsim.sensors.experimental.rtx` extension provides Python APIs for authoring sensor prims and configuring their tick rates. For example, to author an OmniLidar prim at `/World/Lidar` with a tick rate of 10 Hz:

```python
from isaacsim.sensors.experimental.rtx import Lidar

# Render the Lidar at 10 Hz independently of the simulation frame rate.
lidar = Lidar(path="/World/Lidar", tick_rate=10.0)
```

For cameras:

```python
from isaacsim.sensors.experimental.rtx import RtxCamera

# Render the Camera at 30 Hz independently of the simulation frame rate.
camera = RtxCamera(path="/World/Camera", tick_rate=30.0)
```

### [Using OmniGraph](Sensors.md)

When using the ROS2, UCX, or HSB helper OmniGraph nodes, the sensor tick rate is read from the `omni:sensor:tickRate` attribute on the sensor prim. No additional node configuration is needed.

For a worked ROS2 example that scales sensor and graph publish rates with simulation frame rate, see [ROS 2 Setting Publish Rates](ROS_2.md).

### [Tiled cameras tick as one sensor](Sensors.md)

The per-sensor tick scheduler operates on render products, not on individual camera prims. `TiledCameraSensor` packs every camera in the batch into a single tiled render product, so the batch is scheduled as one sensor: all tiles render together at the shared rate, and no tile can be throttled relative to the others.

Set the same `omni:sensor:tickRate` on every camera in a tiled batch, or pass `tick_rate` to the `TiledCameraSensor` constructor to apply one rate to all of them. To render cameras at genuinely different rates, place them in separate sensors so each gets its own render product.

**Warning**

When the batched cameras disagree on `omni:sensor:tickRate`, the **first** camera in the batch sets the rate for the whole render product and the remaining values are ignored. The resulting rate is therefore neither the slowest nor the fastest requested rate — it depends on the resolved camera order. For example, a batch authored as `["/World/cam_0", "/World/cam_1"]` with tick rates `5` and `20` Hz renders at 5 Hz, while the same pair authored as `20` and `5` Hz renders at 20 Hz. `TiledCameraSensor` logs a warning when it detects this.

### [OmniLidar Tick Rate Must Equal `scanRateBaseHz`](Sensors.md)

**Warning**

For `OmniLidar` prims, `omni:sensor:tickRate` **must** be set equal to `omni:sensor:Core:scanRateBaseHz` for scan accumulation and multi-tick rendering to behave correctly.

If the two values differ, the Lidar model falls back to producing **partial scans every frame** instead of accumulating to a full rotation (rotary Lidars) or full azimuth sweep (solid-state Lidars). Downstream pipelines that assume a full scan per tick - including `ROS2 RTX Lidar Helper` `laser_scan` publishers, `IsaacComputeRTXLidarFlatScan`, and any consumer of accumulated `GenericModelOutput` data - silently see truncated output. The renderer does not log an error in this case.

For example, the shipped `Example_Rotary` Lidar config has `scanRateBaseHz = 10`, so the sensor must tick at 10 Hz:

```python
from isaacsim.sensors.experimental.rtx import Lidar

# Render at 10 Hz regardless of simulation frame rate.
lidar = Lidar.create("/World/Lidar", config="Example_Rotary", tick_rate=10.0)
```

The same constraint applies to `Example_Solid_State` and to vendor configs in [RTX Lidar Sensors](Isaac_Sim_Assets.md). When wrapping an existing `OmniLidar` prim, read `omni:sensor:Core:scanRateBaseHz` from the prim and pass that value as `tick_rate`.

## [Architecture: Timeline, Physics, and the Renderer](Sensors.md)

With multi-tick rendering enabled, three clocks advance independently per `omni.kit.app` update. This section explains what each clock is, how each one advances, and how they interact. Code that mixes `omni.timeline` time with physics or sensor time can produce inconsistent timestamps in some configurations, so these relationships matter when configuring deterministic simulations or interpreting sensor output.

### [The three clocks](Sensors.md)

| Clock | Source of advance | Controlled by | Read by |
| --- | --- | --- | --- |
| Run-loop / `omni.timeline` time | Wall-clock dt per app update, or a fixed manual dt when set | `RenderingManager.set_dt(...)` (manual mode), `/app/runLoops/main/rateLimitFrequency` | Timeline UI, `timeCodesPerSecond`, stage update scheduling |
| Physics simulation time | Recomputed on every physics step as `stepCount / stepsPerSecond` | `PhysicsScene.set_dt(...)` or `SimulationManager.setup_simulation(dt=...)` | `SimulationManager.get_simulation_time()`, `IsaacReadSimulationTime`, ROS 2 / UCX / HSB timestamps |
| Renderer simulation time | Mirror of physics time, written to the Fabric prim `/ExternalSimulationTime.omni:time` after each physics step | Driven by `isaacsim.core.simulation_manager`; seeded by `RenderingManager` when the simulation manager is absent | The multi-tick renderer’s per-sensor tick scheduler at `eHydraRendering` |

The renderer no longer reads `omni.timeline` to obtain the current simulation time; it reads the `omni:time` attribute on the `/ExternalSimulationTime` prim from Fabric. Physics writes that attribute on every `onPhysicsStep` callback at stage-update order `-10`, so the latest value is available to Hydra at order `30` within the same app update.

### [Per-frame ordering](Sensors.md)

For one `App.update()` with the timeline playing:

1. The run loop computes `loop_dt` (manual or wall-clock) and `omni.timeline` advances by `loop_dt`.
2. The physics stage-update phase runs `N >= 0` substeps of `physics_dt` to catch the loop time. Each substep recomputes the physics simulation time and writes it to `/ExternalSimulationTime`.
3. Hydra reads `/ExternalSimulationTime` once. The per-sensor tick scheduler compares that value to each sensor’s last-rendered time and its `omni:sensor:tickRate` to decide which sensors render this frame.
4. OmniGraph nodes such as `IsaacReadSimulationTime` read the same simulation time, either directly or, when given a reference frame `RationalTime`, via interpolation from the `TimeSampleStorage` ring buffer maintained by `isaacsim.core.simulation_manager`.

### [Behavior depends on the ratio of `physics_dt` to `loop_dt`](Sensors.md)

| Configuration | Physics steps per app update | End-of-frame `/ExternalSimulationTime` | Timeline vs physics time | Per-sensor ticking |
| --- | --- | --- | --- | --- |
| `physics_dt == loop_dt` | 1 | Equal to loop time | Equal each frame | As scheduled |
| `physics_dt < loop_dt` | `N >= 1` | Equal to loop time within one substep | Equal each frame | As scheduled |
| `physics_dt > loop_dt` | `0` or `1` | Lags loop time by up to one `physics_dt` | Drifts within a physics step, resyncs when physics advances | Only on frames where `/ExternalSimulationTime` advanced |

In the `physics_dt <= loop_dt` cases, multiple physics substeps in the same frame all write to `/ExternalSimulationTime`, but only the last value is what the renderer reads. `TimeSampleStorage` collapses these writes to a single sample per frame, keyed by the frame’s `RationalTime`, holding the cumulative physics time.

In the `physics_dt > loop_dt` case, frames where no physics step runs leave `/ExternalSimulationTime` unchanged. The render pipeline still runs every app update, but per-sensor tick counters do not advance and no sensor produces a new output on those frames. When physics finally steps, the prim jumps forward by `physics_dt` and due sensors render on that frame.

### [When `useFixedTimeStepping=true` (the full Isaac Sim GUI default)](Sensors.md)

The table above describes the substep-to-catch-up behavior that applies when `/app/player/useFixedTimeStepping` is **false** (the default in standalone Python). The full Isaac Sim GUI app sets this carb setting to **true** in `source/apps/isaacsim.exp.full.kit`. With it true, the timeline ignores the run-loop’s measured `dt` and forces `dt = 1 / timeCodesPerSecond` per accepted update inside `Timeline::update()`. Sensor and timeline time then advance at:

```text
sim_advance_per_wall_sec  =  (1 / timeCodesPerSecond)  *  loop_hz_wall
```

Consequences:

- If `loop_hz_wall == timeCodesPerSecond` (the default 60 Hz on both), `sim/wall = 1.0` and the system runs in real time. This is what `isaacsim.core.rendering_manager.RenderingManager.set_dt()` configures when called alone - it aligns `rateLimitFrequency`, `targetFramerate`, and `timeCodesPerSecond` to the same value.
- If `loop_hz_wall < timeCodesPerSecond` (e.g. the loop is rate-limited below the timeline’s per-tick rate), the simulation runs in **slow motion** at ratio `loop_hz_wall / timeCodesPerSecond`. RTX sensors gated by `/ExternalSimulationTime` publish proportionally slower; OnPlaybackTick-driven publishers (`/clock`, OmniGraph ticks) still fire at `loop_hz_wall`. This is the trap when users only set `/app/runLoops/main/rateLimitFrequency` without updating `timeCodesPerSecond`: physics step time and wall clock decouple in a non-obvious way.
- If `loop_hz_wall > timeCodesPerSecond`, the behavior depends on `/app/player/useFastMode` (also exposed as `timeline.set_play_every_frame(...)`):
  - **``useFastMode = false`` (the default)**: the timeline subsamples (advances time on every Nth run-loop tick where `N = ceil(targetFramerate / timeCodesPerSecond)`) so the timeline stays at its configured rate while the run loop ticks faster. This is used to drive higher render-product / OnPlaybackTick rates without speeding up sim time.
  - **``useFastMode = true``** (set when, for example, `timeline.set_play_every_frame(True)` is called - some Replicator examples and benchmarks do this): the subsample gate is bypassed. Every run-loop tick advances the timeline by `1 / timeCodesPerSecond`, so sim time runs **faster than wall time** (fast-forward) at ratio `loop_hz_wall / timeCodesPerSecond`. This is the intended behavior for offline data generation where you want to ingest as much simulated time as possible per wall second, but it breaks any code that assumes sim time tracks wall time.

The reference example in [Setting the Simulation Rate](ROS_2.md) uses `isaacsim.core.simulation_manager.SimulationManager.setup_simulation()` plus `isaacsim.core.rendering_manager.RenderingManager.set_dt()` to keep all three clocks coherent - avoiding all of the above modes by construction. It leaves `useFastMode` at its default of `false`.

### [Practical implications](Sensors.md)

- Always read simulation time through `SimulationManager.get_simulation_time()`, `IsaacReadSimulationTime`, or the per-frame `getSimulationTimeAtTime(rtime)` lookup. These return the physics-driven value that the renderer also sees, so sensor stamps, TF stamps, and downstream consumers stay consistent.
- Do not use `omni.timeline` current time as a sensor or message timestamp. In the `physics_dt > loop_dt` configuration the two clocks drift each frame and only resync on physics steps, producing inconsistent stamps.
- To keep physics, the renderer, and downstream pipelines all advancing once per frame, set `physics_dt == loop_dt` via `SimulationManager.setup_simulation(dt=1.0 / hz)` and `RenderingManager.set_dt(1.0 / hz)`. The `isaacsim.exp.base.zero_delay.kit` experience configures this and is the reference setup for deterministic single-frame TF / image pairing.

## [Settings Reference](Sensors.md)

The settings, APIs, and USD attributes below configure multi-tick rendering, per-sensor tick rates, and the underlying loop / physics clocks discussed in [Architecture: Timeline, Physics, and the Renderer](Sensors.md).

| Setting / API / Attribute | Kind | Default | Effect |
| --- | --- | --- | --- |
| `/rtx/hydra/supportMultiTickRate` | carb setting | `true` | Enables multi-tick rendering. Read once at startup; changing it at runtime is not supported. When `false`, the renderer reverts to per-frame rendering and does not consult `/ExternalSimulationTime`. |
| `/rtx/rendering/perSensorTickTlas` | carb setting | `true` | Builds a per-sensor Top-Level Acceleration Structure (TLAS) on each sensor tick instead of once per frame. |
| `/app/player/playSimulations` | carb setting | `true` | When `false`, `App.update()` does not step physics, so `/ExternalSimulationTime` is frozen even though `omni.timeline` may continue to advance. `RenderingManager.render()` toggles this around its update to render without ticking the simulation clock. |
| `RenderingManager.set_dt(dt)` | Python API | n/a | Sets `loop_dt`. Switches the Isaac loop runner to manual mode, sets `/app/runLoops/main/rateLimitFrequency`, and updates `omni.timeline.set_target_framerate` and the stage’s `timeCodesPerSecond`. |
| `PhysicsScene.set_dt(dt)` / `SimulationManager.setup_simulation(dt=...)` | Python API | 1/60 s | Sets `physics_dt` on the physics scene. The physics engine uses an internal accumulator to decide how many substeps to take each app update. |
| `RenderingManager.render()` | Python API | n/a | Render the stage without stepping physics. Temporarily sets `/app/player/playSimulations=false` for one app update. |
| `omni:sensor:tickRate` (Hz) | USD attribute | `0` (autotrigger) | Per-sensor render rate. Compared against `/ExternalSimulationTime` by the per-sensor tick scheduler. Applied to `Camera` and `OmniLidar` prims; ignored on `OmniRadar` in 6.0 GA (see [RTX Radar autotriggers in 6.0 GA](Sensors.md)). |
| `omni:sensor:Core:scanRateBaseHz` (Hz) | USD attribute | Config-dependent (for example `10` for `Example_Rotary`) | OmniLidar scan rate. Must equal `omni:sensor:tickRate` - see [OmniLidar Tick Rate Must Equal scanRateBaseHz](Sensors.md). |
| `omni:sensor:Core:accumulateOutputs` | USD attribute | `true` | OmniLidar scan accumulation. When `true`, full scans accumulate over multiple frames; when `false`, the GMO carries the per-frame partial scan. |

The `/rtx/hydra/supportMultiTickRate` and `/rtx/rendering/perSensorTickTlas` settings are configured in `isaacsim.exp.base.kit` and are also passed as standard test arguments to all extension tests.

**Note**

To reproduce the Isaac Sim 5.x render-every-frame behavior in 6.0 (for example to debug a regression), launch with `--/rtx/hydra/supportMultiTickRate=false`. Most other code paths in 6.0 assume the global default and have not been validated with the setting disabled.

Set `/rtx/hydra/supportMultiTickRate` only at startup, through the `.kit` file, a `--/rtx/hydra/supportMultiTickRate=<value>` command-line argument, or `SimulationApp` `extra_args`. Changing it at runtime with `carb.settings` is not supported: Replicator capture can time out with `renderer failed to advance to the scheduled frame` and return empty data.

## [Migration from Previous Releases](Sensors.md)

If you are upgrading from a release where multi-tick rendering was not enabled by default, the following changes may affect your workflow.

### [General changes](Sensors.md)

1. **Update Camera and OmniSensor prims to work with multi-tick rendering.** Apply the `OmniSensorAPI` schema to `Camera` prims. This schema is already applied by default to `OmniLidar`/`OmniRadar` prims. Set the `omni:sensor:tickRate` attribute to control render frequency. Multi-tick rendering is transparent when sensors use the default `omni:sensor:tickRate` of `0` (autotrigger), which renders every frame.

2. **USD assets updated.** Shipped sensor assets now have the `OmniSensorAPI` schema applied. If you have custom USD assets with `Camera` or `OmniLidar`/`OmniRadar` prims, apply the `OmniSensorAPI` schema and set `omni:sensor:tickRate` to control render frequency.

3. **frameSkipCount is deprecated.** Replace usage of `frameSkipCount` on ROS2/UCX/HSB helper nodes with `omni:sensor:tickRate` on the sensor prim. See [frameSkipCount Deprecation](Sensors.md) below.

4. **RTX Lidar accumulation moved to a USD attribute.** Lidar scan accumulation is now controlled by the `omni:sensor:Core:accumulateOutputs` attribute on the `OmniLidar` prim. The deprecated `isaacsim.sensors.rtx` extension’s `IsaacExtractRTXSensorPointCloudNoAccumulator` annotator and its `IsaacCreateRTXLidarScanBuffer` and `IsaacComputeRTXLidarFlatScan` nodes have been updated to read this attribute. The newer `IsaacExtractRTXSensorPointCloud` annotator and OmniGraph node live in `isaacsim.sensors.rtx.nodes` and assume the GMO buffer already contains either a full scan or a per-frame partial scan based on `accumulateOutputs`.

5. **Replace single-render-product waits with full app updates.** The `omni.syntheticdata.sensors.next_render_simulation_async` helper (and any other helper that targets a single render product) does not advance per-sensor tick counters correctly under multi-tick rendering. Use `isaacsim.core.experimental.utils.app.update_app_async` instead, which performs full application update steps and ensures all sensor ticks are processed.

   *Before:*

   ```python
   import omni.syntheticdata
   
   # Example values for an attached render product and a per-product wait count.
   render_product_path = "/Render/RenderProduct_Replicator"
   N = 1
   
   # Deprecated: does not advance per-sensor tick counters under multi-tick rendering.
   await omni.syntheticdata.sensors.next_render_simulation_async([render_product_path], N)
   ```

   *After:*

   ```python
   import isaacsim.core.experimental.utils.app as app_utils
   
   # Number of full application update steps to perform.
   N = 1
   
   await app_utils.update_app_async(steps=N)
   ```

### [frameSkipCount Deprecation](Sensors.md)

In previous releases, publish rates for the ROS2 and UCX helper nodes were controlled by the `frameSkipCount` input on each helper node. This parameter is now **deprecated**.

With multi-tick rendering enabled globally, the correct way to control how often a sensor publishes data is to set `omni:sensor:tickRate` on the sensor prim itself. This is more efficient because the sensor does not render at all during skipped ticks, rather than rendering and discarding the output.

The `frameSkipCount` parameter still works for backward compatibility, but a deprecation warning is logged when a non-zero value is used. It will be removed in a future release.

The deprecation applies to every helper node that previously exposed `frameSkipCount`:

- `ROS2 Camera Helper` (`isaacsim.ros2.bridge.ROS2CameraHelper`)
- `ROS2 Camera Info Helper` (`isaacsim.ros2.bridge.ROS2CameraInfoHelper`)
- `ROS2 RTX Lidar Helper` (`isaacsim.ros2.bridge.ROS2RtxLidarHelper`)
- `UCX Camera Helper` (`isaacsim.ucx.bridge.UCXCameraHelper`)

The newer `ROS2 RTX Radar Helper` (`isaacsim.ros2.bridge.ROS2RtxRadarHelper`) was introduced after this deprecation and does not expose `frameSkipCount` at all.

### [Multi-tick scheduling migration](Sensors.md)

The table below lists 5.x rate-control inputs and the recommended 6.0 replacement for each sensor type. For the broader extension API migration (Kit-command-based sensor creation, class renames, annotator attach styles, GMO-helper changes), see [RTX Sensors](Release_Notes.md). For the deprecated `isaacsim.sensors.camera` extension, see [Camera Sensors](Release_Notes.md). For `auxOutputType` -> `GenericModelOutput` channels, see [Auxiliary Output Level and the GenericModelOutput RenderVar](Sensors.md).

| Sensor type | 5.x input | 6.0 replacement | Notes |
| --- | --- | --- | --- |
| RTX Lidar | `frameSkipCount` on `ROS2 RTX Lidar Helper` | `omni:sensor:tickRate` on the `OmniLidar` prim | Must equal `omni:sensor:Core:scanRateBaseHz`. See [OmniLidar Tick Rate Must Equal scanRateBaseHz](Sensors.md). |
| RTX Lidar | `fullScan` input on `ROS2 RTX Lidar Helper` | `omni:sensor:Core:accumulateOutputs` on the `OmniLidar` prim | Helper input is now ignored and logs a deprecation warning when set to `False`. |
| Camera (ROS 2) | `frameSkipCount` on `ROS2 Camera Helper` / `ROS2 Camera Info Helper` | `omni:sensor:tickRate` on the `Camera` prim | Camera prim must have `OmniSensorAPI` applied. `RtxCamera` applies it automatically. |
| Camera (UCX) | `frameSkipCount` on `UCX Camera Helper` | `omni:sensor:tickRate` on the `Camera` prim | Helper still accepts `frameSkipCount` and logs a deprecation warning. |

RTX Radar is intentionally omitted: `omni:sensor:tickRate` is ignored on `OmniRadar` in 6.0 GA (see [RTX Radar autotriggers in 6.0 GA](Sensors.md)). Gate Radar publish rates downstream instead.

## [Known Issues](Sensors.md)

### [RTX Radar autotriggers in 6.0 GA](Sensors.md)

In Isaac Sim 6.0 GA, the RTX Radar renderer ignores `omni:sensor:tickRate` on `OmniRadar` prims and renders every simulation frame. Setting `tick_rate` on `isaacsim.sensors.experimental.rtx.Radar` has no effect on the actual render cadence; the attribute is still authored on the prim, but the multi-tick scheduler skips Radar prims. This is expected to be corrected in a future release.

The autotrigger limitation does not affect `OmniLidar` or `Camera` prims.

### [OmniLidar partial-scan fallback](Sensors.md)

If `omni:sensor:tickRate` is not equal to `omni:sensor:Core:scanRateBaseHz` on an `OmniLidar` prim, the sensor falls back to emitting partial scans every frame. See [OmniLidar Tick Rate Must Equal scanRateBaseHz](Sensors.md) for details and the recommended remediation.

---

<!-- page: sensors/isaacsim_sensors_rtx_custom | Creating Custom RTX Sensor Profiles -->

# Creating Custom RTX Sensor Profiles

Tool Reference

**Note**

This section is under development. Additional content will be added in a future update.

This page covers how to create custom RTX sensor configurations by setting attributes on `OmniLidar` and `OmniRadar` prims.

## Getting Started

When creating custom RTX sensor profiles, it is recommended to start with an existing Lidar or Radar configuration shipped with Isaac Sim as a reference:

- [RTX Lidar Asset Library](Isaac_Sim_Assets.md) - Pre-configured Lidar sensors from various vendors
- [RTX Radar Sensor](Sensors.md) - RTX Radar documentation and examples

You can load an existing configuration, inspect its USD attributes in the *Property* panel, and modify them to suit your needs.

## Setting Lidar Attributes

RTX Lidar sensors are configured via USD attributes on `OmniLidar` prims using the `OmniSensorGenericLidarCoreAPI` schema.

Key configuration areas include:

- **Output configuration**: Setting coordinate systems, motion compensation, and auxiliary data detail levels
- **Scanning principle**: Configuring rotary vs. solid-state scanning
- **Firing pattern**: Defining scan rate, emitter patterns, and number of returns
- **Field of view**: Constraining azimuth and elevation ranges
- **Intensity modeling**: Configuring beam properties, detector sensitivity, and atmospheric effects

For complete documentation on all Lidar attributes and their values, see [Setting Lidar Attributes](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.lidar/latest/lidar_extension.html#setting-lidar-attributes) in the Omniverse Lidar Extension documentation.

## Setting Radar Attributes

RTX Radar sensors are configured via USD attributes on `OmniRadar` prims using the `OmniSensorGenericRadarWpmDmatAPI` schema.

For complete documentation on all Radar attributes and their values, see [Setting Radar Attributes](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.radar/latest/radar_extension.html#setting-radar-attributes) in the Omniverse Radar Extension documentation.

## Schema Reference

For the full USD schema definitions, refer to:

- [OmniSensorGenericLidarCoreAPI Schema](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.omni_sensors/107.3.1/omni_sensors_schema.html#omnisensorgenericlidarcoreapi)
- [OmniSensorGenericLidarCoreEmitterStateAPI Schema](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.omni_sensors/107.3.1/omni_sensors_schema.html#omnisensorgenericlidarcoreemitterstateapi)
- [OmniSensorGenericRadarWpmDmatAPI Schema](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.omni_sensors/107.3.1/omni_sensors_schema.html#omnisensorgenericradarwpmdmatapi)

## Validating Your Configuration

After creating a custom sensor configuration, you can validate it by:

1. Adding the sensor to a scene using the methods described in [RTX Lidar Sensor](Sensors.md) or [RTX Radar Sensor](Sensors.md).
2. Visualizing the sensor output using the [Debug Draw Extension](Debugging_Profiling.md) or the techniques described in [Visualizing RTX Lidar Output](Sensors.md) and [Visualizing RTX Radar Output](Sensors.md).
3. Collecting data using [RTX Sensor Annotators](Sensors.md) to verify the output matches your expectations.

---

<!-- page: sensors/isaacsim_sensors_rtx_lidar_livox_mid360 | RTX Lidar parameterization tutorial: Livox Mid-360 -->

# RTX Lidar parameterization tutorial: Livox Mid-360

This tutorial builds an `OmniLidar` prim that replays the beam directions of a Livox Mid-360 from the manufacturer’s public sample recording. The Mid-360 scans non-repetitively. Livox publishes no firing model, so this tutorial recovers the beam directions from recorded points and stores them as a finite, repeating sequence of *emitter states*.

It shows which Mid-360 values map directly to the generic Lidar model, which values you must derive from the recording, and which behavior this approach does not model.

**Important**

Treat the result as a finite replay experiment, not as a complete Mid-360 sensor asset. The replay repeats every 30 seconds. It does not model intensity, noise, reflectivity-dependent range, or the sensor’s non-repeating scan beyond the recorded span. Directions that the recording does not reveal are placeholders. See [Limitations](Sensors.md).

**Note**

This tutorial requires Isaac Sim 6.3 or later. Earlier builds wrap the pattern index at 255 in `ROTARY` mode, so they select the wrong pattern above that index. This tutorial uses `SOLID_STATE` mode, which does not depend on that fix. In `SOLID_STATE` mode, the `tickStates` output field reports zero, so do not use it to identify the selected pattern (see [Limitations](Sensors.md)).

## Learning objectives

After this tutorial, you can:

- Extract per-slot beam directions and firing times from a Livox LVX2 recording.
- Author an `OmniLidar` prim with 300 emitter states of 20,000 firing slots each.
- Validate the simulated directions against the recording in a scene with known geometry.
- Choose between `SOLID_STATE` and `ROTARY` mode for a replayed firing sequence.

## Prerequisites

- Isaac Sim 6.3 or later with the `isaacsim.sensors.experimental.rtx` extension.
- A GPU with RTX support. One sensor with 300 patterns adds an estimated 2.4 GiB of host memory and 0.3 GiB of GPU memory (see [Estimated memory use](Sensors.md)).
- Familiarity with [RTX Lidar Sensor](Sensors.md) and [Creating Custom RTX Sensor Profiles](Sensors.md).

## Source documents

This tutorial uses these Livox documents:

- The [Mid-360 specifications](https://www.livoxtech.com/mid-360/specs) and the [Mid-360 User Manual](https://terra-1-g.djicdn.com/851d20f7b9f64838a34cd02351370894/Livox/Livox_Mid-360_User_Manual_EN.pdf) for the product-level values.
- The [LVX2 specification](https://terra-1-g.djicdn.com/65c028cd298f4669a7f0e40e50ba1131/LVX2%20Specifications.pdf) for the recording format.
- The indoor `Indoor_sampledata.lvx2` recording from the [Mid-360 downloads](https://www.livoxtech.com/mid-360/downloads).

The recording contains XYZ returns, reflectivity, tags, timestamps, and device metadata. It contains no scene mesh, CAD environment, or material definitions. This tutorial therefore checks beam *directions* in a box of known size and ignores the recorded range.

## Interpreting source confidence

Each mapping below belongs to one of four categories:

| Category | Meaning | How to use it |
| --- | --- | --- |
| Direct | The source value and the simulation attribute have the same physical meaning and units. | Copy the value, then verify units and coordinate conventions. |
| Derived | The source contains enough information to calculate the simulation value. | Keep the equation and its assumptions next to the result. |
| Approximation | A published claim exists, but the simulator uses a different model. | Use the published value as a starting point, then validate and tune against measurements. |
| Calibration | The public sources do not define the value. | Start from a model default, then replace it with measured data. |

## Read the product-level specifications

| Manufacturer information | Simulation attribute or action | Category | Notes |
| --- | --- | --- | --- |
| 360-degree horizontal field of view | `azimuthDeg` in each emitter state | Direct | The replayed directions carry the field of view. No `validStartAzimuthDeg` clipping is needed. |
| Vertical field of view, -7 to +52 degrees | `elevationDeg` in each emitter state | Direct | The recorded elevations span about -7.2 to +53.9 degrees. The recording is the reference. |
| 200,000 points/s, first return | `numberOfEmitters`, `patternFiringRateHz` | Derived | 20,000 slots per 100 ms pattern. See [Derive the firing times](Sensors.md). |
| Typical 10 Hz frame rate | `scanRateBaseHz`, `tickRate`, `patternFiringRateHz` | Derived | Set all three to 10 Hz so that one tick is one pattern. |
| 0.1 m close blind zone | `nearRangeM`, `rangesMinM` | Direct | The replay also discards recorded points closer than 0.1 m. |
| 40 m at 10% reflectivity, 70 m at 80% | `farRangeM` | Approximation | This tutorial uses 70 m. It does not model the reflectivity dependence of the maximum range. |
| 905 nm wavelength | `waveLengthNm` | Direct | Informational for the geometry tests. |
| Range and angular precision | `rangeAccuracyM`, `azimuthErrorStd`, `elevationErrorStd` | Calibration | The specifications are conditional. This tutorial sets them to zero for geometry tests. |
| Intensity and detector response | Non-visual material and intensity attributes | Calibration | Not modeled. Calibrate after the geometry checks pass. |

**Warning**

The beam divergence in the Livox laser-safety footnote is not a calibrated outgoing beam footprint. Do not copy it into `divergenceHorDeg` or `divergenceVerDeg`.

## Extract the firing pattern from the recording

Livox changes the beam directions from frame to frame, so a single 100 ms frame is not a complete sweep. Longer windows contain more directions. This tutorial stores 300 consecutive 100 ms patterns, a 30 second sequence. The sequence exceeds the 256-state boundary, which exercises pattern selection beyond 255.

The recording stores XYZ positions, not directions, and not firing times. Recover them as follows:

1. Read the sensor-frame XYZ of every point of the first device. Do not apply the viewer extrinsics.
2. Compute `azimuth = atan2(y, x)` and `elevation = atan2(z, hypot(x, y))` in 64-bit floating point.
3. Treat a point as a known direction when its range is greater than 0.1 m. A zero XYZ return carries no direction.
4. Fill the unknown slots by interpolation so every pattern keeps 20,000 slots. These values are placeholders.
5. Split the slots into patterns of 20,000.

### Derive the firing times

The recording stores one timestamp per packet of 96 points, and the packets are exactly 480 microseconds apart. The recording stores no per-point timestamps. This tutorial infers a 5 microsecond interval between slots from the packet cadence and the published point rate:

```text
480 us / 96 points = 5 us per slot
1 / 5 us = 200,000 slots/s
200,000 slots/s x 0.1 s = 20,000 slots per pattern
fireTimeNs = [0, 5000, 10000, ..., 99995000]
```

Run the extraction script in a Python environment with NumPy installed. It rejects recordings that have packet gaps instead of compressing time.

```python
"""Extract per-slot beam directions from a Livox Mid-360 LVX2 recording (plain Python and NumPy)."""

import argparse
import struct
from pathlib import Path

import numpy as np

PACKET_HEADER = struct.Struct("<BIBBQHBIB4s")
POINT_TYPES = {  # LVX2 data type -> (dtype, millimetres-to-metres scale)
    1: (np.dtype([("xyz", "<i4", (3,)), ("reflectivity", "u1"), ("tag", "u1")]), 0.001),
    2: (np.dtype([("xyz", "<i2", (3,)), ("reflectivity", "u1"), ("tag", "u1")]), 0.01),
}
SLOTS_PER_PATTERN = 20000  # 200,000 points/s x 0.1 s
PACKET_PERIOD_NS = 480000  # 96 points per packet


def read_points(path: Path, seconds: float) -> np.ndarray:
    """Read the sensor-frame points of the first device in an LVX2 recording.

    Args:
        path: LVX2 recording to read.
        seconds: Minimum time span to read, in seconds.

    Returns:
        Array of shape ``(N, 3)`` with XYZ positions in metres, one row per firing slot.

    Raises:
        ValueError: If the file is not an LVX2 recording or the packets have gaps.
    """
    points, stamps = [], []
    with open(path, "rb") as stream:
        signature, _, magic = struct.unpack("<16s4sI", stream.read(24))
        if signature.rstrip(b"\0") != b"livox_tech" or magic != 0xAC0EA767:
            raise ValueError("Not an LVX2 file")
        _, device_count = struct.unpack("<IB", stream.read(5))
        devices = [struct.unpack("<16s16sIBBB6f", stream.read(63)) for _ in range(device_count)]
        device_id = devices[0][2]
        while not stamps or stamps[-1] - stamps[0] < seconds * 1e9:
            frame = stream.read(24)
            if not frame:
                break
            current, following, _ = struct.unpack("<QQQ", frame)
            while stream.tell() < following:
                header = PACKET_HEADER.unpack(stream.read(27))
                device, stamp, kind, length = header[1], header[4], header[6], header[7]
                payload = stream.read(length)
                if device != device_id:
                    continue
                dtype, scale = POINT_TYPES[kind]
                points.append(np.frombuffer(payload, dtype=dtype)["xyz"].astype(np.float32) * scale)
                stamps.append(stamp)
    if not np.all(np.diff(stamps) == PACKET_PERIOD_NS):
        raise ValueError("The recording has packet gaps")
    return np.concatenate(points)


def main() -> None:
    """Extract the beam directions of the recording and save them to an ``.npz`` file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lvx2", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patterns", type=int, default=300, help="Number of 100 ms patterns (300 = 30 s)")
    args = parser.parse_args()

    xyz = read_points(args.lvx2, args.patterns / 10)[: args.patterns * SLOTS_PER_PATTERN].astype(np.float64)
    if len(xyz) < args.patterns * SLOTS_PER_PATTERN:
        raise ValueError("The recording is shorter than the requested pattern count")
    known = np.linalg.norm(xyz.astype(np.float32), axis=1) > 0.1  # zero XYZ carries no direction
    azimuth = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]))
    elevation = np.rad2deg(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    # Fill unknown slots by interpolation so every pattern keeps 20,000 slots. These are placeholders.
    slots = np.arange(len(xyz))
    filled_azimuth = np.rad2deg(np.interp(slots, slots[known], np.unwrap(np.deg2rad(azimuth[known]))))
    filled_elevation = np.interp(slots, slots[known], elevation[known])
    filled_azimuth[known], filled_elevation[known] = azimuth[known], elevation[known]
    filled_azimuth = (filled_azimuth + 180) % 360 - 180
    np.savez_compressed(
        args.output,
        azimuth=filled_azimuth.reshape(-1, SLOTS_PER_PATTERN).astype(np.float32),
        elevation=filled_elevation.reshape(-1, SLOTS_PER_PATTERN).astype(np.float32),
        known=known.reshape(-1, SLOTS_PER_PATTERN),
        xyz=xyz.reshape(-1, SLOTS_PER_PATTERN, 3).astype(np.float32),
    )
    print(f"Wrote {args.patterns} patterns; {known.mean():.1%} of slots have a recorded direction.")


if __name__ == "__main__":
    main()
```

**Linux**

```bash
python3 extract_mid360_patterns.py Indoor_sampledata.lvx2 --output mid360_patterns.npz --patterns 300
```

**Windows PowerShell**

```powershell
python extract_mid360_patterns.py Indoor_sampledata.lvx2 --output mid360_patterns.npz --patterns 300
```

With 300 patterns, the recording reveals 3,939,228 of 6,000,000 slot directions (65.65%).

## Build the profile

Create one `OmniLidar` prim with `Lidar.create()`. Apply one `OmniSensorGenericLidarCoreEmitterStateAPI` instance per pattern, named `s001` to `s300`, and author these attributes on each state:

| Attribute | Value |
| --- | --- |
| `azimuthDeg` | `-azimuth` in degrees. The recording uses `atan2(y, x)`, which is counterclockwise from +X in a Z-up frame. The validation confirms that this sign reproduces the recorded directions. |
| `elevationDeg` | `elevation` in degrees. |
| `fireTimeNs` | `[0, 5000, ..., 99995000]`. |
| `channelId` | `[1, 2, ..., 20000]`. |
| `rangeId` | `[0, 0, ..., 0]`. |

Set these attributes on the prim itself:

```text
scanType                  = SOLID_STATE
rayType                   = IDEALIZED
rotationDirection         = CCW   # Not used by SOLID_STATE according to the schema. Set to match the validated run.
elementsCoordsType        = CARTESIAN
scanRateBaseHz            = 10
patternFiringRateHz       = 10
omni:sensor:tickRate      = 10
numberOfEmitters          = 20000
numberOfChannels          = 20000
maxReturns                = 1
rangeCount                = 1
rangesMinM                = [0.1]
rangesMaxM                = [70]
nearRangeM                = 0.1
farRangeM                 = 70
waveLengthNm              = 905
rangeAccuracyM            = 0     # Together with azimuthErrorStd and elevationErrorStd: no noise
rangeResolutionM          = 0
minReflectance            = 0.01
minReflectionRangeM       = 70
stateResolutionStep       = 1
accumulateOutputs         = true
skipDroppingInvalidPoints = true
outputFrameOfReference    = SENSOR
outputMotionCompensationState = NONCOMPENSATED
```

`elementsCoordsType = CARTESIAN` is required: without it, the `x`, `y` and `z` output fields hold spherical coordinates, and the validation reports errors of about 180 degrees.

`numberOfEmitters` encodes a sequence of measurements. It does not describe 20,000 physical laser emitters. `stateResolutionStep = 1` selects the next pattern at every tick. A value of 2 plays each pattern twice.

### Choose solid-state or rotary mode

Use `SOLID_STATE` with `accumulateOutputs = true` for this replay. The script validates this mode only. In our validation runs, `ROTARY` also reproduced the recorded directions across all 300 patterns, including indices above 255, but this tutorial does not ship a `ROTARY` script. The two modes differ in how you author and move the sensor:

| Criterion | `SOLID_STATE` with accumulation | `ROTARY` |
| --- | --- | --- |
| Direction authoring | Author the explicit direction of each slot. | Add the automatic rotary azimuth phase to every state. |
| Firing times in a moving sensor | Slot times stay inside the sensor pose interval. | Slot times can extend beyond the pose interval, which causes translation error in a moving sensor. |

These mode names describe the software parameterization. They do not describe the scanner’s physical mechanism. If you must use `ROTARY`, the core adds `360 x scanRateBaseHz / patternFiringRateHz` degrees of azimuth per tick. At 10 Hz for both rates, that is one full turn per pattern, so you need no compensation. For other rate ratios, subtract the extra phase from each state’s `azimuthDeg`.

## Run the replay

The script below creates the sensor and a 20 x 20 x 20 m box of six thin walls, then attaches a writer that compares every simulated direction with the recorded direction of the same firing slot. It runs both physics and rendering at 1/60 s, with a sensor output every 100 ms.

```python
# flake8: noqa: E402
"""Create an OmniLidar that replays recorded Mid-360 beam directions in a 20 m box, then check the output."""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("patterns", type=Path, nargs="?", help="Output of extract_mid360_patterns.py")
parser.add_argument("--outputs", type=int, default=310, help="Sensor outputs (100 ms each) to check")
parser.add_argument("--test", action="store_true", help="Use small synthetic patterns instead of a recording")
args, _ = parser.parse_known_args()  # Leave Kit arguments, such as --no-window, to SimulationApp
if args.patterns is None and not args.test:
    parser.error("patterns is required unless --test is given")

from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": True,
        "enable_motion_bvh": True,
        "extra_args": [
            "--/rtx/hydra/supportMultiTickRate=true",
            "--/rtx/rendering/perSensorTickTlas=true",
            "--/app/asyncRendering=false",
            "--/app/player/useFixedTimeStepping=true",
            "--/app/sensors/nv/lidar/enableRtxReflectanceInformation=true",
        ],
    }
)

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.replicator.core as rep
from isaacsim.core.experimental.materials import NonVisualMaterial, OmniPbrMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data

if args.test:
    # 300 patterns of 200 slots with random directions in the Mid-360 field of view, for a quick software test.
    rng = np.random.default_rng(0)
    azimuth = rng.uniform(-180.0, 180.0, (300, 200)).astype(np.float32)
    elevation = rng.uniform(-7.0, 52.0, (300, 200)).astype(np.float32)
    known = np.ones(azimuth.shape, dtype=bool)
    az, el = np.deg2rad(azimuth.astype(np.float64)), np.deg2rad(elevation.astype(np.float64))
    recorded_xyz = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=-1)
else:
    data = np.load(args.patterns)
    azimuth, elevation, known, recorded_xyz = (data[key] for key in ("azimuth", "elevation", "known", "xyz"))
num_patterns, num_slots = azimuth.shape  # 300 patterns x 20,000 slots for the recording

stage = stage_utils.create_new_stage()
stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)

# A 20 x 20 x 20 m room made of six thin walls, so the expected range of any beam is known.
centers, scales = [], []
for axis in range(3):
    for sign in (-1, 1):
        center, scale = [0.0] * 3, [10.2] * 3
        center[axis], scale[axis] = sign * 10.1, 0.1
        centers.append(center)
        scales.append(scale)
walls = Cube([f"/World/Wall{i}" for i in range(6)], sizes=2.0, positions=centers, scales=scales)

# Deterministic material for geometry tests: red is the reflectance factor, blue is the normal perturbation.
material = OmniPbrMaterial("/World/CalibrationMaterial")
material.set_input_values("diffuse_color_constant", [[0.8, 0.0, 0.0]])
NonVisualMaterial("/World/CalibrationMaterial", bases="calibration_lambertian", coatings="none", attributes="none")
walls.apply_visual_materials(material)

SimulationManager.setup_simulation(dt=1 / 60)
RenderingManager.set_dt(1 / 60)

core = "omni:sensor:Core:"
lidar = Lidar.create(
    "/World/Mid360",
    tick_rate=10,
    aux_output_level="BASIC",
    accumulate_outputs=True,
    schemas=[f"OmniSensorGenericLidarCoreEmitterStateAPI:s{i + 1:03d}" for i in range(num_patterns)],
    attributes={
        core + "scanType": "SOLID_STATE",
        core + "rayType": "IDEALIZED",
        core + "rotationDirection": "CCW",
        core + "scanRateBaseHz": 10,
        core + "patternFiringRateHz": 10,
        core + "numberOfEmitters": num_slots,
        core + "numberOfChannels": num_slots,
        core + "maxReturns": 1,
        core + "rangeCount": 1,
        core + "stateResolutionStep": 1,
        core + "nearRangeM": 0.1,
        core + "farRangeM": 70.0,
        core + "waveLengthNm": 905.0,
        core + "rangeAccuracyM": 0.0,
        core + "azimuthErrorStd": 0.0,
        core + "elevationErrorStd": 0.0,
        core + "elementsCoordsType": "CARTESIAN",
        core + "rangeResolutionM": 0.0,
        core + "minReflectance": 0.01,
        core + "minReflectionRangeM": 70.0,
        core + "outputFrameOfReference": "SENSOR",
        core + "outputMotionCompensationState": "NONCOMPENSATED",
        core + "skipDroppingInvalidPoints": True,
    },
)
# No experimental wrapper exists for the lidar emitter-state attributes, so author them on the USD prim.
prim = stage.GetPrimAtPath("/World/Mid360")
prim.GetAttribute(core + "rangesMinM").Set([0.1])
prim.GetAttribute(core + "rangesMaxM").Set([70.0])

fire_time_ns = (np.arange(num_slots, dtype=np.int64) * 5000).tolist()  # 5 us between slots
for state in range(num_patterns):
    prefix = core + f"emitterState:s{state + 1:03d}:"
    values = {
        # USD azimuth increases toward -Y, the recording uses atan2(Y, X).
        "azimuthDeg": (-azimuth[state].astype(np.float64)).tolist(),
        "elevationDeg": elevation[state].tolist(),
        "fireTimeNs": fire_time_ns,
        "channelId": list(range(1, num_slots + 1)),
        "rangeId": [0] * num_slots,
    }
    for name, value in values.items():
        prim.GetAttribute(prefix + name).Set(value)

errors = []  # Largest direction error of each output, in degrees
failures = []  # Failed checks


class CheckWriter(rep.Writer):
    """Compare each simulated direction with the recorded direction for the same firing slot."""

    def __init__(self) -> None:
        """Register the ``GenericModelOutput`` annotator and clear the start pattern."""
        self.data_structure = "renderProduct"
        self.annotators = [rep.annotators.get("GenericModelOutput")]
        self.anchor = None  # (timestamp, pattern index) of the first complete output
        self.last = None  # Timestamp of the previous output

    @staticmethod
    def angle_errors(xyz: np.ndarray, state: int) -> np.ndarray:
        """Compare simulated points with the recorded points of the same firing slots.

        Args:
            xyz: Simulated sensor-frame points, shape ``(num_slots, 3)``.
            state: Index of the pattern that produced the points.

        Returns:
            Angle in degrees between each simulated and recorded direction, for slots with a known direction.
        """
        mask = known[state] & (np.linalg.norm(xyz, axis=1) > 0.01)
        expected = recorded_xyz[state][mask].astype(np.float64)
        cosine = np.sum(xyz[mask] * expected, axis=1) / (
            np.linalg.norm(xyz[mask], axis=1) * np.linalg.norm(expected, axis=1)
        )
        return np.rad2deg(np.arccos(np.clip(cosine, -1, 1))) if mask.any() else np.zeros(1)

    def write(self, data: dict) -> None:
        """Check one sensor output and append its largest direction error to ``errors``.

        Args:
            data: Render product data from the writer, including the ``GenericModelOutput`` annotator.
        """
        for payload in data.get("renderProducts", {}).values():
            raw = payload["GenericModelOutput"]
            raw = raw.get("data") if isinstance(raw, dict) else raw
            gmo = parse_generic_model_output_data(raw)
            if gmo.numElements != num_slots:
                continue  # Skip partial outputs
            xyz = np.column_stack((gmo.x, gmo.y, gmo.z)).astype(np.float64)
            timestamp = int(gmo.timestampNs)
            returned = np.linalg.norm(xyz, axis=1) > 0.01
            if not returned.any():
                failures.append("An output contains no returns")
                continue
            # Every slot must return, firing offsets must be 5 us apart, and returns must lie on the box walls.
            failures.extend(
                message
                for message, failed in (
                    ("Missing returns", not returned.all()),
                    ("Firing offset error", np.any(np.asarray(gmo.timeOffsetNs) != fire_time_ns)),
                    ("Box surface error", np.abs(np.abs(xyz[returned]).max(axis=1) - 10).max() > 1e-3),
                    (
                        "Output spacing is not 100 ms",
                        self.last is not None and abs(timestamp - self.last - 100_000_000) > 1000,
                    ),
                )
                if failed
            )
            self.last = timestamp
            if self.anchor is None:
                # The sensor can start at any pattern, so find the pattern that matches the first output.
                # Do not use tickStates for this: it holds only the low byte of the index, if the build reports it.
                best = min(range(num_patterns), key=lambda state: self.angle_errors(xyz, state).max())
                self.anchor = (timestamp, best)
            # Advance the expected pattern from timestamps: one pattern per 100 ms output window.
            state = (self.anchor[1] + round((timestamp - self.anchor[0]) / 100_000_000)) % num_patterns
            errors.append(float(self.angle_errors(xyz, state).max()))


rep.WriterRegistry.register(CheckWriter)
sensor = LidarSensor(lidar, annotators=[])
sensor.attach_writer("CheckWriter")
rep.orchestrator.set_capture_on_play(True)
try:
    simulation_app.update()
    app_utils.play()
    for _ in range(60 * args.outputs):
        simulation_app.update()
        if len(errors) >= args.outputs:
            break
    app_utils.stop()
finally:
    TOLERANCE_DEG = 0.001  # Numerical software check, not a manufacturer accuracy specification
    worst = max(errors, default=float("inf"))
    print(f"Checked {len(errors)} outputs. Maximum direction error: {worst:.6f} degrees.")
    # The sensor can start at any pattern. This many outputs visit every pattern, including the ones above 255.
    if num_patterns > 256 and args.outputs <= num_patterns:
        failures.append(f"Use more than {num_patterns} outputs to cover pattern indices above 255")
    passed = len(errors) >= args.outputs and worst < TOLERANCE_DEG and not failures
    print("PASS" if passed else f"FAIL {sorted(set(failures))}")
    simulation_app.close(exit_code=0 if passed else 1)
```

Save both scripts in the directory containing `mid360_patterns.npz` and run the replay from that directory. Replace the launcher path with the path to your Isaac Sim installation.

The sensor can start at any of the 300 patterns, so the default of 310 outputs always passes the 256-pattern boundary. The script fails when you request fewer than 301 outputs.

**Linux**

```bash
"/path/to/isaacsim/python.sh" create_mid360_lidar.py mid360_patterns.npz
```

**Windows PowerShell**

```powershell
& "C:\path\to\isaacsim\python.bat" create_mid360_lidar.py mid360_patterns.npz
```

To run a smoke test, use `--test` to generate 300 synthetic patterns of 200 random slots each.

**Linux**

```bash
"/path/to/isaacsim/python.sh" create_mid360_lidar.py --test
```

**Windows PowerShell**

```powershell
& "C:\path\to\isaacsim\python.bat" create_mid360_lidar.py --test
```

The script prints `PASS` and exits with code 0 when every output meets all of these checks. Otherwise it prints `FAIL` and exits with code 1.

- The maximum direction error is below 0.001 degrees for the slots with a recorded direction.
- Every slot returns a point, which excludes the interpolated placeholder directions only from the direction check.
- The firing offsets are 5 microseconds apart, and the outputs are 100 ms apart, within 1 microsecond.
- The returns lie on the box walls, within 1 mm.

The script finds the starting pattern from the first output. A constant offset in the pattern index is therefore not detectable. It also compares only the directions of the slots with a recorded direction. A placeholder slot passes if it returns a point on a wall.

**Note**

Keep the sensor `omni:sensor:tickRate` equal to `scanRateBaseHz`. See [OmniLidar Tick Rate Must Equal scanRateBaseHz](Sensors.md).

## Validate the replay

The sensor output window and the simulation time step are independent. The sensor stays at 200,000 slots/s and 10 output windows/s, and a 1/60 s step preserves the firing sequence in simulated time. Steps that span more than one sensor window were not tested.

| Check | Test setup | Expected result |
| --- | --- | --- |
| Direction | Compare normalized simulated XYZ with normalized recorded XYZ for each known slot. | Maximum error below 0.001 degrees. The validation run measured 0.00003 degrees (`SOLID_STATE`, 310 outputs). |
| Firing times | Compare `timeOffsetNs` with `slot x 5000`. | No difference. |
| Box intersection | Compute `r = 10 / max(\|dx\|, \|dy\|, \|dz\|)` for a unit direction `d`. | Ranges between 10 and 17.32 m. The script checks that returns lie within 1 mm of a wall. |
| Pattern selection | Run more than 300 outputs and compare each output with the expected pattern. | Each output matches the expected pattern, which the script advances from the output timestamps. The script finds the starting pattern from the first output, because `tickStates` does not identify it. |
| Output count | Count complete outputs. | 20,000 valid returns per 100 ms output, with 100 ms spacing. |

The 0.001 degree tolerance is a software check, not a manufacturer accuracy claim.

### Calibration material

Idealized rays still interact with the material model. In our test, with the default material on the walls and no other change, some outputs returned no points at all. For geometry tests, create an `OmniPbrMaterial` whose `diffuse_color_constant` is `(0.8, 0.0, 0.0)`, give the same prim a `NonVisualMaterial` with the `calibration_lambertian` base, and apply it to the walls. The script also enables the `--/app/sensors/nv/lidar/enableRtxReflectanceInformation` setting. All 20,000 slots then return a point.

In our tests, both pieces were necessary: without the setting, outputs again lost points. The red channel mattered too: a blue-only color lost returns, while `(0.8, 0.8, 0.8)` and `(0.8, 0.0, 0.5)` returned all of them. Treat this as an empirical recipe for geometry tests, not as documentation of the material encoding. It does not calibrate Mid-360 intensity. See [RTX Sensor Non-Visual Materials](Sensors.md).

## Estimated memory use

The replay uses more memory than a typical lidar because of its emitter state count. Each sensor stores 300 patterns of 20,000 slots, which is 6,000,000 firing slots, and the core keeps several expanded copies of them. In `SOLID_STATE` mode, most of the additional memory is host memory. This tutorial gives no frame rate estimate.

The table gives the estimated additional memory of the whole application over the same application with no sensors, measured once on an NVIDIA GeForce RTX 5080 with 16 GiB of memory, at 1/60 s physics and rendering steps, with a 100 ms sensor window. The values include the application’s allocator overhead and other processes on the GPU, so treat them as estimates.

| Configuration | Estimated additional host memory | Estimated additional GPU memory |
| --- | --- | --- |
| 1 sensor, `SOLID_STATE` | 2.4 GiB | 0.3 GiB |
| 1 sensor, `ROTARY` | 2.2 GiB | 0.7 GiB |
| 4 sensors, `SOLID_STATE` | 9.8 GiB | 1.2 GiB |
| 4 sensors, `ROTARY` | 9.0 GiB | 3.0 GiB |

Each sensor stores its own copy of the patterns, so memory grows with the number of sensors. `ROTARY` mode also keeps the full beam sequence on the GPU. Plan for the application’s baseline use (an estimated 6.6 GiB of host memory) on top of these values.

## Limitations

- **Finite replay.** The sequence repeats every 30 seconds. A continuously non-repeating model needs a procedural generator or a streaming interface. The `emitterStatesFile` attribute is unsupported.
- **Placeholder directions.** About 34% of the slots have no recorded direction. They keep the workload at 200,000 rays/s but are not a measured firing model. Exclude them from accuracy comparisons.
- **Recording data.** The `.npz` file that the extractor writes includes the recorded XYZ points (about 75 MB for 300 patterns). Check the Livox sample-data license before you redistribute it.
- **Pattern IDs.** In `SOLID_STATE` mode, the `tickStates` output field reports zero, and the sensor can start at any pattern. The field is also `uint8`, so it cannot hold an index above 255. Identify the selected pattern from the output timestamps and the geometry, as the script does.
- **Rotary motion.** In `ROTARY` mode, firing times can exceed the pose interval and cause translation error. Acceleration and rotation were not tested in either mode.
- **No intensity or noise model.** Calibrate these after the geometry checks pass.
- **Range.** The replay uses one far clip and does not model the reflectivity-dependent range.

## Next steps

- [Creating Custom RTX Sensor Profiles](Sensors.md)
- [RTX Lidar Sensor](Sensors.md)
- [Multi-Tick Rendering](Sensors.md)

---

<!-- page: sensors/isaacsim_sensors_physics | Physics-based sensors -->

# Physics-based sensors

Tool Reference

Isaac Sim’s physics-based sensors use CPU physics simulations and take a reading at each physics step. They do not wait for rendering. They have access to a prim’s physics properties, like mass and velocity.

These sensors output the exact measurements from the physics engine, and you can augment the sensor readings in post-processing. By default, sensors output data at the physics rate. To generate data beyond this rate, provide additional interpolation options. Ground truth readings from the simulator might already have some noise; you can add more noise in post-processing to make sensor readings more realistic.

The physics-based sensors are organized in the `isaacsim.sensors.experimental.physics` extension.

Deprecated since version 6.0: The `isaacsim.sensors.physics` extension is deprecated. Use `isaacsim.sensors.experimental.physics` instead. The new extension provides equivalent sensor classes (`ContactSensor`, `IMUSensor`, `EffortSensor`, etc.) with the same core functionality. See [Physics Sensors](Release_Notes.md) for step-by-step migration instructions, or the [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.sensors.experimental.physics/docs/index.html) for the replacement APIs.

Isaac Sim supports the following physics-based ground truth sensors:

- [Articulation joint sensors](Sensors.md)
- [Contact sensor](Sensors.md)
- [Effort sensor](Sensors.md)
- [IMU sensor](Sensors.md)
- [Joint state sensor](Sensors.md)
- [Physics raycast sensor](Sensors.md)

## Timing

The `time` field of a reading is the simulation time, in seconds, of the physics step that took the reading. It is the value of `SimulationManager.get_simulation_time()` at that step, as a 32-bit float. Cameras and RTX sensors use the same clock. For more information, see [Timing](Sensors.md).

The `time` field does not include the origin that `SimulationManager.set_simulation_time_origin()` sets. The `IsaacReadSimulationTime` node and annotator include this origin.

Each sensor keeps only its latest reading. If an app update runs more than one physics step, you get the reading of the last step.

---

<!-- page: sensors/isaacsim_sensors_physics_articulation_force | Articulation joint sensors -->

# Articulation joint sensors

Tool Reference

Articulation sensors allow reading the active and passive components of the joint forces using the [Articulation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html#isaacsim.core.experimental.prims.Articulation) class from the `isaacsim.core.experimental.prims` extension. See [Robot Simulation Snippets](Python_Scripting_and_Tutorials.md) for more details about the Articulation class. Specifically,

- `get_link_incoming_joint_force()` returns the 6D force and torque (shape `(N, L, 3)` each) for each link’s incoming joint. This provides the total spatial force at each joint and can be used to mimic force-torque sensors by reading forces from a fixed joint.
- `get_dof_projected_joint_forces()` returns the active component of the joint forces projected onto the motion direction for each DOF. This is useful for reading the measured effort at each actuated joint.

**Note**

In an articulation tree, each link can have a single parent link. The joint forces reported by `get_link_incoming_joint_force` and `get_dof_projected_joint_forces` correspond to the forces, torques, or efforts exerted by the joint connecting the child link to the parent link. In short, the forces reported by these APIs denote the link incoming joint forces.

## GUI

### Script Editor

This section describes how to read articulation joint forces through the Script Editor, opened from **Window > Script Editor**.

```python
import asyncio

import omni
import omni.timeline
from isaacsim.core.experimental.objects import GroundPlane
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.experimental.utils.stage import (
    add_reference_to_stage,
    create_new_stage_async,
)
from isaacsim.storage.native import get_assets_root_path
from pxr import UsdPhysics


async def joint_force():
    await create_new_stage_async()
    await omni.kit.app.get_app().next_update_async()

    # Set up the physics scene
    stage = omni.usd.get_context().get_stage()
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

    # Load the Ant robot and add a ground plane
    assets_root_path = get_assets_root_path()
    asset_path = assets_root_path + "/Isaac/Robots_Multiphysics/IsaacSim/Ant/ant.usda"
    add_reference_to_stage(usd_path=asset_path, path="/World/Ant")
    GroundPlane("/World/GroundPlane")
    await omni.kit.app.get_app().next_update_async()

    # Wrap the articulation
    arti = Articulation("/World/Ant/torso")

    # Start the simulation so that the physics tensor API becomes available
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    await omni.kit.app.get_app().next_update_async()

    # Read 6D joint forces (forces and torques per link)
    forces, torques = arti.get_link_incoming_joint_force()
    # Read DOF projected joint forces (active force component per DOF)
    projected_forces = arti.get_dof_projected_joint_forces()

    # Convert to numpy for inspection
    forces_np = forces.numpy()
    torques_np = torques.numpy()
    projected_np = projected_forces.numpy()

    # Map joint names to their link indices using the built-in API
    print("Joint names:", arti.joint_names)
    print("Link names:", arti.link_names)

    # Get the link and joint index for front_left_leg
    link_idx = int(arti.get_link_indices("front_left_leg").numpy()[0])
    joint_idx = int(arti.get_joint_indices("front_left_leg").numpy()[0])

    print("front_left_leg link forces:", forces_np[0, link_idx])
    print("front_left_leg link torques:", torques_np[0, link_idx])
    print("front_left_leg projected force:", projected_np[0, joint_idx])

    timeline.stop()


asyncio.ensure_future(joint_force())
```

## API documentation

See the [isaacsim.core.experimental.prims API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html) for the full `Articulation` class reference.

---

<!-- page: sensors/isaacsim_sensors_physics_contact | Contact sensor -->

# Contact sensor

Tool Reference

Deprecated since version 6.0: The `isaacsim.sensors.physics` Contact Sensor extension is deprecated. Use `isaacsim.sensors.experimental.physics.ContactSensor` instead. See the [API Documentation](Sensors.md) section below for links.

The contact sensor uses the physics tensor API (`IRigidContactView`) to generate a sensor reading similar to contact cells or pressure-based sensors placed on the surface of an object. The same path works with both PhysX and Newton: the sensor reads net and raw contact data from the active physics engine through the tensor interface.

For PhysX, `Contact.create()` still applies `PhysxContactReportAPI` on the parent rigid body so PhysX can populate contact buffers that the tensor view consumes. Newton exposes contacts directly through its tensor backend.

The Contact Sensor API provides contact data filtered by the object it was placed in, along with an optional filter that only considers contacts in a specific region of the object. For example, imagine a quadruped robot with sensors in its feet. While the simulation treats the entire leg as a rigid body, you can only measure contact on the foot pads, so you can add a region filter that discards contacts outside that boundary. The Contact Sensor API also provides persistent contact data. While the simulation provides full information about contacts, such as contact pairs, normals, and contact points, the Contact Sensor API matches real data obtained by single-cell contact pads. If you need full contact data, the Contact Sensor API gets you filtered contact information.

See the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

**Prerequisites**

- The sensor must be created under an enabled rigid-body ancestor (`UsdPhysics.RigidBodyAPI` with `physics:rigidBodyEnabled` true, or Rigid Body API with no disabled override).
- Contact-producing geometry needs collision APIs (for example **Add > Physics > Rigid Body with Colliders Preset**).
- When using Newton, apply `UsdPhysics.MassAPI` to each dynamic rigid body and assign a nonzero mass. `RigidBodyAPI` alone does not provide the mass needed to create a free joint for the default MuJoCo solver.

**Contact sensor properties**

1. `radius` parameter specifies the distance of the contact force that it would detect. A value of `-1` uses the prim’s collision geometry.
2. `enabled` parameter determines if the sensor is running or not.
3. `min threshold` parameter specifies the minimum amount of force to trigger a contact.
4. `max threshold` parameter specifies the maximum amount of force the sensor outputs.
5. `sensorPeriod` parameter specifies the time in between sensor measurement. **Deprecated** since `isaacsim.robot.schema` 6.2.0 — only used by the deprecated `isaacsim.sensors.physics` extension. The new `isaacsim.sensors.experimental.physics` extension reads every physics step.

For the full USD attribute definitions, see the [Contact Sensor schema reference](Omniverse_and_USD.md).

## GUI

### Creating and modifying the contact sensor

Prepare a rigid body with collision, then attach the sensor under that body.

1. Add a cube with **Create > Mesh > Cube**, select it, drag it above the origin, then right-click **Add > Physics > Rigid Body with Colliders Preset**.
2. When using Newton, apply **Add > Physics > Mass** to the cube and set a nonzero mass.
3. Create a Physics Scene with **Create > Physics > Physics Scene**.
4. Add a ground plane with **Create > Physics > Ground Plane** so the cube has a surface to collide against.
5. Select the cube (or another enabled rigid-body prim), then create the sensor with **Create > Sensors > Contact Sensor**.
6. To change the position and orientation of the contact sensor, use the **Translate** and **Orient** controls.
7. To change other contact sensor properties, click **Raw USD Properties** and modify properties such as min/max force threshold and enable/disable sensor.

### Contact sensor example

To run the Contact Sensor Example:

1. Activate **Robotics Examples** tab from **Window** > **Browsers** > **Robotics Examples**.
2. Click **Robotics Examples** > **Sensors** > **Contact Sensor**.
3. Verify that you see a window containing the sensor’s force readings color coded by each ant’s arm.
4. Press the **Open Source Code** button to view the source code. The source code illustrates how to load an Ant body into the scene and then add sensors to it using the Python API.
5. Press the **Play** button to begin simulating.
6. Press `SHIFT + LEFT_CLICK` to drag the ant around and see changes in the readings.

### OmniGraph workflow

The following tutorial shows how to use OmniGraph to interact with and visualize the contact sensor readings.

#### Scene setup

1. Add a cube to the stage by **Create > Mesh > Cube**, select the cube and drag it up. Then select the cube and right click **Add > Physics > Rigid Body with Colliders Preset**.
2. Add a physics scene by **Create > Physics > PhysicsScene**.
3. Add a ground plane by **Create> Physics > GroundPlane**.
4. Add a contact sensor by selecting the cube, and select on the top menu **Create > Sensors > Contact Sensor**.

#### OmniGraph setup

To set up the OmniGraph to collect readings from this sensor:

1. Create the new action graph by navigating to **Window > Graph Editors > Action Graph**, and selecting New Action Graph in the new tab that opens.
2. Add the following nodes to the graph:

- *On Playback Tick*: Executes the graph every simulation timestep.
- *Isaac Read Contact Sensor*: Reads the contact sensor. In the **Property** tab, set *Contact Sensor Prim* to */World/Cube/Contact_Sensor* to point to the location of the contact sensor prim.
- *To String*: Converts the contact sensor readings to string format.
- *Print Text*: Prints the string readings to console. In the **Property** tab, set *Log Level* to *Warning* so that messages are visible in the terminal or console by default.

1. Connect the above nodes as follows to print out the contact sensor reading:
2. Press the **Play** button on the GUI. If set up correctly, verify that the Isaac Sim internal *Console* reads out the contact sensor’s force output.

**Contact sensor visualization**

You can visualize the contact sensor position and radius using the `Isaac xPrim Radius Visualizer Node`. Connect the xPrim input to the contact sensor prim and connect `Tick` to `Exec in`. Then set the radius, color, and line thickness. The contact sensor appears when you press **Play**.

**Note**

The spherical region only determines the boundary for contacts that are counted. All contacts still only happen at the surface of the object bounded by the spherical region.

## Standalone Python

### Creating and modifying the contact sensor

For the example snippets below, prepare the scene using the following snippet by adding a `PhysicsScene`, `GroundPlane`, and a `Cube` prim with collision and rigid body physics. Attach the contact sensor to the latter.

```python
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import numpy as np
import omni.usd
from isaacsim.core.experimental.objects import Cube, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from pxr import UsdPhysics

# Create physics scene
stage = omni.usd.get_context().get_stage()
UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

# Add ground plane and a dynamic cube with collision and rigid body
GroundPlane("/World/groundPlane", sizes=10, colors=np.array([0.5, 0.5, 0.5]))
Cube(
    "/World/Cube",
    positions=np.array([-0.5, -0.2, 1.0]),
    scales=np.array([0.5, 0.5, 0.5]),
    colors=np.array([0.2, 0.3, 0.0]),
)
RigidPrim("/World/Cube")
GeomPrim("/World/Cube", apply_collision_apis=True)
```

#### Using the Python API

Contact sensors are created with Python by calling `Contact.create()` (the authoring class) and wrapping the returned authoring object with `ContactSensor` for runtime data access. Available parameters and their defaults are listed below; the path must include the parent prim path.

```python
import numpy as np
from isaacsim.sensors.experimental.physics import Contact, ContactSensor

sensor = ContactSensor(
    Contact.create(
        "/World/Cube/Contact_Sensor",
        min_threshold=0.0001,
        max_threshold=100000,
        translations=np.array([[0.0, 0.0, 0.0]]),
    )
)
```

#### Using the Python wrapper

The contact sensor can also be created by constructing a `Contact` authoring object directly and wrapping it with `ContactSensor` for runtime data access. The `Contact` constructor wraps an existing sensor prim or creates a new one with default attributes; the `ContactSensor` runtime exposes `get_sensor_reading()`, `get_data()`, and `get_raw_data()` for reading sensor output. Property setters (`set_min_threshold` / `set_max_threshold` / `set_radius` / corresponding getters) live on the `Contact` authoring object, accessible as `sensor.contact` after construction.

```python
import numpy as np
from isaacsim.sensors.experimental.physics import Contact, ContactSensor

sensor = ContactSensor(
    Contact(
        "/World/Cube/Contact_Sensor",
        translations=np.array([[0.0, 0.0, 0.0]]),
    )
)
```

**Note**

`translations` (local-frame) and `positions` (world-frame) cannot both be defined — they are mutually exclusive.

Creating a contact sensor requires an enabled rigid-body ancestor. Contact-producing geometry still needs collision APIs. On PhysX, `Contact.create()` applies `PhysxContactReportAPI` on the rigid-body ancestor so PhysX can feed the tensor contact view; on Newton that PhysX-only API is skipped because Newton reports contacts through the tensor backend directly. You can also manually add a Contact Report API to a prim (PhysX only) through:

```python
stage = omni.usd.get_context().get_stage()
parent_prim = stage.GetPrimAtPath("/World/Cube")
contact_report = PhysxSchema.PhysxContactReportAPI.Apply(parent_prim)
# Set a minimum threshold for the contact report to zero
contact_report.CreateThresholdAttr(0.0)
```

To modify sensor parameters at runtime, use the authoring object exposed via `sensor.contact`: `sensor.contact.set_min_threshold(value)`, `sensor.contact.set_max_threshold(value)`, `sensor.contact.set_radius(value)`. The previous shorthand methods on `ContactSensor` itself were removed in 3.0.0 — call them on `sensor.contact`.

### Reading sensor output

The contact sensors are created dynamically on **Play**. Moving the sensor prim while the simulation is running invalidates the sensor. If you need to make hierarchical changes to the contact sensor like changing its rigid body parent, stop the simulator, make the changes, and then restart the simulation.

There are three methods for reading the sensor output:

- `ContactSensor.get_sensor_reading()` — returns the cached `ContactSensorReading`
- `ContactSensor.get_data()` — returns a structured dictionary
- OmniGraph node `Isaac Read Contact Sensor`

The following snippets assume you have created a `/World/Cube` prim and contact sensor prim using one of the two snippets [above](Sensors.md).

**ContactSensor.get_sensor_reading()**

Returns a `ContactSensorReading` with `is_valid`, `time`, `value` (force magnitude), and `in_contact`.

Sample usage to get the reading from the current frame:

```python
from isaacsim.sensors.experimental.physics import ContactSensor

sensor = ContactSensor("/World/Cube/Contact_Sensor")
sensor.get_sensor_reading()
```

**ContactSensor.get_data()**

The `get_data()` member function on the `ContactSensor` runtime class returns a structured dictionary with `time`, `physics_step`, `in_contact`, `force`, and `number_of_contacts`. Internally it calls `get_sensor_reading()` for the contact state and `get_raw_data()` to compute `number_of_contacts`. When `add_raw_contact_data_to_frame()` has been called, the dictionary additionally contains a `contacts` list whose entries provide `body0`, `body1`, `position`, `normal`, and `impulse` per contact point.

Sample usage:

```python
import numpy as np
from isaacsim.sensors.experimental.physics import Contact, ContactSensor

sensor = ContactSensor(
    Contact(
        "/World/Cube/Contact_Sensor",
        translations=np.array([[0.0, 0.0, 0.0]]),
    )
)

value = sensor.get_data()
print(value)
```

**ContactSensor.get_raw_data()**

Returns a list of raw contact records (one per contact event in the current physics step). Each record contains `time`, `dt`, `body0`, `body1`, `position`, `normal`, and `impulse`. Raw data disregards the sensor’s `min_threshold`/`max_threshold` filtering: contacts that fall below the threshold are still reported here, even though they would be discarded by the filtered `ContactSensorReading`. To pass through to a frame call instead, enable the `contacts` list with `ContactSensor.add_raw_contact_data_to_frame()`.

```python
from isaacsim.sensors.experimental.physics import ContactSensor

sensor = ContactSensor("/World/Cube/Contact_Sensor")
raw_data = sensor.get_raw_data()
print(str(raw_data))
```

### API documentation

Deprecated since version 6.0: The `isaacsim.sensors.physics` extension is deprecated. Use `isaacsim.sensors.experimental.physics.ContactSensor` instead.

See the [isaacsim.sensors.experimental.physics API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.sensors.experimental.physics/docs/index.html) for the current API and [isaacsim.sensors.physics API Documentation (deprecated)](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/deprecated/isaacsim.sensors.physics/docs/index.html) for the deprecated API.

---

<!-- page: sensors/isaacsim_sensors_physics_effort | Effort sensor -->

# Effort sensor

Tool Reference

Deprecated since version 6.0: The `isaacsim.sensors.physics` Effort Sensor extension is deprecated. Use `isaacsim.sensors.experimental.physics.EffortSensor` instead. See the [API Documentation](Sensors.md) section below for links.

The effort sensor in Isaac Sim tracks the torque or force applied to individual joints. Torque is measured for revolute joints and magnitude of force is measured for linear joints.

See the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

## GUI

### Scene setup

Begin by adding a Simple Articulation to the scene, which can be accessed in the Content Browser.

1. In the *Content Browser*, search for `simple_articulation` or navigate to `Isaac Sim/Robots/IsaacSim/SimpleArticulation/simple_articulation.usd`.
2. Drag `simple_articulation` onto the *World* prim in the **Stage** UI window on the right hand side to add an instance into the environment.
3. To drive the revolute joint, in the **Stage** window, select the RevoluteJoint prim at */World/simple_articulation/Arm/RevoluteJoint*, and scroll down to **Drive** in the **Property** window. Set the target velocity to `90 deg/s`, and stiffness to `0`.

### Creating and modifying the effort sensor

The following section describes how to create the effort sensor using the **Script Editor**, opened from **Window > Script Editor**. The effort sensor is created by constructing an `isaacsim.sensors.experimental.physics.EffortSensor` directly with the joint prim path. The class exposes `get_sensor_reading()` and `get_data()` for reading sensor output. (Unlike the contact, IMU, and raycast sensors, `EffortSensor` has no separate authoring class because it has no schema-bearing prim of its own.)

```python
from isaacsim.sensors.experimental.physics import EffortSensor

sensor = EffortSensor(path="/World/simple_articulation/Arm/RevoluteJoint", enabled=True)
```

**Note**

The joint prim you pass in **is** the sensor’s prim — `EffortSensor` does not author a separate USD prim in the **Stage** panel on construction. Effort readings become available via `get_sensor_reading()` once the simulation is playing; check `reading.is_valid` after pressing **Play** to confirm the sensor is active.

To modify sensor parameters, change class member variables such as `enabled` directly.

Deprecated since version Isaac: Sim 6.1 `update_dof_name()` and `change_buffer_size()` are deprecated and will be removed in Isaac Sim 7.0. To measure a different joint, construct a new `EffortSensor` with the target joint path.

### Reading sensor output with Python

There are two methods for reading the sensor output:

- `EffortSensor.get_sensor_reading()` — returns an `EffortSensorReading` object with `is_valid`, `time`, and `value`.
- `EffortSensor.get_data()` — returns a structured dictionary with `value`, `is_valid`, `time`, and `physics_step`.

After you create the effort sensor, press **Play** to start the simulation and call the function below to get the sensor reading for the current frame:

**EffortSensor.get_sensor_reading()**

```python
reading = sensor.get_sensor_reading()
```

**EffortSensor.get_data()**

```python
frame = sensor.get_data()
print(f"Effort: {frame['value']}, valid: {frame['is_valid']}, time: {frame['time']}")
```

### OmniGraph workflow

Set up OmniGraph to create the effort sensor and collect readings from it:

1. Create the new action graph by navigating to **Window > Graph Editors > Action Graph**, and selecting **New Action Graph** in the new tab that opens.

2. Add the following nodes to the graph:

   - **On Playback Tick**: Executes the graph nodes every simulation timestep.
   - **Isaac Read Effort Node**: Reads the effort sensor. In the **Property** tab, set Effort Prim to the exact joint of measurement. For example */World/simple_articulation/Arm/RevoluteJoint* in `simple_articulation.usd`.
   - **To String**: Converts the effort sensor readings to string format.
   - **Print Text**: Prints the string readings to console. In the **Property** tab, set *Log Level* to *Warning* so that messages are visible in the terminal/console by default. Additionally, check *To Screen* to print directly to screen.

Connect the nodes as follows to print the effort sensor reading:

**Note**

Configure the joints to the correct axis to get the expected readings.

## API documentation

Deprecated since version 6.0: The `isaacsim.sensors.physics` extension is deprecated. Use `isaacsim.sensors.experimental.physics.EffortSensor` instead.

See the [isaacsim.sensors.experimental.physics API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.sensors.experimental.physics/docs/index.html) for the current API and [isaacsim.sensors.physics API Documentation (deprecated)](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/deprecated/isaacsim.sensors.physics/docs/index.html) for the deprecated API.

---

<!-- page: sensors/isaacsim_sensors_physics_imu | IMU sensor -->

# IMU sensor

Tool Reference

Deprecated since version 6.0: The `isaacsim.sensors.physics` IMU Sensor extension is deprecated. Use `isaacsim.sensors.experimental.physics.IMUSensor` instead. See the [API Documentation](Sensors.md) section below for links.

The IMU sensor in Isaac Sim tracks body motion and outputs simulated accelerometer and gyroscope readings. Like real IMU sensors, simulated IMUs give acceleration and angular velocity measurements in the local `x, y, z` axes with stage units.

See the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

STMicroelectronics provides two additional IMU models: the ASM330LHH, which ships as a USD asset in Isaac Sim, and the LSM6DSV, which is provided through a separate extension. Neither is created from the **Create > Sensors** menu described below. See [STMicroelectronics IMU models](Isaac_Sim_Assets.md) for the USD path and setup instructions.

**IMU sensor properties**

1. `enabled` parameter determines if the sensor is running or not.
2. `sensorPeriod` parameter specifies the time in between sensor measurement. **Deprecated** since `isaacsim.robot.schema` 6.2.0 — only used by the deprecated `isaacsim.sensors.physics` extension. The new `isaacsim.sensors.experimental.physics` extension reads every physics step.
3. `angularVelocityFilterWidth` parameter specifies the size of the angular velocity rolling average. Increasing this parameter smooths angular velocity output.
4. `linearAccelerationFilterWidth` parameter specifies the size of the linear acceleration rolling average. Increasing this parameter smooths linear acceleration output.
5. `orientationFilterWidth` parameter specifies the size of the orientation rolling average. Increasing this parameter smooths orientation output.

The size of the data buffer used in interpolation is two times the max of the filter width or 20, whichever is greater.

For the full USD attribute definitions, see the [IMU Sensor schema reference](Omniverse_and_USD.md).

## GUI

### Creating and modifying the IMU

To create and modify an IMU sensor, start with a prim in the scene that you want to attach the sensor to:

1. To create a Physics Scene, go to the top Menu Bar and click **Create > Physics > Physics Scene**. Verify that you have a `PhysicsScene` [Prim](Glossary.md) in the [Stage](Glossary.md) panel on the right.
2. To create an IMU, left click on the prim to attach the IMU on the stage, then go to the top Menu Bar and click **Create > Sensors > Imu Sensor**.
3. To change the position and orientation of the IMU, left click on the `Imu_Sensor` prim, then modify the **Transform** properties under the **Property** tab.
4. To change other IMU properties, expand the **Raw USD Properties** section and modify properties such as filter width, enable/disable sensor, and sensor period.

### IMU Example

To run the IMU example:

1. Activate **Robotics Examples** tab from **Window** > **Browsers** > **Robotics Examples**.
2. Click **Robotics Examples** > **Sensors** > **IMU Sensor** > **Load Scene**.
3. Verify that you have a window containing each axis of the accelerometer and gyro readings being displayed.
4. Press the **Open Source Code** button to view the source code. The source code illustrates how to load an Ant body into the scene and then add the sensor to it using the Python API.
5. Press the **Play** button to begin simulating.
6. Press `SHIFT + LEFT_CLICK` over the ant to drag it around and see changes in the readings.

### OmniGraph workflow

The following tutorial shows how to use OmniGraph to interact with the IMU sensor.

#### Scene setup

Begin by adding a Simple Articulation to the scene. Access the articulation file through a [Omniverse Nucleus](Glossary.md) server in the content window. Connecting to this server gives you access to the library of Isaac Sim robots, sensors, and environments.

After connecting to the server:

1. Navigate to `Robots/IsaacSim/SimpleArticulation/simple_articulation.usd` in the **Content Browser**.
2. Drag `simple_articulation` onto the *World* prim in the **Stage** UI window on the right hand side to add an instance into the environment.
3. To drive the revolute joint, in the **Stage** window, select the RevoluteJoint prim at */World/simple_articulation/Arm/RevoluteJoint*, and scroll down to **Drive** in the **Property** window. Set the target velocity to `90 deg/s` and stiffness to `0`.

To add an IMU sensor to your robot and collect some data:

1. In the **Stage** tab, navigate to the */World/simple_articulation/Arm* prim and select it.
2. Add the sensor to the prim by **Create > Sensors > Imu Sensor**.
3. The newly added IMU sensor can be viewed by hitting the **+** button next to the Arm prim.

**Note**

In general, sensors must be added to rigid body prims to correctly report data. The prims in this robot are already rigid bodies, so no extra setup is required for this case.

#### OmniGraph setup

To set up the OmniGraph to collect readings from this sensor:

1. Create the new action graph by navigating to **Window > Graph Editors > Action Graph**, and selecting **New Action Graph** in the new tab that opens.
2. Add the following nodes to the graph, and set their properties as follows:

- **On Playback Tick**: Executes the graph nodes every simulation timestep.
- **Isaac Read IMU Node**: Reads the IMU sensor. In the **Property** tab, set *IMU Prim* to */World/simple_articulation/Arm/Imu_Sensor*, to point to the location of the IMU sensor prim. Select **read gravity** to output specific force, what an accelerometer measures. See [read_gravity](Sensors.md), which is deprecated.
- **To String**: Converts the IMU readings to string format.
- **Print Text**: Prints the string readings to console. In the **Property** tab, set **Log Level** to **Warning** so that messages are visible in the terminal/console by default.

1. Connect the above nodes as follows to print out the IMU sensor reading:
2. Press the **Play** button on the GUI. If set up correctly, verify that the Isaac Sim internal *Console* reads out the IMU sensor’s angular velocity.

## Standalone Python

### Creating and modifying the IMU

There are two ways to create an IMU Sensor in Python:

- Use the `IMU.create()` authoring class method, then wrap with `IMUSensor` for runtime reads.
- Use the `IMU` authoring class constructor directly, then wrap with `IMUSensor`.

This section provides snippets to execute with standalone Python. Modify them to suit your use case. The following snippet adds a ground plane, cube prim with collision and rigid body physics, and physics scene to an Isaac Sim scene. The reference snippets below require these objects.

```python
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import numpy as np
import omni.usd
from isaacsim.core.experimental.objects import Cube, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from pxr import UsdPhysics

# Create physics scene
stage = omni.usd.get_context().get_stage()
UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

# Add ground plane and a dynamic cube with collision and rigid body
GroundPlane("/World/groundPlane", sizes=10, colors=np.array([0.5, 0.5, 0.5]))
Cube(
    "/World/Cube",
    positions=np.array([-0.5, -0.2, 1.0]),
    scales=np.array([0.5, 0.5, 0.5]),
    colors=np.array([0.2, 0.3, 0.0]),
)
RigidPrim("/World/Cube")
GeomPrim("/World/Cube", apply_collision_apis=True)
```

#### Using the Python API

You can add an IMU to the cube prim created above using `IMU.create()` and then wrap it with `IMUSensor` for runtime data access, as demonstrated in the following snippet. The path must include the parent prim path; the remaining arguments are optional.

```python
import numpy as np
from isaacsim.sensors.experimental.physics import IMU, IMUSensor

sensor = IMUSensor(
    IMU.create(
        "/World/Cube/imu_sensor",
        linear_acceleration_filter_size=10,
        angular_velocity_filter_size=10,
        orientation_filter_size=10,
        translations=np.array([[0.0, 0.0, 0.0]]),
        orientations=np.array([[1.0, 0.0, 0.0, 0.0]]),
    )
)
```

#### Using the Python wrapper

You can also add an IMU to the cube prim, created above, by constructing an `IMU` authoring object directly and wrapping it with `IMUSensor` for runtime data access, as demonstrated in the following snippet. The `IMU` constructor wraps an existing sensor prim or creates a new one with default attributes; the `IMUSensor` runtime then exposes `get_sensor_reading()` and `get_data()` for reading sensor output. Modify USD attributes (e.g., filter widths) via the authoring object reachable as `sensor.imu` after construction.

```python
import numpy as np
from isaacsim.sensors.experimental.physics import IMU, IMUSensor

IMUSensor(
    IMU(
        "/World/Cube/Imu",
        translations=np.array([[0.0, 0.0, 0.0]]),  # or, positions=np.array([[0.0, 0.0, 0.0]]),
        orientations=np.array([[1.0, 0.0, 0.0, 0.0]]),
        linear_acceleration_filter_size=10,
        angular_velocity_filter_size=10,
        orientation_filter_size=10,
    )
)
```

**Note**

`translations` and `positions` cannot both be provided as input arguments — they are mutually exclusive (local-frame vs world-frame). The `IMUSensor` Python API documentation specifies the usage of each input argument.

To set filter widths at construction time, pass them to `IMU.create()` (or `IMU(path, ...)`) — see the snippet above. To modify them after construction, set the underlying USD attributes (`linearAccelerationFilterWidth`, `angularVelocityFilterWidth`, `orientationFilterWidth`) on the sensor prim — the prim is reachable as `sensor.imu.prims[0]`. Filter widths are captured by the C++ runtime when the sensor is created at simulation start; stop and restart the simulation to pick up changes. The `IMUSensor` reads every physics step.

### Reading sensor output

The sensors are created dynamically on **Play**. Moving the sensor prim while the simulation is running invalidates the sensor. If you need to make hierarchical changes to the IMU, such as changing its rigid body parent, stop the simulator, make the changes, and then restart the simulation.

For the `time` field of a reading, see [Timing](Sensors.md).

There are three methods for reading the sensor output:

- `IMUSensor.get_sensor_reading(read_gravity=True)` — returns the raw C++ struct directly
- `IMUSensor.get_data(read_gravity=True)` — returns a structured dictionary
- OmniGraph node `Isaac Read IMU Node`

Deprecated since version 6.1: `read_gravity`, and the `readGravity` input on `Isaac Read IMU Node`, are deprecated and still honored. The IMU is settling on the specific force a real accelerometer reports, so plan on the `read_gravity=True` default. `Isaac Compute Odometry Node`’s `globalLinearAcceleration` output is also gravity-free, but it is not a drop-in replacement: it reports world-frame acceleration of the tracked body rather than sensor-frame acceleration at the IMU prim.

`read_gravity=True` reports specific force, what an accelerometer measures: `+g` at rest and `0` in free fall. `read_gravity=False` reports the body’s coordinate acceleration: `0` at rest and `-g` in free fall. `g` lands on whichever sensor axis opposes gravity, and is in stage linear units per second squared — `9.81` on a metre stage, `981` on a centimetre one.

The reading models an accelerometer at the body origin, so it excludes the lever-arm terms a sensor mounted away from that origin would see on a rotating body.

The following snippets assume you have created a `/World/Cube` prim and IMU sensor prim using one of the two snippets [above](Sensors.md).

**IMUSensor.get_sensor_reading(read_gravity=True)**

Returns an `ImuSensorReading` C++ struct exposing `is_valid`, `time`, `linear_acceleration_x`/`_y`/`_z`, `angular_velocity_x`/`_y`/`_z`, and `orientation_w`/`_x`/`_y`/`_z` properties. The sensor reads the C++ backend every physics step. A valid reading is a fresh struct on every call; an invalid one (`is_valid` is `False`) is a shared placeholder, so check `is_valid` before retaining it.

Sample usage to get the reading from the current physics step with gravitational effects:

```python
from isaacsim.sensors.experimental.physics import IMUSensor

sensor = IMUSensor("/World/Cube/Imu")
sensor.get_sensor_reading(read_gravity=True)
```

Sample usage without gravitational effects:

```python
from isaacsim.sensors.experimental.physics import IMUSensor

sensor = IMUSensor("/World/Cube/Imu")
sensor.get_sensor_reading(read_gravity=False)
```

**IMUSensor.get_data(read_gravity=True)**

The `get_data()` member function on the `IMUSensor` runtime class wraps `get_sensor_reading()` and returns a dictionary with `time`, `physics_step`, `linear_acceleration` (`np.ndarray` shape `(3,)`), `angular_velocity` (`np.ndarray` shape `(3,)`), and `orientation` (`np.ndarray` shape `(4,)`, `wxyz`). It accepts the same [read_gravity](Sensors.md) argument.

**Note**

Every call returns an independent frame, so results can be held and compared. Use `get_sensor_reading()` where the per-call allocation matters. The frame is refreshed only on a valid reading and carries no validity flag, so check `is_valid` on `get_sensor_reading()` to tell fresh data from stale.

Sample usage:

```python
import numpy as np
from isaacsim.sensors.experimental.physics import IMU, IMUSensor

sensor = IMUSensor(
    IMU(
        "/World/Cube/Imu",
        translations=np.array([[0.0, 0.0, 0.0]]),
        orientations=np.array([[1.0, 0.0, 0.0, 0.0]]),
        linear_acceleration_filter_size=10,
        angular_velocity_filter_size=10,
        orientation_filter_size=10,
    )
)

value = sensor.get_data()
print(value)
```

### API documentation

Deprecated since version 6.0: The `isaacsim.sensors.physics` extension is deprecated. Use `isaacsim.sensors.experimental.physics.IMUSensor` instead.

See the [isaacsim.sensors.experimental.physics API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.sensors.experimental.physics/docs/index.html) for the current API and [isaacsim.sensors.physics API Documentation (deprecated)](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/deprecated/isaacsim.sensors.physics/docs/index.html) for the deprecated API.

---

<!-- page: sensors/isaacsim_sensors_physics_joint_state | Joint state sensor -->

# Joint state sensor

Tool Reference

The joint state sensor reads the full per-DOF state of an articulation in a single call: positions, velocities, and efforts for every degree of freedom, plus the DOF names and per-DOF type (revolute or prismatic). It is analogous to a ROS 2 `JointState` message and is backed by the C++ `IJointStateSensor` Carbonite interface in the `isaacsim.sensors.experimental.physics` extension.

Unlike the per-joint [Effort Sensor](Sensors.md), a single joint state sensor returns data for the entire articulation. The sensor is attached to the articulation root prim, not to an individual joint.

See the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

**Joint state sensor properties**

1. `enabled` instance attribute determines whether the sensor returns data. When `False`, `get_sensor_reading()` and `get_data()` return invalid readings without touching the C++ backend.
2. The sensor binds to a single articulation root path provided at construction time. To re-target the sensor to a different articulation, construct a new `JointStateSensor`.

The `JointStateSensor` reads every physics step.

## Standalone Python

### Creating the joint state sensor

The following snippet adds a Simple Articulation reference and creates a `JointStateSensor` bound to the articulation root. The articulation must already be in the stage when the sensor is constructed.

```python
from isaacsim.sensors.experimental.physics import JointStateSensor

sensor = JointStateSensor(path="/World/simple_articulation", enabled=True)
```

**Note**

The articulation root prim you pass in **is** the sensor’s prim — `JointStateSensor` does not author a separate USD prim in the **Stage** panel on construction. DOF readings become available via `get_sensor_reading()` once the simulation is playing; check `reading.is_valid` after pressing **Play** to confirm the sensor is active.

### Reading sensor output

The sensor is created dynamically on **Play**. Moving or replacing the articulation root prim while the simulation is running invalidates the sensor; stop the simulator, make the changes, and restart.

There are two methods for reading the sensor output:

- `JointStateSensor.get_sensor_reading()` — returns a `JointStateSensorReading` object with the per-DOF arrays as attributes.
- `JointStateSensor.get_data()` — returns a structured dictionary with the same data plus `physics_step`, suitable for direct serialization.

**JointStateSensor.get_sensor_reading()**

Returns a `JointStateSensorReading` exposing `is_valid`, `time`, `dof_names` (`list[str]`), `positions` / `velocities` / `efforts` (`np.ndarray` of length `dof_count`), `dof_types` (`np.ndarray` of `uint8`: `0 = revolute`, `1 = prismatic`), and `stage_meters_per_unit`.

```python
reading = sensor.get_sensor_reading()
if reading.is_valid:
    for name, pos, vel, eff in zip(reading.dof_names, reading.positions, reading.velocities, reading.efforts):
        print(f"{name}: pos={pos:.4f} vel={vel:.4f} eff={eff:.4f}")
```

**JointStateSensor.get_data()**

Returns a dictionary with keys `dof_names`, `positions`, `velocities`, `efforts`, `dof_types`, `stage_meters_per_unit`, `is_valid`, `time`, and `physics_step`. The numpy arrays in this dict are the same objects exposed by `get_sensor_reading()`; the dict form simply makes the data easier to log, plot, or pass to downstream consumers.

```python
frame = sensor.get_data()
if frame["is_valid"]:
    print(f"DOFs: {frame['dof_names']}")
    print(f"Positions: {frame['positions']}")
    print(f"Velocities: {frame['velocities']}")
    print(f"Efforts: {frame['efforts']}")
    print(f"Time: {frame['time']}, physics step: {frame['physics_step']}")
```

## API documentation

See the [isaacsim.sensors.experimental.physics API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.sensors.experimental.physics/docs/index.html) for the full `JointStateSensor` API.

---

<!-- page: sensors/isaacsim_sensors_physics_raycast | Physics raycast sensor -->

# Physics raycast sensor

Tool Reference

The physics raycast sensor uses physics raycasts to measure distances between a sensor prim and surrounding geometry. Unlike the fixed-pattern sensors in Isaac Sim, the physics raycast sensor accepts explicit per-ray origin offsets, direction vectors, and optional time offsets, making it suitable for a wide range of configurations, including solid-state sensors, rotating sensors, and beam curtains.

Each physics step, the sensor casts rays from the prim’s world-space position (plus per-ray origin offsets) along the specified directions. When `rayTimeOffsets` are provided, only the subset of rays whose time offsets fall within the current physics step’s time window are fired, producing a sweeping pattern over multiple steps.

See the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

**Physics raycast sensor properties**

1. `enabled` parameter determines if the sensor is running or not.
2. `numRays` (unsigned int) parameter specifies the authoritative ray count. `rayOrigins` and `rayDirections` must each have exactly this many elements. This is set automatically when using `Raycast.create()` or the `Raycast` authoring constructor.
3. `minRange` parameter specifies the minimum detection range in stage length units. Rays start at `origin + direction * minRange`.
4. `maxRange` parameter specifies the maximum detection range in stage length units.
5. `rayOrigins` parameter specifies per-ray origin translations in the sensor’s local coordinate frame.
6. `rayDirections` parameter specifies per-ray cast direction vectors in the sensor’s local coordinate frame. Vectors are normalized before use.
7. `rayTimeOffsets` parameter specifies per-ray time offsets in seconds. When provided, the sensor fires only rays whose offsets fall within the current physics step, enabling sweeping patterns. The sweep period is `max(rayTimeOffsets)`.
8. `outputFrameOfReference` parameter selects the coordinate frame for hit positions and normals. `SENSOR` returns results in the sensor’s local coordinate frame; `WORLD` returns results in world coordinates.
9. `reportHitPrimPaths` parameter enables resolving the USD prim path of each hit surface.

For the full USD attribute definitions, see the [Raycast Sensor schema reference](Omniverse_and_USD.md).

**Note**

All sensor properties are read once when the simulation starts. Changing attribute values while the simulation is playing has no effect; stop and restart the simulation to pick up changes.

## GUI

### Creating a physics raycast sensor

To create a physics raycast sensor from the GUI:

1. To create a Physics Scene, go to the top Menu Bar and click **Create > Physics > Physics Scene**. Verify that there is now a `PhysicsScene` [Prim](Glossary.md) in the [Stage](Glossary.md) panel on the right.
2. Optionally select a parent prim in the **Stage** panel.
3. Go to the top Menu Bar and click **Create > Sensors > Physics Raycast Sensor** and choose one of the preset configurations:
   - **Solid State Physics Raycast Sensor**: A rectangular grid of rays with configurable horizontal and vertical field of view.
   - **Rotating Physics Raycast Sensor**: Rays distributed across 360 degrees with time offsets that produce a sweeping pattern at 1 Hz.
   - **Beam Curtain Physics Raycast Sensor**: Parallel rays spread vertically for proximity detection.
4. To change the position and orientation of the sensor, select the sensor prim and modify the **Transform** properties under the **Property** tab.
5. To change sensor properties, expand the **Raw USD Properties** section to modify range, ray geometry, and output frame settings.

### Physics raycast sensor example

To run the physics raycast sensor example:

1. Activate **Robotics Examples** tab from **Window** > **Browsers** > **Robotics Examples**.
2. Click **Robotics Examples** > **Sensors** > **Physics Raycast Sensor** > **Load Scene**.
3. Verify that three physics raycast sensors are created: a solid state sensor (green rays), a rotating sensor (blue rays), and a beam curtain sensor (red rays).
4. Press the **Play** button to begin simulating.
5. Observe the debug ray visualization in the viewport and the hit count / min depth readings in the example window.

### OmniGraph workflow

The following is a tutorial on using OmniGraph to read and visualize physics raycast sensor data.

#### Scene setup

1. Create a Physics Scene by **Create > Physics > Physics Scene**.
2. Add collision geometry (e.g., **Create > Mesh > Cube** and apply **Add > Physics > Colliders Preset**).
3. Add a ground plane by **Create > Physics > GroundPlane**.
4. Create a physics raycast sensor by **Create > Sensors > Physics Raycast Sensor > Solid State Physics Raycast Sensor**.

#### OmniGraph setup

To set up the OmniGraph to collect readings from this sensor:

1. Create a new action graph by navigating to **Window > Graph Editors > Action Graph**, and selecting **New Action Graph** in the new tab that opens.

2. Add the following nodes to the graph:
   - **On Playback Tick** (`omni.graph.action.OnPlaybackTick`): Executes the graph every simulation timestep.
   - **Isaac Read Physics Raycast Sensor** (`isaacsim.sensors.physics.IsaacReadRaycastSensor`): Reads the physics raycast sensor. In the **Property** tab, set `Physics Raycast Sensor Prim` to the path of your sensor prim (e.g., `/World/Sensors/Solid_State_Physics_Raycast_Sensor`).
   - **Debug Draw RayCast** (`isaacsim.util.debug_draw.DebugDrawRayCast`): Visualizes the rays in the viewport.

3. Configure the **Debug Draw RayCast** node:
   - Set `inputs:doTransform` to **False**. The read node already provides world-space beam origins and endpoints; applying an additional transform will produce incorrect visualization.

4. Connect the nodes with **all five** required connections:
   - **On Playback Tick** `outputs:tick` → **Isaac Read Physics Raycast Sensor** `inputs:execIn`
   - **Isaac Read Physics Raycast Sensor** `outputs:execOut` → **Debug Draw RayCast** `inputs:exec`
   - **Isaac Read Physics Raycast Sensor** `outputs:beamOrigins` → **Debug Draw RayCast** `inputs:beamOrigins`
   - **Isaac Read Physics Raycast Sensor** `outputs:beamEndPoints` → **Debug Draw RayCast** `inputs:beamEndPoints`
   - **Isaac Read Physics Raycast Sensor** `outputs:numRays` → **Debug Draw RayCast** `inputs:numRays`

   **Important**

   The `numRays` connection is required. Without it, the Debug Draw node defaults to 0 rays and renders nothing. Similarly, `doTransform` must be set to False because the beam origins and endpoints from the read node are already in world coordinates.

5. Press the **Play** button. If set up correctly, ray lines appear from the sensor to hit points in the viewport.

#### Programmatic OmniGraph setup

The same graph can be created programmatically using `og.Controller`:

```python
# Programmatic OmniGraph setup: Physics Raycast Sensor + Debug Draw visualization
import omni.graph.core as og

sensor_prim_path = "/World/Sensors/Solid_State_Physics_Raycast_Sensor"

action_graph, _, _, _ = og.Controller.edit(
    {"graph_path": "/World/ActionGraph", "evaluator_name": "execution"},
    {
        og.Controller.Keys.CREATE_NODES: [
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("ReadRaycast", "isaacsim.sensors.physics.IsaacReadRaycastSensor"),
            ("DebugDraw", "isaacsim.util.debug_draw.DebugDrawRayCast"),
        ],
        og.Controller.Keys.SET_VALUES: [
            ("ReadRaycast.inputs:raycastSensorPrim", sensor_prim_path),
            ("DebugDraw.inputs:doTransform", False),
        ],
        og.Controller.Keys.CONNECT: [
            ("OnPlaybackTick.outputs:tick", "ReadRaycast.inputs:execIn"),
            ("ReadRaycast.outputs:execOut", "DebugDraw.inputs:exec"),
            ("ReadRaycast.outputs:beamOrigins", "DebugDraw.inputs:beamOrigins"),
            ("ReadRaycast.outputs:beamEndPoints", "DebugDraw.inputs:beamEndPoints"),
            ("ReadRaycast.outputs:numRays", "DebugDraw.inputs:numRays"),
        ],
    },
)
```

**Note**

Key differences from a naive setup that may cause visualization to fail:

- **``doTransform`` must be False**: The read node outputs world-space coordinates. The Debug Draw node’s `doTransform` input applies an additional matrix transform by default, which displaces the rays to incorrect positions.
- **``numRays`` must be connected**: Without this, the draw node doesn’t know how many rays to render and defaults to zero.
- **Execution chain must be complete**: `execIn` → `execOut` → `exec` ensures the draw node fires after the read node has populated its outputs.

## Publishing ROS 2 point clouds

Enable `isaacsim.ros2.bridge` and add an `isaacsim.sensors.physics.IsaacExtractRaycastSensorPointCloud` node and an `isaacsim.ros2.bridge.ROS2PublishPointCloud` node to an Action Graph. Set the extractor’s `raycastSensorPrim` input to the sensor prim and connect **On Playback Tick** `outputs:tick` to the extractor’s `inputs:execIn`. Create and configure the sensor while stopped, then press **Play**; after adding or changing sensors, stop and play again so the backend discovers and initializes them. Connect the extractor outputs to the publisher inputs as follows:

| Extractor output | Publisher input |
| --- | --- |
| `execOut` | `execIn` |
| `dataPtr` | `dataPtr` |
| `bufferSize` | `bufferSize` |
| `cudaDeviceIndex` | `cudaDeviceIndex` |
| `height` | `height` |
| `width` | `width` |
| `isDense` | `isDense` |
| `sensorTime` | `timeStamp` |

For a rectangular ray pattern, set the extractor’s `height` to the number of rows and `width` to the number of columns. A width of zero infers the column count from the ray count and height. The dimensions must describe all rays exactly. The sensor stores a flat ray sequence, so configure the dimensions to match the order in which you authored the rays. The default height of one publishes an unorganized cloud.

The extractor converts positions from stage units to meters and preserves the sensor’s `outputFrameOfReference`. Set the publisher’s `frameId` to the corresponding sensor or world frame. Missed rays remain at their original indices as `(0, 0, 0)` points, and `isDense` is false. The native raycast sensor supplies CPU buffers; the extractor passes a host pointer to the C++ publisher without a Python array conversion.

For other point-cloud sources, the publisher’s `height`, `width`, and `isDense` inputs also apply to CPU arrays, host pointers, and CUDA pointers. Defaults preserve the existing one-row, dense output. Setting `isDense` to false preserves supplied invalid values, including NaNs, without filtering or replacing points.

## Standalone Python

### Creating a physics raycast sensor

For the example snippets below, prepare the scene using the following snippet by adding a `PhysicsScene`, collision geometry, and a sensor parent `Xform`.

```python
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()

UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

UsdPhysics.Scene.Define(stage, Sdf.Path("/World/PhysicsScene"))

ground = UsdGeom.Cube.Define(stage, "/World/GroundPlane")
ground.GetSizeAttr().Set(1.0)
ground.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
ground.AddScaleOp().Set(Gf.Vec3f(50, 50, 0.1))
UsdPhysics.CollisionAPI.Apply(ground.GetPrim())

wall = UsdGeom.Cube.Define(stage, "/World/Obstacles/Wall")
wall.GetSizeAttr().Set(1.0)
wall.AddTranslateOp().Set(Gf.Vec3d(5, 0, 1.5))
wall.AddScaleOp().Set(Gf.Vec3f(0.2, 8, 3))
UsdPhysics.CollisionAPI.Apply(wall.GetPrim())

UsdGeom.Xform.Define(stage, "/World/Sensors")
```

#### Using the Python API

Physics raycast sensors are created with `Raycast.create()` (the authoring class) and the returned authoring object is wrapped with `RaycastSensor` for runtime data access. You must provide `ray_origins` and `ray_directions` arrays of the same length. The path must include the parent prim path.

```python
import math

from isaacsim.sensors.experimental.physics import Raycast, RaycastSensor

# Generate a simple grid of ray directions for a solid state physics raycast sensor.
h_count, v_count = 10, 5
h_fov, v_fov = 60.0, 20.0
origins = []
directions = []
for vi in range(v_count):
    v_angle = math.radians(-v_fov / 2 + v_fov * vi / max(v_count - 1, 1))
    for hi in range(h_count):
        h_angle = math.radians(-h_fov / 2 + h_fov * hi / max(h_count - 1, 1))
        dx = math.cos(v_angle) * math.cos(h_angle)
        dy = math.cos(v_angle) * math.sin(h_angle)
        dz = math.sin(v_angle)
        origins.append([0.0, 0.0, 0.0])
        directions.append([dx, dy, dz])

sensor = RaycastSensor(
    Raycast.create(
        "/World/Sensors/Physics_Raycast_Sensor",
        min_range=0.4,
        max_range=100.0,
        ray_origins=origins,
        ray_directions=directions,
        output_frame="WORLD",
        translations=[[0.0, 0.0, 1.5]],
    )
)
```

#### Using time offsets

To create a sensor with a sweeping pattern, provide `ray_time_offsets`. Rays are only fired when their time offset falls within the current physics step’s time window. The sweep period equals `max(ray_time_offsets)`.

```python
import math

from isaacsim.sensors.experimental.physics import Raycast, RaycastSensor

# Generate rays for a rotating physics raycast sensor with time offsets.
# Each azimuthal column is assigned a time offset within the sweep period.
# Only rays whose offsets fall in the current physics step are fired.
v_count = 8
azimuth_steps = 36
v_fov = 30.0
rotation_rate = 1.0
period = 1.0 / rotation_rate

origins = []
directions = []
time_offsets = []
for ai in range(azimuth_steps):
    h_angle = math.radians(360.0 * ai / azimuth_steps)
    t_offset = period * ai / azimuth_steps
    for vi in range(v_count):
        v_angle = math.radians(-v_fov / 2 + v_fov * vi / max(v_count - 1, 1))
        dx = math.cos(v_angle) * math.cos(h_angle)
        dy = math.cos(v_angle) * math.sin(h_angle)
        dz = math.sin(v_angle)
        origins.append([0.0, 0.0, 0.0])
        directions.append([dx, dy, dz])
        time_offsets.append(t_offset)

sensor = RaycastSensor(
    Raycast.create(
        "/World/Sensors/Rotating_Physics_Raycast_Sensor",
        min_range=0.4,
        max_range=100.0,
        ray_origins=origins,
        ray_directions=directions,
        ray_time_offsets=time_offsets,
        output_frame="WORLD",
        translations=[[0.0, 0.0, 1.5]],
    )
)
```

### Using the RaycastSensor runtime

The `RaycastSensor` class wraps an existing `Raycast` authoring object or an existing `IsaacRaycastSensor` prim for runtime data access. Configure and create new prims with `Raycast.create()`.

```python
from isaacsim.sensors.experimental.physics import Raycast, RaycastSensor

sensor = RaycastSensor(
    Raycast.create(
        "/World/Sensors/My_Sensor",
        ray_origins=[[0, 0, 0], [0, 0, 0]],
        ray_directions=[[1, 0, 0], [0, 1, 0]],
        min_range=0.4,
        max_range=100.0,
        output_frame="WORLD",
    )
)

# After simulation starts:
frame = sensor.get_data()
print(f"Depths: {frame['depths']}")
print(f"Hit positions: {frame['hit_positions']}")
```

### Reading sensor output

The physics raycast sensor is created dynamically on **Play**. Use `RaycastSensor.get_sensor_reading()` to read raw sensor data, or `RaycastSensor.get_data()` for a structured dictionary. The reading includes depths, hit positions, hit normals, and optionally hit prim paths.

The following snippet assumes you have created a sensor prim using one of the snippets [above](Sensors.md).

```python
from isaacsim.sensors.experimental.physics import Raycast, RaycastSensor

sensor = RaycastSensor(
    Raycast.create(
        "/World/Sensors/Physics_Raycast_Sensor",
        ray_origins=[[0.0, 0.0, 0.0]],
        ray_directions=[[1.0, 0.0, 0.0]],
    )
)
reading = sensor.get_sensor_reading()

if reading.is_valid:
    print(f"Ray count: {reading.ray_count}")
    print(f"Depths: {reading.depths}")
    print(f"Hit positions: {reading.hit_positions}")
    print(f"Hit normals: {reading.hit_normals}")
```

The `get_sensor_reading()` function returns a `RaycastSensorReading` object with the following properties:

- `is_valid`: Whether the reading contains valid data.
- `ray_count`: Number of rays in the reading.
- `time`: Simulation time of this reading in seconds.
- `depths`: Per-ray hit distances in stage length units. Rays that miss return `maxRange`.
- `hit_positions`: Per-ray hit positions as an Nx3 array, in the frame specified by `outputFrameOfReference`.
- `hit_normals`: Per-ray surface normals at hit points as an Nx3 array.
- `hit_prim_paths`: Per-ray USD prim paths of hit surfaces (only populated when `reportHitPrimPaths` is enabled).
- `ray_origins_world`: Per-ray world-space origins as an Nx3 array.
- `ray_end_points_world`: Per-ray world-space end points as an Nx3 array (useful for debug visualization).

The `get_data()` function returns a structured dictionary with `depths`, `hit_positions`, `hit_normals`, `hit_prim_paths`, `time`, and `physics_step`. `ray_origins_world` and `ray_end_points_world` are only available on the raw `get_sensor_reading()` result.

### API documentation

See the [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.sensors.experimental.physics/docs/index.html) for complete usage information.

---

<!-- page: sensors/isaacsim_sensors_physx | PhysX SDK sensors -->

# PhysX SDK sensors

Tool Reference

Isaac Sim’s PhysX SDK sensors use raycasts provided by the [PhysX SDK](https://nvidia-omniverse.github.io/PhysX/physx/5.3.0/) to measure the range between objects in the simulation.

These sensors output the exact measurements from PhysX SDK. By default, the highest rate that the sensors can output data is the render rate.

The PhysX SDK sensors are organized in the `isaacsim.sensors.physx` extension.

Deprecated since version 6.0: The `isaacsim.sensors.physx` extension is deprecated. Use `isaacsim.sensors.experimental.physics` instead, which provides the `RaycastSensor` as the replacement for PhysX-based range sensors. See the [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.sensors.experimental.physics/docs/index.html) for the replacement APIs. See individual sensor pages below for specific migration guidance.

Isaac Sim supports the following PhysX SDK sensors:

- [PhysX SDK generic sensor](Sensors.md)
- [PhysX SDK lidar](Sensors.md)
- [PhysX SDK lightbeam sensor](Sensors.md)
- [Proximity sensor](Sensors.md)

---

<!-- page: sensors/isaacsim_sensors_physx_generic | PhysX SDK generic sensor -->

# PhysX SDK generic sensor

Tool Reference

Deprecated since version 6.0: The PhysX SDK sensor extensions (`isaacsim.sensors.physx`) are deprecated. Use `isaacsim.sensors.experimental.physics.RaycastSensor` as the replacement. See [PhysX Generic Sensor](Release_Notes.md) for step-by-step migration instructions, or the [isaacsim.sensors.experimental.physics API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.sensors.experimental.physics/docs/index.html) for the replacement APIs.

The PhysX SDK generic sensor in Isaac Sim uses PhysX SDK raycasts to measure depth between two prims. It demonstrates how to build a PhysX SDK-based sensor in Isaac Sim to measure ground truth depth.

See the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

## GUI

### PhysX SDK generic sensor example

To run the PhysX SDK generic sensor example:

1. Activate **Robotics Examples** tab from **Window** > **Browsers** > **Robotics Examples**.
2. Click **Robotics Examples** > **Sensors** > **Custom Pattern Range Sensor**.
3. Press the **Load Sensor** button.
4. Press the **Load Scene** button.
5. Press the **Set Sensor Pattern** button to load the example sensor pattern.
6. Press the **Open Source Code** button to view the source code. The source code illustrates how to create, add, and control the sensor using the Python API.
7. Press the **Play** button to begin simulating.

1. To visualize the pattern, save the image imprinted on the wall from the rays that hit it. Select or type the desired output directory and press **Save Pattern Image**. Open the saved image file and verify that you have a zigzag pattern.

### Script Editor

The following sections describe how to customize the PhysX SDK generic sensor through the **Script Editor**, opened from **Window > Script Editor**.

**Customizing scanning pattern**

To customize scanning patterns, fill or modify these parameters:

- **streaming:** Set to `True` if streaming data continuously, `False` if sending a batch of data once in the beginning and repeating it.
- **sampling_rate:** Number of scans per second.
- **batch_size:** The number of scans each batch of data contains. The size must be large enough to run a few rendering frames without running out. For example, if you scan at 2400 scans per second and render at 120 fps, each frame renders 20 scans. If you send a batch size of 12000, you can render 600 frames, or five seconds at 120 fps, before you run out of data. If `batch_size` is less than `sampling_rate/fps`, the sensor scans at a rate that equals `batch_size` per frame, which likely means you scan slower than desired.
- **sensor_pattern:** An Nx2 NumPy array. N is `batch_size`, and the columns are [azimuth, zenith] angles of each scanning ray. Azimuth is the ray’s horizontal angle measured from the x-axis, and zenith angle is the vertical angle measured from the z-axis.
- **origin_offsets:** Optional Nx3 NumPy array. N is the batch size, and each row is the individual ray’s offset from origin in [x, y, z] coordinates.

**Example scanning patterns**

Review the example code to see how to produce the zigzag scanning pattern. The pattern in the example is generated programmatically inside the same script that runs the example. Click on the **Open Source Code** icon in the upper right-hand corner of the example window and open the Python source code for this example.

There are two test patterns in the script, one for testing continuous streaming data mode, the other one for testing a repeating pattern mode.

**Streaming generated pattern**

The pattern is sweeping horizontally 10 times for each round of up and down, resulting in the zigzag.

```python
def _test_streaming_data(self):
    batch_size = int(1e6)
    half_batch = int(batch_size / 2)
    frequency = 10
    N_pts = int(batch_size / frequency / 2)
    azimuth = np.tile(
        np.append(np.linspace(-np.pi / 4, np.pi / 4, N_pts), np.linspace(np.pi / 4, -np.pi / 4, N_pts)), frequency
    )
    zenith = np.append(np.linspace(-np.pi / 4, np.pi / 4, half_batch), np.linspace(np.pi / 4, -np.pi / 4, half_batch))
    self.sensor_pattern = np.stack((azimuth, zenith))
```

Origin offset is optional. For the example, a small random offset was added, as seen below. For no offsets, you can either use an array of zeros or skip setting the `origin_offsets` parameter.

```python
import numpy as np

# individual rays can have an offset at the origin
# adding random offsets to the origin for the example pattern
self.origin_offsets = 5 * np.random.random((batch_size, 3))
# self.origin_offsets = np.zeros((batch_size,3))                  # no offsets
```

**Streaming pattern through file**

If you do not have a programmatic way to generate the scanning pattern from scratch, or if you do not want to disclose the generation method of the scanning pattern, you can also import data from the file. The example below shows importing data from a `.csv` file and converting it to match the format of the **sensor_pattern** parameter.

```python
import numpy as np

## import data from file
sensor_pattern = np.loadtxt("filename.csv", delimiter=",")
batch_size = np.shape(sensor_pattern)[0]
sensor_pattern = np.deg2rad(sensor_pattern).T.copy()  ##  MUST USE .copy()
```

**Repeating pattern**

To better visualize the repetitiveness of the pattern, you use a zigzag motion, but this time instead a smooth movement going up and down, it is split into two modes, one set scanning high and the other set scanning low. If correctly executed, verify that it repeats itself without any additional data being pulled in.

To change the example to run in non-streaming mode, set `self._streaming = False` and save the change. Verify that it then automatically uses the following code to generate the pattern. Wait for the example to restart and reload before trying to run it.

```python
def _test_repeating_data(self):

    batch_size = int(1e6)
    half_batch = int(batch_size / 2)
    frequency = 10
    N_pts = int(batch_size / frequency / 2)
    azimuth = np.tile(
        np.append(np.linspace(-np.pi / 4, np.pi / 4, N_pts), np.linspace(np.pi / 4, -np.pi / 4, N_pts)), frequency
    )
    zenith = np.append(-0.5 * np.ones(half_batch), 0.5 * np.ones(half_batch))
    sensor_pattern = np.stack((azimuth, zenith))

    origin_offsets = 0.05 * np.random.random((batch_size, 3))
```

**Setting scanning pattern**

When the sensor processes each batch of `[azimuth, zenith]` pairs and is about to run out of data, it sets `send_next_batch()` to `True`. You can then send the next batch through `set_next_batch_rays(prim_path, sensor_pattern)`, plus `set_next_batch_offsets(prim_path, sensor_pattern)` if there are origin offsets, as shown below.

```python
def _on_editor_step(self, step):
    if not self._timeline.is_playing():
        return

    if self._timeline.is_playing():
        if self._generic:
            if self._pattern_set:
                if self._sensor.send_next_batch(
                    self._genericPath
                ):  # send_next_batch will turn True if the sensor is running out data and needs more
                    self._sensor.set_next_batch_rays(
                        self._genericPath, self.sensor_pattern
                    )  # set the next batch data using set_next_batch_rays()
                    self._sensor.set_next_batch_offsets(
                        self._genericPath, self.origin_offsets
                    )  # (Optional) add individual ray offsets if there are any
```

---

<!-- page: sensors/isaacsim_sensors_physx_lidar | PhysX SDK lidar -->

# PhysX SDK lidar

Tool Reference

Deprecated since version 6.0: The PhysX SDK Lidar sensor (`isaacsim.sensors.physx`) is deprecated. Use `isaacsim.sensors.experimental.physics.RaycastSensor` as the replacement, which provides configurable raycast-based sensing. See [PhysX Lidar](Release_Notes.md) for step-by-step migration instructions, or the [isaacsim.sensors.experimental.physics API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.sensors.experimental.physics/docs/index.html) for the replacement APIs.

The PhysX SDK lidar sensor in Isaac Sim uses PhysX SDK raycasts to simulate a Lidar. You can set horizontal and vertical beam resolution, rotation rate, and other Lidar parameters; the PhysX SDK lidar then reports depth information from each beam. The PhysX SDK lidar cannot interact with non-visual materials, and it always reports ground truth information. For example, the Lidar measures depth of a transparent object with respect to the Lidar, even if a beam would normally pass through the transparent object in real life.

See the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

## GUI

### PhysX SDK lidar sensor example

To run the example:

1. Activate `Robotics Examples` tab from **Window** > **Browsers** > **Robotics Examples**.
2. Click **Robotics Examples** > **Sensors** > **Physx Lidar Sensor**.
3. Press the **Load Sensor** button.
4. Press the **Load Scene** button.
5. Press the **Open Source Code** button to view the source code. The source code illustrates how to add and control the sensor using the Python API.
6. Press the **Play** button to begin simulating.

### Adding a PhysX SDK lidar sensor to a simulation

#### Scene setup

Begin setting up the scene by creating a `PhysicsScene` and a `PhysX Lidar` in the environment:

1. To create a Physics Scene, go to the top Menu Bar and click **Create > Physics > Physics Scene**. Verify that there is now a `PhysicsScene` [Prim](Glossary.md) in the [Stage](Glossary.md) panel on the right.
2. To create a Lidar, go to the top Menu Bar and click **Create > Sensors > PhysX Lidar > Rotating**. Next, set the Lidar properties for rotation and visualization:
3. Select the newly created Lidar prim from the [Stage](Glossary.md) panel.
4. After selecting it, the **Property** panel in the lower left populates with all available Lidar properties.
5. Scroll down in the **Property** panel to the **Raw USD Properties** section.
6. Enable the **drawLines** checkbox to enable line rendering.
7. Set the revolutions per second to `1 Hz` by setting `rotationRate` to `1.0`.
   - To fire LIDAR rays in all directions at once, set the `rotationRate` to `0.0`.

**Note**

You can update all of the Lidar parameters on the fly while the stage is running. When the rotation rate reaches zero or less, the Lidar prim casts rays in all directions based on your FOV and resolution.

#### Set up collision detection

The Lidar can only detect objects with **Collisions Enabled**. Add an object for the Lidar to detect:

1. Go to the top Menu Bar and click **Create > Mesh > Cube**.
2. Translate the cube to `(2, 0, 0)`.

Next, add a Physics Collider to the Cube:

1. With the Cube selected, go to the **Property** panel and click the **+ Add** button.
2. Select **+ Add > Physics > Collider**.

- Use the mouse to move the Cube around the scene and see how the Lidar rays interact with the geometry.

#### Attach a Lidar to geometry

For most use cases, attach Lidars to more complex assemblies, such as cars or robots. Use a Cylinder as a placeholder for a more complex prim. Add a Cylinder to the scene and nest the Lidar prim under it:

1. Right click in the viewport and select **Create > Mesh > Cylinder**.
2. Set the translation of the Cylinder to `(0, 0, 0)`.
3. In the [Stage](Glossary.md) panel, drag-and-drop the `LIDAR` prim onto the `Cylinder`.
4. This makes the `Cylinder` the parent of the `LIDAR`. When the `Cylinder` moves, the `LIDAR` moves with it. All information reported by the LIDAR is now relative to the `Cylinder`.
5. Add an offset to `LIDAR` to precisely position it relative to the `Cylinder`. Select the `LIDAR` prim from the [Stage](Glossary.md) and move it to `(0.5, 0.5, 0)`.
6. Move the `Cylinder` around the environment. The LIDAR maintains this relative transform.
7. Re-select the `LIDAR` prim and reset its `Translate` value to its default setting `(0, 0, 0)`.

#### Attach a Lidar to a moving robot

You can attach a LIDAR prim to a robot. You can use the Clearpath Dingo-D (DD100) robot as an example.

1. Create a new stage and add a ground plane using **Create > Physics > Ground Plane**.
2. Open the Isaac Sim **Content Browser**, navigate to `Robots/Clearpath/DD100/dd100.usda`, and drag it into the stage at `/World/dd100`.
3. Select the robot and set its **Sensors** variant to **Disabled**. The base asset does not load ROS graphs by default.
4. Open the left wheel joint at `/World/dd100/Physics/front_left_wheel_joint`, scroll down on the property panel, and set the *Target Velocity* to *350*.
5. Repeat the same process for the right wheel joint at `/World/dd100/Physics/front_right_wheel_joint`.
6. Press **Play** and the DD100 robot drives forward automatically.
7. Create a `LIDAR` by going to the top Menu Bar and clicking **Create > Sensors > PhysX LIDAR > Rotating**. The `LIDAR` prim is created as a child of the selected prim.
8. In the [Stage](Glossary.md) panel, select your `LIDAR` prim and drag it onto `/World/dd100/Geometry/base_link/chassis_link`.
9. Set the translation of the PhysX lidar to *0.0, 0.0, 0.38* to move it to the correct location.
10. Enable draw lines and set the rotation rate to zero for easier debugging.

### Script Editor

Use the Lidar Python API to create, control, and query the sensor through scripts and extensions. Use the **Script Editor** and Python API to retrieve data from the Lidar’s last sweep:

1. Go to the top menu bar and click **Window > Script Editor** to open the **Script Editor** window.
2. Add the necessary imports:

```python
import asyncio  # Used to run sample asynchronously to not block rendering thread

import omni  # Provides the core omniverse APIs
from isaacsim.sensors.physx import _range_sensor  # Imports the python bindings to interact with Lidar sensor
from pxr import Gf, UsdGeom, UsdPhysics  # pxr usd imports used to create the cube
```

3. Grab the Stage, Simulation Timeline, and LIDAR interface:

```python
import omni

stage = omni.usd.get_context().get_stage()  # Used to access Geometry
timeline = omni.timeline.get_timeline_interface()  # Used to interact with simulation
lidarInterface = _range_sensor.acquire_lidar_sensor_interface()  # Used to interact with the LIDAR

# These commands are the Python-equivalent of the first half of this tutorial
omni.kit.commands.execute("AddPhysicsSceneCommand", stage=stage, path="/World/PhysicsScene")
lidarPath = "/LidarName"
result, prim = omni.kit.commands.execute(
    "RangeSensorCreateLidar",
    path=lidarPath,
    parent="/World",
    min_range=0.4,
    max_range=100.0,
    draw_points=False,
    draw_lines=True,
    horizontal_fov=360.0,
    vertical_fov=30.0,
    horizontal_resolution=0.4,
    vertical_resolution=4.0,
    rotation_rate=0.0,
    high_lod=False,
    yaw_offset=0.0,
    enable_semantics=False,
)
```

4. Create an obstacle for the LIDAR:

```python
from isaacsim.core.experimental.utils.stage import get_current_stage
from pxr import Gf, UsdGeom, UsdPhysics

stage = get_current_stage()
CubePath = "/World/CubeName"  # Create a Cube
cubeGeom = UsdGeom.Cube.Define(stage, CubePath)
cubePrim = stage.GetPrimAtPath(CubePath)
cubeGeom.AddTranslateOp().Set(Gf.Vec3f(2.0, 0.0, 0.0))  # Move it away from the LIDAR
cubeGeom.CreateSizeAttr(1)  # Scale it appropriately
collisionAPI = UsdPhysics.CollisionAPI.Apply(cubePrim)  # Add a Physics Collider to it
```

5. Get the LIDAR data:

   The Lidar needs one simulation frame to get data for the first frame, so start the simulation by calling `timeline.play`, wait for a frame to complete, and then pause simulation using `timeline.pause()` to populate the depth buffers in the Lidar. Because the simulation is running asynchronously with our script, use `asyncio` and `ensure_future` to wait for our script to complete calling `timeline.pause()` is optional, data from the sensor can be gathered anytime while simulating.

   ```python
   import asyncio
   
   import omni.timeline
   
   
   async def get_lidar_param():  # Function to retrieve data from the LIDAR
       await omni.kit.app.get_app().next_update_async()  # wait one frame for data
       timeline.pause()  # Pause the simulation to populate the LIDAR's depth buffers
       depth = lidarInterface.get_linear_depth_data("/World" + lidarPath)
       zenith = lidarInterface.get_zenith_data("/World" + lidarPath)
       azimuth = lidarInterface.get_azimuth_data("/World" + lidarPath)
       print("depth", depth)  # Print the data
       print("zenith", zenith)
       print("azimuth", azimuth)
   
   
   timeline = omni.timeline.get_timeline_interface()
   timeline.play()  # Start the Simulation
   asyncio.ensure_future(get_lidar_param())  # Only ask for data after sweep is complete
   ```

6. Run the full script:

**Expand to display full code**

```python
# provides the core omniverse APIs
# used to run sample asynchronously to not block rendering thread
import asyncio

import omni

# import the python bindings to interact with Lidar sensor
from isaacsim.sensors.physx import _range_sensor

# pxr usd imports used to create cube
from pxr import Gf, UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()
lidarInterface = _range_sensor.acquire_lidar_sensor_interface()
timeline = omni.timeline.get_timeline_interface()
omni.kit.commands.execute("AddPhysicsSceneCommand", stage=stage, path="/World/PhysicsScene")
lidarPath = "/LidarName"
result, prim = omni.kit.commands.execute(
    "RangeSensorCreateLidar",
    path=lidarPath,
    parent="/World",
    min_range=0.4,
    max_range=100.0,
    draw_points=False,
    draw_lines=True,
    horizontal_fov=360.0,
    vertical_fov=30.0,
    horizontal_resolution=0.4,
    vertical_resolution=4.0,
    rotation_rate=0.0,
    high_lod=False,
    yaw_offset=0.0,
    enable_semantics=False,
)

CubePath = "/World/CubeName"
cubeGeom = UsdGeom.Cube.Define(stage, CubePath)
cubePrim = stage.GetPrimAtPath(CubePath)
cubeGeom.AddTranslateOp().Set(Gf.Vec3f(2.0, 0.0, 0.0))
cubeGeom.CreateSizeAttr(1)
collisionAPI = UsdPhysics.CollisionAPI.Apply(cubePrim)


async def get_lidar_param():
    await omni.kit.app.get_app().next_update_async()
    timeline.pause()
    depth = lidarInterface.get_linear_depth_data("/World" + lidarPath)
    zenith = lidarInterface.get_zenith_data("/World" + lidarPath)
    azimuth = lidarInterface.get_azimuth_data("/World" + lidarPath)
    print("depth", depth)
    print("zenith", zenith)
    print("azimuth", azimuth)


timeline.play()
asyncio.ensure_future(get_lidar_param())
```

Verify that you have the following:

#### Segment a Point Cloud

This code snippet shows how to add semantic labels to the depth data for segmenting its resulting point cloud.

```python
import asyncio  # Used to run sample asynchronously to not block rendering thread

import omni  # Provides the core omniverse APIs
from isaacsim.sensors.physx import _range_sensor  # Imports the python bindings to interact with Lidar sensor
from pxr import Gf, Semantics, UsdGeom, UsdPhysics  # pxr usd imports used to create cube

stage = omni.usd.get_context().get_stage()  # Used to access Geometry
timeline = omni.timeline.get_timeline_interface()  # Used to interact with simulation
lidarInterface = _range_sensor.acquire_lidar_sensor_interface()  # Used to interact with the LIDAR
# These commands are the Python-equivalent of the first half of this tutorial
omni.kit.commands.execute("AddPhysicsSceneCommand", stage=stage, path="/World/PhysicsScene")
lidarPath = "/LidarName"
# Create Lidar prim
result, prim = omni.kit.commands.execute(
    "RangeSensorCreateLidar",
    path=lidarPath,
    parent="/World",
    min_range=0.4,
    max_range=100.0,
    draw_points=True,
    draw_lines=False,
    horizontal_fov=360.0,
    vertical_fov=60.0,
    horizontal_resolution=0.4,
    vertical_resolution=0.4,
    rotation_rate=0.0,
    high_lod=True,
    yaw_offset=0.0,
    enable_semantics=True,
)
UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World" + lidarPath)).SetTranslate((2.0, 0.0, 0.0))

# Create a cube, sphere, add collision and different semantic labels
primType = ["Cube", "Sphere"]
for i in range(2):
    prim = stage.DefinePrim("/World/" + primType[i], primType[i])
    UsdGeom.XformCommonAPI(prim).SetTranslate((-2.0, -2.0 + i * 4.0, 0.0))
    UsdGeom.XformCommonAPI(prim).SetScale((1, 1, 1))
    collisionAPI = UsdPhysics.CollisionAPI.Apply(prim)

    # Add semantic label
    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem.CreateSemanticTypeAttr()
    sem.CreateSemanticDataAttr()
    sem.GetSemanticTypeAttr().Set("class")
    sem.GetSemanticDataAttr().Set(primType[i])


# Get point cloud and semantic id for Lidar hit points
async def get_lidar_param():
    await asyncio.sleep(1.0)
    timeline.pause()
    pointcloud = lidarInterface.get_point_cloud_data("/World" + lidarPath)
    semantics = lidarInterface.get_prim_data("/World" + lidarPath)

    print("Point Cloud", pointcloud)
    print("Semantic ID", semantics)


timeline.play()  # Start the Simulation
asyncio.ensure_future(get_lidar_param())  # Only ask for data after sweep is complete
```

The main differences between this example and the previous are as follows:

1. The LIDAR’s `enable_semantics` flag is set to `True` on creation.
2. The Cube and Sphere prims have different `semantic labels`.
3. Use `get_point_cloud_data` and `get_prim_data` to retrieve the point cloud data and semantic IDs.

The segmented point cloud from the Lidar sensor looks like the image below:

---

<!-- page: sensors/isaacsim_sensors_physx_lightbeam | PhysX SDK lightbeam sensor -->

# PhysX SDK lightbeam sensor

Tool Reference

Deprecated since version 6.0: The PhysX SDK sensor extensions (`isaacsim.sensors.physx`) are deprecated. Use `isaacsim.sensors.experimental.physics.RaycastSensor` as the replacement for raycast-based sensing. For lightbeam/safety-curtain specific functionality, consider using the `RaycastSensor` with appropriate configuration. See [PhysX Lightbeam](Release_Notes.md) for step-by-step migration instructions, or the [isaacsim.sensors.experimental.physics API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.sensors.experimental.physics/docs/index.html) for the replacement APIs.

The PhysX SDK lightbeam sensor in Isaac Sim uses PhysX SDK raycasts to determine if an object has intersected a light beam. You can specify the number of rays and height to create a safety light “curtain” of lightbeam sensors.

See the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of Isaac Sim conventions.

## Examples

- PhysX SDK Lightbeam Sensor example: **Robotics Examples > Sensors > Lightbeam**

To run the example:

1. Activate **Robotics Examples** tab from **Window** > **Browsers** > **Robotics Examples**.
2. Click **Robotics Examples > Sensors > Lightbeam**.
3. Verify that you have a window containing empty data for each lightbeam, which populates with data after you press **Play**. It shows if each beam was hit, the linear depth of the hit, and the exact hit position in `xyz`.
4. Press the **Play** button to begin simulating.
5. Press `SHIFT + LEFT_CLICK` to drag the cube or sensor around and see changes in the readings.

---

<!-- page: sensors/isaacsim_sensors_physx_proximity | Proximity sensor -->

# Proximity sensor

Tool Reference

Deprecated since version 6.0: The Proximity Sensor (`isaacsim.sensors.physx.ProximitySensor`) is part of the deprecated `isaacsim.sensors.physx` extension. For collision detection, consider using the [Contact Sensor](Sensors.md) or physics contact callbacks directly.

The proximity sensor wraps a physics callback that can be attached to any prim in the scene. During simulation execution, the sensor records collisions between the prim it is attached to and other prims in the scene each frame; you can access that data using a callback function.

## Standalone Python

**Note**

The code below uses the deprecated `isaacsim.sensors.physx` extension. See the deprecation notice above for the replacement API.

The following script creates a scene with two cubes and attaches a proximity sensor to one of the cubes. At the start of the simulation, the two cubes overlap and then move apart; the callback function in the script prints the proximity sensor’s output to the screen.

```python
import numpy as np
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import carb
import omni
from isaacsim.core.api.world import World
from isaacsim.core.experimental.objects import Cube, GroundPlane
from isaacsim.core.utils.extensions import enable_extension
from pxr import Sdf, UsdLux, UsdPhysics

# Set up scene
world = World()
GroundPlane("/World/GroundPlane")

# Add lighting
stage = omni.usd.get_context().get_stage()
distantLight = UsdLux.DistantLight.Define(stage, Sdf.Path("/DistantLight"))
distantLight.CreateIntensityAttr(500)

# Add cubes with collision and rigid body for physics simulation
cube_1 = Cube("/cube_1", sizes=1.0, positions=np.array([0.4, 0, 5.0]), colors=np.array([1.0, 0, 0]))
UsdPhysics.CollisionAPI.Apply(cube_1.prims[0])
UsdPhysics.RigidBodyAPI.Apply(cube_1.prims[0])

cube_2 = Cube("/cube_2", sizes=1.0, positions=np.array([-0.4, 0, 5.0]), colors=np.array([0, 0, 1.0]))
UsdPhysics.CollisionAPI.Apply(cube_2.prims[0])
UsdPhysics.RigidBodyAPI.Apply(cube_2.prims[0])

# Enable isaacsim.sensors.physx extension
enable_extension("isaacsim.sensors.physx")
simulation_app.update()

# Attach sensor to cube 1
from isaacsim.sensors.physx import ProximitySensor, clear_sensors, register_sensor

s = ProximitySensor(cube_1.prims[0])
register_sensor(s)


# Add callback to print proximity sensor data
def print_proximity_sensor_data_on_update(_):
    data = s.get_data()
    if "/cube_2" in data:
        # /cube_1 is colliding with /cube_2
        distance = data["/cube_2"]["distance"]
        duration = data["/cube_2"]["duration"]
        carb.log_warn(f"distance: {distance}, duration: {duration}")


# Play simulation
world.add_physics_callback("print_sensor_data", print_proximity_sensor_data_on_update)
simulation_app.update()
simulation_app.update()
world.play()

for i in range(100):
    # Run with a fixed step size
    world.step(render=True)
```

Save the script as `proximity_sensor.py` in your Isaac Sim installation directory, then run it from that directory.

**Linux**

```bash
./python.sh proximity_sensor.py
```

**Windows PowerShell**

```powershell
.\python.bat proximity_sensor.py
```

The proximity sensor prints output like the following. The values can vary between runs.

```text
distance: 0.8995118804137266, duration: 0.03952527046203613
distance: 0.9490971672498862, duration: 0.04244112968444824
distance: 0.9978315307718298, duration: 0.045195579528808594
distance: 1.0952793930211249, duration: 0.00010466575622558594
distance: 1.0952880909233123, duration: 0.004382610321044922
distance: 1.0952874949586842, duration: 0.008539199829101562
distance: 1.095288806188406, duration: 0.012722015380859375
```

After the cubes land, the scene looks like the following image:

---

<!-- page: sensors/index | Sensors -->

# Sensors

Isaac Sim sensor simulation extensions simulate ground truth perception and physics-based sensors and provide a library of realistic sensor models.

- [Camera Sensors](Sensors.md)
- [Authoring a Camera Sensor USD Asset](Sensors.md)
- [RTX Sensors](Sensors.md)
- [Physics-based sensors](Sensors.md)
- [PhysX SDK sensors](Sensors.md)
- [Sensor Assets](Isaac_Sim_Assets.md)
