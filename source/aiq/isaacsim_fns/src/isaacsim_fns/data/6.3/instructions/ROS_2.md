# ROS 2

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- ROS 2 Troubleshooting
- External Interfaces
- ZeroMQ Bridge
- ROS 2 Putting It All Together
- ROS 2
- Overview and Installation
- ROS 2 Reference Architecture
- ROS 2 Tutorial Series
- URDF Import: Turtlebot
- Driving TurtleBot using ROS 2 Messages
- ROS 2 Clock
- ROS 2 Publish Real Time Factor (RTF)
- ROS 2 Cameras
- RTX Lidar Sensors
- ROS 2 Transform Trees and Odometry
- ROS 2 Setting Publish Rates
- Advanced Sensor Topics
- Add Noise to Camera
- Publishing Camera’s Data
- Benchmark Native ROS 2 Image Buffers
- ROS 2 Compressed Images
- RTX Radar Sensors
- Robot Control
- ROS 2 Joint Control: Extension Python Scripting
- ROS 2 Ackermann Controller
- Running a Reinforcement Learning Policy through ROS 2 and Isaac Sim
- ROS 2 Navigation
- Multiple Robot ROS 2 Navigation
- ROS 2 Navigation with Heightmap Importer
- MoveIt 2
- ROS 2 Control
- Bridge Configuration
- ROS 2 Bridge in Standalone Workflow
- ROS 2 Launch
- ROS 2 Simulation Control
- ROS 2 Quality of Service (QoS)
- Automatic ROS 2 Namespace Generation
- NameOverride Attribute
- ROS 2 Stage Variable
- Custom Interfaces
- ROS 2 Generic Publisher and Subscriber
- ROS 2 Generic Server and Client
- ROS 2 Service for Manipulating Prims Attributes
- ROS 2 Python Custom Messages
- ROS 2 Python Custom OmniGraph Node
- ROS 2 Custom C++ OmniGraph Node
- URDF Import and Export
- Help and Reference
- ROS 2 Frequently Asked Questions
- NVIDIA Isaac ROS

<!-- page: ros2_tutorials/help/troubleshooting | ROS 2 Troubleshooting -->

# ROS 2 Troubleshooting

This page consolidates troubleshooting information for ROS 2 components in Isaac Sim.

## Driver/library version mismatch after installing the Lyrical CUDA buffer backend

On Ubuntu 26.04, the public Debian build (`0.1.2-1resolute`) of `ros-lyrical-cuda-buffer-backend` requires `libnvidia-compute-595` version 595.91.07 or newer. The server driver also provides `libcuda.so.1`, but APT can replace its libraries because the dependency names the regular driver package. If the new libraries differ in version from the loaded kernel module, `nvidia-smi` reports `Failed to initialize NVML: Driver/library version mismatch`.

Before installing workspace dependencies with `rosdep`, preview the APT transaction:

```bash
apt-get --simulate install ros-lyrical-cuda-buffer-backend
```

If APT proposes removing NVIDIA driver packages and you need to keep the server driver, cancel the installation and use the [Lyrical Pixi setup](Installation.md) for CUDA buffer transport.

If you can use the regular driver, follow these steps to install the native backend or recover from the mismatch. Driver version 595.112.07 worked with this package on Ubuntu 26.04.

1. If you installed the existing driver with an NVIDIA `.run` installer, uninstall it with `sudo nvidia-uninstall`. Then install Ubuntu’s driver metapackage to get matching kernel and user-space components:

   ```bash
   sudo apt install nvidia-driver-595-open
   ```

2. Reboot to load the matching kernel module. Run `nvidia-smi` and confirm that it lists your GPU.

3. Install the backend with removal protection and check that `nvidia-smi` still lists your GPU before starting Isaac Sim:

   ```bash
   sudo apt-get --no-remove install ros-lyrical-cuda-buffer-backend
   nvidia-smi
   ```

## ROS 2 Multi-Navigation Issues

The ROS 2 Multi-Navigation tutorial has high CPU usage. If you observe instances of robots colliding or experiencing localization issues, it’s likely because the Nav2 stack is unable to properly synchronize with sensor data, resulting in missed controller commands.

To improve Nav2 performance:

Run from the Isaac Sim installation directory in the simulator terminal configured in [ROS 2 installation](Installation.md).

**Linux**

```bash
./isaac-sim.sh --/app/asyncRendering=true --/app/renderFrameTimeout=60 --/app/asyncPhysics=true
```

**Windows (Command Prompt)**

```winbatch
isaac-sim.bat --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge --/app/asyncRendering=true --/app/renderFrameTimeout=60 --/app/asyncPhysics=true
```

See [Multiple Robot ROS 2 Navigation](ROS_2.md) for the Windows Nav2 startup limitations.

## ROS 2 Camera Issues

If your depth image only shows black and white sections, it is likely due to somewhere in the field of view having “infinite” depth, which skews the contrast. Adjust your field of view so that the depth range in the image is limited.

If your RGB camera images appear distorted or have incorrect coloring, check the following:

1. Ensure proper camera parameters are set in the ROS 2 camera publisher node
2. Verify that the render product resolution matches your expected output
3. Check if anti-aliasing settings are affecting the image quality

## MoveIt Integration Issues

If your RViz window is showing a black screen where the robot should be, you can update your mesa driver. Add the following commands to `moveit2_tutorials/doc/how_to_guides/isaac_panda/.docker/Dockerfile` after line 17:

```bash
# update mesa driver
RUN apt update && apt install -y software-properties-common && add-apt-repository ppa:kisak/kisak-mesa && apt install -y mesa-utils
RUN apt -y upgrade
```

## ros2_control (In-Process Controller Manager) Issues

These apply to the `isaacsim.ros2.control` extension, which hosts the ros2_control Controller Manager inside Isaac Sim. See [ROS 2 Control](ROS_2.md) for the full workflow.

- **The** `ros2 control` **command reports “service not available”.** The in-process Controller Manager comes up on the first physics tick after **Play**, not when the script starts. Wait until the robot is visible in the viewport and retry; if you leave the command running, the CLI waits for the service to appear.
- **Controllers disappear after Stop.** Pressing **Stop** tears down the Controller Manager, so `ros2 control list_controllers` returns nothing until you press **Play** and re-activate the controllers. This is expected, not a crash.
- **``update_rate`` higher than the physics rate.** If `update_rate` in the controller YAML exceeds the physics step rate, the Controller Manager clamps it to the physics rate and logs a one-time warning; the controllers keep running at the clamped rate. To run faster, raise the physics step rate.

## ROS 2 TurtleBot Movement Issues

For TurtleBot movement issues, make sure your robot is on the ground. The table has different properties, making it difficult for the robot to move on it.

Potential solutions: 1. Change the properties of either the ground or the wheels 2. Adjust the friction coefficients on the robot’s wheels 3. Verify that the correct controller parameters are being used

## ROS 2 Publish Rate Issues

If you observe publish rates that differ from the target simulation frame rate, first confirm you set the rate coherently using the `SimulationManager.setup_simulation` + `RenderingManager.set_dt` pair documented at [Setting the Simulation Rate](ROS_2.md). Setting only one of the three rate clocks (loop rate, timeline `timeCodesPerSecond`, physics `timeStepsPerSecond`) produces non-obvious slow-motion or fast-forward behavior - see [Architecture: Timeline, Physics, and the Renderer](Sensors.md).

If the rate is set coherently and the issue persists, try:

1. Start Isaac Sim with factory settings to clear persistent simulation frame rate settings. Run from the installation directory in your simulator terminal.

   **Linux**

   ```bash
   ./isaac-sim.sh --reset-user
   ```

   **Windows (Command Prompt)**

   ```winbatch
   isaac-sim.bat --reset-user --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
   ```

2. Check your computer’s CPU usage to identify bottlenecks. If Isaac Sim is exhibiting incredibly high usage, try running with *Fabric* enabled.

If you observe that the */camera_1/rgb/image_raw* topic is publishing at a slower rate than anticipated, it can be because the large size of each image message is causing bottlenecks in network traffic or DDS queue management. To improve the publish rate, try reducing the dimensions of the render product resolution by modifying the dimensions in the render product node attached to the image publisher.

## ROS 2 QoS Profile Issues

The ROS 2 QoS Profile OmniGraph node is unable to save custom profiles unless you manually change the *createProfile* input to “Custom” first before updating the other fields.

When using sensor data with RViz, be aware that all sensors and images in Isaac Sim are being published with [Sensor Data QoS](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html#qos-profiles). If you wish to visualize the images in RViz, expand the image tab, navigate to **Topic > Reliability Policy** and change the policy to *Best Effort*.

## General ROS 2 Issues

1. In certain instances, prolonged execution of the ROS 2 `carter_warehouse_navigation.usd` sample scene or the ROS 2 Joint State publisher with the `franka_alt_fingers.usd` asset can lead to a memory leak.
2. When using OmniGraph nodes with ROS 2, make sure to save your scene after setting up the nodes and before hitting play to ensure all values are correctly set.
3. The ROS 2 Auto Namespace feature does not correctly apply to all nodes in complex hierarchies. Review your node namespaces in ROS 2 command line tools to ensure they’re behaving as expected.

---

<!-- page: external_interfaces/index | External Interfaces -->

# External Interfaces

Tool Reference

External interfaces connect NVIDIA Isaac Sim to external processes and applications, streaming simulation data out and receiving commands back in as an alternative to the ROS 2 bridge.

- [ZeroMQ Bridge](ROS_2.md)

---

<!-- page: external_interfaces/tutorial_zmq_carter_warehouse | ZeroMQ Bridge -->

# ZeroMQ Bridge

Tool Reference

This tutorial walks through an **example** of bridging NVIDIA Isaac Sim to an external Python process using [ZeroMQ](https://zeromq.org/) (ZMQ). It is an alternative to the ROS 2 bridge for cases where you want a lightweight, dependency-free channel to stream simulation data out of Isaac Sim and send commands back in — without running a ROS graph.

The example drives a **Clearpath Dingo-D (DD100)** robot around the Simple Warehouse: NVIDIA Isaac Sim streams the robot’s front camera to a standalone viewer window, and the viewer teleoperates the robot with the keyboard.

**Note**

The publish/subscribe nodes shown here are an **illustrative example**, not a comprehensive bridge. They cover exactly what this example needs — a camera image, a clock, the robot’s pose, and wheel-velocity commands. Treat them as a pattern you can extend with your own message types (see [Extending the Bridge](ROS_2.md)), rather than a complete, general-purpose transport.

## Learning Objectives

In this tutorial, you learn how to:

- Run the ZMQ bridge example scene: stream the DD100 robot’s camera to a standalone window, teleoperate the robot with the keyboard over ZMQ, and read its live clock and world pose in the viewer.
- Understand the publish (send) and subscribe (receive) OmniGraph graphs that make up the bridge.
- Extend the bridge with a new message type.

## How the ZMQ Bridge Works

All of the ZMQ functionality is packaged in a single extension, **isaacsim.zmq.bridge**. Enable it to run the example scene or to build your own ZMQ graph — it pulls in the ZeroMQ socket wrappers and protobuf schemas (*Clock*, *Image*, *Pose*, …) along with the OmniGraph publish/subscribe nodes and the `ZMQCameraHelper` node. See its [API documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.zmq.bridge/docs/index.html).

Every message is a two-frame ZeroMQ multipart message, `[topic, payload]`, where `topic` is a short routing string and `payload` is a serialized protobuf. Each publish node owns a non-blocking `PUSH` socket and each subscribe node owns a `SUB` socket, so there is one socket per node. By default the example uses two ports:

- **5561** — simulation → external process (Isaac Sim publishes; the client `PULL`s).
- **5557** — external process → simulation (the client `PUB`s; Isaac Sim `SUB`scribes).

The topics this example exchanges:

| Topic | Direction | Payload |
| --- | --- | --- |
| `image` | Isaac → client | Front-camera color image |
| `clock` | Isaac → client | Simulation + system time |
| `pose` | Isaac → client | Robot world pose (position + orientation) |
| `joint_command` | client → Isaac | Drive-wheel velocity targets |

**Note**

Additional message types (for example `joint_states` and `update_prim_attribute`) also ship with `isaacsim.zmq.nodes`. Adding a new type is a matter of writing a `.proto` schema and a matching publish/subscribe node — see [Extending the Bridge](ROS_2.md).

## Running the Example

Run this example on Linux. The bundled standalone viewer loads the Linux GLFW shared library.

1. Enable the **isaacsim.zmq.bridge** extension from the **Window > Extensions** manager (search for `isaacsim.zmq.bridge`).

2. Open the example scene by going to the Isaac Sim Content browser and clicking **Isaac Sim > Samples > ZeroMQ > dd100_warehouse_zmq.usda**. The viewport opens on the default perspective camera.

3. Press **Play**.

4. Install the standalone tool’s viewer dependencies (`ovui` + `glfw`) into a separate folder. This is a one-time step. The build’s bundled Python is marked as externally managed, so a plain `pip install` into it is refused. Run this command from the root of the build (the directory containing `python.sh`):

   ```bash
   ./python.sh -m pip install --target ./zmq_viewer_deps -r tools/zmq_bridge/requirements.txt
   ```

5. From the root of the build, launch the standalone server with Isaac Sim’s Python, pointing `PYTHONPATH` at the folder from the previous step:

   ```bash
   PYTHONPATH=./zmq_viewer_deps ./python.sh tools/zmq_bridge/zmq_server.py
   ```

   A window opens showing the robot’s front-camera color stream. To receive and display without sending any commands, pass `--subscribe_only 1`:

   ```bash
   PYTHONPATH=./zmq_viewer_deps ./python.sh tools/zmq_bridge/zmq_server.py --subscribe_only 1
   ```

   **Note**

   The protobuf stubs are located automatically from the Isaac Sim install. If the launcher reports it could not find them, set `ISAAC_ZMQ_PROTO_DIR` to the directory containing `image_pb2.py` before launching:

   ```bash
   export ISAAC_ZMQ_PROTO_DIR=<isaac_sim_root>/exts/isaacsim.zmq.protos/isaacsim/zmq/protos
   ```

6. **Click the client window to focus it**, then drive:

   | Input | Action |
   | --- | --- |
   | `W` / `S` | Drive forward / back |
   | `A` / `D` | Turn left / right |

   The status bar below the image shows the simulation clock, the robot’s world position, and its heading (yaw).

**The standalone client streams the robot’s front camera and teleoperates it over ZMQ; the status bar below the image reports the simulation clock, the robot’s world position, heading, and wheel velocities.**

### Graph Explained

The scene contains two OmniGraph graphs. The **send graph** publishes data out of Isaac Sim:

- **On Playback Tick**: ticks the graph every simulation frame.
- **Isaac Create Render Product**: creates a render product from the robot’s front camera.
- **ZMQ Camera Helper**: attaches the color-image writer to the render product and publishes it on the `image` topic.
- **ZMQ Publish Clock**: publishes the simulation and system time on the `clock` topic.
- **Isaac Read World Pose** → **ZMQ Publish Pose**: reads the robot chassis world transform and publishes it on the `pose` topic.

**Note**

CUDA-IPC is not available on DGX Spark, so the **ZMQ Camera Helper** node’s `useIpc` input must not be turned on there. With it on, the client cannot open the published handle and the image area stays blank.

**The send graph: **On Playback Tick** drives the camera render-product and helper chain along with the clock and pose publishers.**

The **receive graph** applies commands coming back from the client:

- **ZMQ Subscribe Joint Command**: receives wheel-velocity targets on the `joint_command` topic.
- **Isaac Articulation Controller**: applies those velocities to the drive-wheel joints. Its `robotPath` input must point at the **articulation root** (the `chassis_link` prim), not the top-level robot prim. For this scene, use `/World/dd100/Geometry/base_link/chassis_link`.

**The receive graph: **ZMQ Subscribe Joint Command** feeds wheel-velocity targets to the **Articulation Controller**.**

## Extending the Bridge

Extending the bridge means adding a protobuf schema and an OmniGraph node, so you need a source checkout of Isaac Sim from [GitHub](https://github.com/isaac-sim/IsaacSim) that you can rebuild. To stream a new message type, follow the same pattern the example nodes use:

1. Add a `.proto` schema under `source/extensions/isaacsim.zmq.protos/proto/`, then register it in the build: open `source/extensions/isaacsim.zmq.protos/premake5.lua` and add the path to your new file to the `files { ... }` list that feeds `protoc` (alongside `clock.proto`, `image.proto`, and the others). This is what generates the C++ and Python bindings.
2. Add a publish node (for data leaving Isaac Sim) or a subscribe node (for commands coming in) under `source/extensions/isaacsim.zmq.nodes/nodes/`: create an `.ogn` file describing the node’s inputs and outputs and a matching `.cpp` file implementing its `compute`, modeled on an existing pair such as `OgnZMQPublishPose.{ogn,cpp}` or `OgnZMQSubscribeJointCommand.{ogn,cpp}`.
3. Build the repo (`./build.sh`) so `protoc` regenerates the bindings and your new node compiles into the extension.
4. Wire the new node into the send or receive graph, and parse the new topic in your external client.

Because each node owns its own socket and filters by topic, new message types coexist on the same ports without interfering with the existing ones.

## Further Learning

- [Built-In Nodes for Data in and Out](Omnigraph.md) — built-in OmniGraph nodes for moving data into and out of NVIDIA Isaac Sim, useful reference when wiring a custom bridge graph.
- [ROS 2](ROS_2.md) — the ROS 2 bridge, an alternative approach for streaming data to and from external processes.

---

<!-- page: ros2_tutorials/tutorial_series/tutorial_ros2_putting_it_all_together | ROS 2 Putting It All Together -->

# ROS 2 Putting It All Together

## Learning Objectives

In this example, you will use ideas introduced in many other ROS 2 and Isaac Sim tutorials to go from a robot URDF definition to a fully ROS 2-driven robot system.

- Import a URDF robot model into Isaac Sim
- Incorporate physics and collision properties into the robot model
- Attach physically accurate sensors to the model
- Build out publisher and subscribers using code or OmniGraph to connect the robot to the ROS 2 network
- Integrate a navigation stack to enable the robot to move around an environment

This tutorial uses the [Clearpath Robotics Dingo-D](https://clearpathrobotics.com/dingo-indoor-mobile-robot/) as the robot model. It is a differential drive robot made for indoor use.

## Getting Started

### ROS 2 Setup

Platform:

Ros Distro:

**Prerequisites**

- Completed [ROS 2 installation](Installation.md) so that ROS 2 is available and the ROS 2 extension is enabled.
- Enable the `isaacsim.ros2.bridge` Extension in the **Extension Manager** window by navigating to **Window** > **Extensions**.
- Built and sourced the ROS 2 workspace as described in [Build the ROS workspace](Installation.md).

On Windows, all commands in this tutorial use PowerShell syntax. Run them from a PowerShell terminal with the ROS 2 workspace sourced.

**Warning**

This tutorial supports the PhysX SDK backend only; Newton is not supported because these assets use negatively scaled meshes. See [Newton asset compatibility](Physics.md).

## Importing the URDF

Use the [URDF Importer Extension](Importers_and_Exporters.md) to import the robot into Isaac Sim. This involves first generating a URDF, and then publishing it to the `/robot_description` topic.

**Tip**

For a detailed URDF import and physics-tuning walkthrough, see [URDF Import: Turtlebot](ROS_2.md).

### Generate the Robot Description

1. In a ROS-sourced terminal, install the Clearpath Robotics packages and other necessary dependencies.

   ```bash
   sudo apt install ros-$ROS_DISTRO-clearpath-common ros-$ROS_DISTRO-xacro
   ```

   These packages are included with your sourced ROS 2 workspace; no additional install step is required.

2. Set a convenience variable pointing to the `isaacsim_clearpath_nav2` package’s params directory. All generated files will be stored here. Any Clearpath robot configuration will work; this tutorial uses the Dingo-D (`dd100`).

   ```bash
   export ROBOT_PARAMS=$(ros2 pkg prefix isaacsim_clearpath_nav2)/share/isaacsim_clearpath_nav2/params/dd100
   ```

   ```powershell
   $env:ROBOT_PARAMS = "$(ros2 pkg prefix isaacsim_clearpath_nav2)\share\isaacsim_clearpath_nav2\params\dd100"
   ```

3. Copy the sample Dingo-D configuration as `robot.yaml`.

   ```bash
   cp /opt/ros/$ROS_DISTRO/share/clearpath_config/sample/dd100_default.yaml $ROBOT_PARAMS/robot.yaml
   ```

   ```powershell
   Copy-Item "$(ros2 pkg prefix clearpath_config)\share\clearpath_config\sample\dd100_default.yaml" `
             "$env:ROBOT_PARAMS\robot.yaml"
   ```

4. Generate the robot description with the Clearpath generator.

   ```bash
   ros2 run clearpath_generator_common generate_description -s $ROBOT_PARAMS
   ```

   ```powershell
   python "$(ros2 pkg prefix clearpath_generator_common)\lib\clearpath_generator_common\generate_description" -s $env:ROBOT_PARAMS
   ```

5. Launch the robot description node to publish the URDF on the `/robot_description` topic. Keep this terminal open.

   ```bash
   ros2 launch clearpath_platform_description description.launch.py -- setup_path:=$ROBOT_PARAMS
   ```

   ```powershell
   ros2 launch clearpath_platform_description description.launch.py -- setup_path:=$env:ROBOT_PARAMS
   ```

**Full copy-paste command**

```bash
export ROBOT_PARAMS=$(ros2 pkg prefix isaacsim_clearpath_nav2)/share/isaacsim_clearpath_nav2/params/dd100
cp /opt/ros/$ROS_DISTRO/share/clearpath_config/sample/dd100_default.yaml $ROBOT_PARAMS/robot.yaml
ros2 run clearpath_generator_common generate_description -s $ROBOT_PARAMS
ros2 launch clearpath_platform_description description.launch.py -- setup_path:=$ROBOT_PARAMS
```

```powershell
$env:ROBOT_PARAMS = "$(ros2 pkg prefix isaacsim_clearpath_nav2)\share\isaacsim_clearpath_nav2\params\dd100"
Copy-Item "$(ros2 pkg prefix clearpath_config)\share\clearpath_config\sample\dd100_default.yaml" `
          "$env:ROBOT_PARAMS\robot.yaml"
python "$(ros2 pkg prefix clearpath_generator_common)\lib\clearpath_generator_common\generate_description" -s $env:ROBOT_PARAMS
ros2 launch clearpath_platform_description description.launch.py -- setup_path:=$env:ROBOT_PARAMS
```

Clearpath Robotics does not release its packages for ROS 2 Lyrical. The `isaacsim_clearpath_nav2` package includes `urdf/dd100.urdf`, a Dingo-D description that the Clearpath generator created. This description also includes the two Hokuyo LiDARs and the ZED X camera of the Isaac Sim Dingo-D asset as links and meshes, without sensors.

1. In a ROS-sourced terminal, launch the robot description node to publish the URDF on the `/robot_description` topic. Keep this terminal open.

   ```bash
   ros2 launch isaacsim_clearpath_nav2 dd100_description_isaac_sim.launch.xml
   ```

### Import into Isaac Sim

Use the [URDF Importer Extension](Importers_and_Exporters.md) to import the robot description directly from the running robot description node you created in the previous step.

1. Launch Isaac Sim from a terminal where an [IsaacSim-ros_workspaces](https://github.com/isaac-sim/IsaacSim-ros_workspaces) build is sourced.
2. Install and enable the `isaacsim.ros2.urdf` extension in the **Extension Manager** window by navigating to **Window** > **Extensions**.
3. Navigate to **File** > **Import from ROS2 URDF Node**.
4. Type `robot_state_publisher` in the **ROS 2 Node** text box and click **Find Node**. It should say “ROS package paths resolved” if it was successful.
5. Click **Import** to import the robot description.
6. Rename the default prim to `dd100`.
7. Save the stage with `SHIFT+CTRL+S` as `dd100.usd`.

### Adjust Model Physics

Keep the imported `dd100.usd` stage open. Click **Stop** in the simulation toolbar before editing joints, materials, or the robot hierarchy. If the panels are hidden, open **Window > Stage** and **Window > Property**.

Use the search field in the **Stage** panel to find the prim named in each step, then select it to show its settings in the **Property** panel. Clear the search before navigating to a different part of the hierarchy.

**Note**

Joint prims define motion between links; link prims contain the robot geometry. Edit drive settings on `front_left_wheel_joint` and `front_right_wheel_joint`, and assign friction materials to the collision geometry of `front_left_wheel_link`, `front_right_wheel_link`, and `rear_caster`.

1. Disable the unnecessary joints in the imported model. In the **Stage** panel, select each joint except `front_left_wheel_joint`, `front_right_wheel_joint`, and `rear_caster_joint`. In the **Property** panel, expand **Physics > Joint** and clear **Joint Enabled**. Keep **Joint Enabled** selected for the three named joints.

   To edit several joints together, hold **Ctrl** while selecting only those joints in the **Stage** panel. Selecting a link or visual mesh instead of a joint does not expose **Joint Enabled**.

2. Configure the wheel drives for velocity control. Select `front_left_wheel_joint` in the **Stage** panel. In the **Property** panel, expand **Physics > Drive** and its **Angular** section, then set **Stiffness** to `0` and **Damping** to `10000`. Repeat for `front_right_wheel_joint`. Zero stiffness disables the position-target contribution so the drive responds to the commanded velocity.

   If **Drive** is absent, confirm that you selected the wheel joint rather than its `*_link` prim.

3. Create the friction materials while simulation remains stopped. The rear caster should slide freely while the drive wheels need traction.
   1. In the **Stage** panel, create a scope with **Create > Scope**, rename it `Materials`, and place it under `/dd100` so its path is `/dd100/Materials`. Reuse that scope if it already exists.
   
   2. Choose **Create > Physics > Physics Material**, select **Rigid Body Material** in the dialog, and click **Ok**. In the **Stage** panel, rename the resulting material `CasterMaterial` and move it into `/dd100/Materials`. Repeat to create `WheelMaterial` there.
   
   3. Select each material in the **Stage** panel. In the **Property** panel, expand **Physics > Rigid Body Material** and set the following values:
   
      | Material prim | **Static Friction** | **Dynamic Friction** |
      | --- | --- | --- |
      | `/dd100/Materials/CasterMaterial` | `0.0` | `0.0` |
      | `/dd100/Materials/WheelMaterial` | `1.0` | `1.0` |

4. Assign the materials to the collision geometry. In the **Stage** panel, select each collider below. In the **Property** panel, expand **Physics > Physics materials on selected models** and choose the corresponding material from the dropdown.

   | Collider prim path | Physics material |
   | --- | --- |
   | `/dd100/Geometry/base_link/chassis_link/rear_caster/sphere_1` | `/dd100/Materials/CasterMaterial` |
   | `/dd100/Geometry/base_link/chassis_link/front_left_wheel_link/cylinder` | `/dd100/Materials/WheelMaterial` |
   | `/dd100/Geometry/base_link/chassis_link/front_right_wheel_link/cylinder` | `/dd100/Materials/WheelMaterial` |

   The rear caster’s `sphere_1` collider can appear as `sphere` in the **Stage** panel because of its display name. Confirm its prim path in the **Property** panel and check that it exposes **Physics > Collider**; the sibling `sphere` prim is the visual geometry. The physics-material selector is separate from **Materials on selected models**, which assigns render materials.

5. Create the ROS base frame. Choose **Create > Xform**, then use the **Stage** panel to move the new Xform under `/dd100/Geometry/base_link/chassis_link` and rename it `base_link`. Confirm that its full path is `/dd100/Geometry/base_link/chassis_link/base_link`. This frame represents the robot’s base transform in ROS.

6. Save the stage with **Ctrl+S** before starting the simulation test. If you edited other layers, save those changes in the **Layer** panel as well.

### Test the URDF in Isaac Sim

To verify the import, keep simulation stopped, construct a simple environment, and add the saved robot to it.

1. Create a new stage with `CTRL+N`.
2. Add an existing environment at **Create > Environments > Flat Grid**.
3. In the Content browser, drag the USD file you created in the previous step onto the stage.
4. Select the robot’s root prim in the **Stage** panel. In the **Property** panel, expand **Transform** and set all **Translate** components to `0` to place the robot at the origin. Click **Add Transforms** if no **Transform** section is present.

With simulation still stopped, select `front_left_wheel_joint` in the **Stage** panel. In the **Property** panel, expand **Physics > Drive > Angular** and set **Target Velocity** to `100` degrees per second. Repeat for `front_right_wheel_joint`. Click **Play** to check that the robot moves forward, then click **Stop** before continuing. These are temporary test commands; reset both **Target Velocity** values to `0` before saving or reusing this test stage.

**Dingo-D moving forward after wheel joint **Target Velocity** is applied.**

## Adding Sensors

To allow the robot to perceive the environment, create a few sensors.

**Tip**

For detailed sensor walkthroughs, see [ROS 2 Cameras](ROS_2.md) and [RTX Lidar Sensors](ROS_2.md).

1. Open the robot USD you created earlier using **File > Open** or by double-clicking it in the Content browser.

2. Save the stage as `dd100_with_sensors.usd`.

3. Start by adding a common off-the-shelf camera, the [RealSense D455](https://www.realsenseai.com/products/real-sense-depth-camera-d455f/).

   - In the Content Browser, navigate to **Isaac Sim > Sensors > RealSense > D455**.
   - Drag `rsd455.usd` onto `/dd100/Geometry/base_link/chassis_link` in the Stage panel.
   - Select the resulting `/dd100/Geometry/base_link/chassis_link/rsd455` prim. If it does not have a **Transform** section, click **Add Transforms**. Set its **Translate** components to `(0.3, 0, 0.05)` to position it at the front of the chassis.
   - By default, the RealSense is a Rigid Body affected by gravity. To fix it to the robot, click `/dd100/Geometry/base_link/chassis_link/rsd455/RSD455` and uncheck **Rigid Body Enabled** under **Physics** in the **Property** tab.

4. Next add a LiDAR.

   - Create the sensor by clicking **Create > Sensors > RTX Lidar > SICK > microScan3**.
   - Drag the sensor to `/dd100/Geometry/base_link/chassis_link` and rename it to `sim_lidar`.
   - Set **Translate** components to `(0.0, 0.0, 0.15)` to position it above the chassis.

5. Save the stage.

**DD100 with sensors attached: a RealSense D455 depth camera on the front and a SICK LiDAR on top.**

Next, place the robot in a visually interesting environment.

1. Create a new stage with `CTRL+N`.
2. Drag in a warehouse environment from the Content browser at **Isaac Sim > Environments > Simple_Warehouse > warehouse.usd**.
3. Zero out the **Translate** components.
4. Drag the `dd100_with_sensors.usd` USD file onto the stage.
5. Set the **Translate** components to `(-5.0, 10.0, 0.0)` and the **Orient** components to `(0.0, 0.0, 135.0)`.
6. To see what the robot sees, create an additional viewport by clicking **Window > Viewports > Viewport 2**.
7. In the second viewport, change the camera by clicking **Perspective** at the top left and selecting **Cameras > Camera_OmniVision_OV9782_Color**.

**DD100 in the Simple Warehouse: Perspective view in Viewport 1 (left) and the `Camera_OmniVision_OV9782_Color` sensor view in Viewport 2 (right).**

## ROS 2 Integration

Now that the robot has sensors, you can control it to do something useful. The goal is to develop a ROS 2 stack that controls the robot between two points in a crowded warehouse. To accomplish this, you need to:

- Set up the warehouse environment
- Create an occupancy map of the warehouse
- Build an interface between the robot and a ROS 2-based control stack ([Nav2](https://docs.nav2.org/) specifically)
- Control the robot to move between two points in the scenario

### Building OmniGraph Nodes

**Note**

It’s possible to write `rclpy` code which creates the necessary Python nodes to publish and subscribe to the Nav2 stack directly within Isaac Sim. However, for the sake of example, this tutorial uses the ROS 2 OmniGraph nodes to build the necessary ROS nodes.

Nav2 requires a publish and subscribe to the following topics (the exact topic names depend on the Nav2 configuration):

**Publish**

| ROS 2 Topic | ROS 2 Message Type |
| --- | --- |
| `/platform/joint_states` | sensor_msgs/JointState |
| `/tf` and `/tf_static` | tf2_msgs/TFMessage |
| `/odom` | nav_msgs/Odometry |
| `/scan` | sensor_msgs/LaserScan |
| `/clock` | rosgraph_msgs/Clock |

**Subscribe**

| ROS 2 Topic | ROS 2 Message Type |
| --- | --- |
| `/cmd_vel` | geometry_msgs/Twist |

Create separate ActionGraphs for each topic system:

1. Open the `dd100_with_sensors.usd` file.

   This tutorial creates four ActionGraphs in the robot:

   - `joint_states`
   - `odom_tf`
   - `scan`
   - `cmd_vel`

   The `clock` graph is added to the larger scene later. The `odom_tf` graph publishes odometry, the `odom` → `base_link` transform, and the static transform for the LiDAR sensor. The remaining robot-link transforms are calculated by an external `robot_state_publisher` that you launch separately.

2. Place the ActionGraphs at the following paths:

   | ActionGraph Name | Path |
   | --- | --- |
   | `joint_states` | `/dd100/Geometry/base_link/chassis_link/joint_states` |
   | `odom_tf` | `/dd100/Geometry/base_link/chassis_link/odom_tf` |
   | `scan` | `/dd100/Geometry/base_link/chassis_link/sim_lidar/scan` |
   | `cmd_vel` | `/dd100/Geometry/base_link/chassis_link/cmd_vel` |

**scan**

Use the **ROS2 RTX Lidar Helper** to publish `LaserScan` data.

**Tip**

For a detailed walkthrough, see [RTX Lidar Sensors](ROS_2.md).

1. Create an **On Playback Tick** node and connect `Tick` to an **Isaac Run One Simulation Frame** node.
2. Connect the output of **Isaac Run One Simulation Frame** to an **Isaac Create Render Product** node. Set its `cameraPrim` property to the `.../sim_lidar/Lidar` prim from the sensor you created earlier.
3. Create a **ROS2 RTX Lidar Helper** node. Set `frameId` to `sim_lidar`, `topicName` to `scan`, and `type` to `laser_scan`.
4. Connect the outputs of **Isaac Create Render Product** to the input of **ROS2 RTX Lidar Helper**.
5. Create a **ROS2 Context** node and connect it to the **ROS2 RTX Lidar Helper** node.

**Script Editor Code**

```python
import omni.graph.core as og
import omni.kit.app
import omni.usd
from pxr import Sdf

extension_manager = omni.kit.app.get_app().get_extension_manager()
extension_manager.set_extension_enabled_immediate("isaacsim.core.nodes", True)
extension_manager.set_extension_enabled_immediate("isaacsim.ros2.nodes", True)

ROBOT_PRIM = "/dd100"
CHASSIS_LINK = f"{ROBOT_PRIM}/Geometry/base_link/chassis_link"
LIDAR_SENSOR_PRIM = f"{CHASSIS_LINK}/sim_lidar/Lidar"
GRAPH_PATH = f"{CHASSIS_LINK}/sim_lidar/scan"

stage = omni.usd.get_context().get_stage()
if stage.GetPrimAtPath(GRAPH_PATH):
    stage.RemovePrim(GRAPH_PATH)

keys = og.Controller.Keys

og.Controller.edit(
    {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("RunOneFrame", "isaacsim.core.nodes.OgnIsaacRunOneSimulationFrame"),
            ("CreateRenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("Context", "isaacsim.ros2.bridge.ROS2Context"),
            ("LidarHelper", "isaacsim.ros2.bridge.ROS2RtxLidarHelper"),
        ],
        keys.SET_VALUES: [
            ("CreateRenderProduct.inputs:cameraPrim", [Sdf.Path(LIDAR_SENSOR_PRIM)]),
            ("LidarHelper.inputs:topicName", "scan"),
            ("LidarHelper.inputs:type", "laser_scan"),
            ("LidarHelper.inputs:frameId", "sim_lidar"),
        ],
        keys.CONNECT: [
            ("OnPlaybackTick.outputs:tick", "RunOneFrame.inputs:execIn"),
            ("RunOneFrame.outputs:step", "CreateRenderProduct.inputs:execIn"),
            ("CreateRenderProduct.outputs:execOut", "LidarHelper.inputs:execIn"),
            ("CreateRenderProduct.outputs:renderProductPath", "LidarHelper.inputs:renderProductPath"),
            ("Context.outputs:context", "LidarHelper.inputs:context"),
        ],
    },
)
```

**joint_states**

This ActionGraph publishes the robot’s joint positions and velocities on `/platform/joint_states`.

**Tip**

For a detailed walkthrough, see [Joint Control: Extension and Python Scripting](ROS_2.md).

1. Create an **On Playback Tick** node.
2. Create a **ROS2 Publish Joint State** node. Set `targetPrim` to `/dd100/Geometry/base_link/chassis_link` and `topicName` to `platform/joint_states`.
3. Create **Isaac Read Simulation Time** and **ROS2 Context** nodes and connect them to **ROS2 Publish Joint State**.
4. Connect `Tick` of **On Playback Tick** to `execIn` of **ROS2 Publish Joint State**.

**Script Editor Code**

```python
import omni.graph.core as og
import omni.kit.app
import omni.usd
from pxr import Sdf

extension_manager = omni.kit.app.get_app().get_extension_manager()
extension_manager.set_extension_enabled_immediate("isaacsim.core.nodes", True)
extension_manager.set_extension_enabled_immediate("isaacsim.ros2.nodes", True)

ROBOT_PRIM = "/dd100"
CHASSIS_LINK = f"{ROBOT_PRIM}/Geometry/base_link/chassis_link"
GRAPH_PATH = f"{CHASSIS_LINK}/joint_states"

stage = omni.usd.get_context().get_stage()
if stage.GetPrimAtPath(GRAPH_PATH):
    stage.RemovePrim(GRAPH_PATH)

keys = og.Controller.Keys

og.Controller.edit(
    {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("Context", "isaacsim.ros2.bridge.ROS2Context"),
            ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
        ],
        keys.SET_VALUES: [
            ("PublishJointState.inputs:targetPrim", [Sdf.Path(CHASSIS_LINK)]),
            ("PublishJointState.inputs:topicName", "platform/joint_states"),
        ],
        keys.CONNECT: [
            ("OnPlaybackTick.outputs:tick", "PublishJointState.inputs:execIn"),
            ("ReadSimTime.outputs:simulationTime", "PublishJointState.inputs:timeStamp"),
            ("Context.outputs:context", "PublishJointState.inputs:context"),
        ],
    },
)
```

**odom_tf**

This ActionGraph publishes odometry data, broadcasts the `odom` → `base_link` transform, and publishes a static transform for the `sim_lidar` sensor frame.

**Tip**

For a detailed walkthrough, see [ROS 2 Transform Trees and Odometry](ROS_2.md).

1. Create an **On Playback Tick** node.
2. Create an **Isaac Compute Odometry Node** and set `chassisPrim` to `/dd100/Geometry/base_link/chassis_link`.
3. Create a **ROS2 Publish Odometry** node and set `topicName` and `odomFrameId` to `odom`.
4. Create a **ROS2 Publish Transform Tree** node, set `mode` to `Manual`, `manualChildFrameId` to `base_link` and `manualParentFrameId` to `odom`. In `Manual` mode the node publishes the single `odom` → `base_link` transform from its `manualTranslation` (meters) and `manualRotation` inputs.
5. Create an **Isaac Compute Transform Tree** node. Set `parentPrim` to `/dd100/Geometry/base_link/chassis_link` and `targetPrims` to `/dd100/Geometry/base_link/chassis_link/sim_lidar`.
6. Create a **ROS2 Publish Transform Tree** node. Set `topicName` to `tf_static` and enable `staticPublisher`. Connect the outputs of **Isaac Compute Transform Tree** (`childFrames`, `orientations`, `parentFrames`, `translations`) to the corresponding inputs of **ROS2 Publish Transform Tree**. This publishes the static transform from `base_link` to `sim_lidar` so that Nav2 can use the LiDAR data.
7. Connect each matching output from **Isaac Compute Odometry Node** to the corresponding inputs of **ROS2 Publish Odometry** and the `manualTranslation` and `manualRotation` inputs of the `odom` → `base_link` **ROS2 Publish Transform Tree** node.
8. Create **Isaac Read Simulation Time** and **ROS2 Context** nodes and connect them to each of the ROS 2 publisher nodes.
9. Connect the execution flow:
   - `Tick` of **On Playback Tick** to `execIn` of **Isaac Compute Odometry Node**, the `odom` → `base_link` **ROS2 Publish Transform Tree**, and **Isaac Compute Transform Tree**.
   - `execOut` of **Isaac Compute Odometry Node** to `execIn` of **ROS2 Publish Odometry**.
   - `execOut` of **Isaac Compute Transform Tree** to `execIn` of **ROS2 Publish Transform Tree**.

**Script Editor Code**

```python
import omni.graph.core as og
import omni.kit.app
import omni.usd
from pxr import Sdf

extension_manager = omni.kit.app.get_app().get_extension_manager()
extension_manager.set_extension_enabled_immediate("isaacsim.core.nodes", True)
extension_manager.set_extension_enabled_immediate("isaacsim.ros2.nodes", True)

ROBOT_PRIM = "/dd100"
CHASSIS_LINK = f"{ROBOT_PRIM}/Geometry/base_link/chassis_link"
SIM_LIDAR = f"{CHASSIS_LINK}/sim_lidar"
GRAPH_PATH = f"{CHASSIS_LINK}/odom_tf"

stage = omni.usd.get_context().get_stage()
if stage.GetPrimAtPath(GRAPH_PATH):
    stage.RemovePrim(GRAPH_PATH)

keys = og.Controller.Keys

og.Controller.edit(
    {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("Context", "isaacsim.ros2.bridge.ROS2Context"),
            ("ComputeOdom", "isaacsim.core.nodes.IsaacComputeOdometry"),
            ("PublishOdom", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
            ("PublishOdomTransformTree", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
            ("ComputeTransformTree", "isaacsim.core.nodes.IsaacComputeTransformTree"),
            ("PublishTF", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
        ],
        keys.SET_VALUES: [
            ("ComputeOdom.inputs:chassisPrim", [Sdf.Path(CHASSIS_LINK)]),
            ("PublishOdom.inputs:topicName", "odom"),
            ("PublishOdom.inputs:odomFrameId", "odom"),
            ("PublishOdomTransformTree.inputs:mode", "Manual"),
            ("PublishOdomTransformTree.inputs:manualChildFrameId", "base_link"),
            ("PublishOdomTransformTree.inputs:manualParentFrameId", "odom"),
            ("ComputeTransformTree.inputs:parentPrim", Sdf.Path(CHASSIS_LINK)),
            ("ComputeTransformTree.inputs:targetPrims", [Sdf.Path(SIM_LIDAR)]),
            ("PublishTF.inputs:topicName", "tf_static"),
            ("PublishTF.inputs:staticPublisher", True),
        ],
        keys.CONNECT: [
            ("OnPlaybackTick.outputs:tick", "ComputeOdom.inputs:execIn"),
            ("ComputeOdom.outputs:execOut", "PublishOdom.inputs:execIn"),
            ("ComputeOdom.outputs:angularVelocity", "PublishOdom.inputs:angularVelocity"),
            ("ComputeOdom.outputs:linearVelocity", "PublishOdom.inputs:linearVelocity"),
            ("ComputeOdom.outputs:orientation", "PublishOdom.inputs:orientation"),
            ("ComputeOdom.outputs:position", "PublishOdom.inputs:position"),
            ("ReadSimTime.outputs:simulationTime", "PublishOdom.inputs:timeStamp"),
            ("OnPlaybackTick.outputs:tick", "PublishOdomTransformTree.inputs:execIn"),
            ("ComputeOdom.outputs:orientation", "PublishOdomTransformTree.inputs:manualRotation"),
            ("ComputeOdom.outputs:position", "PublishOdomTransformTree.inputs:manualTranslation"),
            ("ReadSimTime.outputs:simulationTime", "PublishOdomTransformTree.inputs:timeStamp"),
            ("OnPlaybackTick.outputs:tick", "ComputeTransformTree.inputs:execIn"),
            ("ComputeTransformTree.outputs:execOut", "PublishTF.inputs:execIn"),
            ("ComputeTransformTree.outputs:childFrames", "PublishTF.inputs:childFrames"),
            ("ComputeTransformTree.outputs:orientations", "PublishTF.inputs:orientations"),
            ("ComputeTransformTree.outputs:parentFrames", "PublishTF.inputs:parentFrames"),
            ("ComputeTransformTree.outputs:translations", "PublishTF.inputs:translations"),
            ("ReadSimTime.outputs:simulationTime", "PublishTF.inputs:timeStamp"),
            ("Context.outputs:context", "PublishOdom.inputs:context"),
            ("Context.outputs:context", "PublishOdomTransformTree.inputs:context"),
            ("Context.outputs:context", "PublishTF.inputs:context"),
        ],
    },
)
```

**cmd_vel**

This ActionGraph subscribes to the `cmd_vel` topic and drives the robot’s wheels.

**Tip**

For a detailed walkthrough, see [Driving TurtleBot using ROS 2 Messages](ROS_2.md).

1. Create an **On Playback Tick** node.

2. Create a **ROS2 Subscribe Twist** node and set `topicName` to `cmd_vel`.

3. Because the robot is flat and you only need forward speed and yaw, use two **Break 3-Vector** nodes to extract the `X` component of the linear velocity and the `Z` component of the angular velocity.

4. Create a **Differential Controller** node with the following properties:

   | Field | Value |
   | --- | --- |
   | **Max Angular Speed** | 1.0 |
   | **Max Linear Speed** | 1.3 |
   | **Wheel Distance** | 0.4523 |
   | **Wheel Radius** | 0.049 |

5. Create an **Articulation Controller** node. Set **jointNames** to `front_left_wheel_joint` and `front_right_wheel_joint`, and **targetPrim** to `/dd100`.

6. Create a **ROS2 Context** node and connect it to the **ROS2 Subscribe Twist** node.

7. Connect the pipeline: **ROS2 Subscribe Twist** outputs through the **Break 3-Vector** nodes into **Differential Controller**, then into **Articulation Controller**.

8. Connect the execution flow:
   - `Tick` of **On Playback Tick** to `execIn` of **ROS2 Subscribe Twist** and **Articulation Controller**.
   - `execOut` of **ROS2 Subscribe Twist** to `execIn` of **Differential Controller**.

**Script Editor Code**

```python
import omni.graph.core as og
import omni.kit.app
import omni.usd
from pxr import Sdf

extension_manager = omni.kit.app.get_app().get_extension_manager()
extension_manager.set_extension_enabled_immediate("isaacsim.core.nodes", True)
extension_manager.set_extension_enabled_immediate("isaacsim.robot.wheeled_robots", True)
extension_manager.set_extension_enabled_immediate("isaacsim.ros2.nodes", True)

ROBOT_PRIM = "/dd100"
CHASSIS_LINK = f"{ROBOT_PRIM}/Geometry/base_link/chassis_link"
GRAPH_PATH = f"{CHASSIS_LINK}/cmd_vel"

stage = omni.usd.get_context().get_stage()
if stage.GetPrimAtPath(GRAPH_PATH):
    stage.RemovePrim(GRAPH_PATH)

keys = og.Controller.Keys

og.Controller.edit(
    {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("Context", "isaacsim.ros2.bridge.ROS2Context"),
            ("SubscribeTwist", "isaacsim.ros2.bridge.ROS2SubscribeTwist"),
            ("BreakLinVel", "omni.graph.nodes.BreakVector3"),
            ("BreakAngVel", "omni.graph.nodes.BreakVector3"),
            ("DiffController", "isaacsim.robot.wheeled_robots.DifferentialController"),
            ("ArtController", "isaacsim.core.nodes.IsaacArticulationController"),
        ],
        keys.SET_VALUES: [
            ("SubscribeTwist.inputs:topicName", "cmd_vel"),
            ("DiffController.inputs:maxAngularSpeed", 1.0),
            ("DiffController.inputs:maxLinearSpeed", 1.3),
            ("DiffController.inputs:wheelDistance", 0.4523),
            ("DiffController.inputs:wheelRadius", 0.049),
            ("ArtController.inputs:jointNames", ["front_left_wheel_joint", "front_right_wheel_joint"]),
            ("ArtController.inputs:targetPrim", [Sdf.Path(ROBOT_PRIM)]),
        ],
        keys.CONNECT: [
            ("OnPlaybackTick.outputs:tick", "SubscribeTwist.inputs:execIn"),
            ("OnPlaybackTick.outputs:deltaSeconds", "DiffController.inputs:dt"),
            ("SubscribeTwist.outputs:execOut", "DiffController.inputs:execIn"),
            ("SubscribeTwist.outputs:linearVelocity", "BreakLinVel.inputs:tuple"),
            ("BreakLinVel.outputs:x", "DiffController.inputs:linearVelocity"),
            ("SubscribeTwist.outputs:angularVelocity", "BreakAngVel.inputs:tuple"),
            ("BreakAngVel.outputs:z", "DiffController.inputs:angularVelocity"),
            ("DiffController.outputs:velocityCommand", "ArtController.inputs:velocityCommand"),
            ("OnPlaybackTick.outputs:tick", "ArtController.inputs:execIn"),
            ("Context.outputs:context", "SubscribeTwist.inputs:context"),
        ],
    },
)
```

With the ActionGraphs created, you can validate in a ROS 2 sourced terminal that the expected data appears on the ROS 2 topics:

1. Select **Play** in Isaac Sim.

2. Verify that you receive the following topics:

   ```bash
   ros2 topic list
   ```

   Expected output:

   ```text
   /cmd_vel
   /platform/joint_states
   /odom
   /parameter_events
   /rosout
   /scan
   /tf
   /tf_static
   ```

To visualize the full TF tree:

1. Make sure the robot description launch file from the **Generate the Robot Description** step is still running. If it was closed, relaunch it:

   ```bash
   ros2 launch clearpath_platform_description description.launch.py -- setup_path:=$ROBOT_PARAMS
   ```

   ```powershell
   ros2 launch clearpath_platform_description description.launch.py -- setup_path:=$env:ROBOT_PARAMS
   ```

   ```bash
   ros2 launch isaacsim_clearpath_nav2 dd100_description_isaac_sim.launch.xml
   ```

2. Use `view_frames` from the `tf2_tools` package to generate the TF tree PDF.

   ```bash
   ros2 run tf2_tools view_frames
   ```

3. Once the TF tree PDF has been generated, you can close the robot description launch terminal.

To run a test to verify that the `cmd_vel` ActionGraph is working properly:

1. Add a ground plane by clicking **Create > Physics > Ground Plane** and click **Play**.

2. In a ROS 2 sourced terminal, publish a twist message to the `/cmd_vel` topic (see below).

3. Verify that the robot moves around the environment.

   ```bash
   ros2 topic pub /cmd_vel geometry_msgs/Twist "{'linear': {'x': 1, 'y': 0.0, 'z': 0.0}, 'angular': {'x': 0.0, 'y': 0.0, 'z': 1.0}}" --once
   ```

4. Save the stage after verifying the robot moves. You can delete the ground plane or move it outside the default prim before saving.

### Add Automatic Namespace Attributes

Adding `isaac:namespace` attributes ensures topic names are descriptive and scales cleanly when multiple robots share a scene.

**Tip**

For full details, see the [Automatic ROS 2 Namespace Generation](ROS_2.md) tutorial.

For each prim listed in the table below, add the `isaac:namespace` attribute:

1. Select the prim.
2. Click **Add** in the Property panel.
3. Navigate to **Isaac > Namespace**.
4. Set the value to the corresponding **Namespace Value** from the table.

| Prim | Namespace Value |
| --- | --- |
| `/dd100/Geometry/base_link` | `dd100_0000` |
| `/dd100/Geometry/base_link/chassis_link/sim_lidar` | `sim_lidar` |

Now, after selecting **Play**, run:

```bash
ros2 topic list
```

Expected output, with the namespaced topics:

```text
/dd100_0000/cmd_vel
/dd100_0000/platform/joint_states
/dd100_0000/odom
/dd100_0000/sim_lidar/scan
/dd100_0000/tf
/dd100_0000/tf_static
/parameter_events
/rosout
```

Save the stage.

### Simulation Scene

Start by loading a larger warehouse environment.

**Tip**

For details about publishing simulation time, see [ROS 2 Clock](ROS_2.md).

1. Create a new stage with `CTRL+N`.
2. Drag in a warehouse environment from the Content browser at **Isaac Sim > Environments > Simple_Warehouse > full_warehouse.usd**.
3. Zero out the **Translate** components.
4. Drag the `dd100_with_sensors.usd` USD file onto the stage.
5. Set the **Translate** components to `(-3.0, 6.0, 0.025)` and the **Orient** components to `(0.0, 0.0, 90.0)`.

Next, add a `clock` ActionGraph. This should be added to the final scene instead of in the robot directly so that adding multiple robots does not publish duplicate clock messages.

1. Create a new ActionGraph by right-clicking on the stage and selecting **Create > Action Graph**. Rename it to `clock`.

2. Add the following nodes: **On Playback Tick**, **ROS2 Context**, **Isaac Read Simulation Time**, and **ROS2 Publish Clock**.

3. Connect them together as shown below.

   **Script Editor Code**

   ```python
   import omni.graph.core as og
   import omni.kit.app
   import omni.usd
   
   extension_manager = omni.kit.app.get_app().get_extension_manager()
   extension_manager.set_extension_enabled_immediate("isaacsim.core.nodes", True)
   extension_manager.set_extension_enabled_immediate("isaacsim.ros2.nodes", True)
   
   GRAPH_PATH = "/World/clock"
   
   stage = omni.usd.get_context().get_stage()
   if stage.GetPrimAtPath(GRAPH_PATH):
       stage.RemovePrim(GRAPH_PATH)
   
   keys = og.Controller.Keys
   
   og.Controller.edit(
       {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
       {
           keys.CREATE_NODES: [
               ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
               ("Context", "isaacsim.ros2.bridge.ROS2Context"),
               ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
               ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
           ],
           keys.CONNECT: [
               ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"),
               ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
               ("Context.outputs:context", "PublishClock.inputs:context"),
           ],
       },
   )
   ```

4. Save the stage as `dd100_warehouse_navigation.usd`.

### Occupancy Map

Nav2 requires an occupancy map of the environment to plan collision-free paths. Generate one using the [Occupancy Map Generator extension](Digital_Twin.md).

**Tip**

For a more detailed walkthrough with screenshots, refer to the [Occupancy Map section of the ROS 2 Navigation tutorial](ROS_2.md).

1. Switch to a **Top** camera view ( **Camera** dropdown at the upper-left of the viewport > **Top** ).
2. Open **Tools > Robotics > Occupancy Map**.
3. Set the origin to `(0.0, 0.0, 0.0)`. Set the **Lower Bound Z** to `0.2` and the **Upper Bound Z** to `0.62`.
4. Select the warehouse root prim in the **Stage Tree**, then click **BOUND SELECTION** in the Occupancy Map extension to auto-fit the map bounds.
5. Click **CALCULATE**, then **VISUALIZE IMAGE**.
6. Click **Save YAML** and save as `dd100_warehouse_navigation.yaml`.
7. Click **Save Image** and save as `dd100_warehouse_navigation.png` in the same directory as the YAML file.

The generated occupancy map should look similar to the following:

**Occupancy map generated from the full warehouse environment. The robot is not visible because you set the **Lower Bound Z** to `0.2` (above the robot).**

### Running Nav2

Control the robot using the Nav2 stack. [Nav2](https://docs.nav2.org/) is a ROS 2-based navigation stack for mobile robots. It provides a set of tools and libraries for building and running navigation systems.

**Tip**

For a detailed Nav2 walkthrough, see [ROS 2 Navigation](ROS_2.md).

1. Click **Play** in Isaac Sim.

2. In a ROS-sourced terminal, launch the full navigation stack. The Nav2 parameters are pre-configured in the `isaacsim_clearpath_nav2` package.

   This starts `robot_state_publisher`, Nav2, and RViz in a single command.

   ```bash
   ros2 launch isaacsim_clearpath_nav2 clearpath_navigation.launch.xml \
       map:=/path/to/dd100_warehouse_navigation.yaml \
       namespace:=dd100_0000
   ```

   This starts `robot_state_publisher`, Nav2, and RViz in a single command.

   ```powershell
   ros2 launch isaacsim_clearpath_nav2 clearpath_navigation.launch.xml `
       map:=C:\path\to\dd100_warehouse_navigation.yaml `
       namespace:=dd100_0000
   ```

   Start `robot_state_publisher` with the Dingo-D description in the robot namespace:

   ```bash
   ros2 launch isaacsim_clearpath_nav2 dd100_description_isaac_sim.launch.xml namespace:=dd100_0000
   ```

   In a second ROS-sourced terminal, start Nav2 and RViz:

   ```bash
   ros2 launch isaacsim_clearpath_nav2 clearpath_navigation.launch.xml \
       map:=/path/to/dd100_warehouse_navigation.yaml \
       namespace:=dd100_0000 \
       publish_robot_state:=false
   ```

   Start `robot_state_publisher` with the Dingo-D description in the robot namespace:

   ```powershell
   ros2 launch isaacsim_clearpath_nav2 dd100_description_isaac_sim.launch.xml namespace:=dd100_0000
   ```

   In a second ROS-sourced terminal, start Nav2 and RViz:

   ```powershell
   ros2 launch isaacsim_clearpath_nav2 clearpath_navigation.launch.xml `
       map:=C:\path\to\dd100_warehouse_navigation.yaml `
       namespace:=dd100_0000 `
       publish_robot_state:=false
   ```

3. When `rviz` opens, set the robot’s initial pose by clicking the **2D Pose Estimate** button at the top of the window and clicking to place the pose estimate at the robot’s current location on the map.

4. After Adaptive Monte Carlo Localization (AMCL) localizes the robot, use the **Nav2 Goal** button to send a navigation goal. Place the goal above the equipment in the aisle.

**Setting the initial pose estimate and Nav2 goal in RViz, then watching the robot navigate toward the goal in Isaac Sim.**

Because the robot has a LiDAR and Nav2 actively recomputes paths when obstacles appear, you can interact with the robot through the environment.

**Interactive robot response based on environmental disturbances.**

## Summary

In this tutorial, you:

- Imported the Clearpath Dingo-D URDF robot model into Isaac Sim using the URDF Importer Extension.
- Incorporated physics and collision properties, including joint damping and physics materials for the drive wheels and caster.
- Attached a RealSense D455 depth camera and a SICK microScan3 LiDAR sensor to the robot model.
- Built OmniGraph publishers and subscribers to connect the robot to the ROS 2 network (joint states, odometry, TF, laser scan, clock, and cmd_vel).
- Integrated the Nav2 navigation stack to autonomously move the robot between two points in a warehouse environment.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [Add Noise to Camera](ROS_2.md), to add noise to camera data.

To drive a DD100 with Nav2 past a human that yields to the robot, refer to [Reactive Actors for a ROS 2 Robot](Synthetic_Data_Generation.md).

---

<!-- page: ros2_tutorials/index | ROS 2 -->

# ROS 2

[ROS (Robot Operating System)](https://www.ros.org/) is a set of software libraries and tools for building robotics applications. Isaac Sim is connected to ROS through the ROS 2 bridge extension. **Isaac Sim supports ROS 2 Jazzy and Lyrical.** Jazzy is recommended on Ubuntu 24.04. Lyrical is available through RoboStack/Pixi on Ubuntu 24.04 and 26.04, through host-matching Docker builds, or as a bundled runtime. See [ROS 2 installation](Installation.md) for setup instructions.

The following tutorials detail the process of extracting and manipulating synthetic data generated by NVIDIA Isaac Sim and publishing them to your ROS applications.

## Related documentation

## Migration

Upgrading an Action Graph from Isaac Sim 5.1 or earlier? See [ROS 2 OmniGraph Nodes](Release_Notes.md) for the required ROS 2 publisher node updates.

Common ROS 2 issues and their solutions are documented in the [ROS 2 Troubleshooting](ROS_2.md) page. For general simulation troubleshooting, refer to [Troubleshooting](Help_FAQ.md).

## Notes

1. ROS 1 support is deprecated and will be removed in a future release

---

<!-- page: ros2_tutorials/overview/index | Overview and Installation -->

# Overview and Installation

---

<!-- page: ros2_tutorials/overview/ros2_reference_architecture | ROS 2 Reference Architecture -->

# ROS 2 Reference Architecture

This section presents an overview of the ROS 2 workflow with Isaac Sim and the associated building blocks. It is designed to provide robotics developers working with ROS 2 with the necessary information to integrate Isaac Sim into their existing workflows for simulating and validating their robot software stacks.

This workflow, which includes importing assets, setting up and interacting with the scene, can be performed in the GUI or in headless mode with Python scripting. Isaac Sim also comes with an internal set of minimal ROS 2 libraries, which can be used to enable the ROS 2 Bridge when there is no system-level ROS 2 installation. Refer to [Launch the simulator](Installation.md). This can be particularly useful in container-based workflows where simulation and the robot software are run in 2 separate containers. The Isaac Sim container can interact with ROS 2 software running in another container after the bridge is enabled.

The URDF importer can be used to import the robot. After adding sensors, developers can use Python scripting or ROS 2 OmniGraph Nodes provided with the ROS 2 Bridge Extension to enable their simulation scene and robot to interact with ROS 2.

## Robot URDF

The Unified Robotics Description Format or [URDF](https://docs.ros.org/en/jazzy/Tutorials/Intermediate/URDF/URDF-Main.html) is an XML file format, which is commonly used in ROS 2 and the robotics community to describe the elements of a robot. All the links, joints, visual and collision meshes and materials of the robot are represented with their hierarchical structure in the XML file. Developers can use packages and [tools](https://hiro-group.ronc.one/vscode_urdf_previewer.html) to verify and [visualize](https://foxglove.dev/urdf) URDF files. Many robotics manufacturers provide URDF models for their robots.

URDF contains various [elements/tags](https://wiki.ros.org/urdf/XML) like robot, sensors, joints and transmission to define the robot and its components. Optionally, custom Isaac Sim tags for sensors can also be added to the URDF file. This currently supports pre-configured lidars or user-defined configurations.

Popular CAD modeling programs like SolidWorks, Fusion360 and OnShape support methods to export robot models to URDF.

## URDF Importer

Isaac Sim comes with an extension to [Tutorial: Import URDF](Importers_and_Exporters.md), which allows users to bring in their own robot URDF files. Extensions enable developers to add functionality and integrate other tools for Isaac Sim. The URDF importer extension is open-source and converts the robot URDF to USD so that it can be used with Isaac Sim. The importer can directly ingest the URDF file or subscribe to a ROS 2 topic on which the robot description is being published. Various parameters like importing inertia tensors, fixing the base link, setting joint strength and damping, collision and physics properties can be set while importing the robot. Tuning of the physics parameters of the robot is also supported through a variety of Schemas and APIs.

Developers can also access a variety of pre-packaged [Robot Assets](Isaac_Sim_Assets.md), which can be directly added to any scene.

## Environment Setup

The [CAD converter](https://docs.omniverse.nvidia.com/extensions/latest/ext_cad-converter.html) can be used to import assets from various CAD modeling tools. Isaac Sim also comes with more than a thousand [‘SimReady’](https://developer.nvidia.com/omniverse/simready-assets) assets. SimReady or simulation-ready assets are physically accurate 3D objects that encompass accurate physical properties, behavior and connected data streams to represent the real world in simulated digital worlds. These can be used as building blocks to construct the environment for the robots. The warehouse asset collection comprises over 800 3D assets of commonly available tools, equipment and items in a warehouse including forklifts, pallets, racks and shelves.

Isaac Sim also contains a few [Environment Assets](Isaac_Sim_Assets.md) like a simple room, warehouse, hospital and office. Developers can leverage various tools like [Warehouse Creator](Digital_Twin.md) and [Conveyor Belt Utility](Digital_Twin.md) to build an environment for their use case. People assets can also be added to the scene performing tasks like walking, sitting, standing and looking around through the [Replicator Agents](Synthetic_Data_Generation.md) extension. 3D scenes built in other digital content creation tools can also be imported using OpenUSD.

## Add Sensors

After the robot is imported and the environment is set up, the next step is adding the relevant sensors. Developers can leverage a variety of sensors including: RGB and RGBD cameras, 2D and 3D RTX Lidars, and physics-based sensors (for example, contact sensor, IMUs, radar, ultrasonic sensors, …). Commonly used sensors including cameras like Intel Realsense, Hawk Stereo camera by Leopard Imaging, ZED X by Stereolabs and Lidars from Hesai, Velodyne, SLAMTEC, SICK and Ouster are available and many more can be found at [Camera Sensors](Isaac_Sim_Assets.md) and [RTX Lidar Sensors](Isaac_Sim_Assets.md). These can be added directly to the robot and the environment.

## Configure ROS 2 Bridge Interface

Isaac Sim connects to ROS 2 through the ROS 2 Bridge extension. There are two main ways in which developers can interface with ROS 2 using this extension:

1. ROS 2 OmniGraph Nodes
2. Python Scripting

### ROS 2 OmniGraph Nodes

This ROS 2 Bridge extension consists of various [Isaac Sim OmniGraph Tutorial](Omnigraph.md) (OG) Nodes designed for ROS 2 developers. OG nodes are not the same as ROS 2 nodes, they have separate frameworks. OG nodes provide an encapsulated piece of functionality that can be used in a connected graph structure to perform complex tasks in a simulation scene. As an example, an OG node can be created, which adds a cube to the current stage and changes its position based on some constraints. A large collection of OG nodes is provided with extensions in Isaac Sim.

The ROS 2 Bridge gives developers access to a variety of OG nodes useful for robotics tasks, which can interface with ROS 2. These OG nodes can be used to publish data from a simulated camera or lidar, publish the transform tree of a robot and subscribe to velocity messages. Refer to the [ROS 2](ROS_2.md) page. They can be connected to build an Action Graph, which enables complex tasks like navigation and manipulation with popular ROS 2 packages. Many commonly used Action Graphs can now be directly added to the scene and can be found at [Commonly Used OmniGraph Shortcuts](Omnigraph.md)

The image above denotes a simple action graph created using OG nodes. This enables publishing simulation time on a ROS 2 topic with the appropriate message type. Some of the key OG nodes from the figure above perform the following tasks:

1. On Playback Tick: This node executes an output execution pulse during playback
2. Isaac Read Simulation Time: Provides the simulation time
3. ROS 2 Publish Clock: This OG node is a part of the ROS 2 Bridge Extension. It is active after it is connected to the output of the ‘On Playback Tick’. It receives the simulation time from the ‘Isaac Read Simulation Time’ node and publishes this on a ROS 2 topic, which can be modified in the node. This is important because simulation time is used for synchronizing the ROS 2 nodes, which is not the same as real world time.

The ROS 2 OG nodes also have various parameters like topic name, namespace, context, and QoS, which can be modified.

Developers can write their own OG nodes for task-specific requirements as well in C++ or Python. For example, if you want to publish contact sensor state on a custom message topic.

### Python Scripting

Isaac Sim comes with a built-in Python 3 environment. This can be accessed from the [Script Editor](https://docs.isaacsim.omniverse.nvidia.com/latest/development_tools/omniverse_script_editor.html) or through the standalone [Python Environment](Python_Scripting_and_Tutorials.md). Enabling the ROS 2 Bridge gives access to [rclpy](https://github.com/ros2/rclpy), the ROS 2 client library for Python. This makes it possible to write your custom ROS 2 code containing nodes, services and actions, which can directly access and modify data from the scene and the simulated robot when scripting in Python. ROS 2 custom message support is enabled by sourcing your workspace before running Isaac Sim. Refer to the [ROS 2 Python Custom Messages](ROS_2.md) tutorial.

ROS 2 OG nodes can also be created, modified and connected to form an Action Graph using their Python APIs.

## Simulate Scene

After the environment and robots have been imported and the action graphs for ROS 2 have been set up, we can start simulating the scene. After you hit play in simulation, all ROS 2 OG nodes will enter the *active* state and will publish and subscribe to data depending on how the graph was set up. An important note here is that all ROS 2 OmniGraph nodes depend on the simulation being in the running or active state, which happens after hitting play.

## ROS 2 Packages

After starting the simulation, developers can use their ROS 2 packages to control the simulated robot and scene. The ROS 2 OG nodes or your Python code will perform the role of interfacing with your ROS 2 software and controlling the simulated robot in the scene. For example, sensor and robot state data can be sent using the ROS 2 bridge, which the robotics software stack can then consume. These algorithms might output actions on the basis of the input received. Then, the simulated robot performs these actions.

## Next Steps

Continue on to the first tutorial in the ROS 2 Tutorials series, [URDF Import: Turtlebot](ROS_2.md), to import a TurtleBot URDF.

---

<!-- page: ros2_tutorials/tutorial_series/index | ROS 2 Tutorial Series -->

# ROS 2 Tutorial Series

---

<!-- page: ros2_tutorials/tutorial_series/tutorial_ros2_turtlebot | URDF Import: Turtlebot -->

# URDF Import: Turtlebot

NVIDIA Isaac Sim has several tools to facilitate integration with ROS systems. There is the ROS 2 bridge, a method to import URDF, and much more. This tutorial series gives examples of how to use these tools.

## Learning Objectives

In this example, you set up a [Turtlebot3](https://emanual.robotis.com/docs/en/platform/turtlebot3/overview) in Isaac Sim and enable it to drive around.

If you already have a robot with rigged joints and properties in USD format, and you want to jump straight into using our ROS 2 bridge, go to the next tutorial in the series [Driving TurtleBot using ROS 2 Messages](ROS_2.md).

## Getting Started

**Prerequisite**

- Completed [ROS 2 installation](Installation.md) so that ROS 2 is available and the ROS 2 extension is enabled.

- Basic understanding of ROS workspaces.

- Install xacro using the following command:

  **Linux**

  ```bash
  sudo apt install ros-$ROS_DISTRO-xacro
  ```

  **Windows (Pixi)**

  ```bash
  pixi add ros-$ROS_DISTRO-xacro
  ```

## Importing TurtleBot URDF

- With ROS 2 Jazzy or Lyrical active in your terminal, clone the `jazzy` branch of the TurtleBot3 repository to get the Burger URDF and meshes.

  ```bash
  git clone --branch jazzy https://github.com/ROBOTIS-GIT/turtlebot3.git turtlebot3
  ```

- Locate the URDF file for Turtlebot3 Burger in `turtlebot3/turtlebot3_description/urdf/turtlebot3_burger.urdf` and navigate to that directory.

  ```bash
  cd turtlebot3/turtlebot3_description/urdf
  ```

- In the same terminal, pre-process the URDF file to manually remove the namespace argument values and save to the `tb3_burger_processed.urdf` file:

  **Linux**

  ```bash
  namespace=""
  xacro ./turtlebot3_burger.urdf "namespace:=${namespace:+$namespace/}" > tb3_burger_processed.urdf
  ```

  **Windows (Pixi)**

  The [ROS 2 installation instructions](Installation.md) prescribe Command Prompt. Use the matching tab below for the shell you launched `pixi shell` from:

  **Command Prompt**

  ```winbatch
  xacro .\turtlebot3_burger.urdf "namespace:=" > tb3_burger_processed.urdf
  ```

  **PowerShell**

  In PowerShell, the `>` redirect operator writes UTF-16 LE, which the URDF importer cannot parse. Pipe through `Out-File -Encoding utf8` so the file is written as UTF-8:

  ```powershell
  xacro .\turtlebot3_burger.urdf "namespace:=" | Out-File -Encoding utf8 tb3_burger_processed.urdf
  ```

1. Click **File > Import**, then locate the URDF file and select it.
2. Select the Base Type as “Mobile” to indicate that the robot has a moveable base
3. Optionally, set Robot Type *Wheeled* to denote that the robot is a wheeled robot on the robot schema.
4. Verify that the configuration of the robot matches the following:
5. Click **Import**, the URDF importer will automatically open this file

### Tune the Robot

Importing the URDF automatically imports material, physical, and joint properties whenever it is available and has matching categories in NVIDIA Isaac Sim. However, when there are no available or matching categories, or if the units are different between the two systems, what gets automatically filled in might not be accurate and changes the robot’s behavior. Here are some properties that can be tuned to correct the robot’s behavior.

**Frictional Properties**

If your robot’s wheels are slipping, try changing the friction coefficients of the wheels and potentially the ground as well following steps in [Tutorial 2: Assemble a Simple Robot](Robot_Setup.md).

**Physical Properties**

If no explicit mass or inertial properties are given, the physics engine will estimate them from the geometry mesh. To update the mass and inertial properties, find the prim that contains the rigid body for the given link. You can verify this by finding **Physics > Rigid Body** under its property tab. If it already has a “Mass” category under its **Physics** property tab, modify them accordingly. If there isn’t already a “Mass” category, you can add it by clicking on the **+Add** button on top of the Property tab, and select **Physics > Mass**.

**Joint Properties**

If your robot is oscillating at the joint or moving too slow, take a look at the stiffness and damping parameters for the joints. High stiffness makes the joints snap faster and harder to the desired target, and higher damping smooths but also slows down the joint’s movement to target. For pure position drives, set relatively high stiffness and low damping. For velocity drives, stiffness must be set to zero with a non-zero damping.

1. Go to **Tools > Robotics > Gain Tuner**.
2. In the **Gain Tuner** window, select the imported TurtleBot from the **Robot** dropdown.
3. On the **Gain Settings** tab, set **Damping / Kd** to `10000000.0` for `wheel_left_joint` and `wheel_right_joint`.
4. In the **Save Target** row, keep the physics layer selected and click **Save**.

### Assemble the scenes

1. For the purpose of this tutorial series, use an Isaac environment, later you can import the robot into any environment of your choosing. Open the environment by going to the Isaac Sim Content browser and clicking **Isaac Sim/Environments/Simple_Room/simple_room.usd**. If you do not want to use the provided environment, make sure there is a *GroundPlane* and a *PhysicsScene* to your environment. Both can be found in **Create > Physics**. You might also need some lighting, play with the various types of lighting in **Create > Lights** to get the desired effect.
2. On a new stage, drag the `simple_room.usd` onto the stage, and place it at the origin by zeroing out all the *Translate* components in the **Transform Property**. You may need to zoom in a bit to observe the table inside the room
3. Add the TurtleBot to the stage by dragging the `tb3_burger_processed.usda` asset created by the URDF importer onto the stage.
4. When the Turtlebot is first imported, it will be on the table. Place it just above the floor of the room using the gizmo. The transform used in the screenshot is `(0, 1.5, -0.75)`.
5. Press **Play** and you validate that you observe the Turtlebot fall onto the floor.

## Summary

This tutorial covered the following topics:

1. URDF import
2. Tuning the robot parameters

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [Driving TurtleBot using ROS 2 Messages](ROS_2.md), to learn how to add OmniGraph nodes to move the robot, and ROS 2 bridge nodes to connect to the ROS network.

### Further Learning

- More details [URDF Importer Extension](Importers_and_Exporters.md).
- More details on world building [Tutorial 3: Articulate a Basic Robot](Robot_Setup.md).
- More details about [Gain Tuner Extension](Robot_Setup.md) and [Physics Inspector](Physics.md).

---

<!-- page: ros2_tutorials/tutorial_series/tutorial_ros2_drive_turtlebot | Driving TurtleBot using ROS 2 Messages -->

# Driving TurtleBot using ROS 2 Messages

The ROS 2 bridge comes with a few popular rostopics that are packaged for ease of use. Here the focus is on the procedures for using them.

The steps to connect NVIDIA Isaac Sim to ROS can be done:

- using the UI
- scripting inside the extension workflow
- scripting inside the standalone Python workflow

Refer to [Development Methods](Workflows.md) for details of different workflows. The UI method using existing OmniGraph nodes is demonstrated. Introductions to other methods are listed in the [Further Learning](ROS_2.md) section.

## Learning Objectives

In this example, you enable a [Turtlebot3](https://emanual.robotis.com/docs/en/platform/turtlebot3/overview) to drive around and subscribe to a twist message through the ROS network. You learn to:

- Add controllers to Turtlebot3
- Introduce the ROS 2 bridge and ROS OmniGraph (OG) nodes
- Setup the robot to be driven by a ROS 2 Twist message

## Getting Started

**Prerequisite**

- Having a rigged Turtlebot, or completed [URDF Import: Turtlebot](ROS_2.md).
- Completed [ROS 2 installation](Installation.md) so that ROS 2 is available and the ROS 2 extension is enabled.

With Pixi, run the ROS 2 topic commands from `pixi shell` in your built workspace.

## Main Concepts

### Driving the Robot

At the end of [URDF Import: Turtlebot](ROS_2.md), the robot has drivable joints, and when given a target position or velocity, it can move the joints to match the targets. Typically, you want to control the vehicle speed and not the individual wheel speed. Therefore, add the appropriate controllers. For Turtlebot3, a wheeled robot with two wheels, the nodes needed are `Differential Controller` and `Articulation Controller`. The `Differential Controller` node converts vehicle speed to wheel speed, and the `Articulation Controller` node sends the commands to the joint drives.

For more instructions on how to connect nodes, refer to [Isaac Sim OmniGraph Tutorial](Omnigraph.md).

### Connecting to ROS 2

As part of our ROS 2 bridge, there are nodes that are subscribers and publishers of specific messages, some utility nodes such as keeping track of simulation time and context ID. You will also find “Helper Nodes”, which are gateways to more complex OmniGraphs that we abstract away from users.

To establish a ROS 2 bridge for a specific topic, the steps can be generalized to the following:

- open an action graph
- add the OG nodes relevant to the desired ROS 2 topics
- modify any properties as needed
- connect the data pipeline

The ROS 2 publisher nodes are where NVIDIA Isaac Sim data gets packaged into ROS messages and sent out to the ROS network, and subscriber nodes are where ROS 2 messages are received and allocated to the corresponding NVIDIA Isaac Sim parameters. So to use them, you must pipe in and out the necessary data, as directed by the properties of each node. If you need to publish or subscribe to messages beyond the ones that are provided, review [Custom Python Nodes](Omnigraph.md), or [Custom C++ Nodes](Omnigraph.md) for ways to integrate custom OmniGraph nodes.

## Putting It Together

### Building the Graph

1. In the **Stage** panel, select the main robot prim `/World/tb3_burger_processed` so the new Action Graph is created directly under it. Drive controller graphs (differential, Ackermann, holonomic, and so on) act on the robot’s articulation as a whole, so they belong at the robot root rather than under a single link.
2. Open Visual Scripting: **Window > Graph Editors > Action Graph**. An **Action Graph** window will appear on the bottom, you can dock it wherever convenient.
3. Click on the **New Action Graph** icon in the middle of the **Action Graph** window. Name the graph `ROS_Drive`. The resulting graph path is `/World/tb3_burger_processed/ROS_Drive`.
4. Inside the **Action Graph** window, there is a panel on the left hand side with all the OmniGraph Nodes (or OG nodes). All ROS 2 related OG nodes are listed under *Isaac Ros2*. You can also search for nodes by name. To place a node into the graph, drag it from the node list into the graph window.
5. Build a graph that matches the one below.

### Graph Explained

- **On Playback Tick Node**: Producing a tick when simulation is “Playing”. Nodes that receive ticks from this node will execute their compute functions every simulation step.

- **ROS2 Context Node**: ROS 2 uses DDS for its middleware communication. DDS uses [Domain ID](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Domain-ID.html) to allow for different logical networks to operate independently even though they share a physical network. ROS 2 nodes on the same domain can freely discover and send messages to each other, while ROS 2 nodes on different domains cannot. ROS 2 context node creates a context with a given Domain ID. It is set to 0 by default. If *Use Domain ID Env Var* is checked, it will import the `ROS_DOMAIN_ID` from the environment in which you launched the current instance of Isaac Sim.

- **ROS2 Subscribe Twist Node**: Subscribing to a Twist message. Specify the ROS 2 topic’s name `/cmd_vel` in the *topicName* field in its Property Tab.

  - The subscriber nodes often have a *Exec Out* field. This acts similar to a tick and will send a signal when a message is received by the subscriber. In this case, the differential controller must be ticked each frame regardless of when a new command arrives. Therefore, for this situation, the Differential Node’s *Exec In* is ticked by the output of the *On Playback Tick* node rather than the subscriber node.

- **Scale To/From Stage Unit Node**: Convert assets or inputs to stage unit.

- **Break 3-Vector Node**: The output of the Twist subscriber node is linear and angular velocities, both 3-dimensional vectors. But the input of the differential controller node only takes a forward velocity and rotation velocity in z-axis, therefore you must decompose the array and extract the corresponding elements before feeding them into the differential controller node.

- **Differential Controller Node**: This node receives desired vehicle speed and calculates the wheel speed of the robot. It needs the wheel radius and distance between the wheels to make that calculation. It can also receive optional speed limit parameters to cap off wheel speed. Type in the property tab the wheel radius, the distance between the wheels, and the maximum linear speed for the vehicle as seen in table below to match the Turtlebot.

  | Field | Value |
  | --- | --- |
  | Max Angular Speed | 1.0 |
  | Max Linear Speed | 0.22 |
  | Wheel Distance | 0.16 |
  | Wheel Radius | 0.025 |

- **Articulation Controller Node**: This node is assigned to a target robot, then takes in the names or the indices of the joints that need to be moved, and moves them by the commands given in *Position Commands*, *Velocity Commands*, or *Effort Commands*.

  - Tick *Exec In* with **On Playback Tick** so the last command keeps executing between Twist messages.

  1. Set the **target** to `/World/tb3_burger_processed`. The asset’s `IsaacRobotAPI` and `ArticulationRootAPI` resolve the articulation automatically (see [Add Articulation](Robot_Setup.md)).
  2. Wire two **Constant Token** nodes into the **Make Array** node, in this order: `wheel_left_joint` first, then `wheel_right_joint`. The order must match the **Differential Controller**’s output.

  - Use **Constant Token** (not **Constant String**) — OmniGraph arrays require the *token* type.

### Verifying ROS Connections

1. Press **Play** to start ticking the graph and the physics simulation.

2. In a separate ROS-sourced terminal, check that the associated ROS 2 topics exist with `ros2 topic list`. Verify that `/cmd_vel` is listed along with `/rosout` and `/parameter_events`.

3. Now a twist message can be published to the `/cmd_vel` topic to control the robot. Let’s drive it forward with the command:

   ```bash
   ros2 topic pub /cmd_vel geometry_msgs/Twist "{'linear': {'x': 0.2, 'y': 0.0, 'z': 0.0}, 'angular': {'x': 0.0, 'y': 0.0, 'z': 0.0}}"
   ```

4. To stop the robot from moving, publish a zero velocity command:

   ```bash
   ros2 topic pub /cmd_vel geometry_msgs/Twist "{'linear': {'x': 0.0, 'y': 0.0, 'z': 0.0}, 'angular': {'x': 0.0, 'y': 0.0, 'z': 0.0}}"
   ```

5. To drive the TurtleBot with your keyboard, run the teleoperation node in your external-node terminal.

   **Ubuntu system ROS**

   ```bash
   sudo apt install ros-$ROS_DISTRO-teleop-twist-keyboard
   ros2 run teleop_twist_keyboard teleop_twist_keyboard
   ```

   **Windows with Jazzy Pixi**

   Run from the built `jazzy_ws` directory. Pixi installs the keyboard package.

   ```winbatch
   pixi run ros2 run teleop_twist_keyboard teleop_twist_keyboard
   ```

### Troubleshooting

Make sure your robot is on the ground. The table has a different property therefore making it hard for the robot to move on it. To change properties of either the ground or the wheels, go to [Tutorial 3: Articulate a Basic Robot](Robot_Setup.md).

## Summary

This tutorial covered the following topics:

1. Drive the robot using the Differential Controller and the Articulation Controller
2. Introduction to ROS 2 Bridge OmniGraph nodes
3. Subscribing to a ROS 2 Twist message

### Next Steps

- Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Clock](ROS_2.md), to learn how to set up ROS 2 Clock publishers and subscribers with NVIDIA Isaac Sim.

### Further Learning

- Scripting inside the extension workflow is introduced in [ROS 2 Joint Control: Extension Python Scripting](ROS_2.md).
- Scripting using the standalone Python workflow is introduced in [ROS 2 Bridge in Standalone Workflow](ROS_2.md)
- Scripting OmniGraph nodes is introduced in [OmniGraph via Python Scripting Tutorial](Omnigraph.md).
- Building custom OmniGraph Python nodes is introduced in [Custom Python Nodes](Omnigraph.md)
- Building custom OmniGraph C++ nodes is introduced in [Custom C++ Nodes](Omnigraph.md)
- Auto-generated topic namespaces driven by the graph’s prim path are covered in [Automatic ROS 2 Namespace Generation](ROS_2.md).

---

<!-- page: ros2_tutorials/tutorial_series/tutorial_ros2_clock | ROS 2 Clock -->

# ROS 2 Clock

## Learning Objectives

In this example, we will:

- Have a brief discussion on the ROS 2 Clock publisher and subscriber
- Publish simulation time to ROS 2 as a Clock message
- Subscribe to a ROS 2 Clock message
- Add a Clock Action Graph using the menu shortcut
- Set the simulation time origin for ROS 2 timestamps

## Getting Started

**Prerequisite**

- Complete [ROS 2 installation](Installation.md).
- If using multiple systems, set the `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable as per instructions in [ROS 2 installation](Installation.md) before launching Isaac Sim, as well as any terminal where ROS messages will be sent or received, and ROS 2 Extension is enabled.

**Note**

In Windows 11, depending on your machine’s configuration, RViz2 might not open properly.

## Simulation Time and Clock

For external ROS 2 nodes to synchronize with simulation time, a clock topic is usually used. Many ROS 2 nodes such as RViz2 use the parameter `use_sim_time`, which if set to *True* will indicate to the node to begin subscribing to the `/clock` topic and synchronizing to the published simulation time.

You can either set this parameter in a ROS 2 launch file or set the parameter using the following command in a new ROS 2-sourced terminal:

```bash
ros2 param set /node_name use_sim_time true
```

Make sure to replace `/node_name` with whatever node you are currently running. If setting using the terminal, the node must already be running first before setting the parameter.

## Running ROS 2 Clock Publisher

1. Go to **Window > Graph Editors > Action Graph** to create an Action graph.
2. Add the following OmniGraph nodes into the Action graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.
- **ROS 2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.
- **Isaac Read Simulation Time** node to retrieve current simulation time. Note: By default the simulation time increases monotonically, meaning regardless of whether simulation is stopped and re-played, the time will continue incrementing. This is mainly to prevent issues that can arise with the time jumping back when simulation resets. You can set `resetOnStop` to True if you would like the clock to start from 0 every time simulation is reset.
- **ROS 2 Publish Clock** node to publish simulation time to the `/clock` topic.

3. Start RViz in a new ROS 2-sourced terminal.

   ```bash
   ros2 run rviz2 rviz2
   ```

   Take note of the **ROS Time** and **ROS Elapsed** times listed at the bottom of the RViz window. These display the wall time and, typically, match the **Wall Time** and **Wall Elapsed** fields.

4. In a new ROS 2-sourced terminal set the `use_sim_time` parameter to true for the RViz node. Ensure that simulation is stopped in Isaac Sim.

   ```bash
   ros2 param set /rviz use_sim_time true
   ```

   Notice in RViz that **ROS Time** and **ROS Elapsed** are now both 0.

5. In Isaac Sim click **Play**.

   In RViz, **ROS Time** is now identical to the simulation time published from Isaac Sim over the `/clock` topic.

## Publishing System Time

While publishing the simulation time is the most common workflow, there can be certain workflows that require certain messages to contain system time. To publish system time over the clock topic follow these steps:

1. Go to **Window > Graph Editors > Action Graph** to create an Action graph.
2. Add the following OmniGraph nodes into the Action graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.
- **ROS2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.
- **Isaac Read System Time** node to retrieve current system time.
- **ROS2 Publish Clock** node to publish system time to the `/clock` topic.

3. In Isaac Sim click **Play**. To observe the system timestamp published from Isaac Sim over the `/clock` topic run the following command in a ROS-sourced terminal:

   ```bash
   ros2 topic echo /clock
   ```

**Camera Helper and RTX Lidar nodes**

In upcoming tutorials you will observe the [ROS 2 Camera Helper node](ROS_2.md) and the [ROS2 RTX Lidar Helper node](ROS_2.md). As both of these nodes automatically generate a sensor publishing pipeline, to use system timestamps for their publishers, ensure that their `useSystemTime` input field is set to True.

## Running ROS 2 Clock Subscriber

1. Open a new stage. Go to **Window > Graph Editors > Action Graph** to create an Action graph.
2. Add the following OmniGraph nodes into the Action graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.
- **ROS2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.
- **ROS2 Subscribe Clock** node to subscribe to external timestamp data.

3. Start simulation by clicking **Play**. Select the *ROS2 Subscribe Clock* node inside the action graph to view its `timeStamp` output in the **Property** window. Verify that the timestamp is 0.

4. In a new ROS 2-sourced terminal run the following command to manually publish a clock message once:

   ```bash
   ros2 topic pub  -t 1 /clock rosgraph_msgs/Clock "clock: { sec: 1, nanosec: 200000000 }"
   ```

   Verify that the `timeStamp` value in the *ROS2 Subscribe Clock* OmniGraph node changes to 1.2.

5. Change the previous command with different *sec* and *nanosec* values to observe those values being reflected in the `timeStamp` field of the *ROS2 Subscribe Clock* OmniGraph node.

## Graph Shortcut

We provide a menu shortcut to build a clock graph within just a few clicks. Go to **Tools > Robotics > ROS 2 OmniGraphs > Clock**. If you don’t observe any ROS 2 graphs listed, you need to enable the ROS 2 bridge. A popup box will appear asking for the parameters needed to populate the graphs. Provide the graph path and click **OK**, verify that a graph publishing the simulated clock appears on the stage.

## Set the simulation time origin

By default, published simulation timestamps start at zero. Set a simulation time origin to add an offset, such as a Unix timestamp, to the published `/clock` time while keeping the internal simulation clock zero-based.

The simulation time origin must be a finite value in the range `[0, 2147483647.0]` seconds. Set or change it only while the timeline is stopped.

1. Close Isaac Sim. In the simulator terminal configured in [ROS 2 installation](Installation.md), launch it with a simulation time origin.

   **Linux**

   ```bash
   ./isaac-sim.sh '--/exts/isaacsim.core.simulation_manager/simulation_time_origin="1700000000.0"'
   ```

   **Windows (Command Prompt)**

   Save the decimal string in a file named `clock_origin.toml` in the Isaac Sim installation directory.

   ```toml
   [settings]
   exts."isaacsim.core.simulation_manager".simulation_time_origin = "1700000000.0"
   ```

   Launch from the installation directory.

   ```winbatch
   isaac-sim.bat --merge-config=clock_origin.toml --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
   ```

2. Create a clock graph by selecting **Tools > Robotics > ROS 2 OmniGraphs > Clock**, keeping the default graph path, and selecting **OK**.

3. Click **Play**. In your external-node terminal, inspect one message from the `/clock` topic. With Pixi, run `pixi shell` from the built workspace first.

   ```bash
   ros2 topic echo /clock --once
   ```

   The `sec` field is near `1700000000` plus the elapsed simulation time instead of starting near zero.

4. Click **Stop**. Open **Window > Script Editor**, and run the following code to change the origin through the Python API:

   ```python
   from isaacsim.core.simulation_manager import SimulationManager
   
   SimulationManager.set_simulation_time_origin(1_600_000_000.0)
   ```

   The method returns `True` when it applies the new origin. It returns `False` if the value is invalid or the timeline is playing or paused.

5. Click **Play**, and inspect `/clock` again without changing the clock graph or any ROS 2 nodes:

   ```bash
   ros2 topic echo /clock --once
   ```

   The `sec` field is now near `1600000000` plus the elapsed simulation time. This change demonstrates that the origin is global and does not require changes to individual publishers.

Other ROS 2 publishers that use Isaac simulation time automatically apply the same origin to their message timestamps. Later tutorials in this series configure these publishers for cameras, lidar, transforms, odometry, and joint states.

## Summary

This tutorial covered:

1. Explanation for using the `/clock` topic and the `use_sim_time` ROS parameter for time synchronization.
2. Creating and using ROS 2 Clock Publisher and Subscriber nodes.
3. Setting the simulation time origin from a Kit setting or the Python API.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Publish Real Time Factor (RTF)](ROS_2.md).

---

<!-- page: ros2_tutorials/tutorial_series/tutorial_ros2_rtf | ROS 2 Publish Real Time Factor (RTF) -->

# ROS 2 Publish Real Time Factor (RTF)

## Learning Objectives

This tutorial will demonstrate publishing the Real Time Factor (RTF) of Isaac Sim as a ROS 2 Float 32 message.

## Getting Started

- Enable the `isaacsim.ros2.bridge` Extension in the **Extension Manager** window by navigating to **Window** > **Extensions**.

## Publish RTF

The RTF indicates how fast or slow simulation is running with respect to the real-time. It is calculated per frame as `RTF = simulated_elapsed_time / real_elapsed_time`. If RTF is greater than one, the simulation time is running faster than wall clock time. If RTF is less than one, the simulation is running slower than real-time.

1. Go to **Tools > Robotics > ROS 2 OmniGraphs > Generic Publisher**. The parameter pop-up window will appear.

2. Select **Publish RTF as Float32** and click **OK**.

3. A new Action Graph will be created with the Isaac Real Time Factor node connected to a generic ROS2 Publisher node, which is set up to publish `std_msgs/msg/Float32` ROS messages.

4. Select the Action Graph prim found at */Graph/ROS_GenericPub*. Right click on it and choose **Open Graph**. The autogenerated graph should match the following:

5. Click **Play** to start simulation.

6. In a ROS 2-sourced terminal run the following command to view the RTF value published from Isaac Sim.

   ```bash
   ros2 topic echo /topic
   ```

   For an unloaded system, RTF should be close to 1.0.

## Summary

This tutorial covered using an OmniGraph shortcut to automatically generate a ROS 2 RTF publisher graph.

### Next Steps

- Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Cameras](ROS_2.md), to learn how to add cameras and receive ground truth synthetic perception data through ROS 2 topics.

---

<!-- page: ros2_tutorials/tutorial_series/tutorial_ros2_camera | ROS 2 Cameras -->

# ROS 2 Cameras

Publish RGB and depth images from a simulated camera to ROS 2 and view them in RViz2.

## Getting started

Set up ROS 2 and enable the bridge as described in [ROS 2 installation](Installation.md). The examples use the scene from [URDF Import: Turtlebot](ROS_2.md) and assume familiarity with ROS 2 topics, [Action Graphs](Omnigraph.md), and [camera sensors](Robot_Setup.md).

**Note**

In Isaac Sim 6.0, the `frameSkipCount` input on `ROS2 Camera Helper` and `ROS2 Camera Info Helper` is deprecated. Set `omni:sensor:tickRate` on the camera prim (which must have `OmniSensorAPI` applied) to control publish rate instead. See [Multi-Tick Rendering](Sensors.md) for the migration guide.

## Setting up cameras

Create two cameras under `/World` named `Camera_1` and `Camera_2`. Aim them at the room from different positions. Later tutorials use these same prim paths. For camera creation and positioning, see [Tutorial 4: Add Camera and Sensors to a Robot](Robot_Setup.md).

To preview a camera, select it from the **Cameras** menu in the upper-left corner of the viewport. Open **Window > Viewports > Viewport 2** to see both views at once.

## Graph shortcut

Use the Camera shortcut to create both image publishers in one Action Graph.

1. Open **Tools > Robotics > ROS 2 OmniGraphs > Camera**. Enable the ROS 2 bridge if the menu is missing.
2. Under **Graph setup**, set **Camera prim** to `/World/Camera_1`. Keep the other defaults. The shortcut creates a render product for this camera.
3. Under **Publish**, leave **Color image** set to **RGB8** on `/rgb` and **Depth image** enabled on `/depth`.
4. Select **Create graph** and press **Play**.

To check both streams, continue to [Verifying ROS connection](ROS_2.md). To build the graph by hand, follow [Building the graph for an RGB publisher](ROS_2.md).

## Building the graph for an RGB publisher

Build the RGB8 graph manually if you want to edit the nodes yourself.

1. In the **Stage** panel, select `/World/Camera_1`. Placing the graph under the camera keeps them together when you reference the camera into another scene.
2. Open **Window > Graph Editors > Action Graph**. Select **New Action Graph** and name it `Camera_1_Graph`. Its path is `/World/Camera_1/Camera_1_Graph`.
3. Connect the nodes as shown and set their inputs to the values in the table.

| Node | Input | Value |
| --- | --- | --- |
| Isaac Create Render Product | `cameraPrim` | `/World/Camera_1` |
| Isaac Create Render Product | `enabled` | `True` |
| ROS 2 Camera Helper | `type` | `rgb` |
| ROS 2 Camera Helper | `topicName` | `rgb` |
| ROS 2 Camera Helper | `frameId` | `turtle` |

To add the depth stream, connect a second **ROS 2 Camera Helper** to the same execution, context, and render product outputs. Use the same `frameId` and set both `type` and `topicName` to `depth`. Press **Play** to publish the selected streams.

### Graph explained

- **On Playback Tick** drives the graph during playback.
- **Isaac Run One Simulation Frame** runs the setup once when playback starts.
- **Isaac Create Render Product** creates the render product and supplies its path to the Camera Helper.
- **ROS 2 Context** selects the ROS domain. Enable **Use Domain ID Env Var** to read `ROS_DOMAIN_ID` from the launch environment.
- **ROS 2 Camera Helper** attaches a writer to the render product and publishes the selected `type` on `topicName`. During playback, the helper creates a session-only postprocessing graph under `/Render/PostProcess/SDGPipeline`.

## Depth and other perception ground truth data

Enable **Depth image** or **Depth point cloud** in the Camera shortcut to publish measurements from the same camera. You can also enable **Instance segmentation**, **Semantic segmentation**, and tight 2D, loose 2D, or 3D bounding boxes. For segmentation and bounding boxes, annotate your scene first. See the [Isaac Sim Replicator tutorials](Synthetic_Data_Generation.md) and the [annotator reference](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/annotators_details.html).

To add an output to an existing graph, enable **Add to existing graph**, enter its **Graph path**, select the additional output, and click **Add to graph**.

Each **ROS 2 Camera Helper** publishes one output type. The shortcut creates a helper for each selected output. When building a graph manually, set each helper’s `type` before playback. To change the type after its pipeline has been created, use a new helper or reload the stage and change the type before pressing **Play**.

Bounding box publishers require the ROS `vision_msgs` package. For the bundled ROS libraries, see [Launch the simulator](Installation.md). The Content Browser sample **Isaac Sim > Samples > ROS2 > Scenario > turtlebot_tutorial.usd** shows multiple cameras and topics.

## Verifying ROS connection

While the simulation plays, check both topics in a ROS 2-sourced terminal. Each command should report `sensor_msgs/msg/Image`.

```bash
ros2 topic type /rgb
ros2 topic type /depth
```

To measure the frame rate, run `ros2 topic hz /rgb` or `ros2 topic hz /depth`. Open `rviz2` and add two **Image** displays. Set one display’s **Topic** to `/rgb` and the other’s to `/depth`. On Linux, you can also inspect depth with `ros2 run rqt_image_view rqt_image_view /depth`.

## Color formats and compression

**Only RGB8 supports H.264 or HEVC compression in the Camera shortcut and Camera Helper.** Choosing **NV12**, **NV21**, or **NV24** resets **Compression** to **None** and disables the control. Choose **RGB8** to enable it again. Uncompressed outputs use `sensor_msgs/msg/Image`. H.264 and HEVC use `sensor_msgs/msg/CompressedImage`.

| Pixel format | Compression | Camera Helper `type` | Default topic |
| --- | --- | --- | --- |
| RGB8 | None (default) | `rgb` | `/rgb` |
| RGB8 | H.264 | `rgb_h264` | `/rgb/compressed` |
| RGB8 | HEVC | `rgb_hevc` | `/rgb/compressed` |
| NV12 | None | `nv12` | `/nv12` |
| NV21 | None | `nv21` | `/nv21` |
| NV24 | None | `nv24` | `/nv24` |

For NV outputs, the helper converts the render product’s color image to limited-range BT.601 YUV and preserves its width and height. NV12 and NV21 require even dimensions. NV24 supports odd dimensions too. To publish pixels you prepare yourself, see [Publishing custom pixel buffers from Python](ROS_2.md).

### Displaying NV12, NV21, or NV24 in RViz2

For uncompressed NV12, NV21, or NV24 images, the `image_converter` node reads the `encoding` field of each `sensor_msgs/msg/Image` message and converts the pixels to RGB8. For H.264 or HEVC streams, follow [ROS 2 Compressed Images](ROS_2.md) to decode and display the video in RViz2.

If you chose **NV21** in the Camera shortcut and kept the default topic, start playback and run the following command in a terminal with the Isaac Sim ROS workspace sourced. On a native Ubuntu ROS installation, install PyAV first with `sudo apt install python3-av`.

```bash
ros2 run isaac_image_converter image_converter --ros-args -p input_topic:=/nv21
```

In RViz2, add an **Image** display and select `/nv21/raw`. For NV12 or NV24, set `input_topic` to your camera topic, such as `/nv12` or `/nv24`. The node appends `/raw` to the input topic by default. Set `output_topic` to choose a different name.

## Publishing custom pixel buffers from Python

For standard camera output, choose RGB8, NV12, NV21, or NV24 in the [Camera shortcut](ROS_2.md). The Camera Helper prepares the pixels for you.

The Python example below is an alternative for custom pixel layouts or frames your application already produces. It uses **ROS2 Publish Image** (`isaacsim.ros2.bridge.ROS2PublishImage`) to publish your bytes as a `sensor_msgs/msg/Image`. Set `encoding` to the supported ROS encoding that describes your buffer, and set `width` and `height` to the image dimensions.

### Packing a camera frame in Python

This example uses OpenCV and NumPy to pack a rendered RGBA frame as NV12.

1. In an Action Graph, connect **On Impulse Event** (`outputs:execOut`) to **ROS2 Publish Image** (`inputs:execIn`). The script sends an impulse when the pixel buffer is ready.
2. Set the publisher’s `encoding` to `nv12`, `width` to `640`, and `height` to `360`. Connect the **Simulation Time** output of **Isaac Read Simulation Time** to the publisher’s `timeStamp` input.
3. Define the following functions in the **Script Editor**. Replace the camera, publisher, and impulse node paths with the paths on your stage.

```python
import asyncio
import cv2
import numpy as np
import omni.graph.core as og
import omni.kit.app
import omni.replicator.core as rep
import omni.timeline


def update_nv12(rgb, data: og.Attribute, publish: og.Attribute) -> None:
    """Write one complete camera frame, then trigger the image publisher."""
    rgba = rgb.get_data()
    if rgba.shape != (360, 640, 4):
        return  # The render product has not supplied a complete frame yet.
    pixels = 640 * 360
    i420 = cv2.cvtColor(rgba, cv2.COLOR_RGBA2YUV_I420).ravel()
    y, u, v = np.split(i420, [pixels, pixels + pixels // 4])
    nv12 = np.concatenate((y, np.column_stack((u, v)).ravel()))
    og.Controller.set(data, nv12)
    og.Controller.set(publish, True)


async def publish_while_playing() -> None:
    """Publish during playback and release the example's render product on Stop."""
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    data = og.Controller.attribute("/World/ActionGraph/PublishImage.inputs:data")
    publish = og.Controller.attribute("/World/ActionGraph/OnImpulseEvent.state:enableImpulse")
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    product = rep.create.render_product("/World/Camera_1", (640, 360), force_new=True)
    try:
        rgb.attach([product])
        while not timeline.is_stopped():
            if timeline.is_playing():
                update_nv12(rgb, data, publish)
            await app.next_update_async()
    finally:
        rgb.detach()
        product.destroy()
```

Press **Play**, then run `publish_task = asyncio.ensure_future(publish_while_playing())` once. The task pauses and resumes with the timeline. **Stop** ends the task, detaches the annotator, and releases its render product. Start playback and run the same line again for another session.

In a standalone script that manages its own render product and graph, call `update_nv12(rgb, data, publish)` before each simulation step where you want to publish.

To publish the original four-channel frame, set the publisher’s `encoding` to `rgba8`. In `update_nv12()`, replace the lines from `pixels = 640 * 360` through `og.Controller.set(data, nv12)` with `og.Controller.set(data, np.ascontiguousarray(rgba).ravel())`. Keep the impulse on the next line so the publisher runs after the write.

### Reading converted pixels from a render product

To read NV12 pixels from an existing render product, call `pixels = await read_nv12_frame(render_product_path)` from an async function during playback. Pass the render product’s prim path. The function waits for a nonempty frame and returns a copy that you can use after the annotator detaches.

```python
import numpy as np
import omni.kit.app
import omni.replicator.core as rep
import omni.timeline


async def read_nv12_frame(render_product_path: str) -> np.ndarray:
    """Read one NV12 frame from a render product during playback."""
    annotator = rep.AnnotatorRegistry.get_annotator("LdrColorSDIsaacConvertRGBAToNV12")
    annotator.attach([render_product_path])
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    try:
        await app.next_update_async()
        while timeline.is_playing():
            frame = annotator.get_data(do_array_copy=True, use_legacy_structure=False)
            pixels = (frame or {}).get("data")
            if pixels is not None and pixels.size:
                return pixels
            await app.next_update_async()
        raise RuntimeError("Playback stopped before the first NV12 frame arrived.")
    finally:
        annotator.detach()
```

For height `H` and width `W`, the first `H` rows of the returned `uint8` array hold Y. To read another layout, select its annotator from the table.

| Annotator name | Array shape | Chroma after the Y plane |
| --- | --- | --- |
| `LdrColorSDIsaacConvertRGBAToNV12` | `(H * 3 // 2, W)` | Interleaved U, V for each 2×2 block. |
| `LdrColorSDIsaacConvertRGBAToNV21` | `(H * 3 // 2, W)` | Interleaved V, U for each 2×2 block. |
| `LdrColorSDIsaacConvertRGBAToNV24` | `(H * 3, W)` | Interleaved U, V for each pixel. Use `pixels[H:].reshape(H, W, 2)` to index by image row and column. |

### Buffer layouts

Supply tightly packed bytes through `data`. For a linear `dataPtr`, also set `bufferSize` in bytes and `cudaDeviceIndex` to the device holding the buffer (`-1` for host memory). The publisher checks the buffer size against the encoding and dimensions before publishing. The encoding dropdown offers these layouts.

| Encoding | Layout | Expected buffer size |
| --- | --- | --- |
| `rgb8` | 3 bytes per pixel (default) | `width * height * 3` |
| `rgba8` | 4 bytes per pixel | `width * height * 4` |
| `32FC1` | One 32-bit float per pixel, such as depth | `width * height * 4` |
| `32SC1` | One 32-bit signed integer per pixel | `width * height * 4` |
| `nv12` | Full-resolution Y plane, then one interleaved U, V pair per 2×2 block | `width * height * 3 / 2` |
| `nv21` | Full-resolution Y plane, then one interleaved V, U pair per 2×2 block | `width * height * 3 / 2` |
| `nv24` | Full-resolution Y plane, then one interleaved U, V pair per pixel | `width * height * 3` |

For packed encodings, the ROS `Image.step` is the number of bytes in one row. For all three NV encodings, `step` is the width of the Y plane in bytes. NV12 and NV21 require even width and height. In NV24, the chroma plane has `2 * width` bytes per row.

## Camera Info Helper node

The **ROS 2 Camera Info Helper** publishes calibration in `sensor_msgs/msg/CameraInfo`. For a pinhole camera without a lens distortion schema, it derives focal lengths in pixels from the USD focal length, aperture, and render resolution. The principal point is at the image center.

\[f_x = W \,\frac{\mathrm{focalLength}}{\mathrm{horizontalAperture}}, \qquad f_y = H \,\frac{\mathrm{focalLength}}{\mathrm{verticalAperture}}, \qquad (c_x, c_y) = (W/2, H/2)\]

The renderer assumes square pixels, so the helper sets \(f_y = f_x\) when the calculated focal lengths differ. For a monocular camera, it publishes the intrinsic matrix \(K\) and projection matrix \(P\) in row-major order.

\[\begin{split}K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}, \qquad P = \begin{bmatrix} f_x & 0 & c_x & 0 \\ 0 & f_y & c_y & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}\end{split}\]

The monocular rectification matrix \(R\) is the identity. For a stereo pair, supply both render products. The helper uses the relative pose of the cameras to compute the rectification rotation and projection matrix for each image, including the stereo offset.

## Troubleshooting

If your depth image only shows black and white sections, it is likely that the field of view has “infinite” depth and has skewed the contrast. Adjust your field of view so that the depth range in the image is limited.

On slower or CPU-bound systems, large camera messages might be dropped, causing the RViz2 Image display to flicker. Reduce the camera resolution or publishing rate if this occurs.

## Next steps

- Continue the tutorial series with [RTX Lidar Sensors](ROS_2.md).
- To publish on demand or at a specific rate, see [ROS 2 Camera](ROS_2.md). For Python writer examples, see [Publishing Camera’s Data](ROS_2.md).
- To configure a stereo pair in standalone Python, see [Dingo-D Stereo](ROS_2.md).
- To derive ROS namespaces from camera prim paths, see [Automatic ROS 2 Namespace Generation](ROS_2.md).

---

<!-- page: ros2_tutorials/tutorial_series/tutorial_ros2_rtx_lidar | RTX Lidar Sensors -->

# RTX Lidar Sensors

Isaac Sim RTX or Raytraced Lidar supports both Solid State and Rotating Lidar configurations. Each RTX Sensor must be attached to its own viewport to simulate properly.

**Note**

In Isaac Sim 6.0, RTX Lidar publish rates are governed by the `omni:sensor:tickRate` attribute on the `OmniLidar` prim, not by `frameSkipCount` on the helper node. For `OmniLidar` prims, `omni:sensor:tickRate` must equal `omni:sensor:Core:scanRateBaseHz` for scan accumulation to behave correctly. See [Multi-Tick Rendering](Sensors.md) for the migration guide and a list of related known issues.

## Learning Objectives

In this example, you:

- Briefly introduce how to use RTX Lidar sensors.
- Create an RTX Lidar sensor.
- Publish sensor data to ROS 2 as LaserScan and PointCloud2 messages.
- Use the menu shortcut to create RTX Lidar sensor publishers.
- Put it all together and visualize multiple sensors in RViz2.

## Getting Started

**Important**

Make sure to source ROS 2 appropriately from the terminal before running Isaac Sim.

**Prerequisites**

- Completed the [ROS 2 Cameras](ROS_2.md) tutorial.

- `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable is set prior to launching Isaac Sim and ROS 2 bridge is enabled.

- OPTIONAL: Explore the inner workings of RTX Lidar sensors by reviewing [Overview](Sensors.md) and how to get [RTX Sensor Annotators](Sensors.md).

- Completed the [URDF Import: Turtlebot](ROS_2.md) tutorial so that Turtlebot is loaded and moving around.

- The optional portion of this tutorial requires the `isaac_tutorials` ROS 2 package, which is provided in [IsaacSim-ros_workspaces](https://github.com/isaac-sim/IsaacSim-ros_workspaces) repo.

- Complete [ROS 2 installation](Installation.md) to make sure the ROS 2 workspace environment is set up correctly.

- Optional. Open RViz2 to visualize the output. You can also check the data from the terminal. See [Verifying RTX Lidar ROS 2 topics](ROS_2.md).

  **Ubuntu system ROS**

  If you use a minimal ROS 2 installation, install RViz2 from your sourced ROS terminal.

  ```bash
  sudo apt install ros-$ROS_DISTRO-rviz2
  ```

  With ROS 2 Desktop installed, RViz2 is already available.

  ```bash
  rviz2
  ```

  **Pixi workspace**

  Run from the built workspace directory.

  ```console
  pixi run rviz2
  ```

**Note**

In Windows 11, depending on your machine’s configuration, RViz2 might not open properly. Some bandwidth-heavy topics might not be available to visualize in RViz2 in WSL.

## Adding a RTX Lidar ROS 2 Bridge

1. Add a 2D Lidar sensor. Go to **Create > Sensors > RTX Lidar > NVIDIA > Example Rotary 2D**.

2. To place the synthetic Lidar sensor at the same place as the robot’s Lidar unit, drag the Lidar prim under `/World/tb3_burger_processed/Geometry/base_footprint/base_link/base_scan`. Zero out any displacement in the **Transform** fields inside the **Property** tab. The Lidar prim should now be overlapping with the scanning unit of the robot.

3. Add a 3D Lidar sensor. Go to **Create > Sensors > RTX Lidar > NVIDIA > Example Rotary**.

4. To place the synthetic Lidar sensor at the same place as the robot’s Lidar unit, drag the Lidar prim under `/World/tb3_burger_processed/Geometry/base_footprint/base_link/base_scan`. Zero out any displacement in the **Transform** fields inside the **Property** tab. The Lidar prim should now be overlapping with the scanning unit of the robot.

5. Connect the ROS 2 bridge using OmniGraph nodes. Select `/World/tb3_burger_processed/Geometry/base_footprint/base_link/base_scan` in the **Stage** panel — lidar publisher graphs are tied to a specific sensor, so they belong next to the sensor prim rather than under the robot root. Open **Window > Graph Editors > Action Graph**, click **New Action Graph**, and name it `ROS_LidarRTX`. Add the following nodes to the graph:

   1. **On Playback Tick** — triggers downstream nodes when **Play** is pressed.
   2. **ROS 2 Context Node** — sets the ROS 2 [Domain ID](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Domain-ID.html) (defaults to 0; check `Use Domain ID Env Var` to inherit `ROS_DOMAIN_ID` from the launch environment).
   3. **Isaac Run One Simulation Frame** — runs the render-product pipeline once at startup for performance.
   4. **Isaac Create Render Product** — set `cameraPrim` to the 2D Lidar from step 1.
   5. **Isaac Create Render Product** (second instance) — set `cameraPrim` to the 3D Lidar from step 3.
   6. **ROS 2 RTX Lidar Helper** — connect the 2D render product output. Set `topicName` to `scan` and `frameId` to `base_scan`.
   7. **ROS 2 RTX Lidar Helper** (second instance) — connect the 3D render product output. Set `type` to `point_cloud`, `topicName` to `point_cloud`, `frameId` to `base_scan`, and check **Publish Full Scan**.

**Note**

When **type** is set to `laser_scan` in the *ROS2 RTX Lidar Helper* node, the LaserScan message will only be published when the RTX Lidar generates a full scan. For a rotary Lidar this is a full 360-degree rotation, while for a solid state Lidar this is the full azimuth of the Lidar, as configured in its profile. Depending on Lidar rotation rate and time step size, it can take multiple frames to complete the full rotary scan; that is, for render step size 1/60s, a rotary Lidar with rotation rate 10Hz would take six frames to complete a full scan, meaning the LaserScan message would be published once every six frames. Solid state Lidars complete the full scan in a single frame, so the corresponding LaserScan message would be published every frame.

PointCloud messages are published either every frame or after the full scan has been accumulated, based on the value of the *Publish Full Scan* setting in the *ROS2 RTX Lidar Helper* node.

After the graph has been set correctly, hit **Play** to begin simulation.

**Note**

By default, the viewport does not change when you press **Play**. The graph publishes LaserScan and PointCloud2 messages to ROS 2 topics but does not draw the Lidar output in the viewport. Use the `ros2 topic` commands or RViz2 below to confirm that data is flowing.

To also see the Lidar points in the viewport, check **Show Debug View** (`showDebugView`) on either **ROS 2 RTX Lidar Helper** node before pressing **Play**.

To verify the topics from the command line, which also works for headless and streaming setups, follow these steps:

1. In a new terminal with your ROS 2 environment sourced, list the active topics. Confirm that `/scan` and `/point_cloud` appear in the output.

   ```bash
   ros2 topic list
   ```

2. Check that messages are being published and at what rate. Press **Ctrl+C** to stop each command.

   ```bash
   ros2 topic hz /scan
   ros2 topic hz /point_cloud
   ```

3. Print a single message from each topic. The `--no-arr` flag hides the large point data array of the PointCloud2 message so that only the header and field layout are printed.

   ```bash
   ros2 topic echo /scan --once
   ros2 topic echo /point_cloud --once --no-arr
   ```

If a topic is missing, confirm that the simulation is playing, that the ROS 2 bridge is enabled, and that the terminal uses the same `ROS_DOMAIN_ID` as Isaac Sim.

To visualize the topics in RViz2:

1. Run RViz2 (`rviz2`) in a sourced terminal.
2. The lidar frame in Isaac Sim for the RTX Lidar is set to *base_scan*, update the fixed frame name in RViz accordingly.
3. Add LaserScan visualization and set topic to */scan*.
4. Add PointCloud2 visualization and set topic to */point_cloud*.

### Graph Shortcut

There is a menu shortcut to build multiple Lidar sensor graphs. Go to **Tools > Robotics > ROS 2 OmniGraphs > RTX Lidar**.

If the menu is unavailable, enable the ROS 2 bridge. Follow the [RTX Lidar ROS 2 quick start](Sensors.md) for the shortcut’s defaults and field descriptions. Select the sensor’s `OmniLidar` prim in the **Stage** panel and set **Lidar Prim** to its full path.

For the robot setup above, set **Frame ID** to `base_scan` to match the robot’s sensor frame and RViz2 configuration. For the 2D sensor, keep **Laser Scan** selected and set **LaserScan Topic** to `/scan` to match the verification commands above; the shortcut defaults to `/laser_scan`. For the 3D sensor, clear **Laser Scan**, select **Point Cloud**, and keep **Point Cloud Topic** at `/point_cloud`. Create a graph for each sensor, then press **Play**.

To append nodes to an existing graph, check **Add to an existing graph?** and set **Graph Path** to that graph’s path before clicking **OK**. The shortcut reuses the existing tick and context nodes.

## Publish organized point clouds

These settings retain a fixed point count and stable point indices as scene geometry changes:

1. On the `OmniLidar` prim, set `omni:sensor:Core:accumulateOutputs` to `true` to publish complete scans.
2. Set `omni:sensor:Core:skipDroppingInvalidPoints` to `true` to retain a slot for every return, including invalid returns, so scene geometry does not change the point count or indices.
3. On the **ROS 2 RTX Lidar Helper** node, set **Type** to `point_cloud` before pressing **Play**.

Invalid returns are set to `(0, 0, 0)`, and `is_dense` is set to `false`, always. The publisher preserves the sensor’s native scan order and metadata. The message stores the complete scan as one row (`height=1`); `width` is the fixed number of return slots for the sensor configuration.

Retaining invalid returns increases buffer sizes, ROS bandwidth, and processing time, especially in sparse scenes.

Inspect the message dimensions and density flag with:

```bash
ros2 topic echo /point_cloud --once --no-arr
```

## Running the Example

- To view the Lidar point cloud, launch RViz from your built `jazzy_ws` or `lyrical_ws` workspace directory.

  **Sourced Linux workspace**

  ```bash
  rviz2 -d src/isaac_tutorials/rviz2/rtx_lidar.rviz
  ```

  **Pixi workspace**

  ```console
  pixi run rviz2 -d src/isaac_tutorials/rviz2/rtx_lidar.rviz
  ```

- Configure your simulator terminal as described in [ROS 2 Bridge in Standalone Workflow](ROS_2.md). Run the sample from the Isaac Sim installation directory.

  **Linux**

  ```bash
  ./python.sh standalone_examples/api/isaacsim.ros2.bridge/rtx_lidar.py
  ```

  **Windows (Command Prompt)**

  ```winbatch
  python.bat standalone_examples\api\isaacsim.ros2.bridge\rtx_lidar.py
  ```

After the scene finishes loading, verify that you observe the point cloud for the rotating Lidar sensor being simulated. Without RViz2, use the `ros2 topic` commands in [Verifying RTX Lidar ROS 2 topics](ROS_2.md).

## RTX Lidar Script Sample

While most of the sample code is fairly generic, there are a few specific pieces needed to create and simulate the sensor. In this sample, you create a 2D and 3D RTX Lidar sensor using the `isaacsim.sensors.experimental.rtx` Python API.

Create the 3D and 2D RTX Lidar sensors, wrap them with `LidarSensor`, and attach the ROS 2 and visualization writers through the sensor API.

Run this snippet in the **Script Editor** (**Window > Script Editor**), then press **Play**.

```python
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.prim as prim_utils
import omni.kit.app
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

# Enable the ROS 2 bridge so the RTX Lidar ROS writers are registered.
app_utils.enable_extension("isaacsim.ros2.bridge")
omni.kit.app.get_app().update()


def read_laser_scan_metadata(prim_path: str) -> dict[str, float | list[float]]:
    """Read the scan geometry required by the LaserScan writer."""
    rotation_rate = float(prim_utils.get_prim_attribute_value(prim_path, "omni:sensor:Core:scanRateBaseHz") or 0)
    near_range = float(prim_utils.get_prim_attribute_value(prim_path, "omni:sensor:Core:nearRangeM") or 0)
    far_range = float(prim_utils.get_prim_attribute_value(prim_path, "omni:sensor:Core:farRangeM") or 0)
    firing_rate = int(prim_utils.get_prim_attribute_value(prim_path, "omni:sensor:Core:patternFiringRateHz") or 0)
    if rotation_rate <= 0 or firing_rate <= 0:
        raise RuntimeError("LaserScan: scanRateBaseHz or patternFiringRateHz is 0 on the lidar prim")
    return {
        "horizontalFov": 360.0,
        "horizontalResolution": 360.0 * rotation_rate / firing_rate,
        "depthRange": [near_range, far_range],
        "rotationRate": rotation_rate,
        "azimuthRange": [-180.0, 180.0],
    }


# Example_Rotary scans at 10 Hz; tick_rate must match scanRateBaseHz so that scan
# accumulation and multi-tick rendering produce a full scan per tick.
lidar = Lidar.create(
    path="/sensor",
    config="Example_Rotary",
    tick_rate=10.0,
    translations=[[0.0, 0.0, 1.0]],
)

# Example_Rotary_2D provides a planar scan for the LaserScan publisher.
lidar_2d = Lidar.create(
    path="/sensor_2D",
    config="Example_Rotary_2D",
    tick_rate=10.0,
    translations=[[0.0, 0.0, 1.0]],
)

SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cpu")
omni.kit.app.get_app().update()

# LidarSensor owns the render product and provides a common writer API.
sensor_3d = LidarSensor(lidar, annotators=[])
sensor_2d = LidarSensor(lidar_2d, annotators=[])

sensor_3d.attach_writer(
    "RtxLidarROS2PublishPointCloud",
    topicName="point_cloud",
    frameId="base_scan",
)

laser_scan_metadata = read_laser_scan_metadata(lidar_2d.paths[0])
sensor_2d.attach_writer(
    "RtxLidarROS2PublishLaserScan",
    topicName="scan",
    frameId="base_scan",
    **laser_scan_metadata,
)

# Optionally visualize both scans in the viewport.
sensor_3d.attach_writer("draw-point-cloud", color=[0.0, 1.0, 0.5, 1.0], size=0.05)
sensor_2d.attach_writer("draw-point-cloud", color=[1.0, 0.2, 0.8, 1.0], size=0.08)
```

Here `Example_Rotary` selects the 3D Lidar configuration USD and `Example_Rotary_2D` selects the planar configuration. To switch the 3D Lidar to the example solid-state configuration, replace `config="Example_Rotary"` with `config="Example_Solid_State"` and update `tick_rate` to that asset’s `omni:sensor:Core:scanRateBaseHz` value (see [OmniLidar Tick Rate Must Equal scanRateBaseHz](Sensors.md)). `LidarSensor` creates and owns each render product. Its `attach_writer` method accepts both ROS 2 writer registry names and short visualization writer names.

**Note**

For details on additional parameters supported by `Lidar.create`, including `aux_output_level` and `accumulate_outputs`, see [RTX Lidar Sensor](Sensors.md) and the [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.ros2.bridge/docs/index.html).

## (Optional) Exposing RTX Lidar Metadata in ROS 2 PointCloud2

RTX Lidar sensors can optionally expose metadata beyond the Cartesian point cloud, including return intensity and timestamp, materials of the objects generating individual returns, and prim paths of the prims generating individual returns. The full list of metadata that can be exposed is described in the [IsaacCreateRTXLidarScanBuffer (deprecated)](Sensors.md) Annotator.

To generate the metadata, you must set the `_replicator:rendervar:GenericModelOutput:channels` attribute on the `OmniLidar` prim to include `BASIC` (or a higher level) - equivalently, construct the prim with `Lidar(..., aux_output_level="BASIC")` (or higher). See [Auxiliary Output Level and the GenericModelOutput RenderVar](Sensors.md) for how to set the attribute from the **Array Properties** widget. Some metadata fields require additional `carb` settings at runtime; refer to the table in the [IsaacCreateRTXLidarScanBuffer (deprecated)](Sensors.md) Annotator documentation.

Isaac Sim must then be configured to write the metadata to the PointCloud2 message. There are multiple ways to do this.

### Exposing Metadata through ROS 2 OmniGraphs

Follow the steps in the [Adding a RTX Lidar ROS 2 Bridge](ROS_2.md) section to create a RTX Lidar sensor and add the ROS 2 OmniGraphs nodes to the action graph. Then:

1. Stop the simulation if it is running.
2. Save the scene as a USD.
3. Close Isaac Sim.
4. Start or restart Isaac Sim, adding `--/rtx-transient/stableIds/enabled=true` to the run command. This setting enables the RTX renderer to generate the 128-bit Object IDs as part of the RTX Lidar metadata.
5. Reopen the USD you just saved.
6. Open the visual scripting editor by going to **Window > Graph Editors > Action Graph**.
7. Select the action graph you created earlier.
8. Add a *ROS2 RTX Lidar Point Cloud Config* node to the graph.
9. Tick the **Include the Intensity** and **Include the ObjectId** checkboxes. This will write the intensity and object ID metadata to the PointCloud2 message.
10. Connect the `selectedMetadata` output of the *ROS2 RTX Lidar Point Cloud Config* node to the `selectedMetadata` input of the *ROS2 RTX Lidar Helper* node for the 3D Lidar sensor.
11. Tick the **enableObjectIdMap** checkbox on the *ROS2 RTX Lidar Helper* node for the 3D Lidar sensor. This will enable Isaac Sim to publish a `String` message containing the Object ID map, on the `/object_id_map` topic.
12. Tick the **enabled** checkbox on the *ROS2 RTX Lidar Helper* node for the 3D Lidar sensor, if not already selected.
13. Select the *Example_Rotary* Lidar prim, and set its `_replicator:rendervar:GenericModelOutput:channels` attribute to `["FULL"]` - see [Auxiliary Output Level and the GenericModelOutput RenderVar](Sensors.md) for the step-by-step **Array Properties** workflow.
14. Press **Play** to start the simulation.

To visualize the topics in RViz2:

1. Run RViz2 (`rviz2`) in a sourced terminal.
2. The lidar frame in Isaac Sim for the RTX Lidar is set to *base_scan*, update the fixed frame name in RViz accordingly.
3. Add PointCloud2 visualization and set topic to */point_cloud*.

Verify that RViz2 automatically sets the `Channel Name` under the `PointCloud2` visualization to `intensity`, and the `Color Transformer` to `Intensity`, enabling visualization of the intensity channel in the PointCloud2 message. Most other metadata channels are not visualized by default, except `HitNormal`, which when selected will visualize the normal vector of the surface of the object that generated the return.

### Exposing Metadata Through Python Script

Create the 3D RTX Lidar Sensor with `aux_output_level="FULL"`, wrap it with `LidarSensor`, and attach the `RtxLidarROS2PublishPointCloud` writer with the `output*` flags that select which auxiliary fields end up in the PointCloud2 message.

Run this snippet in the **Script Editor** (**Window > Script Editor**).

```python
import isaacsim.core.experimental.utils.app as app_utils
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

# Enable the ROS 2 bridge so the RTX Lidar ROS writers are registered.
app_utils.enable_extension("isaacsim.ros2.bridge")

# Create an RTX Lidar with FULL auxiliary output level so the GenericModelOutput buffer carries
# every per-point metadata field (intensity, object ID, hit normal, ...). This sets
# ``_replicator:rendervar:GenericModelOutput:channels = ["FULL"]`` on the OmniLidar prim.
lidar = Lidar.create(
    path="/sensor_with_metadata",
    config="Example_Rotary",
    tick_rate=10.0,
    aux_output_level="FULL",
    translations=[[0.0, 0.0, 1.0]],
)

# LidarSensor creates and owns the render product.
sensor = LidarSensor(lidar, annotators=[])

# Attach the RTX-Lidar PointCloud2 writer through the sensor. The ``output*`` flags select which
# auxiliary fields are unpacked from the GMO buffer and written into the PointCloud2 message.
sensor.attach_writer(
    "RtxLidarROS2PublishPointCloud",
    topicName="point_cloud",
    frameId="base_scan",
    outputIntensity=True,
    outputObjectId=True,
)

# Publish the Object-ID-to-prim-path map on a separate topic so subscribers can resolve
# returns back to USD prims.
sensor.attach_writer("ROS2PublishObjectIdMap", topicName="object_id_map")
```

The snippet authors `_replicator:rendervar:GenericModelOutput:channels = ["FULL"]` on the lidar prim via `Lidar.create(..., aux_output_level="FULL")`. See [Auxiliary Output Level and the GenericModelOutput RenderVar](Sensors.md) for the attribute-flow explanation and a known issue when multiple RTX sensors with different auxiliary levels share a stage.

In addition, the `--/rtx-transient/stableIds/enabled=true` setting must be set when Isaac Sim starts. When you use the **Script Editor**, add it to the Isaac Sim launch command, as described in the OmniGraph section above. In a standalone Python script, pass it to `SimulationApp` as shown below. For launch commands, see [ROS 2 Bridge in Standalone Workflow](ROS_2.md).

```python
from isaacsim import SimulationApp

# Example for creating a RTX lidar sensor and publishing PointCloud2 data
simulation_app = SimulationApp({"headless": False, "extra_args": ["--/rtx-transient/stableIds/enabled=true"]})
```

When the timeline is played, the PointCloud2 message will be published to the `/point_cloud` topic with the desired metadata.

### Interpreting Timestamp Metadata

If `Timestamp` is included in the metadata, the PointCloud2 message will contain two `uint32` fields named `timestamp_0` and `timestamp_1`. These hold the low and high 32 bits, respectively, of a single `uint64` value representing the per-point timestamp in nanoseconds since the start of the simulation. Reconstruct the `uint64` value as:

```python
# Example: a per-point timestamp pulled from a PointCloud2 message field.
# In a real subscriber you'd read these from points["timestamp_0"] and
# points["timestamp_1"] (uint32 each).
timestamp_0 = 0xCAFEBABE  # low 32 bits
timestamp_1 = 0x12345678  # high 32 bits

# Recombine to a single uint64 nanosecond value.
ts_uint64_ns = (int(timestamp_1) << 32) | int(timestamp_0)
```

**Note**

This encoding was introduced in Isaac Sim 6.0. In earlier versions, `timestamp` was emitted as a single `float32` field (`datatype=7, count=1`). Subscribers written against the previous encoding must be updated to read the two `uint32` fields and recombine them.

### Interpreting Object ID Metadata

As described in [Semantic Segmentation with RTX Sensor using Object IDs](Sensors.md), the Object ID metadata is a stable, unique 128-bit unsigned integer mapping to the prim path of the object that generated the corresponding return. This can be used for semantic segmentation of the scene, by mapping the object IDs to prim paths and then retrieving semantic labels from the prims. If `ObjectId` is included in the metadata, the PointCloud2 message will contain 4 `uint32` fields: `object_id_0`, `object_id_1`, `object_id_2`, and `object_id_3`.

After playing the timeline in one of the examples above, in a new terminal verify that your Isaac Sim ROS workspace is sourced, and run the following node to print the prim paths of the objects generating individual returns:

```bash
ros2 run isaac_tutorials ros2_object_id_subscriber.py
```

Refer to the subscriber script for more details on how to interpret the Object ID metadata. The relevant portion is copied below for reference; it will *not* run in Isaac Sim Script Editor or standalone Python by itself.

```python
import json

import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from std_msgs.msg import String


class ROS2ObjectIDSubscriber(Node):
    def __init__(self):

        super().__init__("ros2_object_id_subscriber")

        self.point_cloud2_subscriber = self.create_subscription(
            PointCloud2, "point_cloud", self.point_cloud2_callback, 10
        )
        self.object_id_map_subscriber = self.create_subscription(
            String, "object_id_map", self.object_id_map_callback, 10
        )
        self.object_id_map = None

    def point_cloud2_callback(self, msg: PointCloud2):
        self.get_logger().info(f"Received point cloud.")
        points = read_points(
            msg, field_names=("x", "y", "z", "object_id_0", "object_id_1", "object_id_2", "object_id_3"), skip_nans=True
        )
        if self.object_id_map is None:
            return
        object_ids_as_uint32 = (
            np.stack(
                [
                    points["object_id_0"],
                    points["object_id_1"],
                    points["object_id_2"],
                    points["object_id_3"],
                ],
                axis=1,
            )
            .flatten()
            .reshape(-1, 4)
        )
        object_ids_as_uint128 = [int.from_bytes(group.tobytes(), byteorder="little") for group in object_ids_as_uint32]
        prim_paths = [self.object_id_map[str(i)] for i in object_ids_as_uint128]
        print(prim_paths)

    def object_id_map_callback(self, msg: String):
        self.get_logger().info(f"Received object id map: {msg.data}")
        self.object_id_map = json.loads(msg.data)["id_to_labels"]
```

## Summary

This tutorial covered creating and using the RTX Lidar Sensor with ROS 2:

1. Adding a RTX Lidar sensor.
2. Adding a RTX Lidar and PointCloud ROS 2 nodes.
3. (Optional) Exposing RTX Lidar metadata (intensity, Object IDs, timestamps) in the published PointCloud2 message.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Transform Trees and Odometry](ROS_2.md), to learn how to add global and relative transforms to a transform tree.

### Further Learning

- Explore the inner workings of RTX Lidar sensors by learning [Overview](Sensors.md) and how to get [RTX Sensor Annotators](Sensors.md).
- Auto-generated topic namespaces driven by the lidar prim path (via `renderProductPath`) are covered in [Automatic ROS 2 Namespace Generation](ROS_2.md).

---

<!-- page: ros2_tutorials/tutorial_series/tutorial_ros2_tf | ROS 2 Transform Trees and Odometry -->

# ROS 2 Transform Trees and Odometry

## Learning Objectives

In this example, you:

- Add a transform publisher to publish the camera positions as part of the transform tree.
- Publish relative poses of objects.
- Publish the odometry of a robot.
- Use the menu shortcut to create transform and Odometry publishers.
- View the transform tree in Isaac Sim.

## Getting Started

**Prerequisite**

- Completed the [URDF Import: Turtlebot](ROS_2.md), [ROS 2 Cameras](ROS_2.md), and [RTX Lidar Sensors](ROS_2.md) tutorials.
- Completed [ROS 2 installation](Installation.md) so that ROS 2 is available and the ROS 2 extension is enabled.

## Transform Tree Publisher

Assuming you’ve already gone through the ROS 2 camera tutorial and have two cameras on stage already, let’s add those cameras to a transform tree, so that you can track the cameras’ positions in the global frame.

### Transform Publisher

In Isaac Sim 6.0 and later, **ROS 2 Publish Transform Tree** consumes pre-computed frames from an **Isaac Compute Transform Tree** node rather than resolving prims internally. See [Migrating ROS2 Publish Transform Tree](Release_Notes.md) if you are upgrading an older graph.

The **ROS 2 Publish Transform Tree** node has two modes, selected by its *mode* input. Only the inputs of the selected mode are used.

| Mode | Publishes | Inputs |
| --- | --- | --- |
| `Computed` (default) | The transforms of prims, usually computed by an **Isaac Compute Transform Tree** node. Translations are in stage units and are scaled to meters. | *parentFrames*, *childFrames*, *translations*, *orientations* |
| `Manual` | One transform between two named frames. The translation is in meters and is not scaled. | *manualParentFrameId*, *manualChildFrameId*, *manualTranslation*, *manualRotation* |

To publish both kinds of transforms, use two **ROS 2 Publish Transform Tree** nodes. With TF aggregation enabled, which is the default, their transforms are sent in one message.

1. In the **Stage** panel, select `/World` so the new Action Graph is created next to the cameras it publishes for. Open **Window > Graph Editors > Action Graph**, click **New Action Graph**, and name it `ActionGraph_tf_ground_truth` (resulting graph path: `/World/ActionGraph_tf_ground_truth`). Add **On Playback Tick**, **Isaac Read Simulation Time**, **ROS2 Context**, **Isaac Compute Transform Tree**, and **ROS 2 Publish Transform Tree** nodes. Wire the **On Playback Tick** node’s *tick* output to the Compute node’s *execIn*, the **ROS2 Context** node’s *context* output to the Publish node’s *context*, and the **Isaac Read Simulation Time** node’s *simulationTime* output to the Publish node’s *timeStamp*. Compose an Action Graph that matches the following image.
2. Wire the Compute node’s outputs into the Publish node: *execOut* → *execIn*, *parentFrames* → *parentFrames*, *childFrames* → *childFrames*, *translations* → *translations*, *orientations* → *orientations*.
3. In the **Property** tab for the **Isaac Compute Transform Tree** node, add both *Camera_1* and *Camera_2* to the *targetPrims* field.
4. Examine the transform tree in a ROS 2-enabled terminal: `ros2 topic echo /tf`. Verify that both cameras are on the transform tree. Move the camera around inside the viewport and observe how the camera’s pose changes.

### Why and how TF publishing works under the hood

By default, Isaac Sim publishes one merged `tf2_msgs/msg/TFMessage` for a single simulation timestamp, aggregated across compatible TF publisher nodes in an in-process aggregation group. A group is defined by the ROS domain, topic name, dynamic or static publisher mode, and Quality of Service (QoS) profile.

TF aggregation exists so ROS 2 consumers receive one coherent transform snapshot for each simulation tick. A typical robot graph can have several TF publisher nodes, such as one publisher for the single `odom` to `base_link` transform and another publisher for the robot link tree. If each node publishes independently, downstream TF listeners can observe partial trees from the same simulation time depending on message ordering. Aggregation also reduces ROS 2 publisher discovery and message-processing overhead because Isaac Sim uses one publisher per compatible TF group instead of one publisher per OmniGraph node.

For dynamic TF topics such as `/tf`, the aggregation manager normally keeps the current timestamp open until it receives a newer timestamp. This gives every publisher node that runs at the same simulation time a chance to contribute before Isaac Sim emits the merged message. Because of this, the most recent submitted timestamp can appear one simulation tick ahead of the most recently published batch. If the timestamp does not advance, such as with a constant/default timestamp input, the pending batch is flushed on the next aggregation flush cycle.

For static TF topics such as `/tf_static`, the aggregation manager caches the latest static transform from each contributor and republishes only when a static transform changes or a contributor is removed. This preserves the expected transient-local static TF behavior without publishing identical static transforms on every tick.

If two contributors in the same aggregation group publish a transform with the same child frame in one batch, Isaac Sim keeps the transform from the first registered contributor and logs a warning. Keep child frame IDs unique within a TF topic.

To debug individual TF publisher output, disable aggregation with the `/exts/isaacsim.ros2.nodes/tfAggregation/enabled` setting. Run from the Isaac Sim installation directory in the simulator terminal configured in [ROS 2 installation](Installation.md).

**Linux**

```bash
./isaac-sim.sh --/exts/isaacsim.ros2.nodes/tfAggregation/enabled=false
```

**Windows (Command Prompt)**

```winbatch
isaac-sim.bat --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge --/exts/isaacsim.ros2.nodes/tfAggregation/enabled=false
```

### Articulation Transforms

To get the transforms of each linkage on an articulated robot, add the robot’s articulation root to the **targetPrims** field on the **Isaac Compute Transform Tree** node feeding a **ROS 2 Publish Transform Tree** node. All the linkages subsequent to the articulation root will be published automatically.

**Important**

If you find that the generated transform tree for an articulated robot chose the wrong link as the root link, use the following step to manually select the articulation root link.

- Select the robot’s root prim on the Stage Tree, in its **Raw USD Properties** tab, find the **Articulation Root** Section. Delete it by clicking on the **X** on the right upper corner inside the section.
- Select the desired link on the Stage Tree, inside its **Raw USD Properties** Tab, click on the **+ADD** button, and add **Physics > Articulation Root**.
- After you change the articulation root, save the file and reload.

### Publish Relative Transforms

By default, the transforms are in reference to the world frame. You can check that the `/base_link` transform of the Turtlebot is published relative to the `/World`. If you want to get the transforms relative to something else, such as a camera, set the *parentPrim* field on the **Isaac Compute Transform Tree** node. Add *Camera_1* in the Compute node’s *parentPrim* field, **Stop** and **Play** the simulation between property changes, and you can observe that the `/base_link` transform is now relative to *Camera_1*.

## Setting Up Odometry

To setup odometry for a robot, publish the odometry ROS message and its corresponding transforms.

1. The Turtlebot3 robot has the **Articulation Root API** applied on `/World/tb3_burger_processed/Geometry/base_footprint/base_link` and the `IsaacRobotAPI` applied on `/World/tb3_burger_processed` with `isaac:physics:robotLinks` populated, so no manual articulation-root setup is required.

2. To set up the odometry publisher, in the **Stage** panel select the main robot prim `/World/tb3_burger_processed` so the new Action Graph is created directly under it. Robot-local publishers such as odometry, `odom` -> `base_link`, and robot-link TF act on the robot’s articulation as a whole, so they belong at the robot root rather than under a single link. Open the visual scripting editor by going to **Window > Graph Editors > Action Graph** and click **New Action Graph**; name it `ROS_OdomTF`. The resulting graph path is `/World/tb3_burger_processed/ROS_OdomTF`. Compose an Action Graph that matches the following image.

   **Set **Mode** to `Manual` on **ROS2 Publish Transform Tree**. The odometry position and orientation drive the transform from `odom` to `base_link`.**

   - In the Property tab for the **Isaac Compute Odometry Node**:
   
     - Add the Turtlebot prim (that is, `/World/tb3_burger_processed`) to its **Chassis Prim** input field. This node calculates the position of the robot relative to its start location. Its output will be fed into both a publisher for the `/odom` ROS 2 topic, and a TF publisher that publishes the singular transform from `/odom` frame to `/base_link` frame.
   
   - In the Property tab for the **ROS2 Publish Transform Tree** node:
   
     - Set the *mode* input field to `Manual`. In this mode the node publishes the one transform described by its *manual* inputs.
     - Set the *manualChildFrameId* input field to `base_link`.
     - Set the *manualParentFrameId* input field to `odom`. This will now enable publishing *odom -> base_link* frames in the transform tree.
     - Connect the **Isaac Compute Odometry Node** *position* and *orientation* outputs to the *manualTranslation* and *manualRotation* inputs. The *manualTranslation* input is in meters and is not scaled by the stage units.
   
   - In the Property tab for the **ROS2 Publish Odometry** node:
   
     - Set the **chassisFrameId** input field to `base_link`.
     - Set the **odomFrameId** input field to `odom`. This will now enable publishing *odom -> base_link* frames in the transform tree.

**Note**

The **ROS2 Publish Odometry** node publishes full 3D velocity information. Both linear velocity and angular velocity are published with all three dimensions (x, y, and z), allowing for a more complete representation of the robot’s motion state.

1. At this point we are publishing odometry data and our transform tree only consists of *odom -> base_link*. We would also like to add the relevant robot prims under *base_link* to the transform tree. To do this, add an **Isaac Compute Transform Tree** node and a **ROS 2 Publish Transform Tree** node to the graph. Wire the Compute node’s outputs (*execOut*, *parentFrames*, *childFrames*, *translations*, *orientations*) into the matching inputs on the Publish node, and attach the *Exec In*, *Context*, and *Timestamp* fields on the Publish node similarly to the other nodes above.

   - In the Property tab for the **Isaac Compute Transform Tree** node:
   
     - Set the *parentPrim* input field to the path to your base_link inside your Turtlebot Prim: `/World/tb3_burger_processed/Geometry/base_footprint/base_link`.
     - Set the *targetPrims* input field to the TurtleBot root prim and the `base_footprint` prim: `/World/tb3_burger_processed` and `/World/tb3_burger_processed/Geometry/base_footprint`. The node expands the robot root and publishes transforms for `base_footprint`, `base_scan`, `caster_back_link`, `imu_link`, `wheel_left_link`, and `wheel_right_link` relative to `base_link`.

2. Keep the existing odometry, `odom` -> `base_link`, and robot-link TF publishers in `/World/tb3_burger_processed/ROS_OdomTF`. Do not add the `world` -> `odom` publisher inside the robot graph. That transform is scene-level ground truth because it describes where the robot’s odometry frame sits in the world. In a full navigation stack, a localization package such as [Nav2 AMCL](https://index.ros.org/p/nav2_amcl/) can publish the transform between a global frame and the odom frame.

   For this tutorial, create or update the world-scope ground-truth graph at `/World/ActionGraph_tf_ground_truth`. If you completed the Transform Publisher section, update that existing graph instead of creating another graph. The sample scene at `Isaac Sim > Samples > ROS2 > Scenario > turtlebot_tutorial.usd` uses `/World/turtlebot3_burger_processed`; if your imported robot is named `/World/tb3_burger_processed`, use the matching prim path from your stage. The node names in the sample graph are auto-generated and do not need to match the names in your graph.

   - Add an **Isaac Compute Transform Tree** node:
   
     - Leave the *parentPrim* input field empty. With no parent prim, the computed parent frame is `world`.
     - Set the *targetPrims* input field to `/World/turtlebot3_burger_processed/Geometry/base_footprint`. For a locally imported robot named `tb3_burger_processed`, use `/World/tb3_burger_processed/Geometry/base_footprint` instead.
     - Connect the **On Playback Tick** node *tick* output to the *execIn* input.
   
   - Add a **Get Array Index** node for the translation:
   
     - Connect the **Isaac Compute Transform Tree** node *translations* output to the *array* input.
     - Leave the *index* input at `0`. This selects the first translation from the computed transform arrays.
   
   - Add a **Get Array Index** node for the rotation:
   
     - Connect the **Isaac Compute Transform Tree** node *orientations* output to the *array* input.
     - Leave the *index* input at `0`. This selects the first orientation from the computed transform arrays.
   
   - Add a **ROS2 Publish Transform Tree** node. In `Manual` mode, its *manualParentFrameId*, *manualChildFrameId*, *manualTranslation*, and *manualRotation* inputs publish one transform between two named frames:
   
     - Set the *mode* input field to `Manual`.
     - Set the *manualParentFrameId* input field to `world`.
     - Set the *manualChildFrameId* input field to `odom`.
     - Set the *topicName* input field to `tf`.
     - Connect the **Isaac Compute Transform Tree** node *execOut* output to the *execIn* input.
     - Connect the **ROS2 Context** node *context* output to the *context* input.
     - Connect the **Isaac Read Simulation Time** node *simulationTime* output to the *timeStamp* input.
     - Connect the translation **Get Array Index** node *value* output to the *manualTranslation* input. The **Isaac Compute Transform Tree** translations are in stage units, while *manualTranslation* is in meters, so this wiring is correct only when the stage uses meters.
     - Connect the rotation **Get Array Index** node *value* output to the *manualRotation* input.

   **Tip**

   To publish a computed pose under frame names of your choice, you can skip the **Get Array Index** nodes and the *Manual* mode. Set the **Isaac Compute Transform Tree** node *parentFrameName* input to the parent frame name and *childFrameNames* to the child frame names, in the order of *targetPrims*, then connect its arrays to a **ROS2 Publish Transform Tree** node in the default `Computed` mode. For example, *childFrameNames* of `odom` publishes the pose of the first target prim as `world -> odom`. The translations stay in stage units and are scaled to meters when published.

Verify that the ground-truth graph is similar to the following:

**The upper **ROS2 Publish Transform Tree** node publishes the camera frames in `Computed` mode. The lower publisher uses `Manual` mode with **Manual Parent Frame ID** set to `world` and **Manual Child Frame ID** set to `odom`.**

Press **Play** and in a new ROS-sourced terminal run the following command:

```c++
ros2 run tf2_tools view_frames
```

Open the generated PDF file to observe the transform tree that you are publishing from Isaac Sim. Verify that it is similar to the one below.

For an example of all the publishers and subscribers setup in the Turtlebot ROS 2 tutorials, open the scene which can be found by going to the Isaac Sim Content browser and clicking **Isaac Sim>Samples>ROS2>Scenario>turtlebot_tutorial.usd**.

## Graph Shortcuts

The following menu shortcuts build transform and odometry graphs:

**TF Publisher**

For transform Publisher, go to **Tools > Robotics > ROS 2 OmniGraphs > TF Publisher** . If you don’t observe any ROS 2 graphs listed, you need to first enable the ROS 2 bridge. A popup box will appear asking for the parameters needed to populate the graphs. You must provide:

- the Graph Path and Node Namespaces if you have one.
- the Target Prim that contains the articulation root API if you want to get the full articulation chain in the transform, or the individual prims if you want to publish a single transform of the prim.
- the parent prim that is used as the reference frame for the transforms. It is defaulted to "/World", but it could be any frame on stage.

If you already have a transform publisher and want to add more prims to publish, as long as they have the same reference prim, then you can check both the “Add to an existing graph” and “Add to an existing node” boxes, give the graph and node paths, and the new target prim to add to the existing graph. If you want to add to the same graph but have different reference prim, it will create a new transform node and use the existing tick, content, and timestamp nodes if they exist.

**Odometry Publisher**

For Odometry Publisher, go to **Tools > Robotics > ROS 2 OmniGraphs > Odometry Publisher**. A popup box will appear asking for the parameters needed to populate the graphs. You must provide:

- the Graph Path and Node Namespaces if you have one.
- the prim that contains the Articulation Root API, and the chassis prim, whose origin is used to calculate odometry.

## Viewing the Transform Tree in Isaac Sim

The Isaac Sim’s ransform viewer allows you to draw on the simulated scene itself in the viewport window and on the transform tree published (under `/tf` and `/tf_static` topics) by Isaac Sim and/or external ROS 2 nodes.

1. To begin, enable the Isaac Sim’s transform viewer extension using the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.ros2.tf_viewer`.

2. After the extension is enabled, go to the top menu bar and click on **Window > TF Viewer** to open the transform viewer control window.

   Window components:

   1. Frame on which to compute the transformations.
   2. Whether the frames (markers) are displayed. Marker color. Marker size (relative).
   3. Whether the frames’ names are displayed. Text color. Text size (relative).
   4. Whether the frames’ axes are displayed (RGB -> XYZ axes). Axis length (in meters). Axis thickness (relative).
   5. Whether to show the connection between the child frames and the parent frames. Line color. Line thickness (relative).
   6. Frame transformation update frequency (Hz). Higher frequency might reduce simulation performance.
   7. Reset transformation tree (clear transformation buffers). Useful to clean `TF_OLD_DATA` warning, for example.

   **Note**

   Closing the transform viewer window stops the display and clears the viewport drawings.

3. To start the visualization, choose the appropriate root frame on which to compute the transformations (for example, *World* or *world*, according to the published transform tree specification).

   **Note**

   If the visualization (or a specific root frame) does not show even though there are publications under `/tf` and/or `/tf_static` topics:

   1. Make sure the simulation is running before opening the **TF Viewer** window
   2. Close and reopen the **TF Viewer** window to update the transform subscriptions
   3. Press the Reset button on the **TF Viewer** window to reset the transformation tree

## Multiple Sensors in RViz2

**Note**

In Windows 11, depending on your machine’s configuration some bandwidth-heavy topics might not be available to visualize in RViz2 in WSL.

To display multiple sensors in RViz2, there are a few things that are important to make sure all the messages are synced up and timestamped correctly.

**Simulation Timestamp**

Use **Isaac Read Simulation Time** as the node that feeds the timestamp into all of the publishing nodes’ timestamps.

**ROS 2 clock**

To publish the simulation time to the ROS 2 clock topic, you can setup the graph as shown in the [Running ROS 2 Clock Publisher](ROS_2.md) tutorial:

**frameId and topicName**

1. To visualize all the sensors as well as the tf tree all at once inside RViz, the frameId and topicNames must follow a certain convention for RViz to recognize them all. The table below roughly describes these conventions. To observe the multi-sensor example below, consult the USD asset, which can be found by going to the Isaac Sim Content browser and clicking **Isaac Sim>Samples>ROS2>Scenario>turtlebot_tutorial.usd**.

   | Source | frameId | nodeNamespace | topicName | Type |
   | --- | --- | --- | --- | --- |
   | Camera RGB | (device_name)_(data_type) | (device_name)/(data_type) | image_raw | rgb |
   | Camera Depth | (device_name)_(data_type) | (device_name)/(data_type) | image_rect_raw | depth |
   | Lidar | base_scan |  | scan | laser scan |
   | Lidar | base_scan |  | point_cloud | point_cloud |
   | TF |  |  | tf | tf |

2. To observe the RViz image below, make sure the simulation is playing. In a ROS 2-sourced terminal, open with the configuration provided using the command:

   `ros2 run rviz2 rviz2 -d <ros2_ws>/src/isaac_tutorials/rviz2/camera_lidar.rviz`

After the RViz window finishes loading, you can enable and disable the sensor streams inside the **Display** panel on the left hand side.

**Important**

Ensure that the `use_sim_time` ROS 2 param is set to true after running the RViz2 node. This ensures that the RViz2 node is synchronized with the simulation data especially when RViz2 interpolates position of Lidar data points. Set the parameter using the following command in a new ROS 2-sourced terminal:

```bash
ros2 param set /rviz use_sim_time true
```

## Summary

This tutorial covered:

- Transform publisher to publish sensors and full articulation trees
- Transform publisher `Manual` mode (*manualParentFrameId*, *manualChildFrameId*, *manualTranslation*, *manualRotation*) to publish an individual transform, and the frame-name inputs of the compute node to rename computed frames
- Odometry publisher and transform publishers setup for Turtlebot
- Show the transform Viewer in the Isaac Sim’s viewport
- Full 3D velocity (x, y, z) publishing for both linear and angular velocity in the odometry message

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Setting Publish Rates](ROS_2.md) to learn how to set publish rates for ROS 2 OmniGraph nodes.

### Further Learning

- Auto-generated topic namespaces — including the special “highest ancestor wins” rule used by **ROS 2 Publish Transform Tree** — are covered in [Automatic ROS 2 Namespace Generation](ROS_2.md).

---

<!-- page: ros2_tutorials/tutorial_series/tutorial_ros2_publish_rate | ROS 2 Setting Publish Rates -->

# ROS 2 Setting Publish Rates

## Learning Objectives

In this example, you learn to:

- Set different publish rates for different sensor types (IMU, RTX Lidar, Camera) publishing to ROS 2 simultaneously.
- Set the simulation frame rate in Isaac Sim.
- Check the resulting ROS 2 publish rates with Greenwave Monitor.

## Getting Started

**Prerequisite**

- Completed the [URDF Import: Turtlebot](ROS_2.md), [ROS 2 Cameras](ROS_2.md), [RTX Lidar Sensors](ROS_2.md), and [ROS 2 Transform Trees and Odometry](ROS_2.md) tutorials.
- Completed [ROS 2 installation](Installation.md) so that ROS 2 is available and the ROS 2 extension is enabled.
- Built and sourced the Isaac Sim ROS workspace that matches your ROS 2 distribution. Both the Jazzy and Lyrical workspaces include [Greenwave Monitor](https://github.com/NVIDIA-ISAAC-ROS/greenwave_monitor) for topic-rate monitoring.

## Setting Publish Rates with OmniGraph

Action Graphs are ticked every simulation frame and therefore OmniGraph nodes are bound to the factors of the simulation rate. This tutorial explains how to configure publishing ROS 2 nodes at these factors of simulation.

### Non-RTX Sensors

Sensors which do not rely on RTX rendering, such as IMU sensors, can be configured to publish at a different rate than the simulation rate using the Isaac Simulation Gate node.

1. Open the turtlebot simple room scene, which can be found by going to the Isaac Sim Content browser and clicking **Isaac Sim>Samples>ROS2>Scenario>turtlebot_tutorial.usd**.

2. Create an IMU sensor parented under the *imu_link* prim. There are two ways to add an IMU sensor, and they place it at different locations in the stage:

   - **Right-click menu (recommended):** In the **Stage** panel, right-click the prim `/World/turtlebot3_burger_processed/Geometry/base_footprint/base_link/imu_link` and choose **Create > Isaac > Sensors > Imu Sensor** from the context menu. This parents the sensor directly under the selected *imu_link* prim.
   - **Menu bar:** The top **Create > Sensors > Imu Sensor** menu-bar entry creates the sensor at the stage root instead. If you use this path, drag the resulting sensor prim under *imu_link* in the **Stage** panel so the hierarchy matches the rest of this tutorial.

   Either way, verify that the Imu sensor ends up under the *imu_link* prim before continuing.

3. Create a new Action Graph inside */World/turtlebot3_burger_processed/Geometry/base_footprint/base_link/imu_link* prim and name it *ROS_IMU* (the placement of the graph is important for [Automatic ROS 2 Namespace Generation](ROS_2.md)). To do this, select the prim at `/World/turtlebot3_burger_processed/Geometry/base_footprint/base_link/imu_link` and then create an Action Graph by going to **Window > Graph Editors > Action Graph**.

4. Make the graph for IMU including the simulation gate node and attach the graph as shown below.

   Set the following attributes for each node as such:

   - In the Property tab for the **Isaac Simulation Gate** node:
   
     - Set the *step* attribute to `2`. Having a step size of `2` means that downstream nodes will be ticked every other frame.
   
   - In the Property tab for the **Isaac Read IMU Node**:
   
     - Add the IMU sensor prim `/World/turtlebot3_burger_processed/Geometry/base_footprint/base_link/imu_link/Imu_Sensor` to its *imuPrim* input field.
   
   - In the Property tab for the **ROS2 Publish Imu** node:
   
     - Set the frameId attribute to `imu_link`. This will match the `imu_link` frame used in the TF tree that is already being published by the TF publisher, which you created in [Setting Up Odometry](ROS_2.md).

### RTX Sensors

Cameras and RTX Lidars can be configured to publish at a different rate than the simulation rate using the `omni:sensor:tickRate` attribute on the sensor prim, described in [Configuring Per-Sensor Tick Rates](Sensors.md).

**Warning**

Previous versions of Isaac Sim used the **frameSkipCount** parameter on ROS 2 helper nodes to control sensor publish rates. This is now deprecated. If **frameSkipCount** is set to a non-zero value, and the corresponding sensor prim has `omni:sensor:tickRate` set to a non-zero value, message publishing frequency may be unexpected as the **frameSkipCount** may not align periodically with the sensor’s tick rate. See [Configuring Per-Sensor Tick Rates](Sensors.md), and [Multi-Tick Rendering](Sensors.md) for the full migration guide.

1. Select the 2D Lidar prim `/World/turtlebot3_burger_processed/Geometry/base_footprint/base_link/base_scan/Example_Rotary_2D` (the `OmniLidar` referenced as `cameraPrim` on the `Isaac Create Render Product` node feeding `/World/turtlebot3_burger_processed/Geometry/base_footprint/base_link/base_scan/ROS_LidarRTX/LaserScanPublish`). In the **Property** tab:

   - Set `omni:sensor:tickRate` to `5`. The laser scan publishes once per tick, so this yields a publish rate of `R_lidar = 5` Hz (independent of the simulation rate, as long as the simulation rate is at least 5 Hz).
   - Set `omni:sensor:Core:scanRateBaseHz` to `5` to match. The two values must be equal so the Lidar accumulates a full scan per tick instead of falling back to per-frame partial scans (see [OmniLidar Tick Rate Must Equal scanRateBaseHz](Sensors.md)). The shipped `Example_Rotary_2D` asset defaults to `10`, so you must lower it.

2. Because you don’t need to publish a point cloud in this tutorial, select the Ros2RTXLidarHelper node for point cloud and disable it by unchecking **enabled** attribute in */World/turtlebot3_burger_processed/Geometry/base_footprint/base_link/base_scan/ROS_LidarRTX/PointCloudPublish*.

3. Open the camera Action Graph */World/ActionGraph_camera*. Disable the second camera render product by unchecking **enabled** attribute in */World/ActionGraph_camera/isaac_create_render_product_01*.

4. Select the camera prim `/World/Camera_1` (the `Camera` referenced as `cameraPrim` on the `Isaac Create Render Product` node feeding both `/World/ActionGraph_camera/ros2_camera_helper` and `/World/ActionGraph_camera/ros2_camera_info_helper`). Apply the `OmniSensorAPI` schema and set `omni:sensor:tickRate` to `15` so that both `/camera_1/rgb/image_raw` and `/camera_1/rgb/camera_info` publish at `R_cam = 15` Hz (independent of the simulation rate, as long as the simulation rate is at least 15 Hz). Run the following from the **Script Editor** (**Window > Script Editor**) to apply the schema and set the rate on each camera:

   ```python
   import isaacsim.core.experimental.utils.prim as prim_utils
   
   # Cameras created from the Create > Camera menu lack the OmniSensorAPI schema,
   # so omni:sensor:tickRate is unavailable until the schema is applied. Apply it to
   # each existing camera, then set the publish rate (Hz).
   for path in ("/World/Camera_1", "/World/Camera_2"):
       camera_prim = prim_utils.get_prim_at_path(path)
       camera_prim.ApplyAPI("OmniSensorAPI")
       camera_prim.GetAttribute("omni:sensor:tickRate").Set(15)
   ```

   **Note**

   Cameras created from the top **Create > Camera** menu bar (as in the prerequisite [ROS 2 Cameras](ROS_2.md)) do **not** carry the `omni:sensor:tickRate` attribute by default, because they lack the `OmniSensorAPI` schema; the shipped `turtlebot_tutorial.usd` already has the schema applied to `/World/Camera_1` and `/World/Camera_2`. Once the schema is applied, you can also adjust `omni:sensor:tickRate` directly in the **Property** tab.

5. You don’t need to publish depth images from Camera1 for this tutorial. Disable the camera helper for depth images by unchecking **enabled** attribute in */World/ActionGraph_camera/ros2_camera_helper_02*.

## Setting the Simulation Rate

With the sensor graphs and per-sensor tick rates in place, set the rate at which the scene itself runs. The simulation rate bounds every OmniGraph-driven publisher and determines the wall-clock rate you measure in the next section.

Isaac Sim has three rate-related clocks: the physics scene’s step rate (`UsdPhysicsScene.timeStepsPerSecond`), the timeline’s per-tick dt (`stage.timeCodesPerSecond` combined with the timeline’s `targetFramerate`), and the application’s run-loop tick rate (`/app/runLoops/main/rateLimitFrequency`). For real-time playback you want all three set coherently to the same value. `isaacsim.core.simulation_manager.SimulationManager.setup_simulation()` configures the physics scene’s step rate; `isaacsim.core.rendering_manager.RenderingManager.set_dt()` configures the timeline and run-loop together. Use them as a pair.

Run the following snippet from the **Script Editor** (**Window > Script Editor**) before pressing **Play**. Set `target_hz` to the rate you want from the table below.

```python
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager

# Set physics, timeline, and run-loop rates coherently before pressing Play.
# Assumes `/app/runLoops/main/rateLimitEnabled` is true (default in the full
# Isaac Sim GUI app; false in `isaacsim.exp.base.kit` / standalone Python). If
# it is false, set it to True first or the loop will tick unthrottled. See the
# `RenderingManager.set_dt` docstring for the full effect list.
target_hz = 60
SimulationManager.setup_simulation(dt=1.0 / target_hz)  # physics_dt
RenderingManager.set_dt(1.0 / target_hz)  # loop_dt, manual mode, timeCodesPerSecond, targetFramerate
```

With the default `target_hz = 60`, the simulation runs at 60 frames per wall-clock second (FPS).

Each topic scales differently with `target_hz` because the topics are gated by two different mechanisms.

- **OnPlaybackTick-driven helpers** (`/clock` publisher and the IMU graph through its **Isaac Simulation Gate**) fire once per app update, so their wall-clock rate scales linearly with `target_hz` (divided by the gate `step` for IMU).
- **Multi-tick-scheduled RTX sensors** (`/scan`, `/camera_1/rgb/image_raw`, `/camera_1/rgb/camera_info`) fire when the renderer’s simulation time has advanced by `1 / omni:sensor:tickRate`, so they hold at the configured Hz independently of `target_hz` - until `target_hz` drops below the configured tick rate, at which point the sensor is capped at one tick per app update. See [Architecture: Timeline, Physics, and the Renderer](Sensors.md) for the underlying machinery.

For the tutorial setup (`R_lidar = omni:sensor:tickRate = 5` on the Lidar prim, `R_cam = omni:sensor:tickRate = 15` on the Camera prim, IMU gate `step = 2`), the wall-clock publish rates are:

| `target_hz` (Hz) | `/clock` | `/imu` | `/scan` | `/camera_1/rgb/image_raw`, `/camera_1/rgb/camera_info` |
| --- | --- | --- | --- | --- |
| 30 | 30 | 15 | 5 | 15 |
| 60 | 60 | 30 | 5 | 15 |
| 120 | 120 | 60 | 5 | 15 |
| 240 | 240 | 120 | 5 | 15 |
| 10 | 10 | 5 | 5 | 10 (capped at `target_hz`) |

The publish rates are estimated. On a high-performance machine the maximum FPS would be closer to the `target_hz` set in the snippet above (default of 60 Hz). [Checking ROS 2 Publish Rate](ROS_2.md) shows how to measure the rates you actually get and compare them against this table.

**Important**

Actual frame rate is dependent on your machine’s performance. If the renderer cannot sustain `target_hz`, sensor publish rates will fall proportionally. For the relationship between the three clocks and what happens when they fall out of sync (slow-motion, fast-forward), see [Architecture: Timeline, Physics, and the Renderer](Sensors.md).

The general formulas are:

```text
clock_hz   = target_hz
imu_hz     = target_hz / k_imu                 # k_imu = Isaac Simulation Gate step (= 2 here)
scan_hz    = min(R_lidar, target_hz)
camera_hz  = min(R_cam, target_hz)
```

**Note**

The `/camera_1/rgb/image_raw` (and `/camera_1/rgb/camera_info`) publish rate may fall below the table’s predicted value even when the multi-tick scheduler is firing at the configured `R_cam` Hz. The RGB image path is computationally heavier than the other topics: the render product cost scales with resolution, and the published image size also stresses the DDS / network layer. If the observed rate is below `R_cam`, the two knobs to try first are (1) lowering the render product resolution on `/World/ActionGraph_camera/isaac_create_render_product`, and (2) lowering `omni:sensor:tickRate` on the `/World/Camera_1` prim to reduce render frequency.

**Note**

If you change `omni:sensor:tickRate` on the Lidar prim, you must change `omni:sensor:Core:scanRateBaseHz` to match. The two values must be equal or the Lidar emits partial scans every frame instead of accumulating a full scan per tick; see [OmniLidar Tick Rate Must Equal scanRateBaseHz](Sensors.md).

## Checking ROS 2 Publish Rate

1. Press **Play** to start the simulation. If you change `target_hz`, rerun the snippet in [Setting the Simulation Rate](ROS_2.md) and press **Play** again before measuring.

2. In a separate external-node terminal, run Greenwave Monitor for all tutorial topics from one process. With Pixi, run `pixi shell` from the built workspace first.

   ```console
   ros2 run greenwave_monitor greenwave_monitor --ros-args -p "gw_monitored_topics:=[/clock,/imu,/scan,/camera_1/rgb/image_raw,/camera_1/rgb/camera_info]" -p gw_time_check_preset:=nodetime_only
   ```

   This mode measures message arrival intervals at the Greenwave node, like `ros2 topic hz`. Greenwave also publishes results on `/diagnostics`.

   Greenwave can also compare a topic against an expected frequency, which is useful for dashboard inspection. The `greenwave_monitor` node advertises the `/greenwave_monitor/set_expected_frequency` service after it starts. Isaac Sim does not advertise this service, so the service does not appear in `ros2 service list` until Greenwave Monitor is running.

   Keep the `greenwave_monitor` command running. Then, in another ROS 2-sourced terminal, set the expected IMU rate for the default `target_hz = 60` setup with:

   ```console
   ros2 service call /greenwave_monitor/set_expected_frequency greenwave_monitor_interfaces/srv/SetExpectedFrequency "{topic_name: '/imu', expected_hz: 30.0, tolerance_percent: 10.0, clear_expected: false, add_topic_if_missing: true}"
   ```

   The service call configures the expected rate. Inspect whether the measured rate is within tolerance in the Greenwave dashboard. Open another external-node terminal. With Pixi, run `pixi shell` from the built workspace first.

   **Linux**

   ```bash
   ros2 run greenwave_monitor ncurses_dashboard --hide-unmonitored --ros-args -p "gw_monitored_topics:=[/clock,/imu,/scan,/camera_1/rgb/image_raw,/camera_1/rgb/camera_info]" -p gw_time_check_preset:=nodetime_only
   ```

   **Windows (Command Prompt)**

   If your terminal supports ncurses, open the dashboard.

   ```winbatch
   ros2 run greenwave_monitor ncurses_dashboard --hide-unmonitored --ros-args -p "gw_monitored_topics:=[/clock,/imu,/scan,/camera_1/rgb/image_raw,/camera_1/rgb/camera_info]" -p gw_time_check_preset:=nodetime_only
   ```

   If ncurses is unavailable, use the monitor without the dashboard.

   ```winbatch
   ros2 run greenwave_monitor greenwave_monitor --ros-args -p "gw_monitored_topics:=[/clock,/imu,/scan,/camera_1/rgb/image_raw,/camera_1/rgb/camera_info]" -p gw_time_check_preset:=nodetime_only
   ```

   If Greenwave is not available in your terminal, `ros2 topic hz /topic_name` remains a lightweight fallback for one topic at a time.

3. Compare the measured rates against the table in [Setting the Simulation Rate](ROS_2.md). The topics fall into two categories that scale differently with `target_hz`:

   - **OnPlaybackTick-driven publishers** (gated by app updates):
   
     - **/clock**: `target_hz` (~60 Hz default; one message per app update).
     - **/imu**: `target_hz / k_imu` (~30 Hz default; `k_imu = 2` is the Isaac Simulation Gate step you set earlier).
   
   - **Multi-tick-scheduled RTX sensors** (gated by `/ExternalSimulationTime` and the per-sensor `omni:sensor:tickRate`, when the simulation runs in real time - i.e. the snippet from [Setting the Simulation Rate](ROS_2.md) was used):
   
     - **/scan**: `min(R_lidar, target_hz) = 5` Hz (constant in `target_hz` as long as `target_hz >= 5`).
     - **/camera_1/rgb/image_raw**: `min(R_cam, target_hz) = 15` Hz (constant in `target_hz` as long as `target_hz >= 15`).
     - **/camera_1/rgb/camera_info**: same as RGB, because both helpers share the same Camera prim’s tick rate.

   The file that contains all of the steps in this tutorial can be opened by going to the Isaac Sim Content browser and clicking **Isaac Sim>Samples>ROS2>Scenario>turtlebot_tutorial_multi_sensor_publish_rates.usd**. After opening the file, remember to run the snippet in [Setting the Simulation Rate](ROS_2.md) to set the target simulation rate.

   **Note**

   If you observe that the */camera_1/rgb/image_raw* topic is publishing at a slower rate than anticipated, it might be because the large size of each image message is causing bottlenecks in network traffic or DDS queue management. To improve the publish rate, you can try reducing the dimensions of the render product resolution. This can be done by going to the render product node that is attached to the image publisher */World/ActionGraph_camera/isaac_create_render_product* and modifying the dimensions before replaying the scene.

### Troubleshooting

If you observe much different publish rates from the target simulation frame rate, try the following:

1. Start Isaac Sim with factory settings to clear persistent simulation frame rate settings. Run from the installation directory in your simulator terminal.

   **Linux**

   ```bash
   ./isaac-sim.sh --reset-user
   ```

   **Windows (Command Prompt)**

   ```winbatch
   isaac-sim.bat --reset-user --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
   ```

2. Check your computer’s CPU usage. If CPU usage is high, try the Fabric launcher from the same location.

   **Linux**

   ```bash
   ./isaac-sim.fabric.sh --reset-user
   ```

   **Windows (Command Prompt)**

   ```winbatch
   isaac-sim.fabric.bat --reset-user --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
   ```

   **Important**

   The Fabric launcher is experimental and supports a subset of Isaac Sim features. Use `--reset-user` the first time you run with Fabric.

## Sensor Rate Calculator

Now that you understand how the simulation rate, sensor tick rate, and RTF interact, use the calculator below to estimate the expected wall-clock publish rate for your own sensor configuration.

For RTX sensors using the multi-tick scheduler, the expected wall-clock publish rate depends on three values:

- **Application FPS** (`app_fps`): the achieved application update rate, shown via **(eye icon) > Heads Up Display > FPS** in the viewport. `/app/runLoops/main/rateLimitFrequency` caps the rate for `isaacsim.sh` workflows (standalone Python scripts are uncapped by default). See [Setting the Simulation Rate](ROS_2.md) to set the simulation rate.
- **Sensor tick rate** (`omni:sensor:tickRate`): the per-sensor schedule configured on the sensor prim.
- **Real-Time Factor (RTF)**: the ratio of simulated time to wall-clock elapsed time. To read the RTF of a live simulation, follow the [ROS 2 Publish Real Time Factor (RTF)](ROS_2.md) tutorial.

The estimated wall-clock publish rate is:

```text
publish_rate = min(RTF × sensor_tick_rate, app_fps)
```

Use the calculator below to estimate the expected publish rate for your sensor configuration.

|  |  |
| --- | --- |
| Application FPS (`app_fps`) | fps |
| Sensor tick rate (`omni:sensor:tickRate`) | Hz |
| Real-Time Factor (RTF) |  |

Estimated publish rate: **15.00** Hz (tick-rate limited)

**Warning**

The result above is a theoretical upper bound. Observed rates may be lower due to:

- **Render cost**: high render-product resolutions increase per-frame GPU time, reducing `app_fps` below its configured target.
- **DDS and network overhead**: large messages such as high-resolution RGB images can saturate DDS queues or network bandwidth, causing dropped or delayed publishes.
- **RTF variability**: RTF can fluctuate during a run. Use the [ROS 2 Publish Real Time Factor (RTF)](ROS_2.md) tutorial to monitor the live value and re-run the calculation if it changes significantly.

**Note**

Prefer Greenwave Monitor for this tutorial because it can monitor multiple topics from one process, publish ROS diagnostics, and attach expected-rate checks to each topic. `ros2 topic hz` remains useful for quick checks, but it can under-report the true publish rate when message sizes are large, such as high-resolution camera images.

## Summary

This tutorial covered:

- Setting different publish rates for different sensor types: an Isaac Simulation Gate for non-RTX sensors (IMU), and `omni:sensor:tickRate` on the sensor prim for RTX sensors (Lidar, Camera).
- Setting a coherent simulation rate using `SimulationManager.setup_simulation` and `RenderingManager.set_dt` from the **Script Editor**.
- Using Greenwave Monitor as a multi-topic alternative to `ros2 topic hz` and setting expected-rate diagnostics for the tutorial topics.
- Using the [Sensor Rate Calculator](ROS_2.md) to estimate the expected wall-clock publish rate from target FPS, sensor tick rate, and RTF.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Putting It All Together](ROS_2.md), to assemble a complete ROS 2 navigation workflow.

---

<!-- page: ros2_tutorials/advanced_sensors/index | Advanced Sensor Topics -->

# Advanced Sensor Topics

---

<!-- page: ros2_tutorials/advanced_sensors/tutorial_ros2_camera_noise | Add Noise to Camera -->

# Add Noise to Camera

## Learning Objectives

In this example, we will:

- Have a brief introduction regarding adding an augmentation to sensor images
- Publish image data with noise added

## Getting Started

**Prerequisites**

- Completed the [ROS 2 Cameras](ROS_2.md) tutorial.
- ROS 2 bridge is enabled.
- Familiarity with [omni.replicator](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator.html) concepts.
- Configure the simulator and external-node terminals for your platform. See [ROS 2 Bridge in Standalone Workflow](ROS_2.md).

## Running the Example

1. Run the sample from the Isaac Sim installation directory in your simulator terminal.

   **Linux**

   ```bash
   ./python.sh standalone_examples/api/isaacsim.ros2.bridge/camera_noise.py
   ```

   **Windows (Command Prompt)**

   ```winbatch
   python.bat standalone_examples\api\isaacsim.ros2.bridge\camera_noise.py
   ```

   After the scene finishes loading, verify that you observe the viewport scanning a warehouse scene counterclockwise.

2. Open RViz in your external-node terminal with `rviz2`. In the Pixi workflow, run `pixi run rviz2` from the workspace directory.

3. Add an Image window by clicking on “Add” on the bottom left. In the pop-up window, under the “By display type” tab, select “Image” and click “OK”.

4. A new image window will appear somewhere on your RViz screen, along with a menu item labeled “Image” in the Display window. Dock the image window somewhere convenient.

5. Expand the Image in the Display menu and change the “Image Topic” to `/rgb_augmented`. Verify that a slightly noisy version of the image in Isaac Sim is now showing in the RViz image window.

## Code explained

First, set the camera on the render product used for capturing data. You can set the camera through the viewport API, but here we use `set_camera_prim_path` on the render product directly.

```python
# Grab the render product and set the camera prim
render_product_path = get_active_viewport().get_render_product_path()
set_camera_prim_path(render_product_path, CAMERA_STAGE_PATH)
```

There are several methods for defining an augmentation within a sensor pipeline:

- C++ OmniGraph node
- Python OmniGraph node
- [omni.warp kernel](https://docs.omniverse.nvidia.com/extensions/latest/ext_warp.html)
- numpy kernel

The numpy and warp kernel options are demonstrated below with a basic noise function. For brevity there are no out-of-bounds checks for color values.

The GPU warp kernel takes RGBA input and produces RGB output, applying per-pixel Gaussian noise:

```python
import warp as wp


@wp.kernel
def image_gaussian_noise_warp(
    data_in: wp.array3d(dtype=wp.uint8), data_out: wp.array3d(dtype=wp.uint8), seed: int, sigma: float = 0.5
):
    i, j = wp.tid()
    dim_i = data_out.shape[0]
    dim_j = data_out.shape[1]
    pixel_id = i * dim_i + j
    state_r = wp.rand_init(seed, pixel_id + (dim_i * dim_j * 0))
    state_g = wp.rand_init(seed, pixel_id + (dim_i * dim_j * 1))
    state_b = wp.rand_init(seed, pixel_id + (dim_i * dim_j * 2))

    data_out[i, j, 0] = wp.uint8(float(data_in[i, j, 0]) + (255.0 * sigma * wp.randn(state_r)))
    data_out[i, j, 1] = wp.uint8(float(data_in[i, j, 1]) + (255.0 * sigma * wp.randn(state_g)))
    data_out[i, j, 2] = wp.uint8(float(data_in[i, j, 2]) + (255.0 * sigma * wp.randn(state_b)))
```

The equivalent CPU kernel uses numpy:

```python
import numpy as np


def image_gaussian_noise_np(data_in: np.ndarray, seed: int, sigma: float = 25.0):
    np.random.seed(seed)
    return data_in + sigma * np.random.randn(*data_in.shape)
```

Either function can be passed to `rep.Augmentation.from_function()` to define an augmentation. The following registers a new `rgb_gaussian_noise` annotator that composes the noise function on top of the `rgb` annotator:

```python
import omni.replicator.core as rep

rep.annotators.register(
    name="rgb_gaussian_noise",
    annotator=rep.annotators.augment_compose(
        source_annotator=rep.annotators.get("rgb", device="cuda"),
        augmentations=[
            rep.annotators.Augmentation.from_function(
                image_gaussian_noise_warp, sigma=0.1, seed=1234, data_out_shape=(-1, -1, 3)
            ),
        ],
    ),
)
```

**Note**

`seed` is an optional predefined Replicator Augmentation argument that works with both Python and warp functions. If set to `None` or `< 0`, Replicator uses its global seed together with the node identifier to produce a repeatable unique seed. For warp kernels, the seed initializes a random number generator that produces a new integer seed value for each kernel call.

Next, create a custom writer that uses the augmented `rgb_gaussian_noise` annotator and register it:

```python
rep.writers.register_node_writer(
    name="CustomROS2PublishImage",
    node_type_id="isaacsim.ros2.bridge.ROS2PublishImage",
    annotators=[
        "rgb_gaussian_noise",
        omni.syntheticdata.SyntheticData.NodeConnectionTemplate(
            "IsaacReadSimulationTime", attributes_mapping={"outputs:simulationTime": "inputs:timeStamp"}
        ),
    ],
    category="custom",
)

(
    rep.WriterRegistry._default_writers.append("CustomROS2PublishImage")
    if "CustomROS2PublishImage" not in rep.WriterRegistry._default_writers
    else None
)
```

Finally, instantiate the writer, configure the ROS topic, and attach the render product. This begins capturing and publishing the augmented image data to ROS:

```python
writer = rep.writers.get("CustomROS2PublishImage")
writer.initialize(topicName="rgb_augmented", frameId="sim_camera")
writer.attach([render_product_path])
```

## Summary

This tutorial covered the basics of adding an augmentation to the ROS sensor pipeline and adding noise to the RGB sensor output.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [Publishing Camera’s Data](ROS_2.md).

---

<!-- page: ros2_tutorials/advanced_sensors/tutorial_ros2_camera_publishing | Publishing Camera’s Data -->

# Publishing Camera’s Data

## Learning Objectives

In this tutorial, you learn how to programmatically set up ROS 2 publishers for Isaac Sim Cameras. Under multitick rendering, the publish cadence is driven by the camera’s `tick_rate` (set on the `RtxCamera`), so no per-publisher rate-divider is needed. To configure different publish rates per sensor, see [ROS 2 Setting Publish Rates](ROS_2.md).

## Getting Started

**Prerequisite**

- Completed the [ROS 2 Cameras](ROS_2.md) tutorial.
- Completed [ROS 2 installation](Installation.md) so that ROS 2 is available for NVIDIA Isaac Sim.
- Read through the [Sensor Axes Representation (LiDAR, Cameras)](Isaac_Sim_Conventions.md).
- Read through how to programmatically create a [Camera](Sensors.md) sensor object in the scene.
- ROS 2 Bridge is enabled.

**Note**

In Windows 11, depending on your machine’s configuration, RViz2 might not open properly.

## Setup a Camera in a Scene

To begin this tutorial, set up an environment with a [Camera](Sensors.md) object. Running the following code results in a basic warehouse environment loaded with a camera in the scene.

```python
import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true", help="Run in test mode.")
args, _ = parser.parse_known_args()

import carb
from isaacsim import SimulationApp

BACKGROUND_STAGE_PATH = "/background"
BACKGROUND_USD_PATH = "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd"

CONFIG = {"renderer": "RayTracedLighting", "headless": False}

# Example ROS 2 bridge sample demonstrating the manual loading of stages and manual publishing of images
simulation_app = SimulationApp(CONFIG)
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import isaacsim.core.experimental.utils.transform as transform_utils
import numpy as np
import omni
import omni.graph.core as og
import omni.replicator.core as rep
import omni.syntheticdata._syntheticdata as sd
from isaacsim.core.nodes.scripts.utils import set_target_prims
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from isaacsim.storage.native import get_assets_root_path

# Enable ROS 2 bridge extension
app_utils.enable_extension("isaacsim.ros2.bridge")

simulation_app.update()

stage_utils.set_stage_units(meters_per_unit=1.0)

# Locate Isaac Sim assets folder to load environment and robot stages
assets_root_path = get_assets_root_path()
if assets_root_path is None:
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    sys.exit()

# Loading the environment
stage_utils.add_reference_to_stage(assets_root_path + BACKGROUND_USD_PATH, BACKGROUND_STAGE_PATH)
```

## Publish Camera Intrinsics to CameraInfo Topic

The following snippet will publish camera intrinsics associated with a Camera prim to a [sensor_msgs/CameraInfo](http://docs.ros2.org/latest/api/sensor_msgs/msg/CameraInfo.html) topic.

```python
def publish_camera_info(sensor: CameraSensor):
    from isaacsim.ros2.core import read_camera_info

    rp_path, _, frame_id = _get_sensor_info(sensor)
    topic_name = frame_id + "_camera_info"

    writer = rep.writers.get("ROS2PublishCameraInfo")
    camera_info, _ = read_camera_info(render_product_path=rp_path)
    writer.initialize(
        frameId=frame_id,
        nodeNamespace="",
        queueSize=1,
        topicName=topic_name,
        width=camera_info.width,
        height=camera_info.height,
        projectionType=camera_info.distortion_model,
        k=camera_info.k.reshape([1, 9]),
        r=camera_info.r.reshape([1, 9]),
        p=camera_info.p.reshape([1, 12]),
        physicalDistortionModel=camera_info.distortion_model,
        physicalDistortionCoefficients=camera_info.d,
    )
    writer.attach([rp_path])
```

## Publish Pointcloud from Depth Images

In the following snippet, a pointcloud is published to a [sensor_msgs/PointCloud2](https://docs.ros2.org/latest/api/sensor_msgs/msg/PointCloud2.html) message. This pointcloud is reconstructed from the depth image using the intrinsics of the camera.

```python
def publish_pointcloud_from_depth(sensor: CameraSensor):
    rp_path, _, frame_id = _get_sensor_info(sensor)
    topic_name = frame_id + "_pointcloud"

    # Note, this pointcloud publisher will convert the Depth image to a pointcloud using the Camera intrinsics.
    # This pointcloud generation method does not support semantic labeled objects.
    rv = omni.syntheticdata.SyntheticData.convert_sensor_type_to_rendervar(sd.SensorType.DistanceToImagePlane.name)
    writer = rep.writers.get(rv + "ROS2PublishPointCloud")
    writer.initialize(frameId=frame_id, nodeNamespace="", queueSize=1, topicName=topic_name)
    writer.attach([rp_path])
```

## Publish RGB Images

```python
def publish_rgb(sensor: CameraSensor):
    rp_path, _, frame_id = _get_sensor_info(sensor)
    topic_name = frame_id + "_rgb"

    rv = omni.syntheticdata.SyntheticData.convert_sensor_type_to_rendervar(sd.SensorType.Rgb.name)
    writer = rep.writers.get(rv + "ROS2PublishImage")
    writer.initialize(frameId=frame_id, nodeNamespace="", queueSize=1, topicName=topic_name)
    writer.attach([rp_path])
```

## Publish Depth Images

```python
def publish_depth(sensor: CameraSensor):
    rp_path, _, frame_id = _get_sensor_info(sensor)
    topic_name = frame_id + "_depth"

    rv = omni.syntheticdata.SyntheticData.convert_sensor_type_to_rendervar(sd.SensorType.DistanceToImagePlane.name)
    writer = rep.writers.get(rv + "ROS2PublishImage")
    writer.initialize(frameId=frame_id, nodeNamespace="", queueSize=1, topicName=topic_name)
    writer.attach([rp_path])
```

## Publish a TF Tree for the Camera Pose

The pointcloud, published using the above function, will publish the pointcloud in the ROS camera axes convention (-Y up, +Z forward). To make visualizing this pointcloud easy in ROS using RViz, the following snippet will publish a TF Tree to the `/tf`, containing two frames.

The two frames are:

1. `{camera_frame_id}`: This is the camera’s pose in the ROS camera convention (-Y up, +Z forward). Pointclouds are published in this frame.
2. `{camera_frame_id}_world`: This is the camera’s pose in the World axes convention (+Z up, +X forward). This will reflect the true pose of the camera.

The TF Tree looks like this:

- world -> `{camera_frame_id}` is a dynamic transform from origin to the camera in the ROS camera convention, following any movement of the camera.
- `{camera_frame_id}` -> `{camera_frame_id}_world` is a static transform consisting of only a rotation and zero translation. This static transform can be represented by the quaternion [0.5, -0.5, 0.5, 0.5] in [w, x, y, z] convention.

Because the pointcloud is published in `{camera_frame_id}`, it is encouraged to set the `frame_id` of the pointcloud topic to `{camera_frame_id}`. The resulting visualization of the pointclouds can be viewed in the world frame in RViz.

```python
def publish_camera_tf(sensor: CameraSensor):
    _, camera_prim_path, camera_frame_id = _get_sensor_info(sensor)

    try:
        ros_camera_graph_path = "/CameraTFActionGraph"

        # If a camera graph is not found, create a new one.
        if not stage_utils.get_current_stage().GetPrimAtPath(ros_camera_graph_path).IsValid():
            og.Controller.edit(
                {
                    "graph_path": ros_camera_graph_path,
                    "evaluator_name": "execution",
                    "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_SIMULATION,
                },
                {
                    og.Controller.Keys.CREATE_NODES: [
                        ("OnTick", "omni.graph.action.OnTick"),
                        ("IsaacClock", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                        ("RosPublisher", "isaacsim.ros2.bridge.ROS2PublishClock"),
                    ],
                    og.Controller.Keys.CONNECT: [
                        ("OnTick.outputs:tick", "RosPublisher.inputs:execIn"),
                        ("IsaacClock.outputs:simulationTime", "RosPublisher.inputs:timeStamp"),
                    ],
                },
            )

        # Generate 3 nodes associated with each camera: a ComputeTF node that walks the prim hierarchy
        # to produce parent/child frames and pose arrays, a TF publisher fed by the ComputeTF outputs,
        # and a single-transform TF publisher for the static camera-convention-to-world rotation.
        og.Controller.edit(
            ros_camera_graph_path,
            {
                og.Controller.Keys.CREATE_NODES: [
                    ("ComputeTF_" + camera_frame_id, "isaacsim.core.nodes.IsaacComputeTransformTree"),
                    ("PublishTF_" + camera_frame_id, "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
                    (
                        "PublishTransformTree_" + camera_frame_id + "_world",
                        "isaacsim.ros2.bridge.ROS2PublishTransformTree",
                    ),
                ],
                og.Controller.Keys.SET_VALUES: [
                    ("PublishTF_" + camera_frame_id + ".inputs:topicName", "/tf"),
                    # Note if topic_name is changed to something else besides "/tf",
                    # it will not be captured by the ROS tf broadcaster.
                    ("PublishTransformTree_" + camera_frame_id + "_world.inputs:topicName", "/tf"),
                    ("PublishTransformTree_" + camera_frame_id + "_world.inputs:mode", "Manual"),
                    (
                        "PublishTransformTree_" + camera_frame_id + "_world.inputs:manualParentFrameId",
                        camera_frame_id,
                    ),
                    (
                        "PublishTransformTree_" + camera_frame_id + "_world.inputs:manualChildFrameId",
                        camera_frame_id + "_world",
                    ),
                    # Static transform from ROS camera convention to world (+Z up, +X forward) convention:
                    (
                        "PublishTransformTree_" + camera_frame_id + "_world.inputs:manualRotation",
                        [0.5, -0.5, 0.5, 0.5],
                    ),
                ],
                og.Controller.Keys.CONNECT: [
                    (ros_camera_graph_path + "/OnTick.outputs:tick", "ComputeTF_" + camera_frame_id + ".inputs:execIn"),
                    (
                        "ComputeTF_" + camera_frame_id + ".outputs:execOut",
                        "PublishTF_" + camera_frame_id + ".inputs:execIn",
                    ),
                    (
                        "ComputeTF_" + camera_frame_id + ".outputs:parentFrames",
                        "PublishTF_" + camera_frame_id + ".inputs:parentFrames",
                    ),
                    (
                        "ComputeTF_" + camera_frame_id + ".outputs:childFrames",
                        "PublishTF_" + camera_frame_id + ".inputs:childFrames",
                    ),
                    (
                        "ComputeTF_" + camera_frame_id + ".outputs:translations",
                        "PublishTF_" + camera_frame_id + ".inputs:translations",
                    ),
                    (
                        "ComputeTF_" + camera_frame_id + ".outputs:orientations",
                        "PublishTF_" + camera_frame_id + ".inputs:orientations",
                    ),
                    (
                        ros_camera_graph_path + "/OnTick.outputs:tick",
                        "PublishTransformTree_" + camera_frame_id + "_world.inputs:execIn",
                    ),
                    (
                        ros_camera_graph_path + "/IsaacClock.outputs:simulationTime",
                        "PublishTF_" + camera_frame_id + ".inputs:timeStamp",
                    ),
                    (
                        ros_camera_graph_path + "/IsaacClock.outputs:simulationTime",
                        "PublishTransformTree_" + camera_frame_id + "_world.inputs:timeStamp",
                    ),
                ],
            },
        )
    except Exception as e:
        print(e)

    # Set the target prim on the ComputeTF node; the PublishTF node consumes its outputs.
    set_target_prims(
        primPath=ros_camera_graph_path + "/ComputeTF_" + camera_frame_id,
        inputName="inputs:targetPrims",
        targetPrimPaths=[camera_prim_path],
    )
```

## Running the Example

The full standalone script combining all of the above sections is available here:

**Full Script**

```python
import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true", help="Run in test mode.")
args, _ = parser.parse_known_args()

import carb
from isaacsim import SimulationApp

BACKGROUND_STAGE_PATH = "/background"
BACKGROUND_USD_PATH = "/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd"

CONFIG = {"renderer": "RayTracedLighting", "headless": False}

# Example ROS 2 bridge sample demonstrating the manual loading of stages and manual publishing of images
simulation_app = SimulationApp(CONFIG)
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import isaacsim.core.experimental.utils.transform as transform_utils
import numpy as np
import omni
import omni.graph.core as og
import omni.replicator.core as rep
import omni.syntheticdata._syntheticdata as sd
from isaacsim.core.nodes.scripts.utils import set_target_prims
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from isaacsim.storage.native import get_assets_root_path

# Enable ROS 2 bridge extension
app_utils.enable_extension("isaacsim.ros2.bridge")

simulation_app.update()

stage_utils.set_stage_units(meters_per_unit=1.0)

# Locate Isaac Sim assets folder to load environment and robot stages
assets_root_path = get_assets_root_path()
if assets_root_path is None:
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    sys.exit()

# Loading the environment
stage_utils.add_reference_to_stage(assets_root_path + BACKGROUND_USD_PATH, BACKGROUND_STAGE_PATH)


###### Camera helper functions for setting up publishers. ########


def _get_sensor_info(sensor: CameraSensor) -> tuple[str, str, str]:
    """Extract render product path, camera prim path, and frame id from a CameraSensor."""
    rp_path = str(sensor.render_product.GetPath())
    prim_path = sensor.authoring_object.paths[0]
    frame_id = prim_path.split("/")[-1]
    return rp_path, prim_path, frame_id


def publish_camera_info(sensor: CameraSensor):
    from isaacsim.ros2.core import read_camera_info

    rp_path, _, frame_id = _get_sensor_info(sensor)
    topic_name = frame_id + "_camera_info"

    writer = rep.writers.get("ROS2PublishCameraInfo")
    camera_info, _ = read_camera_info(render_product_path=rp_path)
    writer.initialize(
        frameId=frame_id,
        nodeNamespace="",
        queueSize=1,
        topicName=topic_name,
        width=camera_info.width,
        height=camera_info.height,
        projectionType=camera_info.distortion_model,
        k=camera_info.k.reshape([1, 9]),
        r=camera_info.r.reshape([1, 9]),
        p=camera_info.p.reshape([1, 12]),
        physicalDistortionModel=camera_info.distortion_model,
        physicalDistortionCoefficients=camera_info.d,
    )
    writer.attach([rp_path])


def publish_pointcloud_from_depth(sensor: CameraSensor):
    rp_path, _, frame_id = _get_sensor_info(sensor)
    topic_name = frame_id + "_pointcloud"

    # Note, this pointcloud publisher will convert the Depth image to a pointcloud using the Camera intrinsics.
    # This pointcloud generation method does not support semantic labeled objects.
    rv = omni.syntheticdata.SyntheticData.convert_sensor_type_to_rendervar(sd.SensorType.DistanceToImagePlane.name)
    writer = rep.writers.get(rv + "ROS2PublishPointCloud")
    writer.initialize(frameId=frame_id, nodeNamespace="", queueSize=1, topicName=topic_name)
    writer.attach([rp_path])


def publish_rgb(sensor: CameraSensor):
    rp_path, _, frame_id = _get_sensor_info(sensor)
    topic_name = frame_id + "_rgb"

    rv = omni.syntheticdata.SyntheticData.convert_sensor_type_to_rendervar(sd.SensorType.Rgb.name)
    writer = rep.writers.get(rv + "ROS2PublishImage")
    writer.initialize(frameId=frame_id, nodeNamespace="", queueSize=1, topicName=topic_name)
    writer.attach([rp_path])


def publish_depth(sensor: CameraSensor):
    rp_path, _, frame_id = _get_sensor_info(sensor)
    topic_name = frame_id + "_depth"

    rv = omni.syntheticdata.SyntheticData.convert_sensor_type_to_rendervar(sd.SensorType.DistanceToImagePlane.name)
    writer = rep.writers.get(rv + "ROS2PublishImage")
    writer.initialize(frameId=frame_id, nodeNamespace="", queueSize=1, topicName=topic_name)
    writer.attach([rp_path])


def publish_camera_tf(sensor: CameraSensor):
    _, camera_prim_path, camera_frame_id = _get_sensor_info(sensor)

    try:
        ros_camera_graph_path = "/CameraTFActionGraph"

        # If a camera graph is not found, create a new one.
        if not stage_utils.get_current_stage().GetPrimAtPath(ros_camera_graph_path).IsValid():
            og.Controller.edit(
                {
                    "graph_path": ros_camera_graph_path,
                    "evaluator_name": "execution",
                    "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_SIMULATION,
                },
                {
                    og.Controller.Keys.CREATE_NODES: [
                        ("OnTick", "omni.graph.action.OnTick"),
                        ("IsaacClock", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                        ("RosPublisher", "isaacsim.ros2.bridge.ROS2PublishClock"),
                    ],
                    og.Controller.Keys.CONNECT: [
                        ("OnTick.outputs:tick", "RosPublisher.inputs:execIn"),
                        ("IsaacClock.outputs:simulationTime", "RosPublisher.inputs:timeStamp"),
                    ],
                },
            )

        # Generate 3 nodes associated with each camera: a ComputeTF node that walks the prim hierarchy
        # to produce parent/child frames and pose arrays, a TF publisher fed by the ComputeTF outputs,
        # and a single-transform TF publisher for the static camera-convention-to-world rotation.
        og.Controller.edit(
            ros_camera_graph_path,
            {
                og.Controller.Keys.CREATE_NODES: [
                    ("ComputeTF_" + camera_frame_id, "isaacsim.core.nodes.IsaacComputeTransformTree"),
                    ("PublishTF_" + camera_frame_id, "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
                    (
                        "PublishTransformTree_" + camera_frame_id + "_world",
                        "isaacsim.ros2.bridge.ROS2PublishTransformTree",
                    ),
                ],
                og.Controller.Keys.SET_VALUES: [
                    ("PublishTF_" + camera_frame_id + ".inputs:topicName", "/tf"),
                    # Note if topic_name is changed to something else besides "/tf",
                    # it will not be captured by the ROS tf broadcaster.
                    ("PublishTransformTree_" + camera_frame_id + "_world.inputs:topicName", "/tf"),
                    ("PublishTransformTree_" + camera_frame_id + "_world.inputs:mode", "Manual"),
                    (
                        "PublishTransformTree_" + camera_frame_id + "_world.inputs:manualParentFrameId",
                        camera_frame_id,
                    ),
                    (
                        "PublishTransformTree_" + camera_frame_id + "_world.inputs:manualChildFrameId",
                        camera_frame_id + "_world",
                    ),
                    # Static transform from ROS camera convention to world (+Z up, +X forward) convention:
                    (
                        "PublishTransformTree_" + camera_frame_id + "_world.inputs:manualRotation",
                        [0.5, -0.5, 0.5, 0.5],
                    ),
                ],
                og.Controller.Keys.CONNECT: [
                    (ros_camera_graph_path + "/OnTick.outputs:tick", "ComputeTF_" + camera_frame_id + ".inputs:execIn"),
                    (
                        "ComputeTF_" + camera_frame_id + ".outputs:execOut",
                        "PublishTF_" + camera_frame_id + ".inputs:execIn",
                    ),
                    (
                        "ComputeTF_" + camera_frame_id + ".outputs:parentFrames",
                        "PublishTF_" + camera_frame_id + ".inputs:parentFrames",
                    ),
                    (
                        "ComputeTF_" + camera_frame_id + ".outputs:childFrames",
                        "PublishTF_" + camera_frame_id + ".inputs:childFrames",
                    ),
                    (
                        "ComputeTF_" + camera_frame_id + ".outputs:translations",
                        "PublishTF_" + camera_frame_id + ".inputs:translations",
                    ),
                    (
                        "ComputeTF_" + camera_frame_id + ".outputs:orientations",
                        "PublishTF_" + camera_frame_id + ".inputs:orientations",
                    ),
                    (
                        ros_camera_graph_path + "/OnTick.outputs:tick",
                        "PublishTransformTree_" + camera_frame_id + "_world.inputs:execIn",
                    ),
                    (
                        ros_camera_graph_path + "/IsaacClock.outputs:simulationTime",
                        "PublishTF_" + camera_frame_id + ".inputs:timeStamp",
                    ),
                    (
                        ros_camera_graph_path + "/IsaacClock.outputs:simulationTime",
                        "PublishTransformTree_" + camera_frame_id + "_world.inputs:timeStamp",
                    ),
                ],
            },
        )
    except Exception as e:
        print(e)

    # Set the target prim on the ComputeTF node; the PublishTF node consumes its outputs.
    set_target_prims(
        primPath=ros_camera_graph_path + "/ComputeTF_" + camera_frame_id,
        inputName="inputs:targetPrims",
        targetPrimPaths=[camera_prim_path],
    )


###################################################################

# RtxCamera creates the USD Camera prim; CameraSensor wraps it with a render product
# and the rgb / distance_to_image_plane annotators that the ROS 2 writers below consume.
rtx_camera = RtxCamera(
    "/World/floating_camera",
    tick_rate=30.0,
    positions=np.array([-3.11, -1.87, 1.0]),
    # Rotate the USD camera (default: -Z forward, +Y up) so it looks along world +X with +Z up.
    orientations=transform_utils.euler_angles_to_quaternion(np.array([90, 0, -90]), degrees=True).numpy(),
)

simulation_app.update()

camera_sensor = CameraSensor(rtx_camera, resolution=(256, 256), annotators=["rgb", "distance_to_image_plane"])

############### Calling Camera publishing functions ###############

publish_camera_tf(camera_sensor)
publish_camera_info(camera_sensor)
publish_rgb(camera_sensor)
publish_depth(camera_sensor)
publish_pointcloud_from_depth(camera_sensor)

####################################################################

# Initialize physics
app_utils.play()

i = 0
while simulation_app.is_running() and (not args.test or i < 100):
    simulation_app.update()
    i += 1
app_utils.stop()
simulation_app.close()
```

Follow [the ROS 2 standalone workflow](ROS_2.md) to configure your simulator terminal. Save the full script as `camera_publishing.py` in the Isaac Sim installation directory and run it there.

**Linux**

```bash
./python.sh camera_publishing.py
```

**Windows (Command Prompt)**

```winbatch
python.bat camera_publishing.py
```

In this example, `{camera_frame_id}` is the camera prim name, `floating_camera`.

Verify that you observe a floating camera with prim path `/World/floating_camera` in the scene, and verify that the camera sees a forklift:

Verify that you observe the following:

If you open a terminal and type `ros2 topic list`, verify that you observe the following:

```console
ros2 topic list
/clock
/floating_camera_camera_info
/floating_camera_depth
/floating_camera_pointcloud
/floating_camera_rgb
/parameter_events
/rosout
/tf
```

The frames published by TF will look like the following:

Now, you can visualize the pointcloud and depth images using RViz2. Open RViz2, and set the **Fixed Frame** field to `world`.

Then, enable viewing `/floating_camera_depth`, `/floating_camera_rgb`, `/floating_camera_pointcloud`, and `/tf` topics.

Verify that the depth image `/floating_camera_depth` and RGB image `/floating_camera_rgb` look like this:

The pointcloud will look like so. Verify that the camera frames published by the TF publisher show the two frames. The image on the left shows the `{camera_frame_id}_world` frame, and the image on the right shows the `{camera_frame_id}` frame.

From the side view:

## Summary

This tutorial demonstrated how to programmatically set up ROS 2 publishers for Isaac Sim Cameras. With multitick rendering, the publish cadence follows the camera’s `tick_rate` directly. As opposed to earlier releases, there is no longer a separate gate-step divider per publisher. To configure different publish rates across sensor types (IMU, RTX Lidar, Camera), see [ROS 2 Setting Publish Rates](ROS_2.md).

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Compressed Images](ROS_2.md), to learn how to publish H.264 or HEVC compressed camera images from Isaac Sim.

---

<!-- page: ros2_tutorials/advanced_sensors/tutorial_ros2_native_buffers | Benchmark Native ROS 2 Image Buffers -->

# Benchmark Native ROS 2 Image Buffers

This tutorial compares CPU-backed and CUDA-backed delivery of a standard `sensor_msgs/msg/Image` at 1920 x 1080. The subscriber verifies the selected ROSIDL buffer backend and reports receiver frame rate. Greenwave Monitor reports an independent observer’s receive rate and latency during the same benchmark. The message definition and topic remain standard ROS 2 interfaces.

Select how the Lyrical workspace was prepared. This selection carries over in the current browser tab with the other ROS 2 documentation settings.

### ROS 2 Setup

Platform:

Ubuntu Version:

Ros Distro:

Workspace Source:

## Prerequisites

- Linux on x86_64 with an NVIDIA GPU, or NVIDIA DGX Spark (aarch64). The CUDA measurement requires a GPU that supports CUDA virtual memory management (VMM) and POSIX file descriptor export. Run the simulator and subscriber on the same host as the same user.
- Completion of the [Lyrical Linux setup](Installation.md).
- The Lyrical workspace from Isaac Sim ROS Workspaces. It contains `isaac_tutorials` and Greenwave Monitor.

## Prepare the Lyrical Environment

Install Pixi 0.72.0 or newer and an NVIDIA driver with CUDA 13 compatibility (580 or newer). RoboStack supplies the CUDA buffer packages and CUDA 13.5 runtime. From a fresh terminal, build the local workspace:

```bash
cd ~/IsaacSim-ros_workspaces/lyrical_ws
pixi install --locked
git submodule update --init --recursive -- src
pixi run build
```

In each monitor and subscriber terminal, enter the workspace and select Fast DDS after activating Pixi:

```bash
cd ~/IsaacSim-ros_workspaces/lyrical_ws
pixi shell
unset LD_PRELOAD
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

Pixi normally preloads Zenoh. Clearing that preload lets the processes use Fast DDS for this benchmark. Run the commands below directly in these shells; another `pixi run` would restore the Zenoh activation settings.

From the Isaac Sim ROS Workspaces repository root, build and source the Ubuntu 24.04 artifact:

```bash
./build_ros.sh -d lyrical -v 24.04
source build_ws/lyrical_ubuntu_24/lyrical_ws/install/setup.bash
source build_ws/lyrical_ubuntu_24/isaac_sim_ros_ws/install/local_setup.bash
```

The first path is the complete Lyrical installation, including `rmw_fastrtps_cpp`, `rosidl_buffer`, and the CUDA buffer backend. The second path adds the subscriber and Greenwave Monitor built by the same command.

From the Isaac Sim ROS Workspaces repository root, build and source the Ubuntu 26.04 artifact:

```bash
./build_ros.sh -d lyrical -v 26.04
source build_ws/lyrical_ubuntu_26/lyrical_ws/install/setup.bash
source build_ws/lyrical_ubuntu_26/isaac_sim_ros_ws/install/local_setup.bash
```

The first path is the complete Lyrical installation, including `rmw_fastrtps_cpp`, `rosidl_buffer`, and the CUDA buffer backend. The second path adds the subscriber and Greenwave Monitor built by the same command.

Complete the [native workspace build](Installation.md) first. That build includes Greenwave Monitor and defers the CUDA runtime plugin. For this CUDA benchmark, install the remaining tutorial dependencies without skipping `cuda_buffer_backend`:

```bash
source /opt/ros/lyrical/setup.bash
cd ~/IsaacSim-ros_workspaces/lyrical_ws
rosdep install --from-paths src/isaac_tutorials --ignore-src --rosdistro lyrical -y
source /opt/ros/lyrical/setup.bash
colcon build
source install/local_setup.bash
ros2 pkg prefix cuda_buffer_backend
```

Rosdep installs `ros-lyrical-cuda-buffer-backend`, which provides the ROSIDL plugin that Fast DDS loads at runtime. If apt reports conflicting CUDA or NVIDIA driver packages, follow [CUDA backend installation troubleshooting](ROS_2.md) before continuing with the CUDA measurement.

In a separate monitor terminal, source the same workspace and verify that the output includes `greenwave_monitor ncurses_dashboard`:

```bash
source /opt/ros/lyrical/setup.bash
source ~/IsaacSim-ros_workspaces/lyrical_ws/install/local_setup.bash
ros2 pkg executables greenwave_monitor
```

Check the subscriber’s middleware version with `ros2 pkg xml rmw_fastrtps_cpp --tag version`. If it prints `9.4.10`, continue to the camera graph below. If it prints `9.4.11`, the subscriber and the bundled Isaac Sim 6.3 publisher use different formats for CUDA buffer descriptors. Build 9.4.10 once in a fresh terminal:

```bash
source /opt/ros/lyrical/setup.bash
mkdir -p ~/isaac-lyrical-rmw-9.4.10/src
cd ~/isaac-lyrical-rmw-9.4.10
git clone --depth 1 --branch 9.4.10 https://github.com/ros2/rmw_fastrtps.git src/rmw_fastrtps
rosdep install --from-paths src --ignore-src --rosdistro lyrical -y
colcon build --packages-up-to rmw_fastrtps_cpp --cmake-args -DBUILD_TESTING=OFF
```

If you built this overlay, source the Isaac workspace as above in each native subscriber and monitor terminal, then run `source ~/isaac-lyrical-rmw-9.4.10/install/local_setup.bash`. Verify that `ros2 pkg xml rmw_fastrtps_cpp --tag version` prints `9.4.10`.

Use only one setup method in a terminal; do not mix Lyrical installations.

## Create a 1080p RGB Camera Graph

Use the [Camera graph shortcut](ROS_2.md) to publish uncompressed RGB8 on `/rgb`. The ROS 2 Camera Helper uses the Image publisher that selects CUDA-backed ROSIDL storage under Lyrical.

1. For all three subscriber workflows, open a fresh simulator terminal outside Pixi with no ROS installation sourced. Launch Isaac Sim with its bundled Lyrical runtime and Fast DDS. Adjust the installation path if needed. Use the same `ROS_DOMAIN_ID` in all terminals if you set one.

   ```bash
   export ROS_DISTRO=lyrical
   export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
   ~/isaacsim/isaac-sim.sh --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
   ```

   On Ubuntu 24.04, the launcher defaults to Jazzy in a fresh terminal. A Jazzy publisher can deliver CPU images on `/rgb` to a Lyrical subscriber. To check the running publisher, open **Window > Script Editor** in Isaac Sim and run `import os; print(os.environ["ROS_DISTRO"])`. If it prints `jazzy`, close the simulator and relaunch with the commands above.

2. Open a stage containing visible geometry, or create a simple object for the camera to view.

3. Select **Create > Camera**. In the **Stage** panel, rename the camera prim to `Camera` so its path is `/World/Camera`. Position and rotate it toward the scene geometry.

4. Open **Tools > Robotics > ROS 2 OmniGraphs > Camera**.
   - Under **Graph setup**, set **Graph path** to `/World/ROS_Camera`, **Camera prim** to `/World/Camera`, and **Frame ID** to `camera`. Leave **Render product (optional)** empty.
   - Under **Publish**, enable **Color image** and enter `/rgb` in its **ROS topic** field.
   - Select **RGB8** for **Pixel format** and **None** for **Compression** to publish the `sensor_msgs/msg/Image` messages used by the benchmark.
   - Disable **Depth image** and leave the other outputs unchecked.

   Select **Create graph**.

5. Open **Window > Graph Editors > Action Graph** and select `/World/ROS_Camera`. Select the **RenderProduct** node and set **Width** to `1920` and **Height** to `1080`.

6. Select **Tools > Robotics > ROS 2 OmniGraphs > Clock**, keep the default `/Graph/ROS_Clock` path, and select **OK**. This graph supplies `/clock` for the simulation-time latency measurement.

7. Press **Play** and keep the simulation running during both measurements.

The benchmark subscriber below is still required. Standard tools such as `ros2 topic echo` can inspect the message but do not report which ROSIDL buffer backend owns its payload.

## Monitor the Source with Greenwave

In a sourced Lyrical workspace terminal, start Greenwave Monitor for the image topic:

```bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 run greenwave_monitor ncurses_dashboard --hide-unmonitored \
  --ros-args -p use_sim_time:=true \
  -p gw_monitored_topics:='["/rgb"]'
```

Start the CPU-backed measurement immediately after this command, and keep the dashboard running through the CUDA-backed measurement. Greenwave remains a CPU-backed subscriber in both phases, so both measurements include the same monitoring load. Record its receive frequency and latency. The benchmark subscriber remains necessary because Greenwave does not request or verify the payload’s ROSIDL buffer backend. `use_sim_time` compares camera header stamps with the simulation clock published by the Clock graph.

## Measure CPU-Backed Delivery

In another sourced Lyrical workspace terminal, run:

```bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ros2 run isaac_tutorials ros2_native_buffer_subscriber \
  --ros-args -r image:=/rgb -p backend:=cpu
```

By default, the subscriber requires at least 1920 x 1080, checks the payload size, materializes one frame to report a checksum, discards 30 warmup frames, then times 300 frames. A successful measurement has this form:

```text
PASS backend=cpu resolution=1920x1080 frames=300 seconds=<seconds> fps=<fps> checksum=<checksum>
```

## Measure CUDA-Backed Delivery

Run the same command with the `cuda` backend:

```bash
ros2 run isaac_tutorials ros2_native_buffer_subscriber \
  --ros-args -r image:=/rgb -p backend:=cuda
```

The successful output uses the same fields with `backend=cuda`. Compare `fps` between the two subscriber runs, and use Greenwave’s independent receive frequency and latency to confirm that the simulation remained active. Keep the scene, render resolution, camera tick rate, and sample counts unchanged. A camera capped by rendering or its configured tick rate can produce similar frame rates in both measurements. The backend labels still prove which delivery path was negotiated.

## How It Works

The publisher and subscriber use the unchanged `sensor_msgs/msg/Image` interface. Lyrical generates its `data` member as `rosidl::Buffer<uint8_t>`. The subscriber sets `acceptable_buffer_backends` to `cpu` or `cuda`, allowing `rmw_fastrtps_cpp` and the buffer plugin to negotiate the requested delivery path.

The CUDA backend allows 100 ms for a subscriber to import each IPC descriptor. The benchmark therefore uses volatile, best-effort, KeepLast1 QoS and measures the latest frame instead of promising lossless delivery through a deep queue.

The benchmark calls `to_vector()` once before the timed window to materialize one frame and calculate a checksum. During the timed window it reads only buffer metadata, so the CUDA result does not include a forced device-to-host copy for every frame. A production GPU consumer can use the CUDA buffer access handles and enqueue its work on a CUDA stream.

## Troubleshooting

If the subscriber reports `Received backend 'cpu'; expected 'cuda'`, verify that the workspace terminal uses the selected complete Lyrical setup, that Isaac Sim uses either its bundled Lyrical package or the same Python 3.12 Lyrical build, and that both processes use `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`. Also verify that the CUDA buffer plugin is installed and that the publisher uses volatile durability. Native buffers are not negotiated for transient-local publishers.

Check both logs for `VMM IPC not supported`, which means the CUDA backend selected CPU transport on that device. Both processes need access to the same GPU, shared memory registry, and local IPC sockets.

For Pixi, check that `LD_PRELOAD` does not contain `librmw_zenoh_cpp.so`. Changing `RMW_IMPLEMENTATION` alone does not remove that preload.

If the subscriber rejects the resolution, set the render product to at least 1920 x 1080 and restart the publisher. If no image arrives, check the topic with `ros2 topic list` and remap `image` to the published Image topic.

---

<!-- page: ros2_tutorials/advanced_sensors/tutorial_ros2_compressed_image | ROS 2 Compressed Images -->

# ROS 2 Compressed Images

## Learning Objectives

In this tutorial, you learn how to:

- Publish H.264 or HEVC compressed camera images from Isaac Sim using the ROS 2 bridge.
- Decode the video stream and display its RGB8 frames in RViz2.

## Getting Started

**Prerequisite**

- Completed [ROS 2 Cameras](ROS_2.md) so that you are familiar with how to set up camera publishers in OmniGraph.

- Completed [ROS 2 installation](Installation.md): installed ROS 2, enabled the ROS 2 extension, and built or sourced the ROS 2 workspace required by the tutorial.

- ROS 2 Bridge is enabled.

- Install PyAV in the Python environment that runs the decoder node for H.264 and HEVC streams.

  **Ubuntu system ROS**

  ```bash
  sudo apt install python3-av
  ```

  **Pixi (Linux or Windows)**

  The Jazzy and Lyrical Pixi workspaces include PyAV. To install it in a Pixi environment that lacks it, run this command from the workspace directory.

  ```console
  pixi add av
  ```

For the commands in this tutorial, use an external-node terminal. With Pixi, run `pixi shell` from your built workspace directory before running the ROS 2 commands.

## Building the Graph for a Compressed Image Publisher

The ROS 2 Camera Helper supports H.264 and HEVC compression only for RGB8 color images.

### Using the Camera shortcut

1. Open **Tools > Robotics > ROS 2 OmniGraphs > Camera**. Set **Camera prim** to `/World/Camera_1` from the [camera tutorial](ROS_2.md).
2. Under **Publish**, keep **Color image** enabled and clear **Depth image**. Choose **RGB8** for **Pixel format** and **HEVC** for **Compression**, as shown below. You can also select **H.264**.
3. Set the color **ROS topic** to `/image_raw/compressed` and select **Create graph**. The verification and decoding commands below use this topic.

If you keep the shortcut’s default topic, use `/rgb/compressed` as the decoder input and `/rgb` as the decoded topic in the steps below.

### Building the graph manually

1. Open the turtlebot scene by going to the Isaac Sim Content browser and clicking **Isaac Sim > Samples > ROS2 > Scenario > turtlebot_tutorial.usd**.

2. In the **Stage** panel, select `/World/Camera_1` so the new Action Graph is created adjacent to the camera prim it publishes for. Parenting the graph to the sensor it directly affects keeps the asset composable: when `Camera_1` is referenced into another scene, the publisher graph travels with it.

3. Open the Graph Editors: **Window** > **Graph Editors** > **Action Graph**.

4. Click on the **New Action Graph** icon in the middle of the *Action Graph* window. Name the graph `Camera_1_Graph`; the resulting graph path is `/World/Camera_1/Camera_1_Graph`.

5. Build an Action Graph with the nodes and connections shown below, using the parameters from the table:

   |  |  |  |
   | --- | --- | --- |
   | Node | Input Field | Value |
   | Isaac Create Render Product | cameraPrim | /World/Camera_1 |
   | enabled | True |  |
   | ROS 2 Camera Helper | type | rgb_h264 |
   | topicName | image_raw/compressed |  |
   | frameId | sim_camera |  |

   Connect the nodes as follows:

   - **On Playback Tick** `Tick` output to **Isaac Create Render Product** `Exec In`.
   - **Isaac Create Render Product** `Exec Out` to **ROS 2 Camera Helper** `Exec In`.
   - **Isaac Create Render Product** `Render Product` output to **ROS 2 Camera Helper** `renderProductPath` input.

   Optionally, add a **ROS 2 Context** node and connect its `Context` output to the **ROS 2 Camera Helper** `context` input if you need a specific ROS 2 Domain ID.

#### Graph Explained

- **On Playback Tick**: Produces a tick when simulation is playing.
- **Isaac Create Render Product**: Creates a render product for the specified camera prim, which captures rendered data each frame.
- **ROS 2 Camera Helper** publishes a hardware-encoded video bitstream as `sensor_msgs/msg/CompressedImage`. Set `type` to `rgb_h264` or `rgb_hevc` to encode the render product’s RGBA color buffer with Replicator. Each message includes the codec headers and an independently decodable frame, so a subscriber can join a running camera stream.

## Verifying ROS Connection

1. Press **Play** to start the simulation.

2. To see the camera view change, you can drive the TurtleBot using the keyboard. Run the teleoperation node in your external-node terminal.

   **Ubuntu system ROS**

   ```bash
   sudo apt install ros-$ROS_DISTRO-teleop-twist-keyboard
   ros2 run teleop_twist_keyboard teleop_twist_keyboard
   ```

   **Windows with Jazzy Pixi**

   Run from the built `jazzy_ws` directory. The workspace includes the keyboard package.

   ```winbatch
   pixi run ros2 run teleop_twist_keyboard teleop_twist_keyboard
   ```

3. In a ROS 2-sourced terminal, verify that the compressed topic is available:

   ```bash
   ros2 topic list
   ```

   You should observe `/image_raw/compressed` in the topic list.

4. Verify that data is being published on the topic:

   ```bash
   ros2 topic hz /image_raw/compressed
   ```

   You should observe a non-zero publish rate. You can also measure topic arrival rates with [Greenwave Monitor](https://github.com/NVIDIA-ISAAC-ROS/greenwave_monitor) from the built workspace. Run the following command on one line in Bash or Windows Command Prompt.

   ```console
   ros2 run greenwave_monitor greenwave_monitor --ros-args -p "gw_monitored_topics:=[/image_raw/compressed]" -p gw_time_check_preset:=nodetime_only
   ```

5. Inspect the message format:

   ```bash
   ros2 topic echo /image_raw/compressed --no-arr
   ```

   The `format` field should show `h264` or `hevc`, and the `data` field will contain the compressed bitstream.

## Decoding Compressed Images

By default, `isaac_compressed_image_decoder` publishes `sensor_msgs/msg/Image` messages with `rgb8` encoding for display in RViz2. It preserves the input header and frame dimensions.

### Running the Decoder Node

1. In a ROS 2-sourced terminal with the workspace sourced, run the decoder node:

   ```bash
   ros2 run isaac_compressed_image_decoder decoder_node
   ```

   The decoder discovers `/image_raw/compressed`, reads the video codec from the message’s `format` field, and publishes the decoded frames on `/image_raw`. It accepts `h264`, `hevc`, and the HEVC alias `h265`.

2. To restrict decoding to one input topic or to customize the output topic, use ROS 2 parameters:

   **Note**

   This customization is optional for this tutorial. It is useful when you want one decoder instance to handle only a specific camera stream, or when the compressed topic does not follow the `/compressed` suffix convention.

   ```bash
   ros2 run isaac_compressed_image_decoder decoder_node --ros-args -p input_topic:=/camera2/image_raw/compressed -p output_topic:=/camera2/image_raw
   ```

   If the publisher leaves `CompressedImage.format` empty, set `codec:=h264` or `codec:=hevc` to select the video codec explicitly.

3. Verify the decoded images are being published:

   ```bash
   ros2 topic hz /image_raw
   ```

   To monitor the compressed and decoded streams together, run Greenwave Monitor with both topics:

   ```console
   ros2 run greenwave_monitor greenwave_monitor --ros-args -p "gw_monitored_topics:=[/image_raw/compressed,/image_raw]" -p gw_time_check_preset:=nodetime_only
   ```

## Visualizing in RViz2

1. In a ROS 2-sourced terminal, open RViz2:

   ```bash
   rviz2
   ```

2. Click **Add** in the *Displays* panel, then select **By topic** and choose `/image_raw` under the `Image` display type.

3. Verify that the decoded camera view is displayed in the *Image* panel.

**Note**

**WSL2 users**: Decoded image visualization may appear laggy or delayed on Windows WSL2. This is due to the software decoding overhead reducing the decoded image publish rate, combined with DDS packet loss over the WSL2 port-forwarded network. For details, see the [WSL2 FAQ entry](ROS_2.md).

## Summary

This tutorial covered the following topics:

- Publishing a camera’s color frames with H.264 or HEVC compression using the **ROS 2 Camera Helper**.
- Decoding compressed images using the `isaac_compressed_image_decoder` ROS 2 package.
- Visualizing the decoded images in RViz2.

**Note**

H.264 and HEVC compression significantly reduce bandwidth compared to raw image publishing, making it suitable for scenarios where network bandwidth is constrained.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [RTX Radar Sensors](ROS_2.md), to learn how to add an RTX Radar sensor to the Turtlebot3.

### Further Learning

- Auto-generated topic namespaces driven by the camera prim path are covered in [Automatic ROS 2 Namespace Generation](ROS_2.md).

---

<!-- page: ros2_tutorials/advanced_sensors/tutorial_ros2_rtx_radar | RTX Radar Sensors -->

# RTX Radar Sensors

Isaac Sim supports RTX Radar sensors that simulate radar detections including per-point radial velocity. RTX Radar requires Motion BVH to be enabled for Doppler velocity estimation.

**Warning**

In Isaac Sim 6.0 GA, RTX Radar autotriggers regardless of `omni:sensor:tickRate` attribute. This will be corrected in a future release.

**Note**

The `ROS2 RTX Radar Helper` node does not expose a `frameSkipCount` input. See [Multi-Tick Rendering](Sensors.md) for the multi-tick migration guide.

## Learning Objectives

In this tutorial, you:

- Introduce RTX Radar sensors and their requirements.
- Create an RTX Radar sensor and attach it to a robot.
- Publish radar detections to ROS 2 as PointCloud2 messages with optional radial velocity metadata.
- Visualize radar point clouds in RViz2.

## Getting Started

**Important**

Make sure to source ROS 2 appropriately from the terminal before running Isaac Sim.

**Prerequisites**

- Completed the [ROS 2 Cameras](ROS_2.md) and [RTX Lidar Sensors](ROS_2.md) tutorials.
- `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable is set prior to launching Isaac Sim and ROS 2 bridge is enabled.
- Review the [RTX Radar Sensor](Sensors.md) documentation for details on RTX Radar sensor configuration.

**Warning**

RTX Radar requires **Motion BVH** to be enabled. Launch Isaac Sim from the command line with `--/renderer/raytracingMotion/enabled=true` (and the related flags). See [How to Enable Motion BVH](Sensors.md) for the full set of flags and the standalone-Python equivalent. Without this, the radar sensor will fail to initialize.

## Adding a RTX Radar ROS 2 Bridge

1. Start with the turtlebot scene from the [URDF Import: Turtlebot](ROS_2.md) tutorial.

2. Add a Radar sensor by going to **Create > Sensors > RTX Radar > NVIDIA > Generic RTX Radar**.

3. To place the radar sensor on the robot, drag the Radar prim under `/World/tb3_burger_processed/Geometry/base_footprint/base_link/base_scan`. Modify the **Transform** fields inside the **Property** tab as follows:

   1. Zero out any displacement.
   2. Set **Rotate Z** to `90.0`, so the Radar prim is pointing forward.
   3. Set **Translate Z** to `1.0`, so the Radar prim is slightly above the robot base and returns are more visible.

4. Connect the ROS 2 bridge with the sensor output using OmniGraph nodes. In the **Stage** panel, select `/World/tb3_burger_processed/Geometry/base_footprint/base_link/base_scan` so the new Action Graph is created adjacent to the radar sensor link, then open the visual scripting editor by going to **Window > Graph Editors > Action Graph**. Click **New Action Graph** and name it `ROS_RadarRTX`; the resulting graph path is `/World/tb3_burger_processed/Geometry/base_footprint/base_link/base_scan/ROS_RadarRTX`. Parenting the graph to the sensor link it publishes for keeps the robot asset composable: when the Turtlebot is referenced into another scene, the radar graph travels with it instead of being stranded at the stage root. Add the following nodes to the graph:

   1. `On Playback Tick`: Triggers all downstream nodes after **Play** is pressed.
   2. `ROS2 Context Node`: Creates a ROS 2 context with a given Domain ID (default 0).
   3. `Isaac Run One Simulation Frame`: Runs the create render product pipeline once at the start.
   4. `Isaac Create Render Product`: Set the `cameraPrim` input to the RTX Radar prim created in step 2.
   5. `ROS2 RTX Radar Helper`: Publishes radar detections as a PointCloud2 message. Connect the render product output from step d. Set `frameId` to `base_scan` and `topicName` to `radar_point_cloud`.

5. Connect the nodes:

   - `On Playback Tick > outputs:tick` → `Isaac Run One Simulation Frame > inputs:execIn`
   - `Isaac Run One Simulation Frame > outputs:step` → `Isaac Create Render Product > inputs:execIn`
   - `Isaac Create Render Product > outputs:execOut` → `ROS2 RTX Radar Helper > inputs:execIn`
   - `Isaac Create Render Product > outputs:renderProductPath` → `ROS2 RTX Radar Helper > inputs:renderProductPath`

After the graph has been set correctly, press **Play** to begin the simulation.

For RViz2 visualization:

1. Run RViz2 (`rviz2`) in a sourced terminal.

2. Set the **Fixed Frame** to `base_scan` to match the radar’s frame ID.

3. Add a **PointCloud2** visualization and set the topic to `/radar_point_cloud`.

4. To observe the RViz image below, make sure the simulation is playing. In a ROS 2-sourced terminal, open with the configuration provided using the command:

   `ros2 run rviz2 rviz2 -d <ros2_ws>/src/isaac_tutorials/rviz2/camera_lidar.rviz`

After the RViz window finishes loading, you can enable and disable the sensor streams inside the **Display** panel on the left hand side. Modify the PointCloud2 visualization topic to `/radar_point_cloud` to show the Radar point cloud, rather than the Lidar point cloud. Set **Size (m)** to `0.1` so the points are more visible.

**Note**

In the RViz2 image below, the **Camera 1 - RGB** window was closed because it was hiding one of the Radar returns.

**Note**

The generic RTX Radar sensor is configured to generate few points by default, hence typically only 1-2 points are picked up in this specific scene. Other environments and Radar configurations will generate different point clouds with possibly more points; this example is used for tutorial purposes only.

**Important**

Ensure that the `use_sim_time` ROS 2 param is set to true after running the RViz2 node. This ensures that the RViz2 node is synchronized with the simulation data especially when RViz2 interpolates position of Lidar data points. Set the parameter using the following command in a new ROS 2-sourced terminal:

```bash
ros2 param set /rviz use_sim_time true
```

### Graph Shortcut

There is a menu shortcut to build the Radar sensor graph. Go to **Tools > Robotics > ROS 2 OmniGraphs > RTX Radar**.

If you don’t observe any ROS 2 graphs listed, you need to enable the ROS 2 bridge. A popup will appear asking for the parameters needed to populate the graph. You must provide the Graph Path, the Radar Prim, frameId, any Node Namespaces if you have one, the Point Cloud Topic, and check the metadata boxes (Radial Velocity, Intensity, Timestamp) for the per-point fields you want included in the published `PointCloud2`. If you want to add the graph to an existing graph, check the **Add to an existing graph?** box. This will append the nodes to the existing graph, and use the existing tick node, context node, and simulation time node if they exist.

**Note**

Selecting **Radial Velocity (m/s)** requires the OmniRadar prim to be created with auxiliary output level `"BASIC"` so that the radial velocity channel is populated. See the **Exposing Radar Metadata** section below for details.

### Programmatic Setup (Script Editor)

You can also set up the radar ROS 2 bridge programmatically. The following example creates an RTX Radar sensor and publishes its detections to ROS 2 (see [Exposing Radar Metadata](ROS_2.md) below for a standalone script that additionally publishes per-point radial velocity).

**Note**

Run this snippet in an active stage from **Window > Script Editor**. For a complete standalone script with `SimulationApp`, use the radial velocity example below.

```python
import carb
import omni.graph.core as og
import omni.kit.app
from isaacsim.sensors.experimental.rtx import Radar

# This snippet uses OG nodes from isaacsim.core.nodes (IsaacCreateRenderProduct,
# OgnIsaacRunOneSimulationFrame) and isaacsim.ros2.nodes (ROS2RtxRadarHelper).
# Enable both before constructing the action graph.
ext_mgr = omni.kit.app.get_app().get_extension_manager()
ext_mgr.set_extension_enabled_immediate("isaacsim.core.nodes", True)
ext_mgr.set_extension_enabled_immediate("isaacsim.ros2.nodes", True)

# RTX Radar requires Motion BVH to be enabled.
settings = carb.settings.get_settings()
settings.set("/renderer/raytracingMotion/enabled", True)
settings.set("/renderer/raytracingMotion/enableHydraEngineMasking", True)
settings.set("/renderer/raytracingMotion/enabledForHydraEngines", "0,1,2,3,4")

# Create radar
radar = Radar(path="/Radar")

# Create the OmniGraph (mirrors the action graph built by the GUI workflow above).
og.Controller.edit(
    {"graph_path": "/ActionGraph", "evaluator_name": "execution"},
    {
        og.Controller.Keys.CREATE_NODES: [
            ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
            ("RunOnce", "isaacsim.core.nodes.OgnIsaacRunOneSimulationFrame"),
            ("CreateRenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("RadarHelper", "isaacsim.ros2.bridge.ROS2RtxRadarHelper"),
        ],
        og.Controller.Keys.SET_VALUES: [
            ("CreateRenderProduct.inputs:cameraPrim", radar.paths[0]),
            ("RadarHelper.inputs:topicName", "radar_point_cloud"),
            ("RadarHelper.inputs:frameId", "radar"),
        ],
        og.Controller.Keys.CONNECT: [
            ("OnPlaybackTick.outputs:tick", "RunOnce.inputs:execIn"),
            ("RunOnce.outputs:step", "CreateRenderProduct.inputs:execIn"),
            ("CreateRenderProduct.outputs:execOut", "RadarHelper.inputs:execIn"),
            ("CreateRenderProduct.outputs:renderProductPath", "RadarHelper.inputs:renderProductPath"),
        ],
    },
)
```

## Exposing Radar Metadata

The `ROS2 RTX Radar Helper` node supports optional per-point metadata fields in the PointCloud2 message:

- **outputRadialVelocityMS**: Include per-point radial velocity (m/s). Requires the OmniRadar prim to be created with `Radar(path, aux_output_level="BASIC")` (or have `_replicator:rendervar:GenericModelOutput:channels = ["BASIC"]` authored on it). See [Auxiliary Output Level and the GenericModelOutput RenderVar](Sensors.md) for known issues and more details, including how to set the attribute via the UI.
- **outputIntensity**: Include per-point intensity values.
- **outputTimestamp**: Include per-point timestamps.

### Standalone Example: Radial Velocity

The example below shows how to create an RTX Radar sensor and publish radial velocity metadata to ROS 2, such that the point cloud can be colored by the radial velocity when visualized. The example creates two rigid bodies moving cyclically towards and away from the radar, such that the radial velocity is non-zero for each point in the point cloud.

- Configure your simulator terminal as described in [ROS 2 Bridge in Standalone Workflow](ROS_2.md). Run the sample from the Isaac Sim installation directory.

  **Linux**

  ```bash
  ./python.sh standalone_examples/api/isaacsim.ros2.bridge/rtx_radar.py
  ```

  **Windows (Command Prompt)**

  The sample uses Motion BVH, which requires Vulkan on Windows.

  ```winbatch
  python.bat standalone_examples\api\isaacsim.ros2.bridge\rtx_radar.py --vulkan
  ```

- To view the radar point cloud, launch RViz from your built `jazzy_ws` or `lyrical_ws` workspace directory.

  **Sourced Linux workspace**

  ```bash
  rviz2 -d src/isaac_tutorials/rviz2/rtx_radar.rviz
  ```

  **Pixi workspace**

  ```console
  pixi run rviz2 -d src/isaac_tutorials/rviz2/rtx_radar.rviz
  ```

After the scene finishes loading, verify that you observe the point cloud returns colored by the radial velocity and changing over time as the rigid bodies accelerate and decelerate cyclically.

## Summary

This tutorial covered:

- How to create an RTX Radar sensor and attach it to a robot in Isaac Sim.
- Publishing radar detections to ROS 2 as PointCloud2 messages using the `ROS2 RTX Radar Helper` OmniGraph node.
- Enabling per-point radial velocity metadata in the published messages.
- Visualizing radar data in RViz2.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Joint Control: Extension Python Scripting](ROS_2.md), to control robot joints and retrieve joint states.

### Further Learning

- Auto-generated topic namespaces driven by the radar prim path (via `renderProductPath`) are covered in [Automatic ROS 2 Namespace Generation](ROS_2.md).

---

<!-- page: ros2_tutorials/robot_control/index | Robot Control -->

# Robot Control

---

<!-- page: ros2_tutorials/robot_control/tutorial_ros2_manipulation | ROS 2 Joint Control: Extension Python Scripting -->

# ROS 2 Joint Control: Extension Python Scripting

## Learning Objectives

In this tutorial, you interact with a manipulator, the Franka Emika Panda Robot. You:

- Add a ROS 2 Joint State publisher and subscriber in OmniGraph
- Add a ROS 2 Joint State publisher and subscriber using menu shortcut
- Add a ROS 2 Joint State publisher and subscriber using the OmniGraph Python API using the script editor

## Getting Started

**Prerequisite**

- Completed [Development Methods](Workflows.md) to understand the Extension Workflow.
- Appropriate `ros2_ws` is sourced in the terminal that will be running Python scripts.
- `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable is set prior to launching Isaac Sim and the ROS 2 bridge is enabled.

## Add Joint States in UI

1. Open the asset, which can be found by going to the Isaac Sim Content browser **Isaac Sim>Robots_Multiphysics>FrankaRobotics>FrankaPanda>franka>franka.usda**.
2. Go to **Window > Graph Editors > Action Graph** to create an Action graph.
3. Add the following OmniGraph nodes into the Action Graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.
- **Isaac Read Joint State** node to read joint states from the robot articulation.
- **Isaac Read Simulation Time** node to read the simulation timestamp.
- **ROS2 Context** node to provide the ROS 2 context to bridge nodes.
- **ROS2 Publish Joint State** node to publish ROS 2 Joint States to the `/joint_states` topic.
- **ROS2 Subscribe Joint State** node to subscribe to ROS 2 Joint States from the `/joint_command` topic.
- **Articulation Controller** node to move the robot articulation according to commands received from the subscriber node.

4. Select the **Isaac Read Joint State** node and add the `/panda` robot articulation to the **Prim Path** input.

5. Select the **Articulation Controller** node, indicate the robot articulation you want to move by adding `/panda` to the **targetPrim**, or typing `/panda` in the **robotPath** field.

6. Connect the **Tick** output of the **On Playback Tick** node to the **Exec In** input of the **Isaac Read Joint State**, **ROS2 Subscribe Joint State**, and **Articulation Controller** nodes.

7. Connect the **Isaac Read Joint State** outputs to the matching **ROS2 Publish Joint State** inputs. Connect **Read Sim Time** to the publisher timestamp input. Connect **ROS2 Context** to the publisher and subscriber context inputs, as shown in the graph:

8. Press **Play** to start publishing joint states to the `/joint_states` topic and subscribing commands on the `/joint_command` topic.

9. To test out the ROS 2 bridge, use the provided Python script to publish joint commands to the robot. In a ROS 2-sourced terminal:

   ```bash
   ros2 run isaac_tutorials ros2_publisher.py
   ```

10. While the robot is moving, open a ROS 2-sourced terminal and check the joint state ROS 2 topic by running:

    ```bash
    ros2 topic echo /joint_states
    ```

**Note**

Articulation Root describes the beginning of an articulation tree, a collection of links and joints that makes up the robot in simulation. For fixed base robots like the franka, articulation root is specified at its root joint to world, and for move-able objects, the articulation root is specified at the rigid body with the deepest tree, typically the torso or chassis_link.

## Graph Shortcut

We provide a menu shortcut to build Joint State Publisher and Subscriber graphs with just a few clicks. Go to **Tools > Robotics > ROS 2 OmniGraphs > Joint States**. If you don’t observe any ROS 2 graphs listed, you need to enable the ROS 2 bridge. A popup box will appear asking for the parameters needed to populate the graphs. You must provide the Graph Path, Node Namespace if there is one needed, and the prim that contains the Articulation Root API. If you are using the subscriber, you also have the option to add the Articulation Controller node needed to move the robot.

## Add Joint States in Extension

The same action done using the UI can also be done using a Python script. More details regarding the different workflows of using NVIDIA Isaac Sim can be found [Development Methods](Workflows.md).

1. Open the asset, which can be found by going to the Isaac Sim Content browser and clicking **Isaac Sim>Robots_Multiphysics>FrankaRobotics>FrankaPanda>franka>franka.usda**.

2. Open Script Editor in **Window > Script Editor** and copy and paste the following code into it. This creates the same graph topology as the **Joint States** shortcut. If the robot appears other than `/panda` on the Stage Tree, make sure to match the **Articulation Controller** and **Isaac Read Joint State** nodes’ targets to the robot’s prim path.

   ```python
   import omni.graph.core as og
   from pxr import Sdf
   
   ROBOT_PRIM = "/panda"
   GRAPH_PATH = "/Graph/ROS_JointStates"
   
   og.Controller.edit(
       {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
       {
           og.Controller.Keys.CREATE_NODES: [
               ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
               ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
               ("Context", "isaacsim.ros2.bridge.ROS2Context"),
               ("ReadJointState", "isaacsim.sensors.physics.IsaacReadJointState"),
               ("PublisherJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
               ("SubscriberJointState", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
               ("ArticulationController", "isaacsim.core.nodes.IsaacArticulationController"),
           ],
           og.Controller.Keys.CONNECT: [
               ("OnPlaybackTick.outputs:tick", "ReadJointState.inputs:execIn"),
               ("ReadJointState.outputs:execOut", "PublisherJointState.inputs:execIn"),
               ("ReadJointState.outputs:jointNames", "PublisherJointState.inputs:jointNames"),
               ("ReadJointState.outputs:jointPositions", "PublisherJointState.inputs:jointPositions"),
               ("ReadJointState.outputs:jointVelocities", "PublisherJointState.inputs:jointVelocities"),
               ("ReadJointState.outputs:jointEfforts", "PublisherJointState.inputs:jointEfforts"),
               ("ReadJointState.outputs:jointDofTypes", "PublisherJointState.inputs:jointDofTypes"),
               ("ReadJointState.outputs:stageMetersPerUnit", "PublisherJointState.inputs:stageMetersPerUnit"),
               ("ReadJointState.outputs:sensorTime", "PublisherJointState.inputs:sensorTime"),
               ("ReadSimTime.outputs:simulationTime", "PublisherJointState.inputs:timeStamp"),
               ("OnPlaybackTick.outputs:tick", "SubscriberJointState.inputs:execIn"),
               ("OnPlaybackTick.outputs:tick", "ArticulationController.inputs:execIn"),
               ("Context.outputs:context", "PublisherJointState.inputs:context"),
               ("Context.outputs:context", "SubscriberJointState.inputs:context"),
               ("SubscriberJointState.outputs:jointNames", "ArticulationController.inputs:jointNames"),
               ("SubscriberJointState.outputs:positionCommand", "ArticulationController.inputs:positionCommand"),
               ("SubscriberJointState.outputs:velocityCommand", "ArticulationController.inputs:velocityCommand"),
               ("SubscriberJointState.outputs:effortCommand", "ArticulationController.inputs:effortCommand"),
           ],
           og.Controller.Keys.SET_VALUES: [
               ("ReadSimTime.inputs:resetOnStop", True),
               ("ReadJointState.inputs:prim", [Sdf.Path(ROBOT_PRIM)]),
               ("PublisherJointState.inputs:topicName", "/joint_states"),
               ("SubscriberJointState.inputs:topicName", "/joint_command"),
               ("ArticulationController.inputs:targetPrim", [Sdf.Path(ROBOT_PRIM)]),
           ],
       },
   )
   ```

3. Press **Run** in the **Script Editor** and the ROS 2 joint states graph with all required nodes is added. You can find the corresponding graph in the Stage Tree.

**Note**

This script must only be run once. It assumes there is no graph at `/Graph/ROS_JointStates` on stage. You can start a new stage to run it again.

4. Test out the ROS 2 bridge using the provided ROS 2 Python node to publish joint commands to the robot. In a ROS 2 sourced terminal, run the following command:

   ```bash
   ros2 run isaac_tutorials ros2_publisher.py
   ```

5. Verify the joint state with a ROS 2 topic echo command while it’s moving:

   ```bash
   ros2 topic echo /joint_states
   ```

## Position and Velocity Control Modes

The joint state subscriber supports position and velocity control. Each joint can only be controlled by a single mode at a time, but different joints on the same articulation tree can be controlled by different modes. Make sure each joint’s stiffness and damping parameters are setup appropriately for the desired control mode (position control: stiffness >> damping, velocity control: stiffness = 0).

The snippet is an example of how to command a robot using both position and velocity controls by grouping joints that use the same mode into one message, and create two different messages for position control joints and velocity controlled joints. Separating them is for organization and potentially sending them at different rates.

```python
import threading

import rclpy
from sensor_msgs.msg import JointState

rclpy.init()
node = rclpy.create_node("position_velocity_publisher")
pub = node.create_publisher(JointState, "joint_command", 10)

# Spin in a separate thread
thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
thread.start()

joint_state_position = JointState()
joint_state_velocity = JointState()

joint_state_position.name = ["joint1", "joint2", "joint3"]
joint_state_velocity.name = ["wheel_left_joint", "wheel_right_joint"]
joint_state_position.position = [0.2, 0.2, 0.2]
joint_state_velocity.velocity = [20.0, -20.0]

rate = node.create_rate(10)
try:
    while rclpy.ok():
        pub.publish(joint_state_position)
        pub.publish(joint_state_velocity)
        rate.sleep()
except KeyboardInterrupt:
    pass
rclpy.shutdown()
thread.join()
```

They can be combined into a single message if desired. Use *‘nan’* for joints that are not being controlled by that control mode.

```python
joint_state = JointState()
joint_state.name = ["joint1", "joint2", "joint3", "wheel_left_joint", "wheel_right_joint"]
joint_state.position = [0.2, 0.2, 0.2, float("nan"), float("nan")]
joint_state.velocity = [float("nan"), float("nan"), float("nan"), 20.0, -20.0]
```

## Summary

This tutorial covered adding a ROS 2 Joint State publisher and subscriber using both the UI and Extension scripting.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Ackermann Controller](ROS_2.md), to set up an Ackermann controller for a robot.

---

<!-- page: ros2_tutorials/robot_control/tutorial_ros2_ackermann_controller | ROS 2 Ackermann Controller -->

# ROS 2 Ackermann Controller

## Learning Objectives

In this example, you learn to drive a Leatherback car by subscribing to an `AckermannDriveStamped` message through the ROS network. You will learn to:

- Setup Articulation and Ackermann Controllers to a Leatherback
- Setup the robot to be driven by a ROS 2 `AckermannDriveStamped` message
- Control an Ackermann base robot with a Twist message

## Getting Started

**Prerequisite**

- Enable the `isaacsim.ros2.bridge` Extension in the *Extension Manager* window by navigating to **Window** > **Extensions**.
- Build the tutorial workspace for your distribution. The workspace provides `isaac_tutorials` and `cmdvel_to_ackermann`. Its dependency setup installs `ackermann_msgs`. See [Build the ROS workspace](Installation.md).
- Run the ROS 2 commands in your external-node terminal. With Pixi, run `pixi shell` from your built workspace first.

## Ackermann Controller and Drive Setup

1. In a new stage, create the Flat Grid environment by going to **Create > Environments > Flat Grid**.

2. Add the Leatherback robot by going to the Content Browser and clicking **Isaac Sim>ROBOTS>NVIDIA>Leatherback**.

3. Drag and drop the **leatherback.usd** asset in scene/stage window. Ensure that it is placed at the origin by zero’ing out all the *Translate* components in the Transform Property.

4. Create a new action graph by navigating to **Window > Graph Editors > Action Graph**.

5. In the **Action Graph** panel, select **New Action Graph**.

6. Add the following nodes to the graph and connect them as shown:

   - **On Playback Tick** node to execute other graph nodes every simulation frame.
   
   - **ROS 2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.
   
   - **Ackermann Controller** node to compute individual wheel steering angles and wheel speed.
   
   - **ROS 2 Subscribe AckermannDrive** node to subscribe to Ackermann drive commands.
   
   - **ROS 2 QoS Profile** node to create a QoS profile.
   
   - **Articulation Controller** node to manipulate the steering joints of the Leatherback. In the **Property** tab:
   
     - Add the Leatherback prim (that is, `/Leatherback`) to its **targetPrim** input field.
     
     - For the *jointNames* input field:
     
       - Click **Add Element** and enter `Knuckle__Upright__Front_Left` in the text field that appears.
       - Click **Add Element** again and enter `Knuckle__Upright__Front_Right` in the text field that appears.
   
   - **Articulation Controller_01** node to manipulate the wheels of the Leatherback. In the **Property** tab:
   
     - Add the Leatherback prim (that is, `/Leatherback`) to its *targetPrim* input field.
     
     - For the *jointNames* input field:
     
       - Click **Add Element** and enter `Wheel__Upright__Rear_Left` in the text field that appears.
       - Click **Add Element** again and enter `Wheel__Upright__Rear_Right` in the text field that appears.
       - Click **Add Element** again and enter `Wheel__Knuckle__Front_Left` in the text field that appears.
       - Click **Add Element** again and enter `Wheel__Knuckle__Front_Right` in the text field that appears.

   **ActionGraph setup**

   - In the **Property** tab for the **ROS 2 Subscribe AckermannDrive** node:
   
     - Ensure the *topicName* input field is set to `ackermann_cmd`.
   
   - In the **Property** tab for the **Ackermann Controller** node set inputs as shown in the table below:

   | Input Field | Value |
   | --- | --- |
   | backWheelRadius | 0.052 |
   | frontWheelRadius | 0.052 |
   | maxWheelRotation | 0.7854 |
   | maxWheelVelocity | 20.0 |
   | trackWidth | 0.24 |
   | wheelBase | 0.32 |
   | maxAcceleration | 1.0 |
   | maxSteeringAngleVelocity | 1.0 |

7. Hit **Play** in Isaac Sim to start simulation.

8. In your external-node terminal, start the Ackermann publisher.

   ```bash
   ros2 run isaac_tutorials ros2_ackermann_publisher.py
   ```

   Verify that the Leatherback car moves similarly to the one below:

**Note**

Preconfigured Leatherback Assets

- Leatherback asset with action graph is located at **Isaac Sim>Sample>ROS2>Robots>Leatherback_ROS** in the Content Browser.
- Leatherback warehouse with race track scene is located at **Isaac Sim>Sample>ROS2>Scenario>leatherback_ackermann** in the Content Browser.

## Converting Twist Messages to AckermannDriveStamped Messages

To control the Leatherback robot using your keyboard by translating command velocity to Ackermann drive stamped messages:

1. Open the Leatherback warehouse with race track scene by going to the Content Browser **Isaac Sim>Sample>ROS2>Scenario>leatherback_ackermann**.

2. Press **PLAY** to start the simulation.

3. Stop the previous publisher.

4. In your external-node terminal, start converting `cmd_vel` messages to Ackermann commands.

   ```bash
   ros2 launch cmdvel_to_ackermann cmdvel_to_ackermann.launch.xml acceleration:=0.5 steering_velocity:=0.5
   ```

   **Note**

   launch parameters

   - `publish_period_ms` (default_value=20): publishing dt (ms)
   - `track_width` (default_value=0.24): wheel separation distance (m)
   - `wheelbase` (default_value=0.32): front-to-rear wheel distance used to convert angular velocity to steering angle (m)
   - `acceleration` (default_value=0.0): acceleration, 0 means change speed as quickly as possible (ms^-2)
   - `steering_velocity` (default_value=0.0): delta steering angle, 0 means change angle as quickly as possible (radians/s)
   - `frame_id` (default_value=ackermann): frame ID for published `AckermannDriveStamped` messages
   - `cmd_vel_topic` (default_value=cmd_vel): `Twist` input topic
   - `ackermann_topic` (default_value=ackermann_cmd): `AckermannDriveStamped` output topic
   - `use_sim_time` (default_value=true): use the Isaac Sim simulation clock for stamped messages

5. In a separate external-node terminal, run `teleop_twist_keyboard` to publish Twist messages.

   ```bash
   ros2 run teleop_twist_keyboard teleop_twist_keyboard
   ```

You can now control the Leatherback robot using your keyboard. Try the controls. For example, test that you can stay on the racetrack.

- Forward: i
- Backward: ,
- Forward Left: u
- Forward Right: o
- Backward Left: m
- Backward Right: .
- Stop: k

## Summary

This tutorial covered:

1. Creating and setting up an Ackermann Controller node with articulation controller nodes.
2. Adding a ROS 2 `AckermannDriveStamped` subscriber node, which feeds commands into the Ackermann Controller node.
3. Translating the command velocity to an `AckermannDriveStamped` message and controlling an Ackermann based robot with keyboard.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [Running a Reinforcement Learning Policy through ROS 2 and Isaac Sim](ROS_2.md) to learn how to configure a robot to run a locomotion policy in Isaac Sim with ROS 2.

---

<!-- page: ros2_tutorials/robot_control/tutorial_ros2_rl_controller | Running a Reinforcement Learning Policy through ROS 2 and Isaac Sim -->

# Running a Reinforcement Learning Policy through ROS 2 and Isaac Sim

## Learning Objectives

In this example, you learn to run a reinforcement learning policy through ROS 2 and Isaac Sim. You will learn to:

- Set up a ROS 2 node to publish observations and receive actions from Isaac Sim for the H1 flat terrain locomotion policy.
- Set up an Isaac Sim environment to run a reinforcement learning policy.

## Getting Started

**Prerequisites**

- The `torch` package is required to run this sample. Follow the [PyTorch](https://pytorch.org/get-started/locally) installation instructions to install it (if not already installed). Since PyTorch runs in a separate process, no specific version is required. It does not have to match Isaac Sim’s PyTorch version.
- Enable the `isaacsim.ros2.bridge` extension in the *Extension Manager* window by navigating to **Window** > **Extensions**.
- This tutorial requires the `h1_fullbody_controller` ROS 2 package, which is provided in the [IsaacSim-ros_workspaces](https://github.com/isaac-sim/IsaacSim-ros_workspaces) repo. Complete [ROS 2 installation](Installation.md) to make sure the ROS 2 workspace environment is set up correctly.
- This tutorial requires an H1 asset with joint configurations that match the locomotion policy parameters. To create this asset yourself, complete [Tutorial 13: Rigging a Legged Robot for a Locomotion Policy](Robot_Setup.md). To skip the rigging steps, use the preconfigured asset described below.

**Note**

The preconfigured H1 robot is available in the content browser at `Isaac Sim/Samples/Rigging/H1/h1_rigged.usd`. Use this asset if you want to skip the rigging tutorial. You still need to add the IMU sensor and ROS 2 graphs in the sections below.

**Hint**

- If you encounter `error: externally-managed-environment` when installing PyTorch, try installing it in a virtual Python environment.
- If you encounter `ModuleNotFoundError: No module named 'yaml'`, install PyYAML using `pip`.

## About the H1 Flat Terrain Locomotion Policy

The policy is trained based on the **Isaac-Velocity-Flat-H1-v0** environment from Isaac Lab. This policy tracks a velocity command on flat terrain for the H1 humanoid robot. The policy is capable of walking forward and turning left or right. The policy does not support moving backward or sideways.

## Set Up Robot Joint Configurations

If you are building the robot asset yourself, follow the steps in [Tutorial 13: Rigging a Legged Robot for a Locomotion Policy](Robot_Setup.md) to set up the robot joint configurations based on the locomotion policy parameters. If you use `h1_rigged.usd`, you can skip the rigging tutorial and continue with the next section. This step is important because mismatched joint configurations can result in unexpected robot behavior.

- Find the H1 flat terrain policy environment definition at `Isaac/Samples/Policies/H1_Policies/h1_env.yaml` under your [configured asset root](Installation.md).
- The angle units specified in the policy environment definition file are in radians. The Isaac Sim USD GUI interface expects the angles to be specified in degrees.

## Add IMU Sensor

Use the IMU sensor to obtain the body frame linear acceleration, angular velocity, and orientation. The flat terrain policy requires the linear velocity, angular velocity, and gravity vector from the pelvis link. You need to add an IMU sensor to the pelvis link to compute these values.

- You can create an IMU sensor by right-clicking `/h1/pelvis` and selecting **Create** > **Isaac** > **Sensors** > **Imu Sensor**.

**Warning**

If you add the IMU to a different link, for example, the torso link, you must first transform the IMU data to the pelvis link frame before using it in the policy.

## Set Up ROS 2 Node for the H1 Humanoid Robot

The ROS 2 node publishes the observations and receives the actions from Isaac Sim. As specified in the environment definition file, the observations require the following information:

- Body frame linear velocity
- Body frame angular velocity
- Body frame gravity vector
- Command (linear and angular velocity)
- Relative joint position
- Relative joint velocity
- Previous Action

You can obtain the body frame linear velocity, angular velocity, and gravity vector by processing the IMU data. The command is the desired linear and angular velocity of the robot, which can be retrieved from a ROS 2 twist message. The relative joint position and velocity can be computed from the Isaac Sim joint state topic. The previous action is the action applied last iteration and can be tracked by the policy node.

The action is a joint state message, which is a dictionary of joint names and their desired positions.

In this section, we will set up OmniGraph nodes that publish the observations and receive the actions from Isaac Sim at each physics step.

### Create an On-Demand OmniGraph

1. Open the Unitree H1 robot model that you rigged in [Tutorial 13: Rigging a Legged Robot for a Locomotion Policy](Robot_Setup.md), or open the preconfigured `h1_rigged.usd` asset.
2. Create a scope under `/h1` to hold the ActionGraphs by right-clicking `/h1` and selecting **Create** > **Scope**, then rename it “Graph”.
3. Right-click the `/h1/Graph` scope and select **Create** > **Visual Scripting** > **ActionGraph**.
4. Rename the ActionGraph to “ROS_Imu”.
5. Left-click the ActionGraph node, scroll down in the property editor and set the `pipelineStage` to `pipelineStageOnDemand`.

This ensures that the ActionGraph node runs on each Isaac Sim physics step.

### Create IMU Publisher Node

This node publishes the IMU data to ROS 2, which contains the body frame linear acceleration, angular velocity, and orientation.

1. Right-click the ActionGraph node and select **Open Graph**.
2. Copy the following nodes into the ActionGraph:
   - `On Physics Step`: This node is triggered when Isaac Sim steps physics, and runs the entire graph.
   - `ROS2 Context`: This node creates a context for the ROS 2 node.
   - `ROS2 QoS Profile`: This node sets the QoS profile for the ROS 2 node.
   - `Isaac Read IMU Node`: This node reads the IMU data from Isaac Sim.
   - `Isaac Read Simulation Time`: This node reads the simulation time from Isaac Sim.
   - `ROS2 Publish IMU`: This node publishes the IMU data to ROS 2 using the `Isaac Read IMU Node` and `Isaac Read Simulation Time` nodes as sources.
3. Connect the nodes as shown in the image below.
   - Set the `Isaac Read IMU Node` input `IMU Prim` to `/h1/pelvis/Imu_Sensor` to read the IMU sensor data.
   - Set the `ROS2 Publish IMU` input `Frame ID` to `pelvis_imu`.
   - Uncheck the `Read Gravity` input of the `Isaac Read IMU Node` to avoid reading the gravity vector from the pelvis link. This prevents gravity from being included in the pelvis-link IMU data.
   - Check the `Reset on Stop` input of `Read Simulation Time` node to reset the simulation time when the simulation stops.

### Create Joint State Publisher and Subscriber Nodes

This node publishes joint states from Isaac Sim to ROS 2, including the joint names, positions, and velocities. It also subscribes to joint state commands from the external policy node.

1. Create a new ActionGraph node under `/h1/Graph` and rename it to “ROS_Joint_States”.
2. Set the `pipelineStage` to `pipelineStageOnDemand`.
3. Copy the following nodes into the ActionGraph:
   - `On Physics Step`: This node is triggered when Isaac Sim steps physics, and runs the entire graph.
   - `ROS2 Context`: This node creates a context for the ROS 2 node.
   - `ROS2 QoS Profile`: This node sets the QoS profile for the ROS 2 node.
   - `ROS2 Subscribe Joint State`: This node subscribes to the joint state commands from the external policy node.
   - `ROS2 Publish Joint State`: This node publishes the current joint states to ROS 2 from Isaac Sim.
   - `Isaac Read Simulation Time`: This node reads the simulation time from Isaac Sim.
   - `Articulation Controller`: This node executes the joint state commands from the `ROS2 Subscribe Joint State` node.
4. Connect the nodes as shown in the image below.
   - Set the `ROS2 Publish Joint State` input `Target Prim` to `/h1` and `Topic Name` to `/joint_states`.
   - Set the `ROS2 Subscribe Joint State` input `Topic Name` to `/joint_command`.
   - Set the `Articulation Controller` input `Target Prim` to `/h1`.
   - Check the `Reset on Stop` input of `Read Simulation Time` node to reset the simulation time when the simulation stops.

**Note**

The completed asset is available in the content browser at `Isaac Sim/Samples/ROS2/Robots/h1_ROS.usd`.

## Publish ROS Clock and Set Up Environment

Now that the asset is set up, create a simulation scenario to place the robot in, configure the physics settings, and publish ROS time.

### Set Up Simulation Scenario

1. Create a new file. In the Content Browser, go to `Isaac Sim/Environments/Simple_Warehouse` and drag the `warehouse.usd` asset into the stage.
2. Drag and drop the `h1_ROS.usd` asset that you made earlier into the stage. Set the Z transform to `1.0` so it is above the ground.
3. In the **Layer** tab, select the **Root Layer**, and in the Properties panel set **Time Codes Per Second** to `200`. For more information, see [Configuring Frame Rate](Physics.md).
4. Create a `Physics Scene` by right-clicking the stage and selecting **Create** > **Physics** > **Physics Scene**.
5. If using PhysX, because this tutorial uses only one robot, use CPU physics for better performance. Uncheck `Enable GPU Dynamics` and set the `Broadphase Type` to `MBP`. Set `Time Steps Per Second` to `200`.

### Set Up ROS 2 Clock Publisher

1. Create a new ActionGraph node and rename it to “ROS_Clock”.
2. Set the `pipelineStage` to `pipelineStageOnDemand`.
3. Copy the following nodes into the ActionGraph:
   - `On Physics Step`: This node is triggered when Isaac Sim steps physics, and runs the entire graph.
   - `ROS2 Context`: This node creates a context for the ROS 2 node.
   - `ROS2 QoS Profile`: This node sets the QoS profile for the ROS 2 node.
   - `ROS2 Publish Clock`: This node publishes the ROS 2 clock to ROS 2.
   - `Read Simulation Time`: This node reads the simulation time from Isaac Sim.
4. Connect the nodes as shown in the image below.
   - Check the `Reset on Stop` input of `Read Simulation Time` node to reset the simulation time when the simulation stops.

**Note**

The completed environment is available in the content browser at `Isaac Sim/Samples/ROS2/Scenario/h1_ros_locomotion_policy_tutorial.usd`.

**Warning**

With Newton, H1 can fall at startup if its first joint command arrives too late. Add the optional `H1ClockStartup` graph to start ROS 2 discovery before **PLAY** and reduce that delay. Skip this setup if you use PhysX or the completed scenario.

1. Create a separate Action Graph named `H1ClockStartup`. Set `pipelineStage` to `pipelineStageSimulation`.
2. Add **On Tick**, **Once**, and **ROS2 Publish Clock**. Clear **Only Simulate On Play** on **On Tick**.
3. Connect **Tick** to **Exec In** on **Once**, then connect the **Once** output to **Exec In** on **ROS2 Publish Clock**.
4. Set **Topic Name** to `/h1/ros_startup`. Leave `ROS_Clock` unchanged.

## Run ROS 2 Policy

Now that the asset is set up, you can run the ROS 2 policy. Build the ROS 2 workspace and source the `setup.bash` file.

1. Launch the `h1_fullbody_controller` ROS 2 package by running the following command in the environment where PyTorch is installed:

   ```bash
   ros2 launch h1_fullbody_controller h1_fullbody_controller.launch.xml
   ```

**Note**

This ROS 2 package computes observations and actions using the ROS messages that you published above and the flat terrain locomotion policy. When no command velocities are received, the robot stands still and maintains balance. Make sure to start the ROS 2 policy before starting the simulation. Otherwise, the robot will fall over.

2. Open the H1 scene you created or the completed scenario. Press **PLAY** to start the simulation.

3. In a separate terminal, source ROS and launch `teleop_twist_keyboard` or another desired package to publish Twist messages:

   ```bash
   ros2 run teleop_twist_keyboard teleop_twist_keyboard
   ```

You can now control the H1 humanoid robot using your keyboard. Try the controls and observe if the robot moves as expected.

- Forward: `i`
- Forward + Turn Left: `u`
- Forward + Turn Right: `o`
- Turn Left: `j`
- Turn Right: `l`
- Stand Still: `k`

**Important**

- Moving backward is not supported in this version of the policy. Pressing `m`, `,`, or `.` causes the robot to fall over.
- Setting linear and angular velocity above 0.75 exceeds the velocity limits of the policy and causes the robot to fall over.
- The robot might drift over time when there are no command velocities. This is expected behavior.

## Summary

This tutorial covered:

1. Creating and setting up a ROS 2 node to publish observations and receive actions from Isaac Sim for the H1 flat terrain locomotion policy.
2. Setting up an Isaac Sim environment to run a reinforcement learning policy.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Navigation](ROS_2.md), to use ROS 2 Nav2 with Isaac Sim.

### Further Learning

- Learn more about [Isaac Lab](Isaac_Lab.md) here and the Isaac Sim native method for [policy deployment](Isaac_Lab.md).

---

<!-- page: ros2_tutorials/robot_control/tutorial_ros2_navigation | ROS 2 Navigation -->

# ROS 2 Navigation

**Support Limitations**

- ROS 2 Navigation with Isaac Sim is fully supported on Linux and Windows with Pixi-based installation. On Windows (WSL), ROS 2 Navigation with Isaac Sim is partially supported and could potentially produce errors.

## Learning Objectives

This ROS 2 sample demonstrates NVIDIA Isaac Sim integrated with ROS 2 Nav2.

Select your configuration below to show the Clearpath Dingo-D (DD100) setup and launch commands for your environment. Your selection carries over from other ROS 2 documentation pages in the same browser tab.

### ROS 2 Setup

Platform:

Ros Distro:

Ubuntu Version:

Package Type:

Install Method:

## Getting Started

**Prerequisite**

- Configure your simulator terminal using [Launch the simulator](Installation.md) for the configuration selected above.

- The Nav2 project is required to run this sample. Follow the installation guide for the ROS 2 distribution selected above.

  [Nav2 installation for ROS 2 Jazzy](https://docs.nav2.org/jazzy/getting_started/build_and_install/local_installation/).

  [Nav2 installation for ROS 2 Lyrical](https://docs.nav2.org/lyrical/getting_started/build_and_install/local_installation/).

- Enable the `isaacsim.ros2.bridge` Extension in the **Extension Manager** window by navigating to **Window** > **Extensions**.

- This tutorial requires `isaacsim_clearpath_nav2`, `iw_hub_navigation`, and `isaac_ros_navigation_goal` ROS 2 packages, which are provided as part of your NVIDIA Isaac Sim download. These ROS 2 packages are located inside the appropriate `ros2_ws`. They contain the required launch file, navigation parameters, and robot model. Complete [ROS 2 installation](Installation.md), specifically the [Build the ROS workspace](Installation.md) steps, to make sure the ROS 2 workspace is built and sourced correctly.

**Note**

In Windows 11, depending on your machine’s configuration, RViz2 might not open properly.

## Nav2 Setup

This block diagram shows the ROS 2 messages required for Nav2:

The following topics and message types are used in this scenario.

| ROS 2 Topic | ROS 2 Message Type |
| --- | --- |
| `tf`, `tf_static` | tf2_msgs/TFMessage |
| `platform/odom` | nav_msgs/Odometry |
| `platform/joint_states` | sensor_msgs/JointState |
| `sensors/lidar2d_0/scan` | sensor_msgs/LaserScan |
| `sensors/camera_0/left/image_rect_color` | sensor_msgs/Image |
| `sensors/camera_0/right/image_rect_color` | sensor_msgs/Image |
| `map` | nav_msgs/OccupancyGrid |
| `cmd_vel` | geometry_msgs/Twist |

A robot namespace prefixes these topics when configured.

### Occupancy Map

In this scenario, an occupancy map is required. For this sample, you are generating an occupancy map of the warehouse environment using the [Occupancy Map Generator extension](Digital_Twin.md) within NVIDIA Isaac Sim.

1. Go to **Window > Browsers > Robotics Examples**. Click on the **Robotics Examples** tab. Expand the sections on the left hand side. Open the example: **ROS2 > Navigation > Clearpath Dingo-D** to load the warehouse scenario with the [Clearpath Dingo-D robot](Isaac_Sim_Assets.md).

2. At the upper left corner of the viewport, click on **Camera**. Select **Top** from the dropdown menu.

3. Go to **Tools > Robotics > Occupancy Map**.

4. In the Occupancy Map extension, ensure the Origin is set to `X: 0.0, Y: 0.0, Z: 0.0`. For the lower bound, set `Z: 0.075`. For the Upper Bound, set `Z: 0.62`. With these bounds, the map includes low furniture bases and furniture, such as tables and beds, above the 2D lidar plane of the Clearpath Dingo-D, so Nav2 plans around it.

5. Select the `warehouse_with_forklifts` prim in the stage. In the Occupancy Map extension, click on **BOUND SELECTION**. Verify that the bounds of the occupancy map are updated to incorporate the selected *warehouse_with_forklifts* prim. Verify that the map parameters now look similar to the following:

   Verify that a perimeter is generated and that it resembles this Top View:

6. Delete the `dd100` prim from the stage.

7. After the setup is complete, click on **CALCULATE** followed by **VISUALIZE IMAGE**. A Visualization popup will appear.

8. For *Rotate Image*, select 180 degrees and for *Coordinate Type* select **ROS Occupancy Map Parameters File (YAML)**. Click **RE-GENERATE IMAGE**. The ROS camera and Isaac Sim camera have different coordinates.

9. Click **Save YAML** and save the YAML file to `~/<ros2_ws>/src/navigation/isaacsim_clearpath_nav2/maps/warehouse_navigation.yaml`.

10. Back in the visualization tab in NVIDIA Isaac Sim, click **Save Image**. Name the image as `warehouse_navigation.png` and choose to save it in the same directory as the map parameters file.

    Verify that the final saved image looks like the following:

11. Rebuild `isaacsim_clearpath_nav2` to install the saved map files.

An occupancy map is now ready to be used with Nav2.

## Running Nav2

### Nav2 with Clearpath Dingo-D in a Small Warehouse

Complete [Build the ROS workspace](Installation.md) for your selected configuration.

Source ROS 2 and your built workspace in each external-node terminal you use below. Configure and start Isaac Sim as described in [Launch the simulator](Installation.md).

Start Isaac Sim on Windows using [Launch the simulator](Installation.md). Run the navigation commands below in WSL terminals with ROS 2 and your built workspace sourced.

Open three **Command Prompt** terminals in your built workspace directory:

```winbatch
cd /d C:\IsaacSim-ros_workspaces\jazzy_ws
```

For these terminals, use **x64 Native Tools Command Prompt for Visual Studio 2022**. Run every command below from the workspace directory:

```winbatch
cd /d C:\ros_ws\lyrical_ws
```

The `pixi run` commands activate ROS 2 and the built workspace automatically. In terminal 1, start the Zenoh router and leave it running:

```winbatch
pixi run zenoh
```

In terminal 2, start Isaac Sim and leave it running:

```winbatch
pixi run sim
```

Use terminal 3 for the Nav2 launch command below.

Open three terminals in the Pixi workspace from [Lyrical Linux Pixi setup](Installation.md). In terminal 1, start the Zenoh router and leave it running:

```bash
pixi run zenoh
```

In terminal 2, start Isaac Sim and leave it running:

```bash
pixi run sim
```

Use terminal 3 for Nav2. Run each external-node command below with `pixi run` or inside `pixi shell`.

1. Go to **Window > Browsers > Robotics Examples**, and then click on the **Robotics Examples** tab and expand the sections on the left hand side and open the example: **ROS2 > Navigation > Clearpath Dingo-D** to load the warehouse scenario with the [Clearpath Dingo-D robot](Isaac_Sim_Assets.md).

2. Click on **Play** to begin simulation.

3. Run the ROS 2 launch file to begin Nav2.

   In a new terminal with ROS 2 and your built workspace sourced, run:

   ```bash
   ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   In terminal 3, from the same workspace directory, run:

   ```bash
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   In a new WSL terminal with ROS 2 and your built workspace sourced, run:

   ```bash
   ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   In terminal 3, from the same workspace directory, run:

   ```winbatch
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   In terminal 3, from the same workspace directory, run:

   ```winbatch
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   RViz2 opens and begins loading the occupancy map.

4. Because the position of the robot is defined in the launch file `dd100_navigation.launch.xml`, verify that the robot is already properly localized. If required, the **2D Pose Estimate** button can be used to re-set the position of the robot.

5. Click on the **Nav2 Goal** button and then click and drag at the desired location point in the map. Nav2 now generates a trajectory and the robot starts moving towards its destination.

Your browser does not support the video tag.

**Note**

- The Clearpath Dingo-D robot uses the RTX Lidar by default. You can add people assets into the scene and they will be detected by the Lidar when being passed to Nav2.
- All sensors and images in Clearpath Dingo-D are being published with [Sensor Data QoS](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html#qos-profiles). If you want to visualize the images in RViz, expand the image tab, navigate to **Topic > Reliability Policy** and change the policy to **Best Effort**.
- If you notice issues with localizing the robot in open spaces, this is a known issue likely attributed to lower performance. To improve localization, try adding more objects into the scene to introduce more features.

### Nav2 with iw.hub in Warehouse

1. Go to **Window > Browsers > Robotics Examples**, and then click on the **Robotics Examples** tab and expand the sections on the left hand side and open the example: **ROS2 > Navigation > iw_hub** to load the warehouse scenario with the [iw.hub robot](Isaac_Sim_Assets.md).

2. Click on **Play** to begin simulation.

3. In a new terminal, run the ROS 2 launch file to begin Nav2. The map for the different warehouse environment has already been generated.

   ```bash
   ros2 launch iw_hub_navigation iw_hub_navigation.launch.xml
   ```

   ```bash
   pixi run ros2 launch iw_hub_navigation iw_hub_navigation.launch.xml
   ```

   Run in a WSL terminal with ROS 2 and your built workspace sourced:

   ```bash
   ros2 launch iw_hub_navigation iw_hub_navigation.launch.xml
   ```

   ```winbatch
   pixi run ros2 launch iw_hub_navigation iw_hub_navigation.launch.xml
   ```

   RViz2 opens and begins loading the occupancy map. If a map does not appear, repeat the previous step.

4. Because the position of the robot is defined in the parameter file `iw_hub_navigation_params.yaml`, verify that the robot is already properly localized. If required, the **2D Pose Estimate** button can be used to re-set the position of the robot.

5. Click on the **Nav2 Goal** button and then click and drag at the desired location point in the map. Nav2 now generates a trajectory and the robot starts moving towards its destination. Verify that the robot avoids dynamic obstacles, such as the pallets that are in scene but are not included in the initial map.

Your browser does not support the video tag.

## Sending Goals Programmatically

**Note**

The `isaac_ros_navigation_goal` package is fully supported on Linux. On Windows, running this package might produce errors.

The `isaac_ros_navigation_goal` ROS 2 package can be used to set goal poses for the robot using a Python node. It is able to randomly generate and send goal poses to Nav2. It is also able to send user-defined goal poses if needed.

1. Make any changes to the parameters defined in the launch file found under `isaac_ros_navigation_goal/launch` as required. Make sure to re-build and source the package and workspace after modifying its contents.

   The parameters are described below:

   - **goal_generator_type**: Type of the goal generator. Use `RandomGoalGenerator` to randomly generate goals or use `GoalReader` for sending user-defined goals in a specific order.
   - **map_yaml_path**: The path to the occupancy map parameters YAML file. For DD100, pass the installed `isaacsim_clearpath_nav2/maps/warehouse_navigation.yaml` explicitly. The map image is being used to identify the obstacles in the vicinity of a generated pose. The default is the Carter warehouse map. **Required** if the goal generator type is set as `RandomGoalGenerator`.
   - **iteration_count**: Number of times goal is to be set.
   - **action_server_name**: Name of the action server.
   - **obstacle_search_distance_in_meters**: Distance in meters in which a generated pose is free from obstacles of any kind.
   - **goal_text_file_path**: The path to the text file which contains user-defined static goals. Each line in the file has a single goal pose in the following format: `pose.x pose.y orientation.x orientation.y orientation.z orientation.w`. A sample file is present at: `isaac_ros_navigation_goal/assets/goals.txt`. **Required** if goal generator type is set as `GoalReader`.
   - **namespace**: ROS namespace for the goal node and its relative interfaces.
   - **frame_id**: Coordinate frame used for initial poses and navigation goals. The default is `map`.
   - **initial_pose**: If initial_pose is set, it will be published to the namespace-relative `initialpose` topic and goal poses will be sent to action server after that. Format is `[pose.x, pose.y, pose.z, orientation.x, orientation.y, orientation.z, orientation.w]`.
   - **action_server_timeout_sec**: Maximum time to wait for the Nav2 action server before exiting. The default is 60 seconds.
   - **initial_pose_subscriber_timeout_sec**: Maximum time to wait for an `initialpose` subscriber before exiting. The default is 60 seconds.
   - **initial_pose_settle_time_sec**: Time to allow localization to settle after publishing the initial pose and before sending the first goal. The default is 10 seconds.
   - **use_sim_time**: Use the Isaac Sim simulation clock when stamping initial poses and navigation goals. The default is `true`.

2. Go to **Window > Browsers > Robotics Examples**, and then click on the **Robotics Examples** tab and expand the sections on the left hand side and open the example: **ROS2 > Navigation > Clearpath Dingo-D** to load the warehouse scenario.

3. Click on **Play** to begin simulation.

4. In a new terminal, run the ROS 2 launch file to begin Nav2.

   ```bash
   ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   ```bash
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   ```bash
   ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   ```winbatch
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   ```winbatch
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   RViz2 opens and begins loading the occupancy map. If a map does not appear, repeat the previous step.

5. Run the `isaac_ros_navigation_goal` launch file to start sending goals automatically. Pass the DD100 map file and initial pose, because the defaults are for Carter. The `initial_pose` below is the warehouse spawn pose; replace it with the robot’s current pose in `map` if the robot has moved:

   ```bash
   DD100_MAP="$(ros2 pkg prefix --share isaacsim_clearpath_nav2)/maps/warehouse_navigation.yaml"
   ros2 launch isaac_ros_navigation_goal isaac_ros_navigation_goal.launch.xml \
       map_yaml_path:="$DD100_MAP" initial_pose:="[-6.0,-1.0,0.0,0.0,0.0,1.0,0.0]"
   ```

   ```bash
   DD100_MAP="$(pixi run ros2 pkg prefix --share isaacsim_clearpath_nav2)/maps/warehouse_navigation.yaml"
   pixi run ros2 launch isaac_ros_navigation_goal isaac_ros_navigation_goal.launch.xml \
       map_yaml_path:="$DD100_MAP" initial_pose:="[-6.0,-1.0,0.0,0.0,0.0,1.0,0.0]"
   ```

   ```bash
   DD100_MAP="$(ros2 pkg prefix --share isaacsim_clearpath_nav2)/maps/warehouse_navigation.yaml"
   ros2 launch isaac_ros_navigation_goal isaac_ros_navigation_goal.launch.xml \
       map_yaml_path:="$DD100_MAP" initial_pose:="[-6.0,-1.0,0.0,0.0,0.0,1.0,0.0]"
   ```

   Run these commands in the workspace’s Command Prompt terminal:

   ```winbatch
   for /f "delims=" %i in ('pixi run ros2 pkg prefix --share isaacsim_clearpath_nav2') do set "DD100_MAP=%i\maps\warehouse_navigation.yaml"
   pixi run ros2 launch isaac_ros_navigation_goal isaac_ros_navigation_goal.launch.xml map_yaml_path:="%DD100_MAP%" initial_pose:="[-6.0,-1.0,0.0,0.0,0.0,1.0,0.0]"
   ```

   Run these commands in the workspace’s Command Prompt terminal:

   ```winbatch
   for /f "delims=" %i in ('pixi run ros2 pkg prefix --share isaacsim_clearpath_nav2') do set "DD100_MAP=%i\maps\warehouse_navigation.yaml"
   pixi run ros2 launch isaac_ros_navigation_goal isaac_ros_navigation_goal.launch.xml map_yaml_path:="%DD100_MAP%" initial_pose:="[-6.0,-1.0,0.0,0.0,0.0,1.0,0.0]"
   ```

**Note**

After any of the following conditions are met, the package stops processing (setting goals):

1. Number of goals published till now >= iteration_count.
2. If the `GoalReader` parameter is used and if all the goals from the config file are published.
3. A goal is rejected by the action server.
4. In rare cases, a very dense map can cause `RandomGoalGenerator` to generate invalid poses. The package will stop processing if the number of invalid poses generated by `RandomGoalGenerator` exceeds the maximum number of iteration.

To automatically launch Isaac Sim and Nav2, while programmatically sending navigation goals from a single launch process, refer to [Launch Isaac Sim with Nav2](ROS_2.md).

To learn more about programmatically sending navigation goals to multiple robots simultaneously, refer to [Sending Goals Programmatically for Multiple Robots](ROS_2.md).

## Sending Goals Using ActionGraph

**Important**

Install Nav2 for the ROS 2 distribution selected above and source your ROS 2 installation from the terminal before running Isaac Sim. Currently, the following section will not work with internal libraries.

[Nav2 installation for ROS 2 Jazzy](https://docs.nav2.org/jazzy/getting_started/build_and_install/local_installation/).

[Nav2 installation for ROS 2 Lyrical](https://docs.nav2.org/lyrical/getting_started/build_and_install/local_installation/).

1. Go to **Window > Browsers > Robotics Examples** to open **Robotics Examples** tab.

2. Go to **Robotics Examples > ROS2 > Navigation > Clearpath Dingo-D** and click on **Load Sample Scene** button to load the warehouse scenario with the [Clearpath Dingo-D robot](Isaac_Sim_Assets.md).

3. Go to **Robotics Examples > ROS2 > Navigation > Add Waypoint Follower** to open the waypoint follower parameter window.

4. Make changes to the waypoint follower parameters as required.

   The parameters are described below:

   - **Graph Path**: Specify the path within the stage.
   
   - **Frame ID**: Specify the reference frame for navigation tasks.
   
   - ****Navigation Modes**:**
   
     1. Waypoint Mode: Creates a single waypoint to send as a navigation goal. The robot will navigate towards this waypoint.
     2. Patrolling Mode: Creates multiple waypoints (between 2 to 50 inclusive) for continuous patrolling. The robot will navigate between these predefined waypoints continuously.
   
   - **Waypoint Count**: Number of waypoints to generate for **Patrolling**.

5. Click on **Load Waypoint Follower ActionGraph** to create waypoints and add the action graph at **Graph Path** in stage pane.

6. Click on **Play** to begin simulation.

7. In a new terminal, run the ROS 2 launch file to begin Nav2.

   ```bash
   ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   ```bash
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   ```bash
   ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   ```winbatch
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   ```winbatch
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
   ```

   RViz2 opens and begins loading the occupancy map. If a map does not appear, repeat the previous step.

8. Because the position of the robot is defined in the launch file `dd100_navigation.launch.xml`, verify that the robot is properly localized. If required, the **2D Pose Estimate** button can be used to re-set the position of the robot.

9. Running navigation modes:

   1. ****Waypoint**:**
   
      1. Adjust the waypoint (`/World/Waypoints/waypoint_0`) in xy plane of the scene to set the desired goal location.
      2. Open the ROS_Nav2_Waypoint_Follower graph from the stage and click on **Send Impulse** in the OnImpulseEvent node.
      3. Verify that the robot starts navigating towards the specified goal.
      4. Repeat these steps after each goal is completed to set new waypoint.
   
   2. ****Patrolling**:**
   
      1. Adjust the waypoints (`/World/Waypoints/waypoint_n`) in xy plane of the scene to define the patrol path.
      2. Open the ROS_Nav2_Waypoint_Follower graph from the stage and click on **Send Impulse** in the OnImpulseEvent node.
      3. Verify that the robot starts patrolling along the set waypoints.

Your browser does not support the video tag.

**Note**

- This tutorial uses the AMCL localizer and the action graph is fully supported for this localizer.

- If you notice errors as shown below after deleting the graph, you can disregard them because they are harmless. To prevent these logs you can click the “reload node” button to clean up the script nodes before deleting the graph.

  ```c++
  2024-12-03 13:55:27 [4,715,030ms] [Error] [omni.graph] Error executing python callback omni.graph.scriptnode.ScriptNode.release_instance
  2024-12-03 13:55:27 [4,715,030ms] [Error] [omni.graph] Error executing python callback omni.graph.scriptnode.ScriptNode.release
  ```

## Summary

In this tutorial, you covered:

1. Occupancy map.
2. Running Isaac Sim with Nav2.
3. Running the Isaac ROS 2 Navigation Goal package to send nav goals programmatically.
4. Running Waypoint Follower ActionGraph to send navigation goals.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [Multiple Robot ROS 2 Navigation](ROS_2.md) to move multiple navigating robots with ROS 2.

### Further Learning

- To learn more about Nav2, refer to the [project website](https://nav2.org/).
- More about [Occupancy Map](Digital_Twin.md).
- Explore the inner workings of RTX Lidar sensors by learning [Overview](Sensors.md), and how to get [RTX Sensor Annotators](Sensors.md).

---

<!-- page: ros2_tutorials/robot_control/tutorial_ros2_multi_navigation | Multiple Robot ROS 2 Navigation -->

# Multiple Robot ROS 2 Navigation

**Warning**

Isaac Sim supports this tutorial on Linux. On Windows, Nav2 startup can stall intermittently, depending on system performance. If Nav2 stalls, complete the tutorial on Linux.

## Learning Objectives

In this ROS 2 sample, we are demonstrating NVIDIA Isaac Sim integrated with the ROS 2 Nav2 stack to perform simultaneous multiple robot navigation.

## Getting Started

### ROS 2 Commands

Platform:

Ros Distro:

Windows commands use the built Pixi workspace. Linux Lyrical commands also use Pixi.

**Prerequisite**

- Completed [ROS 2 Navigation](ROS_2.md) for ROS 2 Nav2 with a single robot. So that

  - ROS 2 and Nav2 are installed.
  - ROS 2 bridge is enabled.
  - `ros2_ws` is built and sourced (see [Build the ROS workspace](Installation.md)) so that `isaacsim_clearpath_nav2` and `isaac_ros_navigation_goal` are inside your workspace.

**Note**

In Windows 11, depending on your machine’s configuration, RViz2 might not open properly.

### Occupancy Map

We generate the map of both the Hospital and Office environments using the [Occupancy Map Generator extension](Digital_Twin.md) within NVIDIA Isaac Sim.

Follow the steps depending on what environment you would like to use.

**Hospital Environment**

1. Go to the Isaac Sim Content browser and click **Isaac Sim>Environments>Hospital**. Search for hospital and drag and drop the **hospital.usd** asset into the scene. Ensure that it is placed at the origin by zero’ing out all the *Translate* components in the Transform Property.

2. At the upper left corner of the viewport, click on **Perspective**. Select **Top** from the dropdown menu. Select the */Hospital* prim and press **F** to zoom to selection. Adjust the camera view as needed.

3. Go to **Tools > Robotics > Occupancy Map**.

4. In the Occupancy Map extension, ensure the Origin is set to `X: 0.0, Y: 0.0, Z: 0.0`. For the lower bound, set `Z: 0.075`. For the Upper Bound, set `Z: 0.62`. With these bounds, the map includes low furniture bases and furniture, such as tables and beds, above the 2D lidar plane of the DD100, so Nav2 plans around it.

5. Select the *Hospital* prim in the stage. In the Occupancy Map extension, click on **BOUND SELECTION**. The bounds of the occupancy map should be updated to incorporate the selected *Hospital* prim.

   The map parameters should now look similar to the following image:

   A perimeter will be generated and it should resemble this image (Top View):

**Office Environment**

1. Go to the Isaac Sim Content browser **Isaac Sim>Environments>Office**. Search for office and drag and drop the **office.usd** asset into the scene. Ensure that it is placed at the origin by zero’ing out all the *Translate* components in the Transform Property.

2. At the upper left corner of the viewport, click on **Perspective**. Select **Top** from the dropdown menu. Select the */Office* prim and press **F** to zoom to selection. Adjust the camera view as needed.

3. Go to **Tools > Robotics > Occupancy Map**. In the Occupancy Map extension, set the map parameters to be similar to the following image:

   With a lower bound Z of 0.075 meters and an upper bound Z of 0.62 meters, the map includes low furniture bases and furniture, such as tables and beds, above the 2D lidar plane of the DD100, so Nav2 plans around it.

   A perimeter will be generated, verify that it resembles this image (Top View):

1. After the setup for either environment is complete, click on **CALCULATE** followed by **VISUALIZE IMAGE**. A Visualization popup will appear.

2. For *Rotate Image*, select 180 degrees and for Coordinate Type select **ROS Occupancy Map Parameters File (YAML)**. Click **RE-GENERATE IMAGE**. Occupancy map parameters formatted to YAML will appear in the field below. Change the image name to your preference. Copy the full text.

3. Click **Save YAML** and save the YAML file to the `maps` directory, which is located in the sample `isaacsim_clearpath_nav2` ROS 2 package (`isaacsim_clearpath_nav2/maps/hospital_navigation.yaml` or `isaacsim_clearpath_nav2/maps/office_navigation.yaml`).

4. Back in the visualization tab in NVIDIA Isaac Sim, click **Save Image**. Set the same image name as in the map parameters and choose to save in the same directory as the map parameters file. Rebuild and source the workspace to install the updated map.

   - The final saved image of the Hospital environment will look like the following:

   - The final saved image of the Office environment will look like the following:

An occupancy map is now ready to be used with Multiple Robot ROS 2 Navigation.

## Multiple Robot ROS 2 Navigation Setup

Open hospital scene by going to **Window > Browsers > Robotics Examples**, and then click on the **Robotics Examples** tab and expand the sections on the left hand side and open the example: **ROS2 > Navigation > Multiple Robots > Dingo-D Hospital Scene**.

For details on the ROS 2 Navigation setup refer to the [ROS 2 Navigation Sample](ROS_2.md).

For operating multiple robots in the same environment, namespaces are utilized. This modifies the rostopic and rosnode names for different ROS 2 packages, allowing for multiple instances of the same ROS 2 node to run simultaneously.

To publish and receive ROS 2 messages under namespaces, the ROS 2 nodes under each DD100 robot use the corresponding robot namespace: `dd100_1`, `dd100_2`, or `dd100_3`. The `multiple_robot_dd100_navigation_hospital.launch.xml` and `multiple_robot_dd100_navigation_office.launch.xml` launch files found in the sample `isaacsim_clearpath_nav2` ROS 2 package are also configured with the same robot namespaces.

## Running Multiple Robot ROS 2 Navigation

1. Load scenario:

   - For the hospital environment, go to **Window > Browsers > Robotics Examples**, and then click on the **Robotics Examples** tab and expand the sections on the left hand side and open the example: **ROS2 > Navigation > Multiple Robots > Dingo-D Hospital Scene**.
   - For the Office scenario, go to **Window > Browsers > Robotics Examples**, and then click on the **Robotics Examples** tab and expand the sections on the left hand side and open the example: **ROS2 > Navigation > Multiple Robots > Dingo-D Office Scene**.

2. Click on **Play** to begin simulation.

3. In a new terminal, activate the ROS 2 environment for your platform and distribution. Adjust the workspace path if you cloned it somewhere else.

   ```bash
   source /opt/ros/jazzy/setup.bash
   source ~/IsaacSim-ros_workspaces/jazzy_ws/install/local_setup.bash
   ```

   ```bash
   cd ~/IsaacSim-ros_workspaces/lyrical_ws
   pixi shell
   ```

   ```winbatch
   cd /d C:\IsaacSim-ros_workspaces\jazzy_ws
   pixi shell
   ```

   Use an **x64 Native Tools Command Prompt for Visual Studio 2022**.

   ```winbatch
   cd /d C:\IsaacSim-ros_workspaces\lyrical_ws
   pixi shell
   ```

   In that terminal, launch the scenario for your environment.

   **Hospital Environment**

   ```console
   ros2 launch isaacsim_clearpath_nav2 multiple_robot_dd100_navigation_hospital.launch.xml
   ```

   **Office Environment**

   ```console
   ros2 launch isaacsim_clearpath_nav2 multiple_robot_dd100_navigation_office.launch.xml
   ```

   Three RViz2 windows will be launched. This process can take a few moments to startup.

4. In each RViz2 window, click on the **Map** located in the **Displays** panel to observe the **Topic** name and take note of the robot namespace corresponding to the RViz2 window.

5. Since the positions of each robot are defined in the launch files `multiple_robot_dd100_navigation_hospital.launch.xml` or `multiple_robot_dd100_navigation_office.launch.xml`, the robots should already be properly localized.

6. In the `/dd100_1` namespaced RViz2 window, click on the **Nav2 Goal** button and then click and drag at the desired location point in the map. The ROS 2 Navigation stack will now generate a trajectory and the `/dd100_1` robot will start moving towards its destination!

7. Repeat the previous step for the `/dd100_2` and `/dd100_3` robots.

Your browser does not support the video tag.

**Note**

All sensors and images in DD100 are being published with [Sensor Data QoS](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html#qos-profiles). If you wish to visualize the images in RViz2, expand the image tab, navigate to **Topic > Reliability Policy** and change the policy to *Best Effort*.

### Troubleshooting

This tutorial exhibits high CPU usage. If you observe instances of robots colliding or experiencing localization issues, it’s likely because the Nav2 stack is unable to properly synchronize with sensor data, resulting in missed controller commands. To improve Nav2 performance:

Run from the Isaac Sim installation directory in your configured simulator terminal.

**Linux**

```bash
./isaac-sim.fabric.sh --reset-user
```

**Windows (Command Prompt)**

```winbatch
isaac-sim.fabric.bat --reset-user --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
```

**Important**

The Fabric launcher is experimental and supports a subset of Isaac Sim features.

### Running in Python Directly

Alternatively, to load this sample environment from Python directly, follow the steps outlined [here](ROS_2.md).

## Sending Goals Programmatically for Multiple Robots

**Note**

The `isaac_ros_navigation_goal` package is fully supported on Linux. On Windows, running this package could potentially produce errors.

The `isaac_ros_navigation_goal` ROS 2 package can be used to set goal poses for multiple robots simultaneously. Refer to [Sending Goals Programmatically](ROS_2.md) to learn about the configurations and parameters of this package.

To send navigation goals to multiple robots simultaneously, include `isaac_ros_navigation_goal.launch.xml` once for each robot in a new XML launch file. Set a unique `namespace` and `initial_pose` for every include. For example:

```xml
<launch>
  <include file="$(find-pkg-share isaac_ros_navigation_goal)/launch/isaac_ros_navigation_goal.launch.xml">
    <arg name="namespace" value="dd100_1"/>
    <arg name="map_yaml_path" value="/path/to/map.yaml"/>
    <arg name="initial_pose" value="[0.0,0.0,0.0,0.0,0.0,1.0,0.0]"/>
  </include>
  <include file="$(find-pkg-share isaac_ros_navigation_goal)/launch/isaac_ros_navigation_goal.launch.xml">
    <arg name="namespace" value="dd100_2"/>
    <arg name="map_yaml_path" value="/path/to/map.yaml"/>
    <arg name="initial_pose" value="[4.0,-1.0,0.0,0.0,0.0,1.0,0.0]"/>
  </include>
  <include file="$(find-pkg-share isaac_ros_navigation_goal)/launch/isaac_ros_navigation_goal.launch.xml">
    <arg name="namespace" value="dd100_3"/>
    <arg name="map_yaml_path" value="/path/to/map.yaml"/>
    <arg name="initial_pose" value="[7.0,3.0,0.0,0.0,0.0,1.0,0.0]"/>
  </include>
</launch>
```

Update the map path and initial poses for the hospital or office scenario. The action name and `initialpose` topic are relative, so each include communicates with the Nav2 stack in its own namespace.

**Note**

If `goal_generator_type` is `RandomGoalGenerator`, a goal text file is not used. If it is `GoalReader`, set a separate `goal_text_file_path` for each robot.

1. Save the new launch file in the `isaac_ros_navigation_goal/launch` directory.

2. From the ROS workspace root, rebuild the package and source the updated workspace so ROS 2 can discover the new launch file:

   ```bash
   git submodule update --init --recursive -- src
   colcon build --packages-select isaac_ros_navigation_goal
   source install/setup.bash
   ```

   ```bash
   git submodule update --init --recursive -- src
   pixi run build
   ```

   ```winbatch
   git submodule update --init --recursive -- src
   pixi run build
   ```

3. Run the launch file using the filename you selected. For example:

   **Important**

   Before running the following command, ensure you have run steps 1 to 4 from [Multiple Robot ROS 2 Navigation Setup](ROS_2.md).

   ```bash
   ros2 launch isaac_ros_navigation_goal multiple_robot_navigation_goal.launch.xml
   ```

   ```bash
   pixi run ros2 launch isaac_ros_navigation_goal multiple_robot_navigation_goal.launch.xml
   ```

   ```winbatch
   pixi run ros2 launch isaac_ros_navigation_goal multiple_robot_navigation_goal.launch.xml
   ```

## Summary

In this tutorial, we covered running multiple robots with ROS 2 navigation stack.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Navigation with Heightmap Importer](ROS_2.md).

### Further Learning

- To learn more about Nav2 refer to the website: [https://nav2.org/](https://nav2.org/)
- Standalone Python scripting version: [Multiple Robot ROS 2 Navigation](ROS_2.md). With this approach you have the ability to manually control the timestep and rate at which ROS components are published.

---

<!-- page: ros2_tutorials/robot_control/tutorial_ros2_navigation_heightmap | ROS 2 Navigation with Heightmap Importer -->

# ROS 2 Navigation with Heightmap Importer

## Learning Objectives

In this example, you learn how to:

- Generate a 3D world using a 2D occupancy map
- Perform navigation with a robot in the generated 3D world with [Nav2](https://nav2.org/)

### ROS 2 Commands

Platform:

Ros Distro:

Windows commands use the built Pixi workspace. Linux Lyrical commands also use Pixi.

**Prerequisite**

- Completed [ROS 2 Navigation](ROS_2.md) for ROS 2 Nav2 with a single robot. So that

  - ROS 2 and Nav2 are installed, and ROS 2 bridge is enabled.
  - Appropriate `ros2_ws` is sourced so that `isaacsim_clearpath_nav2` and `isaac_ros_navigation_goal` are inside your workspace.

**Note**

In Windows 11, depending on your machine’s configuration, RViz2 might not open properly.

## Setting Up Environment and Robot

### Generate 3D World

First, let us load the 3D world using the [Heightmap Importer](Digital_Twin.md) within Isaac Sim.

The paths below assume the Linux workspace location from [Build the ROS workspace](Installation.md). Replace `<ros2_ws>` with `jazzy_ws` or `lyrical_ws`. On Windows, open the same `src/navigation/isaacsim_clearpath_nav2/maps` directory under your workspace location.

- Go to the top menu bar and click **Tools > Robotics > Heightmap Importer**.

- Press **Image / ROS YAML > Load** and choose one of the following inputs:
  - **ROS YAML**: Select `~/IsaacSim-ros_workspaces/<ros2_ws>/src/navigation/isaacsim_clearpath_nav2/maps/warehouse_navigation.yaml`. The importer resolves the referenced image relative to the YAML file and applies its resolution and origin automatically.
  - **PNG image**: Select `~/IsaacSim-ros_workspaces/<ros2_ws>/src/navigation/isaacsim_clearpath_nav2/maps/warehouse_navigation.png` directly and set **Cell Size** manually. Direct image imports do not read the accompanying YAML or apply its origin.

  An **Image Preview** window shows the occupied cells.

- Press the **Generate** button to create geometry corresponding to the input occupancy map in the Stage.

The generated 3D terrain automatically has a collision mesh applied for all the occupied pixels.

### Add Robot in Scene

Add a Clearpath Dingo-D (DD100) robot, which has all ROS 2 OmniGraph Nodes setup, into this scene.

- Go to the Isaac Sim Content browser and click **Isaac Sim>Samples>ROS2>Robots**.
- Drag and drop the `dd100_ROS.usda` asset into the scene generated in the previous step.
- Set the robot’s translation to `(-6, -1, 0.15)` meters and its Z rotation to `180` degrees. With the YAML import, this pose matches the launch file’s default initial pose. This places the wheels above the floor in a free corridor; let the robot settle after pressing **Play**.

### Add Clock in Scene

To ensure all external ROS 2 nodes reference simulation time, a `ROS_Clock` graph needs to be added, which contains a `Ros2PublishClock` node responsible for publishing the simulation time to the `/clock` topic.

The DD100 ROS asset does not include a clock. Add only one simulation clock to the generated stage before starting Nav2.

Follow the steps in [Graph Shortcut](ROS_2.md) to add a clock in the scene.

### Running Navigation

We now have the 3D scene and robot set up to run the Nav2 stack.

- Click on **Play** in Isaac Sim to begin simulation.

- Open a new terminal and source the `<ros2_ws>` that contains the `isaacsim_clearpath_nav2` package. For Linux Lyrical and Windows, run the commands from the built Pixi workspace instead. Run the ROS 2 launch file to begin Nav2.

  ```bash
  ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
  ```

  ```bash
  pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
  ```

  ```winbatch
  pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation.launch.xml
  ```

  RViz2 will open and begin loading the occupancy map. If a map does not appear, repeat the previous step.

- Use the **2D Pose Estimate** button to re-set the position of the robot. Make sure you do this before setting a goal and the pose estimate is approximately correct.

- Click on the **Nav2 Goal** button and then click and drag at the desired location point in the map. Nav2 will now generate a trajectory and the robot will start moving towards its destination.

## Summary

In this tutorial, you:

1. Generated 3D world using 2D occupancy map with [Heightmap Importer](Digital_Twin.md).
2. Added a robot into this world and ran Nav2 with it.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [MoveIt 2](ROS_2.md) to learn how to connect the manipulator up with MoveIt 2.

---

<!-- page: ros2_tutorials/robot_control/tutorial_ros2_moveit | MoveIt 2 -->

# MoveIt 2

## Learning Objectives

Run a manipulation scene in Isaac Sim with MoveIt 2.

**Note**

For an alternative that hosts a standard `ros2_control` Controller Manager inside Isaac Sim with no external `ros2_control_node`, see [ROS 2 Control](ROS_2.md).

## Getting Started

**Prerequisite**

- Complete [ROS 2 installation](Installation.md) using `jazzy_ws` by default or `lyrical_ws` on Ubuntu 26.04. The `isaac_moveit` package in each workspace contains the launch file and MoveIt configuration for this tutorial.
- If using multiple systems, set the `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable as per instructions in [ROS 2 installation](Installation.md) before launching Isaac Sim, as well as any terminal where ROS messages will be sent or received, and ROS 2 Extension is enabled.
- Completed [ROS 2 Joint Control: Extension Python Scripting](ROS_2.md).

## Running MoveIt 2

1. Load the environment by going to **Window > Browsers > Robotics Examples**, and then click on the **Robotics Examples** tab and expand the sections on the left hand side and open the example: **ROS2 > MoveIt > Franka MoveIt**. Then hit *Play* to start simulation.

2. Run the launch file to start MoveIt 2.

   ```bash
   ros2 launch isaac_moveit isaac_moveit.launch.xml
   ```

3. After Rviz is launched, you can start playing with the planner. Under `Planning Group`, the `hand` option should be selected. Under `Goal State`, select `open`.

   **Note**

   On certain machines, selecting **close** under **Goal State** for **hand** planning group will cause the execution to fail/abort, and execute the action later with a delay or on the next execution.

4. Under **Commands**, click **Plan**. The planned movement of the hand will now be visualized.

5. Click **Execute**. The hand will start moving as planned earlier.

6. To plan the movement for the arm, under `Planning Group`, select `panda_arm`. Use the displayed arrows and rotation disks to set a goal position for the robot. Alternatively you can choose to select `<random_valid>` under `Goal State`.

7. Under **Commands**, click on **Plan** followed by **Execute** to visualize the planned motion of the arm and then move it.

## Troubleshooting

If your Rviz window is showing a black screen for where the robot should be, you can update your mesa driver. Run the following commands in a new terminal.

```bash
# update mesa driver
sudo apt update
sudo apt install -y software-properties-common
sudo add-apt-repository ppa:kisak/kisak-mesa
sudo apt install -y mesa-utils
sudo apt -y upgrade
```

## Summary

Tips for running MoveIt2’s Isaac Sim tutorial.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Control](ROS_2.md), to use a `ros2_control` Controller Manager hosted in the simulation.

### Further Learning

- Learn more about [MoveIt 2](https://moveit.picknik.ai/main/index.html).

---

<!-- page: ros2_tutorials/robot_control/tutorial_ros2_control | ROS 2 Control -->

# ROS 2 Control

Drive a robot in NVIDIA Isaac Sim with the standard `ros2_control` stack running inside the simulation. The `isaacsim.ros2.control` extension hosts a `ros2_control` Controller Manager in-process and presents the simulated robot as a hardware interface, so the controllers, YAML, and command-line tools you would use on real hardware work against the simulation.

This is the in-process counterpart to the bridge-based MoveIt workflow in [MoveIt 2](ROS_2.md), where MoveIt drives the arm over the Isaac Sim ROS 2 bridge, exchanging joint states and commands on ROS 2 topics. Hosting the real Controller Manager inside the simulation runs the controllers next to physics, removes the topic round-trip between the controller and the robot, and mirrors how you bring up a physical robot. To move to hardware later, you swap the hardware interface and reuse the same controllers and YAML.

If `ros2_control` is new to you: it is the standard ROS 2 control framework, where a Controller Manager loads controllers that read and write a robot’s hardware interfaces. See [ros2_control](https://control.ros.org/) for the full picture.

## Learning objectives

You will:

- Install the demo package and its dependencies.
- Drive a UR10 with MoveIt 2 through the in-process Controller Manager.
- Command the arm directly, without MoveIt.
- See how a robot’s USD drives map to `ros2_control` interfaces, so you can apply the extension to your own robot, add sensors, and run several robots at once.

## Quick check without a workspace

Before the full MoveIt walkthrough, you can confirm the extension works with a single command. This needs only Isaac Sim, not a ROS 2 workspace or the packages below. The script builds a one-joint arm, starts the in-process Controller Manager, activates a broadcaster and a trajectory controller, commands the joint, and checks that it moves. Run from the NVIDIA Isaac Sim root:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.ros2.control/ros2_control_smoke_test.py
```

**Windows (Command Prompt)**

Use a clean terminal with the bundled ROS 2 runtime and Fast DDS.

```winbatch
set "RMW_IMPLEMENTATION=rmw_fastrtps_cpp"
python.bat standalone_examples\api\isaacsim.ros2.control\ros2_control_smoke_test.py
```

It prints `DEMO SMOKE TEST: PASS` and exits 0 once the joint reaches its target. Add `--headless` to run without a viewport.

## Prerequisites

Use Ubuntu for the MoveIt walkthrough below.

- Complete [ROS 2 installation](Installation.md) so your ROS 2 workspace is set up. The Isaac Sim ROS workspace contains the `isaac_ros2_control_demo` package. Use `jazzy_ws` by default or `lyrical_ws` on Ubuntu 26.04.

- Install the controller plugins and the UR10 MoveIt configuration:

  ```bash
  sudo apt install ros-$ROS_DISTRO-ros2-controllers ros-$ROS_DISTRO-ur-moveit-config
  ```

  The RViz motion-planning panel also uses `ros-$ROS_DISTRO-rviz-visual-tools`. It is optional: without it the panel logs a harmless plugin error and planning still works.

- Build the demo package and source the install. The standard clone path from [ROS 2 installation](Installation.md) is `~/IsaacSim-ros_workspaces/${ROS_DISTRO}_ws`; substitute the path you used:

  ```bash
  cd ~/IsaacSim-ros_workspaces/${ROS_DISTRO}_ws
  git submodule update --init --recursive -- src
  colcon build --packages-select isaac_ros2_control_demo
  source install/setup.bash
  ```

- On multiple machines, set `FASTRTPS_DEFAULT_PROFILES_FILE` as described in [ROS 2 installation](Installation.md) before launching Isaac Sim and in every terminal that sends or receives ROS 2 messages.

## Run the UR10 with MoveIt 2

You will start the simulation, bring up MoveIt 2, then plan and execute a motion that the UR10 follows in the viewport.

1. **Terminal 1.** Start Isaac Sim with the standalone example. The script opens a UR10 USD, builds an Action Graph with `ROS2 Publish Clock` and `ROS2ControlManager` against `ur10_controllers.yaml`, and presses Play. Run from the NVIDIA Isaac Sim root:

   ```bash
   ./python.sh standalone_examples/api/isaacsim.ros2.control/ur10_ros2_control_demo.py
   ```

   Wait until the viewport opens and the UR10 is visible. The Controller Manager is created on the first physics tick after Play, so by the time the UR10 is visible it is normally up. First-run asset download can add up to a minute.

   **Note**

   At Info log verbosity the extension prints `[ros2.control] backend ready` to stdout once it finishes loading. That is an earlier signal than the UR10 appearing, and it does not mean the Controller Manager exists yet; the CM comes up on the first physics tick after Play.

2. **Terminal 2.** Source the workspace and launch MoveIt 2:

   ```bash
   source ~/IsaacSim-ros_workspaces/${ROS_DISTRO}_ws/install/setup.bash
   ros2 launch isaac_ros2_control_demo ur10_in_process.launch.py
   ```

   This starts `move_group`, `robot_state_publisher`, and RViz with the motion-planning panel, and activates the controllers against the in-process Controller Manager. Confirm both controllers are active:

   ```bash
   ros2 control list_controllers
   ```

   Expected: the table lists `joint_state_broadcaster` and `scaled_joint_trajectory_controller`, each showing `active` in the State column.

   **Note**

   The launch first waits up to 60 seconds for Isaac Sim to publish `/robot_description`, then brings up MoveIt and activates the controllers, so start Terminal 1 first and wait for the UR10 to appear. If it times out, confirm Isaac Sim is running and at Play.

3. In RViz, plan and execute a motion with the **MotionPlanning** panel. Set a goal pose (drag the interactive marker, or pick `<random_valid>` under **Goal State**), click **Plan**, then **Execute**. The trajectory goes to the in-process Controller Manager, and the UR10 moves.

   Expected: RViz shows the planned trajectory, then the UR10 in the viewport follows it in real time.

   **The UR10 following a MoveIt-planned trajectory in the NVIDIA Isaac Sim viewport (left), driven from RViz (right).**

## How it works

The extension is driven by a small Action Graph: an **On Playback Tick** node wired into a **ROS2ControlManager** node. When `useSimTime` is enabled, add a `ROS2 Publish Clock` node or another ROS clock source to provide `/clock`. On the first tick after Play, the `ROS2ControlManager` node reads the articulation under `targetPrim`, builds a URDF from its drive configuration, and starts the Controller Manager against your controller YAML. Later ticks do nothing.

graph LR Tick["On Playback Tick"] --> Clock["ROS2 Publish Clock"] Tick --> Node["ROS2ControlManager<br/>(targetPrim + controller YAML)"] Node --> CM["Controller Manager<br/>(runs in-process)"]

The node takes these inputs:

| Input | Default | Description |
| --- | --- | --- |
| `targetPrim` |  | A single `ArticulationRootAPI` prim, or a parent containing exactly one. |
| `controllerConfig` |  | Path to a standard ros2_control YAML (the same file you would pass `ros2_control_node` on a real robot). |
| `urdfPath` | `""` | Optional overlay URDF that adds sensors or extra hardware params (see [adding a sensor](ROS_2.md)). Read from the importer’s `isaac:sourceUrdf` when left empty. |
| `namespace` | `""` | ROS 2 namespace for the Controller Manager, its controllers, and `/robot_description`. |
| `publishRobotDescription` | `true` | Latch the synthesized URDF on `/<namespace>/robot_description` (transient_local QoS) for MoveIt 2, RViz, and `robot_state_publisher`. Disable if an external `robot_state_publisher` owns it. |
| `useSimTime` | `true` | Set `use_sim_time` on the Controller Manager. When enabled, provide `/clock` with a `ROS2 Publish Clock` node or another ROS clock source. |

The Controller Manager runs inside Isaac Sim, not as a separate `ros2_control_node`, so `ps` shows no such process and `ros2 control` commands talk to it directly. Its read, update, and write cycle runs from the physics step at the YAML’s `update_rate`, capped at the physics rate.

You do not write a URDF. The extension synthesizes one from USD on each Play and infers every joint’s command interface from its drive:

| Joint drive in USD | Command interface |
| --- | --- |
| Stiffness above zero | position |
| Damping only (no stiffness) | velocity |
| Drive with neither gain | effort |
| No drive | state only (reported, not commandable) |

Driven joints export position, velocity, and effort, so any standard controller works and you can switch modes at runtime. A joint with no drive shows up in `/joint_states` but cannot be commanded.

To configure the Controller Manager from a script instead of an Action Graph, call `Ros2ControlManager.setup()` and `Ros2ControlManager.teardown()`. When using the default `use_sim_time=True`, provide `/clock` with `ROS2PublishClock` or another ROS clock source. See the standalone example under `standalone_examples/api/isaacsim.ros2.control/`.

## Use your own robot

The walkthrough uses a UR10, but the extension works with any articulation that meets the requirements below (verified with the UR10). Point `targetPrim` at your robot, give it a controller YAML, and the rest is the same as the walkthrough.

Your USD needs:

- One `ArticulationRootAPI` prim at or under `targetPrim`.
- Revolute or prismatic joints for everything you want to control. Fixed and other joint types are skipped and get no `ros2_control` interface.
- A drive on each joint you want to command. The drive’s gains pick the command interface, per the table above.

Write a standard `ros2_control` YAML for your controllers. You do not add a `<hardware>` block; the extension injects its own hardware interface. After Play, confirm the interfaces are present:

```bash
ros2 control list_hardware_interfaces
```

If the Controller Manager fails to start with `ControllerManager init failed`, the synthesized URDF or the YAML is the usual cause. Check that the joint names in your YAML match the robot.

## Drive the arm without MoveIt

Once both controllers are active you can command the arm directly. This is the fastest way to confirm the `ros2_control` pipeline independently of any MoveIt configuration. Publish a trajectory straight to the controller:

```bash
ros2 topic pub --once /scaled_joint_trajectory_controller/joint_trajectory \
    trajectory_msgs/msg/JointTrajectory \
    '{joint_names: ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
      points: [{positions: [0.5, -1.2, 1.2, -1.5, -1.5, 0.0],
                time_from_start: {sec: 3}}]}'
```

The UR10 moves to the commanded pose within a few seconds. The controller also serves a `FollowJointTrajectory` action on `/scaled_joint_trajectory_controller/follow_joint_trajectory` for goal-based clients such as MoveIt. If the arm moves here but not from MoveIt, the problem is in the MoveIt configuration, not the simulation side.

## Add a force-torque or IMU sensor

The synthesized URDF carries joints but no sensors. To publish force-torque or IMU data through a `ros2_control` broadcaster, supply a small overlay URDF that adds a `<sensor>` block and point the node’s `urdfPath` input at it. The URDF importer fills in `urdfPath` from `isaac:sourceUrdf` at import time, so you often do not set it by hand. The overlay only contributes `<sensor>` blocks and extra hardware `<param>` entries; the kinematic tree stays auto-generated.

**Force-torque sensor.** Bind the sensor to an articulation link, and add a matching `force_torque_sensor_broadcaster` to the controller YAML:

```xml
<robot name="arm">
  <ros2_control name="arm">
    <sensor name="ft_sensor">
      <state_interface name="force.x"/>
      <state_interface name="force.y"/>
      <state_interface name="force.z"/>
      <state_interface name="torque.x"/>
      <state_interface name="torque.y"/>
      <state_interface name="torque.z"/>
      <param name="link">link1</param>
    </sensor>
  </ros2_control>
</robot>
```

```yaml
controller_manager:
  ros__parameters:
    update_rate: 60
    ft_broadcaster:
      type: force_torque_sensor_broadcaster/ForceTorqueSensorBroadcaster

ft_broadcaster:
  ros__parameters:
    sensor_name: ft_sensor
    frame_id: link1
```

The `<param name="link">` must name a link in the articulation; an unknown link fails setup. The wrench is read from that link’s incoming joint force.

**IMU sensor.** Author an `IsaacImuSensor` prim under the articulation, then declare the ten IMU interfaces. The sensor is resolved by name to the matching `IsaacImuSensor` prim, so no `prim_path` param is needed:

```xml
<robot name="arm">
  <ros2_control name="arm">
    <sensor name="imu_sensor">
      <state_interface name="orientation.x"/>
      <state_interface name="orientation.y"/>
      <state_interface name="orientation.z"/>
      <state_interface name="orientation.w"/>
      <state_interface name="angular_velocity.x"/>
      <state_interface name="angular_velocity.y"/>
      <state_interface name="angular_velocity.z"/>
      <state_interface name="linear_acceleration.x"/>
      <state_interface name="linear_acceleration.y"/>
      <state_interface name="linear_acceleration.z"/>
    </sensor>
  </ros2_control>
</robot>
```

```yaml
controller_manager:
  ros__parameters:
    update_rate: 60
    imu_broadcaster:
      type: imu_sensor_broadcaster/IMUSensorBroadcaster

imu_broadcaster:
  ros__parameters:
    sensor_name: imu_sensor
    frame_id: link1
```

**Note**

IMU linear acceleration is reported in meters per second squared, following the REP-145 convention (a stationary sensor reads about 9.81 from gravity). Set the stage to meters; on a default centimeter stage the acceleration reads roughly 100 times too large.

Activate a broadcaster like any other controller, then read its topic:

```bash
ros2 control load_controller --set-state active ft_broadcaster
ros2 topic echo /ft_broadcaster/wrench
```

## Mimic joints and grippers

PhysX mimic joints, common in parallel grippers, come through automatically. The follower joint is reported in `/joint_states` and tracks its leader, but it is not separately commandable; command the leader and the follower follows.

## Run multiple robots

Each `ROS2ControlManager` node hosts one Controller Manager for one articulation root; pointing `targetPrim` at a scene with more than one root is rejected. To run several robots, add one node per robot and give each a distinct `namespace`. The namespace scopes that robot’s Controller Manager, its controllers, and its latched `/robot_description`. Leave each robot’s YAML flat; the node applies the namespace.

```bash
ros2 control list_controllers --controller-manager /arm_a/controller_manager
ros2 control list_controllers --controller-manager /arm_b/controller_manager
```

State and command topics resolve under each namespace (for example `/arm_a/joint_states` and `/arm_b/joint_states`), so the robots stay isolated.

## Troubleshooting

If `update_rate` in `ur10_controllers.yaml` is greater than the physics step rate, the Controller Manager clamps it to the physics rate and logs a one-time warning; the controllers keep running at the clamped rate. To run faster, raise the physics step rate so that `update_rate` is at most the physics step rate.

Pressing **Stop** tears down the in-process CM, so `ros2 control list_controllers` returns an error or empty list while the timeline is stopped. Pressing **Play** recreates the CM from scratch; re-run the launch from Terminal 2 to bring the controllers back. This is expected across Play and Stop cycles, not a crash.

If a setup error appears once and then nothing happens on later ticks, the node has latched the failure for this run. Fix the YAML or the USD, then press **Stop** and **Play** to retry.

If `ros2 launch isaac_ros2_control_demo ur10_in_process.launch.py` fails with package or controller plugin errors, confirm the apt packages from the prerequisites are installed:

```bash
sudo apt install ros-$ROS_DISTRO-ros2-controllers ros-$ROS_DISTRO-ur-moveit-config
```

If your RViz window shows a black screen where the robot should be, update your mesa driver:

```bash
sudo apt update
sudo apt install -y software-properties-common
sudo add-apt-repository ppa:kisak/kisak-mesa
sudo apt install -y mesa-utils
sudo apt -y upgrade
```

## Summary

You drove a UR10 in NVIDIA Isaac Sim with MoveIt 2 through a `ros2_control` Controller Manager hosted inside the simulation, commanded the arm directly, and saw how the extension maps a robot’s USD drives to `ros2_control` interfaces so you can use it with your own robots and sensors.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Generic Server and Client](ROS_2.md), to create generic ROS 2 service servers and clients.

### Further Learning

- Compare this with the topic-based approach in [MoveIt 2](ROS_2.md), which drives MoveIt 2 over the ROS 2 bridge instead of an in-process Controller Manager.
- Learn more about [ros2_control](https://control.ros.org/).
- Learn more about [MoveIt 2](https://moveit.picknik.ai/).
- Browse the upstream [ros2_controllers](https://github.com/ros-controls/ros2_controllers) plugin set.

---

<!-- page: ros2_tutorials/bridge_configuration/index | Bridge Configuration -->

# Bridge Configuration

---

<!-- page: ros2_tutorials/bridge_configuration/tutorial_ros2_python | ROS 2 Bridge in Standalone Workflow -->

# ROS 2 Bridge in Standalone Workflow

## Learning Objectives

- Run standalone ROS 2 Python examples
- Manually step ROS 2 components

Verify or choose your configuration in the **Standalone Environment** banner at the top of this page to see the launch commands for your setup. Your selection drives the platform-specific commands throughout the rest of this page.

### Standalone Environment

Platform:

## Getting Started

**Prerequisite**

- Completed [Development Methods](Workflows.md) and [Hello World](Python_Scripting_and_Tutorials.md) to understand the two workflows (Standalone and Extension).

The `python.sh` launcher automatically configures the bundled ROS 2 environment when `ROS_DISTRO` is not set. It selects ROS 2 Jazzy on Ubuntu releases before 26.04 and ROS 2 Lyrical on Ubuntu 26.04 or newer and other Linux releases, so you do not need to set `ROS_DISTRO`, `RMW_IMPLEMENTATION`, or `LD_LIBRARY_PATH` before running the examples on this page.

If you run RViz2 or Nav2 from the Lyrical Pixi workspace, those nodes use Zenoh. Start the router with `pixi run zenoh` and leave it running. Then select the same distribution and middleware in the simulator terminal before you run `python.sh`:

```bash
export ROS_DISTRO=lyrical
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
```

See [Zenoh](Installation.md) for the other Zenoh workflows.

If you use a system ROS installation or a workspace with custom ROS interfaces, source that environment before running `python.sh`. The launcher preserves an existing ROS environment. For manual overrides, including `ROS_DISTRO`, `RMW_IMPLEMENTATION`, and `LD_LIBRARY_PATH`, see [Launch the simulator](Installation.md).

To disable automatic ROS configuration, pass `--no-ros-env` before the standalone script path. The launcher removes the option before starting Python:

```bash
./python.sh --no-ros-env <path/to/standalone/script.py>
```

Run Windows standalone ROS 2 examples from the Isaac Sim package directory with the bundled `python.bat` launcher. For bundled Jazzy, start in a clean terminal outside Pixi with `ROS_DISTRO` unset.

For Lyrical, custom packages, or external nodes in WSL2, follow the [standalone setup for your ROS distribution](Installation.md).

For how the Windows launcher handles `--no-ros-env`, see [Python Environment](Python_Scripting_and_Tutorials.md).

**Note**

In Windows 11, depending on your machine’s configuration, RViz2 might not open properly.

## Manually Stepping ROS 2 Components

Standalone scripting is typically ideal for manual control of the simulation steps. An *OnImpulseEvent* OmniGraph node can be connected to any ROS 2 OmniGraph node so that the frequency of the publishers and subscribers can be carefully controlled.

An example of how a new action graph with a *ROS2 Publish Clock* node can be setup to be precisely controlled with a ROS 2 Domain ID of 1:

```python
import omni.graph.core as og

# Create a new graph with the path /ActionGraph
og.Controller.edit(
    {"graph_path": "/ActionGraph", "evaluator_name": "execution"},
    {
        og.Controller.Keys.CREATE_NODES: [
            ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("Context", "isaacsim.ros2.bridge.ROS2Context"),
            ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
            ("OnImpulseEvent", "omni.graph.action.OnImpulseEvent"),
        ],
        og.Controller.Keys.CONNECT: [
            # Connecting execution of OnImpulseEvent node to PublishClock so it will only publish when an impulse event is triggered
            ("OnImpulseEvent.outputs:execOut", "PublishClock.inputs:execIn"),
            # Connecting simulationTime data of ReadSimTime to the clock publisher node
            ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
            # Connecting the ROS2 Context to the clock publisher node so it will run under the specified ROS2 Domain ID
            ("Context.outputs:context", "PublishClock.inputs:context"),
        ],
        og.Controller.Keys.SET_VALUES: [
            # Assigning topic name to clock publisher
            ("PublishClock.inputs:topicName", "/clock"),
            # Assigning a Domain ID of 1 to Context node
            ("Context.inputs:domain_id", 1),
            # Disable useDomainIDEnvVar to ensure we use the above set Domain ID
            ("Context.inputs:useDomainIDEnvVar", False),
        ],
    },
)
```

On any frame, run the following to set an impulse event, which will tick the clock publisher once:

```python
og.Controller.set(og.Controller.attribute("/ActionGraph/OnImpulseEvent.state:enableImpulse"), True)
```

**Note**

Due to the explicit control of rendering and physics simulation steps in standalone scripting, the time it takes to complete each step will depend on the computation load and will likely not match real time. This might cause a discrepancy in observed speed of action when running the same application using standalone scripting versus using the GUI. When that occurs, use the simulation clock as reference.

## Examples

A few of the tutorial examples were transformed into standalone Python examples. Here are the instructions for running them.

### ROS 2 Clock

This sample demonstrates how to create an action graph with ROS 2 component nodes and then tick them at different rates.

The sample can be executed by running the following:

```bash
./python.sh standalone_examples/api/isaacsim.ros2.bridge/clock.py
```

```winbatch
python.bat standalone_examples\api\isaacsim.ros2.bridge\clock.py
```

Echo the following topics to observe messages being published:

```bash
ros2 topic echo /sim_time
ros2 topic echo /manual_time
```

To create and set up a ROS 2 Clock publisher using the Isaac Sim UI, refer to the [ROS 2 Clock](ROS_2.md) tutorial.

### ROS 2 Camera

The following two samples demonstrate how to create an action graph with ROS 2 Camera Helper and Camera Info Helper OmniGraph nodes, which are used to setup ROS 2 RGB image, depth image, and camera info publishers. Both samples accomplish the same outcome of publishing ROS 2 image data at different rates but use different solutions.

- On each frame:

  - Camera Info is published

- Every 5 frames:

  - RGB image is published

- Every 60 frames:

  - Depth image is published

#### Periodic Image Publishing

The execution rate (every N frames) for each of the ROS 2 image and camera info publishers are set by modifying their respective Isaac Simulation Gate OmniGraph nodes in the SDGPipeline graph. By setting the execution rate, an image publisher will automatically be ticked every N rendered frames.

The sample can be executed by running the following:

```bash
./python.sh standalone_examples/api/isaacsim.ros2.bridge/camera_periodic.py
```

```winbatch
python.bat standalone_examples\api\isaacsim.ros2.bridge\camera_periodic.py
```

To exit the sample, you can terminate the process using `CTRL-C` from the terminal.

#### Manual Image Publishing

The ROS 2 image and camera info publishers are manually controlled by injecting Branch OmniGraph nodes between each publisher node and their respective Isaac Simulation Gate OmniGraph node. The Branch nodes act like a custom gate and can be enabled or disabled at any time. Whenever a Branch node is enabled, the connected ROS 2 publisher node will be ticked.

The sample can be executed by running the following:

```bash
./python.sh standalone_examples/api/isaacsim.ros2.bridge/camera_manual.py
```

```winbatch
python.bat standalone_examples\api\isaacsim.ros2.bridge\camera_manual.py
```

To exit the sample, you can terminate the process using `CTRL-C` from the terminal.

#### Visualizing Results

To visualize the result of either sample in RViz2, in a new ROS 2-sourced terminal navigate to the Isaac Sim package directory and run the following command:

```bash
rviz2 -d <ros2_ws>/src/isaac_tutorials/rviz2/camera_manual.rviz
```

**Note**

Due to an issue with RViz2, black frames might appear for depth image displays. On Linux, you can verify that Isaac Sim is correctly publishing depth images by running `ros2 run rqt_image_view rqt_image_view` and setting the topic to `/depth`. `rqt_image_view` is not supported on Windows.

#### Asynchronous Image Publishing with rclpy

This sample publishes camera images over ROS 2 directly from `rclpy`, without an OmniGraph action graph. It builds a small self-contained scene, copies each rendered frame from GPU memory into a reused `sensor_msgs/Image`, and publishes it from a background thread so the copy and the publish never block the simulation loop. Use it when you want full Python control over how and when images are published.

The sample can be executed by running the following:

```bash
./python.sh standalone_examples/api/isaacsim.ros2.bridge/camera_rclpy_async.py
```

```winbatch
python.bat standalone_examples\api\isaacsim.ros2.bridge\camera_rclpy_async.py
```

To verify the achieved publishing rate, in a new ROS 2-sourced terminal run `ros2 topic hz /rgb`. You can also use [Greenwave Monitor](https://github.com/NVIDIA-ISAAC-ROS/greenwave_monitor) from the Isaac Sim ROS Workspaces to check the same wall-time arrival rate from a ROS 2 node:

```console
ros2 run greenwave_monitor greenwave_monitor --ros-args -p "gw_monitored_topics:=[/rgb]" -p gw_time_check_preset:=nodetime_only
```

To exit the sample, you can terminate the process using `CTRL-C` from the terminal.

### Dingo-D Stereo

This sample opens the Clearpath Dingo-D (DD100) warehouse scenario and turns the robot in place with `rclpy`. The ZED X stereo camera graph of the robot is enabled by default.

- On each frame:
  - The ROS 2 clock is published
  - A ROS 2 LaserScan message originating from an RTX Lidar is published
  - Odometry (`platform/odom`) is published
  - The Twist subscriber is spun
  - TF messages are published
  - Left and right cameras (`sensors/camera_0/left/image_rect_color` and `sensors/camera_0/right/image_rect_color`) are published with their camera info
  - `sensors/camera_0/color/image` and `sensors/camera_0/depth/image` are published

- Every Two Frames:

  - The `cmd_vel` Twist command message is published

The sample can be executed by running the following:

```bash
./python.sh standalone_examples/api/isaacsim.ros2.bridge/dd100_stereo.py
```

```winbatch
python.bat standalone_examples\api\isaacsim.ros2.bridge\dd100_stereo.py
```

To exit the sample, you can terminate the process using `CTRL-C` from the terminal.

To visualize the result:

In a new terminal, run the following command to load RViz2:

```bash
rviz2 -d <ros2_ws>/src/isaac_tutorials/rviz2/dd100_stereo.rviz
```

Make sure `Right Camera - RGB` and `Left Camera - RGB` within the `Displays` are enabled to visualize RGB images. Enable **Color** and **Depth** as needed.

**Note**

If some of the images don’t show up on RViz2, press `Stop` and `Play` in the simulator for the images to show up.

### Multiple Robot ROS 2 Navigation

This sample shows how to run an existing USD stage.

To visualize the output refer to the [interactive version of the sample](ROS_2.md):

- On each frame:
  - The ROS 2 clock component is published
  - ROS 2 LaserScan messages originating from RTX Lidars are published
  - Odometry is published
  - The Twist subscriber is spun
  - TF messages are published

The sample can be executed with both the hospital and office environments. Run either of the following commands to run the sample with the specified environment:

**Hospital Environment**

```bash
./python.sh standalone_examples/api/isaacsim.ros2.bridge/dd100_navigation.py --environment hospital
```

```winbatch
python.bat standalone_examples\api\isaacsim.ros2.bridge\dd100_navigation.py --environment hospital
```

**Office Environment**

```bash
./python.sh standalone_examples/api/isaacsim.ros2.bridge/dd100_navigation.py --environment office
```

```winbatch
python.bat standalone_examples\api\isaacsim.ros2.bridge\dd100_navigation.py --environment office
```

To exit the sample, you can terminate the process using `CTRL-C` from the terminal.

**Note**

If you encounter any issues, refer to [Troubleshooting](ROS_2.md).

### MoveIt2

This sample shows how to add multiple USD stages. It also demonstrates how to manually create an action graph with ROS 2 component nodes and automatically tick them.

To visualize the output refer to the [interactive version of the sample](ROS_2.md):

- On each frame:
  - The ROS 2 clock is published
  - Joint State messages are published
  - Joint State subscriber is spun
  - TF messages are published

The sample can be executed by running the following:

```bash
./python.sh standalone_examples/api/isaacsim.ros2.bridge/moveit.py
```

```winbatch
python.bat standalone_examples\api\isaacsim.ros2.bridge\moveit.py
```

To exit the sample you can terminate using the terminal with `CTRL-C`

### Receiving ROS 2 Messages

This is a basic subscriber example where upon receiving an empty ROS 2 message, a cube in the scene teleports to a random location. This one is running with rendering enabled, you can verify that you observe the scene and the cube moving. To run this example:

```bash
./python.sh standalone_examples/api/isaacsim.ros2.bridge/subscriber.py
```

```winbatch
python.bat standalone_examples\api\isaacsim.ros2.bridge\subscriber.py
```

To exit the sample, you can terminate the process using `CTRL-C` from the terminal.

After the scene with cube is loaded, you can publish the empty message manually from another terminal. Use the rate of 1Hz.

```bash
ros2 topic pub -r 1 /move_cube std_msgs/msg/Empty
```

## Summary

In this tutorial you learned how to manually step ROS 2 components and run standalone ROS 2 Python examples.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Launch](ROS_2.md), to launch Isaac Sim from a ROS 2 launch file.

---

<!-- page: ros2_tutorials/bridge_configuration/tutorial_ros2_launch | ROS 2 Launch -->

# ROS 2 Launch

**Note**

ROS 2 Launch with Isaac Sim supports Linux and Pixi-based installations on Windows. The `isaacsim_bringup` package is not supported in WSL2.

### ROS 2 Commands

Platform:

Ros Distro:

Windows commands use the built Pixi workspace. Linux Lyrical commands also use Pixi.

## Learning Objectives

In this tutorial, we are demonstrating running NVIDIA Isaac Sim from a ROS 2 launch file.

**Prerequisite**

- Completed [ROS 2 Navigation](ROS_2.md) for ROS 2 Nav2 with a single robot. So that

  - ROS 2 and Nav2 are installed.
  - ROS 2 bridge is enabled.

- Build the Isaac Sim ROS workspace that contains `isaacsim_clearpath_nav2`, `isaac_ros_navigation_goal`, and `isaacsim_bringup`. Use `jazzy_ws` for Jazzy and `lyrical_ws` for Lyrical. Follow [Build the ROS workspace](Installation.md).

## Launching Isaac Sim with ROS 2

The `isaacsim_bringup` package contains scripts and a ROS 2 launch file to launch Isaac Sim.

The launch file called `run_isaacsim.launch.xml` is included in the *launch* folder of the `isaacsim_bringup` package.

The launch parameters are defined below:

- **version**: Set this to 6.3.0 to launch Isaac Sim from the default installation directory for this release. The launch file ignores this parameter when you set `install_path` or the `isaac_sim_package_path` environment variable.
- **install_path**: If Isaac Sim is installed in a non-default location, provide a specific path to Isaac Sim installation root folder. (If defined, “version” parameter will be ignored). [**default_value** = “”]
- **use_internal_libs**: Set to true if you wish to use internal ROS libraries shipped with Isaac Sim. [**default_value** = “false”]
- **dds_type**: Set to “fastdds”, “cyclonedds”, or “zenoh” to run Isaac Sim with a specific DDS type. Leave empty to keep the surrounding `RMW_IMPLEMENTATION`. Pixi removes its `RMW_IMPLEMENTATION` before it starts Isaac Sim, so set `zenoh` explicitly with Pixi. [**default_value** = “”]
- **gui**: Provide the path to a USD file to open it when starting Isaac Sim in standard gui mode. If left empty, Isaac Sim will open an empty stage in standard gui mode. [**default_value** = “”]
- **standalone**: Provide the path to the Python file to open it and start Isaac Sim in standalone workflow. If left empty, Isaac Sim will open an empty stage in standard Gui mode. [**default_value** = “”]
- **python_script**: Provide the path to a Python script to run inside Isaac Sim after the app starts. Use this for trusted local snippets that expect Isaac Sim to already be running. This parameter is ignored when `standalone` is set. [**default_value** = “”]
- **play_sim_on_start**: If enabled, Isaac Sim will start playing the scene after it is loaded. (Only applicable when in standard gui mode). [**default_value** = “false”]
- **ros_distro**: Select Jazzy or Lyrical. [**default_value** = “jazzy” in the Jazzy workspace, “lyrical” in the Lyrical workspace]
- **ros_installation_path**: Comma-separated list of ROS installation paths. If ROS is installed in a non-default location (as in not under /opt/ros/), provide the path to your main setup.bash file for your ROS install. (/path/to/custom/ros/install/setup.bash). Similarly add the path to your local_setup.bash file for your workspace installation. (/path/to/custom_ros_workspace/install/local_setup.bash). [**default_value** = “”]
- **headless**: Set to “webrtc” to run Isaac Sim in headless mode with [WebRTC](Installation.md). If left empty, Isaac Sim will run in the standard gui mode. This parameter can be overridden by “standalone” parameter. [**default_value** = “”]
- **custom_args**: Pass arguments to the Isaac Sim launcher for your platform. [**default_value** = “”]
- **exclude_install_path**: Comma-separated list of installation paths to exclude from LD_LIBRARY_PATH, PYTHONPATH, and PATH environment variables. (/path/to/custom_ros_workspace/install/). [**default_value** = “”]

Now we will go through the main examples for running Isaac Sim from ROS 2 launch. Make sure to quit the launch process before the next example.

Build the workspace and start the Zenoh router as described in [Build with Pixi (Nav2 and Clearpath tutorials)](Installation.md). Run the commands below from `~/IsaacSim-ros_workspaces/lyrical_ws` in a clean terminal without another ROS environment sourced. `pixi run` activates the ROS environment and the built workspace for each command. Pass `dds_type:=zenoh` in every Pixi simulator launch.

Build the workspace and start the Zenoh router as described in [ROS 2 installation](Installation.md). Run the commands below from that workspace directory. Pass `dds_type:=zenoh` in every simulator launch.

For Lyrical, use an **x64 Native Tools Command Prompt for Visual Studio 2022**.

1. To launch Isaac Sim in default configuration run the command below.

   ```bash
   ros2 launch isaacsim_bringup run_isaacsim.launch.xml
   ```

   ```bash
   pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh
   ```

   ```winbatch
   pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh
   ```

2. To use custom ROS packages in Isaac Sim, build them for Python 3.12 and launch from the environment that contains them.

   Launch from the terminal where you source the matching ROS installation and workspace:

   ```bash
   source /opt/ros/jazzy/setup.bash
   source ~/IsaacSim-ros_workspaces/jazzy_ws/install/local_setup.bash
   ros2 launch isaacsim_bringup run_isaacsim.launch.xml
   ```

   Add the packages to `lyrical_ws/src`, rebuild, and launch. Add any new dependencies first, as described in [Build the ROS workspace](Installation.md):

   ```bash
   pixi run build
   pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh
   ```

   As an alternative to Pixi, build your custom packages with the Docker workflow in [Choose a Lyrical workflow on Linux](Installation.md). In a fresh host terminal outside Pixi, source the resulting Python 3.12 underlay’s `setup.bash`, then the workspace overlay’s `local_setup.bash`. Launch from that terminal:

   ```bash
   ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=fastdds
   ```

   Add the packages to the `src` directory of your workspace, rebuild, and launch. Add any new dependencies first, as described in [ROS 2 installation](Installation.md):

   ```winbatch
   pixi run build
   pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh
   ```

3. Open the DD100 launch scene and start the simulation. The scene references the DD100 ROS asset and publishes `/clock`.

   ```bash
   ros2 launch isaacsim_bringup run_isaacsim.launch.xml gui:=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/ROS2/Scenario/dd100_ros_launch.usda play_sim_on_start:=true
   ```

   ```bash
   pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh gui:=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/ROS2/Scenario/dd100_ros_launch.usda play_sim_on_start:=true
   ```

   ```winbatch
   pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh gui:=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/ROS2/Scenario/dd100_ros_launch.usda play_sim_on_start:=true
   ```

4. Now let’s launch Isaac Sim with [standalone workflow](ROS_2.md). Run the command below.

   ```bash
   ros2 launch isaacsim_bringup run_isaacsim.launch.xml standalone:=$HOME/isaacsim/standalone_examples/api/isaacsim.ros2.bridge/moveit.py
   ```

   ```bash
   pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh standalone:=$HOME/isaacsim/standalone_examples/api/isaacsim.ros2.bridge/moveit.py
   ```

   ```winbatch
   pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh standalone:=C:\isaacsim\standalone_examples\api\isaacsim.ros2.bridge\moveit.py
   ```

## Running Python Snippets from ROS 2 Launch

Use `python_script` for trusted local Python snippets that run inside a standard Isaac Sim GUI session after the app starts. The snippet is injected into that running session, so it should not create its own `SimulationApp` or manage the app lifecycle. Use the `standalone` workflow shown above for full Isaac Sim scripts that create `SimulationApp` and directly control the simulation loop, stepping, and shutdown. Set `isaac_sim_package_path` to the Isaac Sim installation root before running these examples, and replace the `PATH_TO_*` values with your USD files or local Python scripts of your choosing.

```bash
export isaac_sim_package_path=$HOME/isaacsim
```

```bash
# Empty stage plus startup snippet.
ros2 launch isaacsim_bringup run_isaacsim.launch.xml \
  install_path:="$isaac_sim_package_path" \
  python_script:="$PATH_TO_SNIPPET"

# Open a USD stage first, then run the snippet.
ros2 launch isaacsim_bringup run_isaacsim.launch.xml \
  install_path:="$isaac_sim_package_path" \
  gui:="$PATH_TO_WORLD_USD" \
  python_script:="$PATH_TO_SNIPPET"
```

```bash
export isaac_sim_package_path=$HOME/isaacsim
```

```bash
# Empty stage plus startup snippet.
pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh \
  install_path:="$isaac_sim_package_path" \
  python_script:="$PATH_TO_SNIPPET"

# Open a USD stage first, then run the snippet.
pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh \
  install_path:="$isaac_sim_package_path" \
  gui:="$PATH_TO_WORLD_USD" \
  python_script:="$PATH_TO_SNIPPET"
```

```winbatch
set "isaac_sim_package_path=C:\isaacsim"

rem Empty stage plus startup snippet.
pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh ^
  install_path:="%isaac_sim_package_path%" python_script:="%PATH_TO_SNIPPET%"

rem Open a USD stage first, then run the snippet.
pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh ^
  install_path:="%isaac_sim_package_path%" gui:="%PATH_TO_WORLD_USD%" ^
  python_script:="%PATH_TO_SNIPPET%"
```

For a quick test, use the sample script installed by `isaacsim_bringup`. The sample adds a cube, lights, and a camera to the open stage.

```bash
ros2 launch isaacsim_bringup run_isaacsim.launch.xml \
  install_path:="$isaac_sim_package_path" \
  python_script:="$(ros2 pkg prefix --share isaacsim_bringup)/scripts/add_cube_and_lights.py"
```

```bash
pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh \
  install_path:="$isaac_sim_package_path" \
  python_script:="$(pixi run ros2 pkg prefix --share isaacsim_bringup)/scripts/add_cube_and_lights.py"
```

```winbatch
for /f "delims=" %P in ('pixi run ros2 pkg prefix --share isaacsim_bringup') do set "BRINGUP_SHARE=%P"
pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh ^
  install_path:="%isaac_sim_package_path%" ^
  python_script:="%BRINGUP_SHARE%/scripts/add_cube_and_lights.py"
```

## Launch Isaac Sim with Nav2

The Isaac Sim launch file can be included in other launch files to incorporate launching Isaac Sim from other ROS 2 workflows.

Here we will demonstrate launching Isaac Sim with the [Nav2 example](ROS_2.md) and the [isaac_ros_navigation_goal ROS 2 package](ROS_2.md).

The example launch file can be found in the `isaacsim_clearpath_nav2` package in `isaacsim_clearpath_nav2/launch/dd100_navigation_isaacsim.launch.xml`.

In this scenario, the launch file starts Isaac Sim, Nav2, RViz2, and the navigation goal node in sequence. Nav2 starts after the stage loads and simulation starts playing. The navigation goal node waits for the Nav2 action server and an `initialpose` subscriber before publishing the initial pose and sending goals.

1. Run the integrated launch file. It opens the DD100 warehouse navigation scene by default. Pass `gui:=<path>` to open another scene.

   ```bash
   ros2 launch isaacsim_clearpath_nav2 dd100_navigation_isaacsim.launch.xml
   ```

   ```bash
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation_isaacsim.launch.xml dds_type:=zenoh
   ```

   ```winbatch
   pixi run ros2 launch isaacsim_clearpath_nav2 dd100_navigation_isaacsim.launch.xml dds_type:=zenoh
   ```

   Wait a moment for the scene to load. After the warehouse navigation scene is automatically loaded in Isaac Sim, RViz2 will automatically begin displaying the robot’s sensor data and automatic goals will be generated for the robot to navigate towards.

   If Nav2 does not become ready within the configured timeout, the navigation goal node logs an error and exits instead of sending goals prematurely.

You can run the same workflow using the iw_hub robot navigation scene and the `iw_hub_navigation` package. Run the integrated launch file using the following command:

```bash
ros2 launch iw_hub_navigation iw_hub_navigation_isaacsim.launch.xml
```

The integrated launch file has no `dds_type` argument. With Pixi, start Isaac Sim first, then start Nav2 in another terminal in the same workspace. Keep the Zenoh router running.

```bash
pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh \
    gui:="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/ROS2/Scenario/iw_hub_warehouse_navigation.usd" \
    play_sim_on_start:=true
```

After the scene starts playing, open another terminal and run:

```bash
pixi run ros2 launch iw_hub_navigation iw_hub_navigation.launch.xml
```

Then send goals as described in [Nav2 with iw.hub in Warehouse](ROS_2.md).

The integrated launch file has no `dds_type` argument. With Pixi, start Isaac Sim first, then start Nav2 in another terminal in the same workspace. Keep the Zenoh router running.

```winbatch
pixi run ros2 launch isaacsim_bringup run_isaacsim.launch.xml dds_type:=zenoh ^
    gui:="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/ROS2/Scenario/iw_hub_warehouse_navigation.usd" ^
    play_sim_on_start:=true
```

After the scene starts playing, open another Command Prompt in the same workspace and run:

```winbatch
pixi run ros2 launch iw_hub_navigation iw_hub_navigation.launch.xml
```

Then send goals as described in [Nav2 with iw.hub in Warehouse](ROS_2.md).

## Summary

In this tutorial, we covered

1. Launching Isaac Sim from a ROS 2 launch file.
2. Running an integrated launch file with Isaac Sim Nav2 stack, and `isaac_ros_navigation_goal` package.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Simulation Control](ROS_2.md), to control simulation state through ROS 2 services and actions.

---

<!-- page: ros2_tutorials/bridge_configuration/tutorial_ros2_simulation_control | ROS 2 Simulation Control -->

# ROS 2 Simulation Control

## Learning Objectives

In this page, you will learn how to:

- Understand the ROS 2 Simulation Control extension for Isaac Sim
- Control Isaac Sim simulations using ROS 2 services and actions
- Manipulate simulation entities and worlds using ROS 2 interfaces
- Step through simulations programmatically

## Getting Started

**Prerequisite**

- Complete [ROS 2 installation](Installation.md).

- If using multiple systems, set the `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable as per instructions in [ROS 2 installation](Installation.md) before launching Isaac Sim, as well as any terminal where ROS messages will be sent or received, and ROS 2 Extension is enabled.

- Isaac Sim 5.0 or later

- ROS 2 Jazzy or Lyrical

- Set up `simulation_interfaces` in the external-node environment.

  **Ubuntu with Jazzy**

  ```bash
  sudo apt install ros-jazzy-simulation-interfaces
  ```

  **Linux with Lyrical Pixi**

  The Lyrical Pixi workspace includes `simulation_interfaces` version 2.1.0. Follow [Build with Pixi (Nav2 and Clearpath tutorials)](Installation.md) to build the workspace.

  **Windows with Pixi**

  The Jazzy and Lyrical Pixi workspaces include `simulation_interfaces`. Lyrical includes version 2.1.0. See [Build the ROS workspace](Installation.md) to build the workspace.

  For reference, see the source code for the Simulation Interfaces package [here](https://github.com/ros-simulation/simulation_interfaces).

**Note**

This extension targets `simulation_interfaces` 1.5.0 or newer. If a service or `SimulatorFeatures` constant is missing from the installed package, the corresponding service skips registration and the feature is omitted from the `GetSimulatorFeatures` response — startup will log a warning naming the unavailable type.

## Overview

The ROS 2 Simulation Control extension uses the ROS 2 Simulation Interfaces to control Isaac Sim functions. This extension is designed to be scalable, allowing multiple services and actions to run simultaneously with little performance overhead.

The extension provides comprehensive control over Isaac Sim through ROS 2 services and actions, including:

- **Simulation State Control**: Play, pause, stop, and step through simulations
- **Entity Management**: Spawn, delete, and manipulate simulation entities (prims)
- **World Management**: Load, unload, and query simulation worlds (USD files)
- **State Querying**: Get information about entities, simulation state, and available resources

This allows you to control Isaac Sim programmatically or through the ROS 2 command line interface using the [Simulation Interfaces](https://github.com/ros-simulation/simulation_interfaces) package to enable workflows like automated testing. This page lists and provides example commands for all of the services and actions from Simulation Interfaces supported by Isaac Sim.

### Enabling the Extension

For Pixi workflows, start the Zenoh router with `pixi run zenoh` in a separate terminal and leave it running. Enter `pixi shell` from the same workspace in the simulator and external-node terminals. Run the simulator commands below from your simulator installation directory. See [Build with Pixi (Nav2 and Clearpath tutorials)](Installation.md) (Linux) or [ROS 2 installation](Installation.md) (Windows).

#### Enable Automatically

1. Open Isaac Sim from the terminal with the following command:

   **Linux**

   ```bash
   ./isaac-sim.sh --/isaac/startup/ros_sim_control_extension=True
   ```

   **Windows**

   ```winbatch
   isaac-sim.bat --/isaac/startup/ros_sim_control_extension=True
   ```

#### Enable Manually

1. Open Isaac Sim
2. Enable the extension from the Extension Manager: `isaacsim.ros2.sim_control`

## Available Services and Actions

The extension provides the following ROS 2 services:

- `/get_simulator_features`: Lists the supported features in this Isaac Sim implementation
- `/set_simulation_state`: Set simulation to specific state (stopped/playing/paused/quitting)
- `/get_simulation_state`: Get current simulation state
- `/get_entities`: Get list of all entities (prims) in the simulation
- `/get_entity_info`: Get detailed information about a specific entity (currently returns OBJECT category type)
- `/get_entity_state`: Get the pose, twist, and acceleration of a specific entity
- `/get_entities_states`: Get the states (pose, twist, acceleration) of multiple entities with filtering
- `/delete_entity`: Delete a specific entity (prim) from the simulation
- `/spawn_entity`: Spawn a new entity into the simulation at a specified location (deprecated — use `/spawn_entities` instead)
- `/reset_simulation`: Reset the simulation environment to its initial state
- `/set_entity_state`: Sets the state (pose, twist) of a specific entity in the simulation
- `/step_simulation`: Step the simulation forward by a specific number of frames
- `/load_world`: Load a world or environment file into the simulation
- `/unload_world`: Unload the current world and create an empty stage
- `/get_current_world`: Get information about the currently loaded world
- `/get_available_worlds`: Get a list of available world files that can be loaded
- `/spawn_entities`: Batch spawn multiple entities in a single request (requires `simulation_interfaces` >= 1.5.0 on Jazzy; the Lyrical Pixi workspace includes 2.1.0)
- `/get_entity_bounds`: Get the world-space axis-aligned bounding box of an entity
- `/get_spawnables`: Discover available USD assets that can be spawned

And the following ROS 2 actions:

- `/simulate_steps`: Action for stepping the simulation with progress feedback

## Using the ROS 2 Simulation Control Services

Run the service and action commands in your external-node terminal. In a Pixi workspace, run `pixi shell` first.

### GetSimulatorFeatures Service

The GetSimulatorFeatures service lists the subset of services and actions supported by Isaac Sim from simulation_interfaces.

```bash
ros2 service call /get_simulator_features simulation_interfaces/srv/GetSimulatorFeatures
```

**Notes:**

- Returns a list of supported features (for example, SPAWNING, DELETING, ENTITY_STATE_GETTING)
- Reports USD file format support using the spawn_formats field
- Provides custom_info with details about the implementation
- See the [full list of simulator features](https://github.com/ros-simulation/simulation_interfaces/blob/main/msg/SimulatorFeatures.msg)

### SetSimulationState Service

The SetSimulationState service updates the global state of the simulation (stopped/playing/paused/quitting) corresponding to enums defined in SimulationState.msg (STATE_STOPPED, STATE_PLAYING, STATE_PAUSED, STATE_QUITTING).

1. To set simulation state to playing:

   ```console
   ros2 service call /set_simulation_state simulation_interfaces/srv/SetSimulationState "{state: {state: 1}}"
   ```

2. To set simulation state to paused:

   ```console
   ros2 service call /set_simulation_state simulation_interfaces/srv/SetSimulationState "{state: {state: 2}}"
   ```

3. To set simulation state to stopped:

   ```console
   ros2 service call /set_simulation_state simulation_interfaces/srv/SetSimulationState "{state: {state: 0}}"
   ```

4. To quit the simulator:

   ```console
   ros2 service call /set_simulation_state simulation_interfaces/srv/SetSimulationState "{state: {state: 3}}"
   ```

**Notes:**

- State 0 (Stopped) is equivalent to pausing and resetting the simulation
- State 1 (Playing) starts the simulation timeline
- State 2 (Paused) pauses the simulation at the current time
- State 3 (Quitting) shuts down Isaac Sim

### GetSimulationState Service

The GetSimulationState service retrieves the current state of the entire simulation (stopped/playing/paused/quitting) corresponding to enums defined in SimulationState.msg (STATE_STOPPED, STATE_PLAYING, STATE_PAUSED, STATE_QUITTING).

```bash
ros2 service call /get_simulation_state simulation_interfaces/srv/GetSimulationState
```

**Notes:**

- Returns state 0 for stopped, 1 for playing, 2 for paused
- Used to query the simulation state before performing operations like stepping

### GetEntities Service

The GetEntities service retrieves a list of all entities present in the simulation with optional filtering (using regex pattern).

1. Get all entities in the simulation:

   ```bash
   ros2 service call /get_entities simulation_interfaces/srv/GetEntities "{filters: {filter: ''}}"
   ```

2. Get entities with full paths or partial paths. In this case filter for prims containing ‘camera’ in the path:

   ```bash
   ros2 service call /get_entities simulation_interfaces/srv/GetEntities "{filters: {filter: 'camera'}}"
   ```

3. Get entities with paths starting with ‘/World’:

   ```bash
   ros2 service call /get_entities simulation_interfaces/srv/GetEntities "{filters: {filter: '^/World'}}"
   ```

4. Get entities with paths ending with ‘mesh’:

   ```bash
   ros2 service call /get_entities simulation_interfaces/srv/GetEntities "{filters: {filter: 'mesh$'}}"
   ```

**Notes:**

- The filter parameter accepts POSIX Extended regular expressions for matching entity names (prim paths)
- Isaac Sim uses the full USD prim paths as entity names

### GetEntityInfo Service

The GetEntityInfo service provides detailed information about a specific entity, such as its type and properties.

```bash
ros2 service call /get_entity_info simulation_interfaces/srv/GetEntityInfo "{entity: '/World/robot'}"
```

**Notes:**

- Returns `RESULT_OK` with EntityInfo if the entity exists
- Returns `RESULT_OPERATION_FAILED` if the entity doesn’t exist
- The EntityInfo contains: * category: Currently always set to OBJECT (EntityCategory.OBJECT) * description: Empty string (reserved for future use) * tags: Empty array (reserved for future use)

### GetEntityState Service

The GetEntityState service gets the pose, twist, acceleration of a specific entity relative to a given reference frame. Currently only world frames are supported.

```bash
ros2 service call /get_entity_state simulation_interfaces/srv/GetEntityState "{entity: '/World/robot'}"
```

**Notes:**

- For entities with RigidBodyAPI, both pose and velocities will be returned
- For entities without RigidBodyAPI, only pose will be returned with zero velocities
- Acceleration values are always reported as zero (not provided by the current API)
- Returns `RESULT_OK` if successfully retrieved entity state
- Returns `RESULT_NOT_FOUND` if entity does not exist
- Returns `RESULT_OPERATION_FAILED` if error retrieving entity state

### GetEntitiesStates Service

The GetEntitiesStates service fetches the states (pose, twist, acceleration) in the world frame of multiple entities in the simulation.

1. Get states for all entities in the simulation:

   ```bash
   ros2 service call /get_entities_states simulation_interfaces/srv/GetEntitiesStates "{filters: {filter: ''}}"
   ```

2. Get states for entities containing ‘robot’ in their path:

   ```bash
   ros2 service call /get_entities_states simulation_interfaces/srv/GetEntitiesStates "{filters: {filter: 'robot'}}"
   ```

3. Get states for entities with paths starting with ‘/World’:

   ```bash
   ros2 service call /get_entities_states simulation_interfaces/srv/GetEntitiesStates "{filters: {filter: '^/World'}}"
   ```

**Notes:**

- Combines functionality from GetEntities and GetEntityState services
- Filters entities first using regex pattern matching
- Retrieves state for each filtered entity
- Returns list of entity paths and corresponding states
- For entities with RigidBodyAPI, both pose and velocities will be returned
- For entities without RigidBodyAPI, only pose will be returned with zero velocities
- Acceleration values are always reported as zero (not provided by the current API)
- Using this service is more efficient than making multiple GetEntityState calls when you need states for many entities
- Returns `RESULT_OK` if successfully retrieved entity states
- Returns `RESULT_OPERATION_FAILED` if error in filtering or retrieving states

### DeleteEntity Service

The DeleteEntity service deletes a specified entity in the simulation.

```bash
ros2 service call /delete_entity simulation_interfaces/srv/DeleteEntity "{entity: '/World/robot'}"
```

**Notes:**

- The service will return `RESULT_OK` if the entity was successfully deleted
- Returns `RESULT_OPERATION_FAILED` if the entity is protected and cannot be deleted
- Uses prim_utils.is_prim_no_delete() to check if a prim can be deleted before attempting deletion

### GetSpawnables Service

The GetSpawnables service discovers USD assets available for spawning. By default it searches `/Isaac/Samples/ROS2/Robots` in the Isaac assets root path. You can supply additional custom search paths using the `sources` field.

1. List all default spawnables:

   ```bash
   ros2 service call /get_spawnables simulation_interfaces/srv/GetSpawnables
   ```

2. List spawnables from an additional local path:

   **Linux**

   ```bash
   ros2 service call /get_spawnables simulation_interfaces/srv/GetSpawnables "{sources: ['/home/user/custom_robots']}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /get_spawnables simulation_interfaces/srv/GetSpawnables "{sources: ['C:/Users/user/custom_robots']}"
   ```

3. List spawnables from multiple sources:

   **Linux**

   ```bash
   ros2 service call /get_spawnables simulation_interfaces/srv/GetSpawnables "{sources: ['/home/user/robots', '/opt/isaac_assets/robots']}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /get_spawnables simulation_interfaces/srv/GetSpawnables "{sources: ['C:/Users/user/robots', 'C:/isaac_assets/robots']}"
   ```

**Notes:**

- Default search path is `/Isaac/Samples/ROS2/Robots` (searched to a depth of 2)
- Additional paths in `sources` are searched recursively (unlimited depth)
- Each result is a `Spawnable` with `uri` (Jazzy) or `entity_resource.uri` (Lyrical) for the full asset URI, `description` (filename without extension), and empty `spawn_bounds`
- Returns `RESULT_OPERATION_FAILED` if no asset root path is available and no `sources` are provided

**Note**

**Windows users (including WSL):** When providing paths in `sources`, use native Windows paths (for example, `C:/Users/foo/robots`). WSL-style paths such as `/mnt/c/Users/foo/robots` are not accessible to the Isaac Sim Windows process and will return no results.

### SpawnEntity Service

**Warning**

**Deprecated.** Use the `/spawn_entities` service instead. `SpawnEntities` supports batch operations and per-entity error reporting, making it suitable for both single and multi-entity workflows.

**SpawnEntity usage (deprecated)**

The SpawnEntity service spawns a new entity into the simulation at a specified location.

1. Basic entity spawn with default position:

   **Jazzy**

   **Linux**

   ```bash
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'MyEntity', allow_renaming: false, uri: '/path/to/model.usd'}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'MyEntity', allow_renaming: false, uri: 'C:/path/to/model.usd'}"
   ```

   **Lyrical**

   **Linux**

   ```bash
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'MyEntity', allow_renaming: false, entity_resource: {uri: '/path/to/model.usd'}}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'MyEntity', allow_renaming: false, entity_resource: {uri: 'C:/path/to/model.usd'}}"
   ```

2. Spawn with specific position and orientation:

   **Jazzy**

   **Linux**

   ```bash
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'PositionedEntity', allow_renaming: false, uri: '/path/to/model.usd', initial_pose: {pose: {position: {x: 1.0, y: 2.0, z: 3.0}, orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0}}}}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'PositionedEntity', allow_renaming: false, uri: 'C:/path/to/model.usd', initial_pose: {pose: {position: {x: 1.0, y: 2.0, z: 3.0}, orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0}}}}"
   ```

   **Lyrical**

   **Linux**

   ```bash
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'PositionedEntity', allow_renaming: false, entity_resource: {uri: '/path/to/model.usd'}, initial_pose: {pose: {position: {x: 1.0, y: 2.0, z: 3.0}, orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0}}}}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'PositionedEntity', allow_renaming: false, entity_resource: {uri: 'C:/path/to/model.usd'}, initial_pose: {pose: {position: {x: 1.0, y: 2.0, z: 3.0}, orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0}}}}"
   ```

3. Empty Xform creation (no URI):

   **Jazzy**

   ```bash
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'EmptyXform', allow_renaming: false, uri: ''}"
   ```

   **Lyrical**

   ```bash
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'EmptyXform', allow_renaming: false, entity_resource: {uri: ''}}"
   ```

4. With auto-renaming enabled:

   **Jazzy**

   **Linux**

   ```bash
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'AutoRenamedEntity', allow_renaming: true, uri: '/path/to/model.usd'}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'AutoRenamedEntity', allow_renaming: true, uri: 'C:/path/to/model.usd'}"
   ```

   **Lyrical**

   **Linux**

   ```bash
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'AutoRenamedEntity', allow_renaming: true, entity_resource: {uri: '/path/to/model.usd'}}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'AutoRenamedEntity', allow_renaming: true, entity_resource: {uri: 'C:/path/to/model.usd'}}"
   ```

5. With namespace specified:

   **Jazzy**

   **Linux**

   ```bash
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'NamespacedEntity', allow_renaming: false, uri: '/path/to/model.usd', entity_namespace: 'robot1'}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'NamespacedEntity', allow_renaming: false, uri: 'C:/path/to/model.usd', entity_namespace: 'robot1'}"
   ```

   **Lyrical**

   **Linux**

   ```bash
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'NamespacedEntity', allow_renaming: false, entity_resource: {uri: '/path/to/model.usd'}, entity_namespace: 'robot1'}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /spawn_entity simulation_interfaces/srv/SpawnEntity "{name: 'NamespacedEntity', allow_renaming: false, entity_resource: {uri: 'C:/path/to/model.usd'}, entity_namespace: 'robot1'}"
   ```

**Notes:**

- If URI is provided, loads the USD file as a reference in the given prim path
- If URI is not provided, creates a Xform at the given prim path
- All spawned prims are marked with a `simulationInterfacesSpawned` attribute for tracking
- Returns `RESULT_OK` if the entity was successfully spawned
- Returns `NAME_NOT_UNIQUE (101)` if the entity name already exists and `allow_renaming` is false
- Returns `NAME_INVALID (102)` if the entity name is empty and `allow_renaming` is false
- Returns `RESOURCE_PARSE_ERROR (106)` if failed to parse or load USD file

### SpawnEntities Service

The SpawnEntities service spawns multiple entities in a single request. Each entry in `spawn_requests` follows the `SpawnEntity.msg` format and is processed independently. Per-entity success or failure is reported in the `results` list.

**Note**

This service requires `simulation_interfaces` >= 1.5.0 on ROS 2 Jazzy. The Lyrical Pixi workspace includes 2.1.0.

1. Spawn two entities at specific positions. Replace the example USD path with the location of your file.

   **Linux**

   ```bash
   ros2 service call /spawn_entities simulation_interfaces/srv/SpawnEntities "{
     spawn_requests: [
       {
         name: 'Robot1',
         allow_renaming: false,
         entity_resource: {uri: '/path/to/robot.usd'},
         initial_pose: {pose: {position: {x: 0.0, y: 0.0, z: 0.0}, orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0}}}
       },
       {
         name: 'Robot2',
         allow_renaming: true,
         entity_resource: {uri: '/path/to/robot.usd'},
         initial_pose: {pose: {position: {x: 2.0, y: 0.0, z: 0.0}, orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0}}}
       }
     ]
   }"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /spawn_entities simulation_interfaces/srv/SpawnEntities "{ spawn_requests: [ { name: 'Robot1', allow_renaming: false, entity_resource: {uri: 'C:/path/to/robot.usd'}, initial_pose: {pose: {position: {x: 0.0, y: 0.0, z: 0.0}, orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0}}} }, { name: 'Robot2', allow_renaming: true, entity_resource: {uri: 'C:/path/to/robot.usd'}, initial_pose: {pose: {position: {x: 2.0, y: 0.0, z: 0.0}, orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0}}} } ] }"
   ```

**Notes:**

- Each entry in `spawn_requests` uses the `entity_resource.uri` field (not the flat `uri` field used by `SpawnEntity` on Jazzy)
- Per-entity results are returned in the `results` list; check each `SpawnResult` for individual success or failure
- The aggregate `result` field is set to `ENTITIES_SPAWN_FAILED` if any individual spawn fails
- All other SpawnEntity rules apply to each entry (auto-renaming, `simulationInterfacesSpawned` tagging, etc.)

### GetEntityBounds Service

The GetEntityBounds service computes and returns the world-space axis-aligned bounding box (AABB) of an entity.

```bash
ros2 service call /get_entity_bounds simulation_interfaces/srv/GetEntityBounds "{entity: '/World/Cube'}"
```

**Notes:**

- Returns a `Bounds` message with `type=TYPE_BOX` and two `points`: the minimum corner and the maximum corner of the AABB
- Bounding box is computed at the default USD time code and includes only prims with the `default` purpose
- Returns `RESULT_NOT_FOUND` if the entity does not exist
- Returns `RESULT_OPERATION_FAILED` if the bounds computation fails

### ResetSimulation Service

The ResetSimulation service resets the simulation environment to its initial state.

```bash
ros2 service call /reset_simulation simulation_interfaces/srv/ResetSimulation
```

**Notes:**

- Stops the simulation timeline
- Finds and removes all prims with simulationInterfacesSpawned attribute
- Uses multiple passes to ensure all spawned entities are removed
- Restarts the simulation timeline
- Returns `RESULT_OK` if successfully reset
- Returns `RESULT_OPERATION_FAILED` if error resetting simulation

### SetEntityState Service

The SetEntityState service sets the state (pose, twist) of a specific entity in the simulation. Only transforms in the **world** frame are currently accepted.

1. Set only position and orientation:

   **Linux**

   ```bash
   ros2 service call /set_entity_state simulation_interfaces/srv/SetEntityState "{
     entity: '/World/Cube',
     state: {
       header: {frame_id: 'world'},
       pose: {
         position: {x: 1.0, y: 2.0, z: 3.0},
         orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0}
       },
       twist: {
         linear: {x: 0.0, y: 0.0, z: 0.0},
         angular: {x: 0.0, y: 0.0, z: 0.0}
       }
     }
   }"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /set_entity_state simulation_interfaces/srv/SetEntityState "{ entity: '/World/Cube', state: { header: {frame_id: 'world'}, pose: { position: {x: 1.0, y: 2.0, z: 3.0}, orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0} }, twist: { linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0} } } }"
   ```

2. Set position, orientation and velocity (for entities with rigid body physics):

   **Linux**

   ```bash
   ros2 service call /set_entity_state simulation_interfaces/srv/SetEntityState "{
     entity: '/World/RigidBody',
     state: {
       header: {frame_id: 'world'},
       pose: {
         position: {x: 1.0, y: 2.0, z: 3.0},
         orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0}
       },
       twist: {
         linear: {x: 0.5, y: 0.0, z: 0.0},
         angular: {x: 0.0, y: 0.0, z: 0.1}
       }
     }
   }"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /set_entity_state simulation_interfaces/srv/SetEntityState "{ entity: '/World/RigidBody', state: { header: {frame_id: 'world'}, pose: { position: {x: 1.0, y: 2.0, z: 3.0}, orientation: {w: 1.0, x: 0.0, y: 0.0, z: 0.0} }, twist: { linear: {x: 0.5, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.1} } } }"
   ```

**Notes:**

- The position and orientation are always updated for any entity
- Velocities are only set for entities with a RigidBodyAPI
- For non-rigid bodies, only position and orientation will be set (velocity settings are ignored)
- Acceleration settings are not currently supported and will be ignored
- Returns `RESULT_OK` if successfully set entity state
- Returns `RESULT_NOT_FOUND` if entity does not exist
- Returns `RESULT_OPERATION_FAILED` if error setting entity state

### StepSimulation Service

The StepSimulation service simulates a finite number of steps and returns to PAUSED state.

1. Step the simulation by 1 frame (note: will use 2 steps internally):

   ```bash
   ros2 service call /step_simulation simulation_interfaces/srv/StepSimulation "{steps: 1}"
   ```

2. Step the simulation by 10 frames:

   ```bash
   ros2 service call /step_simulation simulation_interfaces/srv/StepSimulation "{steps: 10}"
   ```

3. Step the simulation by 100 frames:

   ```bash
   ros2 service call /step_simulation simulation_interfaces/srv/StepSimulation "{steps: 100}"
   ```

**Notes:**

- The simulation must be in a paused state before stepping can be performed
- The service call will block until all steps are completed
- After stepping completes, the simulation will automatically return to a paused state
- Returns `RESULT_OK` if stepping completed successfully
- Returns `RESULT_INCORRECT_STATE` if the simulation is not paused when the service is called
- Returns `RESULT_OPERATION_FAILED` if any error occurs during stepping

### LoadWorld Service

The LoadWorld service loads a world or environment file into the simulation, clearing the current scene and setting the simulation to stopped state. Currently supports USD format worlds.

1. Load a world from a local USD file. Replace the example path with the location of your file.

   **Jazzy**

   **Linux**

   ```bash
   ros2 service call /load_world simulation_interfaces/srv/LoadWorld "{uri: '/path/to/world.usd'}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /load_world simulation_interfaces/srv/LoadWorld "{uri: 'C:/path/to/world.usd'}"
   ```

   **Lyrical**

   **Linux**

   ```bash
   ros2 service call /load_world simulation_interfaces/srv/LoadWorld "{world_resource: {uri: '/path/to/world.usd'}}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /load_world simulation_interfaces/srv/LoadWorld "{world_resource: {uri: 'C:/path/to/world.usd'}}"
   ```

2. Load a sample world with Isaac Sim sample environments:

   **Jazzy**

   ```bash
   ros2 service call /load_world simulation_interfaces/srv/LoadWorld "{uri: 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Environments/Simple_Room/simple_room.usd'}"
   ```

   **Lyrical**

   ```bash
   ros2 service call /load_world simulation_interfaces/srv/LoadWorld "{world_resource: {uri: 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Environments/Simple_Room/simple_room.usd'}}"
   ```

3. Load a sample world with a ROS 2 scenario:

   **Jazzy**

   ```bash
   ros2 service call /load_world simulation_interfaces/srv/LoadWorld "{uri: 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/ROS2/Scenario/carter_warehouse_apriltags_worker.usd'}"
   ```

   **Lyrical**

   ```bash
   ros2 service call /load_world simulation_interfaces/srv/LoadWorld "{world_resource: {uri: 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/ROS2/Scenario/carter_warehouse_apriltags_worker.usd'}}"
   ```

**Notes:**

- Only USD files (.usd, .usda, .usdc, .usdz) are supported
- The simulation must be stopped or paused before loading a world (not playing)
- Loading a world will clear the current scene and create a new stage from the USD file
- If the given path cannot be found directly, Isaac Sim will automatically try prefixing it with the default asset root path
- Returns `RESULT_OK` if the world was successfully loaded
- Returns `UNSUPPORTED_FORMAT` if the file format is not supported
- Returns `RESOURCE_PARSE_ERROR` if the USD file cannot be parsed or loaded
- Returns `RESULT_OPERATION_FAILED` if the simulation is playing when the service is called

### UnloadWorld Service

The UnloadWorld service unloads the current world from the simulation, clearing the current scene and creating a new empty stage. Any previously spawned entities will be removed.

```bash
ros2 service call /unload_world simulation_interfaces/srv/UnloadWorld
```

**Notes:**

- The simulation must be stopped or paused before unloading a world (not playing)
- Creates a new empty stage after unloading the current world
- Returns `RESULT_OK` if the world was successfully unloaded
- Returns `NO_WORLD_LOADED` if no world is currently loaded
- Returns `RESULT_OPERATION_FAILED` if the simulation is playing when the service is called

### GetCurrentWorld Service

The GetCurrentWorld service returns information about the currently loaded world, including its URI, name, and format.

```bash
ros2 service call /get_current_world simulation_interfaces/srv/GetCurrentWorld
```

**Notes:**

- Returns world information including URI and name if a world is loaded from a file
- For worlds created in memory (new stage), returns empty URI and “untitled_world” as the name
- Returns `RESULT_OK` with world information if successful
- Returns `NO_WORLD_LOADED` if no world is currently loaded

### GetAvailableWorlds Service

The GetAvailableWorlds service returns a list of available world files that can be loaded into the simulation. It searches default Isaac Sim paths for USD world files, with support for TagsFilter-based filtering.

1. Get all default available worlds:

   ```bash
   ros2 service call /get_available_worlds simulation_interfaces/srv/GetAvailableWorlds
   ```

2. Get worlds with tag filtering (search for default worlds with specific patterns in the full file path):

   ```bash
   ros2 service call /get_available_worlds simulation_interfaces/srv/GetAvailableWorlds "{filter: {tags: ['warehouse', 'dd100']}, continue_on_error: true}"
   ```

3. Search additional custom paths:

   **Linux**

   ```bash
   ros2 service call /get_available_worlds simulation_interfaces/srv/GetAvailableWorlds "{additional_sources: ['/custom/worlds/path'], continue_on_error: true}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /get_available_worlds simulation_interfaces/srv/GetAvailableWorlds "{additional_sources: ['C:/custom/worlds/path'], continue_on_error: true}"
   ```

4. Offline-only search with additional local sources:

   **Linux**

   ```bash
   ros2 service call /get_available_worlds simulation_interfaces/srv/GetAvailableWorlds "{additional_sources: ['/home/user/custom_worlds', '/opt/isaac_worlds'], offline_only: true, continue_on_error: true}"
   ```

   **Windows (Command Prompt)**

   ```winbatch
   ros2 service call /get_available_worlds simulation_interfaces/srv/GetAvailableWorlds "{additional_sources: ['C:/Users/user/custom_worlds', 'C:/isaac_worlds'], offline_only: true, continue_on_error: true}"
   ```

**Notes:**

- Searches default Isaac Sim paths: `/Isaac/Environments` and `/Isaac/Samples/ROS2/Scenario`
- Supports TagsFilter with FILTER_MODE_ANY (default) or FILTER_MODE_ALL for tag matching
- Can search additional custom paths specified in `additional_sources`
- Set `offline_only: true` to only search local filesystem paths
- Set `continue_on_error: true` to continue searching even if some paths fail
- Returns `RESULT_OK` with list of available worlds
- Returns `DEFAULT_SOURCES_FAILED` if default asset paths are not accessible and no additional sources are provided

**Note**

**Windows users (including WSL):** When providing paths in `additional_sources`, use native Windows paths (for example, `C:/Users/foo/worlds`). WSL-style paths such as `/mnt/c/Users/foo/worlds` are not accessible to the Isaac Sim Windows process and will return no results.

## Using the ROS 2 Simulation Control Actions

### SimulateSteps Action

The SimulateSteps action simulates a finite number of steps and returns to PAUSED state with feedback after each step.

1. Basic usage - Step the simulation by 10 frames:

   ```bash
   ros2 action send_goal /simulate_steps simulation_interfaces/action/SimulateSteps "{steps: 10}"
   ```

2. With feedback - Step the simulation by 20 frames and show feedback:

   ```bash
   ros2 action send_goal /simulate_steps simulation_interfaces/action/SimulateSteps "{steps: 20}" --feedback
   ```

**Notes:**

- The simulation must be in a paused state before stepping can be performed
- After steps are completed, the simulation will return to a paused state
- You will receive feedback after each step showing completed and remaining steps
- The action can be canceled while executing

## Technical Details

The extension uses the `omni.timeline` interface to control the simulation state and provides a clean ROS 2 interface through standard services. The implementation includes:

- A singleton `ROS2ServiceManager` to handle all ROS 2 services through a single node
- A `SimulationControl` class that interfaces with Isaac Sim’s timeline
- Thread-safe implementation for ROS 2 spinning independent of Action Graph interface

### Extending

To add more simulation control services, extend the `SimulationControl` class and register additional services with the `ROS2ServiceManager`.

## Summary

This page covered:

- The ROS 2 Simulation Control extension and its capabilities
- How to enable the extension in Isaac Sim
- Using ROS 2 services to control simulation state (play, pause, stop)
- Manipulating entities in the simulation (spawn, batch spawn, delete, get/set state, get info, get bounds)
- Discovering spawnable assets and available worlds
- Managing simulation worlds (load, unload, query available worlds)
- Using ROS 2 actions for simulation stepping with feedback
- Technical implementation details of the extension

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Quality of Service (QoS)](ROS_2.md), to configure Quality of Service profiles for ROS 2 OmniGraph nodes.

---

<!-- page: ros2_tutorials/bridge_configuration/tutorial_ros2_qos | ROS 2 Quality of Service (QoS) -->

# ROS 2 Quality of Service (QoS)

## Learning Objectives

In this tutorial, you:

- Set Quality of Service (QoS) for all ROS 2 OmniGraph nodes.
- Create a preset generic ROS 2 publisher Action Graph.
- Set a static ROS 2 publisher by setting a QoS Profile.

## Getting Started

**Prerequisite**

- Completed [ROS 2 installation](Installation.md) so that ROS 2 is available and the ROS 2 extension is enabled.
- Read about [Quality of Service settings](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html).

**Note**

The ROS2 QoS Profile OmniGraph node has a known issue: it is unable to save custom profiles in USD unless you first set the *createProfile* input to “Custom” before modifying any other fields.

## Setting QoS Profile for ROS 2 OmniGraph Nodes

1. Open a new stage.

2. Go to **Tools > Robotics > ROS 2 OmniGraphs > Generic Publisher**. For **Generic Publisher Graph**, select **Publish String**. Click **OK**.

3. Expand the newly created *Graph* prim. Select **ROS_GenericPub**, right click and choose **Open Graph**.

   All ROS 2 OmniGraph nodes such as the ROS2 Publisher include a *qosProfile* string input. This input is formatted as a JSON string. An example of the JSON string for the default QoS settings for publishers and subscriptions is shown below.

   ```json
   {
       "history": "keepLast",
       "depth": 10,
       "reliability": "reliable",
       "durability": "volatile",
       "deadline": 0.0,
       "lifespan": 0.0,
       "liveliness": "systemDefault",
       "leaseDuration": 0.0
   }
   ```

   *depth* must be set as a positive integer while *deadline*, *lifespan*, and *leaseDuration* must be set as floats in order for the JSON string to be valid.

   While you can directly set the *qosProfile* input of any ROS 2 OmniGraph node with a valid JSON string, you can also use the *ROS2 QoS Profile* node to automatically generate this string and connect its output to multiple ROS 2 publisher or subscriber nodes.

4. In the Action Graph window, add the *ROS2 QoS Profile* node and connect as shown below. The *createProfile* input contains multiple [preset QoS profiles](https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html#qos-profiles). The other inputs are QoS policies, which can be individually set to create a custom QoS profile.

5. Set *createProfile* to *Sensor Data* and then click **Play** to start simulation.

   **Note**

   If the UI doesn’t update with new values, you might have to click outside of the node and then click on it again.

6. In a ROS 2-sourced terminal, run the following command to retrieve the QoS settings for the topic.

   ```bash
   ros2 topic info /topic -v
   ```

   The output for QoS Profile should match the ones defined from Isaac Sim.

   **Note**

   By default Fast DDS (formerly Fast RTPS) does not store depth so depth policy might appear as UNKNOWN. Try running Isaac Sim and ROS 2 nodes using [Cyclone DDS](Installation.md) or [Zenoh](Installation.md) to retrieve depth info. Both `rmw_cyclonedds_cpp` and `rmw_zenoh_cpp` report the configured depth value via `ros2 topic info -v`. If depth policy still appears as UNKNOWN after switching middlewares, this might be related to your hardware configuration.

### Creating Static Publishers

This section assumes you have already completed the above section.

Static publishers can be useful when you publish a message exactly once but need the same message to be available regardless of how many subscribers connect to the topic.

1. Modify the Action Graph from earlier by adding in the *On Stage Event* and *Countdown* OmniGraph nodes as shown below:

   - For the *On Stage Event* set the *eventName* to *Simulation Start Play*.
   - For the *Countdown* node, set the *duration* to 3 and *period* to 1. This will tick the *ROS2 Publisher* node 3 times after simulation is played. For the *ROS2 Publisher* node, the first 2 frames are used for setup and the 3rd frame publishes a message.

2. Select the *ROS2 QoS Profile* node and set *createProfile* to *Default for publisher/subscribers*.

3. Then, set *depth* policy to 1 and *durability* policy to *transientLocal*.

4. Hit **Play** to start simulation.

5. In a new ROS 2-sourced terminal run the command once to view the static message:

   ```bash
   ros2 topic echo /topic
   ```

6. In another ROS 2-sourced terminal repeat step 5 and notice the static message appear again for this second subscriber.

## Summary

This tutorial covered:

- QoS Profile Node.
- Setting Quality of Service (QoS) for all ROS 2 OmniGraph nodes.
- Setting a static ROS 2 publisher using a custom QoS Profile.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [Automatic ROS 2 Namespace Generation](ROS_2.md), to generate ROS 2 namespaces automatically from prim attributes.

---

<!-- page: ros2_tutorials/bridge_configuration/tutorial_ros2_auto_namespace | Automatic ROS 2 Namespace Generation -->

# Automatic ROS 2 Namespace Generation

## Learning Objectives

In this tutorial we will:

- Learn how to configure your Isaac Sim assets to automatically generate ROS 2 namespaces for each ROS 2 OmniGraph node

## Getting Started

**Prerequisite**

- Completed [ROS 2 installation](Installation.md) so that ROS 2 is available and the ROS 2 extension is enabled.
- Read about [ROS 2 Namespaces](https://design.ros2.org/articles/topic_and_service_names.html).

## ROS 2 Namespaces

Managing namespaces in ROS 2 is crucial for multi-robot simulations to ensure that each robot’s topics are uniquely identifiable.

There are currently two main ways within OmniGraph to set a namespace for ROS publishers, subscribers and services.

1. Manually set namespaces in the *nodeNamespace* field.
2. (Recommended) Configure assets to automatically generate namespaces for all Isaac Sim ROS OmniGraph nodes. This tutorial will guide you through the process of setting up namespaces in Isaac Sim, enabling efficient topic management and avoiding conflicts.

### Configuring the Asset

#### Setting Up the Base Asset

1. Open a new stage. Open the Script Editor (`Window > Script Editor`), then add and run the following snippet. This will create a set of XForms that are arranged to mimic a robot articulation.

   ```bash
   # Import necessary modules
   from pxr import UsdGeom
   import omni.usd
   
   # Retrieve the current stage
   stage = omni.usd.get_context().get_stage()
   
   # Ensure a stage is loaded
   if not stage:
       print("No stage is currently loaded. Please load a stage and try again.")
   else:
       # Create the mock_robot Xform as the root
       mock_robot = UsdGeom.Xform.Define(stage, "/mock_robot")
   
       # Create the base_link Xform under mock_robot
       base_link = UsdGeom.Xform.Define(stage, "/mock_robot/base_link")
   
       # Create lidar_link and position it 0.4 meters above the base_link (Z-axis)
       lidar_link = UsdGeom.Xform.Define(stage, "/mock_robot/base_link/lidar_link")
       lidar_link.AddTranslateOp().Set(value=(0, 0, 0.4))  # Offset along Z-axis
   
       # Create camera_link and position it 0.2 meters above the base_link (Z-axis)
       camera_link = UsdGeom.Xform.Define(stage, "/mock_robot/base_link/camera_link")
       camera_link.AddTranslateOp().Set(value=(0, 0, 0.2))  # Offset along Z-axis
   
       # Create wheel_left and wheel_right Xforms under base_link
       wheel_left = UsdGeom.Xform.Define(stage, "/mock_robot/base_link/wheel_left")
       wheel_right = UsdGeom.Xform.Define(stage, "/mock_robot/base_link/wheel_right")
   
       # Position wheel_left 0.2 meters to the left of the center (X-axis)
       wheel_left.AddTranslateOp().Set(value=(-0.2, 0, 0))
   
       # Position wheel_right 0.2 meters to the right of the center (X-axis)
       wheel_right.AddTranslateOp().Set(value=(0.2, 0, 0))
   ```

2. Add a 2D RTX Lidar sensor by going to **Create > Sensors > RTX Lidar > NVIDIA > Example Rotary 2D** and drag it under `/mock_robot/base_link/lidar_link`.

3. Add a Hawk stereo camera system by going to **Create > Sensors > Camera and Depth Sensors > LeopardImaging > Hawk** and drag it under `/mock_robot/base_link/camera_link`. The newly created prim will be named `hawk_v1_1_nominal`; rename it to `Hawk` (right-click the prim in the **Stage** panel and select **Rename**) so that the prim paths in the following steps match.

4. Create a Generic Publisher by going to **Tools > Robotics > ROS 2 OmniGraphs > Generic Publisher**. Set **Generic Publisher Graph** as `Publish String` and the **Graph Path** to `/mock_robot/base_link/wheel_left/String_graph`. Then hit **OK**.

5. Create a TF Publisher by going to **Tools > Robotics > ROS 2 OmniGraphs > TF Publisher**. Set the **Target Prim** to `/mock_robot` and the **Graph Path** to `/mock_robot/base_link/wheel_left/TF_graph`. Then hit **OK**.

6. Create a Camera Publisher by going to **Tools > Robotics > ROS 2 OmniGraphs > Camera**. Set the **Camera prim** to `/mock_robot/base_link/camera_link/Hawk/left/camera_left` and the **Graph path** to `/mock_robot/base_link/camera_link/Hawk/Camera_Left_Graph`. Clear **Depth image** and select **Create graph**.

7. Create a second Camera Publisher by going to **Tools > Robotics > ROS 2 OmniGraphs > Camera**. Set the **Camera prim** to `/mock_robot/base_link/camera_link/Hawk/right/camera_right` and the **Graph path** to `/mock_robot/base_link/camera_link/Hawk/Camera_Right_Graph`. Clear **Depth image** and select **Create graph**.

8. Create a 2D RTX Lidar Publisher by going to **Tools > Robotics > ROS 2 OmniGraphs > RTX Lidar**. Set the **Lidar Prim** to `/mock_robot/base_link/lidar_link/Example_Rotary_2D` and the **Graph Path** to `/mock_robot/base_link/lidar_link/Lidar_Graph`. Ensure only **Laser Scan** is enabled and then hit **OK**.

#### Configuring Namespace Attributes

Now that the base asset is set up, a `isaac:namespace` attribute must be added for each prim that a namespace value is desired. The namespace will be generated by appending each `isaac:namespace` attribute value that has been set from the top of the prim hierarchy down to each ROS publisher. The namespace generation behavior depends on the type of ROS publisher and where in the stage it is located.

**ROS 2 TF OmniGraph Nodes**: The namespace generated will only include the namespace value from the top level prim with a namespace attribute set. This is because all TFs published from within one robot are located under only that particular robot’s namespace (that is, `robot1/tf`).

**ROS 2 Camera & Lidar OmniGraph Helper Nodes**: The Camera or Lidar render product path is used to identify the path the namespace search algorithm takes and appends namespace values accordingly. Therefore in this case the location of the Camera/Lidar Helper node is not relevant and rather the location of the Camera/Lidar sensor prim is used.

**All other OmniGraph nodes**: The path to the OmniGraph node is used to identify the path the namespace search algorithm takes and appends namespace values accordingly. In this case the location of these OmniGraph nodes is relevant.

#### Adding the `isaac:namespace` Prim Attribute

To add a `isaac:namespace` attribute to a prim follow these steps:

1. Select the prim and in the property window, click **Add**. In the popup menu, go to **Isaac > Namespace**. This will apply this attribute to the prim.
2. In the property panel, add your namespace value in the **Namespace** field.

#### Testing the `isaac:namespace` Prim Attribute

Apply a `isaac:namespace` attribute to the following prims. For this tutorial set each namespace value to the prim name (although you are welcome to try any custom namespace value):

- `/mock_robot/base_link/lidar_link`
- `/mock_robot/base_link/camera_link`
- `/mock_robot/base_link/camera_link/Hawk`
- `/mock_robot/base_link/camera_link/Hawk/left`
- `/mock_robot/base_link/camera_link/Hawk/right`
- `/mock_robot/base_link/wheel_left`

1. Click Play and start the simulation.

2. Open a ROS-sourced terminal and type `ros2 topic list`, verify that you observe, at least, the following topics:

   - `/camera_link/Hawk/left/camera_info`
   - `/camera_link/Hawk/left/rgb`
   - `/camera_link/Hawk/right/camera_info`
   - `/camera_link/Hawk/right/rgb`
   - `/lidar_link/laser_scan`
   - `/wheel_left/tf`
   - `/wheel_left/topic`

   From the above list you can observe the topics that have been generated automatically. If your namespace needs to have a custom naming scheme, you can fill in the `nodeNamespace` input field for each ROS OmniGraph node.

3. Stop the simulation. Select the `/mock_robot` prim and add the `isaac:namespace` attribute to it. Then, set the **namespace** value to the prim name.

4. Duplicate `/mock_robot` prim by selecting, right-clicking, and pressing **Duplicate**. For the newly generated `/mock_robot_01`, select the prim, go to the property panel, and change the `isaac:namespace` attribute to `mock_robot_01`.

5. Hit Play to start the simulation.

6. Open a ROS-sourced terminal and type `ros2 topic list`. Verify that you observe, at least, the following topics:

   **Topics from mock_robot**

   - `/mock_robot/camera_link/Hawk/left/camera_info`
   - `/mock_robot/camera_link/Hawk/left/rgb`
   - `/mock_robot/camera_link/Hawk/right/camera_info`
   - `/mock_robot/camera_link/Hawk/right/rgb`
   - `/mock_robot/lidar_link/laser_scan`
   - `/mock_robot/tf`
   - `/mock_robot/wheel_left/topic`

   **Topics from mock_robot_01**

   - `/mock_robot_01/camera_link/Hawk/left/camera_info`
   - `/mock_robot_01/camera_link/Hawk/left/rgb`
   - `/mock_robot_01/camera_link/Hawk/right/camera_info`
   - `/mock_robot_01/camera_link/Hawk/right/rgb`
   - `/mock_robot_01/lidar_link/laser_scan`
   - `/mock_robot_01/tf`
   - `/mock_robot_01/wheel_left/topic`

   **Important**

   From the above list you can observe the topics have been generated automatically. If your namespace needs to have a custom naming scheme, you can fill in the `nodeNamespace` input field for each ROS OmniGraph node.

## Summary

This tutorial covered:

- Demonstrating how the `isaac:namespace` attribute can be set on prims on a robot to automatically generate namespaces

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [NameOverride Attribute](ROS_2.md), to override joint and link names published to ROS 2.

---

<!-- page: ros2_tutorials/bridge_configuration/tutorial_ros2_name_override | NameOverride Attribute -->

# NameOverride Attribute

## Learning Objectives

Use a custom ROS 2 name for a joint in published states and incoming commands. You can also give a robot link a custom TF frame name.

## Getting Started

**Prerequisite**

- Completed [Development Methods](Workflows.md) to understand the Extension Workflow.
- Completed [ROS 2 Joint Control: Extension Python Scripting](ROS_2.md) to understand how to setup Joint Publishers and Subscribers.
- Completed [ROS 2 Transform Trees and Odometry](ROS_2.md) to understand how to setup `TF` Publishers.
- Appropriate `ros2_ws` is sourced in the terminal that will be running Python scripts.
- If running multiple machines, ensure `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable is set prior to launching sim, and ROS 2 bridge is enabled.

## Setting up the NameOverride Attribute

Set up the Franka scene and graph as described in [Add Joint States in Extension](ROS_2.md), then stop playback.

### Set a joint name override

1. In the **Stage** window, select `/panda/panda_link0/panda_joint1`.
2. In the **Property** panel, expand **Robot Joint** and enter `shoulder_pan` in **Joint Name Override**. This sets the case-sensitive `isaac:NameOverride` attribute on the joint.

The tutorial’s Franka joints already have `IsaacJointAPI`. For a joint on another robot that needs this schema, choose **Add > Isaac > Robot Schema > Joint API** in the **Property** panel to expose the field.

### Publish the custom name on `/joint_states`

In Isaac Sim 6.3, **Isaac Read Joint State** supplies the USD joint prim names to **ROS2 Publish Joint State**. With the prerequisite graph, `/joint_states` therefore still reports `panda_joint1` after you set the override. To publish `shoulder_pan`, use the publisher’s deprecated **Target Prim** input as a workaround.

1. Open `/Graph/ROS_JointStates` in the **Action Graph** editor and remove the **Isaac Read Joint State** node. This disconnects its execution and data outputs from the publisher.
2. Connect **On Playback Tick** (`tick`) to **ROS2 Publish Joint State** (`execIn`). Set **Target Prim** on the publisher to `/panda`. Keep the existing simulation time and ROS 2 context connections.
3. Click **Play**. In a ROS 2 terminal, run `ros2 topic echo /joint_states --once --field name`. The list now includes `shoulder_pan` for the first joint.

### Use the custom name in joint commands

To accept `shoulder_pan` on `/joint_command`, stop playback and add an **Isaac Joint Name Resolver** between **ROS2 Subscribe Joint State** and the **Articulation Controller**.

1. Set **Robot Path** on the resolver to `/panda` and connect **On Playback Tick** (`tick`) to the resolver’s `execIn`.
2. Replace the direct `jointNames` connection from the subscriber to the controller. Connect the subscriber’s `jointNames` output to the resolver’s `jointNames` input, then connect the resolver’s `jointNames` output to the controller’s `jointNames` input, as shown below.
3. Click **Play**. When a command includes `shoulder_pan`, the resolver passes `panda_joint1` to the controller.

### Override a TF frame name

For a robot link with `IsaacLinkAPI`, select the link and edit **Robot Link > Name Override** in the **Property** panel. This field sets `isaac:nameOverride` with a lowercase `n`. For a frame prim without a robot schema, use **Add > Isaac > NameOverride** to add the field if needed. The computed TF graph uses the link override as its frame name on `/tf`. See [ROS 2 Transform Trees and Odometry](ROS_2.md).

## Next steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Generic Publisher and Subscriber](ROS_2.md), to publish and subscribe to arbitrary ROS 2 message types.

---

<!-- page: ros2_tutorials/bridge_configuration/tutorial_ros2_stage_variables | ROS 2 Stage Variable -->

# ROS 2 Stage Variable

The `ROS` stage variable turns a robot’s ROS graphs on or off while keeping the physical robot loaded. This lets one robot asset work in ROS and non-ROS scenes.

Create a ROS layer, author the graphs in that layer, then connect it with **ROS Layer Setup**. Use **Stage Features** to toggle the result.

For an asset that already has the switch, skip to [Turn ROS on or off](ROS_2.md).

## Prepare a custom robot

The *authoring layer* receives your graph edits. **ROS Layer Setup** later changes the robot root’s layer list so that this graph layer becomes optional. This example uses FrankaPanda and the existing **Joint States** graph shortcut. Keep the base robot open throughout the layer steps. Enable `isaacsim.ros2.bridge` and `isaacsim.gui.stage_variables` in **Window > Extensions** before starting.

### Prepare a writable robot

1. Create a new stage. In the **Content** browser for your installed Isaac Sim version, find `Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda` and drag it into the **Stage** tree.
2. Rename and move the imported robot prim to the top-level path `/panda`. Right-click it and select **Set as Default Prim**.
3. Save this local stage as `Franka/franka.usda` and click **Stop**. It is the base file you edit below.

This local wrapper references the catalog robot, keeping its dependent layers and textures at their original locations. It still requires access to those assets. For an offline copy, collect the complete asset and its dependencies; saving only the catalog root under a new name does not copy them. For your own robot, use an existing saved, writable base with its dependencies intact.

### Create the ROS graph layer

1. Keep your saved base robot open directly and click **Stop**.
2. If **Window > Layer** already has a checkmark, the **Layer** panel is open; you do not need to click it again. Otherwise, select **Window > Layer** to open the panel.
3. In the **Layer** panel, right-click **Root Layer**, which represents your saved base file, and select **Create Sublayer**.
4. In the file dialog, navigate to the folder containing your saved `franka.usda`; it may open in a previously used folder. Create `Payloads/Ros` there, enter `ros.usd`, and click **Save**. If **Transfer Content** asks to transfer the root layer’s contents, choose **No**. The robot stays in its existing layers.
5. Right-click `ros.usd` in **Layer** and select **Set Authoring Layer**. Confirm that it is marked **(Authoring Layer)**.

The new layer is included unconditionally while you build the graphs. Do not open `ros.usd` as a separate stage: the graphs need the robot from the base stage. **ROS Layer Setup** accepts `.usd` (ASCII or binary), `.usda`, `.usdc`, `.usdz`, and other USD-readable formats registered in Kit. The example uses `ros.usd`; select your actual graph file regardless of its name or folder. USDZ graph packages can be used as they are; to configure a packaged robot, first create a writable stage referencing it, as above.

**Authoring layer**

**Graph edits go into the layer marked Authoring Layer.**

**Transfer Content prompt**

**Choose No if this prompt appears.**

### Author and save the graphs

1. With `ros.usd` still the **Authoring Layer**, select **Tools > Robotics > ROS 2 OmniGraphs > Joint States**.

2. Set **Graph Path** to `/panda/ROSGraph` and **Articulation Root** to `/panda`. Leave **Node Namespace** empty and **Add to an existing graph?** unchecked.

3. Enable **Publisher**, **Subscriber**, and **Move Robot?**. Keep **Publisher Topic** as `/joint_states` and **Subscriber Topic** as `/joint_command`, then click **OK**.

   **Create the connected joint-state graph while ros.usd is the authoring layer.**

4. Confirm that `/panda/ROSGraph` appears in the **Stage** tree. Click **Save Layer** beside `ros.usd`, then right-click **Root Layer** and select **Set Authoring Layer**.

Keep simulation stopped until **Root Layer** is the authoring layer. Playing with the ROS layer selected can write joint-state edits into it; those edits belong in the base layer.

The shortcut creates and connects the joint-state publisher, subscriber, and articulation controller in the selected layer. For the individual node wiring, see [Joint Control](ROS_2.md). For another robot, replace both `/panda` paths with its articulation root and keep the graph beneath that robot. Keep physical sensors, robot properties, and `isaac:namespace` attributes on robot or sensor prims in the base layer.

### Connect the layer to the ROS switch

1. Confirm that **Root Layer** is the **Authoring Layer**. Keep this base stage open and simulation stopped.
2. Select **Tools > Robotics > ROS Layer Setup**.
3. Check that **Destination root layer** is the base robot file. **ROS graph layer** selects the existing graph layer automatically when there is only one choice. Confirm that it points to the file you just authored. If the field is empty or points to another layer, use **Browse** to select your file.
4. Leave **Enable ROS by default** unchecked for the base robot, then click **Apply**.
5. Confirm that the graphs disappear from the **Stage** tree while the robot stays. Save the base layer. **Stage Features > ROS** now controls the graph layer; **Undo** restores the previous setup.

The tool authors the variable and conditional path in the base root layer. It uses the selected graph file without rewriting its contents. The direct sublayer becomes conditional without changing its position or offset. **Apply** does not save files automatically.

**Apply the setup to the base root layer, then save that layer.**

## Turn ROS on or off

### Robots already configured

The following robots have updated ROS sample assets with the **ROS stage-variable switch already configured**:

- **Clearpath DD100:** `dd100_ROS.usda`
- **NVIDIA Leatherback:** `leatherback_ROS.usd`
- **NVIDIA Carter v1:** `Carter_ROS.usd`
- **Forklift B:** `forklift_b_ROS.usd`
- **Unitree G1:** `G1_ROS.usd`
- **Unitree H1:** `h1_ROS.usd`
- **Idealworks iw.hub:** `iw_hub_ROS.usd`
- **AgileX LIMO:** `limo_ROS.usd`
- **TurtleBot3 Burger:** `turtlebot3_burger_ROS.usd`
- **UR10e with Robotiq 2F-140:** `ur10e_robotiq2f-140_ROS.usd`

Find these files under `Isaac/Samples/ROS2/Robots/` in the **Content** browser. These ROS samples start with **ROS on**.

Older copies of these assets can lack the ROS stage-variable setup. Franka is the authoring example in this tutorial; the steps above add the switch to your local copy.

### Toggle the ROS layer

1. Open one of the ROS sample files listed above. For the DD100, open `Isaac/Samples/ROS2/Scenario/dd100_ros_launch.usda` instead. If you followed the Franka authoring steps, open your saved `Franka/franka.usda`.
2. Enable `isaacsim.ros2.bridge` and `isaacsim.gui.stage_variables` in **Window > Extensions** if needed.
3. Click **Stop**, then open **Stage Features**, the layers-and-checkmark icon beside the PhysX/Newton selector.
4. Select or clear **ROS**. Confirm that the robot’s ROS graphs appear or disappear in the **Stage** tree, then click **Play**. The DD100 launch scene keeps its own clock graph regardless of this setting.
5. Click **Stop**, then save to keep the setting. For the Franka base authored here, leave ROS off before saving. **Undo** and **Redo** work while stopped.

**Use the ROS option in Stage Features while simulation is stopped.**

ROS off removes the optional graphs and releases their publishers and subscribers. The robot and its physics remain. The setting affects all referenced robots using the same `ROS` variable in the open stage, regardless of which prim is selected.

**ROS off**

**The links and joints remain. ROSGraph is absent.**

**ROS on**

**Enabling ROS restores the graph under the same robot.**

### Verify the Franka example

For the terminal checks, complete [ROS 2 installation](Installation.md) and source the ROS 2 tutorial workspace.

1. Reopen your saved `Franka/franka.usda` base. Confirm that ROS is off and the robot remains in the **Stage** tree.
2. Enable **ROS**, then click **Play**. In a terminal with your ROS 2 tutorial workspace sourced, run `ros2 run isaac_tutorials ros2_publisher.py`. Confirm that Franka moves; use `ros2 topic echo /joint_states` in another sourced terminal to inspect its joint states.
3. Click **Stop**, clear **Stage Features > ROS**, and click **Play** again: the robot stays present, but its ROS publishers and subscriptions are gone.
4. Click **Stop**, enable **ROS**, and click **Play**: messages and command handling return without duplicates.
5. Stop and restore the intended default before saving: off for the base, on for a ROS scene or sample. Reopen and check relative paths after copying the folder tree.

Use `ros2 topic info /joint_states --verbose` and `ros2 topic info /joint_command --verbose` to compare this robot’s publishers and subscriptions, allowing time for discovery. A shared topic can remain visible because another robot or external subscriber still uses it.

To edit the graphs later, stop simulation, enable **ROS**, and set `ros.usd` as **Authoring Layer** again. Save that layer and return to the base authoring layer before switching ROS off.

## Layer reference

**Note**

These steps start with new graphs. If graphs already exist in the base or sample, changing the authoring layer does not move them. Move their complete definitions and remove the old contributions before applying the setup; see the advanced reference below.

Keep the robot and its ROS graphs in separate layers:

| File | Purpose |
| --- | --- |
| Base robot USD | Keep geometry, rigging, physical sensors, and physics here. Default `ROS=false`. |
| `Payloads/Ros/ros.usd` | Hold the complete robot ROS graphs. Load this layer only when `ROS=true`. |

Keep `/clock`, the ground, and the environment in the scene. Preserve the robot’s existing paths and transforms. Turning ROS off must remove only the optional graphs.

**Advanced: author the USD layers**

Use [Layer Stack](Robot_Setup.md) to identify the layers and paths that author each graph. Move complete graph definitions, nodes, and connections into `Payloads/Ros/ros.usd` at the same prim paths. Remove their old definitions and graph-specific overrides from always-loaded layers.

Keep ancestor prims as `over` specifications and graphs/nodes as `def` specifications:

```usda
#usda 1.0
over "MyRobot"
{
    def OmniGraph "ROSGraph"
    {
        # Preserve the existing graph attributes and complete node definitions.
    }
}
```

This is a structure example, not a working graph. Keep physical robot definitions outside this layer. Re-anchor any moved relative asset paths to their new authoring layer; keep shared dependencies such as `Isaac/Sensors` reachable.

Merge this metadata into the base robot. Preserve its existing contents, other variables, and sublayers:

```usda
#usda 1.0
(
    expressionVariables = { bool ROS = false }
    subLayers = [
        @`if(defined("ROS"), if(${ROS}, "./Payloads/Ros/ros.usd"))`@
    ]
)
```

The expression must test the boolean value, not only `defined("ROS")`. The `Payloads` directory name is a convention; this expression authors a conditional sublayer.

For offline Python authoring, use `Sdf.Layer.expressionVariables` and `Sdf.Layer.subLayerPaths` for metadata. `Sdf.CopySpec` copies an authored graph subtree; it does not merge opinions from several layers. Check all contributing layers before removing original graph specifications with `Sdf.BatchNamespaceEdit`. Save and reopen the copied assets to verify composition. Binary `.usd` files need USD-aware tools.

**Script an existing ROS toggle**

In a running Kit stage, use the `SetStageVariable` command from `isaacsim.gui.stage_variables` with `stage`, `variable_name="ROS"`, and a boolean `value`. Stop simulation first and check that the root is writable with no session-layer ROS override. The command handles graph cleanup, restoration, and undo. Direct metadata edits on a live stage bypass that handling.

**Troubleshooting**

- **No ROS control:** enable the extension and check that a loaded layer contains an expression using `ROS`. A variable declaration alone is insufficient.
- **Disabled control:** stop simulation rather than pause; check the tooltip for a read-only root, session override, or non-boolean value.
- **Robot disappears:** its definition, reference, rigging, or required transform is incorrectly inside the conditional layer.
- **Graphs remain:** remove unconditional graph definitions and overrides; check that the condition tests the ROS value.
- **Cannot load a layer:** check relative paths and filename case from the layer that authors each dependency.

To use these joint graphs with [MoveIt 2](ROS_2.md), change the publisher topic to `/isaac_joint_states` and the subscriber topic to `/isaac_joint_commands` in the ROS layer. Reference the robot in a scene with ROS enabled and a scene-owned `/clock` publisher, then continue at the MoveIt launch step with your scene open. The tutorial’s **Load Sample Scene** action replaces the open stage.

---

<!-- page: ros2_tutorials/custom_interfaces/index | Custom Interfaces -->

# Custom Interfaces

---

<!-- page: ros2_tutorials/custom_interfaces/tutorial_ros2_generic_publisher_subscriber | ROS 2 Generic Publisher and Subscriber -->

# ROS 2 Generic Publisher and Subscriber

**Attention**

While filling out the **messagePackage** and **messageName** fields in the ROS 2 Publisher or Subscriber OmniGraph node **Property** panel, the field value may disappear after clicking outside the panel. If this occurs, re-enter the value. After re-entering, the value will persist and the autogenerated fields should appear.

## Learning Objectives

In this tutorial, we will:

- Have a brief discussion on the ROS 2 message types
- Publish a message of any type to a ROS 2 topic
- Subscribe to a ROS 2 topic of any message type

## Getting Started

If sourcing ROS 2 is a part of your `.bashrc` then Isaac Sim can be run directly.

**Prerequisite**

- Complete [ROS 2 installation](Installation.md).
- If using multiple systems, set the `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable as per instructions in [ROS 2 installation](Installation.md) before launching Isaac Sim, as well as any terminal where ROS messages will be sent or received, and ROS 2 Extension is enabled.

## ROS 2 Message Types

One of the main styles of communication interfaces of ROS 2 is the topic. Its use is oriented to send/receive messages of continuous data streams like robot state (`nav_msgs/msg/Odometry`), sensors (e.g: `sensor_msgs/msg/Imu`), among others.

You can list the available message types (for topics), for the current sourced ROS 2 distro (and workspace), using the following command in a new ROS 2-sourced terminal:

```bash
ros2 interface list --only-msgs
```

## Generic Publisher

**Basic Methodology:**

1. Go to **Window > Graph Editors > Action Graph** to create an Action Graph.
2. Add (and connect) the following OmniGraph nodes into the Action Graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.
- **ROS2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.
- **ROS2 Publisher** node to publish a message of any type to a ROS 2 topic.

3. Define, in the node **Property** panel, the message type following the next pattern: `messagePackage / messageSubfolder / messageName`. When a valid (existing) message type is defined, the node will reconfigure its input attributes in order to set the values to be published.

   **Note**

   The node input attributes reconfiguration in OmniGraph follows the next rules:

   - Fields of ROS 2 type embedded message (for example, `std_msgs/Header header`) are un-rolled in new attributes.
   - Fields of ROS 2 type array of embedded message (for example, `geometry_msgs/Point32[] points`) are treated as a unique attribute of type token array. Each token is encoded as JSON.

   **Hint**

   It is not necessary to play the simulation to (re)configure the node’s input attributes for different message types.

   Example of the node input attributes reconfiguration for different message types:

4. Connect outputs from other nodes or set values in the **Property** panel to the inputs to populate the data to be published.

5. Play the simulation to start publishing.

### Example: Publish Joint States

The following example shows how to publish to the topic `/joint_states`, using the ROS 2 message type `sensor_msgs/msg/JointState`, the joint states (positions, velocities and efforts) of a robot using the generic ROS2 Publisher node.

1. In a new stage, open the Franka robot asset by going to the Isaac Sim Content browser and clicking **Isaac Sim>Robots_Multiphysics>FrankaRobotics>FrankaPanda>franka>franka.usda**.
2. Go to **Window > Graph Editors > Action Graph** to create an Action Graph and add, connect and configure the following OmniGraph nodes into the Action Graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.

- **Isaac Read Simulation Time** node to retrieve current simulation time. Note: By default the simulation time increases monotonically, meaning regardless of whether simulation is stopped and re-played, the time will continue incrementing. This is mainly to prevent issues that might arise with the time jumping back when simulation resets. You can set `resetOnStop` to True if you would like the clock to start from 0 every time simulation is reset.

- **Isaac Time Splitter** node to split the current simulation time to fill the ROS 2 `std_msgs/Header header` message timestamp (expressed as seconds and nanoseconds).

- **Articulation State** node to get the robot articulation states (joint positions, velocities and efforts) to fill the `sensor_msgs/msg/JointState` message.

- **ROS2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.

- **ROS2 Publisher** node to publish a message of any type to a ROS 2 topic.

  Parameters:

  | Node | Input field | Value |
  | --- | --- | --- |
  | ROS2 Publisher | messagePackage | sensor_msgs |
  | messageName | JointState |  |
  | topicName | joint_states |  |
  | Articulation State | targetPrim | /panda |

1. Play the simulation to start publishing.

2. Use the following command in a new ROS 2-sourced terminal to observe the published messages:

   ```bash
   ros2 topic echo /joint_states
   ```

### Example: Publish Object Pose

The following example shows how to publish to the topic `/object_pose`, using the ROS 2 message type `geometry_msgs/msg/Pose`, the pose of an object using the generic ROS2 Publisher node.

1. In a new stage, create an object (Cube) using the **Create > Shape > Cube** menu. Then select the Cube (`/World/Cube`) and right click **Add > Physics > Rigid Body with Colliders Preset** to enable free-fall.
2. Go to **Window > Graph Editors > Action Graph** to create an Action Graph and add, connect and configure the following OmniGraph nodes into the Action Graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.

- **Read Prim Local Transform** node to get the local transform matrix of a prim.

- **Get Translation** node to get the translation component of a transform matrix.

- **Get Rotation Quaternion** node to get the rotation component (as quaternion) of a transform matrix.

- **Break 3-Vector** node for individual access to the components of a three-component vector.

- **Break 4-Vector** node for individual access to the components of a four-component vector.

- **ROS2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.

- **ROS2 Publisher** node to publish a message of any type to a ROS 2 topic.

  Parameters:

  | Node | Input field | Value |
  | --- | --- | --- |
  | ROS2 Publisher | messagePackage | geometry_msgs |
  | messageName | Pose |  |
  | topicName | object_pose |  |
  | Read Prim Local Transform | prim | /World/Cube |

1. Play the simulation to start publishing.

2. Use the following command in a new ROS 2-sourced terminal to observe the published messages:

   ```bash
   ros2 topic echo /object_pose
   ```

## Generic Subscriber

**Basic Methodology:**

1. Go to **Window > Graph Editors > Action Graph** to create an Action Graph.
2. Add (and connect) the following OmniGraph nodes into the Action Graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.
- **ROS2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.
- **ROS2 Subscriber** node to subscribe to a ROS 2 topic of any message type.

3. Define, in the node **Property** panel, the message type following the next pattern: `messagePackage / messageSubfolder / messageName`. When a valid (existing) message type is defined, the node will reconfigure its output attributes in order to get the subscription values.

   **Note**

   The node output attributes reconfiguration in OmniGraph follows the next rules:

   - Fields of ROS 2 type embedded message (for example, `std_msgs/Header header`) are un-rolled in new attributes.
   - Fields of ROS 2 type array of embedded message (for example, `geometry_msgs/Point32[] points`) are treated as a unique attribute of type token array. Each token is encoded as JSON.

   **Hint**

   It is not necessary to play the simulation to (re)configure the node’s output attributes for different message types.

   Example of the node output attributes reconfiguration for different message types:

4. Connect the node outputs to the inputs of other nodes to consume the received data.

5. Play the simulation to get subscriptions when they are available in the ROS 2 environment.

### Example: Subscribe to Object Pose

The following example shows how to create a subscription to the topic `/object_pose`, with the ROS 2 message type `geometry_msgs/msg/Pose`, to teleport an object to the received pose using the generic ROS2 Subscriber node.

1. In a new stage, create an object (Cube) using the **Create > Shape > Cube** menu.
2. Go to **Window > Graph Editors > Action Graph** to create an Action Graph and add, connect, and configure the following OmniGraph nodes into the Action Graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.

- **Read Prim Local Transform** node to get the local transform matrix of a prim.

- **Write Prim Local Transform** node to set the local transform matrix of a prim.

- **Set Translation** node to set the translation component of a transform matrix.

- **Set Rotation** node to set the rotation component of a transform matrix.

- **Make 3-Vector** node to create a three-component vector from individual components.

- **Make 4-Vector** node to create a four-component vector from individual components.

- **ROS2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.

- **ROS2 Subscriber** node to subscribe to a ROS 2 topic of any message type.

  Parameters:

  | Node | Input field | Value |
  | --- | --- | --- |
  | ROS2 Subscriber | messagePackage | geometry_msgs |
  | messageName | Pose |  |
  | topicName | object_pose |  |
  | Read Prim Local Transform | prim | /World/Cube |
  | Write Prim Local Transform | prim | /World/Cube |

1. Play the simulation to get subscriptions when they are available in the ROS 2 environment.

2. Use the following command in a new ROS 2-sourced terminal to teleport the object in Isaac Sim to the specified pose:

   ```bash
   ros2 topic pub -1 /object_pose geometry_msgs/msg/Pose "{position: {x: 1, y: 2, z: 3}, orientation: {x: 0.4619398, y: 0.1913417, z: 0.4619398, w: 0.7325378}}"
   ```

## Summary

In this tutorial we learned how to publish any available message type to a ROS 2 topic as well as how to subscribe to a ROS 2 topic of any available message type.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Generic Server and Client](ROS_2.md) to learn how to operate any ROS 2 servers from Isaac Sim.

---

<!-- page: ros2_tutorials/custom_interfaces/tutorial_ros2_generic_server_client | ROS 2 Generic Server and Client -->

# ROS 2 Generic Server and Client

**Attention**

While filling out the **messagePackage** and **messageName** fields in the ROS 2 Server or Client OmniGraph node **Property** panel, the field value may disappear after clicking outside the panel. If this occurs, re-enter the value. After re-entering, the value will persist and the autogenerated fields should appear.

## Learning Objectives

In this example, you learn how to use Isaac Sim to:

- Receive a ROS 2 message of any type and respond using generic server nodes
- Send a ROS 2 message of any type and receive the response using generic client nodes

## Getting Started

If sourcing ROS 2 is a part of your `.bashrc` then Isaac Sim can be run directly.

**Prerequisite**

- Complete [ROS 2 installation](Installation.md).
- If using multiple systems, set the `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable, as per instructions in [ROS 2 installation](Installation.md) before launching Isaac Sim, and set it in any terminal where ROS messages will be sent or received and the ROS 2 Extension is enabled.

## ROS 2 Message Types

See [ROS 2 Generic Publisher and Subscriber](ROS_2.md) for background information about ROS 2 topics and message types. Generic services (server and client) build on a similar communication style. Generic server and client nodes allow sending and receiving of any ROS messages when the underlying message type and ROS package are defined. To review all existing services in your environment use the following:

```bash
ros2 interface list --only-srvs
```

You can review the actual service configuration in your ROS distro under the `share/packageName/srv/serviceName` subdirectory (for example, `share/std_srvs/srv/SetBool` for `std_srvs/srv/SetBool` service). The service configuration file is comprised of two sections:

- The first section defines the *request* message sent by a client and received by the server.
- The second section defines the *response* message that is sent by the server and received by the client.

## Generic Server

**Basic Methodology:**

1. Go to **Window > Graph Editors > Action Graph** to create an Action Graph.
2. Add (and connect) the following OmniGraph nodes into the Action Graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.
- **ROS2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.
- **ROS2 Service Server Request** node to receive a ROS 2 service request message of any type.
- **ROS2 Service Server Response** node to respond to a ROS 2 service request message of any type.

3. Make the following connections:

- Connecting the `Server Handle` output property of the **ROS2 Service Server Request** to `Server Handle` input property of **ROS2 Service Server Response** ensures that the two nodes share the same server.
- Connecting the `On received` output execution property of the **ROS2 Service Server Request** to `On received` input property of **ROS2 Service Server Response** ensures that the server sends responses only when a request is received.

4. After connecting playback tick node to the request node and the context node to both request and response nodes, verify that the graph is similar to:

5. **In the node **Property** panel define the message type using this pattern: `messagePackage / messageSubfolder / messageName`.**

   When a valid (existing) message type is defined, the node will reconfigure its input/output attributes to set the values to be received/sent.

   **Note**

   - You must enter the same message fields for both **ROS2 Service Server Request** and **ROS2 Service Server Response** nodes that are connected through their server handle. For example, for a service such as `std_srvs/srv/SetBool`, the `messagePackage` will be `std_srvs`, `messageSubfolder` will be *srv*, and `messageName` must be `SetBool`.
   - The *outputs* of the **ROS2 Service Server Request** will include the service *request* fields whereas the *inputs* of the **ROS2 Service Server Response** will include the service *response* fields.

   **Hint**

   It is not necessary to play the simulation to (re)configure the node’s input attributes for different message types.

   Example of how the **ROS2 Service Server Request** node *outputs* will reconfigure to include the *Request* fields:

   Example of how the **ROS2 Service Server Response** node *inputs* will reconfigure to include the *Response* fields:

6. You can also modify the default **Service Name** property of **ROS2 Service Server Request** node in the **Property** panel of the node. The client must use the same name to communicate with this server.

**Example:**

After following the above step the Final configuration of our example server is the following:

1. Play the simulation. The server must be ready to receive requests.

2. Use your values for the input fields of the **ROS2 Service Server Response**, with a sample message to be sent back to the client and status bool data.

3. In a separate terminal, source ROS, and issue the following command. This will send a request of type `example_interfaces/srv/SetBool` from a ROS client with a `True` bool data field to the server with the service name of `/service_name`.

   ```bash
   ros2 service call /service_name std_srvs/srv/SetBool "{data: true}"
   ```

   Validate that it returns the server response you provided in the server node, for example:

   ```bash
   requester: making request: std_srvs.srv.SetBool_Request(data=True)
   
   response:
   std_srvs.srv.SetBool_Response(success=True, message='Sample response message')
   ```

   where `Sample response message` is the sample message you entered in the `Response Message` of the **ROS2 Service Server Response** node.

## Generic Client

**Basic Methodology:**

To add a generic client

1. Go to **Window > Graph Editors > Action Graph** to create an Action Graph.
2. Add (and connect) the following OmniGraph nodes into the Action Graph:

- **On Playback Tick** node to execute other graph nodes every simulation frame.
- **ROS2 Context** node to create a context using either the given Domain ID or the `ROS_DOMAIN_ID` environment variable.
- **ROS2 Service Client** node to send a ROS 2 request message of any type and receive a response message of any type.

3. **In the node **Property** panel define the message type following this pattern: `messagePackage / messageSubfolder / messageName`.**

   **ROS2 Service Client** node inputs and outputs will reconfigure according to the service configuration selected by you. The inputs include the service request fields. The outputs include the response field. For instance, for a service, such as `std_srvs/srv/SetBool`, the messagePackage is `std_srvs`, `messageSubfolder` is `srv`, and `messageName` must be `SetBool`. When a valid and existing message type is defined, the node will reconfigure its input/outputs attributes. Below is an example of how the **ROS2 Service Client** node *inputs/outputs* reconfigure to include the *Request/Response* fields:

4. After you play the simulation the client will start making requests according to its input data/fields. The server response is accessible from the node’s outputs.

**Example:**

Reconfigure the previous OmniGraph example to include the client node in the same graph. This will enable you to send requests from within the OmniGraph using the client node instead of the terminal.

1. Create a graph as follows:
2. Play the simulation. The client and server nodes are both sending and receiving request and response messages.
3. Select the **ROS2 Service Server Response** and modify the response message of the server in the `Response Message` field of the input.
4. Select the **ROS2 Service Client** node and verify that the client node is receiving the response you provided in the server node.

## Summary

In this tutorial you learned how to reconfigure the generic server and client nodes to send and receive any ROS 2 messages in Isaac Sim.

### Next Steps

Continue on to the next tutorial, [ROS 2 Service for Manipulating Prims Attributes](ROS_2.md) to learn how to create ROS 2 services to list prims and their attributes, as well as to read and write a specific prim attribute.

---

<!-- page: ros2_tutorials/custom_interfaces/tutorial_ros2_prim_service | ROS 2 Service for Manipulating Prims Attributes -->

# ROS 2 Service for Manipulating Prims Attributes

## Learning Objectives

In this tutorial, you:

- Have a brief discussion on the Isaac Sim ROS 2 service message types for manipulating prim attributes.
- Create ROS 2 services to list prims and their attributes, as well as to read and write a specific prim attribute.

## Getting Started

If sourcing ROS 2 is a part of your `.bashrc` then Isaac Sim can be run directly.

**Prerequisite**

- Complete [ROS 2 installation](Installation.md).

- If using multiple systems, set the `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable as per instructions in [ROS 2 installation](Installation.md) before launching Isaac Sim, as well as any terminal where ROS messages will be sent or received, and ROS 2 Extension is enabled.

- The Isaac Sim ROS 2 Workspace (with the `isaac_ros2_messages` ROS 2 package) built and sourced in the terminal where the service will be called. Refer to [Build the ROS workspace](Installation.md) for more details.

  **Note**

  Isaac Sim already has this service included as part of the internal ROS 2 bridge libraries.

## Service Message Types

The ROS2 Service Prim node provides four services with the following message types:

- Get all prim path (and types) under a specific path

  `isaac_ros2_messages/srv/GetPrims`

  ```bash
  string path             # get prims at path
  ---
  string[] paths          # list of prim paths
  string[] types          # prim type names
  bool success            # indicate a successful execution of the service
  string message          # informational, for example, for error messages
  ```

- Get all attribute names and types for a specific prim

  `isaac_ros2_messages/srv/GetPrimAttributes`

  ```bash
  string path             # prim path
  ---
  string[] names          # list of attribute base names (name used to Get or Set an attribute)
  string[] displays       # list of attribute display names (name displayed in Property tab)
  string[] types          # list of attribute data types
  bool success            # indicate a successful execution of the service
  string message          # informational, for example, for error messages
  ```

- Get a prim attribute type and values

  `isaac_ros2_messages/srv/GetPrimAttribute`

  ```bash
  string path             # prim path
  string attribute        # attribute name
  ---
  string value            # attribute value (as JSON)
  string type             # attribute type
  bool success            # indicate a successful execution of the service
  string message          # informational, for example, for error messages
  ```

- Set a prim attribute value

  `isaac_ros2_messages/srv/SetPrimAttribute`

  ```bash
  string path             # prim path
  string attribute        # attribute name
  string value            # attribute value (as JSON)
  ---
  bool success            # indicate a successful execution of the service
  string message          # informational, for example, for error messages
  ```

**Note**

Prim attributes are read and write as JSON (applied directly to the data, without keys). Arrays, vectors, matrices and other numeric containers (for example: `pxr.Gf.Vec3f`, `pxr.Gf.Matrix4d`, and `pxr.Gf.Quatd`) are interpreted as a list of numbers (row first).

## Manipulating Prims Attributes

The following example shows how to list the prims and attributes, as well as read and write the pose of an object in the stage using the ROS2 Service Prim node.

**Note**

Make sure the Isaac Sim ROS 2 Workspace (with the `isaac_ros2_messages` ROS 2 package) is built and sourced in the terminal where the service will be called. See [Build the ROS workspace](Installation.md) for more details. Isaac Sim already has this service included as part of the internal ROS 2 bridge libraries.

1. In a new stage, create an object (Cube) using the **Create > Shape > Cube** menu.

2. Go to **Window > Graph Editors > Action Graph** to create an Action Graph and add, connect and configure the following OmniGraph nodes into the Action Graph:

3. Play the simulation to start the services.

4. Use the following command in a new ROS 2 sourced terminal to:

   - List the available services:
   
     ```bash
     ros2 service list
     ```
   
   - Get all child prim paths and types under the prim `/World`:
   
     ```bash
     ros2 service call /get_prims isaac_ros2_messages/srv/GetPrims "{path: /World}"
     ```
   
   - Get all the attribute names and types for the Cube (`/World/Cube`) prim:
   
     ```bash
     ros2 service call /get_prim_attributes isaac_ros2_messages/srv/GetPrimAttributes "{path: /World/Cube}"
     ```
   
   - Get the pose (position and orientation) of the Cube (`/World/Cube`) prim:
   
     ```bash
     # get position
     ros2 service call /get_prim_attribute isaac_ros2_messages/srv/GetPrimAttribute "{path: /World/Cube, attribute: xformOp:translate}"
     # get orientation (quaternion: wxyz)
     ros2 service call /get_prim_attribute isaac_ros2_messages/srv/GetPrimAttribute "{path: /World/Cube, attribute: xformOp:orient}"
     ```
   
   - Set the new pose (position and orientation) of the Cube (`/World/Cube`) prim:
   
     ```bash
     # set position
     ros2 service call /set_prim_attribute isaac_ros2_messages/srv/SetPrimAttribute "{path: /World/Cube, attribute: xformOp:translate, value: [1, 2, 3]}"
     # set orientation (quaternion: wxyz)
     ros2 service call /set_prim_attribute isaac_ros2_messages/srv/SetPrimAttribute "{path: /World/Cube, attribute: xformOp:orient, value: [0.7325378, 0.4619398, 0.1913417, 0.4619398]}"
     ```

## Summary

In this tutorial you learned how to create ROS 2 services to list prims and their attributes, as well as to read and write a specific prim attribute.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Python Custom Messages](ROS_2.md).

---

<!-- page: ros2_tutorials/custom_interfaces/tutorial_ros2_custom_message_python | ROS 2 Python Custom Messages -->

# ROS 2 Python Custom Messages

**Note**

ROS 2 Python Custom Messages with Isaac Sim is fully supported on Linux. On Windows (WSL), this workflow is not supported. On Windows with Pixi-based installation, this workflow is supported.

## Learning Objectives

In this example, you learn how to use ROS 2 `rclpy` Python interface with Isaac Sim for a custom message.

## Getting Started

**Prerequisite**

- Basic understanding of [building ROS 2 packages](https://docs.ros.org/en/jazzy/Tutorials/Beginner-Client-Libraries/Custom-ROS2-Interfaces.html).
- ROS 2 workspace built and sourced. See [Build the ROS workspace](Installation.md) for setup steps.

## Using Custom Messages with Python

Build custom ROS 2 interfaces with Python 3.12 so that Isaac Sim can import them through `rclpy`. This tutorial uses the `custom_message` package from the [Isaac Sim ROS Workspace](https://github.com/isaac-sim/IsaacSim-ros_workspaces). This repository contains a custom message under `custom_message/msg/SampleMsg.msg` with the following definition:

```bash
std_msgs/String my_string
int64 my_num
```

To add your own interface package, place it alongside `custom_message` in the workspace for your ROS distribution:

**Linux**

- On Ubuntu 24.04, use `jazzy_ws/src`. Build and source the native Jazzy workspace using [Build the ROS workspace](Installation.md).
- On Ubuntu 26.04, use `lyrical_ws/src`. Build the host-matching Docker environment with your package and source its Python 3.12 underlay and overlay in the simulator terminal. The native Lyrical Debian packages use Python 3.14 for external nodes. See [Choose a Lyrical workflow on Linux](Installation.md).

**Windows (Command Prompt)**

Use `jazzy_ws\src` with the Jazzy Pixi workflow in [Build the ROS workspace](Installation.md).

Using the `custom_message` package with Python in Isaac Sim:

**Script Editor**

Launch Isaac Sim with the workspace containing `custom_message` as described in [Launch the simulator](Installation.md).

Open the **Script Editor** and type:

```python
import rclpy
from custom_message.msg import SampleMsg

# Create message
sample_msg = SampleMsg()

# assign data in the string part and integer part of the message
sample_msg.my_string.data = "hello from Isaac Sim!"
sample_msg.my_num = 23

print("Message assignment completed!")
```

Press **Run** and verify that the `Message assignment completed` is logged on your console. This indicates that the message import and interaction was successful.

**Standalone Python Scripts**

You can use a standalone Python script to enable the ROS 2 bridge and import your `custom_message`. Navigate to your Isaac Sim installation directory and create a file named `ros2_custom_message.py`, paste the following content into it:

```python
import carb
from isaacsim import SimulationApp

simulation_app = SimulationApp({"renderer": "RayTracedLighting", "headless": True})

import omni
from isaacsim.core.utils.extensions import enable_extension

# enable ROS 2 bridge extension
enable_extension("isaacsim.ros2.bridge")
simulation_app.update()

# Make the rclpy imports
import rclpy
from custom_message.msg import SampleMsg

# Create message
sample_msg = SampleMsg()

# assign data in the string part and integer part of the message
sample_msg.my_string.data = "hello from Isaac Sim!"
sample_msg.my_num = 23

print("Message assignment completed!")
```

**Linux**

Run the script from the terminal where you sourced the Python 3.12 workspace. Adjust the path to match your simulator installation.

```bash
~/isaacsim/python.sh ~/isaacsim/ros2_custom_message.py
```

**Windows (Command Prompt)**

With Jazzy Pixi, keep the Zenoh router running. In a clean Command Prompt outside Pixi, activate the custom package overlay and run the script. Adjust the paths to match your workspace and your simulator installation. See [Standalone Python scripts](Installation.md).

```winbatch
call "C:\IsaacSim-ros_workspaces\jazzy_ws\install\local_setup.bat"
"C:\isaacsim\python.bat" "C:\isaacsim\ros2_custom_message.py"
```

Verify that `Message assignment completed` is logged on your console. This indicates that the message import and interaction was successful.

## Summary

This tutorial covered the following topics:

1. Building a ROS 2 custom message package with `Python 3.12`
2. Using the custom message with `rclpy` in Isaac Sim
3. Overview of steps to build and use your own custom message package with `rclpy` and Isaac Sim

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Python Custom OmniGraph Node](ROS_2.md).

---

<!-- page: ros2_tutorials/custom_interfaces/tutorial_ros2_custom_omnigraph_node_python | ROS 2 Python Custom OmniGraph Node -->

# ROS 2 Python Custom OmniGraph Node

## Learning Objectives

This is an optional, advanced tutorial where you will learn how to

- Use ROS 2 *rclpy* Python interface with Isaac Sim
- Create a basic custom OmniGraph Python node (using the [Isaac Sim VS Code Edition](https://marketplace.visualstudio.com/items?itemName=NVIDIA.isaacsim-vscode-edition)) that can subscribe to a topic (with message type `std_msgs/msg/Int32`) and output the Fibonacci computation of the published number.

## Getting Started

**Prerequisite**

- Completed [ROS 2 installation](Installation.md): installed ROS 2, enabled the ROS 2 extension, and built or sourced the ROS 2 workspace required by the tutorial.
- Completed the tutorial for writing custom Python nodes: [Custom Python Nodes](Omnigraph.md)

## Creating the ROS 2 Custom OmniGraph Python Node Template

1. Go to *Template > Extension* in the **Isaac Sim VS Code Edition** (VS Code extension) to open a wizard to create a new Isaac Sim extension.

   Take action on the following fields:

   - **Ext. name:** Set to `custom.python.ros2_node`
   - **Ext. path:** Define the target path where the extension will be created.
   - **Ext. title:** Set to `ROS 2 Python Custom OmniGraph Node`
   - **Ready-to-use extension:** Check it to create a ready-to-use extension in Python.
   - **OmniGraph node:** Check it to generate OmniGraph-specific files/folders when creating the extension.

2. Edit the extension configuration file (`custom.python.ros2_node/config/extension.toml`) to add the Isaac Sim’s ROS 2 Bridge extension as a dependency (under `[dependencies]`)

   ```toml
   [dependencies]
   "isaacsim.ros2.bridge" = {}
   ```

3. Edit the OmniGraph definition file (`OgnCustomPythonRos2NodePy.ogn` located in the `custom.python.ros2_node/custom/python/ros2_node/ogn/python/nodes` folder) with the following specification.

   This specification defines an OmniGraph node with two inputs (the input execution trigger, and the topic name to subscribe to (a string)) and two outputs (the output execution trigger, and the computed Fibonacci number (an integer)).

   **Hint**

   Visit the [OGN Reference Guide](https://docs.omniverse.nvidia.com/kit/docs/omni.graph.docs/latest/dev/ogn/ogn_reference_guide.html) for a detailed guide to the syntax of `.ogn` files. Visit OmniGraph’s [Attribute Data Types](https://docs.omniverse.nvidia.com/kit/docs/omni.graph.docs/latest/dev/ogn/attribute_types.html) for more details about the supported attribute data types for inputs and outputs.

   ```json
   {
       "CustomPythonRos2NodePy": {
           "version": 1,
           "language": "python",
           "icon": "icons/icon.svg",
           "uiName": "Custom Python ROS 2 Node",
           "description": [
               "This node subscribes to a ROS 2 topic (with message type 'std_msgs/msg/Int32') and computes and outputs the Fibonacci number"
           ],
           "categoryDefinitions": "config/CategoryDefinition.json",
           "categories": ["extension:Category"],
           "inputs": {
               "execIn": {
                   "type": "execution",
                   "description": "Input execution trigger"
               },
               "topic": {
                   "type": "string",
                   "uiName": "Subscription topic",
                   "description": "Topic to subscribe to",
                   "default": "/number"
               }
           },
           "outputs": {
               "execOut": {
                   "type": "execution",
                   "description": "Output execution trigger"
               },
               "fibonacci": {
                   "type": "uint64",
                   "uiName": "Fibonacci",
                   "description": "Computed Fibonacci number"
               }
           }
       }
   }
   ```

4. Edit the OmniGraph Python source code file (`OgnCustomPythonRos2NodePy.py` located in the `custom.python.ros2_node/custom/python/ros2_node/ogn/python/nodes` folder) with the following content.

   The code is self-commented enough. Basically, the `OgnCustomPythonRos2NodePyInternalState` class handles the communication with ROS. It creates the ROS 2 node, the subscription and handles the received messages. On the other hand, the `OgnCustomPythonRos2NodePy` class implements the custom OmniGraph node. It computes and sets the outputs according to the input values and the internal state.

   ```python
   import omni.graph.core
   import rclpy
   import std_msgs.msg
   from custom.python.ros2_node.ogn.OgnCustomPythonRos2NodePyDatabase import OgnCustomPythonRos2NodePyDatabase
   from isaacsim.core.nodes import BaseResetNode
   
   
   class OgnCustomPythonRos2NodePyInternalState(BaseResetNode):
       """Convenience class for maintaining per-node state information.
   
       It inherits from ``BaseResetNode`` to do custom reset operation when the timeline is stopped."""
   
       def __init__(self):
           """Instantiate the per-node state information"""
           self._data = None
           self._ros2_node = None
           self._subscription = None
           # call parent class to set up timeline event for custom reset
           super().__init__(initialize=False)
   
       @property
       def data(self):
           """Get received data, and clean it after reading"""
           tmp = self._data
           self._data = None
           return tmp
   
       def _callback(self, msg):
           """Function that is called when a message is received by the subscription."""
           self._data = msg.data
   
       def initialize(self, node_name, topic_name):
           """Intitialize ROS 2 node and subscription."""
           try:
               rclpy.init()
           except:
               pass
           # create ROS 2 node
           if not self._ros2_node:
               self._ros2_node = rclpy.create_node(node_name=node_name)
           # create ROS 2 subscription
           if not self._subscription:
               self._subscription = self._ros2_node.create_subscription(
                   msg_type=std_msgs.msg.Int32, topic=topic_name, callback=self._callback, qos_profile=10
               )
           self.initialized = True
   
       def spin_once(self, timeout_sec=0.01):
           """Do ROS 2 work to take an incoming message from the topic, if any."""
           rclpy.spin_once(self._ros2_node, timeout_sec=timeout_sec)
   
       def custom_reset(self):
           """On timeline stop, destroy ROS 2 subscription and node."""
           if self._ros2_node:
               self._ros2_node.destroy_subscription(self._subscription)
               self._ros2_node.destroy_node()
   
           self._data = None
           self._ros2_node = None
           self._subscription = None
           self.initialized = False
   
           rclpy.try_shutdown()
   
   
   class OgnCustomPythonRos2NodePy:
       """The OmniGraph node class"""
   
       @staticmethod
       def fibonacci(n):
           """Compute the Fibonacci sequence value for the given number iteratively"""
           if n <= 0:
               return 0
           elif n == 1:
               return 1
           a, b = 0, 1
           for _ in range(2, n + 1):
               a, b = b, a + b
           return b
   
       @staticmethod
       def internal_state():
           """Get per-node state information."""
           return OgnCustomPythonRos2NodePyInternalState()
   
       @staticmethod
       def compute(db) -> bool:
           """Compute the output based on inputs and internal state."""
           state = db.per_instance_state
   
           try:
               # check if state (ROS 2 node and subscriber is initialized)
               if not state.initialized:
                   state.initialize(node_name="custom_python_ros2_node", topic_name=db.inputs.topic)
               # spin state to take incoming messages
               state.spin_once()
   
               # cache incomming data
               number = state.data
               if number is not None:
                   # compute the Fibonacci sequence value for the given number
                   value = OgnCustomPythonRos2NodePy.fibonacci(number)
                   # check for uint64 overflow
                   if value > 2**64:
                       db.log_warn(f"Fibonacci number {number} exceeds uint64's storage capacity")
                       return False
                   # output value and trigger output execution
                   db.outputs.fibonacci = value
                   db.outputs.execOut = omni.graph.core.ExecutionAttributeState.ENABLED
           except Exception as e:
               db.log_error(f"Computation error: {e}")
               return False
           return True
   
       @staticmethod
       def release(node):
           """Release per-node state information."""
           try:
               state = OgnCustomPythonRos2NodePyDatabase.per_instance_internal_state(node)
           except Exception as e:
               return
           # reset state
           state.reset()
           state.initialized = False
   ```

## Running the Custom OmniGraph Node

**Warning**

The custom extension must first be activated for the OmniGraph node to be available.

Open the extension manager using the *Window > Extensions* menu and search for the `custom.python.ros2_node` extension to enable it.

1. In a new stage, go to *Window > Graph Editors > Action Graph* to create an Action Graph and add, connect and configure the following OmniGraph nodes into the Action Graph:

   - **On Playback Tick** node to execute other graph nodes every simulation frame.
   - **Custom Python ROS 2 Node** custom node.
   - **To String** node to convert the output of our custom node to a string.
   - **Print Text** node to display the output of our custom node (as string) to the viewport or terminal. Edit this node’s properties, in the *Property* panel, and check the *To Screen* attribute to display the text in the viewport.

2. Play the simulation

3. In a new ROS 2-sourced terminal, run the next command to publish a number to the `/number` topic.

   ```bash
   ros2 topic pub -1 /number std_msgs/msg/Int32 "{data: 10}"
   ```

4. After messages are being received from the topic, the Fibonacci number will appear in the top-left corner of the viewport. If no new values are received, the display will fade over time.

   **Note**

   To view the values in the Isaac Sim console, you can edit the *Print Text* node properties and uncheck the *To Screen* attribute and set the *Log Level* attribute to *Warning*.

5. Publish a different number using the previous ROS 2 topic command and notice the change in Isaac Sim.

## Summary

This tutorial covered the following topics:

1. Creating a custom OmniGraph Python node in an extension.
2. Using *rclpy* interface to create a ROS 2 node within a custom OmniGraph node to subscribe to a topic, perform the Fibonacci computation and trigger downstream nodes when the computed OmniGraph output is ready.

### Next Steps

Continue on to the next tutorial in our ROS 2 Tutorials series, [ROS 2 Custom C++ OmniGraph Node](ROS_2.md).

---

<!-- page: ros2_tutorials/custom_interfaces/tutorial_ros2_omnigraph_cpp_node | ROS 2 Custom C++ OmniGraph Node -->

# ROS 2 Custom C++ OmniGraph Node

## Learning Objectives

In this example, you learn how to:

- Write a custom C++ OmniGraph node to use with Isaac Sim.

**Note**

This tutorial is supported only on Linux with ROS 2 Jazzy.

## Getting Started

**Prerequisite**

- Basic understanding of [building ROS 2 packages](https://docs.ros.org/en/jazzy/Tutorials/Beginner-Client-Libraries/Custom-ROS2-Interfaces.html).

## Building a Custom Message Package

To use our custom message with Isaac Sim, you must build the custom message package with ROS 2. Follow the custom message sample in the official ROS 2 documentation. The definition of the message (`Sphere.msg` file) is:

```bash
geometry_msgs/Point center
float64 radius
```

Follow the instructions on the ROS 2 Jazzy Documentation for [Creating custom msg and srv files](https://docs.ros.org/en/jazzy/Tutorials/Beginner-Client-Libraries/Custom-ROS2-Interfaces.html).

**Note**

You only need to complete the steps up to subsection [6. Confirm msg and srv creation](https://docs.ros.org/en/jazzy/Tutorials/Beginner-Client-Libraries/Custom-ROS2-Interfaces.html#confirm-msg-and-srv-creation).

**Important**

Follow the package and message naming terminology provided in the official tutorials; it is important when you build your own C++ OmniGraph nodes.

## Setting Up the Extension C++ Template

To use the custom ROS 2 OmniGraph nodes, you must build your own extension, which contains the necessary C++ code. For this purpose, we are going to use the [Isaac Sim](https://github.com/isaac-sim/IsaacSim) repository.

1. Clone and build the Isaac Sim repository from GitHub by following the instructions described in the [Quick Start](https://github.com/isaac-sim/IsaacSim?tab=readme-ov-file#quick-start) section.

   Ensure that the `isaac-sim.sh` script, located in the `_build/linux-*/release` folder, works as expected.

2. Create a new *Isaac Sim OmniGraph Node Extension* template using the `./repo.sh template new` command.

   Select (with the arrow keys) or fill in the prompts with the following values:

   - **? Do you accept the governing terms?** `Yes`
   - **? Select what you want to create with arrow keys:** `Extension`
   - **? Select desired template with arrow keys:** `[isaacsim-omnigraph-extension]: Isaac Sim OmniGraph Node Extension`
   - **? Enter name of extension [name-spaced, lowercase, alphanumeric]:** `custom.cpp.ros2_node`
   - **? Enter title:** `ROS 2 C++ Custom OmniGraph Node`
   - **? Enter version:** `0.1.0`
   - **? Enter description:** `A new Isaac Sim OmniGraph node extension.`
   - **? Enter category:** `Simulation`

   After answering the prompts, the template will be created in the `source/extensions/custom.cpp.ros2_node` path.

3. Edit the `deps/kit-sdk-deps.packman.xml` file to add the following lines at the end, before the `</project>` closing tag:

   ```bash
   <dependency name="system_ros" linkPath="../_build/target-deps/system_ros" tags="${config}">
       <source path="<FULL_PATH_TO_THE_ROS_2_INSTALL>" />
   </dependency>
   
   <dependency name="additional_ros_workspace" linkPath="../_build/target-deps/additional_ros" tags="${config}">
       <source path="<FULL_PATH_TO_WORKSPACE_CREATED_ABOVE>/install/tutorial_interfaces" />
   </dependency>
   ```

   Update the source `path` according to your local setup. For example:

   - `<FULL_PATH_TO_THE_ROS_2_INSTALL>`: `/opt/ros/jazzy`
   - `<FULL_PATH_TO_WORKSPACE_CREATED_ABOVE>`: `/home/user/ros2_ws`

   This ensures that the `premake5.lua` file can find the relevant ROS 2 headers and libraries on your system. These are needed for building your custom nodes.

4. Edit the `source/extensions/custom.cpp.ros2_node/premake5.lua` file to include the headers and libraries of the custom message package.

   Extend the `includedirs` definition (under the `-- C++ Carbonite plugin` section) to include system level ROS includes and the additional sourced ROS workspace includes. Add the `libdirs` and `links` definitions to link against the ROS 2 C API libs and the custom message with its libs.

   ```lua
   includedirs {
       "%{root}/source/extensions/custom.cpp.ros2_node/include",
       -- System level ROS includes
       "%{target_deps}/system_ros/include/builtin_interfaces",
       "%{target_deps}/system_ros/include/geometry_msgs",
       "%{target_deps}/system_ros/include/rcl",
       "%{target_deps}/system_ros/include/rcl_yaml_param_parser",
       "%{target_deps}/system_ros/include/rcutils",
       "%{target_deps}/system_ros/include/rmw",
       "%{target_deps}/system_ros/include/rosidl_dynamic_typesupport",
       "%{target_deps}/system_ros/include/rosidl_runtime_c",
       "%{target_deps}/system_ros/include/rosidl_typesupport_interface",
       "%{target_deps}/system_ros/include/service_msgs",
       "%{target_deps}/system_ros/include/std_msgs",
       "%{target_deps}/system_ros/include/type_description_interfaces",
       -- Additional sourced ROS workspace includes
       "%{target_deps}/additional_ros/include/tutorial_interfaces",
   }
   
   libdirs {
       -- System level ROS libraries
       "%{target_deps}/system_ros/lib",
       -- Additional sourced ROS workspace libraries
       "%{target_deps}/additional_ros/lib",
   }
   
   links{
       --  Minimal ROS 2 C API libs needed for your nodes to work
       "rosidl_runtime_c", "rcutils", "rcl", "rmw",
       -- Add dependencies of the custom message with its libs
       "geometry_msgs__rosidl_typesupport_c", "geometry_msgs__rosidl_typesupport_c",
       "tutorial_interfaces__rosidl_typesupport_c", "tutorial_interfaces__rosidl_generator_c",
   }
   ```

5. Create the `ROS2CustomMessageNode.ogn` definition file and the `ROS2CustomMessageNode.cpp` source code file with the following specification in the `source/extensions/custom.cpp.ros2_node/nodes` folder.

   ROS2CustomMessageNode.ogn

   ```json
   {
       "ROS2CustomMessageNode": {
           "version": 1,
           "icon": "icons/isaac-sim.svg",
           "description": [
               "This node publishes a custom message with a ROS 2 OG node"
           ],
           "metadata": {
               "uiName": "ROS2 Publish Custom Message"
           },
           "categories": ["tutorials"],
           "inputs": {
               "execIn": {
                   "type": "execution",
                   "description": "The input execution port."
               },
   
               "publishCenter": {
                   "type": "float[3]",
                   "description": "Center co-ordinates to publish in order [x, y, z]",
                   "default" : [0.0, 0.0, 0.0]
               },
   
               "publishRadius": {
                   "type": "float",
                   "description": "Value of radius to publish",
                   "default" : 1.5
               }
           }
       }
   }
   ```

   ROS2CustomMessageNode.cpp

   ```c++
   // SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   // SPDX-License-Identifier: Apache-2.0
   //
   // Licensed under the Apache License, Version 2.0 (the "License");
   // you may not use this file except in compliance with the License.
   // You may obtain a copy of the License at
   //
   // http://www.apache.org/licenses/LICENSE-2.0
   //
   // Unless required by applicable law or agreed to in writing, software
   // distributed under the License is distributed on an "AS IS" BASIS,
   // WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   // See the License for the specific language governing permissions and
   // limitations under the License.
   
   #include <ROS2CustomMessageNodeDatabase.h>
   #include <string>
   
   // In this example, we will publish a string message with an OmniGraph Node
   #include "tutorial_interfaces/msg/sphere.h"
   
   // ROS includes for creating nodes, publishers etc.
   #include "rcl/rcl.h"
   
   // Helpers to explicit shorten names you know you will use
   using omni::graph::core::Type;
   using omni::graph::core::BaseDataType;
   
   
   class ROS2CustomMessageNode
   {
   public:
       static bool compute(ROS2CustomMessageNodeDatabase& db)
       {
           auto& state = db.internalState<ROS2CustomMessageNode>();
   
           if(!state.pub_created)
           {
               state.context = rcl_get_zero_initialized_context();
               state.init_options = rcl_get_zero_initialized_init_options();
               state.allocator = rcl_get_default_allocator();
               rcl_ret_t rc;
               // create init_options
               rc = rcl_init_options_init(&state.init_options, state.allocator);
               if (rc != RCL_RET_OK)
               {
                   printf("Error rcl_init_options_init.\n");
                   return false;
               }
   
               // create context
               rc = rcl_init(0, nullptr, &state.init_options, &state.context);
               if (rc != RCL_RET_OK)
               {
                   printf("Error in rcl_init.\n");
                   return false;
               }
   
               // create rcl_node
               state.my_node = rcl_get_zero_initialized_node();
               state.node_ops = rcl_node_get_default_options();
               rc = rcl_node_init(&state.my_node, "node_0", "custom_node", &state.context, &state.node_ops);
               if (rc != RCL_RET_OK)
               {
                   printf("Error in rcl_node_init\n");
                   return false;
               }
   
               const char * topic_name = "sphere_msg";
   
               const rosidl_message_type_support_t * my_type_support = ROSIDL_GET_MSG_TYPE_SUPPORT(tutorial_interfaces, msg, Sphere);
   
               state.pub_options = rcl_publisher_get_default_options();
   
               // Initialize Publisher
               rc = rcl_publisher_init(
                   &state.my_pub,
                   &state.my_node,
                   my_type_support,
                   topic_name,
                   &state.pub_options);
               if (RCL_RET_OK != rc)
               {
                   printf("Error in rcl_publisher_init %s.\n", topic_name);
                   return false;
               }
               // Node, publisher was successfully created
               state.pub_created = true;
   
               return true;
           }
   
           tutorial_interfaces__msg__Sphere* ros_msg = tutorial_interfaces__msg__Sphere__create();
   
           // Set the center of the sphere with the input to the OG node
           ros_msg->center.x = db.inputs.publishCenter()[0];
           ros_msg->center.y = db.inputs.publishCenter()[1];
           ros_msg->center.z = db.inputs.publishCenter()[2];
   
           // Set the radius of the sphere to the input radius
           ros_msg->radius = db.inputs.publishRadius();
   
           rcl_ret_t rc;
           rc = rcl_publish(&state.my_pub, ros_msg, NULL);
           if (rc != RCL_RET_OK)
           {
               // RCL_RET_PUBLISHER_INVALID is returned initially and then the message gets published
               return false;
           }
   
           // Destroy the ROS message published to release the memory it used
           tutorial_interfaces__msg__Sphere__destroy(ros_msg);
   
           // Returning true tells Omnigraph that the compute was successful and the output value is now valid.
           return true;
       }
   
       static void releaseInstance(NodeObj const& nodeObj, GraphInstanceID instanceId)
       {
           auto& state = ROS2CustomMessageNodeDatabase::sPerInstanceState<ROS2CustomMessageNode>(nodeObj, instanceId);
   
   
           // Remove Publisher
           rcl_ret_t rc = rcl_publisher_fini(&state.my_pub, &state.my_node);
           if (rc != RCL_RET_OK) {
               printf("Failed to finalize publisher: %d\n", rc);
           }
   
           // Remove Node
           rc = rcl_node_fini(&state.my_node);
           if (rc != RCL_RET_OK) {
               printf("Failed to finalize node: %d\n", rc);
           }
   
           state.pub_created = false;
       }
   
   private:
       rcl_publisher_t my_pub;
       rcl_node_t my_node;
       rcl_context_t context;
       rcl_node_options_t node_ops;
       rcl_init_options_t init_options;
       rcl_allocator_t allocator;
       rcl_publisher_options_t pub_options;
       bool pub_created {false};
   
   };
   
   // This macro provides the information necessary to OmniGraph that lets it automatically register and deregister
   // your node type definition.
   REGISTER_OGN_NODE()
   ```

   The `rcl` ROS 2 API is used for creating and working with the ROS 2 components in the OmniGraph node:

   - In the C++ Node, `compute()` is called when the `Exec In` condition is true, this is where the node and publisher are initially created. The message is also published from this function.

6. Run `./build.sh` to build your new extension with ROS 2 OmniGraph nodes.

   The built extension will be located in the `_build/linux-*/release/exts` folder.

   **Note**

   The following error messages produced during the *Python stubs generation* post-build step can be safely ignored. They occur because ROS 2 is not sourced in the terminal where the build is being performed; as a result, the dynamic library cannot be loaded when generating the Python stub files (type hints and function/class signatures).

   ```none
   running kit for python stubs generation...
   ...
   [Error] [carb] [Plugin: libcustom.cpp.ros2_node.plugin.so] Could not load the dynamic library from ...exts/custom.cpp.ros2_node/bin/libcustom.cpp.ros2_node.plugin.so.
   Error: librcutils.so: cannot open shared object file: No such file or directory...
   [Warning] [carb] Potential plugin preload failed: ...exts/custom.cpp.ros2_node/bin/libcustom.cpp.ros2_node.plugin.so
   [Error] [omni.ext.plugin] [ext: custom.cpp.ros2_node-0.1.0] failed to load native plugin: ...exts/custom.cpp.ros2_node/bin/libcustom.cpp.ros2_node.plugin.so
   ```

## Adding the Extension to Isaac Sim

To add the extension and corresponding nodes into Isaac Sim:

1. Source the ROS 2 installation and the local ROS 2 workspace containing the `tutorial_interfaces` package created above.

   ```bash
   source /opt/ros/jazzy/setup.bash
   ```

   ```bash
   source install/local_setup.bash
   ```

2. Run Isaac Sim from this terminal.

3. Go to **Window > Extensions** and search for the `custom.cpp.ros2_node` extension. Then enable it by toggling the switch.

   **Note**

   If you want to use the extension in a different Isaac Sim application than the one used to build it, follow these steps to make the extension available in the new application:

   1. Go to **Window > Extensions**, look for the hamburger menu (1) to the right side of the search bar (just above **Third Party** tab). Click **Settings** (2).
   2. Click the `+` icon under **Extension Search Paths** and add the path to your built extension in the previous section (your built extensions are under `_build/linux-*/release/exts`).
   3. Verify that your extensions are under the **Third Party** tab (3). Then, enable the extension by toggling the switch.

## Building the Action Graph and Running the Nodes

With the `custom.cpp.ros2_node` extension enabled, go and create an ActionGraph with the new ROS 2 node:

1. Go to **Window > Graph Editors > Action Graph** and create a **New Action Graph**.

   - Search for `ROS 2` in the **Action Graph** tab, drag the `ROS2 Publish Custom Message` node into the graph.
   - Search for `Playback Tick` and drag it into the graph.
   - Connect `Tick` from the `On Playback Tick` node to `Exec In` for the ROS 2 node.

2. Click **Play** on the scene and the node starts publishing to ROS 2.

3. Verify the publishing, by opening a new terminal and sourcing ROS 2 and the local workspace in it.

   Verify that the `/custom_node/sphere_msg` topic is available by running `ros2 topic list`. Also, show the published messages by running `ros2 topic echo /custom_node/sphere_msg`.

## Summary

This tutorial covered the following topics:

- Building your own extension, which contains ROS 2 C++ OmniGraph nodes
- Using these nodes with Isaac Sim

### Next Steps

Continue on to the next page in the ROS 2 documentation series, [URDF Importer Extension](Importers_and_Exporters.md), to learn how to import URDF robot descriptions into Isaac Sim.

---

<!-- page: ros2_tutorials/urdf_import_export/index | URDF Import and Export -->

# URDF Import and Export

---

<!-- page: ros2_tutorials/help/index | Help and Reference -->

# Help and Reference

---

<!-- page: ros2_tutorials/help/ros2_faq | ROS 2 Frequently Asked Questions -->

# ROS 2 Frequently Asked Questions

This page addresses common questions about using ROS 2 with NVIDIA Isaac Sim. Many of these topics come up when users are getting started with ROS 2 integration and encounter differences between how ROS 2 typically operates and how it works within a simulated environment.

## ROS 2 Topics Are Not Visible Outside Isaac Sim

**Q: I have ROS 2 installed and the ROS 2 Bridge extension enabled in Isaac Sim, but when I run** `ros2 topic list` **in a terminal, no topics from Isaac Sim appear. What is wrong?**

This is one of the most common issues encountered when first setting up the ROS 2 Bridge. There are several potential causes:

1. **ROS environment mismatch**: If you do not have a native ROS 2 installation sourced, the Isaac Sim launchers configure the bundled ROS 2 libraries automatically. Source a system ROS 2 installation or workspace only when you need custom messages, a non-default ROS distribution, or a custom RMW implementation. Follow [Launch the simulator](Installation.md) for the bundled default behavior and manual override steps.

2. **ROS 2 environment not sourced in the external terminal**: The terminal where you run `ros2 topic list` must have the same ROS 2 distribution sourced. For example:

   ```bash
   source /opt/ros/jazzy/setup.bash
   ros2 topic list
   ```

3. **DDS middleware mismatch**: Isaac Sim and your external terminal must use the same DDS middleware and configuration. If you are communicating across Docker containers or multiple machines, make sure `FASTRTPS_DEFAULT_PROFILES_FILE` is set correctly in **all** terminals. Refer to the multi-machine setup in [Configure Fast DDS over UDP](Installation.md).

4. **ROS_DOMAIN_ID mismatch**: If `ROS_DOMAIN_ID` is set in one environment but not the other, topics will not be visible across the two. Ensure the same domain ID is used in both Isaac Sim and any external ROS 2 terminals.

5. **Simulation is not playing**: ROS 2 topics are only published while the simulation is actively running. Click **Play** in Isaac Sim before checking for topics.

If none of the above steps resolve the issue, try a clean reinstallation of Isaac Sim and re-follow the [ROS 2 installation guide](Installation.md) from the beginning.

## ROS 2 Publish Rate Does Not Match Physics Rate

**Q: I increased the simulation frame rate to 100 Hz, but the ROS topic publish rate is still around 60 Hz. How do I make them match?**

If you only changed one knob (for example only `/app/runLoops/main/rateLimitFrequency`), the three clocks Isaac Sim uses (physics step rate, timeline tick rate, run-loop tick rate) are now out of sync. Use the coherent setup from [Setting the Simulation Rate](ROS_2.md) (`SimulationManager.setup_simulation` + `RenderingManager.set_dt`) so all three move together. See [Architecture: Timeline, Physics, and the Renderer](Sensors.md) for the underlying mechanics.

There are a few important concepts to understand when working with publish rates in Isaac Sim:

### Simulation Time vs. Wall Time

Isaac Sim distinguishes between **simulation time** and **wall time** (real-world clock time):

- **Simulation time** advances based on the configured physics time step. If physics is set to run at 100 Hz, each step advances simulation time by 10 ms.
- **Wall time** is the actual elapsed time on your machine.

The **Real-Time Factor (RTF)** describes the ratio between these two: `RTF = simulation_elapsed_time / wall_elapsed_time`. When RTF < 1.0, the simulation is running slower than real-time, meaning the physics engine cannot keep up with the target rate on your hardware. In this case, even though you configured 100 Hz, the actual throughput measured in wall time may be lower.

You can monitor the RTF using the [RTF publisher tutorial](ROS_2.md).

**Important**

`ros2 topic hz` measures how often messages arrive at the ROS 2 process using the ROS time source of the `ros2` CLI node. By default, that source is system wall time. For example, if physics is configured for 120 Hz but the simulation is running at RTF = 0.5, a wall-time check reports approximately 60 Hz. This is expected and does not indicate a configuration problem.

If your ROS 2 CLI provides `--use-sim-time` and Isaac Sim publishes `/clock`, `ros2 topic hz --use-sim-time /topic_name` reports the same arrival intervals against simulation time. Use it when you want to check scheduler cadence without RTF scaling. It does not measure wall-clock throughput, DDS delivery bottlenecks, or large-message drops.

Use `ros2 topic hz /topic_name` for a quick wall-time single-topic check. Use [Greenwave Monitor](https://github.com/NVIDIA-ISAAC-ROS/greenwave_monitor) from the Isaac Sim ROS Workspaces when you want a multi-topic wall-time arrival-rate check or ROS diagnostics. The `gw_time_check_preset:=nodetime_only` preset matches the wall-time `ros2 topic hz` check.

### Using the Correct Trigger Node

The event node driving your ROS 2 publishers determines when messages are sent:

- **On Playback Tick**: Fires once per **render frame**. The render frame rate is often limited by GPU performance and may not match the physics rate.
- **On Physics Step**: Fires once per **physics step**. Use this node if you want your ROS 2 publish rate to be aligned with the physics rate.

If you need your ROS 2 messages to publish at the physics rate, replace **On Playback Tick** with **On Physics Step** as the execution trigger in your Action Graph.

For more details on configuring publish rates, see the [Setting Publish Rates](ROS_2.md) tutorial.

### Hardware Limitations

Even when using **On Physics Step**, the actual wall-clock publish rate depends on your machine’s ability to run the simulation at the target rate. If the system is under heavy load (complex scenes, multiple sensors, high-resolution cameras), the effective rate may be lower.

To diagnose performance bottlenecks:

1. Enable the FPS display via **(eye icon) > Heads Up Display > FPS** in the viewport.
2. Check CPU/GPU utilization.

For quick fixes (e.g., clearing persistent settings with `--reset-user`), see the [ROS 2 Publish Rate Issues](ROS_2.md) section in Troubleshooting.

## Occupancy Map Tool Generates an Empty Map

**Q: Why does the occupancy map tool generate an empty map even though there are obstacles in the scene?**

The [occupancy map tool](Digital_Twin.md) projects objects onto a 2D plane to generate the map. This is commonly used alongside ROS 2 navigation stacks (e.g., Nav2) to provide a static map via the `map_server` node. If the map appears empty despite having obstacles in the scene, check the following:

1. **Objects are at the coordinate origin**: If your obstacles are placed at or very near the world origin, they might overlap with the map origin and not register correctly. Try moving obstacles away from the origin to verify.

2. **The ground plane is included in the map Z range**: The occupancy map is generated by sweeping a height range along the Z axis. If the lower Z bound of the map includes the ground plane, the entire map may be marked as occupied (appearing as a solid block) or the ground may obscure the obstacles. Adjust the **Origin Z** and **Z range** parameters so that the sweep starts slightly above the ground plane.

   For example, if your ground plane is at `Z = 0`, set the lower Z bound to a small positive value (e.g., `0.05`) so that only actual obstacles are captured.

3. **Map resolution is too coarse**: If the cell size is too large relative to the obstacle sizes, small obstacles may not appear. Reduce the cell size for finer resolution.

4. **Map extents do not cover the obstacle area**: Verify that the map’s XY bounds include the region where obstacles are located.

## Understanding Simulation Time vs. Wall Time

**Q: What is the difference between simulation time and wall time, and why does it matter for ROS 2?**

In a physical robot system, there is only one notion of time: the system clock. In simulation, there are two:

- **Wall time** (also called system time or real time): The time reported by your computer’s clock. It always advances at the normal rate.
- **Simulation time**: A virtual clock maintained by the simulator. It advances based on the configured physics time step and may run faster or slower than wall time depending on scene complexity and hardware performance.

### Why This Matters for ROS 2

Many ROS 2 nodes (e.g., Nav2, RViz2, TF listeners) rely on consistent timestamps. When running with a simulator, you generally want these nodes to use **simulation time** rather than wall time so that everything stays synchronized, especially if the simulation is running slower or faster than real-time.

To enable this:

1. Publish a `/clock` topic from Isaac Sim using the [ROS 2 Clock publisher](ROS_2.md).

2. Set the `use_sim_time` parameter to `true` on your external ROS 2 nodes:

   ```bash
   ros2 param set /node_name use_sim_time true
   ```

   Or configure it in your ROS 2 launch files.

If you observe that timestamps in your ROS messages do not match what you expect, or that TF transforms appear to jump or lag, verify that:

- A `/clock` topic is being published.
- All relevant ROS 2 nodes have `use_sim_time` set to `true`.
- You understand whether the timestamps in your messages reflect simulation time or system time (controlled by the `useSystemTime` field on Camera Helper and RTX Lidar Helper nodes).

For further details, see the [ROS 2 Clock](ROS_2.md) tutorial.

## ROS 2 Topics are Slow or Dropping Messages on WSL2

**Q: ROS 2 topics appear laggy, delayed, or are dropping messages when running Isaac Sim on WSL2.**

When running Isaac Sim on **Windows via WSL2**, ROS 2 topic throughput may be noticeably lower than on native Linux. This is caused by:

1. **WSL2 port-forwarded networking**: On Windows, Isaac Sim communicates with ROS 2 nodes in WSL2 via DDS over port-forwarded UDP connections (see the [Windows ROS 2 installation](Installation.md)). This cross-boundary networking adds latency compared to shared-memory transport on native Linux, and large UDP payloads are more prone to packet loss over this bridge.
2. **Bandwidth-heavy topics**: Topics publishing large payloads (e.g., raw images, point clouds, compressed images) are most affected. For compressed images specifically, the additional software decoding overhead on the subscriber side can further reduce the effective visualization rate.

These are WSL2 platform limitations and not specific to Isaac Sim. For the best experience with high-throughput ROS 2 workflows, consider running natively on Linux.

## No ros2_control_node Process, and Controllers Reset on Stop

**Q: I am using the** `isaacsim.ros2.control` **extension. Why does** `ps` **show no** `ros2_control_node` **process, and why do my controllers disappear when I press Stop?**

The `isaacsim.ros2.control` extension hosts the ros2_control `controller_manager` *inside* the Isaac Sim process, so there is no separate `ros2_control_node` to find. ROS 2 services such as `ros2 control list_controllers` resolve against the in-process Controller Manager directly.

The Controller Manager is created on the first physics tick after **Play** and torn down on **Stop**, so `ros2 control list_controllers` returns nothing while the timeline is stopped. Pressing **Play** again recreates it from scratch; re-activate the controllers afterward. This is expected across Play and Stop cycles, not a crash. See [ROS 2 Control](ROS_2.md) for the full workflow.

## Additional Resources

- [ROS 2 Installation](Installation.md)
- [In-Process ros2_control Controller Manager](ROS_2.md)
- [ROS 2 Clock](ROS_2.md)
- [ROS 2 Real Time Factor](ROS_2.md)
- [Setting Publish Rates](ROS_2.md)
- [ROS 2 Troubleshooting](ROS_2.md)

### ROS 2 Community Resources

For questions that are not specific to the Isaac Sim ROS 2 Bridge (e.g., general ROS 2 usage, DDS configuration, or ROS 2 tooling), the ROS 2 community is the best place to get help:

- [ROS 2 Documentation](https://docs.ros.org/en/jazzy/index.html) – Official guides, tutorials, and API references for ROS 2.
- [ROS 2 Community Support](https://www.ros.org/blog/getting-started/#support) – Links to Robotics Stack Exchange, ROS Discourse forums, and other community channels for troubleshooting and discussion.

---

<!-- page: nvidia_isaac_ros/isaac_ros_tutorials | NVIDIA Isaac ROS -->

# NVIDIA Isaac ROS

[NVIDIA Isaac ROS](https://developer.nvidia.com/isaac/ros) is a collection of NVIDIA-accelerated, high performance, low latency ROS 2 packages for making autonomous robots which leverage the power of Jetson and other NVIDIA platforms.

While it is not a requirement to use NVIDIA Isaac Sim with Isaac ROS, the two systems are compatible as shown below:

| Release Notes | [Isaac ROS 5.0](https://nvidia-isaac-ros.github.io/v/release-5.0/index.html) | [Isaac ROS 4.6](https://nvidia-isaac-ros.github.io/v/release-4.6/index.html) | [Isaac ROS 4.0-4.5](https://nvidia-isaac-ros.github.io/v/release-4.5/index.html) |
| --- | --- | --- | --- |
| Isaac Sim [6.0.1](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/index.html) | ✅ | ✅ | — |
| Isaac Sim [6.0](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/index.html) | ✅ | ✅ | — |
| Isaac Sim [5.1.0](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/index.html) | — | — | ✅ |

Isaac ROS release numbers in this table identify the NVIDIA packages. ROS 2 distributions, such as Jazzy, identify the underlying ROS environment.

For Isaac Sim 6.0 or 6.0.1, select Isaac ROS 5.0 or 4.6 as shown above, then follow the setup instructions for that release:

- [Isaac ROS 5.0 getting started](https://nvidia-isaac-ros.github.io/v/release-5.0/getting_started/index.html).
- [Isaac ROS 4.6 getting started](https://nvidia-isaac-ros.github.io/v/release-4.6/getting_started/index.html) (ROS 2 Jazzy).

Use the same Isaac ROS documentation release for environment setup and package tutorials. To configure the ROS 2 Bridge in NVIDIA Isaac Sim, see [ROS 2 installation](Installation.md).
