# Isaac Sim Assets

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Isaac Sim Assets
- Robot Assets
- Wheeled Robot Assets
- Manipulator Robot Assets
- Humanoid Robot Assets
- Quadruped Robot Assets
- Holonomic Robot Assets
- Aerial Robot Assets
- Isaac Sim Simple Robot Assets
- Mobile Manipulator Robot Assets
- Sensor Assets
- Camera Sensors
- Depth Sensors
- RTX Lidar Sensors
- RTX Radar Sensors
- Tactile Sensors
- IMU Sensors
- Prop Assets
- Environment Assets
- Third-Party USD Assets
- Real to Sim Assets
- Neural Volume Rendering
- NuRec Rendering Utilities
- OAK-D Pro PoE (Certified)
- Features and Specification
- OAK-D Pro W PoE (Certified)
- Features and Specification
- OAK-D ToF (Certified)
- Features and Specification
- OAK4-D (Certified)
- Features and Specification
- OAK4-D Wide (Certified)
- Features and Specification
- Realsense D455 (Certified)
- Realsense D457
- Realsense D555
- assets/SICK/Inspector83x/features
- assets/SICK/InspectorP61x/features
- LMS4111R
- LMS5xxExtendedRange
- assets/SICK/LRS4000/features
- assets/SICK/MRS1000/features
- assets/SICK/microScan3/features
- multiScan136
- picoScan120
- Visualization of Fields
- Capacitive Tactile Sensor (CTS) Module v1.0
- IWRL6432AOP

<!-- page: assets/usd_assets_overview | Isaac Sim Assets -->

# Isaac Sim Assets

The [Content Browser](Browsers.md) provides the assets and supporting files included with Isaac Sim, including URDF files, configuration files, and policy binaries. Open **Window > Browsers > Content** to browse the catalog at your configured asset root. The default profile uses the S3-hosted Isaac Sim catalog.

Browse robots, grippers, props, and environments in Content. If you need to apply an optimization profile during retrieval, see [Retrieve assets from the Script Editor](Digital_Twin.md) for the optional SimReady Central workflow.

The primary hosted catalog uses the 6.3 asset root. Unless noted otherwise, every path in this catalog is relative to the resolved asset root. For hosted, local, and Nucleus setup, see [Accessing assets](Installation.md).

**Note**

This catalog reflects the default Asset Region Profile. Other Asset Region Profiles might not provide every asset or dependency listed here. See [Asset Region Profiles](Installation.md) for profile selection and availability information.

**Note**

The first load can take longer while Isaac Sim caches asset dependencies. Robots can take several minutes to load, and large environments can take ten minutes or more.

## Browse the catalog

240+robot configs

Robot Assets

240+ robot configs

Compare robots by form factor, manufacturer, USD path, physics APIs, sensors, and license.

[Robot Assets, More than 240 robot configurations, Compare robots by form factor, manufacturer, USD path, physics APIs, sensors, and license.](Isaac_Sim_Assets.md)

57models

Sensor Assets

57 models

Browse camera, depth, lidar, radar, tactile, and IMU sensor models with specifications.

[Sensor Assets, 57 sensor models, Browse camera, depth, lidar, radar, tactile, and IMU sensor models with specifications.](Isaac_Sim_Assets.md)

5featured assets

Prop Assets

5 featured assets

Find characters and visual markers for populating robotics scenes and workflows.

[Prop Assets, 5 featured prop assets, Find characters and visual markers for populating robotics scenes and workflows.](Isaac_Sim_Assets.md)

12environments

Environment Assets

12 environments

Choose grid rooms, warehouses, hospitals, offices, tracks, and digital-twin scenes.

[Environment Assets, 12 environments, Choose grid rooms, warehouses, hospitals, offices, tracks, and digital-twin scenes.](Isaac_Sim_Assets.md)

8catalogs

Third-Party USD Assets

8 catalogs

Discover compatible USD catalogs, articulated-object datasets, and scene libraries.

[Third-Party USD Assets, 8 catalogs, Discover compatible USD catalogs, articulated-object datasets, and scene libraries.](Isaac_Sim_Assets.md)

3resources

Real-to-Sim Assets

3 resources

Turn captured objects and scenes into USD assets with reconstruction and NuRec workflows.

[Real-to-Sim Assets, 3 resources, Turn captured objects and scenes into USD assets with reconstruction and NuRec workflows.](Isaac_Sim_Assets.md)

5resources

Asset Utilities

5 resources

Learn OpenUSD foundations, manage USD paths and variants, and build warehouse and conveyor assets.

[Asset Utilities, 5 resources, Learn OpenUSD foundations, manage USD paths and variants, and build warehouse and conveyor assets.](Digital_Twin.md)

## Content Agents

Content Agents are AI-powered agents that automate 3D content workflows using Vision-Language Models (VLMs). They analyze 3D assets and automate material assignment, physics property classification, and texture generation for USD files, so that imported assets behave correctly in simulation. See the [Content Agents GitHub repository](https://github.com/NVIDIA-Omniverse/content-agents) for the latest tools and updates.

## Monitor asset loading

The [Omniverse Activity UI](https://docs.omniverse.nvidia.com/kit/docs/omni.activity.ui/latest/index.html) shows progress while assets load.

1. Enable the `omni.activity.ui` extension in **Window > Extensions**, or launch Isaac Sim with `--enable omni.activity.ui`.
2. Open **Window > Utilities > Activity Progress** and select **Progress Bar**.
3. Open a USD scene from **File > Open**. Watch the **USD**, **Material**, and **Texture** rows as its dependencies load. Each row shows the completed count and progress; the bottom bar shows the overall progress and the file currently loading.
4. Wait for the bottom bar to show **Done** before interacting with the loaded scene.

**After loading finishes, the scene is visible and Activity Progress shows **Done**.**

---

<!-- page: assets/usd_assets_robots | Robot Assets -->

# Robot Assets

**Overview**

**Wheeled**

**Manipulator**

**Humanoid**

**Quadruped**

**Holonomic**

**Aerial**

**Simple**

**Mobile Manipulator**

Browse simulation-ready robots by form factor and manufacturer.

NVIDIA Isaac Sim supports wheeled, holonomic, quadruped, humanoid, manipulator, mobile manipulator, simple reference, and aerial robots. Browse `Isaac Sim/Robots` in the Content Browser. Some entries list another Content Browser path or link to a SimReady package on Hugging Face.

## Robot families

15assets

Wheeled

15 assets

Differential-drive and other wheeled mobile robots grouped by manufacturer.

[Wheeled, 15 assets, Differential-drive and other wheeled mobile robots grouped by manufacturer.](Isaac_Sim_Assets.md)

70assets

Manipulator

70 assets

Robot arms, hands, and grippers grouped by manufacturer.

[Manipulator, 70 assets, Robot arms, hands, and grippers grouped by manufacturer.](Isaac_Sim_Assets.md)

18assets

Humanoid

18 assets

Humanoid robots grouped by manufacturer and available variant.

[Humanoid, 18 assets, Humanoid robots grouped by manufacturer and available variant.](Isaac_Sim_Assets.md)

15assets

Quadruped

15 assets

Four-legged robots grouped by manufacturer and available variant.

[Quadruped, 15 assets, Four-legged robots grouped by manufacturer and available variant.](Isaac_Sim_Assets.md)

2assets

Holonomic

2 assets

Omnidirectional mobile robots and their available variants.

[Holonomic, 2 assets, Omnidirectional mobile robots and their available variants.](Isaac_Sim_Assets.md)

4assets

Aerial

4 assets

Aerial robots and drones grouped by manufacturer.

[Aerial, 4 assets, Aerial robots and drones grouped by manufacturer.](Isaac_Sim_Assets.md)

8assets

Simple

8 assets

Simplified reference robots included with Isaac Sim.

[Simple, 8 assets, Simplified reference robots included with Isaac Sim.](Isaac_Sim_Assets.md)

6assets

Mobile Manipulator

6 assets

Mobile platforms with integrated manipulators.

[Mobile Manipulator, 6 assets, Mobile platforms with integrated manipulators.](Isaac_Sim_Assets.md)

## Multiphysics Robots

A growing subset of the robot assets has also been transformed into multiphysics-ready variants that live in a parallel `Isaac Sim/Robots_Multiphysics` folder, mirroring the directory layout of `Isaac Sim/Robots`. These transformed assets follow the [Asset Structure](Asset_Structure.md) guidelines and contain only neutral physics primitives, so they can be loaded by the Newton physics backend without PhysX-specific schema contamination.

For each robot in the catalog that has been transformed, a **Multiphysics USD Path** is listed alongside the original **USD Path** (relative to the `Isaac Sim/Robots_Multiphysics` folder). A listed path means a transformed asset exists; it does not by itself mean the asset is ready for every workflow. Entries marked with have been verified to behave like the original robot; unmarked entries are still undergoing validation and may exhibit issues.

Users are encouraged to start migrating their workflows to the multiphysics assets. Once conversion and validation is complete across the full catalog, the multiphysics variants will replace the original assets in a future release.

## Monitor asset loading

The [Omniverse Activity UI](https://docs.omniverse.nvidia.com/kit/docs/omni.activity.ui/latest/index.html) shows progress while robot assets load.

Enable the `omni.activity.ui` extension in **Window > Extensions**, or launch Isaac Sim with `--enable omni.activity.ui`. Before loading an asset, open **Window > Utilities > Activity Progress** to monitor its dependencies.

---

<!-- page: assets/usd_assets_robots_wheeled | Wheeled Robot Assets -->

# Wheeled Robot Assets

Browse simulation-ready wheeled robots by manufacturer.

Every **USD Path** on this page is relative to `Isaac Sim/Robots`. Multiphysics paths are relative to `Isaac Sim/Robots_Multiphysics`. See [Multiphysics Robots](Isaac_Sim_Assets.md) for details.

**Overview**

**Wheeled**

**Manipulator**

**Humanoid**

**Quadruped**

**Holonomic**

**Aerial**

**Simple**

**Mobile Manipulator**

1asset

iRobot

1 asset

Browse iRobot wheeled robots and their available variants.

[iRobot, 1 asset, Browse iRobot wheeled robots and their available variants.](Isaac_Sim_Assets.md)

1asset

Turtlebot

1 asset

Browse Turtlebot wheeled robots and their available variants.

[Turtlebot, 1 asset, Browse Turtlebot wheeled robots and their available variants.](Isaac_Sim_Assets.md)

5assets

NVIDIA

5 assets

Browse NVIDIA wheeled robots and their available variants.

[NVIDIA, 5 assets, Browse NVIDIA wheeled robots and their available variants.](Isaac_Sim_Assets.md)

2assets

IsaacSim

2 assets

Browse IsaacSim wheeled robots and their available variants.

[IsaacSim, 2 assets, Browse IsaacSim wheeled robots and their available variants.](Isaac_Sim_Assets.md)

1asset

Idealworks

1 asset

Browse Idealworks wheeled robots and their available variants.

[Idealworks, 1 asset, Browse Idealworks wheeled robots and their available variants.](Isaac_Sim_Assets.md)

1asset

Fraunhofer

1 asset

Browse Fraunhofer wheeled robots and their available variants.

[Fraunhofer, 1 asset, Browse Fraunhofer wheeled robots and their available variants.](Isaac_Sim_Assets.md)

3assets

Clearpath

3 assets

Browse Clearpath wheeled robots and their available variants.

[Clearpath, 3 assets, Browse Clearpath wheeled robots and their available variants.](Isaac_Sim_Assets.md)

1asset

AgilexRobotics

1 asset

Browse AgilexRobotics wheeled robots and their available variants.

[AgilexRobotics, 1 asset, Browse AgilexRobotics wheeled robots and their available variants.](Isaac_Sim_Assets.md)

## iRobot

[iRobot](Isaac_Sim_Assets.md)

Create3

**Asset details**

**USD Path:**

```text
iRobot/Create3/create_3.usd
```

**Multiphysics USD Path:**

```text
iRobot/Create3/create_3/create_3.usda
```

|  |  |
| --- | --- |
| Number of Joints | 4 |
| Number of Links | 5 |
| Number of DOFs | 4 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/iRobotEducation/create3_sim/tree/main)

## Turtlebot

[Turtlebot](Isaac_Sim_Assets.md)

Turtlebot3

**Asset details**

**USD Path:**

```text
Turtlebot/Turtlebot3/tb3_burger_processed.usda
```

**Multiphysics USD Path:**

```text
Turtlebot/Turtlebot3/turtlebot3_burger/turtlebot3_burger.usda
```

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [Apache 2.0](https://github.com/ROBOTIS-GIT/turtlebot3/tree/master/turtlebot3_description)

## NVIDIA

[NVIDIA](Isaac_Sim_Assets.md)

Robomaker

**Asset details**

**USD Path:**

```text
NVIDIA/Robomaker/aws_robomaker_jetbot.usd
```

**Multiphysics USD Path:**

```text
NVIDIA/Robomaker/aws_robomaker_jetbot/aws_robomaker_jetbot.usda
```

|  |  |
| --- | --- |
| Number of Joints | 5 |
| Number of Links | 6 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [MIT](https://github.com/aws-samples/aws-robomaker-jetbot-ros/blob/main/LICENSE)

NovaCarter

**Asset details**

**USD Path:**

```text
NVIDIA/NovaCarter/nova_carter.usd
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 7 |

| Sensor/Accessory | Count |
| --- | --- |
| Camera | 12 |
| IMU | 5 |
| OmniSensor Lidar | 3 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI

**License:** `3D Content Sharing Agreement`

Leatherback

**Asset details**

**USD Path:**

```text
NVIDIA/Leatherback/leatherback.usd
```

**Multiphysics USD Path:**

```text
NVIDIA/Leatherback/leatherback.usda
```

|  |  |
| --- | --- |
| Number of Joints | 26 |
| Number of Links | 27 |
| Number of DOFs | 26 |

| Sensors | Count |
| --- | --- |
| Camera | 4 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX CollisionAPI

**License:** NVIDIA

Jetbot

**Asset details**

**USD Path:**

```text
NVIDIA/Jetbot/jetbot.usd
```

**Multiphysics USD Path:**

```text
NVIDIA/Jetbot/jetbot.usda
```

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

| Sensors | Count |
| --- | --- |
| Camera | 2 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI
- PhysX SceneAPI

**License:** Email confirmation: [Jetbot 3D drawing](https://files.waveshare.com/upload/4/49/Jetbot_3D_Drawing.zip)

Carter

**Variant 1**

**USD Path:**

```text
NVIDIA/Carter/carter_v1.usd
```

**Multiphysics USD Path:**

```text
NVIDIA/Carter/carter_v1/carter_v1.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 4 |

| Sensors | Count |
| --- | --- |
| Camera | 5 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI
- PhysX SceneAPI

**License:** NVIDIA

**Variant 2**

****USD Path:** NVIDIA/Carter/carter_v1_physx_lidar.usd**

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 4 |

| Sensors | Count |
| --- | --- |
| Camera | 4 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI
- PhysX SceneAPI

**License:** NVIDIA

## IsaacSim

[IsaacSim](Isaac_Sim_Assets.md)

ForkliftC

**Asset details**

**USD Path:**

```text
IsaacSim/ForkliftC/forklift_c.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/ForkliftC/forklift_c/forklift_c.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 7 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX CollisionAPI

ForkliftB

**Variant 1**

**USD Path:**

```text
IsaacSim/ForkliftB/forklift_b.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/ForkliftB/forklift_b/forklift_b.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 7 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX CollisionAPI

**Variant 2**

****USD Path:** IsaacSim/ForkliftB/forklift_b_sensor.usd**

|  |  |
| --- | --- |
| Number of Joints | N/A |
| Number of Links | N/A |
| Number of DOFs | N/A |

| Sensor/Accessory | Count |
| --- | --- |
| Camera | 6 |
| IMU | 3 |
| OmniSensor Lidar | 1 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX CollisionAPI

## Idealworks

[Idealworks](Isaac_Sim_Assets.md)

iwhub

**Variant 1**

**USD Path:**

```text
Idealworks/iwhub/iw_hub.usd
```

**Multiphysics USD Path:**

```text
Idealworks/iwhub/iw_hub/iw_hub.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 7 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI
- PhysX SceneAPI

**Variant 2**

****USD Path:** Idealworks/iwhub/iw_hub_sensors.usd**

|  |  |
| --- | --- |
| Number of Joints | N/A |
| Number of Links | N/A |
| Number of DOFs | N/A |

| Sensors | Count |
| --- | --- |
| Camera | 2 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX CollisionAPI
- PhysX JointAPI
- PhysX ArticulationAPI
- PhysX SceneAPI

**Variant 3**

****USD Path:** Idealworks/iwhub/iw_hub_static.usd**

|  |  |
| --- | --- |
| Number of Joints | N/A |
| Number of Links | N/A |
| Number of DOFs | N/A |

## Fraunhofer

[Fraunhofer](Isaac_Sim_Assets.md)

Evobot

**Asset details**

**USD Path:**

```text
Fraunhofer/Evobot/evobot.usd
```

**Multiphysics USD Path:**

```text
Fraunhofer/Evobot/evobot.usda
```

|  |  |
| --- | --- |
| Number of Joints | 14 |
| Number of Links | 15 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX JointAPI
- PhysX CollisionAPI
- PhysX ArticulationAPI
- PhysX SceneAPI

**License:** `3D Content Sharing Agreement`

## Clearpath

[Clearpath](Isaac_Sim_Assets.md)

Jackal

**Variant 1**

**USD Path:**

```text
Clearpath/Jackal/jackal.usd
```

**Multiphysics USD Path:**

```text
Clearpath/Jackal/jackal.usda
```

|  |  |
| --- | --- |
| Number of Joints | 4 |
| Number of Links | 5 |
| Number of DOFs | 4 |

| Sensor/Accessory | Count |
| --- | --- |
| Camera | 2 |
| IMU | 1 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/jackal/jackal/blob/noetic-devel/LICENSE)

**Variant 2**

****USD Path:** Clearpath/Jackal/jackal_basic.usd**

|  |  |
| --- | --- |
| Number of Joints | 4 |
| Number of Links | 5 |
| Number of DOFs | 4 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/jackal/jackal/blob/noetic-devel/LICENSE)

Dingo

**Variant 1**

**USD Path:**

```text
Clearpath/Dingo/dingo.usd
```

**Multiphysics USD Path:**

```text
Clearpath/Dingo/dingo.usda
```

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

| Sensors | Count |
| --- | --- |
| Camera | 2 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/dingo-cpr/dingo/blob/noetic-devel/dingo_description/package.xml)

**Variant 2**

****USD Path:** Clearpath/Dingo/dingo_basic.usd**

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/dingo-cpr/dingo/blob/noetic-devel/dingo_description/package.xml)

Dingo-D (DD100)

Clearpath Robotics Dingo-D is a differential-drive robot imported from the Clearpath ROS 2 description.

**Asset details**

**USD Path:**

```text
Clearpath/DD100/dd100.usda
```

**ROS 2 Sample USD Path (relative to the asset root):**

```text
Isaac/Samples/ROS2/Robots/dd100_ROS.usda
```

|  |  |
| --- | --- |
| Number of Joints | 10 |
| Number of Links | 11 |
| Number of DOFs | 2 |

| Sensors | Count |
| --- | --- |
| 2D Lidar | 2 |
| Stereo Camera (ZED X) | 1 |
| IMU | 1 |

**Variant Sets:**

- `Lidar2D`: `hokuyo_ust` (default) or `sick_lms1xx`
- `Sensors`: `Enabled` (default) or `Disabled`
- `Physics`: `physx`, `mujoco`, `physics`, or `none`

The base asset sets `ROS` to `false`. The ROS sample sets it to `true` to load the ROS 2 graphs. Changing `ROS` does not change the `Sensors` variant.

**License:** [BSD-3](https://github.com/clearpathrobotics/clearpath_common/blob/jazzy/LICENSE)

## AgilexRobotics

[AgilexRobotics](Isaac_Sim_Assets.md)

limo

**Asset details**

**USD Path:**

```text
AgilexRobotics/limo/limo.usd
```

**Multiphysics USD Path:**

```text
AgilexRobotics/limo/limo.usda
```

|  |  |
| --- | --- |
| Number of Joints | 4 |
| Number of Links | 5 |
| Number of DOFs | 4 |

| Sensors | Count |
| --- | --- |
| Camera | 1 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI

**License:** [BSD-3](https://github.com/agilexrobotics/Limo-Isaac-Sim)

---

<!-- page: assets/usd_assets_robots_manipulator | Manipulator Robot Assets -->

# Manipulator Robot Assets

Browse simulation-ready manipulators, hands, and grippers by manufacturer.

Every **USD Path** is relative to `Isaac Sim/Robots`. Multiphysics paths are relative to `Isaac Sim/Robots_Multiphysics`. See [Multiphysics Robots](Isaac_Sim_Assets.md) for details.

**Overview**

**Wheeled**

**Manipulator**

**Humanoid**

**Quadruped**

**Holonomic**

**Aerial**

**Simple**

**Mobile Manipulator**

1asset

Yaskawa

1 asset

Browse Yaskawa manipulators, hands, and grippers and their available variants.

[Yaskawa, 1 asset, Browse Yaskawa manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

1asset

Yahboom

1 asset

Browse Yahboom manipulators, hands, and grippers and their available variants.

[Yahboom, 1 asset, Browse Yahboom manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

1asset

WonikRobotics

1 asset

Browse WonikRobotics manipulators, hands, and grippers and their available variants.

[WonikRobotics, 1 asset, Browse WonikRobotics manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

9assets

UniversalRobots

9 assets

Browse UniversalRobots manipulators, hands, and grippers and their available variants.

[UniversalRobots, 9 assets, Browse UniversalRobots manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

3assets

Unitree

3 assets

Browse Unitree manipulators, hands, and grippers and their available variants.

[Unitree, 3 assets, Browse Unitree manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

6assets

Ufactory

6 assets

Browse Ufactory manipulators, hands, and grippers and their available variants.

[Ufactory, 6 assets, Browse Ufactory manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

1asset

Techman

1 asset

Browse Techman manipulators, hands, and grippers and their available variants.

[Techman, 1 asset, Browse Techman manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

1asset

ShadowRobot

1 asset

Browse ShadowRobot manipulators, hands, and grippers and their available variants.

[ShadowRobot, 1 asset, Browse ShadowRobot manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

3assets

Robotiq

3 assets

Browse Robotiq manipulators, hands, and grippers and their available variants.

[Robotiq, 3 assets, Browse Robotiq manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

4assets

Psyonic

4 assets

Browse Psyonic manipulators, hands, and grippers and their available variants.

[Psyonic, 4 assets, Browse Psyonic manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

5assets

Schunk

5 assets

Browse Schunk manipulators, hands, and grippers and their available variants.

[Schunk, 5 assets, Browse Schunk manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

2assets

RobotStudio

2 assets

Browse RobotStudio manipulators, hands, and grippers and their available variants.

[RobotStudio, 2 assets, Browse RobotStudio manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

1asset

RethinkRobotics

1 asset

Browse RethinkRobotics manipulators, hands, and grippers and their available variants.

[RethinkRobotics, 1 asset, Browse RethinkRobotics manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

1asset

Kuka

1 asset

Browse Kuka manipulators, hands, and grippers and their available variants.

[Kuka, 1 asset, Browse Kuka manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

2assets

Kinova

2 assets

Browse Kinova manipulators, hands, and grippers and their available variants.

[Kinova, 2 assets, Browse Kinova manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

5assets

Kawasaki

5 assets

Browse Kawasaki manipulators, hands, and grippers and their available variants.

[Kawasaki, 5 assets, Browse Kawasaki manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

4assets

FrankaRobotics

4 assets

Browse FrankaRobotics manipulators, hands, and grippers and their available variants.

[FrankaRobotics, 4 assets, Browse FrankaRobotics manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

1asset

Flexiv

1 asset

Browse Flexiv manipulators, hands, and grippers and their available variants.

[Flexiv, 1 asset, Browse Flexiv manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

11assets

Fanuc

11 assets

Browse Fanuc manipulators, hands, and grippers and their available variants.

[Fanuc, 11 assets, Browse Fanuc manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

2assets

Denso

2 assets

Browse Denso manipulators, hands, and grippers and their available variants.

[Denso, 2 assets, Browse Denso manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

1asset

Comau

1 asset

Browse Comau manipulators, hands, and grippers and their available variants.

[Comau, 1 asset, Browse Comau manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

2assets

Addverb

2 assets

Browse Addverb manipulators, hands, and grippers and their available variants.

[Addverb, 2 assets, Browse Addverb manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

1asset

Mecademic

1 asset

Browse Mecademic manipulators, hands, and grippers and their available variants.

[Mecademic, 1 asset, Browse Mecademic manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

2assets

OpenArm

2 assets

Browse OpenArm manipulators, hands, and grippers and their available variants.

[OpenArm, 2 assets, Browse OpenArm manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

1asset

I2RT

1 asset

Browse I2RT manipulators, hands, and grippers and their available variants.

[I2RT, 1 asset, Browse I2RT manipulators, hands, and grippers and their available variants.](Isaac_Sim_Assets.md)

## Yaskawa

[Yaskawa](Isaac_Sim_Assets.md)

Motoman Next

**NHC12**

**USD Path:**

```text
Yaskawa/Motoman Next/NHC12/NHC12_A00.usd
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

**NEX7**

****USD Path:** Yaskawa/Motoman Next/NEX7/NEX7_C00_c00.usd**

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

**NEX4**

****USD Path:** Yaskawa/Motoman Next/NEX4/NEX4_C00.usd**

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

**NEX35**

****USD Path:** Yaskawa/Motoman Next/NEX35/NEX35_C00.usd**

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

**NEX20**

****USD Path:** Yaskawa/Motoman Next/NEX20/NEX20_C00.usd**

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

**NEX10**

****USD Path:** Yaskawa/Motoman Next/NEX10/NEX10_C00.usd**

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## Yahboom

[Yahboom](Isaac_Sim_Assets.md)

Dofbot

**Asset details**

**USD Path:**

```text
Yahboom/Dofbot/dofbot.usd
```

**Multiphysics USD Path:**

```text
Yahboom/Dofbot/dofbot.usda
```

|  |  |
| --- | --- |
| Number of Joints | 11 |
| Number of Links | 12 |
| Number of DOFs | 11 |

| Sensors | Count |
| --- | --- |
| Camera | 1 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI
- PhysX SceneAPI

**License:** Email confirmation: [Yahboom Technology](https://github.com/YahboomTechnology/dofbot-jetson_nano)

## WonikRobotics

[WonikRobotics](Isaac_Sim_Assets.md)

AllegroHand

**Variant 1**

**USD Path:**

```text
WonikRobotics/AllegroHand/allegro.usd
```

**Multiphysics USD Path:**

```text
WonikRobotics/AllegroHand/allegro/allegro.usda
```

|  |  |
| --- | --- |
| Number of Joints | 20 |
| Number of Links | 21 |
| Number of DOFs | 16 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-2](https://github.com/simlabrobotics/allegro_hand_ros_v4/blob/master/LICENSE)

**Variant 2**

****USD Path:** WonikRobotics/AllegroHand/allegro_hand.usd**

|  |  |
| --- | --- |
| Number of Joints | 20 |
| Number of Links | 21 |
| Number of DOFs | 16 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI

**License:** [BSD-2](https://github.com/simlabrobotics/allegro_hand_ros_v4/blob/master/LICENSE)

**Variant 3**

****USD Path:** WonikRobotics/AllegroHand/allegro_hand_instanceable.usd**

|  |  |
| --- | --- |
| Number of Joints | 20 |
| Number of Links | 21 |
| Number of DOFs | 16 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

- This robot is in Isaac Lab

**License:** [BSD-2](https://github.com/simlabrobotics/allegro_hand_ros_v4/blob/master/LICENSE)

## UniversalRobots

[UniversalRobots](Isaac_Sim_Assets.md)

ur5e

**Asset details**

**USD Path:**

```text
UniversalRobots/ur5e/ur5e.usd
```

**Multiphysics USD Path:**

```text
UniversalRobots/ur5e/ur5e.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/fmauch/universal_robot)

ur5

**Asset details**

**USD Path:**

```text
UniversalRobots/ur5/ur5.usd
```

**Multiphysics USD Path:**

```text
UniversalRobots/ur5/ur5.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/fmauch/universal_robot)

ur3e

**Asset details**

**USD Path:**

```text
UniversalRobots/ur3e/ur3e.usd
```

**Multiphysics USD Path:**

```text
UniversalRobots/ur3e/ur3e.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/fmauch/universal_robot)

ur30

**Asset details**

**USD Path:**

```text
UniversalRobots/ur30/ur30.usd
```

**Multiphysics USD Path:**

```text
UniversalRobots/ur30/ur30.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/fmauch/universal_robot)

ur3

**Asset details**

**USD Path:**

```text
UniversalRobots/ur3/ur3.usd
```

**Multiphysics USD Path:**

```text
UniversalRobots/ur3/ur3.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/fmauch/universal_robot)

ur20

**Asset details**

**USD Path:**

```text
UniversalRobots/ur20/ur20.usd
```

**Multiphysics USD Path:**

```text
UniversalRobots/ur20/ur20.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/fmauch/universal_robot)

ur16e

**Asset details**

**USD Path:**

```text
UniversalRobots/ur16e/ur16e.usd
```

**Multiphysics USD Path:**

```text
UniversalRobots/ur16e/ur16e.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/fmauch/universal_robot)

ur10e

**Asset details**

**USD Path:**

```text
UniversalRobots/ur10e/ur10e.usd
```

**Multiphysics USD Path:**

```text
UniversalRobots/ur10e/ur10e.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Accessories:**

- Robotiq_2f_140
- Robotiq_2f_85

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/fmauch/universal_robot)

ur10

**Asset details**

**USD Path:**

```text
UniversalRobots/ur10/ur10.usd
```

**Multiphysics USD Path:**

```text
UniversalRobots/ur10/ur10.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Accessories:**

- long_suction
- short_suction

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/fmauch/universal_robot)

## Unitree

[Unitree](Isaac_Sim_Assets.md)

Z1

**Asset details**

**USD Path:**

```text
Unitree/Z1/z1.usd
```

**Multiphysics USD Path:**

```text
Unitree/Z1/z1.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

Dex5

**Asset details**

**USD Path:**

```text
Unitree/Dex5/Dex5-URDF-R.usda
```

**Multiphysics USD Path:**

```text
Unitree/Dex5/Dex5-URDF-R/Dex5-URDF-R.usda
```

|  |  |
| --- | --- |
| Number of Joints | 20 |
| Number of Links | 21 |
| Number of DOFs | 20 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

Dex3

**Asset details**

**USD Path:**

```text
Unitree/Dex3/dex3_1_r.usd
```

**Multiphysics USD Path:**

```text
Unitree/Dex3/dex3_1_r/dex3_1_r.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 7 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

## Ufactory

[Ufactory](Isaac_Sim_Assets.md)

xarm_gripper

**Asset details**

**USD Path:**

```text
Ufactory/xarm_gripper/xarm_gripper.usd
```

**Multiphysics USD Path:**

```text
Ufactory/xarm_gripper/xarm_gripper.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

xarm7

**Asset details**

**USD Path:**

```text
Ufactory/xarm7/xarm7.usd
```

**Multiphysics USD Path:**

```text
Ufactory/xarm7/xarm7.usda
```

|  |  |
| --- | --- |
| Number of Joints | 14 |
| Number of Links | 15 |
| Number of DOFs | 13 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

xarm6

**Asset details**

**USD Path:**

```text
Ufactory/xarm6/xarm6.usd
```

**Multiphysics USD Path:**

```text
Ufactory/xarm6/xarm6.usda
```

|  |  |
| --- | --- |
| Number of Joints | 13 |
| Number of Links | 14 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

uf850

**Asset details**

**USD Path:**

```text
Ufactory/uf850/uf850.usd
```

**Multiphysics USD Path:**

```text
Ufactory/uf850/uf850.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

lite6_gripper

**Asset details**

**USD Path:**

```text
Ufactory/lite6_gripper/uf_lite_gripper.usd
```

**Multiphysics USD Path:**

```text
Ufactory/lite6_gripper/uf_lite_gripper/uf_lite_gripper.usda
```

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX JointAPI
- PhysX ArticulationAPI
- PhysX RigidBodyAPI

**License:** `3D Content Sharing Agreement`

lite6

**Asset details**

**USD Path:**

```text
Ufactory/lite6/lite6.usd
```

**Multiphysics USD Path:**

```text
Ufactory/lite6/lite6.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

## Techman

[Techman](Isaac_Sim_Assets.md)

TM12

**Asset details**

**USD Path:**

```text
Techman/TM12/tm12.usd
```

**Multiphysics USD Path:**

```text
Techman/TM12/tm12.usda
```

|  |  |
| --- | --- |
| Number of Joints | 9 |
| Number of Links | 10 |
| Number of DOFs | 6 |

| Sensors | Count |
| --- | --- |
| Camera | 1 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## ShadowRobot

[ShadowRobot](Isaac_Sim_Assets.md)

ShadowHand

**Variant 1**

**USD Path:**

```text
ShadowRobot/ShadowHand/shadow_hand.usd
```

**Multiphysics USD Path:**

```text
ShadowRobot/ShadowHand/shadow_hand/shadow_hand.usda
```

|  |  |
| --- | --- |
| Number of Joints | 25 |
| Number of Links | 26 |
| Number of DOFs | 24 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI

**License:** [BSD-3](https://github.com/shadow-robot/sr_common/blob/noetic-devel/LICENSE)

**Variant 2**

****USD Path:** ShadowRobot/ShadowHand/shadow_hand_instanceable.usd **Multiphysics USD Path:** ShadowRobot/ShadowHandNewton/shadow_hand_instanceable/shadow_hand_instanceable.usda**

|  |  |
| --- | --- |
| Number of Joints | 25 |
| Number of Links | 26 |
| Number of DOFs | 24 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

- This robot is in Isaac Lab

**License:** [BSD-3](https://github.com/shadow-robot/sr_common/blob/noetic-devel/LICENSE)

## Robotiq

[Robotiq](Isaac_Sim_Assets.md)

Hand-E

**Variant 1**

**USD Path:**

```text
Robotiq/Hand-E/Robotiq_Hand_E_base.usd
```

**Multiphysics USD Path:**

```text
Robotiq/Hand-E/Robotiq_Hand_E_base/Robotiq_Hand_E_base.usda
```

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

**Variant 2**

****USD Path:** Robotiq/Hand-E/Robotiq_Hand_E_edit.usd**

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

2F-85

**Asset details**

**USD Path:**

```text
Robotiq/2F-85/Robotiq_2F_85_edit.usd
```

**Multiphysics USD Path:**

```text
Robotiq/2F-85/Robotiq_2F_85.usda
```

|  |  |
| --- | --- |
| Number of Joints | 8 |
| Number of Links | 9 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**Tactile sensor:**

- [TSF-85](https://github.com/Lab-CORO/TSF-85)

**License:** `3D Content Sharing Agreement`

2F-140

**Variant 1**

**USD Path:**

```text
Robotiq/2F-140/2f140_instanceable.usd
```

|  |  |
| --- | --- |
| Number of Joints | 10 |
| Number of Links | 11 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

**Variant 2**

****USD Path:** Robotiq/2F-140/Robotiq_2F_140_base.usd **Multiphysics USD Path:** Robotiq/2F-140/Robotiq_2F_140.usda**

|  |  |
| --- | --- |
| Number of Joints | 8 |
| Number of Links | 9 |
| Number of DOFs | 8 |

**Physics APIs:**

- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

**Variant 3**

****USD Path:** Robotiq/2F-140/Robotiq_2F_140_config.usd**

|  |  |
| --- | --- |
| Number of Joints | 10 |
| Number of Links | 11 |
| Number of DOFs | 10 |

| Sensor/Accessory | Count |
| --- | --- |
| Contact Sensor | 1 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX SceneAPI
- PhysX ResidualReportingAPI
- PhysX MimicJointAPI

**License:** `3D Content Sharing Agreement`

**Variant 4**

****USD Path:** Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd**

|  |  |
| --- | --- |
| Number of Joints | 8 |
| Number of Links | 9 |
| Number of DOFs | 8 |

| Sensor/Accessory | Count |
| --- | --- |
| Contact Sensor | 1 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX MimicJointAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

**Variant 5**

****USD Path:** Robotiq/2F-140/Collected_2f140_instanceable/2f140_instanceable.usd**

|  |  |
| --- | --- |
| Number of Joints | 10 |
| Number of Links | 11 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## Psyonic

[Psyonic](Isaac_Sim_Assets.md)

ability_hand_left_large

**Asset details**

**USD Path:**

```text
Psyonic/ability_hand_left_large/ability_hand_left_large.usd
```

**Multiphysics USD Path:**

```text
Psyonic/ability_hand_left_large/ability_hand_left_large.usda
```

|  |  |
| --- | --- |
| Number of Joints | 12 |
| Number of Links | 13 |
| Number of DOFs | 11 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

ability_hand_left_small

**Asset details**

**USD Path:**

```text
Psyonic/ability_hand_left_small/ability_hand_left_small.usd
```

**Multiphysics USD Path:**

```text
Psyonic/ability_hand_left_small/ability_hand_left_small.usda
```

|  |  |
| --- | --- |
| Number of Joints | 12 |
| Number of Links | 13 |
| Number of DOFs | 11 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

ability_hand_right_large

**Asset details**

**USD Path:**

```text
Psyonic/ability_hand_right_large/ability_hand_right_large.usd
```

**Multiphysics USD Path:**

```text
Psyonic/ability_hand_right_large/ability_hand_right_large.usda
```

|  |  |
| --- | --- |
| Number of Joints | 12 |
| Number of Links | 13 |
| Number of DOFs | 11 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

ability_hand_right_small

**Asset details**

**USD Path:**

```text
Psyonic/ability_hand_right_small/ability_hand_right_small.usd
```

**Multiphysics USD Path:**

```text
Psyonic/ability_hand_right_small/ability_hand_right_small.usda
```

|  |  |
| --- | --- |
| Number of Joints | 12 |
| Number of Links | 13 |
| Number of DOFs | 11 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## Schunk

[Schunk](Isaac_Sim_Assets.md)

egk_25

**Asset details**

**USD Path:**

```text
Schunk/egk_25/schunk_egk_25.usd
```

**Multiphysics USD Path:**

```text
Schunk/egk_25/schunk_egk_25/schunk_egk_25.usda
```

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

egu_50

**Asset details**

**USD Path:**

```text
Schunk/egu_50/schunk_egu_50.usd
```

**Multiphysics USD Path:**

```text
Schunk/egu_50/schunk_egu_50/schunk_egu_50.usda
```

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

ezu_35

**Asset details**

**USD Path:**

```text
Schunk/ezu_35/schunk_ezu_35.usd
```

**Multiphysics USD Path:**

```text
Schunk/ezu_35/schunk_ezu_35/schunk_ezu_35.usda
```

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

svh-flat-l

**Asset details**

**USD Path:**

```text
Schunk/svh-flat-l/svh-flat-l_v2.usd
```

**Multiphysics USD Path:**

```text
Schunk/svh-flat-l/svh-flat-l_v2/svh-flat-l_v2.usda
```

|  |  |
| --- | --- |
| Number of Joints | 24 |
| Number of Links | 25 |
| Number of DOFs | 24 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

svh-flat-r

**Asset details**

**USD Path:**

```text
Schunk/svh-flat-r/svh-flat-r_v2.usd
```

**Multiphysics USD Path:**

```text
Schunk/svh-flat-r/svh-flat-r_v2/svh-flat-r_v2.usda
```

|  |  |
| --- | --- |
| Number of Joints | 24 |
| Number of Links | 25 |
| Number of DOFs | 24 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## RobotStudio

[RobotStudio](Isaac_Sim_Assets.md)

so101_new_calib

**Asset details**

**USD Path:**

```text
RobotStudio/so101_new_calib/so101_new_calib.usd
```

**Multiphysics USD Path:**

```text
RobotStudio/so101_new_calib/so101_new_calib.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [Apache 2.0](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101)

so100

**Asset details**

**USD Path:**

```text
RobotStudio/so100/so100.usd
```

**Multiphysics USD Path:**

```text
RobotStudio/so100/so100.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [Apache 2.0](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101)

## RethinkRobotics

[RethinkRobotics](Isaac_Sim_Assets.md)

Sawyer

**Asset details**

**USD Path:**

```text
RethinkRobotics/Sawyer/sawyer_instanceable.usd
```

**Multiphysics USD Path:**

```text
RethinkRobotics/Sawyer/sawyer_instanceable/sawyer_instanceable.usda
```

|  |  |
| --- | --- |
| Number of Joints | 12 |
| Number of Links | 13 |
| Number of DOFs | 8 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

- This robot is in Isaac Lab

**License:** [Apache 2.0](http://github.com/RethinkRobotics/sawyer_robot)

## Kuka

[Kuka](Isaac_Sim_Assets.md)

KR210_L150

**Asset details**

**USD Path:**

```text
Kuka/KR210_L150/kr210_l150.usd
```

**Multiphysics USD Path:**

```text
Kuka/KR210_L150/kr210_l150.usda
```

|  |  |
| --- | --- |
| Number of Joints | 8 |
| Number of Links | 9 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [Apache 2.0](https://github.com/ros-industrial/kuka_experimental)

## Kinova

[Kinova](Isaac_Sim_Assets.md)

Jaco2

**Variant 1**

**USD Path:**

```text
Kinova/Jaco2/J2N7S300/j2n7s300_instanceable.usd
```

|  |  |
| --- | --- |
| Number of Joints | 14 |
| Number of Links | 15 |
| Number of DOFs | 13 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**Variant 2**

****USD Path:** Kinova/Jaco2/J2N6S300/j2n6s300_instanceable.usd**

|  |  |
| --- | --- |
| Number of Joints | 13 |
| Number of Links | 14 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

Gen3

**Asset details**

**USD Path:**

```text
Kinova/Gen3/gen3n7_instanceable.usd
```

**Multiphysics USD Path:**

```text
Kinova/Gen3/gen3n7_instanceable/gen3n7_instanceable.usda
```

|  |  |
| --- | --- |
| Number of Joints | 8 |
| Number of Links | 9 |
| Number of DOFs | 7 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

## Kawasaki

[Kawasaki](Isaac_Sim_Assets.md)

RS080N

**Asset details**

**USD Path:**

```text
Kawasaki/RS080N/rs080n_onrobot_rg2.usd
```

**Multiphysics USD Path:**

```text
Kawasaki/RS080N/rs080n_onrobot_rg2/rs080n_onrobot_rg2.usda
```

|  |  |
| --- | --- |
| Number of Joints | 15 |
| Number of Links | 16 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

RS025N

**Asset details**

**USD Path:**

```text
Kawasaki/RS025N/rs025n_onrobot_rg2.usd
```

**Multiphysics USD Path:**

```text
Kawasaki/RS025N/rs025n_onrobot_rg2/rs025n_onrobot_rg2.usda
```

|  |  |
| --- | --- |
| Number of Joints | 15 |
| Number of Links | 16 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

RS013N

**Asset details**

**USD Path:**

```text
Kawasaki/RS013N/rs013n_onrobot_rg2.usd
```

**Multiphysics USD Path:**

```text
Kawasaki/RS013N/rs013n_onrobot_rg2/rs013n_onrobot_rg2.usda
```

|  |  |
| --- | --- |
| Number of Joints | 15 |
| Number of Links | 16 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

RS007N

**Asset details**

**USD Path:**

```text
Kawasaki/RS007N/rs007n_onrobot_rg2.usd
```

**Multiphysics USD Path:**

```text
Kawasaki/RS007N/rs007n_onrobot_rg2/rs007n_onrobot_rg2.usda
```

|  |  |
| --- | --- |
| Number of Joints | 15 |
| Number of Links | 16 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

RS007L

**Asset details**

**USD Path:**

```text
Kawasaki/RS007L/rs007l_onrobot_rg2.usd
```

**Multiphysics USD Path:**

```text
Kawasaki/RS007L/rs007l_onrobot_rg2/rs007l_onrobot_rg2.usda
```

|  |  |
| --- | --- |
| Number of Joints | 15 |
| Number of Links | 16 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## FrankaRobotics

[FrankaRobotics](Isaac_Sim_Assets.md)

FrankaPanda

**Asset details**

**USD Path:**

```text
FrankaRobotics/FrankaPanda/franka.usd
```

**Multiphysics USD Path:**

```text
FrankaRobotics/FrankaPanda/franka/franka.usda
```

|  |  |
| --- | --- |
| Number of Joints | 10 |
| Number of Links | 11 |
| Number of DOFs | 9 |

**Accessories:**

- AlternateFinger
- Default
- Robotiq_2F_85

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX RigidBodyAPI

**License:** [Apache 2.0](https://github.com/frankaemika/franka_ros/tree/kinetic-devel/franka_description)

FrankaFR3

**Asset details**

**USD Path:**

```text
FrankaRobotics/FrankaFR3/fr3.usd
```

**Multiphysics USD Path:**

```text
FrankaRobotics/FrankaFR3/fr3/fr3.usda
```

|  |  |
| --- | --- |
| Number of Joints | 12 |
| Number of Links | 13 |
| Number of DOFs | 9 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

**License:** [Apache 2.0](https://github.com/frankaemika/franka_ros/tree/kinetic-devel/franka_description)

FrankaEmika

**Asset details**

**USD Path:**

```text
FrankaRobotics/FrankaEmika/panda_instanceable.usd
```

**Multiphysics USD Path:**

```text
FrankaRobotics/FrankaEmika/panda_instanceable/panda_instanceable.usda
```

|  |  |
| --- | --- |
| Number of Joints | 10 |
| Number of Links | 11 |
| Number of DOFs | 9 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [Apache 2.0](https://github.com/frankaemika/franka_ros/tree/kinetic-devel/franka_description)

FactoryFranka

**Variant 1**

**USD Path:**

```text
FrankaRobotics/FactoryFranka/factory_franka.usd
```

**Multiphysics USD Path:**

```text
FrankaRobotics/FactoryFranka/factory_franka/factory_franka.usda
```

|  |  |
| --- | --- |
| Number of Joints | 11 |
| Number of Links | 12 |
| Number of DOFs | 9 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI

**License:** [Apache 2.0](https://github.com/frankaemika/franka_ros/tree/kinetic-devel/franka_description)

**Variant 2**

****USD Path:** FrankaRobotics/FactoryFranka/factory_franka_instanceable.usd**

|  |  |
| --- | --- |
| Number of Joints | 11 |
| Number of Links | 12 |
| Number of DOFs | 9 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [Apache 2.0](https://github.com/frankaemika/franka_ros/tree/kinetic-devel/franka_description)

## Flexiv

[Flexiv](Isaac_Sim_Assets.md)

Rizon4

**Asset details**

**USD Path:**

```text
Flexiv/Rizon4/flexiv_rizon4.usd
```

**Multiphysics USD Path:**

```text
Flexiv/Rizon4/flexiv_rizon4/flexiv_rizon4.usda
```

|  |  |
| --- | --- |
| Number of Joints | 8 |
| Number of Links | 9 |
| Number of DOFs | 7 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## Fanuc

[Fanuc](Isaac_Sim_Assets.md)

CRX10IAL

**Asset details**

**USD Path:**

```text
Fanuc/crx10ia_l/crx10ia_l.usd
```

**Multiphysics USD Path:**

```text
Fanuc/crx10ia_l/crx10ia_l.usda
```

|  |  |
| --- | --- |
| Number of Joints | 9 |
| Number of Links | 10 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

cr_50f_16b

**Asset details**

**USD Path:**

```text
Fanuc/cr_50f_16b/cr_50f_16b.usd
```

**Multiphysics USD Path:**

```text
Fanuc/cr_50f_16b/cr_50f_16b.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

crx10ia

**Asset details**

**USD Path:**

```text
Fanuc/crx10ia/crx10ia.usd
```

**Multiphysics USD Path:**

```text
Fanuc/crx10ia/crx10ia.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

crx5ia

**Asset details**

**USD Path:**

```text
Fanuc/crx5ia/crx5ia.usd
```

**Multiphysics USD Path:**

```text
Fanuc/crx5ia/crx5ia.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

lrmate200id

**Asset details**

**USD Path:**

```text
Fanuc/lrmate200id/lrmate200id.usd
```

**Multiphysics USD Path:**

```text
Fanuc/lrmate200id/lrmate200id.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

m710ic_50

**Asset details**

**USD Path:**

```text
Fanuc/m710ic_50/m710ic_50.usd
```

**Multiphysics USD Path:**

```text
Fanuc/m710ic_50/m710ic_50.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

r2000ic_165f

**Asset details**

**USD Path:**

```text
Fanuc/r2000ic_165f/r2000ic_165f.usd
```

**Multiphysics USD Path:**

```text
Fanuc/r2000ic_165f/r2000ic_165f.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

sr12ia

**Asset details**

**USD Path:**

```text
Fanuc/sr12ia/sr12ia.usd
```

**Multiphysics USD Path:**

```text
Fanuc/sr12ia/sr12ia.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

sr3ia

**Asset details**

**USD Path:**

```text
Fanuc/sr3ia/sr3ia.usd
```

**Multiphysics USD Path:**

```text
Fanuc/sr3ia/sr3ia.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

m900ib280

**Asset details**

**USD Path:**

```text
Fanuc/m900ib280/m900ib280.usd
```

**Multiphysics USD Path:**

```text
Fanuc/m900ib280/m900ib280.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

More

**Note**

Additional FANUC robot assets (84+ models) can be found in the Content Browser at `IsaacSim/Robots/Fanuc`. Multiphysics-ready counterparts are also available at `IsaacSim/Robots_Multiphysics/Fanuc` (see [Multiphysics Robots](Isaac_Sim_Assets.md)); the large majority of the FANUC fleet has been validated , matching the individually listed models above.

## Denso

[Denso](Isaac_Sim_Assets.md)

CobottaPro900

**Asset details**

**USD Path:**

```text
Denso/CobottaPro900/cobotta_pro_900.usd
```

**Multiphysics USD Path:**

```text
Denso/CobottaPro900/cobotta_pro_900/cobotta_pro_900.usda
```

|  |  |
| --- | --- |
| Number of Joints | 14 |
| Number of Links | 15 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

CobottaPro1300

**Asset details**

**USD Path:**

```text
Denso/CobottaPro1300/cobotta_pro_1300.usd
```

**Multiphysics USD Path:**

```text
Denso/CobottaPro1300/cobotta_pro_1300/cobotta_pro_1300.usda
```

|  |  |
| --- | --- |
| Number of Joints | 14 |
| Number of Links | 15 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## Comau

[Comau](Isaac_Sim_Assets.md)

n-220-27

**Asset details**

**USD Path:**

```text
comau/n-220-27/n-220-27.usd
```

**Multiphysics USD Path:**

```text
comau/n-220-27/n-220-27.usda
```

|  |  |
| --- | --- |
| Number of Joints | 7 |
| Number of Links | 8 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

## Addverb

[Addverb](Isaac_Sim_Assets.md)

Syncro5

**Asset details**

**USD Path:**

```text
Addverb/Syncro5/Syncro5.usda
```

**Multiphysics USD Path:**

```text
Addverb/Syncro5/Syncro5.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**License:** `3D Content Sharing Agreement`

Syncro10

**Asset details**

**USD Path:**

```text
Addverb/Syncro10/Syncro10.usda
```

**Multiphysics USD Path:**

```text
Addverb/Syncro10/Syncro10.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**License:** `3D Content Sharing Agreement`

## Mecademic

[Mecademic](Isaac_Sim_Assets.md)

meca500

**Asset details**

**USD Path:**

```text
Mecademic/meca500/meca500.usda
```

**Multiphysics USD Path:**

```text
Mecademic/meca500/meca500.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**License:** [Apache 2.0](https://github.com/maximeriera/mecademic-ros)

## OpenArm

[OpenArm](Isaac_Sim_Assets.md)

openarm_unimanual

**Asset details**

**USD Path:**

```text
OpenArm/openarm_unimanual/openarm_unimanual.usd
```

**Multiphysics USD Path:**

```text
OpenArm/openarm_unimanual/openarm_unimanual.usda
```

|  |  |
| --- | --- |
| Number of Joints | 11 |
| Number of Links | 12 |
| Number of DOFs | 11 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI
- PhysX MimicJointAPI

**License:** [Apache 2.0](https://github.com/enactic/openarm)

openarm_bimanual

**Asset details**

**USD Path:**

```text
OpenArm/openarm_bimanual/openarm_bimanual.usd
```

**Multiphysics USD Path:**

```text
OpenArm/openarm_bimanual/openarm_bimanual.usda
```

|  |  |
| --- | --- |
| Number of Joints | 22 |
| Number of Links | 23 |
| Number of DOFs | 22 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI
- PhysX MimicJointAPI

**License:** [Apache 2.0](https://github.com/enactic/openarm)

## I2RT

[I2RT](Isaac_Sim_Assets.md)

yam

**Asset details**

**Multiphysics USD Path:**

```text
I2RT/yam/yam.usda
```

|  |  |
| --- | --- |
| Number of Joints | 9 |
| Number of Links | 10 |
| Number of DOFs | 9 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI
- Physics RigidBodyAPI

**License:** [MIT](https://github.com/i2rt-robotics/i2rt)

---

<!-- page: assets/usd_assets_robots_humanoid | Humanoid Robot Assets -->

# Humanoid Robot Assets

Browse simulation-ready humanoid robots by manufacturer.

Paths labeled **USD Path** are relative to `Isaac Sim/Robots`. Multiphysics paths are relative to `Isaac Sim/Robots_Multiphysics`. See [Multiphysics Robots](Isaac_Sim_Assets.md) for details. To open a **SimReady package**, [download the complete package](Digital_Twin.md) using the linked dataset, revision, and folder. Open the listed USD file with its payloads in place.

**Overview**

**Wheeled**

**Manipulator**

**Humanoid**

**Quadruped**

**Holonomic**

**Aerial**

**Simple**

**Mobile Manipulator**

1asset

XiaoPeng

1 asset

Browse XiaoPeng humanoid robots and their available variants.

[XiaoPeng, 1 asset, Browse XiaoPeng humanoid robots and their available variants.](Isaac_Sim_Assets.md)

1asset

X-Humanoid

1 asset

Browse X-Humanoid humanoid robots and their available variants.

[X-Humanoid, 1 asset, Browse X-Humanoid humanoid robots and their available variants.](Isaac_Sim_Assets.md)

3assets

Unitree

3 assets

Browse Unitree humanoid robots and their available variants.

[Unitree, 3 assets, Browse Unitree humanoid robots and their available variants.](Isaac_Sim_Assets.md)

1asset

SanctuaryAI

1 asset

Browse SanctuaryAI humanoid robots and their available variants.

[SanctuaryAI, 1 asset, Browse SanctuaryAI humanoid robots and their available variants.](Isaac_Sim_Assets.md)

1asset

RobotEra

1 asset

Browse RobotEra humanoid robots and their available variants.

[RobotEra, 1 asset, Browse RobotEra humanoid robots and their available variants.](Isaac_Sim_Assets.md)

1asset

Ihmcrobotics

1 asset

Browse Ihmcrobotics humanoid robots and their available variants.

[Ihmcrobotics, 1 asset, Browse Ihmcrobotics humanoid robots and their available variants.](Isaac_Sim_Assets.md)

1asset

FourierIntelligence

1 asset

Browse FourierIntelligence humanoid robots and their available variants.

[FourierIntelligence, 1 asset, Browse FourierIntelligence humanoid robots and their available variants.](Isaac_Sim_Assets.md)

2assets

Agility

2 assets

Browse Agility humanoid robots and their available variants.

[Agility, 2 assets, Browse Agility humanoid robots and their available variants.](Isaac_Sim_Assets.md)

5assets

AgiBot

5 assets

Browse AgiBot humanoid robots and their available variants.

[AgiBot, 5 assets, Browse AgiBot humanoid robots and their available variants.](Isaac_Sim_Assets.md)

1asset

1X

1 asset

Browse 1X humanoid robots and their available variants.

[1X, 1 asset, Browse 1X humanoid robots and their available variants.](Isaac_Sim_Assets.md)

1asset

BoosterRobotics

1 asset

Browse BoosterRobotics humanoid robots and their available variants.

[BoosterRobotics, 1 asset, Browse BoosterRobotics humanoid robots and their available variants.](Isaac_Sim_Assets.md)

## XiaoPeng

[XiaoPeng](Isaac_Sim_Assets.md)

PX5

**Variant 1**

**USD Path:**

```text
XiaoPeng/PX5/px5.usd
```

**Multiphysics USD Path:**

```text
XiaoPeng/PX5/px5.usda
```

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 16 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

**Variant 2**

****USD Path:** XiaoPeng/PX5/px5_without_housing.usd**

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 16 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## X-Humanoid

[X-Humanoid](Isaac_Sim_Assets.md)

Tien Kung

**Asset details**

**USD Path:**

```text
XHumanoid/Tien Kung/tienkung.usd
```

**Multiphysics USD Path:**

```text
XHumanoid/Tien Kung/tienkung/tienkung.usda
```

|  |  |
| --- | --- |
| Number of Joints | 59 |
| Number of Links | 60 |
| Number of DOFs | 54 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI

**License:** `3D Content Sharing Agreement`

## Unitree

[Unitree](Isaac_Sim_Assets.md)

H1

**Asset details**

**USD Path:**

```text
Unitree/H1/h1.usd
```

**Multiphysics USD Path:**

```text
Unitree/H1/h1.usda
```

|  |  |
| --- | --- |
| Number of Joints | 24 |
| Number of Links | 25 |
| Number of DOFs | 19 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

G1_23dof

**Variant 1**

**USD Path:**

```text
Unitree/G1_23dof/g1.usd
```

**Multiphysics USD Path:**

```text
Unitree/G1_23dof/g1/g1.usda
```

|  |  |
| --- | --- |
| Number of Joints | N/A |
| Number of Links | N/A |
| Number of DOFs | N/A |

**Physics APIs:**

- PhysX SceneAPI
- PhysX CollisionAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

**Variant 2**

****USD Path:** Unitree/G1_23dof/g1_minimal.usd**

|  |  |
| --- | --- |
| Number of Joints | N/A |
| Number of Links | N/A |
| Number of DOFs | N/A |

**Physics APIs:**

- PhysX SceneAPI
- PhysX CollisionAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

G1

**Asset details**

**USD Path:**

```text
Unitree/G1/g1.usd
```

**Multiphysics USD Path:**

```text
Unitree/G1/g1.usda
```

|  |  |
| --- | --- |
| Number of Joints | 45 |
| Number of Links | 46 |
| Number of DOFs | 43 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

## SanctuaryAI

[SanctuaryAI](Isaac_Sim_Assets.md)

Phoenix

**Asset details**

**USD Path:**

```text
SanctuaryAI/Phoenix/phoenix.usd
```

**Multiphysics USD Path:**

```text
SanctuaryAI/Phoenix/phoenix.usda
```

|  |  |
| --- | --- |
| Number of Joints | 77 |
| Number of Links | 78 |
| Number of DOFs | 77 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## RobotEra

[RobotEra](Isaac_Sim_Assets.md)

STAR1

**Asset details**

**USD Path:**

```text
RobotEra/STAR1/star1.usd
```

**Multiphysics USD Path:**

```text
RobotEra/STAR1/star1.usda
```

|  |  |
| --- | --- |
| Number of Joints | 55 |
| Number of Links | 56 |
| Number of DOFs | 55 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

## Ihmcrobotics

[Ihmcrobotics](Isaac_Sim_Assets.md)

Valkyrie

**Asset details**

**USD Path:**

```text
Ihmcrobotics/Valkyrie/valkyrie.usd
```

**Multiphysics USD Path:**

```text
Ihmcrobotics/Valkyrie/valkyrie.usda
```

|  |  |
| --- | --- |
| Number of Joints | 25 |
| Number of Links | 26 |
| Number of DOFs | 25 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [Apache 2.0](https://github.com/ihmcrobotics/valkyrie)

## FourierIntelligence

[FourierIntelligence](Isaac_Sim_Assets.md)

GR-1

**Variant 1**

**USD Path:**

```text
FourierIntelligence/GR-1/GR1T2_fourier_hand_6dof/GR1T2_fourier_hand_6dof.usd
```

|  |  |
| --- | --- |
| Number of Joints | 54 |
| Number of Links | 55 |
| Number of DOFs | 54 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX JointAPI
- PhysX SceneAPI
- PhysX ArticulationAPI

- This robot is in Isaac Lab

**License:** `3D Content Sharing Agreement`

**Variant 2**

****USD Path:** FourierIntelligence/GR-1/GR1T1/GR1_T1.usd**

|  |  |
| --- | --- |
| Number of Joints | 40 |
| Number of Links | 41 |
| Number of DOFs | 32 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## Agility

[Agility](Isaac_Sim_Assets.md)

Digit

**Asset details**

**USD Path:**

```text
Agility/Digit/digit_v4.usd
```

**Multiphysics USD Path:**

```text
Agility/Digit/digit_v4/digit_v4.usda
```

|  |  |
| --- | --- |
| Number of Joints | 42 |
| Number of Links | 43 |
| Number of DOFs | 38 |

| Sensors | Count |
| --- | --- |
| Camera | 4 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX JointAPI
- PhysX CollisionAPI
- PhysX ArticulationAPI

- This robot is in Isaac Lab

**License:** `3D Content Sharing Agreement`

Cassie

**Asset details**

**USD Path:**

```text
Agility/Cassie/cassie.usd
```

**Multiphysics USD Path:**

```text
Agility/Cassie/cassie.usda
```

|  |  |
| --- | --- |
| Number of Joints | 14 |
| Number of Links | 15 |
| Number of DOFs | 14 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI

**License:** `3D Content Sharing Agreement`

## AgiBot

[AgiBot](Isaac_Sim_Assets.md)

A2D

**Asset details**

**USD Path:**

```text
Agibot/A2D/A2D.usd
```

**Multiphysics USD Path:**

```text
Agibot/A2D/A2D.usda
```

|  |  |
| --- | --- |
| Number of Joints | 34 |
| Number of Links | 35 |
| Number of DOFs | 34 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

Raise A3 Ultra (T3D0)

**Asset details**

**Content Browser path:**

```text
Isaac Sim/SimReady/OEMs/AGIBOT-Yuanzheng/Raise_A3_Ultra_T3d0/2026.10.23/interface.usda
```

**SimReady package:** [raise_a3_ultra_t3d0 on Hugging Face](https://huggingface.co/datasets/AGIBOT-Yuanzheng/A3_Ultra_usd/tree/d24fd57ec9a9e917741fa9e871a71907ea7e2307/raise_a3_ultra_t3d0)

**USD path in package:**

```text
simready_usd/interface.usda
```

|  |  |
| --- | --- |
| Authored Joints | 82 |
| Revolute Joints | 63 |
| Rigid Bodies | 83 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI
- PhysX CollisionAPI
- PhysX ConvexDecompositionCollisionAPI
- PhysX ConvexHullCollisionAPI

**License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

X2 Ultra

**Asset details**

**SimReady package:** [x2_ultra on Hugging Face](https://huggingface.co/datasets/AGIBOT-X/simready-assets/tree/78832023b62077e7fa09bbd659059720470c0da4/x2_ultra)

**USD path in package:**

```text
simready_usd/x2_ultra.usda
```

|  |  |
| --- | --- |
| Authored Joints | 31 |
| Revolute Joints | 31 |
| Rigid Bodies | 32 |

**Physics APIs:**

- PhysX JointAPI

**License:** [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)

X2 Ultra (new version)

**Asset details**

**SimReady package:** [x2_ultra_new_version on Hugging Face](https://huggingface.co/datasets/AGIBOT-X/simready-assets/tree/3894ec8cb9b8ed738d76c3811282e45d9c760204/x2_ultra_new_version)

**USD path in package:**

```text
simready_usd/x2_ultra_new_version.usda
```

|  |  |
| --- | --- |
| Authored Joints | 31 |
| Revolute Joints | 31 |
| Rigid Bodies | 32 |

**Physics APIs:**

- PhysX JointAPI

**License:** [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)

X2 EDU

**Asset details**

**SimReady package:** [x2_edu on Hugging Face](https://huggingface.co/datasets/AGIBOT-X/simready-assets/tree/2dc93d4f671d4378acbb45a0c556363d23fb94f7/x2_edu)

**USD path in package:**

```text
simready_usd/x2_edu.usda
```

|  |  |
| --- | --- |
| Authored Joints | 29 |
| Revolute Joints | 29 |
| Rigid Bodies | 30 |

**Physics APIs:**

- PhysX JointAPI

**License:** [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)

## 1X

[1X](Isaac_Sim_Assets.md)

Neo

**Asset details**

**USD Path:**

```text
1X/Neo/Neo.usd
```

**Multiphysics USD Path:**

```text
1X/Neo/Neo.usda
```

|  |  |
| --- | --- |
| Number of Joints | 33 |
| Number of Links | 34 |
| Number of DOFs | 33 |

**Physics APIs:**

- PhysX MimicJointAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

## BoosterRobotics

[BoosterRobotics](Isaac_Sim_Assets.md)

BoosterT1

**Asset details**

**USD Path:**

```text
BoosterRobotics/BoosterT1/T1_locomotion.usd
```

**Multiphysics USD Path:**

```text
BoosterRobotics/BoosterT1/T1_locomotion/T1_locomotion.usda
```

|  |  |
| --- | --- |
| Number of Joints | 23 |
| Number of Links | 24 |
| Number of DOFs | 23 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [Apache 2.0](https://github.com/BoosterRobotics/booster_gym)

---

<!-- page: assets/usd_assets_robots_quadruped | Quadruped Robot Assets -->

# Quadruped Robot Assets

Browse simulation-ready quadruped robots by manufacturer.

Every **USD Path** is relative to `Isaac Sim/Robots`. Multiphysics paths are relative to `Isaac Sim/Robots_Multiphysics`. See [Multiphysics Robots](Isaac_Sim_Assets.md) for details.

**Overview**

**Wheeled**

**Manipulator**

**Humanoid**

**Quadruped**

**Holonomic**

**Aerial**

**Simple**

**Mobile Manipulator**

6assets

Unitree

6 assets

Browse Unitree quadruped robots and their available variants.

[Unitree, 6 assets, Browse Unitree quadruped robots and their available variants.](Isaac_Sim_Assets.md)

1asset

IsaacSim

1 asset

Browse IsaacSim quadruped robots and their available variants.

[IsaacSim, 1 asset, Browse IsaacSim quadruped robots and their available variants.](Isaac_Sim_Assets.md)

1asset

BostonDynamics

1 asset

Browse BostonDynamics quadruped robots and their available variants.

[BostonDynamics, 1 asset, Browse BostonDynamics quadruped robots and their available variants.](Isaac_Sim_Assets.md)

3assets

ANYbotics

3 assets

Browse ANYbotics quadruped robots and their available variants.

[ANYbotics, 3 assets, Browse ANYbotics quadruped robots and their available variants.](Isaac_Sim_Assets.md)

3assets

DeepRobotics

3 assets

Browse DeepRobotics quadruped robots and their available variants.

[DeepRobotics, 3 assets, Browse DeepRobotics quadruped robots and their available variants.](Isaac_Sim_Assets.md)

1asset

Addverb

1 asset

Browse Addverb quadruped robots and their available variants.

[Addverb, 1 asset, Browse Addverb quadruped robots and their available variants.](Isaac_Sim_Assets.md)

## Unitree

[Unitree](Isaac_Sim_Assets.md)

laikago

**Asset details**

**USD Path:**

```text
Unitree/laikago/laikago.usd
```

**Multiphysics USD Path:**

```text
Unitree/laikago/laikago.usda
```

|  |  |
| --- | --- |
| Number of Joints | 12 |
| Number of Links | 13 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

aliengo

**Asset details**

**USD Path:**

```text
Unitree/aliengo/aliengo.usd
```

**Multiphysics USD Path:**

```text
Unitree/aliengo/aliengo.usda
```

|  |  |
| --- | --- |
| Number of Joints | 12 |
| Number of Links | 13 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

Go2

**Asset details**

**USD Path:**

```text
Unitree/Go2/go2.usd
```

**Multiphysics USD Path:**

```text
Unitree/Go2/go2.usda
```

|  |  |
| --- | --- |
| Number of Joints | 38 |
| Number of Links | 39 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

Go1

**Variant 1**

**USD Path:**

```text
Unitree/Go1/go1.usd
```

**Multiphysics USD Path:**

```text
Unitree/Go1/go1.usda
```

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

**Variant 2**

****USD Path:** Unitree/Go1/go1_sensor.usd**

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 12 |

| Sensor/Accessory | Count |
| --- | --- |
| Contact Sensor | 4 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

B2

**Asset details**

**USD Path:**

```text
Unitree/B2/b2.usd
```

**Multiphysics USD Path:**

```text
Unitree/B2/b2.usda
```

|  |  |
| --- | --- |
| Number of Joints | 30 |
| Number of Links | 31 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

A1

**Asset details**

**USD Path:**

```text
Unitree/A1/a1.usd
```

**Multiphysics USD Path:**

```text
Unitree/A1/a1.usda
```

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/unitreerobotics/unitree_ros)

## IsaacSim

[IsaacSim](Isaac_Sim_Assets.md)

Ant

**Variant 1**

**USD Path:**

```text
IsaacSim/Ant/ant.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/Ant/ant.usda
```

|  |  |
| --- | --- |
| Number of Joints | 8 |
| Number of Links | 9 |
| Number of DOFs | 8 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [MIT](https://github.com/openai/gym/blob/master/LICENSE.md)

**Variant 2**

****USD Path:** IsaacSim/Ant/ant_colored.usd**

|  |  |
| --- | --- |
| Number of Joints | N/A |
| Number of Links | N/A |
| Number of DOFs | N/A |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX CollisionAPI
- PhysX SceneAPI

**License:** [MIT](https://github.com/openai/gym/blob/master/LICENSE.md)

**Variant 3**

****USD Path:** IsaacSim/Ant/ant_instanceable.usd**

|  |  |
| --- | --- |
| Number of Joints | 8 |
| Number of Links | 9 |
| Number of DOFs | 8 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

- This robot is in Isaac Lab

**License:** [MIT](https://github.com/openai/gym/blob/master/LICENSE.md)

## BostonDynamics

[BostonDynamics](Isaac_Sim_Assets.md)

spot

**Asset details**

**USD Path:**

```text
BostonDynamics/spot/spot.usd
```

**Multiphysics USD Path:**

```text
BostonDynamics/spot/spot.usda
```

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

- This robot is in Isaac Lab

**License:** `3D Content Sharing Agreement`

## ANYbotics

[ANYbotics](Isaac_Sim_Assets.md)

anymal_d

**Asset details**

**USD Path:**

```text
ANYbotics/anymal_d/anymal_d.usd
```

**Multiphysics USD Path:**

```text
ANYbotics/anymal_d/anymal_d.usda
```

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/ANYbotics/anymal_d_simple_description/blob/master/LICENSE)

anymal_c

**Asset details**

**USD Path:**

```text
ANYbotics/anymal_c/anymal_c.usd
```

**Multiphysics USD Path:**

```text
ANYbotics/anymal_c/anymal_c.usda
```

|  |  |
| --- | --- |
| Number of Joints | 17 |
| Number of Links | 18 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/ANYbotics/anymal_c_simple_description/blob/master/LICENSE)

anymal_b

**Asset details**

**USD Path:**

```text
ANYbotics/anymal_b/anymal_b.usd
```

**Multiphysics USD Path:**

```text
ANYbotics/anymal_b/anymal_b.usda
```

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** [BSD-3](https://github.com/ANYbotics/anymal_b_simple_description/blob/master/LICENSE)

## DeepRobotics

[DeepRobotics](Isaac_Sim_Assets.md)

X30

**Asset details**

**USD Path:**

```text
DeepRobotics/X30/X30.usd
```

**Multiphysics USD Path:**

```text
DeepRobotics/X30/X30.usda
```

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/DeepRoboticsLab/deep_robotics_model/blob/main/LICENSE.txt)

M20

**Asset details**

**USD Path:**

```text
DeepRobotics/M20/M20.usd
```

**Multiphysics USD Path:**

```text
DeepRobotics/M20/M20.usda
```

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 16 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/DeepRoboticsLab/deep_robotics_model/blob/main/LICENSE.txt)

Lite3

**Asset details**

**USD Path:**

```text
DeepRobotics/Lite3/Lite3.usd
```

**Multiphysics USD Path:**

```text
DeepRobotics/Lite3/Lite3.usda
```

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/DeepRoboticsLab/deep_robotics_model/blob/main/LICENSE.txt)

## Addverb

[Addverb](Isaac_Sim_Assets.md)

Trakr

**Asset details**

**USD Path:**

```text
Addverb/Trakr/trakr.usd
```

**Multiphysics USD Path:**

```text
Addverb/Trakr/trakr.usda
```

|  |  |
| --- | --- |
| Number of Joints | 16 |
| Number of Links | 17 |
| Number of DOFs | 12 |

**License:** `3D Content Sharing Agreement`

---

<!-- page: assets/usd_assets_robots_holonomic | Holonomic Robot Assets -->

# Holonomic Robot Assets

Browse simulation-ready holonomic mobile robots by manufacturer.

Every **USD Path** is relative to `Isaac Sim/Robots`. Multiphysics paths are relative to `Isaac Sim/Robots_Multiphysics`. See [Multiphysics Robots](Isaac_Sim_Assets.md) for details.

**Overview**

**Wheeled**

**Manipulator**

**Humanoid**

**Quadruped**

**Holonomic**

**Aerial**

**Simple**

**Mobile Manipulator**

1asset

NVIDIA

1 asset

Browse NVIDIA holonomic mobile robots and their available variants.

[NVIDIA, 1 asset, Browse NVIDIA holonomic mobile robots and their available variants.](Isaac_Sim_Assets.md)

1asset

Fraunhofer

1 asset

Browse Fraunhofer holonomic mobile robots and their available variants.

[Fraunhofer, 1 asset, Browse Fraunhofer holonomic mobile robots and their available variants.](Isaac_Sim_Assets.md)

## NVIDIA

[NVIDIA](Isaac_Sim_Assets.md)

Kaya

**Variant 1**

**USD Path:**

```text
NVIDIA/Kaya/kaya.usd
```

**Multiphysics USD Path:**

```text
NVIDIA/Kaya/kaya.usda
```

|  |  |
| --- | --- |
| Number of Joints | 33 |
| Number of Links | 34 |
| Number of DOFs | 33 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI

**License:** NVIDIA

**Variant 2**

****USD Path:** NVIDIA/Kaya/kaya_ogn_gamepad.usd**

|  |  |
| --- | --- |
| Number of Joints | N/A |
| Number of Links | N/A |
| Number of DOFs | N/A |

**Physics APIs:**

- PhysX SceneAPI
- PhysX CollisionAPI
- PhysX JointAPI
- PhysX ArticulationAPI

**License:** NVIDIA

## Fraunhofer

[Fraunhofer](Isaac_Sim_Assets.md)

O3dyn

**Variant 1**

**USD Path:**

```text
Fraunhofer/O3dyn/o3dyn.usd
```

**Multiphysics USD Path:**

```text
Fraunhofer/O3dyn/o3dyn.usda
```

|  |  |
| --- | --- |
| Number of Joints | 76 |
| Number of Links | 77 |
| Number of DOFs | 64 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI
- PhysX SceneAPI

**License:** `3D Content Sharing Agreement`

**Variant 2**

****USD Path:** Fraunhofer/O3dyn/o3dyn_controller.usd**

|  |  |
| --- | --- |
| Number of Joints | N/A |
| Number of Links | N/A |
| Number of DOFs | N/A |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX CollisionAPI
- PhysX JointAPI
- PhysX ArticulationAPI
- PhysX SceneAPI

**License:** `3D Content Sharing Agreement`

**Variant 3**

****USD Path:** Fraunhofer/O3dyn/o3dyn_trimmed.usd**

|  |  |
| --- | --- |
| Number of Joints | 52 |
| Number of Links | 53 |
| Number of DOFs | 40 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI
- PhysX CollisionAPI
- PhysX SceneAPI

**License:** `3D Content Sharing Agreement`

---

<!-- page: assets/usd_assets_robots_aerial | Aerial Robot Assets -->

# Aerial Robot Assets

Browse simulation-ready aerial robots and drones by manufacturer.

Every **USD Path** is relative to `Isaac Sim/Robots`. Multiphysics paths are relative to `Isaac Sim/Robots_Multiphysics`. See [Multiphysics Robots](Isaac_Sim_Assets.md) for details.

**Overview**

**Wheeled**

**Manipulator**

**Humanoid**

**Quadruped**

**Holonomic**

**Aerial**

**Simple**

**Mobile Manipulator**

1asset

NASA

1 asset

Browse NASA aerial robots and drones and their available variants.

[NASA, 1 asset, Browse NASA aerial robots and drones and their available variants.](Isaac_Sim_Assets.md)

1asset

IsaacSim

1 asset

Browse IsaacSim aerial robots and drones and their available variants.

[IsaacSim, 1 asset, Browse IsaacSim aerial robots and drones and their available variants.](Isaac_Sim_Assets.md)

1asset

Bitcraze

1 asset

Browse Bitcraze aerial robots and drones and their available variants.

[Bitcraze, 1 asset, Browse Bitcraze aerial robots and drones and their available variants.](Isaac_Sim_Assets.md)

1asset

NTNU

1 asset

Browse NTNU aerial robots and drones and their available variants.

[NTNU, 1 asset, Browse NTNU aerial robots and drones and their available variants.](Isaac_Sim_Assets.md)

## NASA

[NASA](Isaac_Sim_Assets.md)

Ingenuity

**Asset details**

**USD Path:**

```text
NASA/Ingenuity/ingenuity.usd
```

**Multiphysics USD Path:**

```text
NASA/Ingenuity/ingenuity.usda
```

|  |  |
| --- | --- |
| Number of Joints | 4 |
| Number of Links | 5 |
| Number of DOFs | 4 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX CollisionAPI

**License:** [NASA/JPL-Caltech 3D Model Download](https://science.nasa.gov/resource/mars-ingenuity-helicopter-3d-model)

## IsaacSim

[IsaacSim](Isaac_Sim_Assets.md)

Quadcopter

**Asset details**

**USD Path:**

```text
IsaacSim/Quadcopter/quadcopter.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/Quadcopter/quadcopter.usda
```

|  |  |
| --- | --- |
| Number of Joints | 8 |
| Number of Links | 9 |
| Number of DOFs | 8 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

## Bitcraze

[Bitcraze](Isaac_Sim_Assets.md)

Crazyflie

**Asset details**

**USD Path:**

```text
Bitcraze/Crazyflie/cf2x.usd
```

**Multiphysics USD Path:**

```text
Bitcraze/Crazyflie/cf2x/cf2x.usda
```

|  |  |
| --- | --- |
| Number of Joints | 4 |
| Number of Links | 5 |
| Number of DOFs | 4 |

**Physics APIs:**

- PhysX ArticulationAPI

- This robot is in Isaac Lab

**License:** [MIT](https://github.com/bitcraze/crazyflie-simulation/blob/main/LICENSE)

## NTNU

[NTNU](Isaac_Sim_Assets.md)

ARL-Robot-1

**Asset details**

**USD Path:**

```text
NTNU/ARL-Robot-1/arl_robot_1.usd
```

**Multiphysics USD Path:**

```text
NTNU/ARL-Robot-1/arl_robot_1/arl_robot_1.usda
```

|  |  |
| --- | --- |
| Number of Joints | 4 |
| Number of Links | 5 |
| Number of DOFs | 4 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [BSD-3](https://github.com/ntnu-arl/robot_model)

---

<!-- page: assets/usd_assets_robots_isaac_sim_simple | Isaac Sim Simple Robot Assets -->

# Isaac Sim Simple Robot Assets

Browse simulation-ready simplified Isaac Sim reference robots by manufacturer.

Every **USD Path** is relative to `Isaac Sim/Robots`. Multiphysics paths are relative to `Isaac Sim/Robots_Multiphysics`. See [Multiphysics Robots](Isaac_Sim_Assets.md) for details.

**Overview**

**Wheeled**

**Manipulator**

**Humanoid**

**Quadruped**

**Holonomic**

**Aerial**

**Simple**

**Mobile Manipulator**

8assets

IsaacSim

8 assets

Browse IsaacSim simplified Isaac Sim reference robots and their available variants.

[IsaacSim, 8 assets, Browse IsaacSim simplified Isaac Sim reference robots and their available variants.](Isaac_Sim_Assets.md)

## IsaacSim

[IsaacSim](Isaac_Sim_Assets.md)

Vehicle

**Asset details**

**USD Path:**

```text
IsaacSim/Vehicle/basic_vehicle_m.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/Vehicle/basic_vehicle_m/basic_vehicle_m.usda
```

|  |  |
| --- | --- |
| Number of Joints | N/A |
| Number of Links | N/A |
| Number of DOFs | N/A |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX CollisionAPI
- PhysX SceneAPI

**License:** NVIDIA

SimpleArticulation

**Variant 1**

**USD Path:**

```text
IsaacSim/SimpleArticulation/articulation_3_joints.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/SimpleArticulation/articulation_3_joints/articulation_3_joints.usda
```

|  |  |
| --- | --- |
| Number of Joints | 3 |
| Number of Links | 4 |
| Number of DOFs | 3 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX CollisionAPI

**Variant 2**

****USD Path:** IsaacSim/SimpleArticulation/revolute_articulation.usd**

|  |  |
| --- | --- |
| Number of Joints | 1 |
| Number of Links | 2 |
| Number of DOFs | 1 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX CollisionAPI

**Variant 3**

****USD Path:** IsaacSim/SimpleArticulation/simple_articulation.usd**

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX CollisionAPI

Humanoid28

**Asset details**

**USD Path:**

```text
IsaacSim/Humanoid28/humanoid_28.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/Humanoid28/humanoid_28/humanoid_28.usda
```

|  |  |
| --- | --- |
| Number of Joints | 14 |
| Number of Links | 15 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

Humanoid

**Variant 1**

**USD Path:**

```text
IsaacSim/Humanoid/humanoid.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/Humanoid/humanoid.usda
```

|  |  |
| --- | --- |
| Number of Joints | 15 |
| Number of Links | 16 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** [MIT](https://github.com/openai/gym/blob/master/LICENSE.md)

**Variant 2**

****USD Path:** IsaacSim/Humanoid/humanoid_instanceable.usd**

|  |  |
| --- | --- |
| Number of Joints | 15 |
| Number of Links | 16 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

- This robot is in Isaac Lab

**License:** [MIT](https://github.com/openai/gym/blob/master/LICENSE.md)

DifferentialBase

**Asset details**

**USD Path:**

```text
IsaacSim/DifferentialBase/differential_base.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/DifferentialBase/differential_base/differential_base.usda
```

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX SceneAPI
- PhysX JointAPI

Cartpole

**Asset details**

**USD Path:**

```text
IsaacSim/Cartpole/cartpole.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/Cartpole/cartpole.usda
```

|  |  |
| --- | --- |
| Number of Joints | 2 |
| Number of Links | 3 |
| Number of DOFs | 2 |

**Physics APIs:**

- PhysX ArticulationAPI
- PhysX JointAPI

CartDoublePendulum

**Asset details**

**USD Path:**

```text
IsaacSim/CartDoublePendulum/cart_double_pendulum.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/CartDoublePendulum/cart_double_pendulum/cart_double_pendulum.usda
```

|  |  |
| --- | --- |
| Number of Joints | 3 |
| Number of Links | 4 |
| Number of DOFs | 3 |

**Physics APIs:**

- PhysX JointAPI
- PhysX ArticulationAPI

BalanceBot

**Asset details**

**USD Path:**

```text
IsaacSim/BalanceBot/balance_bot.usd
```

**Multiphysics USD Path:**

```text
IsaacSim/BalanceBot/balance_bot/balance_bot.usda
```

|  |  |
| --- | --- |
| Number of Joints | 6 |
| Number of Links | 7 |
| Number of DOFs | 6 |

**Physics APIs:**

- PhysX RigidBodyAPI
- PhysX ArticulationAPI
- PhysX JointAPI

---

<!-- page: assets/usd_assets_robots_mobile_manipulator | Mobile Manipulator Robot Assets -->

# Mobile Manipulator Robot Assets

Browse simulation-ready mobile manipulation platforms by manufacturer.

Paths labeled **USD Path** are relative to `Isaac Sim/Robots`. Multiphysics paths are relative to `Isaac Sim/Robots_Multiphysics`. See [Multiphysics Robots](Isaac_Sim_Assets.md) for details. To open a **SimReady package**, [download the complete package](Digital_Twin.md) using the linked dataset, revision, and folder. Open the listed USD file with its payloads in place.

**Overview**

**Wheeled**

**Manipulator**

**Humanoid**

**Quadruped**

**Holonomic**

**Aerial**

**Simple**

**Mobile Manipulator**

2assets

Clearpath

2 assets

Browse Clearpath mobile manipulation platforms and their available variants.

[Clearpath, 2 assets, Browse Clearpath mobile manipulation platforms and their available variants.](Isaac_Sim_Assets.md)

1asset

BostonDynamics

1 asset

Browse BostonDynamics mobile manipulation platforms and their available variants.

[BostonDynamics, 1 asset, Browse BostonDynamics mobile manipulation platforms and their available variants.](Isaac_Sim_Assets.md)

2assets

AgiBot

2 assets

Browse AgiBot G2 mobile manipulators.

[AgiBot, 2 assets, Browse AgiBot G2 mobile manipulators.](Isaac_Sim_Assets.md)

1asset

Galbot

1 asset

Browse Galbot mobile manipulation platforms and their available variants.

[Galbot, 1 asset, Browse Galbot mobile manipulation platforms and their available variants.](Isaac_Sim_Assets.md)

## Clearpath

[Clearpath](Isaac_Sim_Assets.md)

RidgebackUr

**Asset details**

**USD Path:**

```text
Clearpath/RidgebackUr/ridgeback_ur5.usd
```

**Multiphysics USD Path:**

```text
Clearpath/RidgebackUr/ridgeback_ur5.usda
```

|  |  |
| --- | --- |
| Number of Joints | 9 |
| Number of Links | 10 |
| Number of DOFs | 9 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** BSD-3

RidgebackFranka

**Asset details**

**USD Path:**

```text
Clearpath/RidgebackFranka/ridgeback_franka.usd
```

**Multiphysics USD Path:**

```text
Clearpath/RidgebackFranka/ridgeback_franka.usda
```

|  |  |
| --- | --- |
| Number of Joints | 18 |
| Number of Links | 19 |
| Number of DOFs | 12 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

- This robot is in Isaac Lab

**License:** BSD-3

## BostonDynamics

[BostonDynamics](Isaac_Sim_Assets.md)

spot

**Asset details**

**USD Path:**

```text
BostonDynamics/spot/spot_with_arm.usd
```

|  |  |
| --- | --- |
| Number of Joints | 19 |
| Number of Links | 20 |
| Number of DOFs | 19 |

**Physics APIs:**

- PhysX SceneAPI
- PhysX ArticulationAPI
- PhysX JointAPI

**License:** `3D Content Sharing Agreement`

## AgiBot

[AgiBot](Isaac_Sim_Assets.md)

G2 OmniPicker

**Asset details**

**SimReady package:** [g2_omnipicker on Hugging Face](https://huggingface.co/datasets/agibot-assets/simready-assets/tree/b0628c2800bb1d64559489d6b2b8643b0d502fcc/g2_omnipicker)

**USD path in package:**

```text
simready_usd/g2_omnipicker.usda
```

|  |  |
| --- | --- |
| Authored Joints | 56 |
| Revolute Joints | 46 |
| Rigid Bodies | 56 |

**Physics APIs:**

- PhysX JointAPI
- PhysX MimicJointAPI

**License:** [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)

G2 SwiftPicker

**Asset details**

**SimReady package:** [g2_swiftpicker on Hugging Face](https://huggingface.co/datasets/agibot-assets/simready-assets/tree/b0628c2800bb1d64559489d6b2b8643b0d502fcc/g2_swiftpicker)

**USD path in package:**

```text
simready_usd/g2_swiftpicker.usda
```

|  |  |
| --- | --- |
| Authored Joints | 52 |
| Revolute Joints | 42 |
| Rigid Bodies | 52 |

**Physics APIs:**

- PhysX JointAPI
- PhysX MimicJointAPI

**License:** [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)

## Galbot

[Galbot](Isaac_Sim_Assets.md)

galbot_g1

**Asset details**

**USD Path:**

```text
Galbot/galbot_g1/galbot_g1.usda
```

|  |  |
| --- | --- |
| Number of Joints | 86 |
| Number of Links | 87 |
| Number of DOFs | 77 |

**Physics APIs:**

- PhysX ArticulationAPI

**License:** `3D Content Sharing Agreement`

---

<!-- page: assets/usd_assets_sensors | Sensor Assets -->

# Sensor Assets

**Overview**

**Camera**

**Depth**

**RTX Lidar**

**RTX Radar**

**Tactile**

**IMU**

Select a sensor family, then compare digital twins by manufacturer, USD path, and specifications.

Isaac Sim includes sensor assets that reproduce the hardware configurations you plan to deploy. Find hardware digital twins in the Content Browser under `Isaac Sim/Sensors`, then use the family tabs to compare every model without leaving the catalog.

The camera, depth, RTX lidar, and RTX radar catalogs list assets registered by `isaacsim.sensors.experimental.rtx`. Counts refer to asset entries, including the NVIDIA example configurations; one family asset can provide multiple hardware models through variants. Camera and depth entries are grouped by hardware type. Check each asset’s notes for simulation output limitations. Tactile and IMU entries use their respective sensor integrations.

## Sensor families

11assets

Camera

11 assets

RGB, stereo, and fisheye cameras from Leopard Imaging, Sensing, and SICK.

[Camera, 11 assets, RGB, stereo, and fisheye cameras from Leopard Imaging, Sensing, and SICK.](Isaac_Sim_Assets.md)

15assets

Depth

15 assets

Stereo, time-of-flight, and structured-light depth cameras from five manufacturers.

[Depth, 15 assets, Stereo, time-of-flight, and structured-light depth cameras from five manufacturers.](Isaac_Sim_Assets.md)

20assets

RTX Lidar

20 assets

Rotary and solid-state lidar digital twins, certified profiles, and USD variants.

[RTX Lidar, 20 assets, Rotary and solid-state lidar digital twins, certified profiles, and USD variants.](Isaac_Sim_Assets.md)

1asset

RTX Radar

1 asset

Millimeter-wave radar digital twins and modeled hardware characteristics.

[RTX Radar, 1 asset, Millimeter-wave radar digital twins and modeled hardware characteristics.](Isaac_Sim_Assets.md)

2assets

Tactile

2 assets

Multi-channel proximity, force, direction, and raw-capacitance sensing, plus per-taxel force arrays.

[Tactile, 2 assets, Multi-channel proximity, force, direction, and raw-capacitance sensing, plus per-taxel force arrays.](Isaac_Sim_Assets.md)

2assets

IMU

2 assets

Automotive accelerometer and gyroscope models from STMicroelectronics.

[IMU, 2 assets, Automotive accelerometer and gyroscope models from STMicroelectronics.](Isaac_Sim_Assets.md)

**Sensor implementations without hardware digital twins**

Some simulated sensor types are created directly from the GUI rather than loaded as hardware digital twins:

- [Contact sensors](Sensors.md)
- [IMU sensors](Sensors.md)
- [Lightbeam sensors](Sensors.md)
- [PhysX Lidars](Sensors.md)
- [RTX Radars](Sensors.md)

---

<!-- page: assets/usd_assets_camera_depth_sensors | Camera Sensors -->

# Camera Sensors

Browse RGB, stereo, and fisheye camera models by manufacturer.

Find these digital twins in the Content Browser under `Isaac Sim/Sensors`, organized into manufacturer subfolders.

**Overview**

**Camera**

**Depth**

**RTX Lidar**

**RTX Radar**

**Tactile**

**IMU**

For more information about camera modeling in Isaac Sim, see [here](Sensors.md).

2assets

Leopard Imaging

2 assets

Hawk stereo and Owl fisheye camera digital twins.

[Leopard Imaging, 2 assets, Hawk stereo and Owl fisheye camera digital twins.](Isaac_Sim_Assets.md)

7assets

Sensing

7 assets

Automotive RGB camera modules with certified configurations.

[Sensing, 7 assets, Automotive RGB camera modules with certified configurations.](Isaac_Sim_Assets.md)

2assets

SICK

2 assets

Inspector machine-vision camera digital twins.

[SICK, 2 assets, Inspector machine-vision camera digital twins.](Isaac_Sim_Assets.md)

## Leopard Imaging

[Leopard Imaging](Isaac_Sim_Assets.md)

Hawk Stereo Camera

**Asset details**

**USD Path:**

```text
LeopardImaging/Hawk/hawk_v1.1_nominal.usd
```

The Hawk Stereo Camera ([LI-AR0234CS-STEREO-GMSL2-30](https://leopardimaging.com/product/platform-partners/qualcomm/iot-robotics-qualcomm/li-ar0234cs-stereo-gmsl2-qualcomm/li-ar0234cs-stereo-gmsl2-30/)) from Leopard Imaging consists of two OnSemi AR0234CS RGB image sensors and a 6-axis IMU, both are simulated in the NVIDIA Isaac Sim.

Features and Specification

| name | camera_left | camera_right |
| --- | --- | --- |
| focalLength | 2.8734347820281982 | 2.8779797554016113 |
| focusDistance | 0.6000000238418579 | 0.6000000238418579 |
| fStop | 240.0 | 240.0 |
| projection | perspective | perspective |
| stereoRole | left | right |
| horizontalAperture | 5.760000228881836 | 5.760000228881836 |
| verticalAperture | 3.5999999046325684 | 3.5999999046325684 |
| clippingRange | (0.076, 100000) | (0.076, 100000) |
| cameraProjectionType | fisheyePolynomial | fisheyePolynomial |
| nominalWidth | 1920.0 | 1920.0 |
| nominalHeight | 1200.0 | 1200.0 |
| opticalCenterX | 957.85107421875 | 954.709228515625 |
| opticalCenterY | 589.5376586914062 | 588.3735961914062 |
| maxFOV | 150.0 | 150.0 |
| polyK0 | 5.0055230531143025e-05 | 8.962746505858377e-05 |
| polyK1 | 0.0010426010703667998 | 0.001039923052303493 |
| polyK2 | 9.85131620723223e-09 | 1.502240820627776e-08 |
| polyK3 | 1.6426542417957712e-11 | 5.982795422271314e-12 |
| polyK4 | 2.9886398802796144e-14 | 3.6818906078281075e-14 |
| polyK5 | 0.0 | 0.0 |
| p0 | -0.00037 | -0.00037 |
| p1 | -0.00074 | -0.00074 |
| s0 | -0.00058 | -0.00058 |
| s1 | -0.00022 | -0.00022 |
| s2 | 0.00019 | 0.00019 |
| s3 | -0.0002 | -0.0002 |
| physicalDistortionCoefficients | [0.147811, -0.032313, -0.000194, -0.000035, 0.008823, 0.517913, -0.06708, 0.01695] | [6.815791, 5.172144, -0.000246, -0.000128, 0.353267, 7.180808, 7.640372, 1.596375] |
| physicalDistortionModel | rational_polynomial | rational_polynomial |

**Other Features**

- Waterproof: IP65
- Dimensions: 180 mm (length) by 44.33 mm (depth) by 25.0 mm (height)
- Operating Temperature: -20C to 50C

IMU to Hawk sensor (left camera) transformation in Isaac Sim

| Transformation | x | y | z |
| --- | --- | --- | --- |
| Rotation (degrees) | 0.0 | 90 | 0.0 |
| Translation (meters) | 0.0 | -0.0947 | 0.0061 |

**Note**

For the datasheet and full list of specifications, visit the [Hawk stereo camera product page](https://leopardimaging.com/leopard-imaging-hawk-stereo-camera/) and [purchase here](https://leopardimaging.com/product/platform-partners/qualcomm/iot-robotics-qualcomm/li-ar0234cs-stereo-gmsl2-qualcomm/li-ar0234cs-stereo-gmsl2-30/).

Owl Fisheye camera

**Asset details**

**USD Path:**

```text
LeopardImaging/Owl/owl.usd
```

The Owl camera ([LI-AR0234CS-GMSL2-OWL](https://leopardimaging.com/product/automotive-cameras/cameras-by-interface/maxim-gmsl-2-cameras/li-ar0234cs-gmsl2-owl/li-ar0234cs-gmsl2-owl/)) from Leopard Imaging consists of a 2.3MP OnSemi AR0234CS RGB image sensor, capable of producing crisp images in low-light and bright scenes.

Features and Specification

| name | camera |
| --- | --- |
| focalLength | 1.3646053075790405 |
| focusDistance | 0.6000000238418579 |
| fStop | 180.0 |
| projection | perspective |
| stereoRole | mono |
| horizontalAperture | 5.760000228881836 |
| verticalAperture | 3.5999999046325684 |
| clippingRange | (0.076, 100000) |
| cameraProjectionType | fisheyePolynomial |
| nominalWidth | 1920.0 |
| nominalHeight | 1200.0 |
| opticalCenterX | 943.99462890625 |
| opticalCenterY | 602.3110961914062 |
| maxFOV | 235.0 |
| polyK0 | 0.0002725422091316432 |
| polyK1 | 0.0021866457536816597 |
| polyK2 | 1.2340817079348199e-07 |
| polyK3 | -1.079574096785052e-09 |
| polyK4 | 5.997452426180494e-13 |
| polyK5 | 0.0 |
| p0 | -0.00037 |
| p1 | -0.00074 |
| s0 | -0.00058 |
| s1 | -0.00022 |
| s2 | 0.00019 |
| s3 | -0.0002 |
| physicalDistortionCoefficients | [0.057225, 0.012671, -0.002978, -0.000472] |
| physicalDistortionModel | kannalaBrandt |

**Other Features**

- Dimensions: 50 mm (length) by 37.63 mm (depth) by 25.0 mm (height)
- Operating Temperature: -20C to 50C

**Note**

For full list of specifications, visit the [product page](https://leopardimaging.com/leopard-imaging-hawk-stereo-camera/) ,and the owl cameras can be [purchased here](https://leopardimaging.com/product/automotive-cameras/cameras-by-interface/maxim-gmsl-2-cameras/li-ar0234cs-gmsl2-owl/li-ar0234cs-gmsl2-owl/).

## Sensing

[Sensing](Isaac_Sim_Assets.md)

SG2-AR0233C-5200-G2A-H100F1A Camera (Certified by Sensing)

**Asset details**

**USD Path:**

```text
Sensing/SG2/H100F1A/SG2-AR0233C-5200-G2A-H100F1A.usd
```

SG2-AR0233C-5200-G2A-H100F1A from the [SG2-AR0233C-5200-G2A-Hxxx Series](https://www.sensing-world.com/en/pd.jsp?id=18) is a megapixel high performance automotive camera module, primarily used for ADAS, HDR imaging functionalities.

Features and Specification

| name | SG2_AR0233C_5200_G2A_H100F1A_01 |
| --- | --- |
| focalLength | 3.549999952316284 |
| focusDistance | 270.0 |
| fStop | 1.600000023841858 |
| projection | perspective |
| stereoRole | mono |
| horizontalAperture | 5.760000228881836 |
| verticalAperture | 3.240000009536743 |
| clippingRange | (1, 1000000) |
| cameraProjectionType | fisheyeOrthographic |
| nominalWidth | 1920.0 |
| nominalHeight | 1080.0 |
| opticalCenterX | 998.0842895507812 |
| opticalCenterY | 520.5062866210938 |
| maxFOV | 100.0 |
| polyK0 | 0.9293811321258545 |
| polyK1 | 0.15743136405944824 |
| polyK2 | 0.008131147362291813 |
| polyK3 | 1.358112096786499 |
| polyK4 | 0.4388065040111542 |
| polyK5 | 0.035474397242069244 |
| p0 | -1.8616799934534356e-05 |
| p1 | -0.000114203299744986 |
| s0 | 0.0 |
| s1 | 0.0 |
| s2 | 0.0 |
| s3 | 0.0 |
| physicalDistortionCoefficients | Not Applicable |
| physicalDistortionModel | Not Applicable |

**Other Features**

- Waterproof: IP67
- Dimensions: 30 mm (length) by 22.5 mm (depth) by 30 mm (height)
- Operating Temperature: -40C to 85C

**Note**

For the datasheet and full list of specifications, visit the [SG2-AR0233C-5200-G2A-Hxxx series product page.](https://www.sensing-world.com/en/pd.jsp?id=18)

SG2-OX03CC-5200-GMSL2-H60YA Series Camera (Certified by Sensing)

**Asset details**

**USD Path:**

```text
Sensing/SG2/H60YA/Camera_SG2_OX03CC_5200_GMSL2_H60YA.usd
```

SG2-OX03CC-5200-GMSL2-H60YA from the [SG2-OX03CC-5200-GMSL2-Hxxx Series](https://www.sensing-world.com/en/pd.jsp?id=106&id=106) is a megapixel high performance automotive camera module, primarily used for ADAS, HDR imaging functionalities.

Features and Specification

| name | Camera_SG2_OX03CC_5200_GMSL2_H60YA |
| --- | --- |
| focalLength | 5.75 |
| focusDistance | 700.0 |
| fStop | 1.600000023841858 |
| projection | perspective |
| stereoRole | mono |
| horizontalAperture | 5.760000228881836 |
| verticalAperture | 3.240000009536743 |
| clippingRange | (0.1, 1000000) |
| cameraProjectionType | fisheyeOrthographic |
| nominalWidth | 1920.0 |
| nominalHeight | 1080.0 |
| opticalCenterX | 959.595947265625 |
| opticalCenterY | 647.6140747070312 |
| maxFOV | 60.0 |
| polyK0 | 0.7182272672653198 |
| polyK1 | 60.113136291503906 |
| polyK2 | 2.598527431488037 |
| polyK3 | 1.1977670192718506 |
| polyK4 | 60.394771575927734 |
| polyK5 | 31.610383987426758 |
| p0 | 0.0004008802934549749 |
| p1 | -0.0013344850158318877 |
| s0 | 0.0 |
| s1 | 0.0 |
| s2 | 0.0 |
| s3 | 0.0 |
| physicalDistortionCoefficients | Not Applicable |
| physicalDistortionModel | Not Applicable |

**Other Features**

- Waterproof: IP67
- Dimensions: 30 mm (length) by 22.5 mm (depth) by 30 mm (height)
- Operating Temperature: -40C to 85C

**Note**

For the datasheet and full list of specifications, visit the [SG2-OX03CC-5200-GMSL2F-Hxxx series product page.](https://www.sensing-world.com/en/pd.jsp?id=106&id=106)

SG3-ISX031C-GMSL2F-H190XA (Certified by Sensing)

**Asset details**

**USD Path:**

```text
Sensing/SG3/H190XA/SG3S-ISX031C-GMSL2F-H190XA.usd
```

[SG3-ISX031C-GMSL2F-H190XA](https://www.sensing-world.com/en/pd.jsp?id=23#_jcp=2) is a 3 megapixels automotive camera for automotive surround view.

Features and Specification

| name | SG3S_ISX031C_GMSL2F_H190XA_01 |
| --- | --- |
| focalLength | 1.5099999904632568 |
| focusDistance | 39.0 |
| fStop | 2.0 |
| projection | perspective |
| stereoRole | mono |
| horizontalAperture | 5.760000228881836 |
| verticalAperture | 4.607999801635742 |
| clippingRange | (1, 1000000) |
| cameraProjectionType | fisheyeEquidistant |
| nominalWidth | 1920.0 |
| nominalHeight | 1536.0 |
| opticalCenterX | 960.6082153320312 |
| opticalCenterY | 768.0 |
| maxFOV | 190.0 |
| polyK0 | 0.13215887546539307 |
| polyK1 | -0.031036589294672012 |
| polyK2 | -0.004391151946038008 |
| polyK3 | 0.0018116832943633199 |
| polyK4 | 0.0 |
| polyK5 | 0.0 |
| p0 | 0.0 |
| p1 | 0.0 |
| s0 | 0.0 |
| s1 | 0.0 |
| s2 | 0.0 |
| s3 | 0.0 |
| physicalDistortionCoefficients | Not Applicable |
| physicalDistortionModel | Not Applicable |

**Other Features**

- Waterproof: IP67
- Dimensions: 30 mm (length) by 22.5 mm (depth) by 30 mm (height)
- Operating Temperature: -40C to 85C

**Note**

For the datasheet and full list of specifications, visit the [SG3-ISX031C-GMSL2F-Hxxx series product page.](https://www.sensing-world.com/en/pd.jsp?id=23#_jcp=2)

SG5-IMX490C-5300-GMSL2-H110SA (Certified by Sensing)

**Asset details**

**USD Path:**

```text
Sensing/SG5/H100SA/SG5-IMX490C-5300-GMSL2-H110SA.usd
```

[SG5-IMX490C-5300-GMSL2-H110SA](https://www.sensing-world.com/en/pd.jsp?id=24#_jcp=2) is a 5 megapixels automotive camera for automotive surround view, ADAS and viewing fusion.

Features and Specification

| name | Camera_SG5_IMX490C_5300_GMSL2_H110SA |
| --- | --- |
| focalLength | 4.260000228881836 |
| focusDistance | 220.0 |
| fStop | 2.799999952316284 |
| projection | perspective |
| stereoRole | mono |
| horizontalAperture | 8.640000343322754 |
| verticalAperture | 5.579999923706055 |
| clippingRange | (1, 1000000) |
| cameraProjectionType | fisheyeOrthographic |
| nominalWidth | 2880.0 |
| nominalHeight | 1860.0 |
| opticalCenterX | 1442.3316650390625 |
| opticalCenterY | 926.6644287109375 |
| maxFOV | 110.0 |
| polyK0 | 0.6106576919555664 |
| polyK1 | -0.11334560066461563 |
| polyK2 | -0.014692608267068863 |
| polyK3 | 0.9237731099128723 |
| polyK4 | -0.011052233166992664 |
| polyK5 | -0.051484767347574234 |
| p0 | 2.2259799152379856e-05 |
| p1 | -7.929380080895498e-05 |
| s0 | 0.0 |
| s1 | 0.0 |
| s2 | 0.0 |
| s3 | 0.0 |
| physicalDistortionCoefficients | Not Applicable |
| physicalDistortionModel | Not Applicable |

**Other Features**

- Waterproof: IP67
- Dimensions: 30 mm (length) by 22.5 mm (depth) by 30 mm (height)
- Operating Temperature: -40C to 85C
- Multi camera synchronization support

**Note**

For the datasheet and full list of specifications, visit the [SG5-IMX490C-5300-GMSL2-Hxxx series product page.](https://www.sensing-world.com/en/pd.jsp?id=24#_jcp=2)

SG8S-AR0820C-5300-G2A-H30YA Camera (Certified by Sensing)

**Asset details**

**USD Path:**

```text
Sensing/SG8/H30YA/SG8S-AR0820C-5300-G2A-H30YA.usd
```

[SG8S-AR0820C-5300-G2A-H30YA](https://www.sensing-world.com/en/pd.jsp?id=26#_jcp=2) is a 4k high performance automotive grade camera that supports advanced on sensor HDR and multi-camera synchronization.

Features and Specification

| name | SG8S_AR0820C_5300_G2A_H30YA_01 |
| --- | --- |
| focalLength | 15.300000190734863 |
| focusDistance | 7070.0 |
| fStop | 1.600000023841858 |
| projection | perspective |
| stereoRole | mono |
| horizontalAperture | 8.064000129699707 |
| verticalAperture | 4.535999774932861 |
| clippingRange | (1, 1000000) |
| cameraProjectionType | pinhole |
| nominalWidth | 3840.0 |
| nominalHeight | 2160.0 |
| opticalCenterX | 1864.240478515625 |
| opticalCenterY | 986.3945922851562 |
| maxFOV | 30.0 |
| polyK0 | -0.6564998626708984 |
| polyK1 | -4.156541347503662 |
| polyK2 | 245.6761932373047 |
| polyK3 | -0.43839189410209656 |
| polyK4 | -4.5701212882995605 |
| polyK5 | 251.74969482421875 |
| p0 | -0.000658363220281899 |
| p1 | 8.901000114747148e-07 |
| s0 | 0.0 |
| s1 | 0.0 |
| s2 | 0.0 |
| s3 | 0.0 |
| physicalDistortionCoefficients | Not Applicable |
| physicalDistortionModel | Not Applicable |

**Other Features**

- Dimensions: 40 mm (length) by 23 mm (depth) by 40 mm (height)
- Operating Temperature: -40C to 85C

**Note**

For the datasheet and full list of specifications, visit the [SG8-AR820C-5300-G2A-Hxxx series cameras product page.](https://www.sensing-world.com/en/pd.jsp?id=26#_jcp=2)

SG8S-AR0820C-5300-G2A-H60SA Camera (Certified by Sensing)

**Asset details**

**USD Path:**

```text
Sensing/SG8/H60SA/SG8S-AR0820C-5300-G2A-H60SA.usd
```

[SG8S-AR0820C-5300-G2A-H60SA](https://www.sensing-world.com/en/pd.jsp?id=26#_jcp=2) is a 4k high performance automotive grade camera that supports advanced on sensor HDR and multi-camera synchronization.

Features and Specification

| name | SG8S_AR0820C_5300_G2A_H60SA_01 |
| --- | --- |
| focalLength | 7.869999885559082 |
| focusDistance | 1670.0 |
| fStop | 1.7999999523162842 |
| projection | perspective |
| stereoRole | mono |
| horizontalAperture | 8.064000129699707 |
| verticalAperture | 4.535999774932861 |
| clippingRange | (1, 1000000) |
| cameraProjectionType | fisheyeEquidistant |
| nominalWidth | 3840.0 |
| nominalHeight | 2160.0 |
| opticalCenterX | 1919.1090087890625 |
| opticalCenterY | 1087.7274169921875 |
| maxFOV | 60.0 |
| polyK0 | 0.8600332140922546 |
| polyK1 | -0.30780455470085144 |
| polyK2 | -0.05103735625743866 |
| polyK3 | 1.5231009721755981 |
| polyK4 | 0.0005489090108312666 |
| polyK5 | -0.25151902437210083 |
| p0 | 6.143400241853669e-05 |
| p1 | -4.332419848651625e-05 |
| s0 | 0.0 |
| s1 | 0.0 |
| s2 | 0.0 |
| s3 | 0.0 |
| physicalDistortionCoefficients | Not Applicable |
| physicalDistortionModel | Not Applicable |

**Other Features**

- Dimensions: 40 mm (length) by 23 mm (depth) by 40 mm (height)
- Operating Temperature: -40C to 85C

**Note**

For the datasheet and full list of specifications, visit the [SG8-AR820C-5300-G2A-Hxxx series cameras product page.](https://www.sensing-world.com/en/pd.jsp?id=26#_jcp=2)

SG8S-AR0820C-5300-G2A-H120YA Camera (Certified by Sensing)

**Asset details**

**USD Path:**

```text
Sensing/SG8/H120YA/SG8S-AR0820C-5300-G2A-H120YA.usd
```

[SG8S-AR0820C-5300-G2A-H120YA](https://www.sensing-world.com/en/pd.jsp?id=26#_jcp=2) is a 4k high performance automotive grade camera that supports advanced on sensor HDR and multi-camera synchronization.

Features and Specification

| name | SG8S_AR0820C_5300_G2A_H120YA_01 |
| --- | --- |
| focalLength | 4.010000228881836 |
| focusDistance | 480.0 |
| fStop | 1.600000023841858 |
| projection | perspective |
| stereoRole | mono |
| horizontalAperture | 8.064000129699707 |
| verticalAperture | 4.535999774932861 |
| clippingRange | (1, 1000000) |
| cameraProjectionType | fisheyeEquidistant |
| nominalWidth | 3840.0 |
| nominalHeight | 2160.0 |
| opticalCenterX | 1919.1090087890625 |
| opticalCenterY | 1087.7274169921875 |
| maxFOV | 120.0 |
| polyK0 | 0.8600332140922546 |
| polyK1 | -0.30780455470085144 |
| polyK2 | -0.05103735625743866 |
| polyK3 | 1.5231009721755981 |
| polyK4 | 0.0005489090108312666 |
| polyK5 | -0.25151902437210083 |
| p0 | 6.143400241853669e-05 |
| p1 | -4.332419848651625e-05 |
| s0 | 0.0 |
| s1 | 0.0 |
| s2 | 0.0 |
| s3 | 0.0 |
| physicalDistortionCoefficients | Not Applicable |
| physicalDistortionModel | Not Applicable |

**Other Features**

- Dimensions: 40 mm (length) by 23 mm (depth) by 40 mm (height)
- Operating Temperature: -40C to 85C

**Note**

For the datasheet and full list of specifications, visit the [SG8-AR820C-5300-G2A-Hxxx series cameras product page.](https://www.sensing-world.com/en/pd.jsp?id=26#_jcp=2)

## SICK

[SICK](Isaac_Sim_Assets.md)

Inspector83x (Certified by SICK)

**Asset details**

**USD Path:**

```text
SICK/Inspector83x/SICK_Inspector83x.usd
```

### Inspector83x (Certified)

The [SICK Inspector83x](https://www.sick.com/Inspector83x) is a 2D camera, which helps to rapidly solve vision applications such as quality assurance, defect detection, and sorting.

Features and Specification

This sensor should be used with a resolution of 2464 x 2048 px (5.1 MP) or 1232 x 1024 px (1.3 MP) and a maximum frequency of 30 Hz.

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Focal length |
| --- | --- |
| Profile01 | 8 mm |
| Profile02 | 12 mm |
| Profile03 | 16 mm |
| Profile04 | 25 mm |

**Note**

For the datasheet and full list of specifications, visit the [Inspector83x product page](https://www.sick.com/Inspector83x).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including the integrated lighting), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

InspectorP61x (Certified by SICK)

**Asset details**

**USD Path:**

```text
SICK/InspectorP61x/SICK_InspectorP61x.usd
```

### InspectorP61x (Certified)

The [SICK InspectorP61x](https://www.sick.com/InspectorP61x) is an ultracompact industrial 2D vision sensor, which helps to rapidly solve vision applications where space is limited and can be used for robot end-of-arm mounting.

Features and Specification

This sensor should be used with a resolution of 1280 x 960 px (1.2 MP) and a maximum frequency of 40 Hz.

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Focal length |
| --- | --- |
| Profile01 | 6 mm |
| Profile02 | 12 mm |

**Note**

For the datasheet and full list of specifications, visit the [InspectorP61x product page](https://www.sick.com/InspectorP61x).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including the integrated lighting), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/usd_assets_depth_sensors | Depth Sensors -->

# Depth Sensors

Browse simulation-ready depth cameras by sensing technology and manufacturer.

Find these digital twins in the Content Browser under `Isaac Sim/Sensors`, organized into manufacturer subfolders.

**Overview**

**Camera**

**Depth**

**RTX Lidar**

**RTX Radar**

**Tactile**

**IMU**

For more information about depth sensor modeling in Isaac Sim, see [here](Sensors.md).

3assets

RealSense

3 assets

Stereo and time-of-flight RealSense camera models.

[RealSense, 3 assets, Stereo and time-of-flight RealSense camera models.](Isaac_Sim_Assets.md)

4assets

Orbbec

4 assets

Gemini and Femto depth camera digital twins.

[Orbbec, 4 assets, Gemini and Femto depth camera digital twins.](Isaac_Sim_Assets.md)

5assets

Luxonis

5 assets

OAK stereo and time-of-flight camera models.

[Luxonis, 5 assets, OAK stereo and time-of-flight camera models.](Isaac_Sim_Assets.md)

2assets

SICK

2 assets

Visionary time-of-flight camera digital twins.

[SICK, 2 assets, Visionary time-of-flight camera digital twins.](Isaac_Sim_Assets.md)

1asset

Stereolabs

1 asset

ZED X stereo camera digital twin.

[Stereolabs, 1 asset, ZED X stereo camera digital twin.](Isaac_Sim_Assets.md)

## RealSense

[RealSense](Isaac_Sim_Assets.md)

Realsense D455 (Certified by Realsense)

**Asset details**

**USD Path:**

```text
RealSense/D455/rsd455.usd
```

### Realsense D455 (Certified)

The [Realsense D455](https://realsenseai.com/products/real-sense-depth-camera-d455f) consists of multiple RGB and depth image sensors and a 6-axis IMU.

#### Features and Specification

**Other Features**

- Dimensions: 124 mm (length) by 25 mm (depth) by 29 mm (height)
- IMU: Bosch BM1055
- Ideal Range: 0.6m to 6m
- Minimum Depth Distance at Max resolution: 52cm
- Depth accuracy: under 2% at 4m

ℹ️ **Note** For the datasheet and full list of specifications, visit the [D455 product page](https://realsenseai.com/products/real-sense-depth-camera-d455f).

Camera Attributes

| name | Camera_Pseudo_Depth | Camera_OmniVision_OV9782_Color | Camera_OmniVision_OV9782_Left | Camera_OmniVision_OV9782_Right |
| --- | --- | --- | --- | --- |
| focalLength | 1.9299999475479126 | 1.9299999475479126 | 1.9299999475479126 | 1.9299999475479126 |
| focusDistance | 0.6000000238418579 | 0.5 | 0.5 | 0.5 |
| fStop | 2.0 | 2.0 | 2.0 | 2.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | left | right |
| horizontalAperture | 3.8959999084472656 | 3.8959999084472656 | 3.8959999084472656 | 3.8959999084472656 |
| verticalAperture | 2.453000068664551 | 2.453000068664551 | 2.453000068664551 | 2.453000068664551 |
| clippingRange | (0.01, 1000000) | (0.01, 1000000) | (0.01, 1000000) | (0.01, 1000000) |
| cameraProjectionType | fisheyeEquidistant | fisheyeEquidistant | fisheyeEquidistant | fisheyeEquidistant |
| nominalWidth | 1936.0 | 1936.0 | 1936.0 | 1936.0 |
| nominalHeight | 1216.0 | 1216.0 | 1216.0 | 1216.0 |
| opticalCenterX | 970.94244 | 970.94244 | 970.94244 | 970.94244 |
| opticalCenterY | 600.37482 | 600.37482 | 600.37482 | 600.37482 |
| maxFOV | 100.5999984741211 | 98.0 | 98.0 | 98.0 |
| polyK0 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK1 | 0.00245 | 0.00245 | 0.00245 | 0.00245 |
| polyK2 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK3 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK4 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK5 | 0.0 | 0.0 | 0.0 | 0.0 |
| p0 | -0.00037 | -0.00037 | -0.00037 | -0.00037 |
| p1 | -0.00074 | -0.00074 | -0.00074 | -0.00074 |
| s0 | -0.00058 | -0.00058 | -0.00058 | -0.00058 |
| s1 | -0.00022 | -0.00022 | -0.00022 | -0.00022 |
| s2 | 0.00019 | 0.00019 | 0.00019 | 0.00019 |
| s3 | -0.0002 | -0.0002 | -0.0002 | -0.0002 |
| physicalDistortionCoefficients | Not Applicable | Not Applicable | Not Applicable | Not Applicable |
| physicalDistortionModel | Not Applicable | Not Applicable | Not Applicable | Not Applicable |

IMU to RealSense transformation in Isaac Sim

| Transformation | x | y | z |
| --- | --- | --- | --- |
| Rotation (degrees) | 0.0 | 0.0 | 0.0 |
| Translation (meters) | 0.016 | -0.01728 | 0.0074 |

Realsense D457 (Certified by Realsense)

**Asset details**

**USD Path:**

```text
RealSense/D457/rsd457.usd
```

### Realsense D457

The [Realsense D457](https://www.realsenseai.com/products/d457-gmsl-fakra/) is a ruggedized, IP65-rated stereo depth camera featuring a GMSL/FAKRA interface for secure, long-distance high-bandwidth connectivity. It utilizes the same optical module as the D455 and is designed for autonomous mobile robots (AMRs) and automotive infotainment.

#### Features and Specification

**Other Features**

- Dimensions: 124 mm (length) by 36 mm (depth) by 29 mm (height)
- Environment: Indoor/Outdoor (IP65 Rated)
- Vision Processor: Vision Processor D4 Board V5
- Sensors: Global Shutter (Depth and RGB)
- Depth FOV: 87° × 58° (Resolution up to 1280 × 720 at 90 fps)
- RGB FOV: 90° × 65° (Resolution up to 1280 × 800 at 60 fps)
- Minimum Depth Distance: 26-52 cm
- Connectors: GMSL/FAKRA (Maxim Integrated), USB-C
- IMU: Built-in 6-axis IMU

ℹ️ **Note** For the full datasheet, visit the [D457 Datasheet](https://www.realsenseai.com/wp-content/uploads/2023/01/Intel-RealSense-D457-Datasheet-January2023.pdf).

Camera Attributes

| name | Camera_Pseudo_Depth | Camera_OmniVision_OV9782_Color | Camera_OmniVision_OV9782_Left | Camera_OmniVision_OV9782_Right |
| --- | --- | --- | --- | --- |
| focalLength | 1.9299999475479126 | 1.9299999475479126 | 1.9299999475479126 | 1.9299999475479126 |
| focusDistance | 0.6000000238418579 | 0.5 | 0.5 | 0.5 |
| fStop | 2.0 | 2.0 | 2.0 | 2.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | left | right |
| horizontalAperture | 3.8959999084472656 | 3.8959999084472656 | 3.8959999084472656 | 3.8959999084472656 |
| verticalAperture | 2.453000068664551 | 2.453000068664551 | 2.453000068664551 | 2.453000068664551 |
| clippingRange | (0.01, 1000000) | (0.01, 1000000) | (0.01, 1000000) | (0.01, 1000000) |
| cameraProjectionType | fisheyeEquidistant | fisheyeEquidistant | fisheyeEquidistant | fisheyeEquidistant |
| nominalWidth | 1936.0 | 1936.0 | 1936.0 | 1936.0 |
| nominalHeight | 1216.0 | 1216.0 | 1216.0 | 1216.0 |
| opticalCenterX | 970.94244 | 970.94244 | 970.94244 | 970.94244 |
| opticalCenterY | 600.37482 | 600.37482 | 600.37482 | 600.37482 |
| maxFOV | 100.5999984741211 | 98.0 | 98.0 | 98.0 |
| polyK0 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK1 | 0.00245 | 0.00245 | 0.00245 | 0.00245 |
| polyK2 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK3 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK4 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK5 | 0.0 | 0.0 | 0.0 | 0.0 |
| p0 | -0.00037 | -0.00037 | -0.00037 | -0.00037 |
| p1 | -0.00074 | -0.00074 | -0.00074 | -0.00074 |
| s0 | -0.00058 | -0.00058 | -0.00058 | -0.00058 |
| s1 | -0.00022 | -0.00022 | -0.00022 | -0.00022 |
| s2 | 0.00019 | 0.00019 | 0.00019 | 0.00019 |
| s3 | -0.0002 | -0.0002 | -0.0002 | -0.0002 |
| physicalDistortionCoefficients | Not Applicable | Not Applicable | Not Applicable | Not Applicable |
| physicalDistortionModel | Not Applicable | Not Applicable | Not Applicable | Not Applicable |

IMU to RealSense transformation in Isaac Sim

| Transformation | x | y | z |
| --- | --- | --- | --- |
| Rotation (degrees) | 0.0 | 0.0 | 0.0 |
| Translation (meters) | 0.016 | -0.01728 | 0.0074 |

Realsense D555 (Certified by Realsense)

**Asset details**

**USD Path:**

```text
RealSense/D555/rsd555.usd
```

### Realsense D555

The [Realsense D555](https://www.realsenseai.com/products/d555-poe/) is a ruggedized, IP65-rated stereo depth camera designed for industrial and outdoor environments. It features the new RealSense Vision SoC V5, on-chip Power over Ethernet (PoE), and global shutter sensors for both RGB and Depth.

#### Features and Specification

**Other Features**

- Dimensions: 167 mm (length) by 42 mm (depth) by 48 mm (height)
- Environment: Indoor/Outdoor (IP65 Rated)
- Vision Processor: RealSense Vision SoC V5
- Sensors: Global Shutter (Depth and RGB)
- Depth FOV: 87° × 58° (Resolution up to 1280 × 720 at 90 fps)
- RGB FOV: 90° × 65° (Resolution up to 1280 × 800 at 60 fps)
- Minimum Depth Distance: 26-52 cm
- Connectors: PoE (RJ45), USB-C (Power/Data), GMSL/FAKRA, External HW Sync via USB
- Native ROS Support: Powered by SafeDDS (ISO 26262-certified) and interoperable with Fast DDS, enabling plug-and-play ROS 2 streaming over Ethernet without additional installation.

ℹ️ **Note** For the full datasheet, visit the [D555 Datasheet](https://www.realsenseai.com/wp-content/uploads/2025/08/D555-Datasheet-v1.1.pdf).

Camera Attributes

| name | Camera_Pseudo_Depth | Camera_OmniVision_OV9782_Color | Camera_OmniVision_OV9782_Left | Camera_OmniVision_OV9782_Right |
| --- | --- | --- | --- | --- |
| focalLength | 1.9299999475479126 | 1.9299999475479126 | 1.9299999475479126 | 1.9299999475479126 |
| focusDistance | 0.6000000238418579 | 0.5 | 0.5 | 0.5 |
| fStop | 2.0 | 2.0 | 2.0 | 2.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | left | right |
| horizontalAperture | 3.8959999084472656 | 3.8959999084472656 | 3.8959999084472656 | 3.8959999084472656 |
| verticalAperture | 2.453000068664551 | 2.453000068664551 | 2.453000068664551 | 2.453000068664551 |
| clippingRange | (0.01, 1000000) | (0.01, 1000000) | (0.01, 1000000) | (0.01, 1000000) |
| cameraProjectionType | fisheyeEquidistant | fisheyeEquidistant | fisheyeEquidistant | fisheyeEquidistant |
| nominalWidth | 1936.0 | 1936.0 | 1936.0 | 1936.0 |
| nominalHeight | 1216.0 | 1216.0 | 1216.0 | 1216.0 |
| opticalCenterX | 970.94244 | 970.94244 | 970.94244 | 970.94244 |
| opticalCenterY | 600.37482 | 600.37482 | 600.37482 | 600.37482 |
| maxFOV | 100.5999984741211 | 98.0 | 98.0 | 98.0 |
| polyK0 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK1 | 0.00245 | 0.00245 | 0.00245 | 0.00245 |
| polyK2 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK3 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK4 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK5 | 0.0 | 0.0 | 0.0 | 0.0 |
| p0 | -0.00037 | -0.00037 | -0.00037 | -0.00037 |
| p1 | -0.00074 | -0.00074 | -0.00074 | -0.00074 |
| s0 | -0.00058 | -0.00058 | -0.00058 | -0.00058 |
| s1 | -0.00022 | -0.00022 | -0.00022 | -0.00022 |
| s2 | 0.00019 | 0.00019 | 0.00019 | 0.00019 |
| s3 | -0.0002 | -0.0002 | -0.0002 | -0.0002 |
| physicalDistortionCoefficients | Not Applicable | Not Applicable | Not Applicable | Not Applicable |
| physicalDistortionModel | Not Applicable | Not Applicable | Not Applicable | Not Applicable |

IMU to RealSense transformation in Isaac Sim

| Transformation | x | y | z |
| --- | --- | --- | --- |
| Rotation (degrees) | 0.0 | 0.0 | 0.0 |
| Translation (meters) | 0.016 | -0.01728 | 0.0074 |

## Orbbec

[Orbbec](Isaac_Sim_Assets.md)

Orbbec Gemini 2 (Certified by Orbbec)

**Asset details**

**USD Path:**

```text
Orbbec/Gemini2/orbbec_gemini2_v1.0.usd
```

The [Orbbec Gemini 2](https://www.orbbec.com/products/stereo-vision-camera/gemini-2/) is a depth camera based on Active Stereo IR technology.

Features and Specification

| name | Stream_rgb | Stream_depth | Stream_ir_left | Stream_ir_right |
| --- | --- | --- | --- | --- |
| focalLength | 2.9700000286102295 | 1.809999942779541 | 1.809999942779541 | 1.809999942779541 |
| focusDistance | 80.0 | 45.0 | 45.0 | 45.0 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | left | right |
| horizontalAperture | 5.539000034332275 | 3.619999885559082 | 3.880000114440918 | 3.880000114440918 |
| verticalAperture | 3.0920000076293945 | 2.440000057220459 | 2.440000057220459 | 2.440000057220459 |
| clippingRange | (0.005, 1000) | (0.005, 1000) | (0.005, 1000) | (0.005, 1000) |
| cameraProjectionType | pinhole | pinhole | pinhole | pinhole |
| nominalWidth | 1936.0 | 1936.0 | 1936.0 | 1936.0 |
| nominalHeight | 1216.0 | 1216.0 | 1216.0 | 1216.0 |
| opticalCenterX | 970.94244 | 970.94244 | 970.94244 | 970.94244 |
| opticalCenterY | 600.37482 | 600.37482 | 600.37482 | 600.37482 |
| maxFOV | 200.0 | 200.0 | 200.0 | 200.0 |
| polyK0 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK1 | 0.00245 | 0.00245 | 0.00245 | 0.00245 |
| polyK2 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK3 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK4 | 0.0 | 0.0 | 0.0 | 0.0 |
| polyK5 | 0.0 | 0.0 | 0.0 | 0.0 |
| p0 | -0.00037 | -0.00037 | -0.00037 | -0.00037 |
| p1 | -0.00074 | -0.00074 | -0.00074 | -0.00074 |
| s0 | -0.00058 | -0.00058 | -0.00058 | -0.00058 |
| s1 | -0.00022 | -0.00022 | -0.00022 | -0.00022 |
| s2 | 0.00019 | 0.00019 | 0.00019 | 0.00019 |
| s3 | -0.0002 | -0.0002 | -0.0002 | -0.0002 |
| physicalDistortionCoefficients | Not Applicable | Not Applicable | Not Applicable | Not Applicable |
| physicalDistortionModel | Not Applicable | Not Applicable | Not Applicable | Not Applicable |

**Other Features**

- Dimensions: 90 mm (length) by 25 mm (depth) by 30 mm (height)
- IMU supported with multi camera synchronization
- Ideal Range: 0.15m to 10m
- Depth accuracy: under 2% at 2m

**Note**

For the datasheet and full list of specifications, visit the [Gemini 2 product page.](https://www.orbbec.com/products/stereo-vision-camera/gemini-2)

Orbbec Femto Mega (Certified by Orbbec)

**Asset details**

**USD Path:**

```text
Orbbec/FemtoMega/orbbec_femtomega_v1.0.usd
```

The [Orbbec Femto Mega](https://www.orbbec.com/products/tof-camera/femto-mega/) is a programmable multi-mode Depth and RGB camera.

Features and Specification

| name | camera_rgb | camera_tof_nfov | camera_tof_wfov |
| --- | --- | --- | --- |
| focalLength | 3.25 | 1.690000057220459 | 1.690000057220459 |
| focusDistance | 150.0 | 44.0 | 44.0 |
| fStop | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective |
| stereoRole | mono | mono | mono |
| horizontalAperture | 5.449999809265137 | 2.5899999141693115 | 5.849999904632568 |
| verticalAperture | 3.0999999046325684 | 2.1500000953674316 | 5.849999904632568 |
| clippingRange | (0.01, 1000000) | (0.01, 1000) | (0.01, 1000) |
| cameraProjectionType | pinhole | pinhole | pinhole |
| nominalWidth | 1936.0 | 1936.0 | 1936.0 |
| nominalHeight | 1216.0 | 1216.0 | 1216.0 |
| opticalCenterX | 970.94244 | 970.94244 | 970.94244 |
| opticalCenterY | 600.37482 | 600.37482 | 600.37482 |
| maxFOV | 200.0 | 200.0 | 200.0 |
| polyK0 | 0.0 | 0.0 | 0.0 |
| polyK1 | 0.00245 | 0.00245 | 0.00245 |
| polyK2 | 0.0 | 0.0 | 0.0 |
| polyK3 | 0.0 | 0.0 | 0.0 |
| polyK4 | 0.0 | 0.0 | 0.0 |
| polyK5 | 0.0 | 0.0 | 0.0 |
| p0 | -0.00037 | -0.00037 | -0.00037 |
| p1 | -0.00074 | -0.00074 | -0.00074 |
| s0 | -0.00058 | -0.00058 | -0.00058 |
| s1 | -0.00022 | -0.00022 | -0.00022 |
| s2 | 0.00019 | 0.00019 | 0.00019 |
| s3 | -0.0002 | -0.0002 | -0.0002 |
| physicalDistortionCoefficients | Not Applicable | Not Applicable | Not Applicable |
| physicalDistortionModel | Not Applicable | Not Applicable | Not Applicable |

**Other Features**

- Dimensions: 115mm (length) by 145 mm (depth) by 40mm (height)
- IMU supported
- Ideal Range: 0.25m to 5.46m
- Depth accuracy: under 11mm + 0.1% distance

**Note**

For the datasheet and full list of specifications, visit the [Femto Mega product page.](https://www.orbbec.com/products/tof-camera/femto-mega/)

Orbbec Gemini 335 (Certified by Orbbec)

**Asset details**

**USD Path:**

```text
Orbbec/Gemini335/orbbec_gemini_335.usd
```

**Note**

This asset is registered as a camera. Depth sensor output is not currently enabled for Gemini 335 in the RTX camera integration. The hardware specifications below describe the physical device.

Features and Specification

| name | Stream_rgb | Stream_ir_left | Stream_ir_right |
| --- | --- | --- | --- |
| focalLength | 2.9700000286102295 | 1.809999942779541 | 1.809999942779541 |
| focusDistance | 80.0 | 45.0 | 45.0 |
| fStop | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective |
| stereoRole | mono | right | left |
| horizontalAperture | 5.539000034332275 | 3.880000114440918 | 3.880000114440918 |
| verticalAperture | 3.0920000076293945 | 2.440000057220459 | 2.440000057220459 |
| clippingRange | (0.005, 1000) | (0.005, 1000) | (0.005, 1000) |
| cameraProjectionType | pinhole | pinhole | pinhole |
| nominalWidth | 1936.0 | 1936.0 | 1936.0 |
| nominalHeight | 1216.0 | 1216.0 | 1216.0 |
| opticalCenterX | 970.94244 | 970.94244 | 970.94244 |
| opticalCenterY | 600.37482 | 600.37482 | 600.37482 |
| maxFOV | 200.0 | 200.0 | 200.0 |
| polyK0 | 0.0 | 0.0 | 0.0 |
| polyK1 | 0.00245 | 0.00245 | 0.00245 |
| polyK2 | 0.0 | 0.0 | 0.0 |
| polyK3 | 0.0 | 0.0 | 0.0 |
| polyK4 | 0.0 | 0.0 | 0.0 |
| polyK5 | 0.0 | 0.0 | 0.0 |
| p0 | -0.00037 | -0.00037 | -0.00037 |
| p1 | -0.00074 | -0.00074 | -0.00074 |
| s0 | -0.00058 | -0.00058 | -0.00058 |
| s1 | -0.00022 | -0.00022 | -0.00022 |
| s2 | 0.00019 | 0.00019 | 0.00019 |
| s3 | -0.0002 | -0.0002 | -0.0002 |
| physicalDistortionCoefficients | Not Applicable | Not Applicable | Not Applicable |
| physicalDistortionModel | Not Applicable | Not Applicable | Not Applicable |

Orbbec Gemini 335L (Certified by Orbbec)

**Asset details**

**USD Path:**

```text
Orbbec/Gemini335L/orbbec_gemini_335L.usd
```

Features and Specification

| name | Camera_ir_left | Camera_ir_right | Camera_rgb |
| --- | --- | --- | --- |
| focalLength | 1.809999942779541 | 1.809999942779541 | 1.809999942779541 |
| focusDistance | 45.0 | 45.0 | 0.44999998807907104 |
| fStop | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective |
| stereoRole | mono | mono | mono |
| horizontalAperture | 3.8399999141693115 | 3.8399999141693115 | 3.8399999141693115 |
| verticalAperture | 2.4000000953674316 | 2.4000000953674316 | 2.4000000953674316 |
| clippingRange | (0.005, 100000) | (0.005, 100000) | (0.005, 100000) |
| cameraProjectionType | pinhole | pinhole | pinhole |
| nominalWidth | 1936.0 | 1936.0 | 1936.0 |
| nominalHeight | 1216.0 | 1216.0 | 1216.0 |
| opticalCenterX | 970.94244 | 970.94244 | 970.94244 |
| opticalCenterY | 600.37482 | 600.37482 | 600.37482 |
| maxFOV | 200.0 | 200.0 | 200.0 |
| polyK0 | 0.0 | 0.0 | 0.0 |
| polyK1 | 0.00245 | 0.00245 | 0.00245 |
| polyK2 | 0.0 | 0.0 | 0.0 |
| polyK3 | 0.0 | 0.0 | 0.0 |
| polyK4 | 0.0 | 0.0 | 0.0 |
| polyK5 | 0.0 | 0.0 | 0.0 |
| p0 | -0.00037 | -0.00037 | -0.00037 |
| p1 | -0.00074 | -0.00074 | -0.00074 |
| s0 | -0.00058 | -0.00058 | -0.00058 |
| s1 | -0.00022 | -0.00022 | -0.00022 |
| s2 | 0.00019 | 0.00019 | 0.00019 |
| s3 | -0.0002 | -0.0002 | -0.0002 |
| physicalDistortionCoefficients | Not Applicable | Not Applicable | Not Applicable |
| physicalDistortionModel | Not Applicable | Not Applicable | Not Applicable |

## Luxonis

[Luxonis](Isaac_Sim_Assets.md)

OAK4-D (Certified by Luxonis)

**Asset details**

**USD Path:**

```text
Luxonis/OAK4-D/oak4_d.usd
```

### OAK4-D (Certified)

The [Luxonis OAK4-D](https://docs.luxonis.com/hardware/products/oak-4-d) is an RVC4-generation stereo depth camera powered by the Qualcomm QCS8550 AI SoC, featuring a 48MP RGB sensor (Sony IMX586), global-shutter stereo pair (OV9282), and 6-axis IMU with magnetometer. Built for high-performance robotics and industrial vision applications.

Features and Specification

### Features and Specification

#### Camera Features

| Parameter | Camera_rgb_imx586 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| focalLength | 4.7442 | 2.4138 | 2.4138 | 2.4138 |
| focusDistance | 5.0 | 1.96 | 1.96 | 1.96 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | mono | mono |
| horizontalAperture | 6.400 | 3.84 | 3.84 | 3.84 |
| verticalAperture | 4.800 | 2.4 | 2.4 | 2.4 |
| horizontalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| verticalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| clippingRange | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) |

#### Lens Distortion (OmniLensDistortionOpenCvPinholeAPI)

All cameras have the `OmniLensDistortionOpenCvPinholeAPI` schema applied. Distortion coefficients are zero (theoretical pinhole, no distortion).

| Parameter | Camera_rgb_imx586 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| omni:lensdistortion:model | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole |
| omni:lensdistortion:opencvPinhole:fx | 2965.12 | 804.59 | 804.59 | 804.59 |
| omni:lensdistortion:opencvPinhole:fy | 2965.12 | 804.59 | 804.59 | 804.59 |
| omni:lensdistortion:opencvPinhole:cx | 2000.0 | 640.0 | 640.0 | 640.0 |
| omni:lensdistortion:opencvPinhole:cy | 1500.0 | 400.0 | 400.0 | 400.0 |
| omni:lensdistortion:opencvPinhole:imageSize | (4000, 3000) | (1280, 800) | (1280, 800) | (1280, 800) |
| omni:lensdistortion:opencvPinhole:k1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k2 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k3 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k4 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k5 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k6 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p2 | 0.0 | 0.0 | 0.0 | 0.0 |

#### Sensor Schema (OmniSensorAPI)

All camera prims have the `OmniSensorAPI` schema applied (Isaac Sim 6.0+ sensor schema) with `omni:sensor:marketName = "Luxonis_OAK4_D"` and `omni:sensor:tickRate = 30.0` (DepthAI default frame rate). Remaining identification fields are left at schema defaults.

#### Other Features

- USD stage units: meters (metersPerUnit = 1.0), Z-up — matches Isaac Sim stage conventions
- Platform: Qualcomm QCS8550 AI SoC (RVC4)
- IMU: ICM-42688-P (6-axis) + AK09919C (magnetometer)
- Stereo Baseline: 75 mm
- Ideal Range: 0.6 m to 12 m
- Depth Accuracy: < 1.5% at 4 m
- RGB: Sony IMX586, 48MP Quad-Bayer, 4000x3000 binned output

### Datasheet

For the datasheet and full list of specifications, visit the [OAK4-D product page](https://docs.luxonis.com/hardware/products/oak-4-d).

OAK4-D Wide (Certified by Luxonis)

**Asset details**

**USD Path:**

```text
Luxonis/OAK4-D_Wide/oak4_d_wide.usd
```

### OAK4-D Wide (Certified)

The [Luxonis OAK4-D Wide](https://docs.luxonis.com/hardware/products/oak-4-d) is the wide-FOV variant of the OAK4-D: an RVC4-generation stereo depth camera powered by the Qualcomm QCS8550 AI SoC, featuring a 48MP RGB sensor (Sony IMX586), global-shutter stereo pair (OV9282), and 6-axis IMU with magnetometer. Designed for close-range and broader coverage applications.

Features and Specification

### Features and Specification

#### Camera Features

| Parameter | Camera_rgb_imx586 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| focalLength | 3.3137 | 1.6987 | 1.6987 | 1.6987 |
| focusDistance | 5.0 | 1.96 | 1.96 | 1.96 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | mono | mono |
| horizontalAperture | 6.400 | 3.84 | 3.84 | 3.84 |
| verticalAperture | 4.800 | 2.4 | 2.4 | 2.4 |
| horizontalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| verticalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| clippingRange | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) |

#### Lens Distortion (OmniLensDistortionOpenCvPinholeAPI)

All cameras have the `OmniLensDistortionOpenCvPinholeAPI` schema applied. Distortion coefficients are zero (theoretical pinhole, no distortion).

| Parameter | Camera_rgb_imx586 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| omni:lensdistortion:model | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole |
| omni:lensdistortion:opencvPinhole:fx | 2071.06 | 566.22 | 566.22 | 566.22 |
| omni:lensdistortion:opencvPinhole:fy | 2071.06 | 566.22 | 566.22 | 566.22 |
| omni:lensdistortion:opencvPinhole:cx | 2000.0 | 640.0 | 640.0 | 640.0 |
| omni:lensdistortion:opencvPinhole:cy | 1500.0 | 400.0 | 400.0 | 400.0 |
| omni:lensdistortion:opencvPinhole:imageSize | (4000, 3000) | (1280, 800) | (1280, 800) | (1280, 800) |
| omni:lensdistortion:opencvPinhole:k1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k2 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k3 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k4 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k5 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k6 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p2 | 0.0 | 0.0 | 0.0 | 0.0 |

#### Sensor Schema (OmniSensorAPI)

All camera prims have the `OmniSensorAPI` schema applied (Isaac Sim 6.0+ sensor schema) with `omni:sensor:marketName = "Luxonis_OAK4_D_Wide"` and `omni:sensor:tickRate = 30.0` (DepthAI default frame rate). Remaining identification fields are left at schema defaults.

#### Other Features

- USD stage units: meters (metersPerUnit = 1.0), Z-up — matches Isaac Sim stage conventions
- Platform: Qualcomm QCS8550 AI SoC (RVC4)
- IMU: ICM-42688-P (6-axis) + AK09919C (magnetometer)
- Stereo Baseline: 75 mm
- Ideal Range: 0.2 m to 8 m
- Depth Accuracy: < 2% at 3.5 m
- RGB: Sony IMX586, 48MP Quad-Bayer, 4000x3000 binned output
- Wide-angle optics for close-range and broader coverage

### Datasheet

For the datasheet and full list of specifications, visit the [OAK4-D Wide product page](https://docs.luxonis.com/hardware/products/oak-4-d).

OAK-D Pro PoE (Certified by Luxonis)

**Asset details**

**USD Path:**

```text
Luxonis/OAK-D_Pro_PoE/oak_d_pro_poe.usd
```

### OAK-D Pro PoE (Certified)

The [Luxonis OAK-D Pro PoE](https://shop.luxonis.com/products/oak-d-pro-poe) is an RVC2-generation stereo depth camera featuring a 4K RGB sensor (Sony IMX378), global-shutter stereo pair (OV9282), active IR illumination, 9-axis IMU (BNO086), and Power over Ethernet (PoE) connectivity. Designed for robotics and industrial applications requiring accurate depth perception.

Features and Specification

### Features and Specification

#### Camera Features

| Parameter | Camera_rgb_imx378 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| focalLength | 4.7626 | 2.4138 | 2.4138 | 2.4138 |
| focusDistance | 5.0 | 1.96 | 1.96 | 1.96 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | mono | mono |
| horizontalAperture | 5.952 | 3.84 | 3.84 | 3.84 |
| verticalAperture | 3.348 | 2.4 | 2.4 | 2.4 |
| horizontalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| verticalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| clippingRange | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) |

#### Lens Distortion (OmniLensDistortionOpenCvPinholeAPI)

All cameras have the `OmniLensDistortionOpenCvPinholeAPI` schema applied. Distortion coefficients are zero (theoretical pinhole, no distortion).

| Parameter | Camera_rgb_imx378 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| omni:lensdistortion:model | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole |
| omni:lensdistortion:opencvPinhole:fx | 3072.64 | 804.59 | 804.59 | 804.59 |
| omni:lensdistortion:opencvPinhole:fy | 3072.64 | 804.59 | 804.59 | 804.59 |
| omni:lensdistortion:opencvPinhole:cx | 1920.0 | 640.0 | 640.0 | 640.0 |
| omni:lensdistortion:opencvPinhole:cy | 1080.0 | 400.0 | 400.0 | 400.0 |
| omni:lensdistortion:opencvPinhole:imageSize | (3840, 2160) | (1280, 800) | (1280, 800) | (1280, 800) |
| omni:lensdistortion:opencvPinhole:k1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k2 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k3 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k4 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k5 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k6 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p2 | 0.0 | 0.0 | 0.0 | 0.0 |

#### Sensor Schema (OmniSensorAPI)

All camera prims have the `OmniSensorAPI` schema applied (Isaac Sim 6.0+ sensor schema) with `omni:sensor:marketName = "Luxonis_OAK_D_Pro_PoE"` and `omni:sensor:tickRate = 30.0` (DepthAI default frame rate). Remaining identification fields are left at schema defaults.

#### Other Features

- USD stage units: meters (metersPerUnit = 1.0), Z-up — matches Isaac Sim stage conventions
- Platform: Intel Myriad X VPU (RVC2)
- Dimensions: 111 x 40 x 31.3 mm
- IMU: BNO086 (9-axis)
- Stereo Baseline: 75 mm
- Ideal Range: 0.8 m to 12 m
- Depth Accuracy: < 2% at 4 m
- Connectivity: Power over Ethernet (PoE)
- Active IR illumination for structured light in low-light conditions

### Datasheet

For the datasheet and full list of specifications, visit the [OAK-D Pro PoE product page](https://shop.luxonis.com/products/oak-d-pro-poe).

OAK-D Pro W PoE (Certified by Luxonis)

**Asset details**

**USD Path:**

```text
Luxonis/OAK-D_Pro_W_PoE/oak_d_pro_w_poe.usd
```

### OAK-D Pro W PoE (Certified)

The [Luxonis OAK-D Pro W PoE](https://shop.luxonis.com/products/oak-d-pro-w-poe) is the wide-FOV variant of the OAK-D Pro PoE: an RVC2-generation stereo depth camera with wide-angle RGB and stereo optics, active IR illumination, 9-axis IMU (BNO086), and Power over Ethernet (PoE) connectivity. Suited for close-range robotics and applications requiring broader scene coverage.

Features and Specification

### Features and Specification

#### Camera Features

| Parameter | Camera_rgb_imx378 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| focalLength | 3.5467 | 1.6987 | 1.6987 | 1.6987 |
| focusDistance | 5.0 | 1.96 | 1.96 | 1.96 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | mono | mono |
| horizontalAperture | 5.952 | 3.84 | 3.84 | 3.84 |
| verticalAperture | 3.348 | 2.4 | 2.4 | 2.4 |
| horizontalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| verticalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| clippingRange | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) |

#### Lens Distortion (OmniLensDistortionOpenCvPinholeAPI)

All cameras have the `OmniLensDistortionOpenCvPinholeAPI` schema applied. Distortion coefficients are zero (theoretical pinhole, no distortion).

| Parameter | Camera_rgb_imx378 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| omni:lensdistortion:model | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole |
| omni:lensdistortion:opencvPinhole:fx | 2288.17 | 566.22 | 566.22 | 566.22 |
| omni:lensdistortion:opencvPinhole:fy | 2288.17 | 566.22 | 566.22 | 566.22 |
| omni:lensdistortion:opencvPinhole:cx | 1920.0 | 640.0 | 640.0 | 640.0 |
| omni:lensdistortion:opencvPinhole:cy | 1080.0 | 400.0 | 400.0 | 400.0 |
| omni:lensdistortion:opencvPinhole:imageSize | (3840, 2160) | (1280, 800) | (1280, 800) | (1280, 800) |
| omni:lensdistortion:opencvPinhole:k1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k2 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k3 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k4 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k5 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k6 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p2 | 0.0 | 0.0 | 0.0 | 0.0 |

#### Sensor Schema (OmniSensorAPI)

All camera prims have the `OmniSensorAPI` schema applied (Isaac Sim 6.0+ sensor schema) with `omni:sensor:marketName = "Luxonis_OAK_D_Pro_W_PoE"` and `omni:sensor:tickRate = 30.0` (DepthAI default frame rate). Remaining identification fields are left at schema defaults.

#### Other Features

- USD stage units: meters (metersPerUnit = 1.0), Z-up — matches Isaac Sim stage conventions
- Platform: Intel Myriad X VPU (RVC2)
- Dimensions: 111 x 40 x 31.3 mm
- IMU: BNO086 (9-axis)
- Stereo Baseline: 75 mm
- Ideal Range: 0.2 m to 8 m
- Depth Accuracy: < 2% at 4 m
- Connectivity: Power over Ethernet (PoE)
- Wide-angle optics for close-range and broader coverage
- Active IR illumination for structured light in low-light conditions

### Datasheet

For the datasheet and full list of specifications, visit the [OAK-D Pro W PoE product page](https://shop.luxonis.com/products/oak-d-pro-w-poe).

OAK-D ToF (Certified by Luxonis)

**Asset details**

**USD Path:**

```text
Luxonis/OAK-D_ToF/oak_d_tof.usd
```

### OAK-D ToF (Certified)

The [Luxonis OAK-D ToF](https://docs.luxonis.com/hardware/products/oak-d-tof) is an RVC2-generation depth camera with Time-of-Flight (3D) and color stereo cameras (OV9782). This model does not include a dedicated RGB camera, instead providing dual depth sensing through both stereo disparity and Time-of-Flight methods.

Features and Specification

### Features and Specification

#### Camera Features

| Parameter | Camera_33d | Camera_left_ov9782 | Camera_right_ov9782 | Camera_pseudo_depth | Camera_pseudo_depth_tof |
| --- | --- | --- | --- | --- | --- |
| focalLength | 3.1991 | 2.2882 | 2.2882 | 2.2882 | 3.1991 |
| focusDistance | 5.0 | 1.96 | 1.96 | 1.96 | 5.0 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | mono | mono | mono |
| horizontalAperture | 4.480 | 3.840 | 3.840 | 3.840 | 4.480 |
| verticalAperture | 3.360 | 2.400 | 2.400 | 2.400 | 3.360 |
| horizontalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| verticalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| clippingRange | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) |

#### Lens Distortion (OmniLensDistortionOpenCvPinholeAPI)

All cameras have the `OmniLensDistortionOpenCvPinholeAPI` schema applied. Distortion coefficients are zero (theoretical pinhole, no distortion).

| Parameter | Camera_33d | Camera_left_ov9782 | Camera_right_ov9782 | Camera_pseudo_depth | Camera_pseudo_depth_tof |
| --- | --- | --- | --- | --- | --- |
| omni:lensdistortion:model | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole |
| omni:lensdistortion:opencvPinhole:fx | 457.01 | 762.72 | 762.72 | 762.72 | 457.01 |
| omni:lensdistortion:opencvPinhole:fy | 457.01 | 762.72 | 762.72 | 762.72 | 457.01 |
| omni:lensdistortion:opencvPinhole:cx | 320.0 | 640.0 | 640.0 | 640.0 | 320.0 |
| omni:lensdistortion:opencvPinhole:cy | 240.0 | 400.0 | 400.0 | 400.0 | 240.0 |
| omni:lensdistortion:opencvPinhole:imageSize | (640, 480) | (1280, 800) | (1280, 800) | (1280, 800) | (640, 480) |
| omni:lensdistortion:opencvPinhole:k1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

#### Sensor Schema (OmniSensorAPI)

All camera prims have the `OmniSensorAPI` schema applied (Isaac Sim 6.0+ sensor schema) with `omni:sensor:marketName = "Luxonis_OAK_D_ToF"` and `omni:sensor:tickRate = 30.0` (DepthAI default frame rate). Remaining identification fields are left at schema defaults.

#### Other Features

- USD stage units: meters (metersPerUnit = 1.0), Z-up — matches Isaac Sim stage conventions
- Platform: Intel Myriad X VPU (RVC2)
- IMU: Yes
- Stereo Baseline: 20 mm
- ToF Baseline (simulation): 0.5 mm
- Ideal Range (stereo): 0.3 m to 1 m
- Ideal Range (ToF): 0.2 m to 5 m
- Depth Accuracy (ToF): < 1% indoors, < 2% outdoors
- Dual depth sensing: stereo disparity-based and Time-of-Flight

### Datasheet

For the datasheet and full list of specifications, visit the [OAK-D ToF product page](https://docs.luxonis.com/hardware/products/oak-d-tof).

## SICK

[SICK](Isaac_Sim_Assets.md)

safeVisionary2 (Certified by SICK)

**Asset details**

**USD Path:**

```text
SICK/safeVisionary2/SICK_safeVisionary2.usd
```

### safeVisionary2 (Certified)

The [SICK safeVisionary2](https://www.sick.com/safeVisionary2) is a high resolution 3D ToF safety camera which allows to safeguard applications with performance level c. Thanks to the precise measurement data, the camera also reliably solves automation tasks.

Features and Specification

This depth sensor should be used with a resolution of 512 x 424 px (0.2 MP) and a maximum frequency of 30 Hz.

To obtain depth values, use the [`distance_to_camera` annotator](https://docs.omniverse.nvidia.com/kit/docs/omni_replicator/latest/source/extensions/omni.replicator.core/docs/API.html#distance-to-camera).

### Visualization of Fields

In order to visualize the different volumes (fields) in which safety relevant features may be implemented, this model includes 3D models of these 3D volumes. To switch between different fields, use the Variant Set “Field” defined on the default prim. The meaning of these fields can be found on the [product page](https://www.sick.com/safeVisionary2). The most important information is summarized in the table below:

| Field | Name | Opening angle | Range |
| --- | --- | --- | --- |
| Field00 | None | - | - |
| Field01 | Protective Field, Hand | 68° × 42° | 1 m |
| Field02 | Protective Field, Arm | 68° × 42° | 1.6 m |
| Field03 | Protective Field, Leg/Body | 68° × 42° | 2 m |
| Field04 | Protective Field, Extended Range | 68° × 42° | 4 m |
| Field05 | Contour Detection Field, Hand | 68° × 58° | 1 m |
| Field06 | Contour Detection Field, Arm | 68° × 58° | 1.6 m |
| Field07 | Contour Detection Field, Leg/Body/Gap 40 cm | 68° × 58° | 2 m |
| Field08 | Contour Detection Field, Extended Range/Gap 100 cm | 68° × 58° | 4 m |
| Field09 | Warning Field | 68° × 58° | 7.37 m |
| Field10 | Field of View: Measurement Data | 68° × 58° | 16 m |

**Note**

For the datasheet and full list of specifications, visit the [safeVisionary2 product page](https://www.sick.com/safeVisionary2).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including a noise model and the intensity data), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

Visionary-T Mini (Certified by SICK)

**Asset details**

**USD Path:**

```text
SICK/Visionary-T_Mini/SICK_Visionary-T_Mini.usd
```

### Visionary-T Mini (Certified)

The [SICK Visionary-T Mini](https://www.sick.com/visionary-t_mini) is a compact 3D snapshot time‑of‑flight camera that delivers reliable data in real time. It can be used as a data streamer, for precise depth perception, and in a wide range of applications including logistics, robotics, and industrial vehicles.

#### Features and Specification

This depth sensor should be used with a resolution of 512 x 424 px (0.2 MP) and a maximum frequency of 30 Hz.

To obtain depth values, use the [`distance_to_camera` annotator](https://docs.omniverse.nvidia.com/kit/docs/omni_replicator/latest/source/extensions/omni.replicator.core/docs/API.html#distance-to-camera).

**Note**

For the datasheet and full list of specifications, visit the [Visionary-T Mini product page](https://www.sick.com/visionary-t_mini).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including a noise model and the intensity data), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

## Stereolabs

[Stereolabs](Isaac_Sim_Assets.md)

ZED X (Certified by Stereolabs)

**Asset details**

**USD Path:**

```text
Stereolabs/ZED_X/ZED_X.usd
```

The [ZED X Stereo Camera](https://www.stereolabs.com/zed-x/) from Stereolabs consists of two 1200p 60fps RGB image sensors and a 6-axis IMU, all simulated in the NVIDIA Isaac Sim.

Features and Specification

| name | CameraLeft | CameraRight |
| --- | --- | --- |
| focalLength | 2.2079999446868896 | 2.2079999446868896 |
| focusDistance | 28.0 | 28.0 |
| fStop | 0.0 | 0.0 |
| projection | perspective | perspective |
| stereoRole | left | right |
| horizontalAperture | 5.760000228881836 | 5.760000228881836 |
| verticalAperture | 3.240000009536743 | 3.240000009536743 |
| clippingRange | (0.01, 100000) | (0.01, 100000) |
| cameraProjectionType | pinhole | pinhole |
| nominalWidth | 1936.0 | 1936.0 |
| nominalHeight | 1216.0 | 1216.0 |
| opticalCenterX | 970.94244 | 970.94244 |
| opticalCenterY | 600.37482 | 600.37482 |
| maxFOV | 200.0 | 200.0 |
| polyK0 | 0.0 | 0.0 |
| polyK1 | 0.00245 | 0.00245 |
| polyK2 | 0.0 | 0.0 |
| polyK3 | 0.0 | 0.0 |
| polyK4 | 0.0 | 0.0 |
| polyK5 | 0.0 | 0.0 |
| p0 | -0.00037 | -0.00037 |
| p1 | -0.00074 | -0.00074 |
| s0 | -0.00058 | -0.00058 |
| s1 | -0.00022 | -0.00022 |
| s2 | 0.00019 | 0.00019 |
| s3 | -0.0002 | -0.0002 |
| physicalDistortionCoefficients | Not Applicable | Not Applicable |
| physicalDistortionModel | Not Applicable | Not Applicable |

**Other Features**

- Dimensions: 163.4 mm (length) by 31.8 mm (depth) by 36.7 mm (height)
- Operating Temperature: -20C to 55C

IMU to ZED X transformation in Isaac Sim

| Transformation | x | y | z |
| --- | --- | --- | --- |
| Rotation (degrees) | -90.0 | 0.0 | 0.0 |
| Translation (meters) | 0.06 | -0.0 | 0.00185 |

**Note**

For the datasheet and full list of specifications, visit the [ZED X datasheet](https://www.stereolabs.com/datasheets), for usage in Isaac Sim, see [Stereolabs Documentation](https://www.stereolabs.com/docs/isaac-sim).

---

<!-- page: assets/usd_assets_nonvisual_sensors | RTX Lidar Sensors -->

# RTX Lidar Sensors

Browse rotary and solid-state RTX Lidar models, profiles, and USD variants by manufacturer.

Find these digital twins in the Content Browser under `Isaac Sim/Sensors`, organized into manufacturer subfolders.

**Overview**

**Camera**

**Depth**

**RTX Lidar**

**RTX Radar**

**Tactile**

**IMU**

RTX Lidars marked as “certified” have Lidar configurations verified by the sensor manufacturer and tested before release.

Some Lidar models feature multiple configurations or profiles, which are implemented as [USD Variants](https://docs.omniverse.nvidia.com/workflows/latest/variant-workflows.html). In those cases, the available variants and their characteristics will also be provided as tables in the appropriate section below.

4assets

NVIDIA

4 assets

Example rotary and solid-state lidar configurations.

[NVIDIA, 4 assets, Example rotary and solid-state lidar configurations.](Isaac_Sim_Assets.md)

1asset

HESAI

1 asset

XT32 SD10 spinning lidar digital twin.

[HESAI, 1 asset, XT32 SD10 spinning lidar digital twin.](Isaac_Sim_Assets.md)

4assets

Ouster

4 assets

OS0, OS1, OS2, and VLS-128 models with configurable profiles.

[Ouster, 4 assets, OS0, OS1, OS2, and VLS-128 models with configurable profiles.](Isaac_Sim_Assets.md)

8assets

SICK

8 assets

Industrial, safety, and multi-layer lidar models and variants.

[SICK, 8 assets, Industrial, safety, and multi-layer lidar models and variants.](Isaac_Sim_Assets.md)

1asset

SLAMTEC

1 asset

RPLIDAR S2E compact rotary lidar digital twin.

[SLAMTEC, 1 asset, RPLIDAR S2E compact rotary lidar digital twin.](Isaac_Sim_Assets.md)

2assets

ZVISION

2 assets

ML-30S and ML-XS solid-state lidar models.

[ZVISION, 2 assets, ML-30S and ML-XS solid-state lidar models.](Isaac_Sim_Assets.md)

## NVIDIA

[NVIDIA](Isaac_Sim_Assets.md)

These example lidar configurations ship with Isaac Sim and do not include a mesh. Only a prim appears in the Stage window when one is created.

Example Rotary 2D

A 10 Hz rotary lidar configuration with emitters in a single plane.

**Asset details**

**Create menu:**

```text
Create > Sensors > RTX Lidar > NVIDIA > Example Rotary 2D
```

Example Rotary

A 10 Hz rotary lidar configuration with emitters in a single plane.

**Asset details**

**Create menu:**

```text
Create > Sensors > RTX Lidar > NVIDIA > Example Rotary
```

Example Solid State

A solid-state lidar configuration.

**Asset details**

**Create menu:**

```text
Create > Sensors > RTX Lidar > NVIDIA > Example Solid State
```

Simple Example Solid State

A compact 12-emitter configuration for debugging solid-state lidar behavior.

**Asset details**

**Create menu:**

```text
Create > Sensors > RTX Lidar > NVIDIA > Simple Example Solid State
```

## HESAI

[HESAI](Isaac_Sim_Assets.md)

XT32 SD10

**Asset details**

**USD Path:**

```text
HESAI/XT32_SD10/HESAI_XT32_SD10.usd
```

[HESAI XT32 SD10](https://www.hesaitech.com/product/xt16-32-32m/) is a high precision, 32 Channels 360 degrees spinning mid range Lidar.

Features and Specification

| name | XT-32 10hz |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 20000 |
| numberOfEmitters | 32 |
| nearRangeM | 0.05 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.004 |
| rangeAccuracyM | 0.02 |
| minDistBetweenEchos | 0.05 |
| minReflectance | 0.1 |
| minReflectanceRange | 80.0 |
| wavelengthNm | 905.0 |
| pulseTimeNs | 10 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.015 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.0 |
| maxReturns | 2 |

**Other Features**

- Dimensions: 100 mm (Top Diameter) by 103 mm (Bottom Diameter) by 76.0 mm (Height)

**Note**

For the datasheet and full list of specifications, visit the [XT32 SD10 product page.](https://www.hesaitech.com/product/xt16-32-32m/)

## Ouster

[Ouster](Isaac_Sim_Assets.md)

OS0

**Asset details**

**USD Path:**

```text
Ouster/OS0/OS0.usd
```

[Ouster OS0](https://ouster.com/products/hardware/os0-lidar-sensor) is a high precision Lidar for autonomous vehicles, heavy machinery, robot, and mapping solutions. Isaac Sim has several pre-configured frequencies and resolutions that can be added to the stage easily.

Features and Specification

**OS0 Rev6 Features**

**10 Hz**

**512 Resolution**

| name | OS0 REV6 128 10hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 5120 |
| numberOfEmitters | 128 |
| nearRangeM | 0.3 |
| farRangeM | 50.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 20.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS0 REV6 128 10hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 0.3 |
| farRangeM | 50.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 20.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**2048 Resolution**

| name | OS0 REV6 128 10hz @ 2048 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 0.3 |
| farRangeM | 50.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 20.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**20 Hz**

**512 Resolution**

| name | OS0 REV6 128 20hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 0.3 |
| farRangeM | 50.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 20.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS0 REV6 128 20hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 0.3 |
| farRangeM | 50.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 20.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**OS0 Rev7 Features**

**10 Hz**

**512 Resolution**

| name | OS0 REV7 128 10hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 5120 |
| numberOfEmitters | 128 |
| nearRangeM | 0.5 |
| farRangeM | 75.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.025 |
| minReflectance | 0.1 |
| minReflectanceRange | 35.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS0 REV7 128 10hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 0.5 |
| farRangeM | 75.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.025 |
| minReflectance | 0.1 |
| minReflectanceRange | 35.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**2048 Resolution**

| name | OS0 REV7 128 10hz @ 2048 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 0.5 |
| farRangeM | 75.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.025 |
| minReflectance | 0.1 |
| minReflectanceRange | 35.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**20 Hz**

**512 Resolution**

| name | OS0 REV7 128 20hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 0.5 |
| farRangeM | 75.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.025 |
| minReflectance | 0.1 |
| minReflectanceRange | 35.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS0 REV7 128 20hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 0.5 |
| farRangeM | 75.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.025 |
| minReflectance | 0.1 |
| minReflectanceRange | 35.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**Other Features**

- Rotation Rate: 10 or 20 hz (configurable)
- Dimensions: 87 mm (Diameter) by 58.35 mm (Height). With thermal cap, height is 74.2 mm.
- IMU supported: [InvenSense IAM-20680HT](https://invensense.tdk.com/download-pdf/iam-20680ht-datasheet/)

**Note**

For the datasheet and full list of specifications, visit the [OS0 product page.](https://ouster.com/products/hardware/os0-lidar-sensor)

OS1

**Asset details**

**USD Path:**

```text
Ouster/OS1/OS1.usd
```

[Ouster OS1](https://ouster.com/products/hardware/os1-lidar-sensor) is a high precision Lidar for autonomous vehicles, heavy machinery, robot, and mapping solutions. Isaac Sim has several pre-configured frequencies and resolutions that can be easily added to the stage.

Features and Specification

**OS1 Rev6 Features**

**32 Channels 10 Hz**

**512 Resolution**

| name | OS1 REV6 32 10hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 5120 |
| numberOfEmitters | 32 |
| nearRangeM | 0.3 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 55.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS1 REV6 32 10hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 32 |
| nearRangeM | 0.3 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 55.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**2048 Resolution**

| name | OS1 REV6 32 10hz @ 2048 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 32 |
| nearRangeM | 0.3 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 55.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**32 Channels 20 Hz**

**512 Resolution**

| name | OS1 REV6 32 20hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 32 |
| nearRangeM | 0.3 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 55.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS1 REV6 32 20hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 32 |
| nearRangeM | 0.3 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 55.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**128 Channels 10 Hz**

**512 Resolution**

| name | OS1 REV6 128 10hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 5120 |
| numberOfEmitters | 128 |
| nearRangeM | 0.3 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 55.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS1 REV6 128 10hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 0.3 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 55.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**2048 Resolution**

| name | OS1 REV6 128 10hz @ 2048 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 0.3 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 55.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**128 Channels 20 Hz**

**512 Resolution**

| name | OS1 REV6 128 20hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 0.3 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 55.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS1 REV6 128 20hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 0.3 |
| farRangeM | 120.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 55.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**OS1 Rev7 Features**

**10 Hz**

**512 Resolution**

| name | OS1 REV7 128 10hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 5120 |
| numberOfEmitters | 128 |
| nearRangeM | 0.5 |
| farRangeM | 170.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.025 |
| minReflectance | 0.1 |
| minReflectanceRange | 90.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS1 REV7 128 10hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 0.5 |
| farRangeM | 170.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.025 |
| minReflectance | 0.1 |
| minReflectanceRange | 90.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**2048 Resolution**

| name | OS1 REV7 128 10hz @ 2048 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 0.5 |
| farRangeM | 170.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.025 |
| minReflectance | 0.1 |
| minReflectanceRange | 90.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**20 Hz**

**512 Resolution**

| name | OS1 REV7 128 20hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 0.5 |
| farRangeM | 170.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.025 |
| minReflectance | 0.1 |
| minReflectanceRange | 90.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS1 REV7 128 20hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 0.5 |
| farRangeM | 170.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.025 |
| minReflectance | 0.1 |
| minReflectanceRange | 90.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**Other Features**

- Dimensions: 87 mm (Diameter) by 58.35 mm (Height). With thermal cap, height is 74.2 mm.
- IMU supported: [InvenSense IAM-20680HT](https://invensense.tdk.com/download-pdf/iam-20680ht-datasheet/)

**Note**

For the datasheet and full list of specifications, visit the [OS1 product page.](https://ouster.com/products/hardware/os1-lidar-sensor)

OS2

**Asset details**

**USD Path:**

```text
Ouster/OS2/OS2.usd
```

[Ouster OS2](https://ouster.com/products/hardware/os2-lidar-sensor) is a high precision Lidar for autonomous vehicles, heavy machinery, robot, and mapping solutions. Isaac Sim has several pre-configured frequencies and resolutions that can be easily added to the stage.

Features and Specification

**OS2 Rev6 Features**

**10 Hz**

**512 Resolution**

| name | OS2 REV6 128 10hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 5120 |
| numberOfEmitters | 128 |
| nearRangeM | 1.0 |
| farRangeM | 240.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 100.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS2 REV6 128 10hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 1.0 |
| farRangeM | 240.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 100.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**2048 Resolution**

| name | OS2 REV6 128 10hz @ 2048 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 1.0 |
| farRangeM | 240.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 100.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**20 Hz**

**512 Resolution**

| name | OS2 REV6 128 20hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 1.0 |
| farRangeM | 240.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 100.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS2 REV6 128 20hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 1.0 |
| farRangeM | 240.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.03 |
| minReflectance | 0.1 |
| minReflectanceRange | 100.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**OS2 Rev7 Features**

**10 Hz**

**512 Resolution**

| name | OS2 REV7 128 10hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 5120 |
| numberOfEmitters | 128 |
| nearRangeM | 0.8 |
| farRangeM | 350.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.02 |
| minReflectance | 0.1 |
| minReflectanceRange | 200.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS2 REV7 128 10hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 0.8 |
| farRangeM | 350.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.02 |
| minReflectance | 0.1 |
| minReflectanceRange | 200.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**2048 Resolution**

| name | OS2 REV7 128 10hz @ 2048 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 0.8 |
| farRangeM | 350.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.02 |
| minReflectance | 0.1 |
| minReflectanceRange | 200.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**20 Hz**

**512 Resolution**

| name | OS2 REV7 128 20hz @ 512 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 10240 |
| numberOfEmitters | 128 |
| nearRangeM | 0.8 |
| farRangeM | 350.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.02 |
| minReflectance | 0.1 |
| minReflectanceRange | 200.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**1024 Resolution**

| name | OS2 REV7 128 20hz @ 1024 resolution |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 20.0 |
| reportRateBaseHz | 20480 |
| numberOfEmitters | 128 |
| nearRangeM | 0.8 |
| farRangeM | 350.0 |
| rangeResolutionM | 0.001 |
| rangeAccuracyM | 0.02 |
| minReflectance | 0.1 |
| minReflectanceRange | 200.0 |
| wavelengthNm | 865.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.01 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.01 |
| maxReturns | 2 |

**Other Features**

- Dimensions: 87 mm (Diameter) by 58.35 mm (Height). With thermal cap, height is 74.2 mm.
- IMU supported: [InvenSense IAM-20680HT](https://invensense.tdk.com/download-pdf/iam-20680ht-datasheet/)

**Note**

For the datasheet and full list of specifications, visit the [OS2 product page.](https://ouster.com/products/hardware/os2-lidar-sensor)

VLS 128

**Asset details**

**USD Path:**

```text
Ouster/VLS_128/Ouster_VLS_128.usd
```

[Ouster VLS 128](https://ouster.com/products/hardware/vls-128) is a long range, ultra high resolution 3D Lidar for autonomous vehicles.

Features and Specification

| name | Velodyne VLS-128 |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 18761 |
| numberOfEmitters | 128 |
| nearRangeM | 1.0 |
| farRangeM | 200.0 |
| rangeResolutionM | 0.004 |
| rangeAccuracyM | 0.02 |
| minReflectance | 0.1 |
| minReflectanceRange | 120.0 |
| wavelengthNm | 903.0 |
| pulseTimeNs | 6 |
| maxReturns | 2 |

**Other Features**

- Dimensions: 165.5 mm (Diameter) by 141.3 mm (Height)
- Operating Temperature: -20C to 60C

**Note**

[VLS 128 product page.](https://ouster.com/products/hardware/vls-128)

## SICK

[SICK](Isaac_Sim_Assets.md)

**Note**

**SICK lidar asset reorganization (Isaac Sim 6.0)**

Several SICK lidar assets have been consolidated into family-level USDs that group related sub-models as variants of a single parent asset. The standalone single-sensor USDs below have been removed from `SUPPORTED_LIDAR_CONFIGS`; their scan profiles remain available through the corresponding family asset’s variant set.

| Removed standalone asset | Replaced by family asset | Variants providing the equivalent profiles |
| --- | --- | --- |
| `SICK/LRS4581R/SICK_LRS4581R.usd` | `SICK/LRS4000/SICK_LRS4000.usd` | Select a `Profile` from the LRS4000 table below. |
| `SICK/MRS1104C/SICK_MRS1104C.usd` | `SICK/MRS1000/SICK_MRS1000.usd` | `Profile01_12p5Hz_0p25deg`, `Profile02_6p25Hz_0p125deg`, `Profile03_3p125Hz_0p0625deg` |
| `SICK/multiScan136/SICK_multiScan136.usd` | `SICK/multiScan100/SICK_multiScan100.usd` | `Product=multiScan136`, `Profile=Profile01_20Hz_0p125deg` |
| `SICK/multiScan165/SICK_multiScan165.usd` | `SICK/multiScan100/SICK_multiScan100.usd` | `Product=multiScan165` or `multiScan165S`, `Profile=Profile01_20Hz_0p5deg` |
| `SICK/picoScan150/SICK_picoScan150.usd` | `SICK/picoScan100/SICK_picoScan100.usd` | `Product=picoScan150Core`, `picoScan150Prime`, or `picoScan150Pro`; select a supported `Profile` below. |

The retired standalone config names, such as `SICK_LRS4581R`, no longer resolve through `Lidar.create`. Use the replacement family config and the exact variant selections in its table below. Availability of historical standalone files depends on the asset release.

For assets with both `Product` and `Profile` variant sets, select `Product` first. Pass the selections as a dictionary in that order; only the listed product/profile combinations are supported. For example:

```python
from isaacsim.sensors.experimental.rtx import Lidar

lidar = Lidar.create(
    path="/World/lidar",
    config="SICK_picoScan100",
    variant={
        "Product": "picoScan150Pro",
        "Profile": "Profile01_15Hz_0p5deg",
    },
)
```

Assets with only a `Profile` set also use a dictionary, for example `variant={"Profile": "Profile01_12p5Hz_0p25deg"}` for `SICK_MRS1000`.

LMS4000

**Asset details**

**USD Path:**

```text
SICK/LMS4000/SICK_LMS4000.usd
```

### LMS4000 (Certified)

The [SICK LMS4000](http://www.sick.com/lms4000) is a 2D LiDAR sensor particularly well-suited for use in intralogistics, material handling and in all areas in which goods must be quickly and systematically analyzed and moved.

Features and Specification

Select the `Product` variant on the default prim first, using the product name above each table. Then select the exact `Profile` value from that product’s table. Only the listed combinations are supported.

### LMS4111R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01_3p0m_0p0833deg | 3.0 m | 0.0833° | 10.0 mW | 600 Hz |

### LMS4121R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01_3p0m_0p0833deg | 3.0 m | 0.0833° | 13.5mW | 600 Hz |

### LMS4124R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01_5p5m_0p0833deg | 5.5 m | 0.0833° | 13.5mW | 600 Hz |

**Note**

For the datasheet and full list of specifications, visit the [LMS4000 product page](http://www.sick.com/lms4000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

LMS5xx

**Asset details**

**USD Path:**

```text
SICK/LMS5xx/SICK_LMS5xx.usd
```

### LMS5xx (Certified)

The [SICK LMS5xx](http://www.sick.com/lms5xx) is a 2D LiDAR sensor for solving demanding industrial applications such as collision avoidance or measurement and monitoring in indoor and outdoor areas.

Features and Specification

Select the `Product` variant on the default prim first, using the product name above each table. Then select the exact `Profile` value from that product’s table. Only the listed combinations are supported.

### LMS5xxExtendedRange

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00_25Hz_0p1667deg | 25 Hz | 0.1667° |
| Profile01_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile02_35Hz_0p25deg | 35 Hz | 0.25° |
| Profile03_35Hz_0p5deg | 35 Hz | 0.5° |
| Profile04_50Hz_0p3333deg | 50 Hz | 0.3333° |
| Profile05_50Hz_0p5deg | 50 Hz | 0.5° |
| Profile06_75Hz_0p5deg | 75 Hz | 0.5° |
| Profile07_75Hz_1p0deg | 75 Hz | 1.0° |
| Profile08_100Hz_0p667deg | 100 Hz | 0.667° |
| Profile09_100Hz_1p0deg | 100 Hz | 1.0° |
| Profile10_50Hz_0p1667deg | 50 Hz | 0.1667° |
| Profile11_75Hz_0p25deg | 75 Hz | 0.25° |
| Profile12_100Hz_0p1667deg | 100 Hz | 0.1667° |
| Profile13_100Hz_0p3333deg | 100 Hz | 0.3333° |
| Profile14_100Hz_0p5deg | 100 Hz | 0.5° |
| Profile15_25Hz_0p083deg | 25 Hz | 0.083° |
| Profile16_25Hz_0p042deg | 25 Hz | 0.042° |

### LMS5xxLiteHR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile03_35Hz_0p5deg | 35 Hz | 0.5° |
| Profile05_50Hz_0p5deg | 50 Hz | 0.5° |
| Profile06_75Hz_0p5deg | 75 Hz | 0.5° |
| Profile07_75Hz_1p0deg | 75 Hz | 1.0° |

### LMS5xxLiteSR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile03_35Hz_0p5deg | 35 Hz | 0.5° |
| Profile05_50Hz_0p5deg | 50 Hz | 0.5° |
| Profile06_75Hz_0p5deg | 75 Hz | 0.5° |
| Profile07_75Hz_1p0deg | 75 Hz | 1.0° |

### LMS5xxProHR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00_25Hz_0p1667deg | 25 Hz | 0.1667° |
| Profile01_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile02_35Hz_0p25deg | 35 Hz | 0.25° |
| Profile03_35Hz_0p5deg | 35 Hz | 0.5° |
| Profile04_50Hz_0p3333deg | 50 Hz | 0.3333° |
| Profile05_50Hz_0p5deg | 50 Hz | 0.5° |
| Profile06_75Hz_0p5deg | 75 Hz | 0.5° |
| Profile07_75Hz_1p0deg | 75 Hz | 1.0° |
| Profile08_100Hz_0p667deg | 100 Hz | 0.667° |
| Profile09_100Hz_1p0deg | 100 Hz | 1.0° |
| Profile10_50Hz_0p1667deg | 50 Hz | 0.1667° |
| Profile11_75Hz_0p25deg | 75 Hz | 0.25° |
| Profile12_100Hz_0p1667deg | 100 Hz | 0.1667° |
| Profile13_100Hz_0p3333deg | 100 Hz | 0.3333° |
| Profile14_100Hz_0p5deg | 100 Hz | 0.5° |
| Profile15_25Hz_0p083deg | 25 Hz | 0.083° |
| Profile16_25Hz_0p042deg | 25 Hz | 0.042° |

### LMS5xxProSR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00_25Hz_0p1667deg | 25 Hz | 0.1667° |
| Profile01_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile02_35Hz_0p25deg | 35 Hz | 0.25° |
| Profile03_35Hz_0p5deg | 35 Hz | 0.5° |
| Profile04_50Hz_0p3333deg | 50 Hz | 0.3333° |
| Profile05_50Hz_0p5deg | 50 Hz | 0.5° |
| Profile06_75Hz_0p5deg | 75 Hz | 0.5° |
| Profile07_75Hz_1p0deg | 75 Hz | 1.0° |
| Profile08_100Hz_0p667deg | 100 Hz | 0.667° |
| Profile09_100Hz_1p0deg | 100 Hz | 1.0° |
| Profile10_50Hz_0p1667deg | 50 Hz | 0.1667° |
| Profile11_75Hz_0p25deg | 75 Hz | 0.25° |
| Profile12_100Hz_0p1667deg | 100 Hz | 0.1667° |
| Profile13_100Hz_0p3333deg | 100 Hz | 0.3333° |
| Profile14_100Hz_0p5deg | 100 Hz | 0.5° |
| Profile15_25Hz_0p083deg | 25 Hz | 0.083° |
| Profile16_25Hz_0p042deg | 25 Hz | 0.042° |

**Note**

For the datasheet and full list of specifications, visit the [LMS5xx product page](http://www.sick.com/lms5xx).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

LRS4000

**Asset details**

**USD Path:**

```text
SICK/LRS4000/SICK_LRS4000.usd
```

### LRS4000 (Certified)

The [SICK LRS4000](https://www.sick.com/LRS4000) is a 2D LiDAR sensor for large scanning ranges in outdoor applications or for localization tasks.

Features and Specification

Select the `Profile` variant on the default prim using an exact value from the table below.

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_12p5Hz_0p04deg | 12.5 Hz | 0.04° |
| Profile02_12p5Hz_0p06deg | 12.5 Hz | 0.06° |
| Profile04_12p5Hz_0p1deg | 12.5 Hz | 0.1° |
| Profile05_12p5Hz_0p12deg | 12.5 Hz | 0.12° |
| Profile11_12p5Hz_0p02deg | 12.5 Hz | 0.02° |
| Profile31_12p5Hz_0p24deg | 12.5 Hz | 0.24° |
| Profile32_12p5Hz_0p12deg | 12.5 Hz | 0.12° |
| Profile33_12p5Hz_0p08deg | 12.5 Hz | 0.08° |
| Profile35_12p5Hz_0p04deg | 12.5 Hz | 0.04° |
| Profile61_25Hz_0p08deg | 25 Hz | 0.08° |
| Profile62_25Hz_0p12deg | 25 Hz | 0.12° |
| Profile64_25Hz_0p2deg | 25 Hz | 0.2° |
| Profile65_25Hz_0p24deg | 25 Hz | 0.24° |
| Profile71_25Hz_0p04deg | 25 Hz | 0.04° |
| Profile91_25Hz_0p48deg | 25 Hz | 0.48° |
| Profile92_25Hz_0p24deg | 25 Hz | 0.24° |
| Profile93_25Hz_0p16deg | 25 Hz | 0.16° |
| Profile95_25Hz_0p08deg | 25 Hz | 0.08° |

**Note**

For the datasheet and full list of specifications, visit the [LRS4000 product page](https://www.sick.com/LRS4000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

microScan3

**Asset details**

**USD Path:**

```text
SICK/microScan3/SICK_microScan3.usd
```

### microScan3 (Certified)

The [SICK microScan3](https://www.sick.com/microScan3) safety laser scanner stands for the protection of very different applications: from stationary to mobile, from simple to complex and delivers high-precision measurement data.

Features and Specification

Select the `Profile` variant on the default prim using an exact value from the table below.

| Profile | Protective field range | Scan frequency |
| --- | --- | --- |
| Profile01_4p0m_33p3Hz | 4.0 m | 33.3 Hz |
| Profile02_4p0m_25p0Hz | 4.0 m | 25.0 Hz |
| Profile03_5p5m_33p3Hz | 5.5 m | 33.3 Hz |
| Profile04_5p5m_25p0Hz | 5.5 m | 25.0 Hz |
| Profile05_9p0m_25p0Hz | 9.0 m | 25.0 Hz |
| Profile06_9p0m_20p0Hz | 9.0 m | 20.0 Hz |

**Note**

For the datasheet and full list of specifications, visit the [microScan3 product page](https://www.sick.com/microScan3).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including definition and evaluation of safety fields), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

MRS1000

**Asset details**

**USD Path:**

```text
SICK/MRS1000/SICK_MRS1000.usd
```

### MRS1000 (Certified)

The [SICK MRS1000](https://www.sick.com/MRS1000) is a 3D LiDAR sensor for collision protection and assistance for all traveling objects in production facilities or reliable monitoring in traffic management and building security.

Features and Specification

Select the `Profile` variant on the default prim using an exact value from the table below.

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_12p5Hz_0p25deg | 12.5 Hz | 0.25° |
| Profile02_6p25Hz_0p125deg | 6.25 Hz | 0.125° |
| Profile03_3p125Hz_0p0625deg | 3.125 Hz | 0.0625° |

**Note** For the datasheet and full list of specifications, visit the [MRS1000 product page](https://www.sick.com/MRS1000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

multiScan100

**Asset details**

**USD Path:**

```text
SICK/multiScan100/SICK_multiScan100.usd
```

### multiScan100 (Certified)

The [SICK multiScan100](http://www.sick.com/multiScan100) is a 3D LiDAR sensor for mobile and stationary applications and reliably detects drop-off edges and obstacles ahead.

Features and Specification

Select the `Product` variant on the default prim first, using the product name above each table. Then select the exact `Profile` value from that product’s table. Only the listed combinations are supported.

### multiScan136

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_20Hz_0p125deg | 20 Hz | 0.125° |

### multiScan165

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_20Hz_0p5deg | 20 Hz | 0.5° |

### multiScan165S

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_20Hz_0p5deg | 20 Hz | 0.5° |

### multiScan166

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_20Hz_0p125deg | 20 Hz | 0.125° |

**Note**

For the datasheet and full list of specifications, visit the [multiScan100 product page](http://www.sick.com/multiScan100).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

nanoScan3

**Asset details**

**USD Path:**

```text
SICK/nanoScan3/SICK_nanoScan3.usd
```

### nanoScan3 (Certified)

The [SICK nanoScan3](https://www.sick.com/nanoScan3) is the smallest safety laser scanner, which is well suited for the protection and localization of mobile platforms.

#### Features and Specification

This sensor has an angular resolution of 0.17° and a scan frequency of 33Hz.

**Note**

For the datasheet and full list of specifications, visit the [nanoScan3 product page](https://www.sick.com/nanoScan3).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including definition and evaluation of safety fields), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

picoScan100

**Asset details**

**USD Path:**

```text
SICK/picoScan100/SICK_picoScan100.usd
```

### picoScan100 (Certified)

The [SICK picoScan100](http://www.sick.com/picoScan100) is a 2D LiDAR sensor for solving demanding industrial applications such as collision avoidance or measurement and monitoring in indoor and outdoor areas.

Features and Specification

Select the `Product` variant on the default prim first, using the product name above each table. Then select the exact `Profile` value from that product’s table. Only the listed combinations are supported.

### picoScan120

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile03_20Hz_0p1deg | 20 Hz | 0.1° |

### picoScan150Core

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile02_15Hz_0p33deg | 15 Hz | 0.33° |
| Profile05_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile11_15Hz_1p0deg | 15 Hz | 1.0° |

### picoScan150Prime

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_15Hz_0p5deg | 15 Hz | 0.5° |
| Profile02_15Hz_0p33deg | 15 Hz | 0.33° |
| Profile03_20Hz_0p1deg | 20 Hz | 0.1° |
| Profile04_20Hz_0p25deg | 20 Hz | 0.25° |
| Profile05_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile06_30Hz_0p1deg | 30 Hz | 0.1° |
| Profile07_40Hz_0p25deg | 40 Hz | 0.25° |
| Profile08_50Hz_0p25deg | 50 Hz | 0.25° |
| Profile09_15Hz_0p05deg | 15 Hz | 0.05° |
| Profile10_40Hz_0p125deg | 40 Hz | 0.125° |
| Profile11_15Hz_1p0deg | 15 Hz | 1.0° |

### picoScan150Pro

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_15Hz_0p5deg | 15 Hz | 0.5° |
| Profile02_15Hz_0p33deg | 15 Hz | 0.33° |
| Profile03_20Hz_0p1deg | 20 Hz | 0.1° |
| Profile04_20Hz_0p25deg | 20 Hz | 0.25° |
| Profile05_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile06_30Hz_0p1deg | 30 Hz | 0.1° |
| Profile07_40Hz_0p25deg | 40 Hz | 0.25° |
| Profile08_50Hz_0p25deg | 50 Hz | 0.25° |
| Profile09_15Hz_0p05deg | 15 Hz | 0.05° |
| Profile10_40Hz_0p125deg | 40 Hz | 0.125° |
| Profile11_15Hz_1p0deg | 15 Hz | 1.0° |

**Note**

For the datasheet and full list of specifications, visit the [picoScan100 product page](http://www.sick.com/picoScan100).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

## SLAMTEC

[SLAMTEC](Isaac_Sim_Assets.md)

RPLIDAR S2E

**Asset details**

**USD Path:**

```text
Slamtec/RPLIDAR_S2E/Slamtec_RPLIDAR_S2E.usd
```

[SLAMTEC RPLIDAR S2E](https://bucket-download.slamtec.com/021de8dba525bdc9f961ddf9a5615e4d53946edd/SLAMTEC_rplidar_datasheet_S2E_v1.10_en.pdf) is a low cost 360 degrees 2D laser scanner Lidar from SLAMTEC.

Features and Specification

|  |  |
| --- | --- |
| name | RPLIDAR S2E |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 32000 |
| numberOfEmitters | 1 |
| nearRangeM | 0.05 |
| farRangeM | 30.0 |
| rangeResolutionM | 0.013 |
| rangeAccuracyM | 0.03 |
| minDistBetweenEchos | 0.05 |
| minReflectance | 0.1 |
| minReflectanceRange | 10.0 |
| wavelengthNm | 905.0 |
| pulseTimeNs | 5 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.0 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.0 |
| maxReturns | 1 |

**Note**

For the datasheet and full list of specifications, visit the [RPLIDAR S2 downloads](https://www.slamtec.com/en/support#download-rplidar-s2).

## ZVISION

[ZVISION](Isaac_Sim_Assets.md)

ML-30s+ (Certified)

**Asset details**

**USD Path:**

```text
ZVISION/ZVISION_ML30S.usda
```

[ZVISION ML-30s+](http://zvision.xyz/en/h-col-262.html) is a short range automotive grade solid state Lidar. Note there is no mesh for this lidar, so when it is created via the UI, only a prim will appear in the Stage window.

Features and Specification

| name | ML-30s+ |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 10 |
| numberOfEmitters | 51200 |
| numberOfChannels | 51200 |
| nearRangeM | 0.2 |
| farRangeM | 45.0 |
| effectiveApertureSize | 0.01 |
| focusDistM | 0.12 |
| rangeResolutionM | 0.03 |
| rangeAccuracyM | 0.03 |
| minDistBetweenEchos | 0.2 |
| minReflectance | 0.1 |
| minReflectanceRange | 270.0 |
| wavelengthNm | 905.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.025 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.025 |
| maxReturns | 2 |

To create the sensor from the menu: *Create>Sensors>RTX Lidar>ZVISION>ML30S+*

**Note**

For the datasheet and full list of specifications, visit the [ML-30s+ product page.](http://zvision.xyz/en/h-col-262.html)

ML-Xs (Certified)

**Asset details**

**USD Path:**

```text
ZVISION/ZVISION_MLXS.usda
```

[ZVISION ML-Xs](http://zvision.xyz/en/h-col-279.html) is a long range automotive high performance grade solid state Lidar. Note there is no mesh for this lidar, so when it is created via the UI, only a prim will appear in the Stage window.

Features and Specification

| name | ML-Xs |
| --- | --- |
| type | lidar |
| scanRateBaseHz | 10.0 |
| reportRateBaseHz | 10 |
| numberOfEmitters | 108000 |
| numberOfChannels | 108000 |
| nearRangeM | 0.5 |
| farRangeM | 250 |
| effectiveApertureSize | 0.01 |
| focusDistM | 0.12 |
| rangeResolutionM | 0.03 |
| rangeAccuracyM | 0.05 |
| minReflectance | 0.1 |
| minReflectanceRange | 270.0 |
| wavelengthNm | 1550.0 |
| pulseTimeNs | 6 |
| azimuthErrorMean | 0.0 |
| azimuthErrorStd | 0.025 |
| elevationErrorMean | 0.0 |
| elevationErrorStd | 0.025 |
| maxReturns | 2 |

To create the Lidar prim: *Create>Sensors>RTX Lidar>ZVISION>MLXS*

**Note**

For the datasheet and full list of specifications, visit the [ML-Xs product page.](http://zvision.xyz/en/h-col-279.html)

---

<!-- page: assets/usd_assets_radar_sensors | RTX Radar Sensors -->

# RTX Radar Sensors

Browse millimeter-wave radar digital twins and their modeled hardware characteristics.

**Warning**

**Motion BVH Must Be Enabled for RTX Radar**

RTX Radar requires Motion BVH to be enabled for the Doppler effect—and therefore RTX Radar entirely—to be modeled correctly. **Without Motion BVH enabled, Isaac Sim will not create RTX Radar assets.**

Motion BVH is disabled by default in Isaac Sim for performance reasons. You must explicitly enable it before using RTX Radar.

**To enable Motion BVH**, add the following command line arguments when launching Isaac Sim:

```bash
--/renderer/raytracingMotion/enabled=true \
--/renderer/raytracingMotion/enableHydraEngineMasking=true \
--/renderer/raytracingMotion/enabledForHydraEngines='0,1,2,3,4'
```

Or in standalone Python, pass `enable_motion_bvh=True` to the `SimulationApp` constructor.

Refer to [How to Enable Motion BVH](Sensors.md) for complete instructions.

Find these digital twins in the Content Browser under `Isaac Sim/Sensors`, organized into manufacturer subfolders.

**Overview**

**Camera**

**Depth**

**RTX Lidar**

**RTX Radar**

**Tactile**

**IMU**

1asset

Texas Instruments

1 asset

IWRL6432AOP millimeter-wave radar digital twin.

[Texas Instruments, 1 asset, IWRL6432AOP millimeter-wave radar digital twin.](Isaac_Sim_Assets.md)

## Texas Instruments

[Texas Instruments](Isaac_Sim_Assets.md)

IWRL6432AOP

**Asset details**

**USD Path:**

```text
TexasInstruments/IWRL6432AOP/IWRL6432AOP.usd
```

### IWRL6432AOP

[Texas Instruments IWRL6432AOP](https://www.ti.com/product/IWRL6432AOP) is a single-chip, low-power industrial mmWave radar sensor operating in the 57 GHz to 63.5 GHz band with an integrated Antenna-On-Package (AOP). Built on TI’s 45nm RF CMOS process, the device combines an FMCW transceiver, ARM Cortex-M4F application processor, hardware accelerator, and on-package antennas into an extremely compact form factor. It is designed for applications such as building and factory automation, commercial and residential security, presence and motion detection, and gesture recognition for human-machine interfaces.

Features and Specification

| Parameter | Value |
| --- | --- |
| Frequency Range | 57 – 63.5 GHz |
| Bandwidth | 6.5 GHz (continuous) |
| Number of TX Channels | 2 (integrated AOP) |
| Number of RX Channels | 3 (integrated AOP) |
| TX Output Power | 11 dBm |
| Maximum Range | ~20 m (typical) |
| ADC Sampling Rate | 12,500 ksps |
| IF Bandwidth | 5 MHz (real-only Rx) |
| Application Processor | ARM Cortex-M4F @ 160 MHz |
| Hardware Accelerator | TI Radar HWA 1.2 (FFT, CFAR, log magnitude) @ 80 MHz |
| On-Chip RAM | 1 MB |
| Host Interfaces | UART, CAN-FD, SPI |
| Additional Interfaces | QSPI, I2C, JTAG, GPIO, PWM |
| Supply Voltage (IO) | 1.8 V or 3.3 V |
| Operating Temperature | –40°C to 105°C |
| Package | 101-ball FCCSP (AMY), 10.9 mm × 6.7 mm, 0.5 mm pitch |
| Edge AI Support | Edge AI Studio enabled |

**Key Features**

- **Antenna-On-Package (AOP):** Integrates 2 TX and 3 RX antennas directly on-package, significantly simplifying PCB design and reducing BOM cost.
- **Ultra-accurate chirp engine:** Fractional-N PLL-based FMCW chirp generation for precise ranging.
- **Multiple low-power modes:** Idle mode, sleep mode, and deep sleep mode with clock gating and selective IP power-down; application image and RF profiles can be retained across low-power transitions.
- **Power flexibility:** Supports BOM-Optimized and Power-Optimized power rail configurations; compatible with the TPS628502-Q1 power supply solution.
- **Built-in self-calibration:** On-chip calibration system with ROM-based firmware requires no external calibration hardware.
- **Edge AI ready:** Supported by TI Edge AI Studio for on-device model training and deployment (surface classification, point cloud classification, and more).
- **Radar Data Interface (RDIF):** Enables raw ADC sample capture for external signal processing development.

**Note**

For the datasheet and full list of specifications, visit the [IWRL6432AOP product page.](https://www.ti.com/product/IWRL6432AOP)

---

<!-- page: assets/usd_assets_tactile_sensors | Tactile Sensors -->

# Tactile Sensors

Browse tactile sensing models for contact-rich manipulation workflows.

Find these digital twins in the Content Browser under `Isaac Sim/Sensors`, organized into manufacturer subfolders.

**Overview**

**Camera**

**Depth**

**RTX Lidar**

**RTX Radar**

**Tactile**

**IMU**

1asset

Synaptics

1 asset

Capacitive tactile module with a 52-taxel normal-force array.

[Synaptics, 1 asset, Capacitive tactile module with a 52-taxel normal-force array.](Isaac_Sim_Assets.md)

1asset

Tashan Technology

1 asset

Universal tactile sensing for contact-rich manipulation.

[Tashan Technology, 1 asset, Universal tactile sensing for contact-rich manipulation.](Isaac_Sim_Assets.md)

## Synaptics

[Synaptics](Isaac_Sim_Assets.md)

Capacitive Tactile Sensor CTS0.0

**Asset details**

**USD Path:**

```text
Synaptics/CTS/cts0.0.usd
```

### Capacitive Tactile Sensor (CTS) Module v1.0

Synaptics provides an Isaac Sim model and extension for simulating their Capacitive Tactile Sensor (CTS) modules. These modules provide a high-performance tactile solution for robotics applications, powered by the [Synaptics SN6012T capacitive sensing controller](https://www.synaptics.com/products/touch-controllers).

For usage in Isaac Sim, please follow the instructions in the [Synaptics Tactile Simulation Platform repository](https://github.com/synaptics-public/synaptics-tactile-newton).

Features and Specification

| Parameter | Value |
| --- | --- |
| Taxels | 52, on a five-row square grid with chamfered corners |
| Sensing Area | 29.5 mm × 12.9 mm |
| Module Dimensions | 31 mm × 16 mm × 4 mm |
| Output Channels | Per-taxel normal force, and the net force vector on the sensing surface |
| Physics APIs | `PhysicsCollisionAPI` on each force area, no `RigidBodyAPI` |

**Usage Notes**

- Mount the sensor as a static fixture and press a dynamic object into it. The asset carries colliders without a rigid body.
- Rotate the asset 90 degrees about X on a Z-up stage. The sensing face points along +Y in the asset’s local frame.
- Lower the viewport camera near clip below its 1 cm default before you frame the module, which is only 4 mm thick.
- Keep presses inside the taxel array. A wider indenter rests on the module base, which is coplanar with the force areas and carries the load instead of the taxels.

## Tashan Technology

[Tashan Technology](Isaac_Sim_Assets.md)

Universal Tactile Sensor TS-F-A (Certified)

**Asset details**

**USD Path:**

```text
Tashan/TS-F-A/TS-F-A.usd
```

[Tashan Technology Universal Tactile Sensor TS-F-A](https://github.com/TashanTec/Tashan-Isaac-Sim) is a tactile simulation model based on real products to advance research and innovation in robotic tactile perception technology and promote the development of embodied intelligent robots.

Features and Specification

**Outputs 11 dimensional feature channels:**

- Proximity sensing [1]
- Tactile sensing [2-4]: Normal force, tangential force, tangential force direction
- Raw capacitance values [5-11]: 7-channel raw capacitance data

**Note**

For usage in Isaac Sim, visit the [Tashan Technology Tactile Simulation Platform User Manual.](https://github.com/TashanTec/Tashan-Isaac-Sim)

---

<!-- page: assets/usd_assets_imu_sensors | IMU Sensors -->

# IMU Sensors

Browse inertial measurement unit models and their simulated sensor configurations.

IMU hardware models are delivered as USD assets or through manufacturer integrations, and can be attached to simulation assets independently of their physical meshes.

Find the USD-based digital twins in the Content Browser under `Isaac Sim/Sensors`, organized into Find the USD-based digital twins in the Content Browser under `Isaac Sim/Sensors`, organized into manufacturer subfolders.

**Overview**

**Camera**

**Depth**

**RTX Lidar**

**RTX Radar**

**Tactile**

**IMU**

2assets

STMicroelectronics

2 assets

MEMS-based IMU models, available as a USD asset or through the STMicroelectronics extension.

[STMicroelectronics, 2 assets, MEMS-based IMU models, available as a USD asset or through the STMicroelectronics extension.](Isaac_Sim_Assets.md)

## STMicroelectronics

[STMicroelectronics](Isaac_Sim_Assets.md)

STMicroelectronics provides an Isaac Sim extension for simulating their MEMS-based IMU sensors, including updated CAD geometry for the models below. The doc link is available [here](https://github.com/STMicroelectronics/st-mems-isaac-sim2real).

The ASM330LHH is also available as a native USD asset in Isaac Sim, at the USD path listed on its card. For the LSM6DSV, follow the instructions in the extension link above to install the extension and create the sensor.

ASM330LHH

Automotive 6-axis IMU with a 3D accelerometer and 3D gyroscope.

**Asset details**

**USD Path:**

```text
STMicroelectronics/ASM330LHH.usd
```

[STMicroelectronics ASM330LHH](https://www.st.com/resource/en/datasheet/asm330lhh.pdf) is an automotive 6-axis inertial module with a 3D accelerometer and a 3D gyroscope.

**Note**

Datasheet is available for download [here](https://www.st.com/resource/en/datasheet/asm330lhh.pdf)

LSM6DSV

6-axis IMU with a 3-axis digital accelerometer and gyroscope.

**Asset details**

**Delivery:** STMicroelectronics sensor extension

[STMicroelectronics LSM6DSV](https://www.st.com/resource/en/datasheet/lsm6dsv.pdf) is a 6-axis inertial module with a 3-axis digital accelerometer and a 3-axis digital gyroscope.

**Note**

Datasheet is available for download [here](https://www.st.com/resource/en/datasheet/lsm6dsv.pdf)

---

<!-- page: assets/usd_assets_props | Prop Assets -->

# Prop Assets

Populate robotics scenes with character assets and configurable visual markers.

Character paths on this page are relative to the `Isaac Sim` folder in the Content Browser.

4assets

Characters

4 assets

Rigged people for populated indoor and industrial scenes.

[Characters, 4 assets, Rigged people for populated indoor and industrial scenes.](Isaac_Sim_Assets.md)

1asset

Visual Markers

1 asset

Configurable materials for perception and tracking workflows.

[Visual Markers, 1 asset, Configurable materials for perception and tracking workflows.](Isaac_Sim_Assets.md)

## Characters

[Characters](Isaac_Sim_Assets.md)

Male Police Officer

Police uniform with a retargeted skeleton.

**Asset details**

**USD Path:**

```text
People/Characters/original_male_adult_police_04/male_adult_police_04.usd
```

Male Doctor

Medical uniform with a retargeted skeleton.

**Asset details**

**USD Path:**

```text
People/Characters/original_male_adult_medical_01/male_adult_medical_01.usd
```

Female Police Officer

Police uniform with a retargeted skeleton.

**Asset details**

**USD Path:**

```text
People/Characters/female_adult_police_02/female_adult_police_02.usd
```

Male Construction Worker

Construction uniform with a retargeted skeleton.

**Asset details**

**USD Path:**

```text
People/Characters/original_male_adult_construction_03/male_adult_construction_03.usd
```

[Customize character materials](Isaac_Sim_Assets.md)

## Visual Markers

[Visual Markers](Isaac_Sim_Assets.md)

AprilTag Material

Configurable material

Select a tag from a configurable AprilTag texture mosaic.

**Asset details**

**Create menu:** **Create > April Tags**

The AprilTag MDL material selects one tag from a mosaic texture and applies it to a mesh.

Add an AprilTag marker

1. Add the material to the stage from **Create > April Tags**.
2. Create a cube from **Create > Mesh > Cube**.
3. Assign the AprilTag material to the cube.
4. Configure the material properties for your mosaic.

Material properties

| Property | What it controls |
| --- | --- |
| `Mosaic texture` | Path to the texture containing the grid of AprilTag images. |
| `Tag Size` | Width and height of each tag in pixels. |
| `Tags Per Row` | Number of tag images in each mosaic row. |
| `Spacing` | Number of padding pixels between tag images. |
| `Tag ID` | Index of the tag to display. |

**Note**

Creating the material from the UI adds only the material prim to the Stage. Assign it to a mesh before rendering.

## Customize character materials

Change clothing colors by editing the character’s material properties. This example changes the `male_adult_construction_03` safety hat:

1. Expand the character in the Stage and open its `Looks` scope, such as `/World/male_adult_construction_03/Looks`.
2. Select the target material, such as `opaque__plastic__hardhat`.
3. Change **Property > Material and Shader > Albedo > Color Tint**.

---

<!-- page: assets/usd_assets_environments | Environment Assets -->

# Environment Assets

Choose a simulation-ready scene, then copy its USD path or find it in the Content Browser.

Every USD path on this page is relative to the Isaac Sim asset root. See [Isaac Sim Assets](Isaac_Sim_Assets.md) for asset-root setup and loading guidance.

3assets

Grid Rooms

3 assets

Starter rooms with flat or curved grid boundaries.

[Grid Rooms, 3 assets, Starter rooms with flat or curved grid boundaries.](Isaac_Sim_Assets.md)

4assets

Warehouses

4 assets

Industrial layouts with shelving, obstacles, and forklifts.

[Warehouses, 4 assets, Industrial layouts with shelving, obstacles, and forklifts.](Isaac_Sim_Assets.md)

3assets

Indoor Scenes

3 assets

Furnished room, hospital, and office environments.

[Indoor Scenes, 3 assets, Furnished room, hospital, and office environments.](Isaac_Sim_Assets.md)

2assets

Specialized Scenes

2 assets

Navigation tracks and detailed digital-twin environments.

[Specialized Scenes, 2 assets, Navigation tracks and detailed digital-twin environments.](Isaac_Sim_Assets.md)

## Grid Rooms

[Grid Rooms](Isaac_Sim_Assets.md)

Flat Grid

A square grid room with a flat ground plane and light walls covered in grid textures.

**USD Path:**

```text
/Isaac/Environments/Grid/default_environment.usd
```

**Create menu:** **Create > Environments > Flat Grid**

Black Grid

A square room with a flat ground plane and dark grid-textured walls for high-contrast visualization.

**USD Path:**

```text
/Isaac/Environments/Grid/gridroom_black.usd
```

**Create menu:** **Create > Environments > Black Grid**

Curved Grid

A room with a flat ground plane and grid-textured walls with curved corners.

**USD Path:**

```text
/Isaac/Environments/Grid/gridroom_curved.usd
```

**Availability:** Find it in the Content Browser.

## Warehouses

[Warehouses](Isaac_Sim_Assets.md)

Small Warehouse

A compact warehouse with a single shelf.

**USD Path:**

```text
/Isaac/Environments/Simple_Warehouse/warehouse.usd
```

Warehouse with Forklifts

The small warehouse configuration populated with forklifts.

**USD Path:**

```text
/Isaac/Environments/Simple_Warehouse/warehouse_with_forklifts.usd
```

Multi-Shelf Warehouse

A compact warehouse layout with multiple shelves.

**USD Path:**

```text
/Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd
```

Full Warehouse

A full-sized scene with shelves, floor obstacles, and forklifts.

**USD Path:**

```text
/Isaac/Environments/Simple_Warehouse/full_warehouse.usd
```

## Indoor Scenes

[Indoor Scenes](Isaac_Sim_Assets.md)

Simple Room

A compact room furnished with a table.

**USD Path:**

```text
/Isaac/Environments/Simple_Room/simple_room.usd
```

**Create menu:** **Create > Environments > Simple Room**

Hospital

A hospital floor with multiple rooms and shared spaces.

**USD Path:**

```text
/Isaac/Environments/Hospital/hospital.usd
```

Office

A multi-room office with an open-plan floor.

**USD Path:**

```text
/Isaac/Environments/Office/office.usd
```

## Specialized Scenes

[Specialized Scenes](Isaac_Sim_Assets.md)

JetRacer Track

An outlined ground-plane track for JetRacer workflows.

**USD Path:**

```text
/Isaac/Environments/Jetracer/jetracer_track_solid.usd
```

Small Warehouse Digital Twin

A detailed small-warehouse scene for realistic simulation workflows.

**USD Path:**

```text
/Isaac/Environments/Digital_Twin_Warehouse/small_warehouse_digital_twin.usd
```

---

<!-- page: assets/usd_assets_third_party | Third-Party USD Assets -->

# Third-Party USD Assets

Extend your simulation library with compatible assets and datasets from the community.

These external catalogs and resources are maintained by their respective providers.

[Lightwheel SimReady StoreOpen-source and commercial environment and prop assets.](https://www.lightwheel.ai/asset-library)[X-Humanoid ArtVIPA large-scale dataset of articulated 3D objects and scenes.](https://huggingface.co/datasets/x-humanoid-robomind/ArtVIP)[Synthesis Asset PackAssets for synthetic data generation.](https://synthesis.extwin.com)[SpatialVerseInteriorAgent, InteriorGS, and InteriorAgent_Nav datasets for synthetic data generation.](https://huggingface.co/spatialverse)[XGRIDS Scan to SimulationConvert a 3D scan into an Isaac Sim environment.](https://developer.xgrids.com/#/document?titleId=en-1761533581983)[MolmoSpacesArticulated 3D objects and diverse indoor scenes.](https://github.com/allenai/molmospaces/tree/main/molmo_spaces_isaac)[ExtwinAssets for synthetic data generation.](https://synthesis.extwin.com)[imagine.ioA library of USD props.](https://physical.imagine.io/library/assets)

---

<!-- page: assets/usd_assets_real_to_sim_index | Real to Sim Assets -->

# Real to Sim Assets

Turn captured objects and environments into simulation-ready assets.

Choose object reconstruction for individual props, or NuRec for full scenes represented as neural volumes.

[NVIDIA 3D Object ReconstructionConvert stereo video of an object into a textured mesh with USD or USDZ export.](https://github.com/NVIDIA/3DObjectReconstruction)[NuRec AssetsBrowse neural reconstruction assets and load them in Isaac Sim.](Isaac_Sim_Assets.md)[NuRec UtilitiesRender, inspect, and validate neural reconstruction assets.](Isaac_Sim_Assets.md)

---

<!-- page: assets/usd_assets_nurec | Neural Volume Rendering -->

# Neural Volume Rendering

NuRec (Neural Reconstruction) enables scene rendering in Omniverse using neural volumes derived from real-world images. Compatible environments are published as USD stages that use OpenUSD **ParticleField** geometry (3D Gaussian splats and related radiance fields), which Omniverse RTX renders natively together with polygonal scene content. For renderer behavior, import guidance, shadows, and color handling for particle fields, see [Gaussian Splats (Particle Fields)](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html#particle-fields) in the Omniverse Materials and Rendering documentation.

For NuRec-specific data preparation, reconstruction, rendering, and integration with Omniverse applications such as Isaac Sim, see the [NVIDIA Omniverse NuRec documentation](https://docs.nvidia.com/nurec/). To train splats and export **ParticleField** USD stages for Omniverse, use the open-source [3DGruT](https://github.com/nv-tlabs/3dgrut) project.

## Identify the reconstruction representation

The NuRec utilities identify the reconstruction and rendering path from the prim types and attributes in the stage:

- A prim whose type name starts with `ParticleField` identifies particle-field geometry.
- An `OmniNuRecFieldAsset` prim, or a `Volume` prim with `omni:nurec:isNuRecVolume` set to true, identifies a NuRec volume.
- An authored `info:spg:sourceAsset` attribute identifies an SPG render path. The test fixtures include both particle-field and volume exports with SPG processing.

See [NuRec Rendering Utilities](Isaac_Sim_Assets.md) for the detection rules and the corresponding rendering setup.

## Import Gaussian splat files

Convert a 3D Gaussian Splat `.ply` file to an OpenUSD `ParticleField3DGaussianSplat` prim before loading it in Isaac Sim. Use the `py3dgsPlyToUsd.py` example script from the OpenUSD repository for standard 3D Gaussian Splatting (3DGS) files, or the [3DGruT](https://github.com/nv-tlabs/3dgrut) project for 3D Gaussian Unscented Transform (3DGUT) and other particle-field formats. Then add the USD file to a stage as a reference or payload.

The `projectionModeHint` and `sortingModeHint` attributes describe how the reconstruction was trained. Keep them consistent with the training renderer. See [Sorting mode](Isaac_Sim_Assets.md).

For conversion details, see [Importing 3D Gaussian Splats into Omniverse](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html#importing-3d-gaussian-splats-into-omniverse).

## Add meshes to a reconstruction

Gaussian particle fields provide the visual appearance of a reconstruction, but they have no collision surface. Pair them with mesh geometry for physics, and keep the two separate so you can tune each independently. Several scenes in the NuRec dataset include a reconstruction mesh for collision and an occupancy map for navigation.

1. Create a `.usd` or `.usda` root stage and reference the reconstruction `.usdz` from it instead of opening the `.usdz` as the root stage. See [Known Limitations](Isaac_Sim_Assets.md).
2. Add the collision mesh as a separate prim and apply collision to it. Use a simplified, task-specific collision mesh when the full-resolution reconstruction mesh is too expensive for PhysX.
3. Make the collision mesh invisible if it should not appear in rendered images. Visibility does not affect PhysX collision.
4. Add robots, props, and lights. Scene geometry casts shadows onto the particle field, but particle fields do not cast shadows by default. See [Shadows](Isaac_Sim_Assets.md).

The older Gaussian-to-USDZ export path uses a proxy (matte) mesh for compositing depth, shadows, and reflections. The `convert_gauss_ply_to_usdz.py` exporter accepts an optional mesh and authors a `proxy` relationship from `/World/geopoints` to `/World/mesh` for depth compositing.

**Note**

The experimental native Gaussian lidar path uses `lidarExtraSignals`. Gaussians without lidar-response data do not produce returns in that path.

## Example

The following examples show how to load a NuRec USD scene into Isaac Sim and run a simulation. Use `nurec_dd100_script_editor.py` from the [Script Editor](Development_Tools.md) or `nurec_dd100.py` as a [Standalone Application](Workflows.md). Each script iterates over the configured scenarios, opens the stage, loads the Clearpath Dingo-D (DD100) navigation asset, sets the start location and navigation target, and steps the timeline so the wheeled robot drives toward the target. Each script uses a temporary writable `.usda` wrapper to set `ROS` to `False` before adding the robot.

## Prerequisites

1. Sign in to Hugging Face and accept the access conditions of the [NVIDIA PhysicalAI-Robotics-NuRec dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec).

2. Use your system Python to install the Hugging Face command-line interface (CLI) in a virtual environment. Then authenticate. Use Windows Command Prompt for the Windows examples.

   **Linux**

   ```bash
   python3 -m venv "$HOME/.venv-nurec-hf"
   "$HOME/.venv-nurec-hf/bin/python" -m pip install -U huggingface_hub
   "$HOME/.venv-nurec-hf/bin/hf" auth login
   ```

   **Windows**

   ```bat
   py -m venv "%USERPROFILE%\.venv-nurec-hf"
   "%USERPROFILE%\.venv-nurec-hf\Scripts\python.exe" -m pip install -U huggingface_hub
   "%USERPROFILE%\.venv-nurec-hf\Scripts\hf.exe" auth login
   ```

3. Download the scenes used by the examples.

   **Linux**

   ```bash
   "$HOME/.venv-nurec-hf/bin/hf" download nvidia/PhysicalAI-Robotics-NuRec \
       hand_hold-endeavor-andoria/particle_spg-runtime.usdz \
       hand_hold-endeavor-wormhole/particle_spg-runtime.usdz \
       nova_carter-cafe/particle_spg-runtime.usdz \
       nova_carter-galileo/particle_spg-runtime.usdz \
       --repo-type dataset --revision main \
       --local-dir "$HOME/PhysicalAI-Robotics-NuRec"
   ```

   **Windows**

   ```bat
   "%USERPROFILE%\.venv-nurec-hf\Scripts\hf.exe" download nvidia/PhysicalAI-Robotics-NuRec ^
       hand_hold-endeavor-andoria/particle_spg-runtime.usdz ^
       hand_hold-endeavor-wormhole/particle_spg-runtime.usdz ^
       nova_carter-cafe/particle_spg-runtime.usdz ^
       nova_carter-galileo/particle_spg-runtime.usdz ^
       --repo-type dataset --revision main ^
       --local-dir "%USERPROFILE%\PhysicalAI-Robotics-NuRec"
   ```

4. Set `USER_PATH` in the script you plan to run to the absolute path of the downloaded dataset. For example, use `"/home/user/PhysicalAI-Robotics-NuRec"` on Linux or `"C:/Users/user/PhysicalAI-Robotics-NuRec"` on Windows. Replace the example home directory with your own.

Use the `main` dataset revision with this release. The `v0.0` and `v0.1` revisions target Isaac Sim 5.1. Each scene folder provides one or more of the following assets:

| Asset | Content | Launch Settings |
| --- | --- | --- |
| `particle_spg-runtime.usdz` | Particle field with Physically-Plausible Image Signal Processing (PPISP) applied at runtime through a Sensor Processing Graph (SPG). | SPG settings shown below. |
| `volume.usdz` | Neural volume with PPISP applied at runtime through SPG. | SPG settings shown below. |
| `particle_sh_optimized.usdz` | Particle field with PPISP color correction baked into its spherical-harmonic (SH) coefficients. | None required. |

Monocular and XGRIDS scenes also load without additional launch settings. Download the complete XGRIDS and Zurich scene folders so that their referenced files resolve.

The examples load `particle_spg-runtime.usdz` assets. Run the commands from the Isaac Sim installation directory. Use Windows Command Prompt for the Windows examples. For the Script Editor example, launch Isaac Sim with the following SPG settings. `--enable omni.kit.render.outputs` adds the viewport menu used in [Use sensors with NuRec](Isaac_Sim_Assets.md):

**Linux**

```bash
./isaac-sim.sh \
    --/renderer/multiGpu/enabled=false \
    --/rtx/spg/enabled=true \
    --/omni/rtx/nre/compositing/disableNuRecPostProcessings=true \
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false \
    --enable omni.rtx.spg \
    --enable omni.kit.render.outputs
```

**Windows**

```bat
.\isaac-sim.bat ^
    --/renderer/multiGpu/enabled=false ^
    --/rtx/spg/enabled=true ^
    --/omni/rtx/nre/compositing/disableNuRecPostProcessings=true ^
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false ^
    --enable omni.rtx.spg ^
    --enable omni.kit.render.outputs
```

Alternatively, pass the settings when you run the standalone example. Replace the example script path with the path where you saved `nurec_dd100.py`.

**Linux**

```bash
./python.sh path/to/nurec_dd100.py \
    --/renderer/multiGpu/enabled=false \
    --/rtx/spg/enabled=true \
    --/omni/rtx/nre/compositing/disableNuRecPostProcessings=true \
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false \
    --enable omni.rtx.spg \
    --enable omni.kit.render.outputs
```

**Windows**

```bat
.\python.bat "C:\path\to\nurec_dd100.py" ^
    --/renderer/multiGpu/enabled=false ^
    --/rtx/spg/enabled=true ^
    --/omni/rtx/nre/compositing/disableNuRecPostProcessings=true ^
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false ^
    --enable omni.rtx.spg ^
    --enable omni.kit.render.outputs
```

The settings have the following purpose:

| Setting | Purpose |
| --- | --- |
| `--/renderer/multiGpu/enabled=false` | NuRec rendering requires a single GPU. This setting has no effect on single-GPU systems. |
| `--enable omni.rtx.spg` and `--/rtx/spg/enabled=true` | Load and enable the SPG framework that runs PPISP. The Isaac Sim apps enable both by default, so these settings are required only for other Kit apps. |
| `--/omni/rtx/nre/compositing/disableNuRecPostProcessings=true` | Prevents the engine’s NuRec post-processing from running on top of PPISP. The renderer reads this setting only at the first render update, so set it at launch. |
| `--/rtx/rtpt/gaussian/skipTonemapping/enabled=false` | Tonemaps the particle fields in the SPG graph. See [Color handling](Isaac_Sim_Assets.md). |
| `--enable omni.kit.render.outputs` | Adds the **Products** viewport menu used in [Use sensors with NuRec](Isaac_Sim_Assets.md). Optional. |

For how the NuRec utilities apply these settings, see [NuRec utilities](Isaac_Sim_Assets.md).

**Script Editor**

**Script Editor**

```python
import asyncio
import os
import tempfile

import isaacsim.core.experimental.utils.app as app_utils
import omni.timeline
from isaacsim.core.experimental.prims import XformPrim
from isaacsim.core.experimental.utils.prim import get_prim_at_path
from isaacsim.core.experimental.utils.stage import add_reference_to_stage, open_stage_async
from isaacsim.storage.native import get_assets_root_path_async
from pxr import PhysxSchema, Usd, UsdPhysics

# User path of the HF NuRec dataset
USER_PATH = "/home/user/PhysicalAI-Robotics-NuRec"

# Paths for loading and placing the Clearpath Dingo-D (DD100) navigation asset and its target.
DD100_NAV_URL = "/Isaac/Samples/Replicator/OmniGraph/dd100_nav_only.usda"
DD100_NAV_USD_PATH = "/World/DD100Nav"
DD100_NAV_TARGET_PATH = f"{DD100_NAV_USD_PATH}/targetXform"
# Scenarios for testing navigation in the environments
EXAMPLE_CONFIGS = [
    {
        "name": "Andoria",
        "stage_url": f"{USER_PATH}/hand_hold-endeavor-andoria/particle_spg-runtime.usdz",
        "nav_start_loc": (0.0, 0.5, 0.0),
        "nav_relative_target_loc": (0.0, 6.0, 0.0),
        "num_simulation_steps": 500,
    },
    {
        "name": "Wormhole",
        "stage_url": f"{USER_PATH}/hand_hold-endeavor-wormhole/particle_spg-runtime.usdz",
        "nav_start_loc": (5, 0, 0),
        "nav_relative_target_loc": (0, -4, 0),
        "num_simulation_steps": 500,
    },
    {
        "name": "Cafe",
        "stage_url": f"{USER_PATH}/nova_carter-cafe/particle_spg-runtime.usdz",
        "nav_start_loc": (0, 0, 0),
        "nav_relative_target_loc": (-3, -1.5, 0),
        "num_simulation_steps": 500,
    },
    {
        "name": "Galileo",
        "stage_url": f"{USER_PATH}/nova_carter-galileo/particle_spg-runtime.usdz",
        "nav_start_loc": (-2.5, 2.5, 0),
        "nav_relative_target_loc": (4, 0, 0),
        "num_simulation_steps": 500,
    },
]


async def run_example_async(example_config: dict, wrapper_dir: str) -> None:
    example_name = example_config.get("name")
    print(f"Running example: '{example_name}'")

    # Open the stage
    stage_url = example_config.get("stage_url")
    if not stage_url:
        print(f"Stage URL not provided, exiting")
        return
    if not os.path.exists(stage_url):
        print(f"Stage URL does not exist: '{stage_url}', exiting")
        return

    # Use a writable USD root; a USDZ root cannot compose the robot reference.
    wrapper_path = os.path.join(wrapper_dir, f"{example_name}.usda")
    wrapper = Usd.Stage.CreateNew(wrapper_path)
    source_stage = Usd.Stage.Open(stage_url, load=Usd.Stage.LoadNone)
    for key, value in source_stage.GetPseudoRoot().GetAllAuthoredMetadata().items():
        wrapper.SetMetadata(key, value)
    wrapper.GetRootLayer().subLayerPaths = [os.path.abspath(stage_url)]
    wrapper.GetRootLayer().expressionVariables = {**wrapper.GetRootLayer().expressionVariables, "ROS": False}
    wrapper.GetRootLayer().Save()
    del wrapper, source_stage
    print(f"Opening stage: '{wrapper_path}'")
    stage_opened, stage = await open_stage_async(wrapper_path)
    if not stage_opened or stage is None:
        print(f"Failed to open stage: '{stage_url}', exiting")
        return

    # Make sure the physics scene is set to synchronous for the navigation to work
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            physx_scene = PhysxSchema.PhysxSceneAPI.Apply(prim)
            physx_scene.GetUpdateTypeAttr().Set("Synchronous")
            physx_scene.CreateEnableGPUDynamicsAttr(False)
            physx_scene.CreateBroadphaseTypeAttr("MBP")
            break

    # Load the DD100 navigation asset
    assets_root_path = await get_assets_root_path_async()
    dd100_nav_path = assets_root_path + DD100_NAV_URL
    print(f"Loading DD100 asset: '{dd100_nav_path}'")
    dd100_nav_prim = add_reference_to_stage(usd_path=dd100_nav_path, path=DD100_NAV_USD_PATH)

    # Set the DD100 navigation start location
    nav_start_loc = example_config.get("nav_start_loc")
    if not nav_start_loc:
        print(f"Navigation start location not provided, exiting")
        return
    print(f"Setting DD100 navigation start location to: {nav_start_loc}")
    XformPrim(str(dd100_nav_prim.GetPath()), reset_xform_op_properties=True).set_local_poses(
        translations=[nav_start_loc]
    )

    # Set the DD100 navigation target prim location
    nav_relative_target_loc = example_config.get("nav_relative_target_loc")
    if not nav_relative_target_loc:
        print(f"Navigation relative target location not provided, exiting")
        return
    print(f"Setting DD100 navigation target location to: {nav_relative_target_loc}")
    dd100_navigation_target_prim = get_prim_at_path(DD100_NAV_TARGET_PATH)
    if not dd100_navigation_target_prim.IsValid():
        print(f"DD100 navigation target prim not found at path: '{DD100_NAV_TARGET_PATH}', exiting")
        return
    XformPrim(DD100_NAV_TARGET_PATH, reset_xform_op_properties=True).set_local_poses(
        translations=[nav_relative_target_loc]
    )

    # Run the simulation for the given number of steps
    num_simulation_steps = example_config.get("num_simulation_steps")
    if not num_simulation_steps:
        print(f"Number of simulation steps not provided, exiting")
        return
    print(f"Running {num_simulation_steps} simulation steps")
    timeline = omni.timeline.get_timeline_interface()
    app_utils.play()
    for i in range(num_simulation_steps):
        if i % 10 == 0:
            print(f"Step {i}, time: {timeline.get_current_time():.4f}")
        await app_utils.update_app_async()

    print(f"Simulation complete, stopping timeline")
    app_utils.stop()


async def run_examples_async():
    with tempfile.TemporaryDirectory(prefix="dd100_nurec_") as wrapper_dir:
        for example_config in EXAMPLE_CONFIGS:
            await run_example_async(example_config, wrapper_dir)


asyncio.ensure_future(run_examples_async())
```

**Standalone Application**

**Standalone Application**

```python
import os
import tempfile

from isaacsim import SimulationApp

simulation_app = SimulationApp(launch_config={"headless": False})

import isaacsim.core.experimental.utils.app as app_utils
import omni.timeline
from isaacsim.core.experimental.prims import XformPrim
from isaacsim.core.experimental.utils.prim import get_prim_at_path
from isaacsim.core.experimental.utils.stage import add_reference_to_stage, open_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import PhysxSchema, Usd, UsdPhysics

# User path of the HF NuRec dataset
USER_PATH = "/home/user/PhysicalAI-Robotics-NuRec"

# Paths for loading and placing the Clearpath Dingo-D (DD100) navigation asset and its target.
DD100_NAV_URL = "/Isaac/Samples/Replicator/OmniGraph/dd100_nav_only.usda"
DD100_NAV_USD_PATH = "/World/DD100Nav"
DD100_NAV_TARGET_PATH = f"{DD100_NAV_USD_PATH}/targetXform"
# Scenarios for testing navigation in the environments
EXAMPLE_CONFIGS = [
    {
        "name": "Andoria",
        "stage_url": f"{USER_PATH}/hand_hold-endeavor-andoria/particle_spg-runtime.usdz",
        "nav_start_loc": (0.0, 0.5, 0.0),
        "nav_relative_target_loc": (0.0, 6.0, 0.0),
        "num_simulation_steps": 500,
    },
    {
        "name": "Wormhole",
        "stage_url": f"{USER_PATH}/hand_hold-endeavor-wormhole/particle_spg-runtime.usdz",
        "nav_start_loc": (5, 0, 0),
        "nav_relative_target_loc": (0, -4, 0),
        "num_simulation_steps": 500,
    },
    {
        "name": "Cafe",
        "stage_url": f"{USER_PATH}/nova_carter-cafe/particle_spg-runtime.usdz",
        "nav_start_loc": (0, 0, 0),
        "nav_relative_target_loc": (-3, -1.5, 0),
        "num_simulation_steps": 500,
    },
    {
        "name": "Galileo",
        "stage_url": f"{USER_PATH}/nova_carter-galileo/particle_spg-runtime.usdz",
        "nav_start_loc": (-2.5, 2.5, 0),
        "nav_relative_target_loc": (4, 0, 0),
        "num_simulation_steps": 500,
    },
]


def run_example(example_config: dict, wrapper_dir: str) -> None:
    example_name = example_config.get("name")
    print(f"Running example: '{example_name}'")

    # Open the stage
    stage_url = example_config.get("stage_url")
    if not stage_url:
        print("Stage URL not provided, exiting")
        return
    if not os.path.exists(stage_url):
        print(f"Stage URL does not exist: '{stage_url}', exiting")
        return

    # Use a writable USD root; a USDZ root cannot compose the robot reference.
    wrapper_path = os.path.join(wrapper_dir, f"{example_name}.usda")
    wrapper = Usd.Stage.CreateNew(wrapper_path)
    source_stage = Usd.Stage.Open(stage_url, load=Usd.Stage.LoadNone)
    for key, value in source_stage.GetPseudoRoot().GetAllAuthoredMetadata().items():
        wrapper.SetMetadata(key, value)
    wrapper.GetRootLayer().subLayerPaths = [os.path.abspath(stage_url)]
    wrapper.GetRootLayer().expressionVariables = {**wrapper.GetRootLayer().expressionVariables, "ROS": False}
    wrapper.GetRootLayer().Save()
    del wrapper, source_stage
    print(f"Opening stage: '{wrapper_path}'")
    stage_opened, stage = open_stage(wrapper_path)
    if not stage_opened or stage is None:
        print(f"Failed to open stage: '{stage_url}', exiting")
        return

    # Make sure the physics scene is set to synchronous for the navigation to work
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            physx_scene = PhysxSchema.PhysxSceneAPI.Apply(prim)
            physx_scene.GetUpdateTypeAttr().Set("Synchronous")
            physx_scene.CreateEnableGPUDynamicsAttr(False)
            physx_scene.CreateBroadphaseTypeAttr("MBP")
            break

    # Load the DD100 navigation asset
    assets_root_path = get_assets_root_path()
    dd100_nav_path = assets_root_path + DD100_NAV_URL
    print(f"Loading DD100 asset: '{dd100_nav_path}'")
    dd100_nav_prim = add_reference_to_stage(usd_path=dd100_nav_path, path=DD100_NAV_USD_PATH)

    # Set the DD100 navigation start location
    nav_start_loc = example_config.get("nav_start_loc")
    if not nav_start_loc:
        print(f"Navigation start location not provided, exiting")
        return
    print(f"Setting DD100 navigation start location to: {nav_start_loc}")
    XformPrim(str(dd100_nav_prim.GetPath()), reset_xform_op_properties=True).set_local_poses(
        translations=[nav_start_loc]
    )

    # Set the DD100 navigation target prim location
    nav_relative_target_loc = example_config.get("nav_relative_target_loc")
    if not nav_relative_target_loc:
        print(f"Navigation relative target location not provided, exiting")
        return
    print(f"Setting DD100 navigation target location to: {nav_relative_target_loc}")
    dd100_navigation_target_prim = get_prim_at_path(DD100_NAV_TARGET_PATH)
    if not dd100_navigation_target_prim.IsValid():
        print(f"DD100 navigation target prim not found at path: '{DD100_NAV_TARGET_PATH}', exiting")
        return
    XformPrim(DD100_NAV_TARGET_PATH, reset_xform_op_properties=True).set_local_poses(
        translations=[nav_relative_target_loc]
    )

    # Run the simulation for the given number of steps
    num_simulation_steps = example_config.get("num_simulation_steps")
    if not num_simulation_steps:
        print(f"Number of simulation steps not provided, exiting")
        return
    print(f"Running {num_simulation_steps} simulation steps")
    timeline = omni.timeline.get_timeline_interface()
    app_utils.play()
    for i in range(num_simulation_steps):
        if i % 10 == 0:
            print(f"Step {i}, time: {timeline.get_current_time():.4f}")
        app_utils.update_app()

    print(f"Simulation complete, stopping timeline")
    app_utils.stop()


def run_examples():
    with tempfile.TemporaryDirectory(prefix="dd100_nurec_") as wrapper_dir:
        for example_config in EXAMPLE_CONFIGS:
            run_example(example_config, wrapper_dir)


run_examples()

simulation_app.close()
```

## Use sensors with NuRec

PPISP runs in the SPG of the asset’s authored sensor render products under `/Render`. The viewport renders through its own render product, so a `particle_spg-runtime.usdz` or `volume.usdz` scene can look washed out or black in the viewport even though its sensor render products produce PPISP output.

To view the PPISP output in the viewport, use the **Render Outputs** extension (`omni.kit.render.outputs`):

1. Launch Isaac Sim with the SPG settings from [Prerequisites](Isaac_Sim_Assets.md), including `--enable omni.kit.render.outputs`. Alternatively, enable **Render Outputs** in **Window > Extensions**.

2. Open the NuRec stage.

3. In the viewport camera menu, select **Products >** *render product* **> LdrColor**.

   **The **Products** submenu of a NuRec asset, with `LdrColor` of `/Render/back_stereo_camera_left__rectest3` displayed.**

4. To return to the viewport camera, select **Products > Return to camera view**.

The extension renders through a hidden copy of the selected render product, so it does not modify the authored render products. If `omni.rtx.spg` is not enabled, the extension shows a dialog instead of displaying the output. Allow approximately five seconds for the viewport image to converge. See [View a render product’s outputs in the viewport](Sensors.md) for supported display formats and limitations.

**Note**

Select **Products > Return to camera view** before you save the stage. Otherwise, the hidden render product can be saved into the stage’s root layer. See [Known Issues](Release_Notes.md).

To select an output from a script, call `set_render_output`. `clear_render_output` returns the viewport to camera view, and `get_render_output_status` reports why an output does not display as authored:

```python
from omni.kit.render.outputs import get_render_output_status, set_render_output
from omni.kit.viewport.utility import get_active_viewport

viewport = get_active_viewport()
set_render_output(
    viewport,
    "/Render/front_stereo_camera_left__rectest3",
    "/Render/front_stereo_camera_left__rectest3/LdrColor",
)
print(get_render_output_status(viewport))
```

Other viewport cameras, such as **Perspective**, render without PPISP and still look washed out. To navigate freely with the default perspective camera while keeping PPISP, duplicate the authored render product, retarget the copy to `/OmniverseKit_Persp`, and copy the source camera’s PPISP and exposure attributes to that camera. The dataset card provides a Script Editor script for this workflow in [PPISP assets](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec#ppisp-assets).

For detailed NuRec rendering settings and validation workflows, see [NuRec utilities](Isaac_Sim_Assets.md).

## Tune particle-field rendering

The following controls change how RTX renders `ParticleField3DGaussianSplat` prims. For background on particle-field rendering in RTX, see [Gaussian Splats (Particle Fields)](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html#particle-fields).

### Particle-field material

A particle field without a bound material uses the built-in `ParticleFieldEmissive` Material Definition Language (MDL) material. To change its parameters, bind an explicit material instance to the field and edit `inputs:<parameter>` on its shader. Every field bound to the same instance shares its values, so bind separate instances to adjust fields independently.

| Parameter | Default | Effect |
| --- | --- | --- |
| `emission_intensity` | `1.0` | Scales the brightness of the splats. Values below `1.0` dim them, and values above `1.0` brighten them. Scene light intensity does not change splat brightness. |
| `axis_flip` | `axis_flip_none` | Flips the view-direction axes used to evaluate the SH coefficients. It does not move or mirror the geometry. |
| `apply_srgb_linear` | `true` | Converts the SH color from sRGB to linear. |
| `gamma_value` | `2.4` | Sets the exponent of the sRGB-to-linear conversion. Applies only when `apply_srgb_linear` is `true`. |
| `apply_inverse_tonemap` | `true` | Divides the color by the luminance of the scene exposure to compensate for camera exposure. This is independent of the `/rtx/rtpt/gaussian/skipTonemapping/enabled` renderer setting. |

For an example that creates and binds a material instance, see [Adjusting Particle Field Brightness](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html#adjusting-particle-field-brightness).

### Color handling

RTX treats particle-field radiance as display-referred sRGB and skips the tonemapping pipeline for particle fields, so they render as-is to match other Gaussian splat viewers. Set `/rtx/rtpt/gaussian/skipTonemapping/enabled=false` to tonemap particle fields with the rest of the scene. The SPG launch settings set this value so that splat color follows the viewport tonemapping path in the SPG graph.

### Shadows

Particle fields receive shadows from other scene geometry. Because particle fields have no well-defined surface, received shadows can look soft or blob-shaped.

By default, particle fields do not cast shadows onto other objects or themselves, because Gaussian prims default to `primvars:doNotCastShadows = true`. To cast shadows, set the primvar to `false`, or select **Casts Shadows** in the **Property** panel. The checkbox shows the inverse of the attribute. Casting shadows increases rendering cost.

### Sorting mode

The `sortingModeHint` attribute of `ParticleField3DGaussianSplat` selects the distance used to order Gaussian hits, which changes how overlapping Gaussians blend:

- `zDepth` (default): The z component of the particle position in camera space.
- `cameraDistance`: The Euclidean distance from the camera to the particle.
- `rayHitDistance`: The distance from the camera to the point where the ray hits the particle.

Set the value that matches the renderer used to train or export the reconstruction. Changing the mode on an existing asset can also reduce sorting artifacts. See [Known Limitations](Isaac_Sim_Assets.md).

### Denoising inputs

Gaussian splats use stochastic transparency, which produces noisy depth and color inputs for denoising. In RTX - Real-Time 2.0 mode, the renderer can accumulate depth and albedo across the Gaussian hits along each ray to stabilize the denoised image. These settings affect the denoising inputs within a frame. They do not accumulate across frames.

| Setting | Renderer Default | NuRec Utilities Preset | Effect |
| --- | --- | --- | --- |
| `/rtx/rtpt/gaussian/accumulatedDepth/enabled` (**Accumulate Depth**) | `true` | `true` | Accumulates depth across Gaussian hits. |
| `/rtx/rtpt/gaussian/accumulatedAlbedo/enabled` (**Accumulate Albedo**) | `true` | `true` | Accumulates albedo across Gaussian hits, using the SH degree-0 color. |
| `/rtx/rtpt/gaussian/maxGaussiansToAccumulate` (**Max Gaussians To Accumulate**) | `48` | `360` | Limits the number of Gaussian hits accumulated per ray. `0` disables both accumulation settings, `-1` removes the limit, and values above `48` use multi-batch traversal. |

The **Max Gaussians To Accumulate** slider in the render settings stops at `256`, but the renderer accepts larger values set through `carb` settings. A higher budget increases rendering cost, so compare image stability and frame time when you change it. The NuRec utilities preset is described in [Validate import and rendering quality](Isaac_Sim_Assets.md).

## Known Limitations

- Opening a `.usdz` file as the root stage and then adding another USD asset to it (via **Add Reference**, **Add Payload**, or drag-and-drop into the Stage) fails to load the added asset. The new prim appears empty with its name shown in red. As a workaround, open a `.usd` or `.usda` file (or create a new stage) as the root stage and reference the `.usdz` assets from there. This limitation will be addressed in a future release.
- Gaussian assets can show white speckles during fast camera or object motion when Gaussian tonemapping is skipped. Launch with `--/rtx/rtpt/gaussian/skipTonemapping/enabled=false` to reduce them. The SPG launch settings already include this setting.
- Particle-field assets can show dark or gray patches caused by Gaussian sorting. Setting `sortingModeHint` to `rayHitDistance` reduces the patches but can introduce other rendering artifacts.
- Rendering particle fields with DLSS Frame Generation enabled can show visual artifacts. If that happens, disable Frame Generation in the render settings.

---

<!-- page: assets/nurec_utils | NuRec Rendering Utilities -->

# NuRec Rendering Utilities

`isaacsim.replicator.nurec_utils` is an experimental module for rendering, inspecting, and evaluating NuRec (neural reconstruction) USD assets in Isaac Sim. Use it for asset verification, reference-image comparison, and debugging workflows where you render a NuRec asset from known camera views and compare the output against reference imagery.

**Note**

The module is experimental. APIs, command-line behavior, supported NuRec formats, and output files are not guaranteed to stay future compatible.

## What it provides

The module provides setup, detection, rendering, and evaluation-oriented helpers for NuRec USDs:

- Stage detection and setup helpers identify NuRec particle fields, NuRec volumes, and SPG/PPISP render paths, then apply the render settings required before the first Hydra sync. (SPG: Sensor Processing Graph, NVIDIA’s CUDA-based sensor-processing framework; PPISP: [Physically-Plausible Image Signal Processing](https://research.nvidia.com/labs/sil/projects/ppisp/), a learned photometric pipeline that runs through SPG in this integration.)
- Render helpers capture frames at authored sensor-rig keyframes or explicit TUM-format camera poses (TUM: a plain-text trajectory format from the TU Munich RGB-D benchmark where each line is `timestamp tx ty tz qx qy qz qw` with the quaternion in `xyzw` order). They write images plus a `manifest.json` that records the stage, cameras, timestamps, rendered image paths, and camera positions.
- Camera and render-product helpers (`RenderTargetFactory`, `CameraRenderer`, `discover_render_products`, `discover_cameras`, `copy_render_product`, and `ensure_identity_exposure`) handle the two major NuRec capture paths: authored SPG render products (including session-layer cloning so multiple cameras can capture through PPISP) and plain camera render products.
- USD, pose, timestamp, image, and sampling helpers support inspection and comparison workflows such as mapping GT timestamps to USD time codes, extracting camera world poses, or reading and writing TUM trajectories.
- Metrics and plotting helpers (`evaluate`, `render_and_score`, `psnr`, `ssim`, `mean_abs_diff`, `image_diff`, and `metrics.plotting`) compute PSNR, SSIM, mean absolute difference, image diffs, comparison panels, metric plots, and pose heatmaps.
- Timing instrumentation (`ScopedTimer` and `timing_label`) is available in the render and GT-evaluation workflows to break down stage loading, GT mirroring, setup, rendering, and evaluation time.

## At a glance

| Goal | Main Inputs | Main Outputs |
| --- | --- | --- |
| Render recorded sensor-rig views | NuRec USD, camera names, nanosecond timestamp files | RGB frames and `manifest.json` |
| Render external viewpoints | NuRec USD, camera names, TUM pose files | RGB frames and `manifest.json` |
| Compare renders with GT | NuRec USD (or render manifest) and GT image tree | PSNR, SSIM, mean absolute difference, panels, plots, and pose heatmaps |

## Supported NuRec assets

The utilities support local paths, `omniverse://` URLs, and `/Isaac/...` asset-root-relative paths (via `resolve_path`) for these NuRec USD types:

- SPG/PPISP NuRec assets with authored render products, such as `particle_spg-runtime.usdz` and `volume.usdz` in the [NuRec dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec).
- Plain particle-field / gaussian-splat NuRec assets without PPISP, such as `particle_sh_optimized.usdz`, which bakes the PPISP color correction into its spherical-harmonic coefficients.
- Plain NuRec volume assets.

SPG/PPISP assets require single-GPU rendering and the `omni.rtx.spg` extension. Plain particle-field and volume assets do not require `omni.rtx.spg`, but they still need the NuRec setup step before the first render update. The shipped configuration leaves gaussian tonemapping at the engine/stage default for plain, non-PPISP assets.

### Asset-specific rendering behavior

| Asset Type | Detection Signal | Render Path | Required Treatment |
| --- | --- | --- | --- |
| SPG/PPISP particle or volume | A prim authors `info:spg:sourceAsset`. | Uses the asset’s authored SPG render products. PPISP owns the photometric path, so captures use pass-through exposure. | Launch single-GPU, enable `omni.rtx.spg`, enable SPG, disable engine NuRec postprocessing, and keep gaussian tonemapping enabled. |
| Plain particle-field / gaussian-splat | A prim type name starts with `ParticleField` and the stage has no SPG source asset. | Creates render products from camera prims and renders through the standard tonemap path with authored exposure. | Launch single-GPU and call the NuRec setup step before the first render update. Gaussian tonemapping stays at the engine/stage default. |
| Plain NuRec volume | A prim is `OmniNuRecFieldAsset` or a `Volume` with `omni:nurec:isNuRecVolume` authored. | Creates render products from camera prims and renders through the standard NuRec path. | Launch single-GPU and call the NuRec setup step before the first render update. |

Keyframe rendering requires a sensor rig with authored rig keyframes and stage time metadata. Pose rendering uses explicit TUM camera poses and does not require matching timestamps to the rig.

### Launch and render settings

Some settings are launch-time prerequisites, while others are applied by `setup_for_rendering(stage)` after the stage opens and before the first Hydra sync. The provided scripts handle both stages for you.

| Setting | Applies To | Where It Is Set | Purpose |
| --- | --- | --- | --- |
| `--enable omni.rtx.spg` | SPG/PPISP assets | Enabled by default in the Isaac Sim apps. Otherwise, a launch argument, or enabled before rendering from a custom script. | Loads Kit’s RTX Sensor Processing Graph framework so USD shaders with `info:spg:sourceAsset` can run their CUDA kernels and colocated `.cu.lua` launch scripts. |
| `--/renderer/multiGpu/enabled=false` | All NuRec assets | Launch argument. | Forces single-GPU rendering. NuRec setup reports multi-GPU rendering as an unmet launch prerequisite. |
| `/rtx/spg/enabled=true` | SPG/PPISP assets | Enabled by default in the Isaac Sim apps. Otherwise, a direct launch argument, or `spg_pre_hydra_sync_overrides` in `nurec_config.yaml`. | Enables SPG execution for the asset’s authored render products. |
| `/omni/rtx/nre/compositing/disableNuRecPostProcessings=true` | SPG/PPISP assets | Direct launch argument, or `spg_pre_hydra_sync_overrides` in `nurec_config.yaml`. | Prevents the engine NuRec post-processing path from running on top of PPISP, since PPISP is already the photometric authority. |
| `/rtx/rtpt/gaussian/skipTonemapping/enabled=false` | SPG/PPISP gaussian-splat assets | Direct launch argument, or `spg_pre_hydra_sync_overrides` in `nurec_config.yaml`. | Keeps gaussian tonemapping in the SPG graph (not bypassed) so splat RGB follows the viewport/sRGB path. Plain (non-PPISP) gaussians leave this at the engine default. |
| `/rtx/rtpt/gaussian/accumulatedDepth/enabled=true`, `/rtx/rtpt/gaussian/accumulatedAlbedo/enabled=true`, `/rtx/rtpt/gaussian/maxGaussiansToAccumulate=360` | SPG/PPISP gaussian-splat assets | `spg_pre_hydra_sync_overrides` in `nurec_config.yaml`. | Applies the utility’s denoising-input quality preset. See [Denoising inputs](Isaac_Sim_Assets.md) for the renderer defaults and value ranges. |

## Render NuRec exports

The `nurec` standalone example renders a NuRec export and writes per-camera frames plus a `manifest.json` describing them. The script lives in `standalone_examples/nurec/nurec_render.py` under the Isaac Sim installation directory. Run the examples from that directory and replace the example stage path with the path to your export. Use Windows Command Prompt for the Windows examples.

It auto-detects whether the export was trained with PPISP: a PPISP export renders through its authored RenderProduct with pass-through exposure, while a plain NuRec export creates a RenderProduct on the asset’s camera and renders through the standard tonemap pipeline with the authored exposure.

You can render a NuRec export two ways:

- *Pose* — place the camera at explicit world poses supplied in TUM trajectory format. This works on any export and does not require a sensor rig. The timestamp is symbolic and only names the output frame.
- *Keyframe* — replay the export’s sensor-rig keyframes at requested timestamps. This is the captured training pose, so it requires the export to carry a sensor rig; without one, the script reports an error and exits.

### Prerequisites

- An Isaac Sim installation and a CUDA-capable GPU.
- A NuRec export, such as a `ParticleField` or volume stage.

### Render explicit poses

Supply one TUM trajectory file per camera. Each line is `timestamp tx ty tz qx qy qz qw`, with the timestamp in seconds and the quaternion in `xyzw` order.

**Linux**

```bash
./python.sh standalone_examples/nurec/nurec_render.py poses \
    --stage "/path/to/export/default.usda" --output /tmp/nurec_out \
    --cameras front_stereo_camera_left --poses front_left.tum
```

**Windows**

```bat
.\python.bat standalone_examples\nurec\nurec_render.py poses ^
    --stage "C:\path\to\export\default.usda" --output "%TEMP%\nurec_out" ^
    --cameras front_stereo_camera_left --poses front_left.tum
```

### Render sensor-rig keyframes

Supply one timestamp file per camera, with one integer-nanosecond timestamp per line. Each frame renders at the sensor-rig keyframe that matches the timestamp, within `--keyframe-tolerance-us` (default `1.0`).

**Linux**

```bash
./python.sh standalone_examples/nurec/nurec_render.py keyframes \
    --stage "/path/to/export/default.usda" --output /tmp/nurec_out \
    --cameras front_stereo_camera_left --timestamps front_left_ts.txt
```

**Windows**

```bat
.\python.bat standalone_examples\nurec\nurec_render.py keyframes ^
    --stage "C:\path\to\export\default.usda" --output "%TEMP%\nurec_out" ^
    --cameras front_stereo_camera_left --timestamps front_left_ts.txt
```

### Configuration

Render-quality knobs come from `config/nurec_config.yaml` and can be overridden with `--config`. Per-run inputs — `--stage`, `--output`, `--cameras`, `--timestamps`, `--poses`, `--resolution` (default `1920x1080` for created render products on non-SPG exports), the keyframe match window `--keyframe-tolerance-us`, and the launch-time Motion BVH mode `--motion-bvh {off,on}` (see [Check static Gaussians with Motion BVH](Isaac_Sim_Assets.md)) — are command-line arguments, not configuration. Relative input paths resolve against the current directory.

| Key | Meaning |
| --- | --- |
| `rendering.warmup_steps` | Path-tracing accumulation ticks per frame (default `800`). Higher values converge cleaner but render slower. |
| `spg_pre_hydra_sync_overrides` | Runtime `carb` settings applied for a PPISP export after the stage opens and before the first Hydra sync. A `null` value leaves the engine/stage default. |
| `no_spg_pre_hydra_sync_overrides` | Runtime `carb` settings applied for a plain NuRec export after the stage opens and before the first Hydra sync, where the engine ISP/tonemap stays on. |

## Compare against ground truth

`isaacsim.replicator.nurec_utils.eval` scores rendered frames against ground-truth (GT) images, computing Peak Signal-to-Noise Ratio (PSNR), Structural Similarity Index Measure (SSIM), and mean absolute pixel difference (MAD). It can also generate per-frame `GT | rendered | diff` comparison panels, metric distributions, and trajectory pose heatmaps for visual inspection.

### Ground-truth directory layout

Organize the GT image tree by camera name:

```text
gt_images/
  front_stereo_camera_left/
    1760584881462323240.png
    1760584885595538204.png
  front_stereo_camera_right/
    1760584881462323240.png
```

Each filename stem is an integer nanosecond timestamp, and each camera subdirectory must match the camera or authored `RenderProduct` name in the NuRec USD. Supported image extensions are `.png`, `.jpg`, and `.jpeg`. Remote `omniverse://` GT trees are mirrored automatically to a temporary local directory by `resolve_gt_root`.

For each GT timestamp, `KeyframeIndex` finds the nearest authored sensor-rig keyframe on `/World/rig_trajectories/sensor_rig_0` within `keyframe_tolerance_us`, renders that keyframe, and compares the rendered frame against the matching GT image. Stage time metadata (`timeCodesPerSecond` and root-layer `customLayerData["absoluteTimeOffsetMicroSec"]`) maps USD time codes back to recording timestamps; a tolerance such as `1000` microseconds (`1 ms`) accommodates sub-frame offsets between recorded image stems and reconstructed rig keyframes. To render arbitrary external camera poses instead, use `nurec_render.py poses` (or `render_poses`) with TUM trajectory files.

### Evaluation functions and outputs

The module provides two entry points in `isaacsim.replicator.nurec_utils.eval` (call them from a running `SimulationApp` session so PyTorch metrics and Omniverse clients are available):

- `render_and_score(simulation_app, stage_path, gt_root, out_dir, *, cameras=None, num_samples=None, keyframe_tol_us=1.0, warmup_steps=800, config_path=None, write_panels=True, write_plots=True, timing_label=None)` discovers per-camera timestamps from `gt_root` (`read_gt_timestamps`), optionally subsamples them evenly (`num_samples`; `None` renders all frames), renders the matching keyframes to `<out_dir>/render` (forwarding `config_path` to `setup_for_rendering` for `carb` setting overrides), and writes evaluation results to `<out_dir>/eval`. Passing `timing_label` records stage-open, GT-mirroring, setup, render, and scoring durations in `ScopedTimer` (printable via `ScopedTimer.print_table()`).
- `evaluate(manifest_path, gt_root, out_dir=None, write_panels=True, write_plots=True)` scores an existing `manifest.json` (for example, output from `nurec_render.py keyframes`) without re-rendering. `nurec_render.py evaluate --manifest <manifest.json> --gt-root <gt_root>` runs it from the command line and adds optional `--min-psnr` and `--min-ssim` floors that set the exit code.

Both functions return a summary dictionary (`manifest`, `overall`, `by_camera`, and `n_skipped`), where `overall` and each `by_camera[<camera>]` entry contain `n`, `psnr_mean`, `psnr_median`, `ssim_mean`, `ssim_median`, `mean_abs_diff_mean`, and `mean_abs_diff_median`. They also write the following artifacts under the evaluation output directory:

- `metrics.csv` and `summary.json` — per-frame scores (`camera`, `ts_ns`, `psnr`, `ssim`, `mean_abs_diff`, `rendered`, `gt`) and aggregate mean/median metrics overall and per camera.
- `panels/<camera>/<ts_ns>.png` — `GT | rendered | diff` comparison panels (with `4x` amplified pixel difference and per-camera PSNR/SSIM time-series trend plots) when `write_panels=True`.
- `plots/overall/` and `plots/<camera>/` — `*_over_index.png` frame-index line plots, `*_hist.png` histograms, and `*_pose_heatmap.png` top-down camera-position scatter heatmaps when `write_plots=True`.

Neither `render_and_score` nor `evaluate` accepts or enforces quality bounds. Both return `None` only when no frames could be rendered or matched against GT; otherwise they return the computed scores regardless of how low PSNR or SSIM may be. Callers that require pass/fail checks must compare the returned scores against their own bounds (for example, checking `summary["overall"]["psnr_mean"] >= min_psnr` and `summary["overall"]["ssim_mean"] >= min_ssim`, or inspecting `by_camera` / `metrics.csv`).

When rendered and GT resolutions differ, `match_shape` bilinearly resizes the rendered image to the GT dimensions before scoring. PSNR and SSIM normalize RGB inputs to `[0, 1]`: PSNR uses `data_range=1.0` (capping identical frames at `100 dB`), SSIM uses an `11x11` Gaussian window (`sigma=1.5`, `k1=0.01`, `k2=0.03`), and `mean_abs_diff` reports mean absolute pixel difference in `0`–`255` 8-bit levels.

### Multi-case evaluation configuration

For scripted batch runs, you can store reusable scene entries and caller-checked bounds alongside `carb` overrides in a custom YAML file, merge it onto `config/nurec_config.yaml` with `load_config(config_path)`, flatten the `cases` list with `select_cases(cfg, case_name=None)`, and resolve paths with `resolve_path(path, base_dir)`:

```yaml
keyframe_tolerance_us: 1000
cases:
  - name: my_scene
    stage: /abs/path/to/scene.usdz
    gt_root: /abs/path/to/gt_images
    cameras:
      - front_stereo_camera_left
    num_samples: 20
    output_parent_dir: ../_out/my_scene
    keyframe_tolerance_us: 1000
    thresholds:
      min_psnr: 25.0
      min_ssim: 0.90
```

Top-level keys serve as defaults inherited by each entry in `cases`. For `stage` and `gt_root`, `resolve_path` accepts an `omniverse://` URL, an `/Isaac/...` path relative to the configured Isaac Sim asset root (expanded via `get_assets_root_path()`), an absolute local path, or a local path relative to the YAML file’s directory; `output_parent_dir` should be an absolute or config-relative local directory, and `num_samples: null` evaluates every GT image. Note that `render_and_score` only reads `carb` setting overrides from `config_path`: your caller script is responsible for passing the flattened per-case parameters (`stage`, `gt_root`, `cameras`, `num_samples`, `keyframe_tol_us`, `warmup_steps`, and `out_dir`) into `render_and_score` and explicitly comparing `summary["overall"]["psnr_mean"]` and `summary["overall"]["ssim_mean"]` against any `thresholds` values.

## Direct Isaac Sim launch

`nurec_render.py` and the `isaacsim.replicator.nurec_utils` setup helpers (`build_extra_args`, `enable_omni_rtx_spg`, and `setup_for_rendering`) launch with single-GPU rendering, enable `omni.rtx.spg` before rendering, and apply stage-specific `carb` overrides after opening the stage. When launching Isaac Sim directly, run one of the following commands from the Isaac Sim installation directory.

SPG/PPISP particle or volume assets:

**Linux**

```bash
./isaac-sim.sh \
    --/renderer/multiGpu/enabled=false \
    --/rtx/spg/enabled=true \
    --/omni/rtx/nre/compositing/disableNuRecPostProcessings=true \
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false \
    --enable omni.rtx.spg
```

**Windows**

```bat
.\isaac-sim.bat ^
    --/renderer/multiGpu/enabled=false ^
    --/rtx/spg/enabled=true ^
    --/omni/rtx/nre/compositing/disableNuRecPostProcessings=true ^
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false ^
    --enable omni.rtx.spg
```

`nurec_render.py` and `CameraRenderer` capture from the authored SPG render products directly and do not use the viewport. To inspect the same render products interactively, add `--enable omni.kit.render.outputs` and select them from the viewport camera menu. See [Use sensors with NuRec](Isaac_Sim_Assets.md).

Plain particle-field / gaussian-splat assets need only single-GPU rendering. The `skipTonemapping` setting reduces white speckles during fast camera motion:

**Linux**

```bash
./isaac-sim.sh \
    --/renderer/multiGpu/enabled=false \
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false
```

**Windows**

```bat
.\isaac-sim.bat ^
    --/renderer/multiGpu/enabled=false ^
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false
```

Plain NuRec volume assets:

**Linux**

```bash
./isaac-sim.sh \
    --/renderer/multiGpu/enabled=false \
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false
```

**Windows**

```bat
.\isaac-sim.bat ^
    --/renderer/multiGpu/enabled=false ^
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false
```

## Validate import and rendering quality

Validate conversion, rendering setup, and reconstruction quality separately. Successful import means that the expected particle-field prims and their data resolve; it does not establish photometric parity with the NuRec renderer.

1. Record the Isaac Sim and Kit builds, export type, camera, resolution, and rendering configuration. Use the same reconstruction and camera poses for comparisons, and keep the scene’s authored tonemapping and exposure consistent with its PPISP status.

2. Compare renders against GT at authored sensor-rig keyframes (using `render_and_score` or `nurec_render.py keyframes` with `evaluate`) before evaluating arbitrary camera poses, and check the returned `overall` (or `by_camera`) mean PSNR and SSIM scores against bounds tailored to each export representation rather than applying one bound across all asset types. For example, conservative baseline floors for the Galileo sample reconstructions under `/Isaac/Samples/NuRec/Galileo/NRE_26_06/PPISP_ON/` (camera `front_stereo_camera_left`, `keyframe_tolerance_us: 1000`) are:

   | Export Type | Sample Asset | `min_psnr` (dB) | `min_ssim` |
   | --- | --- | --- | --- |
   | SPG/PPISP particle field | `particle_spg.usdz` | `24.0` | `0.85` |
   | SPG/PPISP volume | `volume_spg.usdz` | `24.0` | `0.89` |
   | SH-baked particle field (no runtime PPISP) | `particle_sh.usdz` | `15.0` | `0.78` |

3. Check pose-to-keyframe rendering consistency to confirm camera placement: extract the camera world pose at a matched rig keyframe with `camera_world_pose(stage, camera_path, time_code)` (optionally round-tripping through `write_tum` and `read_tum`), render that pose with `CameraRenderer.render_at_pose` or `nurec_render.py poses`, and confirm that its PSNR and SSIM against the same GT image agree with the keyframe render within path-tracing variance (for example, `|dPSNR| <= 1.0` dB and `|dSSIM| <= 0.03`). Similarly, when cloning an authored SPG render product in the session layer with `copy_render_product` or `RenderTargetFactory.clone`, verify that the clone meets the export’s GT thresholds and matches the bound render product within path-tracing noise (mean absolute pixel difference `<= 2`–`3` on the `0`–`255` scale). Pose consistency verifies camera placement; it does not provide ground truth for novel views.

4. If a converted asset differs from the reference, check the training/export renderer compatibility and supported Gaussian attributes with the export owner before adjusting image-quality settings. Compare `sortingModeHint` and `projectionModeHint` with the training renderer, and check the color-correction parameters of the bound `ParticleFieldEmissive` material. See [Tune particle-field rendering](Isaac_Sim_Assets.md).

The shipped SPG configuration enables `/rtx/rtpt/gaussian/accumulatedDepth/enabled` and `/rtx/rtpt/gaussian/accumulatedAlbedo/enabled` and sets `/rtx/rtpt/gaussian/maxGaussiansToAccumulate` to `360`. This is the utility’s quality preset, not an import-format requirement. The renderer enables both accumulation settings by default and accumulates up to `48` Gaussian hits. Older settings and performance measurements from another release are not interchangeable with this preset. A higher accumulation budget can increase rendering cost. See [Denoising inputs](Isaac_Sim_Assets.md).

The utilities consume PPISP graphs already authored in a render product. They do not import a standalone `ppisp_params.json` file or supply a recipe for applying its parameters to new cameras.

## Check static Gaussians with Motion BVH

RTX sensors such as radar and motion-compensated lidar require Motion BVH at application startup (`enable_motion_bvh=True` in `SimulationApp` or `--/renderer/raytracingMotion/enabled=true`; see [How to Enable Motion BVH](Sensors.md)), often paired with `--/rtx-transient/stableIds/enabled=true`. Because Motion BVH is a launch-time renderer setting, checking static Gaussian `ParticleField` rendering with Motion BVH disabled versus enabled requires launching a separate Isaac Sim process for each startup mode.

### Render each startup mode

Render the same camera and rig keyframe with `nurec_render.py` in two separate processes. The example uses the Galileo sample reconstruction `/Isaac/Samples/NuRec/Galileo/NRE_26_06/PPISP_ON/particle_spg.usdz` (under the configured Isaac Sim asset root) and its `front_stereo_camera_left` camera. The matching GT images are under `/Isaac/Samples/NuRec/Galileo/CI_Test_GT_Images/` in the same asset root, organized as described in [Ground-truth directory layout](Isaac_Sim_Assets.md). Substitute your own reconstruction, camera, and GT images as needed.

You do not need to create a `scene.usda` file for this workflow. Both `nurec_render.py` and the custom `SimulationApp` script later in this section open the `.usdz` reconstruction directly, and the custom script applies its visibility overrides in the session layer.

The commands use `/tmp/nurec_motion_bvh` on Linux and `C:\temp\nurec_motion_bvh` in the Windows Command Prompt as the output directory. Both Windows runs use Vulkan so the graphics API stays the same when you switch Motion BVH on.

1. Create the output directory and a timestamps file with one integer-nanosecond timestamp per line. Each timestamp is the filename stem of a GT image for the camera. The following commands use the earliest Galileo GT timestamp for `front_stereo_camera_left`:

   **Linux**

   ```bash
   mkdir -p /tmp/nurec_motion_bvh
   echo 1723596841712182376 > /tmp/nurec_motion_bvh/front_left_ts.txt
   ```

   **Windows**

   ```bat
   if not exist C:\temp\nurec_motion_bvh mkdir C:\temp\nurec_motion_bvh
   echo 1723596841712182376>C:\temp\nurec_motion_bvh\front_left_ts.txt
   ```

2. Change to the Isaac Sim installation directory, or to `_build/linux-x86_64/release` (`_build\windows-x86_64\release` on Windows) for a source build, and render the keyframe with `--motion-bvh off`. `--stage` takes a local path, a URL, or an `/Isaac/...` path under the configured asset root. Relative input paths resolve against the current directory, so pass absolute paths when in doubt. Each command writes its console output to a log file for the diagnostics check:

   **Linux**

   ```bash
   ./python.sh standalone_examples/nurec/nurec_render.py keyframes \
       --stage /Isaac/Samples/NuRec/Galileo/NRE_26_06/PPISP_ON/particle_spg.usdz \
       --output /tmp/nurec_motion_bvh/off \
       --cameras front_stereo_camera_left \
       --timestamps /tmp/nurec_motion_bvh/front_left_ts.txt \
       --keyframe-tolerance-us 1000 --motion-bvh off \
       > /tmp/nurec_motion_bvh/off.log 2>&1
   ```

   **Windows**

   ```bat
   python.bat standalone_examples\nurec\nurec_render.py keyframes ^
       --stage /Isaac/Samples/NuRec/Galileo/NRE_26_06/PPISP_ON/particle_spg.usdz ^
       --output C:\temp\nurec_motion_bvh\off ^
       --cameras front_stereo_camera_left ^
       --timestamps C:\temp\nurec_motion_bvh\front_left_ts.txt ^
       --keyframe-tolerance-us 1000 --motion-bvh off ^
       --vulkan ^
       > C:\temp\nurec_motion_bvh\off.log 2>&1
   ```

3. After the first process exits, render the same keyframe with `--motion-bvh on`:

   **Linux**

   ```bash
   ./python.sh standalone_examples/nurec/nurec_render.py keyframes \
       --stage /Isaac/Samples/NuRec/Galileo/NRE_26_06/PPISP_ON/particle_spg.usdz \
       --output /tmp/nurec_motion_bvh/on \
       --cameras front_stereo_camera_left \
       --timestamps /tmp/nurec_motion_bvh/front_left_ts.txt \
       --keyframe-tolerance-us 1000 --motion-bvh on \
       > /tmp/nurec_motion_bvh/on.log 2>&1
   ```

   **Windows**

   ```bat
   python.bat standalone_examples\nurec\nurec_render.py keyframes ^
       --stage /Isaac/Samples/NuRec/Galileo/NRE_26_06/PPISP_ON/particle_spg.usdz ^
       --output C:\temp\nurec_motion_bvh\on ^
       --cameras front_stereo_camera_left ^
       --timestamps C:\temp\nurec_motion_bvh\front_left_ts.txt ^
       --keyframe-tolerance-us 1000 --motion-bvh on ^
       --vulkan ^
       > C:\temp\nurec_motion_bvh\on.log 2>&1
   ```

   Each successful run exits with code `0` and writes `<output>/front_stereo_camera_left/<ts_ns>.png` and `<output>/manifest.json`. A missing input file, an empty timestamps file, or a timestamp that matches no rig keyframe within `--keyframe-tolerance-us` logs an `ERROR` message and exits with a non-zero code.

4. Confirm the startup mode of each process. Each log contains `[nurec_render] /renderer/raytracingMotion/enabled=False` for `off` and `True` for `on`:

   **Linux**

   ```bash
   grep "raytracingMotion/enabled=" /tmp/nurec_motion_bvh/off.log /tmp/nurec_motion_bvh/on.log
   ```

   **Windows**

   ```bat
   findstr /L /C:"raytracingMotion/enabled=" C:\temp\nurec_motion_bvh\off.log C:\temp\nurec_motion_bvh\on.log
   ```

`--motion-bvh` applies the following launch-time settings:

| Setting | Meaning |
| --- | --- |
| `/renderer/raytracingMotion/enabled` | Builds the Motion BVH. `off` sets it to `false`; `on` sets it to `true`. |
| `/renderer/raytracingMotion/enableHydraEngineMasking` | Set to `true` by `on`. Limits Motion BVH to the Hydra engine instances listed in `enabledForHydraEngines`. |
| `/renderer/raytracingMotion/enabledForHydraEngines` | Set to `'0'` by `on`. Enables Motion BVH only for Hydra engine instance `0`. |
| `/rtx-transient/stableIds/enabled` | Set to `true` by both modes. Keeps object IDs stable across frames; setting it in both modes leaves Motion BVH as the only difference between the captures. |

Kit also applies any additional `--/<setting>=<value>` argument passed to `nurec_render.py` as a `carb` setting override.

In a custom `SimulationApp` workflow, pass `"renderer": "RealTimePathTracing"`, `"disable_viewport_updates": True`, `"multi_gpu": False`, and `"enable_motion_bvh": False` or `True` (along with `--/renderer/raytracingMotion/enabled=false|true` and `--/rtx-transient/stableIds/enabled=true` in `extra_args`), preserve the authored PPISP render product via `RenderTargetFactory` and `CameraRenderer` (`force_identity_exposure=True`), and call `setup_for_rendering(stage)` before the first Hydra sync. Direct camera-exposure and visibility edits to the session layer (`stage.SetEditTarget(stage.GetSessionLayer())`) so they stay out of the source layers. Kit still authors its render-product state under `/Render` in the opened layer. The following script renders the Galileo keyframe in one startup mode, then hides the particle fields and renders again for the particle-field contribution check:

```python
import argparse
import tempfile

from isaacsim import SimulationApp

# Motion BVH is a launch-time setting: run one process per mode to compare them.
parser = argparse.ArgumentParser()
parser.add_argument("--motion-bvh", choices=("off", "on"), default="on")
parser.add_argument("--output-dir", default=None, help="Capture directory (default: a new private temporary directory)")
args, _ = parser.parse_known_args()
MOTION_BVH = args.motion_bvh == "on"

simulation_app = SimulationApp(
    {
        "headless": True,
        "renderer": "RealTimePathTracing",
        "disable_viewport_updates": True,
        "multi_gpu": False,
        "enable_motion_bvh": MOTION_BVH,
        "extra_args": [
            "--enable",
            "isaacsim.replicator.nurec_utils",
            f"--/renderer/raytracingMotion/enabled={str(MOTION_BVH).lower()}",
            "--/rtx-transient/stableIds/enabled=true",
        ],
    }
)

import os
import traceback

import numpy as np
import omni.replicator.core as rep
from isaacsim.replicator.nurec_utils.metrics.psnr_ssim import mean_abs_diff
from isaacsim.replicator.nurec_utils.render import CameraRenderer, RenderTargetFactory, discover_render_products
from isaacsim.replicator.nurec_utils.rendering_setup import enable_omni_rtx_spg, resolve_path, setup_for_rendering
from isaacsim.replicator.nurec_utils.usd_utils import open_stage, save_image
from pxr import Sdf, UsdGeom

STAGE = "/Isaac/Samples/NuRec/Galileo/NRE_26_06/PPISP_ON/particle_spg.usdz"
CAMERA = "front_stereo_camera_left"
TIMESTAMP_NS = 1723596841712182376
KEYFRAME_TOLERANCE_US = 1000.0
OUTPUT_DIR = args.output_dir or tempfile.mkdtemp(prefix=f"nurec_motion_bvh_{args.motion_bvh}_")


def run():
    enable_omni_rtx_spg(simulation_app)
    rep.orchestrator.set_capture_on_play(False)
    stage = open_stage(resolve_path(STAGE, os.getcwd()))
    if stage is None:
        raise RuntimeError(f"Could not open {STAGE}")

    # Author the render setup, camera exposure, and visibility overrides in the session layer
    # so the source layers stay unchanged.
    stage.SetEditTarget(stage.GetSessionLayer())

    # Apply the NuRec render settings before the first Hydra sync.
    success, _, has_spg, problems = setup_for_rendering(stage)
    if not success:
        raise RuntimeError(f"NuRec rendering prerequisites failed: {problems}")

    # Capture through the authored PPISP render product and its camera.
    rp_path = discover_render_products(stage)[CAMERA]
    camera_path = str(stage.GetPrimAtPath(rp_path).GetRelationship("camera").GetTargets()[0])
    target = RenderTargetFactory(has_spg).create(stage, CAMERA, rp_path=rp_path, camera_path=camera_path)
    renderer = CameraRenderer.open(stage, CAMERA, simulation_app, target, force_identity_exposure=has_spg)
    try:
        result = renderer.render_at_keyframe(TIMESTAMP_NS, KEYFRAME_TOLERANCE_US)
        if result is None:
            raise RuntimeError(f"No sensor-rig keyframe within {KEYFRAME_TOLERANCE_US} us of {TIMESTAMP_NS}")
        image, _ = result
        save_image(os.path.join(OUTPUT_DIR, f"{TIMESTAMP_NS}.png"), image)

        # [start-hide-particle-fields]
        # Hide the particle fields; the session layer is the edit target.
        fields = [prim for prim in stage.Traverse() if prim.GetTypeName().startswith("ParticleField")]
        with Sdf.ChangeBlock():
            for field in fields:
                UsdGeom.Imageable(field).MakeInvisible()
        hidden_image, _ = renderer.render_at_keyframe(TIMESTAMP_NS, KEYFRAME_TOLERANCE_US)
        save_image(os.path.join(OUTPUT_DIR, f"{TIMESTAMP_NS}_fields_hidden.png"), hidden_image)

        # The fields must contribute visibly: mean difference above 1.0 and at least 5% of pixels
        # changed by more than eight intensity levels.
        contribution = mean_abs_diff(image, hidden_image)
        pixel_delta = np.abs(image.astype(np.int16) - hidden_image.astype(np.int16)).max(axis=-1)
        changed_fraction = float(np.mean(pixel_delta > 8))
        print(f"Particle fields: {len(fields)}, contribution: {contribution:.2f}, changed: {changed_fraction:.1%}")
        print(f"Captures written to {OUTPUT_DIR}")
        if contribution <= 1.0 or changed_fraction < 0.05:
            raise RuntimeError("Hiding the particle fields did not change the capture")

        # Kit authors render-product state under `/Render` in the opened layer, so check only the
        # visibility overrides: their strongest opinion must come from the session layer.
        session_layer = stage.GetSessionLayer()
        misplaced = []
        for field in fields:
            stack = UsdGeom.Imageable(field).GetVisibilityAttr().GetPropertyStack()
            if not stack or stack[0].layer != session_layer:
                misplaced.append(str(field.GetPath()))
        if misplaced:
            raise RuntimeError(f"Visibility overrides were not authored in the session layer: {misplaced}")
        # [end-hide-particle-fields]
    finally:
        renderer.close()


# Exit with a non-zero code when a check fails.
exit_code = 1
try:
    run()
    exit_code = 0
except Exception:
    traceback.print_exc()
finally:
    simulation_app.close(exit_code=exit_code)
```

Save the script as `render_keyframe_with_motion_bvh.py` in the Isaac Sim installation directory and run it in a separate process for each startup mode. `--output-dir` sets the capture directory; without it, the script creates a new temporary directory:

**Linux**

```bash
./python.sh render_keyframe_with_motion_bvh.py --motion-bvh off \
    --output-dir /tmp/nurec_motion_bvh/contribution_off \
    > /tmp/nurec_motion_bvh/contribution_off.log 2>&1

./python.sh render_keyframe_with_motion_bvh.py --motion-bvh on \
    --output-dir /tmp/nurec_motion_bvh/contribution_on \
    > /tmp/nurec_motion_bvh/contribution_on.log 2>&1
```

**Windows**

```bat
python.bat render_keyframe_with_motion_bvh.py --motion-bvh off --vulkan ^
    --output-dir C:\temp\nurec_motion_bvh\contribution_off ^
    > C:\temp\nurec_motion_bvh\contribution_off.log 2>&1

python.bat render_keyframe_with_motion_bvh.py --motion-bvh on --vulkan ^
    --output-dir C:\temp\nurec_motion_bvh\contribution_on ^
    > C:\temp\nurec_motion_bvh\contribution_on.log 2>&1
```

### Verification checks

Verify the captures across both startup modes with the following checks. `nurec_render.py evaluate` and `nurec_render.py compare` print their results and exit with a non-zero code when a check fails. Run the commands from the same directory as the render commands.

- **GT quality:** Score each capture against its matching GT frame and compare the mean PSNR and SSIM against the export’s bounds (for example, PSNR at least `24 dB` and SSIM at least `0.85` for `particle_spg.usdz`). `evaluate` prints `psnr_mean` and `ssim_mean`, writes `metrics.csv`, `summary.json`, panels, and plots to `<manifest dir>/eval` (or `--output`), and fails when a mean falls below `--min-psnr` or `--min-ssim`. `--gt-root` takes a local path, a URL, or an `/Isaac/...` path under the configured asset root:

  **Linux**

  ```bash
  ./python.sh standalone_examples/nurec/nurec_render.py evaluate \
      --manifest /tmp/nurec_motion_bvh/off/manifest.json \
      --gt-root /Isaac/Samples/NuRec/Galileo/CI_Test_GT_Images/ \
      --min-psnr 24 --min-ssim 0.85
  
  ./python.sh standalone_examples/nurec/nurec_render.py evaluate \
      --manifest /tmp/nurec_motion_bvh/on/manifest.json \
      --gt-root /Isaac/Samples/NuRec/Galileo/CI_Test_GT_Images/ \
      --min-psnr 24 --min-ssim 0.85
  ```

  **Windows**

  ```bat
  python.bat standalone_examples\nurec\nurec_render.py evaluate ^
      --manifest C:\temp\nurec_motion_bvh\off\manifest.json ^
      --gt-root /Isaac/Samples/NuRec/Galileo/CI_Test_GT_Images/ ^
      --min-psnr 24 --min-ssim 0.85
  
  python.bat standalone_examples\nurec\nurec_render.py evaluate ^
      --manifest C:\temp\nurec_motion_bvh\on\manifest.json ^
      --gt-root /Isaac/Samples/NuRec/Galileo/CI_Test_GT_Images/ ^
      --min-psnr 24 --min-ssim 0.85
  ```

- **Cross-mode parity:** Compare the Motion BVH enabled capture against the Motion BVH disabled baseline; the mean absolute RGB difference should be at most `8` on the `0`–`255` scale. `compare` prints `mean_abs_diff` and fails above `--max-mad`:

  **Linux**

  ```bash
  ./python.sh standalone_examples/nurec/nurec_render.py compare \
      /tmp/nurec_motion_bvh/off/front_stereo_camera_left/1723596841712182376.png \
      /tmp/nurec_motion_bvh/on/front_stereo_camera_left/1723596841712182376.png \
      --max-mad 8
  ```

  **Windows**

  ```bat
  python.bat standalone_examples\nurec\nurec_render.py compare ^
      C:\temp\nurec_motion_bvh\off\front_stereo_camera_left\1723596841712182376.png ^
      C:\temp\nurec_motion_bvh\on\front_stereo_camera_left\1723596841712182376.png ^
      --max-mad 8
  ```

- **Particle-field contribution:** Hide the `ParticleField*` prims and re-render the same keyframe; hiding the fields should remove the reconstruction’s visible contribution, changing at least `5%` of pixels by more than eight intensity levels with a mean absolute difference greater than `1.0`, with the visibility overrides authored in the session layer. `nurec_render.py` has no option to hide fields; the custom `SimulationApp` script above performs this check after its first capture with the following section, and prints an error and exits with a non-zero code when the fields do not contribute or a visibility override is not authored in the session layer:

  ```python
  # Hide the particle fields; the session layer is the edit target.
  fields = [prim for prim in stage.Traverse() if prim.GetTypeName().startswith("ParticleField")]
  with Sdf.ChangeBlock():
      for field in fields:
          UsdGeom.Imageable(field).MakeInvisible()
  hidden_image, _ = renderer.render_at_keyframe(TIMESTAMP_NS, KEYFRAME_TOLERANCE_US)
  save_image(os.path.join(OUTPUT_DIR, f"{TIMESTAMP_NS}_fields_hidden.png"), hidden_image)
  
  # The fields must contribute visibly: mean difference above 1.0 and at least 5% of pixels
  # changed by more than eight intensity levels.
  contribution = mean_abs_diff(image, hidden_image)
  pixel_delta = np.abs(image.astype(np.int16) - hidden_image.astype(np.int16)).max(axis=-1)
  changed_fraction = float(np.mean(pixel_delta > 8))
  print(f"Particle fields: {len(fields)}, contribution: {contribution:.2f}, changed: {changed_fraction:.1%}")
  print(f"Captures written to {OUTPUT_DIR}")
  if contribution <= 1.0 or changed_fraction < 0.05:
      raise RuntimeError("Hiding the particle fields did not change the capture")
  
  # Kit authors render-product state under `/Render` in the opened layer, so check only the
  # visibility overrides: their strongest opinion must come from the session layer.
  session_layer = stage.GetSessionLayer()
  misplaced = []
  for field in fields:
      stack = UsdGeom.Imageable(field).GetVisibilityAttr().GetPropertyStack()
      if not stack or stack[0].layer != session_layer:
          misplaced.append(str(field.GetPath()))
  if misplaced:
      raise RuntimeError(f"Visibility overrides were not authored in the session layer: {misplaced}")
  ```

- **Renderer diagnostics:** Confirm that none of the render logs contains `Gaussians do not support motion BVH`; the following command prints nothing on success. That diagnostic, a missing reconstruction, a quality-threshold failure, or an application crash indicates a failure of static Gaussian rendering with Motion BVH.

  **Linux**

  ```bash
  grep "Gaussians do not support motion BVH" \
      /tmp/nurec_motion_bvh/off.log /tmp/nurec_motion_bvh/on.log \
      /tmp/nurec_motion_bvh/contribution_off.log /tmp/nurec_motion_bvh/contribution_on.log
  ```

  **Windows**

  ```bat
  findstr /L /C:"Gaussians do not support motion BVH" ^
      C:\temp\nurec_motion_bvh\off.log C:\temp\nurec_motion_bvh\on.log ^
      C:\temp\nurec_motion_bvh\contribution_off.log C:\temp\nurec_motion_bvh\contribution_on.log
  ```

A successful check passes both evaluations and the cross-mode comparison, the custom script passes its particle-field contribution and source-layer preservation checks in both startup modes, and the renderer diagnostics check finds no matches.

Comparing static Gaussian RGB rendering at one trained camera keyframe does not verify animated or deforming fields, all cameras and keyframes, mesh composition, physics contacts, or lidar returns and stable object IDs. Use full keyframe GT evaluation and pose-to-keyframe consistency checks (see [Validate import and rendering quality](Isaac_Sim_Assets.md)) for broader reconstruction-quality and camera-pose coverage. For lidar verification, use an export with trained lidar-response data (`lidarExtraSignals`) and separately verify mesh and field returns, ranges, and object IDs in both startup modes. A successful RGB comparison alone does not establish support for other representations or sensor outputs.

## References

- [NuRec documentation](https://docs.nvidia.com/nurec/)
- [NVIDIA PhysicalAI-Robotics-NuRec dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec)
- [Gaussian Splats (Particle Fields)](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html)

---

<!-- page: assets/Luxonis/OAK-D_Pro_PoE/OAK-D_Pro_PoE | OAK-D Pro PoE (Certified) -->

# OAK-D Pro PoE (Certified)

The [Luxonis OAK-D Pro PoE](https://shop.luxonis.com/products/oak-d-pro-poe) is an RVC2-generation stereo depth camera featuring a 4K RGB sensor (Sony IMX378), global-shutter stereo pair (OV9282), active IR illumination, 9-axis IMU (BNO086), and Power over Ethernet (PoE) connectivity. Designed for robotics and industrial applications requiring accurate depth perception.

---

<!-- page: assets/Luxonis/OAK-D_Pro_PoE/features | Features and Specification -->

# Features and Specification

## Camera Features

| Parameter | Camera_rgb_imx378 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| focalLength | 4.7626 | 2.4138 | 2.4138 | 2.4138 |
| focusDistance | 5.0 | 1.96 | 1.96 | 1.96 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | mono | mono |
| horizontalAperture | 5.952 | 3.84 | 3.84 | 3.84 |
| verticalAperture | 3.348 | 2.4 | 2.4 | 2.4 |
| horizontalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| verticalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| clippingRange | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) |

## Lens Distortion (OmniLensDistortionOpenCvPinholeAPI)

All cameras have the `OmniLensDistortionOpenCvPinholeAPI` schema applied. Distortion coefficients are zero (theoretical pinhole, no distortion).

| Parameter | Camera_rgb_imx378 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| omni:lensdistortion:model | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole |
| omni:lensdistortion:opencvPinhole:fx | 3072.64 | 804.59 | 804.59 | 804.59 |
| omni:lensdistortion:opencvPinhole:fy | 3072.64 | 804.59 | 804.59 | 804.59 |
| omni:lensdistortion:opencvPinhole:cx | 1920.0 | 640.0 | 640.0 | 640.0 |
| omni:lensdistortion:opencvPinhole:cy | 1080.0 | 400.0 | 400.0 | 400.0 |
| omni:lensdistortion:opencvPinhole:imageSize | (3840, 2160) | (1280, 800) | (1280, 800) | (1280, 800) |
| omni:lensdistortion:opencvPinhole:k1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k2 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k3 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k4 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k5 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k6 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p2 | 0.0 | 0.0 | 0.0 | 0.0 |

## Sensor Schema (OmniSensorAPI)

All camera prims have the `OmniSensorAPI` schema applied (Isaac Sim 6.0+ sensor schema) with `omni:sensor:marketName = "Luxonis_OAK_D_Pro_PoE"` and `omni:sensor:tickRate = 30.0` (DepthAI default frame rate). Remaining identification fields are left at schema defaults.

## Other Features

- USD stage units: meters (metersPerUnit = 1.0), Z-up — matches Isaac Sim stage conventions
- Platform: Intel Myriad X VPU (RVC2)
- Dimensions: 111 x 40 x 31.3 mm
- IMU: BNO086 (9-axis)
- Stereo Baseline: 75 mm
- Ideal Range: 0.8 m to 12 m
- Depth Accuracy: < 2% at 4 m
- Connectivity: Power over Ethernet (PoE)
- Active IR illumination for structured light in low-light conditions

# Datasheet

For the datasheet and full list of specifications, visit the [OAK-D Pro PoE product page](https://shop.luxonis.com/products/oak-d-pro-poe).

---

<!-- page: assets/Luxonis/OAK-D_Pro_W_PoE/OAK-D_Pro_W_PoE | OAK-D Pro W PoE (Certified) -->

# OAK-D Pro W PoE (Certified)

The [Luxonis OAK-D Pro W PoE](https://shop.luxonis.com/products/oak-d-pro-w-poe) is the wide-FOV variant of the OAK-D Pro PoE: an RVC2-generation stereo depth camera with wide-angle RGB and stereo optics, active IR illumination, 9-axis IMU (BNO086), and Power over Ethernet (PoE) connectivity. Suited for close-range robotics and applications requiring broader scene coverage.

---

<!-- page: assets/Luxonis/OAK-D_Pro_W_PoE/features | Features and Specification -->

# Features and Specification

## Camera Features

| Parameter | Camera_rgb_imx378 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| focalLength | 3.5467 | 1.6987 | 1.6987 | 1.6987 |
| focusDistance | 5.0 | 1.96 | 1.96 | 1.96 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | mono | mono |
| horizontalAperture | 5.952 | 3.84 | 3.84 | 3.84 |
| verticalAperture | 3.348 | 2.4 | 2.4 | 2.4 |
| horizontalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| verticalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| clippingRange | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) |

## Lens Distortion (OmniLensDistortionOpenCvPinholeAPI)

All cameras have the `OmniLensDistortionOpenCvPinholeAPI` schema applied. Distortion coefficients are zero (theoretical pinhole, no distortion).

| Parameter | Camera_rgb_imx378 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| omni:lensdistortion:model | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole |
| omni:lensdistortion:opencvPinhole:fx | 2288.17 | 566.22 | 566.22 | 566.22 |
| omni:lensdistortion:opencvPinhole:fy | 2288.17 | 566.22 | 566.22 | 566.22 |
| omni:lensdistortion:opencvPinhole:cx | 1920.0 | 640.0 | 640.0 | 640.0 |
| omni:lensdistortion:opencvPinhole:cy | 1080.0 | 400.0 | 400.0 | 400.0 |
| omni:lensdistortion:opencvPinhole:imageSize | (3840, 2160) | (1280, 800) | (1280, 800) | (1280, 800) |
| omni:lensdistortion:opencvPinhole:k1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k2 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k3 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k4 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k5 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k6 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p2 | 0.0 | 0.0 | 0.0 | 0.0 |

## Sensor Schema (OmniSensorAPI)

All camera prims have the `OmniSensorAPI` schema applied (Isaac Sim 6.0+ sensor schema) with `omni:sensor:marketName = "Luxonis_OAK_D_Pro_W_PoE"` and `omni:sensor:tickRate = 30.0` (DepthAI default frame rate). Remaining identification fields are left at schema defaults.

## Other Features

- USD stage units: meters (metersPerUnit = 1.0), Z-up — matches Isaac Sim stage conventions
- Platform: Intel Myriad X VPU (RVC2)
- Dimensions: 111 x 40 x 31.3 mm
- IMU: BNO086 (9-axis)
- Stereo Baseline: 75 mm
- Ideal Range: 0.2 m to 8 m
- Depth Accuracy: < 2% at 4 m
- Connectivity: Power over Ethernet (PoE)
- Wide-angle optics for close-range and broader coverage
- Active IR illumination for structured light in low-light conditions

# Datasheet

For the datasheet and full list of specifications, visit the [OAK-D Pro W PoE product page](https://shop.luxonis.com/products/oak-d-pro-w-poe).

---

<!-- page: assets/Luxonis/OAK-D_ToF/OAK-D_ToF | OAK-D ToF (Certified) -->

# OAK-D ToF (Certified)

The [Luxonis OAK-D ToF](https://docs.luxonis.com/hardware/products/oak-d-tof) is an RVC2-generation depth camera with Time-of-Flight (3D) and color stereo cameras (OV9782). This model does not include a dedicated RGB camera, instead providing dual depth sensing through both stereo disparity and Time-of-Flight methods.

---

<!-- page: assets/Luxonis/OAK-D_ToF/features | Features and Specification -->

# Features and Specification

## Camera Features

| Parameter | Camera_33d | Camera_left_ov9782 | Camera_right_ov9782 | Camera_pseudo_depth | Camera_pseudo_depth_tof |
| --- | --- | --- | --- | --- | --- |
| focalLength | 3.1991 | 2.2882 | 2.2882 | 2.2882 | 3.1991 |
| focusDistance | 5.0 | 1.96 | 1.96 | 1.96 | 5.0 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | mono | mono | mono |
| horizontalAperture | 4.480 | 3.840 | 3.840 | 3.840 | 4.480 |
| verticalAperture | 3.360 | 2.400 | 2.400 | 2.400 | 3.360 |
| horizontalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| verticalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| clippingRange | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) |

## Lens Distortion (OmniLensDistortionOpenCvPinholeAPI)

All cameras have the `OmniLensDistortionOpenCvPinholeAPI` schema applied. Distortion coefficients are zero (theoretical pinhole, no distortion).

| Parameter | Camera_33d | Camera_left_ov9782 | Camera_right_ov9782 | Camera_pseudo_depth | Camera_pseudo_depth_tof |
| --- | --- | --- | --- | --- | --- |
| omni:lensdistortion:model | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole |
| omni:lensdistortion:opencvPinhole:fx | 457.01 | 762.72 | 762.72 | 762.72 | 457.01 |
| omni:lensdistortion:opencvPinhole:fy | 457.01 | 762.72 | 762.72 | 762.72 | 457.01 |
| omni:lensdistortion:opencvPinhole:cx | 320.0 | 640.0 | 640.0 | 640.0 | 320.0 |
| omni:lensdistortion:opencvPinhole:cy | 240.0 | 400.0 | 400.0 | 400.0 | 240.0 |
| omni:lensdistortion:opencvPinhole:imageSize | (640, 480) | (1280, 800) | (1280, 800) | (1280, 800) | (640, 480) |
| omni:lensdistortion:opencvPinhole:k1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## Sensor Schema (OmniSensorAPI)

All camera prims have the `OmniSensorAPI` schema applied (Isaac Sim 6.0+ sensor schema) with `omni:sensor:marketName = "Luxonis_OAK_D_ToF"` and `omni:sensor:tickRate = 30.0` (DepthAI default frame rate). Remaining identification fields are left at schema defaults.

## Other Features

- USD stage units: meters (metersPerUnit = 1.0), Z-up — matches Isaac Sim stage conventions
- Platform: Intel Myriad X VPU (RVC2)
- IMU: Yes
- Stereo Baseline: 20 mm
- ToF Baseline (simulation): 0.5 mm
- Ideal Range (stereo): 0.3 m to 1 m
- Ideal Range (ToF): 0.2 m to 5 m
- Depth Accuracy (ToF): < 1% indoors, < 2% outdoors
- Dual depth sensing: stereo disparity-based and Time-of-Flight

# Datasheet

For the datasheet and full list of specifications, visit the [OAK-D ToF product page](https://docs.luxonis.com/hardware/products/oak-d-tof).

---

<!-- page: assets/Luxonis/OAK4-D/OAK4-D | OAK4-D (Certified) -->

# OAK4-D (Certified)

The [Luxonis OAK4-D](https://docs.luxonis.com/hardware/products/oak-4-d) is an RVC4-generation stereo depth camera powered by the Qualcomm QCS8550 AI SoC, featuring a 48MP RGB sensor (Sony IMX586), global-shutter stereo pair (OV9282), and 6-axis IMU with magnetometer. Built for high-performance robotics and industrial vision applications.

---

<!-- page: assets/Luxonis/OAK4-D/features | Features and Specification -->

# Features and Specification

## Camera Features

| Parameter | Camera_rgb_imx586 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| focalLength | 4.7442 | 2.4138 | 2.4138 | 2.4138 |
| focusDistance | 5.0 | 1.96 | 1.96 | 1.96 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | mono | mono |
| horizontalAperture | 6.400 | 3.84 | 3.84 | 3.84 |
| verticalAperture | 4.800 | 2.4 | 2.4 | 2.4 |
| horizontalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| verticalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| clippingRange | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) |

## Lens Distortion (OmniLensDistortionOpenCvPinholeAPI)

All cameras have the `OmniLensDistortionOpenCvPinholeAPI` schema applied. Distortion coefficients are zero (theoretical pinhole, no distortion).

| Parameter | Camera_rgb_imx586 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| omni:lensdistortion:model | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole |
| omni:lensdistortion:opencvPinhole:fx | 2965.12 | 804.59 | 804.59 | 804.59 |
| omni:lensdistortion:opencvPinhole:fy | 2965.12 | 804.59 | 804.59 | 804.59 |
| omni:lensdistortion:opencvPinhole:cx | 2000.0 | 640.0 | 640.0 | 640.0 |
| omni:lensdistortion:opencvPinhole:cy | 1500.0 | 400.0 | 400.0 | 400.0 |
| omni:lensdistortion:opencvPinhole:imageSize | (4000, 3000) | (1280, 800) | (1280, 800) | (1280, 800) |
| omni:lensdistortion:opencvPinhole:k1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k2 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k3 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k4 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k5 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k6 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p2 | 0.0 | 0.0 | 0.0 | 0.0 |

## Sensor Schema (OmniSensorAPI)

All camera prims have the `OmniSensorAPI` schema applied (Isaac Sim 6.0+ sensor schema) with `omni:sensor:marketName = "Luxonis_OAK4_D"` and `omni:sensor:tickRate = 30.0` (DepthAI default frame rate). Remaining identification fields are left at schema defaults.

## Other Features

- USD stage units: meters (metersPerUnit = 1.0), Z-up — matches Isaac Sim stage conventions
- Platform: Qualcomm QCS8550 AI SoC (RVC4)
- IMU: ICM-42688-P (6-axis) + AK09919C (magnetometer)
- Stereo Baseline: 75 mm
- Ideal Range: 0.6 m to 12 m
- Depth Accuracy: < 1.5% at 4 m
- RGB: Sony IMX586, 48MP Quad-Bayer, 4000x3000 binned output

# Datasheet

For the datasheet and full list of specifications, visit the [OAK4-D product page](https://docs.luxonis.com/hardware/products/oak-4-d).

---

<!-- page: assets/Luxonis/OAK4-D_Wide/OAK4-D_Wide | OAK4-D Wide (Certified) -->

# OAK4-D Wide (Certified)

The [Luxonis OAK4-D Wide](https://docs.luxonis.com/hardware/products/oak-4-d) is the wide-FOV variant of the OAK4-D: an RVC4-generation stereo depth camera powered by the Qualcomm QCS8550 AI SoC, featuring a 48MP RGB sensor (Sony IMX586), global-shutter stereo pair (OV9282), and 6-axis IMU with magnetometer. Designed for close-range and broader coverage applications.

---

<!-- page: assets/Luxonis/OAK4-D_Wide/features | Features and Specification -->

# Features and Specification

## Camera Features

| Parameter | Camera_rgb_imx586 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| focalLength | 3.3137 | 1.6987 | 1.6987 | 1.6987 |
| focusDistance | 5.0 | 1.96 | 1.96 | 1.96 |
| fStop | 0.0 | 0.0 | 0.0 | 0.0 |
| projection | perspective | perspective | perspective | perspective |
| stereoRole | mono | mono | mono | mono |
| horizontalAperture | 6.400 | 3.84 | 3.84 | 3.84 |
| verticalAperture | 4.800 | 2.4 | 2.4 | 2.4 |
| horizontalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| verticalApertureOffset | 0.0 | 0.0 | 0.0 | 0.0 |
| clippingRange | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) | (0.01, 100.0) |

## Lens Distortion (OmniLensDistortionOpenCvPinholeAPI)

All cameras have the `OmniLensDistortionOpenCvPinholeAPI` schema applied. Distortion coefficients are zero (theoretical pinhole, no distortion).

| Parameter | Camera_rgb_imx586 | Camera_left_ov9282 | Camera_right_ov9282 | Camera_pseudo_depth |
| --- | --- | --- | --- | --- |
| omni:lensdistortion:model | opencvPinhole | opencvPinhole | opencvPinhole | opencvPinhole |
| omni:lensdistortion:opencvPinhole:fx | 2071.06 | 566.22 | 566.22 | 566.22 |
| omni:lensdistortion:opencvPinhole:fy | 2071.06 | 566.22 | 566.22 | 566.22 |
| omni:lensdistortion:opencvPinhole:cx | 2000.0 | 640.0 | 640.0 | 640.0 |
| omni:lensdistortion:opencvPinhole:cy | 1500.0 | 400.0 | 400.0 | 400.0 |
| omni:lensdistortion:opencvPinhole:imageSize | (4000, 3000) | (1280, 800) | (1280, 800) | (1280, 800) |
| omni:lensdistortion:opencvPinhole:k1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k2 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k3 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k4 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k5 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:k6 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p1 | 0.0 | 0.0 | 0.0 | 0.0 |
| omni:lensdistortion:opencvPinhole:p2 | 0.0 | 0.0 | 0.0 | 0.0 |

## Sensor Schema (OmniSensorAPI)

All camera prims have the `OmniSensorAPI` schema applied (Isaac Sim 6.0+ sensor schema) with `omni:sensor:marketName = "Luxonis_OAK4_D_Wide"` and `omni:sensor:tickRate = 30.0` (DepthAI default frame rate). Remaining identification fields are left at schema defaults.

## Other Features

- USD stage units: meters (metersPerUnit = 1.0), Z-up — matches Isaac Sim stage conventions
- Platform: Qualcomm QCS8550 AI SoC (RVC4)
- IMU: ICM-42688-P (6-axis) + AK09919C (magnetometer)
- Stereo Baseline: 75 mm
- Ideal Range: 0.2 m to 8 m
- Depth Accuracy: < 2% at 3.5 m
- RGB: Sony IMX586, 48MP Quad-Bayer, 4000x3000 binned output
- Wide-angle optics for close-range and broader coverage

# Datasheet

For the datasheet and full list of specifications, visit the [OAK4-D Wide product page](https://docs.luxonis.com/hardware/products/oak-4-d).

---

<!-- page: assets/Realsense/D455/D455 | Realsense D455 (Certified) -->

# Realsense D455 (Certified)

The [Realsense D455](https://realsenseai.com/products/real-sense-depth-camera-d455f) consists of multiple RGB and depth image sensors and a 6-axis IMU.

## Features and Specification

**Other Features**

- Dimensions: 124 mm (length) by 25 mm (depth) by 29 mm (height)
- IMU: Bosch BM1055
- Ideal Range: 0.6m to 6m
- Minimum Depth Distance at Max resolution: 52cm
- Depth accuracy: under 2% at 4m

ℹ️ **Note** For the datasheet and full list of specifications, visit the [D455 product page](https://realsenseai.com/products/real-sense-depth-camera-d455f).

---

<!-- page: assets/Realsense/D457/D457 | Realsense D457 -->

# Realsense D457

The [Realsense D457](https://www.realsenseai.com/products/d457-gmsl-fakra/) is a ruggedized, IP65-rated stereo depth camera featuring a GMSL/FAKRA interface for secure, long-distance high-bandwidth connectivity. It utilizes the same optical module as the D455 and is designed for autonomous mobile robots (AMRs) and automotive infotainment.

## Features and Specification

**Other Features**

- Dimensions: 124 mm (length) by 36 mm (depth) by 29 mm (height)
- Environment: Indoor/Outdoor (IP65 Rated)
- Vision Processor: Vision Processor D4 Board V5
- Sensors: Global Shutter (Depth and RGB)
- Depth FOV: 87° × 58° (Resolution up to 1280 × 720 at 90 fps)
- RGB FOV: 90° × 65° (Resolution up to 1280 × 800 at 60 fps)
- Minimum Depth Distance: 26-52 cm
- Connectors: GMSL/FAKRA (Maxim Integrated), USB-C
- IMU: Built-in 6-axis IMU

ℹ️ **Note** For the full datasheet, visit the [D457 Datasheet](https://www.realsenseai.com/wp-content/uploads/2023/01/Intel-RealSense-D457-Datasheet-January2023.pdf).

---

<!-- page: assets/Realsense/D555/D555 | Realsense D555 -->

# Realsense D555

The [Realsense D555](https://www.realsenseai.com/products/d555-poe/) is a ruggedized, IP65-rated stereo depth camera designed for industrial and outdoor environments. It features the new RealSense Vision SoC V5, on-chip Power over Ethernet (PoE), and global shutter sensors for both RGB and Depth.

## Features and Specification

**Other Features**

- Dimensions: 167 mm (length) by 42 mm (depth) by 48 mm (height)
- Environment: Indoor/Outdoor (IP65 Rated)
- Vision Processor: RealSense Vision SoC V5
- Sensors: Global Shutter (Depth and RGB)
- Depth FOV: 87° × 58° (Resolution up to 1280 × 720 at 90 fps)
- RGB FOV: 90° × 65° (Resolution up to 1280 × 800 at 60 fps)
- Minimum Depth Distance: 26-52 cm
- Connectors: PoE (RJ45), USB-C (Power/Data), GMSL/FAKRA, External HW Sync via USB
- Native ROS Support: Powered by SafeDDS (ISO 26262-certified) and interoperable with Fast DDS, enabling plug-and-play ROS 2 streaming over Ethernet without additional installation.

ℹ️ **Note** For the full datasheet, visit the [D555 Datasheet](https://www.realsenseai.com/wp-content/uploads/2025/08/D555-Datasheet-v1.1.pdf).

---

<!-- page: assets/SICK/Inspector83x/features | assets/SICK/Inspector83x/features -->

This sensor should be used with a resolution of 2464 x 2048 px (5.1 MP) or 1232 x 1024 px (1.3 MP) and a maximum frequency of 30 Hz.

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Focal length |
| --- | --- |
| Profile01 | 8 mm |
| Profile02 | 12 mm |
| Profile03 | 16 mm |
| Profile04 | 25 mm |

**Note**

For the datasheet and full list of specifications, visit the [Inspector83x product page](https://www.sick.com/Inspector83x).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including the integrated lighting), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/InspectorP61x/features | assets/SICK/InspectorP61x/features -->

This sensor should be used with a resolution of 1280 x 960 px (1.2 MP) and a maximum frequency of 40 Hz.

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Focal length |
| --- | --- |
| Profile01 | 6 mm |
| Profile02 | 12 mm |

**Note**

For the datasheet and full list of specifications, visit the [InspectorP61x product page](https://www.sick.com/InspectorP61x).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including the integrated lighting), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/LMS4000/features | LMS4111R -->

Select the `Product` variant on the default prim first, using the product name above each table. Then select the exact `Profile` value from that product’s table. Only the listed combinations are supported.

# LMS4111R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01_3p0m_0p0833deg | 3.0 m | 0.0833° | 10.0 mW | 600 Hz |

# LMS4121R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01_3p0m_0p0833deg | 3.0 m | 0.0833° | 13.5mW | 600 Hz |

# LMS4124R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01_5p5m_0p0833deg | 5.5 m | 0.0833° | 13.5mW | 600 Hz |

**Note**

For the datasheet and full list of specifications, visit the [LMS4000 product page](http://www.sick.com/lms4000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/LMS5xx/features | LMS5xxExtendedRange -->

Select the `Product` variant on the default prim first, using the product name above each table. Then select the exact `Profile` value from that product’s table. Only the listed combinations are supported.

# LMS5xxExtendedRange

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00_25Hz_0p1667deg | 25 Hz | 0.1667° |
| Profile01_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile02_35Hz_0p25deg | 35 Hz | 0.25° |
| Profile03_35Hz_0p5deg | 35 Hz | 0.5° |
| Profile04_50Hz_0p3333deg | 50 Hz | 0.3333° |
| Profile05_50Hz_0p5deg | 50 Hz | 0.5° |
| Profile06_75Hz_0p5deg | 75 Hz | 0.5° |
| Profile07_75Hz_1p0deg | 75 Hz | 1.0° |
| Profile08_100Hz_0p667deg | 100 Hz | 0.667° |
| Profile09_100Hz_1p0deg | 100 Hz | 1.0° |
| Profile10_50Hz_0p1667deg | 50 Hz | 0.1667° |
| Profile11_75Hz_0p25deg | 75 Hz | 0.25° |
| Profile12_100Hz_0p1667deg | 100 Hz | 0.1667° |
| Profile13_100Hz_0p3333deg | 100 Hz | 0.3333° |
| Profile14_100Hz_0p5deg | 100 Hz | 0.5° |
| Profile15_25Hz_0p083deg | 25 Hz | 0.083° |
| Profile16_25Hz_0p042deg | 25 Hz | 0.042° |

# LMS5xxLiteHR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile03_35Hz_0p5deg | 35 Hz | 0.5° |
| Profile05_50Hz_0p5deg | 50 Hz | 0.5° |
| Profile06_75Hz_0p5deg | 75 Hz | 0.5° |
| Profile07_75Hz_1p0deg | 75 Hz | 1.0° |

# LMS5xxLiteSR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile03_35Hz_0p5deg | 35 Hz | 0.5° |
| Profile05_50Hz_0p5deg | 50 Hz | 0.5° |
| Profile06_75Hz_0p5deg | 75 Hz | 0.5° |
| Profile07_75Hz_1p0deg | 75 Hz | 1.0° |

# LMS5xxProHR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00_25Hz_0p1667deg | 25 Hz | 0.1667° |
| Profile01_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile02_35Hz_0p25deg | 35 Hz | 0.25° |
| Profile03_35Hz_0p5deg | 35 Hz | 0.5° |
| Profile04_50Hz_0p3333deg | 50 Hz | 0.3333° |
| Profile05_50Hz_0p5deg | 50 Hz | 0.5° |
| Profile06_75Hz_0p5deg | 75 Hz | 0.5° |
| Profile07_75Hz_1p0deg | 75 Hz | 1.0° |
| Profile08_100Hz_0p667deg | 100 Hz | 0.667° |
| Profile09_100Hz_1p0deg | 100 Hz | 1.0° |
| Profile10_50Hz_0p1667deg | 50 Hz | 0.1667° |
| Profile11_75Hz_0p25deg | 75 Hz | 0.25° |
| Profile12_100Hz_0p1667deg | 100 Hz | 0.1667° |
| Profile13_100Hz_0p3333deg | 100 Hz | 0.3333° |
| Profile14_100Hz_0p5deg | 100 Hz | 0.5° |
| Profile15_25Hz_0p083deg | 25 Hz | 0.083° |
| Profile16_25Hz_0p042deg | 25 Hz | 0.042° |

# LMS5xxProSR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00_25Hz_0p1667deg | 25 Hz | 0.1667° |
| Profile01_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile02_35Hz_0p25deg | 35 Hz | 0.25° |
| Profile03_35Hz_0p5deg | 35 Hz | 0.5° |
| Profile04_50Hz_0p3333deg | 50 Hz | 0.3333° |
| Profile05_50Hz_0p5deg | 50 Hz | 0.5° |
| Profile06_75Hz_0p5deg | 75 Hz | 0.5° |
| Profile07_75Hz_1p0deg | 75 Hz | 1.0° |
| Profile08_100Hz_0p667deg | 100 Hz | 0.667° |
| Profile09_100Hz_1p0deg | 100 Hz | 1.0° |
| Profile10_50Hz_0p1667deg | 50 Hz | 0.1667° |
| Profile11_75Hz_0p25deg | 75 Hz | 0.25° |
| Profile12_100Hz_0p1667deg | 100 Hz | 0.1667° |
| Profile13_100Hz_0p3333deg | 100 Hz | 0.3333° |
| Profile14_100Hz_0p5deg | 100 Hz | 0.5° |
| Profile15_25Hz_0p083deg | 25 Hz | 0.083° |
| Profile16_25Hz_0p042deg | 25 Hz | 0.042° |

**Note**

For the datasheet and full list of specifications, visit the [LMS5xx product page](http://www.sick.com/lms5xx).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/LRS4000/features | assets/SICK/LRS4000/features -->

Select the `Profile` variant on the default prim using an exact value from the table below.

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_12p5Hz_0p04deg | 12.5 Hz | 0.04° |
| Profile02_12p5Hz_0p06deg | 12.5 Hz | 0.06° |
| Profile04_12p5Hz_0p1deg | 12.5 Hz | 0.1° |
| Profile05_12p5Hz_0p12deg | 12.5 Hz | 0.12° |
| Profile11_12p5Hz_0p02deg | 12.5 Hz | 0.02° |
| Profile31_12p5Hz_0p24deg | 12.5 Hz | 0.24° |
| Profile32_12p5Hz_0p12deg | 12.5 Hz | 0.12° |
| Profile33_12p5Hz_0p08deg | 12.5 Hz | 0.08° |
| Profile35_12p5Hz_0p04deg | 12.5 Hz | 0.04° |
| Profile61_25Hz_0p08deg | 25 Hz | 0.08° |
| Profile62_25Hz_0p12deg | 25 Hz | 0.12° |
| Profile64_25Hz_0p2deg | 25 Hz | 0.2° |
| Profile65_25Hz_0p24deg | 25 Hz | 0.24° |
| Profile71_25Hz_0p04deg | 25 Hz | 0.04° |
| Profile91_25Hz_0p48deg | 25 Hz | 0.48° |
| Profile92_25Hz_0p24deg | 25 Hz | 0.24° |
| Profile93_25Hz_0p16deg | 25 Hz | 0.16° |
| Profile95_25Hz_0p08deg | 25 Hz | 0.08° |

**Note**

For the datasheet and full list of specifications, visit the [LRS4000 product page](https://www.sick.com/LRS4000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/MRS1000/features | assets/SICK/MRS1000/features -->

Select the `Profile` variant on the default prim using an exact value from the table below.

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_12p5Hz_0p25deg | 12.5 Hz | 0.25° |
| Profile02_6p25Hz_0p125deg | 6.25 Hz | 0.125° |
| Profile03_3p125Hz_0p0625deg | 3.125 Hz | 0.0625° |

**Note** For the datasheet and full list of specifications, visit the [MRS1000 product page](https://www.sick.com/MRS1000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/microScan3/features | assets/SICK/microScan3/features -->

Select the `Profile` variant on the default prim using an exact value from the table below.

| Profile | Protective field range | Scan frequency |
| --- | --- | --- |
| Profile01_4p0m_33p3Hz | 4.0 m | 33.3 Hz |
| Profile02_4p0m_25p0Hz | 4.0 m | 25.0 Hz |
| Profile03_5p5m_33p3Hz | 5.5 m | 33.3 Hz |
| Profile04_5p5m_25p0Hz | 5.5 m | 25.0 Hz |
| Profile05_9p0m_25p0Hz | 9.0 m | 25.0 Hz |
| Profile06_9p0m_20p0Hz | 9.0 m | 20.0 Hz |

**Note**

For the datasheet and full list of specifications, visit the [microScan3 product page](https://www.sick.com/microScan3).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including definition and evaluation of safety fields), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/multiScan100/features | multiScan136 -->

Select the `Product` variant on the default prim first, using the product name above each table. Then select the exact `Profile` value from that product’s table. Only the listed combinations are supported.

# multiScan136

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_20Hz_0p125deg | 20 Hz | 0.125° |

# multiScan165

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_20Hz_0p5deg | 20 Hz | 0.5° |

# multiScan165S

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_20Hz_0p5deg | 20 Hz | 0.5° |

# multiScan166

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_20Hz_0p125deg | 20 Hz | 0.125° |

**Note**

For the datasheet and full list of specifications, visit the [multiScan100 product page](http://www.sick.com/multiScan100).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/picoScan100/features | picoScan120 -->

Select the `Product` variant on the default prim first, using the product name above each table. Then select the exact `Profile` value from that product’s table. Only the listed combinations are supported.

# picoScan120

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile03_20Hz_0p1deg | 20 Hz | 0.1° |

# picoScan150Core

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile02_15Hz_0p33deg | 15 Hz | 0.33° |
| Profile05_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile11_15Hz_1p0deg | 15 Hz | 1.0° |

# picoScan150Prime

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_15Hz_0p5deg | 15 Hz | 0.5° |
| Profile02_15Hz_0p33deg | 15 Hz | 0.33° |
| Profile03_20Hz_0p1deg | 20 Hz | 0.1° |
| Profile04_20Hz_0p25deg | 20 Hz | 0.25° |
| Profile05_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile06_30Hz_0p1deg | 30 Hz | 0.1° |
| Profile07_40Hz_0p25deg | 40 Hz | 0.25° |
| Profile08_50Hz_0p25deg | 50 Hz | 0.25° |
| Profile09_15Hz_0p05deg | 15 Hz | 0.05° |
| Profile10_40Hz_0p125deg | 40 Hz | 0.125° |
| Profile11_15Hz_1p0deg | 15 Hz | 1.0° |

# picoScan150Pro

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01_15Hz_0p5deg | 15 Hz | 0.5° |
| Profile02_15Hz_0p33deg | 15 Hz | 0.33° |
| Profile03_20Hz_0p1deg | 20 Hz | 0.1° |
| Profile04_20Hz_0p25deg | 20 Hz | 0.25° |
| Profile05_25Hz_0p25deg | 25 Hz | 0.25° |
| Profile06_30Hz_0p1deg | 30 Hz | 0.1° |
| Profile07_40Hz_0p25deg | 40 Hz | 0.25° |
| Profile08_50Hz_0p25deg | 50 Hz | 0.25° |
| Profile09_15Hz_0p05deg | 15 Hz | 0.05° |
| Profile10_40Hz_0p125deg | 40 Hz | 0.125° |
| Profile11_15Hz_1p0deg | 15 Hz | 1.0° |

**Note**

For the datasheet and full list of specifications, visit the [picoScan100 product page](http://www.sick.com/picoScan100).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/safeVisionary2/features | Visualization of Fields -->

This depth sensor should be used with a resolution of 512 x 424 px (0.2 MP) and a maximum frequency of 30 Hz.

To obtain depth values, use the [`distance_to_camera` annotator](https://docs.omniverse.nvidia.com/kit/docs/omni_replicator/latest/source/extensions/omni.replicator.core/docs/API.html#distance-to-camera).

# Visualization of Fields

In order to visualize the different volumes (fields) in which safety relevant features may be implemented, this model includes 3D models of these 3D volumes. To switch between different fields, use the Variant Set “Field” defined on the default prim. The meaning of these fields can be found on the [product page](https://www.sick.com/safeVisionary2). The most important information is summarized in the table below:

| Field | Name | Opening angle | Range |
| --- | --- | --- | --- |
| Field00 | None | - | - |
| Field01 | Protective Field, Hand | 68° × 42° | 1 m |
| Field02 | Protective Field, Arm | 68° × 42° | 1.6 m |
| Field03 | Protective Field, Leg/Body | 68° × 42° | 2 m |
| Field04 | Protective Field, Extended Range | 68° × 42° | 4 m |
| Field05 | Contour Detection Field, Hand | 68° × 58° | 1 m |
| Field06 | Contour Detection Field, Arm | 68° × 58° | 1.6 m |
| Field07 | Contour Detection Field, Leg/Body/Gap 40 cm | 68° × 58° | 2 m |
| Field08 | Contour Detection Field, Extended Range/Gap 100 cm | 68° × 58° | 4 m |
| Field09 | Warning Field | 68° × 58° | 7.37 m |
| Field10 | Field of View: Measurement Data | 68° × 58° | 16 m |

**Note**

For the datasheet and full list of specifications, visit the [safeVisionary2 product page](https://www.sick.com/safeVisionary2).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including a noise model and the intensity data), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/Synaptics/CTS0.0/CTS0.0 | Capacitive Tactile Sensor (CTS) Module v1.0 -->

# Capacitive Tactile Sensor (CTS) Module v1.0

Synaptics provides an Isaac Sim model and extension for simulating their Capacitive Tactile Sensor (CTS) modules. These modules provide a high-performance tactile solution for robotics applications, powered by the [Synaptics SN6012T capacitive sensing controller](https://www.synaptics.com/products/touch-controllers).

For usage in Isaac Sim, please follow the instructions in the [Synaptics Tactile Simulation Platform repository](https://github.com/synaptics-public/synaptics-tactile-newton).

---

<!-- page: assets/Texas_Instruments/IWRL6432AOP/IWRL6432AOP | IWRL6432AOP -->

# IWRL6432AOP

[Texas Instruments IWRL6432AOP](https://www.ti.com/product/IWRL6432AOP) is a single-chip, low-power industrial mmWave radar sensor operating in the 57 GHz to 63.5 GHz band with an integrated Antenna-On-Package (AOP). Built on TI’s 45nm RF CMOS process, the device combines an FMCW transceiver, ARM Cortex-M4F application processor, hardware accelerator, and on-package antennas into an extremely compact form factor. It is designed for applications such as building and factory automation, commercial and residential security, presence and motion detection, and gesture recognition for human-machine interfaces.
