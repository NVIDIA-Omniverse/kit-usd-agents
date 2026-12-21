# Isaac Sim Assets

Source: Isaac Sim 6.1.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.1.0/)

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
- Features and Specification
- Features and Specification
- Features and Specification
- Features and Specification
- Features and Specification
- Features and Specification
- Features and Specification
- Features and Specification
- Features and Specification
- Features and Specification
- Capacitive Tactile Sensor (CTS) Module v1.0
- IWRL6432AOP

<!-- page: assets/usd_assets_overview | Isaac Sim Assets -->

# Isaac Sim Assets

The [Content Browser](Browsers.md) provides the assets and supporting files included with Isaac Sim, including URDF files, configuration files, and policy binaries. Open **Window > Browsers > Content** to browse the installed catalog.

Use [SimReady Explorer](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_browser-extensions/simready-explorer.html) to browse simulation-ready assets and inspect their metadata.

Download the sample content with the [Latest Release](Installation.md), then store it on a local disk or Nucleus server. Unless noted otherwise, every path in this catalog is relative to the asset root in the `persistent.isaac.asset_root.default` setting. See [Local asset packs](Installation.md).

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

The [Omniverse Activity UI](https://docs.omniverse.nvidia.com/kit/docs/omni.activity.ui) shows progress while assets load.

Enable the `omni.activity.ui` extension in **Window > Extensions**, or launch Isaac Sim with `--enable omni.activity.ui`. Before you load a USD asset, open **Window > Utilities > Activity Progress** to monitor its dependencies.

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

NVIDIA Isaac Sim supports wheeled, holonomic, quadruped, humanoid, manipulator, mobile manipulator, simple reference, and aerial robots. Find them in the Content Browser under `Isaac Sim/Robots`.

## Robot families

14assets

Wheeled

14 assets

Differential-drive and other wheeled mobile robots grouped by manufacturer.

[Wheeled, 14 assets, Differential-drive and other wheeled mobile robots grouped by manufacturer.](Isaac_Sim_Assets.md)

70assets

Manipulator

70 assets

Robot arms, hands, and grippers grouped by manufacturer.

[Manipulator, 70 assets, Robot arms, hands, and grippers grouped by manufacturer.](Isaac_Sim_Assets.md)

14assets

Humanoid

14 assets

Humanoid robots grouped by manufacturer and available variant.

[Humanoid, 14 assets, Humanoid robots grouped by manufacturer and available variant.](Isaac_Sim_Assets.md)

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

4assets

Mobile Manipulator

4 assets

Mobile platforms with integrated manipulators.

[Mobile Manipulator, 4 assets, Mobile platforms with integrated manipulators.](Isaac_Sim_Assets.md)

## Multiphysics Robots

A growing subset of the robot assets has also been transformed into multiphysics-ready variants that live in a parallel `Isaac Sim/Robots_Multiphysics` folder, mirroring the directory layout of `Isaac Sim/Robots`. These transformed assets follow the [Asset Structure](Asset_Structure.md) guidelines and contain only neutral physics primitives, so they can be loaded by the Newton physics backend without PhysX-specific schema contamination.

For each robot in the catalog that has been transformed, a **Multiphysics USD Path** is listed alongside the original **USD Path** (relative to the `Isaac Sim/Robots_Multiphysics` folder). A listed path means a transformed asset exists; it does not by itself mean the asset is ready for every workflow. Entries marked with have been verified to behave like the original robot; unmarked entries are still undergoing validation and may exhibit issues.

Users are encouraged to start migrating their workflows to the multiphysics assets. Once conversion and validation is complete across the full catalog, the multiphysics variants will replace the original assets in a future release.

## Monitor asset loading

The [Omniverse Activity UI](https://docs.omniverse.nvidia.com/kit/docs/omni.activity.ui) shows progress while robot assets load.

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

2assets

Clearpath

2 assets

Browse Clearpath wheeled robots and their available variants.

[Clearpath, 2 assets, Browse Clearpath wheeled robots and their available variants.](Isaac_Sim_Assets.md)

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
Turtlebot/Turtlebot3/turtlebot3_burger.usd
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

**License:** Email confirmation: [Jetbot 3D drawing](http://www.waveshare.net/w/upload/4/49/Jetbot_3D_Drawing.zip)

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
Fanuc/crx10ial_l/crx10ial_l.usd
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
Addverb/Syncro5.usd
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
Addverb/Syncro10.usd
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
Mecademic/meca500.usd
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

1asset

Agibot

1 asset

Browse Agibot humanoid robots and their available variants.

[Agibot, 1 asset, Browse Agibot humanoid robots and their available variants.](Isaac_Sim_Assets.md)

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

## Agibot

[Agibot](Isaac_Sim_Assets.md)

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

**License:** [BSD-3](https://github.com/orgs/clearpathrobotics/repositories?q=dingo)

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

**License:** [BSD-3](https://github.com/orgs/clearpathrobotics/repositories?q=dingo)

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

## Galbot

[Galbot](Isaac_Sim_Assets.md)

galbot_g1

**Asset details**

**USD Path:**

```text
Galbot/galbot/g1.usd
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

## Sensor families

11models

Camera

11 models

RGB, stereo, and fisheye cameras from Leopard Imaging, Sensing, and SICK.

[Camera, 11 models, RGB, stereo, and fisheye cameras from Leopard Imaging, Sensing, and SICK.](Isaac_Sim_Assets.md)

16models

Depth

16 models

Stereo, time-of-flight, and structured-light depth cameras from five manufacturers.

[Depth, 16 models, Stereo, time-of-flight, and structured-light depth cameras from five manufacturers.](Isaac_Sim_Assets.md)

25models

RTX Lidar

25 models

Rotary and solid-state lidar digital twins, certified profiles, and USD variants.

[RTX Lidar, 25 models, Rotary and solid-state lidar digital twins, certified profiles, and USD variants.](Isaac_Sim_Assets.md)

1model

RTX Radar

1 model

Millimeter-wave radar digital twins and modeled hardware characteristics.

[RTX Radar, 1 model, Millimeter-wave radar digital twins and modeled hardware characteristics.](Isaac_Sim_Assets.md)

2models

Tactile

2 models

Multi-channel proximity, force, direction, and raw-capacitance sensing, plus per-taxel force arrays.

[Tactile, 2 models, Multi-channel proximity, force, direction, and raw-capacitance sensing, plus per-taxel force arrays.](Isaac_Sim_Assets.md)

2models

IMU

2 models

Automotive accelerometer and gyroscope models from STMicroelectronics.

[IMU, 2 models, Automotive accelerometer and gyroscope models from STMicroelectronics.](Isaac_Sim_Assets.md)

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

2models

Leopard Imaging

2 models

Hawk stereo and Owl fisheye camera digital twins.

[Leopard Imaging, 2 models, Hawk stereo and Owl fisheye camera digital twins.](Isaac_Sim_Assets.md)

7models

Sensing

7 models

Automotive RGB camera modules with certified configurations.

[Sensing, 7 models, Automotive RGB camera modules with certified configurations.](Isaac_Sim_Assets.md)

2models

SICK

2 models

Inspector machine-vision camera digital twins.

[SICK, 2 models, Inspector machine-vision camera digital twins.](Isaac_Sim_Assets.md)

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

### Features and Specification

This sensor should be used with a resolution of 2464 x 2048 px (5.1 MP) or 1232 x 1024 px (1.3 MP) and a maximum frequency of 30 Hz.

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Focal length |
| --- | --- |
| Profile01 | 8 mm |
| Profile02 | 12 mm |
| Profile03 | 16 mm |
| Profile04 | 25 mm |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [Inspector83x product page](https://www.sick.com/Inspector83x).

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

### Features and Specification

This sensor should be used with a resolution of 1280 x 960 px (1.2 MP) and a maximum frequency of 40 Hz.

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Focal length |
| --- | --- |
| Profile01 | 6 mm |
| Profile02 | 12 mm |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [InspectorP61x product page](https://www.sick.com/InspectorP61x).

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

3models

RealSense

3 models

Stereo and time-of-flight RealSense camera models.

[RealSense, 3 models, Stereo and time-of-flight RealSense camera models.](Isaac_Sim_Assets.md)

4models

Orbbec

4 models

Gemini and Femto depth camera digital twins.

[Orbbec, 4 models, Gemini and Femto depth camera digital twins.](Isaac_Sim_Assets.md)

5models

Luxonis

5 models

OAK stereo and time-of-flight camera models.

[Luxonis, 5 models, OAK stereo and time-of-flight camera models.](Isaac_Sim_Assets.md)

2models

SICK

2 models

Visionary time-of-flight camera digital twins.

[SICK, 2 models, Visionary time-of-flight camera digital twins.](Isaac_Sim_Assets.md)

2models

Stereolabs

2 models

ZED stereo camera models and variants.

[Stereolabs, 2 models, ZED stereo camera models and variants.](Isaac_Sim_Assets.md)

## RealSense

[RealSense](Isaac_Sim_Assets.md)

Realsense D455 (Certified by Realsense)

**Asset details**

**USD Path:**

```text
Realsense/D455/rsd455.usd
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
Realsense/D457/rsd457.usd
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
Realsense/D555/rsd555.usd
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
Orbbec/Gemini 2/orbbec_gemini2_V1.0.usd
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

The [Luxonis OAK4-D](https://shop.luxonis.com/products/oak4-d) is an RVC4-generation stereo depth camera powered by the Qualcomm QCS8550 AI SoC, featuring a 48MP RGB sensor (Sony IMX586), global-shutter stereo pair (OV9282), and 6-axis IMU with magnetometer. Built for high-performance robotics and industrial vision applications.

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

For the datasheet and full list of specifications, visit the [OAK4-D product page](https://shop.luxonis.com/products/oak4-d).

OAK4-D Wide (Certified by Luxonis)

**Asset details**

**USD Path:**

```text
Luxonis/OAK4-D_Wide/oak4_d_wide.usd
```

### OAK4-D Wide (Certified)

The [Luxonis OAK4-D Wide](https://shop.luxonis.com/products/oak4-d-wide) is the wide-FOV variant of the OAK4-D: an RVC4-generation stereo depth camera powered by the Qualcomm QCS8550 AI SoC, featuring a 48MP RGB sensor (Sony IMX586), global-shutter stereo pair (OV9282), and 6-axis IMU with magnetometer. Designed for close-range and broader coverage applications.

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

For the datasheet and full list of specifications, visit the [OAK4-D Wide product page](https://shop.luxonis.com/products/oak4-d-wide).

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

The [Luxonis OAK-D ToF](https://shop.luxonis.com/products/oak-d-tof) is an RVC2-generation depth camera with Time-of-Flight (3D) and color stereo cameras (OV9782). This model does not include a dedicated RGB camera, instead providing dual depth sensing through both stereo disparity and Time-of-Flight methods.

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

For the datasheet and full list of specifications, visit the [OAK-D ToF product page](https://shop.luxonis.com/products/oak-d-tof).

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

### Features and Specification

This depth sensor should be used with a resolution of 512 x 424 px (0.2 MP) and a maximum frequency of 30 Hz.

In order to obtain the depth values, use e.g. the depth_to_camera annotator described [here](https://docs.omniverse.nvidia.com/py/replicator/latest/source/extensions/omni.replicator.core/docs/API.html#distance-to-camera).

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

ℹ️ **Note** For the datasheet and full list of specifications, visit the [safeVisionary2 product page](https://www.sick.com/safeVisionary2).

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

In order to obtain the depth values, use e.g. the depth_to_camera annotator described [here](https://docs.omniverse.nvidia.com/py/replicator/latest/source/extensions/omni.replicator.core/docs/API.html#distance-to-camera).

ℹ️ **Note** For the datasheet and full list of specifications, visit the [Visionary-T Mini product page](https://www.sick.com/visionary-t_mini).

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

ZED X Mini (Certified by Stereolabs)

**Asset details**

**USD Path:**

```text
Stereolabs/ZED_X_mini/ZED_X_Mini.usd
```

The [ZED X Mini Stereo Camera](https://www.stereolabs.com/zed-x/) from Stereolabs consists of two 1200p 60fps RGB image sensors and a 6-axis IMU, all simulated in the NVIDIA Isaac Sim.

Features and Specification

| name | CameraRight | CameraLeft |
| --- | --- | --- |
| focalLength | 2.2079999446868896 | 2.2079999446868896 |
| focusDistance | 28.0 | 28.0 |
| fStop | 0.0 | 0.0 |
| projection | perspective | perspective |
| stereoRole | right | left |
| horizontalAperture | 5.760000228881836 | 5.760000228881836 |
| verticalAperture | 3.240000009536743 | 3.240000009536743 |
| clippingRange | (0.01 100000) | (0.01 100000) |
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

- Dimensions: 93.6 mm (length) by 31.8 mm (depth) by 36.7 mm (height)
- Operating Temperature: -20C to 55C

IMU to ZED X Mini transformation in Isaac Sim

| Transformation | x | y | z |
| --- | --- | --- | --- |
| Rotation (degrees) | -90.0 | 0.0 | 0.0 |
| Translation (meters) | 0.06 | -0.0 | 0.00185 |

**Note**

For the datasheet and full list of specifications, visit the [ZED X Mini datasheet](https://www.stereolabs.com/datasheets), for usage in Isaac Sim, see [Stereolabs Documentation](https://www.stereolabs.com/docs/isaac-sim).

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

4models

NVIDIA

4 models

Example rotary and solid-state lidar configurations.

[NVIDIA, 4 models, Example rotary and solid-state lidar configurations.](Isaac_Sim_Assets.md)

1model

HESAI

1 model

XT32 SD10 spinning lidar digital twin.

[HESAI, 1 model, XT32 SD10 spinning lidar digital twin.](Isaac_Sim_Assets.md)

4models

Ouster

4 models

OS0, OS1, OS2, and VLS-128 models with configurable profiles.

[Ouster, 4 models, OS0, OS1, OS2, and VLS-128 models with configurable profiles.](Isaac_Sim_Assets.md)

13models

SICK

13 models

Industrial, safety, and multi-layer lidar models and variants.

[SICK, 13 models, Industrial, safety, and multi-layer lidar models and variants.](Isaac_Sim_Assets.md)

1model

SLAMTEC

1 model

RPLIDAR S2E compact rotary lidar digital twin.

[SLAMTEC, 1 model, RPLIDAR S2E compact rotary lidar digital twin.](Isaac_Sim_Assets.md)

2models

ZVISION

2 models

ML-30S and ML-XS solid-state lidar models.

[ZVISION, 2 models, ML-30S and ML-XS solid-state lidar models.](Isaac_Sim_Assets.md)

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

[HESAI XT32 SD10](https://www.hesaitech.com/product/xt32/) is a high precision, 32 Channels 360 degrees spinning mid range Lidar.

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

For the datasheet and full list of specifications, visit the [XT32 SD10 product page.](https://www.hesaitech.com/product/xt32/)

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
| `SICK/LRS4581R/SICK_LRS4581R.usd` | `SICK/LRS4000/SICK_LRS4000.usd` | `Profile01..Profile95` (subsumes LRS4581R’s profiles) |
| `SICK/MRS1104C/SICK_MRS1104C.usd` | `SICK/MRS1000/SICK_MRS1000.usd` | `Profile01_12p5Hz_0p25deg`, `Profile02_6p25Hz_0p125deg`, `Profile03_3p125Hz_0p0625deg` |
| `SICK/multiScan136/SICK_multiScan136.usd` | `SICK/multiScan100/SICK_multiScan100.usd` | `multiScan136_*` variants |
| `SICK/multiScan165/SICK_multiScan165.usd` | `SICK/multiScan100/SICK_multiScan100.usd` | `multiScan165_*` and `multiScan165S_*` variants |
| `SICK/picoScan150/SICK_picoScan150.usd` | `SICK/picoScan100/SICK_picoScan100.usd` | `picoScan150Core_*`, `picoScan150Prime_*`, `picoScan150Pro_*` variants |

The standalone USD files remain browsable in the Content Browser under their original paths, but `Lidar.create(config="SICK_LRS4581R")` (and the equivalent for the other four) no longer resolves. Use the family config name with the corresponding sub-model variant instead, for example `Lidar.create(config="SICK_picoScan100", variant="picoScan150Pro_Profile01_15Hz_0p5deg")`.

LMS4000

**Asset details**

**USD Path:**

```text
SICK/LMS4000/SICK_LMS4000.usd
```

### LMS4000 (Certified)

The [SICK LMS4000](http://www.sick.com/lms4000) is a 2D LiDAR sensor particularly well-suited for use in intralogistics, material handling and in all areas in which goods must be quickly and systematically analyzed and moved.

Features and Specification

### Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

#### LMS4111R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01 | 3.0 m | 0.0833° | 10.0 mW | 600 Hz |

#### LMS4121R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01 | 3.0 m | 0.0833° | 13.5mW | 600 Hz |

#### LMS4124R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01 | 5.5 m | 0.0833° | 13.5mW | 600 Hz |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [LMS4000 product page](http://www.sick.com/lms4000).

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

### Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

#### LMS5xxExtendedRange

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00 | 25 Hz | 0.1667° |
| Profile01 | 25 Hz | 0.25° |
| Profile02 | 35 Hz | 0.25° |
| Profile03 | 35 Hz | 0.5° |
| Profile04 | 50 Hz | 0.3333° |
| Profile05 | 50 Hz | 0.5° |
| Profile06 | 75 Hz | 0.5° |
| Profile07 | 75 Hz | 1.0° |
| Profile08 | 100 Hz | 0.667° |
| Profile09 | 100 Hz | 1.0° |
| Profile10 | 50 Hz | 0.1667° |
| Profile11 | 75 Hz | 0.25° |
| Profile12 | 100 Hz | 0.1667° |
| Profile13 | 100 Hz | 0.3333° |
| Profile14 | 100 Hz | 0.5° |
| Profile15 | 25 Hz | 0.083° |
| Profile16 | 25 Hz | 0.042° |

#### LMS5xxLiteHR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 25 Hz | 0.25° |
| Profile03 | 35 Hz | 0.5° |
| Profile05 | 50 Hz | 0.5° |
| Profile06 | 75 Hz | 0.5° |
| Profile07 | 75 Hz | 1.0° |

#### LMS5xxLiteSR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 25 Hz | 0.25° |
| Profile03 | 35 Hz | 0.5° |
| Profile05 | 50 Hz | 0.5° |
| Profile06 | 75 Hz | 0.5° |
| Profile07 | 75 Hz | 1.0° |

#### LMS5xxProHR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00 | 25 Hz | 0.1667° |
| Profile01 | 25 Hz | 0.25° |
| Profile02 | 35 Hz | 0.25° |
| Profile03 | 35 Hz | 0.5° |
| Profile04 | 50 Hz | 0.3333° |
| Profile05 | 50 Hz | 0.5° |
| Profile06 | 75 Hz | 0.5° |
| Profile07 | 75 Hz | 1.0° |
| Profile08 | 100 Hz | 0.667° |
| Profile09 | 100 Hz | 1.0° |
| Profile10 | 50 Hz | 0.1667° |
| Profile11 | 75 Hz | 0.25° |
| Profile12 | 100 Hz | 0.1667° |
| Profile13 | 100 Hz | 0.3333° |
| Profile14 | 100 Hz | 0.5° |
| Profile15 | 25 Hz | 0.083° |
| Profile16 | 25 Hz | 0.042° |

#### LMS5xxProSR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00 | 25 Hz | 0.1667° |
| Profile01 | 25 Hz | 0.25° |
| Profile02 | 35 Hz | 0.25° |
| Profile03 | 35 Hz | 0.5° |
| Profile04 | 50 Hz | 0.3333° |
| Profile05 | 50 Hz | 0.5° |
| Profile06 | 75 Hz | 0.5° |
| Profile07 | 75 Hz | 1.0° |
| Profile08 | 100 Hz | 0.667° |
| Profile09 | 100 Hz | 1.0° |
| Profile10 | 50 Hz | 0.1667° |
| Profile11 | 75 Hz | 0.25° |
| Profile12 | 100 Hz | 0.1667° |
| Profile13 | 100 Hz | 0.3333° |
| Profile14 | 100 Hz | 0.5° |
| Profile15 | 25 Hz | 0.083° |
| Profile16 | 25 Hz | 0.042° |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [LMS5xx product page](http://www.sick.com/lms5xx).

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

### Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 12.5 Hz | 0.04° |
| Profile02 | 12.5 Hz | 0.06° |
| Profile04 | 12.5 Hz | 0.1° |
| Profile05 | 12.5 Hz | 0.12° |
| Profile11 | 12.5 Hz | 0.02° |
| Profile31 | 12.5 Hz | 0.24° |
| Profile32 | 12.5 Hz | 0.12° |
| Profile33 | 12.5 Hz | 0.08° |
| Profile35 | 12.5 Hz | 0.04° |
| Profile61 | 25 Hz | 0.08° |
| Profile62 | 25 Hz | 0.12° |
| Profile64 | 25 Hz | 0.2° |
| Profile65 | 25 Hz | 0.24° |
| Profile71 | 25 Hz | 0.04° |
| Profile91 | 25 Hz | 0.48° |
| Profile92 | 25 Hz | 0.24° |
| Profile93 | 25 Hz | 0.16° |
| Profile95 | 25 Hz | 0.08° |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [LRS4000 product page](https://www.sick.com/LRS4000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

LRS4581R

**Asset details**

**USD Path:**

```text
SICK/LRS4581R/SICK_LRS4581R.usd
```

### LRS4581R (Certified)

The [SICK LRS4581R](https://www.sick.com/LRS4000) of the LRS4000 family is a 2D LiDAR sensor for large scanning ranges in outdoor applications or for localization tasks.

#### Features and Specification

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile_1 | 12.5 Hz | 0.02° |
| Profile_2 | 12.5 Hz | 0.04° |
| Profile_3 | 12.5 Hz | 0.06° |
| Profile_4 | 12.5 Hz | 0.1° |
| Profile_5 | 12.5 Hz | 0.12° |
| Profile_6 | 25 Hz | 0.04° |
| Profile_7 | 25 Hz | 0.08° |
| Profile_8 | 25 Hz | 0.12° |
| Profile_9 | 25 Hz | 0.2° |
| Profile_10 | 25 Hz | 0.24° |
| Profile_Extended_1 | 12.5 Hz | 0.04° |
| Profile_Extended_2 | 12.5 Hz | 0.08° |
| Profile_Extended_3 | 12.5 Hz | 0.12° |
| Profile_Extended_4 | 12.5 Hz | 0.24° |
| Profile_Extended_5 | 25 Hz | 0.08° |
| Profile_Extended_6 | 25 Hz | 0.16° |
| Profile_Extended_7 | 25 Hz | 0.24° |
| Profile_Extended_8 | 25 Hz | 0.48° |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [LRS4581R product page](https://www.sick.com/LRS4000).

microScan3

**Asset details**

**USD Path:**

```text
SICK/microScan3/SICK_microScan3.usd
```

### microScan3 (Certified)

The [SICK microScan3](https://www.sick.com/microScan3) safety laser scanner stands for the protection of very different applications: from stationary to mobile, from simple to complex and delivers high-precision measurement data.

Features and Specification

### Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Protective field range | Scan frequency |
| --- | --- | --- |
| Profile01 | 4.0 m | 33.3 Hz |
| Profile02 | 4.0 m | 25.0 Hz |
| Profile03 | 5.5 m | 33.3 Hz |
| Profile04 | 5.5 m | 25.0 Hz |
| Profile05 | 9.0 m | 25.0 Hz |
| Profile06 | 9.0 m | 20.0 Hz |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [microScan3 product page](https://www.sick.com/microScan3).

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

### Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 12.5 Hz | 0.25° |
| Profile02 | 6.25 Hz | 0.125° |
| Profile03 | 3.125 Hz | 0.0625° |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [MRS1000 product page](https://www.sick.com/MRS1000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

MRS1104C

**Asset details**

**USD Path:**

```text
SICK/MRS1104C/SICK_MRS1104C.usd
```

### MRS1104C (Certified)

The [SICK MRS1104C](https://www.sick.com/MRS1000) of the MRS1000 family is a 3D LiDAR sensor for collision protection and assistance for all traveling objects in production facilities or reliable monitoring in traffic management and building security.

#### Features and Specification

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile_1 | 12.5 Hz | 0.25° |
| Profile_2_Interlaced | 6.25 Hz | 0.125° |
| Profile_3_Interlaced | 3.125 Hz | 0.0625° |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [MRS1104C product page](https://www.sick.com/MRS1000).

multiScan100

**Asset details**

**USD Path:**

```text
SICK/multiScan100/SICK_multiScan100.usd
```

### multiScan100 (Certified)

The [SICK multiScan100](http://www.sick.com/multiScan100) is a 3D LiDAR sensor for mobile and stationary applications and reliably detects drop-off edges and obstacles ahead.

Features and Specification

### Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

#### multiScan136

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 20 Hz | 0.125° |

#### multiScan165

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 20 Hz | 0.5° |

#### multiScan165S

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 20 Hz | 0.5° |

#### multiScan166

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 20 Hz | 0.125° |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [multiScan100 product page](http://www.sick.com/multiScan100).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

multiScan136

**Asset details**

**USD Path:**

```text
SICK/multiScan136/SICK_multiScan136.usd
```

### multiScan136 (Certified)

The SICK [multiScan136](http://www.sick.com/multiScan100) of the multiScan100 family is a 3D LiDAR sensor for mobile and stationary applications and reliably detects drop-off edges and obstacles ahead.

ℹ️ **Note** For the datasheet and full list of specifications, visit the [multiScan136 product page](http://www.sick.com/multiScan100).

multiScan165

**Asset details**

**USD Path:**

```text
SICK/multiScan165/SICK_multiScan165.usd
```

### multiScan165 (Certified)

The SICK [multiScan165](http://www.sick.com/multiScan100) of the multiScan100 family is a 3D LiDAR sensor for mobile and stationary applications and reliably detects drop-off edges and obstacles ahead.

ℹ️ **Note** For the datasheet and full list of specifications, visit the [multiScan165 product page](http://www.sick.com/multiScan100).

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

ℹ️ **Note** For the datasheet and full list of specifications, visit the [nanoScan3 product page](https://www.sick.com/nanoScan3).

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

### Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

#### picoScan120

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile03 | 20 Hz | 0.1° |

#### picoScan150Core

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile02 | 15 Hz | 0.33° |
| Profile05 | 25 Hz | 0.25° |
| Profile11 | 15 Hz | 1.0° |

#### picoScan150Prime

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 15 Hz | 0.5° |
| Profile02 | 15 Hz | 0.33° |
| Profile03 | 20 Hz | 0.1° |
| Profile04 | 20 Hz | 0.25° |
| Profile05 | 25 Hz | 0.25° |
| Profile06 | 30 Hz | 0.1° |
| Profile07 | 40 Hz | 0.25° |
| Profile08 | 50 Hz | 0.25° |
| Profile09 | 15 Hz | 0.05° |
| Profile10 | 40 Hz | 0.125° |
| Profile11 | 15 Hz | 1.0° |

#### picoScan150Pro

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 15 Hz | 0.5° |
| Profile02 | 15 Hz | 0.33° |
| Profile03 | 20 Hz | 0.1° |
| Profile04 | 20 Hz | 0.25° |
| Profile05 | 25 Hz | 0.25° |
| Profile06 | 30 Hz | 0.1° |
| Profile07 | 40 Hz | 0.25° |
| Profile08 | 50 Hz | 0.25° |
| Profile09 | 15 Hz | 0.05° |
| Profile10 | 40 Hz | 0.125° |
| Profile11 | 15 Hz | 1.0° |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [picoScan100 product page](http://www.sick.com/picoScan100).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

picoScan150

**Asset details**

**USD Path:**

```text
SICK/picoScan150/SICK_picoScan150.usd
```

### picoScan150 (Certified)

The [SICK picoScan150](http://www.sick.com/picoScan100) of the picoScan100 family is a 2D LiDAR sensor for solving demanding industrial applications such as collision avoidance or measurement and monitoring in indoor and outdoor areas.

#### Features and Specification

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile_1 | 15 Hz | 0.5° |
| Profile_2 | 15 Hz | 0.33° |
| Profile_3 | 20 Hz | 0.1° |
| Profile_4 | 20 Hz | 0.25° |
| Profile_5 | 25 Hz | 0.25° |
| Profile_6 | 30 Hz | 0.1° |
| Profile_7 | 40 Hz | 0.25° |
| Profile_8 | 50 Hz | 0.25° |
| Profile_9 | 15 Hz | 0.05° |
| Profile_10 | 40 Hz | 0.125° |
| Profile_11 | 15 Hz | 1.0° |

ℹ️ **Note** For the datasheet and full list of specifications, visit the [picoScan150 product page](http://www.sick.com/picoScan100).

## SLAMTEC

[SLAMTEC](Isaac_Sim_Assets.md)

RPLIDAR S2E

**Asset details**

**USD Path:**

```text
Slamtec/RPLIDAR_S2E.usd
```

[SLAMTEC RPLIDAR S2E](https://download-en.slamtec.com/api/download/rplidar-s2m1-RxE-datasheet/1.8?lang=en) is a low cost 360 degrees 2D laser scanner Lidar from SLAMTEC.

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

For the datasheet and full list of specifications, vist the [RPLIDAR S2 product page.](https://www.slamtec.com/en/support#rplidar-s2)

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

1model

Texas Instruments

1 model

IWRL6432AOP millimeter-wave radar digital twin.

[Texas Instruments, 1 model, IWRL6432AOP millimeter-wave radar digital twin.](Isaac_Sim_Assets.md)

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

1model

Synaptics

1 model

Capacitive tactile module with a 52-taxel normal-force array.

[Synaptics, 1 model, Capacitive tactile module with a 52-taxel normal-force array.](Isaac_Sim_Assets.md)

1model

Tashan Technology

1 model

Universal tactile sensing for contact-rich manipulation.

[Tashan Technology, 1 model, Universal tactile sensing for contact-rich manipulation.](Isaac_Sim_Assets.md)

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

IMU hardware models are delivered through manufacturer integrations and can be attached to simulation assets independently of their physical meshes.

**Overview**

**Camera**

**Depth**

**RTX Lidar**

**RTX Radar**

**Tactile**

**IMU**

2models

STMicroelectronics

2 models

MEMS-based IMU models delivered through the STMicroelectronics extension.

[STMicroelectronics, 2 models, MEMS-based IMU models delivered through the STMicroelectronics extension.](Isaac_Sim_Assets.md)

## STMicroelectronics

[STMicroelectronics](Isaac_Sim_Assets.md)

STMicroelectronics provides an Isaac Sim extension for simulating their MEMS-based IMU sensors. The doc link is available [here](https://github.com/STMicroelectronics/st-mems-isaac-sim2real).

Please follow the instructions in the link to install the extension and create the sensor.

ASM330LHH

Automotive 6-axis IMU with a 3D accelerometer and 3D gyroscope.

**Asset details**

**Delivery:** STMicroelectronics sensor extension

[STMicroelectronics ASM330LHH](https://www.st.com/resource/en/datasheet/asm330lhh.pdf) is a automotive 6 axis inertial module with 3D accelerometer and 3D gyroscope.

**Note**

Datasheet is available for download [here](https://www.st.com/resource/en/datasheet/asm330lhh.pdf)

LSM6DSV

Automotive 6-axis IMU with a 3-axis digital accelerometer and gyroscope.

**Asset details**

**Delivery:** STMicroelectronics sensor extension

[STMicroelectronics LSM6DSV](https://www.st.com/resource/en/datasheet/lsm6dsv.pdf) is a automotive 6 axis inertial module with 3 axis digital accelerometer and 3 axis digital gyroscope.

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
People/Characters/origial_male_adult_medical_01/male_adult_medical_01.usd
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
People/Characters/origial_male_adult_construction_03/male_adult_construction_03.usd
```

[Customize character materials](Isaac_Sim_Assets.md)

## Visual Markers

[Visual Markers](Isaac_Sim_Assets.md)

AprilTag Material

Configurable material

Select a tag from a configurable AprilTag texture mosaic.

**Asset details**

**Create menu:** **Create > April Tag**

The AprilTag MDL material selects one tag from a mosaic texture and applies it to a mesh.

Add an AprilTag marker

1. Add the material to the stage from **Create > April Tag**.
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

[Lightwheel SimReady StoreOpen-source and commercial environment and prop assets.](https://simready.com)[X-Humanoid ArtVIPA large-scale dataset of articulated 3D objects and scenes.](https://huggingface.co/datasets/x-humanoid-robomind/ArtVIP)[Synthesis Asset PackAssets for synthetic data generation.](https://synthesis.extwin.com)[SpatialVerseInteriorAgent, InteriorGS, and InteriorAgent_Nav datasets for synthetic data generation.](https://huggingface.co/spatialverse)[XGRIDS Scan to SimulationConvert a 3D scan into an Isaac Sim environment.](https://developer.xgrids.com/#/document?titleId=en-1761533581983)[MolmoSpacesArticulated 3D objects and diverse indoor scenes.](https://github.com/allenai/molmospaces/tree/main/molmo_spaces_isaac)[ExtwinAssets for synthetic data generation.](https://synthesis.extwin.com)[imagine.ioA library of USD props.](https://physical.imagine.io/library/assets)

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

## Example

The following examples show how to load a NuRec USD scene into Isaac Sim and run a simulation. Use `nurec_carter_script_editor.py` from the [Script Editor](Development_Tools.md) or `nurec_carter.py` as a [Standalone Application](Workflows.md). Each script iterates over the configured scenarios, opens the stage, loads the Carter navigation asset, sets the start location and navigation target, and steps the timeline so the wheeled robot drives toward the target.

**Note**

- Rendering particle fields with DLSS Frame Generation enabled may show visual artifacts. If that happens, disable Frame Generation in Rendering Settings. See [Gaussian Splats (Particle Fields)](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html#particle-fields).

## Prerequisites

- Download the NVIDIA NuRec Dataset from [Hugging Face](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-NuRec).
- Update the `USER_PATH` variable in both scripts: `USER_PATH = "/home/user/PhysicalAI-Robotics-NuRec"`.

For the Script Editor example, launch Isaac Sim with the following recommended settings:

```bash
./isaac-sim.sh \
    --/renderer/multiGpu/enabled=false \
    --/rtx/spg/enabled=true \
    --/omni/rtx/nre/compositing/disableNuRecPostProcessings=true \
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false \
    --enable omni.rtx.spg
```

Alternatively, pass the settings when you run the standalone example. Replace `path/to/nurec_carter.py` with the path where you saved the script:

```bash
./python.sh path/to/nurec_carter.py \
    --/renderer/multiGpu/enabled=false \
    --/rtx/spg/enabled=true \
    --/omni/rtx/nre/compositing/disableNuRecPostProcessings=true \
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false \
    --enable omni.rtx.spg
```

**Script Editor**

**Script Editor**

```python
import asyncio
import os

import isaacsim.core.experimental.utils.app as app_utils
import omni.timeline
from isaacsim.core.experimental.prims import XformPrim
from isaacsim.core.experimental.utils.prim import get_prim_at_path
from isaacsim.core.experimental.utils.stage import add_reference_to_stage, open_stage_async
from isaacsim.storage.native import get_assets_root_path_async
from pxr import PhysxSchema, UsdPhysics

# User path of the HF NuRec dataset
USER_PATH = "/home/user/PhysicalAI-Robotics-NuRec"

# Paths for loading and placing the Nova Carter navigation asset and its target.
NOVA_CARTER_NAV_URL = "/Isaac/Samples/Replicator/OmniGraph/nova_carter_nav_only.usd"
NOVA_CARTER_NAV_USD_PATH = "/World/NovaCarterNav"
NOVA_CARTER_NAV_TARGET_PATH = f"{NOVA_CARTER_NAV_USD_PATH}/targetXform"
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


async def run_example_async(example_config):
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

    print(f"Opening stage: '{stage_url}'")
    stage_opened, stage = await open_stage_async(stage_url)
    if not stage_opened or stage is None:
        print(f"Failed to open stage: '{stage_url}', exiting")
        return

    # Make sure the physics scene is set to synchronous for the navigation to work
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            physx_scene = PhysxSchema.PhysxSceneAPI.Apply(prim)
            physx_scene.GetUpdateTypeAttr().Set("Synchronous")
            break

    # Load the carter navigation asset
    assets_root_path = await get_assets_root_path_async()
    carter_nav_path = assets_root_path + NOVA_CARTER_NAV_URL
    print(f"Loading carter nova asset: '{carter_nav_path}'")
    carter_nav_prim = add_reference_to_stage(usd_path=carter_nav_path, path=NOVA_CARTER_NAV_USD_PATH)

    # Set the carter navigation start location
    nav_start_loc = example_config.get("nav_start_loc")
    if not nav_start_loc:
        print(f"Navigation start location not provided, exiting")
        return
    print(f"Setting carter navigation start location to: {nav_start_loc}")
    XformPrim(str(carter_nav_prim.GetPath()), reset_xform_op_properties=True).set_local_poses(
        translations=[nav_start_loc]
    )

    # Set the carter navigation target prim location
    nav_relative_target_loc = example_config.get("nav_relative_target_loc")
    if not nav_relative_target_loc:
        print(f"Navigation relative target location not provided, exiting")
        return
    print(f"Setting carter navigation target location to: {nav_relative_target_loc}")
    carter_navigation_target_prim = get_prim_at_path(NOVA_CARTER_NAV_TARGET_PATH)
    if not carter_navigation_target_prim.IsValid():
        print(f"Carter navigation target prim not found at path: '{NOVA_CARTER_NAV_TARGET_PATH}', exiting")
        return
    XformPrim(NOVA_CARTER_NAV_TARGET_PATH, reset_xform_op_properties=True).set_local_poses(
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
    for example_config in EXAMPLE_CONFIGS:
        await run_example_async(example_config)


asyncio.ensure_future(run_examples_async())
```

**Standalone Application**

**Standalone Application**

```python
import os

from isaacsim import SimulationApp

simulation_app = SimulationApp(launch_config={"headless": False})

import isaacsim.core.experimental.utils.app as app_utils
import omni.timeline
from isaacsim.core.experimental.prims import XformPrim
from isaacsim.core.experimental.utils.prim import get_prim_at_path
from isaacsim.core.experimental.utils.stage import add_reference_to_stage, open_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import PhysxSchema, UsdPhysics

# User path of the HF NuRec dataset
USER_PATH = "/home/user/PhysicalAI-Robotics-NuRec"

# Paths for loading and placing the Nova Carter navigation asset and its target.
NOVA_CARTER_NAV_URL = "/Isaac/Samples/Replicator/OmniGraph/nova_carter_nav_only.usd"
NOVA_CARTER_NAV_USD_PATH = "/World/NovaCarterNav"
NOVA_CARTER_NAV_TARGET_PATH = f"{NOVA_CARTER_NAV_USD_PATH}/targetXform"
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


def run_example(example_config):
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

    print(f"Opening stage: '{stage_url}'")
    stage_opened, stage = open_stage(stage_url)
    if not stage_opened or stage is None:
        print(f"Failed to open stage: '{stage_url}', exiting")
        return

    # Make sure the physics scene is set to synchronous for the navigation to work
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            physx_scene = PhysxSchema.PhysxSceneAPI.Apply(prim)
            physx_scene.GetUpdateTypeAttr().Set("Synchronous")
            break

    # Load the carter navigation asset
    assets_root_path = get_assets_root_path()
    carter_nav_path = assets_root_path + NOVA_CARTER_NAV_URL
    print(f"Loading carter nova asset: '{carter_nav_path}'")
    carter_nav_prim = add_reference_to_stage(usd_path=carter_nav_path, path=NOVA_CARTER_NAV_USD_PATH)

    # Set the carter navigation start location
    nav_start_loc = example_config.get("nav_start_loc")
    if not nav_start_loc:
        print(f"Navigation start location not provided, exiting")
        return
    print(f"Setting carter navigation start location to: {nav_start_loc}")
    XformPrim(str(carter_nav_prim.GetPath()), reset_xform_op_properties=True).set_local_poses(
        translations=[nav_start_loc]
    )

    # Set the carter navigation target prim location
    nav_relative_target_loc = example_config.get("nav_relative_target_loc")
    if not nav_relative_target_loc:
        print(f"Navigation relative target location not provided, exiting")
        return
    print(f"Setting carter navigation target location to: {nav_relative_target_loc}")
    carter_navigation_target_prim = get_prim_at_path(NOVA_CARTER_NAV_TARGET_PATH)
    if not carter_navigation_target_prim.IsValid():
        print(f"Carter navigation target prim not found at path: '{NOVA_CARTER_NAV_TARGET_PATH}', exiting")
        return
    XformPrim(NOVA_CARTER_NAV_TARGET_PATH, reset_xform_op_properties=True).set_local_poses(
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
    for example_config in EXAMPLE_CONFIGS:
        run_example(example_config)


run_examples()

simulation_app.close()
```

## Use sensors with NuRec

If the stage contains sensor render products under `/Render`, set `RENDER_PRODUCT_PATH` to one of their paths and run the script in the Script Editor.

```python
import carb.settings
import omni.kit.viewport.utility as viewport_utils
import omni.usd
from pxr import Sdf, Usd

RENDER_PRODUCT_PATH = "/Render/camera_right"

stage = omni.usd.get_context().get_stage()
if stage is None:
    raise RuntimeError("No USD stage is open.")

render_product = stage.GetPrimAtPath(RENDER_PRODUCT_PATH)
if not render_product.IsValid() or render_product.GetTypeName() != "RenderProduct":
    available_paths = [str(prim.GetPath()) for prim in stage.Traverse() if prim.GetTypeName() == "RenderProduct"]
    print(f"Render product '{RENDER_PRODUCT_PATH}' does not exist.")
    print(f"Available render products: {available_paths}")
else:
    settings = carb.settings.get_settings()
    settings.set_bool("/rtx/rtpt/gaussian/accumulatedDepth/allHits/enabled", True)
    settings.set_bool("/rtx/rtpt/gaussian/accumulatedAlbedo/enabled", True)

    identity_exposure = {
        "exposure": 0.0,
        "exposure:fStop": 1.0,
        "exposure:iso": 0.0,
        "exposure:responsivity": 1.0,
        "exposure:time": 1.0,
    }
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in stage.Traverse():
            if prim.GetTypeName() != "Camera":
                continue
            prim.AddAppliedSchema("OmniRtxCameraAutoExposureAPI_1")
            prim.AddAppliedSchema("OmniRtxCameraExposureAPI_1")
            for name, value in identity_exposure.items():
                prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(value)
            prim.CreateAttribute("omni:rtx:autoExposure:enabled", Sdf.ValueTypeNames.Bool).Set(False)

    viewport = viewport_utils.get_active_viewport()
    if viewport is None:
        raise RuntimeError("No active viewport is available.")

    if str(viewport.render_product_path) != RENDER_PRODUCT_PATH:
        viewport.render_product_path = RENDER_PRODUCT_PATH
    print(f"Bound the active viewport to '{RENDER_PRODUCT_PATH}'. Allow about five seconds for the image to converge.")
```

**Note**

Binding a different render product can switch the viewport to its authored camera. Allow approximately five seconds for the viewport image to converge.

For detailed NuRec rendering settings and validation workflows, see [NuRec utilities](Isaac_Sim_Assets.md).

## Known Limitations

- Opening a `.usdz` file as the root stage and then adding another USD asset to it (via **Add Reference**, **Add Payload**, or drag-and-drop into the Stage) fails to load the added asset. The new prim appears empty with its name shown in red. As a workaround, open a `.usd` or `.usda` file (or create a new stage) as the root stage and reference the `.usdz` assets from there. This limitation will be addressed in a future release.

---

<!-- page: assets/nurec_utils | NuRec Rendering Utilities -->

# NuRec Rendering Utilities

`isaacsim.replicator.nurec_utils` is an experimental module for rendering and checking NuRec (neural reconstruction) USD assets in Isaac Sim. It is intended for validation, regression tests, and debugging workflows where a NuRec asset must be rendered at known camera views and compared against reference imagery.

**Note**

The module is experimental. APIs, command-line behavior, supported NuRec formats, and output files are not guaranteed to stay future compatible.

## What It Provides

The module provides setup, detection, rendering, and evaluation-oriented helpers for NuRec USDs:

- Stage detection and setup helpers identify NuRec particle fields, NuRec volumes, and SPG/PPISP render paths, then apply the render settings required before the first Hydra sync. (SPG: Sensor Processing Graph, NVIDIA’s CUDA-based ISP framework; PPISP: [Physics-based Perceptual Image Signal Processing](https://research.nvidia.com/labs/sil/projects/ppisp/), a learned photometric pipeline built on SPG.)
- Render helpers capture frames at authored sensor-rig keyframes or explicit TUM-format camera poses (TUM: a plain-text trajectory format from the TU Munich RGB-D benchmark where each line is `timestamp tx ty tz qx qy qz qw` with the quaternion in `xyzw` order). They write images plus a `manifest.json` that records the stage, cameras, timestamps, rendered image paths, and camera positions.
- Camera/render-product helpers handle the two major NuRec capture paths: authored SPG render products and plain camera render products.
- USD, pose, timestamp, image, and sampling helpers support validation tasks such as mapping GT timestamps to USD time codes or reading TUM trajectories.
- Metrics and plotting helpers compute PSNR, SSIM, mean absolute difference, image diffs, comparison panels, metric plots, and pose heatmaps.
- Timing instrumentation is available in the render-vs-GT workflow to break down stage loading, GT mirroring, setup, rendering, and evaluation time.

## At a Glance

| Goal | Main Inputs | Main Outputs |
| --- | --- | --- |
| Render recorded sensor-rig views | NuRec USD, camera names, nanosecond timestamp files | RGB frames and `manifest.json` |
| Render external viewpoints | NuRec USD, camera names, TUM pose files | RGB frames and `manifest.json` |
| Compare renders with GT | NuRec USD, GT image tree, optional thresholds | PSNR, SSIM, mean absolute difference, panels, plots, and pose heatmaps |

## Supported NuRec Assets

The utilities support local paths and `omniverse://` URLs for these NuRec USD types:

- SPG/PPISP NuRec assets with authored render products.
- Plain particle-field / gaussian-splat NuRec assets without PPISP.
- Plain NuRec volume assets.

SPG/PPISP assets require single-GPU rendering and the `omni.rtx.spg` extension. Plain particle-field and volume assets do not require `omni.rtx.spg`, but they still need the NuRec setup step before the first render update so gaussian tonemapping and related settings are applied consistently.

### Asset-Specific Rendering Behavior

| Asset Type | Detection Signal | Render Path | Required Treatment |
| --- | --- | --- | --- |
| SPG/PPISP particle or volume | A prim authors `info:spg:sourceAsset`. | Uses the asset’s authored SPG render products. PPISP owns the photometric path, so captures use pass-through exposure. | Launch single-GPU, enable `omni.rtx.spg`, enable SPG, disable engine NuRec postprocessing, and keep gaussian tonemapping enabled. |
| Plain particle-field / gaussian-splat | A prim type name starts with `ParticleField` and the stage has no SPG source asset. | Creates render products from camera prims and renders through the standard tonemap path with authored exposure. | Launch single-GPU and keep gaussian tonemapping enabled before the first Hydra sync. |
| Plain NuRec volume | A prim is `OmniNuRecFieldAsset` or a `Volume` with `omni:nurec:isNuRecVolume` authored. | Creates render products from camera prims and renders through the standard NuRec path. | Launch single-GPU and call the NuRec setup step before the first render update. |

Keyframe rendering requires a sensor rig with authored rig keyframes and stage time metadata. Pose rendering uses explicit TUM camera poses and does not require matching timestamps to the rig.

### Launch And Render Settings

Some settings are launch-time prerequisites, while others are applied by `setup_for_rendering(stage)` after the stage opens and before the first Hydra sync. The provided scripts handle both stages for you.

| Setting | Applies To | Where It Is Set | Purpose |
| --- | --- | --- | --- |
| `--enable omni.rtx.spg` | SPG/PPISP assets | Launch argument, or enabled before rendering from a custom script. | Loads Kit’s RTX Sensor Processing Graph framework so USD shaders with `info:spg:sourceAsset` can run their CUDA kernels and colocated `.cu.lua` launch scripts. |
| `--/renderer/multiGpu/enabled=false` | All NuRec assets | Launch argument. | Forces single-GPU rendering. NuRec setup reports multi-GPU rendering as an unmet launch prerequisite. |
| `/rtx/spg/enabled=true` | SPG/PPISP assets | Direct launch argument, or `spg_pre_hydra_sync_overrides` in `nurec_config.yaml`. | Enables SPG execution for the asset’s authored render products. |
| `/omni/rtx/nre/compositing/disableNuRecPostProcessings=true` | SPG/PPISP assets | Direct launch argument, or `spg_pre_hydra_sync_overrides` in `nurec_config.yaml`. | Prevents the engine NuRec post-processing path from running on top of PPISP, since PPISP is already the photometric authority. |
| `/rtx/rtpt/gaussian/skipTonemapping/enabled=false` | SPG/PPISP gaussian-splat assets | Direct launch argument, or `spg_pre_hydra_sync_overrides` in `nurec_config.yaml`. | Keeps gaussian tonemapping in the SPG graph (not bypassed) so splat RGB follows the viewport/sRGB path. Plain (non-PPISP) gaussians leave this at the engine default. |

## Render NuRec Exports

The `nurec` standalone example renders a NuRec export and writes per-camera frames plus a `manifest.json` describing them. The script lives in `source/standalone_examples/nurec/nurec_render.py` and runs with the bundled `./python.sh` interpreter.

It auto-detects whether the export was trained with PPISP: a PPISP export renders through its authored RenderProduct with pass-through exposure, while a plain NuRec export creates a RenderProduct on the asset’s camera and renders through the standard tonemap pipeline with the authored exposure.

You can render a NuRec export two ways:

- *Pose* - place the camera at explicit world poses supplied in TUM trajectory format. This works on any export and does not require a sensor rig. The timestamp is symbolic and only names the output frame.
- *Keyframe* - replay the export’s sensor-rig keyframes at requested timestamps. This is the captured training pose, so it requires the export to carry a sensor rig; without one, the script reports an error and exits.

### Prerequisites

- A built Isaac Sim and a CUDA-capable GPU.
- A NuRec export, such as a `ParticleField` or volume stage.

### Render Explicit Poses

Supply one TUM trajectory file per camera. Each line is `timestamp tx ty tz qx qy qz qw`, with the quaternion in `xyzw` order.

```bash
./python.sh source/standalone_examples/nurec/nurec_render.py poses \
    --stage <export>/default.usda --output /tmp/nurec_out \
    --cameras front_stereo_camera_left --poses front_left.tum
```

### Render Sensor-Rig Keyframes

Supply one timestamp file per camera, with one integer-nanosecond timestamp per line. Each frame renders at the sensor-rig keyframe that matches the timestamp, within `--keyframe-tolerance-us`.

```bash
./python.sh source/standalone_examples/nurec/nurec_render.py keyframes \
    --stage <export>/default.usda --output /tmp/nurec_out \
    --cameras front_stereo_camera_left --timestamps front_left_ts.txt
```

### Configuration

Render-quality knobs come from `config/nurec_config.yaml` and can be overridden with `--config`. Per-run inputs - `--stage`, `--output`, `--cameras`, `--timestamps`, `--poses`, `--resolution`, and the keyframe match window `--keyframe-tolerance-us` - are command-line arguments, not configuration.

| Key | Meaning |
| --- | --- |
| `rendering.warmup_steps` | Path-tracing accumulation ticks per frame. Higher values converge cleaner but render slower. |
| `spg_pre_hydra_sync_overrides` | Runtime `carb` settings applied for a PPISP export after the stage opens and before the first Hydra sync. A `null` value leaves the engine/stage default. |
| `no_spg_pre_hydra_sync_overrides` | Runtime `carb` settings applied for a plain NuRec export after the stage opens and before the first Hydra sync, where the engine ISP/tonemap stays on. |

## Compare Against Ground Truth

Comparing rendered frames against ground-truth (GT) images is exercised by the regression test `source/standalone_examples/testing/nurec/test_nurec_render_vs_gt.py`. It renders each export at the GT timestamps and computes Peak Signal-to-Noise Ratio (PSNR), Structural Similarity Index Measure (SSIM), and image-difference metrics. The test can also write `GT | rendered | diff` panels and metric plots for inspection.

The GT tree must be organized by camera name:

```text
gt_images/
  front_stereo_camera_left/
    1760584881462323240.png
    1760584885595538204.png
  front_stereo_camera_right/
    1760584881462323240.png
```

Each filename stem is a nanosecond timestamp, and each camera directory must match the camera/render-product name in the NuRec USD. Images may be `.png`, `.jpg`, or `.jpeg`. For each timestamp, the test finds the nearest authored sensor-rig keyframe within `keyframe_tolerance_us`, renders that keyframe, and compares the render to the GT image with the same camera and timestamp.

The camera poses used by this GT comparison are encoded in the NuRec USD’s sensor-rig keyframes. The stage time metadata maps USD time codes back to recording timestamps. If you need to render arbitrary external camera poses instead, use `nurec_render.py poses` with TUM files.

Run a one-off local GT tree without editing the config:

```bash
./python.sh source/standalone_examples/testing/nurec/test_nurec_render_vs_gt.py \
    --stage /path/to/scene.usdz \
    --gt-root /path/to/gt_images \
    --cameras front_stereo_camera_left \
    --num-samples 20 \
    --save-images --save-plots \
    --out-dir /tmp/nurec_eval
```

To add a reusable case, add an entry to `source/standalone_examples/testing/nurec/config/nurec_eval_test.yaml`:

```yaml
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

Then run only that case:

```bash
./python.sh source/standalone_examples/testing/nurec/test_nurec_render_vs_gt.py \
    --config source/standalone_examples/testing/nurec/config/nurec_eval_test.yaml \
    --case my_scene --save-images --save-plots
```

Use an absolute local path or an `omniverse://` URL for `stage`. `gt_root` may be an absolute local path, an `omniverse://` URL, or a local path relative to the config file. `output_parent_dir` should be a local output directory, either absolute or relative to the config file. Set `num_samples: null` to render every GT image. Omit `thresholds`, or override them on the command line with `--min-psnr` / `--min-ssim`, when you want inspection without a fixed pass/fail gate.

## Direct Isaac Sim Launch

The provided `nurec_render.py` and `test_nurec_render_vs_gt.py` scripts launch with single-GPU rendering, enable the utility extension, enable `omni.rtx.spg` before rendering, and call the NuRec setup helper after opening the stage. When launching Isaac Sim directly, use one of the following commands. Use `./isaac-sim.sh` instead of `_build/linux-x86_64/release/isaac-sim.sh` in a packaged Isaac Sim install.

SPG/PPISP particle or volume assets:

```bash
_build/linux-x86_64/release/isaac-sim.sh \
    --/renderer/multiGpu/enabled=false \
    --/rtx/spg/enabled=true \
    --/omni/rtx/nre/compositing/disableNuRecPostProcessings=true \
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false \
    --enable omni.rtx.spg
```

Plain particle-field / gaussian-splat assets:

```bash
_build/linux-x86_64/release/isaac-sim.sh \
    --/renderer/multiGpu/enabled=false \
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false
```

Plain NuRec volume assets:

```bash
_build/linux-x86_64/release/isaac-sim.sh \
    --/renderer/multiGpu/enabled=false \
    --/rtx/rtpt/gaussian/skipTonemapping/enabled=false
```

## References

- [NuRec documentation](https://docs.nvidia.com/nurec/)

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

The [Luxonis OAK-D ToF](https://shop.luxonis.com/products/oak-d-tof) is an RVC2-generation depth camera with Time-of-Flight (3D) and color stereo cameras (OV9782). This model does not include a dedicated RGB camera, instead providing dual depth sensing through both stereo disparity and Time-of-Flight methods.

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

For the datasheet and full list of specifications, visit the [OAK-D ToF product page](https://shop.luxonis.com/products/oak-d-tof).

---

<!-- page: assets/Luxonis/OAK4-D/OAK4-D | OAK4-D (Certified) -->

# OAK4-D (Certified)

The [Luxonis OAK4-D](https://shop.luxonis.com/products/oak4-d) is an RVC4-generation stereo depth camera powered by the Qualcomm QCS8550 AI SoC, featuring a 48MP RGB sensor (Sony IMX586), global-shutter stereo pair (OV9282), and 6-axis IMU with magnetometer. Built for high-performance robotics and industrial vision applications.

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

For the datasheet and full list of specifications, visit the [OAK4-D product page](https://shop.luxonis.com/products/oak4-d).

---

<!-- page: assets/Luxonis/OAK4-D_Wide/OAK4-D_Wide | OAK4-D Wide (Certified) -->

# OAK4-D Wide (Certified)

The [Luxonis OAK4-D Wide](https://shop.luxonis.com/products/oak4-d-wide) is the wide-FOV variant of the OAK4-D: an RVC4-generation stereo depth camera powered by the Qualcomm QCS8550 AI SoC, featuring a 48MP RGB sensor (Sony IMX586), global-shutter stereo pair (OV9282), and 6-axis IMU with magnetometer. Designed for close-range and broader coverage applications.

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

For the datasheet and full list of specifications, visit the [OAK4-D Wide product page](https://shop.luxonis.com/products/oak4-d-wide).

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

<!-- page: assets/SICK/Inspector83x/features | Features and Specification -->

# Features and Specification

This sensor should be used with a resolution of 2464 x 2048 px (5.1 MP) or 1232 x 1024 px (1.3 MP) and a maximum frequency of 30 Hz.

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Focal length |
| --- | --- |
| Profile01 | 8 mm |
| Profile02 | 12 mm |
| Profile03 | 16 mm |
| Profile04 | 25 mm |

ℹ️ **Note**
For the datasheet and full list of specifications, visit the [Inspector83x product page](https://www.sick.com/Inspector83x).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including the integrated lighting), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/InspectorP61x/features | Features and Specification -->

# Features and Specification

This sensor should be used with a resolution of 1280 x 960 px (1.2 MP) and a maximum frequency of 40 Hz.

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Focal length |
| --- | --- |
| Profile01 | 6 mm |
| Profile02 | 12 mm |

ℹ️ **Note**
For the datasheet and full list of specifications, visit the [InspectorP61x product page](https://www.sick.com/InspectorP61x).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including the integrated lighting), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/LMS4000/features | Features and Specification -->

# Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

## LMS4111R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01 | 3.0 m | 0.0833° | 10.0 mW | 600 Hz |

## LMS4121R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01 | 3.0 m | 0.0833° | 13.5mW | 600 Hz |

## LMS4124R

| Profile | Maximum working range | Angular resolution | Laser diode | Scan frequency |
| --- | --- | --- | --- | --- |
| Profile01 | 5.5 m | 0.0833° | 13.5mW | 600 Hz |

ℹ️ **Note**
For the datasheet and full list of specifications, visit the [LMS4000 product page](http://www.sick.com/lms4000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/LMS5xx/features | Features and Specification -->

# Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

## LMS5xxExtendedRange

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00 | 25 Hz | 0.1667° |
| Profile01 | 25 Hz | 0.25° |
| Profile02 | 35 Hz | 0.25° |
| Profile03 | 35 Hz | 0.5° |
| Profile04 | 50 Hz | 0.3333° |
| Profile05 | 50 Hz | 0.5° |
| Profile06 | 75 Hz | 0.5° |
| Profile07 | 75 Hz | 1.0° |
| Profile08 | 100 Hz | 0.667° |
| Profile09 | 100 Hz | 1.0° |
| Profile10 | 50 Hz | 0.1667° |
| Profile11 | 75 Hz | 0.25° |
| Profile12 | 100 Hz | 0.1667° |
| Profile13 | 100 Hz | 0.3333° |
| Profile14 | 100 Hz | 0.5° |
| Profile15 | 25 Hz | 0.083° |
| Profile16 | 25 Hz | 0.042° |

## LMS5xxLiteHR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 25 Hz | 0.25° |
| Profile03 | 35 Hz | 0.5° |
| Profile05 | 50 Hz | 0.5° |
| Profile06 | 75 Hz | 0.5° |
| Profile07 | 75 Hz | 1.0° |

## LMS5xxLiteSR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 25 Hz | 0.25° |
| Profile03 | 35 Hz | 0.5° |
| Profile05 | 50 Hz | 0.5° |
| Profile06 | 75 Hz | 0.5° |
| Profile07 | 75 Hz | 1.0° |

## LMS5xxProHR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00 | 25 Hz | 0.1667° |
| Profile01 | 25 Hz | 0.25° |
| Profile02 | 35 Hz | 0.25° |
| Profile03 | 35 Hz | 0.5° |
| Profile04 | 50 Hz | 0.3333° |
| Profile05 | 50 Hz | 0.5° |
| Profile06 | 75 Hz | 0.5° |
| Profile07 | 75 Hz | 1.0° |
| Profile08 | 100 Hz | 0.667° |
| Profile09 | 100 Hz | 1.0° |
| Profile10 | 50 Hz | 0.1667° |
| Profile11 | 75 Hz | 0.25° |
| Profile12 | 100 Hz | 0.1667° |
| Profile13 | 100 Hz | 0.3333° |
| Profile14 | 100 Hz | 0.5° |
| Profile15 | 25 Hz | 0.083° |
| Profile16 | 25 Hz | 0.042° |

## LMS5xxProSR

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile00 | 25 Hz | 0.1667° |
| Profile01 | 25 Hz | 0.25° |
| Profile02 | 35 Hz | 0.25° |
| Profile03 | 35 Hz | 0.5° |
| Profile04 | 50 Hz | 0.3333° |
| Profile05 | 50 Hz | 0.5° |
| Profile06 | 75 Hz | 0.5° |
| Profile07 | 75 Hz | 1.0° |
| Profile08 | 100 Hz | 0.667° |
| Profile09 | 100 Hz | 1.0° |
| Profile10 | 50 Hz | 0.1667° |
| Profile11 | 75 Hz | 0.25° |
| Profile12 | 100 Hz | 0.1667° |
| Profile13 | 100 Hz | 0.3333° |
| Profile14 | 100 Hz | 0.5° |
| Profile15 | 25 Hz | 0.083° |
| Profile16 | 25 Hz | 0.042° |

ℹ️ **Note**
For the datasheet and full list of specifications, visit the [LMS5xx product page](http://www.sick.com/lms5xx).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/LRS4000/features | Features and Specification -->

# Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 12.5 Hz | 0.04° |
| Profile02 | 12.5 Hz | 0.06° |
| Profile04 | 12.5 Hz | 0.1° |
| Profile05 | 12.5 Hz | 0.12° |
| Profile11 | 12.5 Hz | 0.02° |
| Profile31 | 12.5 Hz | 0.24° |
| Profile32 | 12.5 Hz | 0.12° |
| Profile33 | 12.5 Hz | 0.08° |
| Profile35 | 12.5 Hz | 0.04° |
| Profile61 | 25 Hz | 0.08° |
| Profile62 | 25 Hz | 0.12° |
| Profile64 | 25 Hz | 0.2° |
| Profile65 | 25 Hz | 0.24° |
| Profile71 | 25 Hz | 0.04° |
| Profile91 | 25 Hz | 0.48° |
| Profile92 | 25 Hz | 0.24° |
| Profile93 | 25 Hz | 0.16° |
| Profile95 | 25 Hz | 0.08° |

ℹ️ **Note**
For the datasheet and full list of specifications, visit the [LRS4000 product page](https://www.sick.com/LRS4000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/MRS1000/features | Features and Specification -->

# Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 12.5 Hz | 0.25° |
| Profile02 | 6.25 Hz | 0.125° |
| Profile03 | 3.125 Hz | 0.0625° |

ℹ️ **Note**
For the datasheet and full list of specifications, visit the [MRS1000 product page](https://www.sick.com/MRS1000).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/microScan3/features | Features and Specification -->

# Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

| Profile | Protective field range | Scan frequency |
| --- | --- | --- |
| Profile01 | 4.0 m | 33.3 Hz |
| Profile02 | 4.0 m | 25.0 Hz |
| Profile03 | 5.5 m | 33.3 Hz |
| Profile04 | 5.5 m | 25.0 Hz |
| Profile05 | 9.0 m | 25.0 Hz |
| Profile06 | 9.0 m | 20.0 Hz |

ℹ️ **Note**
For the datasheet and full list of specifications, visit the [microScan3 product page](https://www.sick.com/microScan3).

For guidance on how to use this sensor optimally in Isaac Sim or for information about a higher-fidelity sensor model (including definition and evaluation of safety fields), use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/multiScan100/features | Features and Specification -->

# Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

## multiScan136

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 20 Hz | 0.125° |

## multiScan165

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 20 Hz | 0.5° |

## multiScan165S

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 20 Hz | 0.5° |

## multiScan166

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 20 Hz | 0.125° |

ℹ️ **Note**
For the datasheet and full list of specifications, visit the [multiScan100 product page](http://www.sick.com/multiScan100).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/picoScan100/features | Features and Specification -->

# Features and Specification

The model provides different product variants. To switch between different profiles, use the Variant Set “Profile” defined on the default prim. The profiles differ in the following parameters:

## picoScan120

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile03 | 20 Hz | 0.1° |

## picoScan150Core

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile02 | 15 Hz | 0.33° |
| Profile05 | 25 Hz | 0.25° |
| Profile11 | 15 Hz | 1.0° |

## picoScan150Prime

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 15 Hz | 0.5° |
| Profile02 | 15 Hz | 0.33° |
| Profile03 | 20 Hz | 0.1° |
| Profile04 | 20 Hz | 0.25° |
| Profile05 | 25 Hz | 0.25° |
| Profile06 | 30 Hz | 0.1° |
| Profile07 | 40 Hz | 0.25° |
| Profile08 | 50 Hz | 0.25° |
| Profile09 | 15 Hz | 0.05° |
| Profile10 | 40 Hz | 0.125° |
| Profile11 | 15 Hz | 1.0° |

## picoScan150Pro

| Profile | Scan frequency | Angular resolution |
| --- | --- | --- |
| Profile01 | 15 Hz | 0.5° |
| Profile02 | 15 Hz | 0.33° |
| Profile03 | 20 Hz | 0.1° |
| Profile04 | 20 Hz | 0.25° |
| Profile05 | 25 Hz | 0.25° |
| Profile06 | 30 Hz | 0.1° |
| Profile07 | 40 Hz | 0.25° |
| Profile08 | 50 Hz | 0.25° |
| Profile09 | 15 Hz | 0.05° |
| Profile10 | 40 Hz | 0.125° |
| Profile11 | 15 Hz | 1.0° |

ℹ️ **Note**
For the datasheet and full list of specifications, visit the [picoScan100 product page](http://www.sick.com/picoScan100).

For guidance on how to use this sensor optimally in Isaac Sim, use the contact function on the [SICK digital twin landing page](https://www.sick.com/digital-twin).

---

<!-- page: assets/SICK/safeVisionary2/features | Features and Specification -->

# Features and Specification

This depth sensor should be used with a resolution of 512 x 424 px (0.2 MP) and a maximum frequency of 30 Hz.

In order to obtain the depth values, use e.g. the depth_to_camera annotator described [here](https://docs.omniverse.nvidia.com/py/replicator/latest/source/extensions/omni.replicator.core/docs/API.html#distance-to-camera).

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

ℹ️ **Note**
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
