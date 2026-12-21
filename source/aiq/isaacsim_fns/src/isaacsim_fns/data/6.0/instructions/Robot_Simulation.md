# Robot Simulation

Source: Isaac Sim 6.0.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.0.0/)

- Robot Simulation
- Articulation Controller
- Mobile Robot Controllers
- Motion Generation (Deprecated)
- Motion Generation
- Motion Generation Extension API Documentation
- Kinematics Solvers
- Trajectory Generation
- Path Planner Algorithm
- Lula RRT
- Motion Policy Algorithm
- RMPflow
- RMPflow Tuning Guide
- Lula Robot Description and XRDF Editor
- Lula RMPflow
- Lula RRT
- Lula Kinematics Solver
- Lula Trajectory Generator
- Configuring RMPflow for a New Manipulator
- cuRobo and cuMotion
- Surface Gripper Extension
- Grasp Editor
- Reinforcement Learning Policies Examples in Isaac Sim
- Robot Simulation Tips
- Useful Links
- Robot Motion (Experimental)
- Motion Generation (Experimental)
- Scene Interaction
- Controllers and the RobotState
- Trajectory Planning and Execution
- cuMotion Integration
- Robot Configuration Tutorial
- cuMotion World Interface Tutorial
- RMPflow Tutorial
- Graph-Based Motion Planner Tutorial
- Trajectory Generator Tutorial
- Trajectory Optimizer Tutorial
- PINK Integration
- Robot Configuration Tutorial
- IK Controller Tutorial
- Multi-Task Tutorial

<!-- page: robot_simulation/index | Robot Simulation -->

# Robot Simulation

**Note**

We are introducing a new [Motion Generation (Experimental)](Robot_Simulation.md) API which aims to package all Isaac Sim control algorithms (wheeled robots, manipulators, humanoids) under a single framework. This new API provides a flexible controller composition system and simplifies building collision world models from your USD stage. This extension is documented under the [Robot Motion (Experimental)](Robot_Simulation.md) section.

The *Robot Simulation* section provides information on tools that you will need to move a robot. The lowest level of control is joint control. For the next level up, we separated the controllers by the robot types, for they represent the three types of controllers we provide in Isaac Sim:

- **Wheeled Robots**: use controllers that are based on universal formulas and require very few robot-specific parameters as inputs.
- **Manipulators**: use controllers that are based on complex optimization, therefore the same robot performing the same task could use many variety of controllers, each with a different optimization method. They often require the robot models in the optimization process.
- **Policy Controlled Robots**: uses controllers that are trained using reinforcement learning. They also has a much looser definition “controllers”, for they can have task and path planners embedded as well.

## Joint Level Control

## Wheeled Robots

## Manipulators

## Policy Controlled Robots

### Tips and Deep Dives

---

<!-- page: robot_simulation/articulation_controller | Articulation Controller -->

# Articulation Controller

**Deprecated**

This page documents the legacy `ArticulationController` / `SingleArticulation` / `ArticulationAction` Python API, which has been deprecated. For new development, use the `Articulation` class from `isaacsim.core.experimental.prims`. See [Robot Simulation Snippets](Python_Scripting_and_Tutorials.md) for end-to-end examples covering DOF position, velocity, and effort control, and the [Articulation](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html#isaacsim.core.experimental.prims.Articulation) API reference for the full method list.

**The OmniGraph node at the end of this page is still fully supported**, and wraps the updated [Articulation](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html#isaacsim.core.experimental.prims.Articulation) class.

## Overview

Articulation controller is the low level controller that controls joint position, joint velocity, and joint effort in Isaac Sim. The articulation controller can be interfaced using Python and OmniGraph.

**Note**

Angular units are expressed in radians while angles in USD are expressed in degrees and will be adjusted accordingly by the articulation controller.

## Python Interface

### Create the articulation controller

There are several ways to create the articulation controller. The articulation controller is usually created implicitly by applying articulation on a robot prim through the `SingleArticulation` class. However, the articulation controller can be created directly by importing the controller class before the simulation starts, but this approach will require you to create or pass in the `Articulation` during initialization.

**Single Articulation**

The snippet below will load and apply articulation on a franka robot.

```python
import isaacsim.core.utils.stage as stage_utils
from isaacsim.core.prims import SingleArticulation

usd_path = "/Path/To/Robots/FrankaRobotics/FrankaPanda/franka.usd"
prim_path = "/World/envs/env_0/panda"

# load the Franka Panda robot USD file
stage_utils.add_reference_to_stage(usd_path, prim_path)
# wrap the prim as an articulation
prim = SingleArticulation(prim_path=prim_path, name="franka_panda")
```

**Articulation Controller**

```python
import isaacsim.core.utils.stage as stage_utils
from isaacsim.core.api.controllers.articulation_controller import ArticulationController

usd_path = "/Path/To/Robots/FrankaRobotics/FrankaPanda/franka.usd"
prim_path = "/World/envs/env_0/panda"

# load the Franka Panda robot USD file
stage_utils.add_reference_to_stage(usd_path, prim_path)
# Create the articulation controller
articulation_controller = ArticulationController()
```

### Initialize the controller

After the simulation is started, the robot articulation must be initialized before any commands can be passed to the robot.

**Single Articulation**

The more common approach is by initializing the single articulation object that you have created earlier, this will initialize the articulation controller and articulation view stored in the SingleArticulation object

```python
prim.initialize()
```

**Articulation Controller**

After the simulation starts, the articulation controller must be initialzied with an articulation view. Articulation view is the backend for selecting the joints and applying joint actions.

For example, the code snippet below creates an articulation view with the Franka robot and initializes the articulation controller.

```python
from isaacsim.core.prims import Articulation

# Create the articulation view
articulation_view = Articulation(prim_paths_expr="/World/envs/env_0/panda", name="franka_panda_view")
# Initialize the articulation controller
articulation_controller.initialize(articulation_view)
```

### Articulation Action

Joint controls commands are packaged in `ArticulationAction` objects first, before sending them to the articulation controller. The articulation controller allows you to specify the command joint postion, velocity and effort, as well as joint indicies of the joints actuated.

If the joint indice is empty, the articulation action will assume the command will apply to all joints of the robot, and if any of the command is 0, articulation action will assume it is unactuated.

For example, the snippet below creates the command that closes the franka robot fingers: panda_finger_joint1 (7) and panda_finger_joint2 (8) to 0.0

```python
import numpy as np
from isaacsim.core.utils.types import ArticulationAction

action = ArticulationAction(joint_positions=np.array([0.0, 0.0]), joint_indices=np.array([7, 8]))
```

This snippet creates the command that moves all the robot joints to the indicated position

```python
import numpy as np
from isaacsim.core.utils.types import ArticulationAction

action = ArticulationAction(joint_positions=np.array([0.0, -1.0, 0.0, -2.2, 0.0, 2.4, 0.8, 0.04, 0.04]))
```

**Important**

Make sure the joint commands matches the order and the number of joint indices passed in to the articulation action. If joint indice is not passed in, make sure the command matches the number of joints in the robot.

**Note**

A joint can only be controlled by one control method. For example a joint cannot be controlled by both desired position and desired torque

### Apply Action

The `apply_action` function in both `SingleArticulation` and `ArticulationController` classes will apply the `ArticulationAction` you created earlier to the robot.

**Single Articulation**

```python
prim.apply_action(action)
```

**Articulation Controller**

```python
articulation_controller.apply_action(action)
```

### Script Editor Example

You can try out basic articulation controller examples by running the following code snippets in the Script Editor. For more advanced usage, it is recommended to follow the [Core API Tutorial Series](Python_Scripting_and_Tutorials.md).

**Single Articulation**

```python
import asyncio

import numpy as np
from isaacsim.core.api.world import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.storage.native import get_assets_root_path


async def robot_control_example():
    if World.instance():
        World.instance().clear_instance()
    world = World()
    await world.initialize_simulation_context_async()
    world.scene.add_default_ground_plane()

    # Load the robot USD file
    usd_path = get_assets_root_path() + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
    prim_path = "/World/envs/env_0/panda"
    add_reference_to_stage(usd_path, prim_path)

    # Create SingleArticulation wrapper (automatically creates articulation controller)
    robot = SingleArticulation(prim_path=prim_path, name="franka_panda")
    await world.reset_async()

    # Initialize the robot (initializes articulation controller internally)
    robot.initialize()

    # Run simulation
    await world.play_async()

    # Get current joint positions
    current_positions = robot.get_joint_positions()
    print(f"Current joint positions: {current_positions}")

    # Create target positions
    target_positions = np.array([0.0, -1.5, 0.0, -2.8, 0.0, 2.8, 1.2, 0.04, 0.04])

    # Create and apply articulation action
    action = ArticulationAction(joint_positions=target_positions)
    robot.apply_action(action)

    await asyncio.sleep(5.0)  # Run for 5 seconds to reach target positions

    # Get current joint positions
    current_positions = robot.get_joint_positions()
    print(f"Current joint positions: {current_positions}")

    world.pause()


# Run the example
asyncio.ensure_future(robot_control_example())
```

**Articulation Controller**

```python
import asyncio

import numpy as np
from isaacsim.core.api.controllers.articulation_controller import ArticulationController
from isaacsim.core.api.world import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.storage.native import get_assets_root_path


async def robot_control_example():
    if World.instance():
        World.instance().clear_instance()
    world = World()
    await world.initialize_simulation_context_async()
    world.scene.add_default_ground_plane()

    # Load the robot USD file
    usd_path = get_assets_root_path() + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
    prim_path = "/World/envs/env_0/panda"
    add_reference_to_stage(usd_path, prim_path)

    # Create Articulation view for the robot
    robot_view = Articulation(prim_paths_expr=prim_path, name="franka_panda_view")

    # Create and initialize the articulation controller with the articulation view
    articulation_controller = ArticulationController()
    articulation_controller.initialize(robot_view)

    # Run simulation
    await world.play_async()

    # Get current joint positions
    current_positions = robot_view.get_joint_positions()
    print(f"Current joint positions: {current_positions}")

    # Create target positions
    target_positions = np.array([0.0, -1.5, 0.0, -2.8, 0.0, 2.8, 1.2, 0.04, 0.04])

    # Create and apply articulation action
    action = ArticulationAction(joint_positions=target_positions)
    articulation_controller.apply_action(action)

    await asyncio.sleep(5.0)  # Run for 5 seconds to reach target positions

    # Get current joint positions
    current_positions = robot_view.get_joint_positions()
    print(f"Current joint positions: {current_positions}")

    world.pause()


# Run the example
asyncio.ensure_future(robot_control_example())
```

## OmniGraph Interface

The articulation controller can also be accessed through OmniGraph nodes, providing a visual, node-based approach to robot control.

### Input Parameters

The articulation controller OmniGraph node accepts the following input parameters:

| Input Parameter | Description |
| --- | --- |
| **execIn** | Input execution trigger - connects to other nodes to control when the articulation controller runs |
| **targetPrim** | The prim containing the robot articulation root. Leave empty if using robotPath |
| **robotPath** | String path to the robot articulation root. Leave empty if using targetPrim |
| **jointIndices** | Array of joint indices to control. Leave empty to control all joints or use jointNames |
| **jointNames** | Array of joint names to control. Leave empty to control all joints or use jointIndices |
| **positionCommand** | Desired joint positions. Leave empty if not using position control |
| **velocityCommand** | Desired joint velocities. Leave empty if not using velocity control |
| **effortCommand** | Desired joint efforts/torques. Leave empty if not using effort control |

### Usage Guidelines

**Important**

**Parameter Validation**: Ensure joint commands match the order and number of joint indices or joint names. If neither joint indices nor joint names are specified, the command must match the total number of joints in the robot.

**Note**

**Control Method Limitation**: A joint can only be controlled by one method at a time. For example, a joint cannot be controlled by both position and effort commands simultaneously.

### Example Usage

For a complete example of the articulation controller OmniGraph node in action, see the `mock_robot_rigged` asset in the Content Browser at **Isaac Sim > Samples > Rigging > MockRobot > mock_robot_rigged.usd**.

---

<!-- page: robot_simulation/mobile_robot_controllers | Mobile Robot Controllers -->

# Mobile Robot Controllers

**Note**

For new controller development, consider using the newer experimental motion generation API in [Motion Generation (Experimental)](Robot_Simulation.md), which provides improved interfaces and additional features.

## Differential controller

The differential controller uses the speed differential between the left and right wheels to control the robot’s linear and angular velocity. The differential robot enables the robot to turn in place and is used in the NVIDIA Nova Carter robot.

### The Math

\[ \begin{align}\begin{aligned}\omega_R &= \frac{1}{2r}(2V + \omega l_{tw})\\\omega_L &= \frac{1}{2r}(2V - \omega l_{tw})\end{aligned}\end{align} \]

where \(\omega\) is the desired angular velocity, \(V\) is the desired linear velocity, \(r\) is the radius of the wheels, and \(l_{tw}\) is the distance between them. \(\omega_R\) is the desired right wheel angular velocity and \(\omega_L\) is the desired left wheel angular velocity.

### OmniGraph Node

| Input Commands | description |
| --- | --- |
| execIn | Input execution |
| wheelRadius | Radius of the wheels in meters |
| wheelDistance | Distance between the wheels in meters |
| dt | Delta time in seconds |
| maxAcceleration | Max linear acceleration for moving forward and reverse in m/s^2, 0.0 means not set |
| maxDeceleration | Max linear breaking of the robot in m/s^2, 0.0 means not set |
| maxAngularAcceleration | Max angular acceleration of the robot in rad/s^2, 0.0 means not set |
| maxLinearSpeed | Max linear speed allowed for the robot in m/s, 0.0 means not set |
| maxAngularSpeed | Max angular speed allowed for the robot in rad/s, 0.0 means not set |
| maxWheelSpeed | Max wheel speed in rad/s |
| Desired Linear Velocity | Desired linear velocity in m/s |
| Desired Angular Velocity | Desired angular velocity in rad/s |

| Output Commands | description |
| --- | --- |
| VelocityCommand | Velocity command for the left and right wheel in m/s and rad/s |

**Note**

`VelocityCommand` is ordered as `[left_wheel_velocity, right_wheel_velocity]`. When wiring this output to an Articulation Controller, list the wheel joint names or indices in the same left-wheel, right-wheel order.

### Python

The code snippet below setups the differential controller for a NVIDIA Jetbot with a wheel radius of 3 cm and a base of 11.25cm, with a linear speed of 0.3m/s and angular speed of 1.0rad/s.

```python
# Reference: source/standalone_examples/api/isaacsim.robot.wheeled_robots.examples/jetbot_differential_move.py
# Timeline: use app_utils (play/stop/is_playing) instead of omni.timeline. Use app_utils.update_app(steps=N) instead of for-loop simulation_app.update(); same for other mobile_robot_controllers examples.

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import DomeLight
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot.experimental.wheeled_robots.controllers import DifferentialController
from isaacsim.robot.experimental.wheeled_robots.robots import WheeledRobot
from isaacsim.storage.native import get_assets_root_path

DEVICE = "cpu"

assets_root_path = get_assets_root_path()
if assets_root_path is None:
    raise RuntimeError("Could not find Isaac Sim assets folder")
jetbot_asset_path = assets_root_path + "/Isaac/Robots/NVIDIA/Jetbot/jetbot.usd"

stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)
stage_utils.add_reference_to_stage(
    usd_path=assets_root_path + "/Isaac/Environments/Grid/default_environment.usd",
    path="/World/ground",
)
dome_light = DomeLight("/World/DomeLight")
dome_light.set_intensities(500)

my_jetbot = WheeledRobot(
    paths="/World/Jetbot",
    wheel_dof_names=["left_wheel_joint", "right_wheel_joint"],
    usd_path=jetbot_asset_path,
    positions=[0.0, 0.0, 0.05],
)
my_controller = DifferentialController(wheel_radius=0.03, wheel_base=0.1125)

# Setup simulation and disable GPU dynamics for this example.
SimulationManager.setup_simulation(dt=1.0 / 60.0, device=DEVICE)
physics_scene = SimulationManager.get_physics_scenes()[0]
physics_scene.set_enabled_gpu_dynamics(False)
app_utils.play()
app_utils.update_app(steps=10)

# Simulation loop: apply [linear_speed, angular_speed]; e.g. 0.3 m/s, 1.0 rad/s.
linear_speed = 0.3
angular_speed = 1.0
step_count = 0
max_test_steps = 60
while simulation_app.is_running():
    simulation_app.update()
    step_count += 1
    if app_utils.is_playing():
        velocities = my_controller.forward([linear_speed, angular_speed])
        my_jetbot.apply_wheel_actions(velocities)
    if args.test and step_count >= max_test_steps:
        break

app_utils.stop()
simulation_app.close()
```

## Holonomic Controller

The holonomic controller computes the joint drive commands required on omni-directional robots to produce the commanded forward, lateral, and yaw speeds of the robot. An example of a holonomic robot is the NVIDIA Kaya robot. The problem is framed as a quadratic program to minimize the residual “net force” acting on the center of mass.

**Note**

The wheel joints of the robot prim must have additional attributes to definine the roller angles and radii of the mecanum wheels.

```python
joint_prim = stage.GetPrimAtPath("/World/robot/wheel_joint")
joint_prim.CreateAttribute("isaacmecanumwheel:radius", Sdf.ValueTypeNames.Float).Set(0.12)
joint_prim.CreateAttribute("isaacmecanumwheel:angle", Sdf.ValueTypeNames.Float).Set(10.3)
```

The `HolonomicRobotUsdSetup` class automates this process.

### The Math

The cost funciton is defined as the control input to the robot joints. By minimizing the control inputs, excess acceleration and be reduced.

\[J = min(X^T \cdot X)\]

The equality constrains are set by the linear and angular target velocity Inputs:

\[ \begin{align}\begin{aligned}v_{input} &= V^T \cdot X\\w_{input} &= (V \times D_{wheel dist to COM}) \cdot X\end{aligned}\end{align} \]

### OmniGraph Node

| Input Commands | description |
| --- | --- |
| execIn | Input execution |
| wheelRadius | Array of wheel radius in meters |
| wheelPositions | Position of the wheel with respect to chassis’ center of mass in meters |
| wheelOrientations | Orientation of the wheel with respect to chassis’ center of mass frame |
| mecanumAngles | Angles of the mecanum wheels with respect to wheel’s rotation axis in radians |
| wheelAxis | The rotation axis of the wheels |
| upAxis | The up axis (default to z axis) |
| Velocity Commands for the vehicle | Velocity in x and y (m/s) and rotation (rad/s) |
| maxLinearSpeed | Maximum speed allowed for the vehicle in m/s |
| maxAngularSpeed | Maximum angular rotation speed allowed for the vehicles in rad/s |
| maxWheelSpeed | Maximum rotation speed allowed for the wheel joints in rad/s |
| linearGain | Gain for the linear velocity input |
| angularGain | Gain for the angular input |

| Output Commands | description |
| --- | --- |
| jointVelocityCommand | Velocity command for the wheel joints in rad/s |

### Python

The code snippet below computes the joint velocity output for a three wheeled NVIDIA Kaya holonomic robot with command velocity of [1.0, 1.0, 0.1]

```python
# Reference: source/standalone_examples/api/isaacsim.robot.wheeled_robots.examples/kaya_holonomic_move.py

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import DomeLight
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot.experimental.wheeled_robots.controllers import HolonomicController
from isaacsim.robot.experimental.wheeled_robots.robots import (
    HolonomicRobotUsdSetup,
    WheeledRobot,
)
from isaacsim.storage.native import get_assets_root_path

DEVICE = "cpu"

assets_root_path = get_assets_root_path()
if assets_root_path is None:
    raise RuntimeError("Could not find Isaac Sim assets folder")
kaya_asset_path = assets_root_path + "/Isaac/Robots/NVIDIA/Kaya/kaya.usd"

stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)
stage_utils.add_reference_to_stage(
    usd_path=assets_root_path + "/Isaac/Environments/Grid/default_environment.usd",
    path="/World/ground",
)
# Add dome light to illuminate the whole environment (not just one spot)
dome_light = DomeLight("/World/DomeLight")
dome_light.set_intensities(500)

my_kaya = WheeledRobot(
    paths="/World/Kaya",
    wheel_dof_names=["axle_0_joint", "axle_1_joint", "axle_2_joint"],
    usd_path=kaya_asset_path,
    positions=[0.0, 0.0, 0.02],
    orientations=[1.0, 0.0, 0.0, 0.0],
)

# HolonomicRobotUsdSetup reads wheel geometry from USD for the controller.
kaya_setup = HolonomicRobotUsdSetup(
    robot_prim_path=my_kaya.paths[0],
    com_prim_path="/World/Kaya/base_link/control_offset",
)
(
    wheel_radius,
    wheel_positions,
    wheel_orientations,
    mecanum_angles,
    wheel_axis,
    up_axis,
) = kaya_setup.get_holonomic_controller_params()
my_controller = HolonomicController(
    wheel_radius=wheel_radius,
    wheel_positions=wheel_positions,
    wheel_orientations=wheel_orientations,
    mecanum_angles=mecanum_angles,
    wheel_axis=wheel_axis,
    up_axis=up_axis,
)

# Setup simulation and disable GPU dynamics for this example.
SimulationManager.setup_simulation(dt=1.0 / 60.0, device=DEVICE)
physics_scene = SimulationManager.get_physics_scenes()[0]
physics_scene.set_enabled_gpu_dynamics(False)
app_utils.play()
app_utils.update_app(steps=10)

# Simulation loop: apply [forward, lateral, yaw]; e.g. 1.0, 1.0, 0.1.
command = [1.0, 1.0, 0.1]
step_count = 0
max_test_steps = 60
while simulation_app.is_running():
    simulation_app.update()
    step_count += 1
    if app_utils.is_playing():
        velocities = my_controller.forward(command)
        my_kaya.apply_wheel_actions(velocities)
    if args.test and step_count >= max_test_steps:
        break

app_utils.stop()
simulation_app.close()
```

## Ackermann Controller

The Ackermann controller is commonly used for robots with steerable wheels, an example of steerable robot is the NVIDIA leatherback robot. The Ackermann controller in Isaac Sim assumes the desired steering angle and linear velocity are provided, and based on the robot geometry

### The Math

Compute the steering angle offset between the left and right steering wheels:

\[ \begin{align}\begin{aligned}R_{icr} &= \frac{l_{wb}}{tan(\theta_{steer})}\\\theta_L &= \arctan[\frac{l_{wb}}{R_{icr} - 0.5 * l_{tw}}]\\\theta_R &= \arctan[\frac{l_{wb}}{R_{icr} + 0.5 * l_{tw}}]\end{aligned}\end{align} \]

where \(R_{icr}\) is the radius to the instantaneous center of rotation, \(\theta_{steer}\) is the desired steering angle, \(l_{wb}\) is the distance between rear and front axles (wheel base), \(l_{tw}\) is the track width

Compute the individual wheel velocities (Forward steering case):

First step is to find the distance between the wheels and the instantaneous center of rotation.

\[ \begin{align}\begin{aligned}D_{front} &= \sqrt{ (R_{icr} \pm 0.5 l_{tw})^2 + (l_{wb})^2 }\\D_{rear} &= R_{icr} \pm 0.5 l_{tw}\end{aligned}\end{align} \]

**Note**

for \(\pm\), use \(-\) for the wheel closer to the \(R_{icr}\) and \(+\) for the wheel further to the \(R_{icr}\)

Then desired wheel velocity can be computed

\[ \begin{align}\begin{aligned}\omega_{front} &= \frac{V_{desired}}{R_{icr}} \cdot \frac{D_{front}}{r_{front}}\\\omega_{rear} &= \frac{V_{desired}}{R_{icr}} \cdot \frac{D_{rear}}{r_{rear}}\end{aligned}\end{align} \]

Where \(V_{desired}\) is the desired linear velocity, \(r_{front}\) is the desired front wheel radius, and \(r_{rear}\) is the desired rear wheel radius.

### OmniGraph Node

| Input Commands | description |
| --- | --- |
| execIn | Input execution |
| acceleration | Desired forward acceleration for the robot in m/s^2 |
| speed | Desired forward speed in m/s |
| steeringAngle | Desired steering angle in radians, by default it is positive for turning left for a front wheel drive |
| currentLinearVelocity | Current linear velocity of the robot in m/s |
| wheelBase | Distance between the front and rear axles of the robot in meters |
| trackWidth | Distance between the left and right rear wheels of the robot in meters |
| turningWheelRadius | Radius of the front wheels of the robot in meters |
| maxWheelVelocity | Maximum angular velocity of the robot wheel in rad/s |
| invertSteeringAngle | Flips the sign of the steering angle, Set to true for rear wheel steering |
| useAcceleration | Use acceleration as an input, Set to false to use speed as input instead |
| maxWheelRotation | Maximum angle of rotation for the front wheels in radians |
| dt | Delta time for the simulation step |

| Output Commands | description |
| --- | --- |
| execOut | Output execution |
| leftWheelAngle | Angle for the left turning wheel in radians |
| rightWheelAngle | Angle for the right turning wheel in radians |
| wheelRotationVelocity | Angular velocity for the turning wheels in rad/s |

### Python

The python snippet below creates an Ackermann controller for a NVIDIA Leatherback robot with a wheel base of 1.65m, track width of 1.25m, and wheel radius of 0.25m, sending it a desired forward velocity of 1.1 m/s and steering angle of 0.1 rad.

```python
# Ackermann steering example using the experimental API (no core World).
# Uses Articulation from core.experimental.prims and AckermannController from
# isaacsim.robot.experimental.wheeled_robots.

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import DomeLight
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot.experimental.wheeled_robots.controllers import AckermannController
from isaacsim.storage.native import get_assets_root_path

DEVICE = "cpu"

assets_root_path = get_assets_root_path()
if assets_root_path is None:
    raise RuntimeError("Could not find Isaac Sim assets folder")
leatherback_asset_path = assets_root_path + "/Isaac/Robots/NVIDIA/Leatherback/leatherback.usd"
leatherback_prim_path = "/World/Leatherback"

stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)
stage_utils.add_reference_to_stage(
    usd_path=assets_root_path + "/Isaac/Environments/Grid/default_environment.usd",
    path="/World/ground",
)
dome_light = DomeLight("/World/DomeLight")
dome_light.set_intensities(500)
stage_utils.add_reference_to_stage(usd_path=leatherback_asset_path, path=leatherback_prim_path)

my_leatherback = Articulation(leatherback_prim_path)

# Steering joints (position control) and wheel joints (velocity control)
steering_joint_names = [
    "Knuckle__Upright__Front_Left",
    "Knuckle__Upright__Front_Right",
]
wheel_joint_names = [
    "Wheel__Knuckle__Front_Left",
    "Wheel__Knuckle__Front_Right",
    "Wheel__Upright__Rear_Left",
    "Wheel__Upright__Rear_Right",
]

steering_dof_indices = my_leatherback.get_dof_indices(steering_joint_names)
wheel_dof_indices = my_leatherback.get_dof_indices(wheel_joint_names)

wheel_base = 1.65
track_width = 1.25
wheel_radius = 0.25
desired_forward_vel = 1.1  # m/s
desired_steering_angle = 0.1  # rad
acceleration = 0.0
steering_velocity = 0.0
dt = 0.0

controller = AckermannController(
    wheel_base=wheel_base,
    track_width=track_width,
    front_wheel_radius=wheel_radius,
    back_wheel_radius=wheel_radius,
)
# Command: [steering_angle, steering_angle_velocity, speed, acceleration, dt]
joint_positions, joint_velocities = controller.forward(
    [desired_steering_angle, steering_velocity, desired_forward_vel, acceleration, dt]
)

# Setup simulation and disable GPU dynamics for this example.
SimulationManager.setup_simulation(dt=1.0 / 60.0, device=DEVICE)
physics_scene = SimulationManager.get_physics_scenes()[0]
physics_scene.set_enabled_gpu_dynamics(False)
app_utils.play()
app_utils.update_app(steps=10)

# Simulation loop: apply steering positions and wheel velocities.
step_count = 0
max_test_steps = 60
while simulation_app.is_running():
    simulation_app.update()
    step_count += 1
    if app_utils.is_playing() and joint_positions is not None and joint_velocities is not None:
        my_leatherback.set_dof_position_targets(
            joint_positions,
            dof_indices=steering_dof_indices,
        )
        my_leatherback.set_dof_velocity_targets(
            joint_velocities,
            dof_indices=wheel_dof_indices,
        )
    if args.test and step_count >= max_test_steps:
        break

app_utils.stop()
simulation_app.close()
```

---

<!-- page: manipulators/motion_generation_overview | Motion Generation (Deprecated) -->

# Motion Generation (Deprecated)

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features.

Lula is a high-performance motion generation library for robotic manipulation. RMPflow provides real-time, reactive local policies to guide a robot manipulator to a task space target while avoiding dynamic obstacles. A suite of Rapidly-exploring Random Tree (RRT) algorithms, including RRT-Connect and JT-RRT, deliver global planning solutions in static environments. Additionally, the trajectory generation tools in Lula provide time-optimal trajectories for paths described as a series of c-space and task-space moves. Finally, Lula provides interfaces to the performant forward and inverse kinematic solvers underpinning the higher-level motion generation tools.

NVIDIA Isaac Sim also interfaces with [cuRobo](https://curobo.org), a high-performance, GPU-accelerated robotics motion generation library that adds additional features to NVIDIA Isaac Sim such as batched collision-free inverse kinematics, collision-free motion planning, and reactive control in the presence of obstacles represented as meshes or Nvblox maps. For more information, see the [cuRobo tutorial](Robot_Simulation.md).

## Examples

**Interactive Examples**

To locate the interactive examples, go to **Windows** > **Examples** > **Robotics Examples** and open the **Robotics Examples** tab if it’s not already. Select one of the following examples from the browser, read the **Information** tab on the right hand side of the browser window for instructions on how to run it.

- Follow Target Example: **Manipulation > Follow Target**
- RoboFactory Example: **Multi-Robot > RoboFactory**
- RoboParty Example: **Multi-Robot > RoboParty**

**Note**

Pressing **STOP**, then **PLAY** in this workflow might not reset the world properly. Use the **RESET** button instead.

**Standalone Examples**

To run a standalone example, navigate to your `<isaac_sim_root_dir>`, then use `./python.sh` for Linux or `python.bat` for Windows to run the example scripts listed here.

- Follow Target with RMPflow (Franka): `standalone_examples/api/isaacsim.robot.experimental.manipulators/franka/follow_target_with_rmpflow.py`
- Follow Target with RMPflow (UR10): `standalone_examples/api/isaacsim.robot.experimental.manipulators/universal_robots/follow_target_with_rmpflow.py`
- Follow Target with IK (UR10): `standalone_examples/api/isaacsim.robot.experimental.manipulators/universal_robots/follow_target_with_ik.py`

---

<!-- page: manipulators/concepts/index | Motion Generation -->

# Motion Generation

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features.

The [Motion Generation](Robot_Simulation.md) provides an API that you can use to control objects within Isaac Sim. The API is made up of abstract interfaces for adding motion control algorithms to Isaac Sim. The interfaces in the [Motion Generation](Robot_Simulation.md) provide two basic utilities:

- Simplify the integration of new robotics algorithms into NVIDIA Isaac Sim.
- Provide a standard structure with which to compare similar robotics algorithms.

For example, if you have a robot that has not previously been described to Isaac Sim, you can use these APIs to define that robot and how it moves.

- Simplify the integration of new robotics algorithms into NVIDIA Isaac Sim.
- Provide a standard structure with which to compare similar robotics algorithms.

For example, if you have a robot that has not previously been described to Isaac Sim, you can use these APIs to define that robot and how it moves.

Three interfaces are provided in the Motion Generation Extension:

- [Motion Policy Algorithm](Robot_Simulation.md)
- [Path Planner](Robot_Simulation.md)
- [Kinematics Solvers](Robot_Simulation.md)

In Isaac Sim, the robot is specified using a USD file that gets added to the stage. However, we expect that robotics algorithms will have their own way of specifying the robot’s kinematic structure and custom parameters. To avoid interfering with any particular robot description format, the interfaces in the Motion Generation Extension include functions that facilitate the translation between the USD robot and a specific algorithm. Specifically, an algorithm can specify which joints in the robot it cares about, and the order in which it expects those joints to be listed. The helper classes provided in this extension, [Articulation Motion Policy](Robot_Simulation.md), [Path Planner Visualizer](Robot_Simulation.md), and [Articulation Kinematics Solver](Robot_Simulation.md), use the interface functions to appropriately map robot joint states between the USD robot articulation and an interface implementation.

In Isaac Sim, we use the word [Articulation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/articulations.html) to refer to the simulated robot represented through USD. The word “Articulation” is used as a prefix in the Motion Generation Extension to indicate utility classes that handle interfacing an algorithm with the simulated robot.

In addition, the **Motion Generation extension** includes a handful of special-purpose controllers that do not leverage *MotionPolicy* or *PathPlanner*.

## References

---

<!-- page: manipulators/concepts/motion_gen_api | Motion Generation Extension API Documentation -->

# Motion Generation Extension API Documentation

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features.

See the Isaac Sim Motion Generation Extension [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/deprecated/isaacsim.robot_motion.motion_generation/docs/index.html) for usage information. This API content is part of the broader Omniverse API documentation.

---

<!-- page: manipulators/concepts/kinematics_solver | Kinematics Solvers -->

# Kinematics Solvers

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features.

Like a [Motion Policy Algorithm](Robot_Simulation.md), a [Kinematics Solvers](Robot_Simulation.md) is an interface class with a single provided implementation. A *KinematicsSolver* is able to compute forward and inverse kinematics. A single implementation is provided using the NVIDIA-developed **Lula** library. (see [Lula Kinematics Solver](Robot_Simulation.md))

includes:

- Kinematics Solver
- Articulation Kinematics Solver
- Lula Kinematics Solver

## Kinematics Solver

The *KinematicsSolver* interface specifies functions for computing both forward and inverse kinematics at any available frame in the robot. Like a [Motion Policy Algorithm](Robot_Simulation.md), an instance of the *KinematicsSolver* class is not expected to use the same USD robot representation as NVIDIA Isaac Sim. A *KinematicsSolver* can have its own internal representation of the robot, and there are necessary interface functions for performing the mapping between the internal robot representation and the robot *Articulation*.

### Joint Names

An instance of the *KinematicsSolver* class must fulfill a function *KinematicsSolver.get_joint_names()* that specifies the joints of interest to the solver, and the order in which it expects them. Think of a robot arm mounted on a moving base. A *KinematicsSolver* can use only the URDF for the robot arm without knowing about the robot base. In this case, many of the joints in the robot *Articulation* would not be recognized by the *KinematicsSolver*.

When computing forward kinematics, the joint positions that are passed to the solver must correspond to the output of *KinematicsSolver.get_joint_names()*. Likewise, the output of inverse kinematics will have the same shape as *KinematicsSolver.get_joint_names()*. A mapping layer between the robot *Articulation* and the *KinematicsSolver* is provided in the [Articulation Kinematics Solver](Robot_Simulation.md) class.

### Frame Names

An instance of the *KinematicsSolver* class must fulfill a function *KinematicsSolver.get_all_frame_names()* to provide a list of frames in the robot’s kinematics chain that can have their positions referenced by name when solving either forward or inverse kinematics. The frame names returned by a *KinematicsSolver* do not have to match the frames present in the robot *Articulation*. Like joint names, the frame names come from the individual solver’s config file structure.

### Robot Base Pose

As with a [Motion Policy Algorithm](Robot_Simulation.md), a the *KinematicsSolver* interface includes a function *set_robot_base_pose()* that allows the caller to specify the location of the robot base. If this function has been called, the *KinematicsSolver* must apply appropriate transformations when computing forward and inverse kinematics. A *KinematicsSolver* operates in world coordinates. The solution to the forward kinematics will be translated and rotated according to the robot base pose to return the position of the end effector relative to the world frame, and the input to the inverse kinematics will be provided in the world coordinates and transformed so that it is relative to the robot base frame. If you prefers that the solver inputs are relative to the robot base frame, they can simply set the robot base pose to the origin.

### Collision Awareness

Implementations of the *KinematicsSolver* class do not need to be collision aware with external objects, but they have the option. A function *KinematicsSolver.supports_collision_avoidance() -> bool* must be implemented to indicate whether a particular *KinematicsSolver* supports collision avoidance. If a *KinematicsSolver* supports collision avoidance, it can fulfill the same set of world functions as a *MotionPolicy* ([Inputs: World State](Robot_Simulation.md)). If a solver is collision aware, it is especially important to specify the robot base pose correctly, as the positions of objects can only be queried relative to the world frame, and it is up to the solver to compute the positions of obstacles relative to the robot.

## Articulation Kinematics Solver

The *ArticulationKinematicsSolver* class exists to handle the mapping between the robot *Articulation* and an implementation of a [Kinematics Solvers](Robot_Simulation.md).

### Forward Kinematics

*ArticulationKinematicsSolver* wraps the forward kinematics function of a *KinematicsSolver* to query the joint positions of the robot *Articulation* and pass the appropriate joint positions to the *KinematicsSolver* in the order specified by *KinematicsSolver.get_joint_names()*. This allows the current position of the simulated robot end effector to be queried easily.

### Inverse Kinematics

*ArticulationKinematicsSolver* wraps the inverse kinematics to return the resulting joint positions as an *ArticulationAction* that can be directly applied to the robot *Articulation*. The current robot *Articulation* joint positions at the time this method is called are automatically used as a warm start in the IK calculation.

## Lula Kinematics Solver

The *LulaKinematicsSolver* implements the [Kinematics Solvers](Robot_Simulation.md) interface. The solver does not support collision avoidance with objects in the world. In addition to the functions in the *KinematicsSolver* interface, the *LulaKinematicsSolver* includes getters and setters for changing internal settings such as *LulaKinematicsSolver.set_max_iterations()* to set the maximum number of iterations before the IK computation returns a failure.

### Lula Kinematics Solver Configuration

Two files are necessary to configure Lula Kinematics for use with a new robot:

1. A URDF (universal robot description file), used for specifying robot kinematics as well as joint and link names. Position limits for each joint are also required. Other properties in the URDF are ignored and can be omitted; these include masses, moments of inertia, visual and collision meshes.
2. A supplemental robot description file in YAML format. In addition to enumerating the list of actuated joints that define the configuration space (c-space) for the robot, this file also includes sections for specifying the default c-space configuration. This file can also be used to specify fixed positions for unactuated joints.

---

<!-- page: manipulators/concepts/trajectory_interface | Trajectory Generation -->

# Trajectory Generation

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features.

In the Motion Generation extension, a workflow is provided for defining c-space and task-space trajectories. An interface is provided for a [Trajectory Interface](Robot_Simulation.md) class:

- Trajectory Interface
- Articulation Trajectory
- Lula Trajectory Generator

## Trajectory Interface

An interface is provided in the Motion Generation extension for defining a robot trajectory. An instance of the *Trajectory* interface must return robot c-space position as a continuous function of time within a specified time horizon. A *Trajectory* has four basic accessors:

- **start_time**: The earliest time at which this *Trajectory* will return a robot c-space position.
- **end_time**: The latest time at which this *Trajectory* will return a robot c-space position.
- **active_joints**: The names of the joints that this *Trajectory* is intended to control corresponding to the order the joint targets are returned.
- **joint_targets(time)**: Joint position/velocity targets as a function of time between *start_time* and *end_time*.

An instance of the *Trajectory* class can be used to directly control a robot by using it to initialize an [Articulation Trajectory](Robot_Simulation.md).

## Articulation Trajectory

The *ArticulationTrajectory* class is initialized using a robot *Articulation* and an instance of the *Trajectory* class. This class handles the mapping from a defined *Trajectory* to controlling a simulated robot *Articulation*. The *ArticulationTrajectory* class has two main functions:

- **get_action_at_time(time)**: Return an *ArticulationAction* at a time that is within the time horizon of the provided *Trajectory* object.
- **get_action_sequence(timestep)**: Return a list of *ArticulationAction* that interpolates between the provided *Trajectory* *start_time* and *end_time* by the specified timestep. This is a convenience method for when the timestep of the physics simulator is known to be fixed.

As a *Trajectory* only defines the robot behavior within the provided time horizon, it is necessary to bring the robot *Articulation* to the initial state of the *Trajectory* before attempting to follow a sequence of generated *ArticultionAction*.

## Lula Trajectory Generator

We provide a **Lula** implementation of a trajectory generator that can generate a *Trajectory* given c-space or task-space waypoints. Two classes are provided:

- *LulaCSpaceTrajectoryGenerator*
- *LulaTaskSpaceTrajectoryGenerator*

Both classes share the same required configuration information.

To configure Lula Trajectory Generators for a specific robot you must have the following files:

- A URDF (universal robot description file), used for specifying robot kinematics as well as joint and link names. Position limits for each joint are also required. Other properties in the URDF are ignored and can be omitted; these include masses, moments of inertia, visual and collision meshes.
- A supplemental robot description file in YAML format. In addition to enumerating the list of actuated joints that define the configuration space (c-space) for the robot, this file also includes sections for specifying the default c-space configuration, acceleration limits, or jerk limits. This file can also be used to specify fixed positions for unactuated joints.

### Lula C-Space Trajectory Generator

The `LulaCSpaceTrajectoryGenerator` class takes in a series of c-space waypoints that correspond to the c-space coordinates listed in the required robot description YAML file. The generator will use spline-based interpolation to connect the waypoints with an initial and final velocity of 0. The trajectory is time-optimal – that is, either the velocity, acceleration, or jerk limits are saturated at any given time to produce a trajectory with as short a duration as possible. The generator will return an instance of the *Trajectory* interface.

### Lula Task-Space Trajectory Generator

The `LulaTaskSpaceTrajectoryGenerator` class takes in a sequence of task-space targets and an end effector frame name (which must be a valid frame in the provided URDF file), and it returns an instance of the *Trajectory* interface if possible.

Task-space trajectories can be defined as a series of position and orientation targets. In this case, the generated trajectory will linearly interpolate in task-space between the provided targets.

Task-space trajectories can also be defined using the `lula.TaskSpacePathSpec` class, which provides a set of useful primitives to connect task-space waypoints such as creating an arc, pure rotation, pure translation.

Internally, a task-space trajectory is converted to a c-space trajectory using the [Lula Kinematics Solver](Robot_Simulation.md), and is then passed through the `LulaCSpaceTrajectoryGenerator`. For this reason, the `LulaTaskSpaceTrajectoryGenerator` class shares the same set of parameters as the `LulaCSpaceTrajectoryGenerator` class, with added parameters that affect how the task-space trajectory is converted to c-space.

---

<!-- page: manipulators/concepts/path_planner | Path Planner Algorithm -->

# Path Planner Algorithm

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features.

A [Path Planner](Robot_Simulation.md) is an algorithm that outputs a series of configuration space waypoints, which when linearly interpolated, produce a collision-free path from a starting c-space pose to a c-space or task-space target pose. The *PathPlanner* class provides an interface that specifies the necessary functions that must be fulfilled to specify a path planning algorithm that can interface with NVIDIA Isaac Sim.

An implementation is provided using the NVIDIA-developed **Lula** library (see [Lula RRT](Robot_Simulation.md)).

## Path Planner

The *PathPlanner* interface specifies functions for computing a series of configuration space waypoints, which when linearly interpolated, produce a collision-free path from a starting c-space pose to a c-space or task-space target pose. A *PathPlanner* uses the same set of functions to interface with the USD world as a [Motion Policy Algorithm](Robot_Simulation.md). Like a [Motion Policy Algorithm](Robot_Simulation.md), an instance of the *PathPlanner* class is not expected to use the same USD robot representation as NVIDIA Isaac Sim. A *PathPlanner* can have its own internal representation of the robot, and there are necessary interface functions for performing the mapping between the internal robot representation and the robot *Articulation*.

### Active and Watched Joints

The robot *Articulation* in Isaac Sim comes from a loaded USD file. This robot specification is not expected to perfectly match the specification used internally by a *PathPlanner*.

To perform the appropriate mapping, a *PathPlanner* has two functions it must fulfill:

- `PathPlanner.get_active_joints()`: joints that the *PathPlanner* is going to directly control to achieve the desired end effector target.
- `PathPlanner.get_watched_joints()`: joints that the *PathPlanner* observes to plan motions, but will not actively control. These are assumed to remain constant when generating a path.

Both functions return a list of joint names in the order that the *PathPlanner* expects to receive them.

For example, the Franka robot has nine degrees of freedom (DOFs):

- seven revolute joints for controlling the arm
- two prismatic joints for controlling its gripper

The robot *Articulation* exposes all nine degrees of freedom, but [Lula RRT](Robot_Simulation.md) only cares about the seven revolute joints when navigating the robot to a position target. It is not appropriate for RRT to take control of the gripper DOFs, because those DOFs can be controlled separately when performing a task such as pick-and-place. `RRT.get_active_joints()` returns the names of the seven revolute joints in the Franka robot. `RRT.get_watched_joints()` returns an empty list because the joint states of the gripper DOFs are irrelevant when navigating the Franka’s hand to a target position. Every time *RRT* returns joint targets for the Franka, it is returning arrays of length seven. When *RRT* is passed an argument such as `active_joint_positions`, it is expecting a vector of seven numbers that describe the joint positions of the Franka robot in the order specified by `RRT.get_active_joints()`.

### Inputs: World State

NVIDIA Isaac Sim provides a set of objects in `isaacsim.core.api.objects` that are intended to fully describe the simulated world. Only object primitives such as sphere and cone are supported. More advanced objects defined by meshes and point clouds will be added in a future release. A *PathPlanner* has an for each type of object that exists in `isaacsim.core.api.objects` for example:

\[PathPlanner.add_sphere(sphere: isaacsim.core.api.objects.sphere.*)\]

Objects in *isaacsim.core.api.objects* wrap objects that exist on the USD stage. As objects move around on the stage, their location can be retrieved on each frame using the representative object from `isaacsim.core.api.objects`. This means that after a *PathPlanner* has been passed an object, it can internally query the position of that object on the stage over time as needed. A *PathPlanner* queries all relevant obstacle positions from the `isaacsim.core.api.objects` that have been passed in when `PathPlanner.update_world()` is called, and passes the information to its internal world state.

It is not required that a specific *PathPlanner* actually implement an adder for every type of object that exists in `isaacsim.core.api.objects`. When a class inherits from *PathPlanner*, any unimplemented adder functions will throw warnings. For example, [Lula RRT](Robot_Simulation.md) supports spheres, capsules, and cuboids in its world representation. In environments with cones, *RRT* will ignore the cone objects, and a warning will be printed for each cone object that gets added.

### Inputs: Robot State

There are two methods for specifying robot state in a PathPlanner:

- The base pose of the robot can be specified to a *PathPlanner* using `PathPlanner.set_robot_base_pose()`. If this function is never called, the policy implementation can make a reasonable assumption about the position of the robot. [Lula RRT](Robot_Simulation.md) assumes that the robot is at the origin of the stage until it is told otherwise.
- `PathPlanner.compute_path(active_joint_positions, watched_joint_positions)` expects robot joint positions and velocities to be passed in using the order specified by `PathPlanner.get_active_joints()` and `PathPlanner.get_watched_joints()`.

### Outputs: Path

`PathPlanner.compute_path(active_joint_positions, watched_joint_positions)` returns a set of configuration space waypoints that can be linearly interpolated to produce a collision free trajectory to reach a target-pose. The c-space configurations output by a PathPlanner will correspond only to the active joints returned by `PathPlanner.get_active_joints()`. The path output by a *PathPlanner* is difficult to use on its own; a linearly interpolated path will have sharp corners in c-space. But, a *PathPlanner* can be a useful component in generating a high-quality trajectory through difficult environments.

A helper class is provided with the *PathPlanner* interface to enable easy visualization of planned paths connected by linear interpolation in the [Path Planner Visualizer](Robot_Simulation.md) class.

## Path Planner Visualizer

The *PathPlannerVisualizer* class is provided to make it easy to visualize the path output by a *PathPlanner*. This class handles the mapping between controllable DOFs in the robot *Articulation* and the active joints considered by the *PathPlanner*.

The main function of the class is `PathPlannerVisualizer.compute_plan_as_articulation_actions(max_c-space_dist)`. Calling this function queries the robot state from the robot *Articulation*, extracts and arranges the appropriate joints from the joint state to use the `PathPlanner.compute_path()` function, linearly interpolates the result, and then creates a valid list of *ArticulationAction* that can be passed to the robot *Articulation* one by one to produce the planned path. The *max_c-space_dist* function determines the density of the linear interpolation such that the L2 norm between any two c-space positions in the output is less than or equal to *max_c-space_dist*.

---

<!-- page: manipulators/concepts/lula_rrt | Lula RRT -->

# Lula RRT

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

We provide a **Lula** implementation of the classic Randomly-Exploring Random Tree (RRT) algorithm to fulfill the *PathPlanner* interface. Specifically, the c-space RRT is using RRT-Connect based on [[2]](Robot_Simulation.md), and the task-space RRT is using Jacobian transpose RRT based on [[3]](Robot_Simulation.md). The RRT implementation does not support orientation targets.

## Lula RRT Configuration

Three files are necessary to configure Lula RRT for use with a new robot:

1. A URDF (universal robot description file), used for specifying robot kinematics as well as joint and link names. Position limits for each joint are also required. Other properties in the URDF are ignored and can be omitted; these include masses, moments of inertia, visual and collision meshes.
2. A supplemental robot description file in YAML format. In addition to enumerating the list of actuated joints that define the configuration space (c-space) for the robot, this file also includes sections for specifying the default c-space configuration. This file can also be used to specify fixed positions for unactuated joints.
3. A configuration file in the YAML format specifying parameters for the RRT algorithm such as termination conditions, exploration weights, and step size. These parameters can be modified programmatically with the *RRT.set_param()* function.

## References

[[2](Robot_Simulation.md)]

J. J. Kuffner and S. M. LaValle, “RRT-connect: An efficient approach to single-query path planning,” Proceedings 2000 ICRA. Millennium Conference. IEEE International Conference on Robotics and Automation. Symposia Proceedings (Cat. No.00CH37065), 2000, pp. 995-1001 vol.2, doi: 10.1109/ROBOT.2000.844730.

[[3](Robot_Simulation.md)]

M. Vande Weghe, D. Ferguson and S. S. Srinivasa, “Randomized path planning for redundant manipulators without inverse kinematics,” 2007 7th IEEE-RAS International Conference on Humanoid Robots, 2007, pp. 477-482, doi: 10.1109/ICHR.2007.4813913.

---

<!-- page: manipulators/concepts/motion_policy | Motion Policy Algorithm -->

# Motion Policy Algorithm

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features.

An Isaac Sim motion policy is a collision aware algorithm that outputs actions on each frame to navigate a single robot to a single task-space target. The *MotionPolicy* class is an interface that is designed to be basic to fulfill, but complete enough that an implementation of a *MotionPolicy* can be used alongside the [Articulation Motion Policy](Robot_Simulation.md) class to start moving the simulated robot around with just a few lines of code.

A single flexible *MotionPolicy* is provided based on the implementation of **RMPflow** in the NVIDIA-developed **Lula** library (see [RMPflow](Robot_Simulation.md)).

Broadly defined, a *motion policy* is a mathematical function that takes the current state of a robot (that is, position and velocity in generalized coordinates) and returns a quantity representing a desired change in that state. Such a policy can depend implicitly on variables representing one or more objectives or constraints, the state of the environment. The *MotionPolicy* interface has two forms of state as input:

- [Inputs: World State](Robot_Simulation.md)
- [Inputs: Robot State](Robot_Simulation.md)

The main output of a *MotionPolicy* are position and velocity targets for the robot on the next frame. A *MotionPolicy* is expected to be able to perform an internal world update and compute joint targets in real time (a few ms per frame).

## Active and Watched Joints

The robot *Articulation* in Isaac Sim comes from a loaded USD file. This robot specification is not expected to perfectly match the specification used internally by a *MotionPolicy*. To perform the appropriate mapping, a *MotionPolicy* has two functions it must fulfill:

- `MotionPolicy.get_active_joints()`: joints that the *MotionPolicy* is going to directly control to achieve the desired end effector target.
- `MotionPolicy.get_watched_joints()`: joints that the *MotionPolicy* observes to plan motions, but will not actively control.

Both functions return a list of joint names in the order that the *MotionPolicy* expects to receive them.

For example, the Franka robot has nine degrees of freedom (DOFs):

- seven revolute joints for controlling the arm
- two prismatic joints for controlling its gripper

The robot *Articulation* exposes all nine degrees of freedom, but [RMPflow](Robot_Simulation.md) only cares about the seven revolute joints when navigating the robot to a position target. It is not appropriate for RMPflow to take control of the gripper DOFs, because those DOFs can be controlled separately when performing a task such as pick-and-place. `RmpFlow.get_active_joints()` returns the names of the seven revolute joints in the Franka robot. `RmpFlow.get_watched_joints()` returns an empty list because the joint states of the gripper DOFs are irrelevant when navigating the Franka’s hand to a target position.

Every time *RmpFlow* returns joint targets for the Franka, it is returning arrays of length seven. When *RmpFlow* is passed an argument such as *active_joint_positions*, it is expecting a vector of seven numbers that describe the joint positions of the Franka robot in the order specified by `RmpFlow.get_active_joints()`.

## Inputs: World State

NVIDIA Isaac Sim provides a set of objects in `isaacsim.core.api.objects` that are intended to fully describe the simulated world. Only object primitives such as sphere and cone are supported. A *MotionPolicy* has an adder for each type of object that exists in `isaacsim.core.api.objects` for example, `MotionPolicy.add_sphere(sphere: isaacsim.core.api.objects.sphere.*)`. Objects in `isaacsim.core.api.objects` wrap objects that exist on the USD stage. As objects move around on the stage, their location can be retrieved on each frame using the representative object from `isaacsim.core.api.objects`. This means that after a *MotionPolicy* has been passed an object, it can internally query the position of that object on the stage over time as needed. A *MotionPolicy* queries all relevant obstacle positions from the `isaacsim.core.api.objects` that have been passed in when `MotionPolicy.update_world()` is called, and passes the information to its internal world state.

It is not required that a specific *MotionPolicy* actually implement an adder for every type of object that exists in `isaacsim.core.api.objects`. When a class inherits from *MotionPolicy*, any unimplemented adder functions will throw warnings. For example, [RMPflow](Robot_Simulation.md) supports spheres, capsules, and cuboids in its world representation. In environments with cones, RMPflow will ignore the cone objects, and a warning will be printed for each cone object that gets added.

## Inputs: Robot State

There are two methods for specifying robot state in a MotionPolicy:

- The base pose of the robot can be specified to a *MotionPolicy* using `MotionPolicy.set_robot_base_pose()`. If this function is never called, the policy implementation can make a reasonable assumption about the position of the robot. [RMPflow](Robot_Simulation.md) assumes that the robot is at the origin of the stage until it is told otherwise.
- `MotionPolicy.compute_joint_targets(active_joint_positions, active_joints_velocities, watched_joint_positions, watched_joint_velocities,...)` expects robot joint positions and velocities to be passed in using the order specified by `MotionPolicy.get_active_joints()` and `MotionPolicy.get_watched_joints()`.

## Outputs: Robot Joint Targets

`MotionPolicy.compute_joints_targets(active_joint_positions, active_joints_velocities, watched_joint_positions, watched_joint_velocities,...)` returns position and velocity targets for the robot *Articulation* on the next frame. The joint targets are for the active joints, and so they will have the same shape as the *active_joint_positions* argument. By passing a *MotionPolicy* to the [Articulation Motion Policy](Robot_Simulation.md) helper class, the work of translating the robot state between the robot *Articulation* and the *MotionPolicy* is done automatically using the outputs of `MotionPolicy.get_active_joints()` and `MotionPolicy.get_watched_joints()`. A *MotionPolicy* might expect joint targets to be used in a standard PD controller:

\[kp*(joint_position_targets-joint_positions) + kd*(joint_velocity_targets-joint_velocities)\]

Both position and velocity targets must always be returned by a *MotionPolicy*. NVIDIA Isaac Sim supports providing only position targets or only velocity targets. To match the default behavior of the Isaac Sim controller when only one target is set, you can set the *joint_velocity_targets* to zero for pure damping, and it can set the *joint_position_targets* to be equal to the current *joint_positions* to effectively remove the position term from the PD equation.

### Articulation Motion Policy

An *ArticulationMotionPolicy* is initialized using a robot *Articulation* object that represents the simulated robot, and a *MotionPolicy*. The purpose of this class is to handle the mapping of joints between the robot articulation and the policy automatically by using the outputs of `MotionPolicy.get_active_joints()` and `MotionPolicy.get_watched_joints()`. There is a single important function in this class: `ArticulationMotionPolicy.get_next_articulation_action()`. Calling this function queries the robot state from the robot *Articulation*, extracts and arranges the appropriate joints from the joint state to use the `MotionPolicy.compute_joint_targets()` function, and then creates a valid *ArticulationAction* that can be passed to the robot *Articulation* to generate motions.

In the Franka example discussed in [Active and Watched Joints](Robot_Simulation.md), the robot *Articulation* that represents the Franka expects nine DOF joint targets. *RmpFlow* only controls seven of the DOFs. The appropriate seven DOFs are passed to *RmpFlow*, and seven DOF joint position and velocity targets are returned. This 7-vector is mapped to a 9-vector, padding with *None* when no action is supposed to be taken for a particular joint. The *ArticulationAction* object that is returned contains a 9-vector for position and velocity targets, and this can be applied to the robot *Articulation* using `Articulation.get_articulation_controller().apply_action(articulation_action)`.

### Motion Policy Controller

The *MotionPolicyController* class wraps a motion policy into an instance of `isaacsim.core.api.controllers.BaseController`. Extensions representing individual robots such as `isaacsim.robot.manipulators.franka` have an instance of a *BaseController* for moving the robot around. The Franka robot can be moved to a target by importing `isaacsim.robot.manipulators.franka.controllers.RMPFlowController` and using the *forward* function.

---

<!-- page: manipulators/concepts/rmpflow | RMPflow -->

# RMPflow

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

[Riemannian Motion Policy (RMP)](Glossary.md) is a set of motion generation tools that underlies most Isaac Sim manipulator controls. It creates smooth trajectories for the robots with intelligent collision avoidance.

A **Riemannian Motion Policy**, or *RMP*, is an acceleration policy accompanied by a matrix \(M(q, \dot{q})\) that is sometimes called an inertia matrix, borrowing terminology from classical mechanics, but is also closely related to the concept of a Riemannian metric.

Leveraging the machinery of Riemannian geometry, *RMPflow* is a framework for combining RMPs representing multiple (possibly competing) objectives and constraints into a single global acceleration policy. Within this framework, the local RMPs can be defined on any number of intermediate task spaces (including the operational space of the end effector, generalizing operational space control). For details, refer to [*RMPflow: A computational graph for automatic motion policy generation*](https://arxiv.org/abs/1811.07049).

Broadly defined, a *motion policy* is a mathematical function that takes the current state of a robot (for example, position and velocity in generalized coordinates) and returns a quantity representing a desired change in that state. Such a policy can depend implicitly on variables representing one or more objectives or constraints, the state of the environment. An *acceleration policy* is a motion policy where the output is desired acceleration, \(\ddot q = \pi(q, \dot{q})\), resulting in a second-order differential equation.

For the purpose of controlling a robot by position or velocity control, typically motion policies are used where the output is position or velocity. Such policies can be produced from an acceleration policy using a numerical integration scheme such as Euler integration.

The [RMPflow Debugging Features](Robot_Simulation.md) section reviews functions belonging to RMPflow that are not part of the *MotionPolicy* interface. You can interact with RMPflow to control a robot that is already supported. If you are interested in the internal mechanics of RMPflow or want to configure RMPflow for an unsupported robot, continue reading the RMPflow documentation.

After reviewing the basics here, also see the [RMPflow Tuning Guide](Robot_Simulation.md) for practical advice on configuring RMPflow for a new robot.

## RMPflow Debugging Features

By directly interacting with an *RmpFlow* instance, you can access features that are not available in other *MotionPolicy* implementations. It is common for developers to want to decouple a [Motion Policy Algorithm](Robot_Simulation.md) from the simulated robot *Articulation* in NVIDIA Isaac Sim. For example, when the simulated robot is moving sluggishly, it is important to determine whether the *MotionPolicy* or the PD gains have been improperly tuned, but this can be difficult when both the PD gains and the *MotionPolicy* play a role in driving the robot joints (see [Outputs: Robot Joint Targets](Robot_Simulation.md)).

RMPflow provides visualization functions to clearly show the internal state of the algorithm as part of the stage. RMPflow uses collision spheres internally to avoid hitting obstacles in the world. These spheres can be visualized over time by calling `RmpFlow.visualize_collision_spheres()`. The visualization will stop when `RmpFlow.stop_visualizing_collision_spheres()` is called. The nominal end effector position can likewise be visualized with `RmpFlow.visualize_end_effector_position()` and `RmpFlow.stop_visualizing_end_effector()`.

On their own, the visualization functions can be used to make sure that RMPflow’s internal representation of the robot is reasonable, but it does not help to decouple the simulated robot from the *RmpFlow* internal representation of the robot.

On each frame when `RmpFlow.compute_joint_targets(active_joint_positions,...)` is called, the visualization is updated to use the `active_joint_positions`. This behavior can be turned off using `RmpFlow.set_ignore_state_updates(True)`. When *RmpFlow* is “ignoring state updates”, it starts ignoring the `active_joint_positions` argument, and instead begins internally tracking the believed state of the robot by assuming that is completely independent of the physical simulation of the robot. When *RmpFlow* is set to ignore state updates from the simulator, and the visualization functions are used, it becomes simple to determine if an undesirable robot behavior comes from *RmpFlow* or from the robot *Articulation* and its PD gains.

## RMPflow Configuration

Three files are necessary to configure RMPflow for use with a new robot:

- **A **URDF** (universal robot description file), used for specifying robot kinematics**

  as well as joint and link names. Position limits for each joint are also required. Other properties in the URDF are ignored and can be omitted; these include masses, moments of inertia, visual, and collision meshes.

- **A **supplementary robot description file** in YAML format. In addition to enumerating**

  the list of actuated joints that define the configuration space (c-space) for the robot, this file includes sections for specifying the default c-space configuration and sets of collision spheres used for collision avoidance. This file can also be used to specify fixed positions for unactuated joints.

- A **RMPflow configuration file** in YAML format, containing parameters for all enabled RMPs.

As a general mathematical framework, RMPflow does not prescribe the form that individual RMPs must take. The particular implementation of RMPflow in Lula (and by extension NVIDIA Isaac Sim) does however expose a pre-specified set of RMPs that have been constructed and empirically found to produce smooth reactive behaviors for a variety of manipulation tasks.

## C-Space Target RMP (*c-space_target_rmp*)

**Purpose:** Specifies a default c-space configuration for the robot, used for redundancy resolution.

**Definition:** Acceleration for this RMP is given by an equation similar to a PD controller, with a position gain and damping gain, but the magnitude of the position term is capped when the C-space distance exceeds a threshold. This cap avoids excessive forces when the configuration is far away from the target. Defining \(q\) to be the full configuration vector:

\[\ddot q = k_p r(q_0 - q) - k_d \dot q\,,\]

where the “robust capping function” \(r(p)\) is given by:

\[\begin{split}r(p) = \left \{ \begin{array}{cl} p, & ||p|| < \theta \\ \theta\, p / ||p|| & \textrm{otherwise.} \end{array} \right.\end{split}\]

The inertia matrix is proportional to the identity:

\[M = \mu I\]

The *c-space_target_rmp* section of the RMPflow configuration file contains an additional *inertia* parameter \(m\). When this parameter is nonzero, it results in the introduction of a conceptually separate RMP corresponding to zero c-space acceleration, \(\ddot q = 0\), with inertia matrix given by \(M = mI\).

**Parameters:**

Units assume revolute joints where \(q\) is expressed in radians. If joints are instead prismatic, *robust_position_term_thresh* will have units of meters.

| Name | Symbol | Units | Meaning |
| --- | --- | --- | --- |
| *metric_scalar* | \(\mu\) | - | Priority weight relative to other RMPs |
| *position_gain* | \(k_p\) | s-2 | Position gain, determining how strongly configuration is pulled toward target |
| *damping_gain* | \(k_d\) | s-1 | Damping gain, determining amount of “drag” |
| *robust_position_term_thresh* | \(\theta\) | rad | Distance in c-space at which the position correction vector is capped |
| *inertia* | \(m\) | - | Additional c-space inertia |

## Target RMP (*target_rmp*)

**Purpose:** Drives end effector toward specified position target.

**Definition:** Similar to the c-space target RMP, acceleration for this RMP resembles a PD controller, albeit with a slightly different strategy for capping the magnitude of the position correction vector.

\[\ddot x = k_p (x_0 - x) / (||x_0-x|| + \epsilon) - k_d \dot x\]

The inertia matrix blends between a rank-deficient metric \(S = n n^T`\), where \(n\) is the direction vector toward the target, and the identity \(I\).

Intuitively, \(S\) cares only about the direction toward the target (letting other RMPs such as the obstacle avoidance RMP control the orthogonal directions).

\(I\) cares about all directions.

The contribution of \(S\) is larger farther from the goal, allowing obstacles to push the system more effectively, while \(I\) dominates near the goal, encouraging faster convergence.

Blending is controlled by a radial basis function, specifically a Gaussian, that transitions from a minimum constant value far from the target to 1 near the target.

Near the target, an additional nonlinear “proximity boost” multiplier turns on. This factor takes the form of a Gaussian:

\[M = \left[\beta(x) b + (1-\beta(x))\right] \left[\alpha(x) M_\textrm{near} + (1-\alpha(x)) M_\textrm{far} \right]\]

where

\[\begin{split}\begin{array}{l} \alpha(x) = (1-\alpha_\textrm{min})\exp \left(\frac{-||x_0-x||^2}{2 \sigma_a^2}\right) + \alpha_\textrm{min} \\ \beta(x) = \exp \left(-\frac{||x_0 - x||^2}{2 \sigma_b^2}\right) \\ M_\textrm{near} = \mu_\textrm{near} I \\ M_\textrm{far} = \mu_\textrm{far} S = \frac{\mu_\textrm{far}}{||x_0-x||^2} (x_0-x)(x_0-x)^T\,. \end{array}\end{split}\]

**Parameters:**

| Name | Symbol | Units | Meaning |
| --- | --- | --- | --- |
| *accel_p_gain* | \(k_p\) | m/s2 | Position gain |
| *accel_d_gain* | \(k_d\) | s-1 | Damping gain |
| *accel_norm_eps* | \(\epsilon\) | m | Length scale controlling transition between constant acceleration region far from target and linear region near target |
| *metric_alpha_length_scale* | \(\sigma_a\) | m | Length scale of the Gaussian controlling blending between \(S\) and \(I\) |
| *min_metric_alpha* | \(\alpha_\textrm{min}\) | - | Controls the minimum contribution of the isotropic \(M_\textrm{near}\) term to the metric (inertia matrix) |
| *max_metric_scalar* | \(\mu_\textrm{near}\) | - | Metric scalar for the isotropic \(M_\textrm{near}\) contribution to the metric (inertia matrix) |
| *min_metric_scalar* | \(\mu_\textrm{far}\) | - | Metric scalar for the directional \(M_\textrm{far}\) contribution to the metric (inertia matrix) |
| *proximity_metric_boost_scalar* | \(b\) | - | Scale factor controlling the strength of boosting near the target |
| *proximity_metric_boost_length_scale* | \(\sigma_b\) | m | Length scale of the Gaussian controlling boosting near the target |
| *xi_estimator_gate_std_dev* | - | - | Unused parameter (to be removed in a future release) |

## Axis Target RMP (*axis_target_rmp*)

**Purpose:** Drives x-, y-, or z-axis of end effector frame toward target orientation. This RMP is used for general orientation targets (where an axis target RMP is added for each of the three axes) as well as for “partial pose” targets where only alignment of a single axis is desired.

**Note**

Partial pose targets are not supported by the Motion Generation extension.

**Definition:**

Similar to the (position) target RMP, the axis target RMP supports “proximity boosting,” but only when a target RMP is active at the same time. In this case, it’s the distance to the position target (\(||x_0-x||\)) that controls the strength of boosting.

The current and desired axis orientations are represented by unit vectors, denoted by \(n\) and \(n_0\) respectively. Acceleration is given by:

\[\ddot n = k_p (n_0 - n) - k_d \dot n\,\]

If a position target (that is, target RMP) is active, the metric has the form:

\[M_\textrm{boosted} = \left[\beta(x) b + (1-\beta(x))\right] \mu I\,\]

where:

\[\beta(x) = \exp \left(-\frac{||x_0 - x||^2}{2 \sigma_b^2}\right)\,\]

When no position target is active, this simplifies to:

\[M = \mu I\,.\]

**Parameters:**

| Name | Symbol | Units | Meaning |
| --- | --- | --- | --- |
| *accel_p_gain* | \(k_p\) | s-2 | Position gain |
| *accel_d_gain* | \(k_d\) | s-1 | Damping gain |
| *metric_scalar* | \(\mu\) | - | Priority weight relative to other RMPs |
| *proximity_metric_boost_scalar* | \(b\) | - | Scale factor controlling the strength of boosting near the position target |
| *proximity_metric_boost_length_scale* | \(\sigma_b\) | m | Length scale of the Gaussian controlling boosting near the position target |

## Joint Limit RMP (*joint_limit_rmp*)

**Purpose:** Avoids joint limits.

**Definition:** This is a one-dimensional RMP that depends on a single c-space coordinate (joint) and a corresponding upper or lower joint limit as specified in the URDF for the robot. If a robot has \(N\) joints, it follows that a total of \(2N\) joint limit RMPs will be introduced. The joint limits specified in the URDF can be padded (that is, made more conservative) by entering positive padding values in the *joint_limit_buffers* array in the RMPflow configuration file. For a given joint, the same padding value is used for both upper and lower limits.

The task space for this RMP consists of a shifted and scaled c-space coordinate, measuring the scaled distance to either the upper or lower joint limit. Without loss of generality, we consider a lower joint limit RMP. If \(q\) is the c-space coordinate for a given joint, and \(q_\textrm{upper}\) and \(q_\textrm{lower}\) are the upper and lower limits for that joint, respectively, we define:

\[x = \frac{q - q_\textrm{lower}}{q_\textrm{upper} - q_\textrm{lower}}\,\]

The acceleration for that coordinate is then given by:

\[\ddot x = \frac{k_p}{x^2/\ell_p^2 + \epsilon_p} - k_d \dot x\,\]

The metric (inertia matrix) is a scalar given by:

\[m = \left(1 - \frac{1}{1+\exp(-\dot x/v_m)}\right) \frac{\mu}{x/\ell_m + \epsilon_m}\,\]

**Parameters:**

| Name | Symbol | Units | Meaning |
| --- | --- | --- | --- |
| *metric_scalar* | \(\mu\) | - | Overall priority weight relative to other RMPs |
| *metric_length_scale* | \(\ell_m\) | - | Length scale controlling ramp-up of metric as joint limit is approached |
| *metric_exploder_eps* | \(\epsilon_m\) | - | Offset determining \(x\) value at which metric diverges |
| *metric_velocity_gate_length_scale* | \(v_m\) | s-1 | Scale determining rate at which metric increases with velocity in direction of barrier |
| *accel_damper_gain* | \(k_d\) | s-1 | Damping gain |
| *accel_potential_gain* | \(k_p\) | s-2 | Gain multiplying position barrier term |
| *accel_potential_exploder_length_scale* | \(\ell_p\) | - | Length scale controlling steepness of position barrier |
| *accel_potential_exploder_eps* | \(\epsilon_p\) | - | Offset limiting divergence of position barrier strength |

## Joint Velocity Limit RMP (*joint_velocity_cap_rmp*)

**Purpose:** Limits maximum joint velocity.

**Definition:** This RMP applies damping when the magnitude of the velocity of a given joint approaches the specified limit.

This is a one-dimensional RMP with acceleration given by:

\[\ddot q = -k_d\,\textrm{sgn}(\dot q) \left(|\dot q| - (v_\textrm{max} - v_r)\right)\,\]

The metric (inertia matrix) is a scalar given by:

\[\begin{split}m = \left \{ \begin{array}{cl} 0, & |\dot q| < (v_\textrm{max} - v_r) \\ \frac{\mu}{1 - \left(|\dot q| - (v_\textrm{max} - v_r)\right)^2 / v_r^2} & \textrm{otherwise.} \end{array} \right\end{split}\]

The metric is zero outside you-specified damping region, thereby disabling this RMP. In addition, clipping is applied to avoid divergence of the metric as \(\dot q\) approaches \(v_\textrm{max}\).

**Parameters:**

Units assume revolute joints where \(q\) is expressed in radians. If joints are instead prismatic, *max_velocity* and *velocity_damping_region* will have units of m/s.

| Name | Symbol | Units | Meaning |
| --- | --- | --- | --- |
| *max_velocity* | \(v_\textrm{max}\) | rad/s | Maximum allowed velocity magnitude |
| *velocity_damping_region* | \(v_r\) | rad/s | Defines width of velocity region affect by damping |
| *damping_gain* | \(k_d\) | s-1 | Damping gain |
| *metric_weight* | \(\mu\) | - | Overall priority weight relative to other RMPs |

## Collision Avoidance RMP (*collision_rmp*)

**Purpose:** Avoids collision with obstacles in the environment.

**Definition:** This is a one-dimensional RMP where the task space consists of a single coordinate measuring distance from a given collision sphere on the robot (specified in the robot description YAML file) to an obstacle in the environment. Denoting that coordinate as \(x\), the acceleration is given by:

\[\ddot x = k_p \exp(-x / \ell_p) - k_d \left[1 - \frac{1}{1 + \exp(-\dot x/v_d)} \right] \frac{\dot x}{x/\ell_d + \epsilon_d}\,\]

The metric (inertia matrix) is a scalar given by:

\[m = \left[1 - \frac{1}{1 + \exp(-\dot x/v_d)} \right] g(x) \frac{\mu}{x / \ell_m + \epsilon_m}\,\]

where \(g(x)\) is a piecewise polynomial that varies smoothly from 1 to 0 as \(x\) varies from 0 to \(r\)

\[\begin{split}g(x) = \left \{ \begin{array}{cl} x^2/r^2 -2s/r + 1, & x\le r \\ 0, & x\gt r \end{array} \right.\end{split}\]

**Parameters:**

| Name | Symbol | Units | Meaning |
| --- | --- | --- | --- |
| *damping_gain* | \(k_d\) | s-1 | Damping gain |
| *damping_std_dev* | \(\ell_d\) | m | Length scale controlling increase in acceleration as obstacle is approached |
| *damping_robustness_eps* | \(\epsilon_d\) | - | Offset determining \(x\) value at which acceleration diverges (before clipping) |
| *damping_velocity_gate_length_scale* | \(v_d\) | m/s | Scale determining velocity dependence of “velocity gating” function |
| *repulsion_gain* | \(k_p\) | m/s2 | Gain for position repulsion term |
| *repulsion_std_dev* | \(\ell_p\) | m | Length scale controlling distance dependence of repulsion |
| *metric_modulation_radius* | \(r\) | m | Length scale determining distance from obstacle at which RMP is disabled completely |
| *metric_scalar* | \(\mu\) | - | Overall priority weight relative to other RMPs |
| *metric_exploder_std_dev* | \(\ell_m\) | m | Length scale controlling increase in metric as obstacle is approached |
| *metric_exploder_eps* | \(\epsilon_m\) | - | Offset determining \(x\) value at which metric diverges (before clipping) |

## Damping RMP (*damping_rmp*)

**Purpose:** Contributes additional nonlinear damping based on control frame (for example, end effector) velocity relative to target.

**Definition:** This is a one-dimensional RMP where the task space consists of a single coordinate \(x\) measuring distance from the origin of the control frame to the target. The acceleration is given by:

\[\ddot x = -k_d |\dot x|\dot x\]

and the metric by:

\[M = \mu |\dot x| I\,\]

The *damping_rmp* section of the RMPflow configuration file contains an additional *inertia* parameter \(m\). When this parameter is nonzero, it results in the introduction of a conceptually separate RMP corresponding to zero acceleration, \(\ddot x = 0\), with inertia matrix given by \(M = mI\).

**Parameters:**

| Name | Symbol | Units | Meaning |
| --- | --- | --- | --- |
| *accel_d_gain* | \(k_d\) | m-1 | Nonlinear damping gain |
| *metric_scalar* | \(\mu\) | (m/s)-1 | Priority weight relative to other RMPs |
| *inertia* | \(m\) | - | Additional inertia |

## Further Reading

Refer to the [RMPflow Tuning Guide](Robot_Simulation.md) for practical advice on configuring RMPflow for a new robot.

---

<!-- page: manipulators/concepts/rmpflow_tuning_guide | RMPflow Tuning Guide -->

# RMPflow Tuning Guide

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula. This page is still a valid tuning guide for RMPflow in [cuMotion](https://nvidia-isaac.github.io/cumotion/).

Given the number of parameters involved in fully specifying a complete set of RMPs, tuning an RMPflow-based motion policy for a new robot or task can be intimidating. In practice, however, parameters that work well for one robot are likely to work well for other robots with similar morphology. Furthermore, for a given robot, it is generally possible to choose a set of parameters that work well for a wide variety of tasks.

To review RMPflow and its features see, [RMPflow](Robot_Simulation.md).

NVIDIA Isaac Sim includes example RMPflow configuration files for multiple robot arms, including the 7-DOF Franka Emika Panda and the 6-DOF Universal Robots UR10. When tuning RMPflow for a new manipulator, it’s usually best to start with one of these two files. If the new robot is significantly larger or smaller than the one used as a reference, it might be necessary to rescale any parameters that have units of length. If the number of joints differ, the *c-space_target_rmp/robust_position_term_thresh* parameter might also have to be adjusted. Often, these steps are sufficient to produce a working motion policy.

If adapting an existing RMPflow configuration fails to produce acceptable results, use the following procedure to tune a new policy from scratch:

**Hint**

It can helpful to play with parameter values for an existing robot (for example, the Franka).

1. Turn off all RMPs.
2. Each RMP has a parameter called either *metric_weight* or *metric_scalar*. Setting this parameter to zero will disable the corresponding RMP. For the target RMP, set the parameters *min_metric_scalar*, *max_metric_scalar*, and *min_metric_alpha* all to zero.
3. Set all inertia terms to zero (that is, *c-space_target_rmp/inertia* and *damping_rmp/inertia*).
4. Re-enable RMPs one at a time, in the following suggested order:
   1. **c-space_target_rmp:** To get the robot moving to a configuration in c-space robustly. The magnitude of the metric scalar should be kept relatively small (for example, in the range 1 to 100), because this sets the global scale of all RMPs. Remember to set the default configuration in the robot description file (YAML) to a reasonable natural “ready” posture. This will be the default posture that the robot will favor while moving from place to place.
   2. **target_rmp:** To get the end effector moving to a target robustly while continuing to use the c-space target RMP for redundancy resolution.
      1. Set *target_rmp/min_metric_alpha* to zero and *target_rmp/metric_alpha_length_scale* to a large value relative to the size of the robot (in meters), such as 100,000. This effectively turns off the directional \(S\) term in the metric, reducing \(M\) to a simpler isotropic metric.
      2. Set *target_rmp/proximity_metric_boost_length_scalar* to 1 to turn off priority boosting.
      3. Set *target_rmp/max_metric_scalar* to a large value relative to *c-space_target_rmp/metric_scalar* so it dominates. This will effectively make the c-space target RMP operate purely in the nullspace of the target RMP.
      4. Tune *target_rmp/accel_p_gain*, *target_rmp/accel_d_gain*, and *target_rmp/accel_norm_eps* until good attractor behavior for the end effector has been achieved.
      5. Experiment with reducing *target_rmp/max_metric_scalar* to ensure that it’s not too large. As *max_metric_scalar* is increased toward a suitable value, convergence accuracy should progressively improve. If convergence accuracy saturates at small constant error before the chosen *max_metric_scalar* value is reached, then it is probably set too high. This will be relevant when re-enabling the directional term in the target RMP metric below, ensuring that it makes a difference when the metric scalar decreases.
   3. **collision_rmp:** Enable the collision avoidance RMP by setting *collision_rmp/metric_scalar* to a value comparable to *target_rmp/max_metric_scalar*. It can be useful to plot the formulas for the acceleration and metric to gain some understanding of the roles of the various parameters.
   4. **target_rmp (redux):** After the collision RMP is enabled, the system will probably drag near obstacles more slowly than it usually moves because the target RMP is fighting with the collision RMPs. Turning on the directional term in the metric will correct that effect.
      1. Plot the target RMP metric (as a function of distance from target) to build understanding. Try this first without the boosting term, noting how the metric transitions from the reduced-rank far metric to the full-rank near metric.
      2. Set *target_rmp/min_metric_alpha* to a non-zero value and reduce the value of *target_rmp/metric_alpha_length_scale* until good behavior is achieved.
   5. **axis_target_rmp:** If an orientation target is set, the axis target RMP will be used to bring the orientation of the control frame (for example, end effector) into alignment with the target orientation. This RMP includes a “priority boosting” factor that depends on distance to the current position target, if one is set. This allows the robot to make progress toward the position target before zeroing in on the desired orientation.
   6. **joint_limit_rmp:** When properly tuned, behavior should be unchanged, except that joint limits will be avoided.
   7. **damping_rmp:** Enable the damping RMP as well as *target_rmp/inertia* to reduce jerk as necessary.

Throughout this process, referring to an existing RMPflow configuration file is helpful.

---

<!-- page: manipulators/manipulators_robot_description_editor | Lula Robot Description and XRDF Editor -->

# Lula Robot Description and XRDF Editor

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

## Learning Objectives

This tutorial shows how to use the **Robot Description Editor** UI tool to generate a configuration file that supplements the information available about a robot in its URDF. Two motion generation packages leverage the **Robot Description Editor** to specify necessary configuration information:

- [cuMotion](https://nvidia-isaac.github.io/cumotion/)
- Lula

This tutorial describes the motivation for needing specific config files for `Lula` and `cuMotion` algorithms, and goes over the minimal set of data that needs to be written into a robot description file for each available Lula algorithm.

This tutorial then shows how to use the **Robot Description Editor** UI tool to automatically write the appropriate information into (or edit) a `robot_description.yaml` file for *Lula* or an [XRDF](https://nvidia-isaac-ros.github.io/concepts/manipulation/xrdf.html) file for `cuMotion`.

The **Robot Description Editor** is used on a stage that already has an Articulation on it. To follow along with the steps in the tutorial, it is best to open a single asset by reference. That is, drag and drop a USD file onto an empty stage rather than clicking on the USD file to open it directly.

## What is in a Robot Description File?

A robot description file is the main configuration file that is required along with the robot URDF to use all Lula algorithms. Creating a `robot_description.yaml` file is the first and most time-consuming step that a user must take when hoping to use Lula algorithms on a new robot.

### Defining the Robot C-Space: Active and Fixed Joints

A key aspect of a robot description file is defining the robot c-space. For example, suppose we have a seven DOF robot manipulator such as the Franka arm with an attached two DOF gripper. In the robot URDF file, there are a total of nine non-fixed joints that could be considered controllable. However, the set of Lula algorithms ([RMPflow](Robot_Simulation.md), [Lula RRT](Robot_Simulation.md), [Lula Trajectory Generator](Robot_Simulation.md)) are designed to move the robot into position but not to control the end effector. In a typical use case, you might use `RmpFlow` to move the robot end effector into position above a block and then separately open and close the gripper.

A robot description file must distinguish each joint as:

- Active Joint
- Fixed Joint

Anything marked as an *Active Joint* will be directly controlled, while anything marked as a *Fixed Joint* will be assumed to be fixed from the perspective of Lula algorithms. In the case of using `RmpFlow` on the Franka robot, the seven joints in the Franka’s arm are marked as *Active Joints*, and the gripper joints are marked as *Fixed Joints*.

In the **Robot Description Editor**, positions must be selected for both active and fixed joints. The positions of *Fixed Joints* are taken to be default positions. When RmpFlow is not given any target, it will move the robot towards the default position. And when it is given a target, it will use the default positions of the *Fixed Joints* to resolve null-space behavior; that is, there are many ways for a seven DOF robot to reach a single target, and RmpFlow will be biased towards a c-space position that is close to the default position.

There is no way of telling RmpFlow that the *Fixed Joints* are in any other position than the position written into the robot description file, and as such it is important to choose a reasonable value for the positions of fixed joints. In the Franka example, the gripper joint positions are given a fixed value corresponding to the gripper being open, as this best facilitates RmpFlow avoiding collisions between the gripper and obstacles no matter the gripper state (when closed, the gripper fingers are inside the convex hull of an open gripper).

### Collision Spheres

Lula algorithms use a custom configuration to perform efficient collision avoidance. For a given robot, a set of collision spheres must be defined that roughly cover the surface of the robot. Lula algorithms will not allow any collision sphere defined in the robot description file to intersect any obstacle in the USD world. The **Robot Description Editor** provides multiple tools that allow you to quickly define a complete set of collision spheres for any robot.

### What is the Difference between a Robot Description File and an XRDF file?

An [XRDF](https://nvidia-isaac-ros.github.io/concepts/manipulation/xrdf.html) file is the main configuration file that is required by *cuMotion* for a specific robot, and it contains a superset of the data in a *Lula Robot Description File*. The **Robot Description Editor** can be used to generate an XRDF file that contains the minimal data required to start using *cuMotion*. The use of the **Robot Description Editor** need not change in any way when configuring a robot for use with *cuMotion* versus *Lula*. In the future, *Lula* will fully support XRDF files and deprecate *Robot Description Files*.

**As of Isaac Sim 4.0.0, the Robot Description Editor was modified to support XRDF files and some parts of this tutorial reference UI components that have changed.**

## What Information is Required for Each Lula Algorithm?

Different Lula algorithms require different levels of completion of the robot description file. Every algorithm requires you to appropriately choose active and fixed joints. However, collision spheres are only necessary to configure when using algorithms that perform collision avoidance with external obstacles. For example, the [Lula Kinematics Solver](Robot_Simulation.md) is purely kinematic, and it does not interact with the outside world. As such, the collision sphere representation can be omitted from the robot description file. [RMPflow](Robot_Simulation.md) can function without any collision spheres being defined, but it will not be able to avoid obstacles.

## Using the Robot Description Editor

This section of the tutorial includes brief text descriptions of the different panels in the **Robot Description Editor** UI tool. A more step-by-step tutorial can be found in the [Generate Robot Description Files and Collision Spheres](Robot_Setup.md) tutorial.

**Note**

The **Robot Description Editor** is not compatible with [Instanceable Assets](Isaac_Lab.md), but a robot description file generated for an asset that was later converted to an instanceable asset will still work on the instanceable asset.

To use the **Robot Description Editor**, ensure that the `Instanceable` checkbox is unchecked for all geometry prims in the robot’s hierarchy. This setting can be found in the **Property** panel when a geometry prim is selected.

**The `Instanceable` checkbox (highlighted in red) should be unchecked for all geometry prims when using the Robot Description Editor.**

### Getting Started

The **Robot Description Editor** can be found from the tool bar under **Tools > Robotics > Lula Robot Description Editor**. To get started, open the USD file of your chosen robot and click the **Play** button on the left-hand side.

In the **Selection Panel**, after a robot is on the stage and the stage is playing, a drop-down menu will populate where your robot can be selected. Select the prim path of your robot *Articulation* from the **Select Articulation** field. After this is done, another drop-down labeled **Select Link** will populate with the names of each link in our robot. This will be needed later as we use the tool.

We have done everything we need to do to start making our robot description file. Other panels will populate with robot-specific information, and we can move on to the **Set Joint Properties**.

### Set Joint Properties

As of Isaac Sim 4.0.0, **Command Panel** was renamed to **Set Joint Properties**, and fields were added to each joint for jerk and acceleration limits.

After the robot **Articulation** has been selected from the **Select Articulation** menu, the **Set Joint Properties** will expand and populate. The **Set Joint Properties** requires you to supply critical information for the robot description file to be properly generated. You can refer to [Defining the Robot C-Space: Active and Fixed Joints](Robot_Simulation.md) for details.

In the **Set Joint Properties** select a **Joint Position** and a **Joint Status** for each joint in the robot Articulation. Keep in mind the following:

- Joints are marked as *Fixed Joints* if and only if you intend for that joint to be directly controlled by Lula algorithms. Typically this involves marking each joint in the robot arm as active while leaving the joints in the manipulator attached to the arm as *Fixed Joints*. **At least one joint must be marked as an `Active Joint`**.
- The joint positions of *Fixed Joints* can matter, depending on the use case and are worth some thought. The positions of *Fixed Joints* will be assumed by Lula to be truly fixed; that is, there is no way override the positions at runtime.
- The positions of *Fixed Joints* are considered to be the default configuration of the robot. This default configuration is used by a subset of Lula algorithms, with the main case being `RmpFlow`. A default configuration should be chosen that is in front of the robot (along the +X axis by convention in Isaac Sim) and is not near any joint limits.

### Adding Collision Spheres

Collision spheres are added to the robot one link at a time. You can select the link of interest from the “Select Link” field of the **Selection Panel**. The **Link Sphere Editor** panel contains functions that are within the scope of the selected link such as adding spheres, scaling spheres, and clearing spheres only within the link. The **Editor Tools** panel contains functions that are outside the scope of the selected link such as **Undo** and **Redo** buttons, changing the color of collision spheres, and toggling the visibility of the robot.

When spheres are added to a link, they are added to the USD stage as a prim that is nested under the selected link. You can click on and modify any sphere by moving it around on the stage or changing its radius. The position of a sphere relative to the origin of the link that contains it is written as a fixed value into the robot description file.

There are three main ways to add a sphere to a link:

- **Add Sphere:** Add a single sphere with a specified relative translation from the origin of the link. This translation can be easily changed after creation by modifying the sphere prim.
- **Connect Spheres:** Select two spheres that have already been created under a link and connect them with a specified number of spheres in between. The locations and sizes of the connecting spheres are interpolated to best fill the volume of the cone-section defined by the two spheres being connected.
- **Generate Spheres:** Select a mesh that defines the volume of the link, and automatically generate a set of N spheres that best fill the volume of the mesh. When a number of generated spheres is specified, a preview of the generated spheres will automatically appear, which can be finalized by clicking the “Generate Spheres” button. Any visible robot must will at least one mesh defining its link. When there are more than one mesh, it is best to try each of them to figure out the minimal set of spheres that can be generated for good coverage. It is typically better to “Connect Spheres” by hand for links with simple cylindrical shapes. This utility is not guaranteed to work for all meshes. It only works for water-tight triangle meshes. If the automatic generator doesn’t work for a link, add the spheres and connect them to the links by hand.

### Exporting Configuration Files

#### Lula Robot Description File

After completing the **Set Joint Properties** and creating a collision sphere representation of the robot, the robot description file can be exported under **Export To File > Export to Lula Robot Description File**. A file path to your local machine must be selected with a file name ending in `.yaml`. The **Save** button will become enabled when a valid file path has been typed.

#### XRDF File

After completing the **Set Joint Properties** and creating a collision sphere representation of the robot, an [XRDF](https://nvidia-isaac-ros.github.io/concepts/manipulation/xrdf.html) file can be generated under **Export to File > Export to cuMotion XRDF.** The file path must end in `.yaml` or `.xrdf`. The **Save** button will become enabled when a valid file path has been typed. A version dropdown allows you to select XRDF format version 1.0 or 2.0 (version 1.0 uses `collision`, version 2.0 uses `world_collision`). When exporting an XRDF file, the **Robot Description Editor** has the following behavior:

- Create a single collision group that is used for both the collision group (`collision` in version 1.0, `world_collision` in version 2.0) and `self_collision` that uses the spheres created in the editor.
- Under `self_collision`, set each link to ignore both its parent and other links that have the same parent.
- Do not write Tool Frames.
- Do not write Modifiers.

Because XRDF files can contain more information than is represented in the **Robot Description Editor**, it is possible to merge the data in the **Robot Description Editor** with an existing XRDF file. By selecting a file path to an XRDF file that already exists, an option will appear to **Merge With Existing XRDF**. When merging with an existing XRDF file, the **Robot Description Editor** has the following behavior:

- Copy Tool Frames from the existing file.
- Copy Modifiers from the existing file.
- Copy *self_collision > ignore* from the existing file if *self_collision > geometry* matches the collision group geometry (`collision > geometry` in version 1.0, `world_collision > geometry` in version 2.0).
- Copy collision spheres from the existing file for any frames that were not represented in the **Robot Description Editor**.

### Importing Configuration Files

#### Lula Robot Description File

A pre-existing robot description file can be imported into the editor under **Import From File > Import Lula Robot Description File**. Importing will overwrite all information in the **Robot Description Editor**.

#### XRDF File

A pre-existing [XRDF](https://nvidia-isaac-ros.github.io/concepts/manipulation/xrdf.html) file can be imported under **Import From File > Import XRDF File**. The **Robot Description Editor** imports XRDF files with the following behavior:

- Both format version 1.0 and 2.0 are supported (version 1.0 uses `collision`, version 2.0 uses `world_collision`).
- Only the collision group spheres are imported.
- Modifiers are not used.
- Tool Frames are not used.
- The `self_collision` group is not used.

Importing will overwrite all information in the **Robot Description Editor**.

## Summary

This tutorial shows how to use the Lula **Robot Description Editor** to efficiently generate a Lula robot description file. This covers most of the configuration information required for different Lula algorithms.

The **Robot Description Editor** also supports XRDF files for use with `cuMotion`.

### Further Learning

To get the robot moving around with Lula algorithms, review the following tutorials:

[Configuring RMPflow for a New Manipulator](Robot_Simulation.md)

[Lula Kinematics Solver](Robot_Simulation.md)

[Lula Trajectory Generator](Robot_Simulation.md)

---

<!-- page: manipulators/manipulators_rmpflow | Lula RMPflow -->

# Lula RMPflow

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

This tutorial shows how the [RMPflow](Robot_Simulation.md) class in the [Motion Generation](Robot_Simulation.md) can be used to generate smooth motions to reach task-space targets while avoiding dynamic obstacles. This tutorial demonstrates how:

- `RmpFlow` can be directly instantiated and used to generate motions using a custom robot description file
- `RmpFlow` can be loaded and used on supported robots
- built-in debugging features can improve easy of use and integration

## Getting Started

**Prerequisites**

- Complete the [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md) tutorial prior to beginning this tutorial.
- Review the [Loaded Scenario Extension Template](Templates.md) to understand how this tutorial is structured and run.

To follow along with the tutorial, run your Isaac Sim 6.0 instance. Then open **Window > Extensions**, search for **Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the *isaacsim.robot_motion.motion_generation.examples* extension, there is a fully functional example of RMPflow including following a target, world awareness, and a debugging option. The sections of this tutorial build up the file `scenario.py` from basic functionality to the completed code.

**Note**

**Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`) are deprecated **since Isaac Sim 6.0.0**. In the Isaac Sim source repository they live under `source/deprecated/isaacsim.robot_motion.motion_generation.examples`; the extension id is unchanged.

**Replacement:** Use the `isaacsim.robot_motion.cumotion.examples` extension and the [cuMotion Integration](Robot_Simulation.md) tutorials.

## Generating Motions with an RMPflow Instance

[RMPflow](Robot_Simulation.md) is used heavily throughout NVIDIA Isaac Sim for controlling robot manipulators. As documented in [RMPflow Configuration](Robot_Simulation.md), there are three configuration files needed to directly instantiate the `RmpFlow` class directly. After these configuration files are loaded and an end effector target has been specified, actions can be computed to move the robot to the desired target.

```python
import os

import numpy as np
from isaacsim.core.api.objects.cuboid import FixedCuboid
from isaacsim.core.prims import SingleArticulation as Articulation
from isaacsim.core.prims import SingleXFormPrim as XFormPrim
from isaacsim.core.utils.extensions import get_extension_path_from_name
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.robot_motion.motion_generation import ArticulationMotionPolicy, RmpFlow
from isaacsim.storage.native import get_assets_root_path


class FrankaRmpFlowExample:
    def __init__(self):
        self._rmpflow = None
        self._articulation_rmpflow = None

        self._articulation = None
        self._target = None

    def load_example_assets(self):
        # Add the Franka and target to the stage
        # The position in which things are loaded is also the position in which they

        robot_prim_path = "/panda"
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"

        add_reference_to_stage(path_to_robot_usd, robot_prim_path)
        self._articulation = Articulation(robot_prim_path)

        add_reference_to_stage(get_assets_root_path() + "/Isaac/Props/UIElements/frame_prim.usd", "/World/target")
        self._target = XFormPrim("/World/target", scale=[0.04, 0.04, 0.04])

        # Return assets that were added to the stage so that they can be registered with the core.World
        return self._articulation, self._target

    def setup(self):
        # RMPflow config files for supported robots are stored in the motion_generation extension under "/motion_policy_configs"
        mg_extension_path = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
        rmp_config_dir = os.path.join(mg_extension_path, "motion_policy_configs")

        # Initialize an RmpFlow object
        self._rmpflow = RmpFlow(
            robot_description_path=rmp_config_dir + "/franka/rmpflow/robot_descriptor.yaml",
            urdf_path=rmp_config_dir + "/franka/lula_franka_gen.urdf",
            rmpflow_config_path=rmp_config_dir + "/franka/rmpflow/franka_rmpflow_common.yaml",
            end_effector_frame_name="right_gripper",
            maximum_substep_size=0.00334,
        )

        # Use the ArticulationMotionPolicy wrapper object to connect rmpflow to the Franka robot articulation.
        self._articulation_rmpflow = ArticulationMotionPolicy(self._articulation, self._rmpflow)

        self._target.set_world_pose(np.array([0.5, 0, 0.7]), euler_angles_to_quats([0, np.pi, 0]))

    def update(self, step: float):
        # Step is the time elapsed on this frame
        target_position, target_orientation = self._target.get_world_pose()

        self._rmpflow.set_end_effector_target(target_position, target_orientation)

        action = self._articulation_rmpflow.get_next_articulation_action(step)
        self._articulation.apply_action(action)

    def reset(self):
        # Rmpflow is stateless unless it is explicitly told not to be

        self._target.set_world_pose(np.array([0.5, 0, 0.7]), euler_angles_to_quats([0, np.pi, 0]))
```

`RMPflow` is an implementation of the [Motion Policy Algorithm](Robot_Simulation.md) interface. Any *MotionPolicy* can be passed to an [Articulation Motion Policy](Robot_Simulation.md) to start moving a robot on the USD stage. On line 43, an instance of `RmpFlow` is instantiated with the required configuration information. The `ArticulationMotionPolicy` created on line 52 acts as a translational layer between `RmpFlow` and the simulated Franka robot `Articulation`. You can interact with `RmpFlow` directly to communicate the world state, set an end effector target, or modify internal settings. On each frame, an end effector target is passed directly to the `RmpFlow` object (line 60). The `ArticulationMotionPolicy` is used on line 64 to compute an action that can be directly consumed by the Franka `Articulation`.

**Note**

The RMPflow algorithm takes in consideration the robot structure provided by the configuration URDF file. If working on a robot with assembled components (for example, a UR10 with a gripper attached), the URDF file should be updated to reflect the correct robot structure and contain the offset of the gripper at the end effector frame, or additional control joints. The final assembly URDF can be exported with the [USD to URDF Exporter](Importers_and_Exporters.md). When modifying the source URDF file, it is recommended to review and update the [Robot Description file](Robot_Simulation.md) to ensure that the correct supplemental file is being used.

### World State

As a [Motion Policy Algorithm](Robot_Simulation.md), `RmpFlow` is capable of dynamic collision avoidance while navigating the end effector to a target. The world state can be changing over time while `RmpFlow` is navigating to its target. Objects created with the `isaacsim.core.api.objects` package (see [Inputs: World State](Robot_Simulation.md)) can be registered with `RmpFlow` and the policy will automatically avoid collisions with these obstacles. `RmpFlow` is triggered to query the current state of all tracked objects whenever `RmpFlow.update_world()` is called.

`RmpFlow` can also be informed about a change in the robot base pose on a given frame by calling `RmpFlow.set_robot_base_pose()`. As object positions are queried in world coordinates, it is critical to use this function, if the base of the robot is moved within the USD stage.

```python
import os

import numpy as np
from isaacsim.core.api.objects.cuboid import FixedCuboid
from isaacsim.core.prims import SingleArticulation as Articulation
from isaacsim.core.prims import SingleXFormPrim as XFormPrim
from isaacsim.core.utils.extensions import get_extension_path_from_name
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.robot_motion.motion_generation import ArticulationMotionPolicy, RmpFlow
from isaacsim.robot_motion.motion_generation.interface_config_loader import (
    get_supported_robot_policy_pairs,
    load_supported_motion_policy_config,
)
from isaacsim.storage.native import get_assets_root_path


class FrankaRmpFlowExample:
    def __init__(self):
        self._rmpflow = None
        self._articulation_rmpflow = None

        self._articulation = None
        self._target = None

    def load_example_assets(self):
        # Add the Franka and target to the stage
        # The position in which things are loaded is also the position in which they

        robot_prim_path = "/panda"
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"

        add_reference_to_stage(path_to_robot_usd, robot_prim_path)
        self._articulation = Articulation(robot_prim_path)

        add_reference_to_stage(get_assets_root_path() + "/Isaac/Props/UIElements/frame_prim.usd", "/World/target")
        self._target = XFormPrim("/World/target", scale=[0.04, 0.04, 0.04])

        self._obstacle = FixedCuboid(
            "/World/obstacle", size=0.05, position=np.array([0.4, 0.0, 0.65]), color=np.array([0.0, 0.0, 1.0])
        )

        # Return assets that were added to the stage so that they can be registered with the core.World
        return self._articulation, self._target, self._obstacle

    def setup(self):
        # RMPflow config files for supported robots are stored in the motion_generation extension under "/motion_policy_configs"
        mg_extension_path = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
        rmp_config_dir = os.path.join(mg_extension_path, "motion_policy_configs")

        # Initialize an RmpFlow object
        self._rmpflow = RmpFlow(
            robot_description_path=rmp_config_dir + "/franka/rmpflow/robot_descriptor.yaml",
            urdf_path=rmp_config_dir + "/franka/lula_franka_gen.urdf",
            rmpflow_config_path=rmp_config_dir + "/franka/rmpflow/franka_rmpflow_common.yaml",
            end_effector_frame_name="right_gripper",
            maximum_substep_size=0.00334,
        )
        self._rmpflow.add_obstacle(self._obstacle)

        # Use the ArticulationMotionPolicy wrapper object to connect rmpflow to the Franka robot articulation.
        self._articulation_rmpflow = ArticulationMotionPolicy(self._articulation, self._rmpflow)

        self._target.set_world_pose(np.array([0.5, 0, 0.7]), euler_angles_to_quats([0, np.pi, 0]))

    def update(self, step: float):
        # Step is the time elapsed on this frame
        target_position, target_orientation = self._target.get_world_pose()

        self._rmpflow.set_end_effector_target(target_position, target_orientation)

        # Track any movements of the cube obstacle
        self._rmpflow.update_world()

        # Track any movements of the robot base
        robot_base_translation, robot_base_orientation = self._articulation.get_world_pose()
        self._rmpflow.set_robot_base_pose(robot_base_translation, robot_base_orientation)

        action = self._articulation_rmpflow.get_next_articulation_action(step)
        self._articulation.apply_action(action)

    def reset(self):
        # Rmpflow is stateless unless it is explicitly told not to be

        self._target.set_world_pose(np.array([0.5, 0, 0.7]), euler_angles_to_quats([0, np.pi, 0]))
```

On lines 22, an obstacle is added to the stage, and on line 40, it is registered as an obstacle with `RmpFlow`. On each frame, `RmpFlow.update_world()` is called (line 56). This triggers `RmpFlow` to query the current position of the cube to account for any movement.

On lines 59-60, the current position of the robot base is queried and passed to `RmpFlow`. This step is separated from other world state because it is often unnecessary (when the robot base never moves from the origin), or this step might require extra consideration (for example, `RmpFlow` is controlling an arm that is mounted on a moving base).

## Loading RMPflow for Supported Robots

In the previous sections, observe that `RmpFlow` requires five arguments to be initialized. Three of these arguments are file paths to required configuration files. The `end_effector_frame_name` argument specifies what frame on the robot (from the frames found in the referenced URDF file) should be considered the end effector. The `maximum_substep_size` argument specifies a maximum step-size when internally performing the Euler Integration.

For manipulators in the NVIDIA Isaac Sim library, appropriate config information for loading *RmpFlow* can be found in the `isaacsim.robot_motion.motion_generation` extension. This information is indexed by robot name and can be accessed simply. The following change shows how loading configs for supported robots can be simplified.

```python
import os

import numpy as np
from isaacsim.core.api.objects.cuboid import FixedCuboid
from isaacsim.core.prims import SingleArticulation as Articulation
from isaacsim.core.prims import SingleXFormPrim as XFormPrim
from isaacsim.core.utils.extensions import get_extension_path_from_name
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.robot_motion.motion_generation import ArticulationMotionPolicy, RmpFlow
from isaacsim.robot_motion.motion_generation.interface_config_loader import (
    get_supported_robot_policy_pairs,
    load_supported_motion_policy_config,
)
from isaacsim.storage.native import get_assets_root_path


class FrankaRmpFlowExample:
    def __init__(self):
        self._rmpflow = None
        self._articulation_rmpflow = None

        self._articulation = None
        self._target = None

    def load_example_assets(self):
        # Add the Franka and target to the stage
        # The position in which things are loaded is also the position in which they

        robot_prim_path = "/panda"
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"

        add_reference_to_stage(path_to_robot_usd, robot_prim_path)
        self._articulation = Articulation(robot_prim_path)

        add_reference_to_stage(get_assets_root_path() + "/Isaac/Props/UIElements/frame_prim.usd", "/World/target")
        self._target = XFormPrim("/World/target", scale=[0.04, 0.04, 0.04])

        self._obstacle = FixedCuboid(
            "/World/obstacle", size=0.05, position=np.array([0.4, 0.0, 0.65]), color=np.array([0.0, 0.0, 1.0])
        )

        # Return assets that were added to the stage so that they can be registered with the core.World
        return self._articulation, self._target, self._obstacle

    def setup(self):
        # Loading RMPflow can be done quickly for supported robots
        print("Supported Robots with a Provided RMPflow Config:", list(get_supported_robot_policy_pairs().keys()))
        rmp_config = load_supported_motion_policy_config("Franka", "RMPflow")

        # Initialize an RmpFlow object
        self._rmpflow = RmpFlow(**rmp_config)
        self._rmpflow.add_obstacle(self._obstacle)

        # Use the ArticulationMotionPolicy wrapper object to connect rmpflow to the Franka robot articulation.
        self._articulation_rmpflow = ArticulationMotionPolicy(self._articulation, self._rmpflow)

        self._target.set_world_pose(np.array([0.5, 0, 0.7]), euler_angles_to_quats([0, np.pi, 0]))

    def update(self, step: float):
        # Step is the time elapsed on this frame
        target_position, target_orientation = self._target.get_world_pose()

        self._rmpflow.set_end_effector_target(target_position, target_orientation)

        # Track any movements of the cube obstacle
        self._rmpflow.update_world()

        # Track any movements of the robot base
        robot_base_translation, robot_base_orientation = self._articulation.get_world_pose()
        self._rmpflow.set_robot_base_pose(robot_base_translation, robot_base_orientation)

        action = self._articulation_rmpflow.get_next_articulation_action(step)
        self._articulation.apply_action(action)

    def reset(self):
        # Rmpflow is stateless unless it is explicitly told not to be

        self._target.set_world_pose(np.array([0.5, 0, 0.7]), euler_angles_to_quats([0, np.pi, 0]))
```

A supported set of robots can have their RMPflow configs loaded by name. Line 34 prints the names of every supported robot with a provided RMPflow config (at the time of writing this tutorial):

[‘Franka’, ‘UR3’, ‘UR3e’, ‘UR5’, ‘UR5e’, ‘UR10’, ‘UR10e’, ‘UR16e’, ‘Rizon4’, ‘Cobotta_Pro_900’, ‘Cobotta_Pro_1300’, ‘RS007L’, ‘RS007N’, ‘RS013N’, ‘RS025N’, ‘RS080N’, ‘Techman_TM12’, ‘Kuka_KR210’, ‘Fanuc_CRX10IAL’]

On lines 35,38, the RmpFlow class initializer is simplified to unpacking a dictionary of loaded keyword arguments. The `load_supported_motion_policy_config()` function is the simplest way to load supported robots.

## Debugging Features

The `RmpFlow` class has contains debugging features that are not generally available in the [Motion Policy Algorithm](Robot_Simulation.md) interface. These debugging features allow decoupling of the simulator from the RmpFlow algorithm to help diagnose any undesirable behaviors that are encountered ([RMPflow Debugging Features](Robot_Simulation.md)).

`RmpFlow` uses collision spheres internally to avoid collisions with external objects. These spheres can be visualized with the `RmpFlow.visualize_collision_spheres()` function. This helps to determine whether `RmpFlow` has a reasonable representation of the simulated robot.

The visualization can be used alongside a flag `RmpFlow.set_ignore_state_updates(True)` to ignore state updates from the robot `Articulation` and instead assume that robot joint targets returned by `RmpFlow` are always perfectly achieved. This causes `RmpFlow` to compute a robot path over time that is independent of the simulated robot `Articulation`. At each timestep, `RmpFlow` returns joint targets that are passed to the robot `Articulation`.

```python
import os

import numpy as np
from isaacsim.core.api.objects.cuboid import FixedCuboid
from isaacsim.core.prims import SingleArticulation as Articulation
from isaacsim.core.prims import SingleXFormPrim as XFormPrim
from isaacsim.core.utils.extensions import get_extension_path_from_name
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.robot_motion.motion_generation import ArticulationMotionPolicy, RmpFlow
from isaacsim.robot_motion.motion_generation.interface_config_loader import (
    get_supported_robot_policy_pairs,
    load_supported_motion_policy_config,
)
from isaacsim.storage.native import get_assets_root_path


class FrankaRmpFlowExample:
    def __init__(self):
        self._rmpflow = None
        self._articulation_rmpflow = None

        self._articulation = None
        self._target = None

        self._dbg_mode = True

    def load_example_assets(self):
        # Add the Franka and target to the stage
        # The position in which things are loaded is also the position in which they

        robot_prim_path = "/panda"
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"

        add_reference_to_stage(path_to_robot_usd, robot_prim_path)
        self._articulation = Articulation(robot_prim_path)

        add_reference_to_stage(get_assets_root_path() + "/Isaac/Props/UIElements/frame_prim.usd", "/World/target")
        self._target = XFormPrim("/World/target", scale=[0.04, 0.04, 0.04])

        self._obstacle = FixedCuboid(
            "/World/obstacle", size=0.05, position=np.array([0.4, 0.0, 0.65]), color=np.array([0.0, 0.0, 1.0])
        )

        # Return assets that were added to the stage so that they can be registered with the core.World
        return self._articulation, self._target, self._obstacle

    def setup(self):
        # Loading RMPflow can be done quickly for supported robots
        print("Supported Robots with a Provided RMPflow Config:", list(get_supported_robot_policy_pairs().keys()))
        rmp_config = load_supported_motion_policy_config("Franka", "RMPflow")

        # Initialize an RmpFlow object
        self._rmpflow = RmpFlow(**rmp_config)
        self._rmpflow.add_obstacle(self._obstacle)

        if self._dbg_mode:
            self._rmpflow.set_ignore_state_updates(True)
            self._rmpflow.visualize_collision_spheres()

            # Set the robot gains to be deliberately poor
            bad_proportional_gains = self._articulation.get_articulation_controller().get_gains()[0] / 50
            self._articulation.get_articulation_controller().set_gains(kps=bad_proportional_gains)

        # Use the ArticulationMotionPolicy wrapper object to connect rmpflow to the Franka robot articulation.
        self._articulation_rmpflow = ArticulationMotionPolicy(self._articulation, self._rmpflow)

        self._target.set_world_pose(np.array([0.5, 0, 0.7]), euler_angles_to_quats([0, np.pi, 0]))

    def update(self, step: float):
        # Step is the time elapsed on this frame
        target_position, target_orientation = self._target.get_world_pose()

        self._rmpflow.set_end_effector_target(target_position, target_orientation)

        # Track any movements of the cube obstacle
        self._rmpflow.update_world()

        # Track any movements of the robot base
        robot_base_translation, robot_base_orientation = self._articulation.get_world_pose()
        self._rmpflow.set_robot_base_pose(robot_base_translation, robot_base_orientation)

        action = self._articulation_rmpflow.get_next_articulation_action(step)
        self._articulation.apply_action(action)

    def reset(self):
        # Rmpflow is stateless unless it is explicitly told not to be
        if self._dbg_mode:
            # RMPflow was set to roll out robot state internally, assuming that all returned joint targets were hit exactly.
            self._rmpflow.reset()
            self._rmpflow.visualize_collision_spheres()

        self._target.set_world_pose(np.array([0.5, 0, 0.7]), euler_angles_to_quats([0, np.pi, 0]))
```

The collision sphere visualization can be very helpful to distinguish between behaviors that are coming from the simulator, and behaviors that are coming from `RmpFlow`. In the image below, the Franka robot is given weak proportional gains (lines 43-44). Using the debugging visualization, it is easy to determine that RmpFlow is producing reasonable motions, but the simulated robot is simply not able to follow the motions. When RMPflow moves the robot quickly, the Franka robot `Articulation` lags significantly behind the commanded position.

## Summary

This tutorial reviews using the `RmpFlow` class to generate reactive motions in response to a dynamic environment. The `RmpFlow` class can be used to generate motions directly alongside an [Articulation Motion Policy](Robot_Simulation.md).

This tutorial reviewed four of the main features of `RmpFlow`:

1. Navigating the robot through an environment to a target position and orientation.
2. Adapting to a dynamic world on every frame.
3. Adapting to a change in the robot’s position on the USD stage.
4. Using visualization to decouple the simulated robot `Articulation` from the RMPflow algorithm for quick and easy debugging.

### Further Learning

To learn how to configure RMPflow for a new robot, review the [basic formalism](Robot_Simulation.md), and then read the [RMPflow tuning guide](Robot_Simulation.md) for practical advice.

To understand the motivation behind the structure and usage of `RmpFlow` in NVIDIA Isaac Sim, reference the [Motion Generation](Robot_Simulation.md) page.

---

<!-- page: manipulators/manipulators_lula_rrt | Lula RRT -->

# Lula RRT

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

This tutorial shows how the [Lula RRT](Robot_Simulation.md) class in the [Motion Generation](Robot_Simulation.md) extension can be used to produce a collision free path from a starting configuration space (c-space) position to a c-space or task-space target.

## Getting Started

**Prerequisites**

- Complete the [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md) tutorial prior to beginning this tutorial.
- You can reference the Lula Robot Description Editor to understand how to generate your own robot_description.yaml file to be able to use RRT on unsupported robots.
- Review the [Loaded Scenario Extension Template](Templates.md) to understand how this tutorial is structured and run.

To follow along with the tutorial, run your Isaac Sim 6.0 instance. Then open **Window > Extensions**, search for **Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the *isaacsim.robot_motion.motion_generation.examples* extension, there is a fully functional example of RRT being used to plan to a task-space target. The sections of this tutorial build up the file `scenario.py` from basic functionality to the completed code.

**Note**

**Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`) are deprecated **since Isaac Sim 6.0.0**. In the Isaac Sim source repository they live under `source/deprecated/isaacsim.robot_motion.motion_generation.examples`; the extension id is unchanged.

**Replacement:** Use the `isaacsim.robot_motion.cumotion.examples` extension and the [cuMotion Integration](Robot_Simulation.md) tutorials.

## Generating a Path Using an RRT Instance

### Required Configuration Files

[Lula RRT](Robot_Simulation.md) requires three configuration files to identify a specific robot in [Lula RRT Configuration](Robot_Simulation.md). Paths to these configuration files are used to initialize the `RRT` class along with an end effector name matching a frame in the robot URDF.

One of the required files contains parameters for the RRT algorithm specifically, and is not shared with any other Lula algorithms. This tutorial loads the following RRT config file for the Franka robot:

```yaml
seed: 123456
step_size: 0.05
max_iterations: 50000
max_sampling: 10000
distance_metric_weights: [3.0, 2.0, 2.0, 1.5, 1.5, 1.0, 1.0]
task_space_frame_name: "panda_rightfingertip"
task_space_limits: [[0.0, 0.7], [-0.6, 0.6], [0.0, 0.8]]
cuda_tree_params:
    max_num_nodes: 10000
    max_buffer_size: 30
    num_nodes_cpu_gpu_crossover: 3000
c_space_planning_params:
    exploration_fraction: 0.5
task_space_planning_params:
    translation_target_zone_tolerance: 0.05
    orientation_target_zone_tolerance: 0.09
    translation_target_final_tolerance: 1e-4
    orientation_target_final_tolerance: 0.005
    translation_gradient_weight: 1.0
    orientation_gradient_weight: 0.125
    nn_translation_distance_weight: 1.0
    nn_orientation_distance_weight: 0.125
    task_space_exploitation_fraction: 0.4
    task_space_exploration_fraction: 0.1
    max_extension_substeps_away_from_target: 6
    max_extension_substeps_near_target: 50
    extension_substep_target_region_scale_factor: 2.0
    unexploited_nodes_culling_scalar: 1.0
    gradient_substep_size: 0.025
```

You can reference the `docstring` to the function `RRT.set_param()` in our [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/deprecated/isaacsim.robot_motion.motion_generation/docs/index.html) for a description of each parameter.

### RRT Example

The file `/RRT_Example_python/scenario.py` loads the Franka robot and uses `RRT` to move it around obstacles to a target. Every 60 frames, the planner replans to move to the current target position (if possible). In this example, the planner does not attempt to plan to the same target multiple times if a failure is encountered. The returned plan will be `None` and no actions will be taken.

Initialize RRT:

```python
        # Lula config files for supported robots are stored in the motion_generation extension under
        # "/path_planner_configs" and "/motion_policy_configs"
        mg_extension_path = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
        rmp_config_dir = os.path.join(mg_extension_path, "motion_policy_configs")
        rrt_config_dir = os.path.join(mg_extension_path, "path_planner_configs")

        # Initialize an RRT object
        self._rrt = RRT(
            robot_description_path=rmp_config_dir + "/franka/rmpflow/robot_descriptor.yaml",
            urdf_path=rmp_config_dir + "/franka/lula_franka_gen.urdf",
            rrt_config_path=rrt_config_dir + "/franka/rrt/franka_planner_config.yaml",
            end_effector_frame_name="right_gripper",
        )
```

For supported robots, this can be simplified:

```python
        # RRT for supported robots can also be loaded with a simpler equivalent:
        # rrt_config = interface_config_loader.load_supported_path_planner_config("Franka", "RRT")
        # self._rrt = RRT(**rrt_confg)
```

To make `RRT` aware of the obstacle it needs to watch the obstacles:

```python
        self._rrt.add_obstacle(self._obstacle)
```

Any time `RRT.update_world()` is called, it will query the current position of watched obstacles.

`RRT` outputs sparse plans that, when linearly interpolated, form a collision-free path to the goal position. As an instance of the `PathPlanner` interface, `RRT` can be passed to a [Path Planner Visualizer](Robot_Simulation.md) to convert its output to a form that is directly usable by the robot `Articulation`:

```python
        # Use the PathPlannerVisualizer wrapper to generate a trajectory of ArticulationActions
        self._path_planner_visualizer = PathPlannerVisualizer(self._articulation, self._rrt)
```

Complete code:

```python
import os

import numpy as np
from isaacsim.core.api.objects.cuboid import VisualCuboid
from isaacsim.core.prims import SingleArticulation as Articulation
from isaacsim.core.prims import SingleXFormPrim as XFormPrim
from isaacsim.core.utils.distance_metrics import rotational_distance_angle
from isaacsim.core.utils.extensions import get_extension_path_from_name
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats, quats_to_rot_matrices
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.robot_motion.motion_generation import PathPlannerVisualizer, interface_config_loader
from isaacsim.robot_motion.motion_generation.lula import RRT
from isaacsim.storage.native import get_assets_root_path


class FrankaRrtExample:
    def __init__(self):
        self._rrt = None
        self._path_planner_visualizer = None
        self._plan = []

        self._articulation = None
        self._target = None
        self._target_position = None

        self._frame_counter = 0

    def load_example_assets(self):
        # Add the Franka and target to the stage
        # The position in which things are loaded is also the position in which they

        robot_prim_path = "/panda"
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"

        add_reference_to_stage(path_to_robot_usd, robot_prim_path)
        self._articulation = Articulation(robot_prim_path)

        add_reference_to_stage(get_assets_root_path() + "/Isaac/Props/UIElements/frame_prim.usd", "/World/target")
        self._target = XFormPrim("/World/target", scale=[0.04, 0.04, 0.04])
        self._target.set_default_state(np.array([0.45, 0.5, 0.7]), euler_angles_to_quats([3 * np.pi / 4, 0, np.pi]))

        self._obstacle = VisualCuboid(
            "/World/Wall", position=np.array([0.3, 0.6, 0.6]), size=1.0, scale=np.array([0.1, 0.4, 0.4])
        )

        # Return assets that were added to the stage so that they can be registered with the core.World
        return self._articulation, self._target

    def setup(self):
        # -- Begin initializing RRT -- #
        # Lula config files for supported robots are stored in the motion_generation extension under
        # "/path_planner_configs" and "/motion_policy_configs"
        mg_extension_path = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
        rmp_config_dir = os.path.join(mg_extension_path, "motion_policy_configs")
        rrt_config_dir = os.path.join(mg_extension_path, "path_planner_configs")

        # Initialize an RRT object
        self._rrt = RRT(
            robot_description_path=rmp_config_dir + "/franka/rmpflow/robot_descriptor.yaml",
            urdf_path=rmp_config_dir + "/franka/lula_franka_gen.urdf",
            rrt_config_path=rrt_config_dir + "/franka/rrt/franka_planner_config.yaml",
            end_effector_frame_name="right_gripper",
        )
        # -- End of initializing RRT -- #

        # -- Begin simplified initialization of RRT -- #
        # RRT for supported robots can also be loaded with a simpler equivalent:
        # rrt_config = interface_config_loader.load_supported_path_planner_config("Franka", "RRT")
        # self._rrt = RRT(**rrt_confg)
        # -- End of simplified initialization of RRT -- #

        # -- Begin adding obstacle -- #
        self._rrt.add_obstacle(self._obstacle)
        # -- End of adding obstacle -- #

        # Set the maximum number of iterations of RRT to prevent it from blocking Isaac Sim for
        # too long.
        self._rrt.set_max_iterations(5000)

        # -- Begin setting PathPlannerVisualizer -- #
        # Use the PathPlannerVisualizer wrapper to generate a trajectory of ArticulationActions
        self._path_planner_visualizer = PathPlannerVisualizer(self._articulation, self._rrt)
        # -- End of setting PathPlannerVisualizer -- #

        self.reset()

    def update(self, step: float):
        current_target_translation, current_target_orientation = self._target.get_world_pose()
        current_target_rotation = quats_to_rot_matrices(current_target_orientation)

        translation_distance = np.linalg.norm(self._target_translation - current_target_translation)
        rotation_distance = rotational_distance_angle(current_target_rotation, self._target_rotation)
        target_moved = translation_distance > 0.01 or rotation_distance > 0.01

        if self._frame_counter % 60 == 0 and target_moved:
            # -- Begin computing plan -- #
            # Replan every 60 frames if the target has moved
            self._rrt.set_end_effector_target(current_target_translation, current_target_orientation)
            self._rrt.update_world()
            self._plan = self._path_planner_visualizer.compute_plan_as_articulation_actions(max_cspace_dist=0.01)
            # -- End of computing plan -- #

            self._target_translation = current_target_translation
            self._target_rotation = current_target_rotation

        if self._plan:
            action = self._plan.pop(0)
            self._articulation.apply_action(action)

        self._frame_counter += 1

    def reset(self):
        self._target_translation = np.zeros(3)
        self._target_rotation = np.eye(3)
        self._frame_counter = 0
        self._plan = []
```

In this example, `RRT` replans every second if the target has been moved. The replanning is performed as follows:

```python
            # Replan every 60 frames if the target has moved
            self._rrt.set_end_effector_target(current_target_translation, current_target_orientation)
            self._rrt.update_world()
            self._plan = self._path_planner_visualizer.compute_plan_as_articulation_actions(max_cspace_dist=0.01)
```

- First, `RRT` is informed of the new target position.
- Then it is told to query the position of watched obstacles.
- Finally, the `path_planner_visualizer` wrapping `RRT` is used to generate a plan in the form of a list of `ArticulationAction`.

The `max_cspace_dist` argument passed to the `path_planner_visualizer` interpolates the sparse output with a maximum l2 norm of `.01` between any two commanded robot positions. On every frame, one of the actions in the plan is removed from the plan and sent to the robot.

## Current Limitations

### Following a Plan with Exactness

The `PathPlannerVisualizer` class is called a “Visualizer” because it is only meant to give a visualization of an output plan, but it is not likely to be useful beyond this. By densely linearly interpolating an `RRT` plan, the resulting trajectory is far from time-optimal or smooth. To follow a plan in a more theoretically sound way, the output of `RRT` can be combined with the `LulaTrajectoryGenerator`. This is demonstrated in the NVIDIA Isaac Sim Path Planning Example in the **Robotics Examples** tab. You can activate **Robotics Examples** tab from **Windows** > **Examples** > **Robotics Examples**.

## Summary

This tutorial reviews using the `RRT` class to generate a collision-free path through an environment from a starting position to a task-space target.

### Further Learning

To understand the motivation behind the structure and usage of `RRT` in NVIDIA Isaac Sim, reference the [Motion Generation](Robot_Simulation.md) page.

---

<!-- page: manipulators/manipulators_lula_kinematics | Lula Kinematics Solver -->

# Lula Kinematics Solver

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

This tutorial shows how the [Lula Kinematics Solver](Robot_Simulation.md) class is used to compute forward and inverse kinematics on a robot in NVIDIA Isaac Sim.

## Getting Started

**Prerequisites**

- Complete the [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md) tutorial prior to beginning this tutorial.
- You can reference the [Lula Robot Description and XRDF Editor](Robot_Simulation.md) to understand how to generate your own *robot_description.yaml* file to be able to use `LulaKinematicsSolver` on unsupported robots.
- Review the [Loaded Scenario Extension Template](Templates.md) to understand how this tutorial is structured and run.

To follow along with the tutorial, run your Isaac Sim 6.0 instance. Then open **Window > Extensions**, search for **Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the *isaacsim.robot_motion.motion_generation.examples* extension, there is a fully functional example using a `LulaKinematicsSolver` to track a task-space target. The sections of this tutorial build up the file `scenario.py` from basic functionality to the completed code.

**Note**

**Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`) are deprecated **since Isaac Sim 6.0.0**. In the Isaac Sim source repository they live under `source/deprecated/isaacsim.robot_motion.motion_generation.examples`; the extension id is unchanged.

**Replacement:** Use the `isaacsim.robot_motion.cumotion.examples` extension and the [cuMotion Integration](Robot_Simulation.md) tutorials.

## Using the LulaKinematicsSolver to Compute Forward and Inverse Kinematics

The [Lula Kinematics Solver](Robot_Simulation.md) is able to calculate forward and inverse kinematics for a robot that is defined by two configuration files (see [Lula Kinematics Solver Configuration](Robot_Simulation.md)). The `LulaKinematicsSolver` can be paired with an [Articulation Kinematics Solver](Robot_Simulation.md) to compute kinematics in a way that can be directly applied to the robot `Articulation`.

The file `/Lula_Kinematics_python/scenario.py` uses the `LulaKinematicsSolver` to generate inverse kinematic solutions to move the robot to a target.

```python
import os

import carb
import numpy as np
from isaacsim.core.prims import SingleArticulation as Articulation
from isaacsim.core.prims import SingleXFormPrim as XFormPrim
from isaacsim.core.utils.extensions import get_extension_path_from_name
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.robot_motion.motion_generation import (
    ArticulationKinematicsSolver,
    LulaKinematicsSolver,
    interface_config_loader,
)
from isaacsim.storage.native import get_assets_root_path


class FrankaKinematicsExample:
    def __init__(self):
        self._kinematics_solver = None
        self._articulation_kinematics_solver = None

        self._articulation = None
        self._target = None

    def load_example_assets(self):
        # Add the Franka and target to the stage

        robot_prim_path = "/panda"
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"

        add_reference_to_stage(path_to_robot_usd, robot_prim_path)
        self._articulation = Articulation(robot_prim_path)

        add_reference_to_stage(get_assets_root_path() + "/Isaac/Props/UIElements/frame_prim.usd", "/World/target")
        self._target = XFormPrim("/World/target", scale=[0.04, 0.04, 0.04])
        self._target.set_default_state(np.array([0.3, 0, 0.5]), euler_angles_to_quats([0, np.pi, 0]))

        # Return assets that were added to the stage so that they can be registered with the core.World
        return self._articulation, self._target

    def setup(self):
        # Load a URDF and Lula Robot Description File for this robot:
        mg_extension_path = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
        kinematics_config_dir = os.path.join(mg_extension_path, "motion_policy_configs")

        self._kinematics_solver = LulaKinematicsSolver(
            robot_description_path=kinematics_config_dir + "/franka/rmpflow/robot_descriptor.yaml",
            urdf_path=kinematics_config_dir + "/franka/lula_franka_gen.urdf",
        )

        # Kinematics for supported robots can be loaded with a simpler equivalent
        # print("Supported Robots with a Lula Kinematics Config:", interface_config_loader.get_supported_robots_with_lula_kinematics())
        # kinematics_config = interface_config_loader.load_supported_lula_kinematics_solver_config("Franka")
        # self._kinematics_solver = LulaKinematicsSolver(**kinematics_config)

        print("Valid frame names at which to compute kinematics:", self._kinematics_solver.get_all_frame_names())

        end_effector_name = "right_gripper"
        self._articulation_kinematics_solver = ArticulationKinematicsSolver(
            self._articulation, self._kinematics_solver, end_effector_name
        )

    def update(self, step: float):
        target_position, target_orientation = self._target.get_world_pose()

        # Track any movements of the robot base
        robot_base_translation, robot_base_orientation = self._articulation.get_world_pose()
        self._kinematics_solver.set_robot_base_pose(robot_base_translation, robot_base_orientation)

        action, success = self._articulation_kinematics_solver.compute_inverse_kinematics(
            target_position, target_orientation
        )

        if success:
            self._articulation.apply_action(action)
        else:
            carb.log_warn("IK did not converge to a solution.  No action is being taken")

        # Unused Forward Kinematics:
        # ee_position,ee_rot_mat = articulation_kinematics_solver.compute_end_effector_pose()

    def reset(self):
        # Kinematics is stateless
        pass
```

The `LulaKinematicsSolver` is instantiated on lines 41-47 using file paths to the appropriate configuration files. The `LulaKinematicsSolver` uses the same robot description files as the Lula-based [RMPflow](Robot_Simulation.md) [Motion Policy Algorithm](Robot_Simulation.md). The `LulaKinematicsSolver` can solve forward and inverse kinematics at any frame that exists in the robot URDF file. On line 54, the complete list of recognized frames in the Franka robot is printed:

```console
Valid frame names at which to compute kinematics:
['base_link', 'panda_link0', 'panda_link1', 'panda_link2', 'panda_link3', 'panda_link4', 'panda_forearm_end_pt', 'panda_forearm_mid_pt',
 'panda_forearm_mid_pt_shifted', 'panda_link5', 'panda_forearm_distal', 'panda_link6', 'panda_link7', 'panda_link8', 'panda_hand',
 'camera_bottom_screw_frame', 'camera_link', 'camera_depth_frame', 'camera_color_frame', 'camera_color_optical_frame', 'camera_depth_optical_frame',
 'camera_left_ir_frame', 'camera_left_ir_optical_frame', 'camera_right_ir_frame', 'camera_right_ir_optical_frame', 'panda_face_back_left',
 'panda_face_back_right', 'panda_face_left', 'panda_face_right', 'panda_leftfinger', 'panda_leftfingertip', 'panda_rightfinger', 'panda_rightfingertip', 'right_gripper', 'panda_wrist_end_pt']
```

Supported robots can be loaded directly by name as on lines 50-52. This is equivalent to lines 41-47.

On line 57, an [Articulation Kinematics Solver](Robot_Simulation.md) is instantiated with the Franka robot `Articulation`, the `LulaKinematicsSolver` instance, and the end effector name. The `ArticulationKinematicsSolver` class allows you to compute the end effector position and orientation for the robot `Articulation` in a single line (line 75).

The `ArticulationKinematicsSolver` also allows you to compute inverse kinematics. The current position of the robot `Articulation` is used as a warm start in the IK calculation, and the result is returned as an `ArticulationAction` that can be consumed by the robot `Articulation` to move the specified end effector frame to a target position (lines 67 and 70).

The `LulaKinematicsSolver` returns a flag marking the success or failure of the inverse kinematics computation. On line 67, the script applies the inverse kinematics solution to the robot `Articulation` only if the kinematics converged successfully to a solution, otherwise no new action is sent to the robot, and a warning is thrown. The `LulaKinematicsSolver` exposes settings that allow you to specify how quickly it terminates its search. These settings are outside the scope of this tutorial.

The `LulaKinematicsSolver` assumes that the robot base is positioned at the origin unless another location is specified. On lines 64-65, the `LulaKinematicsSolver` is given the current position of the robot base on every frame. This allows the forward and inverse kinematics to operate using world coordinates. For example, the position of the target is queried in world coordinates and passed to the `LulaKinematicsSolver`, which internally performs the necessary transformation to compute accurate inverse kinematics.

The `LulaKinematicsSolver` can be used on its own to compute forward kinematics at any position and to compute inverse kinematics with any warm start. A robot `Articulation` does not need to be present on the USD stage. See [Kinematics Solvers](Robot_Simulation.md) for more details.

Additionally, sending an inverse kinematic solution directly to the robot is not likely to be useful beyond demonstrations. In a realistic scenario, you need to determine not only the end position of the robot, but also the path to get there. An IK solver on its own can make for only a rudimentary trajectory through space that is not likely to be optimal.

## Summary

This tutorial reviews how to load the `LulaKinematicsSolver` class and use it alongside the `ArticulationKinematicsSolver` helper class to compute forward and inverse kinematics at any frame specified in the robot URDF file.

### Further Learning

To understand the motivation behind the structure and usage of `LulaKinematicsSolver` in NVIDIA Isaac Sim, reference the [Motion Generation](Robot_Simulation.md) page.

---

<!-- page: manipulators/manipulators_lula_trajectory_generator | Lula Trajectory Generator -->

# Lula Trajectory Generator

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

This tutorial explores how the [Lula Trajectory Generator](Robot_Simulation.md) in the [Motion Generation](Robot_Simulation.md) extension can be used to create both task-space and c-space trajectories that can be easily applied to a simulated robot `Articulation`.

## Getting Started

**Prerequisites**

- Complete the [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md) tutorial prior to beginning this tutorial.
- You can reference the [Lula Robot Description and XRDF Editor](Robot_Simulation.md) to understand how to generate your own `robot_description.yaml` file to be able to use the [Lula Trajectory Generator](Robot_Simulation.md) on unsupported robots.
- Review the [Loaded Scenario Extension Template](Templates.md) to understand how this tutorial is structured and run.

To follow along with the tutorial, run your Isaac Sim 6.0 instance. Then open **Window > Extensions**, search for **Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the *isaacsim.robot_motion.motion_generation.examples* extension, there an example of the `LulaTaskSpaceTrajectorygenerator` and `LulaCSpaceTrajectoryGenerator` being used to generate trajectories connecting specified c-space and task-space points. The sections of this tutorial build up the file `scenario.py` from basic functionality to the completed code.

**Note**

**Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`) are deprecated **since Isaac Sim 6.0.0**. In the Isaac Sim source repository they live under `source/deprecated/isaacsim.robot_motion.motion_generation.examples`; the extension id is unchanged.

**Replacement:** Use the `isaacsim.robot_motion.cumotion.examples` extension and the [cuMotion Integration](Robot_Simulation.md) tutorials.

## Generating a C-Space Trajectory

The `LulaCSpaceTrajectoryGenerator` class is able to generate a trajectory that connects a provided set of c-space waypoints. The code snippet below demonstrates how, given appropriate config files, the `LulaCSpaceTrajectoryGenerator` class can be initialized and used to create a sequence of `ArticulationAction` that can be set on each frame to produce the desired trajectory.

The code snippet below shows the relevant contents of `/Trajectory_Generator_python/scenario.py` from the provided example.

```python
import os

import carb
import lula
import numpy as np
from isaacsim.core.api.objects.cuboid import FixedCuboid
from isaacsim.core.prims import SingleArticulation as Articulation
from isaacsim.core.prims import SingleXFormPrim as XFormPrim
from isaacsim.core.utils.extensions import get_extension_path_from_name
from isaacsim.core.utils.numpy.rotations import rot_matrices_to_quats
from isaacsim.core.utils.prims import delete_prim, get_prim_at_path
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.robot_motion.motion_generation import (
    ArticulationTrajectory,
    LulaCSpaceTrajectoryGenerator,
    LulaKinematicsSolver,
    LulaTaskSpaceTrajectoryGenerator,
)
from isaacsim.storage.native import get_assets_root_path


class UR10TrajectoryGenerationExample:
    def __init__(self):
        self._c_space_trajectory_generator = None
        self._taskspace_trajectory_generator = None
        self._kinematics_solver = None

        self._action_sequence = []
        self._action_sequence_index = 0

        self._articulation = None

    def load_example_assets(self):
        # Add the Franka and target to the stage
        # The position in which things are loaded is also the position in which they

        robot_prim_path = "/ur10"
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots/UniversalRobots/ur10/ur10.usd"

        add_reference_to_stage(path_to_robot_usd, robot_prim_path)
        self._articulation = Articulation(robot_prim_path)

        # Return assets that were added to the stage so that they can be registered with the core.World
        return [self._articulation]

    def setup(self):
        # Config files for supported robots are stored in the motion_generation extension under "/motion_policy_configs"
        mg_extension_path = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
        rmp_config_dir = os.path.join(mg_extension_path, "motion_policy_configs")

        # -- Begin LulaCSpaceTrajectoryGenerator -- #
        # Initialize a LulaCSpaceTrajectoryGenerator object
        self._c_space_trajectory_generator = LulaCSpaceTrajectoryGenerator(
            robot_description_path=rmp_config_dir + "/universal_robots/ur10/rmpflow/ur10_robot_description.yaml",
            urdf_path=rmp_config_dir + "/universal_robots/ur10/ur10_robot.urdf",
        )
        # -- End of LulaCSpaceTrajectoryGenerator -- #

        self._taskspace_trajectory_generator = LulaTaskSpaceTrajectoryGenerator(
            robot_description_path=rmp_config_dir + "/universal_robots/ur10/rmpflow/ur10_robot_description.yaml",
            urdf_path=rmp_config_dir + "/universal_robots/ur10/ur10_robot.urdf",
        )

        self._kinematics_solver = LulaKinematicsSolver(
            robot_description_path=rmp_config_dir + "/universal_robots/ur10/rmpflow/ur10_robot_description.yaml",
            urdf_path=rmp_config_dir + "/universal_robots/ur10/ur10_robot.urdf",
        )

        self._end_effector_name = "ee_link"

    def setup_cspace_trajectory(self):
        c_space_points = np.array(
            [
                [
                    -0.41,
                    0.5,
                    -2.36,
                    -1.28,
                    5.13,
                    -4.71,
                ],
                [
                    -1.43,
                    1.0,
                    -2.58,
                    -1.53,
                    6.0,
                    -4.74,
                ],
                [
                    -2.83,
                    0.34,
                    -2.11,
                    -1.38,
                    1.26,
                    -4.71,
                ],
                [
                    -0.41,
                    0.5,
                    -2.36,
                    -1.28,
                    5.13,
                    -4.71,
                ],
            ]
        )

        # -- Begin time optimal -- #
        trajectory_time_optimal = self._c_space_trajectory_generator.compute_c_space_trajectory(c_space_points)
        # -- End of time optimal -- #
        # -- Begin time stamped -- #
        timestamps = np.array([0, 5, 10, 13])
        trajectory_timestamped = self._c_space_trajectory_generator.compute_timestamped_c_space_trajectory(
            c_space_points, timestamps
        )
        # -- End of time stamped -- #

        # -- Begin visualization -- #
        # Visualize c-space targets in task space
        for i, point in enumerate(c_space_points):
            position, rotation = self._kinematics_solver.compute_forward_kinematics(self._end_effector_name, point)
            add_reference_to_stage(
                get_assets_root_path() + "/Isaac/Props/UIElements/frame_prim.usd", f"/visualized_frames/target_{i}"
            )
            frame = XFormPrim(f"/visualized_frames/target_{i}", scale=[0.04, 0.04, 0.04])
            frame.set_world_pose(position, rot_matrices_to_quats(rotation))
        # -- End of visualization -- #

        # -- Begin no trajectory handling -- #
        if trajectory_time_optimal is None or trajectory_timestamped is None:
            carb.log_warn("No trajectory could be computed")
            self._action_sequence = []
        # -- End of no trajectory handling -- #
        else:
            physics_dt = 1 / 60
            self._action_sequence = []

            # -- Begin trajectory following -- #
            # Follow both trajectories in a row
            articulation_trajectory_time_optimal = ArticulationTrajectory(
                self._articulation, trajectory_time_optimal, physics_dt
            )
            self._action_sequence.extend(articulation_trajectory_time_optimal.get_action_sequence())

            articulation_trajectory_timestamped = ArticulationTrajectory(
                self._articulation, trajectory_timestamped, physics_dt
            )
            self._action_sequence.extend(articulation_trajectory_timestamped.get_action_sequence())
            # -- End of trajectory following -- #

    def update(self, step: float):
        if len(self._action_sequence) == 0:
            return

        if self._action_sequence_index >= len(self._action_sequence):
            self._action_sequence_index += 1
            self._action_sequence_index %= (
                len(self._action_sequence) + 10
            )  # Wait 10 frames before repeating trajectories
            return

        if self._action_sequence_index == 0:
            self._teleport_robot_to_position(self._action_sequence[0])

        self._articulation.apply_action(self._action_sequence[self._action_sequence_index])

        self._action_sequence_index += 1
        self._action_sequence_index %= len(self._action_sequence) + 10  # Wait 10 frames before repeating trajectories

    def reset(self):
        # Delete any visualized frames
        if get_prim_at_path("/visualized_frames"):
            delete_prim("/visualized_frames")

        self._action_sequence = []
        self._action_sequence_index = 0

    def _teleport_robot_to_position(self, articulation_action):
        initial_positions = np.zeros(self._articulation.num_dof)
        initial_positions[articulation_action.joint_indices] = articulation_action.joint_positions

        self._articulation.set_joint_positions(initial_positions)
        self._articulation.set_joint_velocities(np.zeros_like(initial_positions))
```

The `LulaCSpaceTrajectoryGenerator` class is initialized using a URDF and [Lula Robot Description File](Robot_Simulation.md):

```python
        # Initialize a LulaCSpaceTrajectoryGenerator object
        self._c_space_trajectory_generator = LulaCSpaceTrajectoryGenerator(
            robot_description_path=rmp_config_dir + "/universal_robots/ur10/rmpflow/ur10_robot_description.yaml",
            urdf_path=rmp_config_dir + "/universal_robots/ur10/ur10_robot.urdf",
        )
```

The `LulaCSpaceTrajectoryGenerator` takes in a series of waypoints, and it connects them in configuration space using spline-based interpolation. There are two main objectives that can be fulfilled by the trajectory generator:

- time-optimal
- time-stamped

The provided example shows a trajectory that runs quickly, and then runs slowly.

A time-optimal trajectory is created in the form of a `LulaTrajectory` object, which fulfills the [Trajectory Interface](Robot_Simulation.md):

```python
        trajectory_time_optimal = self._c_space_trajectory_generator.compute_c_space_trajectory(c_space_points)
```

Next, a time-stamped trajectory is created that will hit the same waypoints at the times `[0,5,10,13]` seconds. Time optimality is defined as saturating at least one of velocity, acceleration, or jerk limits of the robot throughout a trajectory:

```python
        timestamps = np.array([0, 5, 10, 13])
        trajectory_timestamped = self._c_space_trajectory_generator.compute_timestamped_c_space_trajectory(
            c_space_points, timestamps
        )
```

These `LulaTrajectory` objects are passed to `ArticulationTrajectory` to generate a sequence of `ArticulationAction` that can be passed directly to the robot `Articulation`. The function `ArticulationTrajectory.get_action_sequence()` returns a list of `ArticulationAction` that is meant to be consumed at the specified rate. In this case, the framerate of physics is assumed to be fixed at `1/60` seconds:

```python
            # Follow both trajectories in a row
            articulation_trajectory_time_optimal = ArticulationTrajectory(
                self._articulation, trajectory_time_optimal, physics_dt
            )
            self._action_sequence.extend(articulation_trajectory_time_optimal.get_action_sequence())

            articulation_trajectory_timestamped = ArticulationTrajectory(
                self._articulation, trajectory_timestamped, physics_dt
            )
            self._action_sequence.extend(articulation_trajectory_timestamped.get_action_sequence())
```

If no trajectory can be computed that connects the c-space waypoints, the trajectory returned by `LulaCSpaceTrajectoryGenerator.compute_c_space_trajectory` will be `None`. This can occur when one of the specified c-space waypoints is not reachable or is very close to a joint limit:

```python
        if trajectory_time_optimal is None or trajectory_timestamped is None:
            carb.log_warn("No trajectory could be computed")
            self._action_sequence = []
```

A visualization of the original `c_space_points` is created by converting them to task-space points. This code is not functional, but it helps to verify that the robot is hitting every target:

```python
        # Visualize c-space targets in task space
        for i, point in enumerate(c_space_points):
            position, rotation = self._kinematics_solver.compute_forward_kinematics(self._end_effector_name, point)
            add_reference_to_stage(
                get_assets_root_path() + "/Isaac/Props/UIElements/frame_prim.usd", f"/visualized_frames/target_{i}"
            )
            frame = XFormPrim(f"/visualized_frames/target_{i}", scale=[0.04, 0.04, 0.04])
            frame.set_world_pose(position, rot_matrices_to_quats(rotation))
```

The `update()` function is programmed to play the sequence of `ArticulationActions` in a loop, taking a pause of `10 frames` for dramatic effect between trajectories.

## Generating a Task-Space Trajectory

### Simple Case: Linearly Connecting Waypoints

Generating a task-space trajectory is similar to generating a c-space trajectory. In the simplest use-case, you can pass in a set of task-space position and quaternion orientation targets, which will be linearly interpolated in task-space to produce the resulting trajectory. An example is provided in the code snippet below:

```python
class UR10TrajectoryGenerationExample:
    def __init__(self):
        self._c_space_trajectory_generator = None
        self._taskspace_trajectory_generator = None
        self._kinematics_solver = None

        self._action_sequence = []
        self._action_sequence_index = 0

        self._articulation = None

    def load_example_assets(self):
        # Add the Franka and target to the stage
        # The position in which things are loaded is also the position in which they

        robot_prim_path = "/ur10"
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots/UniversalRobots/ur10/ur10.usd"

        add_reference_to_stage(path_to_robot_usd, robot_prim_path)
        self._articulation = Articulation(robot_prim_path)

        # Return assets that were added to the stage so that they can be registered with the core.World
        return [self._articulation]

    def setup(self):
        # Config files for supported robots are stored in the motion_generation extension under "/motion_policy_configs"
        mg_extension_path = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
        rmp_config_dir = os.path.join(mg_extension_path, "motion_policy_configs")

        # Initialize a LulaCSpaceTrajectoryGenerator object
        self._c_space_trajectory_generator = LulaCSpaceTrajectoryGenerator(
            robot_description_path=rmp_config_dir + "/universal_robots/ur10/rmpflow/ur10_robot_description.yaml",
            urdf_path=rmp_config_dir + "/universal_robots/ur10/ur10_robot.urdf",
        )

        self._taskspace_trajectory_generator = LulaTaskSpaceTrajectoryGenerator(
            robot_description_path=rmp_config_dir + "/universal_robots/ur10/rmpflow/ur10_robot_description.yaml",
            urdf_path=rmp_config_dir + "/universal_robots/ur10/ur10_robot.urdf",
        )

        self._kinematics_solver = LulaKinematicsSolver(
            robot_description_path=rmp_config_dir + "/universal_robots/ur10/rmpflow/ur10_robot_description.yaml",
            urdf_path=rmp_config_dir + "/universal_robots/ur10/ur10_robot.urdf",
        )

        self._end_effector_name = "ee_link"

    def setup_taskspace_trajectory(self):
        task_space_position_targets = np.array(
            [[0.3, -0.3, 0.1], [0.3, 0.3, 0.1], [0.3, 0.3, 0.5], [0.3, -0.3, 0.5], [0.3, -0.3, 0.1]]
        )

        task_space_orientation_targets = np.tile(np.array([0, 1, 0, 0]), (5, 1))

        trajectory = self._taskspace_trajectory_generator.compute_task_space_trajectory_from_points(
            task_space_position_targets, task_space_orientation_targets, self._end_effector_name
        )

        # Visualize task-space targets in task space
        for i, (position, orientation) in enumerate(zip(task_space_position_targets, task_space_orientation_targets)):
            add_reference_to_stage(
                get_assets_root_path() + "/Isaac/Props/UIElements/frame_prim.usd", f"/visualized_frames/target_{i}"
            )
            frame = XFormPrim(f"/visualized_frames/target_{i}", scale=[0.04, 0.04, 0.04])
            frame.set_world_pose(position, orientation)

        if trajectory is None:
            carb.log_warn("No trajectory could be computed")
            self._action_sequence = []
        else:
            physics_dt = 1 / 60
            articulation_trajectory = ArticulationTrajectory(self._articulation, trajectory, physics_dt)

            # Get a sequence of ArticulationActions that are intended to be passed to the robot at 1/60 second intervals
            self._action_sequence = articulation_trajectory.get_action_sequence()

    def update(self, step: float):
        if len(self._action_sequence) == 0:
            return

        if self._action_sequence_index >= len(self._action_sequence):
            self._action_sequence_index += 1
            self._action_sequence_index %= (
                len(self._action_sequence) + 10
            )  # Wait 10 frames before repeating trajectories
            return

        if self._action_sequence_index == 0:
            self._teleport_robot_to_position(self._action_sequence[0])

        self._articulation.apply_action(self._action_sequence[self._action_sequence_index])

        self._action_sequence_index += 1
        self._action_sequence_index %= len(self._action_sequence) + 10  # Wait 10 frames before repeating trajectories

    def reset(self):
        # Delete any visualized frames
        if get_prim_at_path("/visualized_frames"):
            delete_prim("/visualized_frames")

        self._action_sequence = []
        self._action_sequence_index = 0

    def _teleport_robot_to_position(self, articulation_action):
        initial_positions = np.zeros(self._articulation.num_dof)
        initial_positions[articulation_action.joint_indices] = articulation_action.joint_positions

        self._articulation.set_joint_positions(initial_positions)
        self._articulation.set_joint_velocities(np.zeros_like(initial_positions))
```

In moving to the task-space trajectory generator, there are few code changes required. The initialization is nearly the same on line 36 as for the c-space trajectory generator. The main changes are on lines 59-61 where a task-space trajectory is specified. When using the function `LulaTaskSpaceTrajectoryGenerator.compute_task_space_trajectory_from_points`, a position and orientation target must be specified for each task-space waypoint. Additionally, a frame from the robot URDF must be specified as the end effector frame. If the waypoints cannot be connected to form a trajectory, the `compute_task_space_trajectory_from_points` function will return `None`. This case is checked on line 69.

### Defining Complicated Trajectories

The `LulaTaskSpaceTrajectoryGenerator` can be used to create paths with more complicated specifications than to connect a set of task-space targets linearly. Using the class `lula.TaskSpacePathSpec`, you can define paths with arcs and circles with multiple options for orientation targets. The code snippet below demonstrates creating a `lula.TaskSpacePathSpec` and gives an example of each available function for adding to a task-space path. Additionally, it shows how a `lula.TaskSpacePathSpec` can be combined with a `lula.CSpacePathSpec` in a `lula.CompositePathSpec` to specify trajectories that contain both c-space and task-space waypoints.

```python
class UR10TrajectoryGenerationExample:
    def __init__(self):
        self._c_space_trajectory_generator = None
        self._taskspace_trajectory_generator = None
        self._kinematics_solver = None

        self._action_sequence = []
        self._action_sequence_index = 0

        self._articulation = None

    def load_example_assets(self):
        # Add the Franka and target to the stage
        # The position in which things are loaded is also the position in which they

        robot_prim_path = "/ur10"
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots/UniversalRobots/ur10/ur10.usd"

        add_reference_to_stage(path_to_robot_usd, robot_prim_path)
        self._articulation = Articulation(robot_prim_path)

        # Return assets that were added to the stage so that they can be registered with the core.World
        return [self._articulation]

    def setup(self):
        # Config files for supported robots are stored in the motion_generation extension under "/motion_policy_configs"
        mg_extension_path = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
        rmp_config_dir = os.path.join(mg_extension_path, "motion_policy_configs")

        # Initialize a LulaCSpaceTrajectoryGenerator object
        self._c_space_trajectory_generator = LulaCSpaceTrajectoryGenerator(
            robot_description_path=rmp_config_dir + "/universal_robots/ur10/rmpflow/ur10_robot_description.yaml",
            urdf_path=rmp_config_dir + "/universal_robots/ur10/ur10_robot.urdf",
        )

        self._taskspace_trajectory_generator = LulaTaskSpaceTrajectoryGenerator(
            robot_description_path=rmp_config_dir + "/universal_robots/ur10/rmpflow/ur10_robot_description.yaml",
            urdf_path=rmp_config_dir + "/universal_robots/ur10/ur10_robot.urdf",
        )

        self._kinematics_solver = LulaKinematicsSolver(
            robot_description_path=rmp_config_dir + "/universal_robots/ur10/rmpflow/ur10_robot_description.yaml",
            urdf_path=rmp_config_dir + "/universal_robots/ur10/ur10_robot.urdf",
        )

        self._end_effector_name = "ee_link"

    def setup_advanced_trajectory(self):
        # The following code demonstrates how to specify a complicated cspace and taskspace path
        # using the lula.CompositePathSpec object

        initial_c_space_robot_pose = np.array([0, 0, 0, 0, 0, 0])

        # Combine a cspace and taskspace trajectory
        composite_path_spec = lula.create_composite_path_spec(initial_c_space_robot_pose)

        #############################################################################
        # Demonstrate all the available movements in a taskspace path spec:

        # Lula has its own classes for Rotations and 6 DOF poses: Rotation3 and Pose3
        r0 = lula.Rotation3(np.pi / 2, np.array([1.0, 0.0, 0.0]))
        t0 = np.array([0.3, -0.1, 0.3])
        task_space_spec = lula.create_task_space_path_spec(lula.Pose3(r0, t0))

        # Add path linearly interpolating between r0,r1 and t0,t1
        t1 = np.array([0.3, -0.1, 0.5])
        r1 = lula.Rotation3(np.pi / 3, np.array([1, 0, 0]))
        task_space_spec.add_linear_path(lula.Pose3(r1, t1))

        # Add pure translation.  Constant rotation is assumed
        task_space_spec.add_translation(t0)

        # Add pure rotation.
        task_space_spec.add_rotation(r0)

        # Add three-point arc with constant orientation.
        t2 = np.array(
            [
                0.3,
                0.3,
                0.3,
            ]
        )
        midpoint = np.array([0.3, 0, 0.5])
        task_space_spec.add_three_point_arc(t2, midpoint, constant_orientation=True)

        # Add three-point arc with tangent orientation.
        task_space_spec.add_three_point_arc(t0, midpoint, constant_orientation=False)

        # Add three-point arc with orientation target.
        task_space_spec.add_three_point_arc_with_orientation_target(lula.Pose3(r1, t2), midpoint)

        # Add tangent arc with constant orientation. Tangent arcs are circles that connect two points
        task_space_spec.add_tangent_arc(t0, constant_orientation=True)

        # Add tangent arc with tangent orientation.
        task_space_spec.add_tangent_arc(t2, constant_orientation=False)

        # Add tangent arc with orientation target.
        task_space_spec.add_tangent_arc_with_orientation_target(lula.Pose3(r0, t0))

        ###################################################
        # Demonstrate the usage of a c_space path spec:
        c_space_spec = lula.create_c_space_path_spec(np.array([0, 0, 0, 0, 0, 0]))

        c_space_spec.add_c_space_waypoint(np.array([0, 0.5, -2.0, -1.28, 5.13, -4.71]))

        ##############################################################
        # Combine the two path specs together into a composite spec:

        # specify how to connect initial_c_space and task_space points with transition_mode option
        transition_mode = lula.CompositePathSpec.TransitionMode.FREE
        composite_path_spec.add_task_space_path_spec(task_space_spec, transition_mode)

        transition_mode = lula.CompositePathSpec.TransitionMode.FREE
        composite_path_spec.add_c_space_path_spec(c_space_spec, transition_mode)

        # Transition Modes:
        # lula.CompositePathSpec.TransitionMode.LINEAR_TASK_SPACE:
        #      Connect cspace to taskspace points linearly through task space.  This mode is only available when adding a task_space path spec.
        # lula.CompositePathSpec.TransitionMode.FREE:
        #      Put no constraints on how cspace and taskspace points are connected
        # lula.CompositePathSpec.TransitionMode.SKIP:
        #      Skip the first point of the path spec being added, using the last pose instead

        trajectory = self._taskspace_trajectory_generator.compute_task_space_trajectory_from_path_spec(
            composite_path_spec, self._end_effector_name
        )

        if trajectory is None:
            carb.log_warn("No trajectory could be computed")
            self._action_sequence = []
        else:
            physics_dt = 1 / 60
            articulation_trajectory = ArticulationTrajectory(self._articulation, trajectory, physics_dt)

            # Get a sequence of ArticulationActions that are intended to be passed to the robot at 1/60 second intervals
            self._action_sequence = articulation_trajectory.get_action_sequence()

    def update(self, step: float):
        if len(self._action_sequence) == 0:
            return

        if self._action_sequence_index >= len(self._action_sequence):
            self._action_sequence_index += 1
            self._action_sequence_index %= (
                len(self._action_sequence) + 10
            )  # Wait 10 frames before repeating trajectories
            return

        if self._action_sequence_index == 0:
            self._teleport_robot_to_position(self._action_sequence[0])

        self._articulation.apply_action(self._action_sequence[self._action_sequence_index])

        self._action_sequence_index += 1
        self._action_sequence_index %= len(self._action_sequence) + 10  # Wait 10 frames before repeating trajectories

    def reset(self):
        # Delete any visualized frames
        if get_prim_at_path("/visualized_frames"):
            delete_prim("/visualized_frames")

        self._action_sequence = []
        self._action_sequence_index = 0

    def _teleport_robot_to_position(self, articulation_action):
        initial_positions = np.zeros(self._articulation.num_dof)
        initial_positions[articulation_action.joint_indices] = articulation_action.joint_positions

        self._articulation.set_joint_positions(initial_positions)
        self._articulation.set_joint_velocities(np.zeros_like(initial_positions))
```

The code snippet above creates a `lula.CompositePathSpec` on line 55 with an initial c-space position. It is combined with a `lula.TaskSpacePathSpec` on lines 108-109 and it is combined with a `lula.CSpacePathSpec` on lines 111-112. The resulting path is one that starts at the specified `initial_c_space_robot_pose`, then follows a series of taskspace targets, then hits two c-space targets. When combining path specs, a transition mode must be specified to determine how c-space and task-space points should be connected to each other. Reference lines 114-120 to see the possible options. In this case, no constraint is made on how the `LulaTrajectoryGenerator` connects these points.

Each available option for specifying a `lula.TaskSpacePathSpec` is demonstrated between lines 63-94. The code snippet above moves mainly between three translations: `t0, t1, t2` with possible rotations `r0, r1`. The `lula.TaskSpacePathSpec` object is created with an initial position on line 63. Each following `add` function that is called adds a path between the last position in the `path_spec` so far and a new position. The basic possibilities are:

1. Linearly interpolate translation to a new point while keeping rotation fixed (line 71)
2. Linearly interpolate rotation to a new point while keeping translation fixed (line 74)
3. Linearly interpolate both rotation and translation to a new 6 DOF point (line 68)

The `lula.TaskSpacePathSpec` also makes it easy to define various arcs and circular paths that connect points in space. A three-point arc can be defined that moves through a midpoint to a translation target. There are three options for the orientation of the robot while moving along the path:

1. Keep rotation constant (line 79)
2. Always stay oriented tangent to the arc (line 82)
3. Linearly interpolate rotation to a rotation target (line 85)

Finally, a circular path can be specified without defining a midpoint as on lines 88, 91, and 94. The same three options for specifying orientation are available.

## Summary

This tutorial shows how to use the [Lula Trajectory Generator](Robot_Simulation.md) to generate c-space and task-space trajectories for a robot. Task-space trajectories can be specified using a series of task-space waypoints that will be connected linearly, or they can be defined piecewise with many different options for connecting each pair of points in space.

### Further Learning

Reference the [Motion Generation](Robot_Simulation.md) page for a complete description of trajectories in NVIDIA Isaac Sim.

---

<!-- page: manipulators/manipulators_configure_rmpflow_denso | Configuring RMPflow for a New Manipulator -->

# Configuring RMPflow for a New Manipulator

In this tutorial, you learn how the [RMPflow](Robot_Simulation.md) algorithm can be fully configured following the creation of a *Robot Description File*.

## Getting Started

**Prerequisites**

- **Complete** the [Lula Robot Description and XRDF Editor](Robot_Simulation.md) tutorial to create one of the two required configuration files for using RmpFlow.
- Review the [Tutorial 7: Configure a Manipulator](Robot_Setup.md) prior to beginning this tutorial to obtain a robot *Articulation* USD asset.

This tutorial provides a URDF file and USD file describing the **Cobotta Pro 900** robot. The USD file was generated from the URDF using the process discussed in [Tutorial 6: Setup a Manipulator](Robot_Setup.md).

Open the tutorial assets from the Content Browser at this path: `Isaac Sim/Samples/Rigging/Cobotta_Pro_900_Assets`

## Using the Lula Test Widget

This tutorial demonstrates how *RMPflow* can be configured and tested on a new robot using the *Lula Test Widget*. The *Lula Test Widget* is an extension that can be enabled in the Extensions menu as shown below, and then accessed under **Tools > Robotics > Lula Test Widget**.

This extension allows you to select their RMPflow config files along with a selected robot *Articulation* on the USD stage and run scenarios to verify that *RMPflow* is working as intended. After each type of required config file is created, they can be loaded and used in the *Lula Test Widget*.

## Template RmpFlow Config File

There are three files to describe the robot and parameterize the [RMPflow](Robot_Simulation.md) algorithm:

- **A **URDF** (universal robot description file), used for specifying robot kinematics**

  as well as joint and link names. Position limits for each joint are also required. Other properties in the URDF are ignored and can be omitted; these include masses, moments of inertia, visual and collision meshes.

- A **supplementary robot description file** in YAML format. This file can be generated using the *Lula Robot Description Editor* UI tool.

- A **RMPflow configuration file** in YAML format, containing parameters for all enabled RMPs.

This tutorial assumes that you is starting with a URDF file describing their robot and has created a *Robot Description File* using the [Lula Robot Description and XRDF Editor](Robot_Simulation.md). In this tutorial, a template files is provided for the remaining *RMPflow* configuration, which is modified to match the **Cobotta Pro 900** robot. The tutorial assets contain a completed *robot_description.yaml* for the **Cobotta Pro 900**.

### Template RmpFlow Config YAML File

The *RMPflow* algorithm has over 50 settable parameters, but these parameters tend to generalize between robots with similar kinematic structures and length scales. The values in the template have been tuned specifically for the Franka Emika Panda, but serve as a good starting point for many 6- and 7-dof robot arms. The template file can be found in the tutorial assets as *rmpflow_configs/template_rmpflow_config.yaml*.

```yaml
# Artificially limit the robot joints.  For example:
# A joint with range +-pi would be limited to +-(pi-.01)
joint_limit_buffers: [.01, .01, .01, .01, .01, .01, .01]

# RMPflow has many modifiable parameters, but these serve as a great start.
# Most parameters will not need to be modified
rmp_params:
    cspace_target_rmp:
        metric_scalar: 50.
        position_gain: 100.
        damping_gain: 50.
        robust_position_term_thresh: .5
        inertia: 1.
    cspace_trajectory_rmp:
        p_gain: 100.
        d_gain: 10.
        ff_gain: .25
        weight: 50.
    cspace_affine_rmp:
        final_handover_time_std_dev: .25
        weight: 2000.
    joint_limit_rmp:
        metric_scalar: 1000.
        metric_length_scale: .01
        metric_exploder_eps: 1e-3
        metric_velocity_gate_length_scale: .01
        accel_damper_gain: 200.
        accel_potential_gain: 1.
        accel_potential_exploder_length_scale: .1
        accel_potential_exploder_eps: 1e-2
    joint_velocity_cap_rmp:
        max_velocity: 4.
        velocity_damping_region: 1.5
        damping_gain: 1000.0
        metric_weight: 100.
    target_rmp:
        accel_p_gain: 30.
        accel_d_gain: 85.
        accel_norm_eps: .075
        metric_alpha_length_scale: .05
        min_metric_alpha: .01
        max_metric_scalar: 10000
        min_metric_scalar: 2500
        proximity_metric_boost_scalar: 20.
        proximity_metric_boost_length_scale: .02
        xi_estimator_gate_std_dev: 20000.
        accept_user_weights: false
    axis_target_rmp:
        accel_p_gain: 210.
        accel_d_gain: 60.
        metric_scalar: 10
        proximity_metric_boost_scalar: 3000.
        proximity_metric_boost_length_scale: .08
        xi_estimator_gate_std_dev: 20000.
        accept_user_weights: false
    collision_rmp:
        damping_gain: 50.
        damping_std_dev: .04
        damping_robustness_eps: 1e-2
        damping_velocity_gate_length_scale: .01
        repulsion_gain: 800.
        repulsion_std_dev: .01
        metric_modulation_radius: .5
        metric_scalar: 10000.
        metric_exploder_std_dev: .02
        metric_exploder_eps: .001
    damping_rmp:
        accel_d_gain: 30.
        metric_scalar: 50.
        inertia: 100.

canonical_resolve:
    max_acceleration_norm: 50.
    projection_tolerance: .01
    verbose: false


# body_cylinders are used to promote self-collision avoidance between the robot and its base
# The example below defines the robot base to be a capsule defined by the absolute coordinates pt1 and pt2.
# The semantic name provided for each body_cylinder does not need to be present in the robot URDF.
body_cylinders:
     - name: base
       pt1: [0,0,.333]
       pt2: [0,0,0.]
       radius: .05


# body_collision_controllers defines spheres located at specified frames in the robot URDF
# These spheres will not be allowed to collide with the capsules enumerated under body_cylinders
# By design, most frames in industrial robots are kinematically unable to collide with the robot base.
# It is often only necessary to define body_collision_controllers near the end effector
body_collision_controllers:
     - name: end_effector
       radius: .05
```

This tutorial focuses on three fields in this file:

- `joint_limit_buffers` introduces artificial joint limits around the joint limits stated in the robot URDF. The shape of the provided `joint_limit_buffers` must match the c-space given in the `robot_description.yaml` file. Imagining that the template robot has seven revolute joints, the given buffers of .01 on the seven c-space joints mean that RMPflow will drive the robot up to .01 radians from the joint limits given in the robot URDF. If the robot has prismatic joints, a value of .01 would be expressed implicitly in meters.
- `body_cylinders` and `body_collision_controllers` help RMPflow to avoid self-collision between the end effector and the robot base. `body_cylinders` define an imagined robot base using a set of capsules.
- `body_collision_controllers` define collision spheres placed on different frames of the robot URDF. The template code above defines an unmoving capsule in absolute coordinates and a sphere centered around the “end_effector” frame in the robot URDF. *RMPflow* will not allow a collision between the sphere and capsule.

Apart from preventing the end effector from colliding with the base, *RMPflow* does not directly avoid self-collisions based on collision geometry.

For most applications, however, joint limits are sufficient to prevent links in the middle of the kinematic chain from colliding with each other.

## Modifying the Template for the Cobotta Pro 900

### Doing the Bare Minimum

The minimum changes required to get the **Cobotta** to be able to use RMPflow to follow a target.

The `rmpflow_config` file requires little work to get started (*rmpflow_configs/rmpflow_config_basic.yaml* in the tutorial assets):

```yaml
# Artificially limit the robot joints.  For example:
# A joint with range +-pi would be limited to +-(pi-.01)
joint_limit_buffers: [.01, .01, .01, .01, .01, .01]

#Omitting `rmp_params` argument

# body_cylinders are used to promote self-collision avoidance between the robot and its base
# The example below defines the robot base to be a capsule defined by the absolute coordinates pt1 and pt2.
# The semantic name provided for each body_cylinder does not need to be present in the robot URDF.
body_cylinders:
     - name: base
       pt1: [0,0,.333]
       pt2: [0,0,0.]
       radius: .05


# body_collision_controllers defines spheres located at specified frames in the robot URDF
# These spheres will not be allowed to collide with the capsules enumerated under body_cylinders
# By design, most frames in industrial robots are kinematically unable to collide with the robot base.
# It is often only necessary to define body_collision_controllers near the end effector
body_collision_controllers:
     - name: right_inner_finger
       radius: .05
```

To get the robot moving around, you can ignore the `rmp_params` argument for now. Modify the `joint_limit_buffers` argument to represent that the robot only has six DOFs rather than the seven listed in the template. You have to provide `body_cylinders`, you will represent the robot base later. One change was required to the default `body_collision_controllers` argument, that was to change the frame at which you place a collision sphere. There is no `end_effector` frame in the **Cobotta** URDF, so for now pick a frame that is near the end effector: `right_inner_finger`.

In the *Lula Test Widget*, observe that the robot is able to follow the target and avoid obstacles. Notice that the frame that *RMPflow* is moving to the target position is not in the center of the gripper. In the *Lula Test Widget*, the `right_inner_finger` is selected as the end effector frame. The available end effector frames come from the robot URDF file, and there is not a frame resting in the center of the gripper.

### Avoiding Self-Collision: Configuring Body Cylinders and Body Collision Controllers

With a completed *Robot Description File*, the robot will avoid collisions with external obstacles, but it will not avoid self-collision. There is limited tooling available for avoiding self-collision because industrial robot arms typically remove most potential for self-collision with joint limits. However, some exploration is required with a particular robot to learn what types of self-collision are possible. With the preliminary configuration of body cylinders and body collision controllers. You set in the `Cobotta_Pro_900_Assets/rmpflow_configs/cobotta_rmpflow_config_basic.yaml` file, it is easy to cause collisions between the robot end effector and the robot base.

`body_cylinders` define an imagined robot base using a set of capsules. `body_collision_controllers` define collision spheres placed on different frames of the robot URDF.

*RMPflow* will not allow these spheres and capsules to come into contact with each other. In the basic `rmpflow` config, you defined the base as the capsule connecting two spheres of radius `.05 m` at the absolute coordinates ([0,0,0], [0,0,.333]) (refer to [Doing the Bare Minimum](Robot_Simulation.md)), and you define a single `body_collision_controller` at the `right_inner_finger` frame.

In the video above, you observe that the gripper will not pass directly through the robot base, but it is easy to facilitate a self-collision with the edge of the robot base, or the base of the second link.

The self-collision tooling available in *RMPflow* does not allow you to avoid all self-collisions without sacrificing some acceptable robot configurations as well.

To make self collisions completely impossible for the **Cobotta**, you need a very conservative estimate of the robot base. You would not allow the gripper to move close to the base at all. Choosing the best possible configuration is use-case dependent. There is no reason to take away maneuverability around the robot base unless you observe that the robot is self-colliding.

One potential configuration in this tutorial covers the other frames in the gripper and exaggerates the size of the robot base to make it harder for the gripper to intersect with the robot’s second link. The sizes and locations for the capsule and spheres are based on the collision spheres that you’ve already added.

```yaml
# body_cylinders are used to promote self-collision avoidance between the robot and its base
# The example below defines the robot base to be a capsule defined by the absolute coordinates pt1 and pt2.
# The semantic name provided for each body_cylinder does not need to be present in the robot URDF.
body_cylinders:
     - name: base
       pt1: [0,0,.12]
       pt2: [0,0,0.]
       radius: .08
     - name: second_link
       pt1: [0,0,.12]
       pt2: [0,0,.12]
       radius: .16


# body_collision_controllers defines spheres located at specified frames in the robot URDF
# These spheres will not be allowed to collide with the capsules enumerated under body_cylinders
# By design, most frames in industrial robots are kinematically unable to collide with the robot base.
# It is often only necessary to define body_collision_controllers near the end effector
body_collision_controllers:
     - name: J5
       radius: .05
     - name: J6
       radius: .05
     - name: right_inner_finger
       radius: .02
     - name: left_inner_finger
       radius: .02
     - name: right_inner_knuckle
       radius: .02
     - name: left_inner_knuckle
       radius: .02
```

You represent the robot base link “J1” with a capsule of radius .08 m, which matches the size of the collision spheres in near the base of the robot. You represent the robot’s second link with a large sphere of radius .12. In the *Lula Test Widget*, you observe the robot does a much better job avoiding collisions with the first and second link. As expected, it is still possible to cause a self-collision, but the cases are much more limited.

### Creating an End Effector Frame

Observe that the chosen end effector frame `right_inner_finger` does not directly represent the position of the robot’s gripper. The frame that *RMPflow* considers to be the end effector must be present in the robot URDF. In this tutorial, you selected a frame near the end of the robot as the best option. To directly control where the center of the gripper is, you have two options:

- Manually compute transforms between the desired target and the target you send to *RMPflow* at runtime.
- Add a frame to the robot’s URDF.

This tutorial covers the second option by adding a frame to the **Cobotta Pro 900** URDF. Typically, the end effector position is in the center of the gripper, with two principal axes aligned with the gripper fingers.

Investigating the **Cobotta Pro 900** URDF, you observe how the “right_inner_finger” frame is connected to the robot arm. In the URDF, you observe that the “right_inner_finger” joint is a grandchild of the “onrobot_rg6_base_link” frame, which is at the gripper base.

```xml
<joint name="right_inner_finger_joint" type="revolute">
    <origin rpy="0 0 0" xyz="0 -0.047334999999999995 0.064495"/>
    <parent link="right_outer_knuckle"/>
    <child link="right_inner_finger"/>
    <axis xyz="1 0 0"/>
    <limit effort="1000" lower="-0.872665" upper="0.872665" velocity="2.0"/>
    <mimic joint="finger_joint" multiplier="1" offset="0"/>
  </joint>

<joint name="right_outer_knuckle_joint" type="revolute">
    <origin rpy="0 0 3.141592653589793" xyz="0 0.024112 0.136813"/>
    <parent link="onrobot_rg6_base_link"/>
    <child link="right_outer_knuckle"/>
    <axis xyz="1 0 0"/>
    <limit effort="1000" lower="-0.628319" upper="0.628319" velocity="2.0"/>
    <mimic joint="finger_joint" multiplier="-1" offset="0"/>
  </joint>
```

This tells us that you can create a frame that is offset from the “`onrobot_rg6_base_link`” frame by a pure Z offset of `.064495+.136813=.2013` to represent a point in the center of the gripper, aligned with the “`right_inner_finger_joint`” and “`left_inner_finger_joint`”. To get closer with the tips of the fingers, increase the Z offset to .24.

Add a link to the URDF called “gripper_center”, whose offset from the parent link “`onrobot_rg6_base_link`” is defined by the connection “`gripper_center_joint`”. In the tutorial file, the modified URDF is saved as `./cobotta_pro_900_gripper_frame.urdf`.

```xml
<link name="gripper_center"/>
  <joint name="gripper_center_joint" type="fixed">
    <origin rpy="0 0 0" xyz="0.0 0.0 .24"/>
    <parent link="onrobot_rg6_base_link"/>
    <child link="gripper_center"/>
  </joint>
```

You observe in the video that the Z axis of the target lies along the center of the gripper and that the Y axis of the target is aligned with the gripper plane.

This video uses three of the provided config files:

```yaml
./robot_description.yaml
./cobotta_pro_900_gripper_frame.urdf
./rmpflow_configs/cobotta_rmpflow_config_basic.yaml
```

### Modifying RMPflow Parameters

There is one remaining piece of the RMPflow config files left to modify, *the RMPflow* parameters in `rmpflow_config.yaml`. Typically not much modification of the parameters from the template is needed. *RMPflow* terms work well for robots with similar scales. The template *RMPflow* config was tuned based on the **Franka Emika Panda** robot.

There is one RMPflow parameter that is robot-specific, `joint_velocity_cap_rmp`. This term sets a limit on the maximum velocity that is allowed by *RMPflow* for any joint in the specified configuration space. Investigating the URDF, you observe that each joint in the **Cobotta Pro 900** has a velocity limit of `1 rad/s`.

```xml
<joint name="joint_6" type="revolute">
    <parent link="J5"/>
    <child link="J6"/>
    <origin rpy="0.000000 0.000000 0.000000" xyz="0.000000 0.120000 0.160000"/>
    <axis xyz="-0.000000 -0.000000 1.000000"/>
    <limit effort="1" lower="-6.28318530717959" upper="6.28318530717959" velocity="1"/>
    <dynamics damping="0" friction="0"/>
  </joint>
```

To make sure that *RMPflow* respects these joint velocity limits, you can modify template parameters so that *RMPflow* will start damping the velocity of a joint when it comes within `.3 rad/s` of the `1 rad/sec` limit:

```yaml
joint_velocity_cap_rmp:
    max_velocity: 1.
    velocity_damping_region: .3
    damping_gain: 1000.0
    metric_weight: 100.
```

**Note**

The PD gains from the provided Cobotta Pro 900 USD file are based off the PD gains that you chose for the Franka Emika Panda of P=10000 N*m and D=1000 N*m*s. These values produced oscillations in the Cobotta Pro 900 when you reduced the `max_velocity joint_velocity_cap_rmp` term to `1 rad/sec`. The USD provided for the Cobotta robot in this tutorial has a proportional gain of 10000 N*m damping gain of 10000 N*m*s.

Refer to [RMPflow Tuning Guide](Robot_Simulation.md) for more details about the meaning of each *RMPflow* parameter with and a description of how to improve *RMPflow* parameters for new robots.

## Summary

This tutorial builds on the *Lula Robot Description Editor* tutorial to complete the process of configuring RMPflow on a new robot. In it, you:

1. Modify a template *rmpflow_config.yaml* file to fit a specific robot.
2. Tune self-collision avoidance behavior.
3. Create a new end effector frame that can be used by *RMPflow*.

### Further Learning

To understand the motivation behind the structure and usage of *RmpFlow* in NVIDIA Isaac Sim, reference the [Motion Generation](Robot_Simulation.md) page.

---

<!-- page: manipulators/manipulators_curobo | cuRobo and cuMotion -->

# cuRobo and cuMotion

**Note**

The cuRobo and cuMotion tutorials here are no longer maintained. The [cuMotion integration](Robot_Simulation.md) contains much of the same functionality.

**Note**

This cuRobo tutorial is not supported on aarch64 platforms.

## Learning Objectives

[cuRobo](https://curobo.org) (also on [GitHub](https://github.com/NVlabs/curobo)) is a high-performance, GPU-accelerated robotics motion generation library for robot manipulators, developed by NVIDIA Research. It is a standalone Python library that interfaces directly with NVIDIA Isaac Sim, simplifying both testing in simulation and deploying on physical robots.

[NVIDIA cuMotion](https://nvidia-isaac-ros.github.io/concepts/manipulation/index.html#nvidia-cumotion), available as a Developer Preview in Isaac 3.0, is a production motion generation package for manipulators. The current version leverages cuRobo as its backend, providing collision-free motion planning using a plugin for [MoveIt 2](https://moveit.picknik.ai) and a set of supporting ROS 2 packages. For an example of using cuMotion with NVIDIA Isaac Sim using the ROS 2 bridge, see the relevant [section](https://nvidia-isaac-ros.github.io/concepts/manipulation/cumotion_moveit/tutorial_isaac_sim.html) of the Isaac ROS documentation. This example is somewhat limited in Isaac 3.0 but will be expanded in a future release.

In the remainder of this tutorial, we focus on direct integration of cuRobo into NVIDIA Isaac Sim, covering cuRobo installation and use, with examples for collision-free inverse kinematics, motion planning, and reactive control (MPPI).

## Getting Started

**Prerequisites**

- Complete the [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md) tutorial prior to beginning this tutorial.

## Installation

Follow the [cuRobo installation instructions](https://curobo.org/get_started/1_install_instructions.html) for installing cuRobo and required libraries. cuRobo supports NVIDIA Isaac Sim 2022.2.1 and later. Follow the [workstation installation instructions](Installation.md) to install NVIDIA Isaac Sim.

## Examples

### Using Isaac Sim with cuRobo

In the cuRobo documentation, refer to the [“Using Isaac Sim” section](https://curobo.org/get_started/2b_isaacsim_examples.html) for an overview of how cuRobo is interfaced to Isaac Sim, along with a series of standalone examples demonstrating collision checking, motion generation, inverse kinematics, model-predictive control, and multi-arm reaching.

### Using Isaac Sim with cuRobo and nvblox

In the cuRobo documentation, refer to the [“Using with Depth Camera” section](https://curobo.org/get_started/2d_nvblox_demo.html) for examples of obstacle-aware motion generation in NVIDIA Isaac Sim, both with pre-generated signed distance fields (SDFs) from [nvblox](https://github.com/nvidia-isaac/nvblox) and with online mapping leveraging nvblox with a physical RealSense depth camera.

---

<!-- page: robot_simulation/ext_isaacsim_robot_surface_gripper | Surface Gripper Extension -->

# Surface Gripper Extension

## About

The [Surface Gripper Extension](Robot_Simulation.md) is used to create a suction cup-style gripper for an end-effector. It works by parsing the Surface Gripper properties on the USD Surface Gripper Schema, and managing a set of D6 joints between the parent and child rigid bodies at points of contact.

The physical properties of the gripper are defined within the D6 joint, such as joint limits across the different degrees of freedom, and the stiffness and damping of the joint. The Surface Gripper object then handles the activation of the constraints, and defines which objects are grasped based on the grip threshold.

This extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.robot.surface_gripper` and `isaacsim.robot.surface_gripper.ui`.

To create a surface gripper through the GUI, go to the menu `Create` > `Robots` > `Surface Gripper`. This will create a surface gripper prim in the stage.

## API Documentation

See the [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/extensions/isaacsim.robot.surface_gripper/docs/index.html) for usage information.

## Setting up a Surface Gripper

The Surface Gripper has the following properties:

| Property | Description |
| --- | --- |
| Attachment Points | The list of joints that will be used to attach the gripper to the object |
| Status | (Read-Only) The current state of the gripper |
| Gripped Objects | (Read-Only) The list of objects that are currently grasped by the gripper |
| Max Grip Distance | Distance from the gripper point within which closing contact is accepted |
| Retry Interval | How long the gripper will keep attempting to close on an object |
| Shear Force Limit | The maximum lateral force that the gripper can apply to an object before it will break the constraint |
| Coaxial Force Limit | The maximum axial force that the gripper can apply to an object before it will break the constraint |

### Attachment Joints

The joints that are used to attach the gripper to the object are defined by the `Attachment Points` property within the Surface Gripper Schema. This is a list of paths to the D6 joints that will be used to attach the gripper to the object. These joints must be defined in the USD file at the gripper points of contact, and must be of type `D6`. Any physical properties for the joint are defined in the D6 Joint Schema, but there are a few properties that are required to be set for the joint:

- Joint must be enabled.
- For all joints, Body 0 must be the same.
- Joint must have “Exclude from Articulation” set to True. If this is not set, the surface gripper manager will set it to True at runtime.

### Attachment Point API

The joints that are defined by the `Attachment Points` property are automatically assigned the `Attachment API`. This API is responsible for providing additional attributes to the joint, which are necessary for the Surface Gripper Manager to handle the gripper. In the Attachment Point API, the following attributes are available:

- `Clearance Offset`: This registers the distance from the joint to the parent object’s surface. Since the surface gripper works by sending a raycast from the joint world position, this offset will be added to the raycast origin to avoid false positive hits with the parent object. If this offset is not defined, the raycast will start at the joint’s world position, and the gripper will automatically calculate and save the offset the first time it clears the parent object collider.
- `Forward Axis`: This registers which joint axis will be used to attempt to close the gripper. The default value is `X`.

These additional attributes can be found within the Raw USD Properties section of the Property tab.

#### Adding Attachment Joint API

To add an attachment joint API, select the joint in the stage. In the right panel under the **Properties** tab, click the **+ Add** button and navigate to **Isaac** > **Robot Schema** > **Attachment Point API**.

****+ Add** > **Isaac** > **Robot Schema** > **Attachment Point API** in the Property tab.**

**Note**

The Attachment Point API is automatically applied to the joint when the Surface Gripper is created. It does not need to be added manually.

## Omniverse OmniGraph Node

The Surface Gripper extension provides an implementation through Omniverse OmniGraph. To use it, add a surface gripper node to the desired graph, and select the surface gripper prim it will control.

The following inputs are available:

- **Close**: Closes the gripper. If the gripper is already closed, this will do nothing.
- **Open**: Opens the gripper. If the gripper is already open, this will do nothing.
- **Toggle**: Toggles the gripper between open and closed states.
- **Enabled**: Enables or disables the gripper.
- **Surface Gripper**: The surface gripper prim to control.

**Surface Gripper node in the graph editor.**

## Creating a Surface Gripper fully in code

This section describes how to implement a surface gripper completely from code. These are snippets from the Surface Gripper Example code, and are not complete.

### Defining the Surface Gripper Properties

```python
import usd.schema.isaac.robot_schema as robot_schema
from isaacsim.robot.surface_gripper import _surface_gripper as surface_gripper

gripper_prim_path = "/World/SurfaceGripper"
gripper_interface = surface_gripper.acquire_surface_gripper_interface()

# Create the Surface Gripper Prim
# Once it is created it can be saved and this doesn't need to be redone
robot_schema.CreateSurfaceGripper(stage, gripper_prim_path)
gripper_prim = stage.GetPrimAtPath(gripper_prim_path)
attachment_points_rel = gripper_prim.GetRelationship(robot_schema.Relations.ATTACHMENT_POINTS.name)

# Select the joints to the gripper
# The joints should be D6 joints defined in the usd file.
# All joint attributes can be defined as desired, except for:
# Joint Should be enabled
# Joint Type should be D6
# All Joint Parents should be the same Rigid body
# Exclude from Articulation must be checked
# No Break force/Torque should be set
# Joint drives can be used to derive the desired joint bounce/stretch behavior
# Enable/Disable the joint DoFs and limits as desired.

gripper_joints = [p.GetPath() for p in stage.GetPrimAtPath("/World/Surface_Gripper_Joints").GetChildren()]
attachment_points_rel.SetTargets(gripper_joints)

# Define the distance the joint can grasp, and at what distance from the origin of the joints it will settle
gripper_prim.GetAttribute(robot_schema.Attributes.MAX_GRIP_DISTANCE.name).Set(0.011)
# Define the Override Break limits
gripper_prim.GetAttribute(robot_schema.Attributes.COAXIAL_FORCE_LIMIT.name).Set(0.005)
gripper_prim.GetAttribute(robot_schema.Attributes.SHEAR_FORCE_LIMIT.name).Set(5)

# How long the gripper will try to close if it is open
gripper_prim.GetAttribute(robot_schema.Attributes.RETRY_INTERVAL.name).Set(1.0)
```

### Get Gripper State

The Surface Gripper is updated on every simulation step, and the state can be retrieved at any time through the interface:

```python
status = gripper_interface.get_gripper_status(gripper_prim_path)
print(status)  # Open, Closed, or Closing
```

### Controlling the Gripper

The Gripper State is controlled through the `open` and `close` methods of the interface. Alternatively, there’s also the `set_gripper_action` method, which receives a numeric value between -1 and 1, where `< -0.3` will open the gripper, `> 0.3` will close it, and anything in between will be ignored.

```python
gripper_interface.close_gripper(gripper_prim_path)

gripper_interface.open_gripper(gripper_prim_path)

gripper_interface.set_gripper_action(gripper_prim_path, 0.5)  # Closes the gripper
gripper_interface.set_gripper_action(gripper_prim_path, -0.5)  # Opens the gripper
```

### Keeping USD Scene in Sync

In order to optimize the Surface Gripper Update performance, the USD Scene update is disabled by default. When the USD writeback is disabled, the Properties panel for the Surface Gripper prim will not be updated automatically. The surface gripper status can still be retrieved through the `get_gripper_status` method of the surface gripper interface, and objects currently grasped by the gripper can be retrieved through the `get_gripped_objects` method of the surface gripper interface.

The USD writeback can be enabled by setting the `set_write_to_usd` property to `True` on the Surface Gripper interface. This is a global setting for all surface gripper instances.

## Tutorials & Examples

Activate the `Robotics Examples` content browser from **Windows** > **Examples** > **Robotics Examples**. Navigate to **Manipulation**, select the Surface Gripper Example, and click the load button in the information window on the right side of the Robotics Examples content browser. You may need to adjust the GUI to see the load button.

### Surface Gripper Example (gantry)

This example shows a surface gripper mounted to a gantry, and contains cubes that can be grasped by the gripper. This surface gripper is added by code, and also connected through the surface gripper Omniverse OmniGraph node.

To run the example:

1. Press the **Load** button. The scene should begin playing.
2. You can move the gantry with the gamepad axes, or by manually editing the gantry joint target positions.
3. Move the gantry near some cube or set of cubes, and click on the “Open/Close” button - the button label reflects the current gripper state. The gripper can also be closed by the down face button on the gamepad (e.g. X on PlayStation controllers, or A on Xbox controllers).
4. The gripper will attempt to close on the cubes, and if successful, the cubes will be grasped by the gripper.
5. Lift the gantry. The cubes remain grasped by the gripper unless forces are excessive, in which case the gripper constraint may break.

## Walkthrough

This walkthrough demonstrates how to attach a simple suction-style end effector to a UR10 robot arm, and how to use the Surface Gripper extension to control the gripper. The pick-and-stack sequence is driven by differential inverse kinematics.

### Learning Objectives

In this example, you:

- Attach a suction-style end effector built from simple primitives to a UR10.
- Configure a D6 joint with IsaacAttachmentPointAPI, limits, and drives for the Surface Gripper.
- Add a Surface Gripper prim whose **Attachment Points** reference that joint.
- Run a pick-and-stack sequence using the Surface Gripper.

### Getting Started

**Prerequisite**

- Comfortable with the stage tree and **Property** tab in Isaac Sim, or completion of [Tutorial 2: Assemble a Simple Robot](Robot_Setup.md).

### Create the Surface Gripper Geometry

1. Go to **File** > **New** to start an empty stage.
2. In the Content Browser, open **Isaac Sim** > **Robots** > **Universal Robots** > **ur10**, then drag `ur10.usd` into the viewport. Zero out the translation and rotation of the UR10 so it is centered in the stage.
3. In the Stage tree, expand `/World/ur10` and find the Xform `ee_link`. You will attach the gripper visuals and the Surface Gripper to this link so they move with the wrist.

**Add cylinder geometry under** `ee_link`

Use three **Cylinder** prims (**Create** > **Shape** > **Cylinder**). For each cylinder, parent it under `ee_link`, rename them and set **Translate**, **Orient** (degrees), and **Scale** in the **Property** tab according to the table below.

| Prim name | Translate | Orient (degrees) | Scale (X, Y, Z) |
| --- | --- | --- | --- |
| `base` | `(0.05, 0, 0)` | `(0, 90, 0)` | `(0.075, 0.075, 0.1)` |
| `tube` | `(0.125, 0, 0)` | `(0, 90, 0)` | `(0.025, 0.025, 0.05)` |
| `suction_cup` | `(0.15, 0, 0)` | `(0, 90, 0)` | `(0.075, 0.075, 0.015)` |

You can add material properties to the cylinders to make them look more realistic.

**UR10 with `base`, `tube`, and `suction_cup` parented under `ee_link`.**

### Create the D6 Joint and AttachmentPointAPI

Under `ee_link` create a new Xform named `surface_gripper`. Then add a **D6** joint prim to it named `suction_joint` by clicking **Create** > **Physics** > **Joints > D6**. Configure the joint properties as shown below. Note that **Exclude from Articulation** should be checked.

**D6 joint `suction_joint` located at the tip of the gripper.**

**Joint properties for `suction_joint`.**

**Configure the D6 joint**

The D6 joint exposes six degrees of freedom that can be configured independently. To simulate suction-cup compliance, you can set linear limits along the suction direction so the cup can sag or compress under load, and rotational limits so the grasped object can bend or twist at the contact point. Higher stiffness produces a stiffer grasp and adding damping prevents oscillation. Together these let you model elastic deformation without true soft-body physics.

In this example, we add small limits of about -5 to 5 degrees for each rotation axis and 0.01 meters for the Z axis limit to allow for some compliance along the gripper’s normal axis. Additionally, add a `Z Axis Translation Drive` by clicking **+ Add > Physics > Z Axis Translation Drive**. Set the `Stiffness` to `1000` and the `Damping` to `100`. These values can be tuned for your specific application.

**AttachmentPointAPI on** `suction_joint`

**Note**

The **AttachmentPointAPI** is automatically applied to the joint when a Surface Gripper prim is created (see next section). Below is the explicit method. See [Adding Attachment Joint API](Robot_Simulation.md) for additional details.

1. Select `suction_joint`. In the **Property** tab, click **+ Add** > **Isaac** > **Robot Schema** > **Attachment Point API** to apply it.
2. Confirm the new attributes in the **Property** tab under **Attachment Point**.
3. Set **Forward Axis** in the **Attachment Point** section to `Z` to align the suction direction with the gripper.

### Add the Surface Gripper Prim

The Surface Gripper prim is used to control the suction action of the gripper. You can create it in the UI or via Python. An OmniGraph node can be used to control the gripper from a graph.

**GUI**

1. Right-click `ee_link` in the **Stage Tree**, choose **Create** > **Isaac** > **Robots** > **Surface Gripper**.
2. If the new prim is not under `ee_link`, drag it so it is parented under `ee_link`.
3. Select the Surface Gripper prim. Set **Max Grip Distance** to `0.01`.
4. Set **Attachment Points** to the stage path of the D6 joint you created earlier (`suction_joint`).

You can leave **Retry Interval**, **Shear Force Limit**, and **Coaxial Force Limit** at their defaults until something needs tuning. If the grasp releases too easily or never holds, adjust those fields (see the property table under [Setting up a Surface Gripper](Robot_Simulation.md)).

**Stage hierarchy under `ee_link`: gripper cylinders, `surface_gripper` / `suction_joint`, and the Surface Gripper prim.**

**Code**

After the previous sections are complete, run the following from the **Script Editor**. It mirrors the GUI tab: it will create the prim under `ee_link`, set **Attachment Points** to `suction_joint`, and set **Max Grip Distance** to `0.01`.

```python
# Create and configure a Surface Gripper prim under ee_link (same outcome as the GUI tab).
# Run with the Isaac Sim stage loaded; paths must match your robot and suction_joint from the walkthrough.

import omni.usd
import usd.schema.isaac.robot_schema as robot_schema
from isaacsim.robot.surface_gripper import create_surface_gripper
from pxr import Sdf

stage = omni.usd.get_context().get_stage()

# Parent Xform for the tool (same as in the walkthrough when the robot lives under /World/ur10).
ee_link_path = "/World/ur10/ee_link"
# D6 joint configured earlier under surface_gripper (see walkthrough).
suction_joint_path = f"{ee_link_path}/surface_gripper/suction_joint"

# Create a SurfaceGripper prim under ee_link using the convenience function.
gripper_prim = create_surface_gripper(stage, ee_link_path)

# **Attachment Points** → suction_joint
attachment_points_rel = gripper_prim.GetRelationship(robot_schema.Relations.ATTACHMENT_POINTS.name)
attachment_points_rel.SetTargets([Sdf.Path(suction_joint_path)])

# **Max Grip Distance** = 0.01 (defaults for retry / force limits match the GUI until you tune them)
gripper_prim.GetAttribute(robot_schema.Attributes.MAX_GRIP_DISTANCE.name).Set(0.01)
```

`create_surface_gripper` is the same function the UI uses when you pick **Create** > **Isaac** > **Robots** > **Surface Gripper**; it picks a free prim name such as `SurfaceGripper` or `SurfaceGripper_01`. For lower-level control, call `robot_schema.CreateSurfaceGripper` directly — see [Creating a Surface Gripper fully in code](Robot_Simulation.md).

**OmniGraph**

Ensure you’ve either completed the **GUI** or **Code** tab first. A Surface Gripper can’t be created in an OmniGraph, but it can be controlled by logic within a graph. As shown below, the **Surface Gripper** node can be used to toggle the gripper between open and closed states and entirely enable/disable the gripper.

1. Open **Window** > **Graph Editors** > **Action Graph** and choose **New Action Graph**.
2. In the graph search field, find **Surface Gripper** and add it to the graph.
3. Select the **Surface Gripper** node. In the property panel, set the **SurfaceGripper** target to the prim path you created earlier; for example `/World/ur10/ee_link/SurfaceGripper`.
4. To drive **Toggle** from the keyboard, add a **On Keyboard Input** node. As seen in the **Property** tab, **A** is the default key that can now be used to toggle the gripper when physics simulation is playing. Try this when running the stacking example below.

****Surface Gripper** node. See also [Omniverse OmniGraph Node](Robot_Simulation.md).**

### Save the customized robot

The stacking demo references your USD at `/World/robot`, so the robot must be the USD’s **Default Prim** and must live at the root of the file — not nested under a `/World` scope.

1. In the Stage tree, drag `/World/ur10` to the root so it becomes `/ur10`.
2. Right-click `/ur10` and choose **Set as Default Prim**.
3. Delete the now-empty `/World` and `/Environment` Xforms.
4. Save the stage as a USD file.

### Run the Demo

**Run with the packaged UR10**

Isaac Sim is packaged with a UR10 USD file that includes a Surface Gripper prim and the necessary joints to control the gripper. Here we demonstrate a working pick-and-stack sequence with the packaged UR10. The example picks up two cubes and stacks them using the Surface Gripper.

From the **Isaac Sim** install folder (where `python.sh` lives), run:

```bash
./python.sh standalone_examples/api/isaacsim.robot.experimental.manipulators/universal_robots/stacking.py
```

This uses the stock UR10 USD so you can confirm the script and pick-and-stack sequence before you substitute your file.

**Pick-and-stack with the **original** packaged UR10.**

**Run with your saved USD**

Pass the USD file you saved earlier to the `--usd-path` argument:

```bash
./python.sh standalone_examples/api/isaacsim.robot.experimental.manipulators/universal_robots/stacking.py --usd-path /path/to/your/ur10_custom.usd
```

Use the real path to your USD. The sample expects the Surface Gripper and joint layout from this walkthrough; if your prim paths or articulation root differ from the defaults, update the script to match.

**The same demo using the **custom** cylinder gripper and Surface Gripper setup.**

---

<!-- page: robot_simulation/grasp_editor | Grasp Editor -->

# Grasp Editor

## Learning Objectives

This tutorial explains how to use the *Grasp Editor* extension in NVIDIA Isaac Sim to hand-author and simulate grasps for a specific gripper/object pair. These grasps are stored in an *isaac_grasp* YAML file that can be imported and used with a motion generation algorithm to move the gripper into place and grasp the desired object.

## Getting Started

To get started using the *Grasp Editor* extension, you need to prepare your assets in NVIDIA Isaac Sim.

- You must have an *Articulation* capable of grasping. This can be a floating gripper, or it can be a gripper attached to an arm.
- You must have a USD version of the object you want to grasp.

For both the gripper and the object, you must be ready to identify the USD frame that should be used to represent location. This is often the frame in the center of the object mesh and at the base of the gripper.

You can download the stage used in this tutorial `here` and follow along.

After downloading, extract the archive. In your running NVIDIA Isaac Sim instance, click **File > Open** and select the `grasp_editor_tutorial.usd` file.

## What is an Isaac Grasp File?

The output of the *Grasp Editor* extension is a YAML in the *isaac_grasp* file format. A single *isaac_grasp* file stores a list of grasps for a specific gripper/object pair. The file follows a simple format:

```yaml
format: isaac_grasp
format_version: 1.0

object_frame: /World/mug
gripper_frame: /World/panda_hand

grasps:
  grasp_0:
      confidence: 1.0
      position: [-0.04346, 0.06759, 0.19895]
      orientation: {w: 0.00332, xyz: [0.98453, 0.16837, 0.04837]}
      cspace_position:
        panda_finger_joint1: 0.00943
      pregrasp_cspace_position:
        panda_finger_joint1: 0.04
```

*isaac_grasp* files do not need to originate with the *Grasp Editor* extension. The *Grasp Editor* extension is useful for both authoring *isaac_grasp* files and importing grasps that were authored elsewhere for visualization and validation.

A grasp is defined by the relative position of the gripper and object. In order for this relative position to have meaning, a representative frame must be chosen for the gripper and object positions. The *Grasp Editor* handles these frames in two distinct ways:

- On export, the USD paths of the representative frames are written to the *isaac_grasp* file under the *object_frame* and *gripper_frame* fields.
- On import, the *object_frame* and *gripper_frame* fields are ignored, because *isaac_grasp* files may be authored externally (possibly without going through USD at all).
- As a result, identifying the correct USD frames is the user’s responsibility when using the *Grasp Editor* for importing.

Each grasp in an *isaac_grasp* file has a unique name (e.g. *grasp_0*). The fields for a named grasp are:

- *confidence*: A parameter describing the quality of a grasp.
- *position*: The translation of the gripper frame relative to the object frame.
- *orientation*: The orientation of the gripper frame relative to the object frame.
- *cspace_position*: A dictionary of joint positions for every joint that is used to control the gripper. These joint positions are the state of the gripper as it is actively grasping the object.
- *pregrasp_cspace_position*: A dictionary of joint positions for every joint that is used to control the gripper. These joint positions represent the open position of the gripper.

All together, a grasp may be applied in practice by moving the gripper to the correct relative position and orientation while in the *pregrasp_cspace_position*, then closing the gripper until the joints are in *cspace_position*. If the object’s position and orientation in the world frame of reference is given by \(T_o, R_o\), with the *position* and *orientation* fields specifying relative transformation \(^oT_g, ^o\!\!R_g\) (i.e. the translation and rotation of the gripper according to the object frame of reference), the desired position of the gripper in the world frame \(T_g , R_g\) is given by:

\[\begin{split}T_g = R_o \cdot {^oT_g + T_o} \\ R_g = R_o \cdot {^o\!R_g}\end{split}\]

## Using the Grasp Editor

### Selection Frame

The *Grasp Editor* is a UI-based extension that can be used to author and import *isaac_grasp* files. In NVIDIA Isaac Sim, the *Grasp Editor* can be found in the toolbar under **Tools** > **Robotics** > **Grasp Editor**. The first step is to add an Articulation and an object to the stage. The Articulation may be an isolated gripper, or it may be a gripper attached to a robot arm. The object can be any non-Articulation that has an associated mesh.

To fill in the *Selection Frame*:

1. Select the Articulation and object of interest. The prim path for the object can be copied by right clicking on the desired prim and selecting “Copy Prim Path”.
2. Choose an export path for the *isaac_grasp* file. This should end in ‘.yaml’.

A few rules apply to the export file:

- The *Grasp Editor* may be used to author a sequence of grasps to the selected export file, but it does not support modifying an existing file.
- If an export path is supplied that already exists, the existing file will be overwritten with a new *isaac_grasp* file.

This tutorial will author grasps between the Panda hand gripper (isolated from the Franka Emika Panda robot) and a mug. When “Ready” is clicked, the *Grasp Editor* will:

- Validate each field in the panel.
- Perform all necessary conversions of the selected object prim (the mug) to make it graspable. Specifically, it applies the Rigid Body and Collision APIs from Usd Physics so that the object has a collision geometry and can be moved by external forces.

**Note**

The Grasp Editor does not revert these changes to the object asset, and so it is best not to save the USD stage unless these changes are specifically desired.

**Warning**

There is a known issue that the mug may “disappear”, this is a visual bug. You can press “STOP”, then “PLAY” again to make it reappear.

### Select Frames of Reference

In this panel, you may select the frames of reference that should be used to describe the position in space of the gripper and object. It is critical to understand this panel and to make the proper selections before moving on.

Most motion generation algorithms do not natively consume USD files. It is common for motion generation algorithms to reference a URDF file. If the Grasp Editor uses a frame that is not defined in a corresponding URDF file, an authored grasp becomes meaningless from the perspective of any such motion generation algorithms.

Similarly, the selected frame of reference for the object must correspond to the existing pipeline in which the object is being manipulated. For example, if a camera is being used to identify object pose, there is an implicit frame of reference for the object associated with that vision system. In this case, the selected frame for the object must correspond to this implicit frame of reference. If there is not already a frame in the USD that represents the correct frame of reference, a new one should be authored on the stage under the selected object path (e.g. nested under “/World/mug”).

In this tutorial, the base frames for the gripper and object are used. If the entire Franka Panda robot were being used, the correct frame of reference for the gripper would still be the *panda_hand* frame. Once “Finalize” is clicked, these frames of reference become global to the output *isaac_grasp* file and cannot be changed.

**The Grasp Editor will write the USD paths for the frames of reference to the output isaac_grasp file, but this information will not be interpretable by a motion generation algorithm that does not consume USD.**

### Joint Settings

In this menu, you must select which joints in the Articulation are active degrees of freedom (DOFs) in the gripper. The Panda hand is a two finger gripper, but one of the joints is a mimic joint. Observe in the figure below that changing the value of *panda_finger_joint1* causes *panda_finger_joint_2* to move at the same time. This means that the Panda hand gripper is effectively controlled by a single DOF.

Each active DOF in the gripper should be checked as “Part of Gripper”. This will open a new menu of joint settings that define how the grasp will be simulated and what gets written to the output *isaac_grasp* file.

- Position When Open: The position of DOF that is considered to be open. Each grasp will be simulated by moving from the open position towards the closed position.
- Position When Closed: The position of the DOF that is considered to be fully closed.
- Grasp Speed: The speed at which the DOF will move from the open position towards the closed position when simulating.
- Max Effort Magnitude: The maximum force/torque (N or N*m) that this DOF will be able to apply on the object when simulating.

At least one DOF must be marked as part of the Gripper in order to author a grasp. Only active gripper DOFs will be written to the output *isaac_grasp* file.

### Utils

The Utils menu has two useful utility functions that assist in using the Grasp Editor.

The Mask Collision button will mask collisions between the gripper and object. This may be helpful when moving the object into place in order to test a grasp. Masked collisions are unmasked when a grasp is simulated. When importing a grasp, collisions are masked automatically.

If the simulated grasp does not appear to have complete contact between the object and gripper, you can use the “Show Physics Colliders” button to visualize the collision geometry associated with your assets. It is outside of the scope of this extension to fix incorrect collider geometry, but the Grasp Editor does allow you to author grasps without simulating them. In this situation you can mask collisions and move things into place visually.

### Author a Grasp

A grasp may be authored with the aid of simulation, since moving assets by hand into what appears to be the right position is imprecise. The figure below demonstrates the simulated authoring workflow:

1. Move the object into roughly the right position to be grasped.
2. Click the “Simulate” button to close the gripper according to its joint settings. In the figure, this causes the lip of the mug to be pushed into the exact center of the gripper fingers and leaves the gripper fingers in the exact position of contact with the object.
3. Once the simulation is complete, the export panel will populate, and the grasp may be written to file.

Letting the simulation settle the contact in this way gives a high degree of confidence to the grasp that is written to the output file.

There may be reasons that the grasp simulation does not support your use-case such as:

- The physics colliders for your assets are not accurate.
- The mechanics for opening and closing the gripper are more complicated than is represented in the Grasp Editor.

In either case, the best way to make use of the *Grasp Editor* is to move things into place through external means and export the grasp without simulating by clicking the “Skip Sim” button. For example, some real robot grippers have heavily coupled degrees of freedom with somewhat complicated mechanics. For such a gripper, you would want to replicate the exact movement programmatically and send joint commands to the USD asset accordingly. In this case, you could turn on collisions and use an external script or OmniGraph node to drive your gripper into a grasping position, then use the export function of the *Grasp Editor* to export the current state of grasp on the USD stage to your *isaac_grasp* file.

#### Adding External Forces and Torques

An extra feature of the *Grasp Editor* is that you can apply external forces and torques as part of the grasp simulation. This may help to discern which grasps have the best force closure over the object. The amount of force and torque applied may be selected in the “Add External Rigid Body Forces” panel. A single scalar value may be chosen for force and for torque. A non-zero value \(v\) for force will cause a force of \(\pm v\) N along each axis, centered at the base frame of the rigid body. Likewise for torque, a value \(v\) will cause a torque of \(\pm v\) N*m to be applied about each axis, centered at the base frame of the rigid body.

The figure below demonstrates closing the grasp and then applying forces of *3* N. This test fails when the mug flies away under a force of \([3, 0, 0]\). A smaller force value of *0.5* N is then chosen, and the mug moves under the force, but the grasp is maintained.

### Exporting Grasps

The export frame becomes available once a grasp has been fully simulated, or the option to simulate has been declined. On clicking “Export”, the current state of the stage is used to fill in the relevant fields of the *isaac_grasp* file.

- The *confidence* field takes on the value of the “Confidence” field in the Export panel.
- The *position* and *orientation* fields for the grasp are determined by finding the relative position of the gripper in the object’s frame of reference. This uses the frames defined in [Select Frames of Reference](Robot_Simulation.md).
- The *cspace_position* field is determined based on the current positions of the DOFs that have been marked as part of the gripper.
- The *pregrasp_cspace_position* field is taken from the “Position When Open” field of Joint Settings for each DOF that has been marked as part of the gripper.

At this stage, multiple grasps may be authored in a row and sequentially exported to the same *isaac_grasp* file.

### Importing Grasps

Apart from authoring grasps, the *Grasp Editor* may be used to validate grasps that were authored elsewhere. This can be done in the Import panel by selecting an *isaac_grasp* file and clicking Import. This tutorial uses the same file that is used for export, but this does not need to be the case.

In the figure below, multiple grasps have been authored and written to file using the *Grasp Editor*. These grasps are imported, and can now be quickly visualized and simulated in sequence.

## Using Authored Grasps in Isaac Sim

The *Grasp Editor* is primarily a UI-based extension, but it offers some utility for importing and using authored grasps within NVIDIA Isaac Sim through a Python API.

This section presents the following stage with the goal of determining where the robot should go to execute one of the authored grasps.

The following function snippet imports a grasp file demonstrated in [Importing Grasps](Robot_Simulation.md) and determines where the *panda_hand* frame should be in order to duplicate *grasp_1*. To try this function, copy it into the [Script Editor](Development_Tools.md), and pass the *import_file_path=”path/to/your/isaac_grasp.yaml”* argument to the function.

```python
import isaacsim.core.experimental.utils.xform as xform_utils
from isaacsim.robot_setup.grasp_editor import GraspSpec, import_grasps_from_file


def compute_gripper_pose_for_grasp(
    import_file_path: str,
    mug_reference_frame: str = "/World/mug",
    grasp_name: str = "grasp_1",
) -> tuple:
    """Compute and print the gripper pose target needed to execute a named grasp.

    Args:
        import_file_path: Path to an ``isaac_grasp`` YAML file to import.
        mug_reference_frame: USD prim path of the rigid body whose pose anchors the grasp.
        grasp_name: Name of the grasp inside the file to compute targets for.

    Returns:
        Tuple of ``(gripper_trans_target, gripper_orientation_target)``.
    """
    grasp_spec: GraspSpec = import_grasps_from_file(import_file_path)
    grasp_names = grasp_spec.get_grasp_names()

    mug_trans, mug_quat = xform_utils.get_world_pose(mug_reference_frame, device="cpu")
    mug_trans, mug_quat = mug_trans.numpy(), mug_quat.numpy()

    gripper_trans_target, gripper_orientation_target = grasp_spec.compute_gripper_pose_from_rigid_body_pose(
        grasp_name, mug_trans, mug_quat
    )

    print("Grasp Names:", grasp_names)
    print("Gripper Translation Target:", gripper_trans_target)
    print("Gripper Orientation Target:", gripper_orientation_target)

    return gripper_trans_target, gripper_orientation_target
```

```console
Grasp Names: ['grasp_0', 'grasp_1', 'grasp_2']
Gripper Translation Target: [ 0.41496072 -0.03612298  0.27738899]
Gripper Orientation Target: [-0.1690746   0.63886658  0.12752551  0.73959483]
```

The result of the code snippet shows the name of each grasp in the *isaac_grasp* file, and the translation and orientation targets that should be set for the *panda_hand* frame in the full Franka robot. Note that the code snippet uses the frame of reference for the mug that was selected in the *Grasp Editor*. It is outside of the scope of this tutorial to use a motion generation algorithm to achieve this grasp.

Check out the *GraspSpec* class in our [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/extensions/isaacsim.robot_setup.grasp_editor/docs/index.html) to see the complete set of functionality.

---

<!-- page: robot_simulation/ext_isaacsim_robot_policy_example | Reinforcement Learning Policies Examples in Isaac Sim -->

# Reinforcement Learning Policies Examples in Isaac Sim

## About

The isaac_sim_policy_example Extension is a framework and has a set of helper functions to deploy Isaac Lab Reinforcement Learning Policies in Isaac Sim. For details for training and building the policy in Isaac Sim, visit [deploying policy in Isaac Sim](Isaac_Lab.md).

This Extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.robot.policy.example`. To run examples below activate **Windows** > **Examples** > **Robotics Examples** which will open the `Robotics Examples` tab.

### Unitree H1 Humanoid Example

1. The Unitree H1 humanoid example can be accessed by creating a empty stage.
2. Open the example menu using **Robotics Examples** > **POLICY** > **Humanoid**.
3. (Optional) Use the **Physics Engine** menu in the viewport to switch between PhysX and Newton before loading. The example automatically selects the matching policy for the active engine.
4. Press **LOAD** to open the scene.

This example uses an H1 Flat Terrain Policy trained in Isaac Lab to control the humanoid’s locomotion. Both PhysX and Newton policies are provided so you can compare locomotion behavior across physics engines.

Controls:

- Forward: UP ARROW / NUM 8
- Turn Left: LEFT ARROW / NUM 4
- Turn Right: RIGHT ARROW / NUM 6

### Boston Dynamics Spot Quadruped Example

1. The Boston Dynamics Spot quadruped example can be accessed by creating a empty stage.
2. Open the example menu using **Robotics Examples** > **POLICY** > **Quadruped**.
3. (Optional) Use the **Physics Engine** menu in the viewport to switch between PhysX and Newton before loading. The example automatically selects the matching policy for the active engine.
4. Press **LOAD** to open the scene.

This example uses a Spot Flat Terrain Policy trained in Isaac Lab to control the quadruped’s locomotion. Both PhysX and Newton policies are provided so you can compare locomotion behavior across physics engines.

Controls:

- Forward: UP ARROW / NUM 8
- Backward: BACK ARROW / NUM 2
- Move Left: LEFT ARROW / NUM 4
- Move Right: RIGHT ARROW / NUM 6
- Turn Left: N / NUM 7
- Turn Right: M / NUM 9

### Unitree Go2 Quadruped Example

1. The Unitree Go2 quadruped example can be accessed by creating a empty stage.
2. Open the example menu using **Robotics Examples** > **POLICY** > **Go2**.
3. (Optional) Use the **Physics Engine** menu in the viewport to switch between PhysX and Newton before loading. The example automatically selects the matching policy for the active engine.
4. Press **LOAD** to open the scene.

This example uses a Go2 Flat Terrain Policy trained in Isaac Lab to control the quadruped’s locomotion. Both PhysX and Newton policies are provided so you can compare locomotion behavior across physics engines.

Controls:

- Forward: UP ARROW / NUM 8
- Backward: BACK ARROW / NUM 2
- Move Left: LEFT ARROW / NUM 4
- Move Right: RIGHT ARROW / NUM 6
- Turn Left: N / NUM 7
- Turn Right: M / NUM 9

### Franka Panda Open Drawer Example

1. The Franka Panda Open Drawer example can be accessed by creating a empty stage.
2. Open the example menu using **Robotics Examples** > **POLICY** > **Franka**.
3. Press **LOAD** to open the scene.

This example uses the Franka Open Drawer Policy trained in Isaac Lab to control the robot’s arm. The robot will open the drawer, hold it open until the would reset.

## Policies Files

The policies used in the examples are trained in Isaac Lab and are available here:

|  |  |  |
| --- | --- | --- |
| Name | Policy | Parameters |
| H1 Flat Terrain Policy (PhysX) | [H1 Flat Terrain Policy (PhysX)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/h1/physx_policy.pt) | [H1 Flat Terrain Policy (PhysX) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/h1/physx_env.yaml) |
| H1 Flat Terrain Policy (Newton) | [H1 Flat Terrain Policy (Newton)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/h1/newton_policy.pt) | [H1 Flat Terrain Policy (Newton) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/h1/newton_env.yaml) |
| Spot Flat Terrain Policy (PhysX) | [Spot Flat Terrain Policy (PhysX)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/Spot_Policies/spot_policy.pt) | [Spot Flat Terrain Policy (PhysX) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/Spot_Policies/spot_env.yaml) [Spot Flat Terrain Policy Network Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/Spot_Policies/agent.yaml) |
| Spot Flat Terrain Policy (Newton) | [Spot Flat Terrain Policy (Newton)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/Spot_Policies/newton_policy.pt) | [Spot Flat Terrain Policy (Newton) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/Spot_Policies/newton_env.yaml) |
| ANYmal C Flat Terrain Policy | [ANYmal C Flat Terrain Policy](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/Anymal_Policies/anymal_policy.pt) [ANYmal C Actuator Network](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/ActuatorNets/ANYbotics/anydrive_3_lstm_jit.pt) | [ANYmal C Flat Terrain Policy Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/Anymal_Policies/anymal_env.yaml) [ANYmal C Flat Terrain Policy Network Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/Anymal_Policies/agent.yaml) |
| Franka Panda Open Drawer Policy | [Franka Panda Open Drawer Policy](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/Franka_Policies/Open_Drawer_Policy/policy.pt) | [Franka Panda Open Drawer Policy Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/Franka_Policies/Open_Drawer_Policy/env.yaml) |
| Go2 Flat Terrain Policy (PhysX) | [Go2 Flat Terrain Policy (PhysX)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/go2/physx_policy.pt) | [Go2 Flat Terrain Policy (PhysX) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/go2/physx_env.yaml) |
| Go2 Flat Terrain Policy (Newton) | [Go2 Flat Terrain Policy (Newton)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/go2/newton_policy.pt) | [Go2 Flat Terrain Policy (Newton) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/go2/newton_env.yaml) |

**Note**

The policies can also be downloaded directly from the Content Browser by right clicking the policy and selecting `Download`.

**Warning**

The example policies uses separate robots for physx and newton, depending on the physics engine selected initially. Switching the physics engine will require the robot to be respawned.

## API Documentation

See the [API documentation](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/source/extensions/isaacsim.robot.policy.examples/docs/index.html) for complete usage information.

## Standalone Examples

**h1_standalone.py**

- This standalone example demonstrates a Unitree H1 controlled by a flat terrain policy, following a set of predetermined command sequences. It may be run via the following command:

  ```bash
  ./python.sh standalone_examples/api/isaacsim.robot.policy.examples/h1_standalone.py --num-robots <number of robot> --env-url </path/to/environment>
  ```

  For example, this will spawn 5 robots on the flat grid scene below:

  ```bash
  ./python.sh standalone_examples/api/isaacsim.robot.policy.examples/h1_standalone.py --num-robots 5 --env-url /Isaac/Environments/Grid/default_environment.usd
  ```

**spot_standalone.py**

- This standalone example demonstrates a Boston Dynamics Spot controlled by a flat terrain policy, following a set of predetermined command sequences. It may be run via the following command:

  ```bash
  ./python.sh standalone_examples/api/isaacsim.robot.policy.examples/spot_standalone.py
  ```

**anymal_standalone.py**

- This standalone example demonstrates an ANYmal C robot that is controlled by a neural network policy. The rough terrain policy was trained in Isaac Lab and takes as input the state of the robot, the commanded base velocity, and the surrounding terrain and outputs joint position targets. The example may be run via the following command:

  ```bash
  ./python.sh standalone_examples/api/isaacsim.robot.policy.examples/anymal_standalone.py
  ```

Controls:

- Forward: UP ARROW / NUM 8
- Backward: BACK ARROW / NUM 2
- Move Left: LEFT ARROW / NUM 4
- Move Right: RIGHT ARROW / NUM 6
- Turn Left: N / NUM 7
- Turn Right: M / NUM 9

---

<!-- page: robot_simulation/robot_simulation_tips | Robot Simulation Tips -->

# Robot Simulation Tips

## Improve Simulation Performance

- You can speed up the simulation by reducing the number of objects in the scene, reducing the complexity of the objects in the scene, or reducing the number of simulation steps. For more information, see [Isaac Sim Performance Optimization Handbook](Isaac_Sim_Performance_Optimization_Handbook.md) for more details.
- Alternatively, you can reduce the number of sensors, or reduce the resolution of sensors in the scene. See [Isaac Sim Benchmarks](Isaac_Sim_Benchmarks.md) for more performance benchmarks.

## Simulation Time Stepping and Rendering Rate

- Adjust the physics step rate and the application’s loop / timeline rate. The physics step rate is set independently on the Physics Scene (or via `isaacsim.core.simulation_manager.SimulationManager.setup_simulation()`); lowering the application’s render rate via `isaacsim.core.rendering_manager.RenderingManager.set_dt()` does **not** automatically increase the number of physics substeps per frame. If you want more physics resolution, raise the Physics Scene’s `timeStepsPerSecond` (equivalently `SimulationManager.setup_simulation(dt=...)`); if you want fewer, lower it.
- For an end-to-end coherent rate change, call `SimulationManager.setup_simulation(dt=...)` and `RenderingManager.set_dt(...)` with the same `dt` so the three rate clocks stay aligned. See [Architecture: Timeline, Physics, and the Renderer](Sensors.md) for the relationship between the clocks.

### Alternatives to Animated USD with a Fixed Manual Step Size

The full Isaac Sim experience (`isaacsim.exp.full.kit`) enables Fixed Time Stepping by default so that `SimulationApp` and other scripted workflows step the timeline deterministically. Under Fixed Time Stepping, the timeline advances by a fixed `dt` per loop tick rather than by wall-clock time, so USD scenes that drive motion through time-sampled (`timeSample`) keyframes will appear to play back slower than real time whenever the renderer cannot sustain the target rate. The same content plays smoothly in USD Composer or in the Isaac Sim Base experience (`isaacsim.exp.base.kit`), both of which default to Variable stepping.

If you are authoring or simulating a scene where moving parts are driven by USD keyframes, prefer one of the following over leaving the content as an animated USD that relies on the default fixed manual step:

- **Drive the transforms procedurally each simulation tick.** Replace the time-sampled attributes on the moving prims with a per-step callback. The current API is `SimulationManager.register_callback(fn, event=SimulationEvent.PHYSICS_POST_STEP)` from `isaacsim.core.simulation_manager`; `add_physics_callback` on `SimulationContext` / `World` from the deprecated `isaacsim.core.api` namespace works equivalently for existing code. An OmniGraph triggered by the `OnPhysicsStep` node is the visual-scripting equivalent. Compute the pose from your own time variable — wall-clock `dt` for smooth GUI playback, simulation `dt` for determinism. This is the recommended pattern for scripted scenarios: it keeps determinism for `SimulationApp` and stays correct under any time-stepping mode.
- **Author the motion as articulated joints or rigid-body kinematics** rather than as keyframed transforms. Joint targets and kinematic bodies are advanced by the physics step, so the motion stays synchronized with simulation time regardless of render rate. This is also the right choice when other simulated objects need to interact with the moving parts.
- **Tune the loop rate to match the authored animation’s sample rate.** If you must keep the content as a keyframed USD and you are running interactively, set the main loop rate so that one fixed `dt` corresponds to one keyframe interval (for example, `--/app/runLoops/main/rateLimitFrequency=60` for a 60 FPS authored animation), and reduce scene cost (LODs, lighting, viewport resolution) until the renderer can hit that rate. While the renderer falls behind, timeline time will continue to lag wall-clock.
- **Switch the GUI to Variable stepping for review and authoring.** For animation review or content-authoring sessions where determinism is not required, launch with the flags listed in [Choppy or Slow Animation Playback (Fixed Time Stepping)](Help_FAQ.md) to opt the experience into Variable stepping. Do not use these flags for `SimulationApp` jobs that depend on a fixed per-step `dt`.

## Adjusting friction for wheeled robots

- add and adjust friction parameters to both the wheels and the ground. See [Adding Contact and Friction Parameters](Robot_Setup.md) for instructions.
- Coefficient of friction is the ratio between between the normal force and the friction force. Increasing the Coefficient of static or dynamic friciton to a higher value will increase the friction force for the same normal force. Coefficient of friction should not exceed 1.0 in most cases.
- modify the frictiion combine mode to adjust how friction is computed between two objects.

## Gripper not picking up objects

- You can increase the friction parameters on both the fingers and object. See [Adding Contact and Friction Parameters](Robot_Setup.md) for instructions.
- Use the Physics Authoring Toolbar (Tools > Physics Toolbar), especially the [Mass Distribution Tool](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/ux/source/omni.physx.supportui/docs/dev_guide/authoring_tools.html#mass-distribution-manipulator) to make sure the weight of the object and weight of the arms are reasonable.
- The gripper is not following your commands accurately, consider increase the stiffness and damping gains in the controller.

## Colliders

- Colliders should only be applied to the parts of the robot that need to interact with the environment.
- Use simple shape colliders (box, sphere, capsule, convex hull) or convex hull whenever possible for better performance.
- Only use convex decomposition colliders when necessary, such as tips of end effectors, as they are more computationally expensive. Adjust the Error Percentage, Shrink Wrap, and ofset parameters in the advanced tab for better accuracy.
- Apply collision filters to avoid unnecessary collision checks between parts of the robot that should not collide with each other, such as the rubber pads on the finger and the finger itself. Overlapping colliders can cause instability in the simulation and cause the robot to “explode”. Collision filters can be set via *Physics Collision Group*
- For dynamic collisions, use convex hull, convex decomposition, box, sphere, or SDF approximations only. Triangle mesh, and Mesh simplification only works for static objects.

## Masses

- For accurate simulation, the mass, center of mass, diagonal inertia, principal axes of the rigid body should be set using the MassAPI, and match the real world masses as closely as possible.
- If it’s not specified, the mass will be estimated based on the volume of the mesh, with dentisty set to 1000 kg/m^3 by default.

---

<!-- page: robot_simulation/robot_simulation_core_concepts | Useful Links -->

# Useful Links

Some important concepts that are useful to understand when working with robot simulation in Isaac Sim are located in the following sections:

- [Physics Simulation Fundamentals](Physics.md): Provides basic summary about rigid bodies, colliders, joints, articulation, as well as simulation timelines and steps.
- [Core API Overview](Python_Scripting_and_Tutorials.md): Provides an overview of how the core API in Isaac Sim interfaces with the physics backend.

---

<!-- page: robot_motion_experimental/index | Robot Motion (Experimental) -->

# Robot Motion (Experimental)

This section contains the new experimental motion generation API and its implementations. The [Motion Generation (Experimental)](Robot_Simulation.md) API aims to package all Isaac Sim control algorithms (wheeled robots, manipulators, humanoids) under a single framework. The [cuMotion Integration](Robot_Simulation.md) and [PINK Integration](Robot_Simulation.md) are implementations of motion generation libraries that build on this API.

## Motion Generation (Experimental)

## cuMotion Integration

## PINK Integration

---

<!-- page: motion_generation/index | Motion Generation (Experimental) -->

# Motion Generation (Experimental)

The Motion Generation API provides a unified framework for real-time motion generation in Isaac Sim. The framework includes a flexible, composable system for controlling robots, supporting both simple single-controller setups and complex multi-controller architectures. Additionally, the API provides tools for querying, configuring, and synchronizing collision objects from the USD scene to the internal world representations used by motion planning software.

This page provides a high-level overview of the components that make up the Motion Generation API. Detailed tutorials for each component are linked at the end of this page.

## What is Motion Generation?

Motion generation is the process of computing desired robot states over time. In Isaac Sim, this occurs in real-time during simulation. The Motion Generation API provides a flexible foundation for building motion generation systems, from simple single-controller setups to complex multi-controller architectures.

The API enables bidirectional integration between Isaac Sim and motion planning software:

- **Reading Simulation Data** - Efficiently extract obstacle data from the simulation for motion planning
- **Writing Motion** - Provide a uniform interface for motion planning software to express motion to the simulation

## Reading Simulation Data

The API provides tools for efficiently querying the USD scene and moving data from simulation to motion planning software. These tools enable motion planning algorithms to access collision geometries, robot information, and scene data without constraining how the planning software works internally.

Key components:

- `SceneQuery` - Searches the scene for objects matching specific criteria, useful for finding the list of prims which should be added to the planning library’s world model
- `WorldInterface` - An adapter interface that translates obstacle data from Isaac Sim format (warp arrays) into the planning library’s format
- `ObstacleStrategy` - Manages how obstacles geometries are approximated for planning, separating this representation from the approximation used in the physics engine
- `WorldBinding` - A convenience class to extract all collision environment data from USD, and then initialize/synchronize the planning library’s internal world model via `WorldInterface`

The API is designed to be highly modular, but a typical workflow is broken into :

- obstacle discovery, configuration, and initialization
- obstacle synchronization

**Configuration Workflow** - Discovering, configuring, and initializing obstacles:

**SceneQuery discovers objects in the USD scene, ObstacleStrategy configures how they should be represented, and WorldBinding initializes the planning library’s world model.**

**Obstacle Synchronization** - Updating the planning library’s world model:

**WorldBinding extracts updated transforms and properties from USD, updating the WorldInterface.**

## Writing Motion

The API provides a uniform interface for different motion generation software to express motion to the simulation.

### RobotState: Unified State Representation

All controllers work with `RobotState`, a unified representation of robot state that supports multiple control spaces:

- **Joint-space** - Control of individual joints
- **Site-space** - Control of specific points on the robot (like end effectors, or other meaningful points of reference on the robot)
- **Link-space** - Control of robot links
- **Root-space** - Control of the robot base

The `combine_robot_states()` function enables different controllers to control different parts of the robot simultaneously, supporting sophisticated control strategies.

### BaseController: The Interface

All motion generation in this API is based on the `BaseController` interface. A controller is a component that takes the current robot state and produces a desired robot state for the next time step.

Every controller implements two key methods:

- `reset()` - Initializes the controller to a safe starting state before the controller starts running
- `forward()` - Computes the next desired robot state at every time step

Controllers can be simple (such as following a trajectory) or complex (combining multiple sub-controllers). All controllers share the same interface, enabling composition and integration.

### Controller Composition

The API provides several convenient controller composition classes for building complex behaviors from simpler controllers:

- `SequentialController` - Runs controllers sequentially, passing the output of one as input to the next
- `ParallelController` - Runs multiple controllers simultaneously and combines their outputs, supporting independent control of different parts of the robot
- `ControllerContainer` - Supports runtime controller switching for seamless integration with higher-level control systems, including state machines and behavior trees

These composition classes are themselves controllers, enabling nested hierarchies for complex control architectures. Of course, these are just helper classes; it is also possible to compose controllers in any custom way that meets the `BaseController` interface.

### Trajectories and Paths

A `Trajectory` represents a continuous-time path through robot state space. The Motion Generation API provides:

- `Trajectory` - An interface for any time-indexable trajectory
- `Path` - A class for representing discrete waypoints, with built-in conversion to a minimal-time trajectory
- `TrajectoryFollower` - A `BaseController` that executes any `Trajectory`

## Putting It All Together

The Motion Generation API is designed around a simple, bidirectional workflow that connects Isaac Sim with your motion generation software:

**The API reads collision data from simulation (1), supports any motion generation algorithm (2), and provides a uniform interface to write motion commands back (3).**

## Next Steps

For detailed information on each component, see the following sections:

### Interfacing simulation data to motion generators

### Interfacing motion to the simulation

---

<!-- page: motion_generation/scene_interaction | Scene Interaction -->

# Scene Interaction

The Motion Generation API provides tools for interacting with the USD scene to support motion planning. These tools separate motion generation collision modeling from simulation collision modeling, giving you flexibility in how you represent the world.

All code examples in this section are drawn from a single, complete, runnable example file:

```bash
# Scene interaction with SceneQuery, WorldInterface, ObstacleStrategy, and WorldBinding
./python.sh standalone_examples/api/isaacsim.robot_motion.experimental.motion_generation/scene_interaction_example.py
```

## SceneQuery: Finding Objects

`SceneQuery` lets you search the USD scene for objects matching specific criteria. It’s useful for finding obstacles, robots, or other objects in your scene.

The most common use is finding collision objects in a region:

```python
def demonstrate_scene_query():
    """Demonstrate using SceneQuery to find objects in the scene."""
    # Create a scene query
    query = mg.SceneQuery()

    # Find all collision objects in a bounding box
    # This searches for prims with PhysicsCollisionAPI in the specified region
    search_origin = [0.0, 0.0, 0.0]  # Center of search region
    search_min = [-2.0, -2.0, -0.5]  # Minimum bounds (relative to origin)
    search_max = [2.0, 2.0, 1.5]  # Maximum bounds (relative to origin)

    collision_objects = query.get_prims_in_aabb(
        search_box_origin=search_origin,
        search_box_minimum=search_min,
        search_box_maximum=search_max,
        tracked_api=mg.TrackableApi.PHYSICS_COLLISION,
    )

    # You can also exclude specific prims (e.g., the robot itself)
    # In this example, we exclude the ground plane
    filtered_objects = query.get_prims_in_aabb(
        search_box_origin=search_origin,
        search_box_minimum=search_min,
        search_box_maximum=search_max,
        tracked_api=mg.TrackableApi.PHYSICS_COLLISION,
        exclude_prim_paths=["/Environment/groundCollider"],  # Exclude ground plane (and children) from results
    )

    # Find all robots in the stage (if any)
    robots = query.get_robots_in_stage()

    return filtered_objects
```

`SceneQuery` uses `TrackableApi` to filter which USD APIs to search for. Currently supported APIs include:

- `PHYSICS_COLLISION` - Objects with collision geometry
- `PHYSICS_RIGID_BODY` - Rigid body objects

You can also include or exclude specific prim paths and their children, making it easy to filter out the robot itself or focus on specific regions.

## ObstacleStrategy: Representation Management

`ObstacleStrategy` manages how USD scene objects are represented when passed to your planning library. It configures `ObstacleConfiguration` objects, which define both the representation type and safety tolerance for each obstacle.

### ObstacleConfiguration Structure

An `ObstacleConfiguration` is a structure containing two components:

- **Representation** - How the obstacle is represented in your planning library (for example, sphere, mesh, oriented bounding box)
- **Safety tolerance** - A padding distance applied around the obstacle for collision avoidance

### Valid Representations per USD Type

Each USD shape type (Sphere, Cube, Mesh) has its own set of valid representations it can use:

- **Sphere** - Can be represented as `SPHERE` or `OBB`
- **Cube** - Can be represented as `CUBE` or `OBB`
- **Mesh** - Can be represented as `MESH`, `TRIANGULATED_MESH`, or `OBB`
- **Cone, Capsule, Cylinder** - Can be represented as their native shape or `OBB`
- **Plane** - Can only be represented as `PLANE`

**Note**

Since `ObstacleRepresentation` is a `StrEnum`, you can use either the enum value (e.g., `ObstacleRepresentation.OBB`) or the string directly (e.g., `"obb"`) when creating `ObstacleConfiguration` objects.

**Note**

Additional representation types will be added in future versions of the API.

### ObstacleStrategy Management

`ObstacleStrategy` uses a three-tier priority system to determine the configuration for each obstacle. By default, each shape type is represented by its native representation with zero safety tolerance (e.g., a Mesh object maps to `MESH` representation with 0.0 safety tolerance).

**Default Configurations and Global Safety Tolerance**

The built-in defaults map each shape type to its native representation. You can adjust the safety tolerance for all these default mappings using `ObstacleStrategy.set_default_safety_tolerance()`. This convenience method affects only the default configurations and does not modify shape-level overrides or prim-level overrides.

**Shape-Level Overrides**

`ObstacleStrategy.set_default_configuration()` allows you to set a configuration override for an entire shape type (e.g., all Mesh objects). These shape-level overrides take precedence over the default configurations and any global safety tolerance setting. For example, you can configure all Mesh objects to use `OBB` representation with a specific safety tolerance, regardless of the default settings.

**Prim-Level Overrides**

`ObstacleStrategy.set_configuration_overrides()` sets configuration overrides for specific prim paths. These prim-level overrides have the highest priority and take precedence over both default configurations and shape-level overrides. This allows you to customize individual obstacles (e.g., a specific Mesh prim uses `TRIANGULATED_MESH` representation) while maintaining shape-level defaults for other objects of the same type.

When querying the configuration for a specific obstacle, `ObstacleStrategy` checks these tiers in priority order: prim-level overrides first, then shape-level overrides, and finally default configurations.

Here’s how to configure an `ObstacleStrategy`:

```python
def demonstrate_obstacle_strategy(obstacle_paths):
    """Demonstrate configuring obstacle representations with ObstacleStrategy."""
    # Create an obstacle strategy
    strategy = mg.ObstacleStrategy()

    # Set default representation for Mesh shape type to OBB with large safety tolerance
    # of 0.15 meters.
    strategy.set_default_configuration(Mesh, mg.ObstacleConfiguration("obb", 0.15))

    # Set per-object overrides for specific prims
    # Mesh2 needs more faithful representation for interaction, so use triangulated mesh
    # with smaller safety tolerance (1cm)
    overrides = {}
    mesh2_path = "/World/Mesh2"
    if mesh2_path in obstacle_paths:
        overrides[mesh2_path] = mg.ObstacleConfiguration("triangulated_mesh", 0.01)
        strategy.set_configuration_overrides(overrides)

    # Set default safety tolerance for all other shapes
    # This will be overridden for all Mesh types (which will have 15cm padding),
    # And for "/World/Mesh2" (which will have 1cm padding).
    strategy.set_default_safety_tolerance(0.05)  # 5cm padding

    return strategy
```

## WorldInterface: Connecting to Motion Planning Libraries

`WorldInterface` is an abstract interface that acts as a bridge between obstacle data and your motion planning library.

Different motion planning libraries have their own world representations. The `WorldInterface` lets you translate obstacle data (positions, orientations, shapes) into whatever format your planning library expects.

You implement `WorldInterface` by creating a class that:

- Takes obstacle data as warp arrays and data structures (not USD objects directly)
- Implements methods for adding obstacles (spheres, boxes, meshes) to your planning library
- Implements methods for updating obstacle transforms and properties

Think of `WorldInterface` as an adapter: it receives obstacle data as warp arrays and converts it into the format your specific motion planning library needs. To get obstacle data, you can use `WorldBinding`, which handles USD scene extraction and outputs warp arrays. Because both `WorldBinding` outputs and `WorldInterface` inputs are warp arrays, the system is modular; you can insert intermediate processing steps between them, such as perception algorithms, noise injection, filtering, or any other data transformation you need.

Here are examples of the three main types of methods you’ll implement:

**Adding obstacles** - Initialize objects in your planning world:

```python
    def add_spheres(self, prim_paths, radii, scales, safety_tolerances, poses, enabled_array):
        """Add spheres to your planning library using the provided data.

        Args:
            prim_paths: Prim paths (Useful as unique identifiers)
            radii: Sphere radii as warp array (shape [N, 1])
            scales: Scale factors as warp array
            safety_tolerances: Safety margins as warp array (shape [N, 1])
            poses: Tuple of (positions, orientations) as warp arrays
            enabled_array: Enabled flags as warp array (shape [N, 1])
        """
        positions, orientations = poses
        for i, path in enumerate(prim_paths):
            # Extract data from warp arrays (all are shape [N, 1])
            radius = radii.numpy()[i, 0] + safety_tolerances.numpy()[i, 0]
            position = positions.numpy()[i]
            orientation = orientations.numpy()[i]

            # Add to your planning library here!
            # e.g., self.world_model.add_sphere(path, radius, position, orientation)
            self.obstacles[path] = {
                "type": "sphere",
                "radius": radius,
                "position": position,
                "orientation": orientation,
            }
```

**Updating transforms** - Used frequently for real-time updates, or just before creating a trajectory plan:

```python
    def update_obstacle_transforms(self, prim_paths, poses):
        """Update transforms of existing obstacles in your planning library.

        Called frequently for real-time updates, or just before creating a trajectory plan.

        Args:
            prim_paths: Prim paths of obstacles to update
            poses: Tuple of (positions, orientations) as warp arrays
        """
        positions, orientations = poses

        for i, path in enumerate(prim_paths):
            if path in self.obstacles:
                # Extract positions and orientations from warp arrays
                position = positions.numpy()[i]
                orientation = orientations.numpy()[i]

                # Update transforms in your planning library
                # e.g., self.world_model.update_obstacle_pose(path, position, orientation)
                self.obstacles[path]["position"] = position
                self.obstacles[path]["orientation"] = orientation
```

**Updating properties** - Called when shape properties change:

```python
    def update_sphere_properties(self, prim_paths, radii):
        """Update sphere-specific properties for existing obstacles.

        Called when shape properties change (e.g., radius changes).

        Args:
            prim_paths: Prim paths of spheres to update
            radii: New sphere radii as warp array (shape [N, 1]), or None to skip
        """
        if radii is None:
            return

        for i, path in enumerate(prim_paths):
            if path in self.obstacles and self.obstacles[path]["type"] == "sphere":
                # Extract new radius from warp array
                new_radius = radii.numpy()[i, 0]

                # Update sphere properties in your planning library
                # e.g., self.world_model.update_sphere_radius(path, new_radius)
                self.obstacles[path]["radius"] = new_radius
```

## WorldBinding: Synchronizing the Planning Library

`WorldBinding` is a convenience class that automatically:

1. Tracks specified prims in the USD scene
2. Uses `ObstacleStrategy` to determine how they should be represented
3. Extracts obstacle data (positions, orientations, shapes) from USD
4. Calls your `WorldInterface` implementation with this data to add or update obstacles in your planning library world representation

This keeps your planning library’s world representation in sync with the simulation scene. The `WorldBinding` handles all the USD interaction, your `WorldInterface` only needs to work with the extracted data.

To use `WorldBinding` with your `WorldInterface` implementation:

```python
def demonstrate_world_binding(obstacle_paths, obstacle_strategy):
    """Demonstrate using WorldBinding to synchronize scene to planning library."""
    # Create WorldInterface adapter for your planning library
    world_interface = ExampleWorldInterface()

    # Create world binding
    binding = mg.WorldBinding(
        world_interface=world_interface,
        obstacle_strategy=obstacle_strategy,
        tracked_prims=obstacle_paths,
        tracked_collision_api=mg.TrackableApi.PHYSICS_COLLISION,
    )

    # Initialize the binding (populates your planning library's world)
    binding.initialize()

    # In your simulation loop, you would call:
    # binding.synchronize_transforms()  # Fast: updates only poses (use every frame for moving obstacles)
    # binding.synchronize_properties()  # Slower: updates shape properties (use less frequently)
    # binding.synchronize()  # Convenience: calls both methods above

    return binding, world_interface
```

The `WorldBinding` uses USDRT change tracking for efficient updates. It only updates objects properties that have actually changed.

**Note**

**Scene Validation During Initialization**

When you call `WorldBinding.initialize()`, the binding automatically performs scene validation on all tracked prims. For each tracked prim, it searches all parent prims in the hierarchy to ensure:

- No parent prims have local scaling other than [1,1,1] (identity scaling)
- No parent prims have point scaling (`xformOp:scale:unitsResolve`) other than [1,1,1] (unity scaling)

This validation prevents unexpected shearing of reference frames that can occur when non-identity scaling is applied to ancestor prims. If any invalid ancestors are found, initialization will raise an `AssertionError` with details about which prims have invalid scaling.

In general, you should avoid putting non-uniform scaling (or any scaling other than [1,1,1]) on any prim that has child prims. This restriction may be loosened in the future, but for now it ensures that local scales match world scales, which is required for correct world-space operations.

### Synchronization Methods

`WorldBinding` provides three methods for synchronizing the planning library with the USD scene:

- `WorldBinding.synchronize_transforms()` - Very fast, updates all tracked obstacle poses (positions and orientations). Use this when only transforms change, such as when rigid body obstacles are moving. This is the most efficient synchronization method.
- `WorldBinding.synchronize_properties()` - Can be slow, updates shape properties (collision enables, shape-specific attributes) using USDRT change tracking. Only objects with property changes are updated. Use this when obstacle properties (like collision enable state or shape attributes) may have changed. This method will return quickly if no properties have changed.
- `WorldBinding.synchronize()` - Convenience method that calls both `WorldBinding.synchronize_transforms()` and `WorldBinding.synchronize_properties()`. Use this when you need full synchronization and don’t need to optimize for performance.

In your simulation loop, you typically want to call `synchronize_transforms()` every frame (or frequently) for moving obstacles, and `synchronize_properties()` less frequently (or only when you know properties have changed).

## How It All Fits Together

The scene interaction components work in two separate workflows:

**Configuration Workflow** - Finding and configuring obstacle representations:

**SceneQuery discovers objects in the USD scene, ObstacleStrategy configures how they should be represented, and WorldBinding initializes the planning library’s world model.**

**Data Flow** - Extracting and translating obstacle data:

**WorldBinding extracts updated transforms and properties from USD, updating the WorldInterface.**

## Complete Workflow

Here’s the complete example showing how all the pieces fit together. Notice that the scene setup function creates a basic example scene, but emphasizes that the scene could come from anywhere:

```python
def setup_scene():
    """Create a simple example scene with obstacles.

    The scene is created from the default template which includes a ground plane, lights, etc.
    In practice, your scene could come from:
    - A USD file loaded via open_stage()
    - Procedurally generated content
    - A database or asset library
    - Any other source - the Motion Generation API doesn't care where the scene comes from
    """
    # Create a new stage from default template (includes ground plane, lights, etc.)
    stage_utils.create_new_stage(template="default stage")
    stage_utils.set_stage_units(meters_per_unit=1.0)

    # Add some example obstacles
    # These will be found by SceneQuery and synchronized via WorldBinding
    Cube("/World/Obstacle1", positions=[-1.0, 1.0, 0.6], sizes=0.4)
    Sphere("/World/Obstacle2", positions=[1.0, 0.0, 0.75], radii=0.2)

    # Apply collision APIs to obstacles so they can be found by SceneQuery
    GeomPrim(["/World/Obstacle1", "/World/Obstacle2"], apply_collision_apis=True)

    # Make obstacles rigid bodies so they fall under gravity
    RigidPrim(["/World/Obstacle1", "/World/Obstacle2"], masses=1.0)

    # Add two simple meshes
    # Mesh1: Will use default OBB representation with large safety tolerance
    # we will start with mesh with some initial orientation.
    angle = np.pi / 4
    Mesh(
        "/World/Mesh1",
        primitives="Cube",
        positions=[-1.5, -1.5, 0.5],
        scales=[0.5, 0.5, 0.1],
        # create quaternion:
        orientations=[np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0],
    )

    # Mesh2: Will be overridden to use TRIANGULATED_MESH with small safety tolerance
    # This mesh might need more faithful representation for interaction
    Mesh("/World/Mesh2", primitives="Sphere", positions=[0.0, 1.5, 0.3], scales=[0.3, 0.3, 0.3])

    # Apply collision APIs to meshes so they can be found by SceneQuery
    mesh_geom = GeomPrim(["/World/Mesh1", "/World/Mesh2"], apply_collision_apis=True)

    # Set collision approximation to convexHull - this is for physics simulation,
    # and is independent of the motion generation library representation!
    mesh_geom.set_collision_approximations(["convexHull", "convexHull"])

    # Make meshes rigid bodies so they fall under gravity
    RigidPrim(["/World/Mesh1", "/World/Mesh2"], masses=[1.0, 1.0])

    # Set camera view
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[3.0, 3.0, 2.0], target=[0.0, 0.0, 0.5])

    print("Scene setup complete")
```

The main function demonstrates the complete workflow, including the use of different synchronize methods:

```python
def main():
    """Run the complete scene interaction workflow."""
    print("=" * 60)
    print("Motion Generation API - Scene Interaction Example")
    print("=" * 60)

    # Setup scene (could come from anywhere - USD file, procedural, etc.)
    setup_scene()

    # Initialize physics
    SimulationManager.set_physics_dt(1.0 / 60.0)

    # Step 1: Find obstacles using SceneQuery
    obstacle_paths = demonstrate_scene_query()

    if len(obstacle_paths) == 0:
        print("\nNo obstacles found in scene. Exiting.")
        simulation_app.close()
        return

    # Step 2: Configure obstacle representations
    obstacle_strategy = demonstrate_obstacle_strategy(obstacle_paths)

    # Step 3: Create WorldInterface and WorldBinding
    binding, world_interface = demonstrate_world_binding(obstacle_paths, obstacle_strategy)

    # Step 4: Demonstrate updating (simulate scene changes)

    # Pick a target object to print its pose
    target_path = "/World/Mesh1"

    # Start timeline
    timeline = omni.timeline.get_timeline_interface()
    # let objects float for a few seconds:
    for _ in range(500):
        simulation_app.update()

    timeline.play()
    # Run simulation loop
    for step in range(25):  # Run for short period while falling:
        # Update the app (advances timeline, handles rendering, physics, etc.)
        simulation_app.update()

        # Update the binding: use synchronize_transforms for fast updates when only poses change
        # For full synchronization including property changes, use synchronize() instead
        # Note: synchronize_transforms() reads current world poses, which are updated by physics
        binding.synchronize_transforms()

        # Print transforms
        obstacle = world_interface.obstacles[target_path]
        position = obstacle["position"]
        orientation = obstacle["orientation"]
        print(f"  WorldBinding update - {target_path}:")
        print(f"    Position: [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}]")
        print(
            f"    Orientation (quat wxyz): [{orientation[0]:.3f}, {orientation[1]:.3f}, {orientation[2]:.3f}, {orientation[3]:.3f}]"
        )

        if step % 5 == 0:  # Periodically check for property changes (less frequent)
            binding.synchronize_properties()

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  SceneQuery found {len(obstacle_paths)} obstacles")
    print(f"  WorldInterface translated {len(world_interface.obstacles)} obstacles to planning library")
    print(f"  WorldBinding kept planning library synchronized with scene")
    print("\nComplete workflow demonstrated successfully!")

    # Stop timeline
    timeline.pause()

    # Keep window open for a moment to see results
    print("\nClosing soon...")
    for _ in range(500):
        simulation_app.update()

    simulation_app.close()
```

## Running the Example

When you run the standalone example, verify that you receive a group of objects falling in the simulation. The example demonstrates how `WorldBinding` synchronizes obstacle data from the USD scene to your planning library as the objects move.

**Objects falling under gravity.**

You should see output in the terminal showing the synchronization updates. As expected, the synchronizations show `/World/Mesh1` (the thin box) free falling, and then rotating as it hits the ground.

```text
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.484]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.473]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.459]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.443]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.424]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.402]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.377]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.350]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.320]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.287]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.252]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.500, 0.214]
  Orientation (quat wxyz): [0.924, 0.383, 0.000, 0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.486, 0.203]
  Orientation (quat wxyz): [0.936, 0.353, 0.000, -0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.472, 0.192]
  Orientation (quat wxyz): [0.948, 0.320, -0.000, -0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.458, 0.178]
  Orientation (quat wxyz): [0.959, 0.284, -0.000, -0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.443, 0.163]
  Orientation (quat wxyz): [0.970, 0.245, -0.000, -0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.429, 0.146]
  Orientation (quat wxyz): [0.979, 0.203, -0.000, -0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.415, 0.126]
  Orientation (quat wxyz): [0.988, 0.158, -0.000, -0.000]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.401, 0.104]
  Orientation (quat wxyz): [0.994, 0.109, -0.000, -0.001]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.387, 0.079]
  Orientation (quat wxyz): [0.998, 0.058, -0.000, -0.001]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.374, 0.053]
  Orientation (quat wxyz): [1.000, 0.004, -0.000, -0.001]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.373, 0.050]
  Orientation (quat wxyz): [1.000, -0.000, -0.000, -0.001]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.373, 0.050]
  Orientation (quat wxyz): [1.000, 0.000, -0.000, -0.001]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.373, 0.050]
  Orientation (quat wxyz): [1.000, -0.000, 0.000, -0.001]
WorldBinding update - /World/Mesh1:
  Position: [-1.500, -1.373, 0.050]
  Orientation (quat wxyz): [1.000, 0.000, 0.000, -0.001]
```

## Summary

The scene interaction components work together in this order:

1. `SceneQuery` - Searches the USD scene for objects matching specific criteria (for example, collision objects, robots)
2. `ObstacleStrategy` - Configures how USD objects are represented when passed to your planning library (representation type and safety tolerance)
3. `WorldInterface` - Defines the interface you implement to translate obstacle data (as warp arrays) into your planning library’s format
4. `WorldBinding` - Extracts obstacle data from USD, applies `ObstacleStrategy` configurations, and calls your `WorldInterface` implementation to keep your planning library synchronized

This separation of concerns means you can: * Use different collision representations for planning vs simulation * Update your planning library’s world efficiently * Customize obstacle representations per object * Integrate with any motion planning library by implementing `WorldInterface` * Work with pure data structures - `WorldInterface` doesn’t require direct USD interaction

## Next Steps

- Building custom controllers for specific needs
- Composing controllers for complex behaviors

For detailed API reference, see the individual class documentation.

---

<!-- page: motion_generation/mobile_robot_control_example | Controllers and the RobotState -->

# Controllers and the RobotState

This tutorial demonstrates building a complete robot controller using the Motion Generation API’s fundamental building blocks:

- `RobotState` class
- `BaseController` interface

The `BaseController` interface works for mobile robots, articulations, and combined systems such as humanoids. This tutorial creates a differential drive controller for a Jetbot, with optional composition of a low-pass filter controller for improved robustness in noisy conditions.

You’ll build a controller that:

- Converts desired robot velocities into wheel commands
- Applies filtering for smooth motion
- Runs in a real-time simulation loop

All code examples come from the complete, runnable file `mobile_robot_control_example.py`:

```bash
# Mobile robot controller with differential drive and optional filtering
./python.sh standalone_examples/api/isaacsim.robot_motion.experimental.motion_generation/mobile_robot_control_example.py
```

**Note**

You can run this example with the arguments `--noise` and `--filter` to see how the Jetbot performs with different combinations of noise and filtering enabled. For example, try running with neither argument to see performance under ideal conditions and no filtering. Try `--noise` to see the adverse effects on the controller performance under noisy input conditions. Finally, try `--filter --noise` to see the controller’s robustness under noisy input conditions with filtering enabled:

```bash
# Run with noise and filtering enabled
./python.sh standalone_examples/api/isaacsim.robot_motion.experimental.motion_generation/mobile_robot_control_example.py --noise --filter
```

## Understanding Control Spaces

Before building controllers with the `BaseController` interface, you must understand `RobotState` and **control spaces**. Control spaces are fundamental to how the Motion Generation API works, and getting them right from the start will prevent many common issues.

### What Are Control Spaces?

Control spaces represent the **full shared space** that all your controllers will use. They define the ordered list of names (joints, links, or sites) that all controllers working together must agree upon.

For example, if you’re designing a collection of 6 controllers that will all share control over nine joints, they all need to know the same ordering of those nine joints. This shared ordering is the **joint space** (`robot_joint_space`). Similarly, if multiple controllers will control links or sites, they must share the same **link space** (`robot_link_space`) or **site space** (`robot_site_space`).

When you create any part of a `RobotState` (joints, links, or sites), you must **declare the space** that those components exist in. The space you provide must match across all controllers that will work together.

### The Ideal Workflow

The recommended workflow is to **define your spaces first**, before creating any controllers:

1. **Define your joint space**: Create an ordered list of all joint names that any controller might control
2. **Define your link space**: Create an ordered list of all link names whose poses you want to control
3. **Define your site space**: Create an ordered list of all site names (end effectors, tool frames) whose poses you want to control

Then, when you create all your controllers, use these same space definitions. This ensures all controllers share the same understanding of the robot’s structure and prevents errors when combining states from different controllers.

Control spaces are often obtained from your robot representation (for example, `Articulation.dof_names` for joint space). However, controllers don’t depend on these sources; they work with any ordered list of names, making them flexible and usable with any robot definition.

### RobotState Structure

`RobotState` is a unified representation that supports controlling different parts of the robot in different ways. A `RobotState` can contain:

- `joints` - Joint positions, velocities, and efforts (joint-space control)
- `sites` - Poses and twists of specific points on the robot (site-space control)
- `links` - Poses and twists of robot links (link-space control)
- `root` - Pose and twist of the robot root (root-space control)

Each of these fields are optional; a controller can specify only the parts of the state it wants to control.

### Creating RobotStates with Control Spaces

You typically create RobotState objects using the component state classes:

- `JointState.from_name()` - For joint-space control (requires `robot_joint_space`)
- `SpatialState.from_name()` - For link-space or site-space control (requires `robot_link_space` or `robot_site_space`)
- `RootState` - For root-space control (no control space required, as there’s only one root)

When creating state components, you provide the full control space (the ordered list of all names) and specify which parts you want to control. This allows you to create partial states; you can control only specific joints, links, or sites, and only the properties you need. For example, with joints you might control some through position and others through velocity. To skip a control mode entirely, pass `None`.

## Combining RobotStates

The `combine_robot_states()` function lets you merge two `RobotState` objects together. This enables different controllers to control different parts of the robot simultaneously.

For example, one controller might control the robot’s arm joints while another controls the gripper, and a third controls the base position. The combine function will return `None` if the states cannot be combined. This only happens in two cases:

- Two `RobotState` objects try to define the same property of the same joint or frame (that is, both try to define the velocity of the same joint, or orientation of the same site).
- The defined control spaces don’t match (for example, defined and mismatching `robot_joint_space` definitions, defined and mismatching `robot_link_space` definitions, defined and mismatching `robot_site_space` definitions).

Defining your spaces first is critical. If controllers use different space definitions, their states cannot be combined.

## The Controller Interface

Next, you need to understand the `BaseController` interface. Controllers are central to the Motion Generation API. They compute desired robot states based on the current state and optional setpoints.

Every controller in the Motion Generation API implements the `BaseController` interface, which defines two essential methods:

- `reset()` - Initializes the controller to a safe starting state. Called one time, immediately before the controller starts running.

- `forward()` - Computes the desired robot state for the next time step. Called every time step with:

  - the current clock time
  - the current estimated `RobotState`, and
  - an optional setpoint `RobotState` (the goal).

The `forward()` method returns a `RobotState` representing the next desired state, or `None` if it cannot produce a valid output.

## Controller Composition

The API provides several convenient classes to compose controllers together in common patterns:

### Parallel Controllers

`ParallelController` runs multiple controllers simultaneously and combines their outputs. This is perfect when you want different controllers to control different parts of the robot. The `ParallelController` automatically merges the outputs. If the controllers don’t try to control the same joints or frames, their states are combined seamlessly.

### Sequential Controllers

`SequentialController` runs multiple controllers in sequence. The output of one controller becomes the setpoint for the next. This is useful for filtering or processing controller outputs. For example, you might have a filter which smooths noisy input data, followed by a PID-like controller which drives the robot to the filtered input.

### Controller Containers

`ControllerContainer` allows you to switch between different controllers at runtime. This is useful for integrating with higher-level control systems such as state machines or behavior trees. By packaging multiple controllers into a single container, you can create complex behaviors for manipulation tasks, or other tasks that require many phases. The container automatically calls `reset()` on the new controller when switching.

## Nesting Controllers

Because all composition classes are themselves controllers, you can nest them to build complex control hierarchies. For example, you might have a `ParallelController` containing a `SequentialController` and another controller, all wrapped in a `ControllerContainer` for runtime switching.

## Building Our Mobile Robot Controller

With the core concepts of control spaces, `RobotState`, and the `BaseController` interface, you can start building your mobile robot controller. Starting with the core differential drive controller, add filtering, and put it all together in a complete control loop.

### Defining the Control Space

Following the ideal workflow, define your control space. For this mobile robot controller, you need to control the robot’s joints (the wheel joints). Get the joint space from the robot articulation (for example, `robot.dof_names`). This `robot_joint_space` defines the ordered list of all joints in your robot. All the controllers you create will use this same space definition, ensuring that they can work together and that their states can be combined.

To use this space when creating `RobotState` objects, you must create `RobotState` objects in two key places:

- When reading the current state from the robot (joint-space)
- When setting desired velocities for our robot (root-space)

To read the current robot state and create a `RobotState`:

```python
def get_estimated_state_from_robot(robot: Articulation, robot_joint_space: list[str]) -> mg.RobotState:
    """Get the current estimated state of the robot.

    Args:
        robot: The robot articulation
        robot_joint_space: The full joint space of the robot

    Returns:
        RobotState representing the current robot state
    """
    # Get current joint positions, velocities, and efforts
    return mg.RobotState(
        joints=mg.JointState.from_name(
            robot_joint_space=robot_joint_space,
            positions=(robot_joint_space, robot.get_dof_positions()),
            velocities=(robot_joint_space, robot.get_dof_velocities()),
            efforts=(robot_joint_space, robot.get_dof_efforts()),
        )
    )
```

Notice that the full `robot_joint_space` and all joints with their positions, velocities, and efforts are specified. This creates a complete joint state that matches the robot’s current configuration.

To create a `RobotState`, that has the desired root state that is used to set the desired velocities for your mobile robot:

```python
            setpoint_state = mg.RobotState(
                root=mg.RootState(
                    linear_velocity=wp.array([v_linear_command, 0.0, 0.0]),  # Forward velocity
                    angular_velocity=wp.array([0.0, 0.0, v_angular_command]),  # Yaw rate
                )
            )
```

This creates a `RobotState` with a desired root state (linear and angular velocities) and leaves the joints undefined.

### Step 1: The Differential Drive Controller

Your mobile robot uses a differential drive system, with two wheels that can be controlled independently. The first controller will convert the desired robot velocities (how fast we want the robot to move forward and turn) into individual wheel velocities. This is the core of your mobile robot controller.

#### Initialization: Parameterizing the Controller

To parameterize the controller based on the geometry of our particular robot, the differential drive controller needs to know the wheel radius, the distance between wheels (wheel base), and optionally some speed limits. You also need to specify which joints control the left and right wheels:

```python
    def __init__(
        self,
        robot_joint_space: list[str],
        wheel_radius: float,
        wheel_base: float,
    ):
        """Initialize the differential drive controller.

        Args:
            robot_joint_space: The full joint space of the robot
            wheel_radius: Radius of left and right wheels in meters
            wheel_base: Distance between left and right wheels in meters
        """
        self.robot_joint_space = robot_joint_space
        self.wheel_radius = wheel_radius
        self.wheel_base = wheel_base
        self.controlled_joints = ["left_wheel_joint", "right_wheel_joint"]
```

#### The `reset()` Method: Initializing the Controller

The `DifferentialDriveController` is stateless, so we don’t actually need to do anything here. The `reset()` method returns `True`:

```python
    def reset(
        self, estimated_state: mg.RobotState, setpoint_state: Optional[mg.RobotState], t: float, **kwargs
    ) -> bool:
        """Initialize the controller.

        The DifferentialDriveController is stateless, so we don't need to do anything here.
        """
        return True
```

#### The `forward()` Method: Computing Wheel Velocities

The `forward()` method is where the controller does its work. To verify the inputs:

- if there is no root state, it returns `None`
- if the input joint state doesn’t use the same `robot_joint_space` as the controller, it returns `None`.
- Otherwise, the wheel speeds are computed using differential drive kinematics and it returns the desired `RobotState`:

```python
    def forward(
        self, estimated_state: mg.RobotState, setpoint_state: Optional[mg.RobotState], t: float, **kwargs
    ) -> Optional[mg.RobotState]:
        """Compute desired wheel angular velocities from root velocity setpoint.

        Converts desired root linear and angular velocities to wheel angular velocities
        using differential drive kinematics:
            ω_R = (1/(2r)) * (2V + ωb)
            ω_L = (1/(2r)) * (2V - ωb)

        where ω is angular velocity (yaw rate), V is linear velocity, r is wheel radius,
        and b is wheel base.
        """
        # First, verify that the correct inputs are there
        # We need a setpoint root state. If there is no root state, we return None.
        if setpoint_state is None or setpoint_state.root is None:
            return None

        # If the input joint state doesn't use the same robot_joint_space, we return None.
        if estimated_state.joints is None or estimated_state.joints.robot_joint_space != self.robot_joint_space:
            return None

        root_state = setpoint_state.root

        # Get desired linear and angular velocities
        # Default to zero if not provided
        if root_state.linear_velocity is not None:
            v_linear = root_state.linear_velocity.numpy()[0]  # Forward velocity (x-axis)
        else:
            v_linear = 0.0

        if root_state.angular_velocity is not None:
            v_angular = root_state.angular_velocity.numpy()[2]  # Yaw rate (z-axis)
        else:
            v_angular = 0.0

        # Convert root velocities to wheel angular velocities using differential drive kinematics
        # ω_R = (1/(2r)) * (2V + ωb)
        # ω_L = (1/(2r)) * (2V - ωb)
        inv_denominator = 1.0 / (2.0 * self.wheel_radius)
        omega_left = ((2.0 * v_linear) - (v_angular * self.wheel_base)) * inv_denominator
        omega_right = ((2.0 * v_linear) + (v_angular * self.wheel_base)) * inv_denominator

        # Output velocity commands for both wheels
        return mg.RobotState(
            joints=mg.JointState.from_name(
                robot_joint_space=self.robot_joint_space,
                velocities=(
                    self.controlled_joints,
                    wp.array([omega_left, omega_right]),
                ),
            )
        )
```

The controller uses differential drive kinematics to convert root velocities to wheel velocities.

### Step 2: Adding Smoothing with a Low-Pass Filter

The differential drive controller works, but the wheel commands might be jerky if the input velocities change suddenly. To make your robot move more smoothly, add a low-pass filter controller that smooths the wheel velocity commands. This filter controller is generic and can be reused any time for joint filtering. The filter controller is not specific to differential drive controllers.

#### Initialization: Configuring the Filter

The low-pass filter controller needs to know the robot’s joint space and the filter coefficient (alpha). The alpha parameter controls how much filtering is applied. Smaller values mean more filtering (smoother but slower response):

```python
    def __init__(self, robot_joint_space: list[str], alpha: float = 0.1):
        """Initialize the low-pass filter controller.

        Args:
            robot_joint_space: The full joint space of the robot
            alpha: Low-pass filter coefficient (0 < alpha <= 1). Smaller values = more filtering.
        """
        self.robot_joint_space = robot_joint_space
        self.alpha = alpha

        # Internal state: filtered data array (shape: (3, N))
        self.filtered_data_array = None
```

#### The `reset()` Method: Initializing the Filter State

You can reset the initial filter state to be exactly the underlying joint-data array from the estimated state. This prevents jerky motions in the robot. If the filter is initialized to match the exact state of the robot, then the robot will smoothly transition into following the filter as soon as it starts running:

```python
    def reset(
        self, estimated_state: mg.RobotState, setpoint_state: Optional[mg.RobotState], t: float, **kwargs
    ) -> bool:
        """Initialize the controller.

        Resets the initial filter state to be exactly the underlying joint-data array from the estimated state.
        This prevents jerky motions - if the filter is initialized to match the exact state of the robot,
        then the robot will smoothly transition into following the filter as soon as it starts running.
        """
        # Validate joint spaces match
        if not self._validate_joint_spaces(estimated_state, setpoint_state):
            return False

        if estimated_state.joints is None:
            return False

        # Initialize filtered data array to match the estimated state's joint data array
        # This ensures smooth transition when the filter starts running
        self.filtered_data_array = wp.clone(estimated_state.joints.data_array)

        return True
```

#### The `forward()` Method: Applying the Filter

The `forward()` method applies the low-pass filter to the entire underlying data array of the setpoint state, filtering all joint outputs (positions, velocities, and efforts) simultaneously. If there is no setpoint state, it returns `None`:

```python
    def forward(
        self, estimated_state: mg.RobotState, setpoint_state: Optional[mg.RobotState], t: float, **kwargs
    ) -> Optional[mg.RobotState]:
        """Compute filtered joint state.

        Applies low-pass filter to the entire data array of the setpoint state.
        Filters all joint outputs (position, velocity, effort) simultaneously.
        """
        # Validate joint spaces match
        if not self._validate_joint_spaces(estimated_state, setpoint_state):
            return None

        if self.filtered_data_array is None:
            return None

        # Get input data array from setpoint
        if setpoint_state is None or setpoint_state.joints is None:
            # No setpoint, return None
            return None

        input_joint_state = setpoint_state.joints
        input_data_array = input_joint_state.data_array
        input_valid_array = input_joint_state.valid_array

        # Apply low-pass filter to entire data array: filtered = alpha * input + (1 - alpha) * filtered
        input_data_np = input_data_array.numpy()
        filtered_data_np = self.filtered_data_array.numpy()
        filtered_data_np = self.alpha * input_data_np + (1 - self.alpha) * filtered_data_np
        self.filtered_data_array = wp.from_numpy(filtered_data_np, dtype=wp.float32)

        # Output filtered joint state with same valid array as input
        return mg.RobotState(
            joints=mg.JointState(
                robot_joint_space=self.robot_joint_space,
                data_array=self.filtered_data_array,
                valid_array=input_valid_array,
            )
        )
```

The filter controller applies a low-pass filter to the entire underlying data array, smoothing all joint outputs simultaneously.

### Step 3: Composing the Controllers

Now, combine your two controllers using `SequentialController`. The differential drive controller computes the wheel velocities, and then the filter smooths them before they’re sent to the robot:

```python
def differential_drive_control(
    robot: Articulation, robot_joint_space: list[str], add_noise: bool = False, use_filter: bool = False
):
    """Example: Differential drive controller tracking root velocity.

    Args:
        robot: The robot articulation
        robot_joint_space: The full joint space of the robot
        add_noise: If True, add noise to the root velocity setpoints
        use_filter: If True, wrap the differential controller with a low-pass filter
    """
    # Create differential drive controller
    # For Jetbot, adjust these parameters as needed
    differential_controller = DifferentialDriveController(
        robot_joint_space=robot_joint_space,
        wheel_radius=0.03,  # 3 cm wheel radius
        wheel_base=0.1125,  # 11.25 cm wheel base
    )

    # Optionally wrap with low-pass filter using SequentialController
    if use_filter:
        filter_controller = LowPassFilterController(
            robot_joint_space=robot_joint_space,
            alpha=0.01,  # Low-pass filter coefficient
        )
        # SequentialController: differential controller output becomes filter input
        controller = mg.SequentialController([differential_controller, filter_controller])
    else:
        controller = differential_controller

    # Run the control loop
    run_differential_control_loop(controller, robot, robot_joint_space, add_noise=add_noise)
```

### Step 4: The Complete Control Loop

Now we have all the pieces - the differential drive controller, the filter, and they’re composed together. The final step is to put it all together in a control loop that runs in real-time.

First, this is how we will apply the desired state to the robot:

```python
def apply_desired_state_to_robot(robot: Articulation, desired_state: mg.RobotState):
    """Apply a desired RobotState to the robot.

    Args:
        robot: The robot articulation
        desired_state: The desired robot state to apply
    """
    if desired_state.joints is None:
        return

    joint_state = desired_state.joints

    # Apply positions if present
    if joint_state.positions is not None:
        robot.set_dof_position_targets(joint_state.positions, dof_indices=joint_state.position_indices)

    # Apply velocities if present
    if joint_state.velocities is not None:
        robot.set_dof_velocity_targets(joint_state.velocities, dof_indices=joint_state.velocity_indices)

    # Apply efforts if present
    if joint_state.efforts is not None:
        robot.set_dof_efforts(joint_state.efforts, dof_indices=joint_state.effort_indices)
```

And finally, here’s the complete control loop that brings everything together. We set the setpoint linear and angular velocities (`v_linear` and `v_angular`) to be constant numbers, which should make the robot follow a circular path. If the `--noise` argument is passed, we add noise to the setpoint velocities.

```python
def run_differential_control_loop(
    controller: mg.BaseController,
    robot: Articulation,
    robot_joint_space: list[str],
    add_noise: bool = False,
    duration_seconds: float = 15.0,
):
    """Run a real-time control loop with a differential drive controller.

    This function provides root velocity setpoints (with optional noise) to the controller.

    Args:
        controller: The controller to run (differential drive, optionally wrapped with filter)
        robot: The robot articulation
        robot_joint_space: The full joint space of the robot
        add_noise: If True, add noise to the root velocity setpoints
        duration_seconds: How long to run the simulation
    """
    # Start timeline
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    simulation_app.update()  # Allow physics to initialize

    # Get initial estimated state
    estimated_state = get_estimated_state_from_robot(robot, robot_joint_space)

    # Reset controller
    if not controller.reset(estimated_state, None, 0.0):
        return

    # Run simulation loop
    simulation_time = 0.0
    dt = SimulationManager.get_physics_dt()
    num_steps = int(duration_seconds / dt)

    # setpoint velocities:
    v_linear = 0.1  # m/s
    v_angular = 1.0  # rad/s

    # Noise parameters
    noise_std_linear = 0.1  # m/s
    noise_std_angular = 1.0  # rad/s
    for step in range(num_steps):
        # Update simulation
        simulation_app.update()
        simulation_time += dt

        # Get current estimated state
        estimated_state = get_estimated_state_from_robot(robot, robot_joint_space)

        if simulation_time > 2.0:

            # Add noise if requested
            v_linear_command = v_linear
            v_angular_command = v_angular
            if add_noise:
                v_linear_command += np.random.normal(0.0, noise_std_linear)
                v_angular_command += np.random.normal(0.0, noise_std_angular)

            # <start-create-robotstate-root-space-snippet>
            setpoint_state = mg.RobotState(
                root=mg.RootState(
                    linear_velocity=wp.array([v_linear_command, 0.0, 0.0]),  # Forward velocity
                    angular_velocity=wp.array([0.0, 0.0, v_angular_command]),  # Yaw rate
                )
            )
            # <end-create-robotstate-root-space-snippet>
        else:
            setpoint_state = None  # No setpoint for first 2 seconds (robot comes to stop)

        # Run controller
        desired_state = controller.forward(estimated_state, setpoint_state, simulation_time)

        # Apply desired state to robot
        if desired_state is not None:
            apply_desired_state_to_robot(robot, desired_state)

    # Stop timeline
    timeline.pause()
```

The loop:

1. Gets the current estimated state from the robot
2. Creates a root velocity setpoint (linear and angular velocities)
3. Calls the controller’s `forward()` method
4. Applies the desired state to the robot
5. Repeats every simulation step

You’ve now built a complete mobile robot controller from the ground up, using `RobotState` to represent robot states and the `BaseController` interface to compute desired commands. The controller converts high-level velocity commands into smooth wheel motions, demonstrating how the Motion Generation API’s concepts work together in practice.

## Observing the Controller Performance

When you run the standalone example, you can observe how the controller performs under different conditions. The motion becomes jerky when you add the `--noise` argument, as the noisy input affects the controller’s ability to produce smooth commands. However, when you add both `--noise` and `--filter` arguments, the motion becomes smooth again, demonstrating how the low-pass filter controller rejects the high-frequency noise.

**Running the controller with no noise and no filtering.**

**Running the controller with noise and no filtering.**

**Running the controller with noise and filtering.**

## Next Steps

See detailed examples of the `Path` and `Trajectory` interfaces and the `TrajectoryFollower` controller:

- [Trajectory Planning and Execution](Robot_Simulation.md) - Running trajectories with the Trajectory interface

---

<!-- page: motion_generation/trajectory_planning | Trajectory Planning and Execution -->

# Trajectory Planning and Execution

This tutorial demonstrates how to work with trajectories in the Motion Generation API.

By the end of this tutorial, you’ll understand:

- How the `Trajectory` interface works
- How to implement your own trajectory class
- How to convert waypoints to trajectories using `Path`
- How to execute trajectories with `TrajectoryFollower`
- The complete cycle for following trajectories

The standalone example `trajectory_example.py` demonstrates trajectory planning and execution:

```bash
# Trajectory planning and execution with TrajectoryFollower
./python.sh standalone_examples/api/isaacsim.robot_motion.experimental.motion_generation/trajectory_example.py
```

**Note**

You can run this example with the `--linear` flag to use a custom LinearTrajectory instead of the built-in minimal-time trajectory. This demonstrates that `TrajectoryFollower` has no opinion about which trajectory type it follows - it works with any object that implements the `Trajectory` interface:

```bash
# Run with custom LinearTrajectory
./python.sh standalone_examples/api/isaacsim.robot_motion.experimental.motion_generation/trajectory_example.py --linear
```

## The Trajectory Interface

A `Trajectory` represents a continuous path through robot state space that can be queried at any time. The interface is basic and you can implement any trajectory planning algorithm you want, as long as it returns an object that implements the `Trajectory` interface. The interface requires two members:

- `duration` - A read-only property that returns the total duration of the trajectory in seconds
- `get_target_state()` - A method that returns the desired `RobotState` at a given time along the trajectory

Trajectories start at time 0.0 and end after their `duration`. If you have discrete waypoints, you’ll need to implement interpolation in `get_target_state()` to return states for times between waypoints.

## Implementing a Custom Trajectory: LinearTrajectory

Implement a basic trajectory class that performs linear interpolation between waypoints in a fixed time per segment, to demonstrate how to use the `Trajectory` interface.

1. The `__init__()` method sets up the trajectory with waypoints and computes the duration:

   ```python
       def __init__(
           self,
           waypoints: np.ndarray,
           robot_joint_space: list[str],
           active_joints: list[str],
           time_per_segment: float = 1.0,
       ):
           """Initialize the linear trajectory.
   
           Args:
               waypoints: Array of shape (N, M) where N is number of waypoints and M is number of joints
               robot_joint_space: The full joint space of the robot
               active_joints: The joints controlled by this trajectory (must match waypoint columns)
               time_per_segment: Time to spend moving between each pair of waypoints (seconds)
           """
           if waypoints.ndim != 2:
               raise ValueError("Waypoints must be a 2D array")
           if len(waypoints) < 2:
               raise ValueError("Must have at least two waypoints")
           if len(active_joints) != waypoints.shape[1]:
               raise ValueError("Number of active joints must match waypoint columns")
   
           self._waypoints = waypoints
           self._robot_joint_space = robot_joint_space
           self._active_joints = active_joints
           self._time_per_segment = time_per_segment
   
           # Duration is time per segment times number of segments
           num_segments = len(waypoints) - 1
           self._duration = time_per_segment * num_segments
   ```

2. Implement the required `duration` property, which returns the pre-computed duration:

   ```python
       @property
       def duration(self) -> float:
           """Return the duration of the trajectory."""
           return self._duration
   ```

3. Implement the required `get_target_state()` method, which:
   1. finds which segment the time `time` falls into
   2. computes an interpolation factor `alpha` between 0 and 1
   3. linearly interpolates between the start and end waypoints of that segment
   4. returns the interpolated `RobotState`, or if the time is out of bounds, returns `None`

```python
    def get_target_state(self, time: float) -> Optional[mg.RobotState]:
        """Return the target robot state at the given time.

        Performs linear interpolation between waypoints.

        Args:
            time: Time along the trajectory (0.0 to duration)

        Returns:
            RobotState with joint positions, or None if time is out of bounds
        """
        if time < 0.0 or time > self._duration:
            return None

        # Find which segment we're in
        segment_idx = int(time / self._time_per_segment)
        segment_idx = min(segment_idx, len(self._waypoints) - 2)  # Clamp to last segment

        # Compute interpolation factor within the segment
        segment_time = time - (segment_idx * self._time_per_segment)
        alpha = segment_time / self._time_per_segment
        alpha = np.clip(alpha, 0.0, 1.0)  # Clamp to [0, 1]

        # Linear interpolation between waypoints
        start_waypoint = self._waypoints[segment_idx]
        end_waypoint = self._waypoints[segment_idx + 1]
        target_positions = start_waypoint + alpha * (end_waypoint - start_waypoint)

        # Return RobotState with joint positions
        return mg.RobotState(
            joints=mg.JointState.from_name(
                robot_joint_space=self._robot_joint_space,
                positions=(self._active_joints, wp.from_numpy(target_positions)),
            )
        )
```

This is a basic example, but it shows that any trajectory class that implements `duration` and `get_target_state()` can be used with the Motion Generation API.

For a real scenario, interpolate between waypoints using a minimal time, while respecting velocity and acceleration limits using the built-in `Path.to_minimal_time_joint_trajectory()` method.

## Using Path to Create Minimal-Time Trajectories

The `Path` class provides a convenient way to work with discrete joint-space waypoints. You can convert a `Path` to a minimal-time `Trajectory` using `Path.to_minimal_time_joint_trajectory()`, which takes as inputs:

- `max_velocities` - Maximum joint velocities (one per active joint)
- `max_accelerations` - Maximum joint accelerations (one per active joint)
- `robot_joint_space` - The full joint space of the robot
- `active_joints` - Which joints are controlled by this trajectory

and creates a `Trajectory` that moves through all waypoints in minimal time while respecting these constraints. The trajectory uses a trapezoidal velocity profile: accelerate to maximum velocity, cruise at that velocity, then decelerate to a stop at the next waypoint.

1. Define your waypoints:

   ```python
       # Define waypoints for the arm (7 joints)
       # These waypoints define a simple motion pattern
       waypoints = np.array(
           [
               [0.0, -1.3, 0.0, -2.87, 0.0, 2.0, 0.75],  # Default/home position
               [0.5, -0.8, 0.5, -2.0, 0.5, 1.5, 1.0],  # Waypoint 1
               [-0.5, -0.8, -0.5, -2.0, -0.5, 1.5, 0.5],  # Waypoint 2
               [0.0, -1.3, 0.0, -2.87, 0.0, 2.0, 0.75],  # Return to home
           ],
           dtype=np.float32,
       )
   ```

2. Create a Path and convert it to a minimal-time trajectory:

   ```python
           # Create Path and convert to minimal-time trajectory
           path = mg.Path(waypoints)
   
           # Joint velocity and acceleration limits for Franka Panda
           # (not real values, just for demonstration)
           max_velocities = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # rad/s
           max_accelerations = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])  # rad/s²
   
           trajectory = path.to_minimal_time_joint_trajectory(
               max_velocities=max_velocities,
               max_accelerations=max_accelerations,
               robot_joint_space=robot_joint_space,
               active_joints=arm_joints,
           )
   ```

## Following Trajectories with TrajectoryFollower

The `TrajectoryFollower` is a controller that executes any trajectory. It’s a bridge between trajectory planning and real-time control. The key insight is that `TrajectoryFollower` has **no opinion** about which trajectory type it follows. It works with any object that implements the `Trajectory` interface.

### The TrajectoryFollower Cycle

The `TrajectoryFollower` follows a specific use cycle:

1. **Set the trajectory** - Call `set_trajectory()` to provide the trajectory to follow
2. **Reset the controller** - Call `reset()` immediately before starting to set the start time
3. **Call forward each step** - In your control loop, call `forward()` to get the desired state

Here’s how to use it:

```python
    # Create TrajectoryFollower controller
    # The TrajectoryFollower has no opinion about which trajectory type it follows -
    # it works with any object that implements the Trajectory interface
    follower = mg.TrajectoryFollower()

    # Step 1: Set the trajectory
    # This sets the trajectory and clears the start time
    follower.set_trajectory(trajectory)

    # Get initial estimated state
    estimated_state = get_estimated_state_from_robot(robot, robot_joint_space)

    # Step 2: Reset the controller to set the start time
    # This MUST be called immediately before starting to follow the trajectory
    # The reset() method sets the start time to the current simulation time
    simulation_time = 0.0
    if not follower.reset(estimated_state, None, simulation_time):
        print("  ERROR: Failed to reset trajectory follower!")
        return
```

The `set_trajectory()` method sets the trajectory and clears the start time. The `reset()` method must be called immediately before starting to follow the trajectory, because it sets the start time to the current simulation time. This allows the follower to compute how far along the trajectory it should be at any given time.

## The Complete Control Loop

Here’s the complete control loop that brings everything together:

```python
    dt = SimulationManager.get_physics_dt()
    num_steps = int((trajectory.duration + 1.0) / dt)  # Run slightly longer than trajectory duration

    for step in range(300):
        # stand still for a bit.
        simulation_app.update()

    for step in range(num_steps):
        # Update simulation
        simulation_app.update()
        simulation_time += dt

        # Get current estimated state
        estimated_state = get_estimated_state_from_robot(robot, robot_joint_space)

        # Call forward() to get desired state from trajectory
        # The TrajectoryFollower queries the trajectory at the current time
        # (relative to when reset() was called)
        desired_state = follower.forward(estimated_state, None, simulation_time)

        if desired_state is None:
            # Trajectory has ended or is out of bounds
            if step % 60 == 0:  # Print once per second
                print(f"  Trajectory ended at t={simulation_time:.3f}s")
            break

        # Apply desired state to robot
        apply_desired_state_to_robot(robot, desired_state)

        # Print status periodically
        if step % 120 == 0:  # Every 2 seconds
            if desired_state.joints is not None and desired_state.joints.positions is not None:
                positions = desired_state.joints.positions.numpy().flatten()
                print(f"\n  Step {step} (t={simulation_time:.3f}s):")
                print(f"    Desired positions: {positions[:3]}... (showing first 3 joints)")

    # Stop timeline
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
```

The loop:

1. Gets the current estimated state from the robot
2. Calls `forward()` to get the desired state from the trajectory (at the current time)
3. Applies the desired state to the robot
4. Repeats every simulation step

The `TrajectoryFollower` queries the trajectory at the current time (relative to when `reset()` was called). If the trajectory has ended or the time is out of bounds, `forward()` returns `None`.

## Comparing Trajectory Types

The example supports both trajectory types through the `--linear` flag. You can compare:

- **LinearTrajectory** - Basic linear interpolation with equal time per segment. Easy to understand and implement, but doesn’t respect joint limits or optimize for time.
- **Minimal-Time Trajectory** - Optimized trajectory that respects joint velocity and acceleration limits. More complex, but produces smoother motion that respects the robot’s physical constraints.

Both work identically with `TrajectoryFollower` to demonstrate the power of the unopinionated interface design.

## Observing Trajectory Performance

When you run the standalone example, you can observe how different trajectory types affect the robot’s motion. The motion should be slightly more jerky when you add the `--linear` argument, as the linear interpolation between waypoints doesn’t respect acceleration limits.

**Running the minimal-time joint trajectory (trapezoidal velocity profile).**

**Running the linear joint trajectory (equal time per segment).**

## Summary

The trajectory system in the Motion Generation API is designed to be flexible and unopinionated:

- **Trajectory Interface** - Simple interface (`duration` + `get_target_state()`) that any trajectory can implement
- **Path Class** - Convenient way to work with discrete waypoints
- **Minimal-Time Conversion** - Built-in conversion that respects joint limits
- **TrajectoryFollower** - `TrajectoryFollower` controller that executes any trajectory type

This design means you can:

- Implement any trajectory planning algorithm (RRT, PRM, optimization-based)
- Use any representation (joint-space, task-space, hybrid)
- Use trajectories as a part of a larger controller composition

As long as your planner outputs something that meets the `Trajectory` interface, the `TrajectoryFollower` can execute it. This separation of planning and execution gives you maximum flexibility.

---

<!-- page: cumotion/index | cuMotion Integration -->

# cuMotion Integration

This page provides a high-level overview of the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration to the Isaac Sim [Motion Generation API](Robot_Simulation.md). Detailed tutorials for each component are linked at the end of this page.

## What is cuMotion?

[cuMotion](https://nvidia-isaac.github.io/cumotion/) is a high-performance, GPU-accelerated Motion Generation library for robotic manipulation. This integration provides access to [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s planning and control algorithms within Isaac Sim:

- **RMPflow**: Real-time, reactive motion policies for smooth, collision-free motions
- **Graph-Based Motion Planning**: Sampling-based algorithms (RRT variants) for global path planning
- **Trajectory Generation**: Time-optimal collision-unaware trajectory generation from waypoints or path specifications
- **Trajectory Optimization**: Collision-free and kinematically constrained global optimization-based trajectory planning (new to cuMotion, did not exist in Lula)

These algorithms make use of two main classes that manage the [cuMotion](https://nvidia-isaac.github.io/cumotion/) robot and world:

- `CumotionRobot` - encapsulates the robot description, kinematics, and configuration
- `CumotionWorldInterface` - manages obstacles and world state for collision-aware planning

The [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration follows a minimal wrapping philosophy, directly exposing [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s powerful Python API while maintaining compatibility with Isaac Sim’s Motion Generation interfaces. [cuMotion](https://nvidia-isaac.github.io/cumotion/) is descended from the Lula library, though its integration into Isaac Sim is substantially different. It is recommended to complete the full cuMotion tutorials even if you are familiar with the previous Lula integration.

## Key Architectural Principles

### Centralized World State

All world state (obstacles, robot base transforms) is managed by a single `CumotionWorldInterface` instance that is shared across all algorithms. This ensures consistency and simplifies obstacle management. The `CumotionWorldInterface` meets the `WorldInterface` defined by the Motion Generation API (see [Scene Interaction](Robot_Simulation.md)), allowing automatic scene initialization and synchronization using the Motion Generation `WorldBinding`.

### Minimal Wrapping

The integration only wraps what’s necessary for Isaac Sim compatibility. [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s native Python API is used directly for:

- Kinematics - Direct access to `cumotion.Kinematics` objects
- Path specifications - Use [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s native path specification API
- Parameter configuration - Full parameter structs are exposed for direct modification according to [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s documentation

### Coordinate Frame Conversion

The [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration provides utility functions to convert between Isaac Sim world frame coordinates and [cuMotion](https://nvidia-isaac.github.io/cumotion/) base frame coordinates. These helpers simplify working with the [cuMotion](https://nvidia-isaac.github.io/cumotion/) Python API while using Isaac Sim coordinates. The general workflow is:

- Create the world coordinate you need in Isaac Sim (full pose, translation, or rotation)
- Convert to [cuMotion](https://nvidia-isaac.github.io/cumotion/) base frame coordinates using the utility function
- Use the [cuMotion](https://nvidia-isaac.github.io/cumotion/) python API with the base frame coordinates (call kinematics functions, create path specifications, etc.)
- If needed, convert back to Isaac Sim coordinates using the utility function

## Integration with Motion Generation API

The cuMotion integration is built on top of the Isaac Sim Motion Generation API, providing:

- **WorldInterface Implementation**: `CumotionWorldInterface` implements the `WorldInterface` interface, enabling use with `WorldBinding` and `SceneQuery`
- **BaseController Implementation**: `RmpFlowController` implements the `BaseController` interface, enabling composition with other controllers
- **Trajectory Interface**: [cuMotion](https://nvidia-isaac.github.io/cumotion/) trajectories implement the `Trajectory` interface, enabling use with `TrajectoryFollower`

## Next Steps

For detailed information on each component, see the following sections:

### Tutorials

---

<!-- page: cumotion/tutorial_robot_configuration | Robot Configuration Tutorial -->

# Robot Configuration Tutorial

This tutorial covers configuring robots for use with the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration — from generating the required XRDF file to loading it into your application.

By the end of this tutorial, you’ll understand:

- How to load pre-configured or custom robot configurations using `load_cumotion_supported_robot()` and `load_cumotion_robot()`
- How to use robot configurations with [cuMotion](https://nvidia-isaac.github.io/cumotion/) components

**Prerequisites**

- Basic understanding of URDF and XRDF file formats

## Overview

An [XRDF](https://nvidia-isaac-ros.github.io/concepts/manipulation/xrdf.html) file is the main configuration file required by [cuMotion](https://nvidia-isaac.github.io/cumotion/) for a specific robot. It supplements the robot’s URDF with [cuMotion](https://nvidia-isaac.github.io/cumotion/)-specific data: collision-sphere geometries, self-collision settings, joint properties, tool frames, and modifiers.

**Active and Fixed Joints**

A key aspect of the XRDF is defining the robot’s configuration space. Joints are classified as either *active* or *fixed*. Active joints are directly controlled by [cuMotion](https://nvidia-isaac.github.io/cumotion/); fixed joints are held at a specified default position. For example, on a seven-DOF arm with an attached gripper, the arm joints are active and the gripper joints are fixed. The fixed-joint positions define the robot’s default configuration, which is used for null-space behavior in reactive control.

**Collision Spheres**

[cuMotion](https://nvidia-isaac.github.io/cumotion/) uses a set of spheres attached to each robot link for collision avoidance. These spheres must roughly cover the robot’s surface. The *cuMotion/Lula Robot Description Editor* provides tools to generate and tune this sphere set for any robot. For a full tutorial on XRDF and URDF file generation, see [Generate Robot Description Files and Collision Spheres](Robot_Setup.md).

## Robot Configuration Files

[cuMotion](https://nvidia-isaac.github.io/cumotion/) expects the following files for each robot, organized in a single directory:

```text
robot_config/
├── robot.urdf
├── robot.xrdf
├── rmp_flow.yaml                          (optional)
├── graph_based_motion_planner_config.yaml (optional)
└── meshes/
    ├── link_0.stl
    ├── link_1.stl
    └── ...
```

- `robot.urdf` — The URDF file describing the robot’s kinematic structure, joint limits, and link geometries.
- `robot.xrdf` — The XRDF file containing [cuMotion](https://nvidia-isaac.github.io/cumotion/)-specific configuration: collision-sphere geometries, active/fixed joint assignments, default joint positions, tool frames, and self-collision rules.
- `meshes/` — Directory containing the mesh files referenced by the URDF.
- `rmp_flow.yaml` (optional) — RMPflow configuration for reactive control.
- `graph_based_motion_planner_config.yaml` (optional) — Graph-based motion planner configuration.

Both the URDF and XRDF files can be generated directly from a robot USD asset using extensions provided with Isaac Sim:

- The [Isaac Sim USD to URDF Exporter](Importers_and_Exporters.md) exports a URDF file from a USD asset.
- The [Robot Description Editor](Robot_Simulation.md) (extension: `isaacsim.robot_setup.xrdf_editor`) generates the XRDF file, including collision spheres, joint properties, tool frames, and self-collision rules.

**Note**

For a complete step-by-step walkthrough generating XRDF and URDF files for a UR10e with a Robotiq 2F-140 gripper, see [Generate Robot Description Files and Collision Spheres](Robot_Setup.md).

## Loading Robot Configurations

Once you have URDF and XRDF files, load them into a `CumotionRobot` object, which encapsulates all data needed to work with [cuMotion](https://nvidia-isaac.github.io/cumotion/):

- `robot_description`: The [cuMotion](https://nvidia-isaac.github.io/cumotion/) robot description loaded from URDF/XRDF files, including default joint positions and tool frame names
- `kinematics`: The [cuMotion](https://nvidia-isaac.github.io/cumotion/) kinematics solver for forward kinematics and Jacobian computation
- `controlled_joint_names`: List of joint names controlled by [cuMotion](https://nvidia-isaac.github.io/cumotion/)
- `directory`: Path to the robot configuration directory (useful for loading related config files)

The provided functions for loading a `CumotionRobot` object are:

- `load_cumotion_supported_robot()` - Load a pre-configured robot from the extension’s robot_configurations directory.
- `load_cumotion_robot()` - Load a custom robot from a given directory.

### Loading Supported Robots

The easiest way to get started is to use a pre-configured robot that comes with the extension. Currently supported robots include:

- **franka** - Franka Emika Panda robot
- **ur10** - Universal Robots UR10 robot

```python
    import isaacsim.robot_motion.cumotion as cu_mg

    # Load a supported robot
    robot = cu_mg.load_cumotion_supported_robot("franka")
```

The function automatically locates the robot configuration directory within the extension and loads the URDF and XRDF files. If the robot name is not supported, a `FileNotFoundError` will be raised.

### Creating Custom Robot Configurations

If you have your own robot with URDF and XRDF files, load it using `load_cumotion_robot()`:

```python
    import isaacsim.robot_motion.cumotion as cu_mg

    # Generate configuration with default filenames (robot.urdf, robot.xrdf)
    robot = cu_mg.load_cumotion_robot(directory=robot_directory)
```

If your URDF or XRDF files have different names, specify them explicitly:

```python
    import isaacsim.robot_motion.cumotion as cu_mg

    robot = cu_mg.load_cumotion_robot(
        directory=absolute_path_to_robot_directory,
        urdf_filename="robot.urdf",  # if your URDF has a different name, use it.
        xrdf_filename="robot.xrdf",  # if your XRDF has a different name, use it.
    )
```

The function will raise a `FileNotFoundError` if the specified files cannot be found.

### Accessing Robot Description and Kinematics

The robot configuration provides direct access to the underlying [cuMotion](https://nvidia-isaac.github.io/cumotion/) objects:

```python
    robot = load_cumotion_supported_robot("franka")

    # Access the robot description
    robot_description = robot.robot_description

    # Get tool frame names
    tool_frames = robot_description.tool_frame_names()

    # Get number of configuration space coordinates
    num_dofs = robot_description.num_cspace_coords()

    # Access the kinematics solver
    # (See cuMotion documentation for kinematics API)
    kinematics = robot.kinematics
```

The controlled joint names are automatically extracted from the robot description and represent all joints in the configuration space:

```python
    robot = load_cumotion_supported_robot("franka")

    # Controlled joints match the configuration space coordinates
    controlled_joints = robot.controlled_joint_names

    # This is equivalent to:
    controlled_joints = [
        robot.robot_description.cspace_coord_name(i) for i in range(robot.robot_description.num_cspace_coords())
    ]
```

### Loading Configuration Files for Reactive Control and Path Planning

The `directory` attribute of the `CumotionRobot` object is useful for loading related configuration files.

For RMPflow controllers:

```python
    robot = load_cumotion_supported_robot("franka")

    # The RmpFlowController automatically resolves relative paths relative to robot.directory
    controller = RmpFlowController(
        cumotion_robot=robot,
        cumotion_world_interface=world_interface,
        robot_joint_space=robot_joint_space,
        robot_site_space=robot_site_space,
        rmp_flow_configuration_filename="rmp_flow.yaml",  # Relative to robot.directory
    )
```

Or specify an absolute path:

```python
    robot = load_cumotion_supported_robot("franka")

    # Or specify an absolute path
    controller = RmpFlowController(
        cumotion_robot=robot,
        cumotion_world_interface=world_interface,
        robot_joint_space=robot_joint_space,
        robot_site_space=robot_site_space,
        rmp_flow_configuration_filename=absolute_path_to_config,
    )
```

For graph-based motion planners:

```python
    robot = load_cumotion_supported_robot("franka")

    # Relative paths are automatically resolved relative to robot.directory
    planner = GraphBasedMotionPlanner(
        cumotion_robot=robot,
        cumotion_world_interface=world_interface,
        graph_planner_config_filename="graph_based_motion_planner_config.yaml",
    )
```

Or specify an absolute path:

```python
    robot = load_cumotion_supported_robot("franka")

    # Or specify an absolute path
    planner = GraphBasedMotionPlanner(
        cumotion_robot=robot,
        cumotion_world_interface=world_interface,
        graph_planner_config_filename=absolute_path_to_config,
    )
```

The configuration files are subsequently used by all of the integrated [cuMotion](https://nvidia-isaac.github.io/cumotion/) planners and controllers:

- `RmpFlowController`
- `GraphBasedMotionPlanner`
- `TrajectoryGenerator`
- `TrajectoryOptimizer`

See the relevant tutorials under *Next Steps* at the end of this tutorial for more information on each of the [cuMotion](https://nvidia-isaac.github.io/cumotion/) components.

## Summary

This tutorial covered:

1. **XRDF Overview**: The structure of XRDF files and the concepts of active/fixed joints and collision spheres
2. **Robot Configuration Files**: The URDF, XRDF, and optional configuration files required by [cuMotion](https://nvidia-isaac.github.io/cumotion/), and the Isaac Sim tools used to generate them from a USD asset
3. **Loading Supported Robots**: Using `load_cumotion_supported_robot()` for pre-configured robots
4. **Custom Robots**: Using `load_cumotion_robot()` for your own URDF/XRDF files
5. **Accessing Robot Data**: Using the robot description and kinematics objects directly

Robot configurations are foundational for all [cuMotion](https://nvidia-isaac.github.io/cumotion/) motion planning and control. Once you have a configuration, you can use it with any [cuMotion](https://nvidia-isaac.github.io/cumotion/) component to generate motions for your robot.

### Next Steps

- [World Interface tutorial](Robot_Simulation.md) - Setting up world state for motion planning
- [RMPflow tutorial](Robot_Simulation.md) - Using robot configurations with reactive control
- [Graph Planner tutorial](Robot_Simulation.md) - Using robot configurations with path planning
- [Trajectory Generator tutorial](Robot_Simulation.md) - Using robot configurations for trajectory generation
- [Trajectory Optimizer tutorial](Robot_Simulation.md) - Using robot configurations for trajectory optimization
- [cuMotion](https://nvidia-isaac.github.io/cumotion/) library documentation - Understanding URDF/XRDF requirements and kinematics API

---

<!-- page: cumotion/tutorial_world_interface | cuMotion World Interface Tutorial -->

# cuMotion World Interface Tutorial

This tutorial demonstrates how to use the `CumotionWorldInterface` class in the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration to manage world state, obstacles, and robot base transforms for motion planning and control.

By the end of this tutorial, you’ll understand:

- How to set up a `CumotionWorldInterface`
- How to discover obstacles using `SceneQuery`
- How to configure obstacle representations and safety tolerances
- How to synchronize world state with different update styles

**Prerequisites**

- Review the [Scene Interaction](Robot_Simulation.md) tutorial to understand `SceneQuery`, `WorldBinding`, `ObstacleStrategy`, and the `WorldInterface` interface.
- Know how to add collider presets to objects in Isaac Sim. You can add a collider preset by selecting an object in the stage tree, going to the **Property** tab, clicking the `+ Add` button, and selecting **Physics > Colliders Preset** (or **Physics > Rigid Body with Colliders Preset** for dynamic objects).

To follow along with the tutorial, run your Isaac Sim instance. Then open **Window > Extensions**, search for **cuMotion Examples** (`isaacsim.robot_motion.cumotion.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the `isaacsim.robot_motion.cumotion.examples` extension, there is a fully functional example of the `CumotionWorldInterface` being used to manage world state, discover obstacles, and synchronize world updates.

## Key Concepts

The `CumotionWorldInterface` is the bridge between Isaac Sim’s USD scene and [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s collision world. It works together with the Motion Generation API classes to provide a complete world state management:

- **WorldInterface Implementation**: `CumotionWorldInterface` implements the `WorldInterface` interface from the [Motion Generation API](Robot_Simulation.md), enabling use with `WorldBinding` and other Motion Generation API components
- **cuMotion World Management**: Manages obstacles in [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s internal world representation, providing a `world_view` for collision queries
- **Debug Visualization**: Optional visualization of collision geometries for debugging

The `CumotionWorldInterface` works with [Motion Generation API](Robot_Simulation.md) classes: * `SceneQuery` discovers objects in the USD scene * `ObstacleStrategy` configures how obstacle geometries are approximated * `WorldBinding` automatically synchronizes world state from USD to [cuMotion](https://nvidia-isaac.github.io/cumotion/) using the world interface

## Searching for Obstacles

The first step is to create a `SceneQuery` and use it to discover objects in the USD scene:

```python
    # Create scene query to discover obstacles
    scene_query = SceneQuery()

    # Find all objects in a bounding box
    objects = scene_query.get_prims_in_aabb(
        search_box_origin=[0.0, 0.0, 0.0],
        search_box_minimum=[-100.0, -100.0, -100.0],
        search_box_maximum=[100.0, 100.0, 100.0],
        tracked_api=TrackableApi.PHYSICS_COLLISION,
    )

    print("Discovered objects:", objects)
```

The `SceneQuery` searches for prims in the specified axis-aligned bounding box that have the specified collision API applied.

## Configuring Obstacle Representations

Obstacle geometries need to be approximated for collision checking. The `ObstacleStrategy` manages how different geometry types are represented:

- In the case of [cuMotion](https://nvidia-isaac.github.io/cumotion/), there are not natively supported obstacle types for the shapes `Cone` or `Cylinder`, so we use the `OBB` representation for both, which `CumotionWorldInterface` maps to the native `cumotion.CUBOID` type.
- For `Mesh` objects, we use the `OBB` representation for faster collision checking, but you can also use the `TRIANGULATED_MESH` representation for more accurate collision checking.
- The safety tolerance adds extra padding around obstacles to ensure safe clearance during planning.

**Note**

Since `ObstacleRepresentation` is a `StrEnum`, you can use either the enum value (e.g., `ObstacleRepresentation.OBB`) or the string directly (e.g., `"obb"`) when creating `ObstacleConfiguration` objects. See [Scene Interaction](Robot_Simulation.md) for details on how to configure obstacle representations.

```python
    # Set up obstacle strategy
    obstacle_strategy = ObstacleStrategy()

    # Set default safety tolerance for all obstacles
    obstacle_strategy.set_default_safety_tolerance(0.06)

    # Configure specific geometry types
    obstacle_strategy.set_default_configuration(Mesh, ObstacleConfiguration("obb", 0.01))
    obstacle_strategy.set_default_configuration(Cone, ObstacleConfiguration("obb", 0.01))
    obstacle_strategy.set_default_configuration(Cylinder, ObstacleConfiguration("obb", 0.01))
```

## Creating the World Interface and World Binding

The `WorldBinding` can be used to connect a `CumotionWorldInterface` with the USD scene. For the case of this tutorial, we use the setting `visualize_debug_prims=True`, which will:

- Create debug visualizations of the obstacles existing in the `cumotion.World`
- Those objects will be colored in red to indicate that they are enabled for collision checking (no-go region).
- Those objects will be colored in green to indicate that they are disabled for collision checking (go region).

```python
    # Create world interface with optional debug visualizations
    world_interface = CumotionWorldInterface(visualize_debug_prims=True)

    # Create world binding
    world_binding = WorldBinding(
        world_interface=world_interface,
        obstacle_strategy=obstacle_strategy,
        tracked_prims=objects,
        tracked_collision_api=TrackableApi.PHYSICS_COLLISION,
    )

    # Initialize the world binding (populates obstacles into cuMotion)
    world_binding.initialize()
```

The `WorldBinding` automatically extracts collision geometry from the tracked prims, and passes the appropriate data based on the obstacle strategy to the `CumotionWorldInterface` to be converted to [cuMotion](https://nvidia-isaac.github.io/cumotion/) obstacle representations. Note that the `CumotionWorldInterface` can also be used without (or partially without) a `WorldBinding`. For example, you may:

- Use `WorldBinding` to initially populate the scene, then manually call `CumotionWorldInterface.update_obstacle_transforms()` when transforms come from perception algorithms rather than the USD scene.
- Directly populate `CumotionWorldInterface` using Isaac Sim Core API objects (`Sphere`, `Cube`) for simple scenes.

## Synchronizing the World Binding

The world binding must be synchronized each frame to track moving obstacles and property changes. There are three synchronization methods, as covered in the [Scene Interaction](Robot_Simulation.md) tutorial.

**Synchronize Transforms Only** Updates only the transforms (positions and orientations) of obstacles:

```python
    # Update only transforms (fastest, for static obstacles with moving robot base)
    world_binding.synchronize_transforms()
```

**Synchronize Properties Only** Updates only the properties (sizes, shapes) of obstacles:

**Note**

[cuMotion](https://nvidia-isaac.github.io/cumotion/) does not support updating the properties of obstacles. Therefore, all functions of the `WorldInterface` to update shape properties are left unimplemented, and will raise a `NotImplementedError` if called. The only property which supports updating in [cuMotion](https://nvidia-isaac.github.io/cumotion/) is the collision enabled state.

```python
    # Update only properties (for obstacles that change size/shape or collision enabled state)
    # Note: cuMotion does not support updating the properties of obstacles.
    # The only property which supports updating in cuMotion is the collision enabled state.
    world_binding.synchronize_properties()
```

**Synchronize Both** Updates both transforms and properties:

```python
    # Update both transforms and properties (most complete, but not recommended for high-frequency updates)
    world_binding.synchronize()
```

In a typical update loop, you would call the `WorldBinding.synchronize_transforms()` method every frame, and the `WorldBinding.synchronize_properties()` method less frequently (or only when you know properties have changed).

**Note**

The synchronization methods described above are only used for collision objects that you are tracking. The robot base position is not automatically synchronized, and robot base pose is not generally part of the `WorldInterface` interface. The `CumotionWorldInterface` provides an additional function to update the robot base pose, which is covered in the section that follows.

## Updating Robot Base Transforms

The world interface needs to know the robot base transform to convert between world coordinates and robot base frame coordinates:

```python
    # Update world interface with robot base transform
    world_binding.get_world_interface().update_world_to_robot_root_transforms(articulation.get_world_poses())
```

This should be called whenever the robot base moves, and will update the transforms of all obstacles in the `cumotion.World` to be relative to the robot base frame.

## Exploring the Tutorial

**Note**

To experiment with this tutorial interactively, see the `scenario.py` file in the `isaacsim.robot_motion.cumotion.examples` extension at `isaacsim/robot_motion/cumotion/examples/world_interface/scenario.py`.

This tutorial provides an interactive environment for experimenting with the `CumotionWorldInterface`. Here are some ways to explore the tutorial and learn about the `CumotionWorldInterface`:

**Basic usage**: move a single obstacle around the scene and see how the world interface tracks it.

In the example video below, we simply:

- Run the example
- Move around the cube obstacle (Shift + drag)
- When the synchronization is set to `synchronize_transforms`, the USD object moves, and the internal cuMotion obstacle transform is internally updated, represented as a red OBB.
- When the synchronization is set to `synchronize_properties`, the USD object moves, but the internal cuMotion obstacle transform is not internally updated.
- When the synchronization is set to `synchronize`, the USD object moves, and the internal cuMotion obstacle transform is internally updated.

**Moving a single obstacle around the scene.**

**Adding obstacles**

In the example video below, we:

- Create a Sphere
- Add collider Rigid Body with Colliders preset to the Sphere (so it is a physics collision and a dynamic object)
- Reset the example (which re-generates the `CumotionWorldInterface` and its managed `cumotion.World`)
- The Sphere is automatically found by the `SceneQuery` and added to the *cumotion.World* through the `WorldBinding` and `CumotionWorldInterface`.

**Adding a ball obstacle to the scene.**

**Enabling and disabling obstacles**

In the example video below, we:

- Create a Capsule
- Add the collider preset to the Capsule (so it is a static physics collision object)
- Reset the example (which re-generates the `CumotionWorldInterface` and its managed `cumotion.World`)
- The Capsule is automatically found by the `SceneQuery` and added to the *cumotion.World* through the `WorldBinding` and `CumotionWorldInterface`.
- When we enable/disable collisions, we see the internal cuMotion obstacle transform is updated to reflect the enabled/disabled state (unless we are using the `synchronize_transforms` synchronization method).

**Enabling and disabling a capsule obstacle.**

**Changing obstacle representations**

To learn further, try changing some settings in the `ObstacleStrategy` and see how the `CumotionWorldInterface` and `cumotion.World` react. For example, we can add a `Mesh` obstacle and represent it as `TRIANGULATED_MESH` instead of `OBB` to see the difference in collision accuracy. For example, the following two videos show an examples of meshes being added when the default representations in the `ObstacleStrategy` are set to `OBB` and `TRIANGULATED_MESH` respectively.

**Representing a mesh as `OBB`**

**Representing a mesh as `TRIANGULATED_MESH`**

## Summary

This tutorial demonstrated:

1. **World Interface Setup**: Creating a `CumotionWorldInterface` (often using `WorldBinding` for centralized world state management)
2. **Obstacle Discovery**: Using `SceneQuery` to discover objects in the USD scene
3. **Obstacle Configuration**: Configuring obstacle representations and safety tolerances with `ObstacleStrategy`
4. **World Synchronization**: Using different update styles (transforms, properties, or both) to keep world state current
5. **Debug Visualizations**: Enabling visualizations to understand obstacle representations

The [cuMotion](https://nvidia-isaac.github.io/cumotion/) world interface provides a centralized, efficient way to manage world state for all motion planning and control algorithms.

### Next Steps

- [RMPflow tutorial](Robot_Simulation.md) - Using the world interface with reactive control
- [Graph Planner tutorial](Robot_Simulation.md) - Collision-free path planning with obstacles
- [Trajectory Generator tutorial](Robot_Simulation.md) - Smooth path execution (collision-unaware)
- [Trajectory Optimizer tutorial](Robot_Simulation.md) - Optimization-based planning with world awareness

---

<!-- page: cumotion/tutorial_rmpflow | RMPflow Tutorial -->

# RMPflow Tutorial

This tutorial demonstrates how to use the `RmpFlowController` class in the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration to generate smooth, reactive motions that reach task-space targets while avoiding dynamic obstacles.

By the end of this tutorial, you’ll understand:

- How to create and configure the `RmpFlowController`
- How to update world state for dynamic environments

**Prerequisites**

- Review the [Robot Configuration tutorial](Robot_Simulation.md) to understand how to load robot configurations.
- Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand the `BaseController` interface and `RobotState`.
- Review the [World Interface tutorial](Robot_Simulation.md) to understand how to set up `CumotionWorldInterface`.

To follow along with the tutorial, run your Isaac Sim instance. Then open **Window > Extensions**, search for **cuMotion Examples** (`isaacsim.robot_motion.cumotion.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the `isaacsim.robot_motion.cumotion.examples` extension, there is a fully functional example of RMPflow including following a target, world awareness, and obstacle avoidance.

## Key Concepts

The `RmpFlowController` implements the `BaseController` interface from the [Motion Generation API](Robot_Simulation.md), enabling reactive motion control that:

- **Reaches task-space targets**: The controller drives the robot’s end-effector to a target position and orientation
- **Avoids obstacles**: Uses the `CumotionWorldInterface` to access obstacle information for collision avoidance

## Setting Up the Controller

First, set up a `CumotionWorldInterface` as described in the [World Interface tutorial](Robot_Simulation.md). In this tutorial, we will use a `WorldBinding` to conveniently initialize the obstacles in the `CumotionWorldInterface`. Once you have a `CumotionWorldInterface`, you can create the controller:

```python
    # Get robot joint and site names
    robot_joint_space = articulation.dof_names
    robot_site_space = cumotion_robot.robot_description.tool_frame_names()
    tool_frame = robot_site_space[0]

    # Create RMPflow controller
    controller = RmpFlowController(
        cumotion_robot=cumotion_robot,
        cumotion_world_interface=world_binding.get_world_interface(),
        robot_joint_space=robot_joint_space,
        robot_site_space=robot_site_space,
        tool_frame=tool_frame,
    )
```

The controller needs:

- **Robot configuration**: A [cuMotion](https://nvidia-isaac.github.io/cumotion/) robot configuration (retrieved via `load_cumotion_supported_robot()`). See the [Robot Configuration tutorial](Robot_Simulation.md) for details on loading robot configurations.
- **World interface**: A `CumotionWorldInterface` instance
- **Joint and site spaces**: The full ordered control spaces for the robot joints and sites (see the [Motion Generation API documentation](Robot_Simulation.md) for more details)
- **Tool frame**: The name of the end-effector frame to control - at initialization, the controller will confirm that the tool frame is in the site space

If the tool frame is not provided, the controller will use the first tool frame defined in the cuMotion robot description.

## Creating RobotState Objects

The controller requires `RobotState` objects for the estimated state (current robot state) and setpoint state (target end-effector pose). For details on `RobotState` creation, see the [Motion Generation API documentation](Robot_Simulation.md).

**Estimated State** (current robot configuration):

```python
    # Get current robot state
    robot_joint_space = articulation.dof_names

    # Create estimated state (current robot state)
    estimated_state = mg.RobotState(
        joints=mg.JointState.from_name(
            robot_joint_space=robot_joint_space,
            positions=(robot_joint_space, articulation.get_dof_positions()),
            velocities=(robot_joint_space, articulation.get_dof_velocities()),
        )
    )
```

**Setpoint State** (target end-effector pose):

```python
    # Create setpoint with target end-effector pose
    tool_frame_name = cumotion_robot.robot_description.tool_frame_names()[0]
    robot_site_space = cumotion_robot.robot_description.tool_frame_names()

    # Get target pose (example: from a target object)
    target_positions, target_orientations = target_object.get_world_poses()

    setpoint_state = mg.RobotState(
        sites=mg.SpatialState.from_name(
            spatial_space=robot_site_space,
            positions=([tool_frame_name], target_positions),
            orientations=([tool_frame_name], target_orientations),
        ),
    )
```

## Resetting the Controller

Before the controller can be used, it must be reset once with the estimated state, setpoint state, and clock time. The `reset()` method:

- Clears any internal RMPflow setpoints on the tool frame
- Sets the joint-space setpoint equal to the current estimated joint pose of the robot (i.e., initial desired state is where the robot already is, which is the safest)
- Initializes the internal RMPflow algorithm

The `forward()` method **cannot** run before `reset()` is called successfully (it must return `True`).

```python
    # Reset the controller - must return True before forward can be called
    success = controller.reset(estimated_state, setpoint_state, t=t)
    if not success:
        raise RuntimeError("Controller reset failed. Check that estimated_state contains all required joint positions.")
```

## Running the Controller

The controller uses the `BaseController` interface. In each update step, you need to:

1. Get the current robot state (estimated state)
2. Create a setpoint state with the target end-effector pose
3. Call the controller’s `forward()` method
4. Apply the resulting desired state to the robot

If the setpoint state is set to `None`, then the controller continues to track the prior setpoint state.

```python
    # Get desired state from controller (t is the clock time, not a time step)
    desired_state = controller.forward(estimated_state, setpoint_state, t)

    # Apply action to articulation
    if desired_state is not None and desired_state.joints.positions is not None:
        articulation.set_dof_position_targets(
            positions=desired_state.joints.positions,
            dof_indices=desired_state.joints.position_indices,
        )
```

## Updating World State

The world binding must be updated each frame to track moving obstacles and robot base movements. This is critical for dynamic environments:

```python
    # Update robot base transform
    world_binding.get_world_interface().update_world_to_robot_root_transforms(articulation.get_world_poses())

    # Synchronize transforms (updates all obstacles and world state)
    world_binding.synchronize_transforms()
```

For more details on world state synchronization, see the [World Interface tutorial](Robot_Simulation.md).

## Accessing cuMotion Parameters

The controller provides access to the underlying [cuMotion](https://nvidia-isaac.github.io/cumotion/) RMPflow configuration for parameter modification:

```python
    # Get the underlying cuMotion config
    rmpflow_config = controller.get_rmp_flow_config()

    # Modify parameters using set_param
    rmpflow_config.set_param("cspace_target_rmp/damping_gain", 0.9)
```

For a complete list of available parameters and their usage, see the [cuMotion](https://nvidia-isaac.github.io/cumotion/) Python and C++ API documentation.

## Configuring rmp_flow.yaml

The `rmp_flow.yaml` file controls all RMPflow parameters. Save it alongside `robot.urdf` and `robot.xrdf` in your robot configuration directory (see [Robot Configuration Tutorial](Robot_Simulation.md)).

| Key | Purpose |
| --- | --- |
| `joint_limit_buffers` | Per-joint safety margin (radians) applied inside the URDF joint limits. |
| `rmp_params` | Per-RMP gain and weight parameters (see table below). |
| `canonical_resolve` | Global acceleration norm cap and solver verbosity. |
| `body_capsules` / `body_collision_controllers` | Self-collision avoidance geometry (see below). |

### RMP Parameter Groups

| Group | Purpose | Key params to tune |
| --- | --- | --- |
| `cspace_target_rmp` | Pulls joints toward a preferred posture (redundancy resolution). | `metric_scalar`, `position_gain` |
| `target_rmp` | Drives the end-effector position to the Cartesian target. | `accel_p_gain`, `accel_d_gain` |
| `axis_target_rmp` | Drives end-effector orientation to the target. | `accel_p_gain`, `proximity_metric_boost_scalar` |
| `joint_velocity_cap_rmp` | Soft velocity limiter — set `max_velocity` to match your robot’s URDF limits. | `max_velocity`, `velocity_damping_region` |
| `collision_rmp` | Repels the robot from obstacles registered in the world interface. | `repulsion_gain`, `metric_scalar` |
| `damping_rmp` | Smooth global damping to reduce oscillation. | `accel_d_gain` |
| `joint_limit_rmp` | Repels joints away from their soft limits. | `accel_damper_gain` |

### Self-Collision Avoidance

`body_capsules` define fixed-frame capsules (specified by two absolute-coordinate endpoints and a radius) that approximate the robot base or other stationary links. `body_collision_controllers` place spheres at named URDF frames on the moving arm. RMPflow prevents any controller sphere from intersecting any body capsule.

Start with one capsule covering the robot base and one sphere near the end effector, then add more geometry only if you observe self-collisions in practice.

For a step-by-step tuning procedure, see the [RMPflow Tuning Guide](Robot_Simulation.md).

## Example Usage

**Note**

To experiment with this tutorial interactively, see the `scenario.py` file in the `isaacsim.robot_motion.cumotion.examples` extension at `isaacsim/robot_motion/cumotion/examples/rmp_flow/scenario.py`.

The following videos show RMPflow as demonstrated in the `isaacsim.robot_motion.cumotion.examples` extension. Note that in these videos, the setting `visualize_debug_prims` is left at the default `False`. Therefore, there are no prims to visualize the internal cuMotion World objects.

The first video shows RMPflow controlling the robot to reach a target while avoiding obstacles in the scene.

**RMPflow tracking a target while avoiding obstacles**

The second video demonstrates adding a new obstacle to the scene, resetting the world state, and running RMPflow again. Objects are added in the same way as described in the [World Interface tutorial](Robot_Simulation.md). Inside the `scenario.py` file, a new `CumotionWorldInterface` is created every time the tutorial is reset. This is not generally necessary if objects are not being added or removed from the scene.

**Adding an obstacle, resetting the cuMotion world, and running RMPflow again**

## Summary

This tutorial demonstrated:

1. **RmpFlowController Setup**: Creating the `RmpFlowController` with a `CumotionWorldInterface` for obstacle awareness
2. **RobotState Creation**: Properly creating `RobotState` objects for the controller interface
3. **RmpFlowController Usage**: Using the `reset()` and `forward()` methods to compute desired motions that reach targets while avoiding obstacles
4. **World Updates**: Updating the world state each frame for dynamic environments
5. **Parameter Access**: Accessing underlying [cuMotion](https://nvidia-isaac.github.io/cumotion/) objects for advanced configuration

The `RmpFlowController` provides reactive, obstacle-aware motion control that integrates seamlessly with the Motion Generation API.

### Next Steps

- [Graph Planner tutorial](Robot_Simulation.md) - Sampling-based path planning
- [Trajectory Generator tutorial](Robot_Simulation.md) - Trajectory-based motion
- [Trajectory Optimizer tutorial](Robot_Simulation.md) - Optimization-based trajectory planning
- [cuMotion](https://nvidia-isaac.github.io/cumotion/) library documentation - Advanced parameter configuration

---

<!-- page: cumotion/tutorial_graph_planner | Graph-Based Motion Planner Tutorial -->

# Graph-Based Motion Planner Tutorial

This tutorial demonstrates how to use the `GraphBasedMotionPlanner` class in the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration to find collision-free paths using sampling-based algorithms (RRT variants).

By the end of this tutorial, you’ll understand:

- How to set up the graph-based motion planner with world state management
- How to plan to C-space, task-space, and translation-only targets
- How to execute planned paths using trajectories
- How to update world state for accurate planning

**Prerequisites**

- Review the [Robot Configuration tutorial](Robot_Simulation.md) to understand how to load robot configurations.
- Review the [World Interface tutorial](Robot_Simulation.md) to understand how to set up `CumotionWorldInterface`.
- Review the [Trajectory Planning and Execution](Robot_Simulation.md) tutorial to understand the Trajectory interface.

To follow along with the tutorial, run your Isaac Sim instance. Then open **Window > Extensions**, search for **cuMotion Examples** (`isaacsim.robot_motion.cumotion.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the `isaacsim.robot_motion.cumotion.examples` extension, there is a fully functional example of graph-based motion planning being used to plan collision-free paths.

## Key Concepts

The [cuMotion](https://nvidia-isaac.github.io/cumotion/) graph-based motion planner provides:

- **Sampling-Based Planning**: Uses RRT variants to find collision-free paths
- **Multiple Target Types**: Supports C-space, task-space pose, and translation-only targets
- **Shared World State**: Uses the same `CumotionWorldInterface` as other algorithms (often managed via `WorldBinding`)
- **Path Interface**: Returns `Path` objects from the Motion Generation API, which are directly convertible to `Trajectory` objects (see the [Trajectory Planning and Execution](Robot_Simulation.md) tutorial)

## Initializing the Planner

First, set up a `CumotionWorldInterface` as described in the [World Interface tutorial](Robot_Simulation.md). For convenience, we initialize the `CumotionWorldInterface` with a `WorldBinding` instance. Once you have a `CumotionWorldInterface`, you can create the planner:

```python
    # Create graph-based motion planner
    planner = GraphBasedMotionPlanner(
        cumotion_robot=cumotion_robot,
        cumotion_world_interface=world_binding.get_world_interface(),
    )
```

## Configuring Planner Parameters

Access the underlying cuMotion planner configuration to modify parameters:

```python
    # Get the underlying cuMotion planner config
    planner_config = planner.get_graph_planner_config()

    # Modify parameters directly per cuMotion documentation
    # (See cuMotion API documentation for available parameters)
```

## Updating World State

The world binding must be updated before planning if obstacles or the robot base have moved:

```python
    # Update robot base transform
    world_binding.get_world_interface().update_world_to_robot_root_transforms(articulation.get_world_poses())

    # Synchronize transforms (updates all obstacles and world state)
    world_binding.synchronize_transforms()
```

## Planning to C-Space Targets

The simplest planning target is a configuration space (joint space) position:

```python
    # Define initial and target joint configurations
    q_initial = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.75])
    q_target = np.array([0.5, -0.3, 0.5, -1.5, 0.5, 1.2, 0.5])

    # Plan path
    path = planner.plan_to_cspace_target(q_initial, q_target)

    if path is None:
        print("Planning failed!")
    else:
        print(f"Path found with {path.get_waypoints_count()} waypoints")
```

The planner returns a `Path` object containing waypoints that form a collision-free path.

## Planning to Task-Space Targets

The planner can also plan to task-space pose targets. The `plan_to_pose_target` method takes world-frame coordinates directly:

```python
    # Define target pose in world frame
    target_position_world = np.array([0.6, 0.1, 0.5])
    target_orientation_world = np.array([1.0, 0.0, 0.0, 0.0])  # quaternion wxyz

    # Plan to task-space target (takes world-frame coordinates)
    q_initial = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.75])
    path = planner.plan_to_pose_target(q_initial, target_position_world, target_orientation_world)
```

## Planning to Translation-Only Targets

For cases where only position matters (not orientation), use translation-only planning. The `plan_to_translation_target` method takes world-frame coordinates directly:

```python
    # Define target position in world frame
    target_position_world = np.array([0.6, 0.1, 0.5])

    # Plan to translation-only target (takes world-frame coordinates)
    q_initial = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.75])
    path = planner.plan_to_translation_target(q_initial, target_position_world)
```

## Executing Planned Paths

Planned paths are returned as `Path` objects from the Motion Generation API. Paths cannot be executed directly - they must first be converted to `Trajectory` objects. The `Path` class provides a method to convert paths to minimal-time trajectories that respect velocity and acceleration limits.

First, convert the path to a trajectory:

```python
    # Convert Path to minimal-time trajectory using Motion Generation API
    # Use reasonable velocity and acceleration limits (adjust based on robot capabilities)
    max_velocities = np.array([2.0, 2.0, 2.0, 2.0, 2.5, 2.5, 2.5])  # rad/s
    max_accelerations = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0])  # rad/s²

    trajectory = path.to_minimal_time_joint_trajectory(
        max_velocities=max_velocities,
        max_accelerations=max_accelerations,
        robot_joint_space=robot_joint_space,
        active_joints=controlled_joint_names,
    )
```

**Note**

These trajectory objects are not statefully tied to the `Articulation` class in Isaac Sim. Therefore, the user must generally make sure to design trajectories that start at the current configuration space of the robot, *if* they intend to immediately execute that trajectory.

Once you have a trajectory, you can execute it in two ways:

**Direct execution**: Sample the trajectory at each time step and apply the joint states directly to the articulation:

```python
    # Sample the trajectory at the current time
    target_state = trajectory.get_target_state(t)
    if target_state is not None and target_state.joints.positions is not None:
        # Apply directly to the articulation
        articulation.set_dof_position_targets(
            positions=target_state.joints.positions,
            dof_indices=target_state.joints.position_indices,
        )
```

**Using TrajectoryFollower**: Use the `TrajectoryFollower` controller from the Motion Generation API to integrate trajectory execution into a larger control system:

```python
    # Create TrajectoryFollower controller
    follower = TrajectoryFollower()

    # Set the trajectory
    follower.set_trajectory(trajectory)

    # Get current estimated state
    joint_state = JointState.from_name(
        robot_joint_space=robot_joint_space,
        positions=(robot_joint_space, articulation.get_dof_positions()),
        velocities=(robot_joint_space, articulation.get_dof_velocities()),
    )
    estimated_state = RobotState(joints=joint_state)

    # Reset the follower (sets start time)
    follower.reset(estimated_state, None, t)

    # In your control loop, call forward to get desired state
    desired_state = follower.forward(estimated_state, None, t)
    while desired_state is not None:
        if desired_state.joints.positions is not None:
            # Apply desired state to robot
            articulation.set_dof_position_targets(
                positions=desired_state.joints.positions,
                dof_indices=desired_state.joints.position_indices,
            )
        # Update simulation
        simulation_app.update()
        # Update estimated state and time for next iteration
        estimated_state = RobotState(
            joints=JointState.from_name(
                robot_joint_space=robot_joint_space,
                positions=(robot_joint_space, articulation.get_dof_positions()),
                velocities=(robot_joint_space, articulation.get_dof_velocities()),
            )
        )
        t += step  # Advance time
        desired_state = follower.forward(estimated_state, None, t)
```

The `TrajectoryFollower` follows the standard controller interface (`reset` and `forward`) and can be composed with other controllers in the Motion Generation API. For more details on trajectory execution, see the [Trajectory Planning and Execution](Robot_Simulation.md) tutorial.

**Note**

The `scenario.py` example uses `Articulation.set_dof_positions()` to directly set physics state for perfect demonstration of the planned trajectory. Real robots require controllers to follow joint targets instead, and should use one of the aforementioned methods to execute the trajectory.

## Example Usage

**Note**

To experiment with this tutorial interactively, see the `scenario.py` file in the `isaacsim.robot_motion.cumotion.examples` extension at `isaacsim/robot_motion/cumotion/examples/graph_planner/scenario.py`.

The following videos demonstrate graph-based motion planning as shown in the `isaacsim.robot_motion.cumotion.examples` extension.

The first video shows graph-based motion planning controlling the robot to reach a joint-space and task-space targets while avoiding obstacles in the scene.

**Graph-based motion planning tracking joint-space and task-space targets while avoiding obstacles**

The second video demonstrates adding a new obstacle to the scene, resetting the world state, and running the graph planner again. Objects are added in the same way as described in the [World Interface tutorial](Robot_Simulation.md). Inside the `scenario.py` file, a new `CumotionWorldInterface` is created for every plan. This is not generally necessary if objects are not being added or removed from the scene.

**Adding an obstacle, resetting the cuMotion world, and running the graph planner again**

## Summary

This tutorial demonstrated:

1. **Planner Initialization**: Creating the `GraphBasedMotionPlanner` with a `CumotionWorldInterface` for world state management
2. **Planner Parameters**: Configuring the planner parameters for advanced behavior
3. **World Updates**: Keeping world state synchronized for accurate planning
4. **C-Space Planning**: Planning to joint configuration targets
5. **Task-Space Planning**: Planning to pose and translation-only targets
6. **Trajectory Execution**: Converting planned paths to trajectories and executing them directly or using TrajectoryFollower

The cuMotion graph-based motion planner provides powerful collision-free path planning capabilities while maintaining consistency with the centralized world state architecture.

### Next Steps

- [Trajectory Generator tutorial](Robot_Simulation.md) - Smooth path execution
- [Trajectory Optimizer tutorial](Robot_Simulation.md) - Optimization-based trajectory planning
- [World Interface tutorial](Robot_Simulation.md) - World state management
- [RMPflow tutorial](Robot_Simulation.md) - Reactive control
- [cuMotion](https://nvidia-isaac.github.io/cumotion/) library documentation - Advanced planner configuration

---

<!-- page: cumotion/tutorial_trajectory_generator | Trajectory Generator Tutorial -->

# Trajectory Generator Tutorial

This tutorial explores how the `TrajectoryGenerator` in the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration can be used to create smooth, time-optimal trajectories from waypoints or path specifications.

By the end of this tutorial, you’ll understand:

- How to generate trajectories from C-space waypoints
- How to create and use path specifications
- How to convert between world coordinates and robot base frame coordinates
- How to execute trajectories using the `Trajectory` interface

**Prerequisites**

- Review the [Robot Configuration tutorial](Robot_Simulation.md) to understand how to load robot configurations.
- Review the [Trajectory Planning and Execution](Robot_Simulation.md) tutorial to understand the Trajectory interface.

To follow along with the tutorial, run your Isaac Sim instance. Then open **Window > Extensions**, search for **cuMotion Examples** (`isaacsim.robot_motion.cumotion.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the `isaacsim.robot_motion.cumotion.examples` extension, there is an example of the `TrajectoryGenerator` being used to generate trajectories from C-space waypoints and path specifications.

## Key Concepts

The `TrajectoryGenerator` provides:

- **Unified Interface**: Single `TrajectoryGenerator` class handles both C-space and task-space trajectory generation
- **Path Specifications**: Uses [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s native path specification API directly
- **Time-Optimal**: Generates trajectories that are time-optimal while respecting joint velocity and acceleration limits
- **Direct API Access**: Full access to [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s trajectory generator for parameter modification
- **Motion Generation API Integration**: Generated trajectories implement the `Trajectory` interface

## Initializing the Generator

Create a `TrajectoryGenerator` with a robot configuration:

```python
    # Load robot configuration
    cumotion_robot = load_cumotion_supported_robot("ur10")
    articulation = Articulation(robot_prim_path)

    # Create trajectory generator
    generator = TrajectoryGenerator(
        cumotion_robot=cumotion_robot,
        robot_joint_space=articulation.dof_names,
    )
```

## Configuring Trajectory Parameters

Access the underlying cuMotion trajectory generator to modify parameters. See the [cuMotion](https://nvidia-isaac.github.io/cumotion/) Python API documentation for available parameters and methods:

```python
    # Get the underlying cuMotion generator
    cspace_gen = generator.get_cspace_trajectory_generator()

    # Modify parameters using the cuMotion Python API
    # See the cuMotion Python API documentation for available parameters and methods
```

## Generating from C-Space Waypoints

The simplest approach is to generate trajectories directly from C-space waypoints:

```python
    # Define waypoints
    waypoints = [
        np.array([-0.41, 0.5, -2.36, -1.28, 5.13, -4.71]),
        np.array([-1.43, 1.0, -2.58, -1.53, 6.0, -4.74]),
        np.array([-2.83, 0.34, -2.11, -1.38, 1.26, -4.71]),
    ]

    # Generate trajectory
    trajectory = generator.generate_trajectory_from_cspace_waypoints(waypoints)

    if trajectory is None:
        print("Failed to generate trajectory")
    else:
        print(f"Trajectory duration: {trajectory.duration} seconds")
```

## Generating from Path Specifications

For more complex paths, use [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s path specification API. See the [cuMotion](https://nvidia-isaac.github.io/cumotion/) Python API documentation for available path specification methods:

```python
    # Create C-space path spec
    initial_position = np.array([-0.41, 0.5, -2.36, -1.28, 5.13, -4.71])
    path_spec = cumotion.create_cspace_path_spec(initial_position)
    path_spec.add_cspace_waypoint(np.array([-1.43, 1.0, -2.58, -1.53, 6.0, -4.74]))
    path_spec.add_cspace_waypoint(np.array([-2.83, 0.34, -2.11, -1.38, 1.26, -4.71]))

    # Convert C-space path spec to linear path before generating trajectory
    linear_path = cumotion.create_linear_cspace_path(path_spec)

    # Generate trajectory from linear path
    trajectory = generator.generate_trajectory_from_path_specification(linear_path)
```

## Task-Space Path Specifications

Task-space paths require coordinate conversion from Isaac Sim world frame to robot base frame. The [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration includes helper functions to convert between Isaac Sim world-frame representation (position, quaternion tuple) to `cumotion.Pose3` types in the robot base frame, since [cuMotion](https://nvidia-isaac.github.io/cumotion/) works entirely in the base frame:

```python
    # Get robot base transform directly from articulation
    robot_base_positions, robot_base_orientations = articulation.get_world_poses()

    # Create task-space path spec
    task_space_position_targets = np.array(
        [[0.3, -0.3, 0.1], [0.3, 0.3, 0.1], [0.3, 0.3, 0.5], [0.3, -0.3, 0.5], [0.3, -0.3, 0.1]]
    )
    task_space_orientation_targets = np.tile(np.array([0, 1, 0, 0]), (5, 1))  # quaternion wxyz

    initial_pose = isaac_sim_to_cumotion_pose(
        position_world_to_target=task_space_position_targets[0],
        orientation_world_to_target=task_space_orientation_targets[0],
        position_world_to_base=robot_base_positions,
        orientation_world_to_base=robot_base_orientations,
    )
    path_spec = cumotion.create_task_space_path_spec(initial_pose)

    # Add linear path segments for remaining waypoints
    for i in range(1, len(task_space_position_targets)):
        target_pose = isaac_sim_to_cumotion_pose(
            position_world_to_target=task_space_position_targets[i],
            orientation_world_to_target=task_space_orientation_targets[i],
            position_world_to_base=robot_base_positions,
            orientation_world_to_base=robot_base_orientations,
        )
        path_spec.add_linear_path(target_pose)

    # Generate trajectory (automatically converts to C-space)
    trajectory = generator.generate_trajectory_from_path_specification(
        path_spec,
        tool_frame_name="ee_link",
    )
```

## Executing Trajectories

Once you have a trajectory, you can execute it in two ways:

**Note**

These trajectory objects are not statefully tied to the `Articulation` class in Isaac Sim. Therefore, the user must generally make sure to design trajectories that start at the current configuration space of the robot, *if* they intend to immediately execute that trajectory.

**Direct execution**: Sample the trajectory at each time step and apply the joint states directly to the articulation:

```python
    # Sample the trajectory at the current time
    target_state = trajectory.get_target_state(t)
    if target_state is not None and target_state.joints.positions is not None:
        # Apply directly to the articulation
        articulation.set_dof_position_targets(
            positions=target_state.joints.positions,
            dof_indices=target_state.joints.position_indices,
        )
```

**Using TrajectoryFollower**: Use the `TrajectoryFollower` controller from the Motion Generation API to integrate trajectory execution into a larger control system:

```python
    # Create TrajectoryFollower controller
    follower = TrajectoryFollower()

    # Set the trajectory
    follower.set_trajectory(trajectory)

    # Get current estimated state
    joint_state = JointState.from_name(
        robot_joint_space=robot_joint_space,
        positions=(robot_joint_space, articulation.get_dof_positions()),
        velocities=(robot_joint_space, articulation.get_dof_velocities()),
    )
    estimated_state = RobotState(joints=joint_state)

    # Reset the follower (sets start time)
    follower.reset(estimated_state, None, t)

    # In your control loop, call forward to get desired state
    desired_state = follower.forward(estimated_state, None, t)
    while desired_state is not None:
        if desired_state.joints.positions is not None:
            # Apply desired state to robot
            articulation.set_dof_position_targets(
                positions=desired_state.joints.positions,
                dof_indices=desired_state.joints.position_indices,
            )
        # Update simulation
        simulation_app.update()
        # Update estimated state and time for next iteration
        estimated_state = RobotState(
            joints=JointState.from_name(
                robot_joint_space=robot_joint_space,
                positions=(robot_joint_space, articulation.get_dof_positions()),
                velocities=(robot_joint_space, articulation.get_dof_velocities()),
            )
        )
        t += step  # Advance time
        desired_state = follower.forward(estimated_state, None, t)
```

The `TrajectoryFollower` follows the standard controller interface (`reset` and `forward`) and can be composed with other controllers in the Motion Generation API. For more details on trajectory execution, see the [Trajectory Planning and Execution](Robot_Simulation.md) tutorial.

**Note**

The `scenario.py` example uses `Articulation.set_dof_positions()` to directly set physics state for perfect demonstration of the planned trajectory. Real robots require controllers to follow joint targets instead, and should use one of the aforementioned methods to execute the trajectory.

## Example Usage

**Note**

To experiment with this tutorial interactively, see the `scenario.py` file in the `isaacsim.robot_motion.cumotion.examples` extension at `isaacsim/robot_motion/cumotion/examples/trajectory_generator/scenario.py`.

The following video demonstrates trajectory generation as shown in the `isaacsim.robot_motion.cumotion.examples` extension.

**Trajectory generator generating trajectories from C-space waypoints and path specifications**

## Summary

This tutorial demonstrated:

1. **Generator Initialization**: Creating the `TrajectoryGenerator` with a robot configuration
2. **Parameter Configuration**: Configuring trajectory generator parameters for advanced behavior
3. **C-Space Waypoints**: Generating trajectories directly from joint space waypoints
4. **Path Specifications**: Using [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s native path specification API
5. **Task-Space Paths**: Converting world coordinates to base frame for task-space planning
6. **Trajectory Execution**: Using the `Trajectory` interface to evaluate and apply trajectories over time

The [cuMotion](https://nvidia-isaac.github.io/cumotion/) trajectory generator provides a unified interface for both C-space and task-space trajectory generation while maintaining direct access to [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s powerful features.

### Next Steps

- [Trajectory Optimizer tutorial](Robot_Simulation.md) - Optimization-based trajectory planning
- [Graph Planner tutorial](Robot_Simulation.md) - Collision-free path planning
- [RMPflow tutorial](Robot_Simulation.md) - Reactive control
- [cuMotion](https://nvidia-isaac.github.io/cumotion/) library documentation - Complete path specification API

---

<!-- page: cumotion/tutorial_trajectory_optimizer | Trajectory Optimizer Tutorial -->

# Trajectory Optimizer Tutorial

This tutorial demonstrates how to use the `TrajectoryOptimizer` class in the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration to plan collision-free, kinematically constrained trajectories to configuration space or task space targets.

By the end of this tutorial, you’ll understand:

- How to create and configure the `TrajectoryOptimizer`
- How to plan trajectories to configuration space targets
- How to plan trajectories to task-space targets
- How to execute optimized trajectories
- How to configure optimization parameters

**Prerequisites**

- Review the [Robot Configuration tutorial](Robot_Simulation.md) to understand how to load robot configurations.
- Review the [Trajectory Planning and Execution](Robot_Simulation.md) tutorial to understand the `Trajectory` interface.
- Review the [World Interface tutorial](Robot_Simulation.md) to understand how to set up `CumotionWorldInterface`.

To follow along with the tutorial, run your Isaac Sim instance. Then open **Window > Extensions**, search for **cuMotion Examples** (`isaacsim.robot_motion.cumotion.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the `isaacsim.robot_motion.cumotion.examples` extension, there is a fully functional example of trajectory optimization including collision-free planning and trajectory execution.

## Key Concepts

The `TrajectoryOptimizer` provides global optimization-based trajectory planning that:

- **Plans collision-free trajectories**: Uses obstacle information from `CumotionWorldInterface` to avoid collisions
- **Respects kinematic constraints**: Generates trajectories that respect joint limits, velocity, and acceleration constraints
- **Supports multiple target types**: Can plan to configuration space targets, task space targets, or task space goalsets
- **Returns Trajectory objects**: Optimized trajectories implement the `Trajectory` interface, enabling use with `TrajectoryFollower`

The optimizer requires a `CumotionWorldInterface` instance to provide obstacle information for collision avoidance. The [World Interface tutorial](Robot_Simulation.md) shows how to set up a `CumotionWorldInterface`, often using `WorldBinding` for convenience.

## Initializing the Optimizer

First, set up a `CumotionWorldInterface` as described in the [World Interface tutorial](Robot_Simulation.md). Once you have a `CumotionWorldInterface`, you can create the optimizer:

```python
    # Create trajectory optimizer
    # Use controlled_joint_names (not dof_names) to match cuMotion's expected joint space
    robot_joint_space = cumotion_robot.controlled_joint_names
    optimizer = TrajectoryOptimizer(
        cumotion_robot=cumotion_robot,
        robot_joint_space=robot_joint_space,
        cumotion_world_interface=world_binding.get_world_interface(),
    )
```

The optimizer needs:

- **Robot configuration**: A [cuMotion](https://nvidia-isaac.github.io/cumotion/) robot configuration (retrieved via `load_cumotion_supported_robot()`). See the [Robot Configuration tutorial](Robot_Simulation.md) for details on loading robot configurations.
- **World interface**: A `CumotionWorldInterface` instance
- **Joint space**: The controlled joint names (use `cumotion_robot.controlled_joint_names`, not `articulation.dof_names`)

## Accessing cuMotion Parameters

The optimizer provides access to the underlying [cuMotion](https://nvidia-isaac.github.io/cumotion/) trajectory optimizer configuration for parameter modification:

```python
    # Get the underlying cuMotion config
    config = optimizer.get_trajectory_optimizer_config()

    # Modify parameters using set_param
    config.set_param(
        "enable_self_collision",
        cumotion.TrajectoryOptimizerConfig.ParamValue(False),
    )
```

For a complete list of available parameters and their usage, see the [cuMotion](https://nvidia-isaac.github.io/cumotion/) Python and C++ API documentation.

## Updating World State

The world interface must be updated before planning if obstacles or the robot base have moved:

```python
    # Update world state before planning
    world_binding.get_world_interface().update_world_to_robot_root_transforms(articulation.get_world_poses())
    world_binding.synchronize_transforms()
```

## Planning to Configuration Space Targets

The optimizer can plan to configuration space targets using `cumotion.TrajectoryOptimizer.CSpaceTarget`:

```python
    # Get initial and target configurations
    # Use default configuration as starting point (ensures valid configuration)
    q_initial = cumotion_robot.robot_description.default_cspace_configuration()
    q_initial[0] = -np.pi / 2
    q_initial[1] = -np.pi / 8

    # Create target configuration by modifying default
    q_target = cumotion_robot.robot_description.default_cspace_configuration()
    q_target[0] = np.pi / 2
    q_target[1] = -np.pi / 3

    # Create CSpaceTarget with target configuration
    # Path constraints must be explicitly set (even if to none())
    cspace_target = cumotion.TrajectoryOptimizer.CSpaceTarget(
        q_target,
        translation_path_constraint=cumotion.TrajectoryOptimizer.CSpaceTarget.TranslationPathConstraint.none(),
        orientation_path_constraint=cumotion.TrajectoryOptimizer.CSpaceTarget.OrientationPathConstraint.none(),
    )

    # Plan trajectory
    trajectory = optimizer.plan_to_goal(q_initial, cspace_target)

    if trajectory is None:
        print("Planning failed! Check warnings for failure status.")
        # Common issues:
        # - Start/goal configurations outside joint limits
        # - Start/goal configurations in collision
        # - Insufficient optimization parameters
    else:
        print(f"Planning succeeded! Trajectory duration: {trajectory.duration}")
```

The `plan_to_goal()` method returns a `CumotionTrajectory` if planning succeeds, or `None` if planning fails. The trajectory implements the `Trajectory` interface.

## Planning to Task-Space Targets

The optimizer can also plan to task-space targets using `cumotion.TrajectoryOptimizer.TaskSpaceTarget`. Task-space targets require converting from Isaac Sim world frame to the robot base frame:

```python
    # Get target cube pose in world frame
    target_positions, target_orientations = target_cube.get_world_poses()
    target_position_world = target_positions.numpy()[0]
    target_orientation_world = target_orientations.numpy()[0]  # quaternion wxyz

    # Get robot base transform
    robot_base_positions, robot_base_orientations = articulation.get_world_poses()

    # Convert target pose from world frame to robot base frame
    target_pose_base = isaac_sim_to_cumotion_pose(
        position_world_to_target=target_position_world,
        orientation_world_to_target=target_orientation_world,
        position_world_to_base=robot_base_positions,
        orientation_world_to_base=robot_base_orientations,
    )

    # Create TaskSpaceTarget
    task_space_target = cumotion.TrajectoryOptimizer.TaskSpaceTarget(
        translation_constraint=cumotion.TrajectoryOptimizer.TranslationConstraint.target(target_pose_base.translation),
        orientation_constraint=cumotion.TrajectoryOptimizer.OrientationConstraint.terminal_target(
            target_pose_base.rotation
        ),
    )

    # Use default configuration as starting point (ensures valid configuration)
    q_initial = cumotion_robot.robot_description.default_cspace_configuration()
    q_initial[0] = -np.pi / 2
    q_initial[1] = -np.pi / 8

    # Plan trajectory
    trajectory = optimizer.plan_to_goal(q_initial, task_space_target)

    if trajectory is None:
        print("Planning failed! Check warnings for failure status.")
        # Common issues:
        # - Start configuration outside joint limits or in collision
        # - Target pose unreachable
        # - Insufficient optimization parameters
    else:
        print(f"Planning succeeded! Trajectory duration: {trajectory.duration}")
```

The [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration includes helper functions (like `isaac_sim_to_cumotion_pose()`) to convert between Isaac Sim world-frame representation (position, quaternion tuple) and [cuMotion](https://nvidia-isaac.github.io/cumotion/) types in the robot base frame, since [cuMotion](https://nvidia-isaac.github.io/cumotion/) works entirely in the base frame.

## Optional: Checking for Collisions

Before planning, you can check if the initial or target configurations are in collision:

```python
    # Create robot-world inspector for collision checking
    robot_world_inspector = cumotion.create_robot_world_inspector(
        cumotion_robot.robot_description,
        world_binding.get_world_interface().world_view,
    )

    # Ensure world view is up to date before collision checks
    world_binding.get_world_interface().world_view.update()

    if robot_world_inspector.in_self_collision(q_initial) or robot_world_inspector.in_collision_with_obstacle(
        q_initial
    ):
        print("Initial configuration is in collision!")
        return False

    if robot_world_inspector.in_self_collision(q_target) or robot_world_inspector.in_collision_with_obstacle(q_target):
        print("Target configuration is in collision!")
        return False

    return True
```

## Executing Trajectories

Once you have a trajectory, you can execute it in two ways:

**Note**

These trajectory objects are not statefully tied to the `Articulation` class in Isaac Sim. Therefore, the user must generally make sure to design trajectories that start at the current configuration space of the robot, *if* they intend to immediately execute that trajectory.

**Direct execution**: Sample the trajectory at each time step and apply the joint states directly to the articulation:

```python
    # Sample the trajectory at the current time
    target_state = trajectory.get_target_state(t)
    if target_state is not None and target_state.joints.positions is not None:
        # Apply directly to the articulation
        articulation.set_dof_position_targets(
            positions=target_state.joints.positions,
            dof_indices=target_state.joints.position_indices,
        )
```

**Using TrajectoryFollower**: Use the `TrajectoryFollower` controller from the Motion Generation API to integrate trajectory execution into a larger control system:

```python
    # Create TrajectoryFollower controller
    follower = TrajectoryFollower()

    # Set the trajectory
    follower.set_trajectory(trajectory)

    # Get current estimated state
    joint_state = JointState.from_name(
        robot_joint_space=robot_joint_space,
        positions=(robot_joint_space, articulation.get_dof_positions()),
        velocities=(robot_joint_space, articulation.get_dof_velocities()),
    )
    estimated_state = RobotState(joints=joint_state)

    # Reset the follower (sets start time)
    follower.reset(estimated_state, None, t)

    # In your control loop, call forward to get desired state
    desired_state = follower.forward(estimated_state, None, t)
    while desired_state is not None:
        if desired_state.joints.positions is not None:
            # Apply desired state to robot
            articulation.set_dof_position_targets(
                positions=desired_state.joints.positions,
                dof_indices=desired_state.joints.position_indices,
            )
        # Update simulation
        simulation_app.update()
        # Update estimated state and time for next iteration
        estimated_state = RobotState(
            joints=JointState.from_name(
                robot_joint_space=robot_joint_space,
                positions=(robot_joint_space, articulation.get_dof_positions()),
                velocities=(robot_joint_space, articulation.get_dof_velocities()),
            )
        )
        t += step  # Advance time
        desired_state = follower.forward(estimated_state, None, t)
```

The `TrajectoryFollower` follows the standard controller interface (`reset` and `forward`) and can be composed with other controllers in the Motion Generation API. For more details on trajectory execution, see the [Trajectory Planning and Execution](Robot_Simulation.md) tutorial.

**Note**

The `scenario.py` example uses `Articulation.set_dof_positions()` to directly set physics state for perfect demonstration of the planned trajectory. Real robots require controllers to follow joint targets instead, and should use one of the aforementioned methods to execute the trajectory.

## Example Usage

**Note**

To experiment with this tutorial interactively, see the `scenario.py` file in the `isaacsim.robot_motion.cumotion.examples` extension at `isaacsim/robot_motion/cumotion/examples/trajectory_optimizer/scenario.py`.

The following videos demonstrate trajectory optimization as shown in the `isaacsim.robot_motion.cumotion.examples` extension.

The first video shows trajectory optimization planning trajectories to configuration space and task space targets while avoiding obstacles in the scene.

**Trajectory optimizer planning trajectories to configuration space and task space targets while avoiding obstacles**

The second video demonstrates adding a new obstacle to the scene, resetting the world state, and running the trajectory optimizer again. Objects are added in the same way as described in the [World Interface tutorial](Robot_Simulation.md). Inside the `scenario.py` file, a new `CumotionWorldInterface` is created for every plan. This is not generally necessary if objects are not being added or removed from the scene.

**Adding an obstacle, resetting the cuMotion world, and running the trajectory optimizer again**

## Summary

This tutorial demonstrated:

1. **Optimizer Initialization**: Creating the `TrajectoryOptimizer` with a `CumotionWorldInterface` for obstacle awareness
2. **Parameter Access**: Accessing underlying [cuMotion](https://nvidia-isaac.github.io/cumotion/) objects for advanced configuration
3. **World Updates**: Keeping world state synchronized for accurate planning
4. **Configuration Space Planning**: Planning trajectories to configuration space targets using `CSpaceTarget`
5. **Task-Space Planning**: Planning trajectories to task-space targets using `TaskSpaceTarget`
6. **Collision Checking**: Optionally checking for collisions before planning
7. **Trajectory Execution**: Executing optimized trajectories using the `Trajectory` interface

The `TrajectoryOptimizer` provides global, optimization-based trajectory planning that generates smooth, collision-free trajectories while respecting kinematic constraints.

**Note**

This tutorial covers the basic usage of the `TrajectoryOptimizer` for configuration space and task-space targets. The [cuMotion](https://nvidia-isaac.github.io/cumotion/) library provides many additional capabilities including task-space goalsets, path constraints, axis constraints, and advanced optimization parameters. For complete documentation of all available features, see the official [cuMotion](https://nvidia-isaac.github.io/cumotion/) Python and C++ API documentation.

### Next Steps

- [World Interface tutorial](Robot_Simulation.md) - World state management
- [RMPflow tutorial](Robot_Simulation.md) - Reactive control
- [Trajectory Generator tutorial](Robot_Simulation.md) - Time-optimal trajectory generation
- [Graph Planner tutorial](Robot_Simulation.md) - Sampling-based path planning
- [cuMotion](https://nvidia-isaac.github.io/cumotion/) library documentation - Advanced parameter configuration and task space planning

---

<!-- page: pink/index | PINK Integration -->

# PINK Integration

This page provides a high-level overview of the PINK integration to the Isaac Sim [Motion Generation API](Robot_Simulation.md). Detailed tutorials for each component are linked at the end of this page.

## What is PINK?

[PINK](https://github.com/stephane-caron/pink) (Python Inverse Kinematics) is an open-source differential inverse kinematics library built on [Pinocchio](https://github.com/stack-of-tasks/pinocchio) and QP solvers. It formulates IK as a quadratic program (QP) where weighted tasks form the objective and safety constraints form inequalities.

This integration provides access to PINK’s solving capabilities within Isaac Sim:

- **Differential IK Controller**: Reactive, closed-loop end-effector tracking via `PinkIKController`
- **Weighted Multi-Task IK**: Combine frame tracking, posture regularization, velocity damping, and more
- **Safety Constraints**: Joint position limits, velocity limits, and control barrier functions (self-collision, workspace bounds)
- **QP Solver Selection**: Choose from multiple QP backends (`osqp`, `clarabel`, etc.)

The integration is built around two main classes:

- `PinkRobot` - encapsulates the Pinocchio model, data, and controlled joint names
- `PinkIKController` - implements the `BaseController` interface using PINK’s `solve_ik`

## Key Architectural Principles

### Reactive Differential IK

PINK solves differential inverse kinematics: on each control step it computes a joint velocity that steers the robot toward achieving all tasks at best. The velocity is integrated to produce target joint positions. This makes it a **reactive controller** (like cuMotion’s RMPflow), not a motion planner. For trajectory planning, use the cuMotion integration or compose PINK-solved waypoints with the Motion Generation API’s `Path` and `Trajectory` interfaces.

### Extensible Task System

PINK provides a rich set of task types that can be combined with configurable weights:

- `FrameTask` - End-effector pose tracking (position and orientation)
- `PostureTask` - Joint-space regularization toward a preferred configuration
- `DampingTask` - Velocity minimization for smooth motions
- `RelativeFrameTask` - Regulate the pose of one frame relative to another
- `ComTask` - Center-of-mass position tracking
- `JointCouplingTask` - Coupled revolute joint constraints
- `LinearHolonomicTask` - General linear equality constraints

The `PinkIKController` manages a `FrameTask` and optional `PostureTask` internally, and accepts arbitrary additional tasks, limits, and barriers through its constructor.

### Safety Barriers (Control Barrier Functions)

PINK supports control barrier functions (CBFs) that enforce safety constraints as QP inequalities:

- `SelfCollisionBarrier` - Minimum distance between collision pairs using the robot’s collision model
- `PositionBarrier` - Workspace bounds on frame positions
- `BodySphericalBarrier` - Minimum distance between two robot frames

Barriers are passed to `PinkIKController` via the `extra_barriers` parameter.

### Coordinate Frame Conversion

The integration provides utility functions to convert between Isaac Sim world-frame coordinates (position + quaternion `[w, x, y, z]`) and Pinocchio’s `SE3` rigid-body transforms. The general workflow is:

- Read a pose from Isaac Sim as `(position, quaternion)`
- Convert to a Pinocchio `SE3` using `isaac_sim_position_quaternion_to_se3()`
- Use the `SE3` with PINK tasks (e.g., set a `FrameTask` target)
- If needed, convert results back using `se3_to_isaac_sim_position_quaternion()`

## Integration with Motion Generation API

The PINK integration is built on top of the Isaac Sim Motion Generation API, providing:

- **BaseController Implementation**: `PinkIKController` implements the `BaseController` interface, enabling composition with `ControllerContainer`, `ParallelController`, `SequentialController`, and `TrajectoryFollower`

**Note**

PINK does not implement `WorldInterface` for external obstacle tracking. Its collision avoidance is limited to self-collision and workspace barriers. For external obstacle-aware motion, use the cuMotion integration or combine PINK with cuMotion’s `CumotionWorldInterface`.

## Known Console Messages

When using the `osqp` solver backend (the default), the Kit console will display messages like:

```text
[Error] [omni.kit.app._impl] [py stderr]: ...SparseConversionWarning: Converted matrix 'P' of
your problem to scipy.sparse.csc_matrix to pass it to solver 'osqp'...
```

Despite the `[Error]` tag, **this is not an error**. It is a Python warning from the `qpsolvers` library advising that dense matrices are being converted to sparse format before being passed to OSQP. The conversion is handled automatically and has negligible performance impact for typical robot IK problem sizes.

## Platform Support

PINK and Pinocchio pip wheels are currently available for **Linux x86_64** only.

## Next Steps

For detailed information on each component, see the following tutorials:

### Tutorials

---

<!-- page: pink/tutorial_robot_configuration | Robot Configuration Tutorial -->

# Robot Configuration Tutorial

This tutorial demonstrates how to configure robots for use with the PINK integration. You’ll learn how to load robot configurations from supported robots or from your own URDF files.

By the end of this tutorial, you’ll understand:

- How to load pre-configured robots using `load_pink_supported_robot()`
- How to load custom robot configurations using `load_pink_robot()`
- The structure of the `PinkRobot` dataclass
- How to enable self-collision checking

**Prerequisites**

- Basic understanding of URDF file format

## Key Concepts

A `PinkRobot` encapsulates all the data needed for differential IK solving with PINK:

- `model`: The Pinocchio rigid-body model parsed from the URDF
- `data`: Pre-allocated Pinocchio workspace for forward kinematics and Jacobian computation
- `controlled_joint_names`: Ordered list of actuated joint names
- `q0`: Neutral (home) configuration vector
- `collision_model` / `collision_data`: Optional collision geometry for `SelfCollisionBarrier` support
- `directory`: Path to the robot configuration directory

The configuration is used by `PinkIKController` to build the underlying `pink.Configuration` and compute forward kinematics, Jacobians, and frame placements.

## Loading Supported Robots

The easiest way to get started is to use a pre-configured robot that comes with the extension. Currently supported robots include:

- **franka** - Franka Emika Panda robot
- **ur10** - Universal Robots UR10 robot

To load a supported robot configuration:

```python
from isaacsim.robot_motion.pink import load_pink_supported_robot

robot = load_pink_supported_robot("franka")
print(robot.controlled_joint_names)
# ['panda_joint1', 'panda_joint2', ..., 'panda_joint7']
```

The function automatically locates the robot’s URDF within the extension’s `robot_configurations` directory. If the robot name is not supported, a `FileNotFoundError` is raised.

## Loading Custom Robots

If you have your own robot with a URDF file, you can load it using `load_pink_robot()`:

```python
from isaacsim.robot_motion.pink import load_pink_robot

robot = load_pink_robot(urdf_path="/path/to/my_robot/robot.urdf")
```

If your URDF references mesh files, provide the package directories so Pinocchio can resolve them:

```python
robot = load_pink_robot(
    urdf_path="/path/to/my_robot/robot.urdf",
    package_dirs=["/path/to/my_robot"],
)
```

## Enabling Self-Collision Checking

To use `SelfCollisionBarrier` for self-collision avoidance, the collision model must be loaded from the URDF. Enable this with the `build_collision_model` parameter:

```python
robot = load_pink_robot(
    urdf_path="/path/to/my_robot/robot.urdf",
    build_collision_model=True,
)
```

If you also have an SRDF file defining collision pair exclusions (e.g., adjacent links that are always in contact), pass it via `srdf_path`:

```python
robot = load_pink_robot(
    urdf_path="/path/to/my_robot/robot.urdf",
    srdf_path="/path/to/my_robot/robot.srdf",
    build_collision_model=True,
)
```

**Note**

PINK only requires a URDF file. Unlike the cuMotion integration, no XRDF file is needed.

## Accessing the Pinocchio Model

The `PinkRobot` provides direct access to the underlying Pinocchio objects:

```python
import pinocchio as pin

# Model properties
print(f"DOFs (nq): {robot.model.nq}")
print(f"Velocity DOFs (nv): {robot.model.nv}")
print(f"Number of joints: {robot.model.njoints}")

# List all frames in the model
for i in range(robot.model.nframes):
    print(f"  Frame: {robot.model.frames[i].name}")

# Neutral configuration
q0 = pin.neutral(robot.model)

# Forward kinematics at a given configuration
pin.forwardKinematics(robot.model, robot.data, q0)
pin.updateFramePlacements(robot.model, robot.data)

# Get a frame's world-space transform
frame_id = robot.model.getFrameId("panda_hand")
transform = robot.data.oMf[frame_id]
print(f"End-effector position: {transform.translation}")
```

## Summary

This tutorial demonstrated:

1. **Loading Supported Robots**: Using `load_pink_supported_robot()` to load pre-configured robots
2. **Custom Robots**: Using `load_pink_robot()` to load robots from your own URDF files
3. **Collision Model**: Enabling self-collision checking with `build_collision_model=True`
4. **Pinocchio Access**: Using the Pinocchio model and data for forward kinematics and frame queries

Robot configurations are foundational for all PINK inverse kinematics. Once you have a configuration, you can use it with `PinkIKController` to generate reactive motions for your robot.

### Next Steps

- [IK Controller tutorial](Robot_Simulation.md) - Reactive end-effector tracking
- [Multi-Task tutorial](Robot_Simulation.md) - Combining weighted tasks
- [PINK documentation](https://stephane-caron.github.io/pink/) - Full PINK API reference

---

<!-- page: pink/tutorial_ik_controller | IK Controller Tutorial -->

# IK Controller Tutorial

This tutorial demonstrates how to use the `PinkIKController` to generate smooth, reactive motions that track end-effector targets. This is the PINK analog to the cuMotion `RmpFlowController`.

By the end of this tutorial, you’ll understand:

- How to create and configure the `PinkIKController`
- How to use the `BaseController` interface (`reset` / `forward`) for closed-loop IK
- How to provide end-effector targets via `RobotState`

**Prerequisites**

- Review the [Robot Configuration tutorial](Robot_Simulation.md) to understand how to load robot configurations.
- Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand the `BaseController` interface and `RobotState`.

To follow along with the tutorial, run your Isaac Sim instance. Then open **Window > Extensions**, search for **PINK Examples** (`isaacsim.robot_motion.pink.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the `isaacsim.robot_motion.pink.examples` extension, the **IK Controller** example provides a fully functional demonstration of end-effector tracking.

## Key Concepts

The `PinkIKController` implements the `BaseController` interface from the [Motion Generation API](Robot_Simulation.md). On each `forward()` call it:

1. Updates the Pinocchio configuration from the estimated robot joint state
2. Updates the `FrameTask` target from the setpoint (target end-effector pose)
3. Solves a quadratic program to obtain a joint velocity
4. Integrates the velocity and returns the result as a `RobotState`

This produces reactive, closed-loop control where the robot continuously steers toward the target.

## Setting Up the Controller

First, load a robot configuration, then create the controller:

```python
from isaacsim.robot_motion.pink import PinkIKController, load_pink_supported_robot

# Load the robot
pink_robot = load_pink_supported_robot("franka")

# Get joint and site names from the Isaac Sim articulation
robot_joint_space = articulation.dof_names
robot_site_space = ["panda_hand"]  # Pinocchio frame names for the tool

# Create the controller
controller = PinkIKController(
    pink_robot=pink_robot,
    robot_joint_space=robot_joint_space,
    robot_site_space=robot_site_space,
    tool_frame="panda_hand",
    position_cost=1.0,        # [cost] / [m]
    orientation_cost=1.0,     # [cost] / [rad]
    posture_cost=1e-3,        # [cost] / [rad] - regularization
    dt=1.0 / 60.0,           # must match your control rate
)
```

All parameters after `robot_site_space` are keyword-only.

The controller needs:

- **Robot configuration**: A `PinkRobot` loaded via `load_pink_robot()` or `load_pink_supported_robot()`
- **Joint and site spaces**: The full ordered joint names from the articulation, and the Pinocchio frame name(s) for the end-effector
- **Tool frame**: The Pinocchio frame name to track. Must exist in both the Pinocchio model and `robot_site_space`
- **Task costs**: Weights controlling the trade-off between position accuracy, orientation accuracy, and posture regularization
- **dt**: The integration timestep in seconds, which **must** match the rate at which `forward()` is called. There is no default; omitting it is a `TypeError`

**Note**

The `tool_frame` must be a frame name as it appears in the Pinocchio model (parsed from the URDF), which may differ from Isaac Sim prim path names. Use `robot.model.frames[i].name` to list available frames.

## Creating RobotState Objects

The controller requires `RobotState` objects for the estimated state (current robot state) and setpoint state (target end-effector pose). For details on `RobotState` creation, see the [Motion Generation API documentation](Robot_Simulation.md).

**Estimated State** (current robot configuration):

```python
import isaacsim.robot_motion.experimental.motion_generation as mg

estimated_state = mg.RobotState(
    joints=mg.JointState.from_name(
        robot_joint_space=robot_joint_space,
        positions=(robot_joint_space, articulation.get_dof_positions()),
        velocities=(robot_joint_space, articulation.get_dof_velocities()),
    )
)
```

**Setpoint State** (target end-effector pose):

```python
setpoint_state = mg.RobotState(
    sites=mg.SpatialState.from_name(
        spatial_space=robot_site_space,
        positions=(["panda_hand"], target_positions),
        orientations=(["panda_hand"], target_orientations),
    ),
)
```

## Resetting the Controller

Before the controller can be used, it must be reset once with the estimated state. The `reset()` method:

- Creates the internal PINK `Configuration` from the current joint positions
- Initializes the `FrameTask` target to the current end-effector pose
- Initializes the `PostureTask` target to the current joint configuration

The `forward()` method returns `None` before `reset()` is called successfully.

```python
success = controller.reset(
    estimated_state=estimated_state,
    setpoint_state=None,
    t=0.0,
)
assert success, "Reset failed - check that all controlled joints are in the estimated state"
```

## Running the Controller

In each physics step, follow the same pattern as any `BaseController`:

1. Get the current robot state (estimated state)
2. Create a setpoint state with the target end-effector pose
3. Call `forward()`
4. Apply the resulting desired state to the robot

```python
def on_physics_step(step: float):
    # 1. Current state
    estimated_state = mg.RobotState(
        joints=mg.JointState.from_name(
            robot_joint_space=robot_joint_space,
            positions=(robot_joint_space, articulation.get_dof_positions()),
            velocities=(robot_joint_space, articulation.get_dof_velocities()),
        )
    )

    # 2. Target pose
    target_positions, target_orientations = target_cube.get_world_poses()
    setpoint_state = mg.RobotState(
        sites=mg.SpatialState.from_name(
            spatial_space=robot_site_space,
            positions=(["panda_hand"], target_positions),
            orientations=(["panda_hand"], target_orientations),
        ),
    )

    # 3. Solve IK
    desired_state = controller.forward(estimated_state, setpoint_state, sim_time)

    # 4. Apply
    if desired_state is not None:
        articulation.set_dof_position_targets(
            positions=desired_state.joints.positions,
            dof_indices=desired_state.joints.position_indices,
        )
```

If the setpoint state is `None`, the controller continues to track the prior target.

## Choosing a QP Solver

PINK supports multiple QP solver backends through the `qpsolvers` package. The `solver` parameter selects which one to use:

- `"osqp"` (default) - Sparse, fast for small-to-large problems
- `"clarabel"` - Interior-point method, robust for ill-conditioned problems

```python
controller = PinkIKController(
    pink_robot=pink_robot,
    robot_joint_space=robot_joint_space,
    robot_site_space=robot_site_space,
    tool_frame="panda_hand",
    solver="clarabel",
    dt=1.0 / 60.0,
)
```

## Accessing Task Objects

The controller exposes its managed tasks for direct configuration:

```python
# Access the FrameTask to modify costs at runtime
frame_task = controller.get_frame_task()
frame_task.set_position_cost(2.0)
frame_task.set_orientation_cost(0.0)  # Ignore orientation

# Access the PostureTask
posture_task = controller.get_posture_task()
if posture_task is not None:
    posture_task.cost = 1e-2  # Increase posture regularization
```

## Example Usage

**Note**

To experiment with this tutorial interactively, see the `scenario.py` file in the `isaacsim.robot_motion.pink.examples` extension at `isaacsim/robot_motion/pink/examples/ik_controller/scenario.py`.

## Summary

This tutorial demonstrated:

1. **PinkIKController Setup**: Creating the controller with task costs and solver selection
2. **RobotState Creation**: Building estimated and setpoint states for the controller interface
3. **Controller Lifecycle**: Using `reset()` and `forward()` for closed-loop IK
4. **QP Solver Selection**: Choosing between `osqp`, `clarabel`, and other backends
5. **Task Access**: Modifying task costs at runtime

The `PinkIKController` provides reactive, task-based inverse kinematics that integrates with the Motion Generation API.

### Next Steps

- [Multi-Task tutorial](Robot_Simulation.md) - Combining weighted tasks for complex behaviors
- [cuMotion RMPflow tutorial](Robot_Simulation.md) - GPU-accelerated reactive control with obstacle avoidance
- [PINK documentation](https://stephane-caron.github.io/pink/) - Full task, limit, and barrier API reference

---

<!-- page: pink/tutorial_multi_task | Multi-Task Tutorial -->

# Multi-Task Tutorial

This tutorial demonstrates how to combine multiple weighted PINK tasks for more complex IK behaviors. You’ll learn how task weights control the trade-off between competing objectives and how to add safety barriers.

By the end of this tutorial, you’ll understand:

- How to combine `FrameTask`, `PostureTask`, and `DampingTask`
- How task cost weights affect the IK solution
- How to add extra tasks and barriers to `PinkIKController`
- How to use `SelfCollisionBarrier` for collision avoidance

**Prerequisites**

- Review the [Robot Configuration tutorial](Robot_Simulation.md) to understand robot loading.
- Review the [IK Controller tutorial](Robot_Simulation.md) to understand the basic controller workflow.

To follow along with the tutorial, run your Isaac Sim instance. Then open **Window > Extensions**, search for **PINK Examples** (`isaacsim.robot_motion.pink.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. The **Multi-Task** example provides an interactive demonstration with runtime cost-weight adjustment.

## Task Composition

PINK solves a single QP that combines all tasks into a weighted least-squares objective:

\[\min_{v} \sum_{\text{task } e} \| J_e(q) \, v + \alpha \, e(q) \|^2_{W_e}\]

where \(v\) is the joint velocity, \(J_e\) is the task Jacobian, \(e(q)\) is the task error, \(\alpha\) is the gain, and \(W_e = \text{diag}(\text{cost})\) is the weight matrix. Higher cost means the solver tries harder to satisfy that task.

The key insight is that tasks **compete** when they cannot all be satisfied simultaneously. Cost weights determine which tasks take priority.

## Using Multiple Tasks with PinkIKController

The `PinkIKController` manages a `FrameTask` and optional `PostureTask` internally. To add more tasks, pass them via the `extra_tasks` parameter:

```python
import pink.tasks
from isaacsim.robot_motion.pink import PinkIKController, load_pink_supported_robot

pink_robot = load_pink_supported_robot("franka")

# Create a DampingTask to minimize joint velocities
damping_task = pink.tasks.DampingTask(cost=1e-4)

controller = PinkIKController(
    pink_robot=pink_robot,
    robot_joint_space=articulation.dof_names,
    robot_site_space=["panda_hand"],
    tool_frame="panda_hand",
    position_cost=1.0,
    orientation_cost=1.0,
    posture_cost=1e-3,
    extra_tasks=[damping_task],
    dt=1.0 / 60.0,
)
```

## Understanding Cost Weights

The cost values are in **normalized units** that allow comparing position errors (meters) with orientation errors (radians) and joint errors (radians):

- **Position cost** `[cost/m]`: How much each meter of position error costs
- **Orientation cost** `[cost/rad]`: How much each radian of orientation error costs
- **Posture cost** `[cost/rad]`: How much each radian of joint deviation from the target posture costs
- **Damping cost** `[cost*s/rad]`: How much each radian/second of joint velocity costs

Example trade-offs:

```python
# Prioritize position accuracy, ignore orientation
controller = PinkIKController(
    ...,
    position_cost=10.0,
    orientation_cost=0.0,
    posture_cost=1e-3,
    dt=1.0 / 60.0,
)

# Smooth motion with loose tracking
controller = PinkIKController(
    ...,
    position_cost=0.5,
    orientation_cost=0.5,
    posture_cost=1e-2,
    extra_tasks=[pink.tasks.DampingTask(cost=1e-2)],
    dt=1.0 / 60.0,
)
```

## Updating Costs at Runtime

Task costs can be modified at runtime without recreating the controller:

```python
# Adjust frame task costs
controller.get_frame_task().set_position_cost(2.0)
controller.get_frame_task().set_orientation_cost(0.0)

# Adjust posture cost
posture = controller.get_posture_task()
if posture is not None:
    posture.cost = 1e-1

# Adjust extra tasks directly
damping_task.cost = 1e-3
```

The Multi-Task example extension provides UI indicators for adjusting these weights interactively.

## Adding Self-Collision Barriers

PINK supports control barrier functions (CBFs) that enforce safety constraints. The most common is `SelfCollisionBarrier`, which prevents the robot from colliding with itself.

First, load the robot with collision geometry enabled:

```python
from isaacsim.robot_motion.pink import load_pink_robot

pink_robot = load_pink_robot(
    urdf_path="/path/to/robot.urdf",
    srdf_path="/path/to/robot.srdf",  # collision pair exclusions
    build_collision_model=True,
)
```

Then pass the barrier to the controller:

```python
from pink.barriers import SelfCollisionBarrier

barrier = SelfCollisionBarrier(
    n_collision_pairs=10,    # number of closest pairs to monitor
    d_min=0.02,              # minimum allowed distance (meters)
    safe_displacement_gain=1.0,
)

controller = PinkIKController(
    pink_robot=pink_robot,
    robot_joint_space=articulation.dof_names,
    robot_site_space=["panda_hand"],
    tool_frame="panda_hand",
    extra_barriers=[barrier],
    dt=1.0 / 60.0,
)
```

**Note**

Self-collision barriers require the robot to be loaded with `build_collision_model=True` and an SRDF file for best results. Without an SRDF, all collision pairs (including adjacent links) will be checked, which may cause the solver to be overly conservative.

## Other Available Tasks

PINK provides additional task types that can be passed via `extra_tasks`:

- `RelativeFrameTask` - Regulate pose of one frame relative to another (e.g., bimanual coordination)
- `ComTask` - Track center-of-mass position (useful for humanoids)
- `JointCouplingTask` - Enforce linear relationships between joints (e.g., coupled fingers)
- `JointVelocityTask` - Track reference joint velocities
- `LowAccelerationTask` - Minimize joint accelerations for smoother motion
- `LinearHolonomicTask` - General linear equality constraint

Refer to the [PINK documentation](https://stephane-caron.github.io/pink/) for full API details on each task type.

## Updating Extra Task Targets with pre_step_callback

The controller automatically updates targets for its managed `FrameTask` (from `setpoint_state.sites`) and `PostureTask` (from `setpoint_state.joints`). Extra tasks are **not** auto-updated, tasks like `DampingTask` or `JointCouplingTask` that have fixed or no targets work as-is, but tasks that need per-step target updates require the `pre_step_callback` parameter.

Some tasks may need per-step updates because their targets change over time:

- `ComTask` – if the desired center-of-mass follows a trajectory, the target must be set each step
- `RelativeFrameTask` – to maintain the current relative pose between two frames as the robot moves, the target must be refreshed from the live configuration each step
- `LowAccelerationTask` – requires `set_last_integration(v_prev, dt)` each step to know the previous velocity

The callback is invoked during each `forward()` call, after the configuration is updated from the estimated state but before `solve_ik` runs. It receives the current PINK `Configuration` and the `setpoint_state`:

```python
from pink.tasks import RelativeFrameTask, ComTask

relative_task = RelativeFrameTask(
    "left_hand", "right_hand",
    position_cost=1.0, orientation_cost=0.5,
)
com_task = ComTask(cost=0.1)

def update_targets(configuration, setpoint_state):
    relative_task.set_target_from_configuration(configuration)
    com_task.set_target(desired_com_position)

controller = PinkIKController(
    pink_robot=pink_robot,
    robot_joint_space=articulation.dof_names,
    robot_site_space=["panda_hand"],
    tool_frame="panda_hand",
    extra_tasks=[relative_task, com_task],
    pre_step_callback=update_targets,
    dt=1.0 / 60.0,
)
```

The callback has full access to the `Configuration` object, which provides forward kinematics, Jacobians, and frame placements, required to compute task-specific targets.

## Other Available Barriers

Beyond self-collision, PINK provides:

- `PositionBarrier` - Keep a frame’s position within axis-aligned bounds
- `BodySphericalBarrier` - Maintain minimum distance between two robot frames

These are passed to `PinkIKController` via the `extra_barriers` parameter.

## Additional Limits

By default, PINK automatically creates `ConfigurationLimit` and `VelocityLimit` from the Pinocchio model (which reads them from the URDF joint limits). For additional constraints, use the `extra_limits` parameter:

- `AccelerationLimit` - Bound joint accelerations
- `FloatingBaseVelocityLimit` - Clamp base twist for floating-base robots

## Summary

This tutorial demonstrated:

1. **Task Composition**: Combining `FrameTask`, `PostureTask`, and `DampingTask`
2. **Cost Weights**: How weights control the trade-off between competing tasks
3. **Runtime Tuning**: Modifying task costs without recreating the controller
4. **Self-Collision Barriers**: Using `SelfCollisionBarrier` for safety
5. **Pre-Step Callback**: Updating extra task targets via `pre_step_callback` for tasks that need per-step updates
6. **Additional Tasks**: Overview of all available PINK task, barrier, and limit types

The multi-task architecture provides a flexible, extensible framework for specifying complex IK behaviors through weighted objectives and safety constraints.

### Next Steps

- [cuMotion Integration](Robot_Simulation.md) - GPU-accelerated motion planning with obstacle avoidance
- [PINK documentation](https://stephane-caron.github.io/pink/) - Full API reference for tasks, limits, and barriers
