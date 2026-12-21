# Examples

Source: Isaac Sim 6.0.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.0.0/)

- Examples
- Interactive Examples Reference Table
- Standalone Examples Reference List
- Franka Pick and Place Example

<!-- page: introduction/examples | Examples -->

# Examples

Isaac Sim provides a library of examples and demos that serves as a showcase of Isaac Sim capabilities and a learning resource for developing your own projects. Some are [Interactive Examples](Examples.md) that can be opened while the simulator is open, some are [Standalone Examples](Examples.md) for running Isaac Sim from the command line using the [Standalone workflow](Workflows.md).

## Interactive Examples

Interactive examples can be found by going to the top Menu Bar and clicking **Window > Examples > Robotics Examples**. A browser should appear on the bottom left of the screen, in the same space as the **Content** browser. Click on the **Robotics Examples** tab to bring the browser into view.

The examples are organized into categories shown on the left hand panel. Click through the categories and subcateogries to see the examples inside each. Click on the example thumbnail in the main browser window to load the interactive GUI on the right hand panel of the browser. Expand the **Information** tab to reveal the summary and instructions for the example.

| Ref # | Function | Action |
| --- | --- | --- |
| 1 | Category Menu | Click on the category to see the included examples |
| 2 | Example | Click on the example to open the interactive GUI on the left hand panel, click again to refresh and reload the example |
| 3 | Information Window | Expand to see the summary and instructions for the example |
| 4 | Controls | Expand to see the buttons for running the example |
| 5 | Links | Quick Access to source code, source folder, and documentation |

## Standalone Examples

In addition to the interactive examples, Isaac Sim also provides standalone examples that can be run from the command line. These examples are located in the **<isaac_sim_root_dir>/standalone_examples** directory.

To run an example:

1. Navigate to your *<isaac_sim_root_dir>*.
2. Run the example script using `./python.sh` for Linux or `python.bat` for Windows.

For example, to run the `hello_world` example, navigate to the `<isaac_sim_root_dir>` and run the following command:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.simulation_app/hello_world.py
```

**Windows**

```bash
python.bat standalone_examples\api\isaacsim.simulation_app\hello_world.py
```

## Physics Examples

- [PhysX examples](https://docs.omniverse.nvidia.com/extensions/latest/ext_physics.html#explore-physics-demos)
- [Warp examples](https://nvidia.github.io/warp/)

---

<!-- page: introduction/menu_examples | Interactive Examples Reference Table -->

# Interactive Examples Reference Table

| Menu Items | Action |
| --- | --- |
| Sensors | Examples showing different ways of sensing the environment. |
| - LIDAR | See [PhysX SDK lidar sensor example](Sensors.md) docs for more details. |
| - Custom Pattern Range Sensor | See [PhysX SDK generic sensor example](Sensors.md) docs for more details. |
| - IMU | See [IMU sensor](Sensors.md) docs for more details. |
| - Contact | See [Contact sensor](Sensors.md) docs for more details. |
| Input Devices | Examples using different HIDs. |
| - Kaya Gamepad | Connect to Gamepad using OmniGraph to control a Kaya robot. |
| - OmniGraph Keyboard | Connect to Keyboard using OmniGraph. |
| Manipulation | Examples showing different manipulation tools in Isaac Sim. |
| - Follow Target | Example showing a UR10 robot arm following a target and avoiding obstacles using RMPflow controllers. |
| - Path Planning | Franka robot planning collision-free paths using cuMotion’s graph-based motion planner with wall obstacles. |
| - Bin Filling | Example showing UR10 filling bins using suction grippers. |
| - Replay Follow Target | Example of saving and replaying joint trajectories using a FrankaPanda arm. |
| - Surface Gripper | See the [Surface Gripper Extension](Robot_Simulation.md) docs for more details. |
| - Pick and Place | See the [Franka Pick and Place Example](Examples.md) docs for more details. |
| - UR10 Follow Target | Example showing a UR10 robot arm following a target using damped least square, pseudoinverse, transpose, and single value decomposition (SVD) inverse kinematics solvers. |
| Multi-Robot | Examples showing heterogeneous robot scenes. |
| - Robo Party | A demonstration of running multiple different robots (Kaya, FrankaPanda, UR10, Jetbot) with the same controller. |
| - Robo Factory | A demonstration of running multiple FrankaPanda robots with different controllers. |
| General | Examples showing general use cases. |
| - Hello World | Base Sample that can be used as template extension. |
| Policy | Examples showing deploying learned policies on robots. |
| - Quadruped | See the [Reinforcement Learning Policies Examples in Isaac Sim](Robot_Simulation.md) for more details. Uses the Bostondynamics Spot. |
| - Humanoid | See the [Reinforcement Learning Policies Examples in Isaac Sim](Robot_Simulation.md) for more details. Uses the Unitree H1. |
| - Franka | See the [Reinforcement Learning Policies Examples in Isaac Sim](Robot_Simulation.md) for more details. Uses the Franka Panda robot. |
| Cortex | Examples of Cortex |
| - UR10 Palletizing | See the [Randomization in Simulation – UR10 Palletizing](Synthetic_Data_Generation.md) docs for more details. |
| - Franka Cortex Examples | See the [Walkthrough: Franka Block Stacking](Digital_Twin.md) docs for more details. |
| Import Robots | Examples showing different ways of importing robots and assemblies. |
| - Carter URDF | Example of Carter robot imported from URDF. |
| - Franka URDF | Example of FrankaPanda robot imported from URDF. |
| - Kaya URDF | Example of Kaya robot imported from URDF. |
| - UR10 URDF | Example of UR10 robot imported from URDF. |
| Tutorials | Examples following the Quickstart Series |
| - Part I: Basics | Following the steps found in [Isaac Sim Basic Usage Tutorial](Quick_Tutorials.md). |
| - Part II: Robot | Following the steps found in [Basic Robot Tutorial](Quick_Tutorials.md). |

---

<!-- page: introduction/standalone_examples_list | Standalone Examples Reference List -->

# Standalone Examples Reference List

This page provides a list of [standalone examples](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/docs/source/standalone_examples_list.html) available in the Isaac Sim.

These examples are designed to demonstrate various features and functionalities of the platform, allowing users to explore and control Isaac Sim through Python.

- [Standalone Examples](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/py/docs/source/standalone_examples_list.html)

---

<!-- page: examples/manipulation_franka_pick_place | Franka Pick and Place Example -->

# Franka Pick and Place Example

## Overview

The Franka pick-and-place example demonstrates a simple, linear action sequence for robotic manipulation. This example shows how to send and retrieve actions, sequence them together, and can serve as a guide for implementing different action sequences.

## Learning Objectives

This example demonstrates how to:

- Set up a Franka robot with gripper in Isaac Sim
- Implement a linear pick and place sequence
- Control robot movements and gripper actions
- Sequence multiple actions together in a simple workflow
- Use the example as a foundation for more complex manipulation tasks

## Code Structure

The Franka pick-and-place example follows a simple, direct code structure:

```text
# Interactive Example
isaacsim.examples.interactive/franka_pick_place_interactive.py
↓
isaacsim.robot.experimental.manipulators.examples/franka/pick_place.py (single script)

# Standalone Example
standalone_examples/api/isaacsim.robot.experimental.manipulators/franka/pick_place.py
↓
isaacsim.robot.experimental.manipulators.examples/franka/pick_place.py (single script)
```

## How to Run the Examples

### Interactive Example

1. Open Isaac Sim
2. Go to **Window > Examples > Robotics Examples**
3. Navigate to **Manipulation > Franka Pick Place**
4. Click **LOAD** to open the scene
5. Use the following controls:
   - **START PICK PLACE**: Start the pick and place sequence
   - **RESET**: Reset the world to initial state

### Standalone Example

To run the standalone example from the command line:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot.experimental.manipulators/franka/pick_place.py
```

**Windows**

```bash
.\python.bat standalone_examples\api\isaacsim.robot.experimental.manipulators\franka\pick_place.py
```

## What the Example Does

The Franka pick and place example demonstrates:

1. **Robot Setup**: Initializes a Franka robot with gripper
2. **Scene Creation**: Sets up a cube to be picked up and a target location
3. **Pick Sequence**:
   - Moves to pre-grasp position
   - Opens gripper
   - Moves to grasp position
   - Closes gripper
4. **Place Sequence**:
   - Moves to pre-place position
   - Moves to place position
   - Opens gripper to release object
   - Moves slightly upward along the Z-axis

This linear sequence shows the fundamental building blocks of robotic manipulation tasks.

## Next Steps and Further Reading

This example demonstrates a very simplistic approach to task execution. For more sophisticated operations, consider exploring:

- **Cortex**: Isaac Sim’s task orchestrator for complex, multi-step robotic operations
- **State Machines**: Implement more complex task logic
- **Task Planning**: Use advanced planning algorithms for complex manipulation sequences
- **Task and Motion Planning**: Advanced algorithms for complex manipulation scenarios

**Related Documentation:**

- [Walkthrough: Franka Block Stacking](Digital_Twin.md) - Advanced Franka examples using Cortex
- [RMPflow](Robot_Simulation.md) - Motion generation with RMPFlow

The current example serves as an excellent starting point for understanding the basics of robotic manipulation in Isaac Sim before moving to more complex implementations.
