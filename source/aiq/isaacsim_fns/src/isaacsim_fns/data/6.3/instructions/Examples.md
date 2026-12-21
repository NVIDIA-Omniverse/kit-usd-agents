# Examples

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Examples
- Interactive Examples Reference Table
- Standalone Examples Reference List
- Franka Pick and Place Example

<!-- page: introduction/examples | Examples -->

# Examples

Isaac Sim provides a library of examples and demos that serves as a showcase of Isaac Sim capabilities and a learning resource for developing your own projects. Some are [Interactive Examples](Examples.md) that can be opened while the simulator is open, some are [Standalone Examples](Examples.md) for running Isaac Sim from the command line using the [Standalone workflow](Workflows.md).

Use the examples from the same simulator package or source revision. See [Cross-product compatibility](Installation.md) before combining examples with a different release or Isaac Lab policy.

## Interactive Examples

Interactive examples can be found by going to the top Menu Bar and clicking **Window > Browsers > Robotics Examples**. A browser should appear on the bottom left of the screen, in the same space as the **Content** browser. Click on the **Robotics Examples** tab to bring the browser into view.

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

## Physics examples

Open these browsers from the **Examples** section of **Window > Browsers** when their extensions are enabled:

- **Physics Examples**: [PhysX examples](https://docs.omniverse.nvidia.com/dev-guide/latest/programmer_ref/physics.html#physics-demo-scenes).
- **Warp Sample Scenes**: [Warp examples](https://nvidia.github.io/warp/).

---

<!-- page: introduction/menu_examples | Interactive Examples Reference Table -->

# Interactive Examples Reference Table

Open **Window > Browsers > Robotics Examples** to browse the following interactive examples.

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
| - Follow Target (cuMotion) | Example showing a Franka robot arm following a target and avoiding obstacles using RMPflow controllers. See [RMPflow Tutorial](Robot_Simulation.md) for more details. |
| - Graph Planner | Franka robot planning collision-free paths using cuMotion’s graph-based motion planner with wall obstacles. See [Graph-Based Motion Planner Tutorial](Robot_Simulation.md) for more details. |
| - Bin Filling | Example showing UR10 filling bins using suction grippers. |
| - Replay Follow Target | Example of saving and replaying joint trajectories using a FrankaPanda arm. |
| - Surface Gripper | See the [Surface Gripper Extension](Robot_Simulation.md) docs for more details. |
| - Franka Pick Place | See the [Franka Pick and Place Example](Examples.md) docs for more details. |
| - Follow Target (UR10) | Example showing a UR10 robot arm following a target using an RMPflow controller. |
| - UR10 Palletizing | Example showing a UR10 picking bins from a conveyor, flipping inverted bins, and stacking them on a pallet. |
| Multi-Robot | Examples showing heterogeneous robot scenes. |
| - RoboParty | A demonstration of running multiple robot types concurrently with their appropriate controllers. |
| - RoboFactory | A demonstration of multiple Franka robots performing stacking tasks concurrently. |
| General | Examples showing general use cases. |
| - Hello World | Base Sample that can be used as template extension. See [Hello World](Python_Scripting_and_Tutorials.md) for more details. |
| Policy | Examples showing deploying learned policies on robots. |
| - Quadruped | See the [Reinforcement Learning Policies Examples in Isaac Sim](Robot_Simulation.md) for more details. Uses the Bostondynamics Spot. |
| - Humanoid | See the [Reinforcement Learning Policies Examples in Isaac Sim](Robot_Simulation.md) for more details. Uses the Unitree H1. |
| - Franka | See the [Reinforcement Learning Policies Examples in Isaac Sim](Robot_Simulation.md) for more details. Uses the Franka Panda robot. |
| - MicroDuck Navigation | See the [Pollen Robotics MicroDuck Goal Navigation Example](Robot_Simulation.md) for more details. Uses the Pollen Robotics MicroDuck on Newton. |
| Import Robots | Examples showing different ways of importing robots and assemblies. |
| - Carter URDF | Example of Carter robot imported from URDF. |
| - Franka URDF | Example of FrankaPanda robot imported from URDF. |
| - Kaya URDF | Example of Kaya robot imported from URDF. |
| - UR10 URDF | Example of UR10 robot imported from URDF. See [Tutorial: Import URDF](Importers_and_Exporters.md) for more details. |
| Tutorials | Examples following the Quickstart Series |
| - Part I: Basics | Following the steps found in [Isaac Sim Basic Usage Tutorial](Quick_Tutorials.md). |
| - Part II: Robot | Following the steps found in [Basic Robot Tutorial](Quick_Tutorials.md). |

---

<!-- page: introduction/standalone_examples_list | Standalone Examples Reference List -->

# Standalone Examples Reference List

This page provides a list of [standalone examples](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/docs/api/source/standalone_examples_list.html) available in the Isaac Sim.

These examples are designed to demonstrate various features and functionalities of the platform, allowing users to explore and control Isaac Sim through Python.

- [Standalone Examples](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/docs/api/source/standalone_examples_list.html)

---

<!-- page: examples/manipulation_franka_pick_place | Franka Pick and Place Example -->

# Franka Pick and Place Example

Tutorial

## Overview

The Franka pick-and-place example uses RMPflow and measured robot state to move a cube between two locations. Its feedback-driven controller advances through approach, grasp, lift, place, release, and retreat phases.

## Learning Objectives

This example demonstrates how to:

- Set up a Franka robot and gripper in Isaac Sim.
- Generate collision-aware arm motion with RMPflow.
- Coordinate arm motion and gripper commands with measured completion conditions.
- Detect controller failures and phase timeouts.

## Code Structure

The interactive and standalone examples share the robot-independent pick-and-place controller:

```text
# Interactive Example
isaacsim.robot_motion.examples/manipulation/interactive/pick_place/pick_place_example.py
↓
isaacsim.robot_motion.examples/manipulation/pick_place_task.py
↓
isaacsim.robot_motion.examples/manipulation/controllers/pick_place.py

# Standalone Example
standalone_examples/api/isaacsim.robot_motion.examples/manipulation/pick_place.py
↓
isaacsim.robot_motion.examples/manipulation/controllers/pick_place.py
```

## How to Run the Examples

### Interactive Example

1. Open Isaac Sim
2. Go to **Window > Browsers > Robotics Examples**
3. Navigate to **Manipulation > Franka Pick Place**
4. Click **LOAD** to open the scene
5. Use the following controls:
   - **START PICK PLACE**: Start the pick and place sequence
   - **RESET**: Reset the world to initial state

### Standalone Example

To run the standalone example from the command line:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.examples/manipulation/pick_place.py --robot franka
```

**Windows**

```bash
.\python.bat standalone_examples\api\isaacsim.robot_motion.examples\manipulation\pick_place.py --robot franka
```

Use `--usd-path` to override the robot asset. Provide `--robot-config-dir` to use a matching custom cuMotion configuration. The `--urdf` and `--xrdf` filenames default to `robot.urdf` and `robot.xrdf`. See the [cuMotion Robot Configuration Tutorial](Robot_Simulation.md) to create these files.

## What the Example Does

The Franka pick-and-place example demonstrates:

1. **Robot setup**: Initializes a Franka robot and gripper.
2. **Scene creation**: Adds a cube and place target.
3. **Pick sequence**:
   - Moves above the cube.
   - Opens the gripper and descends to the grasp position.
   - Closes the gripper and verifies completion.
   - Lifts the cube.
4. **Place sequence**:
   - Moves above the target and descends.
   - Opens the gripper and verifies completion.
   - Retreats from the placed cube.

Each motion phase advances only after the measured tool pose remains within tolerance.

## Next Steps and Further Reading

For more sophisticated task execution, explore:

- **State Machines and/or Behavior Trees**: Implement the higher-level task logic, leaving lower-level details to dedicated controllers
- **Task Planning**: Use advanced planning algorithms for complex manipulation sequences
- **Task and Motion Planning**: Advanced algorithms for complex manipulation scenarios

**Related Documentation:**

- [State Machines for Robot Behavior](Robot_Simulation.md) - Reactive manipulation examples using state machines and behavior trees
- [RMPflow Tutorial](Robot_Simulation.md) - Motion generation with cuMotion RMPflow

Use this example as a starting point for feedback-driven manipulation workflows in Isaac Sim.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)
