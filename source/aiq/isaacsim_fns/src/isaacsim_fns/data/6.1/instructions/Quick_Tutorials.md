# Quick Tutorials

Source: Isaac Sim 6.1.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.1.0/)

- Isaac Sim Basics
- Isaac Sim Basic Usage Tutorial
- Basic Robot Tutorial
- Tutorial Table
- Setup and Simulate Robots
- Basic Stage and Robot Setup
- Setup a Manipulator
- Tuning and Optimization
- Sensor Simulation
- Develop and Integrate
- Top 5

<!-- page: introduction/quickstart_index | Isaac Sim Basics -->

# Isaac Sim Basics

If you are new to NVIDIA Isaac Sim, start here. The first two tutorials introduce the interface and basic robot interaction. The Python and Core API material then explains the available scripting methods and builds toward complete scripted simulations.

## Start with the Interface

Use the Basic Usage and Basic Robot tutorials to learn the user interface, add objects and robots, inspect properties, and run a simulation. Most GUI actions are also available through Python, and scenes created in the GUI can be saved as USD and loaded by a standalone script.

## Continue with Python and the Core API

Review [Standalone vs Interactive Python](Python_Scripting_and_Tutorials.md) before choosing a scripting method. Then explore the [Core Experimental API](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/py/docs/overview/experimental.html), [Core API Overview](Python_Scripting_and_Tutorials.md), and [Coding Style Guidelines](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/py/docs/overview/guidelines.html) before following the [Core API Tutorial Series](Python_Scripting_and_Tutorials.md) to create scenes, control robots and manipulators, coordinate multiple tasks, and add physics-ready props.

## For Beginners: Robot Setup Tutorials

If you are new to NVIDIA Isaac Sim and want to learn how to set up and rig robots, we **strongly recommend** exploring our comprehensive [Robot Setup Tutorials](Robot_Setup.md). These tutorials will teach you:

- How to set up environments and stages
- How to assemble and rig robots from basic shapes
- How to add joints, articulations, and sensors
- How to import and configure manipulators
- Advanced techniques for complex robot structures

The Robot Setup Tutorials are designed as a complete learning path that takes you from basic concepts to advanced robot rigging techniques. They are perfect for beginners who want to understand how to work with robots in Isaac Sim.

**Start here:** [Tutorial 1: Stage Setup](Robot_Setup.md)

## What’s Next

After completing Isaac Sim Basics or the Robot Setup Tutorials, explore these additional resources:

- **Examples and Demos:** Access a library of examples and demos in [Examples](Examples.md) to explore use-cases and capabilities of NVIDIA Isaac Sim
- **Available Assets:** Browse the [Assets](Isaac_Sim_Assets.md) section to see what assets are available to you
- **Gallery View:** Browse the [Learn Gallery](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html) for topic-specific tutorials, tool references, and developer guides

---

<!-- page: introduction/quickstart_isaacsim | Isaac Sim Basic Usage Tutorial -->

# Isaac Sim Basic Usage Tutorial

Tutorial

This tutorial covers the basics of Isaac Sim, including navigating the GUI, adding objects to the stage, looking up basic properties of objects, and running simulations.

In this tutorial, you will go from a blank stage to a moving robot using your choice of three different workflows. The purpose of including the three different workflows is to illustrate that Isaac Sim can be used in different ways depending on your needs.

You can review the scripts in both workflows to see how they differ. Comparing and contrasting can help you understand how to perform the exact same tasks:

- The **extension script** can be found in **Window > Examples > Robotics Examples**, then click on **Open Script** on the right upper corner of the browser.
- The **standalone script** can be found in the `<isaac-sim-root-dir>/standalone_examples/tutorials/` folder.

You can try the “hot-reloading” feature out by editing any of the scripts in the Extension examples. Save the file and see the changes reflected immediately without shutting down the simulator.

For a description of the available development methods, see [Development Methods](Workflows.md).

## Tutorial

There are three tabs for this tutorial, all three perform the same actions and reach the same outcome. Go through the full page under the same tab to learn about each workflow. Toggle between tabs to compare the different workflows or to perform the tutorial steps for your environment.

- GUI
- Extensions
- Standalone Python

**GUI**

Launch

1. Launch Isaac Sim from installation root folder.

   **Linux**

   ```bash
   cd ~/isaacsim
   ./isaac-sim.sh
   ```

   **Windows**

   ```bat
   cd C:\isaacsim
   isaac-sim.bat
   ```

   After the simulator is fully loaded, create a new scene:

2. From the top Menu Bar, click **File > New**. The first time you launch Isaac Sim, it may take a five - ten minutes to complete.

Add a Ground Plane

Add a ground plane to the scene:

1. From the top Menu Bar, click **Create > Physics > Ground Plane**.

Add a Light Source

You can add a light source to the scene to illuminate the objects in the scene. If you have a light source in the scene, but no object to reflect the light, the scene will still be dark.

Add a Distant Light source to the scene:

1. From the top Menu Bar, click **Create > Lights > Distant Light**.

Add a Visual Cube

A “visual” cube is a cube with no physics properties attached, for example, no mass, no collision. This cube will not fall under gravity or collide with other objects.

Add a cube to the scene:

1. From the top Menu Bar, click **Create > Shape > Cube**.
2. From the far left side of the UI locate the arrow icon and press **Play**. The cube does not do anything when simulation is running.

Move, Rotate, and Scale the Cube

Use the various gizmos on the left hand side toolbar to manipulate the cube.

1. Press “W” or click on the Move Gizmo to drag and move the cube. You can move it in only one axis by clicking on the arrows and drag, in two axes by clicking on the colored squares and drag, or in all three axes by clicking on the dot in the center of the gizmo and drag.
2. Press “E” or click on the Rotate Gizmo to rotate the cube.
3. Press “R” or click on the Scale Gizmo to scale the cube. You can scale it in one dimension by clicking on the the arrows and drag, two dimensions by clicking on the colored squares and drag, or in all three dimensions by clicking on the circle in the center of the gizmo and drag.
4. Press “esc” to deselect the cube.

For “Move” and “Rotate”, you can indicate if you are maneuvering in local or world coordinates. Click and hold on the gizmos to see the options.

You can make more precise modifications to the cube through its **Property** panel by typing in the exact numbers in the corresponding boxes. Click on the blue square next to the boxes to reset the values to default.

Add Physics and Collision Properties

Common physics properties are mass and inertia matrix, which are the properties that allow the object to fall under gravity. Collision Properties are the properties that allow the object to collide with other objects.

Physics and collision properties can be added separately, so you can have an object that collides with other objects but does not fall under gravity, or falls under gravity but does not collide with other objects. But in many cases, they are added together.

To add physics and collision properties to the cube:

1. Find the object (“/World/Cube”) on the stage tree and highlight it.
2. From the **Property** panel on the bottom right of the Workspace, click on the **Add** button and select **Physics** on the dropdown menu. This will show a list of properties that can be added to the object.
3. Select **Rigid Body with Colliders Preset** to add both physics and collision meshes to the object.
4. Press the **Play** button to see the cube fall under gravity and collide with the ground plane.

**Extension**

Launch

We will demonstrate the property of an Extension workflow using an existing Extension module called the “Script Editor”. The Script Editor allows the users to interact with the stage using Python. You will see that we will be mostly using the same Python APIs as in the Standalone Python workflow. The difference between the two workflows will become clear when we start to interact with the simulation timeline, especially in the [next tutorial](Quick_Tutorials.md).

Launch a fresh instance of Isaac Sim, go the top Menu Bar and click **Window > Script Editor**. The code snippets in this tab are sections from one runnable script and should be executed in order.

Add a Ground Plane

To add a ground plane using the interactive Python, copy paste the following snippet in the Script Editor and run it by clicking the **Run** button on the bottom.

```python
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import GroundPlane

stage_utils.create_new_stage()
GroundPlane("/World/GroundPlane", positions=[0, 0, 0])
```

Add a Light Source

You can add a light source to the scene to illuminate the objects in the scene. If you have a light source in the scene, but no object to reflect the light, the scene will still be dark.

1. Open a new tab in the Script Editor (**Tab > Add Tab**).
2. Add a light source by copy-pasting the following snippet in the Script Editor and running it.

```python
from isaacsim.core.experimental.objects import DistantLight

distant_light = DistantLight("/DistantLight")
distant_light.set_intensities(300)
```

Add a Visual Cube

A “visual” cube is a cube with no physics properties attached. No mass, no collision. This cube will not fall under gravity or collide with other objects. You can press **Play** to see that the cube does not do anything when the simulation is running.

1. Open a new tab in the Script Editor (**Tab > Add Tab**).
2. Add two cubes by copy-pasting the following snippet in the Script Editor and run it. We’ll keep one as visual-only, and add physics and collision properties to the other for comparison.

```python
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube

yellow_material = PreviewSurfaceMaterial("/Materials/yellow")
yellow_material.set_input_values("diffuseColor", [1.0, 1.0, 0.0])

cyan_material = PreviewSurfaceMaterial("/Materials/cyan")
cyan_material.set_input_values("diffuseColor", [0.0, 1.0, 1.0])

visual_cube = Cube(
    paths="/visual_cube",
    positions=[0, 0.5, 0.5],
    sizes=0.3,
)
visual_cube.apply_visual_materials(yellow_material)

test_cube = Cube(
    paths="/test_cube",
    positions=[0, -0.5, 0.5],
    sizes=0.3,
)
test_cube.apply_visual_materials(cyan_material)
```

Isaac Sim Core API are wrappers for raw USD and physics engine APIs. You can add a visual cube (without physics and color properties) using raw USD API. Notice that the raw USD API is more verbose, but gives you more control over each property.

```python
import omni.usd
from pxr import Gf, UsdGeom

stage = omni.usd.get_context().get_stage()

path = "/visual_cube_usd"
cube_geom = UsdGeom.Cube.Define(stage, path)
cube_prim = stage.GetPrimAtPath(path)
size = 0.5
offset = Gf.Vec3f(1.5, -0.2, 1.0)
cube_geom.CreateSizeAttr(size)
if not cube_prim.HasAttribute("xformOp:translate"):
    UsdGeom.Xformable(cube_prim).AddTranslateOp().Set(offset)
else:
    cube_prim.GetAttribute("xformOp:translate").Set(offset)
```

Add Physics and Collision Properties

Common physics properties are mass and inertia matrix, which are the properties that allow the object to fall under gravity. Collision Properties are the properties that allow the object to collide with other objects.

Physics and collision properties can be added separately, so that you can have an object that collides with other objects but does not fall under gravity, or falls under gravity but does not collide with other objects. But in many cases, they are added together.

With the core APIs, you can add a new cube with physics and collision by creating a cube and then applying rigid body and collision APIs.

```python
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim

red_material = PreviewSurfaceMaterial("/Materials/red")
red_material.set_input_values("diffuseColor", [1.0, 0.0, 0.0])

dynamic_cube = Cube(
    paths="/dynamic_cube",
    positions=[0, -1.0, 1.0],
    sizes=0.3,
    scales=[0.6, 0.5, 0.2],
)
dynamic_cube.apply_visual_materials(red_material)
RigidPrim(paths="/dynamic_cube")
GeomPrim(paths="/dynamic_cube", apply_collision_apis=True)
```

Alternatively, if you want to modify an existing object to have physics and collision properties, you can use the following snippet.

```python
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim

RigidPrim(paths="/test_cube")
GeomPrim(paths="/test_cube", apply_collision_apis=True)
```

Click the **Play** button to see the cubes fall under gravity and collide with the ground plane.

Move, Rotate, and Scale the Cube

Moving an object using core API:

```python
from isaacsim.core.experimental.prims import XformPrim

translate_offset = [1.5, 1.2, 1.0]
orientation_offset = [0.7, 0.7, 0, 1]
scale = [1, 1.5, 0.2]

cube_prim = XformPrim(paths="/test_cube")
cube_prim.set_world_poses(translate_offset, orientation_offset)
cube_prim.set_local_scales(scale)
```

Moving an object using raw USD API:

```python
import omni.usd
from pxr import Gf, UsdGeom

stage = omni.usd.get_context().get_stage()
cube_prim = stage.GetPrimAtPath("/visual_cube_usd")
translate_offset = Gf.Vec3f(1.5, -0.2, 1.0)
rotate_offset = Gf.Vec3f(90, -90, 180)  # Note this is in degrees.
scale = Gf.Vec3f(1, 1.5, 0.2)

if not cube_prim.HasAttribute("xformOp:translate"):
    UsdGeom.Xformable(cube_prim).AddTranslateOp().Set(translate_offset)
else:
    cube_prim.GetAttribute("xformOp:translate").Set(translate_offset)

if not cube_prim.HasAttribute("xformOp:rotateXYZ"):
    UsdGeom.Xformable(cube_prim).AddRotateXYZOp().Set(rotate_offset)
else:
    cube_prim.GetAttribute("xformOp:rotateXYZ").Set(rotate_offset)

if not cube_prim.HasAttribute("xformOp:scale"):
    UsdGeom.Xformable(cube_prim).AddScaleOp().Set(scale)
else:
    cube_prim.GetAttribute("xformOp:scale").Set(scale)
```

**Standalone Python**

Launch

The script that runs Part I, [Isaac Sim Basic Usage Tutorial](Quick_Tutorials.md), is located in `standalone_examples/tutorials/getting_started/getting_started.py`.

To run the script, open a terminal, navigate to the root of the Isaac Sim installation, and run the following command:

**Linux**

```bash
./python.sh standalone_examples/tutorials/getting_started/getting_started.py
```

**Windows**

```bash
python.bat standalone_examples\tutorials\getting_started\getting_started.py
```

Code Explained

**Add a Ground Plane**

The lines inside `getting_started.py` that are relevant to adding a ground plane to the scene are below.

```python
from isaacsim.core.experimental.objects import GroundPlane

GroundPlane("/World/GroundPlane", positions=[0, 0, 0])
```

**Add a Light Source**

You can add a light source to the scene to illuminate the objects in the scene. If you have a light source in the scene, but no object to reflect the light, the scene will still be dark.

The lines inside `getting_started.py` that add a Distant Light are:

```python
from isaacsim.core.experimental.objects import DistantLight

distantLight = DistantLight("/DistantLight")
distantLight.set_intensities(300)
```

**Add a Visual Cube**

A “visual” cube is a cube with no physics properties attached. No mass, no collision. This cube will not fall under gravity or collide with other objects. You can press **Play** to see that the cube does not do anything when the simulation is running.

The lines inside `getting_started.py` that add a visual cube to the scene are:

```python
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube

yellow_material = PreviewSurfaceMaterial("/Materials/yellow")
yellow_material.set_input_values("diffuseColor", [1.0, 1.0, 0.0])

visual_cube = Cube(
    paths="/visual_cube",
    positions=[0, 0.5, 1.0],
    sizes=0.3,
)
visual_cube.apply_visual_materials(yellow_material)
```

**Add Physics and Collision Properties**

Common physics properties are mass and inertia matrix, which are the properties that allow the object to fall under gravity. Collision properties are the properties that allow the object to collide with other objects.

Physics and collision properties can be added separately, so you can have an object that collides with other objects but does not fall under gravity, or falls under gravity but does not collide with other objects. But in many cases, they are added together.

With the experimental APIs, you spawn a cube with `Cube`, then apply rigid body and collision by wrapping the prim with `RigidPrim` and `GeomPrim`. The script creates a cube at `/dynamic_cube` and then applies physics and collision to it:

```python
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim

cyan_material = PreviewSurfaceMaterial("/Materials/cyan")
cyan_material.set_input_values("diffuseColor", [0.0, 1.0, 1.0])

cube = Cube(
    paths="/dynamic_cube",
    positions=[0, -0.5, 1.5],
    sizes=0.3,
)
cube.apply_visual_materials(cyan_material)
RigidPrim(paths="/dynamic_cube")
GeomPrim(paths="/dynamic_cube", apply_collision_apis=True)
```

Move, Rotate, and Scale the Cube

The snippet below shows the lines that moved the objects in the scene using the core API.

```python
translate_offset = [1.5, 1.2, 1.0]
orientation_offset = [0.7, 0.7, 0, 1]  # quaternion wxyz
scale = [1, 1.5, 0.2]

cube_prim = XformPrim(paths="/visual_cube")
cube_prim.set_world_poses(translate_offset, orientation_offset)
cube_prim.set_local_scales(scale)
```

Save your work.

You can now proceed to [the next tutorial](Quick_Tutorials.md).

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: introduction/quickstart_isaacsim_robot | Basic Robot Tutorial -->

# Basic Robot Tutorial

Tutorial

This tutorial describes how to add a robot to the stage, move the robot, and examine the robot.

You must complete the previous [Isaac Sim Basic Usage Tutorial](Quick_Tutorials.md) before starting this one.

## Tutorial

**GUI**

Add a robot to Stage

1. Start with a new stage, **File > New Stage**.
2. Add robot to the scene, from the top Menu Bar, click **Create > Robots > Franka Emika Panda Arm**.

Examine the robot

Use the Physics Inspector to examine the robot’s joint properties.

1. Go to **Tools > Physics > Physics Inspector**. A window opens on the right.
2. Select Franka to inspect. The window will populate the joint information, such as the upper and lower limits as well as its default position by default.
3. Click on the hamburger icon on the top right to see more options, such as the joint stiffness and damping.
4. Optionally, make any changes to these values to see the robot move on the Stage corresponding to the change. A green check mark will appear.
5. To commit the changes to be the new default values for the robot, click the green check mark.

Control the Robot

The GUI-based robot controllers are inside the Omniverse visual programming tool, OmniGraphs. There are more involved tutorials about OmniGraph in the [OmniGraph](Omnigraph.md) section. For the purpose of this tutorial, we will generate the graph using a shortcut tool, and then examine the graph in the OmniGraph editor.

1. Open the graph generator by going to **Tools > Robotics > OmniGraph Controllers > Joint Position**.
2. In the newly appeared **Articulation Position Controller Inputs** popup window, click **Add** for the **Robot Prim** field.
3. Select **Franka** as the Target.
4. Click **OK** to generate the graph.

To move the robot:

1. In the Stage tab to the upper right, select **Graph > Position_Controller**.
2. Select the **JointCommandArray** node. You can do this by either selecting the node on the Stage tree, or selecting the node in the graph editor.
3. In the **Property** tab to the lower right, you can see the joint command values. The **Inputs** under the **Construct Array Node** correspond to joints on the robot, starting with the base joint.
4. Press **Play** to start the simulation.
5. Click+hold+drag various value fields or type different values to see the robot arm change position.

To visualize the generated graph:

1. Open an graph editor window, **Window > Graph Editors > Action Graph**. The editor window opens in the tab below the Viewport tab that contains the robot.
2. Pull up the newly opened browser tab.
3. Click **Edit Action Graph** that is in the middle of the graph editor window.
4. Select the only existing graph on the list.
5. Select an array and review the **Stage** and **Property** tabs to see the values associated with each array node.
6. Select the **Articulation Controller** object in the graph to review its properties.

**Extension**

Add a robot to Stage

Start with a new Stage (File > New). To add a robot to the scene, copy-paste the following code snippet into the Script Editor and run it.

```python
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.storage.native import get_assets_root_path

assets_root_path = get_assets_root_path()
asset_path = assets_root_path + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
stage_utils.add_reference_to_stage(usd_path=asset_path, path="/World/Arm")

arm_transform = XformPrim("/World/Arm")
arm_transform.set_world_poses(positions=[0.0, 1.0, 0.0])

arm_handle = Articulation("/World/Arm")
```

Examine the robot

Isaac Sim Core API has many function calls to retrieve information about the robot. Here are some examples for finding the number of joints and the joint names, various joint properties, and joint states.

Open a new tab in the Script Editor, copy-paste the following code snippet. This can only be run after the previous adding robot step, where `arm_handle` has already been established. Press **Play** before running the snippet. Physics must be running for these commands to work.

```python
# Requires physics running (Press Play first). arm_handle from add_franka_to_stage snippet.
print("Number of joints:", arm_handle.num_dofs)
print("Joint names:", arm_handle.dof_names)
positions = arm_handle.get_dof_positions()
print("Joint positions:", positions)
```

Notice when you pressed “Run”, it only prints the state once, even if the simulation is running. You would have to keep pressing “Run” if you want to see more recent states. If you want to see the information printed at every physics step, you would need to insert these commands into a physics callback that runs at each physics step. We will go more in depth on how time stepping works in the next section [Development Methods](Workflows.md).

To insert the commands into a physics callback, run the following snippet in a separate tab in the Script Editor.

```python
from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager


def print_joint_positions_callback(dt, context):
    positions = arm_handle.get_dof_positions()
    print("Joint positions:", positions)


# Store callback_id to remove later if needed
callback_id = SimulationManager.register_callback(print_joint_positions_callback, IsaacEvents.POST_PHYSICS_STEP)
```

Start the simulation by pressing **Play**, then run the snippet. You should see the information printed at every physics step in the terminal.

If printing at every physics step is no longer necessary, you can remove the physics callback by running the following snippet. Use the `callback_id` that was returned when you registered the callback.

```python
from isaacsim.core.simulation_manager import SimulationManager

# callback_id was returned when registering the callback
SimulationManager.deregister_callback(callback_id)
```

Control the Robot

There are many ways to control the robot in Isaac Sim. The lowest level is sending direct joint commands to set position, velocity, and efforts. Here is an example of how to control the robot using the Articulation API at the joint level.

Open a new tab in the Script Editor, copy-paste the following code snippet. This can only be run after the previous “Add a robot to Stage” step, where `arm_handle` has already been established. Press **Play** before running the snippet. Physics must be running for these commands to work. The snippet sets the Franka arm to a target pose. If you have added the print-state callback above, you should see the printed joint values change as the robot moves.

```python
# Move arm to a target pose. arm_handle from add_franka_to_stage snippet.
# Franka has 9 DOFs: 7 arm joints + 2 finger joints
arm_handle.set_dof_positions([-1.5, 0.0, 0.0, -1.5, 0.0, 1.5, 0.5, 0.04, 0.04])

# To reset to default pose:
# arm_handle.set_dof_positions([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04, 0.04])
```

Similar to the examine snippet above, `set_dof_positions` here is executed once when you press “Run”. If you wish to send commands at every physics step, you would need to insert these commands into a physics callback that runs at each physics step.

**Standalone Python**

The script that runs this tutorial is located in `standalone_examples/tutorials/getting_started/getting_started_robot.py`. To run the script, open a terminal, navigate to the root of the Isaac Sim installation, and run the following command:

**Linux**

```bash
./python.sh standalone_examples/tutorials/getting_started/getting_started_robot.py
```

**Windows**

```bash
python.bat standalone_examples\tutorials\getting_started\getting_started_robot.py
```

Code Explained

The `getting_started_robot.py` script sets up the scene and adds robots to the stage using the same core API as the Extension workflow. It imports the necessary modules, adds the ground plane and a distant light, sets the camera view, then adds two robots (a Franka arm and a Nova Carter) to the scene.

The notable differences between the Extension workflow and Standalone Python are:

**Starting the Simulator at the top**

The standalone script starts the simulation app and sets up the stage (create new stage, ground plane, add Franka and Carter). The following snippet illustrates the pattern: starting the app, then using the experimental API to create the stage and add the robot.

```python
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import GroundPlane
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.storage.native import get_assets_root_path

assets_root_path = get_assets_root_path()
stage_utils.create_new_stage()
GroundPlane("/World/GroundPlane", positions=[0, 0, 0])

asset_path = assets_root_path + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
stage_utils.add_reference_to_stage(usd_path=asset_path, path="/World/Arm")
arm_transform = XformPrim("/World/Arm")
arm_transform.set_world_poses(positions=[0.0, 1.0, 0.0])
arm = Articulation("/World/Arm")
```

**Stepping the simulation explicitly**

At the bottom of the script, a loop calls `SimulationManager.step()` and `RenderingManager.render()` every iteration to advance physics and rendering. The script runs for 4 cycles; in each cycle the arm and the car move or stop, and the car’s joint positions are printed at every physics step in the last cycle.

```python
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager

# Move the arm
arm.set_dof_positions([-1.5, 0.0, 0.0, -1.5, 0.0, 1.5, 0.5, 0.04, 0.04])

for _ in range(100):
    SimulationManager.step()
    RenderingManager.render()
    simulation_app.update()
    # Print joint positions at every physics step
    joint_positions = arm.get_dof_positions()
    print("Joint positions:", joint_positions)
```

The `get_dof_positions` and `set_dof_positions` functions are the same as those used in the Extension workflow. Because stepping is explicit in standalone, these commands sit inside the loop and run every physics step by default. This is the main difference between the Extension and Standalone Python workflows. See the next section [Development Methods](Workflows.md) for more details.

Save your work.

The next set of recommend tutorials are the GUI reference [Robot Setup Tutorials Series](Robot_Setup.md).

Or, you can continue to the next section to explore use-cases and capabilities of NVIDIA Isaac Sim by accessing a library of examples and demos in [Examples](Examples.md).

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: introduction/tutorial_list | Tutorial Table -->

# Tutorial Table

## Tutorial Collections

The following tutorial collections are available in Isaac Sim:

| Tutorial or Series | Description |
| --- | --- |
| [Core API Tutorial Series](Python_Scripting_and_Tutorials.md) | Introductory tutorials for using the Isaac Sim Core Python API to manipulate the simulation environment and control robots |
| [Robot Setup Tutorials](Robot_Setup.md) | Introductory tutorials for assembling robots in Isaac Sim and asset optimization |
| [Importer and Exporter Tutorials](Importers_and_Exporters.md) | Tutorials for importing URDF, MJCF, and ShapeNet assets and exporting URDF. |
| [Isaac Lab Tutorials](Isaac_Lab.md) | Reinforcement Learning tutorials in Isaac Sim |
| [ROS Tutorial Series](ROS_2.md) | ROS 2 bridge and integration tutorials with Isaac Sim |
| [Synthetic Data Generation Tutorials](Synthetic_Data_Generation.md) | Synthetic data generation tutorials with Isaac Sim |
| [Sensor Tutorials](Sensors.md) | Tutorials for using RTX and PhysX sensors in Isaac Sim |
| [Robot Motion Tutorial Series](Robot_Simulation.md) | Tutorials for motion generation and robot behavior programming in Isaac Sim |
| [OmniGraph Tutorials](Omnigraph.md) | Tutorials for using the OmniGraph to create and edit graphs in Isaac Sim |

---

<!-- page: learn/build_and_simulate_robots | Setup and Simulate Robots -->

# Setup and Simulate Robots

Choose a module for importing assets, configuring robots, running simulations, and generating robot motion.

---

<!-- page: learn/basic_stage_and_robot_setup | Basic Stage and Robot Setup -->

# Basic Stage and Robot Setup

Tutorial

Set up a physics-ready stage, assemble and articulate a basic robot, add a camera, and rig a wheeled robot.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: learn/setup_a_manipulator | Setup a Manipulator -->

# Setup a Manipulator

Tutorial

Import, configure, and generate motion configuration for a manipulator, then run a pick-and-place example.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: learn/tuning_and_optimization | Tuning and Optimization -->

# Tuning and Optimization

Tutorial

Tune joint drives, optimize robot assets, and identify and validate system parameters.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/learn/gallery_view.html)

---

<!-- page: learn/sensors_and_physics | Sensor Simulation -->

# Sensor Simulation

Choose a module for camera, RTX, or physics-based sensor simulation and authoring.

---

<!-- page: learn/develop_and_integrate | Develop and Integrate -->

# Develop and Integrate

Choose a module for extending Isaac Sim, automating workflows, connecting external systems, or debugging code.

---

<!-- page: workflows/top_5/index | Top 5 -->

# Top 5
