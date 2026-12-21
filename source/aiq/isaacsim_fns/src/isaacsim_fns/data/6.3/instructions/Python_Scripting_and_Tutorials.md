# Python Scripting and Tutorials

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Standalone vs Interactive Python
- Core API Overview
- Core API Tutorial Series
- Hello World
- Hello Robot
- Adding a Manipulator Robot
- Adding Multiple Robots
- Multiple Robot Scenarios
- Adding Props
- Python Scripting and Tutorials
- Python Environment
- Scene Setup Snippets and Examples
- Util Snippets
- Robot Simulation Snippets

<!-- page: python_scripting/python_scripting_concepts | Standalone vs Interactive Python -->

# Standalone vs Interactive Python

Developer Reference

Python scripting in NVIDIA Isaac Sim can be done in two ways: standalone and interactive. Standalone Python scripts are executed from the command line and are used to automate tasks or run simulations. Interactive Python scripts are executed in the Python console and are used to explore the NVIDIA Isaac Sim API and test code snippets. Both types of scripts can be used to create custom extensions, such as new robot controllers or sensors, and to interact with the Omniverse application.

---

<!-- page: python_scripting/core_api_overview | Core API Overview -->

# Core API Overview

Developer Reference

**Important**

Isaac Sim 5.0.0 has introduced the [Core Experimental API](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/docs/overview/experimental.html): a rewritten implementation of the current Core API designed to be more robust, flexible, and powerful, yet still maintain the core utilities and wrapper concepts.

Going forward, it will become the base API used in all Isaac Sim source code. The current Core API will be deprecated and removed in future releases.

Therefore, **we strongly encourage early adoption and use of the Core Experimental API**.

## Core API is a Wrapper

Isaac Sim Core API are wrappers for raw USD and physics engine APIs, tailored to suit robotics applications. Here is adding a cube and apply physics properties to it using the raw USD

```python
import omni
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()

# Setting up Physics Scene
gravity = 9.8
scene = UsdPhysics.Scene.Define(stage, "/World/physics")
scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
scene.CreateGravityMagnitudeAttr().Set(gravity)
PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/physics"))
physxSceneAPI = PhysxSchema.PhysxSceneAPI.Get(stage, "/World/physics")
physxSceneAPI.CreateEnableCCDAttr(True)
physxSceneAPI.CreateEnableStabilizationAttr(True)
physxSceneAPI.CreateEnableGPUDynamicsAttr(False)
physxSceneAPI.CreateBroadphaseTypeAttr("MBP")
physxSceneAPI.CreateSolverTypeAttr("TGS")

# Setting up Ground Plane
PhysicsSchemaTools.addGroundPlane(stage, "/World/groundPlane", "Z", 15, Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.7))

# Adding a Cube
path = "/World/Cube"
cubeGeom = UsdGeom.Cube.Define(stage, path)
cubePrim = stage.GetPrimAtPath(path)
size = 0.5
offset = Gf.Vec3f(0.5, 0.2, 1.0)
cubeGeom.CreateSizeAttr(size)
cubeGeom.AddTranslateOp().Set(offset)

# Attach Rigid Body and Collision Preset
rigid_api = UsdPhysics.RigidBodyAPI.Apply(cubePrim)
rigid_api.CreateRigidBodyEnabledAttr(True)
UsdPhysics.CollisionAPI.Apply(cubePrim)
```

Here is adding a cube with physics and material properties to stage using Core API.

```python
import numpy as np
from isaacsim.core.api.objects import DynamicCuboid

DynamicCuboid(
    prim_path="/new_cube_2",
    name="cube_1",
    position=np.array([0, 0, 1.0]),
    scale=np.array([0.6, 0.5, 0.2]),
    size=1.0,
    color=np.array([255, 0, 0]),
)
```

## Application vs Simulation vs World vs Scene vs Stage

Everything in USD is a primitive (prim) with attributes.

A **Simulation** (the sim) moves these prims forward through time by literally changing these attributes programmatically.

The **Application** is the thing that manages the gross aspects of the simulation (how things are rendered, for example) and how the user interacts with it. If there is a GUI for the sim, it is a part of the application.

A **Stage** is a USD concept, and defines the logical and relational context for prims in the simulation. If a mug prim is on a table prim then that relationship is expressed by the relative locations of those prims on the stage, and the specific attributes each has. In this way, the stage provides context for the application: prims cannot exist without a stage and so an application concerned with prims requires a stage to function.

Similarly, the **World** is what provides context to the simulation, defining which prims are relevant to the ongoing flow of time, the **scene**, and managing the aspects of the simulation that are most important to the user.

For example, imagine you are going to see a play at a theater. The theater is like the **application**, your gateway to the play, while the **simulation** is the play itself, defined by a program. You take your seat and you can see the **stage**, where the play will take place. When the play starts, the curtain rises and reveals a **scene** composed props and actors that then act out that part of the play. When it’s time to move to the next scene, the curtain falls, the scene is reset, and then the curtain rises again, revealing the next part of the play. The stage crew and all the mechanical devices behind the scene that manages the curtain and the props is the **world** of the play.

---

<!-- page: core_api_tutorials/index | Core API Tutorial Series -->

# Core API Tutorial Series

Tutorial

The Core API tutorials are for beginner NVIDIA Isaac Sim users. This tutorial series explains how to create scripted scenes, control wheeled robots and manipulators, coordinate tasks, and add physics-ready props.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: core_api_tutorials/tutorial_core_hello_world | Hello World -->

# Hello World

Tutorial

[NVIDIA Omniverse™ Kit](https://docs.omniverse.nvidia.com/dev-guide/latest/kit-architecture.html), the toolkit that NVIDIA Isaac Sim uses to build its applications, provides a Python interpreter for scripting. This means every single GUI command, as well as many additional functions are available as Python APIs. However, the learning curve for interfacing with Omniverse Kit using Pixar’s USD Python API is steep and steps are frequently tedious. Therefore we’ve provided a set of APIs that are designed to be used in robotics applications, APIs that abstract away the complexity of USD APIs and merge multiple steps into one for frequently performed tasks.

In this tutorial, we will present the concepts of Core APIs and how to use them. We will start with adding a cube to an empty stage, and we’ll build upon it to create a scene with multiple robots executing multiple tasks simultaneously, as seen below.

## Learning Objectives

This tutorial series introduces the Core API. After this tutorial, you learn:

- How to use the Core APIs to manipulate the USD stage.
- How to add a rigid body to the [Stage](Glossary.md) and simulate it using Python in NVIDIA Isaac Sim.
- The difference between running Python in an **Extension Workflow** vs a **Standalone Workflow**.

*10-15 Minute Tutorial*

## Getting Started

**Prerequisites**

- Intermediate knowledge in Python and asynchronous programming is required for this tutorial.
- Please download and install [Visual Studio Code](https://code.visualstudio.com/download) prior to beginning this tutorial.
- Please review [Isaac Sim Basics](Quick_Tutorials.md) and [Development Methods](Workflows.md) prior to beginning this tutorial.

Begin by opening the *Hello World* example. First activate **Window** > **Browsers** > **Robotics Examples** which will open the `Robotics Examples` tab.

1. Click **Robotics Examples > General > Hello World**.
2. Verify that the window for the *Hello World* example extension is visible in the workspace.
3. Click the **Open Source Code** button to launch the source code for editing in [Visual Studio Code](https://code.visualstudio.com/download).
4. Click the **Open Containing Folder** button to open the directory containing the example files.

This folder contains three files: `hello_world.py`, `hello_world_extension.py`, and `__init__.py`.

The `hello_world.py` script is where the logic of the application will be added, while the UI elements of the application will be added in `hello_world_extension.py` script and thus linked to the logic.

1. Click **File > New From Stage Template > Empty** to create a new stage, click **Don’t Save** when prompted to save the current stage.
2. Click the **LOAD** button to load the World.
3. Open `hello_world.py` and press “Ctrl+S” to use the hot-reload feature. You will notice that the menu disappears from the workspace (because it was restarted).
4. Open the example menu again and click the **LOAD** button.

Now you can begin adding to this example.

## Code Overview

This example inherits from BaseSample, which is a boilerplate extension application that sets up the basics for every robotics extension application. The following are a few examples of the actions BaseSample performs:

1. Loading assets into the stage using a button.
2. Clearing the stage when a new stage is created.
3. Resetting objects to their default states.
4. Handling hot reloading.

Import packages:

```python
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path
```

Setup scene:

```python
    # This function is called to setup the assets in the scene for the first time
    def setup_scene(self):
        # Add ground plane directly to the stage
        ground_plane = stage_utils.add_reference_to_stage(
            usd_path=get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd",
            path="/World/ground",
        )
```

Complete code:

```python
# -- Import Isaac sim packages -- #
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path

# -- End of import Isaac sim packages -- #


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()

    # -- Set up scene -- #
    # This function is called to setup the assets in the scene for the first time
    def setup_scene(self):
        # Add ground plane directly to the stage
        ground_plane = stage_utils.add_reference_to_stage(
            usd_path=get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd",
            path="/World/ground",
        )

    # -- End of set up scene -- #
```

### Key Concepts

**Stage Utilities**: The `stage_utils` module provides functions for directly manipulating the USD stage, such as adding references, creating prims, and managing stage hierarchy.

**Prim Classes**: The API provides prim wrapper classes like `RigidPrim`, `GeomPrim`, and `Articulation` that give you direct control over USD prims with physics capabilities.

**SimulationManager**: For callbacks and simulation events, the `SimulationManager` class provides methods to register and deregister callbacks for various simulation events.

## Adding to the Scene

Use the Python API to add a cube as a rigid body to the scene. With the Core APIs, create the geometry first, then apply collision and rigid body properties.

Import packages:

```python
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path
```

Adding a cube:

```python
        # Create a blue visual material for the cube
        visual_material = PreviewSurfaceMaterial("/World/Materials/blue")
        visual_material.set_input_values("diffuseColor", [0.0, 0.0, 1.0])

        # Create the cube geometry
        self._cube_shape = Cube(
            paths="/World/fancy_cube",
            positions=np.array([[0.0, 0.0, 1.0]]),  # Starting position 1m above ground
            sizes=[1.0],
            scales=np.array([[0.5015, 0.5015, 0.5015]]),  # Scale the cube
            reset_xform_op_properties=True,
        )

        # Apply collision APIs to enable physics collision
        GeomPrim(paths=self._cube_shape.paths, apply_collision_apis=True)

        # Make it a rigid body (dynamic object that responds to physics)
        self._cube = RigidPrim(paths=self._cube_shape.paths)

        # Apply the blue material
        self._cube_shape.apply_visual_materials(visual_material)
```

Complete code:

```python
# -- Import Isaac sim packages -- #
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path

# -- End of import Isaac sim packages -- #


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()

    def setup_scene(self):
        # Add ground plane
        ground_plane = stage_utils.add_reference_to_stage(
            usd_path=get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd",
            path="/World/ground",
        )

        # -- Creating a cube and apply materials -- #
        # Create a blue visual material for the cube
        visual_material = PreviewSurfaceMaterial("/World/Materials/blue")
        visual_material.set_input_values("diffuseColor", [0.0, 0.0, 1.0])

        # Create the cube geometry
        self._cube_shape = Cube(
            paths="/World/fancy_cube",
            positions=np.array([[0.0, 0.0, 1.0]]),  # Starting position 1m above ground
            sizes=[1.0],
            scales=np.array([[0.5015, 0.5015, 0.5015]]),  # Scale the cube
            reset_xform_op_properties=True,
        )

        # Apply collision APIs to enable physics collision
        GeomPrim(paths=self._cube_shape.paths, apply_collision_apis=True)

        # Make it a rigid body (dynamic object that responds to physics)
        self._cube = RigidPrim(paths=self._cube_shape.paths)

        # Apply the blue material
        self._cube_shape.apply_visual_materials(visual_material)
        # -- End of creating a cube and apply materials -- #
```

1. Press **Ctrl+S** to save the code and hot-reload NVIDIA Isaac Sim.
2. Open the menu again.
3. Click the **LOAD** button.
4. See the dynamic cube falling as the simulation starts automatically.

**Note**

Every time the code is edited or changed, press **Ctrl+S** to save the code and hot-reload NVIDIA Isaac Sim.

### Understanding the Prim Classes

The experimental API uses a layered approach to create physics-enabled objects:

1. **Cube** (or other shape classes): Creates the visual geometry on the USD stage.
2. **GeomPrim**: Wraps the geometry and can apply collision APIs for physics interactions.
3. **RigidPrim**: Adds rigid body dynamics, making the object respond to gravity and forces.

This modular approach gives you fine-grained control - you can create static colliders (GeomPrim without RigidPrim) or fully dynamic objects (with both).

## Inspecting Object Properties

Print the world pose and velocity of the cube. The following lines show how you can query object properties.

```python
        # Query cube properties using RigidPrim methods
        positions, orientations = self._cube.get_world_poses()
        # get_velocities() returns a tuple: (linear_velocities, angular_velocities)
        linear_velocities, angular_velocities = self._cube.get_velocities()

        # Convert from warp arrays to numpy for printing
        # Note: experimental APIs return batched results (even for single objects)
        print("Cube position is : " + str(positions.numpy()[0]))
        print("Cube's orientation is : " + str(orientations.numpy()[0]))
        print("Cube's linear velocity is : " + str(linear_velocities.numpy()[0]))
```

**Note**

The experimental APIs return batched results as warp arrays. Use `.numpy()` to convert them to numpy arrays, and index with `[0]` to get the first (and only) element when working with a single object.

Complete code:

```python
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()

    def setup_scene(self):
        # Add ground plane
        ground_plane = stage_utils.add_reference_to_stage(
            usd_path=get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd",
            path="/World/ground",
        )

        # Create a blue visual material for the cube
        visual_material = PreviewSurfaceMaterial("/World/Materials/blue")
        visual_material.set_input_values("diffuseColor", [0.0, 0.0, 1.0])

        # Create the cube geometry
        self._cube_shape = Cube(
            paths="/World/fancy_cube",
            positions=np.array([[0.0, 0.0, 1.0]]),
            sizes=[1.0],
            scales=np.array([[0.5015, 0.5015, 0.5015]]),
            reset_xform_op_properties=True,
        )

        # Apply collision and rigid body
        GeomPrim(paths=self._cube_shape.paths, apply_collision_apis=True)
        self._cube = RigidPrim(paths=self._cube_shape.paths)
        self._cube_shape.apply_visual_materials(visual_material)

    # This function is called after load button is pressed
    # It's called once, after both setup_scene and one physics time step has finished
    # to propagate physics handles needed to retrieve physical properties
    async def setup_post_load(self):
        # -- Begin query properties -- #
        # Query cube properties using RigidPrim methods
        positions, orientations = self._cube.get_world_poses()
        # get_velocities() returns a tuple: (linear_velocities, angular_velocities)
        linear_velocities, angular_velocities = self._cube.get_velocities()

        # Convert from warp arrays to numpy for printing
        # Note: experimental APIs return batched results (even for single objects)
        print("Cube position is : " + str(positions.numpy()[0]))
        print("Cube's orientation is : " + str(orientations.numpy()[0]))
        print("Cube's linear velocity is : " + str(linear_velocities.numpy()[0]))
        # -- End of query properties -- #
```

### Continuously Inspecting the Object Properties during Simulation

Print the world pose and velocity of the cube during simulation at every physics step executed. As mentioned in [Development Methods](Workflows.md), in this workflow the application is running asynchronously and can’t control when to step physics. However, you can add callbacks to ensure certain things happen before certain events.

Import SimulationManager:

```python
from isaacsim.core.simulation_manager import SimulationManager
```

Add a physics callback using the SimulationManager:

```python
        # Register a physics callback using SimulationManager
        from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

        self._physics_callback_id = SimulationManager.register_callback(
            self.print_cube_info, IsaacEvents.POST_PHYSICS_STEP
        )
```

Deregister the callback during clean up:

```python
        # Clean up callback when the extension is unloaded
        if self._physics_callback_id is not None:
            SimulationManager.deregister_callback(self._physics_callback_id)
            self._physics_callback_id = None
```

Complete code:

```python
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim

# -- Begin loading SimulationManager -- #
from isaacsim.core.simulation_manager import SimulationManager

# -- End of loading SimulationManager -- #
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()
        self._physics_callback_id = None

    def setup_scene(self):
        # Add ground plane
        ground_plane = stage_utils.add_reference_to_stage(
            usd_path=get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd",
            path="/World/ground",
        )

        # Create a blue visual material for the cube
        visual_material = PreviewSurfaceMaterial("/World/Materials/blue")
        visual_material.set_input_values("diffuseColor", [0.0, 0.0, 1.0])

        # Create the cube geometry
        self._cube_shape = Cube(
            paths="/World/fancy_cube",
            positions=np.array([[0.0, 0.0, 1.0]]),
            sizes=[1.0],
            scales=np.array([[0.5015, 0.5015, 0.5015]]),
            reset_xform_op_properties=True,
        )

        # Apply collision and rigid body
        GeomPrim(paths=self._cube_shape.paths, apply_collision_apis=True)
        self._cube = RigidPrim(paths=self._cube_shape.paths)
        self._cube_shape.apply_visual_materials(visual_material)

    async def setup_post_load(self):
        # -- Begin registering callback -- #
        # Register a physics callback using SimulationManager
        from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

        self._physics_callback_id = SimulationManager.register_callback(
            self.print_cube_info, IsaacEvents.POST_PHYSICS_STEP
        )
        # -- End of registering callback -- #

    # Physics callback function - called after each physics step
    # Takes dt (delta time) and context as arguments
    def print_cube_info(self, dt, context):
        positions, orientations = self._cube.get_world_poses()
        linear_velocities, angular_velocities = self._cube.get_velocities()

        print("Cube position is : " + str(positions.numpy()[0]))
        print("Cube's orientation is : " + str(orientations.numpy()[0]))
        print("Cube's linear velocity is : " + str(linear_velocities.numpy()[0]))

    def physics_cleanup(self):
        # -- Begin deregistering callback -- #
        # Clean up callback when the extension is unloaded
        if self._physics_callback_id is not None:
            SimulationManager.deregister_callback(self._physics_callback_id)
            self._physics_callback_id = None
        # -- End of deregistering callback -- #
```

## Converting the Example to a Standalone Application

As mentioned in [Development Methods](Workflows.md), in this workflow, the robotics application is started when launched from Python right away.

1. In the Isaac Sim installation, create `exts/isaacsim.examples.interactive/isaacsim/examples/interactive/user_examples/my_application.py` with the following contents:

```python
# Launch Isaac Sim before any other imports
# Default first two lines in any standalone application
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})  # we can also run as headless

# Now import Isaac Sim modules
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.timeline
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.storage.native import get_assets_root_path

# Add ground plane
ground_plane = stage_utils.add_reference_to_stage(
    usd_path=get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd",
    path="/World/ground",
)

# Create a blue visual material for the cube
visual_material = PreviewSurfaceMaterial("/World/Materials/blue")
visual_material.set_input_values("diffuseColor", [0.0, 0.0, 1.0])

# Create the cube geometry
cube_shape = Cube(
    paths="/World/fancy_cube",
    positions=np.array([[0.0, 0.0, 1.0]]),
    sizes=[1.0],
    scales=np.array([[0.5, 0.5, 0.5]]),
    reset_xform_op_properties=True,
)

# Apply collision and rigid body
GeomPrim(paths=cube_shape.paths, apply_collision_apis=True)
cube = RigidPrim(paths=cube_shape.paths)
cube_shape.apply_visual_materials(visual_material)

# Start the timeline (physics simulation)
omni.timeline.get_timeline_interface().play()
simulation_app.update()

# Run the simulation loop
for i in range(50):
    # Only query when physics is actively simulating
    if SimulationManager.is_simulating():
        positions, orientations = cube.get_world_poses()
        linear_velocities, angular_velocities = cube.get_velocities()

        # Will be shown on terminal
        print("Cube position is : " + str(positions.numpy()[0]))
        print("Cube's orientation is : " + str(orientations.numpy()[0]))
        print("Cube's linear velocity is : " + str(linear_velocities.numpy()[0]))

    # Step the app (physics + rendering)
    simulation_app.update()

simulation_app.close()  # close Isaac Sim
```

1. From the installation directory, run the example:

   **Linux**

   ```bash
   ./python.sh exts/isaacsim.examples.interactive/isaacsim/examples/interactive/user_examples/my_application.py
   ```

   **Windows**

   ```bat
   .\python.bat exts\isaacsim.examples.interactive\isaacsim\examples\interactive\user_examples\my_application.py
   ```

## Summary

This tutorial covered the following topics:

1. Overview of the Core APIs for direct stage manipulation.
2. Using `stage_utils` to add assets to the stage.
3. Creating dynamic objects with `Cube`, `GeomPrim`, and `RigidPrim`.
4. Registering physics callbacks with `SimulationManager`.
5. Accessing dynamic properties for objects using prim wrapper methods.
6. The main differences in a standalone application.

### Next Steps

Continue to [Hello Robot](Python_Scripting_and_Tutorials.md) to learn how to add a robot to the simulation.

**Note**

The next tutorials will be developed mainly using the extensions application workflow. However, conversion to other workflows is similar given what was covered in this tutorial.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: core_api_tutorials/tutorial_core_hello_robot | Hello Robot -->

# Hello Robot

Tutorial

## Learning Objectives

This tutorial details how to add and move a mobile robot in NVIDIA Isaac Sim in an extension application. After this tutorial, you will understand how to add a robot to the simulation and apply actions to its wheels using Python.

*10-15 Minute Tutorial*

## Getting Started

**Prerequisites**

- Review [Hello World](Python_Scripting_and_Tutorials.md) prior to beginning this tutorial.

Begin with the source code of the **Hello World** example developed in the previous tutorial: [Hello World](Python_Scripting_and_Tutorials.md).

## Adding a Robot

Begin by adding a NVIDIA Jetbot to the scene. You can do so by accessing the library of NVIDIA Isaac Sim robots, sensors, and environments located on a [Omniverse Nucleus](Glossary.md) Server using Python, as well as navigate through it using the **Content** window, under **Isaac Sim > robots > NVIDIA > jetbot.usd**.

**Note**

The server shown in these steps has been connected to in [Workstation Setup](Installation.md). Follow these steps first before proceeding.

1. Add the assets by simply dragging them to the stage window or the viewport.
2. Try to do the same thing through Python in the **Hello World** example.
3. Create a new stage: **File > new > Don’t Save**
4. Open the `hello_world.py` file by clicking the **Open Source Code** button in the **Hello World** window.

Import packages:

```python
import carb
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.prims import Articulation, Prim, XformPrim
from isaacsim.core.simulation_manager import PhysicsScene, SimulationEvent, SimulationManager
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path
```

Setup scene:

```python
        # Add the Jetbot robot to the stage
        asset_path = assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda"
        stage_utils.add_reference_to_stage(usd_path=asset_path, path="/World/Fancy_Robot")
        jetbot_xform = XformPrim("/World/Fancy_Robot", reset_xform_op_properties=True)
        jetbot_xform.set_world_poses(positions=np.array([[0.0, 0.0, 0.035]]))

        # MuJoCo is unstable with the frame rate, increase frame rate, and jebot requires additional tuning
        if SimulationManager.get_active_physics_engine() == "newton":
            # we have to set dt before the simulation starts (before post_load)
            PhysicsScene("/World/physicsScene").set_dt(1.0 / 240.0)
            articulation = Articulation("/World/Fancy_Robot")
            articulation.set_dof_max_efforts([400, 400])
            articulation.set_dof_armatures([1, 1])
```

Articulate the robot:

```python
        # Wrap the Jetbot with the Articulation class for control
        self._jetbot = Articulation("/World/Fancy_Robot")
```

Complete code:

```python
# -- Begin importing Isaac packages -- #
import carb
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.prims import Articulation, Prim, XformPrim
from isaacsim.core.simulation_manager import PhysicsScene, SimulationEvent, SimulationManager
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path

# -- End of importing Isaac packages -- #


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()

    def setup_scene(self):
        # Add ground plane
        ground_plane = stage_utils.add_reference_to_stage(
            usd_path=get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd",
            path="/World/ground",
        )

        # Get the assets root path from the Nucleus server
        assets_root_path = get_assets_root_path()
        if assets_root_path is None:
            carb.log_error("Could not find nucleus server with /Isaac folder")
            return

        # -- Begin adding Jetbot -- #
        # Add the Jetbot robot to the stage
        asset_path = assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda"
        stage_utils.add_reference_to_stage(usd_path=asset_path, path="/World/Fancy_Robot")
        jetbot_xform = XformPrim("/World/Fancy_Robot", reset_xform_op_properties=True)
        jetbot_xform.set_world_poses(positions=np.array([[0.0, 0.0, 0.035]]))

        # MuJoCo is unstable with the frame rate, increase frame rate, and jebot requires additional tuning
        if SimulationManager.get_active_physics_engine() == "newton":
            # we have to set dt before the simulation starts (before post_load)
            PhysicsScene("/World/physicsScene").set_dt(1.0 / 240.0)
            articulation = Articulation("/World/Fancy_Robot")
            articulation.set_dof_max_efforts([400, 400])
            articulation.set_dof_armatures([1, 1])
        # -- End of adding Jetbot -- #

    async def setup_post_load(self):
        # -- Begin articulation -- #
        # Wrap the Jetbot with the Articulation class for control
        self._jetbot = Articulation("/World/Fancy_Robot")
        # -- End of articulation -- #

        # Print info about the Jetbot
        print("Number of DOFs: " + str(self._jetbot.num_dofs))
        print("DOF names: " + str(self._jetbot.dof_names))
        print("Joint Positions: " + str(self._jetbot.get_dof_positions().numpy()))
```

Click the **LOAD** button to load the scene and see the Jetbot appear. Although it is being simulated, it is not moving. The next section walks through how to make the robot move.

## Move the Robot

In NVIDIA Isaac Sim, Robots are constructed of physically accurate articulated joints. Applying actions to these articulations make them move.

Next, apply random velocities to the Jetbot’s wheel joints to get it moving.

Importing SimulationManager:

```python
from isaacsim.core.simulation_manager import PhysicsScene, SimulationManager
```

Registering callbacks:

```python
        # Register a physics callback to send actions every physics step
        from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

        self._physics_callback_id = SimulationManager.register_callback(
            self.send_robot_actions, IsaacEvents.POST_PHYSICS_STEP
        )
```

Define command function:

```python
    def send_robot_actions(self, dt, context):
        # Apply random velocity targets to the wheel joints
        # Jetbot has 2 DOFs: left_wheel_joint and right_wheel_joint
        random_velocities = 5 * np.random.rand(1, 2)  # Shape: (1, num_dofs)
        self._jetbot.set_dof_velocity_targets(random_velocities)
```

Complete code:

```python
import carb
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.prims import Articulation, Prim, XformPrim

# -- Begin importing SimulationManager -- #
from isaacsim.core.simulation_manager import PhysicsScene, SimulationManager

# -- End of importing SimulationManager -- #
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()
        self._physics_callback_id = None

    def setup_scene(self):
        # Add ground plane
        ground_plane = stage_utils.add_reference_to_stage(
            usd_path=get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd",
            path="/World/ground",
        )

        # Get the assets root path from the Nucleus server
        assets_root_path = get_assets_root_path()
        if assets_root_path is None:
            carb.log_error("Could not find nucleus server with /Isaac folder")
            return

        # Add the Jetbot robot to the stage
        asset_path = assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda"
        stage_utils.add_reference_to_stage(usd_path=asset_path, path="/World/Fancy_Robot")
        jetbot_xform = XformPrim("/World/Fancy_Robot", reset_xform_op_properties=True)
        jetbot_xform.set_world_poses(positions=np.array([[0.0, 0.0, 0.035]]))

        # MuJoCo is unstable with the frame rate, increase frame rate, and jebot requires additional tuning
        if SimulationManager.get_active_physics_engine() == "newton":
            # we have to set dt before the simulation starts (before post_load)
            PhysicsScene("/World/physicsScene").set_dt(1.0 / 240.0)
            articulation = Articulation("/World/Fancy_Robot")
            articulation.set_dof_max_efforts([400, 400])
            articulation.set_dof_armatures([1, 1])

    async def setup_post_load(self):
        # Wrap the Jetbot with the Articulation class for control
        self._jetbot = Articulation("/World/Fancy_Robot")

        # -- Begin registering callback -- #
        # Register a physics callback to send actions every physics step
        from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

        self._physics_callback_id = SimulationManager.register_callback(
            self.send_robot_actions, IsaacEvents.POST_PHYSICS_STEP
        )

        # -- End of registering callback -- #

    # -- Begin sending actions -- #
    def send_robot_actions(self, dt, context):
        # Apply random velocity targets to the wheel joints
        # Jetbot has 2 DOFs: left_wheel_joint and right_wheel_joint
        random_velocities = 5 * np.random.rand(1, 2)  # Shape: (1, num_dofs)
        self._jetbot.set_dof_velocity_targets(random_velocities)

    # -- End of sending actions -- #

    def physics_cleanup(self):
        # Clean up callback when the extension is unloaded
        if self._physics_callback_id is not None:
            SimulationManager.deregister_callback(self._physics_callback_id)
            self._physics_callback_id = None
```

Click the **LOAD** button to load the scene and watch the Jetbot move with random velocities.

**Note**

Pressing **STOP**, then **PLAY** in this workflow might not reset the world properly. Use the **RESET** button instead.

### Extra Practice

This example applies random velocities to the Jetbot articulation controller. Try the following exercises:

1. Make the Jetbot move backwards (hint: use negative velocities).
2. Make the Jetbot turn right (hint: apply different velocities to each wheel).
3. Make the Jetbot stop after 5 seconds (hint: track elapsed time in the callback).

## Controlling Specific Joints

You can also control specific joints by their names or indices. Here’s how to get the wheel joint indices and apply velocities only to specific joints:

Getting wheel indices:

```python
        # Print available DOF names
        print("Available DOFs:", self._jetbot.dof_names)

        # Get indices for specific wheel joints
        self._wheel_indices = self._jetbot.get_dof_indices(["left_wheel_joint", "right_wheel_joint"]).numpy()
        print("Wheel indices:", self._wheel_indices)
```

Setting wheel velocities using indices:

```python
        # Apply velocity targets to specific DOF indices
        wheel_velocities = np.array([[10.0, 10.0]])  # Both wheels same speed = forward
        self._jetbot.set_dof_velocity_targets(wheel_velocities, dof_indices=self._wheel_indices)
```

Complete code:

```python
import carb
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.prims import Articulation, Prim, XformPrim
from isaacsim.core.simulation_manager import PhysicsScene, SimulationManager
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()
        self._physics_callback_id = None

    def setup_scene(self):
        # Add ground plane
        ground_plane = stage_utils.add_reference_to_stage(
            usd_path=get_assets_root_path() + "/Isaac/Environments/Grid/default_environment.usd",
            path="/World/ground",
        )

        # Add the Jetbot robot to the stage
        assets_root_path = get_assets_root_path()
        asset_path = assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda"
        stage_utils.add_reference_to_stage(usd_path=asset_path, path="/World/Fancy_Robot")
        jetbot_xform = XformPrim("/World/Fancy_Robot", reset_xform_op_properties=True)
        jetbot_xform.set_world_poses(positions=np.array([[0.0, 0.0, 0.035]]))

        # MuJoCo is unstable with the frame rate, increase frame rate, and jebot requires additional tuning
        if SimulationManager.get_active_physics_engine() == "newton":
            # we have to set dt before the simulation starts (before post_load)
            PhysicsScene("/World/physicsScene").set_dt(1.0 / 240.0)
            articulation = Articulation("/World/Fancy_Robot")
            articulation.set_dof_max_efforts([400, 400])
            articulation.set_dof_armatures([1, 1])

    async def setup_post_load(self):
        # Wrap the Jetbot with the Articulation class
        self._jetbot = Articulation("/World/Fancy_Robot")

        # -- Begin getting indices -- #
        # Print available DOF names
        print("Available DOFs:", self._jetbot.dof_names)

        # Get indices for specific wheel joints
        self._wheel_indices = self._jetbot.get_dof_indices(["left_wheel_joint", "right_wheel_joint"]).numpy()
        print("Wheel indices:", self._wheel_indices)
        # -- End of getting indices -- #

        # Register physics callback
        from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

        self._physics_callback_id = SimulationManager.register_callback(
            self.send_robot_actions, IsaacEvents.POST_PHYSICS_STEP
        )

    def send_robot_actions(self, dt, context):
        # -- Begin setting wheel velocity -- #
        # Apply velocity targets to specific DOF indices
        wheel_velocities = np.array([[10.0, 10.0]])  # Both wheels same speed = forward
        self._jetbot.set_dof_velocity_targets(wheel_velocities, dof_indices=self._wheel_indices)
        # -- End of setting wheel velocity -- #

    def physics_cleanup(self):
        if self._physics_callback_id is not None:
            SimulationManager.deregister_callback(self._physics_callback_id)
            self._physics_callback_id = None
```

## Summary

This tutorial covered the following topics:

1. Adding NVIDIA Isaac Sim library components from a Nucleus Server
2. Adding a robot to the stage using `stage_utils.add_reference_to_stage()`
3. Wrapping a robot with the `Articulation` class for control
4. Using `set_dof_velocity_targets()` to apply velocity control
5. Registering physics callbacks with `SimulationManager`
6. Controlling specific joints by name or index

### Next Steps

Continue on to the next tutorial in the Essential Tutorials series, [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md), to learn how to add a manipulator robot to the simulation.

### Further Learning

**Nucleus Server**

- For an overview of how to best leverage a Nucleus Server, see the [Nucleus Overview in NVIDIA Omniverse](https://youtu.be/JaoIQ4YBnBE) tutorial.

**Robot Extensions and Examples**

- NVIDIA Isaac Sim provides several robot extensions, including `isaacsim.robot.experimental.wheeled_robots` and `isaacsim.robot_motion.examples`.
- To learn more about robot-independent manipulation, see the standalone examples under `standalone_examples/api/isaacsim.robot_motion.examples/manipulation`.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: core_api_tutorials/tutorial_core_adding_manipulator | Adding a Manipulator Robot -->

# Adding a Manipulator Robot

Tutorial

## Learning Objectives

This tutorial introduces a manipulator robot to the simulation, a Franka Panda. It describes how to add the robot to the scene and execute a pick-and-place operation. After this tutorial, you will have more experience using manipulator robots and controlling them with the [Robot Motion API](Robot_Simulation.md) in NVIDIA Isaac Sim.

*15-20 Minute Tutorial*

## Getting Started

**Prerequisites**

- Review [Hello Robot](Python_Scripting_and_Tutorials.md) prior to beginning this tutorial.

This tutorial uses **standalone Python scripts**. Run them with a Python environment where Isaac Sim is installed:

## Creating the Scene with a Franka Robot

Use `ManipulationScenario` to add the ground and a configured Franka asset. The scenario owns a plain `Articulation`; robot-specific USD variants, named joint defaults, controller frame, measured link, and grasp offset are declarative data. Scene setup is therefore separate from control logic.

```python
"""Create a scene with ground, Franka robot, and blue cube."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import isaacsim.core.experimental.utils.app as app_utils

app_utils.enable_extension("isaacsim.robot_motion.examples")

from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.examples.manipulation import ManipulationScenario

DEVICE = "cpu"

# Robot-specific defaults and tool transforms come from the named configuration.
scenario = ManipulationScenario("franka")
articulation = scenario.setup_scene()

# Create a blue cube for the robot to pick up
cube_shape = Cube(
    paths="/World/Cube",
    positions=[0.5, 0.0, 0.0258],
    sizes=1.0,
    scales=[0.0515, 0.0515, 0.0515],
    colors="blue",
)
GeomPrim(paths=cube_shape.paths, apply_collision_apis=True)
RigidPrim(paths=cube_shape.paths)

SimulationManager.setup_simulation(dt=1.0 / 60.0, device=DEVICE)
physics_scene = SimulationManager.get_physics_scenes()[0]
physics_scene.set_enabled_gpu_dynamics(False)
app_utils.play()
app_utils.update_app(steps=20)

step_count = 0
max_test_steps = 60
while simulation_app.is_running():
    simulation_app.update()
    step_count += 1
    if args.test and step_count >= max_test_steps:
        break

scenario.cleanup()
app_utils.stop()
simulation_app.close()
```

Run the script. A window opens with the Franka robot and cube in the scene; the simulation runs until you close the window.

The scenario provides the simulation boundary:

- `read_robot_state()` reads named joints and the measured controller site
- `apply_robot_state()` applies controller output to the articulation
- `sync_world()` updates the RMPFlow collision world
- `articulation.reset_to_default_state()` restores the configured robot defaults

## Using the Pick-and-Place Task

`PickPlaceTask` creates the scene and constructs the controllers directly. An RMPFlow arm controller runs with a robot-independent `PickPlaceController` and an observable gripper controller. They communicate through `RobotState`; no robot subclass or inverse-kinematics wrapper is required.

```python
"""Pick-and-place using the generic motion-generation controller."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import isaacsim.core.experimental.utils.app as app_utils

app_utils.enable_extension("isaacsim.robot_motion.examples")

from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.examples.manipulation import PickPlaceTask

DEVICE = "cpu"

# The task composes RMPFlow, the feedback-driven state machine, and the gripper.
task = PickPlaceTask()
task.setup_scene()

SimulationManager.setup_simulation(dt=1.0 / 60.0, device=DEVICE)
physics_scene = SimulationManager.get_physics_scenes()[0]
physics_scene.set_enabled_gpu_dynamics(False)
app_utils.play()
# Run a few steps so the articulation's physics tensor entity is valid before `task.initialize()`
app_utils.update_app(steps=20)
task.initialize()
task.reset()

# Main loop: run one pick-place step each physics frame until done
step_count = 0
max_test_steps = 600
while simulation_app.is_running():
    simulation_app.update()
    step_count += 1
    if app_utils.is_playing():
        if not task.is_done:
            task.step(1.0 / 60.0)
            if task.failed:
                raise RuntimeError(str(task.status()["failure_reason"]))
        else:
            print("Pick-and-place completed")
            app_utils.pause()
            if args.test:
                break
    if args.test and step_count >= max_test_steps:
        raise RuntimeError("Pick-and-place did not complete within the test step budget")

task.cleanup()
app_utils.stop()
simulation_app.close()
```

Run the script. The robot automatically executes all phases of picking up and placing the cube.

## Understanding the Pick-and-Place State Machine

`PickPlaceController` generates controller-frame targets for these phases:

| Phase | Description | Completion condition |
| --- | --- | --- |
| `APPROACH_PICK` | Move above the pick goal | Measured tool pose is stable at the target |
| `DESCEND_PICK` | Move to the pick goal | Measured tool pose is stable at the target |
| `GRASP` | Close the gripper | Tool pose is stable and the gripper reports completion |
| `LIFT` | Lift the object | Measured tool pose is stable at the target |
| `APPROACH_PLACE` | Move above the place goal | Measured tool pose is stable at the target |
| `DESCEND_PLACE` | Move to the place goal | Measured tool pose is stable at the target |
| `RELEASE` | Open the gripper | Tool pose is stable and the gripper reports completion |
| `RETREAT` | Move away from the placed object | Measured tool pose is stable at the target |

Each active phase has a timeout that produces a failure; time alone never marks a motion phase complete. Pick and place goals are captured when the controller resets. Customize the task by changing its cube and place positions before scene setup:

```python
# Goals are captured at reset; configure task positions before scene setup.
task = PickPlaceTask(cube_positions=[(0.4, 0.2, 0.0258)])
task.place_position = np.asarray([-0.4, 0.2, 0.0258], dtype=np.float32)
task.setup_scene()
```

Complete code:

```python
"""Customize the generic pick-and-place task."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--test", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import isaacsim.core.experimental.utils.app as app_utils

app_utils.enable_extension("isaacsim.robot_motion.examples")

import numpy as np
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.examples.manipulation import PickPlaceTask

DEVICE = "cpu"

# -- Begin custom setup -- #
# Goals are captured at reset; configure task positions before scene setup.
task = PickPlaceTask(cube_positions=[(0.4, 0.2, 0.0258)])
task.place_position = np.asarray([-0.4, 0.2, 0.0258], dtype=np.float32)
task.setup_scene()
# -- End of custom setup -- #

SimulationManager.setup_simulation(dt=1.0 / 60.0, device=DEVICE)
physics_scene = SimulationManager.get_physics_scenes()[0]
physics_scene.set_enabled_gpu_dynamics(False)
app_utils.play()
# Run a few steps so the articulation's physics tensor entity is valid before `task.initialize()`
app_utils.update_app(steps=20)
task.initialize()
task.reset()

# Main loop: run one pick-place step each physics frame until done
step_count = 0
max_test_steps = 600
while simulation_app.is_running():
    simulation_app.update()
    step_count += 1
    if app_utils.is_playing():
        if not task.is_done:
            task.step(1.0 / 60.0)
            if task.failed:
                raise RuntimeError(str(task.status()["failure_reason"]))
        else:
            print("Pick-and-place completed")
            app_utils.pause()
            if args.test:
                break
    if args.test and step_count >= max_test_steps:
        raise RuntimeError("Pick-and-place did not complete within the test step budget")

task.cleanup()
app_utils.stop()
simulation_app.close()
```

## See Also

For an overview of the motion-generation API and available controllers, see [Robot Motion (Experimental)](Robot_Simulation.md).

For a complete standalone pick-and-place example with robot, USD, URDF, XRDF, and test options, see `standalone_examples/api/isaacsim.robot_motion.examples/manipulation/pick_place.py`.

## Summary

This tutorial covered the following topics:

1. Adding a configured Franka as a plain `Articulation` with `ManipulationScenario`
2. Constructing RMPFlow, pick-and-place, and gripper controllers explicitly
3. Exchanging measured and desired state through `RobotState`
4. Using feedback-driven pick-and-place phases with explicit failure semantics

### Next Steps

Continue to the next tutorial in our Essential Tutorials series, [Adding Multiple Robots](Python_Scripting_and_Tutorials.md), to learn how to add multiple robots to the simulation.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: core_api_tutorials/tutorial_core_adding_multiple_robots | Adding Multiple Robots -->

# Adding Multiple Robots

Tutorial

## Learning Objectives

This tutorial integrates two different types of robots into the same simulation: a mobile robot (Jetbot) and a manipulator (Franka), working together to accomplish a task. The Jetbot pushes a cube towards the Franka, which then picks it up. After this tutorial, you will have experience building multi-robot simulations with object interaction.

*15-20 Minute Tutorial*

## Getting Started

**Prerequisites**

- Review [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md) prior to beginning this tutorial.

Begin with the source code open from the previous tutorial, [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md).

**Note**

Pressing **STOP**, then **PLAY** in this workflow might not reset the world properly. Use the **RESET** button instead.

## Creating the Scene

Begin by adding the Jetbot, Franka Panda, and the Cube from the previous tutorials to the scene.

```python
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import warp as wp
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import Articulation, GeomPrim, Prim, RigidPrim, XformPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()

    # -- Begin setup_scene -- #
    def setup_scene(self):
        assets_root_path = get_assets_root_path()

        # Add ground plane
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + "/Isaac/Environments/Grid/default_environment.usd",
            path="/World/ground",
        )

        # Add Jetbot mobile robot
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda",
            path="/World/Jetbot",
        )
        jetbot_xform = XformPrim("/World/Jetbot", reset_xform_op_properties=True)
        jetbot_xform.set_world_poses(positions=np.array([[0.0, 0.0, 0.035]]))

        # Add a cube in front of Jetbot for it to push
        visual_material = PreviewSurfaceMaterial("/World/Materials/red")
        visual_material.set_input_values("diffuseColor", [1.0, 0.0, 0.0])
        cube_shape = Cube(
            paths="/World/Cube",
            positions=np.array([[0.15, 0.0, 0.025]]),  # In front of Jetbot
            sizes=[1.0],
            scales=np.array([[0.05, 0.05, 0.05]]),
            reset_xform_op_properties=True,
        )
        GeomPrim(paths=cube_shape.paths, apply_collision_apis=True)
        RigidPrim(paths=cube_shape.paths)
        cube_shape.apply_visual_materials(visual_material)

        # Add Franka manipulator at a position the Jetbot will push the cube to
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda",
            path="/World/Franka",
        )

        # Position Franka so the cube will be pushed into its workspace
        franka_xform = XformPrim("/World/Franka")
        franka_xform.set_world_poses(positions=np.array([[0.8, -0.5, 0.0]]))

        # Newton needs a smaller physics timestep, and the Jetbot needs additional tuning.
        self.physics_rate = 60.0
        self.set_world_settings(physics_dt=1.0 / self.physics_rate, device="cpu")
        if SimulationManager.get_active_physics_engine() == "newton":
            self.physics_rate = 360.0
            # `BaseSample` uses these settings when loading and resetting the simulation.
            # Run Newton on the GPU, when available, so the tutorial runs close to real time.
            device = "cuda" if wp.is_cuda_available() else "cpu"
            self.set_world_settings(physics_dt=1.0 / self.physics_rate, device=device)
            articulation = Articulation("/World/Jetbot")
            articulation.set_dof_max_efforts([400, 400])
            articulation.set_dof_armatures([1, 1])

    # -- End of setup_scene -- #

    async def setup_post_load(self):
        # Create Articulation handles for both robots
        self._jetbot = Articulation("/World/Jetbot")
        self._franka = Articulation("/World/Franka")
        self.move_franka_home()

        # Print robot info
        print(f"Jetbot DOFs: {self._jetbot.num_dofs}, names: {self._jetbot.dof_names}")
        print(f"Franka DOFs: {self._franka.num_dofs}, names: {self._franka.dof_names}")

    async def setup_post_reset(self) -> None:
        """Return the Franka to its home pose after RESET."""
        self.move_franka_home()

    def move_franka_home(self) -> None:
        """Start the Franka at its authored home pose (its drive targets), not the all-zero pose."""
        home = self._franka.get_dof_position_targets()
        self._franka.set_dof_positions(home)
        self._franka.set_dof_velocities(np.zeros_like(home.numpy()))
```

Click the **LOAD** button to see both robots and the cube in the scene.

## Controlling Multiple Robots

Now add physics callbacks to control both robots simultaneously. The Jetbot will push the cube forward while the Franka prepares to receive it.

```python
        self._step_counter += 1
        # Stop after 5 seconds
        if self._step_counter < 5.0 * self.physics_rate:
            # Drive Jetbot forward to push the cube
            self._jetbot.set_dof_velocity_targets([[10.0, 10.0]])
        else:
            # Stop the Jetbot after pushing
            self._jetbot.set_dof_velocity_targets([[0.0, 0.0]])
```

Complete code:

```python
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import warp as wp
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import Articulation, GeomPrim, Prim, RigidPrim, XformPrim
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()
        self._physics_callback_id = None
        self._step_counter = 0

    def setup_scene(self):
        assets_root_path = get_assets_root_path()

        # Add ground plane
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + "/Isaac/Environments/Grid/default_environment.usd",
            path="/World/ground",
        )

        # Add Jetbot mobile robot
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda",
            path="/World/Jetbot",
        )
        jetbot_xform = XformPrim("/World/Jetbot", reset_xform_op_properties=True)
        jetbot_xform.set_world_poses(positions=np.array([[0.0, 0.0, 0.035]]))

        # Add a cube in front of Jetbot for it to push
        visual_material = PreviewSurfaceMaterial("/World/Materials/red")
        visual_material.set_input_values("diffuseColor", [1.0, 0.0, 0.0])
        cube_shape = Cube(
            paths="/World/Cube",
            positions=np.array([[0.15, 0.0, 0.025]]),
            sizes=[1.0],
            scales=np.array([[0.05, 0.05, 0.05]]),
            reset_xform_op_properties=True,
        )
        GeomPrim(paths=cube_shape.paths, apply_collision_apis=True)
        RigidPrim(paths=cube_shape.paths)
        cube_shape.apply_visual_materials(visual_material)

        # Add Franka manipulator
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda",
            path="/World/Franka",
        )

        # Position Franka forward and to the right of Jetbot's path
        franka_xform = XformPrim("/World/Franka")
        franka_xform.set_world_poses(positions=np.array([[0.8, -0.5, 0.0]]))

        # Newton needs a smaller physics timestep, and the Jetbot needs additional tuning.
        self.physics_rate = 60.0
        self.set_world_settings(physics_dt=1.0 / self.physics_rate, device="cpu")
        if SimulationManager.get_active_physics_engine() == "newton":
            self.physics_rate = 360.0
            # `BaseSample` uses these settings when loading and resetting the simulation.
            # Run Newton on the GPU, when available, so the tutorial runs close to real time.
            device = "cuda" if wp.is_cuda_available() else "cpu"
            self.set_world_settings(physics_dt=1.0 / self.physics_rate, device=device)
            articulation = Articulation("/World/Jetbot")
            articulation.set_dof_max_efforts([400, 400])
            articulation.set_dof_armatures([1, 1])

    async def setup_post_load(self):
        # Create Articulation handles
        self._jetbot = Articulation("/World/Jetbot")
        self._franka = Articulation("/World/Franka")
        self._cube = RigidPrim("/World/Cube")
        self._step_counter = 0
        self.move_franka_home()

        # Register physics callback
        self._physics_callback_id = SimulationManager.register_callback(
            self.physics_step, event=SimulationEvent.PHYSICS_POST_STEP
        )

    def physics_step(self, dt, context):
        # -- Begin control Jetbot -- #
        self._step_counter += 1
        # Stop after 5 seconds
        if self._step_counter < 5.0 * self.physics_rate:
            # Drive Jetbot forward to push the cube
            self._jetbot.set_dof_velocity_targets([[10.0, 10.0]])
        else:
            # Stop the Jetbot after pushing
            self._jetbot.set_dof_velocity_targets([[0.0, 0.0]])
        # -- End of control Jetbot -- #

    async def setup_post_reset(self) -> None:
        """Restart the 5-second drive and return the Franka to its home pose after RESET."""
        self._step_counter = 0
        self.move_franka_home()

    def move_franka_home(self) -> None:
        """Start the Franka at its authored home pose (its drive targets), not the all-zero pose."""
        home = self._franka.get_dof_position_targets()
        self._franka.set_dof_positions(home)
        self._franka.set_dof_velocities(np.zeros_like(home.numpy()))

    def physics_cleanup(self):
        if self._physics_callback_id is not None:
            SimulationManager.deregister_callback(self._physics_callback_id)
            self._physics_callback_id = None
```

Watch as the Jetbot pushes the cube towards the Franka!

## Adding State Machine Logic

Create a state machine to coordinate the robots: first the Jetbot pushes the cube towards Franka, then backs up to give space, and finally `PickPlaceTask` executes the Franka motion:

```python
        if self._state == 0:
            # Jetbot pushes cube to Franka
            cube_pos = self._cube.get_world_poses()[0].numpy()[0]
            if np.linalg.norm(cube_pos[:2] - self._cube_goal[:2]) > 0.05:
                self._jetbot.set_dof_velocity_targets([[10.0, 10.0]])
            else:
                self._jetbot.set_dof_velocity_targets([[0.0, 0.0]])
                print("Cube delivered! Backing up...")
                self._state = 1
                self._step_counter = 0

        elif self._state == 1:
            # Jetbot backs up
            self._jetbot.set_dof_velocity_targets([[-8.0, -8.0]])
            self._step_counter += 1
            # Stop after 1.5 seconds
            if self._step_counter > 1.5 * self.physics_rate:
                self._jetbot.set_dof_velocity_targets(np.array([[0.0, 0.0]]))
                print("Franka starting pick-and-place...")
                self._state = 2
                self._step_counter = 0

        elif self._state == 2:
            # Let the shared motion-generation task execute the pick and place
            self._pick_place.step(dt)
```

For the Franka grasp on Newton, the complete sample uses a 600 Hz physics timestep, lower damping and an armature of 0.1 on the seven arm joints. These settings are local to the tutorial and preserve the authored finger gains and force limits. The sample sets the timestep through `BaseSample` so it persists after **RESET**. Close the scene with **File > New** before replacing the sample or switching backends.

Complete code:

```python
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.prims import Articulation, Prim, XformPrim
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path

app_utils.enable_extension("isaacsim.robot_motion.examples")

from isaacsim.robot_motion.examples.manipulation import PickPlaceTask


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()
        self._physics_callback_id = None
        self._pick_place = None
        self._state = 0

    def setup_scene(self):
        assets_root_path = get_assets_root_path()

        # Add Jetbot at origin
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda",
            path="/World/Jetbot",
        )
        jetbot_xform = XformPrim("/World/Jetbot", reset_xform_op_properties=True)
        jetbot_xform.set_world_poses(positions=np.array([[0.0, 0.0, 0.035]]))

        # Add the Franka and the cube that Jetbot will deliver
        self._pick_place = PickPlaceTask(
            robot_path="/World/Franka",
            cube_path="/World/Cube",
            offset=(0.8, -0.3, 0.0),
            cube_positions=[(-0.65, 0.3, 0.0258)],
        )
        self._pick_place.setup_scene()

        # Newton needs a smaller physics timestep for the Franka grasp.
        self.physics_rate = 60.0
        self.set_world_settings(physics_dt=1.0 / self.physics_rate)
        if SimulationManager.get_active_physics_engine() == "newton":
            self.physics_rate = 600.0
            # `BaseSample` uses these settings when loading and resetting the simulation.
            self.set_world_settings(physics_dt=1.0 / self.physics_rate)
            articulation = Articulation("/World/Jetbot")
            articulation.set_dof_max_efforts([400, 400])
            articulation.set_dof_armatures([1, 1])

            # Tune only the seven Franka arm joints for the Newton grasp.
            # Preserve the authored finger gains and force limits.
            franka = self._pick_place.scenario.articulation
            arm_dofs = [franka.dof_names.index(f"panda_joint{i}") for i in range(1, 8)]
            franka.set_dof_armatures([0.1] * 7, dof_indices=arm_dofs)
            franka.set_dof_gains(
                dampings=[450, 450, 350, 350, 200, 200, 200],
                dof_indices=arm_dofs,
            )

    async def setup_post_load(self):
        self._jetbot = Articulation("/World/Jetbot")
        self._pick_place.initialize()
        self._pick_place.reset_robot()
        self._cube = self._pick_place.cubes[0]
        self._cube_goal = np.array([1.2, 0.0, 0.0])  # Target: Franka reaches from the side
        self._step_counter = 0

        self._physics_callback_id = SimulationManager.register_callback(
            self.physics_step, event=SimulationEvent.PHYSICS_POST_STEP
        )
        self._state = 0

    def physics_step(self, dt, context):
        # -- Begin state machine -- #
        if self._state == 0:
            # Jetbot pushes cube to Franka
            cube_pos = self._cube.get_world_poses()[0].numpy()[0]
            if np.linalg.norm(cube_pos[:2] - self._cube_goal[:2]) > 0.05:
                self._jetbot.set_dof_velocity_targets([[10.0, 10.0]])
            else:
                self._jetbot.set_dof_velocity_targets([[0.0, 0.0]])
                print("Cube delivered! Backing up...")
                self._state = 1
                self._step_counter = 0

        elif self._state == 1:
            # Jetbot backs up
            self._jetbot.set_dof_velocity_targets([[-8.0, -8.0]])
            self._step_counter += 1
            # Stop after 1.5 seconds
            if self._step_counter > 1.5 * self.physics_rate:
                self._jetbot.set_dof_velocity_targets(np.array([[0.0, 0.0]]))
                print("Franka starting pick-and-place...")
                self._state = 2
                self._step_counter = 0

        elif self._state == 2:
            # Let the shared motion-generation task execute the pick and place
            self._pick_place.step(dt)
        # -- End of state machine -- #

    async def setup_post_reset(self):
        self._state = 0
        self._step_counter = 0
        self._pick_place.reset_robot()

    def physics_cleanup(self):
        if self._physics_callback_id is not None:
            SimulationManager.deregister_callback(self._physics_callback_id)
            self._physics_callback_id = None
        if self._pick_place is not None:
            self._pick_place.cleanup()
```

## Summary

This tutorial covered the following topics:

1. Adding multiple robots and objects (cube) to the scene
2. Using `Cube`, `GeomPrim`, and `RigidPrim` to create pushable objects
3. Using the `Articulation` class to control different robot types
4. Having a mobile robot (Jetbot) push objects towards a manipulator (Franka)
5. Building state machine logic to coordinate pushing, backing up, and picking
6. Using `PickPlaceTask` for motion generation and gripper operations

### Next Steps

Continue on to the next tutorial in our Essential Tutorials series, [Multiple Robot Scenarios](Python_Scripting_and_Tutorials.md), to learn how to add multiple tasks and manage them.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: core_api_tutorials/tutorial_core_multiple_tasks | Multiple Robot Scenarios -->

# Multiple Robot Scenarios

Tutorial

## Learning Objectives

This tutorial describes how to create and manage multiple robot scenarios in NVIDIA Isaac Sim. It explains how to use parameterization and Python classes to scale your simulations with multiple instances of robots performing similar tasks. After this tutorial, you will have more experience building scalable multi-robot simulations in NVIDIA Isaac Sim.

*15-20 Minute Tutorial*

## Getting Started

**Prerequisites**

- Review [Adding Multiple Robots](Python_Scripting_and_Tutorials.md) prior to beginning this tutorial.

Begin with the source code open from the previous tutorial, [Adding Multiple Robots](Python_Scripting_and_Tutorials.md).

**Note**

Pressing **STOP**, then **PLAY** in this workflow might not reset the world properly. Use the **RESET** button instead.

## Organizing Robot Scenarios with Classes

When working with multiple robots performing similar tasks, it’s helpful to encapsulate the robot setup and control logic into reusable classes. This approach allows you to easily create multiple instances with different parameters (like position offsets).

The complete samples retain the Newton timestep and Franka arm settings from the previous tutorial. Only the scaling sample reserves additional contact capacity: at least 256 contacts per scenario, while preserving larger existing limits and unrelated MuJoCo options. It restores the previous Newton configuration when the stage closes, including after the sample UI is reloaded. Close the scene with **File > New** before replacing the sample or switching backends.

Create a `RobotScenario` class that manages a Jetbot pushing a cube to a Franka:

```python
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.objects import DomeLight, GroundPlane
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path

app_utils.enable_extension("isaacsim.robot_motion.examples")

from isaacsim.robot_motion.examples.manipulation import PickPlaceTask


class RobotScenario:
    """Encapsulates a Jetbot + Franka + Cube scenario with an offset."""

    def __init__(self, name: str, offset: np.ndarray = np.array([0.0, 0.0, 0.0])):
        self.name = name
        self.offset = offset
        self.state = 0
        self.step_counter = 0
        self.jetbot = None
        self.pick_place = None
        self.cube_goal = np.array([1.2, 0.0, 0.0]) + offset

    def setup_scene(self):
        """Create the robots and cube for this scenario."""
        assets_root_path = get_assets_root_path()
        base_path = f"/World/{self.name}"

        # Add Jetbot
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda",
            path=f"{base_path}/Jetbot",
        )
        jetbot_xform = XformPrim(f"{base_path}/Jetbot")
        jetbot_xform.reset_xform_op_properties()
        jetbot_xform.set_world_poses(positions=(self.offset + np.array([0.0, 0.0, 0.035])).tolist())

        # Add Franka and its shared motion-generation task
        robot_offset = self.offset + np.array([0.8, -0.3, 0.0])
        self.pick_place = PickPlaceTask(
            robot_path=f"{base_path}/Franka",
            cube_path=f"{base_path}/Cube",
            offset=tuple(robot_offset),
            cube_positions=[(-0.65, 0.3, 0.025)],
        )
        self.pick_place.setup_scene()

        if SimulationManager.get_active_physics_engine() == "newton":
            # Tune only the seven Franka arm joints for the Newton grasp.
            # Preserve the authored finger gains and force limits.
            franka = self.pick_place.scenario.articulation
            arm_dofs = [franka.dof_names.index(f"panda_joint{i}") for i in range(1, 8)]
            franka.set_dof_armatures([0.1] * 7, dof_indices=arm_dofs)
            franka.set_dof_gains(
                dampings=[450, 450, 350, 350, 200, 200, 200],
                dof_indices=arm_dofs,
            )

    def initialize(self):
        """Initialize articulation handles after scene load."""
        base_path = f"/World/{self.name}"
        self.jetbot = Articulation(f"{base_path}/Jetbot")
        self.pick_place.initialize()
        self.pick_place.reset_robot()
        self.cube = self.pick_place.cubes[0]

    def reset(self):
        """Reset the scenario state."""
        self.state = 0
        self.step_counter = 0
        self.pick_place.reset_robot()

    def step(self, dt):
        """Execute one step of the scenario logic."""
        if self.state == 0:
            # Jetbot pushes cube
            cube_pos = self.cube.get_world_poses()[0].numpy()[0]
            if np.linalg.norm(cube_pos[:2] - self.cube_goal[:2]) > 0.05:
                self.jetbot.set_dof_velocity_targets([10.0, 10.0])
            else:
                self.jetbot.set_dof_velocity_targets([0.0, 0.0])
                self.state = 1
                self.step_counter = 0

        elif self.state == 1:
            # Jetbot backs up
            self.jetbot.set_dof_velocity_targets([-8.0, -8.0])
            self.step_counter += 1
            if self.step_counter > 100:
                self.jetbot.set_dof_velocity_targets([0.0, 0.0])
                self.state = 2
                self.step_counter = 0

        elif self.state == 2:
            # Execute the shared Franka pick-and-place task
            self.pick_place.step(dt)


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()
        self._physics_callback_id = None
        self._scenarios = []
        self._scenario = None

    def setup_scene(self):
        self.set_world_settings(physics_dt=1.0 / 60.0)
        if SimulationManager.get_active_physics_engine() == "newton":
            # Set the timestep through `BaseSample` so load/reset preserve it.
            self.set_world_settings(physics_dt=1.0 / 600.0)

        GroundPlane("/World/ground_plane")
        dome_light = DomeLight("/World/DomeLight")
        dome_light.set_intensities(1000)

        # Create a single scenario
        self._scenario = RobotScenario(name="scenario_0", offset=np.array([0.0, 0.0, 0.0]))
        self._scenario.setup_scene()

    async def setup_post_load(self):
        self._scenario.initialize()

        self._physics_callback_id = SimulationManager.register_callback(
            self.physics_step, event=SimulationEvent.PHYSICS_POST_STEP
        )

    def physics_step(self, dt, context):
        self._scenario.step(dt)

    async def setup_post_reset(self):
        self._scenario.reset()

    def physics_cleanup(self):
        if self._physics_callback_id is not None:
            SimulationManager.deregister_callback(self._physics_callback_id)
            self._physics_callback_id = None
        if self._scenario is not None:
            self._scenario.pick_place.cleanup()
```

## Scaling to Multiple Scenarios

Adding the following operations:

Set number of scenarios:

```python
        self._num_scenarios = 3  # Number of parallel scenarios
```

Creating scenarios:

```python
        # Create multiple scenarios with Y-axis offsets
        for i in range(self._num_scenarios):
            offset = np.array([0.0, (i - 1) * 2.0, 0.0])  # Spread along Y-axis
            scenario = RobotScenario(name=f"scenario_{i}", offset=offset, randomize=False)
            scenario.setup_scene()
            self._scenarios.append(scenario)
```

Initializing scenarios:

```python
        # Initialize all scenarios
        for scenario in self._scenarios:
            scenario.initialize()
```

Stepping all scenarios:

```python
        # Step all scenarios
        for scenario in self._scenarios:
            scenario.step(dt)
```

Resetting all scenarios:

```python
        # Reset all scenarios
        for scenario in self._scenarios:
            scenario.reset()
```

Clean up:

```python
            for scenario in self._scenarios:
                scenario.pick_place.cleanup()
            self._scenarios = []
```

Complete code:

```python
from copy import deepcopy
from dataclasses import replace

import carb.eventdispatcher
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.usd
from isaacsim.core.experimental.objects import DomeLight, GroundPlane
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.storage.native import get_assets_root_path

app_utils.enable_extension("isaacsim.robot_motion.examples")

from isaacsim.robot_motion.examples.manipulation import PickPlaceTask


class RobotScenario:
    """Encapsulates a Jetbot + Franka + Cube scenario with an offset."""

    def __init__(self, name: str, offset: np.ndarray = np.array([0.0, 0.0, 0.0]), randomize: bool = False):
        self.name = name
        self.offset = offset
        self.state = 0
        self.step_counter = 0
        self.randomize = randomize
        self.jetbot = None
        self.pick_place = None
        self.cube_goal = np.array([1.2, 0.0, 0.0]) + offset

        # Randomize cube goal position if enabled
        if self.randomize:
            random_x = np.random.uniform(1.0, 1.6)
            self.cube_goal = np.array([random_x, 0.0, 0.0]) + offset
        else:
            self.cube_goal = np.array([1.2, 0.0, 0.0]) + offset

    def setup_scene(self):
        """Create the robots and cube for this scenario."""
        assets_root_path = get_assets_root_path()
        base_path = f"/World/{self.name}"

        # Add Jetbot
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda",
            path=f"{base_path}/Jetbot",
        )
        jetbot_xform = XformPrim(f"{base_path}/Jetbot")
        jetbot_xform.reset_xform_op_properties()
        jetbot_xform.set_world_poses(positions=(self.offset + np.array([0.0, 0.0, 0.035])).tolist())

        # Add Franka and its shared motion-generation task
        robot_offset = self.offset + np.array([0.8, -0.3, 0.0])
        self.pick_place = PickPlaceTask(
            robot_path=f"{base_path}/Franka",
            cube_path=f"{base_path}/Cube",
            offset=tuple(robot_offset),
            cube_positions=[(-0.65, 0.3, 0.025)],
        )
        self.pick_place.setup_scene()

        if SimulationManager.get_active_physics_engine() == "newton":
            # Tune only the seven Franka arm joints for the Newton grasp.
            # Preserve the authored finger gains and force limits.
            franka = self.pick_place.scenario.articulation
            arm_dofs = [franka.dof_names.index(f"panda_joint{i}") for i in range(1, 8)]
            franka.set_dof_armatures([0.1] * 7, dof_indices=arm_dofs)
            franka.set_dof_gains(
                dampings=[450, 450, 350, 350, 200, 200, 200],
                dof_indices=arm_dofs,
            )

    def initialize(self):
        """Initialize articulation handles after scene load."""
        base_path = f"/World/{self.name}"
        self.jetbot = Articulation(f"{base_path}/Jetbot")
        self.pick_place.initialize()
        self.pick_place.reset_robot()
        self.cube = self.pick_place.cubes[0]

    def reset(self):
        """Reset the scenario state."""
        self.state = 0
        self.step_counter = 0
        self.pick_place.reset_robot()

    def step(self, dt):
        """Execute one step of the scenario logic."""
        if self.state == 0:
            # Jetbot pushes cube
            cube_pos = self.cube.get_world_poses()[0].numpy()[0]
            if np.linalg.norm(cube_pos[:2] - self.cube_goal[:2]) > 0.05:
                self.jetbot.set_dof_velocity_targets([10.0, 10.0])
            else:
                self.jetbot.set_dof_velocity_targets([0.0, 0.0])
                self.state = 1
                self.step_counter = 0

        elif self.state == 1:
            # Jetbot backs up
            self.jetbot.set_dof_velocity_targets([-8.0, -8.0])
            self.step_counter += 1
            if self.step_counter > 100:
                self.jetbot.set_dof_velocity_targets([0.0, 0.0])
                self.state = 2
                self.step_counter = 0

        elif self.state == 2:
            # Execute the shared Franka pick-and-place task
            self.pick_place.step(dt)


class HelloWorld(BaseSample):
    def __init__(self) -> None:
        super().__init__()
        self._physics_callback_id = None
        self._previous_newton_config = None
        self._stage_close_subscription = None
        self._scenarios = []
        # -- Begin setting scenario number -- #
        self._num_scenarios = 3  # Number of parallel scenarios
        # -- End of setting scenario number -- #

    def setup_scene(self):
        self.set_world_settings(physics_dt=1.0 / 60.0)
        if SimulationManager.get_active_physics_engine() == "newton":
            # Set the timestep through `BaseSample` so load/reset preserve it.
            self.set_world_settings(physics_dt=1.0 / 600.0)
            # Reserve contact capacity for the parallel scenarios without changing other solver options.
            from isaacsim.physics.newton import (
                MuJoCoSolverConfig,
                NewtonConfig,
                configure_newton,
                get_newton_config,
            )

            config = deepcopy(get_newton_config() or NewtonConfig())
            solver_cfg = config.solver_cfg
            # Reserve MuJoCo capacity only; preserve explicit choices of other solvers.
            if solver_cfg.solver_type in ("None", "mujoco"):
                if self._previous_newton_config is None:
                    self._previous_newton_config = deepcopy(config)
                if not isinstance(solver_cfg, MuJoCoSolverConfig):
                    solver_cfg = MuJoCoSolverConfig()
                config.solver_cfg = replace(solver_cfg, nconmax=max(solver_cfg.nconmax or 0, 256 * self._num_scenarios))
                configure_newton(config)
                # Own the restore hook independently of the UI, including sample reloads.
                self._stage_close_subscription = carb.eventdispatcher.get_eventdispatcher().observe_event(
                    event_name=omni.usd.get_context().stage_event_name(omni.usd.StageEventType.CLOSED),
                    on_event=lambda event: self.physics_cleanup(),
                    observer_name="scaling_tutorial.on_stage_closed",
                )

        GroundPlane("/World/ground_plane")
        dome_light = DomeLight("/World/DomeLight")
        dome_light.set_intensities(1000)

        # -- Begin creating scenarios -- #
        # Create multiple scenarios with Y-axis offsets
        for i in range(self._num_scenarios):
            offset = np.array([0.0, (i - 1) * 2.0, 0.0])  # Spread along Y-axis
            scenario = RobotScenario(name=f"scenario_{i}", offset=offset, randomize=False)
            scenario.setup_scene()
            self._scenarios.append(scenario)
        # -- End of creating scenarios -- #

    async def setup_post_load(self):
        # -- Begin initializing scenarios -- #
        # Initialize all scenarios
        for scenario in self._scenarios:
            scenario.initialize()
        # -- End of initializing scenarios -- #

        self._physics_callback_id = SimulationManager.register_callback(
            self.physics_step, event=SimulationEvent.PHYSICS_POST_STEP
        )

    def physics_step(self, dt, context):
        # -- Begin stepping scenarios -- #
        # Step all scenarios
        for scenario in self._scenarios:
            scenario.step(dt)
        # -- End of stepping scenarios -- #

    async def setup_post_reset(self):
        # -- Begin resetting scenarios -- #
        # Reset all scenarios
        for scenario in self._scenarios:
            scenario.reset()
        # -- End of resetting scenarios -- #

    def physics_cleanup(self):
        try:
            if self._physics_callback_id is not None:
                SimulationManager.deregister_callback(self._physics_callback_id)
                self._physics_callback_id = None
            # -- Begin remove all scenarios -- #
            for scenario in self._scenarios:
                scenario.pick_place.cleanup()
            self._scenarios = []
            # -- End of remove all scenarios -- #
        finally:
            self._stage_close_subscription = None
            if self._previous_newton_config is not None:
                from isaacsim.physics.newton import configure_newton

                configure_newton(self._previous_newton_config)
                self._previous_newton_config = None
```

## Adding Randomization

To make simulations more interesting, you can add randomization to the scenario parameters. In the `setup_scene` method above, set `randomize=True` when creating each scenario:

```python
for i in range(self._num_scenarios):
    offset = np.array([0.0, (i - 1) * 2.0, 0.0])  # Spread along Y-axis
    scenario = RobotScenario(name=f"scenario_{i}", offset=offset, randomize=True)
    scenario.setup_scene()
    self._scenarios.append(scenario)
```

## Best Practices for Scaling

When creating large-scale multi-robot simulations:

1. **Use unique paths**: Each scenario should use unique USD prim paths to avoid conflicts. The `RobotScenario` class uses the scenario name to create unique paths like `/World/scenario_0/Jetbot`.
2. **Manage state independently**: Each scenario instance maintains its own state variables, allowing scenarios to progress independently.
3. **Clean up properly**: The `physics_cleanup` method ensures callbacks are deregistered and scenario lists are cleared when the simulation is stopped.
4. **Consider performance**: With many scenarios, consider reducing physics step frequency or using GPU-accelerated simulation for better performance.

## Summary

This tutorial covered the following topics:

1. Organizing robot scenarios into reusable Python classes
2. Using the `offset` parameter to position multiple scenarios in the world
3. Scaling to multiple parallel scenarios with a simple loop
4. Adding randomization to scenario parameters
5. Best practices for managing multiple robot instances

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: core_api_tutorials/tutorial_core_adding_props | Adding Props -->

# Adding Props

Tutorial

## Learning Objectives

This tutorial shows how to add objects to the scene and configure them for simulation.

*10-15 Minute Tutorial*

## Adding Rubik’s Cube

Start by adding a Rubik’s Cube to the scene.

1. Create a new stage on Isaac Sim by clicking on the **File** tab and then clicking on **New Stage**.
2. In the Content Browser, go to `Isaac Sim` > `Props` > `Rubiks_Cube` > `rubiks_cube.usd` and drag and drop the `rubiks_cube.usd` file into the stage. This will add a Rubik’s Cube to the scene as a payload.
3. Left click on the Rubik’s Cube and in the properties panel, set the `Position` to `(0, 0, 0.1)`.
4. On the stage, right click `Create` > `Isaac` > `Environment` > `Flat Grid` to create a flat ground.
5. Click `PLAY` to start the simulation, you will see the Rubik’s Cube is not falling to the ground. This is because the Rubik’s Cube is not a rigid body.
6. Click `STOP` to stop the simulation.

## Configure Physics Properties

### Add Rigid Body Properties

1. Right click on the Rubik’s Cube and select `Add` > `Physics` > `Rigid Body`. This will add a rigid body attribute to the Rubik’s Cube and it will be affected by physics.
2. Now, click `PLAY` to start the simulation, you will see the Rubik’s Cube fall through the ground, this is because the Rubik’s Cube does not have a collision shape. Click `STOP` to stop the simulation.

### Add Collision Properties

1. Right click on the Rubik’s Cube and select `Add` > `Physics` > `Collider Presets`. This will add a collision attribute to the Rubik’s Cube and it will collide with other objects.
2. Now, click `PLAY` to start the simulation, you will see the Rubik’s Cube fall on the ground. Click `STOP` to stop the simulation.

### Add Mass

In addition to collision, you can also add mass, inertia, and center of mass to the Rubik’s Cube to configure its physical properties.

1. Right click on the Rubik’s Cube and select `Add` > `Physics` > `Mass`. This will add a mass attribute to the Rubik’s Cube.
2. In the properties panel, scroll down to the `Mass` section and set the `Mass` to `0.1` to make it weigh 100 grams.

**Note**

In addition to mass, you can also set the `Density`, `Center of Mass`, `Diagonal Inertia`, and `Principal Axes` of the object.

Setting the mass to 0 will make the simulation to compute it at runtime based on its volume (assuming 1000 kg/m^3 if density is not specified).

### Visualize Collision Shapes

Right click on the `Eye` on the top left of the viewport and select `Show By Type` > `Physics` > `Coliders` > `All`. This will show the collision shapes everything in the scene.

The ground plane’s collider is pink to denote it is a static object. The Rubik’s Cube is a dynamic object, so it falls to the ground and its collider is green.

**Note**

You can adjust the collider type by left clicking on the `RubikCube` mesh at `World/rubiks_cube/RubikCube` and scroll down to the `Physics/Collider` section, and select a different approximate type in the `Approximation` tab.

### Customize Collider

Let’s customize the collider for the Rubik’s Cube, by making it a sphere and easier to roll

1. Left click on the `RubikCube` mesh at `World/rubiks_cube/RubikCube` and scroll down to the `Physics/Collider` section, press the `x` on the right to delete the current collider.
2. Left click on the `rubiks_cube` Xform and select `Create` > `Shape` > `Sphere`. This will add a sphere shape around the Rubik’s Cube.
3. Scroll down to the `Geometry` section and set the `Radius` to `0.07` to make the sphere smaller to match the Rubik’s Cube.
4. Add a Collider to the sphere by selecting `Add` > `Physics` > `Collider Presets`.
5. Hide the Sphere by unckecking the eye icon to the right of the sphere on the stage.
6. Slant the groundplane by going to `FlatGrid` and Click on `Toggle Offset Mode` icon on the right of `Transform` in the Properties panel, then setting the `Rotation` to `(10, 0, 0)` to give it a 10 degree slope.
7. Click `PLAY` to start the simulation, you will see the Rubik’s Cube rolls on the ground. Click `STOP` to stop the simulation.

### Add Physics Materials

You can also apply surface properties to the Rubik’s Cube by adding a physics material.

1. Left click on the Rubik’s Cube and in the properties panel, set the `Position` to `(0, 0, 1)` to move it up.
2. Right click on the Rubik’s Cube and select `Create` > `Physics` > `Physics Material`. Check `Rigid Body Material`. This will add a physics material attribute to the Rubik’s Cube. Drag it to the `World/rubiks_cube/Looks` scope.
3. In the properties panel, scroll down to the `Physics Material` section and set the `Restitution` to `1` to make it bounce.
4. Select the `Sphere` collider we created earlier and in the properties panel, scroll down to the `Physics/Physics material on selected Material` section and select the `Physics Material` we just created at `/World/rubiks_cube/Looks/PhysicsMaterial`.
5. Click `PLAY` to start the simulation, you will see the Rubik’s Cube rolls on the ground and bounces. Click `STOP` to stop the simulation.

**Note**

You can also set the `Static Friction` and `Dynamic Friction` as well.

**Note**

The completed asset is available at `Isaac Sim` > `Samples` > `Rigging` > `RubiksCube` > `rubiks_cube.usd` in the Content Browser.

### Tips

- Object rigid body api should be applied to the default prim of the object.
- collision API should be applied to the mesh prim of the object, and it should be applied as a **physXSchema**

### What’s Next?

Extending from the concepts above, you assemble more complex collision shapes using basic shapes. For example, in the image below, we approximated a bearing collider using cylinders and rectangles.

## Summary

This tutorial covered the following topics:

1. Adding objects to the scene.
2. Configuring object physics properties.
3. Customize object collision shapes.
4. Apply physics materials to objects.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: python_scripting/index | Python Scripting and Tutorials -->

# Python Scripting and Tutorials

Developer Reference

## Concepts

- [Standalone vs Interactive Python](Python_Scripting_and_Tutorials.md)
- [Core API Overview](Python_Scripting_and_Tutorials.md)
- [Python Environment](Python_Scripting_and_Tutorials.md)

## Snippets

- [Scene Setup Snippets and Examples](Python_Scripting_and_Tutorials.md)
- [Util Snippets](Python_Scripting_and_Tutorials.md)
- [Robot Simulation Snippets](Python_Scripting_and_Tutorials.md)

## API Reference

- [API Documentation](API_Documentation.md)

## Tutorials

- [Core API Tutorial Series](Python_Scripting_and_Tutorials.md)

---

<!-- page: python_scripting/manual_standalone_python | Python Environment -->

# Python Environment

Developer Reference

This document will cover:

- Details about how running standalone Python scripts works.
- A short list of interesting/useful standalone Python scripts to try.
- Resources to develop Python scripts for NVIDIA Isaac Sim, such as VSCode and Jupyter Notebook support.

## How the bundled Python launchers work

The launcher sets up the Python environment and runs the interpreter packaged with Omniverse. It sets `EXP_PATH` to the apps directory so the application can locate its `.kit` files. It sets `ISAAC_PATH` to the installation directory, `CARB_APP_PATH` to the Kit directory, and `PYTHONPATH` to include the extensions’ Python interfaces. Set `PYTHONEXE` to override the packaged interpreter.

**Linux**

`python.sh` uses its script directory to locate the apps and source `setup_python_env.sh`. The setup script adds the shared library directories to `LD_LIBRARY_PATH`.

```bash
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export EXP_PATH=$SCRIPT_DIR/apps
source ${SCRIPT_DIR}/setup_python_env.sh
```

The launcher defaults to `kit/python/bin/python3`.

**Windows (Command Prompt)**

`python.bat` uses its script directory to call `setup_python_env.bat` and locate the apps.

```winbatch
if exist "%~dp0setup_python_env.bat" (
    call "%~dp0setup_python_env.bat"
)
set EXP_PATH=%~dp0apps
```

The launcher runs the packaged Python interpreter from `kit\python`.

### ROS 2 environment setup

The launchers configure the bundled ROS 2 libraries when `ROS_DISTRO` is unset. They preserve explicit environment settings.

From the installation directory, run your script with the bundled launcher. Replace the example path with the path to your script.

**Linux**

`python.sh` selects ROS 2 Jazzy on Ubuntu releases before 26.04 and ROS 2 Lyrical on Ubuntu 26.04 or newer and other Linux releases. The launcher defaults to `rmw_fastrtps_cpp` and adds the bundled libraries to `LD_LIBRARY_PATH`.

```bash
./python.sh path/to/standalone/script.py
```

To skip automatic ROS configuration, pass `--no-ros-env` before the script path.

```bash
./python.sh --no-ros-env path/to/standalone/script.py
```

**Windows (Command Prompt)**

`python.bat` selects ROS 2 Jazzy and defaults to `rmw_zenoh_cpp`. It adds the bundled ROS 2 prefix to `AMENT_PREFIX_PATH` and prepends the bundled libraries to `PATH`. Start in a clean Command Prompt outside Pixi with `ROS_DISTRO` unset.

```winbatch
.\python.bat path\to\standalone\script.py
```

Use the command above for bundled Jazzy. Passing `--no-ros-env` before the script path causes Python to reject the option. For custom packages, Lyrical, and WSL2, see the [standalone setup for your ROS distribution](Installation.md).

For manual ROS environment configuration, see [Launch the simulator](Installation.md).

## SimulationApp

The [SimulationApp Class](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.simulation_app/docs/index.html) provides convenience functions to manage the lifetime of a NVIDIA Isaac Sim application.

### Usage Example:

The following code provides a usage example for how SimulationApp can be used to create an app, step forward in time and then exit.

**Note**

Any Omniverse level imports **must** occur after the class is instantiated. Because APIs are provided by the extension/runtime plugin system, it must be loaded before they will be available to import.

**Important**

When running headless:

- Set `"headless": True` in the config when initializing `SimulationApp`
- Any calls that create/open a matplotlib window need to be commented out

```python
from isaacsim import SimulationApp

# Simple example showing how to start and stop the helper
simulation_app = SimulationApp({"headless": True})

### Perform any omniverse imports here after the helper loads ###

simulation_app.update()  # Render a single frame
simulation_app.close()  # Cleanup application
```

### Details: How `SimulationApp` works

Although `SimulationApp` further configures the application and exposes APIs, there are some fundamental steps in any Omniverse Kit-based implementation that must be executed.

The first is to get the carbonite framework. The bundled Python launcher sets the `CARB_APP_PATH`, `ISAAC_PATH`, and `EXP_PATH` environment variables.

```python
import carb
import omni.kit.app

framework = carb.get_framework()
framework.load_plugins(
    loaded_file_wildcards=["omni.kit.app.plugin"],
    search_paths=[os.path.abspath(f'{os.environ["CARB_APP_PATH"]}/kernel/plugins')],
)
```

After loading the framework, it is possible to configure the start arguments before loading the application. For example:

```python
# Inject a experience config
sys.argv.insert(1, f'{os.environ["EXP_PATH"]}/isaacsim.exp.base.python.kit')

# Add paths to extensions
sys.argv.append(f"--ext-folder")
sys.argv.append(f'{os.path.abspath(os.environ["ISAAC_PATH"])}/exts')

# Run headless
sys.argv.append("--no-window")
```

And then start the application.

```python
app = omni.kit.app.get_app()
app.startup("Isaac-Sim", os.environ["CARB_APP_PATH"], sys.argv)
```

Shutting down a running application is done by calling `shutdown` and then unloading the framework:

```python
app.shutdown()
framework.unload_all_plugins()
```

### Enabling additional extensions

There are two methods for adding additional extensions:

1. Under `[dependencies]` section in an experience file (e.g.: `apps/isaacsim.exp.base.python.kit`):

   ```python
   # [dependencies]
   # # Enable the layers and stage windows in the UI
   # "omni.kit.window.stage" = {}
   # "omni.kit.widget.layers" = {}
   ```

2. From Python code:

   ```python
   from isaacsim import SimulationApp
   
   # Start the application
   simulation_app = SimulationApp({"headless": False})
   
   # Get the utility to enable extensions
   from isaacsim.core.utils.extensions import enable_extension
   
   # Enable the layers and stage windows in the UI
   enable_extension("omni.kit.widget.stage")
   enable_extension("omni.kit.widget.layers")
   
   simulation_app.update()
   ```

## Standalone Example Scripts

### Time Stepping

This sample shows how to start an Omniverse Kit Python app and then create callbacks which get called each rendering frame and each physics timestep. It also shows the different ways to step physics and rendering.

The sample can be executed by running the following:

**Linux**

```bash
./python.sh standalone_examples/deprecated/api/isaacsim.core.api/time_stepping.py
```

**Windows**

```bat
.\python.bat standalone_examples\deprecated\api\isaacsim.core.api\time_stepping.py
```

### Livestream

This sample demonstrates how to enable livestreaming when running in native Python.

See [Isaac Sim WebRTC Streaming Client](Installation.md) for more information on running the client.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.simulation_app/livestream.py
```

**Windows**

```bat
.\python.bat standalone_examples\api\isaacsim.simulation_app\livestream.py
```

**Note**

- Running livestream.py will not have all of the default Isaac Sim extensions enabled. See [enabling additional extensions](Python_Scripting_and_Tutorials.md) for more information.

---

<!-- page: python_scripting/environment_setup | Scene Setup Snippets and Examples -->

# Scene Setup Snippets and Examples

Developer Reference

Use these Python snippets and standalone examples to set up a scene in Isaac Sim.

## Objects Creation and Manipulation

**Note**

The following scripts should only be run on the default new stage and only once. You can try these by creating a new stage via *File > New* and running from *Window > Script Editor*

### Rigid Object Creation

The following snippet adds a dynamic cube with given properties and a ground plane to the scene.

```python
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.objects import Cube, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim

stage_utils.define_prim("/World/physicsScene", "PhysicsScene")
GroundPlane("/World/groundPlane", sizes=10, colors=np.array([0.5, 0.5, 0.5]), templates=None)
cube = Cube(
    "/World/cube",
    positions=np.array([-0.5, -0.2, 1.0]),
    scales=np.array([0.5, 0.5, 0.5]),
    colors=np.array([0.2, 0.3, 0.0]),
)
RigidPrim(cube.paths, masses=[1.0])
GeomPrim(cube.paths, apply_collision_apis=True)
```

### View Objects

*View* classes in this extension are collections of similar prims. View classes manipulate the underlying objects in a vectorized way. Many View APIs can operate directly on USD data after the wrapper is created.

```python
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim

cube = Cube("/World/cube_0")
GeomPrim(cube.paths, apply_collision_apis=True)
rigid_prim = RigidPrim("/World/cube_[0-100]", masses=[1.0])
# rigid_prim can now be used for USD-backed batched operations
```

Tensor-backed physics APIs require the timeline to be playing before they can be queried. When using *Window > Script Editor*, initialize them asynchronously as follows:

```python
import asyncio

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import Cube, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim


async def init():
    stage_utils.define_prim("/World/physicsScene", "PhysicsScene")
    GroundPlane("/World/groundPlane", positions=[0.0, 0.0, -1.0])
    cube = Cube("/World/cube_0")
    GeomPrim(cube.paths, apply_collision_apis=True)
    rigid_prim = RigidPrim("/World/cube_[0-100]", masses=[1.0])
    app_utils.play()
    await app_utils.update_app_async()
    print("Physics tensor view initialized:", rigid_prim.is_physics_tensor_entity_valid())
    app_utils.stop()


asyncio.ensure_future(init())
```

See [Development Methods](Workflows.md) tutorial for more details about various workflows for developing in Isaac Sim.

### Create RigidPrim

The following snippet adds three cubes to the scene and creates a *RigidPrim* (formerly *RigidPrimView*) to manipulate the batch.

```python
import asyncio

import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.objects import Cube, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim


async def example():
    stage_utils.define_prim("/World/physicsScene", "PhysicsScene")
    GroundPlane("/World/groundPlane", positions=[0.0, 0.0, -1.0])

    # create rigid cubes
    cube_paths = [f"/World/cube_{i}" for i in range(3)]
    Cube(cube_paths)
    GeomPrim(cube_paths, apply_collision_apis=True)

    # create the view object to batch manipulate the cubes
    rigid_prim = RigidPrim("/World/cube_[0-2]", masses=[1.0])
    # set world poses
    rigid_prim.set_world_poses(positions=np.array([[0, 0, 2], [0, -2, 2], [0, 2, 2]]))


asyncio.ensure_future(example())
```

See the [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html#isaacsim.core.experimental.prims.RigidPrim) for all the possible operations supported by `RigidPrim`.

### Create RigidPrim With Contact Filters

There are scenarios where you are interested in net contact forces on each body and contact forces between specific bodies. This can be achieved by constructing a *RigidPrim* with contact filters.

```python
import asyncio

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.objects import Cube, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim


async def example():
    stage_utils.define_prim("/World/physicsScene", "PhysicsScene")
    GroundPlane("/World/groundPlane")

    # create three rigid cubes sitting on top of three others
    bottom_box_paths = [f"/World/bottom_box_{i+1}" for i in range(3)]
    top_box_paths = [f"/World/top_box_{i+1}" for i in range(3)]
    Cube(bottom_box_paths, sizes=2, colors=np.array([0.5, 0, 0]))
    Cube(top_box_paths, sizes=2, colors=np.array([0, 0, 0.5]))
    GeomPrim(bottom_box_paths + top_box_paths, apply_collision_apis=True)

    # Specify top boxes as filters to receive contact forces between the bottom and top boxes.
    bottom_box = RigidPrim(
        bottom_box_paths,
        masses=[1.0],
        positions=np.array([[0, 0, 1.0], [-5.0, 0, 1.0], [5.0, 0, 1.0]]),
        contact_filter_paths=top_box_paths,
        max_contact_count=30,
    )
    top_box = RigidPrim(
        top_box_paths,
        masses=[1.0],
        positions=np.array([[0.0, 0, 3.0], [-5.0, 0, 3.0], [5.0, 0, 3.0]]),
    )
    bottom_box.set_enabled_contact_tracking([True])
    top_box.set_enabled_contact_tracking([True])

    app_utils.play()
    await app_utils.update_app_async(steps=10)

    # net contact forces acting on the bottom boxes
    print(bottom_box.get_net_contact_forces().numpy())
    # contact forces between the top and the bottom boxes
    print(bottom_box.get_contact_force_matrix().numpy())
    app_utils.stop()


asyncio.ensure_future(example())
```

More detailed information about the friction and contact forces can be obtained from the `get_friction_data` and `get_contact_force_data` respectively. These APIs provide all the contact forces and contact points between pairs of the sensor prims and filter prims. `get_contact_force_data` API provides the contact distances and contact normal vectors as well.

In the example below, we add three boxes to the scene and apply a tangential force of magnitude 10 to each. Then we use the aforementioned APIs to receive all the contact information and sum across all the contact points to find the friction/normal forces between the boxes and the ground plane.

```python
import asyncio

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.materials import RigidBodyMaterial
from isaacsim.core.experimental.objects import Cube, GroundPlane
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from pxr import PhysxSchema


async def contact_force_example():
    g = 10
    await stage_utils.create_new_stage_async()
    stage_utils.define_prim("/World/physicsScene", "PhysicsScene")
    ground_plane = GroundPlane("/World/GroundPlane")
    material = RigidBodyMaterial(
        "/World/PhysicsMaterials",
        static_frictions=[0.5],
        dynamic_frictions=[0.5],
    )
    # create three rigid cubes sitting on top of three others
    cube_paths = [f"/World/Box_{i+1}" for i in range(3)]
    Cube(cube_paths, sizes=2, colors=np.array([0, 0, 0.5]))
    cube_geoms = GeomPrim(cube_paths, apply_collision_apis=True)
    cube_geoms.apply_physics_materials(material)

    # Creating RigidPrim with contact relevant keywords allows receiving contact information
    # In the following we indicate that we are interested in receiving up to 30 contact points data between the boxes and the ground plane
    box_view = RigidPrim(
        cube_paths,
        masses=[1.0],
        positions=np.array([[0, 0, 1.0], [-5.0, 0, 1.0], [5.0, 0, 1.0]]),
        contact_filter_paths=["/World/GroundPlane/collisionPlane"],
        max_contact_count=3 * 10,  # we don't expect more than 10 contact points for each box
    )
    if SimulationManager.get_active_physics_engine() == "physx":
        box_view.set_sleep_thresholds([0.0])
        box_view.set_enabled_contact_tracking([True])
        GeomPrim.ensure_api(ground_plane.planes.prims, PhysxSchema.PhysxContactReportAPI)

    app_utils.play()
    await app_utils.update_app_async()

    forces = np.array([[g, 0, 0], [g, 0, 0], [g, 0, 0]])
    box_view.apply_forces(forces)
    await app_utils.update_app_async(steps=5)

    # tangential forces
    friction_forces, friction_points, friction_pair_contacts_count, friction_pair_contacts_start_indices = (
        box_view.get_friction_data(dt=1 / 60)
    )
    # normal forces
    forces, points, normals, distances, pair_contacts_count, pair_contacts_start_indices = (
        box_view.get_contact_force_data(dt=1 / 60)
    )
    friction_forces = friction_forces.numpy()
    forces = forces.numpy()
    normals = normals.numpy()
    pair_contacts_count = pair_contacts_count.numpy()
    pair_contacts_start_indices = pair_contacts_start_indices.numpy()
    friction_pair_contacts_count = friction_pair_contacts_count.numpy()
    friction_pair_contacts_start_indices = friction_pair_contacts_start_indices.numpy()
    # pair_contacts_count, pair_contacts_start_indices are tensors of size num_sensors x num_filters
    # friction_pair_contacts_count, friction_pair_contacts_start_indices are tensors of size num_sensors x num_filters
    # use the following tensors to sum across all the contact points
    force_aggregate = np.zeros((len(box_view), box_view.num_contact_filters, 3))
    friction_force_aggregate = np.zeros((len(box_view), box_view.num_contact_filters, 3))

    # process contacts for each pair i, j
    for i in range(pair_contacts_count.shape[0]):
        for j in range(pair_contacts_count.shape[1]):
            start_idx = pair_contacts_start_indices[i, j]
            friction_start_idx = friction_pair_contacts_start_indices[i, j]
            count = pair_contacts_count[i, j]
            friction_count = friction_pair_contacts_count[i, j]
            # sum/average across all the contact points for each pair
            pair_forces = forces[start_idx : start_idx + count]
            pair_normals = normals[start_idx : start_idx + count]
            force_aggregate[i, j] = np.sum(pair_forces * pair_normals, axis=0)

            # sum/average across all the friction pairs
            pair_forces = friction_forces[friction_start_idx : friction_start_idx + friction_count]
            friction_force_aggregate[i, j] = np.sum(pair_forces, axis=0)

    print("friction forces: \n", friction_force_aggregate)
    print("contact forces: \n", force_aggregate)
    # get_contact_force_matrix API is equivalent to the summation of the individual contact forces computed above
    print("contact force matrix: \n", box_view.get_contact_force_matrix(dt=1 / 60).numpy())
    # get_net_contact_forces API is the summation of the all forces
    # in the current example because all the potential contacts are captured by the choice of our filter prims (/World/GroundPlane/collisionPlane)
    # the following is similar to the reduction of the contact force matrix above across the filters
    print("net contact force: \n", box_view.get_net_contact_forces(dt=1 / 60).numpy())
    app_utils.stop()


asyncio.ensure_future(contact_force_example())
```

See the [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html#isaacsim.core.experimental.prims.RigidPrim) for more information about contact APIs on `RigidPrim`.

### Set Mass Properties for a Mesh

The snippet below shows how to set the mass of a physics object. Density can be specified as an alternative to mass; do not author both on the same body unless you also author inertia. With Newton, setting mass and density without `diagonalInertia` triggers a warning; see [Asset compatibility](Physics.md).

```python
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim

cube = Cube("/World/Cube")
# Make it a rigid body
geom_prim = GeomPrim(cube.paths, apply_collision_apis=True)
geom_prim.set_collision_approximations(["convexHull"])

rigid_prim = RigidPrim(cube.paths)
rigid_prim.set_masses([10.0])
# Alternatively, set density instead of mass. Setting both without diagonalInertia
# makes Newton ignore body-level density and warn at import.
# rigid_prim.set_densities([1000.0])
```

### Get Size of a Mesh

The snippet below shows how to get the size of a mesh.

```python
import isaacsim.core.experimental.utils.bounds as bounds_utils
from isaacsim.core.experimental.objects import Cone

cone = Cone("/World/Cone")
# Get the size
aabb = bounds_utils.compute_aabb(cone.paths[0])
prim_size = aabb[3:] - aabb[:3]
print(prim_size)
```

### Apply Semantic Data on Entire Stage

The snippet below shows how to programmatically apply semantic data on objects by iterating the entire stage.

```python
import isaacsim.core.experimental.utils.semantics as semantics_utils
import omni.usd


def remove_prefix(name, prefix):
    if name.startswith(prefix):
        return name[len(prefix) :]
    return name


def remove_numerical_suffix(name):
    suffix = name.split("_")[-1]
    if suffix.isnumeric():
        return name[: -len(suffix) - 1]
    return name


def remove_underscores(name):
    return name.replace("_", "")


stage = omni.usd.get_context().get_stage()
for prim in stage.Traverse():
    if prim.GetTypeName() == "Mesh":
        label = str(prim.GetPrimPath()).split("/")[-1]
        label = remove_prefix(label, "SM_")
        label = remove_numerical_suffix(label)
        label = remove_underscores(label)
        semantics_utils.add_labels(prim, labels=[label], taxonomy="class")
```

### Convert Asset to USD

The below script will convert a non-USD asset like OBJ/STL/FBX to USD. This is meant to be used inside the [Script Editor](Development_Tools.md). For running it as a [Standalone Application](Workflows.md), Check [Python Environment](Python_Scripting_and_Tutorials.md). The input mesh path is illustrative and should be replaced with the asset path you want to convert.

```python
import asyncio
import tempfile
from pathlib import Path

import carb
import omni


async def convert_asset_to_usd(input_obj: str, output_usd: str):
    import omni.kit.asset_converter

    def progress_callback(progress, total_steps):
        pass

    converter_context = omni.kit.asset_converter.AssetConverterContext()
    # setup converter and flags
    # converter_context.ignore_material = False
    # converter_context.ignore_animation = False
    # converter_context.ignore_cameras = True
    # converter_context.single_mesh = True
    # converter_context.smooth_normals = True
    # converter_context.preview_surface = False
    # converter_context.support_point_instancer = False
    # converter_context.embed_mdl_in_usd = False
    # converter_context.use_meter_as_world_unit = True
    # converter_context.create_world_as_default_root_prim = False
    instance = omni.kit.asset_converter.get_instance()
    task = instance.create_converter_task(input_obj, output_usd, progress_callback, converter_context)
    success = await task.wait_until_finished()
    if not success:
        carb.log_error(f"{task.get_status()}, {task.get_error_message()}")
    print("converting done")


demo_dir = Path(tempfile.gettempdir()) / "isaacsim_asset_converter_demo"
demo_dir.mkdir(parents=True, exist_ok=True)

# This repo mesh path is illustrative; replace it with the path to your own OBJ/STL/FBX asset.
input_asset = Path("source/standalone_examples/data/torus/torus.stl")
output_usd = demo_dir / "torus.usd"
asyncio.ensure_future(convert_asset_to_usd(str(input_asset), str(output_usd)))
```

The details about the optional import options in the converter context can be found [here](https://docs.omniverse.nvidia.com/extensions/latest/ext_asset-converter.html).

## Standalone Examples

### Load USD Stage

This sample demonstrates how to load a USD stage and start simulating it.

Pass an asset-root-relative path or a full asset URL to `--usd_path`. Keep forward slashes in the asset path on either platform.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.simulation_app/load_stage.py --usd_path /Isaac/Environments/Simple_Room/simple_room.usd
```

**Windows**

```bat
.\python.bat standalone_examples\api\isaacsim.simulation_app\load_stage.py --usd_path /Isaac/Environments/Simple_Room/simple_room.usd
```

### URDF Import

Use the bundled Carter URDF to try the URDF importer. The example writes the converted USD to a temporary directory.

The sample can be executed by running the following:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.asset.importer.urdf/urdf_import.py --test
```

**Windows**

```bat
.\python.bat standalone_examples\api\isaacsim.asset.importer.urdf\urdf_import.py --test
```

### Change Resolution

This sample demonstrates how to change the resolution of the viewport at runtime.

The sample can be executed by running the following:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.simulation_app/change_resolution.py
```

**Windows**

```bat
.\python.bat standalone_examples\api\isaacsim.simulation_app\change_resolution.py
```

### Convert Assets to USD

This sample demonstrates how to batch convert OBJ/STL/FBX assets to USD.

To execute it with sample data, run the following:

**Linux**

```bash
./python.sh standalone_examples/api/omni.kit.asset_converter/asset_usd_converter.py --folders standalone_examples/data/cube standalone_examples/data/torus
```

**Windows**

```bat
.\python.bat standalone_examples\api\omni.kit.asset_converter\asset_usd_converter.py --folders standalone_examples/data/cube standalone_examples/data/torus
```

The input folders containing OBJ/STL/FBX assets are specified as argument and it will output in terminal the path to converted USD files.

```bash
Converting folder standalone_examples/data/cube...
---Added standalone_examples/data/cube_converted/cube_fbx.usd

Converting folder standalone_examples/data/torus...
---Added standalone_examples/data/torus_converted/torus_stl.usd
```

This sample leverages Python APIs from the [Asset Importer](https://docs.omniverse.nvidia.com/extensions/latest/ext_asset-converter.html) extension.

The details about the import options can be found [here](https://docs.omniverse.nvidia.com/extensions/latest/ext_asset-importer.html).

## Physics How-Tos

### Create A Physics Scene

```python
from isaacsim.core.simulation_manager import PhysxScene

# Add a physics scene prim to stage
physics_scene = PhysxScene("/World/physicsScene")
# Set gravity vector
physics_scene.set_gravity([0.0, 0.0, -9.81])
```

The following can be added to set specific settings, in this case use CPU physics and the TGS solver

```python
from isaacsim.core.simulation_manager import PhysxScene, SimulationManager

physics_scene = PhysxScene("/World/physicsScene")
physics_scene.set_gravity([0.0, 0.0, -9.81])

SimulationManager.set_device("cpu")
physics_scene.set_enabled_ccd(True)
physics_scene.set_enabled_stabilization(True)
physics_scene.set_enabled_gpu_dynamics(False)
physics_scene.set_broadphase_type("MBP")
physics_scene.set_solver_type("TGS")
```

Adding a ground plane to a stage can be done via the following code: It creates a Z up plane with a size of 100 cm at a Z coordinate of -100

```python
from isaacsim.core.experimental.objects import GroundPlane

GroundPlane("/World/groundPlane", sizes=100.0, positions=[0.0, 0.0, -100.0], colors=[1.0, 1.0, 1.0], templates=None)
```

### Enable Physics And Collision For a Mesh

The script below assumes there is a physics scene in the stage.

```python
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim

# Create a cube mesh in the stage
cube = Cube("/World/Cube")
# Enable physics on prim
# If a tighter collision approximation is desired use convexDecomposition instead of convexHull
geom_prim = GeomPrim(cube.paths, apply_collision_apis=True)
geom_prim.set_collision_approximations(["convexHull"])
RigidPrim(cube.paths)
```

If a tighter collision approximation is desired use convexDecomposition

```python
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim

# Create a cube mesh in the stage
cube = Cube("/World/Cube")
# Enable physics on prim
# If a tighter collision approximation is desired use convexDecomposition instead of convexHull
geom_prim = GeomPrim(cube.paths, apply_collision_apis=True)
geom_prim.set_collision_approximations(["convexDecomposition"])
RigidPrim(cube.paths)
```

To verify that collision meshes have been successfully enabled, click the “eye” icon > “Show By Type” > “Physics Mesh” > “All”. This will show the collision meshes as pink outlines on the objects.

### Traverse a stage and assign collision meshes to children

```python
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.objects import Cube, Mesh
from isaacsim.core.experimental.prims import GeomPrim
from pxr import Usd, UsdGeom

stage = stage_utils.get_current_stage()


def add_cube(path, size: float = 10, offset=None):
    if offset is None:
        offset = [0.0, 0.0, 0.0]
    Cube(path, sizes=size, positions=offset)


### The following prims are added for illustrative purposes
Mesh("/World/Torus", primitives="Torus")
# all prims under AddCollision will get collisions assigned
add_cube("/World/Cube_0", offset=[100.0, 100.0, 0.0])
# create a prim nested under without a parent
stage_utils.define_prim("/World/Nested", "Xform")
add_cube("/World/Nested/Cube", offset=[100.0, 0.0, 100.0])
###

# Traverse all prims in the stage starting at this path
curr_prim = stage.GetPrimAtPath("/")
shape_types = (UsdGeom.Cylinder, UsdGeom.Capsule, UsdGeom.Cone, UsdGeom.Sphere, UsdGeom.Cube)

for prim in Usd.PrimRange(curr_prim):
    # only process shapes and meshes
    if any(prim.IsA(shape_type) for shape_type in shape_types):
        # use a ConvexHull for regular prims
        geom_prim = GeomPrim(str(prim.GetPath()), apply_collision_apis=True)
        geom_prim.set_collision_approximations(["convexHull"])
    elif prim.IsA(UsdGeom.Mesh):
        # "none" will use the base triangle mesh if available
        # Can also use "convexDecomposition", "convexHull", "boundingSphere", "boundingCube"
        geom_prim = GeomPrim(str(prim.GetPath()), apply_collision_apis=True)
        geom_prim.set_collision_approximations(["none"])
```

### Do Overlap Test

These snippets detect and report when objects overlap with a specified cubic/spherical region. The following is assumed: the stage contains a physics scene, all objects have collision meshes enabled, and the play button has been clicked.

The parameters: extent, origin and rotation (or origin and radius) define the cubic/spherical region to check overlap against. The output of the physX query is the number of objects that overlaps with this cubic/spherical region.

```python
import carb
import omni
import omni.physx
from omni.physx import get_physx_scene_query_interface
from pxr import Gf, UsdGeom, Vt


def report_hit(hit):
    # When a collision is detected, the object color changes to red.
    hitColor = Vt.Vec3fArray([Gf.Vec3f(180.0 / 255.0, 16.0 / 255.0, 0.0)])
    usdGeom = UsdGeom.Mesh.Get(omni.usd.get_context().get_stage(), hit.rigid_body)
    usdGeom.GetDisplayColorAttr().Set(hitColor)
    return True


def check_overlap():
    # Defines a cubic region to check overlap with
    extent = carb.Float3(20.0, 20.0, 20.0)
    origin = carb.Float3(0.0, 0.0, 0.0)
    rotation = carb.Float4(0.0, 0.0, 1.0, 0.0)
    # physX query to detect number of hits for a cubic region
    numHits = get_physx_scene_query_interface().overlap_box(extent, origin, rotation, report_hit, False)
    # physX query to detect number of hits for a spherical region
    # numHits = get_physx_scene_query_interface().overlap_sphere(radius, origin, report_hit, False)
    return numHits > 0
```

### Do Raycast Test

This snippet detects the closest object that intersects with a specified ray. The following is assumed: the stage contains a physics scene, all objects have collision meshes enabled, and the play button has been clicked.

The parameters: origin, rayDir and distance define a ray along which a ray hit might be detected. The output of the query can be used to access the object’s reference, and its distance from the raycast origin.

```python
import carb
import omni
import omni.physx
from omni.physx import get_physx_scene_query_interface
from pxr import Gf, UsdGeom, Vt


def check_raycast():
    # Projects a raycast from 'origin', in the direction of 'rayDir', for a length of 'distance' cm
    # Parameters can be replaced with real-time position and orientation data  (e.g. of a camera)
    origin = carb.Float3(0.0, 0.0, 0.0)
    rayDir = carb.Float3(1.0, 0.0, 0.0)
    distance = 100.0
    # physX query to detect closest hit
    hit = get_physx_scene_query_interface().raycast_closest(origin, rayDir, distance)
    if hit["hit"]:
        # Change object color to yellow and record distance from origin
        usdGeom = UsdGeom.Mesh.Get(omni.usd.get_context().get_stage(), hit["rigidBody"])
        hitColor = Vt.Vec3fArray([Gf.Vec3f(255.0 / 255.0, 255.0 / 255.0, 0.0)])
        usdGeom.GetDisplayColorAttr().Set(hitColor)
        distance = hit["distance"]
        return usdGeom.GetPath().pathString, distance
    return None, 10000.0


print(check_raycast())
```

## USD How-Tos

### Creating, Modifying, Assigning Materials

```python
from isaacsim.core.experimental.materials import OmniGlassMaterial
from isaacsim.core.experimental.objects import Cube

# Create a new material using OmniGlass.mdl
material = OmniGlassMaterial("/World/OmniGlassMaterial")
# Set material inputs, these can be determined by looking at the .mdl file
# or by selecting the Shader attached to the Material in the stage window and looking at the details panel
material.set_input_values("glass_color", [0.0, 1.0, 0.0])
material.set_input_values("glass_ior", [1.0])
# Create a prim to apply the material to
cube = Cube("/World/Cube")
# Bind the material to the prim
cube.apply_visual_materials(material)
```

Assigning a texture to a material that supports it can be done as follows:

```python
from isaacsim.core.experimental.materials import OmniPbrMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.storage.native import get_assets_root_path

texture_path = get_assets_root_path() + "/Isaac/Materials/Textures/Patterns/nv_marble.jpg"

# Create a new material using OmniPBR.mdl
material = OmniPbrMaterial("/World/OmniPBRMaterial")
# Set material inputs, these can be determined by looking at the .mdl file
# or by selecting the Shader attached to the Material in the stage window and looking at the details panel
material.set_input_values("diffuse_texture", texture_path)
# Create a prim to apply the material to
cube = Cube("/World/Cube")
# Bind the material to the prim
cube.apply_visual_materials(material)
```

### Set World Pose on a Prim

```python
import isaacsim.core.experimental.utils.transform as transform_utils
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import XformPrim

# Create a cube mesh in the stage to demonstrate setting a world pose on a prim
cube = Cube("/World/Cube")

# Get the prim and set its world pose
orientation = transform_utils.euler_angles_to_quaternion([0.0, 290.0, 0.0], degrees=True)
XformPrim(cube.paths).set_world_poses(positions=[[0.10, 1.0, 1.5]], orientations=orientation)
```

### Align two USD prims

```python
import isaacsim.core.experimental.utils.transform as transform_utils
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import XformPrim

# Create a cube
cube_a = Cube("/World/CubeA")
# change the cube pose
orientation = transform_utils.euler_angles_to_quaternion([0.0, 290.0, 0.0], degrees=True)
prim_a = XformPrim(cube_a.paths)
prim_a.set_world_poses(positions=[[0.10, 1.0, 1.5]], orientations=orientation)
# Create a second cube
cube_b = Cube("/World/CubeB")
# Get the transform of the first cube
positions, orientations = prim_a.get_world_poses()
# Set the pose of prim_b to that of prim_a
XformPrim(cube_b.paths).set_world_poses(positions=positions, orientations=orientations)
```

### Get World Transform At Current Timestamp For Selected Prims

```python
import isaacsim.core.experimental.utils.transform as transform_utils
import omni
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.experimental.prims import XformPrim

usd_context = omni.usd.get_context()

#### For testing purposes we create and select a prim
#### This section can be removed if you already have a prim selected
cube = Cube("/World/Cube")
# change the cube pose
orientation = transform_utils.euler_angles_to_quaternion([0.0, 290.0, 0.0], degrees=True)
XformPrim(cube.paths).set_world_poses(positions=[[0.10, 1.0, 1.5]], orientations=orientation)
omni.usd.get_context().get_selection().set_prim_path_selected(cube.paths[0], True, True, True, False)
####

# Get list of selected primitives
selected_prims = usd_context.get_selection().get_selected_prim_paths()
# Loop through all prims and print their transforms
for prim_path in selected_prims:
    print("Selected", prim_path)
    positions, orientations = XformPrim(prim_path).get_world_poses()
    rotation_matrices = transform_utils.quaternion_to_rotation_matrix(orientations)
    print("Translation: ", positions.numpy()[0])
    print("Rotation: ", orientations.numpy()[0])
    print("Rotation matrix:", rotation_matrices.numpy()[0])
```

### Save current stage to USD

This can be useful if generating a stage in Python and you want to store it to reload later for debugging.

```python
import tempfile
from pathlib import Path

import omni
from isaacsim.core.experimental.objects import Cube

# Create a prim
Cube("/World/Cube")
# Change the path as needed.
output_path = Path(tempfile.gettempdir()) / "isaacsim_saved_stage.usd"
omni.usd.get_context().save_as_stage(str(output_path), None)
print(f"Saved stage to {output_path}")
```

---

<!-- page: python_scripting/util_snippets | Util Snippets -->

# Util Snippets

Developer Reference

## Simple Async Task

```python
import asyncio

import omni


# Async task that pauses simulation once the incoming task is complete
async def pause_sim(task):
    done, pending = await asyncio.wait({task})
    if task in done:
        print("Waited until next frame, pausing")
        omni.timeline.get_timeline_interface().pause()


# Start simulation, then wait a frame and run the pause_sim task
omni.timeline.get_timeline_interface().play()
task = asyncio.ensure_future(omni.kit.app.get_app().next_update_async())
asyncio.ensure_future(pause_sim(task))
```

## Get Camera Parameters

The below script show how to get the camera parameters associated with a viewport.

```python
import math

import omni
from omni.syntheticdata import helpers

stage = omni.usd.get_context().get_stage()
viewport_api = omni.kit.viewport.utility.get_active_viewport()
# Set viewport resolution, changes will occur on next frame
viewport_api.set_texture_resolution((512, 512))
# get resolution
width, height = viewport_api.get_texture_resolution()
aspect_ratio = width / height
# get camera prim attached to viewport
camera = stage.GetPrimAtPath(viewport_api.get_active_camera())
focal_length = camera.GetAttribute("focalLength").Get()
horiz_aperture = camera.GetAttribute("horizontalAperture").Get()
vert_aperture = camera.GetAttribute("verticalAperture").Get()
# Pixels are square so we can also do:
# vert_aperture = height / width * horiz_aperture
near, far = camera.GetAttribute("clippingRange").Get()
fov = 2 * math.atan(horiz_aperture / (2 * focal_length))
# helper to compute projection matrix
proj_mat = helpers.get_projection_matrix(fov, aspect_ratio, near, far)

# compute focal point and center
focal_x = height * focal_length / vert_aperture
focal_y = width * focal_length / horiz_aperture
center_x = height * 0.5
center_y = width * 0.5
```

## Rendering

There are three primary APIs you should use when making frequent updates to large amounts of geometry: `UsdGeom.Points`, `UsdGeom.PointInstancer`, and `DebugDraw`. The different advantages and limitations of each of these methods are explained below, and can help guide you on which method to use.

### UsdGeom.Points

Use the `UsdGeom.Points` API when the geometry needs to interact with the renderer. The `UsdGeom.Points` API is the most efficient method to render large amounts of point geometry.

```python
import random

import omni.usd
from pxr import UsdGeom


class Example:
    def create(self):
        # Create Point List
        N = 500
        self.point_list = [
            (random.uniform(-2.0, 2.0), random.uniform(-0.1, 0.1), random.uniform(-1.0, 1.0)) for _ in range(N)
        ]
        self.sizes = [0.05 for _ in range(N)]

        points_path = "/World/Points"
        stage = omni.usd.get_context().get_stage()
        self.points = UsdGeom.Points.Define(stage, points_path)
        self.points.CreatePointsAttr().Set(self.point_list)
        self.points.CreateWidthsAttr().Set(self.sizes)
        self.points.CreateDisplayColorPrimvar("constant").Set([(1, 0, 1)])

    def update(self):
        # modify the point list
        for i in range(len(self.point_list)):
            self.point_list[i] = (random.uniform(-2.0, 2.0), random.uniform(-0.1, 0.1), random.uniform(-1.0, 1.0))
        # update the points
        self.points.GetPointsAttr().Set(self.point_list)


import asyncio

import omni

example = Example()
example.create()


async def update_points():
    # Update 10 times, waiting 10 frames between each update
    for _ in range(10):
        for _ in range(10):
            await omni.kit.app.get_app().next_update_async()
        example.update()


asyncio.ensure_future(update_points())
```

### UsdGeom.PointInstancer

Use the `UsdGeom.PointInstancer` API when the geometry needs to interact with the physics scene. The `UsdGeom.PointInstancer` API lets you efficiently replicate an instance of a prim — with all of its USD properties — and update all instances with a list of positions, colors, and sizes.

See the [PointInstancer Reference](https://openusd.org/release/api/class_usd_geom_point_instancer.html) for more information regarding the PointInstancer API.

Below are code snippets for how to create and update geometry with `UsdGeom.PointInstancer`:

```python
import random

import omni.usd
from pxr import Gf, UsdGeom


class Example:
    def create(self):
        # Create Point List
        N = 500
        scale = 0.05
        self.point_list = [
            (random.uniform(-2.0, 2.0), random.uniform(-0.1, 0.1), random.uniform(-1.0, 1.0)) for _ in range(N)
        ]
        self.colors = [(1, 1, 1, 1) for _ in range(N)]
        self.sizes = [(1.0, 1.0, 1.0) for _ in range(N)]

        # Set up Geometry to be Instanced
        cube_path = "/World/Cube"
        stage = omni.usd.get_context().get_stage()
        cube = UsdGeom.Cube(stage.DefinePrim(cube_path, "Cube"))
        cube.AddScaleOp().Set(Gf.Vec3d(1, 1, 1) * scale)
        cube.CreateDisplayColorPrimvar().Set([(0, 1, 1)])
        # Set up Point Instancer

        instance_path = "/World/PointInstancer"
        self.point_instancer = UsdGeom.PointInstancer(stage.DefinePrim(instance_path, "PointInstancer"))
        # Create & Set the Positions Attribute
        self.positions_attr = self.point_instancer.CreatePositionsAttr()
        self.positions_attr.Set(self.point_list)
        self.scale_attr = self.point_instancer.CreateScalesAttr()
        self.scale_attr.Set(self.sizes)
        # Set the Instanced Geometry
        self.point_instancer.CreatePrototypesRel().SetTargets([cube.GetPath()])

        self.proto_indices_attr = self.point_instancer.CreateProtoIndicesAttr()
        self.proto_indices_attr.Set([0] * len(self.point_list))

    def update(self):
        # modify the point list
        for i in range(len(self.point_list)):
            self.point_list[i] = (random.uniform(-2.0, 2.0), random.uniform(-0.1, 0.1), random.uniform(-1.0, 1.0))
        # update the points
        self.positions_attr.Set(self.point_list)


import asyncio

import omni

example = Example()
example.create()


async def update_points():
    # Update 10 times, waiting 10 frames between each update
    for _ in range(10):
        for _ in range(10):
            await omni.kit.app.get_app().next_update_async()
        example.update()


asyncio.ensure_future(update_points())
```

### DebugDraw

The [Debug Drawing Extension API](Debugging_Profiling.md) API is useful for purely visualizing geometry in the Viewport. Geometry drawn with the `debug_draw_interface` cannot be rendered and does not interact with the physics scene. However, it is the most performance-efficient method of visualizing geometry.

See the [API documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/internal_extensions/isaacsim.util.debug_draw/docs/index.html) for complete usage information.

Below are code snippets for how to create and update geometry visualed with `DebugDraw`:

```python
import random

from isaacsim.util.debug_draw import _debug_draw


class Example:
    def create(self):
        self.draw = _debug_draw.acquire_debug_draw_interface()
        N = 500
        self.point_list = [
            (random.uniform(-2.0, 2.0), random.uniform(-0.1, 0.1), random.uniform(-1.0, 1.0)) for _ in range(N)
        ]
        self.color_list = [(random.uniform(0, 1), random.uniform(0, 1), random.uniform(0, 1), 1) for _ in range(N)]
        self.size_list = [10.0 for _ in range(N)]

    def update(self):
        # modify the point list
        for i in range(len(self.point_list)):
            self.point_list[i] = (random.uniform(-2.0, 2.0), random.uniform(-0.1, 0.1), random.uniform(-1.0, 1.0))

        # draw the points
        self.draw.clear_points()
        self.draw.draw_points(self.point_list, self.color_list, self.size_list)


import asyncio

import omni

example = Example()
example.create()


async def update_points():
    # Update 10 times, waiting 10 frames between each update
    for _ in range(10):
        for _ in range(10):
            await omni.kit.app.get_app().next_update_async()
        example.update()


asyncio.ensure_future(update_points())
```

### Rendering Frame Delay

The default rendering pipeline in the app experiences have upto 3 frames in flight to be rendered, which results in higher FPS since the simulation is not blocked until the latest state is rendered completely.

For applications that need the rendered data to correspond to the latest simulation state with no delay, the following experience file should be used `apps/omni.isaac.sim.zero_delay.python.kit`. Below is an example of how to use the experience file in a standlone workflow.

```python
import os

from isaacsim import SimulationApp

SimulationApp({"headless": True}, experience=f"{os.environ['EXP_PATH']}/isaacsim.exp.base.zero_delay.kit")
```

Alternatively, if you would like to use the specific settings instead, you can set them with *extra_args* as well:

```python
from isaacsim import SimulationApp

SimulationApp(
    {
        "headless": True,
        "extra_args": [
            "--/app/hydraEngine/waitIdle=1",
            "--/app/updateOrder/checkForHydraRenderComplete=1000",
            "--/exts/isaacsim.ros2.bridge/publish_multithreading_disabled=1",
        ],
    },
)
```

---

<!-- page: python_scripting/robots_simulation | Robot Simulation Snippets -->

# Robot Simulation Snippets

Developer Reference

**Hint**

Refer to the [Articulation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html#isaacsim.core.experimental.prims.Articulation) class documentation for more details on the API.

## Wrapping Articulations

**Note**

The following snippets should only be run once on a new stage. Create a new stage (*File > New* menu) and run the snippets in the Script Editor (*Window > Script Editor* menu).

Adds two Franka robots to the stage and wraps them via an [Articulation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html#isaacsim.core.experimental.prims.Articulation) object to control them simultaneously.

```python
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.prims import Articulation
from isaacsim.storage.native import get_assets_root_path

# Add Franka robots to the stage
usd_path = get_assets_root_path() + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
variants = [("Gripper", "alternatefinger"), ("Mesh", "quality")]
stage_utils.add_reference_to_stage(usd_path, path="/World/Franka_1", variants=variants)
stage_utils.add_reference_to_stage(usd_path, path="/World/Franka_2", variants=variants)

# Wrap Franka robots via an Articulation object
articulations = Articulation(
    "/World/Franka_.*",
    positions=[[-1, -1, 0], [1, 1, 0]],
    reset_xform_op_properties=True,
)
```

Play the simulation. Then, open a new tab in the Script Editor window (*Tab > Add Tab* menu) and execute the following code to set the DOF positions for each articulation.

```python
from isaacsim.core.experimental.prims import Articulation

# Wrap the existing Franka robots while the simulation is playing
articulations = Articulation("/World/Franka_.*")

# Set the joint positions for each articulation
articulations.set_dof_position_targets(
    [
        [1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 0.0, 0.0],
        [-1.5, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5, 0.04, 0.04],
    ]
)
```

## DOF Control

**Note**

The following snippets should only be run once on a new stage that has the Franka robot at the `/Franka` prim path, and while the simulation is playing.

Prepare the scene:

1. Add a Franka robot to the stage via the *Create > Robots > Franka Emika Panda Arm* menu.
2. Play the simulation.

**Warning**

The snippets are disparate examples, running them out of order may have unintended consequences. The resulting movements may not respect the robot’s kinematic limitations.

Make sure there is a Franka robot at the `/Franka` prim path and that the simulation is playing. Then, open the Script Editor window (*Window > Script Editor* menu) and run the following snippets.

### Query Articulation

```python
from isaacsim.core.experimental.prims import Articulation

articulation = Articulation("/Franka")
# Get articulation information
print("DOF count:", articulation.num_dofs)
print("DOF names:", articulation.dof_names)
print("DOF paths:", articulation.dof_paths)
print("DOF types:", articulation.dof_types)
print("Link count:", articulation.num_links)
print("Link names:", articulation.link_names)
print("Link paths:", articulation.link_paths)
```

### Read DOF States

```python
from isaacsim.core.experimental.prims import Articulation

articulation = Articulation("/Franka")
# Get all DOF states
print("DOF positions:", articulation.get_dof_positions())
print("DOF velocities:", articulation.get_dof_velocities())
print("DOF efforts:", articulation.get_dof_efforts())
```

### DOF Position Control

```python
import numpy as np
from isaacsim.core.experimental.prims import Articulation

articulation = Articulation("/Franka")
# Set all DOF positions to random values between -1 and 1
articulation.set_dof_position_targets(np.random.rand(9) * 2 - 1)
```

### Single DOF Position Control

```python
from isaacsim.core.experimental.prims import Articulation

articulation = Articulation("/Franka")
# Set the 'panda_finger_joint1' DOF position to 0.04.
# The 'panda_finger_joint2' will mimic the value, as they are linked
articulation.set_dof_position_targets(0.04, dof_indices=articulation.get_dof_indices("panda_finger_joint1"))
```

### DOF Velocity Control

```python
import numpy as np
from isaacsim.core.experimental.prims import Articulation

articulation = Articulation("/Franka")
# Switch to velocity control mode
articulation.switch_dof_control_mode("velocity")
# Set all DOF velocities to random values between -10 and 10
articulation.set_dof_velocity_targets(10 * (np.random.rand(9) * 2 - 1))
```

### Single DOF Velocity Control

```python
from isaacsim.core.experimental.prims import Articulation

articulation = Articulation("/Franka")
# Switch to velocity control mode
articulation.switch_dof_control_mode("velocity")
# Set the 'panda_joint4' DOF velocity to 0.25
articulation.set_dof_velocity_targets(0.25, dof_indices=articulation.get_dof_indices("panda_joint4"))
```

### DOF Effort Control

```python
import numpy as np
from isaacsim.core.experimental.prims import Articulation

articulation = Articulation("/Franka")
# Set friction to prevent infinite increase of velocity
articulation.set_dof_friction_properties([10] * 9)
# Switch to effort control mode
articulation.switch_dof_control_mode("effort")

# Set all DOF efforts to random values between -100 and 100
articulation.set_dof_efforts(100 * (np.random.rand(9) * 2 - 1))
```
