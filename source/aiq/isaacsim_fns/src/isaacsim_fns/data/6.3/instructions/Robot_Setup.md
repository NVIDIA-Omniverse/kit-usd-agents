# Robot Setup

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Robot Setup
- Tutorial 1: Stage Setup
- Tutorial 2: Assemble a Simple Robot
- Tutorial 3: Articulate a Basic Robot
- Tutorial 4: Add Camera and Sensors to a Robot
- Tutorial 5: Rig a Mobile Robot
- Tutorial 6: Setup a Manipulator
- Tutorial 7: Configure a Manipulator
- Tutorial 8: Generate Robot Configuration File
- Tutorial 9: Pick and Place Example
- Tutorial 10: Rig Closed-Loop Structures
- Tutorial 13: Rigging a Legged Robot for a Locomotion Policy
- Simulating a dexterous hand in Isaac Sim
- Setup
- Tutorial 1: Import robot and USD asset structure
- Tutorial 2: Inspect asset
- Tutorial 3: Collider pairs
- Tutorial 4: Joint drive tuning
- Tutorial 5: Joint gains tuning
- Using the dexterous hand in practice
- Tutorial 11: Tuning Joint Drive Gains
- Tutorial 12: Asset Optimization
- Tutorial 14: System Identification of a Franka
- Tutorial 15: Validate System Identification with Sim-to-Sim Recovery
- Asset Transformer Tutorials
- Editor Tools
- Robot Poser
- Mesh merge tool
- Gain Tuner Extension
- System Identification Extension
- Robot Self-Collision Detector
- Robot Assembler
- Thumbnail Generator
- Inspector Tools
- Robot Inspector Window
- Joint Inspector
- Robot setup tips and best practices for Newton
- Robot Setup Troubleshooting
- Asset Validation
- Asset Transformer
- Asset Transformer API
- Asset Transformer Rules Reference
- Layer Stack
- Saving Layered Assets
- Manipulator workflow: URDF to pick and place
- Humanoid workflow: Train locomotion in AGILE and deploy in Isaac Sim
- Stage 1: Prepare the humanoid USD
- Stage 2: Create a custom humanoid task in AGILE
- Stage 3: Configure and validate the locomotion MDP
- Stage 4: Train, evaluate, and export
- Stage 5: Deploy the policy
- Robot Setup Tutorials Series

<!-- page: robot_setup/index | Robot Setup -->

# Robot Setup

Tool Reference

These tools and tutorials details the different importer and exporter for converting assets to and from the USD (Universal Scene Description) format and how you can build custom robots in the simulator.

## Related concepts

- [Physics Simulation Fundamentals](Physics.md): Provides basic summary about rigid bodies, colliders, joints, articulation, as well as simulation timelines and steps.
- [Core API Overview](Python_Scripting_and_Tutorials.md): Provides an overview of how the core API in Isaac Sim interfaces with the physics backend.

## Tools

- [Robot setup tips and best practices for Newton](Robot_Setup.md)
- [Editor Tools](Robot_Setup.md)
- [Thumbnail Generator](Robot_Setup.md)
- [Inspector Tools](Robot_Setup.md)
- [Virtual Gantry Extension](Robot_Simulation.md)

## Asset Structure

- [Asset Structure](Asset_Structure.md)
- [Layer Stack](Robot_Setup.md)
- [Saving Layered Assets](Robot_Setup.md)
- [Asset Transformer](Robot_Setup.md)
- [Asset Transformer API](Robot_Setup.md)
- [Asset Transformer Rules Reference](Robot_Setup.md)

## Tutorials

- [Robot Setup Tutorials Series](Robot_Setup.md)
- [Simulating a dexterous hand in Isaac Sim](Robot_Setup.md)
- [Asset Transformer Tutorials](Robot_Setup.md)

## Troubleshooting

- [Robot Setup Troubleshooting](Robot_Setup.md)

## Validation

- [Asset Validation](Robot_Setup.md)

---

<!-- page: robot_setup_tutorials/tutorial_intro_environment_setup | Tutorial 1: Stage Setup -->

# Tutorial 1: Stage Setup

Tutorial

Isaac Sim is built on [NVIDIA Omniverse](https://docs.omniverse.nvidia.com/) using tools provided in [Omniverse Kit](https://docs.omniverse.nvidia.com/dev-guide/latest/index.html). Omniverse Kit comes with a default UI that allows you to edit a USD stage with ease. In this tutorial, you learn the basic steps for setting up an environment, adding and editing simple objects and their properties on a USD stage, rigging rigid bodies with joints and articulations, and adding cameras and sensors. The goal is to build your basic skills in navigating Isaac Sim, becoming familiar with frequently used terms, and using the GUI to build an environment and set up your robots.

## Learning Objectives

This tutorial teaches you to build a physics-enabled virtual world using the tools provided in the Isaac Sim GUI, including:

- Setup global stage properties
- Setup global physics properties
- Add ground plane
- Add lighting

## Prerequisites

To start with a clean Isaac Sim stage, go to the File menu and click on **New**. The stage provided has a default `World` [Xform](https://docs.omniverse.nvidia.com/utilities/latest/common/glossary-of-terms.html#term-XForm), and a `defaultLight`. Both can be found on the stage tree on the right of the viewport.

## Setting up Stage Properties

Before anything is added onto the stage, verify that the current stage property setup matches the your expected conventions.

1. Go to **Edit > Preferences** to open up the Preference panel.
2. Browse the many types of settings inside Omniverse Kit grouped into categories in the column on the left of the panel.
3. Select **Stage** from the left column and review the properties such as:
   - The axis that determines *Up*. The default in Isaac Sim is Z. If your asset is created in a program with a different up-axis, it causes your assets to be imported rotated.
   - Stage units. Isaac Sim versions prior to 2022.1 have stage units in centimeters, but the default is now meters. However, the default units for Omniverse Kit is still in centimeters. Keep that in mind if you see USD units that are seemingly off by 100x.
   - Default rotation order. The default is set to execute rotation in Z, then Y, and last X.

## Creating the Physics Scene

To add a **Physics Scene** to simulate real world physics, including gravity and physics time steps:

1. Go to the Menu Bar and click **Create > Physics > Physics Scene**.

2. Validate that a **PhysicsScene** is added to the stage tree.

3. Click on it to examine its properties. You can see that gravity is set to the magnitude of `Earth Gravity`, or `9.8` meters per second squared. Remember that the default unit of length is meters.

4. **Unless you are simulating hundreds of rigid bodies and robots, it is more efficient to use CPU physics**

   - Open Physics Scene’s **Property** tab
   - Uncheck **Enable GPU dynamics**
   - Set the **Broadphase** type to **MBP**.

## Adding a Ground Plane

The ground plane prevents any physics-enabled objects from falling below it. The ground plane’s collision property extends indefinitely even though the plane is only visible up to 25 meters in each direction.

To add a ground plane to the virtual environment:

1. Go to the top Menu Bar and click **Create > Physics > Ground Plane**.
2. Turn on the grid by clicking on and selecting **Grid** to make the ground plane easier to see.

## Lighting

Every new [Stage](Glossary.md) is pre-populated with a `defaultLight`, otherwise you wouldn’t see anything. This default light is a child of the `Environment` Xform in the stage and can be found in the stage context tree.

To create additional spotlights:

1. Add a ground plane, if there isn’t already one, so we can see the reflection of the light. **Create > Physics > Ground Plane**.
2. Go to **Create > Lights > Sphere Light**.
3. Pose the light on the stage. - In the **Stage** tab on the top right, select the newly created light in the stage tree. - In the **Property** tab on the bottom , in the **Transform** section use the **Translate** tool to move it to a position above the ground plane, such as `(0, 0, 7)`. - In the **Property** tab, in the **Transform** section, use the **Orient** tool to set the rotation to `(0, 0, 0)`.
4. Modify light color, brightness, and scope properties: - Inside the **Property** tab, change its color in **Main > Color** by clicking on the color bar and pick a color of your choice. For example a light green color `(RGB: 0.5, 1.0, 0.5)`. - Also inside the **Property** tab, change its intensity **Main > Intensity** to **1e6**; **Main > Radius** to **0.05** - In the **Shaping** section, change the **cone:angle** to **45** degrees and **cone:softness** to **0.05**.
5. To make the new spotlight easier to see, we will reduce the intensity of the default light by going to its **Property** tab and set **Main > Intensity** to **300**.

## Summary

This tutorial begins the necessary steps to create a virtual world suitable for physics simulation and testing Isaac Sim. The following topics were covered:

- Adding a ground plane, lighting, and physics scene.

### Next Steps

Continue on to [Tutorial 2: Assemble a Simple Robot](Robot_Setup.md) to learn how to add simple objects to Isaac Sim and edit their properties.

### Further Learning

For more in-depth and creative world-building tools, refer to our sister Omniverse tool [Composer](https://docs.omniverse.nvidia.com/composer/latest/index.html).

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/tutorial_intro_assemble_robot | Tutorial 2: Assemble a Simple Robot -->

# Tutorial 2: Assemble a Simple Robot

Tutorial

This tutorial guides you through the basic GUI functions that add objects to the stage. It also introduces inspecting and modifying their physics and material properties.

## Learning Objectives

This tutorial covers how to:

- Add and manipulate basic shapes
- Enable physics properties in objects
- Examine collision properties
- Edit physics properties such as friction
- Edit material properties such as color and reflectivity

## Prerequisites

- Complete [Tutorial 1: Stage Setup](Robot_Setup.md) prior to beginning this tutorial.

## Adding Objects to the Scene

There are many ways to “add objects” to the stage, but all of them fundamentally do the same thing, which is to define a USD primitive in the stage context tree. The goal is to create a basic, two wheeled robot. Start by creating some basic shapes and modifying their properties. For the body, use a cube and for the wheels use cylinders.

To create the body of the robot:

1. Create an Xform by right clicking on the stage, selecting **Create > Xform**.
2. Rename it to **body** by right clicking on it and selecting **Rename**.
3. Fix the translation of the Xform to `(0, 0, 1)` by clicking on the **Translate** section in the property panel and setting the **X** to `0`, **Y** to `0`, and **Z** to `1`.
4. Create a cube clicking **Create > Shape > Cube** in the top menu bar. You should see the cube and the **Move** **gizmo** (the red, blue, and green arrows) appear in the viewport window
5. Click and drag on the blue arrow to raise the cube above the ground plane.
6. On the left side of the app, click the Scale icon (or press the *R* key while the cube is selected) to activate the scale widget.
7. Click and drag on the red part of the widget to scale the cube in the x direction
8. Place the cube in a specific location. Navigate to **Transform > Scale** in the property pane, and set the scale to `(2, 1, 0.5)`.
9. Drag the cube to the **Body** Xform.

To create the wheels of the robot:

1. Create a Xform by right clicking on the stage, selecting **Create > Xform**. Set the **Translate** to `(0, 1.5, 1)` and the **Orient** to `90, 0, 0` to rotate the wheel Xform 90 degrees around the x axis.
2. Rename it to **wheel_left** by right clicking on it and selecting **Rename**.
3. Create a cylinder by clicking **Create > Shape > Cylinder** in the top menu bar.
4. In the property panel on the bottom right corner, scroll down to the **Geometry** section. Change its **Radius** to `0.5` and **Height** to `1.0`.
5. Drag the cylinder to the **wheel_left** Xform.
6. Rename the cylinder to **wheel_left** by right clicking on it and selecting **Rename**.
7. Duplicate the `wheel_left` by right clicking the `wheel_left` Xform on the stage tree, select **Duplicate**, and move it to `y = -1.5` while keeping all other parameters the same.
8. Rename the duplicated Xform to **wheel_right** by right clicking on it and selecting **Rename**.
9. Rename the duplicated cylinder to **wheel_right** by right clicking on it and selecting **Rename**.

## Adding Physics Properties

The cubes and cylinders added so far are strictly visual prims, with no physics or collision properties attached to them. When you start the simulation by pressing **Play** and gravity is applied, these objects do not move because they are unaffected by physics.

To make the robot have physics, turn it into a rigid body with collision properties:

1. Select the Cube and both Cylinders on the stage tree by clicking while holding down the `Ctrl + Shift` key to select each object, or just `Shift` if they are consecutively listed on the tree.
2. In the **Property** tab, click on the `+ Add` button.
3. Select **Physics > Rigid Body with Colliders Preset**.
4. Press **Play** and verify that all three objects fall to the ground.

**Rigid Body with Colliders Preset** automatically adds the Rigid Body API and the Collision API to the objects. These two APIs can be applied separately because you can have objects that:

- have mass and are affected by gravity, but have no collision properties so you can pass through them
- can be run into but hang in the air and are not affected by gravity

To validate, add, or remove APIs assigned to the selected object:

1. Go to its **Property** tab, and scroll down to find sections labeled **Rigid Body** and **Collider**.
2. To add the APIs separately, find them under the same **+ Add** button.
3. To remove APIs, click on the `X` to delete the section.

**Hint**

Dynamic objects can only select from Convex Hull, Convex Decomposition, Sphere Approximation, SDF mesh (GPU backend only) for collision shapes. Triangle mesh collision shapes are only available for static objects.

### Examine Collision Meshes

To visually examine the outlines of collision meshes for the objects:

1. Find the eye icon on top of the viewport.
2. Click **Show By Type > Physics > Colliders > All**.
3. Verify that purple outlines show up surrounding any objects that have collision APIs applied. For example, verify that it is the cuboid, the cylinders, and the ground plane.

### Adding Contact and Friction Parameters

For modifying frictional properties, you must create a different physics material and then assign it to the desired object.

1. Go to the Menu Bar and click **Create > Physics > Physics Material**.
2. Select **Rigid Body Material** in the popup box. A new `PhysicsMaterial` appears on the stage tree.
3. Tune the parameters such as friction coefficients and restitution in its property tab.

To apply the assigned physics material to an object:

1. Select the object in the stage tree.
2. Find the menu item **Materials on Selected Model** in the **Property** tab.
3. Select the desired material in the drop-down menu.

## Material Properties

The objects may reflect the color of the spotlight added earlier, but it doesn’t actually have any colors assigned. You can confirm this by turning off the spotlight.

To change the color of the object, create a different material and then assign it to the objects, just like with the physics materials. For example, create two different materials, one for the body of the car and one for the wheels.

1. Click **Create > Materials > OmniPBR** twice.
2. Right-click on the newly added materials on the stage tree and rename them to **body** and **wheel**.
3. Assign the corresponding rigid bodies to the newly created materials by going to the **Materials on selected models** item in its **Property** tab, and select the matching material from the dropdown.
4. Change the property of the new materials. Select one of them on the stage tree, change its base color in *Material and Shader/Albedo* and play with its reflectivity roughness and whatever else you find interesting.
5. Verify that you see the color of the corresponding parts on the car change accordingly.

## Summary

By the end of this tutorial, you should have a robot with a body and two wheels, similar to the `mock_robot_no_joints` asset, located in the **Samples > Rigging > MockRobot** folder.

This tutorial explained how to add and manipulate object properties in the GUI, including:

1. Adding primitive shapes onto the [Stage](Glossary.md).
2. Editing material properties, physics properties, and collision properties.

### Next Steps

- Continue to [Working with USD](Omniverse_and_USD.md) to learn how to save your world and load assets in USD format inside Isaac Sim.
- Go to [Tutorial 3: Articulate a Basic Robot](Robot_Setup.md) to learn how to turn these geometries into a moving car.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/tutorial_gui_simple_robot | Tutorial 3: Articulate a Basic Robot -->

# Tutorial 3: Articulate a Basic Robot

Tutorial

NVIDIA Isaac Sim’s GUI interface features are the same ones used in NVIDIA Omniverse™ USD Composer, an application dedicated to world-building. This tutorial focuses on the GUI functions that are most relevant to robotic uses. For more sophisticated general world creation, see [Omniverse Composer](https://docs.omniverse.nvidia.com/composer/latest/index.html).

You will rig a basic “robot” with three links and two revolute joints to introduce the concepts of joints and articulations. You take the objects that were added to the stage in [Tutorial 2: Assemble a Simple Robot](Robot_Setup.md) and turn them into a mock mobile robot with a rectangular body and two cylindrical wheels.

This is not needed for robots that are imported from [Importing your Onshape Document](https://docs.omniverse.nvidia.com/extensions/latest/ext_onshape.html#isaac-onshape-importer-tutorials-importing) or [URDF Importer Extension](Importers_and_Exporters.md), these are important concepts to understand for tuning your robots and assembling objects with articulations.

## Learning Objectives

This tutorial details how to rig a two-wheel mobile robot and covers how to:

- Organize stage tree hierarchy
- Add joints between two rigid bodies
- Add joint drives and joint properties
- Add articulations
- Move the robot via a Articulation Velocity Controller

## Prerequisites

- Complete [Tutorial 2: Assemble a Simple Robot](Robot_Setup.md).
- Or load the checkpoint asset provided in the Content Browser at `Isaac Sim/Samples/Rigging/MockRobot/mock_robot_no_joints.usd`. Do not load it as a reference because you must make permanent modifications to the file.

## Add Joints

1. If you are continuing from the GUI Tutorials and have your own `mock_robot.usd` saved, open it using **File > Open**. Otherwise, load the asset provided in the Content Browser at `Isaac Sim/Samples/Rigging/MockRobot/mock_robot_no_joints.usd`. Do not load it as a reference because you must make permanent modifications to the file.
2. For organization, create a Scope to store the joints by right clicking **Create > Scope**, rename it to **Joints**.
3. To add a joint between two bodies, you must first select them both. Begin by clicking on the body and wheel parent transforms in the context tree window. For our mock robot, select the the cube object `body`, then while holding `Ctrl`, select the cylinder object `wheel_left`.
4. With both bodies highlighted, right-click and select **Create > Physics > Joints > Revolute Joint**. `RevoluteJoint` appears under `wheel_left` on the stage tree. Rename it to `wheel_joint_left`.
5. Verify in the **Property** tab that **body0** is `/mock_robot/body/body` (the cube) and **body1** is `/mock_robot/wheel_left/wheel_left` (the cylinder).
6. Set the X axis of the joint to **Local Rotation 0** to `0.0` and **Local Rotation 1** to `-90.0` to account for the transformation between the body and the cylinder. This is because the cylinder is rotated 90 degrees in the X axis compared to the body.
7. Change the **Axis** of the joint to **Y**. Because there is no local rotation `0` for the robot, the joint is in the same pose as the body.
8. For organization, drag the joint you just created into the **Joints** scope.
9. Repeat the previous five steps with the right wheel joint.

Before the joints were added, the three rigid bodies fell to the ground separately after pressing **Play**. Now that there are joints attached, the bodies fall as if they are connected. To see that they move together like they are connected with revolute joints, you can drag the robot around by holding down the `Shift` key and clicking and dragging on any part of the robot in the viewport.

## Add a Joint Drive

Adding the joint adds the mechanical connection. To be able to control and drive the joints, you must add a joint drive API. Select both joints and click the `+ Add` button in the **Property** tab, and select **Physics > Angular Drive** to add drive to both joints simultaneously.

- **Position Control:** For position controlled joints, set a high stiffness and relatively low or zero damping.
- **Velocity Control:** For velocity controller joints, set a high damping and zero stiffness.

For joints on a wheel, it makes more sense to be velocity controlled, so set both wheels’ **Damping** to **1e4** and **Target Velocity** to **200** **rad/s**. If you are working with joints with limited range, those can be set in the **Property** tab, under the **Raw USD Properties > Lower (Upper) Limit**. Press **Play** to see the mock mobile robot drive off.

## Add Articulation

Even though directly driving the joints can move the robot, it is not the most computationally efficient way. Making things into *articulations* can achieve higher simulation fidelity, fewer joint errors, and can handle larger mass ratios between the jointed bodies. For more information on the physics simulation behind it, see [Physics Core: Articulation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/articulations.html).

To turn a series of connected rigid bodies and joints into articulation, set an *articulation root* to anchor the articulation tree. According to instructions on defining articulation trees in [Physics Core: Articulation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/articulations.html):

For a fixed-base articulation, add the Articulation Root Component either to:

- the fixed joint that connects the articulation base to the world.
- an ancestor of the fixed joint in the USD hierarchy. This allows creating multiple articulations from a single root component added to the scene.

Each descendant fixed joint defines an articulation base link.

For a floating-base articulation, add the Articulation Root Component to either:

- the root rigid-body link
- an ancestor of the root link in the USD hierarchy

For this tutorial, add the articulation root to the robot:

1. Select `mock_robot` on the tree.
2. Open **+ Add** in the **Property** tab.
3. Add **Physics > Articulation Root**.

Validate that the resulting robot matches the asset that is provided in the Content Browser at `Isaac Sim/Samples/Rigging/MockRobot/mock_robot_rigged.usd`.

## Add Controller

After the joints are part of an articulation, you can use tools to test the robot’s movement.

1. Create another scope by right clicking **Create > Scope**, rename it to **Graphs**. This will be used to store the ActionGraphs.
2. Drag the **Graphs** scope under the `mock_robot` Xform in the stage tree.
3. Go to **Tools > Robotics > Joint Velocity** to add a velocity controller graph to the stage. This graph will allow you to control the robot’s movement by setting the target velocity for each joint.
4. Click the **Add** button for “Robot Prim” and select the prim with the Articulation Root API, in this case, it’s `/mock_robot`.
5. For Graph Path, write `mock_robot/Graphs/Velocity_Controller` to place the ActionGraph in the **Graphs** scope above.
6. Click **OK** to create the graph.
7. To move the robot, press **Play** to start the simulation. If you have any default position or velocity targets set, the robot starts moving towards those targets immediately. To change the joint commands, select the `JointCommandArray` on the stage tree under **/Graphs/velocity_controller**, and change the parameters `input0` and `input1` in the properties window.

**Note**

The articulation controllers use **radians**, the default USD properties you find under Drive API when you select the individual joints on the stage tree are in **degrees**.

For this particular robot, it can also be controlled using a Differential Controller. For more information about OmniGraph Controller shortcuts, go to [Commonly Used OmniGraph Shortcuts](Omnigraph.md).

**Note**

The Differential Controller outputs wheel velocities in left-wheel, right-wheel order. In the Articulation Controller joint names or indices array, place `wheel_joint_left` before `wheel_joint_right`.

## Summary

In this tutorial, you learned to connect rigid bodies using joints, add a joint drive to control the joints, turn a chain of joints into an articulation, and control the robot using an Articulation Velocity Controller.

By the end of this tutorial, you have a robot with a body and two wheels, similar to the `mock_robot_rigged` asset, located in the `Samples/Rigging/MockRobot` folder.

### Next Steps

- Continue on to [Tutorial 4: Add Camera and Sensors to a Robot](Robot_Setup.md) to learn how to add a camera to the car.

### Further Reading

[Physics Core](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/index.html) for more details regarding joints and articulations.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/tutorial_gui_camera_sensors | Tutorial 4: Add Camera and Sensors to a Robot -->

# Tutorial 4: Add Camera and Sensors to a Robot

Tutorial

Isaac Sim provides a variety of sensors that can be used to sense the environment and robot’s state. This tutorial guides you through attaching a camera sensor to a mock robot, a process that can be generalized to other sensors. Details regarding the camera and other types of sensors can be found in our Advanced Tutorials and Sensor Extensions.

## Learning Objectives

This tutorial details how to:

- Add cameras
- Attach cameras to geometries

## Prerequisites

- Complete [Tutorial 3: Articulate a Basic Robot](Robot_Setup.md).
- Review the [introduction to camera frames and axes](Isaac_Sim_Conventions.md).

Start this tutorial using the `Isaac Sim/Samples/Rigging/MockRobot/mock_robot_rigged.usd` file provided, to have a standardized setup.

## Adding a Camera

To add a camera:

1. Go to the Menu Bar and select **Create > Camera**. A camera appears on the stage tree, and a grey wireframe representing the camera’s view appears on the stage.
2. You can move and rotate the camera’s transform just like any other objects on the stage.

**Note**

The camera icon is hidden by default in the viewport. To see the camera icon, go to the **eye** menu on the top edge of the viewport, and select **Show By Type > Cameras**. The camera icon appears in the viewport.

**Warning**

The camera icon setting is saved across sessions, and camera gizmos can block RTX sensor rendering. Turn off **Show By Type > Cameras** before you simulate RTX sensors. See [Camera gizmos can block RTX sensor rendering](Release_Notes.md).

You can also add a camera by moving the current view in the viewport to a view of your choosing, and then go to the **Camera** button on the upper left hand corner of the viewport display, and select **Camera > Create from View**. A new camera appears on the Stage tree, and the list of cameras that can be selected in the **Camera** button is provided.

## Inspect the Camera

Use the [Camera Inspector Extension](Sensors.md) to inspect the camera image and modify the camera’s states as needed.

1. Select **Tools > Sensors > Camera Inspector**.
2. Verify that you can see the camera in the dropdown. Click the **Refresh** button to find new cameras.
3. Select the camera you want to inspect. Create new viewports if necessary, and get and set camera poses as needed.

## Attach a Camera to Robot

1. Rename the newly added camera to `car_camera`.
2. It is easier to place the camera if you can see the desired camera input stream and where it is relative to the robot from an outside camera. Open up a second viewport window by going to the Menu Bar and click **Window > Viewports > Viewport 2**. A new viewport appears. Dock it wherever you’d like.
3. Keep one of the viewports in **Perspective** camera view, and change the other one to *car_camera* view. Find the **Cameras** menu on the top edge of the viewport, and switch to **Camera > car_camera**.
4. Validate that you have a view of the onboard camera and an overview of the scene.
5. Attach the camera to the robot’s body by dragging the prim under `body`. The camera moves together with the body. You may need to switch the camera view for the viewport again.
6. Point the camera slightly down and make it face forward so you can see the car and the ground. Set the camera transform translation to `x=-6,y=0,z=2.2`, orientation to `x=0,y=-80,z=-90`, and scale to `x=1,y=1,z=1`.
7. Verify that you see the viewport showing the onboard camera view splitting the window between the robot’s body and the ground and the relative position and orientation of the camera to the robot in the *Perspective* camera viewport.
8. Press **Play**. The camera onboard the robot moves with the robot.

A similar strategy is used to apply other onboard sensors.

**Note**

If the view of the camera is moved while displaying, it changes the camera’s properties. Instead, affix a prim to the parent with the correct offset and affix the camera to that new prim. Then, if the camera position is accidentally moved, it can be reset by zeroing all its position and orientation parameters relative to the prim, which cannot be easily changed.

## Summary

In this tutorial, you learned how to use the Camera Inspector Extension. Additionally, you also learned how to add a camera to the robot.

### Next Steps

- Continue on to [Omniverse Script Editor](Development_Tools.md) to learn how to run Python APIs inside the GUI.
- For rigging a more complex robot, go to [Tutorial 5: Rig a Mobile Robot](Robot_Setup.md).

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/rig_mobile_robot | Tutorial 5: Rig a Mobile Robot -->

# Tutorial 5: Rig a Mobile Robot

Tutorial

If you built a robot inside Omniverse USD Composer or used importers that do not carry over joint information, you’ll need to rig the robot before it can move like an articulated robot and be controlled by Isaac Sim APIs. This involves defining the types of joints between the body parts and setting the parameters that governs the joints’ behavior, such as stiffness and damping. This tutorial covers step-by-step instruction on how to rig a forklift.

## Learning Objectives

In this tutorial, an unrigged forklift USD asset is turned into a forklift that can move and be driven by Isaac Sim commands.

*30 Minutes Tutorial*

## Getting Started

**Prerequisite**

- Complete the [Isaac Sim Basics](Quick_Tutorials.md) series to learn the basic core concepts of how to navigate inside Isaac Sim.
- Complete the [Assemble a Simple Robots](Robot_Setup.md) and [Adding Sensors and Cameras](Robot_Setup.md) tutorials to learn the concepts of rigid body API, collision API, joints, drives, and articulations.

**Reference USDs**

We provide USD assets relating to this tutorial in [Isaac Sim Assets](Isaac_Sim_Assets.md), and can be found in the Content Browser.

- Unrigged Forklift: `Isaac Sim/Samples/Rigging/Forklift/forklift_b_unrigged_cm.usd`
- Rigged Forklift: `Isaac Sim/Samples/Rigging/Forklift/forklift_b_rigged_cm.usd`

This tutorial guides you through the steps for going from file to file. The rigged assets serve as a reference for the final goal.

## Rigging the Robot

### Identify the Joints

Before making any modifications to the asset, the first step of rigging a robot is to identify the joints on the robot, both actuated and unactuated ones. The joints govern how all the mesh components are organized, and identifying the type and their degrees of freedom (DOF) are key in making sure the robot moves as expected once rigged.

For the forklift, there are seven DOF in total:

- There are four smaller roller wheels at the front. They have unactuated, revolute joints, and each has one degree of freedom for rotation about a single axis.

- The fork has linear motion relative to the main body of the forklift as it moves up and down to pick up objects stacked on the pellet, which means there is one actuated, prismatic joint between the fork and the body.

- The bigger wheel at the rear end is responsible for propelling the forklift and turning it. There are two actuated joints related to this wheel:

  - A revolute joint that spins the wheel around its central axis to provide the forward and backward movement.
  - A revolute joint between the rear wheelbase and the forklift body that provides the pivot to turn the forklift.

### Organize the Hierarchy

Open the unrigged forklift asset from the Content Browser: `Isaac Sim/Samples/Rigging/Forklift/forklift_b_unrigged_cm.usd`. Depending on the importer used and the original asset’s setup, the unrigged structure of the USD could have no hierarchy in terms of how parts are organized. It could have every single component listed independently on the stage tree. This makes it difficult to read and navigate, but more importantly, it does not define which objects are moving as a group and how these groups are related to each other.

All meshes that are children of a parent prim are expected to move together when the parent prim moves. For example, the sticker and chains on the meshes are a part of the forklift body, and the entire body, no matter how many screws or blocks are used to make up the body, can be considered as a single link of this robot. Organize them all under a single parent ‘body’ prim. This ensures that when the ‘body’ moves, that all child parts that make up the body are moving together.

To organize prims for the forklift:

1. Create two XForms called `body` and `lift`.

2. Move all the meshes that make up the forklift body under the `body` Xform, and the operator cab meshes under the `lift` Xform. For ease of use, the meshes provided in the USD file are sorted according to their hierarchy. All meshes above `Looks` are a part of the `lift` XForm. Meshes below `Looks` (Right Chain Wheel to Body Glass) are a part of the `body` XForm. Remaining are for the wheelbase and wheels.

3. Create new Xforms for the `back wheel`, `back wheel swivel`, and separate prims for each of the front roller supports.

4. Create a new Xform for each of the four front roller wheels. Name them `roller_front_left`, `roller_front_right`, `roller_back_left`, and `roller_back_right`. Move the correct lead wheel mesh and cylinder collider under them.

5. **Ensure that all the Xforms mentioned above have physics set to rigid body by clicking **Add** > **Physics > Rigid Body**.**

   **Note**

   Rigid body prims cannot have children that are also rigid bodies.

6. It is easier to set the joints if they align the frame of the Xform to the frames of the respective wheels. To do so, for each wheel, select the mesh, and in its property tab under **Transform**, there are two components `Translate` and `Translate:pivot`. The newly created Xform’s transform must be the sum of those two components. For example, if `translate` is at \(X=x_1, Y=y_1, Z=z_1\), and `translate:pivot` is at \(X=x_p, Y=y_p, Z=z_p\), then the transform of the newly created Xform must be set to: \(X = x_1+ x_p , Y = y_1 + y_p , Z = z_1 + z_p\).

7. `Translate` of the wheel mesh needs to be set to the inverse of the `Translate:pivot` property of the corresponding mesh. For example, if `Translate` is \(X, Y, Z\) and `Translate:pivot` is \(X_p, Y_p, Z_p\), so now, set the translate to \(-X_p, -Y_p, -Z_p\).

8. Move the corresponding mesh under the XForm, this will define the parent-child relationship between them.

Verify that the resultant hierarchy looks like this:

**Note**

If you got stuck in this this section, review the Rigged Forklift from the Content Browser, `Isaac Sim/Samples/Rigging/Forklift/forklift_b_rigged_cm.usd`, for reference.

### Assign Collision Meshes

To ensure that the collision properties are set correctly for the meshes. If no collision properties are set, then as the robot moves, it can self penetrate depending on the joint configuration.

**The correct collision meshes for the body and the lift are already set for the USD provided, so you do not need to set them up manually.** But for reference, the steps to set the collision for the `SM_Forklift_Body_B01_01` are:

1. Select the `SM_Forklift_OperatorCab_B01_01` mesh under the `lift` Xform, right click and **Add > Physics > Collider Preset**. The default collision approximation is through Convex Hull, which can be found when you scroll under the property tab for the mesh selected and find the collision section.
2. To visualize the colliders, click on the **eye** icon near the top right of the Viewport, select Show By **Type > Physics > Colliders > Selected**. Verify that you can see a Pink outline when you select the mesh that was just added to the collision. This approximation is not suitable because the collision region covers large areas that are not part of the fork and are regions that are necessary to allow other objects to exist.
3. Different approximations can be used to define different collision meshes. To see this, select one of the meshes with a collision and navigate to the colliders section of its property pane. Select the **Convex Decomposition** approximation. Update the visualization for the collision mesh. Verify that the mesh generated, this time, covers more of the collidable surface because it has a tighter approximation. Try other approximations and to see what works best for you.

Follow the same process for other meshes that interact with each other using joints. Set the **Convex Decomposition** approximation for the `SM_Forklift_BackWheelbase_B01_01` mesh that is a part of the swivel.

The process for the wheels is a little different, any collision approximation that is not smooth and captures the exact shape and curvature of the wheel causes bumpy motion when attempting to drive the wheel. This can be avoided by using a cylinder to approximate the collision mesh.

1. Go to **Create > Shape > Cylinder**.
2. Set the scale to `X=0.16`, `Y=0.16`, ``Z=0.08`,` and Orient along ``Y=90``.
3. Right click and create four duplicates of this cylinder, one for each of the four front roller wheels.
4. Drag the cylinders under the respective wheel’s Xform and change their transform about all axes to `0`. This aligns the cylinder axis and the Xform axis completely.
5. Right click on the cylinder and **Add > Physics > Collider**.
6. Following the same process for the back wheel, modify the cylinder scale to `X=0.3`, `Y=0.3`, `Z=0.1`, orient along `Y=90` because of its bigger size.

All the appropriate collision meshes and properties are set up and you can move on to adding the joints.

### Add Joints and Drives

In this step, add appropriate joints for the Forklift.

**Prismatic Joint**

The first joint is the joint between the forklift body and the fork. It needs linear motion between the two bodies, and the fork must move up and down relative to the body of the forklift.

1. Select the `lift` Xform and while holding the **Ctrl** key select the `body` Xform. While the two prims are highlighted, right click and **Create > Physics > Joints > Prismatic Joint**.
2. Find the newly created prismatic joint, select it. Under the properties tab, set the axis to **Z** axis, this denotes that the linear motion between the two bodies is in along the Z-axis.
3. Set the lower and upper limits for the joint in the **Property > Physics > Prismatic Joint** tab, for now set it to `-15` and `200`.
4. Add a Linear Drive for this joint by left clicking on the joint, and selecting **Add > Physics > Linear Drive**.
5. In the **Property > Physics > Drive > Linear** tab, set target position to `-15` so that the fork can start its initial position close to the ground, and set the Damping to `10000` and Stiffness to `100000`.
6. Create a Scope by right clicking on the stage and name it `lift_joint`. Drag the prismatic joint under the scope.

**Revolute Joints**

For all the roller support wheels, create revolute joints:

1. Select the `body` XForm, holding the **Ctrl** key select any of the roller wheel XForms. Right click **Create > Physics > Joint > Revolute Joint**. Verify that you see a Revolute joint added under the Xform for the wheel.
2. Verify that the joints appear in the expected location. If not, make sure that the location of the joint matches the with the rotation axis of the wheel, and make sure to set the rotation axis to “X”.
3. Follow the same process for the three remaining roller supports of the forklift.
4. Create a Scope by right clicking on the stage and name it `roller_joints`. Drag the roller joints under the scope.

Next, add the last two joints, which are responsible for driving and turning the forklift:

1. Select the `back_wheel_swivel` and `back_wheel` XForms and add a revolute joint between them. The location of this joint must match with the center of the back wheel.
2. Add an angular drive to this joint with the following properties: `Damping=10000`, `stiffness = 100`.
3. Select the `body` and `back_wheel_swivel` XForm and add a revolute joint between them. Make sure the axis of rotation is set to `Z`.
4. Change the axis of the joint to Z axis and lower with upper limits as `-60` and `60`, because this joint enables turning of the forklift. This is the range of the angles in degrees that the wheelbase would rotate.
5. Add an angular drive with the following properties: Damping = 100, stiffness = 100000.
6. Go to **Create > Scope**, name it `back_wheel_joints` and drag the rear wheel joints under the scope.
7. Remember to add a *Physics Scene* and *Ground Plane* before pressing **Play**.

### Add Articulations

The last step is adding articulation to the Forklift and putting all the joints into a single articulation chain, which makes it easier for the physics solver when solving for articulated objects such as a robot. **This has already been added for the prim in the reference USD assets**. But if not, to put select and right click on the ‘SMV_Forklift_B01_01’ Xform and **Add > Physics > Articulation Root**. Under properties, disable the **Self collision** check box.

There are a few caveats for the placement of the articulation root.

If you place the articulation root on the root Xform prim of the asset, which is the standard for all Isaac Sim assets, then the simulation automatically assigns the articulation root to a rigid body in the robot, which minimizes the depth of the articulation tree.

However, if you want to manually determine the location of the articulation root, assign it to a rigid body component of the robot. It is recommended that you place the articulation root on the base or the chassis of a mobile robot or the fixed joint on a robotics arm.

Verify that the asset you have is similar to the Rigged Forklift asset provided.

### Converting Asset to a Different Unit

The original asset is in centimeters. The asset is automatically converted to meters when it is added into a scene that is in meters (see [Metrics Assembler](https://docs.omniverse.nvidia.com/extensions/latest/ext_metrics_assembler.html)). When the asset is added to a stage, it must match the Rigged Forklift in Meters asset provided.

You can now try the Forklift, set the back wheel velocity to `-200` in the Angular Drive section for the joint. After pressing **play**, verify that you can see the forklift move forward.

## Summary

In this tutorial, you took an unrigged forklift USD asset:

- organized its structure
- added collision, joints, and drives
- turned it into a forklift that can move and driven by Isaac Sim commands

### Troubleshooting Tips

If when playing the simulation or after some movements, your robot explodes, check if any of the collision meshes are colliding with each other.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/tutorial_import_assemble_manipulator | Tutorial 6: Setup a Manipulator -->

# Tutorial 6: Setup a Manipulator

Tutorial

## Learning Objectives

This is the first manipulator tutorial in a series of four tutorials. This tutorial shows how to import the UR10e robot from Universal Robots and the 2F-140 gripper from Robotiq into NVIDIA Isaac Sim from URDF files and connect them together under one articulation.

*30 Minutes Tutorial*

Use ROS 2 Jazzy on Ubuntu 24.04 and Windows. On Ubuntu 26.04, use ROS 2 Lyrical. Select your platform to see how to make the UR description and meshes available to both the ROS publisher and the importer in Isaac Sim.

### Build Environment

Platform:

Ubuntu Version:

## Prerequisites

- If you are new to NVIDIA Isaac Sim, complete the [Wheeled Robot Set Up Tutorials](Robot_Setup.md) tutorial prior to beginning this tutorial.
- Review the ROS 2 installations [ROS 2 installation](Installation.md) prior to beginning this tutorial.
- Review the URDF importer [URDF Importer Extension](Importers_and_Exporters.md) tutorial.
- Locate the `import_manipulator` folder in the content browser at `Isaac Sim/Samples/Rigging/Manipulator/import_manipulator/`.

## Build and Install the UR Description Package

Install the Jazzy description package and launch Isaac Sim from the sourced terminal:

```bash
sudo apt install ros-jazzy-ur-description ros-jazzy-xacro
source /opt/ros/jazzy/setup.bash
~/isaacsim/isaac-sim.sh
```

Follow the [Lyrical Linux Pixi setup](Installation.md) to configure a Python 3.12 environment shared by the importer and publisher. Add the [UR description source for Lyrical](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/tree/rolling) to the workspace and rebuild:

```bash
cd ~/IsaacSim-ros_workspaces/lyrical_ws
git clone --branch rolling --single-branch https://github.com/UniversalRobots/Universal_Robots_ROS2_Description.git src/ur_description
git submodule update --init --recursive -- src
pixi run build
```

From `lyrical_ws`, run `pixi run zenoh` in one terminal and leave it running. In a second terminal, run `pixi run sim` from the same directory.

Follow the Windows Jazzy Pixi instructions in [ROS 2 installation](Installation.md). From `jazzy_ws`, run `pixi add ros-jazzy-ur-description`. In separate terminals in that directory, run `pixi run zenoh` and `pixi run sim`. If you use WSL2, use the prebuilt USD files in `Isaac Sim/Samples/Rigging/Manipulator/import_manipulator/`.

## Import the UR10e Robot

### Enable the ROS 2 Robot Description URDF Importer Extension

1. Go to `Window` > `Extensions`.
2. Type `URDF` in the search box, and find the `ROS 2 Robot Description URDF Importer Extension`.
3. If you can’t find it, remove the `@feature` filter from the search box.
4. If you still can’t find it, make sure Isaac Sim was launched from the same terminal where ROS was sourced.
5. Enable the extension by clicking the toggle button labeled `ENABLE`.
6. Check the box for `AUTOLOAD`, just to the right of `ENABLE`.

### Launch the URDF Publisher Topic

1. Open a new publisher terminal. Use the same ROS environment as the simulator:

   ```bash
   source /opt/ros/jazzy/setup.bash
   ```

   ```bash
   cd ~/IsaacSim-ros_workspaces/lyrical_ws
   pixi shell
   ```

   Run `pixi shell` from `jazzy_ws`.

2. Launch the UR10e description:

   ```bash
   ros2 launch ur_description view_ur.launch.xml ur_type:=ur10e
   ```

   Older Jazzy packages ship `view_ur.launch.py`. If ROS cannot find the XML launch file, use `view_ur.launch.py` in the same command.

3. Verify that you see a window similar to the image below:

4. Set up one more terminal for `rqt_graph`, to see ROS nodes and topics being published:

   ```bash
   rqt_graph
   ```

5. Verify that you see a window similar to the image below:

**Hint**

If the nodes are not showing up in `rqt_graph`, press the refresh button next to the drop down menu.

### Import the UR10e Robot into Isaac Sim

1. Go to Isaac Sim.
2. Navigate to **File** > **Import from the ROS 2 URDF Node**.
   - In the **ROS2 Node** field, type `robot_state_publisher`, click **Find Node**.
   - In the **USD Output** field, select the desired output (for example, `~/Desktop/`).
   - In the **Robot Type** field, select `Manipulator`.
   - In the **Base Type** field, select `Fixed`.
3. Click **Import**. The importer should automatically open the `ur` robot.
4. Select `/ur` in the Stage and set its `Physics` variant to `physx` in the Properties panel. The imported asset may leave this variant unselected. Select it before tuning gains or assembling the gripper so that the arm’s rigid bodies and articulation are active.

For reference, the resulting USD file is available in the content browser at `Isaac Sim/Samples/Rigging/Manipulator/import_manipulator/ur10e/ur/ur.usda`.

## Set Gains Using the Gain Tuner

The importer does not set the gains for the UR robot automatically. You can use the Gain Tuner to set the gains for the UR robot. In this tutorial, we will use the gain tuner to set the natural frequency and damping ratio for the UR robot, which are defined as:

\[ \begin{align}\begin{aligned}\omega_n = \sqrt{\frac{K_p}{m}}\\\zeta = \frac{K_d}{2 m \omega_n}\end{aligned}\end{align} \]

Where \(\omega_n\) is the natural frequency and \(\zeta\) is the damping ratio, and \(m\) is the computed joint inertia based on the mass of the robot at both sides of the joint. The damping ratio is such that \(\zeta = 1.0\) is a critically damped system, \(\zeta < 1.0\) is underdamped, and \(\zeta > 1.0\) is overdamped.

Use the [Gain Tuner Extension](Robot_Setup.md) to set and verify the gains for the UR robot.

1. Go to **Tools** > **Robotics** > **Gain Tuner**.
2. On the **Gain Tuner** window, on the **Robot Selection** dropdown, select the **ur** articulation in the stage.
3. In the **Tune Gains** panel, you can adjust the gains for the robot and the gripper fingers joints. Test it with the **Test Gains Settings** panel. let’s start by setting the natural frequency to `300` and the damping ratio to `1.0`.

**Hint**

We recommend determining the gains for a small group of joints first, if it is difficult to tune the gains for the whole robot. Below are some tips for tuning the gains:

- Higher the natural frequency, the faster the robot will respond to the target position. Lower the damping ratio, the faster the robot will reach the target position.
- If the resulting plot shows the robot is undershooting the target position, you can increase the `Nat. Freq.` slightly.
- If the resulting plot shows the robot is overshooting the target position, you can decrease the `Nat. Freq.` slightly and increase the `Damping Ratio`.
- Disabling gravity can help you see the gains more clearly.
- Only gain test the joints that are expected to be moving together, the gain test order can be selected by the **Sequence** dropdown.
- Reduce the maximum speed of a joint that you are tuning, if it is not expected to be commanded to move that fast in practice. The default values in the Gains Test are the maximum velocity written into the USD.

**Note**

See [Gain Tuner Extension](Robot_Setup.md) for more information on the Gain Tuner and [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md) for more information on how to tune the gains for the robot.

For reference, the resulting USD file is available in the content browser at `Isaac Sim/Samples/Rigging/Manipulator/import_manipulator/ur10e/ur_gains_tuner/ur.usda`.

## 2F-140 Gripper Parameters

In the next section of the tutorial, we will be connecting the UR10e robot with the 2F-140 gripper. Let’s review the expected parameters for the gripper joints.

### Expected Parameters for Finger and Knuckle Joints

| Joint Name | Lower Limit | Upper Limit | Gearing | Stiffness | Damping | Max Force |
| --- | --- | --- | --- | --- | --- | --- |
| Finger Joint | 0 | 40.107 | N/A | 37.51957 | 0.00125 | 1000 |
| Left inner Finger | -8.021 | 48.128 | -1 | N/A | N/A | N/A |
| Left Inner Knuckle | -48.128 | 8.021 | 1 | N/A | N/A | N/A |
| Right inner Knuckle | -48.128 | 8.021 | 1 | N/A | N/A | N/A |
| Right outer knuckle | -48.128 | 8.021 | 1 | N/A | N/A | N/A |
| Right inner Finger | -8.021 | 48.128 | -1 | N/A | N/A | N/A |

### Expected Parameters for Mimic Joints

- Reference Joint: `/robotiq_arg2f_140_model/joints/finger_joint`
- Reference Joint Axis: `rotX`
- Natural Frequency: `2500`
- Damping Ratio: `0.005`

## Connect the UR10e Robot with the Robotiq 2F-140 Gripper

Much like a real robot can have its tools changed for different tasks, simulated robots benefit from the same capability. This section outlines two methods to connect the UR10e robot with the Robotiq 2F-140 gripper

We will use the Robot Assembler to connect the UR10e robot with the 2F-140 gripper.

1. Open the UR10e USD file created from the last activity (`ur.usda`).
2. Confirm that the `Physics` variant on `/ur` is set to `physx`.
3. From the Library, drag `Isaac Sim/Samples/Rigging/Manipulator/import_manipulator/robotiq_2f_140/robotiq_2f_140.usd` into the stage.
4. Open the robot assembler by going to **Tools** > **Robotics** > **Asset Editor** > **Robot Assembler**.
   - In **Base Robot**, set **Select Base Robot** to `/ur`, **Attach Point** to `wrist_3_link`.
   - In **Attach Robot**, set **Select Attach Robot** to `/ur/robotiq_2f_140`, **Attach Point** to `robotiq_arg2f_base_link`.
   - Set **Assembly Namespace** to `Gripper`.
5. Click **Begin Assembling Process** to start the process.
6. Adjust the attachment point orientation to make sure the end effector is attached to the gripper correctly. Rotate the gripper 90 degrees around the z-axis by clicking **Z +90**.
7. Click **Assemble and Simulate** to test the process.
8. Click **End Simulation And Finish** to complete the process.
9. Save the asset by going to **File** > **Save** or press **Ctrl+S**.

### Run the Simulation

1. In the Stage panel, select the **ur** prim.
2. In the Property Editor at the bottom right, find the **Variants** section.
3. Beside **Gripper**, select **None** and the gripper will be removed from the robot.
4. Beside **Gripper**, select **robotiq_2f_140** and the gripper will be added to the robot.
5. Save the asset by going to **File** > **Save** or press **Ctrl+S**.

**Note**

The completed robotics arm asset with the gripper is available in the content browser at `Isaac Sim/Samples/Rigging/Manipulator/import_manipulator/ur10e/ur_gripper/ur.usda`.

## Summary

In this tutorial, you took the UR10e robot from Universal Robots and the 2F-140 gripper from Robotiq and imported them into NVIDIA Isaac Sim from URDF files and connected them together under one articulation using the GUI and Robot Assembler.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/tutorial_configure_manipulator | Tutorial 7: Configure a Manipulator -->

# Tutorial 7: Configure a Manipulator

Tutorial

## Learning Objectives

This is the second manipulator tutorial in a series of four tutorials. This tutorial shows how to configure physics, joint effort limits, and gains for the UR10e robot from Universal Robots and the 2F-140 gripper from Robotiq.

*30 Minutes Tutorial*

## Prerequisites

- Review [Tutorial 6: Setup a Manipulator](Robot_Setup.md) tutorial prior to beginning this tutorial. The steps here continue from the asset built in the previous tutorial.

**Note**

If you have not completed the previous tutorial, you can find the prebuilt asset in the content browser at `Isaac Sim/Samples/Rigging/Manipulator/configure_manipulator/ur10e/ur_gripper/ur.usda`. We highly recommend downloading the prebuilt asset to your local machine for easier access.

## Adjust the Articulation for Manipulation Tasks

Adjust the articulation for the UR10e robot to make it more stable and accurate for manipulation tasks. Let’s first open the physx layer, and create a physx articulation root.

1. Open the interface file, `ur.usda`, and select the layer lab on the top right corner
2. Click “Insert Sublayer” icon at the bottom of the layer panel. (orange arrow with stacked layers icon)
3. In the file dialog, navigate to `path/to/Manipulator/configure_manipulator/ur10e/ur_gripper/payloads/Physics/`, select `physx.usda`, and click **Open** to insert it as a sublayer.

1. Left click on physx.usda layer, then right click to select “Set Authoring Layer”. Now all your changes will be saved to the physx.usda layer.

1. In the Stage panel, select the **ur/Geometry/World** prim.

2. In the Property Editor at the bottom right, scroll down to the **Physics/Articulation** section. If you do not see an Articulation(PhysX), create a new one by clicking the **add** > **Physics** > **Articulation(PhysX)**.

3. Select **Articulation Enabled**.

4. Increase the **Solver Position Iterations Count** to `64`.

5. Increase the **Solver Velocity Iterations Count** to `4`.

   **Note**

   The **Solver Position Iterations Count** and **Solver Velocity Iterations Count** are used to control the accuracy of the simulation.

   For a complex robot with many degrees of freedoms and mimic joints, increasing these values will make the simulation more accurate at the cost of performance. See [articulation documentation](https://nvidia-omniverse.github.io/PhysX/physx/5.6.0/docs/Articulations.html#articulation-drive-stability) for more information.

6. Decrease **Sleep Threshold** to `0.00005`, this lowers the threshold for the robot to go to sleep when it is not moving. see [rigid body dynamics documentation](https://nvidia-omniverse.github.io/PhysX/physx/5.6.0/docs/RigidBodyDynamics.html#sleeping) for more information.

7. Decrease the **Stabilization Threshold** to `0.00001`, this lowers the threshold for the robot to start stabilizing itself when it is not moving. see [articulation documentation](https://nvidia-omniverse.github.io/PhysX/physx/5.6.0/docs/Articulations.html#articulation-drive-stability) for more information.

8. Next to the physx.usda (Authoring Layer) label, click the blue files icon to save the changes to the physx.usda layer.

9. Verify that in physx.usda layer, the Articulation(PhysX) prim is created and the properties are set correctly.

```bash
over "Geometry"
 {
     over "world" (
         prepend apiSchemas = ["PhysxArticulationAPI"]
     )
     {
         float physxArticulation:sleepThreshold = 0.00005
         int physxArticulation:solverPositionIterationCount = 64
         int physxArticulation:solverVelocityIterationCount = 4
         float physxArticulation:stabilizationThreshold = 0.00001

         over "base_link"
         {
             string isaac:nameOverride (
                 displayName = "Name Override"
             )
         }
     }
 }
```

**Note**

See [PhysX Best Practice Guide](https://nvidia-omniverse.github.io/PhysX/physx/5.6.0/docs/BestPractices.html#jointed-objects-are-unstable) for tuning the articulation for manipulation tasks.

## Add Physics Materials

Add physics materials to the robot gripper to make it more realistic and stable for manipulation tasks.

1. Open the physics layer from the 2F-140 gripper asset from the last tutorial. It is located in the `configuration` folder with suffix `_physics`.

   **Note**

   If you have not completed the previous tutorial, you can find the prebuilt asset in the content browser at `Isaac Sim/Samples/Rigging/Manipulator/import_manipulator/robotiq_2f_140/configuration/robotiq_2f_140_physics.usd`.

   **Note**

   The assets carried over from the assembly tutorial are Instanceable (read only). You must select the owning prim (or an ancestor that contains all the target collision prims), open the Property panel, and uncheck Instanceable before applying the physics material. see [Instanceable Assets](Isaac_Lab.md) for more information.

2. Right-click the **robotiq_arg2f_140_model** prim and select **Create** > **Physics** > **Physics Material**, then select **Rigid Body Material**. This creates `PhysicsMaterial` beneath the stage’s default root prim.

3. In the **Stage** panel, select the new material at `(Default Root Prim)/PhysicsMaterial`.

   When you open the physics layer directly, the material path is `/robotiq_arg2f_140_model/PhysicsMaterial`. If the stage’s default root prim is `/World`, the path is `/World/PhysicsMaterial`.

4. In the properties panel, scroll down to the **Physics/Rigid Body Material** section and set the **static friction** to **1.0** and **dynamic friction** to **1.0**. For your robot, match the friction values to the robot’s surface friction coefficients.

5. Apply the physics material to the gripper finger tip. - Select the `colliders/left_inner_finger/mesh_1/box` and in the properties panel, scroll down to the **Physics/Physics material on selected model** section. - Select the **Physics Material** you created at `(Default Root Prim)/PhysicsMaterial`. Use the path that matches the stage’s default root prim.

6. Repeat the same process for the `colliders/right_inner_finger/mesh_1/box` prim.

**Note**

See [Adding Props](Python_Scripting_and_Tutorials.md) for more information on how to add physics materials to the robot.

## Configure Joint Effort Limits

In the physics layer of the robotiq_arg2f_140_model asset from the previous step, let’s configure the joint effort limits for the gripper.

1. In the **Stage** panel, select the `robotiq_arg2f_140_model/joints/finger_joint` prim. This is the joint that controls the gripper fingers, all other gripper joints are `Mimic` joints.
2. In the **Property Editor** at the bottom right, scroll down to the `Drive/Angular/Max Force` section.
3. Set the **Max Force** to `200`. This is the maximum force that can be applied to the gripper fingers. For your robot, match the max force to the robot’s joint torque limits.
4. **Ctrl + S** to save the changes.

**Note**

When the max force is very high, you might need to increase the physics step frequency (`Time Step per Second`) to avoid penetration and instabilities.

## Inspect the Robot Articulation

Let’s inspect the robot articulation to verify the joint effort limits are applied correctly. Open the top level `ur` asset that you built in the previous tutorial. This asset references the physics layers that you modified, so all the changes you made to the physics layer will be reflected in this asset.

**Note**

You can find the prebuilt asset in the content browser at `Isaac Sim/Samples/Rigging/Manipulator/configure_manipulator/ur10e/ur_set_physx/ur.usda`.

1. Open the **Physics Inspector** through **Tools** > **Physics** > **Physics Inspector**.

2. Select the UR articulation in the stage, click on the circular arrow icon to refresh the articulation.

3. Try changing the target position with the blue slider and verify that the DOF position reaches the target specified.

4. Close the **Physics Inspector** window/panel (discarding any changes authored by this tool, if prompted).

   **Warning**

   Since the Physics Inspector partially initializes `omni.physx`, it is expected for general simulations to not behave properly when the tool is opened.

## Summary

In this tutorial, you learned how to configure the physics, joint effort limits, and gains for the UR10e robot from Universal Robots and the 2F-140 gripper from Robotiq using the Gain Tuner. You added physics materials to the robot gripper to make it more realistic and stable for manipulation tasks. You inspected the robot articulation and tuned the gains for the robot and the gripper fingers joints using the Physics Inspector.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/tutorial_generate_robot_config | Tutorial 8: Generate Robot Configuration File -->

# Tutorial 8: Generate Robot Configuration File

Tutorial

## Learning Objectives

This is the third manipulator tutorial in a series of four tutorials. This tutorial will show you how to generate the robot configuration file for the UR10e robot from Universal Robots and the 2F-140 gripper from Robotiq. These robot configuration files provide information about the robot’s kinematics, dynamics, and other properties that are used in RMPFlow and [cuMotion](https://nvidia-isaac.github.io/cumotion/) motion planners.

*30 Minutes Tutorial*

## Prerequisites

- Review [Tutorial 7: Configure a Manipulator](Robot_Setup.md) tutorial prior to beginning this tutorial, continue the following steps from the asset built in the previous tutorial.

**Note**

If you have not completed the previous tutorial, you can find the prebuilt asset in the content browser at `Isaac Sim/Samples/Rigging/Manipulator/configure_manipulator/ur10e/ur/ur_gripper.usd`.

## Generate Robot URDF

Generate the robot URDF file from the UR10e robot and the 2F-140 gripper.

### Enable the Isaac Sim USD to URDF Exporter Extension

1. Go to **Window** > **Extensions**.
2. Type **URDF** in the search box, and find the **Isaac Sim USD to URDF Exporter Extension**.
3. If you can’t find it, remove the **@feature** filter from the search box.
4. Enable the extension by clicking the toggle button labeled **ENABLE**.
5. Check the box for **AUTOLOAD**, just to the right of **ENABLE**.

### Export the URDF File

1. Open the `ur_gripper.usd` asset you made in the previous tutorial, or use the completed asset provided above.

2. Click **File** > **Export URDF**.

3. In File name on the bottom left corner, save the file name to `robot.urdf`.

   **Tip**

   Using `robot.urdf` matches the default `--urdf` value in the pick-and-place tutorial scripts, so you won’t need to pass `--urdf` explicitly when running them.

4. In the **Mesh Directory Path** field, select the correct folder path to save the URDF meshes.

5. Click **Export**.

**Note**

Learn more about the USD to URDF Exporter Extension in the [USD to URDF Exporter Extension](Importers_and_Exporters.md) manual.

## Generate Robot Description Files and Collision Spheres

Generate the XRDF file and collision spheres for the UR10e robot and the 2F-140 gripper.

### Enable the Robot Description Editor Extension

1. Go to **Window** > **Extensions**.
2. Search for `isaacsim.robot_setup.xrdf_editor` and find the **cuMotion/Lula Robot Description Editor** extension.
3. If you can’t find it, remove the **@feature** filter from the search box.
4. Enable the extension by clicking the toggle button labeled **ENABLE**.
5. Check the box for **AUTOLOAD**, just to the right of **ENABLE**.

### Prepare the Robot Asset

The Robot Description Editor does not support instanceable meshes. You must prepare the robot asset by disabling instanceable meshes.

1. Open the `ur_gripper.usd` asset you made in the previous tutorial, or use the completed asset provided above.

2. Select all `visuals` and `collisions` prims on the stage.

3. In the **Property** panel, uncheck the **Instanceable** checkbox for each.

   **Hint**

   You can use the search feature to find the `visuals` and `collisions` prims by searching for `visuals` and `collisions` respectively.

**The **Instanceable** checkbox (highlighted in red) should be unchecked for all geometry prims.**

### Configure Joint Properties

1. Press **Play** to start the simulation.
2. Open the editor via **Tools** > **Robotics** > **cuMotion/Lula Robot Description Editor**.
3. In the **Selection Panel**, set **Select Articulation** to the **ur** articulation prim path.
4. In **Set Joint Properties**, assign each joint a **Joint Status**:
   - Mark each Universal Robots arm joint as **Active Joint**. These joints are directly controlled by cuMotion.
   - Keep the Robotiq 2F-140 gripper joints as **Fixed Joint**. cuMotion holds these joints at the specified default position.

**Important**

**Do not stop the simulation**, you will need it to generate the collision spheres.

Pay attention to the default joint positions for fixed joints. They should match the initial pose defined in the manipulator USD, or you will need to reset the robot to those positions during task initialization.

### Generate Collision Spheres

**Important**

**Do not stop the simulation** or exit the Robot Description Editor during this step, or you will need to redo the previous steps.

Repeat the following for each link in the **ur** articulation, including gripper links:

1. In the **Selection Panel**, select the link under **Select Link**. Use **upper_arm_link** as an example.
2. In **Link Sphere Editor** > **Generate Spheres**, select a mesh from the **Select Mesh** dropdown (e.g. `/collisions/upperarm/mesh`).
3. Set the **Radius Offset** and **Number of Spheres** (e.g. `0.03` and `8` respectively).
4. Optionally adjust sphere positions by clicking and dragging them in the viewport.
5. Click **GENERATE SPHERES**. The spheres will turn cyan when finalized.

**Suggested per-link sphere settings (ur10e + Robotiq 2F-140)**

For links with multiple mesh entries, generate spheres for each mesh and combine them on the same link.

| Select Link | Number of Spheres | Radius Offset | Select Mesh |
| --- | --- | --- | --- |
| `/shoulder_link` | 1 | 0.03 | `/collisions/shoulder/mesh` |
| `/upper_arm_link` | 8 | 0.03 | `/visuals/upperarm/mesh` |
| `/forearm_link` | 8 | 0.03 | `/visuals/forearm/mesh` |
| `/wrist_1_link` | 1 | 0.03 | `/visuals/wrist1/mesh` |
| `/wrist_2_link` | 1 | 0.02 | `/visuals/wrist3/mesh` |
| `/wrist_3_link` | 1 | 0.02 | `/visuals/wrist3/mesh` |
| `/ee_link/robotiq_arg2f_base_link` | 1 | 0.02 | `/visuals/robotiq_arg2f_base_link/mesh` |
| `/ee_link/left_outer_knuckle` | 2 | 0.02 | `/visuals/robotiq_arg2f_140_outer_knuckle/mesh` |
| `/ee_link/left_outer_knuckle` | 2 | 0.02 | `/visuals/robotiq_arg2f_140_outer_finger/mesh` |
| `/ee_link/left_inner_finger` | 2 | 0.02 | `/collisions/robotiq_arg2f_140_inner_finger/mesh` |
| `/ee_link/right_inner_finger` | 2 | 0.02 | `/collisions/robotiq_arg2f_140_inner_finger/mesh` |
| `/ee_link/left_inner_knuckle` | 2 | 0.02 | `/visuals/robotiq_arg2f_140_inner_knuckle/mesh` |
| `/ee_link/right_inner_knuckle` | 2 | 0.02 | `/visuals/robotiq_arg2f_140_inner_knuckle/mesh` |
| `/ee_link/right_outer_knuckle` | 2 | 0.02 | `/visuals/robotiq_arg2f_140_outer_knuckle/mesh` |
| `/ee_link/right_outer_knuckle` | 2 | 0.02 | `/visuals/robotiq_arg2f_140_outer_finger/mesh` |

**Spheres generated for the upper_arm_link.**

**Spheres generated for the full ur10e robot.**

**General tuning tips**

- Size spheres to cover the link without being oversized — large spheres cause solver conservatism.
- More spheres improves collision accuracy but reduces solver performance.
- For long cylindrical links, generate spheres on the ends and use **Connect Spheres** to fill the middle evenly.
- Use **Scale Spheres in Link** to resize spheres uniformly across a link.
- The auto-generator requires water-tight triangle meshes. If it fails for a link, add and connect spheres manually.

### Export to XRDF

**Important**

**Do not stop the simulation** before exporting.

1. At the bottom of the Robot Description Editor, expand **Export To File** > **Export to cuMotion XRDF**.
2. Click the file icon and specify the file name as `robot.xrdf`.
3. Select the XRDF version to export (version 2.0 is recommended).
4. Click **Save**. Save to the same directory as the robot URDF file.
5. Stop the simulation after the file is exported.

### Adding a Tool to the Robot Configuration

[cuMotion](https://nvidia-isaac.github.io/cumotion/) requires a tool frame defined in the XRDF file. The tool frame is used to specify the end-effector frame for the robot.

1. Open the `robot.xrdf` file in a text editor.

2. Add the following line to the file:

   ```text
   tool_frames: ["wrist_3_link"]
   ```

See [Robot Configuration Tutorial](Robot_Simulation.md) for more information on XRDF files and loading robot configurations into cuMotion.

## Assemble the Robot Configuration Directory

The pick-and-place tutorial scripts and the `load_cumotion_robot` API expect all robot configuration files to live in a single directory. After completing the export steps above, your directory should look like this:

```text
/path/to/robot/config/
├── robot.urdf
├── robot.xrdf
├── rmp_flow.yaml
└── meshes/
    └── ...
```

Pass this directory to the tutorial scripts with `--xrdf-dir /path/to/robot/config`. For a full description of these files and how they are used by cuMotion, see the [Robot Configuration Files](Robot_Simulation.md) section of the cuMotion tutorial.

The `rmp_flow.yaml` file configures the RMPflow reactive motion controller. Save the text below in a file named `rmp_flow.yaml` and save it to the same directory as your `robot.urdf` and `robot.xrdf` files.

**rmp_flow.yaml — RMPflow configuration example**

```yaml
format: rmpflow
api_version: 2.0

joint_limit_buffers: [.01, .01, .01, .01, .01, .01]

rmp_params:
    cspace_target_rmp:
        metric_scalar: 50.
        position_gain: 100.
        damping_gain: 50.
        robust_position_term_thresh: .5
        inertia: 1.
    cspace_trajectory_rmp:
        p_gain: 80.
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
        max_velocity: 2.15
        velocity_damping_region: 0.5
        damping_gain: 300.
        metric_weight: 100.
    target_rmp:
        accel_p_gain: 80.
        accel_d_gain: 120.
        accel_norm_eps: .075
        metric_alpha_length_scale: .05
        min_metric_alpha: .01
        max_metric_scalar: 10000.
        min_metric_scalar: 2500.
        proximity_metric_boost_scalar: 20.
        proximity_metric_boost_length_scale: .02
        accept_user_weights: false
    axis_target_rmp:
        accel_p_gain: 200.
        accel_d_gain: 40.
        metric_scalar: 10.
        proximity_metric_boost_scalar: 3000.
        proximity_metric_boost_length_scale: .05
        accept_user_weights: false
    collision_rmp:
        damping_gain: 50.
        damping_std_dev: .04
        damping_robustness_eps: 1e-2
        damping_velocity_gate_length_scale: .01
        repulsion_gain: 1000.
        repulsion_std_dev: .01
        metric_modulation_radius: .5
        metric_scalar: 500.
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

body_capsules:
    - name: base_link
      pt1: [0, 0, 0.22]
      pt2: [0, 0, 0]
      radius: .09

body_collision_controllers:
  - name: wrist_2_link
    radius: .04
  - name: wrist_3_link
    radius: .04
```

## Summary

In this tutorial, you have learned how to generate the robot configuration files for the UR10e robot and the 2F-140 gripper using the [Robot Description Editor](Robot_Simulation.md) and the [USD to URDF Exporter Extension](Importers_and_Exporters.md) extensions. The resulting XRDF file can be loaded directly into cuMotion motion planners as described in [Robot Configuration Tutorial](Robot_Simulation.md).

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/tutorial_pickplace_example | Tutorial 9: Pick and Place Example -->

# Tutorial 9: Pick and Place Example

Tutorial

## Learning Objectives

This is the final manipulator tutorial in a series of four tutorials. It ties everything together by showing how to use the UR10e robot and the 2F-140 gripper to control the gripper, follow a Cartesian target, and perform a pick-and-place sequence.

The runnable scripts load the packaged UR10e and Robotiq USD asset by default; they do not automatically load the USD asset that you save in [Tutorial 6: Setup a Manipulator](Robot_Setup.md). To use an imported asset, complete the [Stage 4 readiness checkpoint](Robot_Setup.md) and follow [imported-asset adaptation](Robot_Setup.md). The cuMotion `--xrdf-dir` option and PINK `--urdf` option change the motion description; neither replaces the simulated USD asset.

This tutorial builds on top of the [Robot Motion (Experimental)](Robot_Simulation.md) extension and demonstrates two motion controllers:

- **cuMotion RMPflow** — a GPU-accelerated reactive motion planner with collision avoidance. See the [cuMotion Integration](Robot_Simulation.md) overview and the [RMPflow Tutorial](Robot_Simulation.md) for full details.
- **PINK differential IK** — a CPU-based inverse kinematics solver using the [PINK](https://github.com/stephane-caron/pink) library. See the [PINK Integration](Robot_Simulation.md) overview and the [IK Controller Tutorial](Robot_Simulation.md) for full details.

*30 Minutes Tutorial*

Select your platform to show the matching standalone commands. Run the commands from the Isaac Sim package directory.

### Standalone Environment

Platform:

## Prerequisites

- To run the examples unchanged, use the packaged UR10e and Robotiq asset and the built-in UR10 motion configuration. No custom USD, URDF, or XRDF is required.
- To continue with the asset created in [Tutorial 6: Setup a Manipulator](Robot_Setup.md) and [Tutorial 7: Configure a Manipulator](Robot_Setup.md), first pass the [imported-manipulator readiness checkpoint](Robot_Setup.md), then complete [imported-asset adaptation](Robot_Setup.md).

**Note**

The scripts load the prebuilt asset from `Isaac Sim/Samples/Rigging/Manipulator/configure_manipulator/ur10e/ur/ur_gripper.usd`.

Pre-generated URDF, XRDF, and `rmp_flow.yaml` files are available at `source/extensions/isaacsim.robot_motion.cumotion/isaacsim/robot_motion/cumotion/robot_configurations/ur10/`.

## Overview

This tutorial is divided into four parts, each corresponding to a standalone example script:

| Part | Script | Description |
| --- | --- | --- |
| 1 | `tutorial_9_gripper_control.py` | Gripper control using the Articulation API |
| 2 | `tutorial_9_arm_trajectory.py` | Joint-space trajectory planning and execution |
| 3 | `tutorial_9_follow_target.py` | Real-time Cartesian target following with cuMotion RMPflow |
| 4 | `tutorial_9_pick_place_cumotion.py` / `tutorial_9_pick_place_pink.py` | Full pick-and-place sequence with cuMotion RMPflow or PINK differential IK |

All scripts are located at `standalone_examples/tutorials/manipulation/`.

## Part 1: Gripper Control

This example introduces the Articulation API by controlling the 2F-140 gripper joints directly with `set_dof_position_targets`. The gripper closes fully and then opens again.

```bash
./python.sh standalone_examples/tutorials/manipulation/tutorial_9_gripper_control.py
```

```powershell
.\python.bat standalone_examples\tutorials\manipulation\tutorial_9_gripper_control.py
```

**Key concepts:**

- `Articulation.dof_names` returns the list of all degrees of freedom in order. The gripper joint is named `finger_joint`.
- `set_dof_position_targets` sends a position target to one or more DOFs by index. Passing `dof_indices` restricts the command to only those joints.

**tutorial_9_gripper_control.py — gripper control loop**

```python
    finger_idx = robot.dof_names.index("finger_joint")
    frame_count = 0

    while app.is_running():
        for target_pos, label in [(_CLOSED_POS, "closing"), (_OPEN_POS, "opening")]:
            print(f"Gripper {label}...")
            for _ in range(_HOLD_STEPS):
                robot.set_dof_position_targets(target_pos, dof_indices=finger_idx)
                app.update()
                frame_count += 1
                if args.test and frame_count >= _HOLD_STEPS * 2:
                    return
```

## Part 2: Arm Trajectory Following

This example plans and executes a joint-space trajectory using `mg.Path` and `mg.TrajectoryFollower` from the motion generation API. The robot follows a sequence of waypoints in minimal time subject to velocity and acceleration limits.

```bash
./python.sh standalone_examples/tutorials/manipulation/tutorial_9_arm_trajectory.py
```

```powershell
.\python.bat standalone_examples\tutorials\manipulation\tutorial_9_arm_trajectory.py
```

**Key concepts:**

- `mg.Path(waypoints)` wraps a sequence of joint-space configurations.
- `.to_minimal_time_joint_trajectory(max_velocities, max_accelerations, ...)` computes a time-optimal trajectory that respects joint limits.
- `mg.TrajectoryFollower` tracks the planned trajectory, calling `.forward(t=t)` each physics step to obtain the desired joint state.
- The trajectory follower samples the trajectory by time; it does not need measured state.
- `apply_desired_state` applies the position, velocity, and effort targets from the desired state back to the articulation.

**tutorial_9_arm_trajectory.py — trajectory setup**

```python
    waypoints = np.array(
        [
            [0.00, -1.57, 1.57, -1.57, -1.57, 0.00],  # home
            [0.50, -1.00, 0.80, -1.30, -1.57, 0.00],  # reach-out
            [0.00, -1.57, 1.57, -1.57, -1.57, 0.00],  # back to home
        ],
    )

    max_velocities = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    max_accelerations = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

    completed = mg.SignalKey("trajectory_completed", wp.bool)
    robot_spec = mg.RobotSpec(joint_space=robot_joint_space, signals=[completed])
    trajectory = mg.Path(waypoints).to_minimal_time_joint_trajectory(
        max_velocities=max_velocities,
        max_accelerations=max_accelerations,
        robot_spec=robot_spec,
        active_joints=arm_joints,
    )
    print(f"Trajectory duration: {trajectory.duration:.2f} s")

    follower = mg.TrajectoryFollower(robot_spec, completion_signal=completed)
    follower.set_trajectory(trajectory)
```

**tutorial_9_arm_trajectory.py — trajectory execution loop**

```python
    dt = SimulationManager.get_physics_dt()
    max_steps = int((trajectory.duration + 1.0) / dt)
    frame_count = 0
    desired_state = None
    simulation_time = 0.0

    while app.is_running():
        app.update()
        # If the app isn't playing or the trajectory has completed, skip the loop.
        if not (app_utils.is_playing() and SimulationManager.is_simulating()):
            continue
        if desired_state is not None and desired_state.signals[completed].numpy()[0]:
            continue
        simulation_time = 0.0
        if not follower.reset(t=simulation_time):
            raise RuntimeError("Failed to reset TrajectoryFollower")
        for _ in range(max_steps):
            app.update()
            if not (app_utils.is_playing() and SimulationManager.is_simulating()):
                break
            simulation_time += dt
            desired_state = follower.forward(t=simulation_time)
            if desired_state is None:
                raise RuntimeError("TrajectoryFollower failed.")
            if desired_state.signals[completed].numpy()[0]:
                print("Trajectory complete.")
                break
            apply_desired_state(robot, desired_state)
            frame_count += 1
            if args.test and frame_count >= 100:
                return
```

**See also**

- [Trajectory Planning and Execution](Robot_Simulation.md) — the `mg.Path` and `mg.TrajectoryFollower` API used in this part.
- [cuMotion Trajectory Generator Tutorial](Robot_Simulation.md) — generating collision-aware trajectories with cuMotion.

## Part 3: Follow Target using cuMotion RMPflow

This example shows how to use the cuMotion `RmpFlowController` to make the robot track a draggable target cube in real time, with optional obstacle avoidance.

```bash
./python.sh standalone_examples/tutorials/manipulation/tutorial_9_follow_target.py
```

```powershell
.\python.bat standalone_examples\tutorials\manipulation\tutorial_9_follow_target.py
```

To enable obstacle avoidance, pass `--with-obstacle`:

```bash
./python.sh standalone_examples/tutorials/manipulation/tutorial_9_follow_target.py --with-obstacle
```

```powershell
.\python.bat standalone_examples\tutorials\manipulation\tutorial_9_follow_target.py --with-obstacle
```

**Key concepts:**

- `load_cumotion_supported_robot("ur10")` loads the built-in cuMotion robot model for the UR10, which includes the kinematic chain and collision spheres.
- `mg.WorldBinding` connects the cuMotion world interface to the Isaac Sim stage. It uses `mg.SceneQuery` to find collision objects in the scene and registers them as obstacles.
- `RmpFlowController` is initialized with the robot model, world interface, joint space, and tool frame. It accepts an estimated robot state and a Cartesian setpoint each step, and returns a desired joint state.
- `robot_spec.spatial_state(..., as_robot_state=True)` packages a target position and orientation into an `mg.RobotState` that the controller can track.
- `world_binding.synchronize_transforms()` must be called each step to update obstacle transforms before planning.

**tutorial_9_follow_target.py — scene and controller setup**

```python
async def setup_scene_and_controller(
    with_obstacle: bool,
) -> tuple[RmpFlowController, CumotionRobot, Articulation, mg.WorldBinding, GeomPrim]:
    """Create the scene, world binding, cuMotion robot, and controller.

    Args:
        with_obstacle: Whether to add a collision obstacle between the robot and target.

    Returns:
        RMPflow controller, cuMotion robot description, robot articulation, initialized collision-world binding, and
        draggable target geometry.
    """
    assets_root_path = await get_assets_root_path_async()
    stage_utils.add_reference_to_stage(
        usd_path=assets_root_path + "/Isaac/Samples/Rigging/Manipulator/configure_manipulator/ur10e/ur/ur_gripper.usd",
        path=_ROBOT_PRIM_PATH,
    )

    GroundPlane("/World/GroundPlane")
    DomeLight("/World/DomeLight").set_intensities(1000)

    target_cube = Cube(paths=_TARGET_PATH, positions=[[0.35, 0.25, 0.3]], sizes=1.0, scales=[0.05, 0.05, 0.05])
    target_object = GeomPrim(paths=target_cube.paths)

    await omni.kit.app.get_app().next_update_async()
    set_camera_view(eye=[1.5, 1.5, 1.0], target=[0.5, 0.0, 0.2], camera_prim_path="/OmniverseKit_Persp")

    articulation = Articulation(_ROBOT_PRIM_PATH)
    await omni.kit.app.get_app().next_update_async()

    if with_obstacle:
        Cube("/World/obstacle", sizes=0.05, positions=[0.35, 0.0, 0.55], colors=(1.0, 0.0, 0.0))
        GeomPrim("/World/obstacle", apply_collision_apis=True)

    robot_pos, robot_ori = articulation.get_world_poses()
    objects = mg.SceneQuery().get_prims_in_aabb(
        search_box_origin=robot_pos.numpy()[0],
        search_box_minimum=[-10.0, -10.0, -10.0],
        search_box_maximum=[10.0, 10.0, 10.0],
        tracked_api=mg.TrackableApi.PHYSICS_COLLISION,
        exclude_prim_paths=[_ROBOT_PRIM_PATH, _TARGET_PATH],
    )

    obstacle_strategy = mg.ObstacleStrategy()
    for prim_type in (Mesh, Cone, Cylinder, Cube):
        obstacle_strategy.set_default_configuration(prim_type, mg.ObstacleConfiguration("obb", 0.05))

    world_binding = mg.WorldBinding(
        world_interface=CumotionWorldInterface(),
        obstacle_strategy=obstacle_strategy,
        tracked_prims=objects,
        tracked_collision_api=mg.TrackableApi.PHYSICS_COLLISION,
    )
    world_binding.initialize()
    world_binding.get_world_interface().update_world_to_robot_root_transforms(poses=(robot_pos, robot_ori))
    world_binding.synchronize_transforms()

    if args.xrdf_dir is not None:
        cumotion_robot = load_cumotion_robot(
            directory=args.xrdf_dir,
            urdf_filename=args.urdf,
            xrdf_filename=args.xrdf,
        )
    else:
        cumotion_robot = load_cumotion_supported_robot("ur10")
    site_space = cumotion_robot.robot_description.tool_frame_names()
    robot_spec = mg.RobotSpec(joint_space=articulation.dof_names, site_space=site_space)
    controller = RmpFlowController(
        cumotion_robot=cumotion_robot,
        cumotion_world_interface=world_binding.get_world_interface(),
        robot_spec=robot_spec,
        tool_frame=site_space[0],
    )
    controller.get_rmp_flow_config().set_param("cspace_target_rmp/metric_scalar", 1.0)
    controller.get_rmp_flow_config().set_param("collision_rmp/metric_scalar", 10000.0)

    return controller, cumotion_robot, articulation, world_binding, target_object
```

**tutorial_9_follow_target.py — per-step control loop**

```python
def run_step(
    controller: RmpFlowController,
    cumotion_robot: CumotionRobot,
    articulation: Articulation,
    world_binding: mg.WorldBinding,
    target_object: GeomPrim,
    t: float,
) -> None:
    """Advance one follow-target control step.

    Args:
        controller: RMPflow controller used to compute the next joint target.
        cumotion_robot: Robot description used to identify the controlled tool frame.
        articulation: Robot articulation that supplies current state and receives position targets.
        world_binding: Collision-world binding whose transforms are synchronized before planning.
        target_object: Draggable geometry that supplies the desired end-effector position.
        t: Current controller time in seconds.
    """
    world_binding.get_world_interface().update_world_to_robot_root_transforms(articulation.get_world_poses())
    world_binding.synchronize_transforms()

    tool_frame = cumotion_robot.robot_description.tool_frame_names()[0]
    target_positions, _ = target_object.get_world_poses()
    n = int(target_positions.shape[0])
    target_orientations = wp.array([[0.0, 0.0, 1.0, 0.0]] * n, dtype=wp.float32, device=target_positions.device)
    setpoint = controller.robot_spec.spatial_state(
        names=[tool_frame], positions=target_positions, orientations=target_orientations, as_robot_state=True
    )
    desired = controller.forward(setpoint_state=setpoint, t=t)

    if desired is not None and desired.joints.positions is not None:
        articulation.set_dof_position_targets(
            positions=desired.joints.positions,
            dof_indices=desired.joints.position_indices,
        )
```

**See also**

- [cuMotion RMPflow Tutorial](Robot_Simulation.md) — in-depth walkthrough of `RmpFlowController` configuration and tuning.
- [cuMotion World Interface Tutorial](Robot_Simulation.md) — details on `CumotionWorldInterface`, `SceneQuery`, and `WorldBinding`.
- [Scene Interaction](Robot_Simulation.md) — the underlying Motion Generation API for discovering and synchronizing obstacles from the USD scene.

## Part 4: Pick and Place

This example puts it all together by implementing a pick-and-place sequence. Two example scripts are provided: one using cuMotion RMPflow and one using PINK differential IK.

### cuMotion RMPflow

**Important**

cuMotion requires a `tool_frames` entry in the XRDF. See [Adding a Tool to the Robot Configuration](Robot_Setup.md).

```bash
./python.sh standalone_examples/tutorials/manipulation/tutorial_9_pick_place_cumotion.py \
    --xrdf-dir /path/to/robot/config
```

```powershell
.\python.bat standalone_examples\tutorials\manipulation\tutorial_9_pick_place_cumotion.py `
    --xrdf-dir "C:\path\to\robot\config"
```

**Note**

`--xrdf-dir` should point to the directory containing the robot URDF and XRDF files made in the previous tutorial. `--urdf` and `--xrdf` select the filenames within that directory and default to `robot.urdf` and `robot.xrdf`, respectively.

If no `--xrdf-dir` is provided, `load_cumotion_supported_robot("ur10")` will be used to load the built-in UR10 robot configuration.

**Key concepts:**

- `--xrdf-dir` (optional) points to the directory containing custom robot config files. `load_cumotion_robot` loads the URDF and XRDF from that directory using the filenames given by `--urdf` and `--xrdf`. If omitted, the built-in UR10 configuration is used via `load_cumotion_supported_robot("ur10")`.
- `RmpFlowController.get_rmp_flow_config().set_param(key, value)` allows tuning RMPflow parameters at runtime. For this example, `cspace_target_rmp/metric_scalar` is reduced to 1.0 to reduce the influence of the initial position error on the motion planning.
- `controller.reset(estimated_state=estimated_state, t=t)` must be called at the start of each arm motion segment to re-initialize the planner from the current robot state.

**tutorial_9_pick_place_cumotion.py — UR10ePickPlace state machine class**

```python
class UR10ePickPlace:
    """Pick-and-place controller for the UR10e + 2F-140 gripper using cuMotion RMPflow.

    Phases:
        0  Pre-grasp  — arm moves above the cube
        1  Approach   — arm descends to grasp height
        2  Grasp      — gripper closes
        3  Lift       — arm rises with the cube
        4  Transport  — arm moves above the target location
        5  Lower      — arm descends to place height
        6  Release    — gripper opens
        7  Retract    — arm lifts away

    Args:
        xrdf_dir: Directory containing a custom robot description, or None to load the supported UR10 model.
        urdf_filename: URDF filename loaded from ``xrdf_dir`` when a custom description is requested.
        xrdf_filename: XRDF filename loaded from ``xrdf_dir`` when a custom description is requested.
        cube_position: Initial world-space cube position, or None to use the tutorial's pickup location.
        target_position: World-space placement position, or None to use the tutorial's drop-off location.
        events_dt: Maximum frame count for each of the eight phases; an omitted or empty list uses the tutorial limits.
    """

    _ROBOT_PRIM_PATH = "/World/ur10e_robot"
    _CUBE_PRIM_PATH = "/World/cube"
    _EE_LINK_NAME = "right_inner_finger"
    _GRIPPER_JOINT = "finger_joint"

    _OPEN_POS: float = 0.0
    _CLOSED_POS: float = 0.5

    _ABOVE_HEIGHT: float = 0.50
    _NEAR_HEIGHT: float = 0.185
    _TOOL_OFFSET: dict[str, float] = {
        "tool0": 0.0,
        "wrist_3_link": 0.04,
    }
    _EE_THRESHOLD: float = 0.02
    _GRIPPER_THRESHOLD: float = 0.04
    _MIN_STEPS: int = 60
    _WARMUP_FRAMES: int = 120
    _PHYSICS_DT: float = 1.0 / 60.0

    _DOWN_ORI: np.ndarray = transform_utils.euler_angles_to_quaternion(np.array([0.0, np.pi, 0.0])).numpy()

    _PHASE_LABELS: tuple[str, ...] = (
        "Pre-grasp: moving above cube",
        "Approach: descending to cube",
        "Grasp: closing gripper",
        "Lift: raising arm",
        "Transport: moving to target",
        "Lower: descending to place",
        "Release: opening gripper",
        "Retract: lifting arm away",
    )

    def __init__(
        self,
        xrdf_dir: str | None = None,
        urdf_filename: str = "robot.urdf",
        xrdf_filename: str = "robot.xrdf",
        cube_position: np.ndarray | None = None,
        target_position: np.ndarray | None = None,
        events_dt: list[int] | None = None,
    ) -> None:
        self._xrdf_dir = xrdf_dir
        self._urdf_filename = urdf_filename
        self._xrdf_filename = xrdf_filename

        self.cube_position = cube_position if cube_position is not None else np.array([0.5, 0.0, 0.025])
        self.target_position = target_position if target_position is not None else np.array([0.5, 0.5, 0.05])
        self.events_dt = events_dt or [250, 150, 100, 50, 150, 100, 100, 100]

        self._event: int = 0
        self._step: int = 0
        self._t: float = 0.0
        self._warmup_remaining: int = self._WARMUP_FRAMES

        self._articulation: Articulation | None = None
        self._cube: RigidPrim | None = None
        self._ee_prim: GeomPrim | None = None
        self._finger_idx: int | None = None
        self._cumotion_robot: CumotionRobot | None = None
        self._controller: RmpFlowController | None = None
        self._world_binding: mg.WorldBinding | None = None
        self._tool_frame: str | None = None
        self._site_space: list[str] | None = None

    async def setup_scene(self) -> None:
        """Build the scene and initialize the RMPflow controller."""
        assets_root_path = await get_assets_root_path_async()
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path
            + "/Isaac/Samples/Rigging/Manipulator/configure_manipulator/ur10e/ur/ur_gripper.usd",
            path=self._ROBOT_PRIM_PATH,
        )

        GroundPlane("/World/GroundPlane")
        DomeLight("/World/DomeLight").set_intensities(1000)

        cube_obj = Cube(
            paths=self._CUBE_PRIM_PATH, positions=[self.cube_position], sizes=1.0, scales=[0.05, 0.05, 0.05]
        )
        self._cube = RigidPrim(paths=cube_obj.paths)
        GeomPrim(paths=cube_obj.paths, apply_collision_apis=True)

        await omni.kit.app.get_app().next_update_async()
        set_camera_view(eye=[1.5, 1.5, 1.0], target=[0.5, 0.0, 0.2], camera_prim_path="/OmniverseKit_Persp")

        self._articulation = Articulation(self._ROBOT_PRIM_PATH)
        await omni.kit.app.get_app().next_update_async()

        robot_pos, robot_ori = self._articulation.get_world_poses()
        objects = mg.SceneQuery().get_prims_in_aabb(
            search_box_origin=robot_pos.numpy()[0],
            search_box_minimum=[-10.0, -10.0, -10.0],
            search_box_maximum=[10.0, 10.0, 10.0],
            tracked_api=mg.TrackableApi.PHYSICS_COLLISION,
            exclude_prim_paths=[self._ROBOT_PRIM_PATH, self._CUBE_PRIM_PATH],
        )

        obstacle_strategy = mg.ObstacleStrategy()
        for prim_type in (Mesh, Cone, Cylinder):
            obstacle_strategy.set_default_configuration(prim_type, mg.ObstacleConfiguration("obb", 0.01))

        self._world_binding = mg.WorldBinding(
            world_interface=CumotionWorldInterface(),
            obstacle_strategy=obstacle_strategy,
            tracked_prims=objects,
            tracked_collision_api=mg.TrackableApi.PHYSICS_COLLISION,
        )
        self._world_binding.initialize()
        self._world_binding.get_world_interface().update_world_to_robot_root_transforms(poses=(robot_pos, robot_ori))
        self._world_binding.synchronize_transforms()

        if self._xrdf_dir is not None:
            self._cumotion_robot = load_cumotion_robot(
                directory=self._xrdf_dir,
                urdf_filename=self._urdf_filename,
                xrdf_filename=self._xrdf_filename,
            )
        else:
            self._cumotion_robot = load_cumotion_supported_robot("ur10")
        tool_frames = self._cumotion_robot.robot_description.tool_frame_names()
        if len(tool_frames) == 0:
            raise ValueError("No tool frames found in the robot description.")
        self._tool_frame = tool_frames[0]
        if self._tool_frame not in self._TOOL_OFFSET:
            raise ValueError(
                f"Tool frame '{self._tool_frame}' has no entry in _TOOL_OFFSET. "
                f"Add it: {list(self._TOOL_OFFSET.keys())}"
            )
        self._site_space = tool_frames

        self._robot_spec = mg.RobotSpec(joint_space=self._articulation.dof_names, site_space=self._site_space)
        self._controller = RmpFlowController(
            cumotion_robot=self._cumotion_robot,
            cumotion_world_interface=self._world_binding.get_world_interface(),
            robot_spec=self._robot_spec,
            tool_frame=self._tool_frame,
        )
        cfg = self._controller.get_rmp_flow_config()
        # cspace_target_rmp weights delta error from initial position
        # doesn't really matter in our case so decrease from default 50 to 1.0
        cfg.set_param("cspace_target_rmp/metric_scalar", 1.0)

    def initialize_after_play(self) -> None:
        """Resolve EE link and gripper DOF index. Call once after physics starts."""
        link_names = self._articulation.link_names
        if self._EE_LINK_NAME in link_names:
            self._ee_prim = GeomPrim(paths=self._articulation.link_paths[0][link_names.index(self._EE_LINK_NAME)])
        else:
            print(f"WARNING: '{self._EE_LINK_NAME}' not found. Available: {link_names}")

        dof_names = self._articulation.dof_names
        if self._GRIPPER_JOINT in dof_names:
            self._finger_idx = dof_names.index(self._GRIPPER_JOINT)
        else:
            print(f"WARNING: '{self._GRIPPER_JOINT}' not found. Available: {dof_names}")

        n_dofs = len(dof_names)
        init_pos = np.zeros(n_dofs)
        self._articulation.set_dof_positions(init_pos.tolist())
        self._articulation.set_dof_position_targets(init_pos.tolist())

    def _phase_ee_target(self) -> np.ndarray:
        c, p = self.cube_position, self.target_position
        offset = self._TOOL_OFFSET[self._tool_frame]
        hi = self._ABOVE_HEIGHT + offset
        lo = self._NEAR_HEIGHT + offset
        targets = {
            0: [c[0], c[1], c[2] + hi],
            1: [c[0], c[1], c[2] + lo],
            2: [c[0], c[1], c[2] + lo],
            3: [c[0], c[1], c[2] + hi],
            4: [p[0], p[1], p[2] + hi],
            5: [p[0], p[1], p[2] + lo],
            6: [p[0], p[1], p[2] + lo],
            7: [p[0], p[1], p[2] + hi],
        }
        return np.array(targets[self._event], dtype=np.float32)

    def _set_gripper(self, pos: float) -> None:
        if self._finger_idx is not None:
            self._articulation.set_dof_position_targets(
                wp.array([pos], dtype=wp.float32), dof_indices=[self._finger_idx]
            )

    def _ee_near_target(self) -> bool:
        if self._ee_prim is None:
            return False
        ee_pos = self._ee_prim.get_world_poses()[0].numpy()[0]
        return bool(np.linalg.norm(ee_pos - self._phase_ee_target()) < self._EE_THRESHOLD)

    def _gripper_at(self, target: float) -> bool:
        if self._finger_idx is None:
            return False
        pos = float(self._articulation.get_dof_positions().numpy().flatten()[self._finger_idx])
        return abs(pos - target) < self._GRIPPER_THRESHOLD

    def _phase_converged(self) -> bool:
        if self._step < self._MIN_STEPS:
            return False
        if self._event == 2:
            return self._gripper_at(self._CLOSED_POS)
        if self._event == 6:
            return self._gripper_at(self._OPEN_POS)
        return self._ee_near_target()

    def forward(self) -> bool:
        """Advance the warmup or active pick-and-place phase by one simulation frame.

        Returns:
            True when a warmup or phase command was issued, or False if the sequence was already complete.

        Raises:
            RuntimeError: If the RMPflow controller rejects a phase reset.
        """
        if self.is_done():
            return False

        if self._warmup_remaining > 0:
            n_dofs = len(self._articulation.dof_names)
            targets = np.zeros(n_dofs)
            self._articulation.set_dof_position_targets(
                wp.array(targets, dtype=wp.float32), dof_indices=list(range(n_dofs))
            )
            self._warmup_remaining -= 1
            if np.abs(self._articulation.get_dof_positions().numpy().flatten() - targets).max() < 0.1:
                self._warmup_remaining = 0
            return True

        if self._step == 0:
            print(f"  Phase {self._event}: {self._PHASE_LABELS[self._event]}")
            if self._event in (0, 3, 7):
                if not self._controller.reset(
                    estimated_state=self._robot_spec.joint_state(
                        names=self._articulation.dof_names,
                        positions=self._articulation.get_dof_positions(),
                        as_robot_state=True,
                    ),
                    t=0.0,
                ):
                    raise RuntimeError("RmpFlowController reset failed.")
                self._t = 0.0

        if self._event == 2:
            self._set_gripper(self._CLOSED_POS)
        elif self._event == 6:
            self._set_gripper(self._OPEN_POS)
        else:
            self._world_binding.get_world_interface().update_world_to_robot_root_transforms(
                self._articulation.get_world_poses()
            )
            self._world_binding.synchronize_transforms()
            desired = self._controller.forward(
                setpoint_state=self._robot_spec.spatial_state(
                    names=[self._tool_frame],
                    positions=wp.array([self._phase_ee_target().tolist()], dtype=wp.float32),
                    orientations=wp.array([self._DOWN_ORI.tolist()], dtype=wp.float32),
                    as_robot_state=True,
                ),
                t=self._t,
            )
            if desired is not None and desired.joints.positions is not None:
                self._articulation.set_dof_position_targets(
                    positions=desired.joints.positions, dof_indices=desired.joints.position_indices
                )

        self._t += self._PHYSICS_DT
        self._step += 1
        converged = self._phase_converged()
        if converged or self._step >= self.events_dt[self._event]:
            if not converged:
                print(f"  Phase {self._event} timed out after {self.events_dt[self._event]} frames")
            self._event += 1
            self._step = 0

        return True

    def is_done(self) -> bool:
        """Return whether all pick-and-place phases have completed.

        Returns:
            True once the controller has advanced beyond every configured phase, otherwise False.
        """
        return self._event >= len(self.events_dt)

    def validate_result(self) -> None:
        """Verify the completed sequence leaves the cube within 5 cm of the placement goal.

        Raises:
            RuntimeError: If the sequence is incomplete or the cube is outside the goal tolerance.
        """
        if not self.is_done():
            raise RuntimeError("Pick-and-place sequence did not complete")
        cube_position = self._cube.get_world_poses()[0].numpy()[0]
        distance = np.linalg.norm(cube_position - self.target_position)
        if not np.isfinite(distance) or distance > 0.05:
            raise RuntimeError(f"Cube placement failed: expected near {self.target_position}, got {cube_position}")

    def reset(self) -> None:
        """Reset the pick-and-place phase state."""
        self._event = 0
        self._step = 0
        self._t = 0.0
        self._warmup_remaining = self._WARMUP_FRAMES
```

**See also**

- [cuMotion Integration](Robot_Simulation.md) — overview of the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration and its components.
- [cuMotion Robot Configuration Tutorial](Robot_Simulation.md) — generating the URDF and XRDF files used by `--xrdf-dir`, including `tool_frames`.
- [cuMotion RMPflow Tutorial](Robot_Simulation.md) — full tutorial on `RmpFlowController`, including parameter tuning via `get_rmp_flow_config().set_param`.

### PINK Differential IK

This example demonstrates an alternative motion controller: **PINK differential IK**. The same pick-and-place sequence is implemented using the `PinkIKController`, which solves inverse kinematics using [PINK](https://github.com/stephane-caron/pink) and [Pinocchio](https://github.com/stack-of-tasks/pinocchio).

Run this example with:

```bash
# Load the built-in PINK robot model for the UR10.
./python.sh standalone_examples/tutorials/manipulation/tutorial_9_pick_place_pink.py

# Load a custom URDF.
./python.sh standalone_examples/tutorials/manipulation/tutorial_9_pick_place_pink.py \
    --urdf /path/to/robot.urdf
```

**Attention**

PINK and Pinocchio wheels are available on Linux x86_64 only. Use the cuMotion example on Windows.

**Key concepts:**

- `load_pink_supported_robot("ur10")` loads the built-in PINK robot model for the UR10, backed by a Pinocchio model. Alternatively, a custom URDF can be loaded using `load_pink_robot` by passing in `--urdf <path_to_urdf>`.
- `PinkIKController` accepts a tool frame name, position and orientation costs, a posture cost, and a QP solver (`"osqp"`). It integrates Cartesian velocity commands into joint positions each step.
- `_init_pink_q0` sets `pink_robot.q0` to the elbow-up configuration. PINK’s PostureTask regularizes the IK solution toward this reference, steering the solver away from elbow-down or degenerate configurations.

**tutorial_9_pick_place_pink.py — UR10ePickPlace state machine class**

```python
class UR10ePickPlace:
    """Pick-and-place controller for the UR10e + 2F-140 gripper using PINK differential IK.

    Phases:
        0  Pre-grasp  — arm moves above the cube
        1  Approach   — arm descends to grasp height
        2  Grasp      — gripper closes
        3  Lift       — arm rises with the cube
        4  Transport  — arm moves above the target location
        5  Lower      — arm descends to place height
        6  Release    — gripper opens
        7  Retract    — arm lifts away

    Args:
        urdf_path: Path to the robot description to load, or None to load the supported UR10 model. Tool and
            end-effector frame names follow the module's CLI ``--urdf`` selection made at import time, so
            programmatic callers should keep the two selections consistent.
        cube_position: Initial world-space cube position, or None to use the tutorial's pickup location.
        target_position: World-space placement position, or None to use the tutorial's drop-off location.
        events_dt: Maximum frame count for each of the eight phases; an omitted or empty list uses the tutorial limits.
    """

    _ROBOT_PRIM_PATH = "/World/ur10e_robot"
    _CUBE_PRIM_PATH = "/World/cube"
    _EE_LINK_NAME = "tool0" if args.urdf is None else "wrist_3_link"
    _GRIPPER_JOINT = "finger_joint"
    _TOOL_FRAME = "tool0" if args.urdf is None else "wrist_3_link"

    _OPEN_POS: float = 0.0
    _CLOSED_POS: float = 0.5

    _ABOVE_HEIGHT: float = 0.30
    _NEAR_HEIGHT: float = 0.185
    _TOOL_OFFSET: dict[str, float] = {
        "tool0": 0.0,
        "wrist_3_link": 0.035,
    }
    _EE_THRESHOLD: float = 0.05
    _GRIPPER_THRESHOLD: float = 0.05
    _MIN_STEPS: int = 30
    _WARMUP_FRAMES: int = 120
    _PHYSICS_DT: float = 1.0 / 60.0

    _POSITION_COST: float = 0.5
    _ORIENTATION_COST: float = 1.0
    _POSTURE_COST: float = 1e-3

    _ELBOW_UP_ARM: np.ndarray = np.array([-np.pi, -np.pi / 2, -np.pi / 2, -np.pi / 2, np.pi / 2, 0.0])
    _DOWN_ORI: np.ndarray = np.array([0.0, 0.0, 1.0, 0.0])

    _PHASE_LABELS: tuple[str, ...] = (
        "Pre-grasp: moving above cube",
        "Approach: descending to cube",
        "Grasp: closing gripper",
        "Lift: raising arm",
        "Transport: moving to target",
        "Lower: descending to place",
        "Release: opening gripper",
        "Retract: lifting arm away",
    )

    def __init__(
        self,
        urdf_path: str | None = None,
        cube_position: np.ndarray | None = None,
        target_position: np.ndarray | None = None,
        events_dt: list[int] | None = None,
    ) -> None:
        self._urdf_path = urdf_path
        self.cube_position = cube_position if cube_position is not None else np.array([0.5, 0.0, 0.025])
        self.target_position = target_position if target_position is not None else np.array([0.5, 0.5, 0.05])
        self.events_dt = events_dt or [80, 80, 20, 40, 130, 40, 20, 40]

        self._event: int = 0
        self._step: int = 0
        self._t: float = 0.0
        self._warmup_remaining: int = self._WARMUP_FRAMES

        self._articulation: Articulation | None = None
        self._cube: RigidPrim | None = None
        self._ee_prim: GeomPrim | None = None
        self._finger_idx: int | None = None
        self._pink_robot: PinkRobot | None = None
        self._controller: PinkIKController | None = None
        self._tool_frame: str | None = None

    async def setup_scene(self) -> None:
        """Build the scene and initialize the PINK IK controller."""
        assets_root_path = await get_assets_root_path_async()
        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path
            + "/Isaac/Samples/Rigging/Manipulator/configure_manipulator/ur10e/ur/ur_gripper.usd",
            path=self._ROBOT_PRIM_PATH,
        )

        GroundPlane("/World/GroundPlane")
        DomeLight("/World/DomeLight").set_intensities(1000)

        cube_obj = Cube(
            paths=self._CUBE_PRIM_PATH, positions=[self.cube_position], sizes=1.0, scales=[0.05, 0.05, 0.05]
        )
        self._cube = RigidPrim(paths=cube_obj.paths)
        GeomPrim(paths=cube_obj.paths, apply_collision_apis=True)

        await omni.kit.app.get_app().next_update_async()
        set_camera_view(eye=[1.5, 1.5, 1.0], target=[0.5, 0.0, 0.2], camera_prim_path="/OmniverseKit_Persp")

        self._articulation = Articulation(self._ROBOT_PRIM_PATH)
        await omni.kit.app.get_app().next_update_async()

        n_dofs = len(self._articulation.dof_names)
        self._articulation.set_default_state(
            dof_positions=np.concatenate([self._ELBOW_UP_ARM, np.zeros(max(0, n_dofs - 6))])
        )

        if self._urdf_path is not None:
            self._pink_robot = load_pink_robot(urdf_path=self._urdf_path)
        else:
            self._pink_robot = load_pink_supported_robot("ur10")
        if self._TOOL_FRAME not in self._TOOL_OFFSET:
            raise ValueError(
                f"Tool frame '{self._TOOL_FRAME}' has no entry in _TOOL_OFFSET. "
                f"Add it: {list(self._TOOL_OFFSET.keys())}"
            )
        self._init_pink_q0()

        self._robot_spec = mg.RobotSpec(joint_space=self._articulation.dof_names, site_space=[self._TOOL_FRAME])
        self._controller = PinkIKController(
            pink_robot=self._pink_robot,
            robot_spec=self._robot_spec,
            tool_frame=self._TOOL_FRAME,
            position_cost=self._POSITION_COST,
            orientation_cost=self._ORIENTATION_COST,
            posture_cost=self._POSTURE_COST,
            solver="osqp",
            dt=self._PHYSICS_DT,
        )

        # Increase arm drive damping for this tutorial's UR10e asset to reduce descent oscillation.
        arm_indices = self._articulation.get_dof_indices(self._pink_robot.controlled_joint_names)
        stiffnesses, _ = self._articulation.get_dof_gains(dof_indices=arm_indices)
        self._articulation.set_dof_gains(
            dampings=stiffnesses.numpy() / 30.0,
            dof_indices=arm_indices,
        )

    def initialize_after_play(self) -> None:
        """Resolve EE link and gripper DOF index. Call once after physics starts."""
        link_names = self._articulation.link_names
        if self._EE_LINK_NAME in link_names:
            self._ee_prim = GeomPrim(paths=self._articulation.link_paths[0][link_names.index(self._EE_LINK_NAME)])
        else:
            print(f"WARNING: '{self._EE_LINK_NAME}' not found. Available: {link_names}")

        dof_names = self._articulation.dof_names
        if self._GRIPPER_JOINT in dof_names:
            self._finger_idx = dof_names.index(self._GRIPPER_JOINT)
        else:
            print(f"WARNING: '{self._GRIPPER_JOINT}' not found. Available: {dof_names}")

        self._articulation.reset_to_default_state()

    def _init_pink_q0(self) -> None:
        """Set pink_robot.q0 to elbow-up for PostureTask regularization."""
        import pinocchio as pin

        elbow_up_map = {
            "shoulder_pan_joint": -np.pi / 2,
            "shoulder_lift_joint": -np.pi / 2,
            "elbow_joint": -np.pi / 2,
            "wrist_1_joint": -np.pi / 2,
            "wrist_2_joint": np.pi / 2,
            "wrist_3_joint": 0.0,
        }
        q0 = pin.neutral(self._pink_robot.model)
        for name, angle in elbow_up_map.items():
            if self._pink_robot.model.existJointName(name):
                jid = self._pink_robot.model.getJointId(name)
                q0[self._pink_robot.model.joints[jid].idx_q] = angle
        self._pink_robot.q0 = q0

    def _phase_ee_target(self) -> np.ndarray:
        c, p = self.cube_position, self.target_position
        offset = self._TOOL_OFFSET[self._TOOL_FRAME]
        hi = self._ABOVE_HEIGHT + offset
        lo = self._NEAR_HEIGHT + offset
        targets = {
            0: [c[0], c[1], c[2] + hi],
            1: [c[0], c[1], c[2] + lo],
            2: [c[0], c[1], c[2] + lo],
            3: [c[0], c[1], c[2] + hi],
            4: [p[0], p[1], p[2] + hi],
            5: [p[0], p[1], p[2] + lo],
            6: [p[0], p[1], p[2] + lo],
            7: [p[0], p[1], p[2] + hi],
        }
        return np.array(targets[self._event], dtype=np.float32)

    def _set_gripper(self, pos: float) -> None:
        if self._finger_idx is not None:
            self._articulation.set_dof_position_targets(
                wp.array([pos], dtype=wp.float32), dof_indices=[self._finger_idx]
            )

    def _ee_near_target(self) -> bool:
        if self._ee_prim is None:
            return False
        ee_pos = self._ee_prim.get_world_poses()[0].numpy()[0]
        return bool(np.linalg.norm(ee_pos - self._phase_ee_target()) < self._EE_THRESHOLD)

    def _gripper_at(self, target: float) -> bool:
        if self._finger_idx is None:
            return False
        pos = float(self._articulation.get_dof_positions().numpy().flatten()[self._finger_idx])
        return abs(pos - target) < self._GRIPPER_THRESHOLD

    def _phase_converged(self) -> bool:
        if self._step < self._MIN_STEPS:
            return False
        if self._event == 2:
            return self._gripper_at(self._CLOSED_POS)
        if self._event == 6:
            return self._gripper_at(self._OPEN_POS)
        return self._ee_near_target()

    def forward(self) -> bool:
        """Advance the warmup or active pick-and-place phase by one simulation frame.

        Returns:
            True when a warmup or phase command was issued, or False if the sequence was already complete.

        Raises:
            RuntimeError: If the PINK IK controller rejects a phase reset.
        """
        if self.is_done():
            return False

        if self._warmup_remaining > 0:
            n_dofs = len(self._articulation.dof_names)
            targets = np.concatenate([self._ELBOW_UP_ARM, np.zeros(max(0, n_dofs - 6))])
            self._articulation.set_dof_position_targets(
                wp.array(targets, dtype=wp.float32), dof_indices=list(range(n_dofs))
            )
            self._warmup_remaining -= 1
            if np.abs(self._articulation.get_dof_positions().numpy().flatten()[:6] - self._ELBOW_UP_ARM).max() < 0.1:
                self._warmup_remaining = 0
            return True

        if self._step == 0:
            print(f"  Phase {self._event}: {self._PHASE_LABELS[self._event]}")
            if self._event in (0, 3, 7):
                if not self._controller.reset(
                    estimated_state=self._robot_spec.joint_state(
                        names=self._articulation.dof_names,
                        positions=self._articulation.get_dof_positions(),
                        as_robot_state=True,
                    ),
                    t=0.0,
                ):
                    raise RuntimeError("PinkIKController reset failed.")
                self._t = 0.0

        if self._event == 2:
            self._set_gripper(self._CLOSED_POS)
        elif self._event == 6:
            self._set_gripper(self._OPEN_POS)
        else:
            desired = self._controller.forward(
                estimated_state=self._robot_spec.joint_state(
                    names=self._articulation.dof_names,
                    positions=self._articulation.get_dof_positions(),
                    as_robot_state=True,
                ),
                setpoint_state=self._robot_spec.spatial_state(
                    positions=wp.array([self._phase_ee_target().tolist()], dtype=wp.float32),
                    orientations=wp.array([self._DOWN_ORI.tolist()], dtype=wp.float32),
                    as_robot_state=True,
                ),
                t=self._t,
            )
            if desired is not None and desired.joints.positions is not None:
                self._articulation.set_dof_position_targets(
                    positions=desired.joints.positions, dof_indices=desired.joints.position_indices
                )

        self._t += self._PHYSICS_DT
        self._step += 1
        converged = self._phase_converged()
        if converged or self._step >= self.events_dt[self._event]:
            if not converged:
                print(f"  Phase {self._event} timed out after {self.events_dt[self._event]} frames")
            self._event += 1
            self._step = 0

        return True

    def is_done(self) -> bool:
        """Return whether all pick-and-place phases have completed.

        Returns:
            True once the controller has advanced beyond every configured phase, otherwise False.
        """
        return self._event >= len(self.events_dt)

    def validate_result(self) -> None:
        """Verify the completed sequence leaves the cube within 5 cm of the placement goal.

        Raises:
            RuntimeError: If the sequence is incomplete or the cube is outside the goal tolerance.
        """
        if not self.is_done():
            raise RuntimeError("Pick-and-place sequence did not complete")
        cube_position = self._cube.get_world_poses()[0].numpy()[0]
        distance = np.linalg.norm(cube_position - self.target_position)
        if not np.isfinite(distance) or distance > 0.05:
            raise RuntimeError(f"Cube placement failed: expected near {self.target_position}, got {cube_position}")

    def reset(self) -> None:
        """Reset the pick-and-place phase state."""
        self._event = 0
        self._step = 0
        self._t = 0.0
        self._warmup_remaining = self._WARMUP_FRAMES
```

**See also**

- [PINK Integration](Robot_Simulation.md) — overview of the PINK integration and its weighted multi-task IK approach.
- [PINK IK Controller Tutorial](Robot_Simulation.md) — in-depth walkthrough of `PinkIKController`, task weights, posture regularization, and QP solver selection.
- [PINK Robot Configuration Tutorial](Robot_Simulation.md) — loading PINK robot models with `load_pink_supported_robot()` and `load_pink_robot()`.

## Summary

In this tutorial, you learned how to:

- Control the 2F-140 gripper using the Articulation API and `set_dof_position_targets`.
- Plan and execute joint-space trajectories using `mg.Path` and `mg.TrajectoryFollower`.
- Use the cuMotion `RmpFlowController` to track a Cartesian target in real time with obstacle avoidance.
- Implement an 8-phase pick-and-place sequence with cuMotion RMPflow.
- Implement the same sequence with PINK differential IK as an alternative CPU-based solver.

## Next Steps

The 8-phase `UR10ePickPlace` class above keeps its state in an inline phase counter, which is fine for a linear pipeline, but it doesn’t react when the cube is moved mid-grasp or the held cube is dropped. For reactive recovery, branching guards, and cleaner separation between motion control and task logic, see [State Machines for Robot Behavior](Robot_Simulation.md): a plain if/else baseline plus three structured patterns (hand-rolled phase machine, `py_trees` behavior tree, `transitions` FSM) on the same Franka and UR10 hardware.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/rig_closed_loop_structures | Tutorial 10: Rig Closed-Loop Structures -->

# Tutorial 10: Rig Closed-Loop Structures

Tutorial

Some models are challenging to represent. Robots and grippers still have unique features and structures that are uncommon. In this document you learn some techniques to model these unique features and learn a general approach for managing these unique configurations.

## Learning Objectives

In this tutorial, you will:

- Use USD Layers to edit and test assets
- Add materials and adjust joints post CAD import
- Break a closed loop articulation chain
- Add joint drives, including mimic joints
- Adjust collision shapes
- Test grippers by building a test setup

*30 Minutes Tutorial*

Start with a [Robotiq 2F-85 Parallel Gripper](https://robotiq.com/products/2f85-140-adaptive-robot-gripper) STP file imported into an [Onshape document](https://cad.onshape.com/documents/02712153b53a69118b4e5c99/w/e4160a7cfa8bb14f2585a92f/e/6d63d85251b40eee71da6b56) and with joints modeled. This tutorial does not directly cover tuning the joints. Instead, tuned parameters are provided when configuring the asset. To learn more about gains tuning see [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md) and [Gain Tuner Extension](Robot_Setup.md).

## Getting Started

**Prerequisite**

- Complete the [Isaac Sim Basics](Quick_Tutorials.md) series to learn the basic core concepts of how to navigate inside NVIDIA Isaac Sim.
- Complete the [Assemble a Simple Robot](Robot_Setup.md) and [Adding Sensors and Cameras](Robot_Setup.md) tutorials to learn the concepts of rigid body API, collision API, joints, drives, and articulations.
- Optionally, read [Onshape importer](https://docs.omniverse.nvidia.com/extensions/latest/ext_onshape.html) if you want to understand how the source asset was originally imported and rigged.

**Note**

The starting asset is located at `Samples/Rigging/Gripper/Robotiq 2F-85/Robotiq_2F_85_edit.usdc`. Open this file to begin the tutorial.

## Rigging the Robot

### Using Layers to Edit and Test an Asset

The starting asset contains the full robot structure with correct joint orientations and limits, but no physics drives or constraints applied. You must complete a few additional steps to make the asset fully functional.

Instead of editing the base asset directly, use **layers**. Layers allow building a scene on top of a root asset and saving changes without modifying the underlying file. For example, you can add a ground plane and objects used to test the gripper, save the testing setup in layers, while keeping the original gripper asset free of any extraneous items used for testing.

1. Open `Robotiq_2F_85_edit.usdc` from the `Samples/Rigging/Gripper/Robotiq 2F-85` folder. This file already references `Robotiq_2F_85_base.usdc` as a sublayer, establishing the layer structure you need.

The *Authoring layer* is where changes are saved. To switch between layers, double-click on the choice. Ensure `Robotiq_2F_85_edit.usdc` is the active authoring layer before making any edits.

If changes are made in the wrong authoring layer, you can drag the prims with the delta between layers to merge them into the receiving layer.

This is how the joints were named for this asset:

**Note**

If you re-import this asset from Onshape in the future, combine parts that make rigid bodies on Group Mates before importing to simplify the rigid bodies on stage (also useful for renaming the fingers to `left_finger_...` and `right_finger_...`).

## Adjusting Joints Post Import

Joint orientations, limits, and initial pose are pre-configured in `Robotiq_2F_85_base.usdc`. The robot root `/Robotiq_2F_85` already has a `90°` rotation around the Y axis applied. Positive rotation on `finger_joint` closes the gripper. No manual offset corrections are required.

Add fingertip physics material to increase the friction contact:

1. Open the Menu **Create** > **Physics** > **Physics Material**.
2. Select **Rigid Body Material**.
3. Rename the material to `fingertip_material`.
4. Set both friction coefficients to 0.8 (default rubber) and **Friction Combine Mode** `max`.
5. Select `right_inner_finger` and `left_inner_finger`. In the **Property** tab, in **Materials on selected models** pick the created material.

**Note**

you may need to de-select instanceable for the two xforms in `right/left_inner_finger`, and set the physics materials on the mesh `Defeatured_2F_85_PAD_OPEN_fingertipsstep` directly.

## Breaking the Articulation Loop

If you try to simulate this asset now, you’ll get two big warnings on the screen:

For more information, see [Physics Simulation Fundamentals](Physics.md). Articulations must be kinematic trees, but there is no need to delete any joints. To eliminate those warnings, you must choose one joint to exclude from the Articulation and have it be treated as a maximal coordinate joint. Because maximal coordinate joints are treated with a lower priority by the solver, it is the joint that accumulates the most error in simulation.

In terms of simulation efficiency, the best choice of joint to exclude from articulation is the one that minimizes the length of articulations. However, you must also consider utility. The best joint to remove is the one that interferes the least with the robot functionality. In an ideal scenario, the joint to exclude from articulation only serves as a spatial constraint. Identify a joint with no limits, no resistance, and no drive. If there are no joints that meet this criterion, transfer these attributes to the adjacent joints before removing it from articulation.

In the case of this gripper, the best options to remove from the articulation are the joints that connect the inner shafts to the gripper body (the `inner_knuckle_joint`, highlighted in orange in the image).

1. To remove the joints from the articulation, select the `left_inner_knuckle_joint` and `right_inner_knuckle_joint` prims.
2. In the Joint section under physics, select **Exclude From Articulation**.

**Note**

The fully completed asset is located in the `Samples/Rigging/Gripper/Robotiq 2F-85_complete` folder.

## Preparing For Tests

Because the gripper is not connected to anything to move it and test its physical properties, add a structure to later help us test the stability of the gripper:

1. Create two Xforms and add the Rigid Body API to them.

2. Add a fixed joint from world to the first Xform.

3. Add a Prismatic Joint from the first Xform to the second Xform.

4. Add a second prismatic joint from the second Xform to `/Robotiq_2F_85/base_link`.

5. Add a drive to the prismatic joints so that you can lift and move forward with a position command.

6. In the drives set the following:

   - In the Advanced properties for the joint, set a maximum joint velocity of 5.0.
   
   - Set the joint limits to [0, 1].
   
   - In the joint drive, set the following:
   
     - Damping: 10000.0
     - Stiffness: 10000.0

Make sure to move all joints that were just created outside of the *Robotiq_2F_85* prim.

To assist in checking the grip:

1. Create a Cylinder and scale it to `[0.05, 0.05, 0.2]`.
2. Place the cylinder at `X=0.12`.
3. Set the cylinder collider to `Convex Hull`.
4. Create a ground plane and move it to `Z=-0.1`.

To assist in creating these prims, use the following script. You can run them by opening a Script Editor (**Window > Script Editor**) and pasting the code below.

```python
import omni.usd
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()

# Create Xform nodes
xform = UsdGeom.Xform.Define(stage, "/World/Xform")
xform_1 = UsdGeom.Xform.Define(stage, "/World/Xform_1")

# Add Physics Rigid Body API to Xform nodes
for node in [xform, xform_1]:
    UsdPhysics.RigidBodyAPI.Apply(node.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(node.GetPrim())
    mass_api.CreateMassAttr(0.1)

# Create Fixed Joint from Xform to Xform_1
fixed_joint = UsdPhysics.FixedJoint.Define(stage, xform.GetPath().AppendChild("fixed_joint"))
fixed_joint.CreateBody1Rel().SetTargets([str(xform.GetPath())])

# Create Prismatic Joints
prismatic_joint_1 = UsdPhysics.PrismaticJoint.Define(stage, "/World/Joint_Z")
prismatic_joint_1.CreateAxisAttr("Z")
prismatic_joint_1.CreateLowerLimitAttr(0.0)
prismatic_joint_1.CreateUpperLimitAttr(1.0)
prismatic_joint_1.CreateBody0Rel().SetTargets([str(xform.GetPath())])
prismatic_joint_1.CreateBody1Rel().SetTargets([str(xform_1.GetPath())])

prismatic_joint_2 = UsdPhysics.PrismaticJoint.Define(stage, "/World/Joint_X")
prismatic_joint_2.CreateAxisAttr("X")
prismatic_joint_2.CreateLowerLimitAttr(0.0)
prismatic_joint_2.CreateUpperLimitAttr(1.0)
prismatic_joint_2.CreateBody0Rel().SetTargets([str(xform_1.GetPath())])
prismatic_joint_2.CreateBody1Rel().SetTargets(
    ["/Robotiq_2F_85/base_link"]
)  # update this to match your robot's base_link prim path
prismatic_joint_2.CreateLocalRot0Attr().Set(Gf.Quatf(1.0))
prismatic_joint_2.CreateLocalRot1Attr().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 1, 0), -90).GetQuat()))

# Add Prismatic Joint Drive with damping and stiffness
for joint in [prismatic_joint_1, prismatic_joint_2]:
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateDampingAttr(8000)
    drive.CreateStiffnessAttr(10000)
    px_joint = PhysxSchema.PhysxJointAPI.Get(stage, str(joint.GetPath()))
    px_joint.CreateMaxJointVelocityAttr().Set(0.5)

# Add Ground Plane
PhysicsSchemaTools.addGroundPlane(stage, "/World/groundPlane", "Z", 100, Gf.Vec3f(0, 0, -0.1), Gf.Vec3f(1.0))

# Create cylinder mesh.
# Use an explicit world-space path and disable prepend_default_prim so the cylinder is NOT
# created under the stage default prim (/Robotiq_2F_85). Nesting it under the robot would make
# its translate inherit the root's 90-degree Y rotation (placing it off to the side instead of
# between the fingertips) and would inject a free rigid body into the articulation hierarchy.
result, path = omni.kit.commands.execute(
    "CreateMeshPrimCommand", prim_type="Cylinder", prim_path="/World/Cylinder", prepend_default_prim=False
)
# Get the prim
cylinder_prim = stage.GetPrimAtPath(path)
cylinder_prim.GetAttribute("xformOp:scale").Set(
    (0.05, 0.05, 0.2)
)  # if your gripper is oriented differently, you may need to update the position and orientation of this cylinder or gripper accordingly to align them.  You can also do this post-creation.
cylinder_prim.GetAttribute("xformOp:translate").Set((0.12, 0, 0))

# Add Rigid Body and Mass API to cylinder
cylinder_body = UsdPhysics.RigidBodyAPI.Apply(cylinder_prim)
UsdPhysics.CollisionAPI.Apply(cylinder_prim)
mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(cylinder_prim)
mesh_collision.CreateApproximationAttr().Set("convexHull")
massAPI = UsdPhysics.MassAPI.Apply(cylinder_body.GetPrim())
massAPI.CreateMassAttr(0.20)

# Create a Physics Scene
scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/physicsScene"))
physxSceneAPI = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
# This is a Small test scene, no need for GPU Dynamics
physxSceneAPI.CreateEnableGPUDynamicsAttr(False)
```

1. Set the target position for Joint X to 1 in the property panel, by going to the Joint Drive section and setting the target position to 1.
2. Set the target position for Joint Z to 1 in the property panel, by going to the Joint Drive section and setting the target position to 1.
3. Verify that you see the fingers ragdoll on the screen. It’s still necessary to Tune the Joint Drives for the fingers.

You can see in the video below that the gripper will move forward and lift up.

Until this point, if you start the simulation, you will see the fingers rotate freely, and also you will notice collision clipping between the fingers. This is because the fingers do not have drivers that tell them how to move, and because the finger components are connected with joints, there is a natural collision filter between them. This is normal and expected, and you fix it in the next sections.

## Adding Joint Drives

Add the Joint Drive API to all joints:

1. Select all joints on the gripper, then, in the Properties panel, **Add** > **Physics** > **Angular Drive** (or **Linear Drive** for prismatic joints).

   - In this gripper, the primary drive joint is `finger_joint`. Keep its limits at `[0, 75]` degrees.
   - `right_outer_knuckle_joint` is coupled through a mimic joint in the next section, not through its own drive.

2. Select all the joints on the gripper, then, in the Properties panel, **Add** > **Physics** > **Joint State Angular** (or **Joint State Linear** for prismatic joints).

3. Model this gripper as a force-driven grasp. For that, position control must be disabled. Select `finger_joint`, then set **Stiffness** to `0.17` and **Damping** to `0.0002`.

4. To control how much pressure is applied when the grippers close, set the `finger_joint` **Max Force** to `16.5` (Nm).

   - These grippers also have a maximum speed at which they can operate. Converting from the data sheet to angular speed at the fingertips, the angular limit speed is 130 degrees per second.

5. In the joint section, under the **Advanced** tab, set the **Maximum Joint Velocity** to `130.0` (deg/s) on `finger_joint` and `right_outer_knuckle_joint`.

For a two-finger grasp, estimate the required normal force at each fingertip as `F = m × g / (2 × μ)`. With a `5 kg` payload and `μ = 0.8`, each fingertip must apply at least `5 × 9.81 / (2 × 0.8) ≈ 31 N`. Use `30–45 N` as the target range to account for lower effective friction and motion.

Convert the fingertip force to drive torque through the linkage Jacobian, `τ = JᵀF`. For this gripper near its closed position, the target force range requires approximately `12.75 Nm` at `finger_joint`. Set **Max Force** to `16.5 Nm` to provide approximately `30%` torque margin.

The angular drive applies `τ = Kp × position_error` before the maximum-force limit. The joint travels `75` degrees, so choose `Kp = 12.75 Nm / 75 degrees = 0.17 Nm/degree`. Enter `0.17` as the USD stiffness. This is equivalent to approximately `9.74 Nm/rad` in PhysX units. The `0.0002` damping value suppresses oscillation without materially reducing the closing effort.

Summarizing the `finger_joint` drive values (USD units):

- Maximum Joint Velocity: `130`
- Max Force (Torque): `16.5` (Nm)
- Damping: `0.0002`
- Stiffness: `0.17`

When trying to control the fingers now, notice that they instantly bulge inwards instead of moving in parallel. The system still needs stability to maintain the parallel motion when closing without resistance.

The Robotiq hand has a spring mechanism at the outer knuckle to keep the fingers parallel until an object is grasped.

1. Set the stiffness of `[left, right]_inner_finger_joint` to `0.0002`, damping to `0.00001`, max force to `0.5` (Nm), and **Target Position** to `45` degrees to achieve this behavior.

## Adding Mimic Joint

This gripper is controlled with a single input command that moves both fingers concurrently. On the right side, `right_outer_knuckle_joint` follows `finger_joint` through a mimic joint instead of its own drive.

1. Select `right_outer_knuckle_joint`.

2. If the joint contains a joint drive, in the **Properties** panel, click **Remove Component** on the Joint Drive to remove it from this joint entirely. The mimic joint will supply the drive; having a drive API alongside the mimic negatively impacts the outcome.

3. On the Properties Panel, click on **Add** > **Physics** > **Mimic Joint**.

   **Note**

   Because this is a single degree of freedom revolute joint, the schema axis is not relevant. The UI will show rotX as the default axis, despite the joint being defined in the Z axis.

4. In the Mimic settings, set gearing to `-1.0` to make it act in the opposite direction of the reference joint.

5. Set the reference Joint to `finger_joint`.

6. Because the closed loop is still partially constrained, configure a **compliant** mimic on `right_outer_knuckle_joint` with **Natural Frequency** `5000` and **Damping Ratio** `0.01`.

   All drive features are copied over from the reference joint, and having an authored joint drive would negatively impact the drive outcome. Compliant mimic parameters use **Natural Frequency** and **Damping Ratio**. Do not copy joint-drive stiffness or damping into those fields.

   **Note**

   The Rotation Axis for the mimic joint only makes a difference if the joint where mimic is applied contains multiple degrees of freedom (for example, a spherical joint). For prismatic and revolute joints any selection will work just the same. It is still recommended to maintain it aligned with the DOF axis.

7. Run the simulation again.

**Note**

The shipped asset at `Isaac/Robots_Multiphysics/Robotiq/2F-85/Robotiq_2F_85.usda` stores two physics variants under **Physics**:

- **Physx_Loop** — the workflow in this tutorial. The kinematic loop is opened by excluding `[left, right]_inner_knuckle_joint` from the articulation and using a compliant mimic on `right_outer_knuckle_joint`.
- **Physx_Mimic** — the topology used in the Omni Physics [Joint Parameter Tuning Example: 2F-85](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/gripper_tuning_example.html). The loop is removed by fixing the outer-finger joints, and five hard mimic joints follow a single drive on `finger_joint`.

For gain derivation from robot specifications, use the Omni Physics guide and [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md). For loop breaking and layered authoring, continue with this tutorial and the **Physx_Loop** variant values above.

The fully completed asset is located in the `Samples/Rigging/Gripper/Robotiq 2F-85_complete` folder. For gain derivation from robot specifications, see [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md).

## Collision Meshes

The default setting for collision meshes at import is *Convex Hull*. This is a good balance between performance and accuracy. However, for grippers, you often want the fingertips to have a collision mesh that closely follows the contour of the fingertip geometry, so that there won’t be any gaps between the fingertips and the objects being grasped.

To visualize the collision meshes:

1. Find the eye icon on top of the viewport, and click **Show By Type** > **Physics** > **Colliders** > **All**.
2. Verify that outlines show up surrounding any objects that have collision meshes.
3. Optionally, to change any collision meshes, select the part of the object associated with that mesh by clicking on it in the viewport, and then in the Physics section of the Property panel, change the Collider Approximation type to *Convex Decomposition*, or any other type that’s appropriate for your use case.
4. If you don’t see a Physics or Collider section, then you might need to go down or up the stage tree from the selected item.
5. The collision API can be applied to a nested child Xform, or the parent of the selected object.

### Self-Collision

During your tests you may notice that the fingers are not colliding against each other. Self-collision is disabled by default. To enable it:

1. Select `/Robotiq_2F_85`.
2. Check **Self-Collision Enabled** in the Articulation Root Options.

**Note**

For more details on how to tune the articulation, refer to [Joint Parameter Tuning Example: 2F-85](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/gripper_tuning_example.html).

## Saving Results

After you are satisfied with the configuration, save the authoring layer:

1. Open the **Layer** tab.
2. Ensure `Robotiq_2F_85_edit.usdc` is the active authoring layer.
3. Click the **Save Layer** button on `Robotiq_2F_85_edit.usdc`.

**Note**

The fully completed asset is located in the `Samples/Rigging/Gripper/Robotiq 2F-85_complete` folder.

## Test the Gripper

Now we can test the gripping by lifting the gripper and moving it forward, while closing the gripper to grasp the cylinder.

1. **Set the target position for**

   - Joint X to 0.1 in the property panel, by going to the Joint Drive section and setting the target position to 0.1.
   - Joint Z to 0.1 in the property panel, by going to the Joint Drive section and setting the target position to 0.1.
   - Finger joints to `+40` degrees in the property panel, by going to the Joint Drive section and setting the target position to `40`.

You can see in the video below that the gripper will move forward and lift up.

**Note**

The fully completed asset is located in the `Samples/Rigging/Gripper/Robotiq 2F-85_complete` folder.

## Gripper not picking up objects

- You can increase the friction parameters on both the fingers and object. See [Adding Contact and Friction Parameters](Robot_Setup.md) for instructions.
- Use the Physics Authoring Toolbar (Tools > Physics Toolbar), especially the [Mass Distribution Tool](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/ux/source/omni.physx.supportui/docs/dev_guide/authoring_tools.html#mass-distribution-manipulator) to make sure the weight of the object and weight of the arms are reasonable.
- The gripper is not following your commands accurately, consider increase the stiffness and damping gains in the controller.

## Summary

In this tutorial, you worked from a pre-built gripper base asset, applied physics drives and a mimic joint to control parallel finger motion, broke a closed articulation loop using exclude-from-articulation, and configured effort drives with correct gain values. You conducted validation and troubleshooting to address simulation behavior issues, and optimized performance. Additionally, you utilized layered editing to prepare a ready-to-use asset while retaining a test environment for validating gripper functionality.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/tutorial_rig_legged_robot | Tutorial 13: Rigging a Legged Robot for a Locomotion Policy -->

# Tutorial 13: Rigging a Legged Robot for a Locomotion Policy

Tutorial

This tutorial explains how to rig a legged robot to match the configuration specified by a locomotion policy. The [Isaac Sim policy example framework](Robot_Simulation.md) already handles robot rigging at runtime for inference in Isaac Sim, so this tutorial is only relevant when you want to run the robot policy from an external process, such as ROS.

## Learning Objectives

In this tutorial, you will walk through the process of rigging an H1 humanoid robot to match the configuration specified by the H1 flat terrain locomotion policy.

1. Setting the initial robot position
2. Setting the joint configuration
3. Verifying the joint configuration

**Note**

Find the H1 flat terrain policy environment definition at `Isaac/Samples/Policies/H1_Policies/h1_env.yaml` under your [configured asset root](Installation.md).

## Setting the Initial Robot Position

The initial joint position of the robot is specified under the `robot:init_state:joint_pos` section of the environment definition file. The joint names are specified using the `.*` wildcard.

```yaml
robot:
  init_state:
    joint_pos:
      .*_hip_yaw: 0.0
      .*_hip_roll: 0.0
      .*_hip_pitch: -0.28
      .*_knee: 0.79
      .*_ankle: -0.52
      torso: 0.0
      .*_shoulder_pitch: 0.28
      .*_shoulder_roll: 0.0
      .*_shoulder_yaw: 0.0
      .*_elbow: 0.52
    joint_vel:
      .*: 0.0
```

**Note**

The joint positions are specified in radians, whereas USD joint positions are specified in degrees.

To store the initial state of the robot:

1. Open the `h1.usda` file from the Content Browser at `Isaac Sim/Robots_Multiphysics/Unitree/H1`.
2. In the upper-right corner of the stage, select the `funnel` icon and click `Physics Joints` to filter the joint list.
3. Left-click the first joint (`left_hip_yaw`), then Shift-left-click the last joint (`right_elbow`) to select all joints.
4. Right-click any selected joint and click **Add** > **Physics** > **Joint State Angular** to create a Joint State API attribute on the joints.
5. Right-click any selected joint and click **Add** > **Physics** > **Angular drive** to create a joint drive API attribute on the joints.

**Note**

The `Joint State Angular` API reports the joint position and velocity, and the `Angular drive` API drives the joint. If the joint already has a `Joint State Angular` API or `Angular drive` API, you can skip the previous two steps.

6. For each active joint, convert the `joint_pos` and `joint_vel` values from radians to degrees.
7. Left-click the joint you are changing.
8. In the Property panel, scroll down to the `Target Position` attribute.
9. Set the `Target Position` attribute to the converted value from the `joint_pos` attribute in the environment definition file.
10. Set the `Target Velocity` attribute to the converted value from the `joint_vel` attribute in the environment definition file.
11. Repeat the previous steps for each active joint.
12. Press play.
13. Verify that the robot moves to the initial position specified in the environment definition file. To make the robot start in the initial position when the simulation starts, store the data in the Joint State API.
14. To prevent the robot from falling indefinitely, add a fixed joint between the robot and the world by right-clicking `/h1/torso_link` and selecting **Create** > **Physics** > **Joint** > **Fixed Joint**.

**Note**

When using Newton, physics initialization might fail because reversed joints are not supported for `/h1/Joints/torso` or the newly added fixed joint. If this happens, select the `torso` joint. In the Property panel, go to **Physics** > **Joint** and swap the joint bodies so `Body 0` is `/h1/torso_link` and `Body 1` is `/h1/pelvis`.

To save the robot pose:

1. In the upper-left corner of the stage, click **Edit** > **Preferences**.
2. In the **Preferences** window, click the **Physics** tab in the left sidebar.
3. Uncheck **Reset Simulation on Stop**.
4. Play the simulation and stop it when the robot reaches the desired initial pose. Repeat this step once more to ensure the pose is saved even after reset.
5. Delete the fixed joint between the robot and the world.
6. Press **Ctrl+S** to save the USD file.
7. Check **Reset Simulation on Stop** again.

## Setting the Joint Configuration

Set the joint configuration to match the policy’s robot configuration. This may be different from the values stored in the USD file. The joint drive configuration is specified under the `scene:robot:actuators` section of the environment definition file.

The following snippet shows the actuator configuration for the H1 robot legs.

```yaml
actuators:k
  legs:
    class_type: omni.isaac.lab.actuators.actuator_pd:ImplicitActuator
    joint_names_expr:
    - .*_hip_yaw
    - .*_hip_roll
    - .*_hip_pitch
    - .*_knee
    - torso
    effort_limit: 300
    velocity_limit: 100.0
    stiffness:
      .*_hip_yaw: 150.0
      .*_hip_roll: 150.0
      .*_hip_pitch: 200.0
      .*_knee: 200.0
      torso: 200.0
    damping:
      .*_hip_yaw: 5.0
      .*_hip_roll: 5.0
      .*_hip_pitch: 5.0
      .*_knee: 5.0
      torso: 5.0
    armature: null
    friction: null
```

The `joint_names_expr` is a list of joint names to be controlled by the actuator. The `class_type` is the actuator type. The `effort_limit` is the maximum effort that can be applied to the joint. The `velocity_limit` is the maximum velocity that can be applied to the joint. The `stiffness` defines the joint stiffness. The `damping` defines the joint damping. The `armature` defines the joint armature, and the `friction` defines the joint friction.

To set the joint configurations:

1. Left-click a joint, such as `left_hip_yaw`.
2. In the Property panel, scroll down to the `Joint Drive` attribute and set `stiffness` and `damping` to the values specified in the environment definition file.

**Note**

Remember to convert stiffness and damping to degree-based units.

The USD file stiffness is in \(\frac{kg \cdot m^2}{deg \cdot s^2}\) and the damping is in \(\frac{kg \cdot m^2}{deg \cdot s}\). To convert radians to degrees, you can use the following formulas:

\[S_{deg} = S_{rad} \times \frac{\pi}{180}\]

\[D_{deg} = D_{rad} \times \frac{\pi}{180}\]

The `effort_limit` is the maximum effort that can be applied to the joint. Set that value to the `Max Force` attribute of the joint drive API.

Scroll down to **Raw USD Properties** under the **Advanced** tab, and set the **Armature** and **Joint Friction** attributes to the values specified in the environment definition file.

For the **Maximum Joint Velocity** attribute, set it to the **velocity_limit** value specified in the environment definition file. Remember to convert it to degrees.

\[\omega_{deg} = \omega_{rad} \times \frac{180}{\pi}\]

**Note**

Remember to set the joint configurations for all active joints in the robot, such as the arms and legs.

## Verifying the Joint Configuration

To verify the joint configuration, you can play the simulation and run the following snippet in Script Editor to print the joint configuration.

1. Play the simulation.

2. Open Script Editor by clicking **Window** > **Script Editor**.

3. Copy and paste the following snippet into Script Editor.

4. Run the snippet by clicking the **Run** button.

   ```python
   from isaacsim.core.experimental.prims import Articulation
   
   prim = Articulation("/h1")
   print(prim.dof_names)
   lower, upper = prim.get_dof_limits()
   stiffnesses, dampings = prim.get_dof_gains()
   max_velocities = prim.get_dof_max_velocities()
   max_efforts = prim.get_dof_max_efforts()
   for i, name in enumerate(prim.dof_names):
       print(
           f"  {name}: lower={lower.numpy()[0][i]:.4f}, upper={upper.numpy()[0][i]:.4f}, "
           f"maxVelocity={max_velocities.numpy()[0][i]:.2f}, maxEffort={max_efforts.numpy()[0][i]:.0f}, "
           f"stiffness={stiffnesses.numpy()[0][i]:.2f}, damping={dampings.numpy()[0][i]:.2f}"
       )
   ```

5. Verify that you see console output similar to the following:

```console
['left_hip_yaw', 'right_hip_yaw', 'torso', 'left_hip_roll', 'right_hip_roll', 'left_shoulder_pitch', 'right_shoulder_pitch', 'left_hip_pitch', 'right_hip_pitch', 'left_shoulder_roll', 'right_shoulder_roll', 'left_knee', 'right_knee', 'left_shoulder_yaw', 'right_shoulder_yaw', 'left_ankle', 'right_ankle', 'left_elbow', 'right_elbow']
  left_hip_yaw: lower=-0.4300, upper=0.4300, maxVelocity=100.00, maxEffort=300, stiffness=149.54, damping=5.00
  right_hip_yaw: lower=-0.4300, upper=0.4300, maxVelocity=100.00, maxEffort=300, stiffness=149.54, damping=5.00
  torso: lower=-2.3500, upper=2.3500, maxVelocity=100.00, maxEffort=300, stiffness=200.00, damping=4.98
  left_hip_roll: lower=-0.4300, upper=0.4300, maxVelocity=100.00, maxEffort=300, stiffness=149.54, damping=5.00
  right_hip_roll: lower=-0.4300, upper=0.4300, maxVelocity=100.00, maxEffort=300, stiffness=149.54, damping=5.00
  left_shoulder_pitch: lower=-2.8700, upper=2.8700, maxVelocity=100.00, maxEffort=300, stiffness=40.00, damping=10.00
  right_shoulder_pitch: lower=-2.8700, upper=2.8700, maxVelocity=100.00, maxEffort=300, stiffness=40.00, damping=10.00
  left_hip_pitch: lower=-3.1400, upper=2.5300, maxVelocity=100.00, maxEffort=300, stiffness=199.96, damping=5.00
  right_hip_pitch: lower=-3.1400, upper=2.5300, maxVelocity=100.00, maxEffort=300, stiffness=199.96, damping=5.00
  left_shoulder_roll: lower=-0.3400, upper=3.1100, maxVelocity=100.00, maxEffort=300, stiffness=40.00, damping=10.00
  right_shoulder_roll: lower=-3.1100, upper=0.3400, maxVelocity=100.00, maxEffort=300, stiffness=40.00, damping=10.00
  left_knee: lower=-0.2600, upper=2.0500, maxVelocity=100.00, maxEffort=300, stiffness=200.00, damping=4.98
  right_knee: lower=-0.2600, upper=2.0500, maxVelocity=100.00, maxEffort=300, stiffness=200.00, damping=4.98
  left_shoulder_yaw: lower=-1.3000, upper=4.4500, maxVelocity=100.00, maxEffort=300, stiffness=40.00, damping=10.00
  right_shoulder_yaw: lower=-4.4500, upper=1.3000, maxVelocity=100.00, maxEffort=300, stiffness=40.00, damping=10.00
  left_ankle: lower=-0.8700, upper=0.5200, maxVelocity=100.00, maxEffort=100, stiffness=20.00, damping=4.00
  right_ankle: lower=-0.8700, upper=0.5200, maxVelocity=100.00, maxEffort=100, stiffness=20.00, damping=4.00
  left_elbow: lower=-1.2500, upper=2.6100, maxVelocity=100.00, maxEffort=300, stiffness=40.00, damping=10.00
  right_elbow: lower=-1.2500, upper=2.6100, maxVelocity=100.00, maxEffort=300, stiffness=40.00, damping=10.00
```

The limit values in the console output are in radians. Each line shows the properties for a single DOF. Verify that the `maxVelocity`, `maxEffort`, `stiffness`, and `damping` values match the values specified in the environment definition file.

For example, for `left_hip_yaw`, the max velocity is `100.0`, the max effort is `300.0`, the stiffness is `150.0`, and the damping is `5.0`.

**Note**

The rigged H1 robot is available in the Content Browser at `Isaac/Samples/Rigging/H1/h1_rigged.usd`.

## Summary

This tutorial covers the following topics:

- Setting the initial robot position
- Setting the joint configuration
- Verifying the joint configuration

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: openusd_tuning_tutorials/index | Simulating a dexterous hand in Isaac Sim -->

# Simulating a dexterous hand in Isaac Sim

Tutorial

This tutorial series teaches you how to tune robotic assets in NVIDIA Isaac Sim so that simulated robots behave realistically. Rigging and tuning a complex asset — such as a dexterous hand — is foundational to robot learning and simulation. Incorrect collision meshes, mass properties, or joint parameters can make an asset unstable, inaccurate, and unusable for training and validation.

You work hands-on with the Inspire Hand asset to import a Unified Robot Description Format (URDF) robot, inspect its OpenUSD asset structure, apply performance and stability best practices, and tune joint parameters and control gains for stable, critically damped motion.

The series takes approximately 60–90 minutes to complete.

## Learning Objectives

By the end of this series, you will be able to:

- **Explain** the end-to-end process for inspecting and preparing robot USD assets for simulation.
- **Apply** best practices to optimize the robot USD for performance and stability.
- **Tune** joint parameters and control gains to achieve stable, critically damped, and realistic robot motion in simulation.

You start by importing the robot and inspecting its OpenUSD structure. You then configure collision filters to manage self-collision and tune joint drive limits, stiffness, and damping. By the end, you will have a stable robotic hand that you can attach to an arm for a grasping controller.

## Tutorials in this series

- [Setup](Robot_Setup.md)
- [Tutorial 1: Import robot and USD asset structure](Robot_Setup.md)
- [Tutorial 2: Inspect asset](Robot_Setup.md)
- [Tutorial 3: Collider pairs](Robot_Setup.md)
- [Tutorial 4: Joint drive tuning](Robot_Setup.md)
- [Tutorial 5: Joint gains tuning](Robot_Setup.md)
- [Using the dexterous hand in practice](Robot_Setup.md)

To get started, see [Setup](Robot_Setup.md).

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: openusd_tuning_tutorials/setup | Setup -->

# Setup

Tutorial

This tutorial series runs in NVIDIA Isaac Sim with the Inspire Hand asset. Complete the following setup before starting the remaining tutorials.

## Learning Objectives

In this tutorial, you will:

- Identify the hardware and software requirements for the tutorial series.
- Locate the course USD files and checkpoints.
- Prepare to import the Inspire Hand in Tutorial 1.

## Prerequisites

- Basic familiarity with USD and Isaac Sim (stage, prims, layers).
- Understanding of rigid-body physics (mass, inertia, joints) is helpful but not required.

## Software requirements

- Isaac Sim 6.0 or later.

## Get the course USD files

The course files are located in `Isaac/Samples/Rigging/Inspire/`. The directory contains the following checkpoints:

- `module_1_start` — Inspire Hand URDF and meshes used for the import workflow.
- `module_1_end` — Imported Inspire Hand USD at `inspire_hand/inspire_hand.usda`.
- `module_3_end` — Checkpoint with collision filters configured.
- `module_4_end` — Checkpoint with joint velocity and torque limits configured.
- `module_5_end` — Checkpoint with all finger and thumb joint gains tuned and authored.

## Summary

This tutorial covered:

- Hardware and software requirements for the tutorial series.
- The course root at `Isaac/Samples/Rigging/Inspire/`.
- The checkpoint folders that you will use throughout the series.

### Next Steps

Continue to [Tutorial 1: Import robot and USD asset structure](Robot_Setup.md) to import the Inspire Hand URDF and examine its USD Asset Structure 3.0 layout.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: openusd_tuning_tutorials/tutorial_01_asset_structure | Tutorial 1: Import robot and USD asset structure -->

# Tutorial 1: Import robot and USD asset structure

Tutorial

Before you inspect, filter, or tune a robot in Isaac Sim, import it into Isaac Sim. Robots may arrive as meshes, STEP files, Unified Robot Description Format (URDF), or MuJoCo XML Format (MJCF) files. Isaac Sim imports these assets into OpenUSD using the USD Asset Structure 3.0 standard.

## Learning Objectives

In this tutorial, you will:

- Understand URDF links and joints, and import the Inspire Hand URDF into Isaac Sim.
- See how Asset Structure 3.0 separates geometry, materials, metadata, instances, and physics into dedicated files.
- Examine the Inspire Hand file hierarchy, asset stack, physics stack, and nested rigid-body structure.

## Prerequisites

- Complete [Setup](Robot_Setup.md).

## URDF overview

URDF describes a robot as links and joints:

- **Links** are rigid bodies and reference frames on the robot.
- **Joints** connect links to form the robot kinematic chain.

```xml
<link name="r_base_link">
  <visual>
    <origin xyz="0 0 0" rpy="0 0 0" />
    <geometry>
      <mesh filename="../meshes/r_base_link.STL" />
    </geometry>
    <material name="">
      <color rgba="0.827450980392157 0.83921568627451 0.827450980392157 1" />
    </material>
  </visual>
  <collision>
    <origin xyz="0 0 0" rpy="0 0 0" />
    <geometry>
      <mesh filename="../meshes/r_base_link.STL" />
    </geometry>
  </collision>
</link>
```

The `visual` tag describes the link’s visible mesh and material. The `collision` tag describes collision geometry used by the physics engine. A URDF also defines mass and inertia for each link.

```xml
<joint name="right_little_1_joint" type="revolute">
  <origin xyz="-0.00028533 -0.025587 0.1357" rpy="1.6755 0 0" />
  <parent link="r_base_link" />
  <child link="right_little_1" />
  <axis xyz="0 0 -1" />
  <limit lower="0" upper="1.344" effort="1" />
</joint>
```

The joint type determines how the links are constrained. The parent and child tags identify the connected links, and the limit specifies the lower and upper bounds, maximum effort, and, when supplied, maximum velocity.

## Import the URDF

1. Click **File > Import** to open the file importer.
2. Open `Isaac/Samples/Rigging/Inspire/module_1_start/inspire_urdf/urdf/inspire_hand.urdf`.

3. In **Collider**, select **Allow Self-Collision**. This lets the hand collide with itself, which is important when you design controllers that avoid mesh penetration.
4. In **Options**, optionally set **Robot Type** to **End Effector** because the hand will attach to another component.
5. Leave **USD Output** empty to write the imported asset next to the URDF.
6. Click **Import**. Zoom with the scroll wheel if the hand appears too small.

## USD Asset Structure 3.0

USD Asset Structure 3.0 is the standard layout for robot assets in Isaac Sim 6.0. It provides:

- Separation of USD components into multiple files for easier review and maintenance.
- Layers, payloads, and variants for animation, simulation, and different physics engines.
- Isolation of physics-engine-specific attributes so their opinions do not clash.
- Separate physics tuning layers so you can change a runtime without overwriting shared geometry or metadata.

The resulting multi-layer structure shares geometry, materials, and metadata while composing physics-specific data through payloads and variants. You can author collision filtering in `physics.usda` and PhysX-specific joint tuning in `physx.usda` without editing the base geometry.

## Inspire Hand overview

The **Inspire Hand** (RH56DFX from Inspire Robotics) is the example digital twin used in this series. It is a compact, underactuated dexterous hand with six actuated degrees of freedom and twelve joints.

| Property | Value |
| --- | --- |
| Model | RH56DFX |
| Degrees of freedom | 6 |
| Number of joints | 12 |
| Weight | 540 g |
| Maximum thumb grip | 15 N |
| Maximum palm grip | 10 N |
| Thumb lateral rotation speed | 107 deg/s |
| Palm finger bend speed | 260 deg/s |

The following diagram shows the hand’s Asset Structure 3.0 file hierarchy, asset stack, and physics stack.

### File hierarchy and stacks

- **Inspire Hand file hierarchy** — Separate USD files hold geometry, materials, robot metadata, instances, the base scene, physics, and backend-specific overrides.
- **Inspire Hand asset stack** — Layers and references compose the meshes, materials, transforms, and robot API.
- **Inspire Hand physics stack** — Payloads and variants add rigid bodies, joints, drives, and backend-specific tuning without changing the base asset.

Together, the combined stack creates one simulation-ready `inspire_hand` prim that can use no physics, generic physics, MuJoCo, or PhysX.

## Asset structure walkthrough

Each file contributes a distinct part of the final asset. The binary geometry layer stores large mesh data efficiently; readable USDA layers contain editable structure and tuning.

### geometry.usd — Mesh file

- **Role:** Stores the meshes used by the robot.
- **Format:** Binary `.usd` for efficiency.
- Contains geometry only, with no materials or physics.

### material.usda — Material file

- **Role:** Stores robot materials, such as `Plastic_ABS`.
- **Format:** Readable ASCII `.usda`.
- Defines material and shader connections that the instance layer uses for visual and collision meshes.

### robot.usda — Robot metadata

- **Role:** Stores robot metadata and the Isaac Robot API.
- Applies `IsaacRobotAPI` as an overlay on the `inspire_hand` prim.
- Typically contains `isaac:changelog`, `isaac:description`, `isaac:license`, `isaac:namespace`, and `isaac:physics:robotJoints`.

This layer identifies the asset as a robot; it does not define geometry or physics.

```usda
over "inspire_hand" (
    prepend apiSchemas = ["IsaacRobotAPI"]
)
{
    string[] isaac:changelog
    string isaac:description
    token isaac:license
    string isaac:namespace
    rel isaac:physics:robotJoints
}
```

### instances.usda — Meshes, materials, and colliders

- **Role:** Combines `material.usda` and `geometry.usd` into visual and collision meshes.
- References geometry, applies materials, and applies `PhysicsCollisionAPI` and `PhysicsMeshCollisionAPI`.
- Uses collision approximations, such as `convexHull`, to choose the collider representation.

```usda
def Xform "r_base_link_1" (
    prepend references = @./geometries.usd@</Geometries/r_base_link>
)
{
    over "r_base_link" (
        apiSchemas = ["PhysicsCollisionAPI", "NewtonCollisionAPI", "PhysicsMeshCollisionAPI", "NewtonMeshCollisionAPI"]
    )
    {
        token physics:approximation = "convexHull"
        token purpose = "guide"
    }
}
```

### base.usda — Animation-ready scene

- **Role:** Loads visual and collision meshes as instanceable references and applies transforms for every link.
- References `instances.usda` and uses `instanceable = true` for efficient reuse.
- References or sublayers `robot.usda` so the root prim has robot metadata.
- Defines the kinematic tree and mesh placement, not joint or drive data.

### physics.usda — USD physics file

- **Role:** Stores engine-neutral rigid-body, mass, joint, drive, and state attributes.
- Applies APIs such as `PhysicsRigidBodyAPI`, `PhysicsMassAPI`, `PhysicsRevoluteJoint`, `PhysicsDriveAPI`, `PhysicsJointStateAPI`, and `NewtonJointAPI`.
- Defines the joint bodies, limits, position and velocity state, preserved URDF effort metadata, and native velocity limits.

This layer provides the engine-neutral physics representation.

```usda
def PhysicsRevoluteJoint "right_little_2_joint" (
    prepend apiSchemas = ["NewtonJointAPI", "NewtonMimicAPI", "PhysicsDriveAPI:angular", "PhysicsJointStateAPI:angular"]
)
{
    float drive:angular:physics:maxForce = 1
    float newton:mimicCoef0 = -0.15
    float newton:mimicCoef1 = 1.1169
    rel newton:mimicJoint = </inspire_hand/Physics/right_little_1_joint>
    uniform token physics:axis = "Z"
    custom rel physics:body0
    prepend rel physics:body0 = </inspire_hand/Geometry/r_base_link/right_little_1>
    custom rel physics:body1
    prepend rel physics:body1 = </inspire_hand/Geometry/r_base_link/right_little_1/right_little_2>
    float physics:lowerLimit = 0
    float physics:upperLimit = 87.490654
    custom float urdf:limit:effort = 1
    float newton:velocityLimit = inf
}
```

### physx.usda — PhysX file

- **Role:** Stores PhysX-specific attributes without changing the generic physics layer.
- Adds APIs such as `PhysxJointAPI` on top of joints defined in `physics.usda`.

This separation keeps backend-specific tuning, such as maximum velocity and solver settings, out of the engine-neutral layer, so a PhysX value never overwrites the generic one. The separation governs *authoring*, not *resolution*: each backend still resolves a value from more than one schema.

```usda
over "right_thumb_1_joint" (
    prepend apiSchemas = ["PhysxJointAPI"]
)
{
    float physxJoint:maxJointVelocity = 107
}
```

**Warning**

PhysX and the Newton backend resolve the joint velocity limit differently. PhysX reads `physxJoint:maxJointVelocity`. Newton takes the first *authored* value in its own resolver order — `newton:*` first, then `physxJoint:*` — and stops there, so an authored `newton:velocityLimit` wins and Newton never consults `physxJoint:maxJointVelocity` on that joint. Because `newton:velocityLimit = inf` means unlimited, a joint that authors `inf` in `physics.usda` and a finite cap in `physx.usda` is capped under PhysX and effectively uncapped under Newton.

The two snippets above author different joints, so they do not interact. The mismatch appears when both schemas are authored on the same joint. [Tutorial 4: Joint drive tuning](Robot_Setup.md) authors a PhysX-only limit, so author the matching `newton:velocityLimit` whenever both backends must honor the same cap.

### inspire_hand.usda — Interface

- **Role:** Composes the base scene and selects a physics representation through variants.
- References the base layer and defines a `Physics` variant set.
- Supports `none`, `physics`, `physx`, and `mujoco` variants.

```usda
def Xform "inspire_hand" (
    prepend references = @payloads/base.usda@
    append variantSets = "Physics"
)
{
    variantSet "Physics" = {
        "none" {
        }
        "physics" (
            prepend payload = @payloads/Physics/physics.usda@
        ) {
        }
        "physx" (
            prepend payload = @payloads/Physics/physx.usda@
        ) {
        }
        "mujoco" (
            prepend payload = @./payloads/Physics/mujoco.usda@
        ) {
        }
    }
}
```

## Nested rigid body structure

In USD, rigid-body links are nested prims that mirror the URDF kinematic chain. The root link, `r_base_link`, carries `PhysicsArticulationRootAPI`. Each downstream link carries `PhysicsRigidBodyAPI` and `PhysicsMassAPI`. Physics joints connect the links but are authored in a flat `/inspire_hand/Physics` scope.

```text
inspire_hand/Geometry/
└── r_base_link               ← ArticulationRoot + RigidBody
    ├── right_thumb_1         ← RigidBody + joint to r_base_link
    │   └── right_thumb_2     ← RigidBody + joint to right_thumb_1
    │       └── right_thumb_rubber_1
    ├── right_index_1         ← RigidBody + joint to r_base_link
    │   └── right_index_2
    │       └── right_index_rubber_1
    └── right_little_1        ← RigidBody + joint to r_base_link
        └── ...
```

Each joint references its two bodies with `physics:body0` and `physics:body1` relationships. This keeps the kinematic tree readable while allowing `physics.usda` and `physx.usda` to override drive limits and velocities without changing link hierarchy.

```text
inspire_hand/
├── Geometry/             ← Nested rigid-body links
│   └── r_base_link/
│       └── right_thumb_1/ ...
└── Physics/              ← Flat joint scope
    ├── right_thumb_1_joint   body0 → Geometry/r_base_link
    │                         body1 → Geometry/r_base_link/right_thumb_1
    ├── right_thumb_2_joint   body0 → .../right_thumb_1
    │                         body1 → .../right_thumb_1/right_thumb_2
    └── right_index_1_joint   ...
```

## Summary

This tutorial covered:

- URDF links and joints, and importing the Inspire Hand into Isaac Sim.
- USD Asset Structure 3.0, where geometry, materials, metadata, instances, base scene, and physics have dedicated layers.
- How layers, payloads, and variants compose the Inspire Hand for generic physics, PhysX, or MuJoCo.
- The nested rigid-body hierarchy and flat joint scope that together define the articulation.

## Next Steps

Continue to [Tutorial 2: Inspect asset](Robot_Setup.md) to inspect the joint hierarchy and collision meshes before collision filtering.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: openusd_tuning_tutorials/tutorial_02_inspect_asset | Tutorial 2: Inspect asset -->

# Tutorial 2: Inspect asset

Tutorial

You have seen how the Inspire Hand is built from multiple USD files. Now inspect and validate its joints and collision meshes. Incorrect collider types or misaligned collision geometry can slow the simulation and produce confusing contact behavior. The joint visualizer, Robot Inspector, and collider visualization let you assess the asset before filtering collision pairs or tuning drives.

## Learning Objectives

In this tutorial, you will:

- Enable the joint visualizer and interpret Fixed, Revolute, and Mimic joints.
- Use Robot Inspector to review the hand’s kinematic chain.
- Enable collider visualization and verify collider approximations.

## Prerequisites

- Complete [Tutorial 1: Import robot and USD asset structure](Robot_Setup.md).
- Open `Isaac/Samples/Rigging/Inspire/module_1_end/inspire_hand/inspire_hand.usda`.

## Enable the joint visualizer

Because this series tunes the PhysX backend, load the hand with the PhysX variant before you inspect its joints.

### Viewport navigation

- **Orbit:** Hold **Alt** and the left mouse button, then drag.
- **Look around:** Hold the right mouse button and move the mouse.
- **Zoom:** Hold **Alt** and the right mouse button, or use the scroll wheel.
- **Pan:** Hold the middle mouse button and drag.
- **Focus a prim:** Select the prim in the **Stage** panel and press **F**.

1. Select the top-level `inspire_hand` prim.
2. In the **Property** panel, expand **Variants** and select **PhysX**.
3. Go to **Eye > Show by Type > Physics > Joints**.

The viewport displays a gizmo at each joint.

### Read the visualization

- **Gizmos** identify joint locations. Their icon shapes indicate joint type.
- **Lines between joints** show the kinematic chain and parent-to-child direction.
- A **circle** appears when multiple joints overlap on screen. Click it to select one of those joints.

In the **Stage** panel, under `/Physics`, locate the following index-finger joints:

- `right_index_1_joint` is a **Revolute** joint that drives the base motion of the index finger.
- `right_index_rubber_1_joint` is a **Fixed** joint that attaches the lower rubber pad to its link.
- `right_index_2_joint` is a **Mimic** joint that copies `right_index_1_joint` motion.

## Robot Inspector

The **Robot Inspector** window shows the same articulation as a link-to-joint tree. This is often easier to scan than searching only in `/Physics` when payloads and scopes distribute prims across layers.

1. Go to **Window > Robot Inspector**.
2. Select the Inspire Hand in the robot list.
3. Set the hierarchy mode to **Tree**. The default order is parent link, joint, then child link.
4. Optionally switch to **Flat** to list all links and joints, or to **MuJoCo** to view a base-rooted body tree.
5. Locate the index-finger chain and confirm that it matches the joint visualization.

**Note**

The **Deactivate**, **Bypass**, and **Anchor** columns author transient opinions in a session sublayer. They are useful for debugging but are not saved to your USD files.

When joint visualization is enabled, Robot Inspector displays parent-to-child connection lines in the viewport. It hides the lines during simulation playback.

## Enable collider visualization

The visible meshes are not necessarily the shapes used for contact. Collider visualization shows collision meshes in green for rigid bodies and magenta for static bodies.

1. Go to **Eye > Show by Type > Physics > Colliders > All**.

2. Inspect the wireframes, then select **Eye > Show by Type > Physics > Colliders > None** to turn them off.

Collider type affects both performance and fidelity. A dexterous hand can use **Convex Hull** for parts that do not need high accuracy, such as the palm, and **Convex Decomposition** for detailed contact surfaces, such as fingertips. This tutorial uses **Convex Hull** for all parts.

## Summary

This tutorial covered:

- Enabling the joint visualizer and identifying Fixed, Revolute, and Mimic joints.
- Using Robot Inspector to review the hand’s Flat, Tree, and MuJoCo hierarchy views.
- Visualizing collision meshes and confirming the Convex Hull collider strategy.

## Next Steps

Continue to [Tutorial 3: Collider pairs](Robot_Setup.md) to identify overlapping self-collision pairs with the Robot Self-Collision Detector.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: openusd_tuning_tutorials/tutorial_03_collider_pairs | Tutorial 3: Collider pairs -->

# Tutorial 3: Collider pairs

Tutorial

You inspected the asset structure and collision meshes. Now decide which parts of the hand may collide with each other. Overlapping collision geometry between links can create phantom contacts, jitter, and forces that destabilize the hand. **Filtered Pairs** disable collision for selected rigid-body pairs while preserving contacts that matter, such as finger-to-object contacts.

## Learning Objectives

In this tutorial, you will:

- Explain how **Filtered Pairs** work and when to use them.
- Identify overlapping self-collision pairs with the **Robot Self-Collision Detector**.
- Add filtered pairs for all overlaps reported by the detector.

## Prerequisites

- Complete [Tutorial 2: Inspect asset](Robot_Setup.md).

## Understanding filtered pairs

Filtered Pairs tell the physics engine not to detect collision between two rigid bodies. Adjacent articulation links do not self-collide by default, but non-adjacent links do. When close or overlapping collision meshes collide, you can see:

- **Unrealistic forces** — The solver resolves interpenetration between links that would not contact in the physical mechanism.
- **Instability** — The hand jitters, jumps, or separates as conflicting contacts fight each other.
- **Wasted compute** — Simulating every possible self-contact is often unnecessary for grasping or manipulation.

Filter problematic pairs while retaining contacts you need. Over-filtering permits unrealistic interpenetration; under-filtering can leave the articulation unstable.

## Identify problematic collision pairs

The Robot Self-Collision Detector queries the current articulation and reports overlapping collider pairs. It highlights the corresponding geometry in the viewport so you can confirm each pair before filtering it.

### Reproduce the problem

Self-collisions were enabled during import in Tutorial 1. First observe the instability they create, then establish a stable baseline.

**Note**

Save all modified layers in the **Layer** tab before starting simulation so you can recover your authored changes if Isaac Sim crashes.

1. Save all modified layers, then press **Play**. Overlapping non-adjacent links collide and move unexpectedly. Press **Stop**.

2. In the **Stage** panel, select `r_base_link`.
3. In the **Property** panel, find **Newton Articulation Root (PhysX)** and clear **Self Collisions Enabled**.

4. Save the layer containing the **Self Collisions Enabled** change, then press **Play** again. The hand is stable. Press **Stop**.

5. Select **Self Collisions Enabled** again. The detector requires it to find overlapping pairs.

### Find overlapping pairs

The Robot Self-Collision Detector lists the current overlaps as rigid-body pairs. Each row includes **Rigid Body A**, **Rigid Body B**, and a **Filtered Pair** checkbox. Selecting a row highlights both bodies in the viewport.

**Note**

The detector reports no pairs when self-collisions are disabled on the articulation root.

1. Go to **Tools > Robotics > Robot Self-Collision Detector**.
2. Select **inspire_hand** in the robot dropdown.
3. Click **Check Collisions**.

4. Select a pair, such as the palm and `right_little_1`, to highlight the overlapping shapes.

## Add filtered pairs

Filtered Pairs use the neutral Physics API, so author them in `physics.usda`.

**Note**

Physics Filtered Pairs block collision in both directions. It does not matter whether you author the relationship on the parent or child link.

1. In the **Layer** tab, click the **Insert Sublayer** icon.

2. In the file dialog, open your asset’s `payloads/Physics/` folder, select `physx.usda`, then click **Open**.

3. Expand the layer tree, right-click `physics.usda`, and select **Set Authoring Layer**.

The active `physics.usda` layer is highlighted green.

4. Return to the **Robot Self-Collision Detector**.
5. Select all rows in the collision-pairs table. Select the first row, hold **Shift**, then select the last row.
6. Select **Filtered Pair** on one row. The detector applies the selection to every selected pair and authors `UsdPhysics.FilteredPairsAPI` relationships in `physics.usda`.

7. Click the blue files icon next to **physics.usda (Authoring Layer)** to save the changes. Save any other modified layers before starting simulation.

8. Press **Play** to confirm that the hand remains stable, then press **Stop**.

**Note**

Open `Isaac/Samples/Rigging/Inspire/module_3_end/inspire_hand/inspire_hand.usda` before continuing. This checkpoint includes all collision filters needed for stability and performance.

## Summary

This tutorial covered:

- Using the Robot Self-Collision Detector to identify overlapping rigid-body pairs.
- Batch-filtering every detected pair on the `physics.usda` layer.
- Confirming that the hand simulates stably after the filters are authored.

## Next Steps

Continue to [Tutorial 4: Joint drive tuning](Robot_Setup.md) to configure joint torque and velocity limits.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: openusd_tuning_tutorials/tutorial_04_joint_drive_tuning | Tutorial 4: Joint drive tuning -->

# Tutorial 4: Joint drive tuning

Tutorial

Collision pairs are filtered. Next, set the torque and velocity limits that determine how strongly and how quickly each joint can move. Limits above the real hardware specification make simulated grasps and controllers unrealistic; limits that are too low make the hand weak or sluggish.

## Learning Objectives

In this tutorial, you will:

- Understand how Newton mimic joints model the underactuated finger mechanism.
- Compute maximum joint torque from the Inspire Hand specifications.
- Set maximum joint velocity from the Inspire Hand specifications.

The palm-finger specifications used here are a 10 N maximum grip force and a 260 deg/s maximum bend speed.

## Prerequisites

- Complete [Tutorial 3: Collider pairs](Robot_Setup.md).
- Open `Isaac/Samples/Rigging/Inspire/module_3_end/inspire_hand/inspire_hand.usda`.

## Mimic joints

The Inspire Hand uses mimic joints to model its underactuated mechanism. A single motor drives a follower joint through a fixed gear ratio and offset. For example, `right_index_2_joint` follows `right_index_1_joint`.

This tutorial uses the Newton physics API. Newton authors the relationship in `physics.usda` with `NewtonMimicAPI` attributes such as `newton:mimicCoef0`, `newton:mimicCoef1`, and `newton:mimicJoint`. Newton mimic constraints are non-compliant by default, so no additional setup is required before gain tuning.

**Note**

PhysX mimic joints can expose **Natural Frequency** and **Damping Ratio** for compliant behavior. Those settings are outside the scope of this tutorial.

## Configure maximum joint torque

Maximum drive force is torque for a revolute joint. It limits how much force the finger can apply at contact. Derive it from the manufacturer’s grip force and the distance from the joint to the fingertip.

**Torque = Force × Distance**

For the little finger, the maximum force is 10 N. The distance from `right_little_1_joint` to the fingertip is 0.045 m + 0.039 m.

**Little finger torque:** 10 × (0.045 + 0.039) = 0.84 Nm.

The mimic chain has two joints, so multiply by two:

**Little finger maximum drive force:** 0.84 × 2 = 1.68 Nm.

1. In the **Layer** tab, click the **Insert Sublayer** icon.

2. In the file dialog, navigate to `payloads/Physics/`, select `physx.usda`, and click **Open**.

3. Expand the layer tree, right-click `physics.usda`, and select **Set Authoring Layer**.

4. In the **Stage** panel, select `inspire_hand/Physics/right_little_1_joint`.
5. In **Drive**, set **Max Force** to **1.68**.

6. Click the blue files icon next to **physics.usda (Authoring Layer)** to save the change.

## Apply maximum velocity

Maximum joint velocity prevents the solver from commanding motion that real hardware cannot achieve. Set the palm-finger limit from the 260 deg/s bend-speed specification.

- **Realism** — Simulated motion matches the hardware envelope.
- **Stability** — The solver avoids velocity spikes that can destabilize the hand.

1. In the **Layer** tab, right-click `physx.usda` and select **Set Authoring Layer**.

The active `physx.usda` layer is highlighted green.

2. In the **Stage** panel, select `inspire_hand/Physics/right_little_1_joint`.
3. In the **Property** panel, open **Raw USD Properties > Advanced** and set **Maximum Joint Velocity** to **260**.

4. Press **Play** to observe the velocity cap, then press **Stop**.

5. Click the blue files icon next to **physx.usda (Authoring Layer)** to save the change.

**Warning**

**Maximum Joint Velocity** writes `physxJoint:maxJointVelocity`, which only PhysX reads directly. The Newton backend resolves the limit from `newton:velocityLimit` first and falls back to `physxJoint:maxJointVelocity` only when nothing is authored there. A joint that already carries an authored `newton:velocityLimit` — `inf` included, which means unlimited — ignores this cap under Newton. Author the matching `newton:velocityLimit` when both backends must honor the same cap. See [the PhysX layer notes in Tutorial 1](Robot_Setup.md).

**Note**

Open `Isaac/Samples/Rigging/Inspire/module_4_end/inspire_hand/inspire_hand.usda` before starting Tutorial 5.

The steps above configure **Max Force** and **Maximum Joint Velocity** for `right_little_1_joint` only. The checkpoint includes drive limits for all six driven joints, configured using the same process with joint-specific values, along with the full hand’s mimic-joint configuration.

## Summary

This tutorial covered:

- Newton mimic joints, which model the hand’s underactuated finger kinematics without extra compliance setup.
- Computing and setting maximum joint torque from grip force and fingertip distance.
- Setting maximum joint velocity from the hardware specification.

## Next Steps

Continue to [Tutorial 5: Joint gains tuning](Robot_Setup.md) to tune drive stiffness and damping with the Gain Tuner.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: openusd_tuning_tutorials/tutorial_05_joint_gains_tuning | Tutorial 5: Joint gains tuning -->

# Tutorial 5: Joint gains tuning

Tutorial

Maximum torque and velocity are set. Now tune how each joint responds to a new position target. Stiffness and damping form a proportional-derivative (PD) controller: stiffness pulls the joint to its target, and damping resists velocity to reduce oscillation. Use the **Gain Tuner** to tune these values for the thumb and assess the response with its charts.

## Learning Objectives

In this tutorial, you will:

- Tune thumb drive stiffness and damping with the Gain Tuner.
- Run Step Function, Snap to Limits, and Stress tests.
- Interpret underdamped, critically damped, and overdamped joint responses.
- Save the tuned gains to a physics layer.

## Prerequisites

- Complete [Tutorial 4: Joint drive tuning](Robot_Setup.md).
- Open `Isaac/Samples/Rigging/Inspire/module_4_end/inspire_hand/inspire_hand.usda`.

## Understand stiffness and damping

Position control in Isaac Sim uses the following relationship:

**Force = (Stiffness × delta_position) + (Damping × delta_velocity)**

- **Stiffness** acts like a spring. Higher stiffness pulls the joint more strongly toward the target.
- **Damping** acts like a shock absorber. Higher damping reduces oscillation and overshoot.

The ratio of stiffness to damping determines the response to a position step:

| Regime | Behavior | Cause |
| --- | --- | --- |
| **Underdamped** | The joint overshoots and oscillates before settling. | Stiffness is high relative to damping. |
| **Critically damped** | The joint reaches the target quickly without overshooting. | Stiffness and damping are balanced. |
| **Overdamped** | The joint approaches the target slowly without overshooting. | Damping is high relative to stiffness. |

If the position chart shows oscillation or overshoot, increase damping or reduce stiffness. If the joint creeps toward the target, increase stiffness or reduce damping. Aim for a near-critically damped response.

## Open Gain Tuner

1. Go to **Tools > Robotics > Gain Tuner**.

The panel has two tabs, and this tutorial moves between them:

- **Gain Settings** holds the per-joint gain table, where you edit stiffness and damping, and the **Save Target** row.
- **Test Gains** holds **Test Gains Settings**, the **Run Test** button, and the result charts.

The Gain Tuner always opens on **Gain Settings**, so click **Test Gains** whenever a step calls for a test control. Switching tabs returns the page body to the top.

To inspect the pose restored before each test sequence, press **Play**, then expand **Test Gains Settings** > **Test home positions** on the **Test Gains** tab. This section is collapsed by default. See [Test home positions](Robot_Setup.md) for setting, applying, and storing a test home.

**Note**

The `module_4_end` checkpoint already configures finger-joint stiffness and damping. This tutorial tunes and verifies `right_thumb_1_joint` and `right_thumb_2_joint`.

### Tuning guidelines

1. Set damping to zero and tune stiffness to observe the initial response.
2. Increase stiffness until the joint converges near the target.
3. Set damping approximately one order of magnitude below stiffness as a starting point.
4. Fine-tune both values for stability, response time, and overshoot.

## Run a step-function test

1. On the **Gain Settings** tab, in the **Stiffness / Kp** column, set an initial value of **0.001** for `right_thumb_1_joint` and `right_thumb_2_joint`. The column header also names the unit the active backend uses: degrees under PhysX and radians under Newton.

2. Click the **Test Gains** tab and set **Test Mode** to **Step Function**. The Gain Tuner opens on **Snap to Limits**, and the **Test Duration (s)** field appears only after you switch to **Step Function** or **Sinusoidal**.
3. In **Test Gains Settings**, select **Test** only for these two thumb joints.

4. Set **Step Max** to **60 degrees** for `right_thumb_1_joint` and **20 degrees** for `right_thumb_2_joint`. Set **Period** to **2.0** seconds for both joints and **Test Duration (s)** to **6.0**, so each joint runs three full step cycles and you can see whether its response repeats.

**Note**

The period has to leave each joint time to arrive and settle. Use 2.0 seconds here to expose the response after each 60 degree step. Check the effective **Max Joint Velocity** in **Advanced Actuator Parameters**. Under PhysX, an authored axis override takes priority over a legacy `physxJoint:maxJointVelocity` limit; the shared value is the fallback. Edit this field to update the shared limit and its axis mirror. A velocity limit can lengthen the travel time, so increase the period if the command reverses before the joint arrives.

5. Click **Run Test**. The Gain Tuner starts the timeline itself if the simulation is not already playing.

## Analyze the results

The **Charts** section of the **Test Gains** tab plots each tested joint’s commanded and measured **Position**, which reveals overshoot, lag, and coupling between joints. An **Effort (Nm)** chart appears below it when the active backend reports measured joint forces; the Newton backend does not report them, so under Newton you see the Position chart alone.

1. When the test completes, select `right_thumb_1_joint` and `right_thumb_2_joint` in the joint list to the left of the charts. Hold **Ctrl** and click to select both. Each joint carries a color that matches its chart traces.

**Note**

**Overshoot** reads `0.0 %` here even though `right_thumb_1_joint` plainly overshoots. The metric compares only the first and last commanded sample and treats what lies between as a single step, which a repeated square wave defeats: it ends up measuring the descent back to zero rather than the rise past 60 degrees. Read overshoot off the chart rather than out of that field.

2. If the first thumb joint oscillates and the second struggles to reach its target, return to **Gain Settings** and set damping to **0.0001** and stiffness to **0.007** for both thumb joints. Switch to **Test Gains** and click **Run Test** once more, then return to **Gain Settings**: the detail panel below the table reports that run’s results beside the gains that produced them.

3. Back on the **Test Gains** tab, set **Sequence** to **1** for both joints so they run in parallel. Set **Step Min** to **0.0** and **Step Max** to **15** for `right_thumb_2_joint`.

4. Click **Run Test** again, then select both thumb joints in the joint list to compare the response. The added damping removes the ringing, and both joints now climb to their targets and hold them.

**Note**

Judge this change by the shape of the trace, because neither reported number separates a ringing response from a settled one. **Peak Error** is measured at the instant the command steps, before the joint has had time to move, so it stays pinned near the step magnitude no matter how well the joint tracks afterward: 59.982 degrees against a 60 degree step in every run above. **RMS Error** averages over the whole recorded run, including the sequences in which a joint is not being driven, so the two-sequence run records twelve seconds and drives each thumb joint for only half of them, while the parallel run records six and drives both throughout. The gains are identical in the two runs, yet `right_thumb_1_joint` reports 18.029 degrees in the first and 25.481 in the second, a factor of the square root of two that is the change in averaging window and nothing else. Compare RMS Error only between runs that share the same sequencing.

## Validate the tuned hand

Continue adjusting stiffness, damping, and test parameters until the thumb tracks the target with little or no overshoot. Use the following additional **Test Mode** entries to validate the tuned hand:

- **Snap to Limits** commands each joint to its lower limit, holds the target, then commands its upper limit. Use it to verify full-range tracking and consistency between limits, gains, and collision geometry.
- **Stress** drives joints with extreme random commands and reports them in a **Stress Test Results** table. Run it after the step-function test passes to expose solver instabilities that can occur during aggressive exploration, such as reinforcement learning.

1. In **Test Mode**, select **Snap to Limits**, then click **Run Test**. Choosing this mode replaces the step-function fields with **Hold Duration** and **Tolerance**.

2. Read the result before changing anything. The run above diverged rather than failed to track: the upper-limit errors report `nan` and the Effort chart scale grows extremely large as the thumb curls into contact. The updated charts clip divergent position samples and explain this below the time controls. These values indicate numerical instability, not a physical actuator effort. Select **PhysicsScene** in the **Stage** panel and set **Scene > Time Steps Per Second** to **120** to give the solver smaller steps through that contact.

3. Run the Snap to Limits test again. The divergence is gone: efforts stay in the hundredths of a newton metre, and `right_thumb_1_joint` now passes both limits.

**Note**

The higher rate addressed the divergence, not the `SOME JOINTS BLOCKED` verdict that replaced it. **BLOCKED** reports a joint that stalled short of a commanded limit with its velocity near zero, which points at a self-collision or another physical constraint rather than at its gains, and the `ALL GAINS OK` beside it is the Gain Tuner saying the drives themselves tracked acceptably. `right_thumb_2_joint` stops about 11.34 degrees short of its upper limit and stays there, so what is left after the rate change is a geometry question rather than a tuning one.

To test the whole hand:

1. Enable **Test** for every joint.
2. Set **Sequence** to **1** for every joint.
3. Click **Run Test**.

Use **Physics Inspector** to command individual joints through their full range:

1. Go to **Tools > Physics > Physics Inspector**.
2. Select `r_base_link` as the **Articulation**.
3. Set drive target positions and observe the response in the viewport.

Set a nonzero stiffness before commanding a target; otherwise, the joint will not respond.

The Gain Tuner offers more than this tutorial uses: **Sinusoidal** and **dt Sweep** test modes, shared single-axis and per-axis D6 advanced actuator parameters, and a natural-frequency tuning mode. For those, see [Gain Tuner Extension](Robot_Setup.md).

## Save the tuned gains

Editing a gain changes the stage in memory. Save the tuned values before you close the stage, or the tuning is lost.

1. Click the **Gain Settings** tab.
2. Check the **Save Target** row below the joint table. It defaults to the neutral `payloads/Physics/physics.usda` layer, which is where joint gains belong.
3. Click **Save**.

For the full set of save targets, including MuJoCo mirroring and Newton actuator writeback, see [Save Targets and Backend Mirroring](Robot_Setup.md).

**Note**

Open `Isaac/Samples/Rigging/Inspire/module_5_end/inspire_hand/inspire_hand.usda` in Gain Tuner to review the final tuned stiffness and damping values.

## Summary

This tutorial covered:

- Tuning thumb joint stiffness and damping on the Gain Tuner’s **Gain Settings** tab.
- Running Step Function, Snap to Limits, and Stress tests from the **Test Gains** tab to diagnose tracking and stability.
- Testing all joints in parallel, saving the tuned gains to a physics layer, and reviewing the final tuned checkpoint.

## Next Steps

Continue to [Using the dexterous hand in practice](Robot_Setup.md) to use the tuned hand in downstream workflows.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: openusd_tuning_tutorials/practice | Using the dexterous hand in practice -->

# Using the dexterous hand in practice

Tutorial

With the asset structure verified, collision pairs filtered, and joint parameters tuned, the Inspire Hand in Isaac Sim is stable and ready for downstream use.

## Learning Objectives

In this tutorial, you will:

- **Review** what you accomplished across the OpenUSD and Tuning Best Practices series.
- **Learn** next steps for using the tuned Inspire Hand (attach to an arm, watch demos, fine tune, extend to other hands).
- **Find** additional documentation and resources for PhysX and articulation.

## Prerequisites

- Complete [Tutorial 5: Joint gains tuning](Robot_Setup.md). You should have a tuned, stable Inspire Hand USD.

## What You Accomplished

- **Tutorial 1** — You learned URDF links and joints, imported the Inspire Hand, and examined the USD Asset Structure 3.0 file hierarchy, including nested rigid-body prims and the flat joint scope.
- **Tutorial 2** — You enabled the joint visualizer, reviewed the kinematic chain in Robot Inspector, and verified collision meshes.
- **Tutorial 3** — You used the Robot Self-Collision Detector to identify self-collisions and added filtered pairs.
- **Tutorial 4** — You set maximum joint torque and velocity from the hardware specifications.
- **Tutorial 5** — You tuned drive stiffness and damping with Gain Tuner and analyzed the resulting charts.

You now have a tuned, stable robotic hand USD that can be attached to an arm and used with a grasping controller in Isaac Sim or Isaac Lab.

## Next Steps

- **Attach to an arm** — Use the hand as an end effector on a manipulator, such as Kuka, in Isaac Sim or Isaac Lab. Then run grasping or manipulation tasks.

Your browser does not support the video tag.

**Watch:** Tuned Inspire Hand simulation and grasping demonstration.

- **Watch applied demos** — Explore Isaac Lab Kuka and Inspire Hand demonstrations to see the hand in complete workflows.
- **Fine-tune simple contact scenes** — Bring the hand into simple scenes that include contact, then tune mimic-joint compliance as needed for realistic and stable behavior.
- **Extend tuning** — Apply the same collision-filtering, drive-limit, stiffness, and damping workflow to other digits or custom dexterous hands.

## Additional Resources

- [NVIDIA Isaac Sim Documentation](https://docs.omniverse.nvidia.com/isaacsim/latest/)
- [Physics and Rigid Body Dynamics](Physics.md) — For deeper coverage of PhysX and articulation.

## Summary

This tutorial reviewed the completed import, inspection, collision filtering, and gain-tuning workflow. You can now use the tuned Inspire Hand in grasping workflows and apply the same process to other robot assets.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/joint_tuning | Tutorial 11: Tuning Joint Drive Gains -->

# Tutorial 11: Tuning Joint Drive Gains

Tutorial

## Learning Objectives

In this tutorial, you use the Gain Tuner to bring an un-tuned UR10 manipulator from zero gains to a working set of stiffness and damping values. Along the way you learn how to:

- Diagnose missing or insufficient gains with the **Snap to Limits** test.
- Distinguish **Fail** from **Blocked** results using the **Disable Self-Collisions** toggle.
- Validate tuned gains with the **Stress** test and observe how velocity limits contribute to solver stability.

For a full explanation of how the Gain Tuner works, the physics behind joint drives, and the complete parameter reference for each test, see [Gain Tuner Extension](Robot_Setup.md).

*10-15 Minute Tutorial*

## Prerequisites

- Complete the [Tutorial: Import URDF](Importers_and_Exporters.md) tutorial to import the UR10 onto the stage. The URDF importer sets all joint stiffness and damping to zero by default, so the robot has no active drives.
- Read the [Gain Tuner Extension](Robot_Setup.md) reference for background on the parameters, physics, and detailed result interpretation guide.

**Important**

This tutorial and its screenshots assume the default **PhysX** backend (`./isaac-sim.sh` or `isaac-sim.bat`), where both the **Position** and **Effort** charts appear after a test. If you select **Newton** in the viewport physics engine selector with the timeline stopped, only the **Position** charts and the results tables appear — the **Effort** chart is omitted. That is expected: Newton does not currently report measured joint forces. Position-chart and Pass/Fail/Blocked results are unaffected. See [Visualizing Results](Robot_Setup.md).

## Step 1: Open the Gain Tuner and observe zero gains

1. Go to **Tools** > **Robotics** > **Gain Tuner**.
2. Select the UR10 from the **Robot** dropdown in the window header. The **Gain Settings** tab shows every tunable joint as one row in the table.
3. Observe that all six joints — `shoulder_pan_joint`, `shoulder_lift_joint`, `elbow_joint`, `wrist_1_joint`, `wrist_2_joint`, `wrist_3_joint` — have **Stiffness** and **Damping** set to `0`. With zero gains the robot has no active drives and will collapse under gravity when the simulation is played.

After the articulation initializes with **Play**, expand **Test Gains** > **Test Gains Settings** > **Test home positions** to inspect the starting pose for tests; this section is collapsed by default. Editing the fields sets the test home, and **Apply home** moves the robot to it. To retain the home after reopening, click **Store in USD**, then **File > Save**; saving tuned gains is separate. See [Test home positions](Robot_Setup.md).

## Step 2: Snap to Limits with weak gains

Set initial gains to see how the robot responds with deliberately low stiffness and no damping:

1. On the **Gain Settings** tab, select all six joints (click the first row, then **Shift**-click the last), then type `10` into the **Stiffness** cell of any selected row. The value is applied to every selected joint at once. Leave **Damping** at `0`.
2. Switch to the **Test Gains** tab. In the per-joint test-configuration table, enable the **Test** checkbox for all joints.
3. Select the **Snap to Limits** test mode (the default) in the **Test Mode** selector.
4. Press **Run Test**. The Gain Tuner starts the timeline for you if the simulation is not already playing.
5. After the test finishes, inspect the results table and the trajectory charts below it. On PhysX you see **Position** and **Effort** charts; on Newton you see **Position** charts only (see the Prerequisites note above).

With stiffness set to 10 in the PhysX gain fields and no damping, expect:

- `shoulder_lift_joint` and `elbow_joint` are likely to **Fail**. These joints bear the full weight of the arm and this stiffness is too low to drive them to their limits.
- Wrist joints may also **Fail** or show long settling times with oscillation, since there is no damping to absorb overshoot.
- Some joints may report **Blocked** if the collision geometry prevents them from reaching a limit.

**Note**

With damping at `0` the joints oscillate instead of settling, so every approach phase runs to its 10-second timeout and the test takes several times longer than the progress bar’s estimate. Once the run passes its estimate the bar holds just short of full and the readout switches to reporting elapsed time against the estimate, for example `Time: 45.0s (est. 27.0s)`. Let the run finish — stopping it early discards the recorded data, and no charts are produced.

**Note**

If a joint reports **Blocked**, re-run with **Disable Self-Collisions** enabled. If the joint then passes, the joint limit extends beyond what the collision geometry allows — tighten the joint limit in USD rather than adjusting gains.

## Step 3: Tuned parameters

Before adjusting gains, check the joint force limits. The UR10’s URDF defines max effort values (330 Nm for the shoulder joints, 150 Nm for the elbow, 56 Nm for the wrist joints) that are imported as the joint **Max Force** in USD. With high stiffness, the PD controller may need to apply forces that exceed these limits to drive the heavy shoulder and elbow links to their targets. If a joint still fails Snap to Limits after increasing stiffness, raise its max force to a higher value or to `not limited` (infinite, set by clicking the blue box next to the value to remove the limit) — either as **Max Drive Force** in the Gain Tuner detail panel’s **Advanced Actuator Parameters** section, or in the **Properties** panel under **Joint** > **Advanced** > **Maximum Force**. For the UR10, `shoulder_pan_joint` and `shoulder_lift_joint` require infinite max force to pass.

The following gains produce a UR10 that passes Snap to Limits. They were found using the position-drive tuning heuristic described in the [Tuning Workflow](Robot_Setup.md) section of the Gain Tuner reference:

| Joint | Stiffness | Damping |
| --- | --- | --- |
| `shoulder_pan_joint` | 500000 | 50 |
| `shoulder_lift_joint` | 500000 | 50 |
| `elbow_joint` | 50000 | 50 |
| `wrist_1_joint` | 500 | 0.5 |
| `wrist_2_joint` | 500 | 0.5 |
| `wrist_3_joint` | 50 | 0.0 |

**Note**

These values are starting-point examples. Fine-tune them for your specific application by iterating with the Gain Tuner tests. The shoulder and elbow joints require higher gains because they bear the weight of the full arm, while the lighter wrist joints respond well at lower values.

Enter these values in the **Stiffness** and **Damping** columns, re-run the Snap to Limits test, and confirm that all joints now **Pass**.

You can further validate tracking quality with the **Sinusoidal** and **Step Function** test modes. For configuration details and result interpretation, see [Sinusoidal](Robot_Setup.md) and [Step Function](Robot_Setup.md).

## Step 4: Stress test with tuned gains

With the tuned gains from [Step 3: Tuned parameters](Robot_Setup.md) applied, run the Stress test to verify the robot is stable under the extreme commands typical of reinforcement learning training:

1. On the **Test Gains** tab, select the **Stress** test mode and choose the **Random Walk** sub-mode.
2. Set **Sequence** for all joints to `1` so that the joints are tested in parallel.
3. Leave **Disable Velocity Limits** off (the default).
4. Press **Run Test**.
5. All joints should report **Stable**.

Now observe what happens without velocity limits:

1. Enable **Disable Velocity Limits**.
2. Press **Run Test** again.
3. Some joints now report **Unstable**.

Without velocity limits, the PD controller responds to the stress test’s large position errors by generating forces that accelerate joints to extreme speeds within a single simulation timestep. At these speeds the discrete-time solver can fail to converge, leading to energy blowup or NaN values.

Velocity limits serve two purposes:

- **Physical fidelity** — real actuators have maximum speeds defined by the manufacturer. The UR10’s URDF specifies velocity limits of approximately 2–3 rad/s per joint. Setting these in simulation reproduces the real robot’s motion envelope.
- **Solver stability** — by capping joint speed, velocity limits keep per-step displacements within the range where the PhysX implicit integrator remains numerically stable.

If your application requires higher velocity limits than the manufacturer specification, increase them incrementally and re-run the Stress test after each change to confirm the solver remains stable at the new limits.

Repeat the comparison in **Adversarial** sub-mode to confirm the same behavior under worst-case correlated configurations.

**Note**

A **Stable** result is meaningful only at the sigma and snap interval values used. When assessing readiness for Isaac Lab training, record these parameters alongside results. See [Stress](Robot_Setup.md) for a full explanation of how to interpret each result combination.

## Tuning under the Newton backend

`UsdPhysics.DriveAPI` is backend-agnostic: the drive actuates the joint under Newton exactly as it does under PhysX, and Newton converts revolute gains from the per-degree convention USD authors them in to the per-radian convention it solves in, so you never rescale them by hand.

**Important**

Enter DriveAPI stiffness and damping in the same per-degree convention under either backend. Switching the active backend to Newton relabels the Stiffness and Damping fields `rad`, but the value stored in USD is unchanged and is still interpreted per degree. Rescaling a gain by 180/π to match that label leaves the joint roughly 57 times too stiff for PhysX once you switch back.

What does **not** carry over is the tuned values themselves. The stiffness and damping in [Step 3: Tuned parameters](Robot_Setup.md) were found against PhysX. Applied unchanged under Newton with the MuJoCo solver, they fail **Snap to Limits** on every UR10 joint, and the `shoulder_pan`, `shoulder_lift`, and `elbow` joints diverge outright instead of settling. Treat Newton as a separate tuning exercise: follow the same workflow as the steps above, but re-tune from scratch against Newton rather than carrying the PhysX table over.

Which source actually drives a joint depends on what the asset authors, not on the active backend:

- A **Newton actuator** on the joint takes precedence under either backend.
- Otherwise **MuJoCo-native** (`mjc:*`) actuator gains take over when the asset authors them *and* the live Newton solver is the MuJoCo solver.
- Otherwise the **DriveAPI** drive actuates the joint, on Newton as on PhysX.

The Gain Tuner reports the winning source in the **Source** column and makes only that source editable, so the column tells you which gains a test will actually exercise. A UR10 imported from URDF as a PhysX-only asset has no MuJoCo source to select, so its DriveAPI gains are the ones Newton actuates — which is why they still have to be tuned for Newton. See [Physics Backends and Gain Sources](Robot_Setup.md).

Two things are worth checking when a robot is stable on PhysX but not on Newton:

- **Gains authored on both sources.** Do not leave non-zero DriveAPI stiffness or damping on a joint that also has a MuJoCo actuator. Both apply force independently under Newton and the combined result is undefined. See [Common pitfalls](Robot_Setup.md).
- **Missing armature.** Armature reflects rotor inertia at the joint, and omitting it is a common source of solver instability on high-gear-ratio joints. For single-axis joints, the Gain Tuner’s **Armature** field writes shared `newton:armature` under either engine and maintains a PhysX axis compatibility mirror. An edit updates the shared setting for both engines, so no backend-copy step is needed. `mjc:armature` is read only under the Newton MuJoCo solver, and only when `newton:armature` is unauthored. See [Advanced actuator parameters](Robot_Setup.md) and [Tips](Physics.md).

Identical gains do not produce an identical response, because armature, contact handling, substepping, and the default solver rate all differ between the backends. Always re-run **Snap to Limits** under Newton and tune against its results: a robot that passes on PhysX can be violently unstable on Newton at the same gains.

If you instead author MuJoCo gains directly, derive them with the mapping table in [Quick guide: manually mapping DriveAPI gains to MuJoCo attributes](Robot_Setup.md) — that path is hand-authored, so units and sign conventions differ and no automatic conversion applies — then save with the MuJoCo target selected so the values land in `mujoco.usda`. See [Save Targets and Backend Mirroring](Robot_Setup.md).

## Summary

This tutorial covered:

1. Starting from an un-tuned UR10 imported from URDF with zero gains.
2. Using Snap to Limits to identify joints with insufficient stiffness and distinguishing Fail from Blocked results.
3. Applying tuned gains and confirming all joints pass Snap to Limits.
4. Using the Stress test to demonstrate why velocity limits are important for solver stability.

**Note**

Reminder: on the Newton backend the **Effort** chart is omitted. See the Prerequisites note and [Visualizing Results](Robot_Setup.md).

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/optimizing_asset | Tutorial 12: Asset Optimization -->

# Tutorial 12: Asset Optimization

Tutorial

## Learning Objectives

This tutorial details how to make robot assets more performant and where to find tradeoffs to achieve a faster simulation or rendering time.

*30 Minutes Tutorial*

## Getting Started

**Prerequisites**

- Complete the [Isaac Sim Basics](Quick_Tutorials.md) series to learn the basic core concepts of how to navigate inside NVIDIA Isaac Sim.
- Complete the [Assemble a Simple Robots](Robot_Setup.md) tutorial to learn the concepts of rigid body API, collision API, joints, drives, and articulations.
- Read [Onshape importer](https://docs.omniverse.nvidia.com/extensions/latest/ext_onshape.html) and watch the videos on rigging the robot in Onshape.
- Familiarity with [Mesh Merge Tool](Robot_Setup.md).

**Loading the Robot**

This tutorial explores the NVIDIA Jetbot Robot asset which improve performance. If you import the asset from a different source, for example from custom CAD, you might end up with numerous meshes per rigid body and this can severely impact performance.

From the recording of this Jetbot asset imported from CAD that on the right side we have an unoptimized asset, and it’s achieving 40 FPS, while the asset on the left was optimized, and now achieves 64 FPS.

## Asset Structure Optimization

In this activity, you use a workflow with the multi-layered asset structure introduced in an earlier module, and create an optimized version of an asset. Use the Jetbot robot as a starting place. This model was imported from a CAD model made in Onshape. Although the physics layer is already in place, the bodies contain a significant number of meshes, which leads to suboptimal simulation performance. Begin with an empty stage to learn several useful tricks for asset authoring. By the end of this activity, you transform the initial Jetbot model into a well-structured, optimized asset ready for efficient simulation.

### Set Up Reparenting and Layers

1. In Isaac Sim, go to **Edit** > **Preferences** to open the Preferences panel.
2. Select **Stage** in the Preferences panel. Under **Authoring**, select **Inherit Parent Transform** from the reparenting dropdown.
3. Open the Jetbot located at `Isaac Sim/Samples/Rigging/Jetbot/Jetbot_Optimized/Jetbot_optimized.usd`, verify that you have an empty USD.
4. Select the **Layers** panel, click the **Insert Sublayer** button at the bottom of the tab, select `Isaac Sim/Samples/Rigging/Jetbot/Jetbot_Base/Jetbot_base.usd`, and click **Open**.

### Create Asset Structure

The Jetbot asset is already close to the final goal, but to work on a retargeting of the structure to get the merged meshes, create a new prim to be set as default.

1. On the right side menu of the Stage panel, select **Show Root**.

2. Create a new Xform called `Jetbot_Sim` and drag it onto Root.

3. Right click on `Jetbot_Sim` and choose **Set as Default Prim**.

4. Right click and choose **Create** > **Scope** and name it `Visuals`.

5. Drag this scope onto Root so it’s unparented from `Jetbot_Sim`.

6. Select the prims under `Jetbot` and drag them onto `Jetbot_Sim`.

   **Note**

   To select multiple prims, use shift-select or control-select standards. For example: select one prim, then hold shift and another to choose all prims listed between them.

7. Verify that instead of being deleted from Jetbot, they were instead deactivated.

8. Select them all, then right-click and choose **Activate**.

9. Delete the contents inside the prims in `Jetbot_Sim`.

### Merge Meshes

With the stage ready, you can begin merging the meshes.

**Note**

The Mesh Merge Tool is deprecated and will be removed in a future release. Use the Scene Optimizer extension instead.

First, enable the merge mesh tool by going to **Window** > **Extensions** and search for **Isaac Sim Mesh Merge** or **isaacsim.util.merge_mesh** in the deprecated extensions and toggle it on.

1. Open the Mesh Merge Tool by going to **Tools** > **Robotics** > **Mesh Merge Tool**.
2. Select `Jetbot/left_wheel` prim.
3. Check the **Combine Materials** box, insert `Jetbot_Sim/Looks` to save the material in the Jetbot Sim xform.
4. Click on **Merge**.
5. Select the resulting mesh on `/Merged/left_wheel` and clear the transform on the properties panel.
6. Right-click on the **Visuals** scope, create an xform called `left_wheel` and drag the resulting mesh into it. Remove the `/Merged` xform from the stage.
7. To create an internal reference to the wheel, create a **Visuals** Xform inside `left_wheel`, then right-click it and choose **Add** > **Reference**.
8. Select `Isaac Sim/Samples/Rigging/Jetbot/Jetbot_Base/Jetbot_base.usd` in the dialog.
9. For `prim_path`, type in `/Visuals/left_wheel`.
10. Back in the **Stage** panel, select the `/Jetbot_Sim/Visuals/left_wheel` prim, which you just added a reference onto. Then in the **Property** panel, scroll down to the **References** section. The prim path is in red, select the Asset Path entry and **clear** it.
11. This will make the reference point to the internal `/Jetbot_Sim/Visuals/left_wheel` prim. The mesh for `left_wheel` shows as a child. Verify that a **Looks** scope was created in `Jetbot_Sim`, with the materials for this mesh.
12. Verify that the wheel is referenced correctly in place, along with the base mesh that is at the origin. You can hide the Visuals scope so base meshes won’t be visible.
13. Save the file with CTRL+S.
14. To complete the mesh optimization, repeat the previous steps for other bodies.

**Note**

The finished USD with all mesh merges is available for you at `Isaac Sim/Samples/Rigging/Jetbot/Jetbot_Optimized/Jetbot_optimized_post_merge.usd`.

## Scenegraph Instancing

Scenegraph instancing enables sharable, composed representations of subgraphs of prims. It is a directive that instructs the scene composer that a certain component of the scene is a repeatable pattern. While this allows for a leaner overall scene, it does require a few rules to be followed.

Any children of an instance cannot have attributes modified, because they all inherit from the same asset in memory. Instances must be applied on Referenced assets, so that the scenegraph composer knows that from the reference and downwards, things are expected to remain the same and it needs to create a pointer to the asset data to be used anywhere it’s referenced.

1. Start by opening the USD file `Isaac Sim/Samples/Rigging/Jetbot/Jetbot_Optimized/Jetbot_optimized_post_merge.usd`, if you have not merged all the meshes.

2. The left and right wheel meshes are identical. Further simplify the asset by having left and right wheel reference the same mesh. Select `Visuals/left_wheel` and rename it to `Visuals/wheel`.

3. Delete `Visuals/right_wheel`. Verify that the Jetbot wheel disappears.

4. Select `Jetbot_Sim/right_wheel/Visuals`.

5. Under the References section of the **Property** panel, replace the reference Prim Path from `/Visuals/right_wheel` to `/Visuals/wheel`.

   At this point, all meshes are still considered unique elements because the assets are only defined as a reference.

6. To leverage memory savings, shift-select all Visuals prims under `/Jetbot_Sim` and check **Instanceable** in the Property panel.

7. On the Visuals prims, notice the reference icon now has a blue “I” on it. This indicates they are instantiable meshes and effectively applying any memory savings.

8. Save the file with CTRL+S.

**Note**

The finished USD with all mesh merges and scenegraph instancing is available for you at `Isaac Sim/Samples/Rigging/Jetbot/Jetbot_Optimized/Jetbot_optimized_final.usd`.

## Other Considerations

- **Minimize Number of Lights**: Each light negatively impacts the performance of the rendering. By default, if the scene has more than 10 lights, the rendering reverts to sample-based lighting to avoid severe slowdown in performance.
- **Reduce Translucent Materials**: Each translucent material generates a larger performance bottleneck than the default OmniPBR material.
- **Optimize Physics Performance**: Search for simulation aspects that you can modify to reduce computational cost. Typically, colliders have high computational costs. The more basic that you can make a collision shape, the more performant the simulation behaves. Reducing the number of contact points can also bring huge performance benefits. Tuning this can take several experiments to achieve the best precision versus performance point for your situation.
- **Approximate Wheel Colliders**: If you have a wheel collider, consider using a simple cylinder or sphere collider instead of a mesh collider. This can significantly improve performance and allows the robot to drive smoothly over terrains.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/tutorial_franka_system_identification | Tutorial 14: System Identification of a Franka -->

# Tutorial 14: System Identification of a Franka

Tutorial

**Note**

The System Identification extension is in beta. Its workflow, run contracts, exported run specifications, and APIs are not guaranteed to stay future compatible.

This tutorial runs a reproducible, free-space system-identification experiment for a fixed-base Franka Panda, from start to finish in the System Identification window. To make the optimization behavior visible, it begins with a deliberately over-frictional working asset. The source asset is preserved; only a separate tutorial overlay is degraded.

The example uses recorded MCAP telemetry, a measured command offset, separate training and validation motions, Newton MuJoCo rollouts, and CMA-ES. You select the robot, choose the friction parameters, load and segment the recording, run the solve, and review the held-out results in the window. You then save the tuned stage and replay it in a new process.

**The walkthrough follows the same progression: reference excitation and telemetry on the left, the deliberately poor initial model in orange, and the identified candidate in green.**

After completing this tutorial, you will be able to:

- Construct a controlled poor initialization without modifying a source asset.
- Select a robot and a simulation engine, and validate each setup step.
- Reduce the parameter selection to one bounded family.
- Load telemetry, correct a measured command offset, and define training and validation segments.
- Configure the optimizer and the residual weights, and run a solve.
- Read the held-out validation, the parameter changes, and their confidence.
- Export the report and the run specification, save the tuned stage, and replay it in a new process.
- Interpret predictive improvement without overstating physical identifiability.

For the complete feature reference, see [System Identification Extension](Robot_Setup.md).

*45-60 minute tutorial, including about 20 minutes of optimization time*

## Reference outcome

The tutorial authors an excessive 3.0 N*m of Newton joint friction on all seven arm joints in a working overlay before fitting. The reference solve lowers the friction of joints 1, 2, 4, and 6 to between 0.09 and 0.29 N*m and the friction of joints 3, 5, and 7 to between 0.94 and 1.04 N*m.

On the held-out validation segment, the normalized cost is 46.0% lower. The pooled position, velocity, and effort RMSE improve by 14.7%, 7.9%, and 26.7%. Of the 21 per-joint errors, 15 improve and 1 gets worse, by 2%.

This is a stress-test initialization, not a recommended engineering prior. The result is a better predictive model for this recording, not a measurement of physical joint friction.

**Note**

Your numbers will differ from the reference run. GPU rollouts are not bit-reproducible, and the optimizer amplifies small differences over its 48 generations: another run of this setup ended at a cost of 123.4 where the reference run reached 120.7. Judge your own run by the held-out validation and the confidence of each parameter.

## Prerequisites

- An NVIDIA Isaac Sim packaged build or a built source checkout with the System Identification extension.

- A CUDA-capable GPU for the Newton MuJoCo population rollout.

- The packaged Franka tutorial at `Isaac/Samples/SystemIdentification/franka_sysid_tutorial/` relative to the asset root. This tutorial uses these files:
  - Stage: `assets/franka_poor_seed.usda`, which references the packaged source asset `assets/franka.usda`. Copy both, with the `payloads` and `textures` directories.
  - MCAP recording: `data/bag_0.mcap`.
  - Topic mapping: `data/franka_sysid_topic_map.yaml`.
  - Collection manifest: `data/collection_manifest.json`.
  - Reference run specification: `config/franka_friction_run_spec.json`.
  - Reference results: `results/poor_seed_baseline.json`, `results/franka_friction_report.json`, `results/franka_friction_provenance.json`, and `results/franka_candidate_replay.json`, each with its validation plots.

  The fixed-base stage articulation resolves to `/World/envs/env_0/panda_instanceable`.

The reference recording contains 9,439 samples for seven arm joints at approximately 30 Hz. It provides joint position, velocity, command, and link-side torque.

**Note**

- The numbers in this tutorial describe one reference run on an NVIDIA GeForce RTX 4090. Expect small differences on other hardware.
- The packaged `config` and `results` files come from an earlier run of the same steps, so their values differ slightly from the tables here. Use them as references to compare your own run with.
- The packaged run specification is the one the window exports in [Postprocessing](Robot_Setup.md), with paths relative to `config` and with USD writeback cleared.

**Important**

System Identification consumes excitation data; it does not generate or certify safe robot commands. Validate joint, velocity, acceleration, effort, collision, and workspace limits before executing a trajectory on hardware. See [Trajectory generation and excitation](Robot_Setup.md) for external experiment-design resources.

## Preprocessing

Set up the files, the extension, the stage, and the window before you start the five steps.

### Set up the working directory

1. Copy the complete `Isaac/Samples/SystemIdentification/franka_sysid_tutorial/` directory to a local working directory and preserve its subdirectory layout. Do not modify the Samples originals.
2. Add one empty `runs` subdirectory.

This tutorial refers to that working directory as `C:\sysid_tutorial` on Windows and `~/sysid_tutorial` on Linux:

```text
sysid_tutorial/
|-- assets/    franka_poor_seed.usda, franka.usda   (packaged inputs)
|-- config/    franka_friction_run_spec.json        (packaged reference)
|-- data/      bag_0.mcap, topic map, manifest      (packaged inputs)
|-- results/   baseline, report, provenance, replay (packaged references)
`-- runs/      the headless replay report
```

### Enable the extension

1. Open **Window > Extensions**.
2. Search for **system identification**.
3. Enable `isaacsim.robot_setup.sysid.ui`. It automatically enables the `isaacsim.robot_setup.sysid` backend.

### Open the deliberately poor working asset

Open `assets/franka_poor_seed.usda` from your working directory. The **Robot** step validates its articulation.

`franka_poor_seed.usda` is a thin overlay that references the packaged `assets/franka.usda` without editing it:

- It selects the Newton physics variant and raises the friction of all seven arm joints to 3.0 N*m. The source asset authors no Newton joint friction, so the joints would otherwise run at the solver default.
- It leaves armature, masses, and inertias untouched, which isolates the injected error to the single family the tutorial optimizes.
- It authors the controller that produced the recording. USD angular drives store gains per degree, so the authored values are approximately 6.981317 and 1.396263.
- Its `rootJoint` is a fixed joint from the world to `panda_link0`.

| Property | Source asset `franka.usda` | Poor working overlay |
| --- | --- | --- |
| Joint 1-7 Newton friction | Not authored | 3.0 N*m |
| Joint 1-7 drive stiffness and damping | Source values | 400 N*m/rad and 80 N*m*s/rad |
| Other physical properties | Unchanged | Unchanged |

**Note**

- The seed is large on purpose. At the stage’s 2 ms Newton timestep, a smaller error such as 1.0 N*m changes the simulated response only slightly, and fitting it improves the held-out errors by a few percent. At 3.0 N*m the injected error clearly exceeds the model’s other error.
- Friction is authored as `newton:friction` under `NewtonJointAPI`. Both the Newton solver and System Identification read that attribute; a plain `jointFriction` value is inert to both.
- The poor seed stays numerically stable, and its excess friction creates a measurable trajectory and torque mismatch. Degrading one family, instead of several coupled ones, keeps the cause of the initial error known.

### Open the System Identification window

With `isaacsim.robot_setup.sysid.ui` enabled, open **Tools** > **Robotics** > **Asset Editors** > **System Identification**. The window is a five-step workflow:

- **1. Robot**, **2. Parameters**, and **3. Motion Data** set up the run. Each ends with a **Validation Check** list and a **Validate** button.
- **4. Solve** checks the complete setup and runs the optimizer.
- **5. Results** shows the held-out validation and the parameter changes.

Work through the steps in order. A step opens only after every step before it is validated. Select a step from the tab strip at the top of the window, or use **Back** and **Next** at the bottom.

## Step 1: Robot

Select the robot and the simulation engine:

1. Set **Robot Prim Path** to `/World/envs/env_0/panda_instanceable`. The field defaults to `/World/envs/env_0`, which is the environment prim rather than the articulation, so enter the full path.

2. Under **Engine Selection**, set **Simulation Engine** to `Newton - MuJoCo`. The **Newton - MuJoCo Settings** section appears below. Choose the engine before you configure the rest of the run: changing it clears the validation of every step and decides which parameters the **Parameters** step offers.

3. Set the Newton rollout controls:

   | Setting | Value |
   | --- | --- |
   | **Control Algorithm** | Proportional-Derivative (PD) |
   | **Feedforward** | `Inverse Dynamics` |
   | **Effort Clamp** | `Max Effort` |
   | **Device** | GPU |
   | **CUDA Graph Capture** | Selected |

4. Select **Validate**.

**The **Robot** step after validation. The button reads **Validated**, and **Next** is available.**

The **Validation Check** list reports `Pass 4`: the robot is a valid articulation, it has 9 joints and 11 links, the engine is configured, and the solver supports the robot and simulation settings.

**Important**

**Simulation Engine does not change the physics of the running application.** Selecting `Newton - MuJoCo` does not migrate your stage to Newton, does not rewrite the stage’s `PhysicsScene`, and does not alter how the robot behaves when you press **Play**. The setting controls which engine the System Identification job simulates its candidate parameters on, in this window and in the run specification you export in [Postprocessing](Robot_Setup.md).

**Note**

Newton MuJoCo runs its own rollouts, so the application timeline does not need to play. It evaluates a batch of candidates in each rollout. The first rollouts of a solve run uncaptured and take the longest. With **CUDA Graph Capture** selected, later rollouts of the same shape replay a captured graph and run much faster.

## Step 2: Parameters

Select **Next** to open **2. Parameters**. A new session includes every supported parameter of every joint and link except the joint limit scales. This tutorial identifies one family, so reduce the selection to the friction of the seven arm joints.

### Exclude the links

1. Select the **Mass** tab.
2. Select the check box in the header of the **Links** list to check every link.
3. Select **Mute Link for Identification**.

**Muted links are dimmed in the list and take no part in the solve.**

### Select the joint friction

1. Select the **Joints** tab.
2. Check `panda_finger_joint1` and `panda_finger_joint2`, then select **Mute Joint for Identification**. The recording covers the seven arm joints only.
3. Clear the two finger joints and check `panda_joint1` through `panda_joint7`. The editor reads **7 Selected Joints**, and an edit now applies to all seven.
4. Under **Joint Dynamics**, leave **Friction Scale** selected and clear **Armature**.
5. Under **Drive Gains**, clear **Stiffness Scale** and **Damping Scale**.
6. On the **Friction Scale** row, set **Max** to `1.5`, **Min** to `0.03`, and **Initial** to `1.0`.
7. Select **Validate**.

| Parameter | Count | Initial | Min | Max |
| --- | --- | --- | --- | --- |
| Friction Scale | 7 | 1.0 | 0.03 | 1.5 |

**The seven arm joints share one **Friction Scale** edit. The **Joint Limits** rows are locked because Newton MuJoCo does not identify joint limits.**

Confirm that the **Validation Check** list reports `7 parameters are included` and `7 parameters are ready for the solver`.

Do not add stiffness, damping, or armature to this first phase because the window permits it. Coupled families make a larger numerical improvement harder to interpret and no longer match the controlled error of the poor seed.

**Note**

**Friction Scale** multiplies the friction authored on the stage. The scale 1.0 is the 3.0 N*m of the poor-seed overlay, so the bounds correspond to 0.09-4.5 N*m on this working asset.

## Step 3: Motion Data

Select **Next** to open **3. Motion Data**. Load the recording, correct its command timing, and reserve a segment for validation.

### Load the recording

Under **Source**:

1. Set **Source Type** to `MCAP`.
2. Set **Motion Data** to your local copy of `data/bag_0.mcap`.
3. Set **Motion Data Mapping** to `data/franka_sysid_topic_map.yaml`.
4. Set **Segment Definition** to `data/collection_manifest.json`.
5. Select **Load Data**.

The **Segment Timeline** shows one training segment, `Train 1`, that spans the whole 314.60 second recording. The **Robot Viewport** poses the robot from the recording at the playhead. Select the play button under the timeline to preview the motion.

**A new recording loads as one training segment. The summary above the timeline reports the segment count, the command offset, and the recording span.**

### Correct the command timing

Select **Validate**. Two checks fail:

- **Command alignment invalid** reports `The measured response trails the command by 0.536 sec. Set Command Offset to 0.53607.`
- **Validation holdout missing** reports that no segment is reserved to validate the fitted result. The next section resolves it.

Set **Command Offset** under the timeline to `0.53607`. The recording reloads with the commands shifted, and the summary above the timeline reads `Offset 0.54 sec`.

**Note**

**Command Offset** corrects the recorded series before fitting. Actuator command delay changes the simulated model, and this tutorial does not identify it. Applying both to the same logging offset would double-count the effect.

### Separate training and validation

The packaged recording ships a collection manifest but no phase events, so you define the two tutorial motions yourself. Segment times are seconds from the start of the recording.

1. Select the `Train 1` segment in the timeline.

2. Type `270` in the time field next to **Split at playhead**, then select **Split at playhead**. The segment divides into `Train 1 A` and `Train 1 B`.

3. Select `Train 1 B` and set **Data Use** to **Validation**.

4. Select each segment in turn and set its fields under **Selected Motion Segment**:

   | Name | Data Use | Tag | Start | End |
   | --- | --- | --- | --- | --- |
   | `Multisine Train` | Training | `sine` | 234.1021 | 257.8228 |
   | `Multisine Validation` | Validation | `sine` | 286.5016 | 313.8752 |

5. Select **Validate**.

**The training segment lasts 23.72 seconds and the validation segment lasts 27.37 seconds. The **Validation Check** list reports `Pass 11`.**

**Note**

- The training multisine contributes to the optimizer. The validation multisine is withheld from optimization and is used to judge the result.
- Both motions exercise all seven joints, but they do not guarantee that every selected physical parameter is independently identifiable.
- The last check, **Data and identifiability**, confirms that the included parameters can be identified from the training segments. It runs only when the earlier steps are validated.

## Step 4: Solve

Select **Next** to open **4. Solve**. The **Readiness** section checks the complete setup when the step opens and after every change.

### Configure the solve

Under **Optimization** and **Solver Settings**, set:

| Section | Setting | Value |
| --- | --- | --- |
| **Optimization** | **Optimizer** | CMA-ES |
| **Optimization** | **Max Iterations** | 48 |
| **Optimization** | **Max Rollout Steps** | 800 |
| **Solver Settings** > **CMA-ES** | **Initial Step Size** | 0.2 |
| **Solver Settings** > **CMA-ES** | **Batch Size** | 16 |
| **Solver Settings** > **CMA-ES** | **Seed** | 20260730 |
| **Solver Settings** > **Sampling** | **Resampling** | Auto |
| **Solver Settings** > **Residual Weights** | **Position** | 1.0 |
| **Solver Settings** > **Residual Weights** | **Velocity** | 1.0 |
| **Solver Settings** > **Residual Weights** | **Effort** | 0.01 |

Under **Outputs**, leave all four options selected. **Apply Optimized Parameters to USD** authors the identified values in the open stage when the solve completes. Nothing reaches disk until you save the stage in [Postprocessing](Robot_Setup.md).

**Note**

- **Max Rollout Steps** counts recording samples for a Newton rollout. The 800-sample limit covers all 711 samples of the training segment and the first 800 samples of the validation segment, which is 26.6 of its 27.37 seconds.
- **Resampling** stays at **Auto** because the recording has small timestamp jitter and Newton MuJoCo needs evenly spaced samples. **Auto** places each segment on an even grid at the recording’s 30 Hz rate. **Off** uses the recorded timestamps as they are, and the solve does not start with this recording.
- **Effort** is 0 by default, which fits position and velocity only. With the inverse-dynamics feedforward and the PD controller holding the arm on its trajectory, joint friction shows mainly in the joint effort. The weight is small because effort errors, in N*m, are much larger numbers than position and velocity errors.

****Readiness** reads `The setup passed the check. 1 training and 1 validation segment(s).` and **Solve Progress** reads `Ready to solve.`**

Changing **Max Rollout Steps**, **Resampling**, or a residual weight repeats the readiness check. The CMA-ES settings do not.

### Run the solve

Select **Start Solve**. **Solve Progress** reports the current generation and its cost, and the **Cost per Iteration** chart appears below the buttons from the second generation on. Select **Cancel** to stop a running solve.

The solve runs in four phases:

1. Evaluate the authored values.
2. Run 48 CMA-ES generations.
3. Replay the result on the validation segment.
4. Estimate how well each parameter is constrained.

**Note**

The reference run took about 22 minutes on an NVIDIA GeForce RTX 4090. The window does not respond while the first, uncaptured rollouts run, which takes several minutes, and again during the validation and confidence rollouts at the end. In between, each generation took about 10 seconds.

**The training cost falls from 186.0 in the first generation to 120.7 in the last. Most of the drop happens in the first 15 generations.**

When the solve completes, **Solve Progress** reads `Solve completed: cost 1.206653e+02; parameters written to the stage; save the stage to keep them.` in the reference run; the cost in your run differs. Select **View Results**.

## Step 5: Results

**5. Results** opens with the outcome and the evidence behind it.

### Read the held-out validation

**Status** reads `Complete`, and **Result** names `Held-out validation` as its source, so the numbers below describe the validation segment that the optimizer never saw.

**Each cell reads untuned RMSE, tuned RMSE, and the percentage change. Green cells improved and red cells got worse.**

The **Validation** summary reads `Multisine Validation: 15 of 21 joint errors improved on held-out data, 1 got worse.` Each joint has three errors, one per channel, so the seven joints have 21 in total. The table compares the authored values with the identified values on the same segment:

| Joint | Position RMSE (deg) | Velocity RMSE (deg/s) | Effort RMSE (N*m) |
| --- | --- | --- | --- |
| `panda_joint1` | 0.2993 to 0.2993 (0%) | 0.7392 to 0.7369 (0%) | 2.508 to 0.843 (-66%) |
| `panda_joint2` | 0.427 to 0.1354 (-68%) | 0.6132 to 0.2911 (-53%) | 3.216 to 3.072 (-4%) |
| `panda_joint3` | 0.5275 to 0.5275 (0%) | 1.301 to 1.3 (0%) | 2.155 to 1.024 (-52%) |
| `panda_joint4` | 0.5014 to 0.241 (-52%) | 0.9357 to 0.5189 (-45%) | 3.121 to 2.849 (-9%) |
| `panda_joint5` | 0.6333 to 0.5932 (-6%) | 2.075 to 2.112 (+2%) | 2.845 to 2.32 (-18%) |
| `panda_joint6` | 0.2672 to 0.2058 (-23%) | 1.33 to 0.526 (-60%) | 4.059 to 1.92 (-53%) |
| `panda_joint7` | 0.6014 to 0.5926 (-1%) | 2.235 to 2.24 (0%) | 2.854 to 2.421 (-15%) |

Read the table by channel. Like every figure in this step, these are the values of the reference run:

- **Effort** improves on every joint, by 52% to 66% on joints 1, 3, and 6. This is the channel that shows friction most directly.
- **Position** and **velocity** improve most on joints 2, 4, and 6, by 23% to 68%.
- Joint 5 velocity is the one error that gets worse, by 2%. A change of less than 1%, such as joint 7 velocity, is not counted as better or worse.

The **Result** section reports the pooled errors of the tuned stage: `Position RMSE 7.195e-03, velocity RMSE 2.317e-02`, in radians and radians per second.

Inspect the time series as well as the table. Under the table, select **Position**, **Velocity**, or **Effort**, and select joint names to show or hide them. The chart overlays the **Measured**, **Untuned**, and **Tuned** signals. Look for phase error, bias, and localized divergence that an aggregate RMSE can hide.

### Read the parameter changes

Scroll to **Parameter Changes** and select each parameter to read its **Initial Value**, **Final Value**, **Delta**, and **Confidence**:

| Parameter | Initial Value | Final Value | Delta | Confidence |
| --- | --- | --- | --- | --- |
| Joint 1 - Friction | 1 | 0.098138 | -0.902 | Weakly constrained |
| Joint 2 - Friction | 1 | 0.036993 | -0.963 | Well constrained |
| Joint 3 - Friction | 1 | 0.31243 | -0.688 | Weakly constrained |
| Joint 4 - Friction | 1 | 0.03 | -0.97 | Bound limited |
| Joint 5 - Friction | 1 | 0.34415 | -0.656 | Well constrained |
| Joint 6 - Friction | 1 | 0.031166 | -0.969 | Bound limited |
| Joint 7 - Friction | 1 | 0.34716 | -0.653 | Well constrained |

****Parameter Changes** lists the seven friction scales. **Export Run Spec** and **Export Report** sit below the list.**

Every friction scale drops well below the seed. The values are scales of the 3.0 N*m seed, so the identified friction is about 0.29, 0.11, 0.94, 0.09, 1.03, 0.09, and 1.04 N*m for joints 1 through 7. Read the result together with the validation table and the confidence:

- Joints 1, 2, 4, and 6 settle between 0.09 and 0.29 N*m, and joints 3, 5, and 7 settle near 1 N*m. The held-out errors of all seven joints improve in at least one channel, so the direction of every change is supported by data the optimizer did not see.
- Joints 4 and 6 are **Bound limited**: joint 4 stopped at the 0.03 lower bound and joint 6 just above it. Extend the search range and solve again before you interpret their values.
- Joints 2, 5, and 7 are **Well constrained**, and joints 1 and 3 are **Weakly constrained**.

**Note**

The confidence is a local sensitivity of the cost to one parameter at a time, not a confidence interval. For a weakly constrained parameter the cost is flat near the optimum, so nearby friction values fit this recording almost as well. The verdict of a parameter can change between runs.

**Warning**

A better fit is not a measurement. The recording carries no authored friction value for the optimizer to rediscover, and the 3.0 N*m seed is deliberately excessive. Treat the result as a better predictive model for this recording, and treat any confidence other than **Well constrained** as uncertainty.

## Postprocessing

After the five steps, keep the result, confirm that the saved file carries it, and plan the next phase.

### Export the run and save the tuned stage

The solve authored the identified values in the open stage, in its root layer. They are not on disk yet. Export the run before you save, so the report and the run specification are on disk next to the stage you are about to write.

1. On **5. Results**, select **Export Report**. The window writes `data/bag_0_sysid_report.json` and five `sysid_validation_*.png` plots next to the recording.
2. Select **Export Run Spec**. The window writes `data/bag_0_sysid_run_spec.json`, which the headless tools accept.
3. Select **File** > **Save As** and save the stage as `franka_friction_candidate.usda` in the `assets` directory of your working directory, next to `franka_poor_seed.usda`. Saving under a new name keeps the poor seed for comparison, and saving in the same directory keeps the reference to `franka.usda` valid.

**Note**

- The report holds the paired untuned and tuned validation metrics, the selected parameter vector, and the parameter confidence.
- With **Export Provenance JSON Sidecar** selected, the solve also wrote `data/bag_0_sysid_provenance.json` when it completed.
- **Save As** reopens the saved stage. It holds the same robot, so the window keeps the validated steps and the results.

Keep the source asset, the poor seed, the candidate stage, the recording, the topic mapping, the run specification, the report, and the provenance sidecar together. These records make it possible to reproduce a fit and to explain where an asset’s values came from.

### Replay the saved stage in a new process

The results in the window compare the authored and the identified values in the process that solved them. That is valid evidence for selecting a candidate. It is not evidence that the saved file composes the identified values. Reload the saved stage in a new process and evaluate it with the exported run specification.

Use the run specification exported in the previous section and the saved candidate stage. Keep the recording, topic mapping, collection manifest, and referenced USD files available at the paths recorded in the run specification and stage. Create the local `runs` directory if it does not exist.

Choose the commands for your installation. Run packaged-build commands from the directory containing `python.sh` (Linux) or `python.bat` (Windows). Run source-checkout commands from the repository root. The Windows commands use PowerShell.

**Packaged build**

**Linux**

```bash
./python.sh \
    exts/isaacsim.robot_setup.sysid/tools/headless_sysid_analyze.py \
    --run-spec ~/sysid_tutorial/data/bag_0_sysid_run_spec.json \
    --stage ~/sysid_tutorial/assets/franka_friction_candidate.usda \
    --result-json ~/sysid_tutorial/runs/franka_friction_candidate_replay.json \
    --mode baseline
```

**Windows**

```powershell
.\python.bat `
    exts\isaacsim.robot_setup.sysid\tools\headless_sysid_analyze.py `
    --run-spec C:\sysid_tutorial\data\bag_0_sysid_run_spec.json `
    --stage C:\sysid_tutorial\assets\franka_friction_candidate.usda `
    --result-json C:\sysid_tutorial\runs\franka_friction_candidate_replay.json `
    --mode baseline
```

**Source checkout**

**Linux**

```bash
./_build/linux-x86_64/release/python.sh \
    source/extensions/isaacsim.robot_setup.sysid/tools/headless_sysid_analyze.py \
    --run-spec ~/sysid_tutorial/data/bag_0_sysid_run_spec.json \
    --stage ~/sysid_tutorial/assets/franka_friction_candidate.usda \
    --result-json ~/sysid_tutorial/runs/franka_friction_candidate_replay.json \
    --mode baseline
```

**Windows**

```powershell
.\_build\windows-x86_64\release\python.bat `
    source\extensions\isaacsim.robot_setup.sysid\tools\headless_sysid_analyze.py `
    --run-spec C:\sysid_tutorial\data\bag_0_sysid_run_spec.json `
    --stage C:\sysid_tutorial\assets\franka_friction_candidate.usda `
    --result-json C:\sysid_tutorial\runs\franka_friction_candidate_replay.json `
    --mode baseline
```

**Note**

The run specification stores friction as a scale of the value authored on the stage. The baseline mode evaluates a scale of 1.0, so against the candidate stage it evaluates the saved friction values.

The analyzer writes the report and a `franka_friction_candidate_replay_artifacts` directory with the validation plots. The reference replay took about 10 minutes. Compare its `baseline.validation` summary with the untuned and tuned validation summaries in `data/bag_0_sysid_report.json`:

| Held-out metric | Poor seed, in the window | Tuned, in the window | Saved stage, new process |
| --- | --- | --- | --- |
| Normalized cost | 0.015280 | 0.008244 | 0.008377 |
| Position RMSE | 0.008437 rad | 0.007195 rad | 0.007237 rad |
| Velocity RMSE | 0.025175 rad/s | 0.023174 rad/s | 0.023416 rad/s |
| Effort RMSE | 3.0173 N*m | 2.2117 N*m | 2.2293 N*m |

The saved stage reproduces the tuned result to within about 1.6% in every metric and stays far better than the poor seed in every metric. The two evaluations are not bit-identical, so compare them with a declared tolerance. A replay that returns the poor-seed numbers means the saved file does not carry the identified values.

To evaluate the starting point the same way, run the command again with `--stage ~/sysid_tutorial/assets/franka_poor_seed.usda` and a different `--result-json`. The packaged `results/poor_seed_baseline.json` and `results/franka_candidate_replay.json` hold both evaluations. The headless starting point differs from the window’s by under 1%.

### Decide what to identify next

The friction phase leaves structured effort error on several joints. Use that residual to form one new, testable phase instead of opening every available parameter at once.

To continue in the window from the saved candidate:

1. Open `assets/franka_friction_candidate.usda` and validate **1. Robot**.
2. On **2. Parameters**, check the seven arm joints, clear **Friction Scale**, and select one other family with narrow bounds, such as **Damping Scale** from 0.5 to 1.5. Select **Validate**.
3. Validate **3. Motion Data**.
4. On **4. Solve**, change the CMA-ES **Seed**, then select **Start Solve**.

**Note**

For drive damping, **3. Motion Data** adds the warning `Identifiability could not be assessed` for the seven damping parameters. The analytical check ranks parameters by their effect on joint effort along the recorded trajectory, and drive damping does not appear there. The warning does not block the solve.

Each phase starts from the stage the previous phase saved, so its scales are relative to the values identified so far. Declare the acceptance gate before you solve, for example a minimum effort improvement with a limit on any position or velocity regression, and keep both stages. Promotion never requires overwriting the earlier accepted result.

Do not open armature, link mass, center of mass, and inertia together on the same data. These families can explain overlapping acceleration-dependent residuals. Collect independently designed motions instead: slow or static configurations for gravity terms, acceleration-rich segments for inertial terms, and a separate set of held-out frequencies.

For a separate known-truth algorithm and backend check, run [Tutorial 15: Validate System Identification with Sim-to-Sim Recovery](Robot_Setup.md). That tutorial uses a simple double pendulum and transfers a Newton-recovered model into an NVIDIA Isaac Sim PhysX stage. It complements this recorded-data walkthrough; it does not turn the Franka fit into a known-truth result.

## Troubleshooting

****Gravity feedforward does not support joint type …****

The message names the Newton joint type and its model joint index, counted from `0` at the root joint in articulation order. Feedforward supports revolute, prismatic, and fixed joints on a fixed base. Newton imports a fully locked generic USD joint as a `D6` joint with no free coordinates, which is treated as fixed. A `FREE` root means the robot is floating-base, and `BALL` or partly locked `D6` joints are not supported. Fix the named joint on the stage, or set **Feedforward** on the **Robot** step (`simulation.newton.feedforward`) to `None` for that articulation.

****Readiness reports that Newton MuJoCo needs evenly spaced timestamps****

**Resampling** is **Off** and the recording has timestamp jitter. Set **Resampling** to **Auto** on the **Solve** step.

****A step is dimmed and cannot be opened****

A step opens only after every step before it shows **Validated**. Changing a setting clears the validation of its step and the steps after it. Opening a stage clears every validation.

****Newton MuJoCo rollout diverged** or `cudaErrorIllegalAddress` **(CUDA error 700)****

MuJoCo integrates drive stiffness explicitly. When a drive is too stiff for the inertia it moves, the rollout runs away within a few samples. Each candidate world is checked after every physics step; a diverged world is reset to its initial state and scored as an invalid candidate. If every world in a batch diverges, the rollout fails, and the message reports the stiffest drive, its joint path, and a minimum `simulation.newton.mujoco_substeps`, a run-specification setting. Before raising the substep count, check the asset itself. USD angular drive stiffness is per degree, so a gain meant per radian is about 57 times too stiff. Implausibly small link inertias and missing joint armature lower the stable step as well. A CUDA error 700 with an older build has the same cause.

****A headless tool printed an error but the shell reported success****

Older builds discarded the tool’s exit status when shutting down NVIDIA Isaac Sim. The headless SysID tools now return a nonzero status when the run fails, so scripts can rely on the exit code.

## Summary

This tutorial covered:

- **Preprocessing**: creating a controlled over-frictional working asset without modifying the source.
- **Robot**: selecting the robot and the Newton MuJoCo engine, and validating each setup step.
- **Parameters**: reducing the selection to seven bounded friction scales.
- **Motion Data**: correcting a measured 0.536 second command offset and separating a training multisine from a held-out validation multisine.
- **Solve**: weighting joint effort in the cost so that friction is constrained, running the solve, and reading the cost per iteration.
- **Results**: reading held-out validation, parameter changes, and confidence.
- **Postprocessing**: exporting the report and run specification, saving the tuned stage, replaying it in a new process, and separating predictive fit quality from physical identifiability and known-truth validation.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup_tutorials/tutorial_system_identification_simsim | Tutorial 15: Validate System Identification with Sim-to-Sim Recovery -->

# Tutorial 15: Validate System Identification with Sim-to-Sim Recovery

Tutorial

This tutorial runs a known-truth recovery experiment using the double-pendulum sample assets under `Isaac/Samples/SystemIdentification/double_pendulum_sysid_tutorial/`. The sim-to-sim tool generates synthetic telemetry from deliberately perturbed parameters, runs the preflight and optimizer from nominal values, and scores the recovered parameters against the injected truth.

Known-truth recovery is stronger than checking trajectory RMSE alone. It fails when a parameter is mapped to the wrong joint, applied with the wrong scale, or hidden by parameter coupling even when the fitted trajectory looks plausible.

For the extension workflow and backend reference, see [System Identification Extension](Robot_Setup.md).

*About 10 minutes after first-time shader and Newton-kernel compilation*

## What this test proves

The runnable command performs three phases in one headless NVIDIA Isaac Sim process:

1. **Generate:** import the supplied USDA, apply a deterministic truth vector, replay two multisine chunks, add seeded sensor noise, and write canonical CSV telemetry.
2. **Identify:** start from nominal parameter scales and run the normal RunSpec preflight, preparation, and differentiable Newton solve.
3. **Score:** compare the selected result with the injected truth and write independent per-family recovery gates.

The Samples folder also preserves a separate Newton-to-PhysX reference report. That report is reviewed later as supporting evidence; reproducing its target-runtime truth rollout is intentionally outside this tutorial.

A matched-solver pass validates the configured identification plumbing. It does not prove that the simulator matches a physical robot because generation and identification share the same model family. Use recorded validation data and deployment-representative motion after this test.

## Prerequisites

- A built NVIDIA Isaac Sim source checkout that contains the System Identification headless tools.
- `isaacsim.robot_setup.sysid.ui` enabled. Open **Window > Extensions**, search for **system identification**, and enable `isaacsim.robot_setup.sysid.ui`. The interactive extension automatically enables the `isaacsim.robot_setup.sysid` backend.

The double-pendulum sample directory is at `Isaac/Samples/SystemIdentification/double_pendulum_sysid_tutorial/` relative to the asset root. The paths below are relative to the sample directory.

- `assets/double_pendulum.usda`, a two-link articulation with two revolute joints.
- `data/double_pendulum_seed.csv`, a deterministic 100 Hz multisine trajectory.
- `data/double_pendulum_column_map.json`, the trajectory column mapping.
- `config/double_pendulum_base_spec.json`, a RunSpec with separate 200-sample training and validation chunks.
- `results/reference_simsim_report.json` and `results/reference_physx_transfer_report.json`, the reference reports.

Copy the entire sample directory to a local working directory. Keep its `assets`, `config`, `data`, and `results` subdirectories.

The differentiable Newton rollout is a headless backend. The extension UI can prepare and export a RunSpec, but the Featherstone gradient solve in this tutorial runs from the command line. CUDA graph capture is disabled in the supplied RunSpec so the tutorial’s matched-Featherstone reference remains uncaptured. This choice does not require disabling capture for a separate Newton MuJoCo population solve.

## Step 1: Inspect the example design

The example identifies four scale parameters from nominal value 1.0:

| Parameter | Initial | Injected truth | Bounds |
| --- | --- | --- | --- |
| Joint 1 stiffness | 1.0 | 0.85 | 0.5 to 1.5 |
| Joint 2 damping | 1.0 | 1.20 | 0.5 to 1.5 |
| Joint 1 friction | 1.0 | 1.40 | 0.5 to 1.8 |
| Global link mass | 1.0 | 1.08 | 0.8 to 1.3 |

The command trajectory combines 0.7 Hz, 1.9 Hz, and 3.1 Hz sinusoids with different amplitudes and signs on the two joints. This creates acceleration, velocity reversal, and coupled motion without driving the small articulation into its joint limits.

For your own mechanism, choose frequencies and amplitudes from the safe operating envelope rather than copying these numbers. The [MathWorks input-signal design reference](https://www.mathworks.com/help/ident/ref/idinput.html) covers multisine, PRBS, and band-limited excitation. Confirm joint limits, effort limits, collision clearance, temperature, and emergency-stop behavior before applying an excitation to hardware.

## Step 2: Run the supplied recovery

Set your working directory to the local copy that contains `config`, `assets`, `data`, and `results`. Copy the RunSpec from `config` to the working directory so its `assets/` and `data/` paths resolve from the directory containing the JSON file.

```powershell
$IsaacSimRoot = "C:\isaac-sim"
Push-Location C:\sysid_tutorial
Copy-Item config\double_pendulum_base_spec.json .

& "$IsaacSimRoot\_build\windows-x86_64\release\python.bat" `
    "$IsaacSimRoot\source\extensions\isaacsim.robot_setup.sysid\tools\headless_sysid_simsim.py" `
    --run-spec double_pendulum_base_spec.json `
    --output-dir results\local_matched_run `
    --generator-substeps 8 `
    --noise-position 0.0002 `
    --noise-velocity 0.002 `
    --noise-torque 0.005 `
    --seed 11
```

Keep `--output-dir` under your local working directory.

The explicit arguments and supplied RunSpec reproduce the reference settings:

- matched differentiable Featherstone generation and identification;
- 8 substeps at a 0.01 s telemetry interval;
- 80 Adam iterations at learning rate 0.03;
- position, velocity, and torque noise standard deviations of 0.0002 rad, 0.002 rad/s, and 0.005 N m;
- random seed 11.

The first launch can spend most of its time loading extensions and compiling kernels. During optimization, `accepted` means that iteration established a new best cost. A sequence of `rejected` lines is not an error: Adam continues updating and can improve again after an overshoot.

## Step 3: Inspect the supplied inputs

Inspect these Samples inputs before running (after copying them into your local working directory):

| Artifact | Interpretation |
| --- | --- |
| `config/double_pendulum_base_spec.json` | Complete RunSpec pointing to the USDA under `assets` and the seed trajectory under `data`. |
| `assets/double_pendulum.usda` | Self-contained two-link articulation used by both generator and identifier. |
| `data/double_pendulum_seed.csv` | Two-joint multisine commands and the initial position/velocity source used by the generator. |
| `data/double_pendulum_column_map.json` | Canonical column mapping and explicit `joint_0`, `joint_1` order. |

These files make the example inspectable and editable. Keep the Samples originals and reference reports unchanged and write experiments to a new local output directory.

## Step 4: Read the recovery artifacts

The local output directory contains:

| Artifact | Interpretation |
| --- | --- |
| `simsim_telemetry.csv` | Generated position, velocity, command, and link-side torque samples. |
| `simsim_column_map.json` | Mapping used by the production ingestion path. |
| `simsim_identify_spec.json` | Derived RunSpec whose chunk bounds match the generated samples and whose recording-only command alignment is zero. |
| `simsim_manifest.json` | Truth values, generator bridge, substeps, noise, seed, and generated chunk windows. |
| `simsim_report.json` | Recovered values, absolute and relative errors, gates, final cost, and overall verdict. |

The sample file `results/reference_simsim_report.json` preserves the published run independently of your local output.

The reference run produced:

| Parameter | Truth | Recovered | Relative error | Gate |
| --- | --- | --- | --- | --- |
| Joint 1 stiffness | 0.85 | 0.849612 | 0.046% | Pass |
| Joint 2 damping | 1.20 | 1.198056 | 0.162% | Pass |
| Joint 1 friction | 1.40 | 1.375371 | 1.76% | Pass |
| Global link mass | 1.08 | 1.079800 | 0.019% | Pass |

**All four parameters pass their independent recovery gates. The best weighted rollout cost falls from 16.74314 to 0.00148088 over 80 Adam iterations.**

Do not replace the parameter gates with a final-cost threshold. Cost units change with weights, sample counts, and trajectory duration; known-truth error answers whether the configured parameters were actually recovered.

## Step 5: Understand the diagnostic messages

The pre-solve check can label drive gains `unknown` and friction `weak` even though this matched known-truth run recovers them. The analytical identifiability check uses local torque regressors; the gradient optimizer also uses multi-step position and velocity response. Treat the two reports as complementary:

- the recovery gate is direct evidence for this injected truth and trajectory;
- the identifiability verdict warns how confidently the same parameter can be separated in a different or noisier experiment;
- a warning must not be rewritten as `identifiable` merely because a matched benchmark passed.

The generated response also appears delayed relative to the command because the closed-loop plant cannot move instantaneously. Do not apply the recording-oriented command-alignment suggestion to this synthetic CSV. The tool intentionally keeps `command_alignment_seconds = 0` because generator and identifier already share the canonical command clock.

## Step 6: Review the Newton-to-PhysX reference artifact

The sample file `results/reference_physx_transfer_report.json` records a separate experiment that created three PhysX rollouts over the 200-sample validation chunk:

1. the injected truth vector, which is the target-runtime reference;
2. the authored nominal vector;
3. the Newton-recovered vector.

Comparing the latter two against the PhysX truth rollout isolates parameter transfer from simulator trajectory parity. Newton and PhysX are not required to produce identical trajectories. They are required to interpret the transferred scale parameters consistently enough that the recovered PhysX replay moves toward the known PhysX plant.

The reference run produced:

| Signal | Nominal PhysX RMSE | Transferred PhysX RMSE | Reduction |
| --- | --- | --- | --- |
| Position | 0.0214477 rad | 0.0000647 rad | 99.70% |
| Velocity | 0.0956012 rad/s | 0.0002724 rad/s | 99.72% |
| Torque | 0.0558424 N m | 0.00021895 N m | 99.61% |

The Newton-recovered vector reduced all three held-out PhysX errors by more than 99.6% relative to the authored nominal vector. The report sets `passed = true` only when every reported held-out RMSE is lower after transfer. The artifact is supplied for review and is not regenerated by the tutorial command.

This is a known-truth parameter-transfer check, not a solver-parity measurement and not evidence that the same improvement will occur on hardware. Reproducing it requires independently generating and preserving the target-runtime truth rollout. Keeping that specialized experiment outside the public tutorial avoids adding a documentation-only execution mode to the extension.

For a cross-solver identification diagnostic that uses the existing tool, generate the telemetry with Newton MuJoCo and keep differentiable Featherstone as the identifier:

```powershell
& "$IsaacSimRoot\_build\windows-x86_64\release\python.bat" `
    "$IsaacSimRoot\source\extensions\isaacsim.robot_setup.sysid\tools\headless_sysid_simsim.py" `
    --run-spec double_pendulum_base_spec.json `
    --output-dir results\local_cross_solver_run `
    --generation-bridge mujoco `
    --noise-position 0.0002 `
    --noise-velocity 0.002 `
    --noise-torque 0.005 `
    --seed 11
```

The MuJoCo run is intentionally a separate question and is not expected to match the tight matched-Featherstone recovery errors.

## Step 7: Place sim-to-sim in the acceptance workflow

Use the checks in this order:

1. Run the supplied matched-solver recovery after mapping or parameter-application changes.
2. Recreate known-truth recovery on the intended robot and parameter phase.
3. Review the preserved known-truth Newton-to-PhysX transfer report.
4. Run cross-solver identification when model-family transfer matters.
5. Fit recorded data and require improvement on held-out chunks.
6. Run reload/writeback checks and, when CUDA graph capture is used, compare captured and uncaptured results with declared numerical tolerances.
7. Validate the saved USD on deployment-representative motions and contacts.

Newton MuJoCo resets its rollout-local warm-start, actuator-activation, applied-force, and control buffers before restoring the initial joint state on both paths. Capture can therefore remain enabled for repeated, fixed-shape optimization. Small floating-point differences can remain on the GPU, so do not require bitwise equality. Disable capture when the captured-versus-uncaptured difference exceeds the acceptance tolerance for the same RunSpec.

## Troubleshooting

### The USDA does not open

If the stage fails to open, check that the working RunSpec is beside the `assets` directory and that `stage.input_path` points to `assets/double_pendulum.usda` from the RunSpec location.

### Recovery reaches a bound

Confirm that the USD link transforms agree with the joint frames. An inconsistent initial assembly can produce saturated efforts while remaining syntactically valid USD. Then check parameter coupling, reduce the active set, or redesign the excitation before increasing iterations.

### The reference PhysX transfer reports a failure

First confirm that `results/reference_physx_transfer_report.json` and its checksum are unchanged and that it uses `reference = "isaac_sim_physx_known_truth"`. Comparing a PhysX rollout directly with a Newton-generated trajectory measures solver parity and can hide an otherwise valid parameter transfer. If reproducing the experiment independently, confirm timestep, joint order, actuator ownership, effort clamps, parameter bounds, and that all transferred families are supported by both bridges. Do not loosen the recovery gates solely to make the transfer report pass.

### The report says `confidence_verdict: unknown`

Recovery gates and post-solve confidence answer different questions. The example disables optional confidence analysis to keep the walkthrough focused and repeatable. The known-truth pass/fail verdict remains valid.

## Summary

This tutorial covered:

1. Running a portable double-pendulum known-truth recovery with the existing sim-to-sim tool and Samples assets under `Isaac/Samples/SystemIdentification/double_pendulum_sysid_tutorial/`.
2. Inspecting the valid supplied USDA, RunSpec, trajectory, and mapping.
3. Interpreting independent parameter gates and optimizer convergence.
4. Separating analytical identifiability warnings from direct recovery evidence.
5. Reviewing preserved Newton-to-PhysX known-truth parameter-transfer evidence.
6. Keeping parameter transfer distinct from solver parity.
7. Using cross-solver, recorded-data, parity, writeback, and task checks as a layered acceptance workflow.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup/asset_transformer_tutorials | Asset Transformer Tutorials -->

# Asset Transformer Tutorials

Tutorial

These tutorials walk through common Asset Transformer workflows step by step. Each tutorial builds on the previous one, so it is recommended to follow them in order.

For an in-depth explanation of the UI and concepts, refer to [Asset Transformer](Robot_Setup.md).

Open the Asset Transformer from **Tools > Robotics > Asset Transformer** before starting.

## Tutorial 1: Transform an Asset Using the Isaac Sim Structure Profile

This tutorial demonstrates how to transform a robot USD asset into the recommended Isaac Sim asset structure using the built-in **Isaac Sim Structure** profile.

### Prerequisites

- Access to the Evobot robot asset, either through the online asset catalog or a local asset pack. Its path relative to your configured asset root is `Isaac/Robots/Fraunhofer/Evobot/evobot.usd`. See [Isaac Sim Assets](Isaac_Sim_Assets.md) for asset-root configuration.

To locate Evobot, open **Window > Browsers > Content**, select your Isaac Sim asset root, and navigate to **Isaac > Robots > Fraunhofer > Evobot**. Open `evobot.usd` and use **Active Stage** in the transformer.

### Instructions

#### Select the Input Asset

1. In the **Input Section**, select **Active Stage** to transform the currently open stage, or select **Pick File** and enter the complete asset URL or browse to a local robot USD file.
2. Set the **Output Directory** to a writable folder where the transformed asset package will be saved (for example, `/tmp/my_robot_transformed/`).
3. Check **Load Restructured File** if you want the output file to open automatically after execution.

#### Load the Built-in Profile

1. In the **Actions Section**, click the **Load Preset** button.
2. From the recent presets menu, select **Isaac Sim Structure**.
3. The action list populates with all the rules defined in the Isaac Sim Structure profile.

1. Expand one or two rules in the action list to inspect their parameters. Each rule shows its **Rule Type**, **Destination**, and **Parameters**.

#### Execute the Transformation

1. Click **Execute Actions** in the Execute Section. The button is enabled when at least one action is enabled and an output directory is set.
2. Wait for the pipeline to complete. The console log displays progress for each rule.

#### Verify the Output

1. Since **Load Restructured File** was checked, the transformed asset opens automatically. Notice the loaded asset does not contain the ground plane anymore, as it was not in the default prim of the original robot asset. This is expected and desired.
2. Inspect the output folder structure. It should follow the [Isaac Sim Asset Structure](Asset_Structure.md):

```text
output_directory/
├── payloads/
│   ├── base.usd
│   ├── robot.usda
│   ├── geometries.usd
│   ├── instances.usda
│   ├── materials.usda
│   ├── Textures/
│   │   └── ...
│   └── Physics/
│       ├── physics.usda
│       ├── physx.usda
│       └── mujoco.usda
├── <asset_name>.usda          (interface layer)
└── transform_report.json
```

1. Inspect the robot prim structure, and verify that all meshes are now added through a reference, and the former looks scope is now empty, since all materials are now added to the materials.usda layer, and added through the meshes.
2. Inspect the default prim properties, and verify that there is a Variant set for the physics engine, with the physx variant selected.
3. Open `transform_report.json` to review per-rule execution logs and confirm all rules completed successfully.

## Convert a legacy PhysX robot to a self-contained package

Use this two-pass workflow for a PhysX-only USD robot, such as the Isaac Sim 5.1 ShadowHand. The first pass adds MuJoCo/Newton data to the existing PhysX asset; the second pass packages both physics variants and their dependencies.

1. Open the legacy robot USD and select it as the **Input Asset** in the Asset Transformer.
2. Set a writable **Output Directory** for the conversion pass. Click **Load Preset** and select **PhysX to MJC Conversion**. Verify that the action is **PhysxToMjcConversionRule**, then click **Execute Actions**.
3. Open the USD produced by the first pass. Set a different **Output Directory**, load the **Isaac Sim Structure** preset, and click **Execute Actions** again. Use this second output as the deliverable package.
4. Reopen the package’s interface USD from its final location. Check that its `payloads/Physics` directory contains `physics.usda`, `physx.usda`, and `mujoco.usda`, that each available Physics variant loads without missing references, and that meshes and textures resolve without the original asset directory.

Do not select **MjcToPhysxConversionRule** or **UrdfToMjcPhysxConversionRule** for a PhysX-only input: those rules convert MJCF or URDF data in the opposite direction or from a different source format. A completed transformation confirms the USD structure, not controller readiness. Review the per-rule log for actuators missing authored `mjc:gainPrm` or `mjc:biasPrm`; author gains appropriate to the robot and use the [Gain Tuner](Robot_Setup.md) to validate commanded motion before using the converted MuJoCo variant.

## Tutorial 2: Creating a New Profile

This tutorial demonstrates how to build a custom transformation profile from scratch. The example profile routes physics schemas and materials into dedicated layers, a common workflow for assets that do not need the full Isaac Sim Structure treatment.

### Instructions

#### Clear the Action List

1. Click **Clear All Actions** to start with an empty pipeline.
2. Expand the **Profile Settings** frame and fill in the metadata:
   - **Profile Name**: `My Custom Profile`
   - **Version**: `1.0`
   - **Base Name**: `base.usd`
   - **Flatten Source**: Leave unchecked unless your source asset has complex sublayer composition you want to flatten first.

#### Add a Schema Routing Rule

1. Click **Add Action** to add a new rule to the pipeline.
2. Expand the new action and set:
   - **Rule Type**: Search for `SchemaRoutingRule`, then select the row with **Rule Name** `SchemaRoutingRule` and **Package** `core`.
   - **Name**: `Route Physics Schemas`
   - **Destination**: `payloads/Physics`
   - **Parameters**:
     - `stage_name`: `physics.usda`
     - `schemas`: `["Physics*", "Newton*"]` (Click on the [+] button to add a new schema line per item in the list)

#### Add a Materials Routing Rule

1. Click **Add Action** again to add a second rule.
2. Expand it and set:
   - **Rule Type**: Search for `MaterialsRoutingRule`, then select the row with **Rule Name** `MaterialsRoutingRule` and **Package** `perf`.
   - **Name**: `Route Materials`
   - **Destination**: `payloads`
   - **Parameters**:
     - `materials_layer`: `materials.usda`
     - `textures_folder`: `Textures`
     - `deduplicate`: `true`
     - `download_textures`: `true`

#### Add a Geometry Deduplication Rule

1. Click **Add Action** one more time.
2. Expand and set:
   - **Rule Type**: Search for `GeometriesRoutingRule`, then select the row with **Rule Name** `GeometriesRoutingRule` and **Package** `perf`.
   - **Name**: `Deduplicate Geometries`
   - **Destination**: `payloads`
   - **Parameters**:
     - `geometries_layer`: `geometries.usd`
     - `instance_layer`: `instances.usda`
     - `deduplicate`: `true`
     - `save_base_as_usda`: `true`

#### Review the Pipeline

The action list now contains three rules in order:

1. Route Physics Schemas
2. Route Materials
3. Deduplicate Geometries

Verify execution order is correct. Drag actions to reorder if needed. Use the checkboxes to disable individual rules during testing.

**Note**

Rule execution order matters. Rules execute sequentially and each rule operates on the working stage as modified by the previous rule. Place schema routing rules before material and geometry rules so that schemas are separated before deduplication occurs.

## Tutorial 3: Saving a Profile

After building the custom profile in [Tutorial 2](Robot_Setup.md), save it for reuse.

### Instructions

1. Verify the profile metadata by expanding the **Profile Settings** frame. Confirm the **Profile Name**, **Version**, and other fields are correct.
2. Click the **Save Preset** button in the Actions Section.
3. In the file picker, navigate to the desired save location and enter a filename (for example, `my_custom_profile.json`).
4. Click **Save**.

The profile is saved as a JSON file and added to the recent presets list for quick loading in the future.

Verify the saved file by opening it in a text editor. The structure matches the [Rule Profile format](Robot_Setup.md):

```json
{
   "profile_name": "My Custom Profile",
   "version": "1.0",
   "rules": [
      {
         "name": "Route Physics Schemas",
         "type": "isaacsim.asset.transformer.rules.core.schemas.SchemaRoutingRule",
         "destination": "payloads/Physics",
         "params": {
         "schemas": [
            "Physics*",
            "Newton*"
         ],
         "ignore_schemas": [],
         "stage_name": "physics.usda",
         "prim_names": [
            ".*"
         ],
         "ignore_prim_names": []
         },
         "enabled": true
      },
      {
         "name": "Route Materials",
         "type": "isaacsim.asset.transformer.rules.perf.materials.MaterialsRoutingRule",
         "destination": "payloads",
         "params": {
         "scope": "/",
         "materials_layer": "materials.usda",
         "textures_folder": "Textures",
         "deduplicate": true,
         "download_textures": true
         },
         "enabled": true
      },
      {
         "name": "Deduplicate Geometries",
         "type": "isaacsim.asset.transformer.rules.perf.geometries.GeometriesRoutingRule",
         "destination": "payloads",
         "params": {
         "scope": "/",
         "geometries_layer": "geometries.usd",
         "instance_layer": "instances.usda",
         "deduplicate": true,
         "save_base_as_usda": true,
         "verbose": false
         },
         "enabled": true
      }
   ],
   "flatten_source": false,
   "base_name": "base.usd"
}
```

## Tutorial 4: Modifying a Rule Profile

This tutorial demonstrates how to load an existing profile, modify its rules and parameters, and re-save it. The example modifies the profile saved in [Tutorial 3](Robot_Setup.md) to add the Interface Connection Rule and change geometry deduplication settings.

### Instructions

#### Load the Existing Profile

1. Click **Load Preset** and select the `my_custom_profile.json` file saved previously. The action list populates with the three rules from Tutorial 3.

#### Add a New Rule

1. Click **Add Action** to add a fourth rule.
2. Expand it and set:
   - **Rule Type**: `Interface Connection Rule`
   - **Name**: `Connect Interfaces`
   - **Destination**: `payloads`
   - **Parameters**:
     - `Base Layer`: `payloads/base.usda`
     - `Base Connection Type`: `Reference`
     - `Generate Folder Variants`: `true`
     - `Payloads Folder`: `payloads`
     - `Custom Connections`: `[]`
     - `Default Variant Selections`: `{}`

#### Modify an Existing Rule

1. Expand the **Deduplicate Geometries** rule.
2. Change the `deduplicate` parameter from `true` to `false` to disable deduplication while keeping the geometry routing active.

#### Reorder the Rules

1. Drag the **Deduplicate Geometries** rule to the second position, so that it is executed before the **Route Materials** rule.

#### Disable a Rule

1. Uncheck the enable checkbox next to **Route Materials** to disable it without removing it from the pipeline. This is useful for iterating on specific transformations.

#### Update Profile Metadata

1. Expand **Profile Settings**.
2. Change the **Version** to `1.1` to track the modification.

#### Save the Modified Profile

1. Click **Save Preset**.
2. Overwrite the existing file or choose a new filename.

The final action list now contains four rules:

| # | Rule Name | Enabled | Change |
| --- | --- | --- | --- |
| 1 | Route Physics Schemas | Yes | (unchanged) |
| 2 | Deduplicate Geometries | Yes | (`deduplicate` set to `false`) |
| 3 | Route Materials | No | (disabled) |
| 4 | Connect Interfaces | Yes | (new rule added) |

## Tutorial 5: Adding an Asset Transform Pipeline Through Code

This tutorial demonstrates how to use the Asset Transformer API to run a transformation pipeline programmatically. This is useful for batch processing, CI/CD integration, or embedding asset transformation into custom extensions and workflows.

The code blocks below come from `docs/isaacsim/snippets/robot_setup/asset_transformer_tutorials.py`. The standalone script lists registered rule types and runs the examples. After building Isaac Sim from source, run the script from the repository root.

**Linux**

```bash
./_build/linux-x86_64/release/python.sh docs/isaacsim/snippets/robot_setup/asset_transformer_tutorials.py
```

**Windows PowerShell**

```powershell
.\_build\windows-x86_64\release\python.bat docs\isaacsim\snippets\robot_setup\asset_transformer_tutorials.py
```

### Load and Run a Saved Profile

The simplest approach is to load an existing profile JSON file and execute it against an input asset.

```python
import json

from isaacsim.asset.transformer import AssetTransformerManager, RuleProfile

# profile_path = "/path/to/my_custom_profile.json"
# input_stage = "/path/to/my_robot.usd"
# package_root = "/output/my_robot_package"
# Load a saved profile from disk
with open(profile_path, "r") as f:
    profile_data = json.load(f)

profile = RuleProfile.from_dict(profile_data)

# Create the manager and run the transformation
manager = AssetTransformerManager()
report = manager.run(
    input_stage=input_stage,
    profile=profile,
    package_root=package_root,
)

# Inspect results
print(f"Output asset: {report.output_stage_path}")
for result in report.results:
    status = "OK" if result.success else "FAILED"
    print(f"  [{status}] {result.rule.name}")
    if result.error:
        print(f"    Error: {result.error}")
```

### Build a Profile Programmatically

To define a profile entirely in code without a JSON file:

```python
from isaacsim.asset.transformer import (
    AssetTransformerManager,
    RuleProfile,
    RuleSpec,
)

# input_stage = "/path/to/my_robot.usd"
# package_root = "/output/my_robot_package"

profile = RuleProfile(
    profile_name="Code-Defined Profile",
    version="1.0",
    base_name="base.usd",
    flatten_source=False,
    rules=[
        RuleSpec(
            name="Route Physics Schemas",
            type="isaacsim.asset.transformer.rules.core.schemas.SchemaRoutingRule",
            destination="payloads/Physics",
            params={
                "stage_name": "physics.usda",
                "schemas": ["Physics*", "Newton*"],
            },
        ),
        RuleSpec(
            name="Route Materials",
            type="isaacsim.asset.transformer.rules.perf.materials.MaterialsRoutingRule",
            destination="payloads",
            params={
                "materials_layer": "materials.usda",
                "assets_folder": "Textures",
                "download_textures": True,
            },
        ),
        RuleSpec(
            name="Deduplicate Geometries",
            type="isaacsim.asset.transformer.rules.perf.geometries.GeometriesRoutingRule",
            destination="payloads",
            params={
                "geometries_layer": "geometries.usd",
                "instance_layer": "instances.usda",
                "deduplicate": True,
            },
        ),
    ],
)

manager = AssetTransformerManager()
report = manager.run(
    input_stage=input_stage,
    profile=profile,
    package_root=package_root,
)

print(f"Transformation complete: {report.output_stage_path}")
```

### Use the Isaac Sim Structure Profile in Code

To use the built-in Isaac Sim Structure profile programmatically, load it from the extension’s data directory:

```python
import json
from pathlib import Path

from isaacsim.asset.transformer import AssetTransformerManager, RuleProfile
from isaacsim.core.utils.extensions import get_extension_path_from_name

# input_stage = "/path/to/my_robot.usd"
# package_root = "/output/my_robot_isaacsim_structure"
# Locate the built-in profile shipped with the rules extension (use get_extension_path_from_name so the path is absolute)
ext_path = Path(get_extension_path_from_name("isaacsim.asset.transformer.rules"))
profile_path = ext_path / "data" / "isaacsim_structure.json"

with open(profile_path, "r") as f:
    profile = RuleProfile.from_dict(json.load(f))

manager = AssetTransformerManager()
report = manager.run(
    input_stage=input_stage,
    profile=profile,
    package_root=package_root,
)
```

### Batch-Process Multiple Assets

Combine the API with standard Python to transform multiple assets:

```python
import json
from pathlib import Path

from isaacsim.asset.transformer import AssetTransformerManager, RuleProfile

# profile_path = "/path/to/my_custom_profile.json"
# asset_paths = ["/assets/robot_a.usd", "/assets/robot_b.usd", "/assets/robot_c.usd"]
# output_base_dir = "/output"

with open(profile_path, "r") as f:
    profile = RuleProfile.from_dict(json.load(f))

manager = AssetTransformerManager()

for asset_path in asset_paths:
    asset_name = Path(asset_path).stem
    output_dir = f"{output_base_dir.rstrip('/')}/{asset_name}_transformed"

    report = manager.run(
        input_stage=asset_path,
        profile=profile,
        package_root=output_dir,
    )

    all_ok = all(r.success for r in report.results)
    print(f"{asset_name}: {'PASS' if all_ok else 'FAIL'} -> {report.output_stage_path}")
```

### Save and Inspect the Execution Report

The `ExecutionReport` returned by `manager.run()` can be serialized to JSON for logging or CI validation:

```python
import json
from pathlib import Path

# report = <ExecutionReport from manager.run() in any example above>
# After running the transformation (report from any example above)
report_path = Path(report.package_root) / "transform_report.json"
with open(report_path, "w") as f:
    json.dump(report.to_dict(), f, indent=2)

print(f"Report saved to: {report_path}")
```

### Discover Available Rule Types

To list all registered transformation rules at runtime:

```python
from isaacsim.asset.transformer import RuleRegistry

registry = RuleRegistry()
for rule_type in registry.list_rule_types():
    print(rule_type)
```

This prints all fully qualified rule class names that can be used in `RuleSpec.type`. Refer to [Asset Transformer Rules Reference](Robot_Setup.md) for documentation on each rule.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_setup/editing_tools | Editor Tools -->

# Editor Tools

Tool Reference

Use these tools to assemble robot components, author poses, tune drives, and prepare collision geometry.

## Assembly and Authoring

- [Robot Assembler](Robot_Setup.md)
- [Robot Poser](Robot_Setup.md)

## Robot Preparation

- [Mesh Merge Tool](Robot_Setup.md)
- [Gain Tuner](Robot_Setup.md)
- [System Identification](Robot_Setup.md)
- [Self-Collision Detector](Robot_Setup.md)

---

<!-- page: robot_setup/robot_poser | Robot Poser -->

# Robot Poser

The Robot Poser creates, edits, and applies named poses for robots that carry the [Robot Schema](Omniverse_and_USD.md). It combines an interactive IK-goal workflow with persistent USD storage so that authored poses travel with the robot asset and can be replayed both in the GUI and through code.

The functionality is split across two extensions:

- `isaacsim.robot.poser` – Headless API for IK solving, named-pose CRUD, joint-state application, and JSON import/export.
- `isaacsim.robot.poser.ui` – GUI comprising the Robot Poser window, the Named Pose properties panel, and a custom stage icon for `IsaacNamedPose` prims.

# Robot Poser Window

The Robot Poser window is accessible via **Tools > Robotics > Robot Poser**.

## Robot Selection

A dropdown at the top of the window lists every prim on the current stage that has `IsaacRobotAPI` applied. Selecting a robot loads its existing named poses into the table below and populates the available site candidates used for start/end link selection.

## Named Poses Table

The main area of the window displays a table of the robot’s named poses. Each row shows:

| Column | Description |
| --- | --- |
| **Named Pose** | Editable name of the pose. Renaming updates the underlying `IsaacNamedPose` prim. |
| **Start Site** | The start link of the kinematic chain. Can be a Link or a site. Typically the base of the robot. |
| **End Site** | The end link or site of the kinematic chain. Can be a Link or a site. Typically the end-effector frame or tool mount. |

**Note**

Selecting a site that is not a fixed frame of the robot, and that affect the robot’s origin in the course of the kinematic chain may result in the robot moving its base origin. If that needs to be fixed in the future, you can manually reset the pose of the robot’s origin link, and re-apply the named pose.

**Note**

tip: create a named pose for the robot’s base position, and you can use it to reset the robot to its initial position if any authoring cause the robot to move from its initial position.

### Row Actions

Each row provides action buttons:

- **Apply Pose** () – Sets the robot to the stored joint configuration. When simulation is stopped the joints are teleported directly; when running, the values are written as joint drive targets.
- **Track Target** () – Enables real-time IK tracking for the pose. While active, moving the `IsaacNamedPose` prim in the viewport (via its manipulator gizmo) continuously solves IK and updates the stored joint values. When IK fails to converge, a red outline is drawn on the end-effector link chain to indicate the failure.

### Managing Poses

- **Add** – Creates a new `IsaacNamedPose` prim under the robot’s `Named_Poses` scope, registers it in the `isaac:robot:namedPoses` relationship, and adds a row to the table. The new pose captures the robot’s current joint state for the selected start/end site pair.
- **Remove** – Deletes the selected pose prim from the stage and removes it from the robot’s relationship.
- **Search** – Filters the table rows by name.
- **Drag-and-drop** – Reorders rows, which also reorders the targets in the `namedPoses` relationship.

## Simulation Behavior

The Robot Poser behaves differently depending on whether the simulation timeline is playing.

**Simulation stopped** – Joint values are applied by directly teleporting the joint attributes on the USD stage. The robot jumps to the target pose instantly, and is authored to the active edit target layer. This is the expected mode during authoring: it lets you position the robot precisely without physics interference and produces clean USD opinions suitable for saving.

**Simulation running** – Joint values are written as joint drive targets. The physics engine then moves the robot toward the requested configuration over subsequent simulation steps, respecting dynamics, joint limits, and contact forces. The resulting motion is smooth but may not reach the exact target if forces or collisions prevent it. The target pose is not authored to the active edit target layer, instead it is authored to a session layer, and gets cleared once simulation stops. If you want to keep the pose after simulation stops, you can change the simulation setting to not reset the robot state on stop.

IK tracking follows the same rule: while tracking is active and simulation is stopped, joints are teleported each frame the target moves; while simulation is running, drive targets are updated instead.

## Asset Structure Recommendations

Named poses and the joint values they write to are authored on the current edit target layer. Following the [Asset Structure](Asset_Structure.md) guidelines:

- **Named pose prims** (`IsaacNamedPose`) should be authored in the **robot schema layer** alongside the rest of the Robot Schema. They describe the robot’s capabilities and travel with the asset.
- **Robot base pose** (the initial position and orientation of the robot on the stage) should be authored in the base layer, or a **dedicated authoring layer** applied on top of the asset base (to avoid data loss) and physics layers. This keeps scene-level placement separate from the robot definition itself and avoids modifying the source or physics layers.

When authoring named poses, if physics is not enabled, temporarily add the physics layer as a sublayer so the kinematic chain can be resolved, then remove it before saving – the same workflow used when applying the Robot Schema itself.

# Named Pose Properties Panel

When an `IsaacNamedPose` prim is selected in the Stage panel, The Named posed properties can be edited in the properties panel. This panel provides direct editing of the pose without requiring the Robot Poser window to be open.

Whenever a named pose is selected, its transform is automatically updated to the forward kinematics of the robot at the named pose values.

## Site Selection

Two combo boxes at the top of the panel control the **Start Link** and **End Link** relationships on the prim. Changing a site rebuilds the kinematic chain and recomputes the joint table below. The combo boxes support search filtering to quickly locate sites on complex robots.

## Action Buttons

| Button | Description |
| --- | --- |
| **Set Robot to Pose** () | Applies the stored joint values to the robot, matching the behavior of the Apply Pose button in the Robot Poser window. |
| **Track Target** () | Starts standalone IK tracking for this pose. The tracking loop runs independently of the Robot Poser window – no window needs to be open. While tracking, the named pose prim’s Xform (position and orientation) is used as the IK target each frame. Moving the prim via the viewport manipulator drives the robot in real time. |

## Joint Table

Below the action buttons, an editable joint table lists every joint in the kinematic chain between the start and end links:

| Column | Control | Description |
| --- | --- | --- |
| **Lock** | Toggle icon | Locks or unlocks the joint. A locked (fixed) joint is held constant during IK solving; its `jointFixed` flag is set to `True` in the stored pose. |
| **Joint** | Label | Joint prim name. |
| **Value** | Slider | Current joint value within the joint’s limits. Dragging the slider updates the stored `jointValues` attribute on the prim. When tracking is active, the FK is recomputed and the named pose prim’s transform is updated to reflect the new end-effector position. |

## IK Failure Visualization

When IK tracking is active and the solver fails to converge (the target pose is unreachable), a red outline is drawn on the geometry prims along the IK chain. The outline clears automatically when the solver succeeds again or tracking is stopped.

# Example: Authoring Named Poses

This walkthrough creates three named poses on a robot arm – a home position, a pick-ready stance, and a place target – using the Robot Poser window and IK tracking. Start with a stage that contains at least one robot prim with `IsaacRobotAPI` applied. In This Example, we will use the `UR10e` robot from `UniversalRobots`, with the Robotiq 2F-85 gripper. 1. Find the `UR10e` robot in the `UniversalRobots` folder in the assets browser. 2. Add the `UR10e` robot to the stage by dragging it onto the stage. 3. Select the Robotiq 2F-85 gripper in Gripper Variants on the property panel.

## 1. Select the Robot

Open the Robot Poser window via **Tools > Robotics > Robot Poser**. In the **Active Robot** dropdown, ensure the UR10e is selected.

## 2. Add a “Home” Pose

With the robot in its default joint configuration, Select the start link as `` `base_link` `` and the end link as `` `grip_frame` ``. Notice there are two `` `base_link` `` items on the dropdown. Hover over the name to verify it is the base_link for the ur10e, and not for the gripper. Click **Add** in the Robot Poser window. A new row appears in the Named Poses table. Rename it to `Home` by double-clicking the name cell. Select the desired **Start Site** and **End Site** for the kinematic chain.

This pose captures the robot’s current joint state and serves as a known-good reset position.

## 3. Add a “Pick Ready” Pose with IK Tracking

Click **Add** again to create a second pose and rename it to `PickReady`. Click the **Track Target** button () on the new row to enable IK tracking.

With tracking active, select the `PickReady` named pose prim in the viewport and use the translate/rotate gizmo to drag the end-effector to the desired pre-grasp position. You can also change the pose through the transform property panel. The robot updates its pose in real time as IK solves each frame.

Once the robot reaches the target pose, click **Track Target** again to stop tracking. The joint values are now stored in the `PickReady` prim.

## 4. Add a “Place” Pose

Repeat the process: click **Add**, rename the pose to `Place`, enable **Track Target**, and drag the named pose prim to the desired place location. Stop tracking when satisfied.

## 5. Verify the Poses

Click the **Apply Pose** button () on each row to cycle through the poses and confirm the robot reaches the expected configurations. Reorder rows by drag-and-drop if a different sequence is preferred.

See video below for a demonstration of the workflow.

## Things to try

- Enable tracking and move the named pose prim in the viewport while simulation is running. The robot will follow the named pose prim in real time.
- Use the Animation curve Editor to create a robot animation from the named poses by setting time-coded joint target values for the joints.
- Work on a Multi-end-effector robot by creating named poses for each end-effector.
- Try creating a named pose for the robot’s base position, and you can use it to reset the robot to its initial position if any authoring cause the robot to move from its initial position.
- Try creating a named pose between two different end-effectors that moves the robot’s base link to a new position. Reset the robot to the origin by resetting the base link transform, and re-apply the Zero-Pose named pose.

# Named Pose Schema Reference

Each named pose is stored as an [IsaacNamedPose](Omniverse_and_USD.md) typed prim on the USD stage. The schema, its relationships, attributes, and query utilities are documented in the [Robot Schema](Omniverse_and_USD.md) reference.

The `isaacsim.robot.poser` extension provides the kinematics, inverse kinematics (IK), CRUD, and I/O functions for working with named poses programmatically.

# Kinematics

The `isaacsim.robot.poser` extension provides the pure-Python kinematics stack used by `RobotPoser`. You can also use the math, forward kinematics (FK), Jacobian, and IK APIs directly.

```python
from isaacsim.robot.poser.ik_solver import IKSolver, IKSolverRegistry
from isaacsim.robot.poser.kinematic_chain import KinematicChain
from isaacsim.robot.poser.math import Joint, Transform
```

## Math primitives

The `isaacsim.robot.poser.math` module provides:

- `Transform` for rigid SE(3) transform composition and inversion.
- `Joint` for screw axes, home poses, limits, and joint exponentials.
- Quaternion operations and linear-algebra helpers used by the kinematics stack.

## Kinematic chain

The `isaacsim.robot.poser.kinematic_chain.KinematicChain` class builds a joint chain between two robot prims and provides the following operations:

| Method | Description |
| --- | --- |
| `compute_fk(q)` | Computes the end-effector transform and per-joint transforms. |
| `compute_fk_and_jacobian(q)` | Computes the end-effector transform and spatial Jacobian in one pass. |
| `read_joint_states()` | Reads the current authored joint state in radians or meters. |
| `teleport(joint_dict)` | Applies joint values to USD while simulation is stopped. |
| `teleport_anchored(joint_dict)` | Applies joint values while preserving an anchor prim’s world transform. |

## IK solvers

The `isaacsim.robot.poser.ik_solver` module defines `IKSolver` and `IKSolverRegistry`. Register a custom solver and pass its registry name to `RobotPoser(..., solver_name=...)`.

The bundled `isaacsim.robot.poser.lm_ik.IKSolverLM` solver is registered as `"lm"` by default. It supports adaptive damping, joint limits, null-space centering, step clamping, and fixed-joint masks.

# Named pose CRUD

Use the following imports to manage [IsaacNamedPose](Omniverse_and_USD.md) prims programmatically:

```python
from isaacsim.robot.poser import (
    apply_pose_by_name,
    delete_named_pose,
    export_poses,
    get_named_pose,
    import_poses,
    list_named_poses,
    store_named_pose,
)
```

| Function | Description |
| --- | --- |
| `store_named_pose(stage, robot_prim, pose_name, pose_result)` | Creates and registers a named pose from a successful `PoseResult`. |
| `get_named_pose(stage, robot_prim, pose_name)` | Returns a stored pose as a `PoseResult`. |
| `list_named_poses(stage, robot_prim)` | Returns all named-pose names for the robot. |
| `delete_named_pose(stage, robot_prim, pose_name)` | Removes a named pose and its robot relationship target. |
| `apply_pose_by_name(stage, robot_prim, pose_name)` | Applies a stored pose through teleportation or drive targets. |
| `export_poses(stage, robot_prim, filepath)` | Exports all named poses to JSON. |
| `import_poses(stage, robot_prim, filepath)` | Imports named poses from JSON. |

`pose_name` is sanitized with `pxr.Tf.MakeValidIdentifier()` before use as a prim name. Distinct inputs that sanitize to the same identifier refer to the same stored pose.

---

<!-- page: robot_setup/ext_isaacsim_util_merge_mesh | Mesh merge tool -->

# Mesh merge tool

Deprecated since version 6.0: The standalone `isaacsim.util.merge_mesh` extension is deprecated and will be removed in a future release. Use the **Scene Optimizer** `merge` operation instead, through the URDF/MJCF importer’s **Merge Mesh** option, the **Scene Optimizer** panel (**Window > Utilities > Scene Optimizer**), the [Asset Transformer](Robot_Setup.md) `MergeMeshRule`, or by calling the operation directly from Python.

## About

Mesh merging combines multiple visual geometry prims that share a common rigid-body parent into a single mesh. Reducing the number of geometry prims lowers draw-call overhead and improves both rendering and physics performance.

NVIDIA Isaac Sim performs mesh merging through the **Scene Optimizer** Kit extension (`omni.scene.optimizer.core`). The Scene Optimizer `merge` operation preserves materials as `GeomSubset` entries on the resulting mesh, supports vertex deduplication, and can group meshes spatially.

Four integration paths expose the Scene Optimizer merge operation in NVIDIA Isaac Sim:

| Integration | Where to use it | Best for |
| --- | --- | --- |
| URDF / MJCF importer | **File > Import** > **Merge Mesh** checkbox | One-shot import-time merging of robot assets |
| Scene Optimizer panel | **Window > Utilities > Scene Optimizer** | Interactive merging on existing assets, ad-hoc presets |
| Asset Transformer profile | [Asset Transformer](Robot_Setup.md) > `MergeMeshRule` | Repeatable, version-controlled asset pipelines |
| Python API | `isaacsim.asset.importer.utils.merge_mesh_utils` | Custom scripts and headless asset preparation |

## Using the URDF / MJCF importer

Both the URDF and MJCF importers expose a **Merge Mesh** checkbox under the **Options** section of the importer UI. Enabling this option runs three Scene Optimizer operations in sequence on the converted USD stage:

1. `meshCleanup` — merges duplicate vertices, removes degenerate faces, fixes non-manifold geometry.
2. `generateNormals` and `generateProjectionUVs` — regenerates vertex normals and projected UVs.
3. `merge` — for each rigid body in the stage, merges all child visual mesh prims (those with `default` or `render` purpose) into a single mesh under that body.

The importer determines merge groups automatically by traversing each `UsdPhysics.RigidBodyAPI` prim and collecting its child geometry, stopping at nested rigid-body boundaries. No additional configuration is required.

Refer to [URDF Importer Extension](Importers_and_Exporters.md) and [MJCF Importer Extension](Importers_and_Exporters.md) for the full importer workflows.

## Using the Scene Optimizer UI

The Scene Optimizer extension ships its own UI panel that exposes the `merge` operation directly, with no intermediate Asset Transformer rule. Use this path for one-off interactive merges on an existing stage, or to combine `merge` with other Scene Optimizer operations such as deduplication and material consolidation.

**GUI (Scene Optimizer panel)**

Use the Scene Optimizer panel to merge meshes interactively.

1. **Enable the Scene Optimizer extension.** Scene Optimizer is not enabled by default in the standard NVIDIA Isaac Sim experiences. Open the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) (**Window > Extensions**), search for `omni.scene.optimizer.bundle`, and toggle it on. The bundle pulls in the `core`, `ui`, `analysis`, and `validators` extensions.
2. **Load the asset to merge.** Use **File > Open** to load the USD into the active stage.
3. **Open the Scene Optimizer panel.** Select **Window > Utilities > Scene Optimizer**.
4. **Choose a workflow:**
   - To use a bundled preset, click **Load Preset** and pick one of the merge-related presets:
     - **Modify Stage - Merge Meshes** — flatten the hierarchy and merge meshes by material into `/World/Geometry/merged`.
     - **Modify Stage - Spatial Merge Meshes** — merge all meshes regardless of material based on a spatial bounding volume; useful for very dense scenes.
     - **Modify Instances - Merge Meshes** — merge meshes inside each prototype while preserving the instance hierarchy. Best when the asset uses scenegraph instancing.
   - To merge a hand-picked set of meshes, click **Add Scene Optimizer Process** and, under the **Geometry** group, select **Merge Static Meshes** (the operation registered as `merge`). Configure its fields:
     - **Static Meshes to Merge** (`meshPrimPaths`): enter prim paths or path expressions (for example, `/World/Robot/left_wheel//Mesh*` — the leading `//` matches descendants at any depth under `left_wheel`). Click the **pencil** icon to pick paths from the stage, or click **Add** with prims selected in the viewport. Leave it empty to process every eligible mesh on the stage.
     - **Keep Materials Separate** (`considerMaterials`, default **off**): when **off**, meshes with differing materials are combined into a single mesh that carries a per-material `GeomSubset` for each material. When **on**, a separate merged mesh prim is created for each material. Leave it **off** to reproduce the legacy **Combine Materials** behavior.
     - **Compute Display Colors** (`materialAlbedoAsVertexColors`, default **off**): set each vertex’s display color and opacity from the bound material’s albedo.
     - **Original Mesh Handling** (`originalGeomOption`, default **Delete**): what to do with the source meshes after merging — `Ignore` (`0`), `Delete` (`1`), `Deactivate` (`2`), or `Hide` (`3`).
     - **Merge Boundary** (`mergePoint`, default **Stage**): the boundary within which meshes are grouped and merged — `Stage` (`0`), `Parent Xform` (`1`), the `Kind:` levels `Assembly` (`2`), `Group` (`3`), `Component` (`4`), `Model` (`5`), `Subcomponent` (`6`), `Root Prim` (`7`), `Parent Prim` (`8`), or `Original Prim` (`9`). Use `Root Prim` or a `Kind:` level to keep merges from crossing model boundaries.
     - **Output Name** (`rootPath`): optional name/path for the merged result; defaults to `Merged_0`.
     - **Strict Attribute Mode** (`considerAllAttributes`, default **off**) and **Allow Single Meshes** (`allowSingleMeshes`, default **off**): leave at their defaults for typical robot assets.
     - **Spatial Clustering Mode** (`spatialMode`, default **None**): `None` (`0`), `Bounding Box` (`1`), `Vertex Count` (`2`), or `Coincident Boundary Vertices` (`3`). Selecting a mode reveals its parameters — **Spatial Threshold** / **Spatial Max Size** (Bounding Box), **Spatial Vertex Count** (Vertex Count), or **Boundary Tolerance** / **Minimum Shared Vertices** (Coincident Boundary Vertices). Leave at **None** unless you need spatial grouping.
5. **Add prerequisite cleanup steps (optional but recommended).** Click **Add Scene Optimizer Process** twice more and add **Mesh Cleanup** (`meshCleanup`) followed by **Generate Normals** (`generateNormals`). Drag the handles in the top-left of each process card so they execute before **Merge Static Meshes**. This matches the pipeline the URDF/MJCF importer runs internally.
6. **Execute and verify.**
   - Click **Execute All**. The console log reports the operations as they run.
   - Inspect the stage. Each merge group is replaced by a single mesh prim named after the configured **Output Name**. If **Original Mesh Handling** was set to `Deactivate`, the source meshes remain in the stage as deactivated prims (`Delete` removes them entirely, while `Ignore` leaves them untouched).
   - Save the result with **File > Save As**.
7. **Save the configuration for reuse (optional).** Click **Save Preset** to write the current process stack to a JSON file. The same JSON can be loaded later from this UI, or fed to the Scene Optimizer CLI for batch processing.

**Note**

The Scene Optimizer UI executes operations directly on the **active stage** in memory. Save the stage explicitly after merging — the panel does not write to disk on its own.

**JSON preset (Scene Optimizer)**

The Scene Optimizer panel reads and writes its own JSON preset format. A minimal preset that mirrors the importer’s pipeline (cleanup, normals + UVs, merge) looks like this:

```json
[
  {
    "operation": "meshCleanup",
    "paths": [],
    "mergeVertices": true,
    "tolerance": 0.0,
    "mergeBoundaries": true,
    "mergeNeighbors": true,
    "contractDegenerateEdges": true,
    "removeDegenerateFaces": true,
    "removeIsolatedVertices": true,
    "removeDuplicateFaces": true,
    "makeManifold": true
  },
  {
    "operation": "generateNormals",
    "paths": [],
    "binding": 0,
    "sharpnessAngle": 60.0,
    "gpuThreshold": 500000
  },
  {
    "operation": "generateProjectionUVs",
    "paths": [],
    "projectionType": 4,
    "useWorldSpaceScales": true,
    "scaleFactor": 0.01,
    "overwriteExisting": true
  },
  {
    "operation": "merge",
    "meshPrimPaths": ["/World/Robot/left_wheel//Mesh*"],
    "considerMaterials": false,
    "materialAlbedoAsVertexColors": false,
    "originalGeomOption": 1,
    "mergePoint": 0,
    "rootPath": "",
    "considerAllAttributes": true,
    "allowSingleMeshes": false,
    "spatialMode": 0,
    "spatialThreshold": 10.0,
    "spatialMaxSize": 0.0,
    "spatialVertexCount": 10000,
    "spatialDebug": false
  }
]
```

Edit `meshPrimPaths` to target the meshes to merge. Use [USD path expressions](https://openusd.org/release/api/class_sdf_path_expression.html) — the `//` operator matches descendants at any depth, so `/World/Robot//Mesh*` finds every prim named `Mesh*` anywhere under `/World/Robot`.

Load this file via the Scene Optimizer panel’s **Load Preset > Browse…** button.

Refer to the [Scene Optimizer extension documentation](https://docs.omniverse.nvidia.com/extensions/latest/ext_scene-optimizer.html) for the full operation catalog, the bundled preset descriptions, and the Scene Optimizer CLI usage.

## Using the asset transformer

If you need to chain mesh merging with other USD restructuring rules — schema routing, geometry deduplication, material routing, interface generation — wrap the merge step in an Asset Transformer profile. The [Asset Transformer](Robot_Setup.md) ships a **Merge Mesh** profile (`source/extensions/isaacsim.asset.transformer.rules/data/merge_mesh.json`) that runs the same rigid-body-aware merge as the importer:

```json
{
  "profile_name": "Merge Mesh",
  "version": "1.0",
  "rules": [
    {
      "name": "Merge Meshes",
      "type": "isaacsim.asset.transformer.rules.isaac_sim.merge_mesh.MergeMeshRule",
      "destination": "",
      "params": {},
      "enabled": true
    }
  ],
  "interface_asset_name": null,
  "output_package_root": null,
  "flatten_source": false,
  "base_name": null
}
```

The `MergeMeshRule` walks all rigid bodies in the stage and applies the Scene Optimizer `merge` operation to each body’s child visual meshes — no parameters required.

Chain it with `GeometriesRoutingRule` and `MaterialsRoutingRule` for a full cleanup + merge + dedupe pipeline:

```json
{
  "profile_name": "Cleanup + Merge + Dedupe",
  "version": "1.0",
  "rules": [
    {
      "name": "Merge Meshes",
      "type": "isaacsim.asset.transformer.rules.isaac_sim.merge_mesh.MergeMeshRule",
      "destination": "",
      "params": {},
      "enabled": true
    },
    {
      "name": "Route Geometries",
      "type": "isaacsim.asset.transformer.rules.perf.geometries.GeometriesRoutingRule",
      "destination": "payloads",
      "params": {
        "geometries_layer": "geometries.usd",
        "instance_layer": "instances.usda",
        "deduplicate": true
      },
      "enabled": true
    },
    {
      "name": "Route Materials",
      "type": "isaacsim.asset.transformer.rules.perf.materials.MaterialsRoutingRule",
      "destination": "payloads",
      "params": {
        "materials_layer": "materials.usda",
        "download_textures": true
      },
      "enabled": true
    }
  ],
  "interface_asset_name": null,
  "output_package_root": null,
  "flatten_source": false,
  "base_name": null
}
```

Load the profile via **Tools > Robotics > Asset Transformer > Load Preset**, set the **Output Directory**, and click **Execute Actions**. Refer to [Asset Transformer Rules Reference](Robot_Setup.md) for the complete rule catalog and to [Asset Transformer Tutorials](Robot_Setup.md) for Asset Transformer GUI walkthroughs.

## Using the Python API

The `isaacsim.asset.importer.utils.merge_mesh_utils` module wraps the Scene Optimizer operations used by the importer. Use it for headless asset preparation, batch processing, or custom asset “massaging” that does not fit the importer or transformer flows.

The code blocks below come from `docs/isaacsim/snippets/robot_setup/merge_mesh.py`. After building Isaac Sim from source, run the script from the repository root to import the bundled `carter.urdf` test asset and exercise every snippet.

**Linux**

```bash
./_build/linux-x86_64/release/python.sh docs/isaacsim/snippets/robot_setup/merge_mesh.py --test
```

**Windows PowerShell**

```powershell
.\_build\windows-x86_64\release\python.bat docs\isaacsim\snippets\robot_setup\merge_mesh.py --test
```

**Note**

The `omni.scene.optimizer.core` extension must be enabled before calling these helpers. Standalone scripts must enable it explicitly:

```python
import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("omni.scene.optimizer.core", True)
```

Available helpers:

| Function | Purpose |
| --- | --- |
| `clean_mesh_operation(stage)` | Run `meshCleanup`: merge duplicate vertices, remove degenerate faces, make manifold. |
| `generate_mesh_uv_normals_operation(stage)` | Run `generateNormals` and `generateProjectionUVs` to regenerate per-vertex normals and projected UVs. |
| `merge_meshes_operation(stage)` | Walk all rigid bodies and merge each body’s child visual meshes (returns the number of merged groups). |
| `merge_mesh(stage, mesh_paths)` | Merge an explicit list of mesh prim paths into a single mesh. |

Example: full importer-equivalent pipeline applied to an existing stage

```python
from isaacsim.asset.importer.utils import merge_mesh_utils
from pxr import Usd

# stage_path = "/path/to/robot.usd"
stage = Usd.Stage.Open(stage_path)

merge_mesh_utils.clean_mesh_operation(stage)
merge_mesh_utils.generate_mesh_uv_normals_operation(stage)
merged_groups = merge_mesh_utils.merge_meshes_operation(stage)

print(f"Merged {merged_groups} rigid-body mesh group(s)")
stage.Save()
```

Example: merge a hand-picked set of meshes (replaces the legacy “select prims, click Merge” workflow)

```python
from isaacsim.asset.importer.utils import merge_mesh_utils
from pxr import Usd

# stage_path = "/path/to/asset.usd"
# mesh_paths = [
#     "/World/Jetbot/left_wheel/visual_0",
#     "/World/Jetbot/left_wheel/visual_1",
#     "/World/Jetbot/left_wheel/visual_2",
# ]
stage = Usd.Stage.Open(stage_path)

merge_mesh_utils.merge_mesh(stage, mesh_paths)
stage.Save()
```

The first prim in the list is used as the merge root and origin, matching the legacy tool’s “first selection wins” behavior.

## Scene Optimizer (now USD Optimize) operation reference

For finer control, call `usd_optimize.core` operations directly. Build a `UsdOptimizeCore` instance and an `ExecutionContext` bound to your stage, then dispatch operations by name with a configuration dict:

```python
from pxr import Usd
from usd_optimize.core import ExecutionContext, UsdOptimizeCore

# stage_path = "/path/to/asset.usd"
# mesh_paths = ["/World/A", "/World/B", "/World/C"]
stage = Usd.Stage.Open(stage_path)

context = ExecutionContext()
context.set_stage(stage)
context.generateReport = 0
context.captureStats = 0

core = UsdOptimizeCore.getInstance()

core.executeOperation(
    "merge",
    context,
    {
        "meshPrimPaths": list(mesh_paths),
        "considerMaterials": False,
        "materialAlbedoAsVertexColors": False,
        "originalGeomOption": 1,
        "mergePoint": 0,
        "rootPath": mesh_paths[0],
        "considerAllAttributes": True,
        "allowSingleMeshes": False,
        "spatialMode": 0,
        "spatialThreshold": 10.0,
        "spatialMaxSize": 0.0,
        "spatialVertexCount": 10000,
        "spatialDebug": False,
    },
)
stage.Save()
```

The default configurations the NVIDIA Isaac Sim importer uses are listed below for reference.

```python
MESH_CLEANUP_CONFIG = {
    "paths": [],
    "mergeVertices": True,
    "tolerance": 0.0,
    "mergeBoundaries": True,
    "mergeNeighbors": True,
    "contractDegenerateEdges": True,
    "removeDegenerateFaces": True,
    "removeIsolatedVertices": True,
    "removeDuplicateFaces": True,
    "makeManifold": True,
}

GENERATE_NORMALS_CONFIG = {
    "paths": [],
    "binding": 0,
    "sharpnessAngle": 60.0,
    "gpuThreshold": 500000,
}

GENERATE_PROJECTION_UVS_CONFIG = {
    "paths": [],
    "projectionType": 4,
    "useWorldSpaceScales": True,
    "scaleFactor": 0.01,
    "overwriteExisting": True,
}

MERGE_CONFIG = {
    "meshPrimPaths": [],
    "considerMaterials": False,
    "materialAlbedoAsVertexColors": False,
    "originalGeomOption": 1,
    "mergePoint": 0,
    "rootPath": "",
    "considerAllAttributes": True,
    "allowSingleMeshes": False,
    "spatialMode": 0,
    "spatialThreshold": 10.0,
    "spatialMaxSize": 0.0,
    "spatialVertexCount": 10000,
    "spatialDebug": True,
}
```

The importer leaves `considerMaterials` at its default of `False`. With `considerMaterials = False` the operation combines meshes that use different materials into a single mesh and preserves each material as a `GeomSubset` — this is the equivalent of the legacy tool’s **Combine Materials** option. Set `considerMaterials = True` to instead emit a separate merged mesh prim per material (for example, when downstream material routing such as the asset transformer’s `MaterialsRoutingRule` expects one mesh per material).

## Migrating from the legacy mesh merge tool

| Legacy option | Scene Optimizer equivalent |
| --- | --- |
| **Source Prim** (first selection = origin) | Pass mesh paths to `merge_mesh(stage, paths)`; first path is used as `rootPath`. |
| **Clear Parent Transform** | Choose the **Merge Boundary** (`mergePoint`): `Stage` (`0`) groups across the whole stage, `Parent Xform` (`1`) uses the parent transform, and `Root Prim` (`7`) or a `Kind:` level confines merges to a model. |
| **Deactivate source assets** | Set **Original Mesh Handling** (`originalGeomOption`): `Ignore` (`0`) keeps originals, `Delete` (`1`) removes them, `Deactivate` (`2`) deactivates them, `Hide` (`3`) hides them. |
| **Combine Materials** | Leave `considerMaterials` at `False` (the default): meshes with differing materials are combined into one mesh and each material is preserved as a `GeomSubset`. Set `considerMaterials = True` to instead keep each material on a separate merged mesh. |
| Selecting an empty Xform first to set origin | Use **Output Name** (`rootPath`) to name and place the merged result at any prim path. |

## See also

- [URDF Importer Extension](Importers_and_Exporters.md) — URDF importer with built-in **Merge Mesh** option.
- [MJCF Importer Extension](Importers_and_Exporters.md) — MJCF importer with built-in **Merge Mesh** option.
- [Asset Transformer](Robot_Setup.md) — Rule-based asset transformation framework.
- [Asset Transformer Rules Reference](Robot_Setup.md) — `MergeMeshRule` reference and other available rules.
- [Scene Optimizer extension documentation](https://docs.omniverse.nvidia.com/extensions/latest/ext_scene-optimizer.html) — Full operation reference for `omni.scene.optimizer.core`.

---

<!-- page: robot_setup/ext_isaacsim_robot_setup_gain_tuner | Gain Tuner Extension -->

# Gain Tuner Extension

The Gain Tuner tunes the drive gains of a selected robot articulation and validates them with a suite of tests. Use it when importing a new robot or when fine-tuning the gains of an existing one. It reads and edits gains from whichever backend authors them — PhysX `UsdPhysics.DriveAPI` drives, MuJoCo (`mjc:*`) actuator parameters, and Newton actuator schemas — and adapts its fields, columns, and save targets to the active physics engine.

This extension is enabled by default. If it is ever disabled, re-enable both `isaacsim.robot_setup.gain_tuner` and `isaacsim.robot_setup.gain_tuner.ui` from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html). To open it, go to **Tools** > **Robotics** > **Gain Tuner**. Robots on the stage that have the [Robot Schema](Omniverse_and_USD.md) applied automatically appear in the **Robot** dropdown in the window header. If the selected robot has no Robot Schema, the panel shows an **ADD ROBOT SCHEMA** button that applies the schema in place.

The window has two tabs: **Gain Settings**, where you inspect and edit per-joint gains, and **Test Gains**, where you configure and run the validation tests and review their results. A read-only **Backend** and **Solver** tag in the header names the physics engine and solver currently active; the Gain Tuner reports these but does not change them.

The robot selector and page tabs stay visible while you scroll the body. Switching between **Gain Settings** and **Test Gains** returns the body to the top of the selected page. Widen the window to give tables and chart controls more room.

For a hands-on walkthrough that uses the UR10 manipulator, see the [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md) tutorial.

## Overview

The purpose of the Gain Tuner is to find the drive gains for each robot joint so that the robot is able to follow commanded trajectories according to the robot’s expected behavior.

The Gain Tuner offers a table for editing gains manually and a suite of tests for assessing their quality.

- **Gain Settings**: A single continuous table that lists every tunable joint as one row. Edit stiffness and damping (or Kp/Kd/Ki, depending on the joint’s backend) directly in the table, multi-select rows to edit many joints at once, and open a per-joint detail panel for advanced parameters. See [The Gain Settings Page](Robot_Setup.md).
- **Test Gains**: A suite of tests for evaluating joint behavior:
  - *Snap to Limits* — commands joints to their lower and upper limits to verify they can reach their full range of motion.
  - *Sinusoidal* — drives joints with continuous sinusoidal trajectories.
  - *Step Function* — drives joints with step-function trajectories.
  - *Stress* — drives joints with extreme random commands to surface instabilities that can appear during reinforcement learning training.
  - *dt Sweep* — runs each joint’s step response across a range of physics timesteps to characterize how its position-control accuracy degrades as the timestep grows.
- **Test Results**: Per-joint and all-joints results tables with a scene-level verdict banner, above plots of the tracked joint positions (and efforts, when the active backend reports measured joint forces) compared against the commanded trajectory.

### Understanding Joint Drives

Joint Drives are dual-proportional controllers used to set a joint to a given target. One proportional gain is moderating the error in position, while the other gain is moderating the error in velocity. For historical reasons, these gains are called Stiffness and Damping, respectively.

**Note**

These Joint drives are *implicit* - meaning the position and velocity constraints are imposed by the drive with respect to the current time-step. In engineering this is typically done where it uses a closed loop control with readings of the previous time-step of position and velocity and reacting to it for future control. Refer to [Articulation Joint Drives](https://nvidia-omniverse.github.io/PhysX/physx/5.3.0/docs/Articulations.html#articulation-joint-drives).

**Stiffness** is similar to a spring stiffness constant multiplying the error in position, as if the spring was stretched by that amount. **Damping** comes from the effect of targeting zero velocity and therefore any movement would result in a reaction that attempts to stop it. You can actually have it track a velocity that is different than zero and the effect is the same as stiffness would be in position.

\[\tau = \text{stiffness} * (q - q_{\text{target}}) + \text{damping} * (\dot{q} - \dot{q}_{\text{target}})\]

where \(q\) and \(\dot{q}\) are the joint position and velocity, respectively. When \(\dot{q}_{target} = 0\), the system reduces to a conventional PD controller on the joint position.

This formula applies for both revolute and prismatic joints.

The joint max force will act as a clamp for \(\tau\), and finally, the drive type will dictate if the effort will be applied directly as a torque or force, or if it will be converted into an acceleration applied to the bodies connected to the joint. An Acceleration drive is normalized by the joint’s mass, so it is invariant to the robot’s configuration and behaves as an ideal actuator.

#### Drive Modes

This dual-proportional controller provides two main ways to control the robot:

- **Position target** - used for controlled joints that are driven by defining a target distance/angle that the connected bodies should be.
- **Velocity target** - usually done for wheels or other free-spinning objects.

To have a position-controlled joint: set Stiffness to something greater than zero and Damping can be any value. To have a velocity-controlled joint: set Stiffness to zero and Damping to any value greater than zero.

## The Gain Settings Page

The **Gain Settings** tab holds one collapsible **Gains Settings** section: a single continuous table with a joint list on the left and a per-joint detail panel below it. Every tunable joint appears as one row, showing an index, the joint name, and the gain and advanced columns. Mimic joints are constraint-driven rather than independently tunable, so they do not appear as rows.

### Editing gains in the table

- **Direct editing.** Type a new value into a gain cell. Editing a cell in an unselected row selects that joint alone and changes only its value.
- **Multi-select mass editing.** Select multiple rows with **Ctrl**-click (toggle a row) or **Shift**-click (select a range). Edit a gain cell in one of the selected rows to apply the value to every selected joint with an editable cell in that column.
- **Search.** A search field filters the rows by joint name.

### Dynamic columns

The columns shown adapt to the selected robot rather than following a fixed catalog:

- **Stiffness / Damping** (labeled **Kp / Kd** for a Newton actuator) are always present, and a **Ki** column appears when a joint uses a PID Newton actuator.
- **Advanced columns** (Armature, Max Force, Max Joint Velocity, Joint Friction) appear automatically when at least one shown joint has a value to show in them, and hide when none do. Armature and Joint Friction show the active engine’s default, marked `(default)`, for an unauthored parameter when a single-axis joint carries a backing parameter schema. Supported rotational D6 axes also show defaults before their axis schema is applied. Max Joint Velocity appears for a finite limit or a supported rotational D6 axis; an unclamped axis reads `unlimited`. Max Force appears only for a joint that authors an explicit drive force limit. A cell with nothing to state renders as `-` and is uneditable. See [Advanced actuator parameters](Robot_Setup.md).
- **Units** appear in the stiffness and damping column headers and in each cell’s tooltip. Revolute (angular) joints read in degrees under PhysX and radians under the Newton backend; prismatic joints use the stage’s linear unit. A mixed angular/linear selection is labeled `mixed`.
- The **hamburger column picker** on the toolbar chooses which columns are shown. It is populated dynamically from the loaded articulation, listing only the categories and columns that apply to the shown joints, so a pure `UsdPhysics.DriveAPI` asset shows no MuJoCo or Ki entries. Each column starts from the schema-driven default; toggling a checkbox forces that column on or off.

**Note**

If the **Gain Settings** table or the per-joint **Test Gains** configuration table is wider than the panel, scroll horizontally within the table to reach the remaining columns.

### Joint detail panel

Selecting a single row focuses that joint and builds a compact detail editor below the table. It contains the **Controller Gains** form (labeled and unit-annotated from the joint’s active gain source), the collapsible **Advanced Actuator Parameters** section described in [Advanced actuator parameters](Robot_Setup.md), and a validation summary. The detail panel appears only for a single selection.

When a joint authors more than one gain source, the detail panel shows a per-joint **Source** toggle, and the table shows a matching **Source** column; the two stay in sync. The toggle lets you view the gains from each backend that authors them (`PhysicsDriveAPI` / `MuJoCo-native` / `Newton Actuator`), with the active one tagged `(Active)`. Switching the source is an inspection-and-comparison view only — just the active source is editable.

**The focused joint shows authored armature, velocity limit, and friction effort beside its drive gains. The Backend and Solver tags report the running engine.**

## Physics Backends and Gain Sources

The Gain Tuner works across multiple physics backends and multiple gain sources on the same robot. It detects both automatically and adapts its fields, columns, editability, and save targets to whatever is active.

### Physics backends and solvers

The Gain Tuner detects the physics engine and solver Isaac Sim currently has active and shows them as read-only **Backend** and **Solver** tags in the window header:

- **PhysX** — the classic backend. It has no separately named solver, so the tag reads `PhysX`.
- **Newton** with the **MuJoCo** solver — the Newton backend running the MuJoCo solver, reported as **Newton** in the backend tag and **MuJoCo** in the solver tag.

The Gain Tuner only *reports* the backend and solver; it never changes them. It reads whatever gains each backend authors and dynamically relabels the gain parameters to match the active source — **Stiffness / Damping** for a PhysX `DriveAPI` drive versus **Kp / Kd** (plus **Ki**) for a Newton actuator. If you switch the physics backend or the Newton solver while the Gain Tuner is open, it re-detects the change, updates the Backend/Solver tags, and rebuilds the Gain Settings view so the parameter labels and the editable-versus-read-only state stay correct for the newly active backend.

An engine change clears the previous test results. After changing either the engine or solver, re-run the test to evaluate the new configuration. The selected test home, including edits not yet stored in USD, is retained when the same robot is reinitialized under the other engine.

### Gain sources on a joint

A single joint may carry more than one gain source. The Gain Tuner reads all of them and lets you choose which one to inspect per joint:

- **PhysX ``UsdPhysics.DriveAPI``** — the standard stiffness/damping drive gains, consumed by the active physics backend unless a Newton actuator is driving the joint.
- **MuJoCo (``mjc:*``)** — MuJoCo-native actuator parameters carried on the asset for sim-to-sim work.
- **Newton actuator schemas** — a `NewtonActuator` prim applying `NewtonPDControlAPI` or `NewtonPIDControlAPI` with `newton:kp` / `newton:kd` / `newton:ki`, linked to the single DOF it drives.

When a joint authors more than one source, the table shows a **Source** column and the detail panel shows a matching per-joint **Source** selector; the two stay in sync. Selecting a source shows that backend’s gains, with the active one tagged `(Active)`:

- **Which source is active.** A Newton actuator is backend-independent: while it drives a joint, its Kp/Kd/Ki are the active source regardless of the selected backend. MuJoCo (`mjc:*`) gains are the active source only when the Newton **MuJoCo** solver is running and no Newton actuator drives the joint; otherwise the PhysX `DriveAPI` drive is active.
- **Editable versus read-only.** Only the active source is editable and testable. The other sources are shown read-only for inspection and comparison — in particular, `mjc:*` gains are editable and testable only under the Newton MuJoCo solver and are read-only otherwise.
- **Test routing.** Test commands are always routed to the active source: position/velocity targets drive the joint through whichever of DriveAPI, the MuJoCo solver, or the Newton actuator is currently active for that joint.

For editable PhysX DriveAPI gains, the detail editor also offers a **natural-frequency** tuning mode. See [Tuning Gains](Robot_Setup.md).

## Advanced actuator parameters

The **Advanced Actuator Parameters** section of the joint detail panel exposes the per-joint settings that are not drive gains: **Armature**, **Max Drive Force**, **Max Joint Velocity**, and **Joint Friction**. For a joint driven by a Newton actuator the section instead shows that actuator’s control-range, force-limit, saturation, and anti-windup values, read-only. The section does not expose the drive type. The Gain Tuner reads it only to convert between gains and natural frequency; to change it, edit the joint’s `UsdPhysics.DriveAPI` drive in the **Properties** panel.

### Shared single-axis settings

For revolute and prismatic joints, **Armature**, **Max Joint Velocity**, and **Joint Friction** use the shared `NewtonJointAPI` attributes `newton:armature`, `newton:velocityLimit`, and `newton:friction`. Editing these fields under PhysX or Newton changes the same authored settings. The `newton:` prefix does not mean that you must copy the value to a separate PhysX setting. The advanced-parameter **Copy To PhysX** and **Copy To Newton** buttons have been removed.

The tuner also maintains an `angular` or `linear` `PhysxJointAxisAPI` compatibility mirror for the PhysX runtime shipped with this release. PhysX reads an authored axis override first, then legacy armature or velocity-limit values, then shared values. The field explains the value in effect. Editing a parameter synchronizes its shared and axis values, except for the distinct friction efforts described below. Creating the axis API preserves existing authored armature and velocity settings, so editing one parameter does not reset another parameter’s limit.

**Joint Friction** is a friction effort, not the legacy dimensionless `physxJoint:jointFriction` coefficient. A single friction edit sets matching static and dynamic PhysX friction efforts. If an axis already has different static and dynamic efforts, the PhysX field is read-only; edit those efforts separately in **Properties**. Under Newton, the shared single-axis friction value remains editable and preserves that distinct PhysX pair. The tuner preserves legacy friction coefficients without converting them to efforts, and leaves passive joint damping unchanged.

The text below each field and its table-cell tooltip explain the authored source, applicable legacy fallback, and any ignored or overridden values. A runtime measurement that differs from the authored armature or velocity limit is reported separately. In particular, a shared armature attribute authored outside the tuner may need its PhysX axis mirror before the running PhysX engine consumes it.

### Rotational D6 axes

For a D6 joint under PhysX, select the row for the rotational degree of freedom to edit. Armature, Joint Friction, and Max Joint Velocity use the selected `rotX`, `rotY`, or `rotZ` instance of `PhysxJointAxisAPI`. Each axis retains its own values. The first edit creates the selected axis instance if needed; merely viewing its defaults does not modify USD.

**A rotational D6 example: editing the selected Y axis updates its table row and detail fields while the X axis retains its separate values.**

These advanced fields are read-only for translational D6 axes and for D6 joints under Newton, with an explanation in the detail panel. The same restriction on differing static and dynamic friction efforts applies to rotational D6 axes.

### Engine defaults

A parameter that no schema authors still has a value in the simulation, so the field shows the engine’s own default, muted and marked `(default)`, rather than a zero nobody chose. Armature defaults to `0` under both Newton and PhysX, and an unclamped velocity limit reads `unlimited`. While the timeline is playing, the panel prefers what the running engine reports for armature and the velocity limit over the documented default, because that value is measured rather than assumed.

A `(default)` reading is what the engine will simulate, not an opinion recorded in the asset. Nothing is written to USD until you type a value into the field, and saving never turns a default into an authored value.

### Backends the panel cannot author for

These three fields require a supported engine and joint axis. When the active engine is one the Gain Tuner has no schema for — `remotesim`, an engine it does not recognize, or an engine query that returned nothing — the fields are disabled and the section states why, and the matching table columns are hidden. In this state the **Backend** tag reads the engine’s own name, or `unknown` when the engine could not be read at all. The drive gains, the tests, and the charts are unaffected.

**Note**

Newton reads armature, joint friction, and the velocity limit from the stage once, when the simulation starts, so an edit made while the timeline is playing does not reach the running solver. Stop and play again to apply it — the panel says so while Newton is playing. PhysX picks up such an edit on the next step.

For where each schema’s tuned values are written on save, see [Save Targets and Backend Mirroring](Robot_Setup.md).

## Tuning Gains

The Joint Gains are a pair of Stiffness and Damping values that are used to drive the joint. They are applied to the joint in the form of a drive that applies an effort (Force/Torque) to the joint, based on the error between the desired position and velocity or both. This Effort is computed as:

\[Effort = K_p * (Position_{Desired} - Position_{Current}) + K_d * (Velocity_{Desired} - Velocity_{Current})\]

Where \(K_p\) is the Stiffness and \(K_d\) is the Damping.

From this formula, you can describe the different modes of the joint drive:

- Position Drive: When the joint drive is in position mode, the desired position is the target position. This requires the stiffness to be greater than `0`, and the damping to be any value.
- Velocity Drive: When the joint drive is in velocity mode, the desired position is the current position, and the desired velocity is the target velocity. This requires the stiffness to be `0` and the damping to be any value.
- None: When the joint drive is in none mode, the joint drive is not active. The joint can still be controlled by applying a direct effort. This requires the stiffness to be `0` and the damping to be `0`.
- Mimic: When the joint drive is in mimic mode, the joint drive is driven by the mimic joint. This means that the joint drive will not be active, but the mimic joint’s attributes of Natural Frequency and Damping Ratio can still be configured through the Tuner.

This Dampener-Spring model can also be described in terms of the natural frequency and damping ratio:

\[ \begin{align}\begin{aligned}\omega_n = \sqrt{\frac{K_p}{m}}\\\zeta = \frac{K_d}{2 m \omega_n}\end{aligned}\end{align} \]

Where \(\omega_n\) is the natural frequency and \(\zeta\) is the damping ratio, and \(m\) is the computed joint inertia based on the mass of the robot at both sides of the joint. The damping ratio is such that \(\zeta = 1.0\) is a critically damped system, \(\zeta < 1.0\) is underdamped, and \(\zeta > 1.0\) is overdamped.

From the above formula, observe that there are two ways to tune PhysX DriveAPI gains:

- **Stiffness / Damping** — edit the stiffness and damping values directly, in the table or in the detail panel’s **Controller Gains** form.
- **Natural Frequency / Damping Ratio** — the Gain Tuner computes the stiffness and damping for you from a target natural frequency (Hz) and dimensionless damping ratio, using the joint’s effective inertia and drive type.

**Note**

Because the robot is a structure that is made of multiple links and moving joints, the natural frequency of each joint is dependent on the robot’s configuration. To establish a standard, the natural frequency of the robot at its home configuration is used.

### Tuning modes

For a joint with editable PhysX DriveAPI gains, the detail panel’s **Controller Gains** form has a toggle that switches between **Stiffness / Damping** and **Natural Frequency / Damping Ratio**. In natural-frequency mode the two gain fields show the target natural frequency and damping ratio; edits are converted back to drive stiffness and damping and written to the same DriveAPI attributes, so saving persists them unchanged. Natural-frequency mode needs the joint’s effective inertia, which is computed once the timeline has played; until then the fields prompt you to play the timeline. The toggle is hidden for Newton actuator gains, MuJoCo raw parameters, and mimic joints.

Natural-frequency mode uses the joint’s drive type in the conversion, but does not let you change it. For the remaining per-joint settings the detail panel exposes, see [Advanced actuator parameters](Robot_Setup.md).

The tunable Degrees of Freedom (DOF) of the robot are displayed in accordance with what is defined in the robot’s joint list.

## Tuning Workflow

Gain tuning is an iterative process. The recommended workflow moves through two stages:

1. **Set initial gains** using the position or velocity drive heuristics below.
2. **Tune and evaluate** using the built-in test modes, each targeting a different aspect of joint behavior:
   - **Snap to Limits** *(default)* — commands joints to their lower and upper limits. Use this to verify that gains are strong enough to reach the full range of motion and that limits, gains, and collision geometry are mutually consistent.
   - **Sinusoidal** — drives joints with a continuous repeating waveform. Use this to evaluate how well gains track smooth motion and to identify underdamping or overdamping from the shape of the tracking curve.
   - **Step Function** — drives joints with sudden position changes. Use this to evaluate how quickly and accurately gains respond to discrete commands, as a closer approximation of how a policy issues targets during training.

Once gains are satisfactory across these test modes, run the **Stress** test to confirm they are robust under the extreme commands typical of reinforcement learning training, and optionally the **dt Sweep** to confirm the gains still track accurately at the physics timestep you intend to ship, before moving to Isaac Lab.

**Note**

The specific tuning process may vary based on the characteristics of the robot and its control system.

### Position Drive

For each joint of the robot:

1. Start by setting the damping to zero and only tuning the stiffness. This will help you establish a stable response without the influence of the derivative term.
2. Increase the stiffness until the joint is able to converge near the target position.
3. Reduce the stiffness by one order of magnitude.
4. After setting the stiffness, add damping with one order of magnitude lower than stiffness. This will be your baseline for the parameters and in general should not overshoot. If you want a faster response, reduce damping further.
5. Fine-tune both gains around this established baseline to achieve the desired performance, considering factors such as stability, response time, and overshoot.
6. If you want to emulate a control that includes gravity compensation, select all rigid bodies of the robot and check **Disable Gravity** in the properties panel.

#### Velocity Limit and Industrial Robots

Many robots, including the majority of industrial robots, come with pre-tuned PD control for their joint drives and can be set up to have a perfect position control response, always driving at the given joint velocity limit. To reproduce this behavior, increase the joint stiffness from the previous tuning heuristic by a factor of two and define the maximum joint velocity in **Joint** > **Advanced** > **Maximum Joint Velocity** in the **Properties** panel. Run the simulation to verify the joint velocity is meeting the specification and fine-tune the stiffness until the joint max velocity limit is within tolerance. If stiffness is too high, the max velocity may still be violated, so it is not advised to add infinite stiffness to the joint — instead operate with stiffness similar to the values calibrated without a max joint velocity.

### Velocity Drive

For each joint of the robot:

1. Start by setting the **Stiffness** to zero and only tuning the damping.
2. Increase the damping until the joint is able to converge near the target velocity.
3. If the robot may carry additional load, slightly increase the damping (for example, add 10% extra) to account for the extra load.
4. You can limit the joint’s output by either setting the max joint velocity, or restricting the max joint force to impose a maximum joint load effort.

## Save Targets and Backend Mirroring

Tuned gains are written to USD layers from the **Save Target** row below the joint table. Following the NVIDIA Isaac Sim [Asset Structure](Asset_Structure.md), joint gains are a physics configuration and are saved on a physics layer.

- **DriveAPI save target.** Stiffness and damping default to the neutral, human-editable `payloads/Physics/physics.usda` layer, which stays first in the **Save Target** dropdown. The dropdown also lists every other `payloads/Physics/*.usda` layer found on the stage — for example a backend-specific `physx.usda` overlay — so you can route the DriveAPI write to a particular layer. If you make no explicit choice, `physics.usda` is used.
- **Mirror to MuJoCo (opt-in).** When DriveAPI is the active source, the **Mirror tuned DriveAPI gains to MuJoCo** checkbox controls whether saving also writes the tuned Kp/Kd into the robot’s MuJoCo (`mjc:*`) actuator parameters. It is **off by default**, so a save never touches MuJoCo actuator prims unless you opt in, and PhysX and MuJoCo gains can intentionally differ. The checkbox appears only when the robot has MuJoCo-native gains and the MuJoCo solver is not active; when ticked, its target layer defaults to `mujoco.usda`. When the MuJoCo solver *is* active, `mjc:*` is the active source and is edited and saved directly instead of mirrored.
- **Newton actuator writeback.** When a joint is driven by a Newton actuator, saving writes the tuned gains back onto the actuator prim’s `newton:kp` / `newton:kd` / `newton:ki` attributes. This is on by default because the actuator is the joint’s own active source; its target layer defaults to the actuator prim’s defining layer.
- **Advanced joint parameters.** Armature, joint friction, and the velocity limit are routed per schema rather than to one layer. An authored `newton:*` value is engine-neutral, so it joins the DriveAPI gains on the selected **Save Target** layer (`physics.usda` by default). Authored `physxJointAxis:*` values (including single-axis compatibility mirrors and rotational D6 settings) and legacy `physxJoint:*` values go to the `physx.usda` overlay when the robot has one, and otherwise stay on the layer that already defines them. Axis values are saved with the corresponding API instance, including both friction efforts. Only values that are explicitly authored are written: a parameter left at an engine default is never stamped into the asset. See [Advanced actuator parameters](Robot_Setup.md).

Press **Save** to author the collected edits into the chosen layers. This save operation is separate from storing the [test home](Robot_Setup.md), which belongs to the stage root layer.

## Test Gains

The **Test Gains** tab hosts the validation workflow in two collapsible sections: **Test Gains Settings** (run button, duration, mode selector, per-mode options, and the per-joint test-configuration table) and **Charts**, which holds the results tables and the trajectory plots. A progress bar appears while a test runs. The tab offers a suite of tests that let you quickly assess the quality of the current set of gains under different conditions. Each test is divided by *sequences*, where a sequence is a group of joints tested together. The sequence is defined per joint and is an index of the order in which the test runs. Before each sequence, the robot resets to its selected test home with zero root and joint velocities and zero applied joint efforts.

All tests send position commands for position drives and velocity commands for velocity drives. In position commands the target velocities are always zero, so that joint damping is properly evaluated. In a real control scenario a proper trajectory command should be sent, where the velocity command is equivalent to the integrated positions of the designated trajectory. Joints driven by a Newton actuator or by active MuJoCo-native gains are commanded during tests as well; their targets are converted to motion by the actuator or MuJoCo solver.

The test modes share the same setup steps:

1. In the per-joint test-configuration table, enable the **Test** checkbox for the joints you want to evaluate.
2. Assign joints to sequences. Joints in the same sequence are tested simultaneously; joints in different sequences are tested one group at a time, with the robot resetting to its home configuration between sequences. Group joints that are expected to move together.
3. Select the desired test mode in the **Test Mode** selector (**Snap to Limits**, **Sinusoidal**, **Step Function**, **Stress**, or **dt Sweep**), configure its parameters, and press **Run Test**. You do not need to press **Play** first: **Run Test** starts the timeline when the simulation is not already playing. While a test runs the button becomes **Cancel Test**.

Repeat — adjust gains, re-run, observe — until results are satisfactory. Each test mode surfaces different information, so it is useful to work across several rather than treating any one as definitive.

### Test home positions

The **Test home positions** section inside **Test Gains Settings** is **collapsed by default**. Expand it when you need to inspect or change the pose restored before each test sequence.

**Test home positions starts collapsed, leaving the test mode and per-joint configuration visible.**

1. Select the robot and press **Play** to initialize its articulation. If you opened the section before playing, its joint fields populate when initialization finishes.
2. Expand **Test Gains** > **Test Gains Settings** > **Test home positions**. Angular fields use degrees under both engines; linear fields use the stage’s distance units.
3. Edit the positions to set the intended test home. Values must be finite and within joint limits. An invalid edit is rejected and the previous value stays visible.
4. Click **Apply home** to move the robot to that pose at rest. Editing the fields alone does not move the robot, and **Apply home** does not store the pose in USD.

**Expanded home controls show angular positions in degrees. This example sets the first joint to -32.7 degrees; choose values appropriate to your own robot and test.**

**Capture current** replaces the test home with the live joint positions. Without a valid stored home, the tuner captures the live pose on its first initialization. The robot may already have moved after **Play**, so inspect the values before using them as your reference pose. Reinitialization and engine changes on the same robot retain the selected home, including unstored edits. The home controls are disabled during a test.

To retain a home after reopening the stage, click **Store in USD**, then use **File > Save** (or **Save As** for a new stage). The tuner stores the joint positions on the robot in the stage root layer, keyed by robot-relative joint path and degree of freedom. This keeps positions associated with the correct joints even if the backend changes their display names or ordering. Incompatible or invalid stored data produces a warning and falls back to the live pose. Saving tuned gains to a separate physics layer does not save this stage-level home.

**Note**

Test home positions configure the start of Gain Tuner tests. They do not change the robot’s startup pose in other applications or its Isaac Lab initialization.

A warning identifies a home outside the configured position-test travel, because the initial movement contributes to **Peak** and **RMS** tracking errors. A home inside the travel can still differ from the first command. To isolate the commanded response, choose a home matching that command and check the first recorded position before interpreting the gains.

### Reviewing results

Results appear on the **Test Gains** tab above the trajectory charts. **Sinusoidal** and **Step Function** show per-joint metric blocks for the joints selected in the color picker. Selecting a joint also shows its trajectory in the **Position** charts below. An **Effort** chart appears only when the active backend reports measured joint forces; see [Visualizing Results](Robot_Setup.md).

**Snap to Limits**, **Stress**, and **dt Sweep** show a verdict banner above an all-joints results table with one row per tested joint and a color-coded **Result** cell:

- **Snap to Limits** — verdict banner (**ALL JOINTS PASSED**, **ALL GAINS OK - SOME JOINTS BLOCKED**, or **SOME JOINTS FAILED**) above a table of per-limit mean error, max error, and settle time, with a color-coded result (green pass, amber blocked, red fail). Settling time is reported here because it is meaningful for the snap-to-limits response.
- **Stress** — a mode/seed context line and verdict banner (**ALL JOINTS STABLE** or **INSTABILITY DETECTED**) above a table of max velocity, trigger time, trigger velocity, and result (green stable, red unstable).
- **dt Sweep** — verdict banner (for example **ALL ACCURATE AT TARGET DT** or **ACCURACY DEGRADED AT TARGET DT**) above a table of settle time at the target dt, steady-state error, and the accuracy cliff, plus **Settle Time vs dt** and **Steady-State Error vs dt** charts.

The **Step Function** mode additionally reports a per-joint **overshoot** metric (percent of the step magnitude). Overshoot is reported only for Step Function, because it is the only mode whose command is a clean step-and-hold; Snap to Limits reports its own per-limit error and settle-time metrics instead, and the Sinusoidal and Stress modes report peak/RMS tracking rather than overshoot.

### Snap to Limits

The recommended starting point for evaluating a new or modified robot. It commands each joint to its lower limit, holds, then to its upper limit, holds, and finally returns to the home position. The test validates that authored joint limits, drive gains, and collision geometry are all mutually consistent.

Each joint approaches its target and waits to stabilize before the hold phase begins. If a joint does not settle within ten seconds, the test proceeds to the hold phase regardless. During the hold phase, position error is sampled continuously and reported as mean and maximum error over the full hold duration, making the metric robust to residual oscillation.

After the hold, each joint receives one of three classifications:

- **Pass**: Both limits reached within tolerance.
- **Fail**: A limit was not reached and the joint was still moving or oscillating, indicating a gains or dynamics issue.
- **Blocked**: A limit was not reached and the joint was stalled, typically caused by self-collisions or other physical constraints rather than a gains issue.

The total test time is variable: fast robots settle quickly and the test finishes in seconds, while slow or weak drives consume the full timeout per phase.

Per-joint results include settling time (reported separately for the lower and upper limit phases) and mean and maximum hold error at each limit.

**Parameters:**

| Parameter | Description | Default |
| --- | --- | --- |
| **Hold Duration** | Seconds to hold at each target after the joints have settled. | 1.0 |
| **Tolerance** | Position error threshold (rad or m) for the settling check and pass/fail determination. | 0.01 |
| **Disable Self-Collisions** | Temporarily disable self-collisions on the articulation during the test. Useful for distinguishing a Blocked result caused by collision geometry from a Fail result caused by insufficient gains. Applies under PhysX and Newton; on any other engine the test reports that the option cannot take effect and runs with self-collisions enabled. Both engines read the setting when the scene is cooked, so it needs `/physics/resetOnStop` enabled (the default) for the timeline restart to apply it. | Off |
| **Disable Velocity Limits** | Temporarily set joint max velocity limits to a very large value for the test duration. Useful for isolating whether a Fail result is caused by insufficient gains or by velocity limits preventing the joint from reaching its target in time. | Off |

**Interpreting Results:**

Each classification points to a different part of the system and suggests a different remedy.

- **Pass with long settling time**: The joint reaches its target but slowly, indicating the system is overdamped. Try increasing stiffness or reducing damping, then re-run to confirm settling time improves without introducing oscillation. Residual oscillation will appear as elevated mean hold error even on a passing joint.
- **Pass with high hold error**: The joint reached the limit closely enough to pass the tolerance check but is not holding cleanly — likely underdamped with residual oscillation. Try increasing damping.
- **Fail**: The joint did not reach its target and was still moving at the end of the timeout. First re-run with **Disable Velocity Limits** enabled. If the joint passes, the velocity limit is preventing the joint from reaching its target in time and the remedy is raising the velocity limit rather than adjusting gains. If the joint still fails, stiffness is insufficient and should be increased.
- **Blocked**: The joint stalled before reaching its limit. Re-run with **Disable Self-Collisions** enabled. If the joint passes, the limit is set beyond what the collision geometry allows — tighten the joint limit in USD rather than adjusting gains. If the joint remains blocked with collisions disabled, examine whether a mimic joint coupling, another joint in the same sequence, or an incorrectly authored limit is constraining motion.

**Note**

These tests identify that something is wrong and roughly where, but the magnitude of any gain adjustment still requires iteration: change gains, re-run, and observe whether the metric improves. The tests are diagnostic tools, not optimizers.

### Sinusoidal

Drives joints with a continuous sinusoidal trajectory for the test duration. Useful for evaluating how well gains track smooth, repeating motion across a joint’s range.

**Parameters:**

- **Test**: Check to include the joint in the test.
- **Period**: The period of the waveform.
- **Phase**: The phase of the waveform.
- **Amplitude**: The amplitude of the waveform, from 0 to 100%.
- **Offset**: The offset of the waveform, from 0 to 100%.

**Interpreting Results:**

Use the result plots to guide adjustments:

- **Measured position closely tracks commanded position**: gains are well-tuned for this waveform. Consider tightening the period or increasing amplitude to stress the joint further.
- **Measured position lags the command or undershoots**: stiffness is likely too low. Increase stiffness and re-run.
- **Measured position oscillates or overshoots**: damping is likely too low. Increase damping and re-run.
- **Measured position is offset from the command at steady state**: the joint drive may be saturating at its max force limit. Check the joint max force setting in the Properties panel.

### Step Function

Drives joints with a repeating step-function trajectory, alternating between a minimum and maximum position. Useful for evaluating how quickly and accurately gains respond to sudden position changes.

**Parameters:**

- **Test**: Check to include the joint in the test.
- **Period**: The period of the waveform.
- **Phase**: The phase of the waveform.
- **Step Minimum**: The minimum value of the waveform, in the joint value units of measurement.
- **Step Maximum**: The maximum value of the waveform, in the joint value units of measurement.

**Interpreting Results:**

Use the result plots to guide adjustments:

- **Measured position reaches the step target and holds cleanly**: gains are well-tuned for this step size and period.
- **Measured position overshoots and oscillates before settling**: damping is too low. Increase damping.
- **Measured position approaches the target slowly or does not reach it within the period**: stiffness is too low, or the period is shorter than the joint’s velocity limit allows. Try increasing stiffness or lengthening the period.
- **Measured position reaches the step target but with a consistent steady-state offset**: the joint drive may be saturating. Check the joint max force setting.

**Note**

A reasonable goal across the waveform test modes is to find gains that reach the commanded position with overshoot within 1% of the target. The specific tolerance depends on your application.

### Stress

The stress test subjects joints to extreme random commands to surface solver instabilities that may appear during reinforcement learning training but are invisible during normal GUI testing. It runs against whichever physics backend is active, so a result characterizes the gains under that backend’s solver and not under the other one. When training a policy with many parallel environments, the exploration space is large and joints may receive rapid, unconstrained commands across their full range. Finding these instabilities in the GUI — where iteration time is fast and the robot inspector is available — is significantly easier than diagnosing them during a training run.

Two sub-modes are available:

**Random Walk** — Every physics step, a Gaussian-distributed delta is added to each joint’s current position target. Commands are clamped to joint limits. This simulates unconstrained neural-net exploration during early policy training. The standard deviation (sigma) is expressed as a percentage of each joint’s range, so wider joints receive proportionally larger perturbations.

**Adversarial** — Every *N* physics steps, all active joints are simultaneously snapped to randomly chosen lower or upper limits (50/50 per joint). This maximizes worst-case solver load by driving extreme correlated configurations that the random walk would only hit rarely, targeting the same failure modes that arise when many parallel training environments simultaneously drive a robot to opposing extremes.

Per-joint instability detection runs every step:

- Velocity exceeding the configurable threshold marks the joint as **Unstable**.
- NaN in position or velocity marks the joint as **Unstable**.
- If neither occurs over the full duration the joint is classified as **Stable**.

The RNG seed is logged so destabilizing runs can be reproduced exactly.

**Parameters:**

| Parameter | Description | Default |
| --- | --- | --- |
| **Sub-mode** | Random Walk or Adversarial. | Random Walk |
| **Duration** | Simulation-time seconds to run. | 10.0 |
| **Velocity Threshold** | Absolute velocity (rad/s or m/s) above which a joint is flagged as Unstable. | 100.0 |
| **Sigma (% range)** | Standard deviation of the per-step Gaussian delta in Random Walk mode, expressed as a percentage of each joint’s range. | 1.0 |
| **Snap Interval** | Physics steps between random snaps in Adversarial mode. | 10 |
| **Seed** | RNG seed for reproducibility. Logged in results so a destabilizing run can be reproduced exactly. | 42 |
| **Disable Self-Collisions** | Temporarily disable self-collisions on the articulation during the test. Useful for distinguishing instabilities caused by contact events from those caused by gains. Applies under PhysX and Newton; on any other engine the test reports that the option cannot take effect and runs with self-collisions enabled. Both engines read the setting when the scene is cooked, so it needs `/physics/resetOnStop` enabled (the default) for the timeline restart to apply it. | Off |
| **Disable Velocity Limits** | Temporarily set joint max velocity limits to a very large value for the test duration. Useful for isolating whether instabilities are caused by gains or by velocity limits producing large per-step correction errors. | Off |

**Interpreting Results:**

- **Stable across both modes**: Positive evidence that the gains are unlikely to cause solver instabilities during Isaac Lab training at the configured sigma and snap interval. Document the test parameters alongside the result — a robot that is stable at 1% sigma may not be stable at 5% sigma, and this distinction matters when estimating safety margins for policy training.
- **Unstable with self-collisions enabled, Stable with them disabled**: The instability is contact-driven rather than gains-driven. Do not adjust gains in response to this result. Instead, examine whether the joint limits allow configurations where self-contact occurs and tighten limits or adjust collision geometry accordingly.
- **Unstable with self-collisions disabled**: Gains are implicated. Examine the logged time-to-instability and triggering command. A very short time-to-instability at low sigma indicates the gains are marginal even under mild perturbation and significant adjustment is needed. A long time-to-instability at high sigma indicates the gains are robust under realistic conditions and the instability is only reachable at perturbation levels a trained policy would rarely produce.
- **Unstable in Random Walk but Stable in Adversarial (or vice versa)**: The failure mode differs between the two sub-modes and the results can help narrow the diagnosis. Random Walk instabilities tend to arise from the target drifting into a problematic region incrementally. Adversarial instabilities tend to arise from the solver struggling with simultaneous extreme configurations across coupled joints.

**Isolating the responsible joints:**

When an instability is found, use the logged RNG seed to reproduce the run exactly. Then use the sequencer to re-run the test on progressively smaller subsets of the articulation, binary searching toward the minimal set of joints that reproduces the instability. This isolates which part of the kinematic chain is responsible and is significantly faster than reasoning about the full-robot result. The Robot Inspector can assist in examining the isolated subsystem.

**Note**

A Stable result is meaningful only at the sigma and snap interval values used. Record these parameters alongside results when assessing readiness for Isaac Lab training.

### dt Sweep

The dt Sweep characterizes how each joint’s position-control accuracy changes with the physics timestep. It runs a single-timestep step-response probe at a geometric ladder of timesteps between a finest and a coarsest bound, then compares each level against the finest-dt reference to report settle-time degradation, steady-state error, and the accuracy *cliff* — the coarsest timestep whose accuracy still tracks the reference. Use it to confirm that gains that pass at a fine timestep still behave acceptably at the timestep you intend to simulate at.

Each joint is classified at a **target dt** (the timestep you plan to ship). While the sweep runs, the progress readout names the current level, for example `dt level 3/10: 120 Hz (dt=0.00833 s)`.

**Parameters** are grouped into **Timestep range** (dt Max, dt Min), **Probe** (number of steps, target dt, per-level settle timeout, hold duration), and **Accuracy thresholds** (settle tolerance and the maximum allowed settle-time and steady-state-error degradation before a joint is flagged). Each field carries a units label and an explanatory tooltip. The dt Max / dt Min bounds are validated before the sweep runs: reversed, equal, non-positive, or non-finite bounds are rejected with a notification and the sweep does not start.

**Interpreting Results:** the verdict is one of **ALL ACCURATE AT TARGET DT**, **ACCURACY DEGRADED AT TARGET DT**, **JOINTS DID NOT SETTLE AT TARGET DT**, or **REFERENCE DT DID NOT SETTLE (INDETERMINATE)**. A joint is indeterminate when its finest-dt reference run never settled, so there is no valid baseline to measure degradation against. The **Settle Time vs dt** and **Steady-State Error vs dt** charts plot the swept metrics against the timestep for the joints selected in the color picker.

## Visualizing Results

The **Position** charts plot each tracked joint’s measured trajectory against the commanded trajectory. On backends that report measured joint forces (such as PhysX), an **Effort** chart appears as well and plots measured forces the same way. Select the joints to display in the color picker; results are color-coded by joint, with measured values shown as a faded version of the commanded trajectory’s color.

Each chart carries its own controls. A legend row above the plot has one checkbox per series group — **Command Joint** and **Observed Joint** on a Position chart, **Effort** on an Effort chart — that shows or hides that group, with a colored dot for every joint the group draws. The dots are read from the trace colors, so a legend entry and its trace always agree. Range sliders with type-in value fields set the visible window on each axis, and **Fit Frame View** resets both axes to the full recorded extent. Horizontal gridlines land on round values, and zero is always one of them when it falls inside the visible range, highlighted in its own color so you can read the sign and the size of an overshoot straight off the chart.

Drag the time-range handles or enter the lower and upper bounds to focus on part of a test. The sliders use the available chart width, and resizing the window preserves the selected time range. Pressing a handle keeps its current value until you drag it. Use **Fit Frame View** when you want to return to the full recorded range.

**A real UR10 step test with a home outside the commanded travel illustrates the initial movement in the measured trace. The warning explains its contribution to Peak and RMS error; the Effort chart follows below on PhysX.**

Below the axis controls, the collapsible **Value Readout** section reports every visible series at the time you hover over the plot, as one row per joint and one column per legend group. It starts closed and sits below everything else, so opening it moves neither the plot nor the axis controls. A joint with nothing to report at the hovered time — for example a series with too few samples left inside a zoomed window — shows `-` rather than a blank cell.

**Important**

The **Effort** chart requires measured joint forces from the physics backend. The **Newton** backend does not currently provide them, so when Newton is active — for example after selecting **Newton** in the standard Isaac Sim application — the Effort chart is omitted. The Position charts and the numeric results tables are unaffected. Seeing only Position charts on Newton is expected behavior, not a failed or incomplete test.

**Note**

A joint that loses stability mid-test stops producing usable samples — it either records non-finite values or winds up far past its own travel limits. On the **Position** chart those samples are left off: the trace ends where the response diverged, both axes open on the part of the run that is still readable, and a footer note reports both. Without this, one non-finite or astronomical sample would set the shared axis range and flatten every trace into what looks like an empty chart. Read a trace that stops early as a diverged joint that needs re-tuning, not as the joint’s response, and use **Fit Frame View** to see the full recorded extent.

The bound each joint is held to comes from its own position limits, so it does not change with the test mode, the commanded amplitude, or which other joints are selected. A joint whose limits do not bound anything — a continuous revolute — falls back to its own commanded peak. The **Effort** chart has no equivalent reference, so only non-finite effort samples are omitted there; a joint that diverges to a large but finite effort still stretches that chart’s range.

Even if a joint is not listed in the Robot Schema, it is still visualized in the plots if it is part of the physical robot.

To select more than one joint, hold **Ctrl** and click on the desired joints, or select the first joint and hold **Shift** and click the last joint to select all joints between them.

**Note**

Visualization results are only available after tests have finished running. Depending on test configuration, this may take some time.

## Tips

- Disable gravity if your robot has built-in gravity compensation or a separate gravity compensation controller.
- Group joints that are expected to move together and tune each group individually first, then combine them for a final test. For a humanoid robot, for example, you may want to separate the legs and arms.
- Reduce the maximum speed of a joint that you are tuning if it is not expected to be commanded to move that fast in practice. Most default maximum velocities in USD are likely impractically high.
- When running the Stress test, document the highest sigma at which all joints are Stable — this is a practical safety margin for your Isaac Lab training configuration.
- If a joint is Blocked in Snap to Limits, use **Disable Self-Collisions** to confirm the cause before adjusting gains.

## Further Learning

- The [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md) tutorial for a hands-on walkthrough using the UR10 manipulator.

---

<!-- page: robot_setup/ext_isaacsim_robot_setup_sysid | System Identification Extension -->

# System Identification Extension

The System Identification extension estimates robot simulation parameters from recorded motion. Use it when a robot asset is structurally correct, but its simulated joint motion or effort response does not match measurements from the reference robot.

**From left to right: excite and record the reference system, reproduce the motion with an initial model, then identify and validate parameters that close the simulation gap. The orange pose makes the initial mismatch visible; the green pose recovers the reference behavior.**

The System Identification UI is not enabled by default. Open **Window > Extensions**, search for **system identification**, and enable `isaacsim.robot_setup.sysid.ui`. The interactive extension automatically enables the `isaacsim.robot_setup.sysid` backend. Open the tool from **Tools** > **Robotics** > **Asset Editors** > **System Identification**.

## Overview

System Identification replays recorded commands in simulation, compares the simulated response with measured telemetry, and adjusts selected model parameters to reduce the residual error. The extension provides:

- A guided five-step workflow for the robot, parameters, motion data, solve, and results, with a validation check on each setup step and a readiness check before the solve.
- CSV, ROS 2 bag, MCAP, and local LeRobot-format trajectory ingestion.
- Joint-state, effort, and end-effector-pose residuals.
- Joint-drive, actuator, rigid-body, inertia, joint-limit, and command-delay parameter families.
- Interactive Isaac Sim PhysX and direct Newton MuJoCo rollout paths.
- Exportable headless configurations for differentiable Newton Featherstone rollouts.
- Levenberg-Marquardt, CMA-ES, Bayesian, and Adam optimization backends.
- Training and held-out validation chunks, parameter sensitivity estimates, USD writeback, and provenance.
- Exportable run specifications and a headless job API for repeatable automation.

Conceptually, the solver searches for parameters \(\theta\) that minimize a weighted sum of differences between measured and simulated signals:

\[\theta^* = \underset{\theta}{\operatorname{argmin}} \sum_k \sum_r w_r \left\|y_{r,k}^{\mathrm{measured}} - y_{r,k}^{\mathrm{simulated}}(\theta)\right\|^2\]

Here, \(r\) is an enabled residual channel, such as joint position, velocity, effort, end-effector pose, or another recorded state signal. Parameter bounds keep the search inside a physically meaningful region.

System Identification complements the [Gain Tuner](Robot_Setup.md). The Gain Tuner evaluates and edits joint-drive gains directly. System Identification fits selected drive, actuator, inertial, and timing parameters against recorded trajectories and validates the fitted model on data withheld from optimization.

For a complete fixed-base Franka walkthrough using recorded MCAP motion, measured command alignment, Newton MuJoCo CMA-ES rollouts, and held-out acceptance gates, see [Tutorial 14: System Identification of a Franka](Robot_Setup.md).

### What you can identify

Enable only parameters represented by the selected simulator and exposed by the recording.

| Parameter family | Examples | Useful excitation or measurement |
| --- | --- | --- |
| Joint drive and friction | Friction, stiffness, damping, integral gain, and armature. | Reversals, varied speeds, accelerations, and free-space joint motion. |
| Actuator dynamics and timing | Integral gain and actuator command delay. | Fast command transitions, accurate timestamps, and motion that exposes stateful controller behavior. |
| Rigid-body mass properties | Global or per-link mass, center of mass, and inertia. | Coupled multi-joint motion, varied configurations, acceleration, and measured effort. |
| Joint limits | Lower and upper limit scales. | Slow, supervised motion near the usable range. |

The window offers every family in this table except actuator command delay, which is a run-spec-only parameter. To identify it, set `parameters.space.include_command_delay` to `true` in an exported run specification, add an `actuator_command_delay_seconds` entry to `parameters.selected`, and run the specification headlessly. Command delay requires `simulation.actuator_runtime` set to `newton_explicit` or `mixed`.

Several parameter combinations can produce similar motion. Start with the smallest plausible parameter set, fit it, and expand only when the validation checks and the fitted result support it. Narrow, physically justified bounds are more effective than broad bounds.

## Prerequisites

Prepare the following inputs:

1. `isaacsim.robot_setup.sysid.ui` enabled from **Window > Extensions** (search for **system identification**).
2. A USD stage that contains the robot articulation.
3. The robot prim path, such as `/World/Robot`.
4. Time-synchronized command and measured joint-position samples.
5. Joint velocity, effort, or end-effector-pose samples for any additional residuals.
6. One or more trajectories that excite the parameters being estimated.
7. A separate motion segment for validation, when possible.

Tutorial assets for the Franka and double-pendulum walkthroughs live in the Content Browser at `Isaac/Samples/SystemIdentification/`. The packaged Franka tutorial root is `Isaac/Samples/SystemIdentification/franka_sysid_tutorial/`. Preserve its `assets/`, `config/`, `data/`, and `results/` subdirectories when you copy the tutorial for local or headless use.

The telemetry command must represent the input that reached the modeled controller. Record commands and measurements from a shared clock, or measure their alignment offset explicitly. Verify effort location, frame, and sign conventions before using effort residuals.

For the signals each source must carry, the CSV column layout, and the mapping file, see [Telemetry and mapping reference](Robot_Setup.md).

## Trajectory generation and excitation

This extension consumes recorded trajectories; it does not generate excitation trajectories. Identification quality depends more on the information in the recording than on the number of optimizer iterations. You cannot recover a parameter if the motion never exposes its effect.

For a practical first recording:

- Exercise every joint associated with the selected parameters.
- Include changes in speed and direction to separate friction from damping.
- Include acceleration and coupled multi-joint motion when identifying mass and inertia.
- Use multiple amplitudes or frequencies instead of repeating one operating point.
- Avoid abrupt command discontinuities and sustained saturation.
- Begin with conservative velocity, acceleration, effort, and workspace limits on a physical robot.
- Keep a distinct trajectory or chunk out of the solve for validation.
- Use fixed-base or in-air motion when preparing a headless differentiable Featherstone run.

Periodic sine sweeps, multisines, or smooth spline trajectories are common starting points because you can control their bandwidth, amplitude, derivatives, and hardware constraints. The best trajectory is not necessarily the most aggressive one. It is the safest trajectory that makes the selected parameters distinguishable above measurement noise.

For deeper treatment of excitation design, refer to:

- [Optimal Robot Excitation and Identification](https://doi.org/10.1109/70.631234).
- [On Finding Exciting Trajectories for Identification Experiments Involving Systems with Nonlinear Dynamics](https://doi.org/10.1177/027836498900800603).
- [Robot Excitation Trajectories for Dynamic Parameter Estimation Using Optimized B-Splines](https://elib.dlr.de/76903/).
- [Adversarial Generation of Informative Trajectories for Dynamics System Identification](https://arxiv.org/abs/2003.01190).

These resources describe experiment-design methods, not trajectories that are automatically safe for a specific robot. Validate generated commands against the robot’s joint, velocity, acceleration, effort, and workspace constraints before hardware execution.

## Workflow presets

A workflow preset pre-fills the simulation engine, solver, and parameter selection for a common use. Open the **Options** menu at the top right of the System Identification window and select an entry under **WORKFLOW PRESET**. Applying a preset changes the normal controls without locking them, and every setup step must be validated again. Select **None** to keep the current settings.

A workflow preset in the window, the `--recipe` option of the headless solve tool, and a *recipe* in the extension overview are the same thing: one of the bundled files in the table below, selected by name.

| Preset | Intended use |
| --- | --- |
| `contact_rich` | Contact-heavy identification for probes, grippers, and manipulation fixtures. |
| `dexterous_hand` | High-degree-of-freedom hand calibration focused on drive gains, limits, and contact behavior. |
| `drive_calibration_inair` | In-air friction, stiffness, and damping calibration on the differentiable Newton Featherstone bridge. |
| `full_inertial_inair` | In-air per-link mass, center of mass, inertia, and joint-drive calibration on the differentiable Newton Featherstone bridge. |
| `manipulator` | Free-space arm identification with rigid-body and joint-drive parameters. |
| `quadruped` | Legged-robot identification with joint-drive, mass, and center-of-mass parameters. |

Presets are starting points. Confirm the engine, controller feedforward, parameter bounds, and output settings for the actual robot. The in-air presets select the differentiable Featherstone path, which runs from an exported run specification through the headless entry point.

## Identification workflow

The window is a five-step workflow:

**1. Robot** \(\rightarrow\) **2. Parameters** \(\rightarrow\) **3. Motion Data** \(\rightarrow\) **4. Solve** \(\rightarrow\) **5. Results**

Select a step from the tab strip at the top of the window, or use **Back** and **Next** at the bottom. The first three steps are setup steps. Each ends with a **Validation Check** list and a **Validate** button. **Validate** runs the checks for that step, lists every check as a pass or a failure, and changes to **Validated** when all of them pass. A step opens only after every step before it is validated, and **Results** opens after a solve completes.

Changing a setting clears the validation of its step and of the steps after it, so validate again after an edit. Opening a different stage clears every validation and returns the workflow to **Robot**. The window restores the current step, settings, and parameter edits when you close and reopen it in the same session.

**The **Motion Data** step with a loaded recording, one training segment, one validation segment, and a passed validation check.**

### 1. Robot

Select the robot articulation and the engine that simulates candidate parameters.

- **Robot Prim Path** is the articulation root. Type the path or use the browse button next to the field.
- **Viewport Mode** selects between **Render Preview (Slower)**, which keeps live viewport updates during optimization, and **Disable Preview Rendering (Faster)**, which skips full rendering. The preview shows **Isaac Sim - PhysX** rollouts. The Newton engines run their own models outside the stage, so the viewport is paused for the duration of their solves in either mode.
- **Simulation Engine** selects the execution path. A settings section for the selected engine appears below it.
- **Robot Viewport** shows a still image of the active viewport. The window captures it when the panel first shows a valid robot and again after each change on the **Robot** step. Select **Match Viewport** to capture the image again after you move the viewport camera. The **Motion Data** and **Solve** steps show the same panel.

| Simulation engine | Use |
| --- | --- |
| **Isaac Sim - PhysX** | Interactive. Uses the open stage and its authored USD drives, and steps the application timeline during the solve. **Control Method** selects the existing robot drives or explicit Newton Proportional-Derivative (PD) actuators. **Test Execution**, **Environment**, and **Cloning** control how candidate environments are cloned and run. |
| **Newton - MuJoCo** | Interactive or headless. Runs direct Newton rollouts without the application timeline and evaluates candidates in batches. **Control Algorithm** selects PD or Proportional-Integral-Derivative (PID) control, **Feedforward** selects `None`, `Gravity`, or `Inverse Dynamics`, and **Effort Clamp** selects the effort-limiting policy: `Max Effort`, `DC Motor`, or `None`. **Device** selects CPU or GPU, and **CUDA Graph Capture** is available on GPU. |
| **Newton - Featherstone (Differentiable)** | Headless only. Configure it in the window, export the run specification from the **Options** menu, and run it headlessly. The **4. Solve** step reports a blocking **Simulation engine** finding for this engine, and **Start Solve** stays unavailable. It supplies exact gradients for its supported drive and inertial parameters. The controller is always PD, so the section has no **Control Algorithm**. A **Maximum Effort Clamp** check box replaces **Effort Clamp**, and **Featherstone Substeps** sets the integration substeps for each command sample. |

Controller feedforward must match the controller that produced the recorded motion.

**Important**

**Simulation Engine** does not change the physics of the running application. It selects the engine that the System Identification job simulates candidate parameters on, in the window and in an exported run specification. The viewport and the timeline keep using the physics the stage is configured for.

MuJoCo advances each recorded interval with physics steps no larger than the active physics timestep. Commands are held between samples; explicit actuators update at each physics step. Sampling settings control the reported trajectory grid and rollout sample budget separately from this internal stepping.

Direct Newton rollouts run their own models inside the Isaac Sim process. Headless tools start a `SimulationApp`. These entry points require the Isaac Sim runtime.

The execution host, physics backend, and actuator runtime are separate run-spec choices. The **Robot** step sets some of them and leaves the others at the value the run specification already holds:

| Run-spec field | Where it is set |
| --- | --- |
| `simulation.engine` and `simulation.newton.solver` | **Simulation Engine**. |
| `simulation.actuator_runtime` | **Control Method**, for **Isaac Sim - PhysX** only: `implicit_drive` for the existing robot drives, or `newton_explicit` for explicit Newton PD actuators. For the Newton engines the window keeps the current value, which is `auto` in a new session. Set `mixed` in the run specification. |
| `simulation.physics_backend` | Run specification only. The window keeps the current value, which is `auto` in a new session. |
| `simulation.explicit_actuator_policy` | Run specification only. The window keeps the current value, which is `authored_only` in a new session. |

A workflow preset can also set these fields. For example, the in-air presets set `simulation.physics_backend` to `newton`.

A direct Newton solver selection does not silently coerce the actuator runtime: `auto` resolves to mixed ownership for MuJoCo and explicit ownership for Featherstone. Runs can use implicit USD drives, explicit Newton actuators, or a mixed arrangement. Each joint has exactly one control owner during a rollout.

The same capability contract is used by preset synthesis, the validation and readiness checks, and runtime bridge construction:

| Execution path | Identifiable parameter families | Simulated residual channels | Important exclusions |
| --- | --- | --- | --- |
| Isaac Sim + PhysX | All registered joint, actuator, mass, center-of-mass, inertia, and joint-limit families. | Position, velocity, torque, end-effector pose, and contact force. | Integral gain and command delay require an explicit or mixed actuator runtime. |
| Isaac-hosted Newton | All registered families except joint friction. | Position, velocity, and end-effector pose. | No torque or contact-force residual. The hosted tensor interface does not expose projected joint force, incoming link force, or mutable joint friction. |
| Direct Newton MuJoCo | Friction, drive gains, integral gain, armature, command delay, mass, center of mass, and inertia. | Position, velocity, and torque. | No joint-limit scale, end-effector-pose residual, or contact-force residual. |
| Differentiable Newton Featherstone | Friction, stiffness, damping, mass, center-of-mass offsets, and log-Cholesky inertia. | Position, velocity, and applied torque. | Contact-free; no armature, integral gain, command delay, joint-limit scale, end-effector-pose residual, or contact-force residual. |

Newton’s model and USD schema can represent joint friction, but Isaac-hosted Newton cannot currently expose that property through the tensor getter/setter needed to change each optimization candidate. Consequently, joint-friction identification is supported by direct Newton and PhysX, not by the Isaac-hosted Newton bridge. Commanded actuator effort is not substituted for missing projected or incoming forces because those quantities have different semantics.

### 2. Parameters

Choose the parameters to identify. The **Joints** tab lists the robot’s joints with the **Robot Synoptic** view, and the **Mass** tab lists its links with the **Mass Distribution** view.

- Select a row to edit one joint or link. Select several check boxes, or the check box in the list header, to edit the same parameters on all checked rows together.
- **Mute Joint for Identification** and **Mute Link for Identification** exclude the selected rows from the solve. Muted rows are dimmed in the list.
- Each parameter row has a check box that includes it, and **Initial**, **Min**, and **Max** values. A locked row is not supported by the selected engine or controller.

| Group | Parameters |
| --- | --- |
| **Joint Dynamics** | **Friction Scale** and **Armature**. |
| **Drive Gains** | **Stiffness Scale** and **Damping Scale**. **Integral Gain** is added when the Newton - MuJoCo PID controller is selected. The group is named **Controller Gains (PD)** when explicit Newton PD actuators are selected. |
| **Joint Limits** | **Lower Limit Scale** and **Upper Limit Scale**. |
| **Mass** | **Scale**, on the **Mass** tab. |
| **Center of Mass** | **Offset X**, **Offset Y**, and **Offset Z**, on the **Mass** tab. |
| **Inertia Tensor** | The six log-Cholesky components **L00** to **L22**, on the **Mass** tab. |

The step has no row for actuator command delay. That parameter is set in the run specification, as described in **What you can identify**.

Scale parameters multiply the value authored on the stage, so an initial value of 1 preserves the authored value. A new session includes every supported parameter of every joint and link except the joint limit scales. Reduce the selection to what the recording can constrain before you validate. A zero-width, unphysical, or excessively broad interval can make a solve invalid or poorly conditioned.

The validation check reports the number of included parameters, whether every included parameter has valid bounds, and whether the selected engine and controller support every included parameter.

### 3. Motion Data

Load the recorded motion and divide it into segments.

Under **Source**, set **Source Type**, **Motion Data**, the optional **Motion Data Mapping**, and the optional **Segment Definition**, then select **Load Data**.

| Source Type | Expected input |
| --- | --- |
| CSV | Time, commands, measured joint position, and optional velocity, effort, or pose columns. |
| ROS 2 bag | A ROS 2 bag directory or compatible recording plus a topic mapping. |
| MCAP | An MCAP file plus a topic mapping. |
| LeRobot | A local LeRobot-format dataset. |

Local LeRobot-format ingestion requires PyArrow 24.0.0 in the active environment. CSV, MCAP, and ROS 2 bag ingestion do not require PyArrow. A mapping file resolves source-specific topics or columns into the canonical signals. A segment definition is a run folder or manifest that defines segments. For the column layout, the mapping keys, and the required signals, see [Telemetry and mapping reference](Robot_Setup.md).

The **Segment Timeline** shows the recording and its segments. A new recording loads as one training segment that spans the whole recording.

- Drag the playhead, type a time in the field next to **Split at playhead**, or use the transport controls to move through the recording. The **Robot Viewport** poses the robot from the recording at the playhead.
- **Split at playhead** divides the selected segment in two.
- **Command Offset** shifts the recorded commands in time to align them with the measured response. Changing it reloads the data.

Select a segment in the timeline to edit it under **Selected Motion Segment**:

- **Name** and **Tag** label the segment. The tag groups results by motion type.
- **Data Use** assigns the segment to **Training** or **Validation**. Training segments contribute to the solver cost. Validation segments are held out and evaluated after the solve.
- **Weight** sets a training segment’s relative contribution.
- **Start** and **End** set the segment bounds in seconds from the start of the recording.

Segment times are measured from the start of the recording. Segments must stay inside the recording and must not overlap. Reserve at least one validation segment.

The validation check covers file loading, timestamp validity, the required position, velocity, and command signals, segment definitions, optional signals, sample timing, joint excitation, the command signal, command alignment, the validation holdout, and identifiability of the included parameters from the training segments. When the measured response trails the command, the **Command alignment invalid** row reports the delay and the value to enter in **Command Offset**.

Playing the timeline before validating is optional. It lets you confirm that the previewed motion matches the motion you recorded.

### 4. Solve

Configure the optimizer, check the setup, and run the optimization.

Under **Optimization**, leave **Optimizer** set to **Auto** for a first run.

| Optimizer | Best fit |
| --- | --- |
| Levenberg-Marquardt | Smaller, smooth least-squares problems. |
| CMA-ES | Delay, higher-dimensional, or non-smooth searches. |
| Bayesian | Expensive derivative-free evaluations with a modest evaluation budget. |
| Gradient Descent (Adam) | Supported headless differentiable Featherstone problems. |

**Auto** resolves from the run specification, in this order:

1. Adam, for the differentiable Featherstone engine, unless a command-delay parameter is selected or the contact-force residual weight is positive.
2. CMA-ES, when a command-delay parameter is selected, when the contact-force residual weight is positive, or when more than eight parameters are selected.
3. Levenberg-Marquardt, for every other problem.

Two limits bound the run:

- **Max Iterations** limits the optimizer iterations.
- **Max Rollout Steps** limits the samples simulated from each segment. A direct Newton rollout keeps the recording’s sample rate, so the limit counts recording samples. An Isaac Sim - PhysX rollout takes one physics step per sample.

**Solver Settings** shows the settings of the selected optimizer, the sampling policy, and the residual weights:

| Optimizer | Settings |
| --- | --- |
| Levenberg-Marquardt | **Initial Damping** and **Finite Difference Step**. |
| CMA-ES | **Initial Step Size**, **Batch Size**, and **Seed**. |
| Bayesian | **Initial Samples**, **Acquisition Candidates**, **Batch Size**, and **Seed**. |
| Gradient Descent (Adam) | **Learning Rate**, **Restarts**, and **Seed**. |

The optimizer choice and the CMA-ES, Bayesian, and Gradient Descent settings are remembered between sessions. The other settings on this step are not.

**Resampling** selects when the recording is resampled onto an even grid before the rollout:

- **Auto** resamples only when the recording needs it.
- **Always** resamples every segment.
- **Off** uses the recorded samples as they are.

Direct Newton rollouts need evenly spaced samples, so use **Auto** or **Always** for a recording with timestamp jitter.

**Residual Weights** sets how much the **Position**, **Velocity**, and **Effort** errors contribute to the cost:

- A weight of 0 leaves a channel out.
- **Effort** is 0 by default. Raise it to identify a parameter that shows mainly in joint effort, such as friction.
- Give a channel a nonzero weight only when the recording carries it and its conventions are known.

Changing **Max Rollout Steps**, **Resampling**, or a residual weight repeats the readiness check.

Review **Outputs** before running:

- **Apply Optimized Parameters to USD** authors the identified values in the open stage. Save the stage to keep them.
- **Write USD Provenance** stores `isaac:sysid:*` attributes on the articulation root when the solve completes.
- **Export Provenance JSON Sidecar** writes a JSON file with the full optimization provenance next to the motion data, or to your home directory in the cases listed under **5. Results**.
- **Estimate Parameter Confidence** runs extra rollouts after the solve to report how well each parameter is constrained.

**Readiness** checks the complete setup when the step opens and again after a change:

- Blocking findings must be resolved before solving. Warnings do not block.
- Some findings offer a fix that you can apply from the list.
- **Check Again** repeats the check.

The check has two parts:

1. *Preflight* verifies that the settings are valid and supported by the selected engine.
2. The *Check* then assesses the telemetry quality and whether each included parameter can be identified from the training segments:
   - A telemetry error or a not-identifiable parameter is a blocking finding under **Data and identifiability**.
   - A parameter that the Check cannot assess is a warning.

The solve repeats both parts when it starts, so a setup that changed after the last check cannot start a blocked solve. For the findings and their fixes, see [Troubleshooting](Robot_Setup.md).

Select **Start Solve** when the setup passes the check:

- **Solve Progress** reports the current iteration and cost.
- **Cost per Iteration** charts the cost from the second iteration on.
- **Cancel** stops the solve.
- An Isaac Sim - PhysX solve starts the application timeline if it is not playing.

A Featherstone configuration does not solve in the window. Choose **Export Run Spec** from the **Options** menu and execute the run specification headlessly.

When the solve completes, select **View Results**. **Solve Again** repeats the solve with the current settings.

### 5. Results

Review the completed solve:

- **Outcome** reports whether the solve completed.
- **Result** reports the final cost, whether the evidence is held-out validation, and the position and velocity Root Mean Square Error (RMSE) of each validation segment.
- **Validation** summarizes how many joint errors improved on held-out data and lists the position, velocity, and effort RMSE of every joint before and after tuning, with the percentage change. The chart below it compares the **Measured**, **Untuned**, and **Tuned** signals. Select **Position**, **Velocity**, or **Effort**, and select joints to show or hide them.
- **Parameter Changes** lists every identified parameter. Select one to read its **Initial Value**, **Final Value**, **Delta**, and **Confidence**.

A rollout that diverged is reported as `diverged` and counts as worse.

Do not select a result from training cost alone. Prefer a solution that improves held-out validation, behaves well on motions not used for fitting, and retains physically plausible parameter values. Treat a **Weakly constrained**, **Bound limited**, or **Unknown** confidence as uncertainty, not as a precise measurement.

**Export Report** writes the run report and validation plots next to the motion data, as `<recording name>_sysid_report.json`. **Export Run Spec** writes the run specification next to the report, as `<recording name>_sysid_run_spec.json`, for headless execution. The footer of the window shows where each file was written, whether it replaced an existing file, or the error. For the sample recording that ships inside the extension, and for a setup that has neither a recording nor a saved stage, the files go to your home directory.

For the contents of both files, see [Run report and run specification](Robot_Setup.md).

Use a validation ladder rather than one pass/fail number:

1. **Known-truth recovery** checks that the pipeline can recover an injected parameter from synthetic telemetry. It is the quickest way to expose mapping, scaling, and parameter-application defects.
2. **Recorded held-out motion** checks whether the fitted model generalizes beyond its training chunks.
3. **Backend and execution parity** compares configurations that should agree within declared numerical tolerances, such as captured and uncaptured rollouts. It is a separate implementation gate, not evidence of physical fidelity.
4. **Task validation** tests the accepted USD on motions and contacts representative of deployment.

A low residual can pass one rung and fail another. For a reproducible known-truth example, see [Tutorial 15: Validate System Identification with Sim-to-Sim Recovery](Robot_Setup.md).

**Important**

Newton MuJoCo CUDA graph capture is enabled by default on CUDA and is appropriate for repeated, fixed-shape population evaluation. Captured and uncaptured rollouts both reset MuJoCo’s rollout-local warm-start, actuator-activation, applied-force, and control buffers before restoring the initial joint state. Compare the two paths with numerical tolerances rather than bitwise equality because small GPU floating-point differences can remain. For a new stage or RunSpec, run an uncaptured comparison with the same parameters, trajectory, timestep, and residual channels. Disable capture if the difference exceeds the acceptance threshold. Graph creation, finite output, or stable replay memory do not establish parity.

In a reference Franka run with 16 candidates and 800 steps, graph replay reduced median evaluation time from 13.59 seconds uncaptured to 0.515 seconds captured, a 26.4x speedup after warmup. This ratio is workload- and hardware-specific; capture failures are reported and fall back to uncaptured execution.

## Applying and saving results

Interactive writeback authors optimized values in the open stage’s root layer at the selected robot namespace. This keeps referenced multi-physics payloads unchanged. Joint stiffness and damping are checked through composed USD readback, and an interactive PhysX articulation is refreshed and read back before success is reported. Save the open stage to persist the overrides. If writeback is disabled, the solve and report remain useful without modifying the asset.

A headless solve does the same for a robot that the stage references from a multi-physics asset, so a run specification exported from the window gives the same stage when it is solved headless with `--save-stage`. When the open stage is the multi-physics asset itself, a headless solve writes into the asset’s physics layers and needs the matching **Physics** variant selected.

Saving the stage under a new name with **File** > **Save As** reopens it. The window keeps the validations and the results when the saved stage holds the same robot. Opening a different stage, or a save that reopens a different robot, returns the workflow to **1. Robot**, so select **Export Report** and **Export Run Spec** on the **Results** step before you switch stages.

Newton writeback authors calibrated damping through USD DriveAPI and leaves passive joint damping unchanged.

The reported `parameters_written` value means that authoring to the requested edit targets succeeded. It does not prove that the layers were saved or that a new process composes the tuned values. The report’s `extra.writeback.live_parameters_applied` value separately records verified mutation of the current live articulation. For persistence evidence, save the layers, close the originating process, reopen the resulting stage, and replay the validation motion.

USD does not allow property opinions on descendants that are instance proxies. For an instanceable robot, create a derived non-instanceable asset or de-instance it before applying the result; SysID reports this as a writeback failure instead of claiming that the parameters were applied.

For mixed or explicit Newton actuator workflows, temporary actuator promotion occurs in the session layer. The authored launch parameters and accepted parameters are first replayed on the identical validation chunks. Accepted values are copied to durable layers only when actuator writeback is requested and validation succeeds. Cancellation or validation failure discards temporary session edits; a failed multi-layer write restores the captured writable layers.

The untuned baseline is the parameter vector authored in the RunSpec before analytical presolve. Overall RMSE uses pooled sample-count weighting. A fallback over every prepared training chunk is labeled training-data replay, not held-out validation, and a zero untuned RMSE produces no percentage-improvement value.

Keep the run specification, provenance sidecar, report, telemetry identity, and source revision together. These records make it possible to reproduce a fit and explain where an asset’s values came from.

## Headless operation

Headless execution is available for repeatable automation and is the only supported execution path for the differentiable Newton Featherstone bridge. The UI remains useful for selecting the robot, choosing parameters, loading motion data, running the validation and readiness checks, and exporting a run specification with **Export Run Spec** on the **Results** step, or from the **Options** menu before any solve.

The extension includes focused command-line tools:

| Tool | Purpose |
| --- | --- |
| `headless_sysid_analyze.py` | Evaluate the currently authored parameters and run sensitivity analysis without changing the stage. |
| `headless_sysid_solve.py` | Execute an exported RunSpec and write result, checkpoint, and provenance artifacts. |
| `headless_sysid_apply_theta_to_stage.py` | Apply a selected result vector to a new USD after review. The input stage is not overwritten. |
| `headless_sysid_simsim.py` | Generate synthetic telemetry from known parameters, identify them through the production pipeline, and score recovery. |

Use `telemetry.command_alignment_seconds` in the RunSpec to apply a diagnosed command-alignment correction when loading telemetry, without generating a derived CSV.

Export the UI configuration and run it from the Isaac Sim installation directory:

**Linux**

```bash
./python.sh exts/isaacsim.robot_setup.sysid/tools/headless_sysid_solve.py --run-spec my_robot_sysid_run_spec.json
```

**Windows**

```powershell
.\python.bat exts\isaacsim.robot_setup.sysid\tools\headless_sysid_solve.py --run-spec my_robot_sysid_run_spec.json
```

You can also synthesize a run specification from the primary inputs. This quick start requires `--robot`, `--telemetry`, and `--stage`:

**Linux**

```bash
./python.sh exts/isaacsim.robot_setup.sysid/tools/headless_sysid_solve.py \
    --robot /World/Robot \
    --telemetry data.csv \
    --recipe manipulator \
    --stage robot.usd
```

**Windows**

```powershell
.\python.bat exts\isaacsim.robot_setup.sysid\tools\headless_sysid_solve.py `
    --robot /World/Robot `
    --telemetry data.csv `
    --recipe manipulator `
    --stage robot.usd
```

Provide either `--run-spec` or the quick-start pair `--robot` and `--telemetry`, not both. `headless_sysid_solve.py` accepts the following options:

| Option | Purpose |
| --- | --- |
| `--run-spec <path>` | Run specification JSON file to execute. Relative paths inside the file resolve from the directory that contains it. |
| `--robot <prim path>` | Quick start: robot articulation prim path. |
| `--telemetry <path>` | Quick start: telemetry source (CSV, MCAP, ROS 2 bag, or LeRobot). |
| `--recipe <name>` | Quick start: bundled recipe name. The default is `manipulator`. |
| `--mapping <path>` | Quick start: column or topic mapping file, JSON or YAML. |
| `--source-env <prim path>` | Quick start: source environment prim for parallel clones, such as `/World/envs/env_0`. Parallel cloning is disabled when you omit it. |
| `--save-run-spec <path>` | Quick start: where to write the synthesized run specification. The default is `sysid_run_spec_synthesized.json` in the artifacts directory. |
| `--stage <path>` | USD stage to open before solving. Overrides `stage.input_path` from the run specification. The run report records the stage that the run used. |
| `--result-json <path>` | Write the run report to this JSON file. The tool also prints the report to the console. See the output locations below. |
| `--checkpoint-json <path>` | Progress checkpoint JSON, rewritten at each accepted iteration, on completion, and on failure. When you omit it and set `--result-json`, the tool writes `<result>_checkpoint.json` next to the result. |
| `--save-stage` | Save the open stage after the tool authors the optimized parameters and provenance. |
| `--no-enable-extension` | Do not ask the extension manager to enable `isaacsim.robot_setup.sysid`. |
| `--timeline-warmup-updates <count>` | Application updates to wait after the tool starts the timeline. The default is `0`. |
| `--skip-timeline-start` | Diagnostic only: do not start the timeline before preflight and preparation. |
| `--rate-log-interval <seconds>` | Minimum time between throughput log lines. The default is `2.0`. |

`--result-json` also decides where the other outputs go. In this table, `<result>` is the `--result-json` file name without its extension:

| Output | With `--result-json` | Without `--result-json` |
| --- | --- | --- |
| Run report | The named file and the console. | The console only. |
| Validation plots | `<result>_artifacts` next to the file. | The working directory. |
| Default provenance sidecar | `<result>_provenance.json` next to the file. | `<telemetry>_sysid_provenance.json` next to the telemetry, or next to the stage when the telemetry is not a local file. No sidecar is written when that folder is not writable. |

The default sidecar location applies when the run specification requests the sidecar and `outputs.provenance_path` is empty.

The tool exits with status `0` when the solve completes, and with a non-zero status when:

- The arguments are invalid.
- Preflight, the Check, or the solve fails.
- The run is cancelled. The report carries `cancelled`, and no parameters or provenance are written.
- `--save-stage` cannot save the stage. The identified parameters then exist only in memory.

### Check gate

Every run evaluates the Check after preflight and before the optimizer starts. The Check assesses telemetry quality and whether each selected parameter can be identified from the training segments. A telemetry error or a parameter with a not-identifiable verdict blocks the run. A parameter whose identifiability the Check cannot assess produces a warning and does not block.

The gate applies to a solve in the window, to `isaacsim.robot_setup.sysid.execution.run_sysid()`, and to the headless job and command-line tool. A blocked run raises `isaacsim.robot_setup.sysid.host.check_report.SysIdCheckBlockedError`, and the message lists the reasons:

```text
SysId run refused by Check: Not identifiable from this data: <parameter names>. Resolve the blockers, or set solver.ignore_check_blockers to solve anyway.
```

To resolve a blocker, remove the named parameters from the run, or add training motion that excites them. To solve anyway, set `solver.ignore_check_blockers` to `true` in the run specification. The default is `false`. The run then logs the blockers as a warning and continues. The window has no control for this option and always blocks **Start Solve** on a Check blocker.

### Python entry points

Headless integrations can call `isaacsim.robot_setup.sysid.execution.run_sysid()` when they already own the stage and runtime lifecycle. Use `isaacsim.robot_setup.sysid.headless_job.run_headless_sysid_job()` for a complete Kit-hosted lifecycle. Use `isaacsim.robot_setup.sysid.job_service.SysIdJobService` when an automation client submits multiple serialized jobs to one persistent Isaac Sim process.

The service runs one job at a time because the USD context, timeline, and active physics engine are process-wide.

`run_headless_sysid_job` and the job service place the default provenance sidecar the same way as the command-line tool without `--result-json`. `run_sysid` writes a sidecar only when `outputs.provenance_path` is set.

### Differentiable Featherstone runs

Differentiable Featherstone requires the following run-spec choices:

```json
{
  "simulation": {
    "engine": "newton",
    "newton": {
      "solver": "featherstone_diff",
      "controller": "pd",
      "effort_clamp": "max_effort"
    }
  },
  "solver": {
    "optimizer": "gradient_descent"
  }
}
```

The following constraints apply to this headless path:

- Use a fixed-base or in-air trajectory.
- Supported targets are joint friction, joint stiffness, joint damping, link mass, center-of-mass offsets, and log-Cholesky inertia.
- Joint armature, actuator command delay, integral gain, and joint-limit scale are not differentiable targets.
- The bridge uses mapped-joint PD control. Set controller feedforward to match the controller used during data collection.
- `effort_clamp` must be `none` or `max_effort`.
- `featherstone_substeps` controls integration stability and applies only to this solver.
- `optimizer: auto` selects Adam for a compatible specification; setting `gradient_descent` makes that choice explicit.
- The direct rollout does not use or require the PhysX timeline.

## Run report and run specification

The *run specification* (RunSpec) is the complete input of a run: the `stage`, `telemetry`, `simulation`, `parameters`, `solver`, `residuals`, `sampling`, and `outputs` sections. The window builds one as you work through the steps, and the headless tools accept the same file. **Export Run Spec** writes it next to the motion data as `<recording name>_sysid_run_spec.json`. The headless quick start writes the specification it synthesizes as `sysid_run_spec_synthesized.json`, or to the `--save-run-spec` path. Relative stage, telemetry, mapping, manifest, and provenance paths in a run specification resolve from the directory that contains the file.

The *run report* records one completed solve. **Export Report** writes it next to the motion data as `<recording name>_sysid_report.json`, with the validation plots in the same directory. The headless solve tool writes it to the `--result-json` path, with the plots in the artifacts directory. The main sections are:

| Report field | Content |
| --- | --- |
| `run_spec` and `schema_issues` | The run specification that ran and the warnings or errors from validating it. |
| `telemetry_quality` and `resampling_diagnostics` | The telemetry quality assessment and how each segment was resampled. |
| `train_chunks` | The training segments used for the solve. |
| `parameters` | One row for each identified parameter with its `initial` and `final` values, the `delta`, and its sensitivity-based `confidence` when it was computed. |
| `untuned_validation_metrics` and `tuned_validation_metrics` | Validation metrics before and after tuning. `validation_comparison` holds the per-signal comparison and verdicts, and `validation_artifacts` holds the plot paths. |
| `tuning_assessment` | The measured assessment checks, issues, metrics, and parameter summary. |
| `parameters_written` and `provenance_path` | Whether the result was authored to USD, and the provenance sidecar path. |
| `final_status` and `selected_status` | The last optimizer iteration and the accepted iteration the result is taken from. |
| `extra` | Writeback details, such as `extra.writeback.live_parameters_applied`, and tool-specific fields. |

The paired fields have precise meanings. `untuned_validation_metrics` is evaluated from the authored launch values before analytical presolve or optimization; `tuned_validation_metrics` is evaluated from the selected accepted optimizer output. Run report schema version 6 removes the `validation_metrics` and `validation_summary` fields of version 5, which repeated the tuned fields. Configure the verdict noise band with `outputs.validation_relative_change_threshold` (default `0.01`) and `outputs.validation_absolute_change_threshold` (default `1e-12`).

Version 5 removed optional schematic animation artifacts and canned next-parameter/action recommendations. Reports retain measured assessment checks, issues, metrics, and parameter summaries. Version 6 also adds `cancelled`, which is `true` for a run stopped after its last rollout; such a run wrote nothing. Reports of versions 3 to 5 are still read, with a warning.

The JSON schemas ship with the extension under `isaacsim/robot_setup/sysid/resources/schemas/`: `sysid_run_spec.schema.json` for the run specification, `sysid_run_report.schema.json` for the run report, `sysid_check_report.schema.json` for the Check report, and `topic_map.schema.json` for topic mapping files.

## Telemetry and mapping reference

Every source is loaded into the same set of signals. All signals share one row per timestamp.

| Signal | Required | Notes |
| --- | --- | --- |
| Time | Yes | Seconds, strictly increasing, with at least two samples. |
| Joint position | Yes | One column for each joint. |
| Joint velocity | No | Derived from the positions by finite differences when the source has none. |
| Joint command | No | The measured positions are used as the command when the source has none. Record the command for any run that identifies drive or actuator parameters. |
| Joint torque (effort) | No | Required for a nonzero **Effort** residual weight. The source must also declare `torque_semantics`. |
| End-effector pose | No | Required for a nonzero `residuals.end_effector_pose_weight`. A seven-column pose is position `x, y, z` followed by a quaternion `x, y, z, w`. |
| Contact force | No | Required for a nonzero `residuals.contact_force_weight`. |

Velocity, command, and torque columns must have the same shape as the positions. No signal can contain NaN or infinite values.

### CSV layout

Without a mapping file, a CSV file uses the built-in layout. The first column is time, followed by one of these column groups:

| Columns after time | Meaning |
| --- | --- |
| `q1..qN` | Positions only. Velocities are derived, and the commands equal the positions. |
| `q1..qN, dq1..dqN` | Positions and velocities. The commands equal the positions. |
| `q1..qN, dq1..dqN, cmd1..cmdN` | Positions, velocities, and commands. |

The file is comma-separated, and lines that start with `#` are comments. A header row is optional. When present, the columns after the first must use these names, contiguous and in this order. Header names are not case-sensitive. Without a header, the loader infers the layout from the column count and rejects a count that fits more than one layout, so include a header. The built-in layout cannot carry torque, end-effector pose, or contact force. Use a column map for those signals.

### CSV column map

A column map is a JSON or YAML file that you select in **Motion Data Mapping**, pass with `--mapping`, or set as `telemetry.mapping_path`. Each column is a header name or a zero-based column index. Named columns require a header row.

| Key | Meaning |
| --- | --- |
| `time_column` | Time column. The default is `time`. |
| `position_columns` | Joint position columns. The loader uses the built-in layout when this list is empty. |
| `velocity_columns`, `command_columns`, `torque_columns` | Optional joint signals, in the same joint order as the positions. |
| `torque_semantics` | `link_side` or `external`. See **Torque semantics**. |
| `end_effector_pose_columns`, `contact_force_columns` | Optional pose and contact-force columns. |
| `joint_names` | Optional joint names in column order, used to match the columns to the robot’s joints. |

### Topic map

MCAP and ROS 2 bag sources require a topic map, a JSON or YAML file selected the same way as a column map. Each signal has a `<signal>_topic` key and a `<signal>_fields` list:

| Keys | Required | Notes |
| --- | --- | --- |
| `position_topic` | Yes | Topic that carries the joint positions. |
| `position_fields` | No | Message fields read as positions. The default is `position`. |
| `velocity_topic`, `command_topic`, `torque_topic`, and their `_fields` lists | No | A named topic must decode and align, or loading fails. A signal without a topic is read from the position topic. |
| `end_effector_pose_topic`, `end_effector_pose_fields` | No | End-effector pose. |
| `contact_force_topic`, `contact_force_fields` | No | Contact force. |
| `time_topic` | No | Topic that carries the timestamps of the position samples. It must cover the whole recording. |
| `time_field` | No | Message field read as the timestamp. The default is `timestamp`. A message without that field uses its log time. |
| `joint_names` | No | Reorders the signals. |
| `torque_semantics` | With `torque_topic` | `link_side` or `external`. See **Torque semantics**. |

The loader rejects a map that contains a key it does not recognize.

A local LeRobot-format dataset has no mapping file. The loader reads positions from `observation.state` or `observation.qpos`, commands from `action`, and torque semantics from a `torque_semantics` entry in `meta/info.json`.

### Torque semantics

`torque_semantics` states what the effort channel measures. `link_side` is the transmitted joint torque, which is the `sensor_msgs/msg/JointState.effort` convention. `external` is an estimated external torque. Effort residuals are blocked unless the telemetry declares `link_side`: a source that declares `external`, or declares nothing, fails preflight when the **Effort** residual weight is above zero.

### Bundled examples

The extension ships example mapping files under `isaacsim/robot_setup/sysid/resources/config/` inside the extension directory, which is `exts/isaacsim.robot_setup.sysid/` in the Isaac Sim installation:

- `column_map_example.json` is a CSV column map with every optional signal.
- `topic_map_schema.yaml` is a commented topic map for ROS 2 bag and MCAP sources.

## Limitations and practical notes

- System Identification estimates parameters of the selected model. It does not repair an incorrect articulation topology, joint axis, controller architecture, or sensor calibration.
- Remote LeRobot dataset download is not part of the local loader.
- The headless differentiable Featherstone bridge supports a narrower parameter set than the derivative-free paths.
- Neural Newton actuators can be executed when already authored but are not mutable System Identification parameter targets.
- Command-alignment correction and actuator command delay are different effects and must not be applied twice.
- Large parameter spaces are often better handled as staged identification problems.

## Troubleshooting

### A step or the solve is unavailable

A step opens only after every step before it is validated, and **Start Solve** is available only after the readiness check passes. Open the earliest step that does not show **Validated**, resolve the failed rows in its **Validation Check** list, and select **Validate**. Confirm that the robot prim path resolves to an articulation, that at least one supported parameter is included, and that the motion data is loaded.

### Parameters validation reports an incompatible parameter

The selected engine or controller does not support an included parameter. Clear the parameter, mute the joint or link that carries it, or change the engine or controller on the **Robot** step. **Integral Gain** is offered only with the Newton - MuJoCo PID controller.

### The cost decreases but validation gets worse

Reduce the parameter set, tighten bounds, adjust residual weights, or collect more varied training data. This usually indicates overfitting or coupled parameters.

### A parameter is weakly constrained

Add a motion that exposes the parameter, or remove it from the current phase. Increasing the optimizer budget does not create missing excitation.

### The simulated response is shifted in time

Validate the **Motion Data** step. A failed **Command alignment invalid** row reports the measured delay and the value to enter in **Command Offset**. Keep this alignment separate from the actuator command-delay parameter.

### The solver finds a bound for several parameters

Reconsider the bounds, residual conventions, and model structure. A bound-hitting result can also indicate that multiple parameters are compensating for the same error.

### Applied values disappear after reopening the stage

Save the stage after a solve that applied its result. The solve authors the values in the open stage; they are not written to disk until you save.

### The run is refused by the Check

The Check found a telemetry error or a parameter that the training segments cannot identify. In the window, the finding appears under **Data and identifiability** when you validate **Motion Data** and under **Readiness** on the **Solve** step. A headless run stops with `SysId run refused by Check`, followed by the reasons. Remove the named parameters, or add training motion that excites them. To solve anyway from a run specification, set `solver.ignore_check_blockers` to `true`. See **Check gate** in [Headless operation](Robot_Setup.md).

### Blocking preflight findings

Preflight reports a blocking finding for a setting that is invalid or that the selected engine does not support. The window lists each finding in the **Validation Check** list of the step that owns the setting and under **Readiness** on the **Solve** step. A headless run stops with `SysID preflight failed:` followed by the same messages. The tables below group common findings by the step where you fix them. Text in angle brackets stands for a value from your setup.

| Message | Cause | Fix |
| --- | --- | --- |
| `Clone source env is required when parallel clones are enabled.` | **Test Execution** is **Simultaneously**, and the **Environment** **Source** field is empty. | Set **Source** to the environment prim to clone, such as `/World/envs/env_0`, or select **One at a Time**. For a headless quick start, pass `--source-env`. |
| `Clone env root is required when parallel clones are enabled.` | **Clone Path Prefix** is empty. | Set **Clone Path Prefix**, such as `/World/envs/env`. |
| `Clone source env must be a specific env, not the clone env root.` | **Source** and **Clone Path Prefix** are the same path. | Set **Source** to one environment prim. |
| `Newton actuator <prim> must apply exactly one supported controller schema; got <schemas>.` | The run uses `simulation.newton.actuator_source` set to `usd`, and an actuator prim applies none or several of `NewtonPDControlAPI`, `NewtonPIDControlAPI`, and `NewtonNeuralControlAPI`. | Apply exactly one controller schema to each actuator prim. |
| `Newton actuator <prim> must target exactly one joint; got <targets>.` | The `newton:targets` relationship of the actuator prim is empty or names several joints. | Author one target joint for each actuator prim. |
| `Newton actuators <prim> and <prim> both target <joint>.` | Two actuator prims claim the same joint. | Remove one actuator, or retarget it. |
| `Newton actuator <prim> applies multiple effort-clamping schemas: <schemas>.` | The prim applies both `NewtonMaxEffortClampingAPI` and `NewtonDCMotorClampingAPI`. | Keep one clamping schema. |
| `Newton SysID v1 does not execute NewtonPositionBasedClampingAPI.` | An actuator prim applies position-based clamping. | Remove the schema from the actuator. |

| Message | Cause | Fix |
| --- | --- | --- |
| `Select at least one parameter to optimize.` | No parameter row is included. | Include at least one parameter on a joint or link that is not muted. |
| `<parameter>: min must be less than max.` | **Min** is equal to or above **Max**. | Widen the interval. |
| `<parameter>: initial value must be inside its bounds.` | **Initial** is below **Min** or above **Max**. | Move **Initial** inside the interval, or widen the interval. |
| `<parameter>: min, initial, and max must be finite numbers.` | A bound or the initial value in the run specification is not a finite number. | Enter finite numbers. |
| `<parameter>: dof_index <index> does not name a joint. <hint>` | A joint parameter row in a hand-written run specification has a `dof_index` outside the robot’s joints. A row left at the default `-1` is reported too; only the actuator command delay accepts `-1`. | Set `dof_index` to the joint’s position in the telemetry joint order. The window fills these indices itself. |
| `<parameter>: link_index <index> does not name a link of the robot. <hint>` | A link parameter row has a `link_index` outside the robot’s links. | Use a listed link index, or `-1` for all links. |
| `Isaac-hosted Newton does not expose joint-friction properties through its tensor API. Use the direct Newton engine for friction identification, or select the PhysX backend.` | The run specification selects `simulation.engine` `isaac_sim` with `simulation.physics_backend` `newton`, and joint friction is included. | Clear **Friction Scale**, select **Newton - MuJoCo**, or set `simulation.physics_backend` to `physx`. |
| `<engine> does not support parameter '<parameter>'. Supported parameters: <list>.` | The selected engine cannot identify an included parameter. | Clear the parameter, or select an engine that supports it. See the backend support table in **1. Robot**. |

| Message | Cause | Fix |
| --- | --- | --- |
| `MCAP and ROS 2 bag telemetry require a topic mapping JSON/YAML file.` | **Motion Data Mapping** is empty for an MCAP or ROS 2 bag source. | Select a topic map. See [Telemetry and mapping reference](Robot_Setup.md). |
| `Torque residual is enabled, but telemetry has no torque channel.` | The **Effort** residual weight is above zero, and the loaded recording has no torque signal. | Map the torque columns or topic and reload the data, or set **Effort** to 0 on the **Solve** step. |
| `Torque residual requires link-side joint torque telemetry (torque_semantics='link_side'); this dataset declares '<value>'. External-torque estimates must use a contact/external-force objective instead.` | The mapping file declares `external` torque, or declares no `torque_semantics`. | Set `torque_semantics` to `link_side` in the mapping file when the channel is transmitted joint torque. Otherwise set **Effort** to 0. |

| Message | Cause | Fix |
| --- | --- | --- |
| `Newton MuJoCo needs evenly spaced timestamps, and this recording's are not. Set resampling to auto or always, or resample the telemetry first.` | **Resampling** is **Off**, the engine is **Newton - MuJoCo**, and a segment has uneven timestamps. | Set **Resampling** to **Auto** or **Always**. |
| `Sample weights need one value for each rollout sample. <detail>` | `residuals.sample_weights` in the run specification does not have one value for each sample of a rollout after segmenting, resampling, and the rollout step limit, or the rollouts have different lengths. | Supply one weight for each rollout sample and make every segment produce the same number of samples, or remove `residuals.sample_weights`. |
| `Provenance sidecar parent directory is not writable: <directory>` | **Export Provenance JSON Sidecar** is selected, and the output directory is read-only. The window writes the sidecar next to the motion data. | Make the directory writable, move the recording to a writable directory, set `outputs.provenance_path` in the run specification, or clear **Export Provenance JSON Sidecar**. |
| `<setting> must be an integer of at least 1.` and similar solver messages | A solver setting in a hand-written run specification has the wrong type or range, for example a string or `null` for a Bayesian sample count, or a learning rate that is not positive. | Correct the value named in the message. Leave the CMA-ES population and batch sizes unset to use the optimizer’s defaults. |
| `Newton - Featherstone (Differentiable) can only be solved headlessly. <instructions>` | The window’s **4. Solve** step is open with the Featherstone engine selected. | Choose **Export Run Spec** from the **Options** menu and run the exported run specification with `headless_sysid_solve.py`, or select another engine in **1. Robot**. |
| `Press Play on the timeline before running interactive SysID.` | A Python caller reports a stopped timeline for an Isaac Sim run with `simulation.offline_stepping` set to `false`. The window and the headless solve tool start the timeline themselves. | Start the timeline before the run, or set `simulation.offline_stepping` to `true`. |

### Differentiable Newton rejects a parameter or residual

Confirm that the exported run specification is executing through the headless entry point. Remove unsupported joint-limit, delay, armature, or integral-gain terms, use a compatible in-air preset, or select Newton MuJoCo with a derivative-free optimizer.

---

<!-- page: robot_setup/ext_isaacsim_robot_setup_collision_detector | Robot Self-Collision Detector -->

# Robot Self-Collision Detector

## About

The [Robot Self-Collision Detector](Robot_Setup.md) extension detects and manages self-collision pairs between the rigid body links of a robot articulation. During physics simulation, pairs of colliders that overlap in their initial configuration generate unwanted contact forces that destabilize the robot. This tool enumerates those pairs and lets you mark them as **Filtered Pairs** using the `UsdPhysics.FilteredPairsAPI`, so the physics engine ignores contact between them.

To access this extension, go to the top menu bar and click **Tools > Robotics > Robot Self-Collision Detector**. This extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.robot_setup.collision_detector`.

### When to Use

Use this tool after importing or authoring a robot asset whose collision meshes overlap at rest. Common scenarios include:

- Newly imported URDF/MJCF robots that have adjacent-link colliders intersecting at joint boundaries.
- Robots with dense collision geometry (e.g. dexterous hands) where many links are in close proximity.
- Adding collision filtering as a physics feature layer on an existing asset following the [asset structure guidelines](Asset_Structure.md).

## User Interface

### Robot Selection

- **Robot dropdown**: Lists all prims on the stage that have the Robot Schema applied. Select the robot you want to inspect.
- **Check Collisions button**: Runs collision detection on the selected robot and populates the results table.

### Options

- **Include environment collisions**: When enabled, the results also include collision pairs between robot links and non-robot bodies in the scene (e.g. a table or ground plane).

### Collision Pairs Table

The table has three columns:

| Column | Content | Description |
| --- | --- | --- |
| **Rigid Body A** | Color swatch + link name | First body in the collision pair. Click the focal icon to select its collision prims in the Stage window. |
| **Rigid Body B** | Color swatch + link name | Second body in the collision pair. Same focal-icon behavior. |
| **Filtered Pair** | Checkbox | Toggle on to add a `FilteredPairsAPI` relationship so the physics engine ignores this contact. Toggle off to remove it. |

Additional table interactions:

- **Search bar**: Filter rows by body name (case-insensitive).
- **Column sorting**: Click the header sort icon to toggle alphabetical ordering.
- **Row selection**: Click a row to highlight both bodies in the viewport with distinct colors, making it easy to visually locate the pair. Clicking elsewhere in the viewport clears the table selection.
- **Keyboard navigation**: Press `Ctrl+Up` / `Ctrl+Down` to move the row selection up or down. When multiple rows are selected the entire block shifts together.
- **Batch toggle**: Select multiple rows and toggle one checkbox to apply the same filtered state to all selected pairs.
- **No collisions**: When no self-collisions are detected an overlay message is shown in place of the table.

### Viewport Highlighting

When a collision pair row is selected, the two rigid bodies are highlighted in the viewport using distinct colors from a 64-color palette. Each body receives a colored selection-group outline so you can distinguish them at a glance. If the viewport selection outline setting is disabled, the panel temporarily enables it for the duration of the selection and restores the original setting when the selection is cleared, the panel is hidden, or the extension shuts down.

## Example Usage: Unitree Dex5 Hand

This walkthrough uses the **Isaac/Robots_Multiphysics/Unitree/Dex5/Dex5-URDF-R/Dex5-URDF-R.usda** asset from the Isaac Sim asset library.

### 1. Open the Robot Asset

Open or reference the Dex5 hand asset onto your stage:

**File > Open** or drag it from the Content Browser at `Isaac/Robots_Multiphysics/Unitree/Dex5/Dex5-URDF-R/Dex5-URDF-R.usda`.

### 2. Open the Self-Collision Detector

Navigate to **Tools > Robotics > Robot Self-Collision Detector**.

The panel opens docked at the bottom-left of the editor, adjacent to the Content window.

### 3. Select the Robot and Detect Collisions

The robot dropdown auto-populates with every prim on the stage that has the Robot Schema applied. It automatically selects the first robot on the stage, and checks collisions. If you made modifications to the robot, click **Check Collisions** to update the results.

The tool queries the physics engine for all collider pairs that overlap in the robot’s current configuration, maps each collider to its owning rigid body link, and populates the table.

### 4. Inspect a Collision Pair

Click a row to highlight both bodies in the viewport. Each body is drawn with a unique color so you can visually confirm whether the overlap is expected (e.g. adjacent finger segments) or unintended.

Click the **focal icon** (crosshair) next to a body name to select only that body in the viewport and the Stage window. The table row is selected (or kept selected if it already was), but only the clicked body receives the colored outline, making it easy to isolate one side of the pair. Clicking the focal icon on the other body in the same row switches the viewport highlight without changing the selected row.

### 5. Filter Collision Pairs

For each pair that should be ignored by the physics engine, check the **Filtered Pair** checkbox. This writes a `UsdPhysics.FilteredPairsAPI` relationship to the stage.

To filter multiple pairs at once, select the desired rows (hold `Ctrl` or `Shift` while clicking), then toggle one checkbox. All selected rows are updated together.

**Note**

Other ways to resolve for the collision pairs are to adjust the collision geometry, or modify the robot starting pose using the [Robot Poser](Robot_Setup.md) extension. Filtered pairs are displayed in the self-collision detector, so you can easily see which pairs are being ignored, but whenever a pair is not filtered nor is detected by the collision engine, it will not be displayed in the self-collision detector. When the robot has the self-collision disabled in the articulation root, no collision pairs will be detected by the collision engine, and a message will be displayed on the table.

### 6. Inspect Multiple Collision Pairs

You can select multiple rows to highlight multiple pairs in the viewport. Hold `Ctrl` or `Shift` while clicking to select multiple rows. To quickly move the selection up or down, press `Ctrl+Up` or `Ctrl+Down`.

## Further Learning

- [Asset Structure](Asset_Structure.md) for the recommended robot asset layering structure.
- [UsdPhysics.FilteredPairsAPI](https://openusd.org/release/api/class_usd_physics_filtered_pairs_a_p_i.html) reference in the OpenUSD documentation.
- [Robot Schema](Omniverse_and_USD.md) for details on the Robot Schema used to identify robots on stage.

---

<!-- page: robot_setup/assemble_robots | Robot Assembler -->

# Robot Assembler

Tool Reference

## Learning Objectives

This tutorial shows how to use the *isaacsim.robot_setup.assembler* extension to assemble two USD assets into a single rigid body. This tutorial will primarily demonstrate the use of the *Robot Assembler* UI tool. By the end of this tutorial, you will understand the physical mechanics of assembled bodies, when to use the *Robot Assembler*, and the current limitations with assembling rigid bodies in NVIDIA Isaac Sim.

*5-10 Minutes Tutorial*

## Getting Started

To find this tutorial of use, you must have two USD assets to assemble into one. This can include:

- A robot arm that needs to be attached to a gripper.
- A robot that needs to be fixed to a moving base.

The use of the word ‘robot’ here indicates a USD asset that Contains the [Robot Schema](Omniverse_and_USD.md) Applied.

## Understanding the Mechanics of Assembled Bodies

The *Robot Assembler* tool allows you to combine two USD assets together by a physically simulated fixed joint. The result is a USD asset that can be saved and loaded without needing to use the *Robot Assembler* each time. The fact that the fixed joint is physically simulated is key in understanding proper application of the *Robot Assembler* extension. In Omniverse, physics is only simulated while the timeline is playing. When physics is not active, the fixed joint will not have any effect. Only use the *Robot Assembler* to combine USD assets that are going to be moving while the timeline is playing. For example, a robot that is fixed in place on a static table does not need to have a fixed joint connecting it to the table; you can place both the robot and the table independently of each other and they will stay in place after the timeline is played.

Additionally, because two assembled assets are attached using a physically simulated fixed joint, the position of one asset relative to another is resolved by a physics solver. This solution is easy if the assets are already placed correctly relative to each other while the timeline is stopped, but you might experience instability if, on a stopped timeline, you move one part of an assembled asset far away from the other and start the timeline.

## Using the Robot Assembler Tool

### Assembling Robots

The Robot Assembler UI tool can be found in the NVIDIA Isaac Sim toolbar by under **Tools > Robotics > Robot Assembler**.

To use the Robot Assembler, start by loading the assets you want to assemble on the USD stage. There are two editing modes for the Robot Assembler. The workflow is the same for both modes, but the final result will be slightly different:

-**Direct Asset editing**: Open the robot that will serve as a base of the assembly directly, and add a reference to the components to be assembled. This will configure the attached component as a configuration option in the original asset. -**Stage Editing**: Add both components to be assembled together as a reference to the stage. This will connect both components together at the current stage and will not modify the original assets.

With the **Robot Assembler** window open and both Robots available in the current stage, you can select a **Base Robot** and an **Attach Robot**.

Each robot has an “Attach Point” frame that can be used to specify the point on the robot that will be attached to the other robot. This attach point should be a [Robot Link](Omniverse_and_USD.md) or a [Site](Omniverse_and_USD.md).

The Assembler also expects an assembly namespace, which defaults to “Gripper”, but can be changed to any string. This namespace is used to identify the attachment point on the base robot when making the assembly directly on the base robot asset.

After selections are made, click on the **Begin Assembly** button to begin the assembly process. This will move the “Attach Robot” to the “Attach Point” of the “Base Robot”, and let you make any final adjustments to the transform. For convenience, a set of Buttons will be shown to allow you to rotate the “Attach Robot” around the X, Y, and Z axes, by increments of 90 degrees. You can also move it through the viewport gizmos however you choose. If you de-select the “attach robot”, the **Select Attach Point Prim** button will re-select it so you can manually move it to the desired position.

After you are happy with the transform, you can click on the **Assemble and Simulate** button to verify the assembly and check if the resulting robot is stable.

At any point, you can click on the **Cancel Assemble** button to undo the assembly and start over.

After assembly and simulation, you can click on the **End Simulation and Finish** button to save the assembly.

If the assembly is performed on the Base asset stage, the resulting assembly is saved as a configuration option under `configuration/<robot_name>_<assembly_namespace>_<attach_robot_name>.usd`, and the `<assembly_namespace>` will be used to create a Variant set on the robot interface layer, such that the new attachment can be selected for use wherever the base robot is used. While the configuration file is automatically saved, you must save the stage to keep the changes.

If the base robot is loaded as a reference, the attachment will be available on the open stage directly, without configuration through variants, and you can save the stage to keep the changes.

With the robot assembled, you might need to execute additional tests to verify simulation stability, given that the articulation system is changed. For a complete guide in tuning articulations, refer to [Articulation Stability Guide](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/guides/articulation_stability_guide.html).

**Note**

If there are multiple articulation roots in the assembly, the articulation root of the base robot will be used for the assembly, and the articulation root of the attach robot need to be disabled.

- on the stage, select the options select the funnel icon on the top right corner, then select Physics Articulation Root in the dropdown list to filter the stage by articulation root.
- To disable the articulation root of the attach robot,on the prim with the articulation root, scroll down the properties panel to find the “Enable Articulation Root” button, and uncheck it.

## Robot Assembler API

The *Robot Assembler* can also be accessed by a Python API, where the assembly settings can be specified programmatically.

```python
import omni
from isaacsim.robot_setup.assembler import RobotAssembler

# Prerequisites: Have both the base robot and the attach robot loaded in the stage at the paths specified below (or change the paths to where the assets are loaded in your stage)

# Prim path to the base robot
robot_base = "/World/BaseRobot"
# Prim path to the mount point of the base robot
robot_base_mount = "/World/BaseRobot/Mount"
# Prim path to the attach robot
robot_attach = "/World/AttachRobot"
# Prim path to the mount point of the attach robot
robot_attach_mount = "/World/AttachRobot/Mount"
# Assembly namespace
assembly_namespace = "Gripper"
variant_name = "my_assembled_robot"


stage = omni.usd.get_context().get_stage()
assembler = RobotAssembler()


# Begin the Assembly process - Creates a session layer and attach it to the current stage, where all the modifications necessary for the assembly will be made.
assembler.begin_assembly(
    stage, robot_base, robot_base_mount, robot_attach, robot_attach_mount, assembly_namespace, variant_name
)

# Perform any Additional transformations on the Attach robot pose here directly through USD.

assembler.assemble()

# That's where the Robot Assembler will create the fixed joint between the two robots.
# It will also remove Physic's Articualtion Root from the attached robot, and disable the root joint that attaches 	robot to the world, if it exists.
# If you need to perform any physics simulation test - this is the time to do it.
# If the assembly is successful, and you are ready to finish the assembly, you can call the following function.
# Otherwise at any point you can call the `assembler.cancel_assemble()` function to cancel the assembly process.
# It will remove the session layer from the stage, undoing any changes made to the stage.


assembler.finish_assemble()

# This function will finish the assembly process by adding the attachment link to the parent robot joint and link lists, and then either merge the session layer into the current stage, or save a configuration file, and remove the session layer from the stage.
# If modifing a robot asset directly, it will also create the variant set to load the configuration for the assembled component through a payload.
```

## Summary

In this tutorial, you learned that:

1. The *Robot Assembler* tool exists to attach two robots or rigid bodies using a user-specified fixed joint.
2. The *Robot Assembler* creates a fixed joint that is physically simulated, and so it will only be active while the timeline is playing.
3. The *Robot Assembler* is only needed to attach Robot components together.
4. The *Robot Assembler* can also be accessed by a Python API that is demonstrated on the example code above.

---

<!-- page: robot_setup/thumbnail_generator | Thumbnail Generator -->

# Thumbnail Generator

Use Thumbnail Generator to create PNG images of USD assets for asset browsers, robot catalogs, and documentation. The tool uses the SimReady thumbnail setup with an orthographic camera and studio lighting, rendered by Isaac Sim. You can generate an image in the background or adjust its camera and lighting in the viewport with Thumbnail Studio.

## Requirements

Enable `isaacsim.asset.thumbnail.ui` in the Extension Manager. It loads the `isaacsim.asset.thumbnail` runtime automatically. The runtime bundles the thumbnail setup dependency; rendering requires an Isaac Sim installation.

Choose a local USD file with a valid default prim and resolvable dependencies. Only the default prim and its descendants appear in the thumbnail. Other root prims are excluded. Remote asset URLs are not supported as inputs; prepare a local copy with its referenced layers, meshes, and textures first.

## Generate a thumbnail

1. Open **Tools > Robotics > Asset Editors > Thumbnail Generator**.
2. Enter the local asset path or select **…** to browse for a USD file. Alternatively, select **Use Current Stage** to copy the open stage’s path. Save the stage first: rendering reads the file on disk and does not capture unsaved edits from the open stage.
3. Set **Resolution** to the output width and height. Each dimension supports 16 through 4096 pixels. For example, use 256 by 256 for an asset browser or 1920 by 1080 for a documentation image.
4. Choose **Background**: dark, light, or transparent. Set **Fill (%)** from 1 to 90 to control how much of the frame the asset occupies.
5. Enable **Keep asset lights** to include lights authored inside the asset. Leave **Look** empty for the default setup, enter a saved look’s local path, or select **…** beside **Look** to browse.
6. Select **Generate**. The tool starts a background Isaac Sim process and leaves your open stage unchanged. The first image includes worker startup time.
7. Inspect the preview and the reported output path. Adjust the options and generate again if the framing or lighting needs work. Select the path in **Saved to** to copy it for use in your asset or documentation workflow.

Interactive Generate and Capture save the rendered image without an empty-image check or a lighting retry. Inspect the preview before using the result.

**Generate renders the selected asset while your workcell remains open.**

## Adjust the image in Thumbnail Studio

1. Select an asset and image options, then select **Open** under **Thumbnail Studio**. If your current stage has unsaved changes, use the save prompt to save, discard, or cancel before opening the review scene.
2. Adjust the thumbnail camera and the lights in the review scene. Keep the viewport on the thumbnail camera when checking the composition. The studio sets the viewport’s resolution and aspect ratio to match the output image.
3. Select **Capture** to render the edited review scene and inspect the preview.
4. Select **Save Look** to save reusable lighting and camera direction to a `.usd` or `.usda` setup layer. Keep any companion files written beside the layer when sharing it.
5. Select **Close** to return to the stage you had open before the studio. If you opened a different scene yourself, Close preserves that scene and its unsaved changes.

**Resolution**, **Fill (%)**, **Background**, and **Keep asset lights** update Studio live. Resolution changes the viewport’s aspect ratio and output size while preserving the asset’s current fill, including manual zoom. Fill zooms the current camera without changing its viewing angle or position. Your camera and lighting edits remain in the scene. **Capture** applies the latest valid image settings before saving. While a field contains an invalid value, Studio keeps the last valid view and reports the problem; correct the value before capturing.

Changing **Asset** or **Look** requires **Open** to load the new content. Reopening rebuilds the review scene and discards unsaved look edits; save your look first.

A saved look stores the lighting and camera direction. The tool recomputes framing for each asset and its requested fill. It does not preserve an exact per-asset camera distance or crop. Edits are stored for the review asset’s up axis; verify the look on assets with a different up axis.

**Thumbnail Studio displays the asset through the capture camera. Adjust image settings, camera, and lights, then select Capture to refresh the preview.**

## Output files

The default output is next to the asset in `.thumbs/<width>x<height>/`. For an asset named `robot.usd` at 512 by 512, the filenames are:

| Background | Relative output path |
| --- | --- |
| Dark | `.thumbs/512x512/robot.usd.png` |
| Light | `.thumbs/512x512/robot.usd_light.png` |
| Transparent | `.thumbs/512x512/robot.usd_transparent.png` |

A successful capture replaces an existing file at the same path. The Python API also accepts an explicit `output_path` for documentation images or a separate output directory. The tool writes local PNG files; publishing them to an asset server is a separate operation.

## Generate thumbnails after import

Enable **Generate Thumbnail** in the URDF or MJCF importer to request a 256-by-256 thumbnail after import. The worker saves the PNG beside the imported USD file and reports the outcome through a notification. Thumbnail generation runs asynchronously, so you can continue working after the import.

Importer requests check for a visible asset by default. A failed thumbnail does not invalidate the imported USD. Open that USD in Thumbnail Generator to inspect and adjust the image interactively.

See [URDF Importer Extension](Importers_and_Exporters.md) and [MJCF Importer Extension](Importers_and_Exporters.md).

## Generate a batch with Python

Enable `isaacsim.asset.thumbnail` before running this example in the Isaac Sim Script Editor. Replace the example paths with local assets. Submit all requests in one call to share a worker process; requests render sequentially and results retain the input order. The timeout covers the entire batch.

```python
import asyncio
from pathlib import Path

from isaacsim.asset.thumbnail import (
    Background,
    Resolution,
    ThumbnailRequest,
    ThumbnailStatus,
    run_in_worker,
)

async def generate_batch():
    requests = [
        # Asset browser: use the standard .thumbs output layout.
        ThumbnailRequest(
            asset_path=Path("/data/assets/robot.usd"),
            resolution=Resolution(256, 256),
        ),
        # Documentation: choose a descriptive filename and a wide image.
        ThumbnailRequest(
            asset_path=Path("/data/assets/robot.usd"),
            resolution=Resolution(1920, 1080),
            background=Background.LIGHT,
            output_path=Path("/data/catalog/robot_front.png"),
            # setup_layer=Path("/data/looks/catalog.usda"),
        ),
    ]
    results = await run_in_worker(requests, timeout=1800.0)
    for request, result in zip(requests, results):
        print(request.asset_path, result.status.value, result.output_path, result.message)
    failures = [result for result in results if result.status is not ThumbnailStatus.CAPTURED]
    if failures:
        raise RuntimeError(f"{len(failures)} thumbnail requests failed; inspect the results above")

thumbnail_task = asyncio.ensure_future(generate_batch())
```

Automated requests keep `validate_image=True` by default. The pipeline checks for a visible asset and can retry once with the asset’s own lights when present. Set `validate_image=False` only when your workflow supplies visual review of all outputs. A visibility check does not replace review of composition or materials.

The API renders the supplied requests. Your script supplies file discovery, exclusions, output naming, skip-existing policies, and publishing. For unattended scripts that already run Isaac Sim, use `generate_thumbnail` with `ReviewStageCapture` to reuse that process; this replaces its main stage and belongs in a dedicated rendering process.

## Troubleshooting

- **Missing or incomplete asset:** Check the default prim and resolve missing references and textures. Copying only a remote asset’s top-level USD file may leave dependencies unavailable.
- **Empty or poorly framed preview:** Open Thumbnail Studio, inspect the camera and lights, and try **Keep asset lights** or a different fill value.
- **Worker cannot start:** Verify that your Isaac Sim installation includes `python.sh` (Linux) or `python.bat` (Windows). For a custom installation, set `/exts/isaacsim.asset.thumbnail/worker_python` to that launcher.
- **Batch timeout:** Reduce the batch size or increase the whole-batch timeout. A worker starts another Isaac Sim process and needs GPU memory alongside the calling application.
- **PNG cannot be written:** Choose a writable asset directory or provide a writable `output_path` through the Python API.

---

<!-- page: robot_setup/inspector_tools | Inspector Tools -->

# Inspector Tools

Tool Reference

Use these tools to inspect robot structure, joint configuration, and live simulation data.

## Robot Inspection

- [Robot Inspector Window](Robot_Setup.md)
- [Joint Inspector](Robot_Setup.md)

## Physics Inspection

- [Physics Inspector](Physics.md)
- [Simulation Data Visualizer](Physics.md)

---

<!-- page: robot_setup/robot_inspector | Robot Inspector Window -->

# Robot Inspector Window

The `isaacsim.robot.schema.ui` extension provides an interactive **Robot Inspector** window for inspecting the kinematic structure of robots on the stage and selectively masking components for simulation.

## Opening the Window

The Robot Inspector window is accessible via **Window > Robot Inspector**. It docks next to the Stage panel by default.

## Hierarchy Display Modes

A mode selector at the top of the window controls how the robot hierarchy is displayed. Three modes are available:

| Mode | Description |
| --- | --- |
| **Flat** | Links and joints are listed as two flat scopes (`Links`, `Joints`) under each robot, ordered as they appear in the schema relationships. Useful for quickly reviewing the complete lists. |
| **Tree** (default) | Parent link → joint → child link chain. Matches the kinematic traversal order and is the most natural representation for articulated robots. |
| **MuJoCo** | Tree rooted at the base link. Each link’s children appear first, and the joint connecting the link to its own parent appears as the last child entry. Mirrors the body-centric layout used by MuJoCo MJCF files. |

|  |  |  |
| --- | --- | --- |
|  |  |  |
| **Flat** | **Tree** | **MuJoCo** |

## Component Masking

The Robot Inspector provides per-component masking controls that allow disabling individual joints and links for simulation without modifying the authored USD layers. All masking opinions are a debugging tool and are written to a dedicated anonymous sublayer inserted into the session layer stack, so they are transient and never saved to disk.

Three masking columns appear in the tree view:

| Column | Description |
| --- | --- |
| **Deactivate** () | Disables the joint or link for simulation. Joint deactivation sets `jointEnabled = False`. Link deactivation disables the rigid body, turns off collision meshes, and hides non-rigid child geometry. |
| **Bypass** () | Disables the element AND reconnects the kinematic chain around it. For joints, fixed joints are created bridging the nearest backward non-masked link to each forward non-masked link. For links, the backward joint is deactivated and forward joints are reparented to the nearest non-masked ancestor link with recalculated local-frame offsets. |
| **Anchor** () | Pins a link to the world at its current pose by creating a temporary fixed joint with no `body0`. Only available on links that have `RigidBodyAPI` applied. |

Masking operations support multi-selection: clicking a column icon while multiple prims are selected applies the action to all selected prims in a single batch.

**Note**

The masking sublayer is automatically cleared when a new stage is opened or the current stage is closed. Masking state does not persist across sessions.

## Viewport Joint Visualization

When the Robot Inspector window is active, joint connections are drawn as overlay lines in the 3D viewport, connecting parent and child links at joint locations. This visualization provides a quick visual check of the kinematic chain.

- Connection lines include directional arrows indicating the parent-to-child relationship.
- When multiple joints overlap at the same screen position (common at dense joint clusters), an **overlay circle** is drawn. Clicking the circle opens a context menu listing all joints at that location, allowing selection of any individual joint.
- Joint visualization is hidden during simulation playback and restored when playback stops.
- Visibility is controlled by the **Visibility Menu (Eye Icon on viewport) > Show by Type > Physics > Joints** setting.

# UI Utility Functions

The `isaacsim.robot.schema.ui` extension exposes additional utilities for hierarchy generation and component inspection. These are accessible via:

```python
from isaacsim.robot.schema.ui.utils import HierarchyMode, generate_robot_hierarchy_stage
```

## Hierarchy Mode

`HierarchyMode` is an enum controlling how the robot hierarchy is structured in the Robot Inspector and in the in-memory hierarchy stage:

| Value | Description |
| --- | --- |
| `HierarchyMode.FLAT` | Links under a `Links` scope and joints under a `Joints` scope, in schema relationship order. |
| `HierarchyMode.LINKED` | Parent link → joint → child link chain (default). |
| `HierarchyMode.MUJOCO` | Tree rooted at the base link. Child links appear first under each link; the joint connecting the link to its parent appears as the last child entry. |

## Hierarchy Stage Generation

| Function | Description |
| --- | --- |
| `generate_robot_hierarchy_stage(mode)` | Scans the current stage for prims with `IsaacRobotAPI`, builds a link tree for each robot, and creates an in-memory USD hierarchy stage. Returns `(hierarchy_stage, path_map, joint_connections)`. The `mode` parameter accepts a `HierarchyMode` value (default `LINKED`). |

The returned `PathMap` object provides bidirectional mapping between original stage paths and hierarchy stage paths:

```python
hierarchy_stage, path_map, connections = generate_robot_hierarchy_stage(HierarchyMode.FLAT)
# Map from original stage path to hierarchy path
hier_path = path_map.get_hierarchy_path(original_prim_path)
# Map back from hierarchy path to original stage path
orig_path = path_map.get_original_path(hier_prim_path)
```

**Note**

During hierarchy generation, any active masking sublayer is temporarily muted so the tree always reflects the unmodified robot structure.

# Masking Operations API

The `isaacsim.robot.schema.ui` extension provides a programmatic API for masking, bypassing, and anchoring robot components. The state is managed by the `MaskingState` singleton and the USD operations are performed by `MaskingOperations`.

```python
from isaacsim.robot.schema.ui.masking_state import MaskingState
from isaacsim.robot.schema.ui.masking_ops import MaskingOperations
```

## MaskingState

`MaskingState` is a singleton that tracks which prims are deactivated (masked), bypassed, or anchored. It maintains three independent sets and notifies subscribers when any state changes.

| Method | Description |
| --- | --- |
| `MaskingState.get_instance()` | Returns the singleton `MaskingState` instance. |
| `is_deactivated(original_path)` | Returns `True` if the prim is masked or bypassed. |
| `is_bypassed(original_path)` | Returns `True` only if the prim is in the bypassed state. |
| `is_anchored(original_path)` | Returns `True` if the link is anchored to the world. |
| `toggle_deactivated(original_path)` | Toggles plain mask. Unmasking a bypassed prim unbypasses it first. |
| `toggle_bypassed(original_path)` | Toggles bypass state (mask + reconnect chain). |
| `toggle_anchored(original_path)` | Toggles world-anchor on a link. |
| `set_deactivated_batch(paths, deactivated)` | Sets deactivation state for multiple prims with a single change notification. |
| `set_bypassed_batch(paths, bypassed)` | Sets bypass state for multiple prims with a single change notification. |
| `set_anchored_batch(paths, anchored)` | Sets anchor state for multiple links with a single change notification. |
| `clear()` | Clears all masking, bypass, and anchor state. |
| `subscribe_changed(callback)` | Registers a no-argument callback invoked when any state changes. |
| `unsubscribe_changed(callback)` | Unregisters a previously registered change callback. |

## MaskingOperations

`MaskingOperations` performs the actual USD edits on a dedicated anonymous sublayer. All opinions are transient and never written to the authored layers.

| Method | Description |
| --- | --- |
| `mask_prim(original_path)` | Disables a joint (`jointEnabled = False`) or link (rigid body, collisions, visibility) for simulation. |
| `unmask_prim(original_path)` | Removes mask opinions, restoring base-layer values. |
| `bypass_prim(original_path)` | Masks the element and reconnects the kinematic chain around it. For joints, creates fixed joints bridging the gap. For links, deactivates the backward joint and reparents forward joints. |
| `unbypass_prim(original_path)` | Removes the bypass, restoring the chain to its original state. |
| `anchor_link(original_path)` | Pins a link to the world by creating a fixed joint at its current pose. |
| `unanchor_link(original_path)` | Removes the anchor fixed joint. |
| `clear_all()` | Drops the masking sublayer entirely, reverting everything at once. |

---

<!-- page: robot_setup/joint_inspector | Joint Inspector -->

# Joint Inspector

The `isaacsim.gui.property` extension provides a standalone **Joint Inspector** window for Adjusting per-joint values across the robots present on the stage.

## Opening the Window

Open the inspector through **Tools > Robotics > Joint Inspector**.

The window docks to the left of the viewport.

## Selecting a Robot

The header exposes a robot picker, a refresh button, and a **+ New Inspector** button.

- **Robot drop-down** – lists every prim on the stage that has `IsaacRobotAPI` applied. Click the drop-down to open a searchable popup; type any substring of the prim path to narrow the list. Selecting a robot rebinds the table to that robot’s joints.
- **Refresh** – rescans the stage for prims with `IsaacRobotAPI`. Use this after authoring a new robot in a script editor or after switching layers.
- **+ New Inspector** – spawns an additional Joint Inspector window. Each window keeps an independent robot selection and column set, which is useful for side-by-side comparison of two robots or two views of the same robot.

The window listens to stage open/close and asset-load events so the robot list refreshes automatically when assets finish loading.

## Filtering Joints

A search field above the table filters the joint rows by name. Two matching modes are supported:

- **Substring (default)** – a case-insensitive substring match against the joint short name and the full prim path. `arm` matches `shoulder_arm_joint` as well as `/World/UR10/shoulder/arm`.
- **Glob (``*`` or ``?`` in the query)** – `fnmatch`-style wildcards. The query is also matched in a substring-fenced form (`*pattern*`) so `hand*` finds anything that contains `hand`, mirroring the typical search-bar mental model.

A clear button on the right of the field removes the query and restores the full list.

## Choosing Columns

The hamburger button on the right of the toolbar opens a categorized columns popup.

The popup contains:

- **Backend pills** at the top – `PhysX` and `MuJoCo` toggle the visibility of every column belonging to that simulation backend. The pill state does not flip the per-column checkboxes, so re-enabling a backend restores the previously checked columns.
- **Categorized checkbox rows** for the available column groups.

The available column groups are summarized below.

| Group | Backend | Columns |
| --- | --- | --- |
| **Joint Limits** | USD / PhysX | `Position Min`, `Position Max`, `Velocity Max`. |
| **Drives** | USD | `Max Force`, `Target Position`, `Target Velocity`, `Stiffness`, `Damping`. |
| **Performance Envelope** | PhysX | `Max Actuator Velocity`, `Speed-Effort Gradient`, `Velocity-Dependent Resistance`. |
| **Joint State** | PhysX | `State Position`, `State Velocity`. |
| **MuJoCo Joint** | MuJoCo | `Armature`, `Damping`, `Stiffness`, `Friction Loss`, `Spring Ref`, `SolRef Limit (timeconst)`, `SolImp Limit (dmin)`. |

Column behavior:

- Items whose backing API is not applied on any joint of the current robot stay clickable but render dimmed; their tooltip explains why the column is currently empty.
- The user’s column selection persists across robot switches. A column reappears as soon as a robot whose joints back the column is selected.
- `Joint Limits` columns belong to USD core schemas and are not affected by the backend pills.

### Per-axis fan-out

When every joint authoring a multi-apply schema has at most one axis applied (the common case for revolute and prismatic chains), the per-axis dimension is collapsed and the column appears once. The cell automatically picks the joint’s authored axis or its natural axis (`angular` for revolute, `linear` for prismatic).

Multi-DOF (for example, `D6Joint`) joints make the column fan out: one column per distinct axis (`transX`, `transY`, `transZ`, `rotX`, `rotY`, `rotZ`) is rendered, with the axis token appended to the header label.

## Editing Values

Each cell is a free-form `ui.FloatDrag` bound directly to the underlying USD attribute. Drag horizontally to scrub the value or click to type a number. double-click or Ctrl-click to type a number.

Behavior of empty cells, multi-row edits, and array-typed attributes:

- Cells whose backing API is not applied on the joint render empty rather than as a disabled `0.0` field. This avoids implying a meaningful zero where no value is authored.
- Click rows to select them. `Ctrl` / `Cmd` and `Shift` allow multi-row selection. Editing one cell of a selected row mirrors the new value to the same column on every other selected row whose attribute exists.
- The MuJoCo `solreflimit` and `solimplimit` columns surface only the dominant element of the underlying array (`timeconst` and `dmin`); the rest of the array is preserved on write.

The status line above the table shows the number of joints currently displayed.

## Default Visible Columns

The first time the inspector is opened, the following columns are visible:

- `Position Min` and `Position Max` (Joint Limits)
- `Target Position`, `Stiffness`, `Damping` (Drives)
- `State Position` (Joint State)
- `Armature`, `Damping`, `Stiffness`, `Friction Loss` (MuJoCo Joint)

Use the columns menu to add or remove columns from this set.

---

<!-- page: robot_setup/newton_robot_setup_tips | Robot setup tips and best practices for Newton -->

# Robot setup tips and best practices for Newton

Tool Reference

Getting a robot asset working correctly under Newton involves three interconnected concerns: importing with the right parameters, authoring physics attributes into the correct USD layer, and selecting the actuator formulation that matches the Newton backend. This page walks through each concern in order, from first launch through migrating an existing PhysX asset.

For the full asset layer hierarchy, see [Asset Structure](Asset_Structure.md). For the Newton physics backend reference, see [Newton Physics Backend](Physics.md).

## Launching Isaac Sim with Newton

Start the standard Isaac Sim application. PhysX is selected by default; Newton is available from the same application.

**Linux**

```bash
./isaac-sim.sh
```

**Windows**

```bat
isaac-sim.bat
```

With the timeline stopped, select **Newton** from the physics engine selector at the top left of the viewport. For programmatic switching or selecting Newton at startup, see [Newton Physics Backend](Physics.md). Newton does not apply USD property edits while the simulation is playing; stop the simulation before modifying attributes. See [Runtime change tracking](Physics.md).

## Importing robot assets

The source format you import from determines how much MuJoCo actuator configuration is preserved automatically.

### MJCF assets

The MJCF importer preserves native MuJoCo parameters — gain type, bias type, gain parameters, and bias parameters — directly in the imported asset. The resulting `mujoco.usda` layer already contains the actuator configuration needed for Newton, so no manual attribute authoring is required for MJCF sources. Use an MJCF source whenever you need the robot to retain its native MuJoCo actuator behavior.

See [the MJCF importer reference](Importers_and_Exporters.md) for the complete attribute mapping.

### URDF assets

URDF does not carry native MuJoCo actuator parameters. The URDF importer derives compatible USD Physics, PhysX, and MuJoCo attributes during multi-physics conversion, producing `physics.usd`, `physx.usda`, and `mujoco.usda` layers in one pass. For the PhysX variant, use the [Gain Tuner Extension](Robot_Setup.md) to tune stiffness and damping. For the Newton variant, tune the USD Physics drive in the `physics` variant or set MuJoCo actuator attributes in the `mujoco` variant manually.

See [the URDF importer reference](Importers_and_Exporters.md) for the complete conversion table.

If your asset was not imported through either importer — for example, it is a hand-authored or legacy PhysX asset — the `mujoco.usda` layer does not exist yet. In that case, run the Asset Transformer first; see [Migrating a PhysX asset to Newton](Robot_Setup.md).

## Understanding the layer model

Isaac Sim stores physics attributes in separate layers so each backend sees only the opinions intended for it. Getting Newton attributes into the wrong layer is one of the most common authoring mistakes: the opinion either has no effect (it is overridden by a stronger layer) or it silently corrupts the PhysX variant.

| Attribute category | Owner layer | Notes |
| --- | --- | --- |
| USD Physics rigid body, joint, and drive definitions | `physics.usd` | Consumed by all backends. Do not duplicate in variant overlays. |
| PhysX-specific overrides (solver iterations, contact offsets, D6 joints) | `physx.usda` | Strongest sublayer; overrides `physics.usd` opinions in the PhysX variant. |
| MuJoCo actuator attributes (`mjc:gainType`, `mjc:gainPrm`, etc.) | `mujoco.usda` | Read only when Newton is the active physics backend. |
| `mjc:armature` and `mjc:frictionloss` | `physics.usd` | Joint-level physical properties shared by both backends. Author them alongside the joint definition, not in the MuJoCo overlay. |
| Newton mimic relationship and coefficients (`newton:mimicJoint`, `newton:mimicCoef0/1`) | `physics.usda` | The **Isaac Sim Structure** profile routes these properties to the shared physics layer. |

Knowing which layer to target is only half the problem. Because `mujoco.usda` is brought into the scene through reference or payload composition arcs, you cannot simply open it and edit it in isolation — it contains only delta opinions (attribute overrides on prims defined elsewhere), so opening it alone shows an empty stage. The next section explains how to set up the stage correctly for authoring.

### Setting the edit target

Copy the **entire robot package** to a local folder where you can save changes. For the Franka example, copy the `franka` folder from `Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/` under the 6.3 asset root. Keep `franka.usda`, `payloads/`, and the rest of the folder together so the robot’s relative paths still resolve. Assets opened directly over HTTPS are read-only.

Open the local robot file (for example, `franka.usda`) with **File > Open** and stop the simulation if it is running.

With the default **Transformer profile driven** save behavior, edit the robot in the open stage and press **Ctrl+S**. In **Review Save**, check the **Save to** layer suggested for each edit, then click **Save (Transformer profile driven)**. See [Saving Layered Assets](Robot_Setup.md) for the full workflow.

To author directly in `mujoco.usda`, use either manual workflow below. Both add the layer as a temporary sublayer so you can edit it while viewing the full robot.

**Manual UI workflow**

1. Open **Window > Layer**. In the **Layer** panel, right-click **Root Layer** and choose **Insert Sublayer**. Select `payloads/Physics/mujoco.usda` from your local copy.
2. Right-click the new `mujoco.usda` row and choose **Set Authoring Layer**. The row now reads **mujoco.usda (Authoring Layer)**.
3. Author your attributes in the **Property** panel or apply schemas from the **Add > Physics** menus (see [Adding MuJoCo and Newton schemas via the UI](Robot_Setup.md)).
4. Click the save icon on the `mujoco.usda` row (tooltip **Save Layer**) to save your edits to that file.
5. Close and reopen the local `franka.usda` without saving changes to the root layer. The temporary sublayer arc is discarded, and the stage reloads with its original payload composition. Your edits remain in `mujoco.usda` because you saved that layer separately.

**Warning**

Do not save the interface stage while `mujoco.usda` is still listed as a root sublayer — saving embeds a sublayer arc that conflicts with the existing payload arc and causes duplicate opinions on every subsequent load. Do not author attributes on the session layer either; session layer opinions are lost when the stage is closed or reloaded.

**Manual Python workflow**

```python
import omni.usd
from pxr import Usd, Sdf

stage = omni.usd.get_context().get_stage()
root_layer = stage.GetRootLayer()

mujoco_path = root_layer.ComputeAbsolutePath("payloads/Physics/mujoco.usda")
mujoco_layer = Sdf.Layer.FindOrOpen(mujoco_path)
if mujoco_layer is None:
    raise RuntimeError(f"Could not open {mujoco_path}. "
                       "Run the Asset Transformer first.")

# Add mujoco.usda as a root sublayer so it can be selected as the edit target.
root_layer.subLayerPaths.insert(0, mujoco_path)
stage.SetEditTarget(Usd.EditTarget(mujoco_layer))

# --- author your attributes here ---

# Save only the mujoco layer, then remove it to restore composition integrity.
mujoco_layer.Save()
root_layer.subLayerPaths.remove(mujoco_path)
```

With the edit target set correctly, you can apply schemas and set attribute values on the correct layer.

### Adding MuJoCo and Newton schemas via the UI

To apply a MuJoCo schema, select a compatible prim on the stage, then choose **Add > Physics > Mujoco** and select the API. The menu only shows APIs that support the selected prim type.

To add Newton APIs (such as `NewtonMimicAPI` or joint properties), right-click the robot link prim and select **Add > Physics > Newton**, then choose the API you want.

The **Mujoco** menu filters entries as follows:

| Menu entry | Valid selected prim |
| --- | --- |
| **Scene** | `PhysicsScene` |
| **Joint** | Any `PhysicsJoint` |
| **Collider** | Any `Gprim` |
| **Mesh Collider** | `Mesh` |
| **Site** | Any `Gprim` |
| **Equality Connect** | `PhysicsSphericalJoint` |
| **Equality Weld** | `PhysicsFixedJoint` |
| **Equality Joint** | `PhysicsRevoluteJoint` or `PhysicsPrismaticJoint` |

The generic **Edit API Schema** dialog does not list MuJoCo or Newton physics schemas. The physics property UI owns these schemas and exposes them through the type-filtered **Physics > Mujoco** and **Physics > Newton** menus.

#### Creating MuJoCo prims

A few MuJoCo schemas are concrete prim types rather than applied API schemas and must be created as their own prims. Use **Create > Physics > Mujoco** — available from the main **Create** menu, the viewport context menu, and the Stage window context menu — to instantiate them:

| Menu entry | Prim type created |
| --- | --- |
| **Mujoco actuator** | `MjcActuator` |
| **Mujoco keyframe** | `MjcKeyframe` |
| **Mujoco tendon** | `MjcTendon` |

The new prim is parented under the currently selected prim, or under the stage root when nothing is selected.

#### Editing numeric array attributes

MuJoCo numeric array attributes — the `MjcKeyframe` state vectors (`mjc:qpos`, `mjc:qvel`, `mjc:ctrl`, …) and the actuator/tendon parameter vectors — are edited through a pop-up window. Click the **Edit** button next to the attribute to open a window that shows the attribute name and description and lists every value in a vertical, index-ordered list where entries can be added, removed, and changed. Click **OK** to commit your changes as a single undoable step, or **Cancel** to discard them.

## Newton and MuJoCo attribute reference

The following tables describe which attributes to author and which layer owns each one.

### Joint-level attributes

Author these on the joint prim (for example, `/Robot/panda_joint1`). The exception is `mjc:armature` and `mjc:frictionloss`, which are physical properties of the joint itself and belong in `physics.usd` so both backends see them.

| Attribute | Type | Description |
| --- | --- | --- |
| `mjc:armature` | `float` | Effective rotor inertia reflected at the joint. Author in `physics.usd`. Improves solver stability for externally-driven joints and matches real hardware with high gear ratios. See [Tips](Physics.md) for the gear-ratio formula. |
| `mjc:frictionloss` | `float` | Dry friction loss applied at the joint. Author in `physics.usd`. Positive values only. |
| `mjc:ref` | `float` | Reference (zero-point) position for the joint in radians or meters. The MuJoCo solver measures displacement relative to this value. Author in `mujoco.usda`. |
| `mjc:forceRange` | `float2` | Minimum and maximum force/torque limits `(min, max)` applied by the actuator. Author in `mujoco.usda`. Equivalent to `UsdPhysics.DriveAPI.maxForce` for the symmetric case where `abs(min) == max`. PhysX does not support asymmetric force ranges. |

### Actuator attributes

Newton uses a different force equation than the USD Physics PD drive:

| Backend | Force equation |
| --- | --- |
| USD Physics (`physics` / `physx` variants) | `Stiffness × position_error + Damping × velocity_error` |
| MuJoCo / Newton (`mujoco` variant) | `gain × control + bias` |

The following attributes control the MuJoCo formulation. Author all of them on the joint prim in `mujoco.usda`. The automatic conversion from USD Physics drives applies only when `gainType = "fixed"` and `biasType = "affine"`; any other combination requires manual authoring.

| Attribute | Type | Description |
| --- | --- | --- |
| `mjc:gainType` | `token` | Gain computation mode. Use `"fixed"` for a constant scalar gain. Other types (`"affine"`, `"muscle"`) are not automatically mapped from USD Physics drives. |
| `mjc:gainPrm` | `float[]` | Gain parameters. For `gainType = "fixed"`: `gainPrm[0]` is the scalar multiplier (equivalent to `DriveAPI.stiffness` for position control). |
| `mjc:biasType` | `token` | Bias computation mode. Use `"affine"` for a linear position/velocity-dependent bias. |
| `mjc:biasPrm` | `float[]` | Bias parameters. For `biasType = "affine"`: `biasPrm[1]` maps to `-DriveAPI.stiffness` and `biasPrm[2]` maps to `-DriveAPI.damping`. |

**Warning**

Do not author gains on `UsdPhysics.DriveAPI` for a joint that is actuated by a MuJoCo actuator. Both systems apply forces independently under Newton and the combined result is undefined.

### Mimic joint attributes (`NewtonMimicAPI`)

Mimic joints enforce a linear constraint between a follower joint and a leader joint:

`follower_position = newton:mimicCoef0 + newton:mimicCoef1 × leader_position`

Apply `NewtonMimicAPI` to the *follower* joint prim. The PhysX variant uses a D6 joint retyping pass instead; `NewtonMimicAPI` is not consumed by the PhysX backend.

| Attribute | Type | Description |
| --- | --- | --- |
| `newton:mimicJoint` | relationship | Targets the *leader* joint prim. Must be a `PhysicsRevoluteJoint` or `PhysicsPrismaticJoint`. |
| `newton:mimicCoef0` | `float` | Constant offset term (radians or meters). |
| `newton:mimicCoef1` | `float` | Scale factor applied to the leader position. Use `1.0` for a 1:1 mimic, `-1.0` to mirror. |

### Actuators

Beyond the MuJoCo formulation, you can use *actuator models from the Newton library* — devices that provide direct torque or force control for robot joints, bypassing the USD Physics drive entirely. These actuators are authored as separate prims on the stage and are suited to advanced control algorithms that produce raw effort commands. For setup and usage, see [Actuators](Physics.md).

To create an actuator on the stage, right-click and select **Create > Physics > Newton > Newton Actuator**.

## Migrating a PhysX asset to Newton

If your robot was built for PhysX only, it has no `mujoco.usda` layer. All actuator configuration lives as `UsdPhysics.DriveAPI` stiffness and damping on the joint prims. To add Newton support you need to create `mujoco.usda` and populate it with the equivalent MuJoCo actuator attributes. The Asset Transformer automates the conversion; the subsections below cover both the automated path and manual mapping for cases that fall outside automatic conversion.

### Quick guide: Asset Transformer for multi-physics conversion

The Asset Transformer’s `MjcToPhysxConversionRule` (MJCF-sourced assets) and `UrdfToMjcPhysxConversionRule` (URDF-sourced assets) create `mujoco.usda` and populate it from the existing USD Physics drive attributes automatically.

1. Open the asset in Isaac Sim.

2. Go to **Tools > Robotics > Asset Transformer**.

3. In the **Input** section, select **Active Stage** or pick the asset file.

4. Set the **Output Directory** to a location outside the source tree.

5. Click **Load Preset**, select the Isaac Sim profile, and verify the relevant conversion rule is present:
   - `isaacsim.asset.transformer.rules.isaac_sim.mjc_to_physx_conversion.MjcToPhysxConversionRule` for MJCF-sourced assets, **or**
   - `isaacsim.asset.transformer.rules.isaac_sim.urdf_to_mjc_physx_conversion.UrdfToMjcPhysxConversionRule` for URDF-sourced assets.

6. Click **Run** and wait for the pipeline to complete.

7. Verify the output. A correctly transformed asset contains:

   ```text
   <robot>/
     <robot>.usd              # Interface layer (variant sets, payloads)
     payloads/
       Physics/
         physics.usd          # Shared USD Physics joints and rigid bodies
         mujoco.usda          # MuJoCo actuator attributes (Newton backend)
         physx.usda           # PhysX drive overrides and D6 retyping
   ```

See [Asset Transformer Tutorials](Robot_Setup.md) for step-by-step transformer walkthroughs and [Asset Transformer Rules Reference](Robot_Setup.md) for the complete rule reference.

### Quick guide: manually mapping DriveAPI gains to MuJoCo attributes

When automatic conversion is not available — for example, when the actuator uses a non-standard gain or bias type — use the following table to derive the MuJoCo attribute values from the existing USD Physics drive. Save the actuator edits to `mujoco.usda` as described in [Setting the edit target](Robot_Setup.md).

| USD Physics DriveAPI attribute | MuJoCo attribute | Notes |
| --- | --- | --- |
| `DriveAPI.stiffness` | `mjc:gainPrm[0]` | Set `mjc:gainType = "fixed"`. Positive values only. |
| `DriveAPI.damping` | `-mjc:biasPrm[2]` | Set `mjc:biasType = "affine"`. The sign is negated. |
| `DriveAPI.stiffness` (via bias) | `-mjc:biasPrm[1]` | Alternative path when stiffness is encoded in the bias term. |
| `DriveAPI.maxForce` | `mjc:forceRange` `(min, max)` | Use symmetric values `(-F, F)` where `F = DriveAPI.maxForce`. Asymmetric ranges are not representable in USD Physics. |
| `DriveAPI.targetPosition` (default) | `mjc:ref` | Reference position offset. Typically zero for imported assets. |

After mapping, remove the `DriveAPI` from the same joint in `mujoco.usda` with a `delete` operand. Keep the drive definition in `physics.usd` — the MuJoCo overlay overrides it under Newton while it remains available for PhysX and other solvers.

### Quick guide: migrating mimic joints

1. Identify mimic joints in the source asset. In MJCF, look for `<joint>` elements with `mimicJoint` and `mimicCoef` attributes. In URDF-sourced assets, mimic joints appear as `<mimic joint="...">` tags.

2. If authoring directly in `mujoco.usda`, set the edit target as described in [Setting the edit target](Robot_Setup.md).

3. Select the follower joint prim on the stage and apply `NewtonMimicAPI`:

   **UI:** Right-click **Add > Physics > Newton > Newton Mimic Joint**.

   **Python:**

   ```python
   import omni.usd
   from isaacsim.physics.newton.schemas import NewtonMimicAPI
   
   stage = omni.usd.get_context().get_stage()
   follower_prim = stage.GetPrimAtPath("/Robot/follower_joint")
   leader_prim = stage.GetPrimAtPath("/Robot/leader_joint")
   
   mimic_api = NewtonMimicAPI.Apply(follower_prim)
   mimic_api.GetMimicJointRel().AddTarget(leader_prim.GetPath())
   mimic_api.GetMimicCoef1Attr().Set(1.0)   # scale
   mimic_api.GetMimicCoef0Attr().Set(0.0)   # offset (radians or meters)
   ```

4. In **Review Save**, the **Isaac Sim Structure** profile suggests `payloads/Physics/physics.usda` for the mimic relationship and both coefficients. Confirm those destinations and save. If you authored directly in `mujoco.usda`, save that layer as described in [Setting the edit target](Robot_Setup.md).

5. For the PhysX variant, run `MjcToPhysxConversionRule` via the Asset Transformer. Its post-processing pass retypes the follower joint to a D6 joint and redirects the mimic relationship automatically. See [MJCF Importer Extension](Importers_and_Exporters.md) for details.

6. Validate: with the timeline stopped, switch the stage variant to `mujoco` and select **Newton** in the viewport. Press **Play** and confirm the constraint is enforced.

### Validating the migration

After converting or manually authoring Newton attributes:

1. Open the transformed asset in the standard Isaac Sim application and select **Newton** with the timeline stopped.
2. Locate the robot’s variant set (typically `Physics`) on the stage. Switch between the `physics`, `physx`, and `mujoco` variants and confirm the robot behaves as expected under each backend.
3. Run the Asset Validator (**Tools > Robotics > Asset Validators > Robot Validator**) to check for missing physics layers, incorrect opinion placement, and schema issues. See [Asset Validation](Robot_Setup.md) for the full rule set.
4. If the robot exhibits unexpected behavior in the Newton variant, open the **Layer** panel and confirm that `mujoco.usda` holds the `mjc:*` opinions and `physics.usd` holds the joint definitions. Use the **Layer Stack** column in the **Property** panel to inspect the winning opinion for any attribute.

## Common pitfalls

****Mixing USD Physics drives and MuJoCo actuators on the same joint****

Under Newton, do not author both a non-zero `DriveAPI.stiffness` or `DriveAPI.damping` and a MuJoCo actuator on the same joint. The two systems apply forces independently and the result is undefined behavior. Remove or zero the `DriveAPI` gains in `mujoco.usda` for joints controlled by a MuJoCo actuator.

****Editing attributes while the simulation is running****

Newton does not apply USD property edits while the simulation is playing. Always stop the simulation before authoring. See [Runtime change tracking](Physics.md).

****Gains authored on the wrong layer****

MuJoCo actuator attributes in `physics.usd` or the session layer have no effect under Newton and may corrupt the PhysX variant. Verify the destination in **Review Save**, or check the active edit target when authoring directly in a layer.

****Treating PhysX and MuJoCo gain values as equivalent****

A stiffness value tuned for the `physx` variant does not produce the same behavior when entered as `mjc:gainPrm[0]`. The formulations differ in units and sign conventions. Tune each variant independently; use the [Gain Tuner Extension](Robot_Setup.md) for `physics` and `physx`, and author MuJoCo gains manually or derive them from the importer mapping table.

****Authoring mjc:armature in mujoco.usda****

`mjc:armature` is a physical property shared by both backends. Author it in `physics.usd` alongside the joint definition. Placing it only in `mujoco.usda` means the PhysX variant runs without armature, causing solver instability in that variant.

****Running the Asset Transformer on an already-transformed asset****

A second transformer run on an asset that already has `mujoco.usda` can duplicate opinions or overwrite manual edits. Back up the asset before re-running, or use **Load Preset** to apply only the specific rules needed.

****Mimic joints not redirected in the PhysX variant****

`NewtonMimicAPI` is consumed only by Newton. If you author it by hand (rather than through the MJCF importer), run `MjcToPhysxConversionRule` to produce the corresponding D6 representation in `physx.usda`.

## Further reading

- [Asset Structure](Asset_Structure.md) — Asset layer hierarchy and naming conventions.
- [Newton Physics Backend](Physics.md) — Newton physics backend overview, runtime switching, and limitations.
- [Asset Transformer](Robot_Setup.md) — Asset Transformer reference.
- [Asset Transformer Tutorials](Robot_Setup.md) — Step-by-step walkthroughs for running the transformer.
- [Asset Transformer Rules Reference](Robot_Setup.md) — Complete rule reference, including `MjcToPhysxConversionRule` and `UrdfToMjcPhysxConversionRule`.
- [Actuators](Physics.md) — Actuators tutorial series (USD, Python, OmniGraph).
- [Tips](Physics.md) — Armature and physics-rate tips for externally-driven joints.
- [Gain Tuner Extension](Robot_Setup.md) — Gain tuner for the `physics` and `physx` variants.
- [MJCF Importer Extension](Importers_and_Exporters.md) — MJCF importer attribute mapping and mimic joint conversion.
- [URDF Importer Extension](Importers_and_Exporters.md) — URDF importer conversion table and multi-physics conversion.
- [Asset Validation](Robot_Setup.md) — Asset Validator rules for physics layer authoring.

---

<!-- page: robot_setup/troubleshooting | Robot Setup Troubleshooting -->

# Robot Setup Troubleshooting

Tool Reference

This page consolidates troubleshooting information for robot setup and simulation in Isaac Sim.

## Reparenting Assets

You can change how reparenting behaves under **Edit > Preferences**, and on the **Stage Panel**, scroll down to authoring. The checkbox **Keep Prim world Transform when reparenting**, lets you decide when reparenting if the objects remain in place or if they get moved to the parent’s frame of reference. You can use this to your advantage to apply offsets or change the parent’s origin without impacting the children elements.

## Robot Rigging Issues

If your robot “explodes” during simulation or after some movements, check if any of the collision meshes are colliding with each other.

Common rigging issues and their solutions:

1. Colliding collision geometries - Ensure that collision geometries do not intersect or overlap, especially at joint pivot points
2. Joint limit violations - Verify that joint limits are set appropriately and not being exceeded during simulation
3. Incorrect joint ordering - Make sure that joint orderings in articulation chains are correct
4. Physics instabilities - Adjust physics timestep or solver iteration counts if experiencing vibrations or instabilities

Physics Inspector “failed to find internal joint” errors for robots with mimic joints does not affect the functionality of the mimic joints and can be ignored:

```bash
[Error] [omni.physx.plugin] Usd Physics: failed to find internal joint object for PhysxMimicJointAPI at /Franka/panda_hand/panda_finger_joint2. Please ensure that the prim is a supported joint type and is part of an articulation.
```

## Robot Controller Issues

1. Gains produced by the gain turner may not perfectly track the robot’s commanded movements (for example, as seen in the Cobotta Pro robot). Manual tuning of gains may be necessary for optimal performance.
2. Some grippers with parallel mechanism (that is, Robotiq 2F-85 and 2F-C2) have links that do not move with rest of the gripper. This is a known issue and may require manual adjustment of the gripper joints.
3. When working with differential drive robots, make sure that wheel friction is appropriate. Too little friction can result in wheel slippage, while too much friction can cause erratic movement.

## Robot Import Issues

USD to URDF Exporter issues:

- The Collider meshes may be improperly included in the visuals. They can be manually removed from the URDF file.
- The Body and Joints are authored in the URDF file in alphabetical order. They can be manually reordered in the URDF file.
- Depending on the robot structure, some body names may be overridden due to the merging of different frames. Review the output and verify that it’s accurate.
- The URDF exporter adds joint effort and velocity limits as *inf* when unbounded. This may make the URDF not import correctly if the URDF parser does not support *inf* values in Float.

When importing a URDF:

1. If more than one asset in URDF contains the same material name, only one material is created regardless if the parameters in the material are different. For example, if two meshes have materials with the name “material”, one is blue and the other is red, both meshes will be either red or blue. This also applies for textured materials.
2. MJCF importer does not show the built-in bookmark in the file picker dialog. The bookmark is still available in the content pane and can be copy-pasted into the file picker dialog.

## Closed Loop Structure Issues

For robots with closed-loop kinematic chains:

1. Make sure that the constraints are properly defined and initialized
2. Check that all joints in the closed loop have appropriate drive settings
3. Consider simulating the closed loop as separate articulations with constraints rather than with a single complex closed-loop structure
4. Adjust solver settings for better convergence if experiencing stability issues

## Robot Importing tips

1. Sometimes the robot may have non-zero target positions. When the target position does not match the initial position, the robot will move to the target position on the first frame. To prevent this, either set the target position to zero or set the initial position to the target position.
2. Max forces may be high or low in the URDF, set them to a more reasonable value in the USD.
3. If the stiffness and damping values are too high, the robot may oscillate. If it’s too low, the robot may not move to the desired position. Use the gain tuner to test the stiffness and damping.
4. If the robot have overlapping collision meshes, use a filtered pair to ignore collisions between specific meshes.

## Common Issues

| Observation | Solution |
| --- | --- |
| Robot meshes are penetrating each other after importing | Verify the source file (MJCF or URDF) have the correct transforms for the meshes. Adjust the transforms in the source file or in the USD after importing. |
| Robot joints are not moving at all | Check the joint limits and ensure they are set correctly. Adjust the limits in the source file or in the USD after importing. Verify that the joint gains are non zero. If you have mimic joints, make sure the gear ratio and direction are set correctly. One suggestion is to disable all the joints first, and then add them back one by one to isolate the issue. |
| Robot joints are moving in the wrong direction | Check the joint axis and ensure they are set correctly. Adjust the joint axis in the source file or in the USD after importing. For mimic joints, verify that the direction is set correctly. |
| Robot shakes uncontrollably starting from the first frame | Usually, conflicting collisions can generate adnormal amount of force which cause the robot to behave incorrectly. Check for self overlapping collision geometries. Uncheck self collision enabled in Articulation Root if self collision is not needed. If self collision is required, apply contact filter to specific pairs of colliders that should not collide. |
| Robot shakes uncontrollably after some movements | This usually happens when the robot gains are too high and generating adnormal amount of torque. Try increasing the physics substeps and solver iteration counts in the Physics Settings window. You can also try reducing the robot’s maximum velocity and force limits to prevent extreme movements. |
| Robot experiences physX transform errors | This usually happens when the robot is under extreme forces or torques similar to the previous scenario and it can be induced by conflicting joint transformations. First disable all the joints and see if the issue persists. If the issue is resolved, re-enable the joints one by one to isolate the problematic joints. Check for conflicting joint limits or positions. |
| The robot is penetrating the ground or other objects on the first frame | Check the initial position of the robot and ensure it is above the ground plane and not intersecting with any meshes. Verify that the collision geometries are correctly defined and not intersecting with other objects at the start of the simulation. |
| The robot is penetrating the ground or other objects during simulation | Adjust the physics timestep and solver iteration counts to improve stability, modify the contact offset of the colliders to ensure proper collision detection, and verify that the robot’s mass and inertia properties are realistic. |
| The simulation performacne is slow at run time | Reduce the number of collision meshes and simplify their geometry by using simliar colliders, and adjust the physics timestep and solver settings for better performance. |
| The robot joints are not following the commanded positions accurately | Tune the joint gains using the [Gain Tuner Extension](Robot_Setup.md), ensure that the maximum velocity and force limits are set appropriately, and verify that there are no conflicting forces acting on the robot. |

---

<!-- page: robot_setup/asset_validation | Asset Validation -->

# Asset Validation

Tool Reference

Isaac Sim validates USD assets against the shared **SimReady** requirements. The validation rules that were previously built into the [isaacsim.asset.validation](Robot_Setup.md) extension have been migrated to the SimReady foundation validation tiers and are now the single source of truth.

While some of the rules cover recommended guidelines, such as the [Asset Structure](Asset_Structure.md), many are fundamental to the asset working properly in Isaac Sim.

# SimReady Foundation

The authoritative specifications — capabilities, features, profiles, and per-requirement documentation — live in the **SimReady Foundation** open-source repository:

[https://github.com/NVIDIA/simready-foundation](https://github.com/NVIDIA/simready-foundation)

The full specifications are under `nv_core/sr_specs/docs/` in that repository. Relevant entry points:

- **Getting Started**: `nv_core/sr_specs/docs/guides/getting_started.md` — who SimReady is for, how to choose a profile, and where to go next.
- **Validation Workflow**: `nv_core/sr_specs/docs/guides/validate_workflow.md` — running `simready-validate`, expected output, and troubleshooting.
- **Capabilities & Requirements**: `nv_core/sr_specs/docs/capabilities/` — per-requirement documentation (e.g. `RB.008` rigid-body detailed mass, `DJ.004` joint has drive or mimic API, `RC.005` physics attributes authored in the physics layer).

# Where the rules live

The rules are split across two SimReady foundation tiers, each published as a Python package:

| Tier package | Contents |
| --- | --- |
| `simready-foundation-tier-core` | General physics and geometry rules: rigid bodies, colliders, driven joints (drives, joint state, mimic, transforms), and articulation. |
| `simready-foundation-tier-isaac` | Isaac-specific rules: robot core (naming, folder cleanliness, robot schema, physics-layer authoring, thumbnails) and robot materials (nested materials, top-level Looks). |

# How validation runs

The `isaacsim.asset.validation` extension prebundles the two tier wheels and imports their capability hubs during startup. The tier decorators register their rules with the shared `usd_validation_nvidia` registry used by `omni.asset_validator.core`. You can run the rules from the **SimReady Asset Validation** window, the Asset Validator window, or through the `simready-validate` framework.

The extension comes enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.asset.validation`.

To open the profile-driven workflow, navigate to **Window > SimReady Asset Validation**. For fine-grained rule selection, navigate to **Window > Asset Validator**. For more information on the Asset Validator window, refer to [Asset Validator](https://docs.omniverse.nvidia.com/kit/docs/asset-validator/latest/index.html).

**Note**

Some checks — notably the non-adjacent collision-mesh check — run a live PhysX simulation step and therefore require the Isaac/Kit physics runtime. In a standalone USD-only environment, those checks report no results rather than failing.

# Running the Validation Rules

Isaac Sim provides two complementary ways to run SimReady validation:

- **Window > SimReady Asset Validation** — profile-driven workflow for robot and prop assets. Prefer this for day-to-day robot asset QA.
- **Window > Asset Validator** — category and rule checkboxes for fine-grained rule selection. Prefer this when you need to enable or disable individual rules across mixed categories.

The remainder of this section documents the SimReady Asset Validation window.

## SimReady Asset Validation Window

Open the window from **Window > SimReady Asset Validation**. The configuration card appears above the results tree and the **Selected Result** panel. The floating window opens within the application bounds. You can resize it or dock it using the Kit workspace. **Robot Assets** is selected initially when that profile is available; otherwise the first permitted profile is selected.

The extension comes enabled by default with `isaacsim.exp.full`. If it is disabled, enable both `isaacsim.asset.validation` and `isaacsim.asset.validation.ui` from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html).

Click the search icon or **Profile** field to open its attached search popup. The search field receives keyboard focus. Type part of a name or profile ID to filter the results; clear the query to show all permitted profiles. Select a result or press Enter to apply it. Use the arrow keys to move between matches. Searching leaves the active validation configuration unchanged until you select a result. Escape or a click outside the popup closes the search without applying a change. A white checkmark identifies the active profile.

### Validate a Robot Asset with the Robot Assets Profile

1. Open or create the USD stage that contains the robot you want to validate.

2. Navigate to **Window > SimReady Asset Validation**.

3. In the **Asset** section, select **Use Current Stage** so the validator includes unsaved edits on the open stage. Alternatively, select the folder icon to browse for an asset, or enter a path and finish editing to validate a file. Editing the path clears **Use Current Stage**.

4. Confirm **Robot Assets** in the **Profile** field. To change profiles, click the field, search, and select a result.

   The selector shows readable labels. **Robot Assets** is the display name for the bundled `Robot-Body` profile. **Props** is the display name for `Robotics-Prop`.

5. Confirm the **Version** value. The newest bundled version whose required features are installed is selected by default.

6. Review the required and optional feature counts under the profile controls. Enable any optional features you want included before validation.

7. Select **Validate Robot**. For **Props**, the button reads **Validate Props**.

When validation finishes, the summary bar reports counts for **Pass**, **Fail**, **Warning**, **Error**, and **Not implemented**. Expand a feature group in the results tree to inspect individual requirements and findings.

#### Example: reviewing a failure

The results examples use the **Props** profile to validate a saved USD fixture. Select a requirement to inspect its status, affected location, feature, category, validator, and guidance in **Selected Result**. Expand a requirement to inspect its individual findings. Status icons accompany the text labels in the tree and summary bar.

During a run, the status bar shows completion percentage and a cancel icon. Findings appear as they become available. After completion, the bar displays requirement counts for each status, and **Export Report…** becomes available.

Enable **Failures only** to hide passing requirements and focus on remediation:

### Window Controls

#### Asset

| Control | Description |
| --- | --- |
| **Use Current Stage** | Validate the open USD stage, including unsaved edits. |
| Folder icon | Choose a `.usd`, `.usda`, `.usdc`, or `.usdz` file from disk. |
| Path field | Type or paste an asset URI or absolute path, then finish editing to use it as the validation target. |

#### Profile

| Control | Description |
| --- | --- |
| **Profile** | Opens an attached search popup for permitted profiles by readable name or profile ID. Select a result to apply it. Escape or a click outside the popup preserves the current profile. Default labels include **Robot Assets** and **Props**. |
| **Version** | Selects a version of the chosen profile. Versions are listed newest first. |
| Optional feature checkboxes | Appear when a profile declares optional features. Enabled optional features are included in the next run. |

#### Command bar

| Control | Description |
| --- | --- |
| **Validate Robot** / **Validate Props** | Starts an asynchronous profile validation run. Disabled until an asset and profile are selected. |
| Cancel icon | Appears at the right of the progress bar during a run. Cancels the in-flight validation task. |
| Progress bar | Shows completion percentage for the active run. |
| Status text | Shows **No Validation** before a run, percentage during validation, and status counts after completion. Operation feedback and errors also appear as notifications. |
| **Export Report…** | Writes every requirement result and finding to a JSON file after a completed run. |

#### Results and filters

| Control | Description |
| --- | --- |
| Summary bar | Aggregated Pass, Fail, Warning, Error, and Not implemented counts. |
| **Filter** | Case-insensitive search across requirement codes, names, guidance, categories, rules, and finding messages. |
| **Failures only** | Hides requirements that passed. |
| **Actionable only** | Shows only requirements that have at least one finding with a validator-provided fix. |
| Results tree | Groups results by feature, then requirement, then finding. Columns show status and rule or USD location. |

#### Selected Result

Select a requirement or finding to populate the details panel.

| Control | Description |
| --- | --- |
| Location | Shows the affected USD path or prim. Hover over a truncated path to read its full value. |
| Guidance and finding text | Requirement guidance, severity, validator message, and suggested action when present. |
| **Open requirement docs** | Opens the published SimReady requirement page for the selected code. |
| **Copy details** | Copies the selected requirement and finding details to the clipboard. |
| **Select affected prim** | Selects the reported prim on the current stage when a prim path is available. |
| **Apply Fix** | Enabled only when the finding provides a fix callback and a valid edit target on the current stage. Shows a confirmation dialog, applies the fix without saving the stage, and re-runs validation. |

**Note**

Fixes are not available for assets validated only by file path. The stage is never saved automatically after an applied fix.

**Export Report…** writes every requirement result and finding to a JSON file, including the profile, selected features, status summary, validator rule, severity, USD location, and repair suggestion for each finding.

## Validate after a reviewed save

In **Review Save**, the optional **SimReady Validation** section can validate the persisted root asset and write a JSON report. Choose **Validate saved asset**, its profile and version, and the report path before saving. See [Saving Layered Assets](Robot_Setup.md) for the complete workflow and control screenshots. The saved-file run uses a separate process so unsaved stage/session edits cannot affect its findings. Saved-file results are read-only; fixes remain unavailable for that run. Export preserves the original report metadata.

The default sidecar is `<asset filename>.simready-validation.json` beside the root asset, including the asset extension. The report’s `run.status` records completion or error, and `run.error` explains an unsuccessful run. Ordinary saves show results in this window. Save choices before New, Open, Close, or Quit run validation and report persistence without opening this window, then continue the pending operation automatically after a successful save.

# Validation Rules Reference

The tables below enumerate every rule registered by the SimReady foundation tiers (plus the Isaac runtime collision check) as it appears in the Asset Validator, grouped by its registered category. The canonical, per-requirement documentation lives in the SimReady Foundation repository under `nv_core/sr_specs/docs/capabilities/`.

| Category | Focus | Rules |
| --- | --- | --- |
| `AtomicAsset` | Asset reference portability (anchored paths, supported file types). | 2 |
| `BaseArticulation` | Articulation root presence and collision-mesh clash checks. | 2 |
| `BomStructure` | Bill-of-materials presence and structural integrity. | 1 |
| `ColliderApproximations` | Mesh collider approximation requirements. | 1 |
| `ConformanceMetadata` | Conformance metadata packaging requirements. | 1 |
| `Geometry` | Mesh topology, normals, extents, positioning, and pivots. | 12 |
| `HashObjectFormat` | Hash object packaging conformance. | 1 |
| `Hierarchy` | Prim hierarchy, default prim, and Xform grouping rules. | 8 |
| `IsaacComposition` | Isaac Sim payload/reference composition structure. | 1 |
| `MetadataFiles` | Metadata file format packaging requirements. | 1 |
| `NamingPaths` | Prim, file, directory naming and path resolution rules. | 8 |
| `PackageStructure` | Package definition validity. | 1 |
| `PhysicsDrivenJoints` | Drives, joint state, mimic APIs, transforms, and articulation topology. | 11 |
| `PhysicsGraspable` | Graspable-asset annotation requirements. | 1 |
| `PhysicsGrippers` | Gripper site API (Isaac format). | 1 |
| `PhysicsJoints` | Joint connectivity and articulation nesting. | 3 |
| `PhysicsMaterials` | Physics material binding on colliders. | 1 |
| `PhysicsRigidBodies` | Rigid bodies, mass, and collider configuration. | 15 |
| `RobotCore` | Robot naming, folder cleanliness, schema, physics-layer authoring, thumbnails. | 9 |
| `RobotMaterials` | Robot material nesting and top-level Looks placement. | 2 |
| `SimReady` | SimReady capability and thumbnail requirements. | 2 |
| `Units` | Stage metadata: up axis, meters/kilograms per unit, time codes. | 6 |

## AtomicAsset

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `AA.001` | **AnchoredAssetPathsChecker** | Asset references should use anchored paths |
| `AA.002` | **SupportedFileTypesChecker** | Asset must use only supported file types |

## BaseArticulation

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `BA.001` | **HasArticulationRoot** | An articulated USD stage must contain exactly one prim with the UsdPhysicsArticulationRootAPI applied. |
| `BA.002` | **NonAdjacentCollisionMeshesDoNotClash** | Validates that non-adjacent collision meshes do not intersect. Runs a live PhysX simulation step and therefore requires the Isaac/Kit physics runtime. |

## BomStructure

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `PKG.BOM.001` | **BomStructureChecker** | The BOM is a metadata file identified by the name *com.nvidia.simready.packaging.bom.json*. It MUST list all content files in the package with per-item fields, using forward-slash relative paths with no duplicates. |

## ColliderApproximations

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `COL.001` | **ColliderApproximationsCapabilityChecker** | Every mesh collider (Mesh prim with USDPhysics.CollisionAPI and USDPhysics.MeshCollisionAPI) must have an SDF (Signed Distance Field) approximation for efficient collision detection. |

## ConformanceMetadata

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `PKG.CONF.001` | **ConformanceMetadataChecker** | Packages MAY include conformance metadata files recording SimReady Foundations validation results, following defined naming and JSON schema conventions |

## Geometry

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `VG.001` | **ImageableGeometryChecker** | Assets must contain at least one Imageable Geometry |
| `VG.002` | **UsdGeomExtentChecker** | Boundable geometry primitives must have valid extent values. |
| `VG.007` | **ManifoldChecker** | Mesh geometry must be manifold |
| `VG.008` | **CoincidentMeshChecker** | Meshes should not share the exact same space |
| `VG.014` | **ValidateTopologyChecker** | Mesh topology must be valid |
| `VG.023` | **MeshXformPositioningChecker** | Meshes should be positioned with xform ops rather than by “baking” transformations into point positions. |
| `VG.025` | **AssetOriginPositioningChecker** | Geometry shall be defined such that the asset is correctly positioned and oriented at the origin (0,0,0). |
| `VG.026` | **AssetPivotPlacementChecker** | The pivot point of an asset should be positioned logically: at the center of the object’s base for ground plane objects, and at the center of rotation for objects that rotate around specific points. |
| `VG.027` | **NormalsExistChecker** | All non-subdivided meshes must have normals. |
| `VG.028` | **NormalsShouldBeCorrectChecker** | Mesh normal values must be valid to produce correct shading. |
| `VG.029` | **NormalsWindingsChecker** | The winding order of faces in a mesh must correctly represent the orientation (front/back) of the face. |
| `VG.MESH.001` | **GeomShallBeMeshChecker** | All geometry shall be represented as non-subdivided mesh primitives using the UsdGeomMesh schema. |

## HashObjectFormat

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `PKG.HASH.001` | **HashObjectFormatChecker** | Hash fields MUST be objects containing at least a *sha256* key with lowercase hexadecimal value. Implementations SHOULD also include *blake3* and/or *blake2b* when available, for performance. When *content_hash* or *package_hash* are present, their *sha256* values MUST be computed using the deterministic algorithms defined in this requirement. |

## Hierarchy

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `HI.001` | **HierarchyHasRootChecker** | All prims in the hierarchy must be direct or indirect descendants of a single root prim, preventing scattered or disconnected Xform hierarchies. |
| `HI.002` | **ExclusiveXFormParentChecker** | Every UsdGeomGprim must have a parent Xform with specific transform operations and hierarchy constraints. |
| `HI.003` | **RootPrimXformableChecker** | The root prim of a hierarchy must be transformable, meaning its prim type must inherit from UsdGeomXformable and be capable of receiving transform operations. |
| `HI.004` | **StageHasDefaultPrimChecker** | Stage must specify a default prim to define the root entry point. |
| `HI.006` | **PlaceablePosableXformableChecker** | All prims representing distinct objects or groups that require placement, posing, or animation shall inherit from UsdGeomXformable. |
| `HI.008` | **LogicalGeometryGroupingChecker** | Geometry should be grouped under parent Xforms in a way that is logical for the object’s structure and intended use in layouts or simulations. |
| `HI.009` | **KinematicChainHierarchyChecker** | For assets (e.g., a robot with multiple articulated joints), the hierarchy should reflect the kinematic chain, with appropriate Xforms for each transformable link. |
| `HI.010` | **UndefinedPrimsChecker** | Assets must not contain undefined prims (overs) |

## IsaacComposition

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `ISA.001` | **IsaacCompositionCapabilityChecker** | The asset must be composed correctly for Isaac Sim using a structured payload and reference system with proper file organization. |

## MetadataFiles

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `PKG.META.001` | **MetadataFilesChecker** | Metadata files MUST be JSON with UTF-8 encoding, use reverse domain naming, and follow write-once semantics |

## NamingPaths

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `NP.001` | **PrimNamingConventionChecker** | Prims shall follow consistent naming conventions |
| `NP.002` | **FileNamingConventionChecker** | USD files shall follow consistent naming conventions |
| `NP.003` | **DirectoryStructureChecker** | Asset directories shall use consistent naming and logical organization |
| `NP.004` | **PathLengthLimitsChecker** | File and directory paths shall not exceed platform limits |
| `NP.005` | **AssetFolderStructureChecker** | Assets must follow a specific folder structure with the asset name as the root folder |
| `NP.006` | **MetadataLocationChecker** | Asset metadata must be stored in the USD file or a sidecar JSON file |
| `NP.007` | **RelativePathsChecker** | All references must use relative paths |
| `NP.008` | **PathsExistChecker** | All asset, reference, and payload paths must resolve to files that exist |

## PackageStructure

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `PKG.DEF.001` | **PackageDefinitionChecker** | Each package MUST have exactly one valid package definition with a globally unique, case-insensitive, immutable identity, placed at the package root alongside a *.metadata/* folder |

## PhysicsDrivenJoints

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `DJ.001` | **PhysicsDriveAndJointState** | Validate that each driven joint has correct drive configuration and joint state, including required limits and consistency checks against the current joint state values. |
| `DJ.002` | **JointHasJointStateAPI** | Driven joints must implement proper joint state API for simulation state management. |
| `DJ.003` | **JointHasCorrectTransformAndState** | Driven joints must maintain correct transform relationships and state consistency. |
| `DJ.004` | **PhysicsJointHasDriveOrMimicAPI** | PhysX driven joints must implement drive API or mimic functionality for controlled motion. |
| `DJ.005` | **PhysicsJointMaxVelocity** | PhysX driven joints must have appropriate maximum velocity limits configured. |
| `DJ.006` | **DriveJointValueReasonable** | Drive joint parameters must be within reasonable ranges for stable simulation. The joint parameters should not be excessively large and should be natural numbers. |
| `DJ.007` | **MimicAPICheck** | Mimic API configuration must be properly validated for coordinated joint motion. |
| `DJ.008` | **JointsExist** | Robot schema joints must exist and be properly defined for Isaac Sim integration. |
| `DJ.009` | **LinksExist** | Robot schema links must exist and be properly connected to joints for kinematic chain definition. |
| `DJ.010` | **CheckRobotRelationships** | Robot joint and link relationships must be validated for proper kinematic tree structure. |
| `DJ.011` | **ArticulationNoLoopsOrMultiJoint** | The articulation must have no loops and at most one joint between any two bodies. Only joints that participate in the articulation are checked; joints with *physics:excludeFromArticulation = true* are ignored. |

## PhysicsGraspable

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `GSP.001` | **GraspableVectorLineChecker** | For an asset to be considered graspable, it must have at least one line object defined within the asset. A line is at least two points in space, and this line must intersect the asset that needs to be grasped by the robotic grippers. |

## PhysicsGrippers

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `GR.ISA.001` | **GripperSiteAPI** | Every gripper site prim must have *IsaacSiteAPI* applied and *isaac:Description* authored so Isaac Sim tooling can discover and configure it automatically. |

## PhysicsJoints

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `JT.001` | **PhysicsJointCapabilityChecker** | Rigid bodies that are not free-floating should be connected using joints. |
| `JT.002` | **PhysicsJointChecker** | Targets set to Body0 and Body1 relationships must exist. |
| `JT.ART.002` | **ArticulationChecker** | Articulation roots cannot be nested. |

## PhysicsMaterials

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `PMT.001` | **PhysicsMaterialsCapabilityChecker** | Every collider (prim with PhysicsCollisionAPI) must have a material:binding:physics relationship to a physics material. |

## PhysicsRigidBodies

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `PHYSX.COL.001` | **PhysxRigidBodyColliderCapabilityChecker** | CollisionAPI may only be applied to a UsdGeom Gprim or to an Xform that has PhysxMeshMergeCollisionAPI and whose collisionmeshes collection includes at least one Gprim. |
| `PHYSX.COL.002` | **PhysxRigidBodyColliderMeshChecker** | MeshCollisionAPI may only be applied to a UsdGeom Mesh or to a prim that has PhysxMeshMergeCollisionAPI. CollisionAPI is required whenever MeshCollisionAPI is applied. |
| `RB.001` | **RigidBodyCapabilityChecker** | Assets must contain at least one rigid body |
| `RB.003` | **RigidBodyChecker** | Rigid bodies have to be UsdGeomXformable prims. |
| `RB.007` | **RigidBodyMassChecker** | Rigid bodies _or_ their descendant collision shapes must have a mass specification. |
| `RB.008` | **RigidBodyHasMassAPI** | Rigid bodies _or_ their descendant collision shapes may have detailed mass properties including density, center of mass, and inertia tensor. When authored, these detailed mass properties must be internally consistent (see [Validation](#validation)). |
| `RB.010` | **InvisibleCollisionMeshHasPurposeGuide** | Invisible collision meshes must have their purpose attribute set to ‘guide’ to be properly excluded from rendering. |
| `RB.011` | **NestedRigidBodyMassChecker** | Every rigid body must have a valid (positive) *physics:mass* on itself or on at least one of its child colliders. Nested rigid body subtrees are excluded from the traversal. Negative mass is always a failure. |
| `RB.012` | **NoNestedRigidBodyWithoutJointChecker** | Rigid bodies should not be nested unless they are connected by a joint. |
| `RB.013` | **RigidBodyHasCollider** | Enabled rigid bodies must have collision geometry. |
| `RB.COL.001` | **RigidBodyColliderCapabilityChecker** | Colliding Gprims must apply the Collision API. |
| `RB.COL.002` | **RigidBodyColliderMeshChecker** | **UsdPhysicsMeshCollisionAPI** may only be applied to **UsdGeom.Mesh** prims, and any prim with MeshCollisionAPI must also have **UsdPhysicsCollisionAPI** applied. |
| `RB.COL.003` | **RigidBodyColliderNonUniformScaleChecker** | The Mesh Collision API can only be assigned to Mesh Prims. |
| `RB.COL.004` | **ColliderChecker** | The collision shape scale must be uniform for the following geometries: Sphere, Capsule, Cylinder, Cone & Points. |
| `RB.MB.001` | **MultibodyChecker** | Assets must contain at least two rigid bodies |

## RobotCore

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `RC.001` | **CleanFolder** | Robot asset folders contain only referenced, required files. No stray or unused content. At the main level of a robot asset, only the interface layer is present. All other required content is bundled in subfolders related to its specific usage. |
| `RC.002` | **NoOverrides** | Robot USDs avoid local override layers that mask upstream schemas or physics. |
| `RC.003` | **RobotNaming** | Canonical robot and prim naming conventions for stable references and tools. |
| `RC.004` | **ThumbnailExists** | The robot interface asset file should contain a thumbnail. The thumbnail should be representative of the robot. |
| `RC.005` | **VerifyRobotPhysicsAttributesSourceLayer** | Validates that physics attributes are authored in the physics layer. |
| `RC.006` | **VerifyRobotPhysicsSchemaSourceLayer** | Validates that physics schemas are authored in the physics layer. |
| `RC.007` | **RobotSchema** | Robot USDs declare and use the required schemas and physics attributes. |
| `RC.008` | **RobotType** | Robot assets must declare a valid robot type on the default prim. The *isaac:robotType* attribute must be present, must be one of the schema-defined allowed tokens, and must not be *“Default”*. Allowed values are: “End Effector”, “Manipulator”, “Humanoid”, “Wheeled”, “Holonomic”, “Quadruped”, “Mobile Manipulators”, “Aerial”. |
| `RC.009` | **RootJointPinned** | The root joint (the first target of *isaac:physics:robotJoints*) must be pinned for robot types that require a fixed base (e.g. Manipulator, End Effector) and must not be pinned for other robot types. |

## RobotMaterials

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `RM.001` | **NoNestedMaterialsChecker** | Materials must not contain nested materials to avoid unexpected rendering behavior. |
| `RM.002` | **MaterialsOnTopLevelOnlyChecker** | Materials must only be defined in the top-level Looks prim following USD best practices for material organization. |

## SimReady

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `SR.001` | **SimReadyCapabilityChecker** | The asset stage must contain all required metadata fields |
| `SR.002` | **ThumbnailExists** | The SimReady asset file should contain a thumbnail that is representative of the asset. |

## Units

| Requirement | Rule Name | Description |
| --- | --- | --- |
| `UN.001` | **StageMetadataChecker** | Stage must specify upAxis to define the orientation of the stage |
| `UN.003` | **KilogramsPerUnitChecker** | Stage must specify kilogramsPerUnit to define the mass unit scale, if physics objects are present in the stage. |
| `UN.004` | **UnitsCorrectiveTransformChecker** | Must apply corrective transforms for different units |
| `UN.005` | **TimeCodesPerSecondChecker** | Stage must specify timeCodesPerSecond if time samples are present in the stage. |
| `UN.006` | **UpAxisZChecker** | Stage must specify upAxis = “Z” to define the orientation of the stage |
| `UN.007` | **MetersPerUnit1Checker** | Stage must specify metersPerUnit = 1.0 to define the linear unit scale |

## Asset Validator Window

For direct rule selection, navigate to **Window > Asset Validator**, then select SimReady categories such as `RobotCore`, `PhysicsRigidBodies`, `PhysicsDrivenJoints`, or `RobotMaterials`. You can select individual rules or all rules in a category.

For more information on the Asset Validator window, refer to [Asset Validator](https://docs.omniverse.nvidia.com/kit/docs/asset-validator/latest/index.html).

---

<!-- page: robot_setup/asset_transformer | Asset Transformer -->

# Asset Transformer

Tool Reference

The Asset Transformer is a framework for transforming USD assets in Isaac Sim. It provides utilities for batch transforms, schema routing, mesh deduplication, material optimization, and structural reorganization. The transformer operates through a rule-based pipeline where each rule performs a specific transformation on the USD stage, enabling complex multi-step asset optimization workflows.

The following sections explain the UI and functions behind each part of the Asset Transformer. To see the tool in action with step-by-step walkthroughs, refer to [Asset Transformer Tutorials](Robot_Setup.md).

## Purpose

The Asset Transformer addresses key challenges when preparing assets for simulation:

- **Schema Separation**: Extracting physics, robot, and other API schemas into dedicated layers for modularity.
- **Performance Optimization**: Deduplicating geometries and materials to reduce memory usage and improve rendering performance.
- **Structural Reorganization**: Flattening complex hierarchies, routing variants, and creating standardized asset structures.
- **Composition Setup**: Generating interface layers with proper USD composition arcs (references, payloads, sublayers).

The result is a modular, simulation-ready asset structure that follows the [Isaac Sim Asset Structure](Asset_Structure.md) guidelines.

**Related Documentation**:

- [Asset Transformer Tutorials](Robot_Setup.md) - Step-by-step practical walkthroughs
- [Asset Transformer Rules Reference](Robot_Setup.md) - Complete reference of available transformation rules
- [Asset Transformer API](Robot_Setup.md) - Programmatic usage and custom rule development

## Opening the Asset Transformer

The Asset Transformer UI is accessible from the menu bar: **Tools > Robotics > Asset Transformer**.

## User Interface

The window contains three main sections described below. Each section controls a stage of the transformation workflow: selecting input, configuring actions, and executing the pipeline.

### Input Section

Configure the source asset and output location:

- **Active Stage / Pick File**: Choose between transforming the currently open stage or selecting a file from disk.
- **Output Directory**: Destination folder for the transformed asset package.
- **Load Restructured File**: Automatically open the output file after execution.

### Actions Section

Configure the transformation pipeline:

- **Load Preset**: Load a saved rule profile from a JSON file. Recent presets appear in a quick-access menu.
- **Save Preset**: Save the current configuration as a JSON preset file.
- **Clear All Actions**: Remove all rules from the action list.
- **Profile Settings** (collapsible): Configure profile metadata:
  - **Profile Name**: Display name for the profile
  - **Version**: Version string
  - **Interface Asset**: Output interface asset name
  - **Base Name**: Base stage filename
  - **Flatten Source**: Whether to flatten the source stage before processing
- **Action List**: Ordered list of rules to execute. Each action row shows:
  - Drag handle for reordering
  - Enable/disable checkbox
  - Expansion triangle to reveal configuration
  - Rule name
  - Remove button
- **Add Action**: Add a new rule to the pipeline. Review [Asset Transformer Rules Reference](Robot_Setup.md) for available rules.

When an action is expanded, the following configuration options appear:

- **Rule Type**: Searchable dropdown to select the rule implementation. The dropdown lists each rule by its short class name in the **Rule Name** column and bundles rules by scope in the **Package** column.
- **Destination**: Output path for the rule (relative to package root).
- **Parameters**: Dynamic parameter editors generated from the rule’s configuration parameters.

**Note**

The **Rule Type** dropdown shows the short class name (for example, `SchemaRoutingRule`), while the documentation and saved profiles identify a rule by its *fully qualified type*. The fully qualified type combines the scope shown in the **Package** column with the class name: `isaacsim.asset.transformer.rules.<package>.<module>.<ClassName>`. For example, the **Rule Name** `SchemaRoutingRule` in the **Package** `core` corresponds to `isaacsim.asset.transformer.rules.core.schemas.SchemaRoutingRule`.

Use the filter icon next to the search field to show only rules from selected packages (`core`, `perf`, `structure`, `isaac_sim`). Refer to the [Asset Transformer Rules Reference](Robot_Setup.md) for the fully qualified type of each rule.

### Execute Section

- **Execute Actions**: Run the transformation pipeline. The button is enabled when at least one action is enabled and an output directory is set.

## Transformer Manager Process

The `AssetTransformerManager` coordinates execution of a rule profile over USD stages.

**Process Flow**:

1. **Initialize**: Create an execution report to track results.
2. **Open Source Stage**: Load the input USD stage from the specified path.
3. **Create Base Copy**: Export the source stage to `{package_root}/payloads/{base_name}`. If `flatten_source` is enabled, the stage is flattened first, baking all composition into the exported layer. Otherwise the root layer is exported with its sublayer, reference and payload arcs intact, and those arcs are re-anchored to the source files they name so they keep resolving from the output directory.
4. **Collect External Assets**: Copy external assets (textures, materials) to `{package_root}/source_assets/` and update paths to local references.
5. **Execute Rules**: For each enabled rule in the profile:
   - Instantiate the rule with the working stage
   - Execute `process_rule()`
   - If the rule returns a new stage path, switch to that stage for subsequent rules
   - Collect operation logs and affected stages
6. **Save Working Stage**: Save any unsaved changes to the root layer.
7. **Return Report**: Generate an execution report with per-rule logs and status. Unresolved composition arcs on the output stage are listed in `composition_errors`, so content lost to a broken arc is reported rather than passing silently. Each variant set is re-selected one option at a time while these are collected, which surfaces arcs broken inside an option nobody selected. The search is bounded; `composition_errors_truncated` records whether it ran to completion.

**Note**

The Asset Transformer is meant to be used with atomic assets (assets that are not composed of other assets, or with external references). If the asset is composed of other assets, or has external references, the Asset Transformer will collect the external assets and include them in the output package.

This applies when `flatten_source` is `true`. With the default `flatten_source` of `false`, the output keeps its composition arcs pointing at the original source layers, so it resolves in place but cannot be moved or shipped on its own.

Example:

- Asset is composed of a base asset and a secondary asset (A robot and a Gripper or Sensor).
- The base asset is the atomic asset.
- The Asset Transformer will collect the referenced asset (Gripper or Sensor) and include it in the output package.
- The output package will contain the base asset, and the referenced asset on a single new atomic asset.
- If the secondary asset is loaded from a variant, it will be included in the variant structure of the new atomic asset.

## Rule Profiles

A rule profile defines a complete transformation pipeline. Profiles are stored as JSON files with the following structure:

```json
{
  "profile_name": "My Profile",
  "version": "1.0",
  "rules": [
    {
      "name": "Rule Display Name",
      "type": "fully.qualified.rule.ClassName",
      "destination": "output/path",
      "params": {
        "param_name": "value"
      },
      "enabled": true
    }
  ],
  "interface_asset_name": "asset",
  "output_package_root": "/path/to/output",
  "flatten_source": false,
  "base_name": "base.usd"
}
```

**Profile Fields**:

| Field | Description |
| --- | --- |
| `profile_name` | Display name for the profile (required) |
| `version` | Version string |
| `rules` | Ordered list of rule specifications |
| `interface_asset_name` | Output interface asset identifier |
| `output_package_root` | Default output directory |
| `flatten_source` | Flatten source stage before processing, baking composition into a self-contained layer. When `false` (default) the output keeps its composition arcs and continues to reference the original source layers, so it resolves in place but is not relocatable. |
| `base_name` | Base stage filename |

**Rule Specification Fields**:

| Field | Description |
| --- | --- |
| `name` | Display name for the rule (required) |
| `type` | Fully qualified rule class name (required). Review [Asset Transformer Rules Reference](Robot_Setup.md). |
| `destination` | Output path relative to package root |
| `params` | Dictionary of parameter overrides |
| `enabled` | Whether the rule is active |

### Managing Profiles

**Loading a Profile**:

1. Click the **Load Preset** button in the Actions section.
2. Select a preset from the recent presets menu, or choose **Browse…** to open a file picker.
3. The profile loads and populates the action list.

**Saving a Profile**:

1. Configure the desired rules and parameters.
2. Click the **Save Preset** button.
3. Choose a filename and location in the file picker.
4. The profile is saved as JSON and added to recent presets.

**Editing a Profile**:

1. Expand the **Profile Settings** frame to edit metadata.
2. Expand individual rules to modify their parameters.
3. Drag rules to reorder execution.
4. Use checkboxes to enable or disable rules.
5. Save the modified profile using **Save Preset**.

## Transform Report

The Asset Transformer generates a comprehensive execution report that documents every operation performed during the transformation process. This report is saved as `transform_report.json` in the output package root directory.

### Report Structure

The execution report contains the following information:

**Top-Level Fields**:

| Field | Description |
| --- | --- |
| `profile` | The complete profile configuration used for the transformation |
| `input_stage` | Path to the original input USD stage |
| `package_root` | Output directory where transformed assets are written |
| `started_at` | ISO 8601 timestamp when execution started |
| `finished_at` | ISO 8601 timestamp when execution completed |
| `results` | Array of per-rule execution results |
| `output_stage_path` | Path to the final transformed asset |
| `composition_errors` | Unresolved composition arcs on the output stage. A non-empty list means the output is missing content the source stage composed, even when every rule reports success. Arcs broken inside a variant option that is not currently selected are included, prefixed with the prim path and the selection that exposed them. |
| `composition_errors_truncated` | `true` when the search for the above stopped early, making `composition_errors` a lower bound. An empty `composition_errors` alongside this flag means “not checked”, not “clean” |

**Note**

The search for arcs broken inside unselected variants is bounded and probes each variant set independently rather than trying every combination. Two gaps remain: a variant set that exists only inside an instance prototype, or only inside a non-default option of another set, is not probed. Treat `composition_errors` as a strong signal when non-empty rather than a proof of correctness when empty.

**Per-Rule Results**:

Each rule’s execution result includes:

| Field | Description |
| --- | --- |
| `rule` | The rule specification (name, type, parameters, enabled status) |
| `success` | Boolean indicating whether the rule completed successfully |
| `log` | Array of log entries recorded during rule execution |
| `affected_stages` | List of USD layer identifiers created or modified by the rule |
| `error` | Error message if the rule failed (null on success) |
| `started_at` | Timestamp when the rule started |
| `finished_at` | Timestamp when the rule completed |

**Example Report**

```json
{
  "profile": {
    "profile_name": "Isaac Sim Structure",
    "version": "1.0",
    "rules": ["...truncated..."]
  },
  "input_stage": "/path/to/robot.usd",
  "package_root": "/output/robot_package",
  "started_at": "2024-01-15T10:30:00.000Z",
  "finished_at": "2024-01-15T10:30:45.123Z",
  "output_stage_path": "/output/robot_package/robot.usda",
  "composition_errors": [],
  "composition_errors_truncated": false,
  "results": [
    {
      "rule": {
        "name": "Route Physics Schemas",
        "type": "isaacsim.asset.transformer.rules.core.schemas.SchemaRoutingRule",
        "destination": "payloads/Physics",
        "params": {"schemas": ["Physics*"], "stage_name": "physics.usda"},
        "enabled": true
      },
      "success": true,
      "log": [
        {"message": "SchemaRoutingRule start destination=payloads/Physics/physics.usda"},
        {"message": "Schema patterns: Physics*"},
        {"message": "Using schemas layer: /output/robot_package/payloads/Physics/physics.usda"},
        {"message": "Moved 3 schema(s) from /World/Robot: PhysicsArticulationRootAPI, PhysicsRigidBodyAPI, PhysicsMassAPI"},
        {"message": "Processed 15 prim(s), moved 42 schema instance(s)"},
        {"message": "SchemaRoutingRule completed"}
      ],
      "affected_stages": ["payloads/Physics/physics.usda"],
      "error": null,
      "started_at": "2024-01-15T10:30:05.000Z",
      "finished_at": "2024-01-15T10:30:08.500Z"
    }
  ]
}
```

### Using the Report

The transform report serves multiple purposes:

- **Debugging**: Identify the rule that failed and why it failed by examining log entries and error messages
- **Auditing**: Review exactly what transformations were applied to an asset
- **Verification**: Confirm that expected schemas, properties, or prims were routed to the correct layers
- **Automation**: Parse the report programmatically to validate the transformation results in CI/CD pipelines

For programmatic access to reports, refer to the [Asset Transformer API](Robot_Setup.md).

## Isaac Sim Asset Structure Profile

Isaac Sim includes a default profile called **Isaac Sim Structure** that transforms assets into the recommended [Isaac Sim Asset Structure](Asset_Structure.md). This profile is automatically available in the recent presets menu.

The profile executes the following transformation pipeline:

1. **Route Variants**: Extract variant sets to separate files, excluding `none`, `default`, and `physx` variants.
2. **Flatten Base**: Create a flattened base stage with specific variant selections (for example, Physics: PhysX).
3. **Route Isaac Robot Schemas**: Move Isaac robot schemas (`IsaacRobotAPI`, `IsaacLinkAPI`, `IsaacJointAPI`) to `robot.usda`.
4. **Route Isaac Robot Properties**: Move Isaac robot properties to `robot.usda`.
5. **Route Geometries**: Deduplicate geometries and create instanceable references in `geometries.usd` and `instances.usda`.
6. **Fix Physics Joint Poses**: Correct physics joint local poses (`localPos0/1`, `localRot0/1`) that may have been invalidated by the geometry routing step combining parent/child transforms.
7. **Route Materials**: Deduplicate visual materials, download textures, and create `materials.usda`. Physics materials (those with `PhysicsMaterialAPI`) are left in the base layer.
8. **Route PhysX Schemas**: Move PhysX schemas to `Physics/physx.usda`.
9. **Route MuJoCo Schemas/Prims/Properties**: Move MuJoCo-related opinions to `Physics/mujoco.usda`.
10. **Route Physics Schemas/Prims**: Move general physics schemas and prims to `Physics/physics.usda`.
11. **Make Robot Schema**: Apply Isaac Sim robot schema and populate robot relationships.
12. **Make API Schemas Non-Explicit**: Convert explicit apiSchemas lists to prepended list ops.
13. **Generate Interface**: Create the final interface layer with:
    - Reference to the base layer
    - Variant sets generated from folder structure
    - Sublayer connections for physics engines (PhysX, MuJoCo)
    - Default variant selections
    - Recovery of extraneous root-level prims (e.g. `Render`, camera definitions) from the base layer into the interface layer so they remain reachable in the composed stage

**Output Structure**:

The resulting output follows the modular asset structure documented in [Asset Structure](Asset_Structure.md), with:

- Base geometry and hierarchy in `payloads/base.usd`
- Robot schema in `payloads/robot.usda`
- Deduplicated geometries in `payloads/geometries.usd`
- Materials and textures in `payloads/materials.usda` and `payloads/Textures/`
- Physics layers in `payloads/Physics/`
- Variant options in individual files
- Final composed asset in the interface layer

## Tutorials

[Asset Transformer Tutorials](Robot_Setup.md)

---

<!-- page: robot_setup/asset_transformer_api | Asset Transformer API -->

# Asset Transformer API

Tool Reference

This page covers programmatic usage of the Asset Transformer, including API classes, custom rule development, and integration patterns.

For UI-based usage, refer to [Asset Transformer](Robot_Setup.md). For available rules, review [Asset Transformer Rules Reference](Robot_Setup.md).

## Edit and save an open USD asset

The `isaacsim.asset.transformer.authoring` package inspects and edits an explicit `pxr.Usd.Stage` and plans which authored fields to save. These APIs work without Kit or a running Isaac Sim application. They complement `AssetTransformerManager.run()`, which executes a complete transformation profile. Planning a targeted save uses the profile’s routing rules without executing its batch conversion pipeline.

For the interactive workflow, see [Saving Layered Assets](Robot_Setup.md).

| Method and inputs | Result and behavior |
| --- | --- |
| `inspect_prim(stage, prim_path)` and `inspect_property(stage, prim_path, property_name)` | Immutable inspection records for the composed prim, its properties, and their authored layer opinions. Display text is not lossless value serialization. |
| `discover_destination_sites(stage, prim_path)` | Destination records with mapped spec paths and availability states. Declared layers can appear even when their variant is inactive. |
| `plan_property_edit(stage, prim_path, property_name, layer_identifier, text)` and `commit_property_edit(stage, plan)` | A validated typed edit plan, then an undo record for the in-memory change. Use `read_property_edit_value` to obtain editable text for the exact local opinion. |
| `plan_clear_property_opinion(stage, prim_path, property_name, layer_identifier)` and `commit_clear_property_opinion(stage, plan)` | Remove one exact local attribute or relationship spec with an undo record. This does not remove a definition from other contributing layers. |
| `plan_opinion_transfer(stage, composed_prim_path, property_name, source_layer_identifier, destination_layer_identifier, mode="move", overwrite_existing=False)` and `commit_opinion_transfer(stage, plan)` | Preview mapped paths and conflicts, then move or copy the authored spec with a `TransferUndo` result. Set `mode="copy"` to retain the source. Replacing an existing destination requires explicit `overwrite_existing=True`. |
| `VariantPreview(stage, prim_path, variant_set_name="Physics")` | Temporarily select a variant in the session layer and restore its previous opinion when the preview exits. `persist_variant_selection` authors an explicit selection in a specified mapped layer and returns `EditUndo`. |
| `plan_feature_layer(stage, composed_prim_path, package_layer_identifier, feature_path, variant_name)` and `commit_feature_layer(stage, plan)` | Preview and create a feature file plus its package payload variant. Return `FeatureLayerResult`. Temporary support layers are excluded from saved composition arcs. |
| `AuthoringBaseline.capture(stage, storage=None)` | Persisted before-images used to identify pending edits. Capture before making the edits in an automated workflow. `capture_live` instead prepares a review from loaded layers without reading files; already dirty edit-layer opinions can be offered for transfer, and commit obtains persisted images for the selected files. |
| `collect_authored_deltas(stage, baseline)` | A tuple of authored changes with IDs, operation classifications, and unsupported reasons. `collect_authored_deltas_iter` yields batches for responsive callers. |
| `plan_targeted_save(stage, baseline, deltas, profile)` | A tuple of `SavePlan` records. Review `status`, `reason`, `target_layer_identifier`, and `target_spec_path`. `iter_targeted_save_plans` yields the same plans incrementally. |
| `preview_targeted_save_plan(stage, baseline, plan, selected_plans=None, overrides=None)` | A read-only `SaveFieldPreview` containing baseline, current, and proposed source/destination text. It does not write files or replace final validation. |
| `validate_targeted_save(stage, baseline, plans, selected_ids, overrides=None, can_save=None, storage=None)` | A `ValidatedSave` containing the selected output images. `selected_ids` contains exact delta IDs; `overrides` maps selected IDs to layer identifiers. `can_save` supplies an optional layer permission policy. |
| `commit_targeted_save(stage, validated, storage=None)` | A `SaveResult` with `persisted` and `failed` layer identifiers, an optional `recovery` token, and a successful `checkpoint`. Persist destinations before cleaning up masking source opinions. |
| `retry_targeted_save(recovery, storage=None)` | A new `SaveResult` after checking the previously written images. Retain the same storage backend throughout capture, validation, commit, and retry. |
| `advance_baseline_for_persisted_layers(stage, baseline, identifiers)` | An updated baseline for exactly the layers saved by an external persistence action, retaining unrelated pending edits. |

The optional arguments shown after required inputs are keyword arguments. `SaveConflictError` rejects stale content, changed composition or destinations, invalid selections, and permission failures during save validation or commit. Reinspect and rebuild the review after a conflict. Value parsing raises `ValueEditError`; edit and transfer operations raise `EditConflictError` when their reviewed assumptions no longer hold. A partial save can return `failed` or `recovery` without raising, so always inspect the result.

### Save one mass edit from Python

This example routes a Franka mass edit from the main asset into its shared physics layer.

Install the Asset Transformer library and its USD dependencies. Run the example against a writable copy of the complete catalog FrankaPanda Multiphysics package. Pass your copied `franka.usda` and a JSON routing profile, such as the supplied `isaacsim_structure.json`, to `save_franka_mass`. Keep the asset’s **physx** physics variant selected. The function saves only the selected mass change.

```python
def save_franka_mass(asset_path: str, profile_path: str):
    """Save one mass edit in a writable Franka Multiphysics package copy.

    Args:
        asset_path: Copied Franka interface file with the physx variant selected.
        profile_path: JSON routing profile used to choose the physics destination.

    Returns:
        Save result with a checkpoint or recovery token.

    Raises:
        ValueError: The asset cannot be opened.
        RuntimeError: The mass edit has no unique ready save plan.
    """
    from pathlib import Path

    from isaacsim.asset.transformer.authoring import (
        AuthoringBaseline,
        collect_authored_deltas,
        commit_targeted_save,
        plan_targeted_save,
        validate_targeted_save,
    )
    from isaacsim.asset.transformer.models import RuleProfile
    from pxr import Sdf, Usd

    stage = Usd.Stage.Open(str(asset_path))
    if stage is None:
        raise ValueError("Cannot open the copied asset")
    baseline = AuthoringBaseline.capture(stage)
    profile = RuleProfile.from_json(Path(profile_path).read_text(encoding="utf-8"))
    prim_path = "/panda/panda_link1"
    stage.SetEditTarget(stage.GetRootLayer())
    stage.GetPrimAtPath(prim_path).GetAttribute("physics:mass").Set(2.5)

    plans = plan_targeted_save(stage, baseline, collect_authored_deltas(stage, baseline), profile)
    selected = [p for p in plans if p.composed_prim_path == prim_path and p.property_name == "physics:mass"]
    if len(selected) != 1 or selected[0].status != "ready":
        raise RuntimeError("Mass edit needs review; inspect the plans and their reasons")
    plan = selected[0]
    validated = validate_targeted_save(stage, baseline, plans, [plan.delta.id])
    result = commit_targeted_save(stage, validated)
    if result.failed or result.recovery is not None:
        return result  # Retain recovery and call retry_targeted_save after resolving the failure.

    saved = Sdf.Layer.OpenAsAnonymous(plan.target_layer_identifier)
    assert saved.GetAttributeAtPath(plan.target_spec_path).default == 2.5
    assert not stage.GetRootLayer().GetAttributeAtPath(prim_path + ".physics:mass")
    return result  # Use result.checkpoint as the next baseline.
```

For example, call `save_franka_mass("franka/franka.usda", "isaacsim_structure.json")` from the directory containing your copied package and routing profile. The final assertions read the saved destination as a fresh layer, check that its mass is `2.5`, and check that the main asset no longer authors that mass.

Call planning and commit outside an open `Sdf.ChangeBlock` so USD notices can complete before persistence. The default backend supports local files. Supply a `PersistenceBackend` implementing `read_bytes`, `can_write`, and `replace_if_revision` for another storage system. Multi-file saves are not atomic; keep recovery state until the result confirms completion.

## Rule Interface

All transformation rules implement the `RuleInterface` abstract base class. This interface defines the contract for rule implementations:

```python
from abc import ABC, abstractmethod
from typing import Any

from pxr import Usd

class RuleInterface(ABC):
    def __init__(
        self,
        source_stage: Usd.Stage,
        package_root: str,
        destination_path: str,
        args: dict[str, Any],
    ) -> None: ...

    @abstractmethod
    def process_rule(self) -> str | None:
        """Execute the rule logic. Return a stage path to switch stages, or None."""
        ...

    @abstractmethod
    def get_configuration_parameters(self) -> list:
        """Return the configuration parameters for this rule."""
        ...

    def log_operation(self, message: str) -> None:
        """Append a message to the operation log."""
        ...

    def add_affected_stage(self, stage_identifier: str) -> None:
        """Record an identifier for a stage affected by this rule."""
        ...
```

**Key Methods**:

| Method | Description |
| --- | --- |
| `process_rule()` | Execute the rule logic. Return `None` to continue with the current working stage, or return a file path to switch the working stage for subsequent rules. |
| `get_configuration_parameters()` | Return a list of `RuleConfigurationParam` objects describing the rule’s configurable parameters. |
| `log_operation()` | Record human-readable log messages for the execution report. |
| `add_affected_stage()` | Record identifiers for stages or layers modified by the rule. |

### Rule Logging

Every rule implementation must provide adequate logging through the `log_operation()` method. This creates a detailed audit trail of transformations:

```python
def process_rule(self) -> str | None:
    self.log_operation("SchemaRoutingRule start destination=payloads/physics.usda")
    self.log_operation("Schema patterns: Physics*, Physx*")

    # ... processing ...

    self.log_operation("Moved 5 schema(s) from /World/Robot: PhysicsRigidBodyAPI, PhysicsMassAPI, ...")
    self.log_operation("Processed 12 prim(s), moved 24 schema instance(s)")
    self.log_operation("SchemaRoutingRule completed")
```

**Logging Best Practices**:

- Log the rule start with key configuration parameters
- Log pattern matches and filter criteria
- Log each significant operation (schema moves, property copies, prim transfers)
- Log summary statistics (counts of processed items)
- Log affected stages using `add_affected_stage()`
- Log completion status

## Rule Registration

The `RuleRegistry` is a singleton class that maintains a mapping of rule type names to their implementation classes. When the `AssetTransformerManager` executes a profile, it looks up each rule’s `type` string in the registry to find the corresponding implementation class.

The `RuleRegistry` uses a singleton pattern, meaning there is only one global instance shared across all code. This allows rules registered by any extension or module to be available to all transformation profiles.

**Registry Methods**:

| Method | Description |
| --- | --- |
| `register(rule_cls)` | Register a rule class. The key is computed as `{module}.{qualname}`. Raises `TypeError` if the class does not inherit from `RuleInterface`. |
| `get(rule_type)` | Look up a rule class by its fully qualified type name. Returns `None` if not found. |
| `list_rules()` | Return a dictionary mapping all registered type names to their implementation classes. |
| `list_rule_types()` | Return a sorted list of all registered rule type names. |
| `clear()` | Remove all registered rules. Primarily used for testing. |

## Creating Custom Rules

To create a custom transformation rule, implement the `RuleInterface` abstract base class and register it with the `RuleRegistry`.

**Complete Custom Rule Example**

```python
from isaacsim.asset.transformer import RuleConfigurationParam, RuleInterface, RuleRegistry
from pxr import Usd

class MyCustomRule(RuleInterface):
    """A custom transformation rule."""

    def get_configuration_parameters(self) -> list:
        return [
            RuleConfigurationParam(
                name="my_param",
                display_name="My Parameter",
                param_type=str,
                description="Description of the parameter",
                default_value="default_value",
            ),
            RuleConfigurationParam(
                name="scope",
                display_name="Scope",
                param_type=str,
                description="Root prim path to process",
                default_value="/",
            ),
        ]

    def process_rule(self) -> str | None:
        params = self.args.get("params", {}) or {}
        my_param = params.get("my_param", "default_value")
        scope = params.get("scope", "/")

        self.log_operation(f"MyCustomRule start my_param={my_param} scope={scope}")
        stage = self.source_stage

        scope_prim = stage.GetPrimAtPath(scope)
        if not scope_prim.IsValid():
            self.log_operation(f"Scope prim not found: {scope}")
            return None

        processed_count = 0
        for prim in Usd.PrimRange(scope_prim):
            processed_count += 1

        self.log_operation(f"Processed {processed_count} prim(s)")
        self.log_operation("MyCustomRule completed")
        self.add_affected_stage("my_output.usda")

        return None

registry = RuleRegistry()
registry.register(MyCustomRule)
```

**Referencing a Custom Rule in a Profile**:

The rule is registered using its fully qualified class name (`{module}.{class_name}`), which becomes the `type` string in rule specifications:

```python
from isaacsim.asset.transformer import RuleSpec

# type = fully qualified class name used when registering the rule
rule_spec = RuleSpec(
    name="My Custom Transformation",
    type="my_extension.rules.MyCustomRule",
    destination="payloads",
    params={"my_param": "custom_value", "scope": "/World/Robot"},
    enabled=True,
)
```

### Extension-Based Registration

For Isaac Sim extensions, register rules when the extension loads:

```python
import omni.ext
from isaacsim.asset.transformer import RuleRegistry

from .rules import AnotherRule, MyCustomRule

class MyExtension(omni.ext.IExt):
    def on_startup(self, ext_id):
        registry = RuleRegistry()
        registry.register(MyCustomRule)
        registry.register(AnotherRule)

    def on_shutdown(self):
        pass
```

## Programmatic API Usage

The Asset Transformer can be invoked programmatically using the Python API. This enables integration into automated pipelines, batch processing, and custom tooling.

### Basic Usage

```python
from isaacsim.asset.transformer import (
    AssetTransformerManager,
    RuleProfile,
    RuleSpec,
)

# input_stage = "/path/to/robot.usd"
# package_root = "/output/robot_package"

profile = RuleProfile(
    profile_name="My Transform Profile",
    version="1.0",
    rules=[
        RuleSpec(
            name="Route Physics Schemas",
            type="isaacsim.asset.transformer.rules.core.schemas.SchemaRoutingRule",
            destination="payloads/Physics",
            params={
                "schemas": ["Physics*", "Physx*"],
                "stage_name": "physics.usda",
            },
            enabled=True,
        ),
        RuleSpec(
            name="Route Materials",
            type="isaacsim.asset.transformer.rules.perf.materials.MaterialsRoutingRule",
            destination="payloads",
            params={
                "materials_layer": "materials.usda",
                "deduplicate": True,
            },
            enabled=True,
        ),
    ],
)

manager = AssetTransformerManager()
report = manager.run(
    input_stage=input_stage,
    profile=profile,
    package_root=package_root,
)

print(f"Transform completed: {report.output_stage_path}")
for result in report.results:
    status = "SUCCESS" if result.success else "FAILED"
    print(f"  {result.rule.name}: {status}")
    if result.error:
        print(f"    Error: {result.error}")
```

### Loading a Profile from JSON

```python
import json

from isaacsim.asset.transformer import AssetTransformerManager, RuleProfile

# profile_path = "/path/to/profile.json"
# input_stage = "/path/to/robot.usd"
# package_root = "/output/robot_package"

with open(profile_path, "r") as f:
    profile_data = json.load(f)

profile = RuleProfile.from_dict(profile_data)

manager = AssetTransformerManager()
report = manager.run(
    input_stage=input_stage,
    profile=profile,
    package_root=package_root,
)
```

### Saving the Execution Report

```python
import json

# report = manager.run(input_stage, profile, package_root)

report_path = f"{report.package_root}/transform_report.json"
with open(report_path, "w") as f:
    json.dump(report.to_dict(), f, indent=2)
```

### Accessing Rule Logs

```python
# report = manager.run(input_stage, profile, package_root)

# Iterate through rule results
for result in report.results:
    print(f"\n=== {result.rule.name} ===")
    print(f"Type: {result.rule.type}")
    print(f"Success: {result.success}")
    print(f"Duration: {result.started_at} to {result.finished_at}")
    print(f"Affected stages: {result.affected_stages}")

    print("Log:")
    for entry in result.log:
        print(f"  {entry['message']}")
```

### Querying Registered Rules

```python
from isaacsim.asset.transformer import RuleRegistry

registry = RuleRegistry()
rule_types = registry.list_rule_types()
for rule_type in rule_types:
    print(rule_type)

rule_cls = registry.get("isaacsim.asset.transformer.rules.core.schemas.SchemaRoutingRule")
if rule_cls:
    temp_rule = rule_cls.__new__(rule_cls)
    temp_rule._log = []
    params = temp_rule.get_configuration_parameters()
    for param in params:
        print(f"  {param.name}: {param.param_type.__name__} = {param.default_value}")
```

## API Classes Reference

| Class | Description |
| --- | --- |
| `AssetTransformerManager` | Coordinates execution of rule profiles over USD stages. Call `run()` to execute a transformation. |
| `RuleProfile` | Defines a complete transformation pipeline with profile metadata and ordered rule specifications. |
| `RuleSpec` | Specification for a single rule including name, type, destination, parameters, and enabled state. |
| `ExecutionReport` | Contains the results of a transformation run including per-rule logs, timestamps, and the output stage path. |
| `RuleExecutionResult` | Result of executing a single rule including success status, log entries, affected stages, and error information. |
| `RuleRegistry` | Singleton registry mapping rule type names to implementation classes. Rules are registered automatically when their extensions load. |
| `RuleInterface` | Abstract base class for all transformation rules. Implement this to create custom rules. |
| `RuleConfigurationParam` | Describes a configurable parameter for a rule, including name, type, default value, and description. |

## Error Handling

```python
from isaacsim.asset.transformer import AssetTransformerManager, RuleProfile

# input_stage, profile, package_root from your context

manager = AssetTransformerManager()

try:
    report = manager.run(input_stage, profile, package_root)
except RuntimeError as e:
    print(f"Transformation failed to start: {e}")
    raise

for result in report.results:
    if not result.success:
        print(f"Rule '{result.rule.name}' failed: {result.error}")
```

**Common Errors**:

| Error | Cause |
| --- | --- |
| `RuntimeError: Failed to open source stage` | The input USD file does not exist or is corrupted |
| `RuntimeError: Failed to export base stage` | Cannot write to the output directory (permissions, disk full) |
| `TypeError: rule_cls must subclass RuleInterface` | Attempting to register a class that does not inherit from `RuleInterface` |
| Rule `error` field populated | Exception raised during `process_rule()` execution |

---

<!-- page: robot_setup/asset_transformer_rules | Asset Transformer Rules Reference -->

# Asset Transformer Rules Reference

Tool Reference

This page provides a reference of all available transformation rules for the Asset Transformer.

For general usage, refer to [Asset Transformer](Robot_Setup.md). For API and custom rule development, refer to [Asset Transformer API](Robot_Setup.md).

## Rules Overview

Rules are organized into four packages based on their function:

| Package | Rules | Purpose |
| --- | --- | --- |
| **Core Routing** | SchemaRoutingRule, PropertyRoutingRule, PrimRoutingRule, RemoveSchemaRule | Route USD opinions to dedicated layers |
| **Performance** | MaterialsRoutingRule, GeometriesRoutingRule | Optimize assets through deduplication and instancing |
| **Structure** | FlattenRule, VariantRoutingRule, InterfaceConnectionRule | Reorganize USD composition structure |
| **Isaac Sim** | RobotSchemaRule, MakeListsNonExplicitRule, PhysicsJointPoseFixRule, MergeMeshRule, MjcToPhysxConversionRule, UrdfToMjcPhysxConversionRule, PhysxToMjcConversionRule | Apply Isaac Sim-specific transformations |

**Note**

In the Asset Transformer UI, the **Rule Type** dropdown lists each rule by its short class name (for example, `SchemaRoutingRule`) and bundles rules by scope in the **Package** column. The scope token shown there maps to the categories on this page as follows: **Core Routing** to `core`, **Performance** to `perf`, **Structure** to `structure`, and **Isaac Sim** to `isaac_sim`. The **Fully Qualified Type** listed for each rule below is the value stored in profile JSON and passed to the API; the UI composes it from the selected scope and class name.

## Available Rules

Select a category tab to view available rules. Expand each rule for detailed parameters and execution logic.

**Core Routing**

These rules route USD opinions (schemas, properties, prims) from source layers to dedicated destination layers. The routing process preserves composition semantics by creating override opinions in the destination layer while removing the original opinions from source layers.

**SchemaRoutingRule**

Routes applied API schemas and their associated properties to a separate layer. This enables modular organization where physics schemas, robot schemas, or other API schemas can be selectively loaded.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.core.schemas.SchemaRoutingRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `schemas` | list | List of API schema patterns to route. Supports wildcards (for example, `Physics*` matches `PhysicsRigidBodyAPI`, `PhysicsMassAPI`) |
| `ignore_schemas` | list | Schema patterns to exclude from routing. Overrides positive matches from `schemas`. |
| `stage_name` | str | Output USD filename (default: `schemas.usda`) |
| `prim_names` | list | Wildcard patterns to filter which prim names to process (default: `["*"]` matches all) |
| `ignore_prim_names` | list | Prim name patterns to exclude from processing |

**Execution Logic**:

1. **Schema Discovery**: Traverses all prims in the stage and collects applied API schemas matching the specified patterns.
2. **Property Namespace Resolution**: For each matched schema, determines the property namespace prefix (for example, `PhysicsRigidBodyAPI` uses `physics:` namespace, `PhysicsDriveAPI:angular` uses `drive:angular:`).
3. **Schema Transfer**: Uses USD’s `TokenListOp` to remove the schema token from the source layer’s `apiSchemas` metadata and prepend it to the destination layer.
4. **Property Transfer**: Copies all properties belonging to the schema namespace from the source layer to the destination layer using `Sdf.CopySpec`, then removes them from the source.
5. **Layer Management**: Sets the destination layer’s default prim to match the source and saves both layers.

**PropertyRoutingRule**

Routes properties matching name patterns to a separate layer. This allows organizing specific property namespaces (for example, physics properties, custom attributes) into modular layers.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.core.properties.PropertyRoutingRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `properties` | list | Regular expression patterns to match property names (for example, `physics:.*` matches all physics namespace properties) |
| `ignore_properties` | list | Regex patterns to exclude from routing |
| `stage_name` | str | Output USD filename (default: `properties.usda`) |
| `scope` | str | Root prim path to limit the search scope (default: `/` searches entire stage) |
| `prim_names` | list | Wildcard patterns to filter which prim names to process |
| `ignore_prim_names` | list | Prim name patterns to exclude |

**Execution Logic**:

1. **Pattern Compilation**: Compiles the provided regex patterns for efficient matching.
2. **Property Discovery**: Iterates through all attributes and relationships on prims within the scope, checking names against the compiled patterns.
3. **Property Copy**: For each matching property, copies the spec from the strongest opinion in the prim stack to the destination layer using `Sdf.CopySpec`.
4. **Source Removal**: Removes the property spec from all source layers in the prim stack (except the destination layer) to prevent duplicate opinions.
5. **Layer Finalization**: Exports the destination layer and saves all modified source layers.

**PrimRoutingRule**

Routes entire prims matching type patterns to a separate layer. This enables organizing physics prims, render prims, or other typed prims into modular layers.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.core.prims.PrimRoutingRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `prim_types` | list | Prim type patterns to route. Supports wildcards (for example, `Physics*` matches `PhysicsJoint`, `PhysicsScene`) |
| `ignore_prim_types` | list | Prim type patterns to exclude from routing |
| `stage_name` | str | Output USD filename (default: `prims.usda`) |
| `scope` | str | Root prim path to limit the search scope (default: `/`) |
| `prim_names` | list | Wildcard patterns to filter which prim names to process |
| `ignore_prim_names` | list | Prim name patterns to exclude |

**Execution Logic**:

1. **Type Matching**: Collects all prims within the scope whose type name matches the specified patterns using `fnmatch`.
2. **Composed Copy**: Copies the complete composed prim definition (including all properties, metadata, and applied schemas) to the destination layer.
3. **Complete Removal**: Removes the prim spec from all source layers, including explicitly deleting all property specs (to handle override properties authored by other rules like `SchemaRoutingRule`), clearing `apiSchemas` metadata, and deleting the prim spec from parent namespaces.
4. **Layer Management**: Exports the destination layer and saves modified source layers.

**RemoveSchemaRule**

Removes specific applied API schemas (and optionally their associated properties) from a target layer. Useful for stripping simulator-specific schemas when preparing an asset for a different physics backend.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.core.remove_schema.RemoveSchemaRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `stage_name` | str | Target USD filename to edit (for example, `mujoco.usda`) |
| `schema_patterns` | list | Wildcard patterns matching API schema names to remove (for example, `PhysicsDriveAPI.*`) |
| `prim_path_patterns` | list | Regex patterns limiting which prim paths are affected (default: `[".*"]`) |
| `clear_properties` | bool | Also remove properties belonging to the matched schema namespaces (default: `False`) |

**Execution Logic**:

1. **Pattern Matching**: Iterates over all prims in the target layer, matching applied API schemas against the specified wildcard patterns.
2. **Schema Removal**: Removes matching schema tokens from each prim’s `apiSchemas` metadata using `TokenListOp` manipulation.
3. **Property Cleanup**: If `clear_properties` is enabled, removes all properties in the matched schema namespace from the prim spec.
4. **Layer Save**: Saves the modified layer.

**Performance**

These rules optimize assets for better simulation and rendering performance through deduplication and instancing.

**MaterialsRoutingRule**

Routes material prims to a shared layer with global deduplication, creates instanceable references at original locations, and transfers texture/MDL assets to a designated folder.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.perf.materials.MaterialsRoutingRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `scope` | str | Root prim path to limit material search (default: `/`) |
| `materials_layer` | str | Output USD filename for the materials layer (default: `materials.usda`) |
| `textures_folder` | str | Folder name for texture assets relative to destination (default: `Textures`) |
| `deduplicate` | bool | Enable material deduplication based on content hash (default: `True`) |
| `download_textures` | bool | Download remote textures (for example, from Nucleus) to local folder (default: `False`) |

**Execution Logic**:

1. **Material Discovery**: Finds all material prims (`UsdShade.Material`) within the scope, tracking which layer defines each material. Materials with `PhysicsMaterialAPI` applied are skipped — these physics-specific materials remain in the base layer at their original paths so that `material:binding:physics` relationships continue to resolve.
2. **Asset Collection**: Resolves all texture and MDL file paths referenced by materials, handling both local and remote (Nucleus) assets. Parses MDL files to discover embedded texture references. UDIM templates (`<UDIM>`, including the URL-encoded `%3CUDIM%3E` form) are collected as a single family rather than a non-existent single file.
3. **Content Hashing**: Computes SHA-256 hashes of each material’s content (type, attributes, connections, relationships) using resolved asset paths for consistent deduplication.
4. **Asset Transfer**: Copies all unique assets to the textures folder with global deduplication. Handles filename collisions by appending numeric suffixes. Updates MDL files to point to transferred textures. UDIM families are expanded to their concrete tiles (enumerated from the source folder), each tile is transferred, and the material reference is rewritten to a relative `<UDIM>` template so the resolver re-expands it against the transferred tiles.
5. **Material Layer Creation**: Creates a `/Materials` scope in the materials layer. For each unique material (by hash), copies the material definition with updated asset paths.
6. **Instanceable References**: Updates each original material location with an instanceable reference to the deduplicated material in the materials layer.
7. **Binding Update**: Ensures `MaterialBindingAPI` is applied to all prims with material bindings.
8. **Cleanup**: Removes instanceable references for materials that are not bound to any surface.

**GeometriesRoutingRule**

Routes geometry prims to a shared layer with deduplication and creates a separate instances layer for per-instance overrides. Operates on a fully flattened stage (references and instances already resolved).

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.perf.geometries.GeometriesRoutingRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `scope` | str | Root prim path to limit geometry search (default: `/`) |
| `geometries_layer` | str | Output USD filename for base geometry definitions (default: `geometries.usd`) |
| `instance_layer` | str | Output USD filename for instance-specific overrides (default: `instances.usda`) |
| `deduplicate` | bool | Reuse identical geometry definitions (default: `True`) |
| `save_base_as_usda` | bool | Save the base stage as USD ASCII format (default: `True`) |
| `verbose` | bool | Log detailed transform decomposition information (default: `False`) |

**Execution Logic**:

1. **Geometry Discovery**: Identifies all geometry prims (Mesh, Gprim types) within the scope.
2. **Content Hashing**: Computes geometry hashes based on mesh data (points, face counts, indices), transforms, and intrinsic properties (type-specific attributes like `subdivisionScheme`, `orientation`).
3. **Intrinsic vs Instance Properties**: Separates intrinsic geometry properties (mesh data, UVs, normals, tangents) from instance-specific properties (visual material bindings, applied schemas like CollisionAPI, custom attributes). Physics-purpose material bindings (`material:binding:physics`) are preserved as-is in the instance delta, pointing to their original target paths in the base layer rather than being rerouted through `VisualMaterials`.
4. **Geometry Layer Creation**: Creates geometry definitions under `/Geometries/{name}/{name}` in the geometries layer. Identical geometries share the same definition.
5. **Instance Layer Creation**: Creates instance entries capturing per-instance deltas: material bindings, applied API schemas, transform overrides, and custom properties.
6. **Base Stage Update**: Updates the base stage to reference the geometry definitions, replacing original geometry prims with instanceable references.
7. **Delta Coalescing**: Groups instances with identical deltas to reduce redundancy in the instances layer.

**Structure**

These rules reorganize USD composition structure for modular asset organization.

**FlattenRule**

Flattens the original input stage into a single layer with optional variant selection. This creates a neutral base representation suitable for subsequent transformation rules.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.structure.flatten.FlattenRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `output_path` | str | Relative output path within the destination (default: `base.usda`) |
| `clear_variants` | bool | Clear all variant selections before flattening to produce a neutral base (default: `True`) |
| `selected_variants` | dict | Dictionary mapping variant set names to variant selections. Only applies to variant sets on the default prim. Example: `{"Physics": "PhysX", "Gripper": "None"}` |
| `case_insensitive` | bool | Match variant names case-insensitively when applying selections (default: `True`) |

**Execution Logic**:

1. **Original Stage Access**: Opens the original input stage (before any processing) to preserve relative asset paths that would be broken after initial manager processing.
2. **Variant Selection Application**: If `selected_variants` is specified, applies the variant selections to the default prim’s variant sets. Case-insensitive matching finds variants like `physx` when `PhysX` is requested.
3. **Variant Clearing**: If `clear_variants` is enabled, iterates through all prims and clears their `variantSelections` metadata to ensure a neutral base.
4. **Stage Flattening**: Uses `Usd.Stage.Flatten()` to compose all layers, references, and payloads into a single layer.
5. **Export**: Exports the flattened layer to the destination path. Handles USD layer caching by transferring content to cached layers when necessary.
6. **Stage Switch**: Returns the output path so the manager switches subsequent rules to operate on the flattened stage.

**VariantRoutingRule**

Routes variant set contents to separate layer files. Each variant is extracted into an individual USDA file organized by variant set folder. Handles composition arcs within variants by copying source assets and remapping dependencies.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.structure.variants.VariantRoutingRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `variant_sets` | list | Optional list of variant set names to process. If empty, all variant sets on the default prim are processed. |
| `case_insensitive` | bool | Convert variant option names to lowercase for output filenames and references (default: `True`) |
| `collect_dependencies` | bool | Collect external dependencies (referenced assets, textures) into a `dependencies` folder (default: `True`) |
| `excluded_variants` | list | Variant names to exclude from full processing. Excluded variants get empty USDA files created but contents are not processed. Useful for variants like `none`, `default`. |

**Execution Logic**:

1. **Variant Set Analysis**: Examines the default prim’s variant sets and builds a map of variant assets (payloads/references within each variant) to variant names.
2. **Variant File Mapping**: Creates a mapping from original variant asset paths to new output file paths (`{VariantSetName}/{variant_name}.usda`).
3. **Dependency Collection**: Uses `UsdUtils.ComputeAllDependencies` to discover all assets referenced by each variant’s source (sublayers, references, payloads, textures). Copies dependencies to a `dependencies` folder.
4. **Asset Copy with Remapping**: For variants with payloads/references, copies the source asset to the variant output file. Uses `UsdUtils.ModifyAssetPaths` to remap all internal paths to point to new variant files or collected dependencies.
5. **Delta Application**: Applies any direct overrides from the variant spec (attributes, relationships, child prims, composition arcs) as the strongest opinion on top of the copied content.
6. **Inter-Variant Remapping**: Updates references between variants to point to the new variant files. Remaps paths in collected dependencies to ensure consistency.
7. **Excluded Variant Handling**: Creates empty USDA files with just the default prim for excluded variants.

**InterfaceConnectionRule**

Generates the final interface layer with composition arcs to organize USD assets. Creates the top-level asset file that references/payloads the base asset and optionally generates variant sets from folder structure.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.structure.interface.InterfaceConnectionRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `base_layer` | str | Relative path to the base USD layer to connect (default: `payloads/base.usda`) |
| `base_connection_type` | str | How to connect the base layer: `Reference` (default), `Payload`, or `Sublayer` |
| `generate_folder_variants` | bool | Generate variant sets from payloads folder structure (default: `False`). Each subfolder becomes a variant set, each USD file becomes a variant option. |
| `payloads_folder` | str | Folder to scan for variant set organization (default: `payloads`) |
| `connections` | list | List of custom connection specifications. Each spec is a dictionary with `asset_path` (layer to modify, empty for interface layer), `target_path` (layer to connect), and `connection_type` (`Reference`, `Payload`, `Sublayer`, or `Inherit`). |
| `default_variant_selections` | dict | Dictionary mapping variant set names to default variant selections. Unspecified variant sets default to `none`. |

**Execution Logic**:

1. **Interface Layer Creation**: Creates the interface layer at the package root, named after the original input asset.
2. **Default Prim Setup**: Ensures the default prim exists as an Xform in the interface layer.
3. **Base Connection**: Connects the base layer to the default prim using the specified connection type (prepends Reference or Payload to the prim’s list, or inserts Sublayer).
4. **Folder Variant Generation**: If enabled, scans the payloads folder for subfolders containing USD files. Each subfolder becomes a variant set, with a `none` variant (no payload) and variants for each USD file (payloaded).
5. **Custom Connections**: Applies custom connection specifications. For Sublayer connections, adds to the layer’s sublayer paths. For Reference/Payload connections, adds to the default prim. Can modify the interface layer or any specified asset layer.
6. **Extraneous Prim Recovery**: Scans the base layer for root-level prims outside `defaultPrim` (e.g. `/Render`, `/PhysicsScene`). Copies each into the interface layer at the same root level using `Sdf.CopySpec`, then removes them from the base layer and saves it. This keeps those prims reachable in the composed stage and makes the pipeline idempotent — prims that would not survive a reference-based round-trip are promoted to the interface layer where they persist across re-transforms.
7. **Variant Selection Defaults**: Sets default variant selections on the interface layer’s default prim.

**Isaac Sim**

These rules apply Isaac Sim-specific transformations for robot assets.

**RobotSchemaRule**

Applies the Isaac Sim robot schema to a target prim. Uses the robot schema utilities to detect articulation structure and populate robot relationships (links, joints, sites).

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.isaac_sim.robot_schema.RobotSchemaRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `prim_path` | str | Target prim path to apply the Robot schema. Defaults to the stage default prim if not specified. |
| `stage_name` | str | Output USD filename for robot schema opinions (default: `robot_schema.usda`) |
| `add_sites` | bool | Add sites to the robot by scanning child Xforms with no children under Link prims (default: `True`) |
| `sites_last` | bool | If `False`, sites are added after their parent link in the relationship order. If `True`, all sites are added at the end. (default: `False`) |
| `sublayer` | str | Optional sublayer path to include on the working stage prior to applying the robot schema. Useful for including physics layers that define joints. |

**Execution Logic**:

1. **Destination Layer Setup**: Creates or opens the destination layer for robot schema opinions. Adds it as a sublayer to the source stage.
2. **Sublayer Insertion**: If a sublayer is specified (e.g., physics layer), inserts it as the strongest sublayer on the source stage.
3. **Schema Detection**: Checks if `RobotAPI` is already applied to the target prim.
4. **Schema Application**:
   - **New Schema**: Applies `RobotAPI` to the target prim, then calls `PopulateRobotSchemaFromArticulation` to detect the articulation structure and populate `isaac:links`, `isaac:joints`, and optionally `isaac:sites` relationships.
   - **Existing Schema**: Calls `RecalculateRobotSchema` to update the schema while preserving existing relationship order. Removes invalid entries and appends newly discovered links/joints/sites.
5. **Schema Update**: Updates deprecated schema versions if necessary.
6. **Layer Isolation**: Saves the edit layer and discards any changes to the root layer (since edits are isolated to the robot schema layer).

**MakeListsNonExplicitRule**

Converts explicit list ops on prim metadata and properties to non-explicit list ops (prepended or appended). This is important for USD composition because explicit lists override all weaker opinions, while prepended/appended lists combine with weaker opinions.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.isaac_sim.make_lists_non_explicit.MakeListsNonExplicitRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `metadata_names` | list | Prim metadata names to convert. Supports wildcards (for example, `api*` matches `apiSchemas`). |
| `property_names` | list | Prim property names to convert. Supports wildcards (for example, `material:*`). |
| `list_op_type` | str | Target list operation type: `prepend` (items go before weaker opinions) or `append` (items go after). Default: `prepend`. |

**Execution Logic**:

1. **Pattern Matching**: Uses `fnmatch` to match metadata and property names against the specified patterns.
2. **Metadata Conversion**: For matching prim metadata (like `apiSchemas`):
   - Extracts explicit items from the `TokenListOp`
   - Creates a new `TokenListOp` with items as prepended or appended (not explicit)
   - Sets the new list op on the prim spec
3. **Relationship Conversion**: For matching relationships:
   - Extracts explicit target paths from the `targetPathList`
   - Recreates the relationship spec (preserving other metadata like variability, custom flag)
   - Re-authors targets using `Prepend()` or `Append()` calls instead of explicit list
4. **Attribute Connection Conversion**: For matching attribute connections:
   - Extracts explicit connection paths
   - Clears the connection list and re-authors using `Prepend()` or `Append()`
5. **Layer Management**: Saves all modified layers.

**PhysicsJointPoseFixRule**

Corrects physics joint local poses after upstream rules (such as GeometriesRoutingRule) change body world transforms. Compares joint world poses computed from the original input asset against the current working stage and updates `localPos0/1` and `localRot0/1` attributes on any joint whose world pose has drifted.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.isaac_sim.physics_joint_pose_fix.PhysicsJointPoseFixRule`

**Parameters**:

| Parameter | Type | Description |
| --- | --- | --- |
| `original_composition_path` | str | Optional `Usd.Stage` object or explicit path to the original composition stage. Defaults to the `input_stage` passed by the transformer manager (the unmodified source asset). |
| `tolerance_position` | float | Maximum allowed position difference (Euclidean distance) when comparing joint world poses (default: `1e-6`) |
| `tolerance_orientation` | float | Minimum quaternion dot-product deviation from 1.0 when comparing joint world poses (default: `1e-6`) |

**Execution Logic**:

1. **Original Stage**: Opens the original input asset (before any transformer rules ran) via `input_stage`.
2. **Joint Discovery**: Traverses the working stage for all `UsdPhysics.Joint` prims.
3. **World Pose Comparison**: For each joint, computes the joint world pose from both `body0` and `body1` on the original stage and on the working stage using `local_pose * body_world_transform`.
4. **Drift Detection**: If the working stage’s joint world pose differs from the original beyond the configured tolerance, the affected body side is flagged for correction.
5. **Local Pose Fix**: Computes the corrective local pose as `joint_world_orig * inverse(body_world_entry)` and writes the resulting translation and rotation back to the joint’s `localPos` and `localRot` attributes.
6. **Layer Save**: Saves the modified edit layer if any corrections were applied.

**MergeMeshRule**

Merges visual mesh prims that share a common rigid-body parent using the Scene Optimizer merge operation. This reduces the number of geometry prims and can improve rendering and simulation performance.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.isaac_sim.merge_mesh.MergeMeshRule`

**Parameters**: None

**Execution Logic**:

1. **Rigid Body Discovery**: Traverses the stage for all prims with `RigidBodyAPI` applied.
2. **Mesh Grouping**: For each rigid body, collects child geometry prims (Mesh, Cube, Sphere, etc.) with `default` or `render` purpose, stopping at nested rigid body boundaries.
3. **Scene Optimizer Merge**: For each non-empty mesh group, invokes the Scene Optimizer `merge` command to combine the meshes into a single geometry prim while preserving material attributes.

**MjcToPhysxConversionRule**

Converts MJCF actuator and joint attributes to PhysX drive and joint schemas. This enables multi-physics engine support by translating MJCF gain/bias parameters into PhysX stiffness/damping.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.isaac_sim.mjc_to_physx_conversion.MjcToPhysxConversionRule`

**Parameters**: None

**Execution Logic**:

1. **Actuator Conversion**: For each `MjcActuator` prim, reads `gainPrm`, `biasPrm`, `gainType`, `biasType`, and `forceRange` attributes. Converts position-control (kp/kd) and velocity-control (kd) patterns to `DriveAPI` stiffness and damping.
2. **Joint Conversion**: For each revolute/prismatic joint, converts MJCF-specific attributes (`frictionloss` → `PhysxJointAPI.jointFriction`, `armature` → `PhysxJointAPI.armature`, `ref` → `DriveAPI.targetPosition`).

Mimic joints are left as `NewtonMimicAPI` on the joint prim and consumed directly by the runtime; no equivalent `PhysxMimicJointAPI` is authored.

**UrdfToMjcPhysxConversionRule**

Converts URDF joint attributes to both MJCF actuators and PhysX joint schemas. This is the multi-physics conversion step for URDF-imported assets that creates the dual-backend representation.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.isaac_sim.urdf_to_mjc_physx_conversion.UrdfToMjcPhysxConversionRule`

**Parameters**: None

**Execution Logic**:

1. **Physics Scope Creation**: Ensures a `Physics` scope exists under the default prim for actuator prims.
2. **URDF to PhysX Conversion**: For each revolute/prismatic joint, converts URDF attributes (`effort` → `DriveAPI.maxForce`, legacy `urdf:limit:velocity` → `PhysxJointAPI.maxJointVelocity`, `damping` → `DriveAPI.damping`, `friction` → `PhysxJointAPI.jointFriction`, `calibration` → `DriveAPI.targetPosition`).
3. **MjcActuator Creation**: Creates `MjcActuator` prims with `gainPrm`/`biasPrm` arrays derived from drive stiffness and damping for position or velocity control modes.
4. **PhysX to MJC Conversion**: Converts PhysX joint attributes back to MJCF attributes (`targetPosition` → `mjc:ref`, `jointFriction` → `mjc:frictionloss`, `armature` → `mjc:armature`).

Mimic joints are left as `NewtonMimicAPI` on the joint prim and consumed directly by the runtime; no equivalent `PhysxMimicJointAPI` is authored.

**PhysxToMjcConversionRule**

Converts an existing PhysX asset to MuJoCo/Newton schemas. Unlike `UrdfToMjcPhysxConversionRule`, this rule assumes the PhysX drives and joint attributes are already authored and only adds the MuJoCo/Newton representation on top, so it is the right choice for assets that already simulate in PhysX.

**Fully Qualified Type**: `isaacsim.asset.transformer.rules.isaac_sim.physx_to_mjc_conversion.PhysxToMjcConversionRule`

**Parameters**: None. The rule uses the standard input stage, output directory, and `destination` provided by the transformer framework.

**Execution Logic**:

1. **Physics Scope Creation**: Ensures a `Physics` scope exists under the default prim for actuator prims.
2. **Multi-DOF Warning**: Traverses the stage and warns about generic D6 and spherical joints, leaving them untouched. Converting them would change the articulation structure.
3. **Joint Conversion**: For each revolute/prismatic joint, applies `MjcJointAPI` (if missing), authors the `mjc:*` joint attributes (`jointFriction` → `mjc:frictionloss`, `armature` → `mjc:armature`), and creates an `MjcActuator` (when absent) with `gainPrm`/`biasPrm` derived from the PhysX drive stiffness and damping. The drive `targetPosition` is not copied to `mjc:ref`, which is the joint zero point in radians or meters rather than a drive target.
4. **Mimic Conversion**: Ports `PhysxMimicJointAPI` to `NewtonMimicAPI`, mapping the reference joint and gearing/offset coefficients.
5. **Articulation Root Conversion**: Adds `NewtonArticulationRootAPI` to prims carrying `PhysxArticulationAPI`, mapping `enabledSelfCollisions` → `newton:selfCollisionEnabled`.
6. **Output**: Edits the working stage in place (the manager persists it), or authors the conversion into a separate overlay layer when the rule’s `destination` is a USD file.

## Idempotency Requirement

All transformation rules **must** be idempotent: running the full profile twice on the same asset (once on the original, then on the first run’s output) must produce identical USD layers, with the sole exception of the `doc` metadata field which embeds absolute paths. The extension includes an idempotency test (`test_profile_idempotency.py`) that enforces this requirement.

Common sources of non-idempotency to watch for when developing new rules:

- **Floating-point drift** – Matrix composition/decomposition round-trips introduce noise. Quantize values to a fixed number of significant digits, or read canonical xformOp values directly when possible.
- **Stale composition arcs** – Extracting content from variant specs can leave behind self-referencing payloads or references on the destination prim. Strip any arcs that were not present in the source.
- **Inconsistent defaultPrim** – Use `self.source_stage.GetDefaultPrim()` (composed stage) rather than `self.source_stage.GetRootLayer().defaultPrim` (root layer only) to reliably resolve the default prim across re-transforms.
- **Non-deterministic merge decisions** – When deciding whether to merge a child into its parent, account for scaffolding prims (e.g. `VisualMaterials` scopes, empty overs) left behind by previous runs.
- **Extraneous root-level prims** – After flattening, root-level prims outside the `defaultPrim` hierarchy (e.g. viewport/render artifacts) do not survive a reference-based round-trip. The `InterfaceConnectionRule` handles this automatically by moving such prims from the base layer into the interface layer, but custom rules that introduce root-level prims should be aware of this composition constraint.

## Rule Type Quick Reference

Use these fully qualified type names in rule profiles:

```text
# Core Routing
isaacsim.asset.transformer.rules.core.schemas.SchemaRoutingRule
isaacsim.asset.transformer.rules.core.properties.PropertyRoutingRule
isaacsim.asset.transformer.rules.core.prims.PrimRoutingRule
isaacsim.asset.transformer.rules.core.remove_schema.RemoveSchemaRule

# Performance
isaacsim.asset.transformer.rules.perf.materials.MaterialsRoutingRule
isaacsim.asset.transformer.rules.perf.geometries.GeometriesRoutingRule

# Structure
isaacsim.asset.transformer.rules.structure.flatten.FlattenRule
isaacsim.asset.transformer.rules.structure.variants.VariantRoutingRule
isaacsim.asset.transformer.rules.structure.interface.InterfaceConnectionRule

# Isaac Sim
isaacsim.asset.transformer.rules.isaac_sim.robot_schema.RobotSchemaRule
isaacsim.asset.transformer.rules.isaac_sim.make_lists_non_explicit.MakeListsNonExplicitRule
isaacsim.asset.transformer.rules.isaac_sim.physics_joint_pose_fix.PhysicsJointPoseFixRule
isaacsim.asset.transformer.rules.isaac_sim.merge_mesh.MergeMeshRule
isaacsim.asset.transformer.rules.isaac_sim.mjc_to_physx_conversion.MjcToPhysxConversionRule
isaacsim.asset.transformer.rules.isaac_sim.urdf_to_mjc_physx_conversion.UrdfToMjcPhysxConversionRule
isaacsim.asset.transformer.rules.isaac_sim.physx_to_mjc_conversion.PhysxToMjcConversionRule
```

---

<!-- page: robot_setup/layer_stack | Layer Stack -->

# Layer Stack

Use **Window > Layer Stack** to inspect and edit the opinions that contribute to a selected prim in any USD stage. The window follows USD composition and does not depend on a robot structure, physics engine, or transformer profile. An *opinion* is data authored in a particular USD layer. The composed value visible in the stage can differ from a weaker layer’s authored value. Layer Stack shows both so you can choose the layer to edit.

## Inspect a property’s layers

1. Open a USD stage and select one prim in the Stage window.
2. Open **Window > Layer Stack**. Use **Filter Properties** to find a property.
3. Select the property in **PROPERTIES**. Its **VALUE** is the composed value; **SOURCE** identifies the layer supplying it.
4. Inspect **LAYERS**. **DETAIL** shows each layer’s own opinion, including values masked by a stronger opinion. **PATH** shows the mapped prim path within that layer, which can differ from the selected stage path.

Expand **LEGEND** to interpret value-source colors. Drag the divider between the tables to resize them, or collapse a table’s header to focus on the other.

**The Franka setup from [Saving Layered Assets](Robot_Setup.md) authors mass `2.5` in the main layer. The previous shared-physics value remains visible below it.**

## Edit or clear an opinion

Double-click a property name or **VALUE** in **PROPERTIES** to edit the layer supplying the resolved value. To edit a different layer, double-click its **DETAIL** cell in **LAYERS**. The editor starts with that layer’s authored value, even when a stronger opinion masks it.

Press **Enter** or the checkmark to apply; press **Escape** or the cross to cancel. Double-clicking an empty detail cell starts a new opinion without writing until you apply it. Relationship editors let you choose the target-list operation as well as the targets. Unsupported values, connections, and time-sampled opinions remain read-only with an explanation.

Right-click an authored **DETAIL** cell and select **Clear Opinion** to remove that layer’s entire attribute or relationship spec, including its metadata. This can reveal a weaker opinion; it does not delete definitions in other layers. Use **Ctrl+Z** to undo an edit or clear operation.

Check the local **DETAIL** value after applying an edit. If a stronger opinion exists, the composed **VALUE** can remain unchanged. These edits are still unsaved; use the workflow in [Saving Layered Assets](Robot_Setup.md) to persist them.

## Move or copy an opinion

1. Right-click an authored **DETAIL** value and choose **Move to** or **Copy to**, then a destination layer. Alternatively, drag the value onto a destination row to move it, or hold **Ctrl** when starting the drag to copy it. A right-button drag offers a move/copy choice at the destination.
2. Review the source, destination, mapped paths, and proposed values. If the destination already has an opinion, review it before enabling **Override existing destination opinion**.
3. Confirm the move or copy in the review. Resolve any reported mapping or edit-permission conflict before committing.

After a move, the source opinion is absent and the destination contains it. After a copy, both contain it. Check both **DETAIL** cells and the composed **VALUE**: changing opinion strength can change the result. Transfers remain unsaved until you save the affected layers. When using a transformer profile, check the save review’s destination before confirming persistence.

---

<!-- page: robot_setup/saving_layered_assets | Saving Layered Assets -->

# Saving Layered Assets

Edit the robot asset in the open stage. When you save, review and confirm the destination layer for each change. For recognized structured assets with the default **Transformer profile driven** save behavior, **File > Save** or **Ctrl+S** opens **Review Save**. The selected Asset Transformer profile suggests destinations for your edits, so you can tune the robot without choosing a layer before every edit.

## Prepare the Franka example

Use this example to review prim, schema, and attribute edits together before saving them to the robot’s base, shared physics, and PhysX layers. The setup script creates the pending edits so you can focus on reviewing the save.

1. Make a writable copy of the complete FrankaPanda Multiphysics asset folder, including its `payloads` folder. Use the catalog asset `Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda`. Open your copied `franka.usda` directly, with **Physics** set to **physx**.
2. Open **Window > Script Editor**. Copy the complete `setup script` into a new tab and click **Run**. The script checks the expected Franka structure and refuses to overwrite existing example prims. It does not save files.

The stage now contains a small `SaveExampleCube` beside `panda_link1`, rigid-body and mass schemas on that cube, and a `SaveExampleFixedJoint` connecting the cube to the link. The setup also changes the link’s mass and `panda_link2`’s PhysX linear damping. The joint’s local frames match the cube’s initial placement. No files have been saved.

## Review and save

1. Press **Ctrl+S**. Check that **Selected profile** is **Isaac Sim Structure**.
2. Expand `SaveExampleCube`, `SaveExampleFixedJoint`, and the edited links. Review rows beginning with **Define** or **Apply**, as well as the attribute rows. Check **Save to** against the destinations below.
3. Select a row and expand its details to compare its current and proposed source and destination data. Keep the suggestion, or use **Save to** to choose another available destination. Keep the example rows selected.
4. Click **Save (Transformer profile driven)**.

| Change | Destination |
| --- | --- |
| Cube prim definition, size, color, and transform. | `payloads/base.usda`. |
| Cube rigid-body and mass schemas, mass `0.1`, and rigid-body enabled state. | `payloads/Physics/physics.usda`. |
| Fixed-joint prim, body targets, and local frames. | `payloads/Physics/physics.usda`. |
| `panda_link1` mass `2.5`. | `payloads/Physics/physics.usda`. |
| `panda_link2` linear damping `0.1`. | `payloads/Physics/physx.usda`. |

**Review Save for the prepared Franka edits, with an illustrative profile path. Scroll the table to inspect the joint and link edits. Expand the fixed-joint group to inspect its definition and relationship rows.**

Other pending stage or application-generated edits can also appear under **Needs attention**. Review their reasons; your count can differ from the screenshot. Review Save opens centered within the application so its status and save controls remain visible.

**Inspect the fixed-joint save details**

**The selected joint definition moves to the shared physics layer. This detail is cropped from the same separate-app capture; all paths are relative.**

## Validate the saved asset with SimReady

**SimReady Validation** in **Review Save** is optional and starts unchecked for each review. Enable **Validate saved asset**, choose a SimReady **Profile** and **Version**, and review the **Report** location. **Robot Assets** is selected initially when available. The profile field uses the same searchable list, display names, exclusions, and white active-profile checkmark as [Asset Validation](Robot_Setup.md). If the validator extension is unavailable, the section shows an enablement hint. If every profile is excluded, validation stays disabled with a no-profiles hint.

The default report sits beside the saved root asset and includes its complete filename. For example, `franka.usda` produces `franka.usda.simready-validation.json`; `franka.usd` has its own distinct sidecar. Edit **Report** or use its folder button to choose another location. An empty field restores the default, and a missing `.json` suffix is appended. A successful write replaces an existing report at that location. The report destination cannot be the saved asset itself. Local paths, file URLs, and writable Nucleus locations are supported.

**Choose the validation profile, version, and report destination before saving.**

**Search permitted profiles by display name or ID without changing the save-routing profile.**

Validation starts only after the selected-layer save and any required final native writes succeed. Cancelled reviews, failed writes, and saves awaiting recovery do not start validation. A successful retry validates once. The validator reads the persisted composition in a separate process, excluding dirty live layers and session-layer opinions. It does not reload or save the live stage. Validation times out after 180 seconds (three minutes); an unsuccessful run records an explicit error outcome.

For an ordinary reviewed **Save**, the existing **SimReady Asset Validation** window shows read-only saved-file results. It leaves an already-running validation in place and reports that the requested validation could not start. When saving before **New**, **Open**, **Close**, or **Quit**, validation runs without opening or focusing a results window. After validation and report persistence finish, the original operation continues automatically. Findings or validation/report errors do not undo a successful save. Report-write errors name the intended destination, and no report is claimed to have been written. A replaced or newly edited stage cancels obsolete post-save work.

**Ordinary saves show findings for the persisted root asset; the JSON report retains the asset, profile, timestamp, and run outcome.**

## Verify the saved changes

Reopen your copied `franka.usda` and check the following in the stage and its layer opinions:

- `/panda/SaveExampleCube` is a `Cube` of size `0.06`. Its prim definition and transform are authored in `payloads/base.usda`.
- The cube has **Rigid Body** and **Mass** APIs, with mass `0.1` and rigid-body enabled. These opinions are in `payloads/Physics/physics.usda`.
- `/panda/SaveExampleFixedJoint` is a `PhysicsFixedJoint` in the shared physics layer. Its body targets are `/panda/panda_link1` and `/panda/SaveExampleCube`. Its local positions are `(0.16, 0, 0)` on the link and `(0, 0, 0)` on the cube, with identity local rotations.
- `panda_link1`’s mass is `2.5` in the shared physics layer, and `panda_link2`’s linear damping is `0.1` in the PhysX layer.
- `franka.usda` has no remaining overrides for the example’s saved fields.

The catalog also provides Multiphysics assets such as `Isaac/Robots_Multiphysics/Unitree/Dex5/Dex5-URDF-R/Dex5-URDF-R.usda`. Use the destinations shown for your asset and selected profile; layer names and available physics variants can differ.

## Choose the save behavior

Open **Edit > Preferences > Stage > Save options**. **Save Behavior** offers **Transformer profile driven** (the default) and **Direct layer save**, which uses the native File Save action. **Default Save Profile** appears in profile-driven mode and selects the JSON profile used when a new review opens. You can also change **Selected profile** inside a review; press Enter after editing its path to refresh the suggestions. These preferences persist across application sessions.

**Stage save preferences, with an illustrative profile path.**

Inside **Review Save**, **Save (Direct layer save)…** opens a separate **Main layer only** confirmation. This action saves every current change in the main layer, including fields outside your review selection. Other dirty layers remain pending. It does not distribute edits to the suggested destinations.

## Review other edits and resolve attention items

The review can include new typed prims, applied API schemas, schema removals, attribute values, relationship targets, and supported prim metadata. An attribute value and its supported metadata save together. Changing only attribute display metadata does not create a separate save row. Unchanged values can also be omitted.

Profile rules determine the suggested destinations. Without a matching field rule, existing fields normally keep their original layer; new fields fall back to the profile’s base layer. Changing a shared physics layer affects every asset composition that uses it. Review the layer path and proposed value before saving.

Select **Needs attention** below **SimReady Validation** when it appears to read why an edit cannot move to its suggested destination. A valid, unambiguous profile route can save to a layer in an inactive physics variant without switching variants. Unavailable or ambiguous destinations need attention. Follow the reason shown for the row and review again after resolving the reported mapping or profile issue.

Profile-driven Save retains unresolved edits in their current authored file layers when those files are writable and unchanged on storage since review. It does not silently relocate them. Anonymous or protected layers, changed files, and layers containing excluded ready edits can remain unsaved; read the status message before closing the asset. Cancel or close the review to write nothing.

Deleting an authored opinion differs from hiding a value supplied by another layer. **Clear Opinion** in the layer inspector removes only the selected layer’s attribute or relationship opinion. Clearing an override leaves definitions owned by other contributing layers intact. Removing an API schema has its own reviewed **Delete** operation; attribute-spec deletion, prim deletion, and other unsupported removals can require attention instead of a destination change.

The review applies to interactive **File > Save**, **Ctrl+S**, and Save choices in stage-transition prompts. When enabled, saved-asset validation and report persistence finish before the pending operation continues. **Save As**, autosave, and scripts retain their native behavior. For programmatic planning and persistence, see [Edit and save an open USD asset](Robot_Setup.md).

---

<!-- page: robot_setup_tutorials/tutorial_manipulator_workflow | Manipulator workflow: URDF to pick and place -->

# Manipulator workflow: URDF to pick and place

Use this workflow to take a manipulator and end effector from a Unified Robot Description Format (URDF) source to a validated pick-and-place task. The workflow connects the detailed robot setup, gain tuning, motion generation, and ROS 2 tutorials without repeating them.

Complete Stages 1–7 in order. Complete the optional ROS 2 stage only when the application requires it. At each stage, satisfy the checkpoint before you continue. If a checkpoint fails, use the troubleshooting table to identify the layer that needs attention before you change planner parameters.

## Learning objectives

By the end of this workflow, you can:

- Import and assemble a manipulator and end effector.
- Validate joint drives, limits, gains, and direct articulation control.
- Validate the robot description and frame definitions against the assembled robot.
- Select and configure a planner, controller, trajectory executor, and task orchestrator.
- Run and validate a physics-backed pick-and-place task against measurable success criteria.
- Choose between native Isaac Sim control, the ROS 2 Bridge, and in-process `ros2_control`.
- Diagnose failures at the asset, actuation, kinematics, planning, execution, grasping, or ROS 2 layer.

## Prerequisites

- Complete the beginner-level wheeled robot tutorials in [Robot Setup Tutorials Series](Robot_Setup.md).
- Obtain the manipulator URDF and every mesh that it references.
- Obtain the end-effector URDF or USD asset and its attachment transform.
- Choose task acceptance gates before tuning or running a planner. If the project does not already define them, begin with the example values in [Choose validation gates](Robot_Setup.md).

### Prepare the input assets

Before Stage 1, make the source files self-contained and physically usable:

1. Expand Xacro or other macros to URDF. The importer consumes the resulting URDF, not the macro source.
2. Make every `package://` or relative mesh URI resolvable on the machine running Isaac Sim. Keep the mesh packages with the URDF, or add the package mappings described in [URDF Importer configuration options](Importers_and_Exporters.md).
3. Check that dimensions use meters, revolute limits use radians, and each actuated joint declares an axis, lower and upper limits, effort, and velocity. Each dynamic link needs positive mass and valid inertia.
4. Confirm that visual and collision meshes appear at the same scale and orientation. Prefer simpler collision meshes when detailed render geometry produces unstable or expensive contact.
5. For a separate end effector, identify its root link, controllable joint, mimic joints, open and closed positions, and attachment frame. For a USD end effector, record the equivalent prim paths and joint names.
6. Record the fixed transform from the manipulator flange to the end-effector root. If it is not supplied by the manufacturer, place the two frames in a common CAD or USD view and measure the translation and rotation.

The assets are ready when each imports without missing meshes, the link and joint hierarchy is complete, and the expected dimensions and joint limits are visible. See [URDF conventions](Importers_and_Exporters.md) for importer coordinate and joint conventions.

### Choose validation gates

Use hardware requirements or application requirements when they are known. Otherwise, the following values are practical starting gates for a tabletop simulation. They are examples, not universal robot specifications; tighten or relax them for the robot, object scale, and task risk, then record the chosen values with every validation run.

| Measurement | Starting gate | How to apply it |
| --- | --- | --- |
| Arm joint tracking | Maximum error `0.02 rad` | Check every commanded arm joint after the motion settles. |
| Tool pose at grasp | Position `0.01 m`; orientation `0.05 rad` | Measure the physical grasp point, not only the flange frame. |
| Lift and hold | `0.05 m` above the support for `1.0 s` | Require continuous clearance and no loss of the grasp. |
| Object drift during transport | Position `0.02 m` relative to the grasp frame | Measure from the object pose captured when the grasp closes. |
| Placement | Position `0.02 m`; orientation `0.10 rad` | Compare the settled object pose with the requested place pose. |
| Settled object | Linear velocity `0.02 m/s`; angular velocity `0.10 rad/s` for `0.5 s` | Start the hold interval only after both velocity limits are met. |
| Phase timeout | Arm motion `10 s`; gripper action `3 s`; settling `2 s` | Treat a timeout as a failed gate instead of advancing the task. |

**Attention**

Optional Stage 8 offers several ROS 2 paths. The linked MoveIt 2 tutorial requires a Linux ROS 2 environment. Other ROS 2 workflows can use Pixi-managed ROS 2 Jazzy on Windows; follow the platform requirements in each linked tutorial.

**Important**

**Reference-robot scope:** The four manipulator-series tutorials and the runnable pick-and-place scripts use a UR10e with a Robotiq 2F-140 gripper. Other linked component tutorials can show different robots. For another robot, derive its limits, gains, frames, controller configuration, and task poses from that robot; supplying a different URDF or XRDF alone does not adapt the scripts. Complete [Custom-robot adaptation](Robot_Setup.md) before running them with another robot.

## Workflow at a glance

| Stage | Goal | Primary guidance | Continue when |
| --- | --- | --- | --- |
| 1 | Import and assemble the robot. | [Tutorial 6: Setup a Manipulator](Robot_Setup.md) | The articulation and gripper load without unstable motion. |
| 2 | Configure physics and joints. | [Tutorial 7: Configure a Manipulator](Robot_Setup.md) | Joint names, limits, drives, and effort limits are correct. |
| 3 | Tune and stress-test the drives. | [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md) | The robot tracks targets and remains stable under the intended load. |
| 4 | Validate the robot description and frames. | [Stage 4: Validate the robot description and frames](Robot_Setup.md) | Controlled joints, joint mappings, and motion frames match the assembled robot. |
| 5 | Select and configure the motion and execution stack. | [Stage 5: Select and configure the motion and execution stack](Robot_Setup.md) | The native stack is configured, and any ROS 2 planning inputs are identified for Stage 8. |
| 6 | Validate the selected components independently. | [Stage 6: Validate the selected components independently](Robot_Setup.md) | The applicable direct-control, motion, and execution tests pass. |
| 7 | Run and validate pick-and-place. | Part 4 of [Tutorial 9: Pick and Place Example](Robot_Setup.md) | Grasp, lift, transport, release, and placement checks pass. |
| 8 (optional) | Add ROS 2 when required. | [Stage 8 (optional): Add ROS 2 planning and control](Robot_Setup.md) | Direct ROS 2 control works before planning through MoveIt 2. |

## Stage 1: Import and assemble the robot

1. Follow [Tutorial 6: Setup a Manipulator](Robot_Setup.md) to import the manipulator and end effector.
2. Inspect the imported assets before assembly. Record the arm joints, gripper command joint, mimic joints, base link, flange, end-effector root, and intended tool frame.
3. Configure mimic joints and gripper limits before you attach the gripper.
4. Use the Robot Assembler to connect the end effector to the manipulator.
5. Normalize the assembled articulation:
   - Keep one `UsdPhysics.ArticulationRootAPI` on the assembled robot. If an attached articulated end effector retains a subordinate articulation root, remove the Articulation Root API from that prim without removing its rigid-body or joint schemas.
   - For an articulated end effector, confirm that the fixed joint connects the flange and end-effector root to the same joint hierarchy.
   - Confirm that a fixed-base manipulator remains attached to the world.
6. Align the end effector. Select the intended flange and attachment frames in Robot Assembler, apply the manufacturer-provided fixed transform, and inspect the result from multiple viewpoints. Correct the assembly transform or fixed joint instead of moving the visual meshes independently.
7. Create a name mapping from the source robot descriptions to the final USD asset. Include every controlled arm joint, the gripper command joint, the base link, the flange, and the tool frame. Record changed names; do not depend on DOF indices remaining unchanged after assembly.
8. Review collision filtering after assembly. The standard Robot Assembler workflow does not automatically create filtered pairs between assembled components. Use [Robot Self-Collision Detector](Robot_Setup.md) to inspect internal pairs, including mimic-coupled gripper links, and inspect any existing filters. For each pair that is expected to overlap without generating contact, enable **Filtered Pair** to explicitly author a `UsdPhysics.FilteredPairsAPI` relationship. Confirm that every intentional filter persists in the saved asset. Correct the alignment or collision geometry for an unintended overlap. Keep collisions with task objects and the environment enabled.
9. Press **Play**, stop the timeline, and reset the stage several times.

**Note**

If the end effector uses suction or magnetic attachment rather than mechanical fingers, follow [Setting up a Surface Gripper](Robot_Simulation.md) before step 4. Author a D6 joint at each contact point, create the Surface Gripper prim with **Create > Robots > Surface Gripper**, and set **Attachment Points** to the D6 joint. Set **Max Grip Distance** for contact acceptance. Tune **Shear Force Limit** and **Coaxial Force Limit** when the attachment must match a hardware force envelope.

**Important**

Checkpoint: The robot remains assembled, its links do not separate or explode, and the gripper follows the flange. Resolve articulation-root, attachment, collision, and unit problems before you tune drives.

## Stage 2: Configure physics and direct control

For the supplied UR10e and Robotiq 2F-140 asset, complete these steps from [Tutorial 7: Configure a Manipulator](Robot_Setup.md) in order. The tutorial includes the exact prim selections and UI captures:

1. Adjust the UR10e articulation: author the PhysX articulation on `ur/Geometry/World`, set solver position iterations to `64` and velocity iterations to `4`, then set the sleep threshold to `0.00005` and stabilization threshold to `0.00001`.
2. Add gripper physics materials: set static and dynamic friction to `1.0` on the reference material and bind it to both inner-finger colliders.
3. Configure the gripper effort limit: set `finger_joint` **Max Force** to `200` for the supplied asset.
4. Inspect the assembled articulation: refresh the articulation in Physics Inspector and verify that the measured DOF position follows the target.

These numbers are reference settings for the supplied asset, not defaults for every manipulator. For another robot, start from its manufacturer limits and inspect these properties:

- Joint type, axis, lower limit, and upper limit.
- Position or velocity drive configuration.
- Stiffness, damping, maximum force, and maximum joint velocity.
- Link mass, inertia, collision geometry, and self-collision behavior.
- Physics timestep and solver settings used by the final application.

Use [Articulation Controller](Robot_Simulation.md) to command one arm joint at a time. Then run Part 1 of [Tutorial 9: Pick and Place Example](Robot_Setup.md) to open and close the reference gripper independently. Direct commands isolate the asset and actuator layer from inverse kinematics (IK) and motion planning.

**Important**

Checkpoint: Every commanded joint moves in the expected direction, stops at its limit, and reports a matching position. The gripper closes and opens without moving unrelated arm joints.

## Stage 3: Tune and validate joint gains

**Note**

This stage uses [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md), which is listed under the Advanced Level in this series. Complete it now and return to continue with Stage 4.

Complete [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md) before you test a motion planner. Tune with the same payload, physics timestep, solver settings, effort limits, and velocity limits as the final Stage 7 pick-and-place scene. This does not mean to use the defaults unless the final scene intentionally uses them. Attach the intended gripper and a representative payload while tuning; if payload mass varies, validate the heaviest planned payload.

| Test | What it reveals | Required result |
| --- | --- | --- |
| Zero-gain observation | Confirms whether the imported joints have active drives. | The observed response agrees with the authored drive configuration. |
| **Snap to Limits** | Exposes insufficient stiffness, damping, maximum force, or unreachable limits. | Every required joint passes or has a documented collision-limited range. |
| **Step Function** | Shows overshoot, settling time, and steady-state error. | Tracking meets the task’s accuracy and settling requirements. |
| **Sinusoidal** | Shows lag and tracking quality across repeated motion. | The joint tracks the target across the expected application bandwidth. |
| **Stress: Random Walk** | Tests stability across independent joint targets. | All required joints remain stable with velocity limits enabled. |
| **Stress: Adversarial** | Tests difficult correlated configurations. | No instability, growing oscillations, or NaN values occur. |
| Payload hold and transport | Tests gravity compensation and tracking with the real tool and payload. | The arm holds and transports the payload without unacceptable drift. |

Treat **Fail** and **Blocked** differently in the Gain Tuner. A failure usually indicates a tracking or actuator problem. A blocked result can indicate that collision geometry prevents the authored joint limit from being reached. Use **Disable Self-Collisions** only as a diagnostic; if the test then passes, tighten the joint limit or correct the collision geometry instead of increasing the gains.

Record the final stiffness, damping, maximum force, velocity limit, test parameters, physics timestep, solver settings, end-effector mass, and payload.

**Important**

Checkpoint: The robot passes the tracking and stability tests without exceeding the intended actuator or velocity envelope.

## Stage 4: Validate the robot description and frames

Before selecting a motion stack, record and validate the joint and frame definitions that every option must match. Treat the final assembled USD asset as the source of truth, not an earlier manipulator-only asset. If a motion component consumes a URDF, confirm that the URDF represents the controlled kinematic chain and contains every frame that the component uses.

Check these items:

- Each controlled joint in the robot description has a matching name, matching limits, and a matching axis in the USD articulation.
- Any difference between the robot description’s joint order and the USD articulation order has an explicit name-based mapping.
- The base frame matches the USD articulation root transform.
- The flange and intended tool frame exist on the assembled kinematic chain.
- The physical grasp point is measured relative to the tool frame. For a parallel-jaw gripper, use the closed-finger center; for suction, use the attachment point.
- The transforms between the base, flange, tool frame, and physical grasp point use the expected units and orientation convention.

Resolve discrepancies in the robot description or an explicit name mapping instead of renaming prims in a referenced asset.

**Important**

**Imported-manipulator readiness checkpoint:** Before you select a motion stack, confirm all of the following:

- The Stage 1–3 checkpoints pass after you save and reopen the asset.
- The final USD asset has one connected articulation for the manipulator and any articulated end-effector joints, with the intended flange-to-end-effector transform.
- The robot description resolves every required joint, link, and task frame against the final USD asset. Direct commands reach the expected named DOFs through every applicable command field.
- Only intentional internal collision pairs are filtered, and collisions with task objects and the environment remain enabled.

Do not begin motion-generation integration until every applicable item passes.

## Stage 5: Select and configure the motion and execution stack

**Note**

In the table below and in [Tutorial 9: Pick and Place Example](Robot_Setup.md), `mg` refers to `isaacsim.robot_motion.experimental.motion_generation`. This module carries the `experimental` namespace; its API may change between releases.

The word *controller* can refer to several layers. Select one option at each required layer instead of treating every API as an interchangeable planner. Add the optional ROS 2 layer in Stage 8 only when the application requires it.

| Layer | Option | Use it when | Output or responsibility |
| --- | --- | --- | --- |
| Task orchestration | Inline phases, finite-state machine, or behavior tree. | The task sequences approach, grasp, recovery, and placement behavior. For behavior tree patterns, see [Behavior tree with py_trees](Robot_Simulation.md) or [Behavior tree with Omniverse Behavior Tree](Robot_Simulation.md). | Selects the next motion or gripper action. |
| Reactive motion | cuMotion `RmpFlowController` or PINK `PinkIKController`. | Track changing targets. Use RMPflow for obstacle-aware GPU motion or PINK for CPU-based weighted IK on Linux x86_64. | Desired joint state on every control step. |
| Global motion | cuMotion `GraphBasedMotionPlanner` or `TrajectoryOptimizer`. | Find a collision-free route or optimize a constrained trajectory before execution. | `mg.Path` or `mg.Trajectory`. |
| Time parameterization | cuMotion `TrajectoryGenerator` or an `mg.Path` minimal-time trajectory. | Convert known paths or waypoints into smooth, time-optimal motion. | `mg.Trajectory`; it does not perform collision avoidance by itself. |
| Trajectory execution | `mg.TrajectoryFollower`. | A native planner or generator produced an `mg.Trajectory`. | Samples the trajectory and produces desired joint state. |
| ROS 2 planning | MoveIt 2. | A ROS 2 planning pipeline must own motion planning. | Joint trajectory sent through the Bridge or `ros2_control`. |
| Low-level actuation | Articulation API, Articulation Controller, or `ros2_control`. | Joint targets must reach the PhysX articulation drives. | Applies position, velocity, or effort commands. |

### Configure the selected option

Complete only the configuration that the selected motion option requires:

- **cuMotion:** Follow [Tutorial 8: Generate Robot Configuration File](Robot_Setup.md) to export the assembled robot to URDF and generate its XRDF. Confirm that the XRDF defines the controlled joints, default configuration, and tool frame required by [cuMotion](https://nvidia-isaac.github.io/cumotion/). Confirm that the selected XRDF tool frame, such as `tool0`, corresponds to the physical end-effector mount in the assembled USD. Record the transform from that frame to the physical grasp point.
- **PINK:** Load a URDF that contains the controlled joints and selected tool frame. The URDF does not need to include gripper links controlled separately through the USD articulation, and an XRDF is not required. Build the optional collision model from the URDF and supply SRDF collision exclusions only when using collision barriers. See [Robot Configuration Tutorial](Robot_Simulation.md).
- **MoveIt 2:** Defer setup to Stage 8. MoveIt 2 consumes the robot description supplied by the selected ROS 2 path, along with its SRDF, planning groups, and controller configuration. It does not use the XRDF.
- **Direct joint control or trajectory execution:** Use the USD articulation and its joint mapping. No separate motion-model file is required when no kinematics or planning component consumes one.

If you select a collision-aware [cuMotion](https://nvidia-isaac.github.io/cumotion/) option, such as RMPflow, `GraphBasedMotionPlanner`, or `TrajectoryOptimizer`, verify that its collision spheres cover the arm and attached end effector without large gaps or excessive inflation. Validate the XRDF and self-collision rules against the final assembled USD asset. `TrajectoryGenerator` does not perform collision avoidance by itself, so it does not require this collision-sphere check.

Use the following detailed tutorials for maintained native motion options:

- [RMPflow](Robot_Simulation.md) for reactive, obstacle-aware target following.
- [Graph-Based Motion Planner](Robot_Simulation.md) for collision-free sampling-based paths.
- [Trajectory Optimizer](Robot_Simulation.md) for collision-free optimized trajectories.
- [Trajectory Generator](Robot_Simulation.md) for time-optimal motion from known waypoints or path specifications.
- [PINK IK Controller](Robot_Simulation.md) for CPU-based reactive IK.

For advanced composition, use [Controller composition](Robot_Simulation.md) to combine, chain, or switch `BaseController` implementations. Use [Robot Poser](Robot_Setup.md) to author or replay named joint poses. Neither option is a complete collision-aware task planner.

The complete UR10e examples in Part 4 of [Tutorial 9: Pick and Place Example](Robot_Setup.md) use cuMotion RMPflow and PINK. The Graph-Based Motion Planner, Trajectory Optimizer, and Trajectory Generator tutorials are component demonstrations; they do not provide drop-in versions of the same pick-and-place task. These components produce an `mg.Path` or `mg.Trajectory` object. Convert the result to joint commands with `mg.TrajectoryFollower`, and supply a task policy that invokes the planner for each motion segment and handles gripper actions between segments.

Start with inline phases for a linear task, then use a finite-state machine or behavior tree when the task needs recovery, retries, interrupts, or coordination. See [State Machines for Robot Behavior](Robot_Simulation.md).

**Note**

For new work, use the current options above. The `isaacsim.robot_motion.lula` and `isaacsim.robot_motion.motion_generation` APIs are legacy paths for maintaining older applications. Custom Jacobian-based differential IK and direct RobotPoser kinematics are advanced building blocks, not complete collision-aware task planners.

**Important**

Checkpoint: You have identified one option at each layer — task policy, planner or reactive controller, executor, and low-level actuation path. Configure each selected native component with the Stage 4 joint and frame definitions, and confirm that the planner’s output type matches the executor’s expected input. For an optional ROS 2 planning layer, record the required robot description, planning configuration, and controller inputs for Stage 8. For a collision-aware option, confirm that its collision representation moves with every link.

## Stage 6: Validate the selected components independently

Start with direct articulation and gripper control, then test only the motion and execution components selected in Stage 5. Parts 1–3 of [Tutorial 9: Pick and Place Example](Robot_Setup.md) provide the reference tests for the supplied UR10e asset.

### Adapt the examples for an imported or custom robot

The standalone pick-and-place scripts instantiate the supplied UR10e USD and contain UR10e-specific names and poses. In the cuMotion example, `--xrdf-dir` changes the motion-library robot description. In the PINK example, `--urdf` changes the kinematic model. Neither option replaces the simulated USD articulation or the remaining UR10e-specific values. Complete this adaptation even when the imported asset is another version of the UR10e.

Before you use the scripts with an imported asset, adapt and verify:

- The robot USD reference and `_ROBOT_PRIM_PATH`.
- The ordered arm-joint names, `_GRIPPER_JOINT`, and gripper command or attachment interface.
- `_EE_LINK_NAME`, the selected tool frame, `_TOOL_OFFSET`, and the physical grasp offset.
- The initial posture, tool orientation, pick pose, place pose, and workspace clearances.
- The gripper open and closed targets, mimic behavior, and force limits.
- The selected robot description and any collision representation against the same assembled USD asset.
- The controller output applied on each step. Forward each available position, velocity, and effort field to its corresponding named DOF. For a Newton-authored articulation, verify that required velocity targets reach the arm actuators instead of assuming that position targets are sufficient.

**Note**

The reference cuMotion pick-and-place script applies desired joint positions only. If the selected actuator interface also requires controller velocity targets, apply `desired.joints.velocities` using `desired.joints.velocity_indices`. Do not synthesize velocity targets when the controller does not provide them.

### Validate the selected path

| Selected component | Test | Required result |
| --- | --- | --- |
| Direct articulation and gripper control | Run Part 1 of [Tutorial 9: Pick and Place Example](Robot_Setup.md), or the adapted equivalent, and command every required arm and gripper joint directly. | Joint selection, direction, limits, mimic behavior, and gripper state are correct. |
| `mg.TrajectoryFollower` | Run Part 2 with a known collision-free joint-space trajectory. | The executor starts from the expected state and tracks within the defined joint tolerance without timing out. |
| cuMotion RMPflow | Run Part 3 first without an obstacle and then with an obstacle. | Tool-frame tracking and world synchronization remain within the defined tolerances. |
| PINK | Follow [IK Controller Tutorial](Robot_Simulation.md) and test a nearby, nonsingular target before targets near joint limits. | The solver reaches the target without violating joint limits or changing to an unacceptable posture. |
| cuMotion global planner or trajectory generator | Run the selected detailed tutorial and execute its output with the selected trajectory executor. | Planning returns the expected `mg.Path` or `mg.Trajectory`, and the executor tracks it within the defined tolerances. |

**Important**

Checkpoint: Every applicable component test passes separately. Do not begin a complete task while direct control, trajectory execution, tool-frame tracking, or world synchronization is failing.

## Stage 7: Run and validate pick-and-place

Run the cuMotion RMPflow or PINK example in Part 4 of [Tutorial 9: Pick and Place Example](Robot_Setup.md) for the UR10e reference path, or run the adapted task from Stage 6. A typical task contains these phases:

1. Move above the pick pose.
2. Descend to the grasp pose.
3. Close or attach the gripper.
4. Lift and confirm that the object leaves the support.
5. Transport above the place pose.
6. Descend to the release pose.
7. Open or detach the gripper.
8. Retreat and allow the object to settle.

Validate the object, not only the end-effector target. Use the acceptance criteria defined in [Prerequisites](Robot_Setup.md) for every run.

**Note**

Before running the task, confirm that the pick target has a Rigid Body API, collision geometry suitable for a dynamic rigid body, and task-appropriate mass and inertia. Bind a Physics Material when the task requires friction values other than the PhysX defaults.

**Attention**

The Part 4 scripts demonstrate motion sequencing. They test tool or gripper convergence, advance after a phase timeout, and do not evaluate the object’s lift, hold, or settled placement. Reaching the final phase is therefore not a validated success. Add object-state checks to the application or record the measurements independently, and stop at the first failed gate.

| Gate | Measured pass condition | Failure usually belongs to |
| --- | --- | --- |
| Grasp | The gripper reports the expected state, and the object is within the defined position and orientation tolerance of the grasp frame. | Frames, IK, gripper joints, contact, attachment configuration, or object rigid-body properties (mass, friction, collision geometry). |
| Lift and hold | The object remains above the minimum lift height for the defined hold duration without exceeding the drift or velocity limits. | Gripper force, friction, payload tuning, or grasp offset. |
| Transport | The object remains within the grasp tolerance while the arm follows the commanded route and maintains the required environment clearance. | Tracking gains, acceleration, collision model, or world synchronization. |
| Place and release | The released object settles on the support within the task’s position and orientation tolerance, with linear and angular velocities below the settle limits. | Place frame, release timing, support collision, or task policy. |

Use rigid-body pose and velocity readback for validation and retain the measured values with the run result. A tool can reach its target while the object slips, remains on the source support, or misses the place region. Treat a motion-phase timeout as a failure.

The cuMotion UR10e example excludes the pick object from its tracked obstacle set so the robot can approach and grasp it. Exclusion also removes payload-versus-environment collision checking. After grasping, represent the payload as attached collision geometry when the selected stack supports it. If it does not, document the missing collision coverage and use payload-aware robot collision geometry, conservative clearance, and constrained transport routes.

Clearly identify the grasp mechanism:

- Use direct gripper-joint targets for a parallel-jaw gripper.
- Use `SurfaceGripper` for authored suction or magnetic attachment behavior.
- Label a fixed-joint attachment as an assisted grasp.
- For a strict contact-only task, do not move the object with pose writes, kinematic following, or a hidden attachment.

**Important**

Checkpoint: The object passes the grasp, lift, transport, and released-pose checks in the same run.

## Stage 8 (optional): Add ROS 2 planning and control

**Important**

Complete Stages 1–7 with native Isaac Sim control and satisfy the platform requirements listed in [Prerequisites](Robot_Setup.md) before this stage.

Add ROS 2 only after native direct-joint control passes. Choose one connection model:

| Path | Architecture | Start with |
| --- | --- | --- |
| ROS 2 Bridge | Publish joint states and receive commands through ROS 2 topics. MoveIt 2 and the controller run outside Isaac Sim. | [ROS 2 Joint Control: Extension Python Scripting](ROS_2.md), then [MoveIt 2](ROS_2.md). |
| In-process `ros2_control` | Host the standard Controller Manager inside Isaac Sim. Use a trajectory controller directly or connect MoveIt 2 through its `FollowJointTrajectory` action. | [ROS 2 Control](ROS_2.md). |

For in-process `ros2_control`, the USD drive determines the command interface:

- Stiffness above zero selects a position command interface.
- Damping without stiffness selects a velocity command interface.
- A drive with neither gain selects an effort command interface.
- A joint without a drive is state-only and cannot receive commands.

First command a known joint trajectory without MoveIt 2. If that succeeds, add MoveIt 2 and verify joint names, joint order, planning groups, controller names, and the `FollowJointTrajectory` action. When `use_sim_time` is enabled, publish `/clock`. The Controller Manager update rate cannot exceed the physics rate.

**Important**

Checkpoint: Joint-state feedback is current, a direct controller command moves the expected joints, and MoveIt 2 executes only after the direct ROS 2 control path passes.

## Troubleshooting by layer

Stop at the first failing checkpoint. Fix that layer before changing a later planner or task-policy layer.

| Symptom | Inspect first | Corrective action |
| --- | --- | --- |
| Robot collapses when you press **Play**. | Joint drives and gains. | Confirm that required joints have drives, then complete the zero-gain and **Snap to Limits** workflow. |
| Robot oscillates, moves violently, or produces NaN values. | Gains, velocity limits, timestep, and solver settings. | Reduce aggressive gains or targets, restore realistic velocity limits, and rerun the **Stress** tests. |
| **Snap to Limits** reports **Fail**. | Stiffness, damping, maximum force, and payload. | Tune the actuator and confirm that maximum force does not cap the drive. |
| **Snap to Limits** reports **Blocked**. | Self-collision and authored joint limits. | Diagnose with **Disable Self-Collisions**, then correct collision geometry or tighten the joint limit. |
| A direct joint command moves the wrong joint or no joint. | Articulation root, DOF names, and command indices. | Address joints by the articulation’s reported names and verify that each commandable joint has a drive. |
| IK fails in an empty scene. | Base frame, tool frame, reachability, and joint limits. | Visualize the commanded tool pose, verify frame names and units, and test a nearby nonsingular target. |
| Motion succeeds without obstacles but fails with them. | The selected collision representation and world synchronization. | Correct the selected collision representation, update the robot-root transform, synchronize obstacle transforms, and reduce excessive obstacle inflation. For [cuMotion](https://nvidia-isaac.github.io/cumotion/), check collision-sphere coverage. |
| Planning succeeds but trajectory tracking diverges. | Initial state, drive tracking, trajectory clock, and control rate. | Start from the planned state, reset the controller, pass absolute controller time, and rerun the gain tests at the execution timestep. |
| The tool reaches the cube but the cube does not lift. | Grasp frame, contact, mimic joints, force, friction, and object mass and collision geometry. | Align the physical grasp point, validate gripper closure, confirm the selected grasp mechanism is active, and verify the object has non-zero mass and a physics material with friction. |
| The held object causes avoidance or prevents placement. | Target-object filtering and carried-payload collision coverage. | Exclude the target during approach only when required. After grasping, use attached collision geometry when supported. Otherwise, document that the planner does not check payload-versus-environment collisions and enforce conservative payload-aware clearance. |
| Native control works but ROS 2 control does not. | Joint names, interfaces, controller state, and ROS graph. | Follow the Stage 8 diagnostic sequence ([Stage 8 (optional): Add ROS 2 planning and control](Robot_Setup.md)): list hardware interfaces and controllers, verify `/clock` and `ROS_DOMAIN_ID`, and test a direct trajectory before MoveIt 2. |
| MoveIt 2 plans but does not execute. | Controller name and action endpoint. | Confirm that the expected trajectory controller is active and exposes the configured `FollowJointTrajectory` action. |
| The first run appears to hang. | Asset download and material compilation. | Wait for asset and MDL loading to finish, then reproduce the controller problem after the scene is fully loaded. |

## Completion checklist

Before you reuse the robot in another manipulation task, confirm that:

- The saved USD contains the intended articulation, end effector, physics properties, and drives.
- Direct arm and gripper commands were validated before adding IK or planning.
- Gain results include the tested payload, timestep, limits, and solver configuration.
- The robot description, base frame, tool frame, and grasp point match the saved USD. When the selected stack uses collision avoidance, its collision representation also matches the saved USD.
- The chosen planner produces the correct output type and uses the appropriate executor.
- The task policy has convergence checks and timeouts for each phase.
- Success comes from recorded object pose and velocity measurements after grasp, lift, and release, using the predefined tolerances and durations.
- When ROS 2 is used, the ROS 2 joint names and command interfaces match the USD drives.

---

<!-- page: robot_setup_tutorials/tutorial_humanoid_workflow | Humanoid workflow: Train locomotion in AGILE and deploy in Isaac Sim -->

# Humanoid workflow: Train locomotion in AGILE and deploy in Isaac Sim

Use this five-stage tutorial series to bring a custom humanoid from a simulation-ready USD asset to a trained reinforcement learning (RL) locomotion policy and a deployment application. The series uses the Unitree H2 as the reference robot, AGILE as the reinforcement learning training framework, and Isaac Sim or Isaac ROS as the deployment framework.

The stages separate the asset, task wiring, Markov decision process (MDP), training, and deployment layers. Complete them in order. At the end of each stage, use the troubleshooting table and completion checklist to identify problems before they become harder to diagnose in the next layer.

## Learning objectives

By the end of this series, you can:

- Prepare and validate a humanoid USD for locomotion training.
- Add a custom humanoid and velocity-tracking task to AGILE.
- Explain how AGILE composes an MDP from commands, actions, observations, rewards, terminations, events, and curricula.
- Adapt every H2 environment configuration to another humanoid.
- Train a policy, interpret its learning curves, evaluate it, and export its artifacts.
- Deploy a policy through standalone Python in Isaac Sim or Isaac ROS Deploy.
- Identify whether a failure comes from the asset, task, MDP, training, or deployment layer.

## Prerequisites

- Use a Linux workstation with a compatible NVIDIA GPU, as required by AGILE.
- Obtain a humanoid URDF or USD with complete visual meshes, collision meshes, inertial properties, and joint limits.
- Learn the basic USD rigid-body, joint, drive, and articulation concepts in [Articulate a Basic Robot](Robot_Setup.md).
- Review the [Isaac Lab overview](https://isaac-sim.github.io/IsaacLab/main/index.html) and its introduction to [manager-based RL environments](https://isaac-sim.github.io/IsaacLab/main/source/tutorials/03_envs/create_manager_rl_env.html). AGILE builds on these Isaac Lab concepts.
- Understand the basic goal of RL training: improve a policy by collecting experience and maximizing expected cumulative reward.

**Important**

The commands and paths in this series use the Unitree H2 and the `Velocity-H2-History-v0` task. For another humanoid, replace the robot asset, joint and link names, actuator parameters, task registration, controlled joints, MDP terms, runner configuration, and deployment integration. Replacing only the H2 USD does not adapt the workflow to another robot.

## Common terms to know

| Term | Meaning |
| --- | --- |
| USD | Universal Scene Description, the format that stores the robot’s geometry, joints, physical properties, and other scene data. |
| Articulation | A set of rigid bodies connected by joints and simulated as one mechanism. |
| AGILE | The framework used in this tutorial to define humanoid tasks, train policies, and evaluate them. |
| Markov decision process (MDP) | The learning problem defined by observations, actions, rewards, commands, terminations, events, and curricula. |
| Observation and action | An observation is information provided to the policy; an action is the command the policy returns to the robot. |
| Actor and critic | The actor produces policy actions, while the critic estimates their long-term value during training. |
| Gymnasium task ID | The registered name that selects an environment and its training configuration, such as `Velocity-H2-History-v0`. |
| RSL-RL and PPO | RSL-RL is a reinforcement learning library used in AGILE, and proximal policy optimization (PPO) is the algorithm used to train the locomotion policy. |

## Tutorial stages

| Stage | Goal | Why it comes here | Continue when |
| --- | --- | --- | --- |
| Stage 1 | Prepare the humanoid USD. | The training configuration can only be correct when it describes the same physical robot as the USD. | The floating-base articulation and its recorded configuration values are trustworthy. |
| Stage 2 | Create a custom humanoid task in AGILE. | Registration connects the robot, environment, and learning runner before you design task behavior. | AGILE resolves the custom task ID to the intended robot, environment, and runner configurations. |
| Stage 3 | Configure and validate the locomotion MDP. | The MDP defines what the policy can sense and do, what behavior learning values, and when episodes end. | The environment passes deterministic structural and play-script checks. |
| Stage 4 | Train, evaluate, and export the policy. | Training is useful only after the robot and MDP are internally consistent. | Evaluation demonstrates command tracking and the run contains deployable artifacts. |
| Stage 5 | Deploy the policy. | Deployment must reproduce the observations, actions, actuators, and timing used during training. | The selected runtime reproduces the expected simulated locomotion behavior. |

## Tutorial pages

1. [Stage 1: Prepare the humanoid USD](Robot_Setup.md)
2. [Stage 2: Create a custom humanoid task in AGILE](Robot_Setup.md)
3. [Stage 3: Configure and validate the locomotion MDP](Robot_Setup.md)
4. [Stage 4: Train, evaluate, and export](Robot_Setup.md)
5. [Stage 5: Deploy the policy](Robot_Setup.md)

---

<!-- page: robot_setup_tutorials/tutorial_humanoid_workflow_prepare_usd | Stage 1: Prepare the humanoid USD -->

# Stage 1: Prepare the humanoid USD

A locomotion policy learns the dynamics represented by the training asset. Incorrect mass, inertia, collision, joint, or actuator properties therefore become part of the behavior the policy learns. Prepare and validate the USD before you encode the same robot in AGILE. Longer training cannot correct these errors; the policy instead adapts to the incorrect model.

This stage assumes nothing about what your robot’s manufacturer publishes. Where H2 has published actuator values, they are shown as a worked example, but every procedure here also works when the only information you have is the asset itself.

## Choose your starting point

Three assets can stand in for the humanoid in this stage, and which one you have changes only where you begin, not what you validate:

| Asset | When to use it |
| --- | --- |
| Shipped reference H2 | `Isaac/Robots/Unitree/H2/H2.usda`, included with Isaac Sim. The most convenient way to practice this stage against a known-good humanoid. Start at [Start from the reference H2 asset](Robot_Setup.md). |
| Your own humanoid URDF | The path most readers will follow for real work. Start at [Import a custom humanoid from URDF](Robot_Setup.md). |
| Robot Menagerie H2 | The asset the reference AGILE task trains on, retrieved by `fetch_h2_usd()` in Stage 2 rather than opened by hand. You do not prepare this one; see [What Stage 2 actually trains on](Robot_Setup.md). |

All three converge on the inspection, pose, gain, and validation sections that follow, which are the point of this stage.

## What Stage 2 actually trains on

The reference H2 task does not train with the USD that you open in Stage 1. Stage 2 calls `fetch_h2_usd()` to retrieve H2 from the AGILE Robot Menagerie, so edits to the shipped Isaac Sim asset do not affect the reference run.

Use Stage 1 to learn the validation process on an asset that you can inspect. For your own humanoid, point the Stage 2 robot configuration at the USD you validate here. That USD then becomes the training asset, and all the Stage 1 checks apply directly to it.

Keep these differences between the two H2 assets in mind:

- The Menagerie asset provides `collision_profile` and `hands` variant sets. Stage 2 selects `feet_only` and `none` respectively. The shipped asset provides only a `Physics` variant set. If your own robot uses variants, define their names and selections in its Stage 2 spawn configuration.
- The collider audit later in this stage teaches you how to verify collision coverage. The reference task uses the Menagerie asset’s selected colliders; your custom task uses the collision geometry in your own USD, so audit it before training.

**See also**

- [Simulating a dexterous hand in Isaac Sim](Robot_Setup.md) walks through the same inspect, collider, and gain-tuning workflow on a smaller asset.
- [Gain Tuner](Robot_Setup.md) is the reference for the tuning workflow and for the Sinusoidal and dt Sweep test modes that this stage does not use.
- [Rigging a Legged Robot for a Locomotion Policy](Robot_Setup.md) covers the general legged-robot case outside the humanoid context. Note that its temporary anchor is attached to the torso for pose capture; for gain testing, anchor the articulation root instead.

## Start from the reference H2 asset

Open `Isaac/Robots/Unitree/H2/H2.usda` from the **Content Browser**. The asset was generated from Unitree’s `h2_description` package by the URDF importer, so it already has the structure this workflow expects:

- The default prim is `H2`, and the articulation root is `/H2/Geometry/pelvis`.
- A `Physics` variant set carries `physics`, `physx`, `mujoco`, and `none` payloads. Check which variant is selected in the **Property** panel under **Variants** before you edit anything, and author physics edits into the payload layer backing that variant so that a later geometry update does not discard them.
- The robot is floating base. It contains no world fixed joint, which is what locomotion training requires.
- It has 31 revolute joints: six per leg (`hip_pitch`, `hip_roll`, `hip_yaw`, `knee`, `ankle_roll`, `ankle_pitch`), three waist joints, two head joints, and seven per arm.

Several properties still need your attention before training, and they are easy to miss because the asset opens and simulates without complaint:

| Property | State in the shipped asset | Action |
| --- | --- | --- |
| Drive stiffness and damping | Uniform `1000` and `10` on all 31 joints, which the runtime reports as `57295.8` and `573.0` in radian units. | Replace with per-group values. A single stiffness shared by a leg and a wrist is a placeholder rather than a tuned plant. A fresh URDF import authors `0` for both instead, so neither starting point gives you usable gains. See [Author the actuator gains](Robot_Setup.md). |
| Maximum joint velocity | The drive performance envelope is `inf`, but every joint still resolves a finite limit at runtime, from `20` rad/s at the hips and knees to `100.7` rad/s at the ankle roll. | Verify rather than add. Read the resolved limits back with the joint-properties snippet in [Deploy with Python scripting](Isaac_Lab.md) and confirm they match your hardware, instead of assuming the `inf` envelope means the drive is unbounded. |
| Effort limits | Authored per joint and mostly consistent with Unitree’s published values. | Spot-check against [H2 actuator gains](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/assets/robots/unitree_h2/h2_constants.py). Waist roll and pitch carry `180` N·m where Unitree publishes `120` N·m for the waist group, and shoulder pitch carries `120` N·m where the published arm group is `54` N·m. Confirm which applies to your hardware. |
| Armature and joint friction | Not authored; both resolve to zero. | Unitree publishes `armature = 0.01` for every actuated group. Author it here or set it in the AGILE actuator configuration in Stage 2, but do not set it in both places with different values. |
| Sensor and hand frames | Absent. The asset was built with fixed-joint merging enabled, so `imu_in_pelvis`, `imu_in_torso`, and the hand links the URDF declares are not present as prims. | The reference observation terms do not read an IMU prim, so this costs you nothing on the H2 path. If your own observation terms or deployment interface reference those frames by name, re-import from URDF with merging disabled rather than trying to recover them from this asset. |

**Note**

The head joints (`head_pitch_joint` and `head_yaw_joint`) carry drives in the asset but do not appear in Unitree’s published actuator groups. Decide deliberately whether the policy commands them, holds them, or leaves them to a randomized action, and record that decision for Stage 2.

## Import a custom humanoid from URDF

Follow [Importing a URDF](Importers_and_Exporters.md) and save the result as a USD asset. Three importer settings determine whether the asset is usable for locomotion training.

1. Set **Base Type** to **Mobile**. The default is **Source**, which defers to the source URDF; because H2 declares its floating base only in a commented-out block, importing H2 on the default authors a `/H2/Physics/root_joint` fixed joint between the root prim and the pelvis, which produces an articulation that cannot translate. A locomotion policy trained against a world-fixed root learns a plant that does not exist. Setting **Mobile** removes that joint and leaves only the fixed joints the URDF itself declares.
2. Enable **Allow Self-Collision** if your robot’s arms can reach its torso or legs. Without it, training can discover poses that pass limbs through the body.
3. Set **Robot Type** to **Humanoid** so the importer tags the asset for the robot schema that the robotics tools read.

**Note**

Fixed-joint merging is what separates the two starting points, and you do not have to do anything to get it right from the GUI. The import dialog does not expose the option and the importer does not merge by default, so a GUI import preserves the sensor and inertial frames the URDF declares. For H2 that means a fresh import keeps `imu_in_pelvis` and `imu_in_torso` as plain `Xform` frames, and keeps `left_hand_link` and `right_hand_link` as rigid bodies, while the shipped asset was built with merging enabled and contains none of them. The reference H2 observation terms do not read an IMU prim, so preserve these frames only if your own observation terms or your deployment interface reference them by name. If you script the import instead, leave `merge_fixed_joints` at its default of `False` while you validate.

**`H2.urdf` selected with **Allow Self-Collision** enabled, **Robot Type** set to **Humanoid**, and **Base Type** set to **Mobile**.**

The importer writes USD Asset Structure 3.0: a thin root layer over `payloads/base.usda` for geometry and a `Physics` variant set over the physics payloads. Author gains and limits into the physics payload so that geometry updates from your CAD or URDF source do not discard your tuning.

A fresh import is structurally sound but not yet trainable. Importing H2 with the settings above gives 31 revolute joints, 34 rigid bodies, 23 colliders, and a single articulation root on `pelvis`, which matches what Stage 2 expects. What it does not give you is the actuator model:

| After a fresh import | What you get | What to do before Stage 2 |
| --- | --- | --- |
| World fixed joint | `/H2/Physics/root_joint` unless **Base Type** is **Mobile** | Confirm no world fixed joint survives. The hand fixed joints the URDF declares are fine. |
| Drive stiffness and damping | `0` and `0` on every joint | Author per-group gains. An undriven articulation collapses the moment you press **Play**. |
| Max force | Taken from the URDF `effort` attributes | Reconcile against the manufacturer’s published spec. H2’s URDF and Unitree’s published groups disagree on the arms: `130` against `54` N·m at shoulder pitch, and `10` against `25` N·m at the wrists. |
| Armature, joint friction, and drive velocity | Unauthored | Decide whether they live in the USD or in the Stage 2 actuator configuration, and set them in one place only. |
| Sensor and hand frames | Preserved when fixed-joint merging is disabled | Keep them if Stage 2 observations or your deployment interface reference them by name. |

## Inspect the articulation

Inspect the imported or library asset before you touch drives. Each of these catches a class of failure that is expensive to diagnose after training starts.

1. Enable collider visualization with **Eye** > **Show by Type** > **Physics** > **Colliders** > **All** and confirm every contact surface has geometry. Rigid-body colliders draw green and static colliders draw magenta, so magenta on a robot you expect to be dynamic means the physics has not resolved and you are looking at the wrong thing.
2. Enable joint visualization with **Eye** > **Show by Type** > **Physics** > **Joints** and confirm each axis points where you expect. A reversed axis trains a policy that drives the joint the wrong way, and the symptom appears only at deployment.
3. Open **Window** > **Robot Inspector** and confirm every moving link has plausible mass, center of mass, and inertia. Zero or default inertia on a limb is a common URDF export defect. The **Tree** hierarchy mode is easier to scan than the stage when payloads spread prims across layers.
4. Confirm the asset uses meters, kilograms, seconds, radians, and newtons in its source data.
5. Confirm the joint axes, position limits, velocity limits, and effort limits match the robot.
6. Confirm exactly one articulation root exists, on the root link. On H2 that is `/H2/Geometry/pelvis`. Do not attach the humanoid to the world with a fixed joint for locomotion training.
7. Confirm joint and link names are stable and unique. You reference these names in the AGILE robot and task configurations, and renaming them later invalidates a trained policy.

**Collider visualization on the imported H2. Convex hulls cover the torso, thighs, and feet, while the shin is represented only by the thin rod at the knee.**

Do not read “has colliders” as “has the right colliders.” The imported H2 puts collision on 23 of its 34 rigid-body links, and the shipped asset on 21 of 32; the two extra links in the imported asset are `left_hand_link` and `right_hand_link`, which merging removes. That sounds complete until you look at what the shapes are. Most links carry a convex hull of their visual mesh, but the URDF also ships two crude primitive stand-ins per leg:

| Link | Collider | What to check |
| --- | --- | --- |
| `.*_ankle_pitch_link` | Convex hull mesh | This is the foot, and it is the contact surface that matters most for locomotion. The ankle *roll* link carries no collider, so do not look for the foot there. |
| `.*_knee_link` | Cylinder, `0.35` m long and `0.025` m radius | A 5 cm-diameter rod is a placeholder for the shin, not a representation of it. If your task rewards or terminations depend on shin contact, replace it. |
| `.*_hip_roll_link` | Sphere, `0.05` m radius | A 10 cm ball at the hip. Adequate for self-collision rejection, poor for anything that contacts the thigh. |

Eleven links carry no collider at all in both assets: `.*_hip_pitch_link`, `.*_ankle_roll_link`, `.*_wrist_pitch_link`, `.*_wrist_roll_link`, `waist_yaw_link`, `waist_roll_link`, and `head_pitch_link`. None of them is at the end of a chain, so the robot has no uncovered extremity, but the gaps are not all the same size: the hip pitch, ankle roll, and head pitch are single uncovered links between two covered ones, while the waist and each wrist have two uncovered links in a row. Walk your own robot’s chains the same way and confirm where the gaps fall rather than assuming the count is enough.

**Note**

If you audit the asset with a script rather than the viewport, traverse instance proxies. Both H2 assets store their geometry as USD instances, so a plain `Usd.Stage.Traverse()` walks past the prototypes and reports 4 colliders instead of 23. Use `Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())` and confirm the count matches what collider visualization draws before you conclude that geometry is missing.

**Warning**

Do not transform the asset’s root prim directly. Both H2 assets carry a `Physics` variant set on that prim, and authoring over it can clear the variant selection, which silently removes every joint and articulation root from the stage while the robot still looks correct in the viewport. Parent the asset under your own Xform and move that instead. If the physics disappears, check the variant selection in the **Property** panel under **Variants** before anything else.

## Author the standing pose

This is the pose the asset holds when you open it and the posture every check in this stage is measured against, so it should be a posture the robot can hold. Unitree’s published home keyframe places the H2 base at `1.03` m with the following joint positions. USD joint positions in the GUI are degrees, while the published values and AGILE configuration are radians. Joint names below use the `.*` wildcard, as the AGILE configuration does, so `.*_knee_joint` covers both `left_knee_joint` and `right_knee_joint`; in the GUI you set each side individually.

| Joint | Radians | Degrees | Notes |
| --- | --- | --- | --- |
| `.*_hip_pitch_joint` | `-0.25` | `-14.32` | Slight forward lean at the hip. |
| `.*_knee_joint` | `0.50` | `28.65` | Bent knee; keeps the leg off its limit. |
| `.*_ankle_pitch_joint` | `-0.25` | `-14.32` | Levels the foot under the bent knee. |
| `.*_shoulder_pitch_joint` | `0.35` | `20.05` |  |
| `.*_elbow_joint` | `0.87` | `49.85` |  |
| `left_shoulder_roll_joint` | `0.18` | `10.31` | Mirrored, so the sign differs per side. |
| `right_shoulder_roll_joint` | `-0.18` | `-10.31` | Mirrored, so the sign differs per side. |
| All remaining joints | `0.0` | `0.0` | Includes waist, head, wrists, and yaw and roll of the hips. |

A drive target is not a start state. The drive pulls the joint toward its target once simulation begins, so a robot that only has targets authored springs into the pose from wherever the joints happen to sit. Author the pose as state as well:

1. Select the actuated joints, right-click, and choose **Add** > **Physics** > **Joint State Angular**. This applies `PhysicsJointStateAPI:angular`, which exposes `state:angular:physics:position` and `state:angular:physics:velocity`. Both are in degrees and degrees per second, matching the drive attributes rather than the radian values in your AGILE configuration.
2. Set **Position** to the pose value and **Velocity** to `0` on every actuated joint. PhysX applies joint state at the first step, which is what makes it the start state.
3. Set the matching **Target Position** on each angular drive, and **Target Velocity** to `0`, so the drive holds the pose it starts in rather than pulling away from it.

You can edit both sets of values in one place with **Tools** > **Robotics** > **Joint Inspector**, which exposes **State Position** and **State Velocity** alongside **Target Position** and **Target Velocity**.

**H2 holding the published home pose. The stance is shallow by design: the hips, knees, and ankles carry just enough bend to unlock the legs while keeping the torso upright.**

**Important**

The pose you author here governs the asset in Isaac Sim, not the training reset. Once you reach Stage 2, the `init_state` block on the AGILE articulation configuration is what determines the spawn and per-episode reset pose, and the reference H2 task uses a shallower crouch than Unitree’s published keyframe. Treat this pose as the validated starting point you carry into Stage 2, and expect to reconcile the two rather than assuming the USD values reach training.

**Tip**

If you would rather capture a pose the robot settles into than type one in, anchor the robot with a temporary fixed joint on the articulation root, uncheck **Reset Simulation on Stop** in **Edit** > **Preferences** > **Physics**, play until the pose looks right, and stop. The settled state is left on the joints, so save the layer, delete the fixed joint, and re-enable **Reset Simulation on Stop**. Run it twice to confirm the pose survives a reset.

## Author the actuator gains

Neither starting point gives you usable gains. A fresh import authors `0` stiffness and `0` damping, so the articulation collapses on **Play**. The shipped asset authors a uniform `1000` and `10` across a 16 kg leg chain and a wrist, which holds any pose you give it like a statue and teaches the policy an actuator that does not exist. Both need replacing with per-group values.

### Anchor the robot before you test anything

Do this first. Every gain test below plays the timeline, and the robot is floating base, so an unanchored humanoid falls for the whole duration of the test and every number you read back describes a robot in free fall rather than a robot tracking a target.

1. Add a temporary fixed joint between the world and the **articulation root** (`/H2/Geometry/pelvis`). Anchor the root itself rather than the torso or waist: an anchor higher up leaves the waist joints free between the anchor and the legs, so the leg joints are tested against a base that still moves, and the waist joints carry a load they would not carry in free flight.

   **The anchor with **Body 0** left empty so it binds to the world, and **Body 1** set to `/H2/Geometry/pelvis`.**

2. Remove or deactivate the ground plane for the duration of the tests, if your stage has one. Floor contact reports as `BLOCKED` in Snap to Limits, which masks real results. A bare `H2.usda` has no ground plane, so there may be nothing to remove.

**Warning**

Delete the temporary fixed joint before you save the asset for training. A world-fixed root that survives into Stage 2 produces a robot that trains standing in place and appears to learn nothing.

### Understand what the gains do

A PhysX position drive is a spring-damper. The force it applies is

\[F = K_p \, (\theta_{target} - \theta) + K_d \, (\dot{\theta}_{target} - \dot{\theta})\]

where \(K_p\) is stiffness and \(K_d\) is damping. Their ratio sets how the joint answers a new target:

| Regime | Behavior | Cause |
| --- | --- | --- |
| Underdamped | Overshoots and oscillates before settling. | Stiffness is high relative to damping. |
| Critically damped | Reaches the target quickly without overshooting. | Stiffness and damping are balanced. |
| Overdamped | Approaches the target slowly without overshooting. | Damping is high relative to stiffness. |

Aim for near-critical damping. Oscillation or overshoot means raise damping or lower stiffness; a joint that creeps toward its target means raise stiffness or lower damping.

### Find stable gains for your robot

Open **Tools** > **Robotics** > **Gain Tuner** and select the robot in the **Robot** dropdown. If the panel shows an **ADD ROBOT SCHEMA** button instead of a joint table, the asset has no Robot Schema; apply it first, since the tool reads the schema’s joint list. Work one joint group at a time on the **Gain Settings** tab, starting with the heaviest chain, because a leg that is stable will not be destabilized by a wrist but the reverse is not true. For each group, apply the position-drive heuristic from [Tuning Workflow](Robot_Setup.md):

1. Set damping to `0` and raise stiffness until the joint converges near its target. Without the derivative term you can see the stiffness response on its own.
2. Reduce the stiffness by one order of magnitude.
3. Add damping one order of magnitude below the stiffness. This baseline should not overshoot. Reduce damping further if you want a faster response.
4. Fine-tune both around that baseline for stability, response time, and overshoot.

Evaluate each iteration on the **Test Gains** tab with **Test Mode** set to **Step Function**, which drives sudden position changes and is the closest analogue to how a policy issues targets during training. Enable **Test** for the joints in the group, give them the same **Sequence** so they run together, and click **Run Test**, which starts the timeline when the simulation is not already playing. Read the result in **Charts**.

**A Step Function run on the left leg. The square wave is the command and the curves are the observed positions, so the gap between them is the tracking error that **Test Information** reports as peak and RMS.**

**Tip**

If you have no reference values at all, switch the **Controller Gains** form to **Natural Frequency / Damping Ratio**. You then specify a target natural frequency in Hz and a dimensionless damping ratio, where \(\zeta = 1.0\) is critically damped, and Gain Tuner converts them to stiffness and damping using the joint’s effective inertia. That is often easier to reason about than an absolute stiffness, because a frequency and a damping ratio mean the same thing on a hip as on a wrist. The conversion needs inertia, so play the timeline first, and note that it uses the home configuration.

### Start from published values when they exist

Manufacturer gains encode the real actuator rather than a guess, so use them as your starting point and validate rather than tune from zero. A robot of similar size, joint count, and actuator class can also provide initial values, but treat those as a first guess and run the same tests.

Unitree publishes [H2 actuator gains](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/assets/robots/unitree_h2/h2_constants.py) in radian SI. Gain Tuner shows revolute joints in degrees under PhysX and radians under Newton, so the joint table columns read `Stiffness / Kp (deg)` and `Damping / Kd (deg)`. Convert stiffness \(S\) and damping \(D\) with:

\[S_{deg} = S_{rad} \times \frac{\pi}{180} \qquad D_{deg} = D_{rad} \times \frac{\pi}{180}\]

Enter `effort_limit` in the `Max Force` column with no conversion. The PhysX values for the published H2 groups are:

| Joint group | Stiffness (rad) | Damping (rad) | Stiffness (deg) | Damping (deg) | Max Force (N·m) |
| --- | --- | --- | --- | --- | --- |
| `hip_pitch`, `hip_roll`, `hip_yaw`, `knee` | 200.0 | 4.0 | 3.491 | 0.0698 | 360 |
| `waist_yaw`, `waist_roll`, `waist_pitch` | 150.0 | 3.0 | 2.618 | 0.0524 | 120 |
| `shoulder_*`, `elbow`, `wrist_roll` | 40.0 | 2.0 | 0.698 | 0.0349 | 54 |
| `ankle_roll` | 40.0 | 2.0 | 0.698 | 0.0349 | 19 |
| `ankle_pitch` | 40.0 | 2.0 | 0.698 | 0.0349 | 66 |
| `wrist_pitch`, `wrist_yaw` | 20.0 | 1.0 | 0.349 | 0.0175 | 25 |

Multi-select each joint group in the table and enter the values. Then set **Save Target** to the physics payload layer and press **Save**. The dropdown lists every `payloads/Physics/*.usda` layer on the stage and defaults to the neutral `physics.usda`; choose the layer backing the variant you are working in if you want the edit to be backend-specific.

**Gain Tuner after the published groups are entered. **Max Joint Velocity** reads `inf` for every joint because that column reports the drive performance envelope rather than the limit the joint resolves at runtime.**

**Important**

These USD gains are not the plant the policy ultimately learns. Isaac Lab and AGILE apply the actuator configuration from the task at runtime, overriding the drive values in the USD. Author them here so the asset is correct in isolation and so the Gain Tuner tests below are meaningful, then carry the same numbers into the Stage 2 actuator groups. If the two disagree, the task configuration wins.

**Note**

Published gains are tracking gains for the policy loop, not static-hold gains. A Step Function run on H2’s left leg with Unitree’s values reports a peak error of `32.7` degrees at the hip pitch, `15.5` at the knee, and `34.0` at the ankle pitch, and if you press **Play** with the pose as the target and no policy running, the robot sags and folds rather than holding it. At `200` N·m/rad the knee needs a large tracking error before it produces the torque gravity demands. That is expected and is not a reason to raise the gains. The shipped asset’s uniform `1000` in degree units is roughly `57000` N·m/rad, which is why it holds any pose like a statue, and why it is a poor starting point for training.

## Validate the drives

Once a group tracks acceptably, use the remaining test modes to catch authoring mistakes rather than to search for better gains. A unit conversion that is off by the factor of 57.3 between radians and degrees, a missing max force, or reversed joint bodies all surface here as failures across nearly every joint at once.

Keep the anchor and the removed ground plane from [Anchor the robot before you test anything](Robot_Setup.md) in place for these tests, for the same reason.

1. Run **Snap to Limits** across the actuated joints. It commands each joint to its lower limit, holds, then commands the upper limit, so it verifies that gains, limits, and collision geometry agree.

   **Snap to Limits results per joint, with the settling time and the mean and maximum error at each limit.**

2. Run **Stress** last. It drives joints with extreme random commands and exposes solver instabilities of the kind that aggressive reinforcement learning exploration produces.

3. Delete the temporary fixed joint, and restore the ground plane if you removed one.

Read the per-joint verdicts precisely:

| Result | Meaning |
| --- | --- |
| `PASS` | Both limits were reached within tolerance. |
| `FAIL` | The limit was not reached and the joint was still moving. This points at gains or dynamics. |
| `BLOCKED` | The limit was not reached and the joint stalled, typically against self-collision or another physical constraint. |

**Note**

Expect a mixed result on H2 and read it correctly. Snap to Limits with Unitree’s published gains passes 13 of 31 joints; the rest report `BLOCKED` or `FAIL`. That is not an authoring error, for the same reason the Step Function errors above are large.

To separate contact blocking from insufficient torque, run the test again with **Disable Self-Collisions During Test**. On H2 the two runs differ by a single joint, which says the limiting factor is torque rather than contact. **Disable Velocity Limits During Test** isolates the velocity ceiling the same way. What should worry you instead is a joint that fails while its mirror twin passes, or one whole side of the robot failing at once.

**Tip**

If joints go unstable near their limits rather than simply failing to reach them, select **PhysicsScene** in the **Stage** panel and raise **Time Steps Per Second** to `120` before you change any gains.

## Validate the physical model

The sections above cover the static properties and the drives in isolation. Confirm the dynamic behavior of the whole robot before you configure the training task:

1. Restore the ground plane, place the robot above it, press **Play**, and confirm that it falls and settles without exploding, tunneling through the ground, or developing persistent contact jitter.
2. Exercise each joint through a conservative range in **Tools** > **Robotics** > **Joint Inspector** and confirm that its direction, limit, and reported state are correct.
3. Confirm the robot is floating base with no world fixed joint remaining, and that exactly one articulation root exists on the root link.
4. Read the position, velocity, and effort limits back at runtime rather than trusting the authored attributes. On H2 the drive performance envelope reports an infinite velocity while the joints resolve finite limits, so the authored value and the effective value disagree.
5. Confirm the drive stiffness and damping are the per-group values you authored rather than a uniform value repeated across every joint.

**The H2 articulation loaded and holding its standing pose on a ground plane in Isaac Sim.**

## Record the Stage 2 inputs

The USD is only one part of the training model. Record the following values while their meaning is visible in Isaac Sim. In Stage 2, you encode them in the AGILE robot configuration; in Stage 3, you reference the same names and frames from MDP terms. The H2 values are given as a worked example; substitute your own robot’s names throughout.

| Record | H2 reference value |
| --- | --- |
| USD path and articulation root prim | `Isaac/Robots/Unitree/H2/H2.usda`, root `/H2/Geometry/pelvis`. Record the path to *your* asset here; the reference task supplies its own with `fetch_h2_usd()` instead of taking a path. |
| Root link, foot links, and fall-termination links | Root `pelvis`; feet `left_ankle_pitch_link` and `right_ankle_pitch_link`, which are the links that carry the foot colliders; termination contacts on `pelvis` and `torso_link` |
| Ordered joint names and the controlled subset | 31 revolute joints; the reference task controls 14 (12 leg joints plus `waist_roll_joint` and `waist_pitch_joint`). Read the order back from the articulation rather than from the URDF, using the joint-order snippet in [Debugging](Isaac_Lab.md): H2 resolves breadth-first, starting `left_hip_pitch_joint`, `right_hip_pitch_joint`, `waist_yaw_joint`, `left_hip_roll_joint`, which is not the declaration order. |
| Default standing root pose, joint positions, and joint velocities | Base at `1.03` m with the joint positions in [Author the standing pose](Robot_Setup.md), and all joint velocities zero. The reference AGILE task overrides these in `init_state` with a shallower crouch at `1.015` m; carry your values into Stage 2 deliberately rather than assuming they apply. |
| Position, velocity, and effort limits | All three resolve at runtime; record the resolved values, not the authored attributes |
| Actuator stiffness, damping, armature, friction, saturation, and expected control delay | Published groups in [Author the actuator gains](Robot_Setup.md); `armature = 0.01` per group, and friction unauthored in both assets |
| IMU and other sensor frames used to produce policy observations | `imu_in_pelvis` and `imu_in_torso` if you imported from URDF with fixed-joint merging disabled. The shipped asset contains neither, so record the link you will attach an IMU to instead. |

Do not infer these values from the H2 example for another robot. The names determine which simulated bodies and joints an MDP term resolves, while the physical values determine the dynamics the policy experiences.

## Troubleshooting by layer

| Symptom | Likely layer | Check |
| --- | --- | --- |
| The robot explodes or develops persistent jitter. | Scale, inertia, or collision geometry. | Check units, small or invalid inertias, initial interpenetration, self-collision, and solver settings. |
| The robot falls through or floats above the ground. | Collision geometry. | Confirm that the feet and ground have enabled colliders and compatible collision groups. |
| A joint moves in the wrong direction or beyond the expected range. | Joint definition. | Check the joint bodies, axis, local frames, limits, and unit conversion. |
| The robot cannot fall freely. | Articulation structure. | Remove world-fixed joints and confirm that one articulation root represents the floating base. |
| A later AGILE term cannot find a link or joint. | Naming contract. | Record the resolved articulation names, not display labels or URDF names that changed during import. |
| The robot looks correct but has no joints or articulation root. | Variant selection. | Confirm the `Physics` variant is still selected on the asset’s root prim. Authoring a transform over that prim can clear it. |
| Colliders draw magenta instead of green. | Physics resolution. | Magenta means static. The links are not resolving as rigid bodies, so check the variant selection and the payload before you trust any collider or mass reading. |
| A script reports far fewer colliders than collider visualization draws. | Traversal. | Traverse instance proxies with `Usd.TraverseInstanceProxies()`; the geometry is instanced. |
| The robot springs into its pose when simulation starts. | Joint state. | Drive targets alone are not a start state. Author `PhysicsJointStateAPI` position and velocity too. |
| Nearly every joint fails Snap to Limits at once. | Gain authoring. | Check the radian-to-degree conversion and confirm **Max Force** is set on every drive. |

## Completion checklist

- The USD contains one validated floating-base articulation.
- Mass, inertia, collision, joint-axis, and joint-limit values are physically credible.
- Contact surfaces that your task depends on carry collision geometry that represents them, not a placeholder primitive.
- The robot falls and settles without unstable contacts.
- Every joint moves in the expected direction and respects its limits.
- Joint and link names are stable and unique.
- The standing pose is authored as joint state, not only as drive targets.
- Drive stiffness, damping, and max force are authored per joint group rather than uniformly.
- The temporary fixed joint used for gain testing is deleted.
- The Stage 2 input list records the asset, pose, actuator, joint, link, and sensor values.

Continue with [Stage 2: Create a custom humanoid task in AGILE](Robot_Setup.md).

---

<!-- page: robot_setup_tutorials/tutorial_humanoid_workflow_create_task | Stage 2: Create a custom humanoid task in AGILE -->

# Stage 2: Create a custom humanoid task in AGILE

In this stage, connect the robot definition from Stage 1 to an AGILE environment and an RSL-RL training runner, the reinforcement learning library AGILE trains with. This wiring gives AGILE a stable task ID, but it does not yet make the MDP correct for your robot. Stage 3 examines and validates every environment component.

## Install AGILE

AGILE is a framework for developing humanoid locomotion and loco-manipulation behaviors with RL. It builds on Isaac Lab’s manager-based environments and adds humanoid tasks, training and evaluation workflows, pretrained policies, and deployment tools.

Follow [Getting Started: Installation](https://nvidia-isaac.github.io/WBC-AGILE/getting-started.html#installation) to get started with AGILE.

## Play with AGILE

Run one known policy before you modify AGILE to preview the expected result in the visualizer.

```bash
uv run scripts/eval.py --task Velocity-G1-History-v0 \
    --checkpoint agile/data/policy/velocity_g1/unitree_g1_velocity_history_state_dict.pt \
    --viz kit
```

See [Pre-trained Policies: Usage](https://nvidia-isaac.github.io/WBC-AGILE/pretrained-policies.html#usage) for all available policies and supported checkpoint formats.

## Understand an AGILE task

An AGILE task is a chain of configuration choices. Each layer answers a different question:

```text
robot configuration
        |
        |  Which USD, pose, joints, and actuators represent the robot?
        v
environment configuration
        |
        |  Which scene and MDP terms define the learning problem?
        v
Gymnasium task registration
        |
        |  Which stable task ID selects that environment?
        v
RSL-RL runner configuration
        |
        |  How does the learning algorithm collect and optimize experience?
        v
training run
```

Keeping these layers separate lets multiple tasks reuse one robot and lets one environment pair with different learning configurations. Use [Task System: Directory Structure](https://nvidia-isaac.github.io/WBC-AGILE/tasks.html#directory-structure) as the file-layout reference. For H2, the chain is implemented by:

```text
agile/rl_env/
|-- assets/
|   `-- robots/
|       `-- unitree_h2.py
`-- tasks/
    `-- locomotion/
        `-- h2/
            |-- __init__.py
            |-- velocity_history_env_cfg.py
            `-- agents/
                `-- rsl_rl_ppo_cfg.py
```

## Robot configuration

Create a robot configuration under `agile/rl_env/assets/robots/`. Stage 1 produced the necessary source values; this step encodes them so every environment can spawn the same physical model.

Define:

- The USD path and articulation spawn properties.
- The default root pose, joint positions, and joint velocities.
- Stable joint-name groups for the legs, waist, arms, head, and feet.
- Foot links and links that indicate a fall on contact.
- Actuator groups, position and velocity limits, gains, armature, friction, saturation effort, and delay.

The H2 file first gives important joints and links stable names:

```python
LEG_JOINT_NAMES = [".*_hip_.*_joint", ".*_knee_joint", ".*_ankle_.*_joint"]
WAIST_JOINT_NAMES = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM_JOINT_NAMES = [".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"]
HEAD_JOINT_NAMES = ["head_pitch_joint", "head_yaw_joint"]
FEET_LINK_NAMES = ["left_ankle_pitch_link", "right_ankle_pitch_link"]
DEFAULT_PELVIS_HEIGHT = 0.915
```

These values connect the robot definition to the rest of the task. `LEG_JOINT_NAMES` contributes the 12 leg joints to the controlled set, which Stage 3 completes by adding `waist_roll_joint` and `waist_pitch_joint` for 14 controlled joints in total. `FEET_LINK_NAMES` identifies the bodies used by contact-based terms, and `DEFAULT_PELVIS_HEIGHT` supplies the standing-height reference for spawning, rewards, and terminations. Update each value from the Stage 1 USD, then verify and record the order in which the joint expressions resolve.

H2 then separates its motors by mechanical role. For readability, this excerpt names the actuator mapping `h2_actuators`; the AGILE source places the same mapping directly inside the articulation configuration. The leg group illustrates the parameters that connect an actuator model to the MDP:

```python
h2_actuators = {
    "legs": DelayedDCMotorCfg(
        ...,
        joint_names_expr=[
            ".*_hip_yaw_joint",
            ".*_hip_roll_joint",
            ".*_hip_pitch_joint",
            ".*_knee_joint",
        ],
        saturation_effort=360.0,
        min_delay=MIN_DELAY_PHY_STEPS,
        max_delay=MAX_DELAY_PHY_STEPS,
    ),
    "feet": DelayedDCMotorCfg(...),
    "waist": DelayedDCMotorCfg(...),
    "arms": DelayedDCMotorCfg(...),
    "head": DelayedDCMotorCfg(...),
}
```

`joint_names_expr` assigns each joint to an actuator group. The omitted H2 fields provide per-joint effort and velocity limits, stiffness, damping, and armature. `saturation_effort` caps the motor model, while `min_delay` and `max_delay` randomize command latency from zero to four physics steps. H2 uses separate groups because its feet, waist, arms, and head have different limits, gains, and delay behavior. Carry the measured values from Stage 1 into the corresponding custom groups instead of applying one motor model globally.

Finally, the articulation configuration combines the asset, initial state, and actuator groups:

```python
H2_DELAYED_DC_MOTOR = NestedRigidBodyArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        ...,
        usd_path=H2_USD_PATH,
        variants={"collision_profile": "feet_only", "hands": "none"},
        activate_contact_sensors=True,
    ),
    soft_joint_pos_limit_factor=0.9,
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, DEFAULT_PELVIS_HEIGHT + 0.1),
        joint_pos={
            ".*_hip_pitch_joint": -0.10,
            ".*_knee_joint": 0.30,
            ".*_ankle_pitch_joint": -0.20,
        },
        joint_vel={".*": 0.0},
    ),
    actuators=h2_actuators,
)
```

`usd_path` selects the asset. On the reference H2 path it is not a file you prepared: `fetch_h2_usd()` retrieves H2 from the AGILE Robot Menagerie, as [What Stage 2 actually trains on](Robot_Setup.md) explains. Point `usd_path` at your own USD when you substitute your own humanoid. The H2 `variants` selection requests feet-only collision and omits hands, which are variant sets the Menagerie asset defines; a USD you prepared yourself will have whatever variant sets you authored, or none. `activate_contact_sensors` enables the signals used later by contact terms. `soft_joint_pos_limit_factor=0.9` keeps the training limit inside the hard USD limit, leaving a safety margin.

`init_state` is what determines the spawn and per-episode reset pose, and it overrides the pose authored in the USD. The values here are a shallower crouch than Unitree’s published home keyframe that Stage 1 authors, so reconcile the two deliberately rather than assuming your USD pose carries through. Whichever you choose, the initial root height and crouch must produce a collision-free pose before training begins.

The robot configuration describes the simulated robot that receives policy actions. If its initial pose, actuator model, or limits disagree with the USD or later deployment runtime, the policy learns against the wrong dynamics.

## Environment configuration

Complete the Gymnasium task registration and RSL-RL runner configuration below, then use [Stage 3](Robot_Setup.md) to configure and validate the environment’s MDP components.

## Gymnasium task registration

Create the task directory and register its Gymnasium environment. The H2 task uses this registration:

```python
import gymnasium as gym

from . import agents

gym.register(
    id="Velocity-H2-History-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_history_env_cfg:H2LowerVelocityHistoryEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:H2VelocityHistoryPpoRunnerCfg",
    },
)
```

The important fields have distinct responsibilities:

- `id` is the public task name passed to `--task`. It must be unique and stable because training logs, evaluation commands, and exported bundles use it.
- `env_cfg_entry_point` selects the environment configuration class. For H2, it selects `H2LowerVelocityHistoryEnvCfg`, which composes the scene and all MDP managers.
- `rsl_rl_cfg_entry_point` selects the RSL-RL runner configuration. It controls the policy network, proximal policy optimization (PPO) algorithm, rollout length, save interval, symmetry augmentation, and experiment naming.
- Imports in parent `__init__.py` files are intentional side effects. Importing the task package executes its `gym.register` call, making the task ID visible before a script asks Gymnasium to create it.

Follow [Adding a New Task](https://nvidia-isaac.github.io/WBC-AGILE/tasks.html#adding-a-new-task) for the exact directory creation and parent-import procedure.

## RSL-RL runner configuration

The H2 runner begins with the rollout, training, checkpoint, and output settings:

```python
@configclass
class H2VelocityPpoRunnerCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    num_steps_per_env = 24
    max_iterations = 50_000
    save_interval = 250
    experiment_name = "velocity_h2_lower"
    run_name = "velocity_h2_lower"
    empirical_normalization = False
    ...
```

`num_steps_per_env=24` is the rollout length collected from every parallel environment before each PPO update. `max_iterations` bounds the run and `save_interval` controls raw checkpoint cadence. `experiment_name` chooses the log directory; `run_name` identifies this configuration within it. Change both for the custom humanoid so its outputs cannot be mistaken for H2 results. Keep the seed and normalization choice fixed for the first comparison.

The policy configuration sizes the actor that will be deployed and the larger critic used only during training:

```python
policy = RslRlPpoActorCriticCfg(
    init_noise_std=1.0,
    actor_hidden_dims=[256, 256, 128],
    critic_hidden_dims=[512, 256, 128],
    activation="elu",
)
```

H2 uses a `256, 256, 128` actor and a `512, 256, 128` critic because the critic processes privileged observations. `init_noise_std` controls initial exploration, and `activation` selects the nonlinearity. Keep this network for the first baseline; change it only after the environment learns and a measured capacity or optimization problem motivates the change.

The PPO block defines the update behavior and the H2-specific symmetry augmentation:

```python
algorithm = RslRlPpoAlgorithmCfg(
    ...,
    clip_param=0.2,
    learning_rate=1.0e-3,
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    symmetry_cfg=RslRlSymmetryCfg(
        use_data_augmentation=True,
        use_mirror_loss=False,
        data_augmentation_func=lr_mirror_H2,
    ),
)
```

`clip_param` limits each policy update, `learning_rate` controls its step size, and `gamma` and `lam` set the return and advantage horizons. `desired_kl` is the target used by the adaptive schedule in the full H2 configuration. The symmetry function is the parameter most likely to require immediate replacement: `lr_mirror_H2` assumes H2’s observation and action order, so it is invalid for a custom ordering until a custom mirror mapping is verified.

The history task inherits those settings and changes its output identity:

```python
@configclass
class H2VelocityHistoryPpoRunnerCfg(H2VelocityPpoRunnerCfg):
    experiment_name = "velocity_h2_history"
    run_name = "velocity_h2_history"
    wandb_project = "Velocity-H2-History"
```

Use the complete H2 class in `agile/rl_env/tasks/locomotion/h2/agents/rsl_rl_ppo_cfg.py` when creating the custom runner. The excerpts above show only the parameters you are likely to change; the rest should stay at the H2 baseline. The [Algorithms: PPO](https://nvidia-isaac.github.io/WBC-AGILE/algorithms.html#ppo) section explains the algorithm AGILE integrates, while Stage 4 covers training-time diagnosis.

## Troubleshooting by layer

| Symptom | Likely layer | Check |
| --- | --- | --- |
| AGILE does not recognize the task ID. | Package registration. | Check the exact `id` and confirm that every parent `__init__.py` imports the child task package. |
| The task ID exists but loads the wrong class. | Gymnasium registration. | Check both entry-point module paths and class names for stale H2 references. |
| The robot fails while the environment initializes. | Robot configuration. | Check the USD path, articulation prim, joint expressions, actuator coverage, and default pose. |
| Training writes into the H2 log directory. | Runner configuration. | Replace `experiment_name` and `run_name` in the custom RSL-RL runner class. |
| Left-right augmentation maps unrelated joints. | Runner symmetry. | Replace or disable `lr_mirror_H2` until a test proves the custom mapping preserves observations and actions. |

## Completion checklist

- AGILE is installed from its locked environment and a pretrained policy runs.
- The custom robot configuration uses the USD, names, pose, limits, and actuator values recorded in Stage 1.
- The custom task directory follows AGILE’s documented structure.
- The Gymnasium task ID is unique and imports make it discoverable.
- `env_cfg_entry_point` selects the custom environment class.
- `rsl_rl_cfg_entry_point` selects a runner with custom experiment naming and a safe symmetry choice.

Continue with [Stage 3: Configure and validate the locomotion MDP](Robot_Setup.md).

---

<!-- page: robot_setup_tutorials/tutorial_humanoid_workflow_configure_mdp | Stage 3: Configure and validate the locomotion MDP -->

# Stage 3: Configure and validate the locomotion MDP

The Stage 2 task registration tells AGILE which classes to load. This stage makes the loaded environment a coherent velocity-tracking learning problem for your robot. Work through every H2 `*Cfg` class even when you expect to keep its values: a term that resolves the wrong body, joint, sensor, or timing can train without an obvious configuration error.

This tutorial explains how the H2 configuration applies AGILE’s manager-based design. Use [How Task Configs Compose MDP Components](https://nvidia-isaac.github.io/WBC-AGILE/tasks.html#how-task-configs-compose-mdp-components) for the framework-wide pattern and [MDP Components](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#mdp-components) for the complete catalog. The sections below focus only on terms present in `h2/velocity_history_env_cfg.py`.

## Understand the velocity-tracking problem

A Markov decision process (MDP) describes a sequential decision problem. At each control step, the policy receives an observation and produces an action. The simulator advances the robot, the environment measures the result, and the reward indicates how useful that transition was for the task.

```text
                      command: desired vx, vy, yaw rate
                                   |
                                   v
observation history -------> [ policy ] -------> joint-position action
       ^                                             |
       |                                             v
       |                                      [ robot + terrain ]
       |                                             |
       +---- next state, reward, termination <-------+
```

For H2, the task samples desired planar velocity, the actor observes deployable robot state and five frames of history, and the action controls 14 leg and waist joints. Rewards shape velocity tracking, balance, safety, and motion quality. Terminations bound failed episodes, events vary the simulated experience, and curricula change difficulty as learning progresses.

The simulator’s complete state is larger than the actor observation. H2 uses asymmetric actor-critic training: the actor receives signals that deployment can reproduce, while the critic receives privileged simulator state to estimate value during training. Only the actor becomes the deployed policy.

Use these recommendation labels throughout this stage:

- **Must change:** The value names or models H2-specific anatomy or dynamics.
- **Inspect:** The H2 value is a useful starting point, but you must confirm its scale, range, and intent.
- **Probably leave the same:** Keep the value for the first validation run unless your platform or task gives a concrete reason to change it.

**Note**

The code excerpts in this stage are abbreviated. A `...` stands for arguments that are present in the real configuration but omitted here to keep the relevant fields visible, so treat every excerpt as a reading guide rather than a file you can copy. Work from the AGILE sources named in each section.

## `MySceneCfg`: Scene and sensors

**Recommended action: Must change**

Replace the robot configuration and every robot-relative prim path. Inspect the terrain and contact model.

The scene is the physical world in which the MDP runs. It is not an observation by itself; it supplies the robot, terrain, and sensors that observation, reward, termination, and event terms query. See [MDP Components: Terrains](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#terrains) for AGILE’s terrain choices.

```python
@configclass
class MySceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        ...,
        terrain_type="generator",
        terrain_generator=MEDIUM_ROUGH_TERRAIN_CFG,
        max_init_terrain_level=1,
    )
    robot = unitree_h2.H2_DELAYED_DC_MOTOR.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(...)
    height_measurement_sensor = RayCasterCfg(...)
    height_measurement_sensor_left_foot = RayCasterCfg(...)
    height_measurement_sensor_right_foot = RayCasterCfg(...)
```

| H2 member | Recommendation | What to verify |
| --- | --- | --- |
| `terrain` | Inspect | Start on a plane to isolate robot errors, then enable the H2 medium-rough terrain. Open the real configuration to check `max_init_terrain_level` and the `physics_material` friction and restitution values, which the excerpt above elides. |
| `robot` | Must change | Spawn the Stage 2 robot configuration at `{ENV_REGEX_NS}/Robot`. |
| `contact_forces` | Inspect | Cover every rigid body used by contact rewards or terminations and retain enough history for air-time or contact filtering. |
| `sky_light` | Probably leave the same | Lighting affects visualization, not this state-based policy. |
| `height_measurement_sensor` | Must change | Attach the ray caster to the custom base or pelvis path. The excerpt elides the ray caster’s arguments; open the real configuration to set `offset` and the `pattern_cfg` extent for your robot’s height. |
| `height_measurement_sensor_left_foot` | Must change | Replace the full H2 left-foot prim path. A path that resolves no prim silently invalidates dependent logic. |
| `height_measurement_sensor_right_foot` | Must change | Replace the full H2 right-foot prim path and keep its frame convention symmetric with the left sensor. |

## `CommandsCfg`: Desired behavior

**Recommended action: Inspect**

Begin with conservative velocities that your robot can track, then expand the range after a stable baseline.

Commands parameterize the task without changing its structure. The H2 policy is asked to track sampled forward, lateral, and yaw velocities. See [MDP Components: Commands](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#commands) and its [Velocity Commands](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#velocity-commands) section.

```python
@configclass
class CommandsCfg:
    base_velocity = mdp.UniformNullVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(8.0, 12.0),
        rel_standing_envs=0.25,
        rel_heading_envs=1.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformNullVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.5, 0.5),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-1.0, 1.0),
        ),
    )
```

`resampling_time_range` keeps each target active for `8` to `12` s, while `rel_standing_envs=0.25` reserves a quarter of environments for learning zero-command balance. Keep `debug_vis=True` during validation so the target arrow remains visible.

**Important**

The `ranges` block defines the task’s training envelope. H2 samples forward and lateral velocity from `-0.5` to `0.5` m/s and yaw velocity from `-1.0` to `1.0` rad/s. Positive and negative bounds make the policy practice both directions. These are desired velocities, not actuator limits, and the trained policy is not expected to generalize reliably beyond them. Start a custom robot with a conservative envelope, then expand these three ranges only after it tracks the initial commands without falling.

## `ActionsCfg`: Policy control interface

**Recommended action: Must change**

Replace the controlled-joint set, verify its resolved order, and choose a safe position-action scale.

Actions translate policy output into commands for the simulated robot. See [MDP Components: Actions](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#actions), [Joint Position Actions](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#joint-position-actions), and [Random Actions](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#random-actions).

```python
CONTROLLED_JOINT_NAMES = unitree_h2.LEG_JOINT_NAMES + ["waist_roll_joint", "waist_pitch_joint"]


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        ...,
        joint_names=CONTROLLED_JOINT_NAMES,
        scale=0.5,
        use_default_offset=True,
    )
    random_pos = mdp.RandomActionCfg(
        ...,
        joint_names_exclude=unitree_h2.LEG_JOINT_NAMES + unitree_h2.WAIST_JOINT_NAMES,
    )
```

| H2 member | Recommendation | What it does |
| --- | --- | --- |
| `CONTROLLED_JOINT_NAMES` | Must change | Defines the action width and joint order. H2 uses 12 leg joints plus waist roll and pitch. |
| `joint_pos` | Must change | Interprets policy output as offsets from the default pose. Verify joint resolution, `scale`, offset, and clipping before training. |
| `random_pos` | Inspect | Moves joints outside the locomotion policy with a trapezoidal profile. For H2, this varies the upper body without consuming policy output; remove or retarget it if those joints must remain fixed or policy-controlled. |

The trained model’s output width equals the resolved `joint_pos` action width. Preserve this order through observation construction, symmetry augmentation, export, and deployment.

## `ObservationsCfg`: Actor and critic inputs

**Recommended action: Inspect**

Preserve deployable actor signals, replace controlled joints, and deliberately choose the history length.

Observations are the information available for decision making. See [MDP Components: Observations](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#observations), [Observation Groups](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#observation-groups), and [History Stacking](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#history-stacking).

```python
@configclass
class ObservationsCfg:
    @configclass
    class HistoryPolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(...)
        projected_gravity = ObsTerm(...)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        controlled_joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=CONTROLLED_JOINT_NAMES)},
        )
        controlled_joint_vel = ObsTerm(...)
        actions = ObsTerm(...)

        def __post_init__(self):
            self.history_length = 5
            self.enable_corruption = True
            ...

    @configclass
    class PrivilegedVelocityCriticCfg(ObsGroup): ...

    policy: HistoryPolicyCfg = HistoryPolicyCfg()
    critic: PrivilegedVelocityCriticCfg = PrivilegedVelocityCriticCfg()
```

| H2 actor term | Recommendation | Purpose |
| --- | --- | --- |
| `base_ang_vel` | Inspect | Gives the actor IMU-like angular velocity. Confirm the scale, noise, frame, and deployability. |
| `projected_gravity` | Probably leave the same | Encodes body orientation relative to gravity without requiring a global heading. |
| `velocity_commands` | Probably leave the same | Tells the actor which planar velocity to track. Its `command_name` must match `CommandsCfg`. |
| `controlled_joint_pos` | Must change | Provides positions relative to the default pose in the exact controlled-joint order. |
| `controlled_joint_vel` | Must change | Provides controlled-joint velocity. Confirm scale and noise against the custom sensing pipeline. |
| `actions` | Probably leave the same | Supplies the previous policy action, which helps the policy model control dynamics and smoothness. |
| `history_length=5` | Inspect | Gives H2 temporal context. More history increases input width and deployment state; less history removes information the H2 design expects. |
| `enable_corruption=True` | Inspect | Applies actor observation noise during training. Align noise with plausible sensor uncertainty. |

The critic group includes `velocity_commands`, `base_lin_vel`, `base_ang_vel`, `projected_gravity`, all `joint_pos` and `joint_vel`, and previous `actions`. These privileged terms improve value estimation but must not leak into the actor group. Keep `enable_corruption=False` for the critic baseline. Verify that every actor term can be recreated by the target deployment runtime and that actor ordering is stable.

## `RewardsCfg`: Learning objective and shaping

**Recommended action: Must change**

Replace robot-specific bodies, joints, heights, and stance values. Keep weights close to H2 for the first training run, then tune from term-level metrics rather than total reward alone.

Rewards turn desired behavior and constraints into the scalar learning signal optimized by PPO. See [MDP Components: Rewards](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#rewards), especially [Tracking Rewards](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#tracking-rewards-rewards-tracking-rewards-py), [Aesthetic Rewards](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#aesthetic-rewards-rewards-aestetic-rewards-py), and [Regularization Rewards](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#regularization-rewards-rewards-regularization-rewards-py). The complete H2 reward structure follows, with every active term listed.

```python
@configclass
class RewardsCfg:
    termination_penalty = RewTerm(...)
    track_lin_vel_xy_exp = RewTerm(...)
    track_ang_vel = RewTerm(...)
    base_height = RewTerm(...)
    orientation = RewTerm(...)
    torques = RewTerm(...)
    ankle_torques = RewTerm(...)
    ankle_roll_torques = RewTerm(...)
    lin_vel_z = RewTerm(...)
    ang_vel_xy = RewTerm(...)
    dof_vel = RewTerm(...)
    action_rate = RewTerm(...)
    action_rate_rate = RewTerm(...)
    dof_pos_limits = RewTerm(...)
    dof_vel_limits = RewTerm(...)
    torque_limits = RewTerm(...)
    feet_slip = RewTerm(...)
    feet_roll = RewTerm(...)
    feet_yaw_diff = RewTerm(...)
    feet_yaw_mean = RewTerm(...)
    root_acc = RewTerm(...)
    feet_distance = RewTerm(...)
    jumping = RewTerm(...)
```

Start with the basic task rewards, which cover command tracking, survival, balance, joint and actuator limits, and foot contact. Confirm that the policy can learn stable command tracking with this smaller objective before adding specialized shaping terms.

| H2 reward | Recommendation | Why it exists |
| --- | --- | --- |
| `termination_penalty` | Inspect | Makes falls and other failure terminations costly. Confirm that it is not applied to ordinary timeouts. |
| `track_lin_vel_xy_exp` | Probably leave the same | Primary task signal for forward and lateral command tracking. Inspect the error width `std` when the custom robot cannot initially earn a gradient. |
| `track_ang_vel` | Must change | Primary yaw-rate tracking signal. Replace the H2 pelvis body and verify its frame. |
| `base_height` | Must change | Encourages the robot’s intended standing height. Replace the H2 pelvis height and sensor. |
| `orientation` | Must change | Encourages the pelvis and torso to remain upright. Replace both body names and inspect the tolerance. |
| `torques` | Must change | Penalizes effort across controlled joints. Persistent large values point to gains, scale, pose, or task demands that are too aggressive. |
| `lin_vel_z` | Probably leave the same | Penalizes vertical base motion that does not serve planar tracking. |
| `ang_vel_xy` | Probably leave the same | Penalizes base roll and pitch rate, exposing oscillation and loss of balance. |
| `dof_vel` | Must change | Penalizes controlled-joint speed. Confirm its joint set and avoid suppressing necessary gait motion. |
| `action_rate` | Must change | Penalizes changes between consecutive actions. It is the first smoothness term to inspect for abrupt motion. |
| `dof_pos_limits` | Must change | Penalizes approaches to custom joint-position limits. |
| `dof_vel_limits` | Must change | Penalizes speeds beyond a soft fraction of the custom velocity limits. |
| `torque_limits` | Must change | Penalizes applied torque beyond actuator limits and exposes frequent saturation. |
| `feet_slip` | Must change | Penalizes tangential foot motion during contact. Replace both foot-body selections and inspect the contact threshold. |

After the basic configuration trains successfully, add specialized rewards gradually to refine actuator use, stance, and motion quality. Introduce one group at a time and verify that it improves the intended behavior without reducing command tracking or stability. These H2 terms are starting points, not requirements for every humanoid.

| H2 reward | Recommendation | Specialized purpose |
| --- | --- | --- |
| `ankle_torques` | Must change | Adds stronger regularization to all H2 ankle joints. |
| `ankle_roll_torques` | Must change | Adds an even stronger H2 ankle-roll penalty for its low-torque actuator design. |
| `action_rate_rate` | Must change | Penalizes changes in action rate, shaping higher-order smoothness after basic control is stable. |
| `feet_roll` | Must change | Discourages feet from rolling away from a flat contact orientation. |
| `feet_yaw_diff` | Must change | Discourages excessive relative yaw between the feet. |
| `feet_yaw_mean` | Must change | Aligns mean foot yaw with the pelvis; useful for H2 stance aesthetics and direction consistency. |
| `root_acc` | Inspect | Penalizes whole-body acceleration as a broad motion-quality regularizer. |
| `feet_distance` | Must change | Encourages H2’s `0.2` m reference stance width. Replace it with a kinematically appropriate value. |
| `jumping` | Must change | Penalizes both feet losing contact when commanded locomotion should remain grounded. Inspect the force threshold for the custom mass and contact model. |

Reward scales interact. A large penalty can make standing still or terminating early more profitable than tracking. During diagnosis, log every term, verify its sign and magnitude, and temporarily disable specialized terms when they obscure the basic task objective. [Training Tips: Reward Recipe](https://nvidia-isaac.github.io/WBC-AGILE/training-tips.html#reward-recipe) provides the companion tuning guidance.

## `TerminationsCfg`: Episode boundaries

**Recommended action: Must change**

Replace H2 body names, height thresholds, and contact assumptions before running the environment.

Terminations end transitions that no longer provide useful locomotion experience. They are part of the MDP: changing them changes which future rewards the agent can collect. See [MDP Components: Terminations](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#terminations).

```python
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_orientation = DoneTerm(...)
    illegal_contacts = DoneTerm(...)
    illegal_base_height = DoneTerm(...)
```

| H2 term | Recommendation | What to verify |
| --- | --- | --- |
| `time_out` | Probably leave the same | Marks the configured episode horizon as a timeout rather than a failure. |
| `base_orientation` | Must change | Replace `torso_link` and choose an angle that detects an unrecoverable fall without ending recoverable balance errors too early. |
| `illegal_contacts` | Must change | Replace pelvis and torso contact bodies, force threshold, and minimum height. |
| `illegal_base_height` | Must change | Replace the pelvis body, height sensor, and threshold derived from the custom standing height. |

Log which term ends each episode. If episodes end immediately, diagnose term resolution and thresholds before changing rewards.

## `ViewerCfg`: Diagnostic camera

**Recommended action: Probably leave the same**

Change the camera only when the custom robot’s scale or orientation makes validation difficult.

The viewer configuration does not change the MDP or learned policy. It selects the camera pose, resolution, tracked asset, and environment index used for human inspection. The class appears in the same environment composition described by [How Task Configs Compose MDP Components](https://nvidia-isaac.github.io/WBC-AGILE/tasks.html#how-task-configs-compose-mdp-components).

```python
@configclass
class ViewerCfg:
    eye: tuple[float, float, float] = (0.0, -5.0, 2.0)
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.5)
    cam_prim_path: str = "/OmniverseKit_Persp"
    resolution: tuple[int, int] = (1280, 720)
    origin_type = "asset_root"
    asset_name: str = "robot"
    env_index: int = 0
```

Keep `asset_name="robot"` consistent with the scene. Use `env_index` to follow a reproducible environment while investigating contacts, resets, or command arrows.

## `LocomotionEventCfg`: Resets, disturbances, and randomization

**Recommended action: Inspect**

Replace H2 body patterns and scale every randomization or disturbance range to credible custom-robot values.

Events modify the environment at startup, reset, or scheduled intervals. Randomization reduces dependence on one exact simulation, while resets and disturbances broaden the states from which the policy must recover. See [MDP Components: Events](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#events), [Reset Events](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#reset-events), and [Randomization Events](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#randomization-events).

```python
@configclass
class LocomotionEventCfg:
    # Startup randomization
    randomize_physics_material = EventTerm(...)
    randomize_actuator_gains = EventTerm(...)
    randomize_joint_friction = EventTerm(...)
    randomize_joint_armature = EventTerm(...)
    randomize_bodies_mass = EventTerm(...)
    randomize_base_mass = EventTerm(...)
    randomize_bodies_com = EventTerm(...)
    randomize_base_com = EventTerm(...)

    # Scheduled disturbances
    apply_external_force_torque = EventTerm(...)
    apply_external_force_torque_extremities = EventTerm(...)
    push_robot = EventTerm(...)

    # Episode resets
    reset_base = EventTerm(...)
    reset_robot_joints = EventTerm(...)
```

| H2 event | Recommendation | What to inspect |
| --- | --- | --- |
| `randomize_physics_material` | Inspect | Use plausible static and dynamic friction and restitution ranges. |
| `randomize_actuator_gains` | Inspect | Keep gain scales near the measured actuator model for the first run. |
| `randomize_joint_friction` | Must change | Match the custom actuator model and units. |
| `randomize_joint_armature` | Must change | Scale around credible custom armature values; H2’s range is not morphology-independent. |
| `randomize_bodies_mass` | Inspect | Use uncertainty supported by the asset or hardware measurements. |
| `randomize_base_mass` | Must change | Replace `pelvis` and scale additive mass to the robot or payload use case. |
| `randomize_bodies_com` | Inspect | Keep per-body center-of-mass offsets physically plausible. |
| `randomize_base_com` | Must change | Replace `pelvis` and reduce H2’s asymmetric range unless the payload distribution justifies it. |
| `apply_external_force_torque` | Must change | Replace the pelvis body and scale forces and torques to robot mass and recovery goals. |
| `apply_external_force_torque_extremities` | Must change | Replace H2 wrist and ankle patterns and remove bodies not present on the custom robot. |
| `reset_base` | Must change | Check pose and velocity ranges, terrain bounds, and the H2 foot-body pattern used by the reset function. |
| `reset_robot_joints` | Inspect | Confirm that scaling the default pose by `0.8` to `1.2` creates valid, collision-free poses. |
| `push_robot` | Inspect | Begin with smaller velocity impulses if the untrained robot terminates immediately. |

Validate without aggressive randomization first when debugging structure. Re-enable one category at a time so you can identify whether failures come from the nominal model or the robustness envelope. See [Training Tips: Domain Randomization](https://nvidia-isaac.github.io/WBC-AGILE/training-tips.html#domain-randomization) for broader guidance.

## `CurriculumCfg`: Changing difficulty during learning

**Recommended action: Probably leave the same**

Keep the progression structure initially, but verify its distances, success counts, schedules, and reward names.

A curriculum changes the distribution or objective as the policy improves. See [MDP Components: Curriculum](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#curriculum) and [Terrain Curriculum](https://nvidia-isaac.github.io/WBC-AGILE/mdp.html#terrain-curriculum-task-curriculum-py).

```python
@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(...)
    increase_action_rate_regularization = CurrTerm(...)
    increase_action_rate_rate_regularization = CurrTerm(...)
```

`terrain_levels` uses `4.0` m and `2.0` m movement thresholds, requiring four successes to advance and ten failures to regress. `increase_action_rate_regularization` starts at step `50,000` and ramps its target weight to `-1.0` over `100,000` steps. The second smoothness curriculum starts at step `60,000` and ramps `action_rate_rate` to `-0.5` over the same duration. Confirm that both reward names exactly match `RewardsCfg`. Disable terrain curriculum for a flat-terrain structural baseline.

## `H2LowerVelocityHistoryEnvCfg`: Compose and time the environment

**Recommended action: Must change**

Rename the class and verify control frequency, physics frequency, episode duration, sensor periods, and evaluation behavior.

The top-level class assembles every manager configuration and fixes the timing relationship between the policy and simulator. This is the concrete H2 application of [How Task Configs Compose MDP Components](https://nvidia-isaac.github.io/WBC-AGILE/tasks.html#how-task-configs-compose-mdp-components).

```python
@configclass
class H2LowerVelocityHistoryEnvCfg(ManagerBasedRLEnvCfg):
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    viewer: ViewerCfg = ViewerCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: LocomotionEventCfg = LocomotionEventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.controller_freq = 50.0
        self.physics_freq = 200.0
        self.episode_length_s = 30.0
        self.max_episode_length_offset_s = 0.0
        self.decimation = int(self.physics_freq / self.controller_freq)
        self.sim.dt = 1.0 / self.physics_freq
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        ...
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_measurement_sensor.update_period = self.sim.dt
        self.scene.height_measurement_sensor_left_foot.update_period = self.sim.dt
        self.scene.height_measurement_sensor_right_foot.update_period = self.sim.dt
        self.only_positive_rewards = False
        ...

    def eval(self):
        self.observations.eval = mdp.EvaluationObservationsCfg()
        self.rewards = None
        self.curriculum = None
```

At `50` Hz control and `200` Hz physics, one policy action spans four physics steps. Actuator delay is specified in physics steps, so changing either frequency changes the delay represented in seconds. Sensor update periods must remain synchronized with the quantities their MDP terms consume.

When AGILE switches to evaluation mode, `eval()` disables training-only rewards and curricula and adds a separate observation group for evaluation metrics. It does not replace the observations consumed by the policy. Keep the actor observation fields, history length, action count, and ordering identical to training so that the trained and exported policies still match their inputs and outputs.

## Validate the environment

Run the environment with generated test actions before training. This does not require a trained policy:

```bash
uv run scripts/play.py --task Velocity-H2-History-v0 --num_envs 2 --viz kit
```

For a custom humanoid, replace `Velocity-H2-History-v0` with the task ID registered in Stage 2. Check resets, joint directions, action scaling, contacts, observation shapes, and terminations. Fix environment errors before you tune rewards.

The play script loads the environment without an RL policy, removes training-only components, and sends smooth sinusoidal actions to controlled joints. The joints use staggered phase offsets and a range of frequencies. This is a smoke test for joint mapping, action scaling, simulation stability, and resets; it is not a test of learned locomotion.

The green arrow shows the sampled target linear velocity, and the blue arrow shows the robot’s measured linear velocity. Arrow direction indicates travel direction and arrow length indicates speed. Because no trained policy is tracking the command, the arrows are not expected to align during this test.

## Troubleshooting by layer

| Symptom | Likely layer | Check |
| --- | --- | --- |
| The task fails during manager initialization. | Entity resolution. | Check every robot, joint, body, sensor, action, command, and reward-name reference for stale H2 names. |
| The wrong joints move or action width is unexpected. | `ActionsCfg`. | Print the resolved `CONTROLLED_JOINT_NAMES` order and check overlapping actuator or random-action groups. |
| Actor observation width changes or deployment cannot reproduce a term. | `ObservationsCfg`. | Check controlled-joint resolution, history shape, concatenation settings, and actor-versus-critic placement. |
| Environments terminate immediately. | `TerminationsCfg` or reset events. | Log the terminating term, inspect body paths and thresholds, and verify the reset pose before changing rewards. |
| Reward is large but target arrows do not align after training begins. | `RewardsCfg`. | Compare individual reward metrics and look for a posture, termination, or regularizer that dominates tracking. |
| The nominal environment works but randomized runs fail instantly. | `LocomotionEventCfg`. | Re-enable randomizations one group at a time and scale ranges to measured uncertainty. |
| Motion is stable but too slow or oscillatory. | Timing, actions, or actuators. | Compare control rate, physics rate, decimation, delay, action scale, stiffness, damping, and saturation. |

## Completion checklist

- Every H2 `*Cfg` class has been reviewed for the custom robot.
- Every joint, body, sensor, command, action, and reward-name reference resolves as intended.
- Actor observations are deployable, ordered, and fixed-width; privileged signals remain critic-only.
- All 23 reward terms have an explicit reason to keep, adapt, or disable them.
- Terminations produce credible reasons and do not end valid initial states.
- The play script starts reliably, resets cleanly, and moves only the intended joints before training begins.
- Control, physics, sensor, actuator-delay, and episode timing are internally consistent.
- The environment runs repeatedly without errors and actions affect only their intended joints.

Continue with [Stage 4: Train, evaluate, and export](Robot_Setup.md).

---

<!-- page: robot_setup_tutorials/tutorial_humanoid_workflow_train | Stage 4: Train, evaluate, and export -->

# Stage 4: Train, evaluate, and export

Training now optimizes a policy against the robot and MDP validated in Stages 1–3. Keep the first run a baseline: changing the environment, rewards, network, and PPO settings at the same time makes failures difficult to attribute.

## Train the policy

Run the following command from the AGILE repository. For another humanoid, replace the task ID and run name. See [Training Guide: Training](https://nvidia-isaac.github.io/WBC-AGILE/training.html#training) for the complete command interface and [Hydra Overrides](https://nvidia-isaac.github.io/WBC-AGILE/training.html#hydra-overrides) for targeted configuration experiments.

```bash
uv run scripts/train.py \
    --task Velocity-H2-History-v0 \
    --num_envs 4096 \
    --max_iterations 50000 \
    --logger tensorboard \
    --run_name h2_full_50000 \
    --headless \
    --viz none
```

AGILE creates a timestamped run under:

```text
logs/rsl_rl/velocity_h2_history/<TIMESTAMP>_h2_full_50000/
```

The timestamp identifies one immutable experiment. Note the full run directory printed in the terminal; use the same directory for evaluation, export, and deployment. Do not combine a checkpoint with configuration artifacts from another run.

## Monitor training with TensorBoard

TensorBoard is included in AGILE’s locked environment. Open another terminal in the AGILE repository and run:

```bash
uv run tensorboard --logdir logs/rsl_rl/velocity_h2_history --port 6006
```

Open `http://localhost:6006` in a browser. Use [Training Tips: Key Plots to Watch](https://nvidia-isaac.github.io/WBC-AGILE/training-tips.html#key-plots-to-watch) as the interpretation guide. For H2, check that:

- `track_lin_vel_xy_exp` and `track_ang_vel` improve while episodes approach the `30` s limit.
- `termination_penalty` decreases instead of dominating the reward.
- `feet_slip`, `action_rate`, and `torque_limits` remain small as the terrain level increases.

A rising total reward alone does not prove that the robot learned the intended behavior. Pair metrics with periodic visual evaluation, and change one hypothesis-driven variable per comparison run.

## Evaluate the trained policy

Run the AGILE evaluation script with one environment and the Kit visualizer. Replace `RUN_DIRECTORY_NAME` with the timestamped directory name created during training:

```bash
uv run scripts/eval.py \
    --task Velocity-H2-History-v0 \
    --load_run RUN_DIRECTORY_NAME \
    --num_envs 1 \
    --num_steps 10000 \
    --real-time \
    --viz kit
```

The evaluation script loads the newest matching checkpoint when you do not specify one. Supply an explicit checkpoint during comparisons so that run selection cannot change the result. See [Evaluation: Isaac Lab Evaluation](https://nvidia-isaac.github.io/WBC-AGILE/evaluation.html#isaac-lab-evaluation) for deterministic scenarios, trajectory capture, metrics, and reports.

The green arrow shows sampled target linear velocity and the blue arrow shows measured linear velocity. The H2 task samples forward and lateral velocity from `-0.5` to `0.5` m/s and yaw angular velocity from `-1.0` to `1.0` rad/s, resampling every 8–12 seconds; 25% of commands request a standstill. The learned policy controls 14 joints. Its separate randomized action moved the upper body during training, so that motion is not part of the policy output.

Test positive and negative forward velocity, lateral velocity, yaw velocity, zero command, resets, ordinary disturbances, and expected terrain. Use deterministic schedules when comparing checkpoints so each policy receives the same test.

## Inspect and export the run

When evaluation loads a raw RSL-RL checkpoint, it exports TorchScript and ONNX policies under the run’s `exported/` directory. AGILE also provides explicit export commands in [Training Guide: Policy Export](https://nvidia-isaac.github.io/WBC-AGILE/training.html#policy-export).

Keep these artifacts from the same run:

```text
<RUN_DIRECTORY>/
|-- params/
|   |-- env.yaml
|   `-- agent.yaml
`-- exported/
    `-- policy.pt
```

`env.yaml` records the environment and deployment-relevant robot settings. `agent.yaml` records the learning setup. `policy.pt` contains the trained actor. Stage 5 adds the IO descriptor or LEAPP bundle needed by the selected deployment path.

## Troubleshooting by layer

| Symptom | Likely layer | Check |
| --- | --- | --- |
| Episode length remains near zero. | Environment or termination. | Return to Stage 3 and inspect reset validity and per-term termination counts before tuning PPO. |
| Total reward rises but tracking error does not improve. | Reward design. | Compare individual rewards for exploitation or a posture and regularization objective that dominates tracking. |
| Policy noise grows rapidly and motion becomes erratic. | Exploration or scaling. | Check entropy, action scale, observation scale, actuator gains, and the AGILE policy-noise guidance. |
| Value loss is unstable. | Critic or reward scale. | Check privileged critic observations, reward magnitudes, learning rate, and invalid numerical values. |
| One run behaves differently after resume. | Run selection or configuration drift. | Confirm the checkpoint, task, environment YAML, agent YAML, and overrides all come from the intended run. |
| Evaluation loads the wrong checkpoint. | Evaluation arguments. | Set the checkpoint explicitly instead of relying on newest-match selection. |
| Training looks successful but visual motion is poor. | Objective mismatch. | Test deterministic commands and compare tracking, contacts, limits, smoothness, and termination metrics. |

## Completion checklist

- The baseline run uses the Stage 3 environment without unrelated simultaneous changes.
- Episode length and task-tracking metrics improve, not only total reward.
- Policy noise, entropy, value loss, and curricula remain interpretable and stable.
- Visual evaluation covers all command directions, standstill, resets, disturbances, and expected terrain.
- The selected checkpoint is identified explicitly.
- `env.yaml`, `agent.yaml`, and `policy.pt` come from the same timestamped run.
- The evaluated policy tracks commands and recovers from ordinary disturbances well enough to deploy.

Continue with [Stage 5: Deploy the policy](Robot_Setup.md).

---

<!-- page: robot_setup_tutorials/tutorial_humanoid_workflow_deploy | Stage 5: Deploy the policy -->

# Stage 5: Deploy the policy

Deployment must recreate the trained policy’s interface and robot dynamics: observation definitions and order, history, action order and scale, actuator behavior, initial state, and control timing.

Follow one of the two paths below, not both. [Option 1: Python deployment](Robot_Setup.md) runs simulation and policy inference in Isaac Sim and is the shorter path for validating that a trained policy reproduces its training behavior. [Option 2: Isaac ROS deployment](Robot_Setup.md) exports an AGILE LEAPP bundle and connects its inference runtime to Isaac Sim through `ros2_control` and ROS 2 topics, which is the path toward running the same policy on hardware.

## Option 1: Python deployment

### Export the IO descriptor

Export the IO descriptor after training, when the timestamped run directory is known. Run this command before changing the task configuration, and replace `TIMESTAMP_h2_full_50000` with the directory name created by the Stage 4 training command:

```bash
uv run scripts/train.py \
    --task Velocity-H2-History-v0 \
    --num_envs 1 \
    --max_iterations 0 \
    --run_name export_io_descriptors \
    --headless \
    --viz none \
    env.export_io_descriptors=true \
    env.log_dir=logs/rsl_rl/velocity_h2_history/TIMESTAMP_h2_full_50000
```

The zero-iteration run initializes the environment and exports its interface without performing a training iteration. It writes `IO_descriptors.yaml` to `logs/rsl_rl/velocity_h2_history/TIMESTAMP_h2_full_50000/io_descriptors/IO_descriptors.yaml`. AGILE also creates an unused timestamped run for this invocation. For more information about the exported interface, see [Isaac Lab IO descriptors](https://isaac-sim.github.io/IsaacLab/main/source/policy_deployment/01_io_descriptors/io_descriptors_101.html).

### Locate the deployment artifacts

The Python deployment consumes the exported TorchScript policy, `env.yaml`, and `IO_descriptors.yaml`. The environment configuration supplies the robot’s initial state, actuator parameters, simulation timing, and other deployment properties. The IO descriptor supplies ordered policy observations and actions, including observation-history requirements.

Keep the artifacts in their native locations under the same training run:

```text
logs/rsl_rl/velocity_h2_history/TIMESTAMP_h2_full_50000/
|-- exported/
|   `-- policy.pt
|-- io_descriptors/
|   `-- IO_descriptors.yaml
`-- params/
    |-- agent.yaml
    `-- env.yaml
```

A custom integration can reference each path separately. Keep `agent.yaml` with the training record; the Python policy runner does not consume it at deployment.

### Run the Isaac Sim deployment

Read [Deploying policies in Isaac Sim](Isaac_Lab.md) for the complete artifact and controller workflow. Then run the H2 standalone example from the Isaac Sim root directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot.policy.examples/h2_standalone.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot.policy.examples\h2_standalone.py
```

The example uses tested H2 USD and policy artifacts from Nucleus. Because H2 is not a bundled policy, the script creates its policy specification directly. Its command loop walks forward, backward, left, and right, and then turns in both directions.

`PolicyArtifact` groups the model, environment configuration, and IO descriptor. `PolicySpec` adds the H2 USD, PhysX engine, and custom binding. `RobotPolicyRunner` configures the articulation, builds observations, runs the policy at the exported rate, and applies joint targets. The core construction is:

```python
artifact = PolicyArtifact.from_files(model_path, env_config_path, descriptor_path)
spec = PolicySpec(
    name="unitree_h2_velocity_history",
    engines={"physx": artifact},
    usd_path=robot_usd_path,
    binding=partial(derive_h2_policy_binding, artifact),
)
robot = RobotPolicyRunner(spec, prim_path="/World/H2", training_engine="physx")
robot.spawn()

robot.restart_from_default_state(command)
robot.step(step_size, command)
```

The runner normally derives the binding directly from `IO_descriptors.yaml`. H2’s descriptor also contains a zero-width `RandomPositionAction` that moved arms and head during training but consumed no policy output. `derive_h2_policy_binding` removes that term, so deployment commands only the 14 trained leg and waist joints. The policy controller maintains the five-frame observation history.

For another humanoid, replace the robot asset and policy artifacts. Add a custom binding only when the generic descriptor mapping cannot reproduce an exported term.

## Option 2: Isaac ROS deployment

### Export the LEAPP bundle

Export the trained checkpoint as an AGILE LEAPP bundle. Run the following command from the AGILE repository, and replace `RUN_DIRECTORY_NAME` with the Stage 4 training run:

```bash
uv run scripts/export_policy_leapp.py \
    --task Velocity-H2-History-v0 \
    --load_run RUN_DIRECTORY_NAME \
    --disable_graph_visualization
```

The export creates a task-named bundle under the training run:

```text
<RUN_DIRECTORY>/leapp-bundles/Velocity-H2-History-v0/
|-- Velocity-H2-History-v0.yaml
|-- Velocity-H2-History-v0.onnx
`-- Velocity-H2-History-v0_initial_values.safetensors
```

Keep the bundle together. The YAML describes the policy graph and references the model and initial-state files beside it. Follow [Use an exported AGILE bundle](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/tutorials/deploy_agile.html#use-an-exported-agile-bundle) to inspect and load it.

### Prepare the Isaac ROS integration

Follow [Isaac ROS getting started](https://nvidia-isaac-ros.github.io/getting_started/index.html) to create and activate an Isaac ROS workspace. For Isaac Sim deployment, use the source-build path because the Isaac ROS Deploy Isaac Sim extension is distributed as source.

Follow the package layout in [Bring your own embodiment](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/how_to_guides/bring_your_own_embodiment.html):

```text
<robot>_description/    # URDF, xacro, and simulator assets
<robot>_ros2_control/   # Real-hardware plugin; not required for this simulation stage
<robot>_bringup/        # Controller configuration, policy groups, and launch files
```

For this simulation workflow, concentrate on `<robot>_description` and `<robot>_bringup`. Declare the command interfaces and joint and IMU state interfaces expected by the policy. Keep names consistent between the robot description, LEAPP metadata, controller configuration, and Isaac Sim topics.

Reuse `TopicBasedSystemInterface` to connect `ros2_control` to Isaac Sim. You do not need to write a custom `SystemInterface` for this path.

### Prepare the simulation USD

The Isaac ROS Deploy bake scripts prepare the USD in two stages:

```text
robot.usd
    -> add_newton_actuators_to_robot
    -> add_ros2_bridge_to_robot
    -> robot_deploy.usd
```

Before baking, give every commanded joint a finite `physics:maxForce` value. The first stage adds the explicit actuator model and removes competing native drive gains. The second adds default joint state, IMU, clock, and joint-command ROS 2 graphs. Add bridge nodes when the policy needs signals outside this default set. Use the exact commands in the Isaac Sim section of [Bring your own embodiment](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/how_to_guides/bring_your_own_embodiment.html).

### Configure and validate the controllers

In `<robot>_bringup`, adapt `controller_manager.yaml` to declare controller plugins, joints, and gains. Adapt `controller_groups.yaml` to select the LEAPP bundle, map policy sources to interfaces, and define controller activation order. Use the G1 files linked from [Bring your own embodiment](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/how_to_guides/bring_your_own_embodiment.html) as a structural reference, but remove G1-specific joints and thresholds.

Validate the integration in this order:

1. Expand the robot description and confirm that joint and sensor interfaces have the expected names.
2. Bake the deploy USD, launch it through the Isaac ROS Deploy extension, and press **Play**.
3. Confirm that Isaac Sim joint and IMU state topics update before loading the policy.
4. Launch the controller manager with the Isaac Sim hardware type and confirm that it claims the expected interfaces.
5. Load the policy controller group, send a conservative velocity command, and compare simulated motion with the AGILE evaluation from Stage 4.

## Troubleshooting by layer

| Symptom | Likely layer | Check |
| --- | --- | --- |
| `IO_descriptors.yaml` is missing. | Python export. | Confirm that the task is manager based and both `env.export_io_descriptors` and `env.log_dir` were set. |
| Deployment reports an observation or action width mismatch. | Artifact interface. | Check that policy, environment YAML, and IO descriptor come from the same task and training run. |
| The policy moves the wrong joints. | Binding or joint order. | Compare the descriptor order, resolved articulation order, action selection, and custom binding. |
| The policy runs but differs from AGILE evaluation. | Plant or timing fidelity. | Compare physics step, control interval, actuator model, delay, gains, action scale, default pose, and history. |
| Isaac ROS Deploy receives no state. | Simulation bridge. | Check baked ROS 2 graphs, topic names, clock, joint state, and IMU publishers. |
| `ros2_control` cannot claim an interface. | Controller configuration. | Compare `TopicBasedSystemInterface`, controller joint names, command interfaces, and policy metadata. |
| LEAPP cannot load the bundle. | Bundle integrity. | Keep the YAML, ONNX, and initial-value files together and verify paths referenced by the YAML. |

## Completion checklist

- All deployment artifacts come from the same Stage 4 run.
- The runtime reproduces actor observation definitions, ordering, scaling, noise policy, and five-frame history.
- Action width, order, offsets, scaling, and controlled joints match training.
- The deployed USD, initial pose, actuator behavior, physics step, control interval, and delay match training.
- The Python runner or ROS 2 bridge loads without interface errors.
- Conservative forward, lateral, yaw, and zero commands match the AGILE evaluation behavior.
- Reset and ordinary disturbance behavior remain consistent with evaluation.

Return to the [Humanoid workflow overview](Robot_Setup.md).

---

<!-- page: robot_setup_tutorials/index | Robot Setup Tutorials Series -->

# Robot Setup Tutorials Series

The GUI tutorials walk you through setting up your virtual world and building robot digital twins with various NVIDIA Isaac Sim features. In the process, you will learn where to find frequently used properties, settings, and tools, and familiarize yourself with the toolbars, icons, and OpenUSD standards.

**Important:** These tutorials are designed as a progressive learning path from beginner to advanced. We recommend starting with the *Setup a Wheeled Robot* section, as it covers essential beginner concepts like environment setup, basic robot assembly, and fundamental rigging techniques that are required for all robot types.

## **Beginner Level** - Setup a Wheeled Robot

Start here to learn fundamental concepts that apply to all robot types:

- [Tutorial 1: Stage Setup](Robot_Setup.md)
- [Tutorial 2: Assemble a Simple Robot](Robot_Setup.md)
- [Tutorial 3: Articulate a Basic Robot](Robot_Setup.md)
- [Tutorial 4: Add Camera and Sensors to a Robot](Robot_Setup.md)
- [Tutorial 5: Rig a Mobile Robot](Robot_Setup.md)

## **Intermediate Level** - Setup a Manipulator

Build upon the foundational knowledge to work with more complex robot structures:

- [Tutorial 6: Setup a Manipulator](Robot_Setup.md)
- [Tutorial 7: Configure a Manipulator](Robot_Setup.md)
- [Tutorial 8: Generate Robot Configuration File](Robot_Setup.md)
- [Tutorial 9: Pick and Place Example](Robot_Setup.md)

## **Advanced Level** - Asset Tuning and Optimization

Master advanced techniques for complex robot configurations:

- [Tutorial 10: Rig Closed-Loop Structures](Robot_Setup.md)
- [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md)
- [Tutorial 12: Asset Optimization](Robot_Setup.md)
- [Tutorial 13: Rigging a Legged Robot for a Locomotion Policy](Robot_Setup.md)
- [Tutorial 14: System Identification of a Franka](Robot_Setup.md)
- [Tutorial 15: Validate System Identification with Sim-to-Sim Recovery](Robot_Setup.md)
