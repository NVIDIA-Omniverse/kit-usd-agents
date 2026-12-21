# Robot Simulation

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Surface Gripper Extension
- Grasp Editor
- Virtual Gantry Extension
- Robot Motion (Experimental)
- Quick Start
- Motion Generation (Experimental)
- Scene Interaction
- Controllers and the RobotState
- Trajectory Planning and Execution
- Controllers
- Differential Drive Tutorial
- Ackermann Tutorial
- Holonomic Tutorial
- Joint Impedance Tutorial
- Differential IK Tutorial
- Operational Space Tutorial
- cuMotion Integration
- Robot Configuration Tutorial
- Generating an XRDF file
- cuMotion World Interface Tutorial
- RMPflow Tutorial
- Graph-Based Motion Planner Tutorial
- Trajectory Generator Tutorial
- Trajectory Optimizer Tutorial
- PINK Integration
- Robot Configuration Tutorial
- IK Controller Tutorial
- Multi-Task Tutorial
- LEAPP policy deployment
- Controller deployment using OmniGraph
- Velocity control using the differential controller
- Position control for a robot arm
- Register and deploy a custom controller
- Controller node reference
- State Machines for Robot Behavior
- (Deprecated) Robot Simulation
- Articulation Controller
- Mobile Robot Controllers
- Motion Generation (Deprecated)
- Motion Generation
- Lula Robot Description and XRDF Editor
- Lula RMPflow
- Lula RRT
- Lula Kinematics Solver
- Lula Trajectory Generator
- Configuring RMPflow for a New Manipulator
- cuRobo and cuMotion
- Reinforcement Learning Policies Examples in Isaac Sim
- Kinematics Solvers
- Lula RRT
- Motion Generation Extension API Documentation
- Motion Policy Algorithm
- Path Planner Algorithm
- RMPflow
- RMPflow Tuning Guide
- Trajectory Generation

<!-- page: robot_simulation/ext_isaacsim_robot_surface_gripper | Surface Gripper Extension -->

# Surface Gripper Extension

Tool Reference

## About

The [Surface Gripper Extension](Robot_Simulation.md) is used to create a suction cup-style gripper for an end-effector. It works by parsing the Surface Gripper properties on the USD Surface Gripper Schema, and managing a set of D6 joints between the parent and child rigid bodies at points of contact.

The physical properties of the gripper are defined within the D6 joint, such as joint limits across the different degrees of freedom, and the stiffness and damping of the joint. The Surface Gripper object then handles the activation of the constraints, and defines which objects are grasped based on the grip threshold.

This extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.robot.surface_gripper` and `isaacsim.robot.surface_gripper.ui`.

To create a surface gripper through the GUI, go to the menu `Create` > `Robots` > `Surface Gripper`. This will create a surface gripper prim in the stage.

## API Documentation

See the [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.robot.surface_gripper/docs/index.html) for usage information.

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

### Surface Gripper Object Grasping Standalone Example

This standalone example builds a minimal scene with a kinematic carrier, a dynamic gripper body, a D6 attachment joint, a Surface Gripper prim, and a target cube. The gripper lowers onto the cube, closes to grip it, lifts it, and then opens to release it.

Run the example from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot.surface_gripper/gripper_grasp.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot.surface_gripper\gripper_grasp.py
```

**Key concepts:**

- A `SurfaceGripper` prim references one or more *attachment points*. These are D6 joints carrying the `IsaacAttachmentPointAPI`. On close, the gripper raycasts along each attachment point’s forward axis and re-targets the joint at the first object it hits.
- For this minimal standalone example, the D6 attachment joint has all six DOFs locked (`low > high`). The UR10 walkthrough later on this page instead configures limited motion and a Z-axis drive to model suction-cup compliance.
- `GripperView.apply_gripper_action` drives the gripper: a positive value closes/grips, a negative value opens/releases. `get_surface_gripper_status` and `get_gripped_objects` read back the result.

**gripper_grasp.py: surface gripper and attachment point setup**

```python
    # Attachment-point joint: D6 between gripper body (body0) and carrier
    # (body1). This joint's only purpose is to mark the surface-gripper
    # attachment pose -- the prismatic above does the structural work.
    stage_utils.define_prim(GRIPPER_JOINTS_SCOPE, "Scope")
    attach = UsdPhysics.Joint(stage_utils.define_prim(ATTACH_JOINT_PATH, "PhysicsJoint"))
    attach.CreateBody0Rel().SetTargets([GRIPPER_BODY_PATH])
    attach.CreateBody1Rel().SetTargets([CARRIER_PATH])

    # 180-deg flip about X so the joint's local Z points DOWN (toward cube).
    flip_x = Gf.Quatf(0.0, 1.0, 0.0, 0.0)
    attach.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, -GRIPPER_SIZE / 2.0))
    attach.CreateLocalRot0Attr().Set(flip_x)
    # body1 (carrier) local pos doesn't really matter for the attachment, just
    # make it sensible relative to where the gripper sits initially.
    attach.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, GRIPPER_INIT_Z - CARRIER_Z - GRIPPER_SIZE / 2.0))
    attach.CreateLocalRot1Attr().Set(flip_x)
    attach.CreateExcludeFromArticulationAttr().Set(True)
    attach_prim = attach.GetPrim()

    # Lock all 6 DOFs (low > high == locked). This is critical: when the
    # surface gripper closes, it re-points body1 of THIS joint at the gripped
    # object, so the joint's DOF locks become the gripper-to-object constraint.
    for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
        limit = UsdPhysics.LimitAPI.Apply(attach_prim, axis)
        limit.CreateLowAttr().Set(1.0)
        limit.CreateHighAttr().Set(-1.0)

    robot_schema.ApplyAttachmentPointAPI(attach_prim)
    prim_utils.create_prim_attribute(
        attach_prim,
        name=robot_schema.Attributes.FORWARD_AXIS.name,
        type_name=robot_schema.Attributes.FORWARD_AXIS.type,
    ).Set("Z")
    prim_utils.create_prim_attribute(
        attach_prim,
        name=robot_schema.Attributes.CLEARANCE_OFFSET.name,
        type_name=robot_schema.Attributes.CLEARANCE_OFFSET.type,
    ).Set(0.005)

    surface_gripper_prim = robot_schema.CreateSurfaceGripper(stage, GRIPPER_PRIM_PATH)
    surface_gripper_prim.GetRelationship(robot_schema.Relations.ATTACHMENT_POINTS.name).SetTargets([ATTACH_JOINT_PATH])
```

**gripper_grasp.py: gripper view and grip control**

```python
    # Mirror gripper state (status, gripped objects) back to USD, then wrap the
    # SurfaceGripper prim in a GripperView to drive it from Python.
    _surface_gripper.acquire_surface_gripper_interface().set_write_to_usd(True)
    gripper_view = GripperView(
        paths=GRIPPER_PRIM_PATH,
        max_grip_distance=[0.02],
        coaxial_force_limit=[100.0],
        shear_force_limit=[100.0],
        retry_interval=[1.0],
    )
    # Positive action closes/grips, negative opens/releases:
    #   gripper_view.apply_gripper_action([0.5])   # close
    #   gripper_view.apply_gripper_action([-0.5])  # open
```

### Surface Gripper Example (gantry)

This example shows a surface gripper mounted to a gantry, and contains cubes that can be grasped by the gripper. This surface gripper is added by code, and also connected through the surface gripper Omniverse OmniGraph node.

To run the example:

1. Open **Robotics Examples** from **Window** > **Browsers** > **Robotics Examples**.
2. Select **Manipulation > Surface Gripper Example**.
3. Press the **Load** button. The scene should begin playing.
4. You can move the gantry with the gamepad axes, or by manually editing the gantry joint target positions.
5. Move the gantry near some cube or set of cubes, and click on the “Open/Close” button - the button label reflects the current gripper state. The gripper can also be closed by the down face button on the gamepad (e.g. X on PlayStation controllers, or A on Xbox controllers).
6. The gripper will attempt to close on the cubes, and if successful, the cubes will be grasped by the gripper.
7. Lift the gantry. The cubes remain grasped by the gripper unless forces are excessive, in which case the gripper constraint may break.

## Walkthrough

This walkthrough demonstrates how to attach a simple suction-style end effector to a UR10 robot arm, and how to use the Surface Gripper extension to control the gripper. The pick-and-stack sequence uses the cuMotion RMPflow controller.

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
2. In the Content Browser, open **Isaac Sim** > **Robots_Multiphysics** > **UniversalRobots** > **ur10**, then drag `ur10.usda` into the viewport. Zero out the translation and rotation of the UR10 so it is centered in the stage.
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

Under `ee_link`, create an Xform named `surface_gripper`. Add a **D6** joint named `suction_joint` by clicking **Create** > **Physics** > **Joints > D6**. Set **Body 0** to `/World/ur10/ee_link`, **Local Position 0** to `(0.17, 0, 0)`, and **Local Rotation 0** to `(0, 90, 0)`. Enable **Exclude from Articulation**.

**D6 joint `suction_joint` located at the tip of the gripper.**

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
3. Select the Surface Gripper prim. Set **Max Grip Distance** to `0.02`.
4. Set **Attachment Points** to the stage path of the D6 joint you created earlier (`suction_joint`).

You can leave **Retry Interval**, **Shear Force Limit**, and **Coaxial Force Limit** at their defaults until something needs tuning. If the grasp releases too easily or never holds, adjust those fields (see the property table under [Setting up a Surface Gripper](Robot_Simulation.md)).

**Stage hierarchy under `ee_link`: gripper cylinders, `surface_gripper` / `suction_joint`, and the Surface Gripper prim.**

**Code**

After the previous sections are complete, run the following from the **Script Editor**. It mirrors the GUI tab: it will create the prim under `ee_link`, set **Attachment Points** to `suction_joint`, and set **Max Grip Distance** to `0.02`.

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

# **Max Grip Distance** = 0.02 (defaults for retry / force limits match the GUI until you tune them)
gripper_prim.GetAttribute(robot_schema.Attributes.MAX_GRIP_DISTANCE.name).Set(0.02)
```

`create_surface_gripper` is the same function the UI uses when you pick **Create** > **Isaac** > **Robots** > **Surface Gripper**; it picks a free prim name such as `SurfaceGripper` or `SurfaceGripper_01`. For lower-level control, call `robot_schema.CreateSurfaceGripper` directly — see [Creating a Surface Gripper fully in code](Robot_Simulation.md).

**OmniGraph**

Ensure you’ve either completed the **GUI** or **Code** tab first. A Surface Gripper can’t be created in an OmniGraph, but it can be controlled by logic within a graph. As shown below, the **Surface Gripper** node can be used to toggle the gripper between open and closed states and entirely enable/disable the gripper.

1. Open **Window** > **Graph Editors** > **Action Graph** and choose **New Action Graph**.
2. In the graph search field, find **Surface Gripper** and add it to the graph.
3. Select the **Surface Gripper** node. In the property panel, set the **SurfaceGripper** target to the prim path you created earlier; for example `/World/ur10/ee_link/SurfaceGripper`.
4. To drive **Toggle** from the keyboard, add an **On Keyboard Input** node. In the **Property** tab, **A** is the default key that toggles the gripper while the physics simulation is playing.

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

Run the demo from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.examples/manipulation/stacking.py --robot ur10
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.examples\manipulation\stacking.py --robot ur10
```

This uses the stock UR10 USD and its packaged cuMotion configuration so you can confirm the script and pick-and-stack sequence before you substitute your file.

**Pick-and-stack with the **original** packaged UR10.**

**Run with your saved USD**

Pass the USD file you saved earlier to `--usd-path`. Replace the example path with the path to your saved file.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.examples/manipulation/stacking.py --robot ur10 --usd-path /path/to/your/ur10_custom.usd
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.examples\manipulation\stacking.py --robot ur10 --usd-path "C:\path\to\your\ur10_custom.usd"
```

The `--usd-path` argument overrides only the USD asset. By default, the sample continues to use the packaged UR10 robot configuration. To override it, provide a robot configuration directory. See the [cuMotion Robot Configuration Tutorial](Robot_Simulation.md) to generate and validate the required files.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.examples/manipulation/stacking.py \
    --robot ur10 \
    --usd-path /path/to/your/ur10_custom.usd \
    --robot-config-dir /path/to/your/robot_config \
    --urdf ur10.urdf \
    --xrdf ur10.xrdf
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.examples\manipulation\stacking.py `
    --robot ur10 `
    --usd-path "C:\path\to\your\ur10_custom.usd" `
    --robot-config-dir "C:\path\to\your\robot_config" `
    --urdf ur10.urdf `
    --xrdf ur10.xrdf
```

The `--urdf` and `--xrdf` filenames default to `robot.urdf` and `robot.xrdf`. The configuration directory must also contain `rmp_flow.yaml`. The USD, URDF, and XRDF must match the joint names, kinematics, and tool frame configured for the selected `--robot`. The USD must also preserve the articulation root and Surface Gripper prim paths.

The custom USD from this walkthrough uses the stock UR10 arm kinematics, so the custom arguments are optional. Provide a custom XRDF when collision avoidance must account for custom gripper geometry.

**The same demo using the **custom** cylinder gripper and Surface Gripper setup.**

---

<!-- page: robot_simulation/grasp_editor | Grasp Editor -->

# Grasp Editor

Tool Reference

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

Check out the *GraspSpec* class in our [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.robot_setup.grasp_editor/docs/index.html) to see the complete set of functionality.

---

<!-- page: robot_simulation/ext_isaacsim_robot_setup_virtual_gantry | Virtual Gantry Extension -->

# Virtual Gantry Extension

Tool Reference

## About

The Virtual Gantry suspends a robot from an anchor point during bring-up and policy testing, like a crane holding the robot so it does not fall over while you test your policy.

It is a *runtime constraint only*: a one-sided spring-damper “rope” applied as a per-physics-step external wrench to a single articulation body. The rope applies no force until the body drops past the rope length, then it pulls the body back toward the anchor.

This extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.robot_setup.virtual_gantry` and `isaacsim.robot_setup.virtual_gantry.ui`.

## Suspending a Robot

1. Add a robot to the stage.

2. Create the gantry from the menu: `Create` > `Robotics` > `Virtual Gantry`. This authors an `IsaacVirtualGantry` prim, placed above the selected prim by default. The prim is an `Xform`, and **its world position is the rope anchor**.

   **Note**

   The gantry prim carries no geometry, so it is not visible in the viewport and cannot be clicked there. Select it in the **Stage** panel; the transform gizmo then appears at the anchor position, and the anchor can be moved with the gizmo or by editing `Transform > Translate` in the property panel. The rope line and anchor marker are only drawn while the simulation is playing.

3. Select the gantry prim and, in the property panel, set the two relationships:
   - **Attach Body** - the articulation link the rope pulls on, typically the torso or pelvis.
   - **Articulation** - the robot’s articulation-root prim.

   **Note**

   If either relationship is unset or cannot be resolved, the gantry prim is skipped silently: no rope is created and no error is reported. If pressing **Play** produces no rope, check these two relationships first.

4. Press **Play**. The robot is caught by the rope once it drops past the rope length.

## Properties

| Property | Description |
| --- | --- |
| `Rope Length` | Slack rope length in meters. `-1` auto-derives it from the attach body’s height on the first physics step. |
| `Stiffness` | Rope spring stiffness `kp`, in N/m. Default `5000`. |
| `Damping` | Rope damping `kd`, in N*s/m. Default `800`. Applied only while the rope is extending. |
| `Body Offset` | Attach point offset in the body’s local frame, in meters. Default `(0, 0, 0.3)`. |
| `Min Rope Length` | Lower clamp for the rope length, in meters. |
| `EMA Alpha` | Smoothing factor for the rope extension-rate estimate. |
| `Enabled` | Admit at Play/resume; disabling removes an admitted rope on the next physics step. |
| `Visualize` | Draw the rope line and anchor marker as an overlay. |
| `Status` | Runtime rope state, written back by the runtime: `Slack`, `Taut` or `Disabled`. |
| `Attach Body` | The articulation link the rope pulls on. |
| `Articulation` | The robot’s articulation-root prim. |

Gains, rope length, anchor position, and visualization edits apply to admitted ropes during playback. Enable and wire gantries before Play. Newly created, newly enabled, or rewired gantries take effect at the next pause/resume or Stop/Play boundary. Disabled and unwired gantries create no physics objects; when no ropes remain, the gantry physics callback is released.

## Hotkeys

The viewport must have keyboard focus for these to fire.

| Key | Action |
| --- | --- |
| `G` | Toggle discovered gantries while inactive; toggle admitted ropes while playing. |
| `[` | Shorten the rope by 5 mm. |
| `]` | Lengthen the rope by 5 mm. |

The `[` and `]` adjustments are *transient*: they change the running rope without writing back to the prim. Disabling and re-enabling the gantry re-derives the rope and catches the robot where it currently is, rather than restoring the last adjusted height. Re-enabling a removed rope requires a pause/resume or Stop/Play boundary. Pause preserves surviving rope state.

## Driving the Gantry from Code

### Creating the Gantry Prim

```python
import omni.usd
from isaacsim.robot_setup.virtual_gantry import create_virtual_gantry

stage = omni.usd.get_context().get_stage()

# Authors an IsaacVirtualGantry prim. Its world position is the rope anchor,
# so place it above the robot. When an articulation is already on the stage it
# is auto-wired; otherwise wire it yourself (see below).
gantry_prim = create_virtual_gantry(stage, parent_path="/", anchor_z=2.0)
print(f"created {gantry_prim.GetPath()}")
```

### Wiring it to a Robot

Wire both relationships and enable the gantry before Play or resume. Discovery runs only while physics is inactive; playback does not admit newly wired or created gantries until the next start boundary.

```python
import isaacsim.robot_setup.virtual_gantry_schema as gantry_schema

R = gantry_schema.Relations

# The link the rope pulls on (e.g. the torso or pelvis).
gantry_prim.GetRelationship(R.GANTRY_ATTACH_BODY.name).SetTargets(["/Robot/torso_link"])
# The robot's articulation-root prim.
gantry_prim.GetRelationship(R.GANTRY_ARTICULATION.name).SetTargets(["/Robot"])
```

### Tuning the Rope

```python
A = gantry_schema.Attributes

# Slack rope length in meters; -1 auto-derives from the body's height on the
# first physics step.
gantry_prim.GetAttribute(A.GANTRY_ROPE_LENGTH.name).Set(-1.0)
# Spring stiffness kp (N/m) and damping kd (N*s/m). Damping is one-sided: it
# only acts while the rope is extending.
gantry_prim.GetAttribute(A.GANTRY_STIFFNESS.name).Set(5000.0)
gantry_prim.GetAttribute(A.GANTRY_DAMPING.name).Set(800.0)
# Attach point offset in the body's local frame (m).
gantry_prim.GetAttribute(A.GANTRY_BODY_OFFSET.name).Set((0.0, 0.0, 0.3))
# Draw the rope line and anchor marker.
gantry_prim.GetAttribute(A.GANTRY_VISUALIZE.name).Set(True)
```

### Toggling and Reading State

```python
# The runtime reads this attribute every physics step, so toggling it takes
# effect on the next step. This is what the Enable / Disable buttons and the
# G hotkey do.
gantry_prim.GetAttribute(A.GANTRY_ENABLED.name).Set(False)
gantry_prim.GetAttribute(A.GANTRY_ENABLED.name).Set(True)

# The runtime writes the rope state back: "Slack", "Taut" or "Disabled".
status = gantry_prim.GetAttribute(A.GANTRY_STATUS.name).Get()
print(f"rope status: {status}")
```

### Adjusting a Running Rope

Most of the gantry is driven through USD attributes, so no handle to the runtime is needed. The exception is the transient rope-length adjustment behind the `[` and `]` hotkeys, which mutates the live rope without touching the prim.

```python
from isaacsim.robot_setup.virtual_gantry import get_manager

# The live manager, or None when the extension is not running. Resolve it on
# use rather than caching it: it is rebuilt on stage close and timeline stop.
manager = get_manager()
if manager is not None:
    # Lengthen every managed rope by 5 mm. This adjustment is transient -- it
    # is not written back to the prim, so a disable -> enable re-derives the
    # rope and catches the robot where it currently is.
    manager.adjust_rope_length_all(0.005)
```

## Notes

- Multiple gantries are supported. Structural discovery runs while inactive; gantries created during playback wait for the next start boundary.
- The anchor uses the gantry prim’s position only. Its orientation is reserved for a future 6-DOF “soft fixture” mode.
- Newly admitted gantries re-anchor above the attach body’s current position. Disable the rope, then enable it while paused and resume to catch the robot where it is. Surviving ropes preserve their state across pause/resume.
- The rope line and anchor marker are drawn as an ephemeral overlay; nothing is authored into the stage, and they do not appear in renders or in a saved USD.
- Disable the rope once a policy is balancing on its own.

---

<!-- page: robot_motion_experimental/index | Robot Motion (Experimental) -->

# Robot Motion (Experimental)

Tool Reference

This section covers the experimental Motion Generation API, the libraries and controllers that build on it, and behavior-programming workflows that coordinate them. The API provides a unified framework for real-time motion generation across wheeled robots, manipulators, humanoids, and other robots.

## Controllers and motion generation

| Section | Description |
| --- | --- |
| [Quick Start](Robot_Simulation.md) | Get a robot moving in minutes with a ready-made controller. Covers a mobile robot path (differential drive) and a robot arm path (cuMotion RMPflow), both interactive. |
| [Motion Generation API](Robot_Simulation.md) | The unified framework underlying all controllers and integrations. Covers `RobotState` control spaces, the `BaseController` interface, controller composition, trajectory planning, and scene interaction. |
| [Controllers](Robot_Simulation.md) | Manipulator and wheeled-robot controllers built on the Motion Generation API. Covers tool pose tracking with `DifferentialIKController`, joint effort control with `JointImpedanceController`, hybrid tool motion and force control with `OperationalSpaceController`, and mobile robot control with `DifferentialDriveController`, `AckermannController`, and `HolonomicController`. |
| [cuMotion Integration](Robot_Simulation.md) | GPU-accelerated motion generation for manipulation. Covers RMPflow reactive control, graph-based motion planning, trajectory generation, and trajectory optimization. |
| [PINK Integration](Robot_Simulation.md) | Differential inverse kinematics via quadratic programming. Covers weighted multi-task IK, safety barriers (self-collision, workspace bounds), and QP solver selection. |
| [LEAPP Policy Deployment](Robot_Simulation.md) | Use tensor semantics to connect exported trained policies to a `LeappController`. Run a joint-position and setpoint example that produces joint efforts. |

## Deployment and behavior workflows

| Section | Description |
| --- | --- |
| [Controller deployment using OmniGraph](Robot_Simulation.md) | Deploy Motion Generation controllers with action graphs. Start with differential-drive velocity control, arm position control, or a custom controller, then use the shared node reference for integration details. |
| [Franka Pick and Place Example](Examples.md) | Combine RMPflow arm motion and gripper commands in a feedback-driven pick-and-place sequence, with interactive and standalone examples. |
| [State Machines for Robot Behavior](Robot_Simulation.md) | Structure reactive manipulation tasks with finite state machines, `py_trees`, or Omniverse Behavior Tree workflows. |

**See also**

The [MicroDuck goal navigation example](Robot_Simulation.md) drives a learned locomotion policy with Motion Generation controllers that plan around obstacles.

## Deprecated references

These references support existing workflows. For new development, start with the controllers and workflows above.

- [(Deprecated) Robot Simulation](Robot_Simulation.md) covers legacy articulation and mobile robot control, with links to their replacements.
- [(Deprecated) Robot Motion Generation](Robot_Simulation.md) covers the legacy Lula integration.

---

<!-- page: robot_motion_experimental/quick_start/index | Quick Start -->

# Quick Start

Tutorial

Get a robot moving with a ready-made controller. Pick the path that matches your robot — both are complete, runnable examples you can drive interactively.

| Path | What you get |
| --- | --- |
| [Mobile robot](Robot_Simulation.md) | A Jetbot you steer with sliders for speed and yaw rate. |
| [Robot arm](Robot_Simulation.md) | A Franka reaching for a target you drag around the viewport, avoiding an obstacle on the way. |

Every controller in the API shares one interface — `reset` and `forward` — so the shape of the loop below is the same whichever you use, and the same whether the controller ships with Isaac Sim or you write it yourself.

Run the mobile robot and robot arm examples from your Isaac Sim installation directory.

## Mobile Robot

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/differential_drive.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\differential_drive.py
```

### Define the RobotSpec

As always, start by defining the `RobotSpec` that you want to control. It names the robot’s joints and sites — the frames whose motion you command.

```python
    robot_spec = mg.RobotSpec(joint_space=robot.dof_names, site_space=["control_point"])
```

### Instantiate the controller

Pass the spec and wheel geometry to `DifferentialDriveController`:

```python
controller = ctrl.DifferentialDriveController(
    robot_spec=robot_spec,
    left_wheel_joint=LEFT_WHEEL_JOINT,
    right_wheel_joint=RIGHT_WHEEL_JOINT,
    wheel_radius=WHEEL_RADIUS,  # metres
    wheel_base=WHEEL_BASE,  # metres, centre-to-centre
    max_linear_speed=MAX_SPEED,  # optional clamp [m/s]
    max_angular_speed=MAX_YAW_RATE,  # optional clamp [rad/s]
)
```

Then, each physics step, say how fast you want the robot to go. `robot_spec.spatial_state(...)` uses the spec’s site space, and `names` selects the site for both velocity arrays. `as_robot_state=True` wraps the result in a `RobotState` ready to pass to the controller:

```python
# Both linear and angular velocities are required on the control point site.
setpoint = robot_spec.spatial_state(
    linear_velocities=wp.array([[v, 0.0, 0.0]], dtype=wp.float32),
    angular_velocities=wp.array([[0.0, 0.0, omega]], dtype=wp.float32),
    as_robot_state=True,
)
```

…and apply what comes back:

```python
desired_state = controller.forward(setpoint_state=setpoint, t=0.0)

if desired_state is not None and desired_state.joints is not None:
    if desired_state.joints.velocities is not None:
        robot.set_dof_velocity_targets(
            desired_state.joints.velocities,
            dof_indices=robot.get_dof_indices(desired_state.joints.velocity_names),
        )
```

You never compute a wheel speed. You state the motion you want a point on the robot to have, and the controller works out what the joints must do to produce it.

That point is a **site** — a named frame on the robot. Here the site is `"control_point"`, and what you give it is a **twist**: a linear and an angular velocity. The arm example below commands a site too, just with a pose instead of a twist.

The output carries the joint names it applies to, so `get_dof_indices(...)` maps them onto the articulation for you.

Drag the two sliders to change the speed and yaw rate while it drives.

## Robot Arm

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.cumotion/rmpflow_follow_target.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.cumotion\rmpflow_follow_target.py
```

### Setting Up the Scene

The goal the arm chases is nothing special — just a cube you can select and move with the translate gizmo.

```python
# The goal is an ordinary visual cube — drag it in the viewport to move the goal.
target = Cube(paths=TARGET_PRIM_PATH, sizes=0.04, positions=[0.5, 0.0, 0.7], colors=(1.0, 0.0, 0.0))
# Point the end effector down at the target rather than at it side-on.
target.set_world_poses(orientations=np.array([transform_utils.euler_angles_to_quaternion([0, np.pi, 0]).numpy()]))
```

The obstacle is an ordinary cube too. What makes it an *obstacle* is that it has a collision API applied, which is the marker the planner searches for.

```python
# Also an ordinary cube. What makes it an obstacle is the collision API, which is
# what the scene search below looks for.
Cube(OBSTACLE_PRIM_PATH, sizes=0.05, positions=[np.array([0.4, 0.0, 0.45])], colors=(0.4, 0.4, 0.4))
GeomPrim(OBSTACLE_PRIM_PATH, apply_collision_apis=True)
```

### Building the Planning World

A planner needs to know two things: what the robot is, and what is around it.

The first is a **robot configuration** — the arm’s kinematics and the collision spheres used to check it against the world. cuMotion ships tuned configurations for supported robots, so for a Franka you just ask for one by name.

```python
# cuMotion ships tuned configurations for supported robots, so you do not have to
# describe the arm's kinematics or collision spheres yourself.
robot_config = load_cumotion_supported_robot("franka")
```

The second comes from the stage. `SceneQuery` searches for prims the planner should care about — here, everything carrying a collision API within a box around the robot.

```python
# SceneQuery finds prims on the stage that the planner should treat as obstacles.
# Here: everything with a collision API in a 20 m box around the robot, minus the robot.
robot_positions, robot_orientations = robot.get_world_poses()
obstacles = SceneQuery().get_prims_in_aabb(
    search_box_origin=robot_positions.numpy()[0],
    search_box_minimum=[-10.0, -10.0, -10.0],
    search_box_maximum=[10.0, 10.0, 10.0],
    tracked_api=TrackableApi.PHYSICS_COLLISION,
    exclude_prim_paths=[ROBOT_PRIM_PATH],
)
```

Those prims still have to be turned into something a planner can test against. `ObstacleStrategy` decides how, per shape type. Our obstacle is a cube, so that is the one to configure — here setting the safety padding the arm keeps around it.

```python
# ObstacleStrategy says how each kind of shape is represented for planning, and how
# much clearance to keep around it. Our obstacle is a Cube, so configure that: keep
# its cube shape, and hold the arm 2 cm clear of it.
obstacle_strategy = ObstacleStrategy()
obstacle_strategy.set_default_configuration(Cube, ObstacleConfiguration("cube", 0.02))
```

`WorldBinding` ties those pieces together and keeps them live. It builds the planner’s collision world once, then tracks the prims so that moving one on the stage moves it for the planner too.

```python
# WorldBinding is the live link between the USD stage and the planner's collision
# world: it builds that world once, then keeps it in step as prims move.
world_binding = WorldBinding(
    world_interface=CumotionWorldInterface(device="cpu"),
    obstacle_strategy=obstacle_strategy,
    tracked_prims=obstacles,
    tracked_collision_api=TrackableApi.PHYSICS_COLLISION,
)

# populate the cuMotion planning world:
world_binding.initialize()

# update the robot position in the planning world:
world_binding.get_world_interface().update_world_to_robot_root_transforms(poses=(robot_positions, robot_orientations))

# Run this whenever you want to synchronize
# the poses of obstacles in the planning world
# to the USD scene.
world_binding.synchronize_transforms()
```

### Define the RobotSpec

As always, start by defining the `RobotSpec` that you want to control. It names the robot’s joints and sites. Here, the sites come from the robot configuration, and the tool frame is the site whose pose you command.

```python
# Sites are the named frames you can command. The robot configuration lists the ones
# cuMotion knows about; the first is the arm's tool frame (its end effector).
robot_joint_space = robot.dof_names
robot_site_space = robot_config.robot_description.tool_frame_names()
tool_frame = robot_site_space[0]

robot_spec = mg.RobotSpec(joint_space=robot_joint_space, site_space=robot_site_space)
```

### Instantiate the controller

Pass the spec, robot configuration, planning world, and tool frame to `RmpFlowController`. It turns a desired tool pose into joint position targets.

```python
controller = RmpFlowController(
    cumotion_robot=robot_config,
    cumotion_world_interface=world_binding.get_world_interface(),
    robot_spec=robot_spec,
    tool_frame=tool_frame,
)
```

### Running It

A setpoint is a `RobotState` describing what you want the site to do. Read the cube’s pose each step and use `robot_spec.spatial_state(...)` to assign both position and orientation to the tool frame. As in the mobile example, `as_robot_state=True` returns the complete setpoint.

```python
    positions, orientations = target.get_world_poses()
    setpoint = robot_spec.spatial_state(
        names=[tool_frame], positions=positions, orientations=orientations, as_robot_state=True
    )
```

`reset()` tells the controller where the robot currently is, so it starts from the real configuration rather than guessing. This is the one place the measured joint state is needed. `robot_spec.joint_state(...)` uses the spec’s joint order, which matches `robot.dof_names`, so you can pass the measured arrays directly and wrap them with `as_robot_state=True`.

```python
# reset() seeds the controller with where the robot actually is. It is the only place
# the measured joint state is needed — forward() runs open-loop from there.
measured_state = robot_spec.joint_state(
    positions=robot.get_dof_positions(),
    as_robot_state=True,
)
if not controller.reset(estimated_state=measured_state, t=0.0):
    raise RuntimeError("RmpFlowController failed to reset.")
```

The loop is then the same three beats as the mobile robot — setpoint, `forward()`, apply — plus one line to keep the planning world in step with the stage.

```python
sim_time = 0.0

while simulation_app.is_running():
    simulation_app.update()

    # Push any prim movement into the planning world, then solve for this step.
    world_binding.synchronize_transforms()
    # <start-setpoint-snippet>
    positions, orientations = target.get_world_poses()
    setpoint = robot_spec.spatial_state(
        names=[tool_frame], positions=positions, orientations=orientations, as_robot_state=True
    )
    # <end-setpoint-snippet>
    desired_state = controller.forward(setpoint_state=setpoint, t=sim_time)

    if desired_state is not None and desired_state.joints is not None and desired_state.joints.positions is not None:
        robot.set_dof_position_targets(
            positions=desired_state.joints.positions,
            dof_indices=robot.get_dof_indices(desired_state.joints.position_names),
        )

    sim_time += PHYSICS_DT
```

Drag the target around the scene and the tool follows, avoiding the obstacle. Move the obstacle and the robot reacts; `WorldBinding.synchronize_transforms()` keeps the cuMotion planning world updated to the latest pose of any obstacle it was initialized with.

## Next Steps

Both examples use the spec’s state helpers to prepare controller inputs. Where to go next depends on what you need:

- [Controllers](Robot_Simulation.md) — ready-made manipulator and mobile-base controllers: differential IK, joint impedance, operational space, differential drive, Ackermann, and holonomic.
- [cuMotion](Robot_Simulation.md) — beyond reactive RMPflow, cuMotion also does collision-free path planning and trajectory optimization.
- [PINK](Robot_Simulation.md) — differential IK with weighted tasks and safety barriers, for when you want to specify a pose *and* a posture *and* a constraint at once.
- [Motion Generation API](Robot_Simulation.md) — the framework itself: combining controllers into larger behaviors, driving them from a state machine, populating a planning world from USD, and writing your own controller when nothing off the shelf fits.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: motion_generation/index | Motion Generation (Experimental) -->

# Motion Generation (Experimental)

Tool Reference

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

### RobotSpec and RobotState: Layout and values

A `RobotSpec` defines the data layout shared by controllers and their `RobotState` objects:

- **Joint-space** - Ordered list of individual joints
- **Site-space** - Ordered list of specific reference frames (like end effectors, or other meaningful points of reference on the robot)
- **Signals** - Typed arrays for additional controller inputs and outputs

A `RobotState` holds values for that layout and can contain a subset of the declared data. Define the spec before constructing states and controllers so they share the same data layout.

The helpers on `RobotSpec` are the easiest way to create `RobotState` objects. For example, you can create states with joint positions, an end-effector position, or both:

```python
import warp as wp
from isaacsim.robot_motion.experimental.motion_generation import RobotSpec

spec = RobotSpec(joint_space=["shoulder", "elbow"], site_space=["end_effector"])

# Joint positions.
joint_state = spec.joint_state(
    positions=wp.array([0.0, 0.5], dtype=wp.float32, device="cpu"),
    as_robot_state=True,
)

# End-effector position.
site_state = spec.spatial_state(
    positions=wp.array([[0.5, 0.0, 0.25]], dtype=wp.float32, device="cpu"),
    as_robot_state=True,
)

# Combine joint and site data in one state.
combined_state = spec.state(joints=joint_state.joints, sites=site_state.sites)
```

All three states share the same spec. Only the supplied quantities have values; omitted quantities remain undefined.

### BaseController: The Interface

All motion generation in this API is based on the `BaseController` interface. A controller is a component that takes the current robot state and produces a desired robot state for the next time step. Each controller declares its `RobotSpec`; its input and output states must have matching specs. Controllers composed into a control system also use matching specs.

Every controller implements two key methods:

- `reset()` - Initializes the controller to a safe starting state before the controller starts running
- `forward()` - Computes the next desired robot state at every time step

Controllers can be simple (such as following a trajectory) or complex (combining multiple sub-controllers). All controllers share the same interface, enabling composition and integration. Both methods take keyword-only arguments: `t` is required, and `estimated_state` and `setpoint_state` default to `None`. Pass only the states a controller needs.

### Controller Composition

The API provides several convenient controller composition classes for building complex behaviors from simpler controllers:

- `ChainedController` - Runs controllers sequentially, passing the output of one as input to the next
- `CombinedController` - Runs multiple controllers simultaneously and combines their outputs, supporting independent control of different parts of the robot
- `SelectableController` - Supports runtime controller switching for seamless integration with higher-level control systems, including state machines and behavior trees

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

Tool Reference

The Motion Generation API provides tools for interacting with the USD scene to support motion planning. These tools separate motion generation collision modeling from simulation collision modeling, giving you flexibility in how you represent the world.

All code examples in this section come from a single Script Editor file. Run the standalone wrapper from your Isaac Sim installation directory.

**Linux**

```bash
# Scene interaction with SceneQuery, WorldInterface, ObstacleStrategy, and WorldBinding
./python.sh standalone_examples/api/isaacsim.robot_motion.experimental.motion_generation/scene_interaction_example.py
```

**Windows PowerShell**

```powershell
# Scene interaction with SceneQuery, WorldInterface, ObstacleStrategy, and WorldBinding
.\python.bat standalone_examples\api\isaacsim.robot_motion.experimental.motion_generation\scene_interaction_example.py
```

Alternatively, paste the following complete script into the Script Editor (**Window > Script Editor**) and click **Run**. The script creates a new stage and runs asynchronously; it leaves Isaac Sim open when it finishes. The tutorial below explains the script piece by piece.

**Complete Script Editor example**

```python
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Script Editor example demonstrating scene interaction with the Motion Generation API.

This example shows how to use SceneQuery, ObstacleStrategy, WorldInterface, and WorldBinding
to connect USD scene objects to a motion planning library.

Note: The scene setup function creates a simple example scene, but in practice your scene
could come from anywhere - a USD file, procedurally generated, loaded from a database, etc.
"""

import asyncio
from typing import Any

import isaacsim.core.experimental.utils.stage as stage_utils
import isaacsim.robot_motion.experimental.motion_generation as mg
import numpy as np
from isaacsim.core.experimental.objects import Cube, Mesh, Sphere
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim
from isaacsim.core.experimental.utils import app as app_utils
from isaacsim.core.rendering_manager import ViewportManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.experimental.motion_generation import WorldInterface


# ============================================================================
# 2. Scene Setup
# ============================================================================
# <start-setup-scene-snippet>
async def setup_scene() -> None:
    """Create a simple example scene with obstacles.

    The scene is created from the default template, which includes a ground plane and lights.
    In practice, your scene could come from:
    - A USD file loaded via open_stage()
    - Procedurally generated content
    - A database or asset library
    - Any other source - the Motion Generation API doesn't care where the scene comes from
    """
    # Create a new stage from the default template.
    await stage_utils.create_new_stage_async(template="default stage")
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
    RigidPrim(["/World/Mesh1", "/World/Mesh2"], masses=1.0)

    # Set camera view
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[3.0, 3.0, 2.0], target=[0.0, 0.0, 0.5])

    print("Scene setup complete")


# <end-setup-scene-snippet>


# ============================================================================
# 3. SceneQuery: Finding Objects
# ============================================================================
# <start-scene-query-snippet>
def demonstrate_scene_query() -> list[str]:
    """Demonstrate using SceneQuery to find objects in the scene.

    Returns:
        Collision prim paths inside the search bounds, excluding the ground plane.
    """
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


# <end-scene-query-snippet>


# ============================================================================
# 4. ObstacleStrategy: Representation Management
# ============================================================================
# <start-obstacle-strategy-snippet>
def demonstrate_obstacle_strategy(obstacle_paths: list[str]) -> mg.ObstacleStrategy:
    """Demonstrate configuring obstacle representations with ObstacleStrategy.

    Args:
        obstacle_paths: Collision prim paths that may receive per-object configuration overrides.

    Returns:
        Obstacle strategy configured with mesh representations and safety tolerances.
    """
    # Create an obstacle strategy
    strategy = mg.ObstacleStrategy()

    # Set default representation for Mesh shape type to OBB with large safety tolerance
    # of 0.15 meters.
    strategy.set_default_configuration(Mesh, mg.ObstacleConfiguration(representation="obb", safety_tolerance=0.15))

    # Set per-object overrides for specific prims
    # Mesh2 needs more faithful representation for interaction, so use triangulated mesh
    # with smaller safety tolerance (1cm)
    overrides = {}
    mesh2_path = "/World/Mesh2"
    if mesh2_path in obstacle_paths:
        overrides[mesh2_path] = mg.ObstacleConfiguration(representation="triangulated_mesh", safety_tolerance=0.01)
        strategy.set_configuration_overrides(overrides)

    # Set default safety tolerance for all other shapes
    # This will be overridden for all Mesh types (which will have 15cm padding),
    # And for "/World/Mesh2" (which will have 1cm padding).
    strategy.set_default_safety_tolerance(0.05)  # 5cm padding

    return strategy


# <end-obstacle-strategy-snippet>


# ============================================================================
# 5. WorldInterface: Connecting to Motion Planning Libraries
# ============================================================================
# <start-world-interface-snippet>
class ExampleWorldInterface(WorldInterface):
    """Example implementation of WorldInterface.

    In practice, you would implement this to translate obstacle data into your
    planning library's world representation. The methods receive pure data:
    positions, orientations, radii, sizes, etc. as warp arrays - not USD objects.

    For example, if using cumotion, you would add obstacles to their WorldModel here.
    """

    def __init__(self) -> None:
        # In a real implementation, this would initialize your planning library's world
        # e.g., self.world_model = cumotion.WorldModel()
        self.obstacles = {}

    # <start-add-spheres-snippet>
    def add_spheres(
        self,
        prim_paths: list[str],
        radii: Any,
        scales: Any,
        safety_tolerances: Any,
        poses: tuple[Any, Any],
        enabled_array: Any,
    ) -> None:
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

    # <end-add-spheres-snippet>

    def add_cubes(
        self,
        prim_paths: list[str],
        sizes: Any,
        scales: Any,
        safety_tolerances: Any,
        poses: tuple[Any, Any],
        enabled_array: Any,
    ) -> None:
        """Add cubes to your planning library using the provided data.

        Args:
            prim_paths: Prim paths (Useful as unique identifiers)
            sizes: Cube side lengths as warp array (shape [N, 1])
            scales: Scale factors as warp array
            safety_tolerances: Safety margins as warp array (shape [N, 1])
            poses: Tuple of (positions, orientations) as warp arrays
            enabled_array: Enabled flags as warp array (shape [N, 1])
        """
        positions, orientations = poses
        for i, path in enumerate(prim_paths):
            # Extract data from warp arrays (all are shape [N, 1])
            size = sizes.numpy()[i, 0] + safety_tolerances.numpy()[i, 0]
            position = positions.numpy()[i]
            orientation = orientations.numpy()[i]

            # In a real implementation, you would add this to your planning library here
            # e.g., self.world_model.add_cube(path, size, position, orientation)
            self.obstacles[path] = {
                "type": "cube",
                "size": size,
                "position": position,
                "orientation": orientation,
            }

    def add_triangulated_meshes(
        self,
        prim_paths: list[str],
        points: list[Any],
        face_vertex_indices: list[Any],
        scales: Any,
        safety_tolerances: Any,
        poses: tuple[Any, Any],
        enabled_array: Any,
    ) -> None:
        """Add triangulated meshes to your planning library using the provided data.

        Args:
            prim_paths: Prim paths (Useful as unique identifiers)
            points: Vertex positions for each mesh (list of warp arrays)
            face_vertex_indices: Triangle vertex indices for each mesh (list of warp arrays)
            scales: Scale factors as warp array
            safety_tolerances: Safety margins as warp array (shape [N, 1])
            poses: Tuple of (positions, orientations) as warp arrays
            enabled_array: Enabled flags as warp array (shape [N, 1])
        """
        positions, orientations = poses
        for i, path in enumerate(prim_paths):
            # Extract data from warp arrays (all are shape [N, 1])
            position = positions.numpy()[i]
            orientation = orientations.numpy()[i]
            safety_tolerance = safety_tolerances.numpy()[i, 0]
            num_triangles = len(face_vertex_indices[i].numpy()) // 3 if i < len(face_vertex_indices) else 0

            # In a real implementation, you would add this to your planning library here
            # e.g., self.world_model.add_triangulated_mesh(path, points[i], face_vertex_indices[i], position, orientation, safety_tolerance)
            self.obstacles[path] = {
                "type": "triangulated_mesh",
                "position": position,
                "orientation": orientation,
                "safety_tolerance": safety_tolerance,
                "num_triangles": num_triangles,
            }

    def add_oriented_bounding_boxes(
        self,
        prim_paths: list[str],
        centers: Any,
        rotations: Any,
        half_side_lengths: Any,
        scales: Any,
        safety_tolerances: Any,
        poses: tuple[Any, Any],
        enabled_array: Any,
    ) -> None:
        """Add oriented bounding boxes to your planning library using the provided data.

        Args:
            prim_paths: Prim paths (Useful as unique identifiers)
            centers: Local center positions for each bounding box.
            rotations: Local rotations as quaternions (w, x, y, z) for each bounding box.
            half_side_lengths: Half extents along each axis for each bounding box.
            scales: Scale factors as warp array.
            safety_tolerances: Safety margins as warp array.
            poses: Tuple of (positions, orientations) as warp arrays.
            enabled_array: Enabled flags as warp array.
        """
        positions, orientations = poses
        centers_np = centers.numpy()
        rotations_np = rotations.numpy()
        half_side_lengths_np = half_side_lengths.numpy()
        for i, path in enumerate(prim_paths):
            # Extract data from warp arrays
            position = positions.numpy()[i]
            orientation = orientations.numpy()[i]
            safety_tolerance = safety_tolerances.numpy()[i, 0]
            center = centers_np[i]
            rotation = rotations_np[i]
            half_extents = half_side_lengths_np[i]

            # In a real implementation, you would add this to your planning library here
            # e.g., self.world_model.add_obb(path, center, rotation, half_extents, position, orientation, safety_tolerance)
            self.obstacles[path] = {
                "type": "oriented_bounding_box",
                "center": center,
                "rotation": rotation,
                "half_extents": half_extents,
                "position": position,
                "orientation": orientation,
                "safety_tolerance": safety_tolerance,
            }

    def add_planes(
        self,
        prim_paths: list[str],
        axes: list[str],
        lengths: Any,
        widths: Any,
        scales: Any,
        safety_tolerances: Any,
        poses: tuple[Any, Any],
        enabled_array: Any,
    ) -> None:
        """Add planes to your planning library using the provided data.

        Args:
            prim_paths: Prim paths (Useful as unique identifiers)
            axes: Normal axis for each plane (list of "X", "Y", or "Z")
            lengths: Plane lengths as warp array (shape [N, 1])
            widths: Plane widths as warp array (shape [N, 1])
            scales: Scale factors as warp array
            safety_tolerances: Safety margins as warp array (shape [N, 1])
            poses: Tuple of (positions, orientations) as warp arrays
            enabled_array: Enabled flags as warp array (shape [N, 1])
        """
        positions, orientations = poses
        for i, path in enumerate(prim_paths):
            # Extract data from warp arrays (all are shape [N, 1] for scalars)
            position = positions.numpy()[i]
            orientation = orientations.numpy()[i]
            safety_tolerance = safety_tolerances.numpy()[i, 0]
            axis = axes[i] if i < len(axes) else "Z"
            length = lengths.numpy()[i, 0]
            width = widths.numpy()[i, 0]

            # In a real implementation, you would add this to your planning library here
            # e.g., self.world_model.add_plane(path, axis, length, width, position, orientation, safety_tolerance)
            self.obstacles[path] = {
                "type": "plane",
                "axis": axis,
                "length": length,
                "width": width,
                "position": position,
                "orientation": orientation,
                "safety_tolerance": safety_tolerance,
            }

    # <start-update-transforms-snippet>
    def update_obstacle_transforms(self, prim_paths: list[str], poses: tuple[Any, Any]) -> None:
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

    # <end-update-transforms-snippet>

    # <start-update-sphere-properties-snippet>
    def update_sphere_properties(self, prim_paths: list[str], radii: Any) -> None:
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

    # <end-update-sphere-properties-snippet>

    # Note: In a real implementation, you might also implement:
    # - add_cones, add_cylinders, add_capsules, add_planes, etc.
    # - update_obstacle_enables, update_obstacle_scales, etc.
    # - All other useful methods required by WorldInterface,
    # - depending on your planning library's needs.


# <end-world-interface-snippet>


# ============================================================================
# 6. WorldBinding: Synchronizing Scene to Your Planning Library
# ============================================================================
# <start-world-binding-snippet>
def demonstrate_world_binding(
    obstacle_paths: list[str], obstacle_strategy: mg.ObstacleStrategy
) -> tuple[mg.WorldBinding, ExampleWorldInterface]:
    """Demonstrate using WorldBinding to synchronize scene to planning library.

    Args:
        obstacle_paths: Collision prim paths for the binding to track.
        obstacle_strategy: Representation and safety-tolerance policy for tracked obstacles.

    Returns:
        Initialized binding and the planning-world adapter populated by that binding.
    """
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

    # In your simulation loop, update the poses of moving obstacles:
    # binding.synchronize_transforms()

    return binding, world_interface


# <end-world-binding-snippet>


# ============================================================================
# 7. Complete Workflow
# ============================================================================
# <start-main-snippet>
async def main() -> None:
    """Run the complete scene interaction workflow."""
    print("=" * 60)
    print("Motion Generation API - Scene Interaction Example")
    print("=" * 60)

    # Setup scene (could come from anywhere - USD file, procedural, etc.)
    await setup_scene()

    # Initialize physics
    SimulationManager.setup_simulation(dt=1.0 / 60.0)

    # Step 1: Find obstacles using SceneQuery
    obstacle_paths = demonstrate_scene_query()

    if len(obstacle_paths) == 0:
        print("\nNo obstacles found in scene. Exiting.")
        return

    # Step 2: Configure obstacle representations
    obstacle_strategy = demonstrate_obstacle_strategy(obstacle_paths)

    # Step 3: Create WorldInterface and WorldBinding
    binding, world_interface = demonstrate_world_binding(obstacle_paths, obstacle_strategy)

    # Step 4: Demonstrate updating (simulate scene changes)

    # Pick a target object to print its pose
    target_path = "/World/Mesh1"

    # Keep the scene visible for 500 application frames before starting playback.
    await app_utils.update_app_async(steps=500)

    app_utils.play()

    def synchronize_world(_step: int, _steps: int) -> None:
        """Synchronize and print the target obstacle after each application update."""
        binding.synchronize_transforms()

        obstacle = world_interface.obstacles[target_path]
        position = obstacle["position"]
        orientation = obstacle["orientation"]
        print(f"  WorldBinding update - {target_path}:")
        print(f"    Position: [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}]")
        print(
            f"    Orientation (quat wxyz): [{orientation[0]:.3f}, {orientation[1]:.3f}, {orientation[2]:.3f}, {orientation[3]:.3f}]"
        )

    # Run simulation loop
    await app_utils.update_app_async(steps=25, callback=synchronize_world)

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  SceneQuery found {len(obstacle_paths)} obstacles")
    print(f"  WorldInterface translated {len(world_interface.obstacles)} obstacles to planning library")
    print(f"  WorldBinding kept planning library synchronized with scene")
    print("\nComplete workflow demonstrated successfully!")

    # Stop timeline
    app_utils.pause()


# <end-main-snippet>


if __name__ == "__main__":
    # Schedule the workflow without blocking the Script Editor or the application update loop.
    example_task = asyncio.ensure_future(main())
```

## SceneQuery: Finding Objects

`SceneQuery` lets you search the USD scene for objects matching specific criteria. It’s useful for finding obstacles, robots, or other objects in your scene.

The most common use is finding collision objects in a region:

```python
def demonstrate_scene_query() -> list[str]:
    """Demonstrate using SceneQuery to find objects in the scene.

    Returns:
        Collision prim paths inside the search bounds, excluding the ground plane.
    """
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
def demonstrate_obstacle_strategy(obstacle_paths: list[str]) -> mg.ObstacleStrategy:
    """Demonstrate configuring obstacle representations with ObstacleStrategy.

    Args:
        obstacle_paths: Collision prim paths that may receive per-object configuration overrides.

    Returns:
        Obstacle strategy configured with mesh representations and safety tolerances.
    """
    # Create an obstacle strategy
    strategy = mg.ObstacleStrategy()

    # Set default representation for Mesh shape type to OBB with large safety tolerance
    # of 0.15 meters.
    strategy.set_default_configuration(Mesh, mg.ObstacleConfiguration(representation="obb", safety_tolerance=0.15))

    # Set per-object overrides for specific prims
    # Mesh2 needs more faithful representation for interaction, so use triangulated mesh
    # with smaller safety tolerance (1cm)
    overrides = {}
    mesh2_path = "/World/Mesh2"
    if mesh2_path in obstacle_paths:
        overrides[mesh2_path] = mg.ObstacleConfiguration(representation="triangulated_mesh", safety_tolerance=0.01)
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
    def add_spheres(
        self,
        prim_paths: list[str],
        radii: Any,
        scales: Any,
        safety_tolerances: Any,
        poses: tuple[Any, Any],
        enabled_array: Any,
    ) -> None:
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
    def update_obstacle_transforms(self, prim_paths: list[str], poses: tuple[Any, Any]) -> None:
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
    def update_sphere_properties(self, prim_paths: list[str], radii: Any) -> None:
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
3. Extracts initial obstacle data (positions, orientations, shapes, scales, and enabled state) from USD
4. Calls your `WorldInterface` implementation to add obstacles and update their transforms

This keeps tracked obstacle transforms in sync with the simulation scene. The `WorldBinding` handles the USD interaction, while your `WorldInterface` works with the extracted data.

To use `WorldBinding` with your `WorldInterface` implementation:

```python
def demonstrate_world_binding(
    obstacle_paths: list[str], obstacle_strategy: mg.ObstacleStrategy
) -> tuple[mg.WorldBinding, ExampleWorldInterface]:
    """Demonstrate using WorldBinding to synchronize scene to planning library.

    Args:
        obstacle_paths: Collision prim paths for the binding to track.
        obstacle_strategy: Representation and safety-tolerance policy for tracked obstacles.

    Returns:
        Initialized binding and the planning-world adapter populated by that binding.
    """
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

    # In your simulation loop, update the poses of moving obstacles:
    # binding.synchronize_transforms()

    return binding, world_interface
```

**Note**

**Scene Validation During Initialization**

When you call `WorldBinding.initialize()`, the binding automatically performs scene validation on all tracked prims. For each tracked prim, it searches all parent prims in the hierarchy to ensure:

- No parent prims have local scaling other than [1,1,1] (identity scaling)
- No parent prims have point scaling (`xformOp:scale:unitsResolve`) other than [1,1,1] (unity scaling)

This validation prevents unexpected shearing of reference frames that can occur when non-identity scaling is applied to ancestor prims. If any invalid ancestors are found, initialization will raise an `AssertionError` with details about which prims have invalid scaling.

In general, you should avoid putting non-uniform scaling (or any scaling other than [1,1,1]) on any prim that has child prims. This restriction may be loosened in the future, but for now it ensures that local scales match world scales, which is required for correct world-space operations.

### Synchronizing transforms

`WorldBinding` initializes obstacle properties once and provides `WorldBinding.synchronize_transforms()` for synchronizing obstacle positions and orientations:

- `WorldBinding.synchronize_transforms()` updates all tracked obstacle poses. Call it every frame, or whenever rigid-body obstacles move. Changes to shape properties, local scales, and collision-enabled state after initialization are not synchronized; create a new `WorldBinding` to capture a new configuration.

## How It All Fits Together

The scene interaction components work in two separate workflows:

**Configuration Workflow** - Finding and configuring obstacle representations:

**SceneQuery discovers objects in the USD scene, ObstacleStrategy configures how they should be represented, and WorldBinding initializes the planning library’s world model.**

**Data Flow** - Extracting and translating obstacle data:

**WorldBinding extracts updated transforms and properties from USD, updating the WorldInterface.**

## Complete Workflow

Here’s the complete example showing how all the pieces fit together. Notice that the scene setup function creates a basic example scene, but emphasizes that the scene could come from anywhere:

```python
async def setup_scene() -> None:
    """Create a simple example scene with obstacles.

    The scene is created from the default template, which includes a ground plane and lights.
    In practice, your scene could come from:
    - A USD file loaded via open_stage()
    - Procedurally generated content
    - A database or asset library
    - Any other source - the Motion Generation API doesn't care where the scene comes from
    """
    # Create a new stage from the default template.
    await stage_utils.create_new_stage_async(template="default stage")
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
    RigidPrim(["/World/Mesh1", "/World/Mesh2"], masses=1.0)

    # Set camera view
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=[3.0, 3.0, 2.0], target=[0.0, 0.0, 0.5])

    print("Scene setup complete")
```

The async main function demonstrates the complete workflow, including transform synchronization:

```python
async def main() -> None:
    """Run the complete scene interaction workflow."""
    print("=" * 60)
    print("Motion Generation API - Scene Interaction Example")
    print("=" * 60)

    # Setup scene (could come from anywhere - USD file, procedural, etc.)
    await setup_scene()

    # Initialize physics
    SimulationManager.setup_simulation(dt=1.0 / 60.0)

    # Step 1: Find obstacles using SceneQuery
    obstacle_paths = demonstrate_scene_query()

    if len(obstacle_paths) == 0:
        print("\nNo obstacles found in scene. Exiting.")
        return

    # Step 2: Configure obstacle representations
    obstacle_strategy = demonstrate_obstacle_strategy(obstacle_paths)

    # Step 3: Create WorldInterface and WorldBinding
    binding, world_interface = demonstrate_world_binding(obstacle_paths, obstacle_strategy)

    # Step 4: Demonstrate updating (simulate scene changes)

    # Pick a target object to print its pose
    target_path = "/World/Mesh1"

    # Keep the scene visible for 500 application frames before starting playback.
    await app_utils.update_app_async(steps=500)

    app_utils.play()

    def synchronize_world(_step: int, _steps: int) -> None:
        """Synchronize and print the target obstacle after each application update."""
        binding.synchronize_transforms()

        obstacle = world_interface.obstacles[target_path]
        position = obstacle["position"]
        orientation = obstacle["orientation"]
        print(f"  WorldBinding update - {target_path}:")
        print(f"    Position: [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}]")
        print(
            f"    Orientation (quat wxyz): [{orientation[0]:.3f}, {orientation[1]:.3f}, {orientation[2]:.3f}, {orientation[3]:.3f}]"
        )

    # Run simulation loop
    await app_utils.update_app_async(steps=25, callback=synchronize_world)

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  SceneQuery found {len(obstacle_paths)} obstacles")
    print(f"  WorldInterface translated {len(world_interface.obstacles)} obstacles to planning library")
    print(f"  WorldBinding kept planning library synchronized with scene")
    print("\nComplete workflow demonstrated successfully!")

    # Stop timeline
    app_utils.pause()
```

## Running the Example

When you run the example, verify that you receive a group of objects falling in the simulation. The example demonstrates how `WorldBinding` synchronizes obstacle data from the USD scene to your planning library as the objects move.

**Objects falling under gravity.**

You should see output in the terminal or Script Editor console showing the synchronization updates. As expected, the synchronizations show `/World/Mesh1` (the thin box) free falling, and then rotating as it hits the ground.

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
4. `WorldBinding` - Extracts initial obstacle data from USD, applies `ObstacleStrategy` configurations, and synchronizes tracked obstacle transforms

This separation of concerns means you can: * Use different collision representations for planning vs simulation * Update your planning library’s world efficiently * Customize obstacle representations per object * Integrate with any motion planning library by implementing `WorldInterface` * Work with pure data structures - `WorldInterface` doesn’t require direct USD interaction

## Next Steps

- Building custom controllers for specific needs
- Composing controllers for complex behaviors

For detailed API reference, see the individual class documentation.

---

<!-- page: motion_generation/mobile_robot_control_example | Controllers and the RobotState -->

# Controllers and the RobotState

Tool Reference

This tutorial demonstrates building a complete robot controller using the Motion Generation API’s fundamental building blocks:

- `RobotState` class
- `BaseController` interface

The `BaseController` interface works for mobile robots, articulations, and combined systems such as humanoids. This tutorial creates a differential drive controller for a Jetbot, with optional composition of a low-pass filter controller for improved robustness in noisy conditions.

You’ll build a controller that:

- Converts desired robot velocities into wheel commands
- Applies filtering for smooth motion
- Runs in a real-time simulation loop

All code examples come from the standalone script `mobile_robot_control_example.py`.

Run it from your Isaac Sim installation directory.

**Linux**

```bash
# Mobile robot controller with differential drive and optional filtering
./python.sh standalone_examples/api/isaacsim.robot_motion.experimental.motion_generation/mobile_robot_control_example.py
```

**Windows PowerShell**

```powershell
# Mobile robot controller with differential drive and optional filtering
.\python.bat standalone_examples\api\isaacsim.robot_motion.experimental.motion_generation\mobile_robot_control_example.py
```

**Note**

You can run this example with the arguments `--noise` and `--filter` to see how the Jetbot performs with different combinations of noise and filtering enabled. For example, try running with neither argument to see performance under ideal conditions and no filtering. Try `--noise` to see the adverse effects on the controller performance under noisy input conditions. Finally, try `--filter --noise` to see the controller’s robustness under noisy input conditions with filtering enabled:

**Linux**

```bash
# Run with noise and filtering enabled
./python.sh standalone_examples/api/isaacsim.robot_motion.experimental.motion_generation/mobile_robot_control_example.py --noise --filter
```

**Windows PowerShell**

```powershell
# Run with noise and filtering enabled
.\python.bat standalone_examples\api\isaacsim.robot_motion.experimental.motion_generation\mobile_robot_control_example.py --noise --filter
```

## Understanding Control Spaces

Before building controllers with the `BaseController` interface, you must understand `RobotState` and **control spaces**. Control spaces are fundamental to how the Motion Generation API works, and getting them right from the start will prevent many common issues.

### What Are Control Spaces?

Control spaces represent the **full shared space** that all your controllers will use. They define the ordered list of names (joints or sites) that all controllers working together must agree upon.

For example, if you’re designing a collection of 6 controllers that will all share control over nine joints, they all need to know the same ordering of those nine joints. This shared ordering is the **joint space** (`spec.joint_space`). Similarly, named frames share the **site space** (`spec.site_space`). For non-joint and non-site data, use a **signal** (`spec.signals`).

Declare these spaces in a `RobotSpec` and pass it to each controller. States constructed through the spec’s helpers use the same layouts automatically.

### The Ideal Workflow

The recommended workflow is to **define your spaces first**, before creating any controllers:

1. **Define your joint space**: Create an ordered list of all joint names that any controller might control
2. **Define your site space**: Create an ordered list of all site names (end effectors, tool frames) whose poses you want to control
3. **Define your signals**: Create all of the required `SignalKey` objects for your control space (this will be shown in examples)

Declare these spaces in one `RobotSpec`, then pass it to all your controllers. This ensures all controllers share the same understanding of the robot’s structure and prevents errors when combining states from different controllers.

Control spaces are often obtained from your robot representation (for example, `Articulation.dof_names` for joint space). However, controllers don’t depend on these sources; they work with any ordered list of names, making them flexible and usable with any robot definition.

### RobotState Structure

`RobotState` is a unified representation that supports controlling different parts of the robot in different ways. A `RobotState` can contain:

- `joints` - A `JointState` containing joint positions, velocities, and efforts
- `sites` - A `SpatialState` containing poses, twists, forces, moments, and force application positions of named frames on the robot
- `signals` - A mapping of declared signal keys to typed arrays

The `JointState` and `SpatialState` objects are the joint and spatial **substates** of a `RobotState`. Each field is optional; for example, a wheel controller can return a RobotState containing only a JointState with wheel velocities. Even within a substate, a controller can supply only the joints, sites, and quantities it needs.

### Creating RobotStates with Control Spaces

Once you have defined the full control space in your `RobotSpec`, you can use it to build states without repeating those space definitions. For example, to command the velocities of just the two wheels, use `spec.joint_state(names=wheel_names, velocities=wheel_velocities, as_robot_state=True)`. This creates a `RobotState` containing a `JointState` for those wheels; the other joints and quantities remain undefined.

Use **partial states** to supply only the joints and quantities you need:

```python
import warp as wp
from isaacsim.robot_motion.experimental.motion_generation import RobotSpec

arm_names = ["shoulder", "elbow"]
wheel_names = ["left_wheel", "right_wheel"]
spec = RobotSpec(joint_space=arm_names + wheel_names)
arm_positions = wp.array([0.2, 0.4], dtype=wp.float32, device="cpu")
arm_velocities = wp.array([0.0, 0.0], dtype=wp.float32, device="cpu")
wheel_velocities = wp.array([1.0, 1.0], dtype=wp.float32, device="cpu")

# Apply positions and velocities to the same subset of joints.
shared_state = spec.joint_state(
    names=arm_names,
    positions=arm_positions,
    velocities=arm_velocities,
    as_robot_state=True,
)

# Apply positions to the arm and velocities to the wheels.
# Each quantity has its own (names, values) pair; omit shared names.
mixed_state = spec.joint_state(
    positions=(arm_names, arm_positions),
    velocities=(wheel_names, wheel_velocities),
    as_robot_state=True,
)

# Leave quantities undefined by omitting them or passing None.
# Here, only wheel velocities are defined; positions and efforts are not.
velocity_state = spec.joint_state(
    names=wheel_names,
    positions=None,
    velocities=wheel_velocities,
    as_robot_state=True,
)

# Supply all joints without names, in the order declared by spec.joint_space.
full_state = spec.joint_state(
    positions=wp.array([0.2, 0.4, 0.0, 0.0], dtype=wp.float32, device="cpu"),
    velocities=wp.array([0.0, 0.0, 1.0, 1.0], dtype=wp.float32, device="cpu"),
    as_robot_state=True,
)
```

For named frames, `spec.spatial_state(...)` works the same way, using the spec’s site space. Pass `as_robot_state=True` when you want to send just that joint or spatial state to a controller. Without it, these helpers return a `JointState` or `SpatialState`, which you can put together with signals using `spec.state(joints=joint_state, sites=spatial_state, ...)`. Use these helpers for controller inputs and outputs.

For example, supply forces, moments, and force application positions for a site:

```python
import warp as wp
from isaacsim.robot_motion.experimental.motion_generation import RobotSpec

spec = RobotSpec(site_space=["tool"])
state = spec.spatial_state(
    names=["tool"],
    forces=wp.array([[1.0, 0.0, 0.0]], dtype=wp.float32, device="cpu"),
    moments=wp.array([[0.0, 0.0, 0.0]], dtype=wp.float32, device="cpu"),
    force_positions=wp.array([[0.0, 0.25, 0.0]], dtype=wp.float32, device="cpu"),
    as_robot_state=True,
)
```

Each quantity is optional and can select a different subset of sites. `SpatialState` stores the supplied forces, moments, and application positions separately. It does not compute a resultant moment from a force and its application position.

## Combining RobotStates

The `combine_robot_states()` function lets you merge two `RobotState` objects together. This enables different controllers to control different parts of the robot simultaneously.

For example, one controller might control the robot’s arm joints while another controls the gripper, and a third controls the base position. The combine function will return `None` if the states cannot be combined. This happens when:

- Two `RobotState` objects try to define the same property of the same joint or frame (that is, both try to define the velocity of the same joint, or orientation of the same site).
- The states have incompatible `RobotSpec` declarations.
- Both states provide the same signal.

Defining your spaces first is critical. If controllers use different space definitions, their states cannot be combined.

## The Controller Interface

Next, you need to understand the `BaseController` interface. Controllers are central to the Motion Generation API. They compute desired robot states based on the current state and optional setpoints.

Every controller in the Motion Generation API implements the `BaseController` interface, which defines two essential methods:

- `reset()` - Initializes the controller to a safe starting state. Called one time, immediately before the controller starts running.

- `forward()` - Computes the desired robot state for the next time step. Called every time step with:

  - the current clock time
  - an optional estimated `RobotState`, and
  - an optional setpoint `RobotState` (the goal).

Both methods take keyword-only arguments:

- Always supply `t`. The `estimated_state` and `setpoint_state` arguments default to `None`.
- Each controller defines the state information it needs. If required information is missing, `reset` returns `False` and `forward` returns `None`.
- Extra state information is harmless: the controller ignores quantities it does not use. Supplied states must still match the controller’s spec.
- Omit states the controller does not use. For example, a trajectory follower needs only `reset(t=t)` and `forward(t=t)`.

## Controller Composition

The API provides several convenient classes to compose controllers together in common patterns:

### Combined Controllers

`CombinedController` runs multiple controllers simultaneously and combines their outputs. This is perfect when you want different controllers to control different parts of the robot. The `CombinedController` automatically merges the outputs. If the controllers don’t try to control the same joints or frames, their states are combined seamlessly.

### Chained Controllers

`ChainedController` runs multiple controllers in sequence. The output of one controller becomes the setpoint for the next. This is useful for filtering or processing controller outputs. For example, you might have a filter which smooths noisy input data, followed by a PID-like controller which drives the robot to the filtered input.

### Selectable Controllers

`SelectableController` allows you to switch between different controllers at runtime. This is useful for integrating with higher-level control systems such as state machines or behavior trees. By packaging multiple controllers into a single container, you can create complex behaviors for manipulation tasks, or other tasks that require many phases. The container automatically calls `reset()` on the new controller when switching.

## Nesting Controllers

Because all composition classes are themselves controllers, you can nest them to build complex control hierarchies. For example, you might have a `CombinedController` containing a `ChainedController` and another controller, all wrapped in a `SelectableController` for runtime switching.

## Building Our Mobile Robot Controller

With the core concepts of control spaces, `RobotState`, and the `BaseController` interface, you can start building your mobile robot controller. Starting with the core differential drive controller, add filtering, and put it all together in a complete control loop.

### Defining the Control Space

Following the ideal workflow, define your control space. For this mobile robot controller, you need to control the robot’s joints (the wheel joints). Get the joint space from the robot articulation (for example, `robot.dof_names`). The spec’s `joint_space` defines the ordered list of all joints in your robot. All the controllers you create will use this same space definition, ensuring that they can work together and that their states can be combined.

To use this space when creating `RobotState` objects, you must create `RobotState` objects in two key places:

- When reading the current state from the robot (joint-space)
- When setting desired velocities for our robot (site-space)

To read the current robot state and create a `RobotState`:

```python
    estimated_state = controller.robot_spec.joint_state(
        positions=robot.get_dof_positions(),
        velocities=robot.get_dof_velocities(),
        efforts=robot.get_dof_efforts(),
        as_robot_state=True,
    )
```

Omitting `names` uses the full joint space in spec order. The measured positions, velocities, and efforts already use that order, so they can be passed directly.

To create a `RobotState`, that has the desired control-point site state that is used to set the desired velocities for your mobile robot:

```python
            setpoint_state = controller.robot_spec.spatial_state(
                linear_velocities=wp.array([[v_linear_command, 0.0, 0.0]]),
                angular_velocities=wp.array([[0.0, 0.0, v_angular_command]]),
                as_robot_state=True,
            )
```

This creates a `RobotState` with a desired control-point site state (linear and angular velocities) and leaves the joints undefined.

### Step 1: The Differential Drive Controller

Your mobile robot uses a differential drive system, with two wheels that can be controlled independently. The first controller will convert the desired robot velocities (how fast we want the robot to move forward and turn) into individual wheel velocities. This is the core of your mobile robot controller.

#### Initialization: Parameterizing the Controller

To parameterize the controller based on the geometry of our particular robot, the differential drive controller needs to know the wheel radius, the distance between wheels (wheel base), and the shared `RobotSpec`. This example uses the wheel joint names `left_wheel_joint` and `right_wheel_joint`:

```python
    def __init__(
        self,
        robot_spec: mg.RobotSpec,
        wheel_radius: float,
        wheel_base: float,
    ) -> None:
        self._robot_spec: mg.RobotSpec = robot_spec
        if not isinstance(self._robot_spec, mg.RobotSpec):
            raise ValueError("robot_spec must be a RobotSpec.")
        self.robot_joint_space = robot_spec.joint_space
        self.wheel_radius = wheel_radius
        self.wheel_base = wheel_base
        self.controlled_joints = ["left_wheel_joint", "right_wheel_joint"]

    @property
    def robot_spec(self) -> mg.RobotSpec:
        """Return the shared robot interface.

        Returns:
            The spec supplied when constructing this controller.

        Example:

            .. code-block:: python

                >>> controller.robot_spec is spec
                True
        """
        return self._robot_spec
```

#### The `reset()` Method: Initializing the Controller

The `DifferentialDriveController` is stateless, so there is no internal state to initialize. Its `reset()` method checks that any supplied states have matching specs, returning `False` for a mismatch and `True` otherwise:

```python
    def reset(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> bool:
        """Initialize the controller.

        The DifferentialDriveController is stateless, so we don't need to do anything here.

        Args:
            estimated_state: Current robot state accepted for the controller interface.
            setpoint_state: Desired robot state accepted for the controller interface.
            t: Current controller time, accepted for the controller interface.
            **kwargs: Additional controller inputs accepted for interface compatibility.

        Returns:
            Always True because the controller has no state to reset.
        """
        if not mg.check_robot_state_specs(self.robot_spec, estimated_state, setpoint_state):
            return False
        return True
```

#### The `forward()` Method: Computing Wheel Velocities

This tutorial implements its own `DifferentialDriveController`, which validates the estimated joint state. The packaged differential-drive controller does not require measured state. In this tutorial implementation:

- If the estimated state or its joint data is missing, it returns `None`.
- If a supplied state’s spec or the estimated joint space does not match the controller, it returns `None`.
- If the setpoint has no site data for the control point, it returns `None`.
- Otherwise, it computes wheel speeds using differential drive kinematics and returns the desired `RobotState`:

```python
    def forward(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> Optional[mg.RobotState]:
        """Compute desired wheel angular velocities from control-point velocity setpoint.

        Converts desired control-point linear and angular velocities to wheel angular velocities
        using differential drive kinematics:
            ω_R = (1/(2r)) * (2V + ωb)
            ω_L = (1/(2r)) * (2V - ωb)

        where ω is angular velocity (yaw rate), V is linear velocity, r is wheel radius,
        and b is wheel base.

        Args:
            estimated_state: Current state whose joint space identifies the commanded robot.
            setpoint_state: Desired site state containing forward and yaw velocities.
            t: Current controller time, accepted for the controller interface.
            **kwargs: Additional controller inputs accepted for interface compatibility.

        Returns:
            Joint state commanding left and right wheel velocities, or None when required state is unavailable.
        """
        # First, verify that the correct inputs are there
        # We need a setpoint site state. If there is no site state, we return None.
        if estimated_state is None:
            carb.log_warn("DifferentialDriveController.forward requires an estimated state.")
            return None
        if not mg.check_robot_state_specs(self.robot_spec, estimated_state, setpoint_state):
            return None
        if setpoint_state is None or setpoint_state.sites is None:
            return None

        # If the input joint state doesn't use the same robot_joint_space, we return None.
        if estimated_state.joints is None or estimated_state.joints.robot_joint_space != self.robot_joint_space:
            return None

        sites = setpoint_state.sites

        # Get desired linear and angular velocities
        # Default to zero if not provided
        if sites.linear_velocities is not None:
            v_linear = sites.linear_velocities.numpy()[0, 0]  # Forward velocity (x-axis)
        else:
            v_linear = 0.0

        if sites.angular_velocities is not None:
            v_angular = sites.angular_velocities.numpy()[0, 2]  # Yaw rate (z-axis)
        else:
            v_angular = 0.0

        # Convert site velocities to wheel angular velocities using differential drive kinematics
        # ω_R = (1/(2r)) * (2V + ωb)
        # ω_L = (1/(2r)) * (2V - ωb)
        inv_denominator = 1.0 / (2.0 * self.wheel_radius)
        omega_left = ((2.0 * v_linear) - (v_angular * self.wheel_base)) * inv_denominator
        omega_right = ((2.0 * v_linear) + (v_angular * self.wheel_base)) * inv_denominator

        # Output velocity commands for both wheels
        return self.robot_spec.joint_state(
            names=self.controlled_joints, velocities=wp.array([omega_left, omega_right]), as_robot_state=True
        )
```

The controller uses differential drive kinematics to convert control-point velocities to wheel velocities.

### Step 2: Adding Smoothing with a Low-Pass Filter

The differential drive controller works, but the wheel commands might be jerky if the input velocities change suddenly. To make your robot move more smoothly, add a low-pass filter controller that smooths the wheel velocity commands. This filter controller is generic and can be reused any time for joint filtering. The filter controller is not specific to differential drive controllers.

#### Initialization: Configuring the Filter

The low-pass filter controller needs to know the robot’s joint space and the filter coefficient (alpha). The alpha parameter controls how much filtering is applied. Smaller values mean more filtering (smoother but slower response):

```python
    def __init__(self, robot_spec: mg.RobotSpec, alpha: float = 0.1) -> None:
        self._robot_spec: mg.RobotSpec = robot_spec
        if not isinstance(self._robot_spec, mg.RobotSpec):
            raise ValueError("robot_spec must be a RobotSpec.")
        self.robot_joint_space = robot_spec.joint_space
        self.alpha = alpha

        # Internal state: filtered data array (shape: (3, N))
        self.filtered_data_array = None

    @property
    def robot_spec(self) -> mg.RobotSpec:
        """Return the shared robot interface.

        Returns:
            The spec supplied when constructing this controller.

        Example:

            .. code-block:: python

                >>> controller.robot_spec is spec
                True
        """
        return self._robot_spec
```

#### The `reset()` Method: Initializing the Filter State

You can reset the initial filter state to be exactly the underlying joint-data array from the estimated state. This prevents jerky motions in the robot. If the filter is initialized to match the exact state of the robot, then the robot will smoothly transition into following the filter as soon as it starts running:

```python
    def reset(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> bool:
        """Initialize the controller.

        Resets the initial filter state to be exactly the underlying joint-data array from the estimated state.
        This prevents jerky motions - if the filter is initialized to match the exact state of the robot,
        then the robot will smoothly transition into following the filter as soon as it starts running.

        Args:
            estimated_state: Current robot state used to initialize the filter output.
            setpoint_state: Desired state whose joint space is validated when present.
            t: Current controller time, accepted for the controller interface.
            **kwargs: Additional controller inputs accepted for interface compatibility.

        Returns:
            True when the estimated joint space matches and the setpoint is absent, has no joint state, or has a
            matching joint space; otherwise False.
        """
        # Validate joint spaces match
        if estimated_state is None:
            carb.log_warn("LowPassFilterController.reset requires an estimated state.")
            return False
        if not mg.check_robot_state_specs(self.robot_spec, estimated_state, setpoint_state):
            return False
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
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> Optional[mg.RobotState]:
        """Compute filtered joint state.

        Applies low-pass filter to the entire data array of the setpoint state.
        Filters all joint outputs (position, velocity, effort) simultaneously.

        Args:
            estimated_state: Current robot state used to validate the joint space.
            setpoint_state: Desired joint state to filter.
            t: Current controller time, accepted for the controller interface.
            **kwargs: Additional controller inputs accepted for interface compatibility.

        Returns:
            Filtered joint setpoint, or None if the state is missing, incompatible, or not initialized.
        """
        # Validate joint spaces match
        if estimated_state is None:
            carb.log_warn("LowPassFilterController.forward requires an estimated state.")
            return None
        if not mg.check_robot_state_specs(self.robot_spec, estimated_state, setpoint_state):
            return None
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
        return self.robot_spec.state(
            joints=mg.JointState(
                robot_joint_space=self.robot_joint_space,
                data_array=self.filtered_data_array,
                valid_array=input_valid_array,
            )
        )
```

The filter controller applies a low-pass filter to the entire underlying data array, smoothing all joint outputs simultaneously.

### Step 3: Composing the Controllers

Now, combine your two controllers using `ChainedController`. The differential drive controller computes the wheel velocities, and then the filter smooths them before they’re sent to the robot:

```python
def differential_drive_control(
    robot: Articulation, robot_joint_space: list[str], add_noise: bool = False, use_filter: bool = False
) -> None:
    """Example: Differential drive controller tracking control-point velocity.

    Args:
        robot: The robot articulation
        robot_joint_space: The full joint space of the robot
        add_noise: If True, add noise to the control-point velocity setpoints
        use_filter: If True, wrap the differential controller with a low-pass filter
    """
    # Create differential drive controller
    # For Jetbot, adjust these parameters as needed
    robot_spec = mg.RobotSpec(joint_space=robot_joint_space, site_space=["control_point"])
    differential_controller = DifferentialDriveController(
        robot_spec=robot_spec,
        wheel_radius=0.03,  # 3 cm wheel radius
        wheel_base=0.1125,  # 11.25 cm wheel base
    )

    # Optionally wrap with low-pass filter using ChainedController
    if use_filter:
        filter_controller = LowPassFilterController(
            robot_spec=robot_spec,
            alpha=0.01,  # Low-pass filter coefficient
        )
        # ChainedController: differential controller output becomes filter input
        controller = mg.ChainedController([differential_controller, filter_controller])
    else:
        controller = differential_controller

    # Run the control loop
    run_differential_control_loop(controller, robot, robot_joint_space, add_noise=add_noise)
```

### Step 4: The Complete Control Loop

Now we have all the pieces - the differential drive controller, the filter, and they’re composed together. The final step is to put it all together in a control loop that runs in real-time.

First, this is how we will apply the desired state to the robot:

```python
def apply_desired_state_to_robot(robot: Articulation, desired_state: mg.RobotState) -> None:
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
) -> None:
    """Run a real-time control loop with a differential drive controller.

    This function provides control-point velocity setpoints (with optional noise) to the controller.

    Args:
        controller: The controller to run (differential drive, optionally wrapped with filter)
        robot: The robot articulation
        robot_joint_space: The full joint space of the robot
        add_noise: If True, add noise to the control-point velocity setpoints
        duration_seconds: How long to run the simulation
    """
    # Start timeline
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    simulation_app.update()  # Allow physics to initialize

    # Get initial estimated state
    # <start-create-robotstate-from-robot-snippet>
    estimated_state = controller.robot_spec.joint_state(
        positions=robot.get_dof_positions(),
        velocities=robot.get_dof_velocities(),
        efforts=robot.get_dof_efforts(),
        as_robot_state=True,
    )
    # <end-create-robotstate-from-robot-snippet>

    # Reset controller
    if not controller.reset(estimated_state=estimated_state, t=0.0):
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
        estimated_state = controller.robot_spec.joint_state(
            positions=robot.get_dof_positions(),
            velocities=robot.get_dof_velocities(),
            efforts=robot.get_dof_efforts(),
            as_robot_state=True,
        )

        if simulation_time > 2.0:

            # Add noise if requested
            v_linear_command = v_linear
            v_angular_command = v_angular
            if add_noise:
                v_linear_command += np.random.normal(0.0, noise_std_linear)
                v_angular_command += np.random.normal(0.0, noise_std_angular)

            # <start-create-robotstate-root-space-snippet>
            setpoint_state = controller.robot_spec.spatial_state(
                linear_velocities=wp.array([[v_linear_command, 0.0, 0.0]]),
                angular_velocities=wp.array([[0.0, 0.0, v_angular_command]]),
                as_robot_state=True,
            )
            # <end-create-robotstate-root-space-snippet>
        else:
            setpoint_state = None  # No setpoint for first 2 seconds (robot comes to stop)

        # Run controller
        desired_state = controller.forward(
            estimated_state=estimated_state, setpoint_state=setpoint_state, t=simulation_time
        )

        # Apply desired state to robot
        if desired_state is not None:
            apply_desired_state_to_robot(robot, desired_state)

    # Stop timeline
    timeline.pause()
```

The loop:

1. Gets the current estimated state from the robot
2. Creates a control-point velocity setpoint (linear and angular velocities)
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

Tool Reference

This tutorial demonstrates how to work with trajectories in the Motion Generation API.

By the end of this tutorial, you’ll understand:

- How the `Trajectory` interface works
- How to implement your own trajectory class
- How to convert waypoints to trajectories using `Path`
- How to execute trajectories with `TrajectoryFollower`
- The complete cycle for following trajectories

The standalone example `trajectory_example.py` demonstrates trajectory planning and execution.

Run the script from your Isaac Sim installation directory.

**Linux**

```bash
# Trajectory planning and execution with TrajectoryFollower
./python.sh standalone_examples/api/isaacsim.robot_motion.experimental.motion_generation/trajectory_example.py
```

**Windows PowerShell**

```powershell
# Trajectory planning and execution with TrajectoryFollower
.\python.bat standalone_examples\api\isaacsim.robot_motion.experimental.motion_generation\trajectory_example.py
```

**Note**

You can run this example with the `--linear` flag to use a custom `LinearTrajectory` instead of the built-in minimal-time trajectory. This demonstrates that `TrajectoryFollower` has no opinion about which trajectory type it follows - it works with any object that implements the `Trajectory` interface:

**Linux**

```bash
# Run with custom LinearTrajectory
./python.sh standalone_examples/api/isaacsim.robot_motion.experimental.motion_generation/trajectory_example.py --linear
```

**Windows PowerShell**

```powershell
# Run with custom LinearTrajectory
.\python.bat standalone_examples\api\isaacsim.robot_motion.experimental.motion_generation\trajectory_example.py --linear
```

## The Trajectory Interface

A `Trajectory` represents a continuous path through robot state space that can be queried at any time. The interface is basic and you can implement any trajectory planning algorithm you want, as long as it returns an object that implements the `Trajectory` interface. The interface requires three members:

- `robot_spec` - A read-only property identifying the shared robot interface used by the trajectory’s states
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
           robot_spec: mg.RobotSpec,
           active_joints: list[str],
           time_per_segment: float = 1.0,
       ) -> None:
           if waypoints.ndim != 2:
               raise ValueError("Waypoints must be a 2D array")
           if len(waypoints) < 2:
               raise ValueError("Must have at least two waypoints")
           if len(active_joints) != waypoints.shape[1]:
               raise ValueError("Number of active joints must match waypoint columns")

           self._waypoints = waypoints
           if not isinstance(robot_spec, mg.RobotSpec):
               raise ValueError("robot_spec must be a RobotSpec.")
           self._robot_spec: mg.RobotSpec = robot_spec
           self._robot_joint_space = robot_spec.joint_space
           self._active_joints = active_joints
           self._time_per_segment = time_per_segment

           # Duration is time per segment times number of segments
           num_segments = len(waypoints) - 1
           self._duration = time_per_segment * num_segments
   ```

2. Implement the required `robot_spec` and `duration` properties, which return the shared spec and pre-computed duration:

   ```python
       @property
       def robot_spec(self) -> mg.RobotSpec:
           """Return the robot interface shared by trajectory states.

           Returns:
               The shared RobotSpec object.

           Example:

               .. code-block:: python

                   >>> trajectory.robot_spec is spec
                   True
           """
           return self._robot_spec

       @property
       def duration(self) -> float:
           """Return the duration of the trajectory."""
           return self._duration
   ```

3. Implement the required `get_target_state()` method, which for the `LinearTrajectory`:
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
        return self.robot_spec.joint_state(
            names=self._active_joints, positions=wp.from_numpy(target_positions), as_robot_state=True
        )
```

This is a basic example, but it shows that any trajectory class that implements `robot_spec`, `duration`, and `get_target_state()` can be used with the Motion Generation API.

For a real scenario, interpolate between waypoints using a minimal time, while respecting velocity and acceleration limits using the built-in `Path.to_minimal_time_joint_trajectory()` method.

## Using Path to Create Minimal-Time Trajectories

The `Path` class provides a convenient way to work with discrete joint-space waypoints. You can convert a `Path` to a minimal-time `Trajectory` using `Path.to_minimal_time_joint_trajectory()`, which takes as inputs:

- `max_velocities` - Maximum joint velocities (one per active joint)
- `max_accelerations` - Maximum joint accelerations (one per active joint)
- `robot_spec` - The shared robot interface defining the joint space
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
               robot_spec=robot_spec,
               active_joints=arm_joints,
           )
   ```

## Following Trajectories with TrajectoryFollower

The `TrajectoryFollower` samples any object that implements the `Trajectory` interface and returns the desired robot state for each control step.

The follower also reports whether the trajectory has finished through a boolean signal. Create a `SignalKey` named `trajectory_completed`, store it in `completed`, and declare it in the shared `RobotSpec`. Pass that key as `completion_signal` so the follower knows which output signal to write. Use the same spec when constructing the trajectory:

```python
    # Declare a boolean output signal and include it in the shared robot spec.
    completed = mg.SignalKey("trajectory_completed", wp.bool)
    robot_spec = mg.RobotSpec(joint_space=robot_joint_space, signals=[completed])
    follower = mg.TrajectoryFollower(robot_spec, completion_signal=completed)
```

Read the signal from the state returned by `forward` using `desired_state.signals[completed].numpy()[0]`:

- `False` means the trajectory is still running; the state also contains the target commands.
- `True` means the elapsed time has exceeded the trajectory’s duration. The state contains only the completion signal, so stop applying commands. This reports the end of the trajectory’s schedule, not measured arrival at the goal.
- Completion stays `True` until you call `set_trajectory` with another trajectory.

### The TrajectoryFollower Cycle

The `TrajectoryFollower` follows a specific use cycle:

1. **Set the trajectory** - Call `set_trajectory()` to provide the trajectory to follow
2. **Reset the controller** - Call `reset()` immediately before starting to set the start time
3. **Call forward each step** - In your control loop, call `forward()` to get the desired state

Here’s how to use it:

```python
    # Step 1: Set the trajectory
    # This sets the trajectory and clears the start time
    follower.set_trajectory(trajectory)

    # Step 2: Reset the controller to set the start time
    # This MUST be called immediately before starting to follow the trajectory
    # The reset() method sets the start time to the current simulation time
    simulation_time = 0.0
    if not follower.reset(t=simulation_time):
        print("  ERROR: Failed to reset trajectory follower!")
        return
```

The `set_trajectory()` method sets the trajectory and clears completion and the start time. The `reset()` method must be called immediately before starting to follow the trajectory, because it sets the start time to the current simulation time. This allows the follower to compute how far along the trajectory it should be at any given time. The follower does not need measured or setpoint state: call `reset(t=t)` and `forward(t=t)`.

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

        # Call forward() to get desired state from trajectory
        # The TrajectoryFollower queries the trajectory at the current time
        # (relative to when reset() was called)
        desired_state = follower.forward(t=simulation_time)

        if desired_state is None:
            raise RuntimeError("TrajectoryFollower failed.")
        if desired_state.signals[completed].numpy()[0]:
            # Trajectory has ended.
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

1. Calls `forward(t=t)` to sample the trajectory at the current time.
2. Checks the completion signal before applying commands.
3. Applies the desired state to the robot.
4. Repeats every simulation step.

Check the completion signal before applying commands. A `None` result from `forward` indicates an error, such as a time before the start time; it does not indicate completion.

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

- **Trajectory Interface** - Simple interface (`robot_spec`, `duration`, and `get_target_state()`) that any trajectory can implement
- **Path Class** - Convenient way to work with discrete waypoints
- **Minimal-Time Conversion** - Built-in conversion that respects joint limits
- **TrajectoryFollower** - `TrajectoryFollower` controller that executes any trajectory type

This design means you can:

- Implement any trajectory planning algorithm (RRT, PRM, optimization-based)
- Use any representation (joint-space, task-space, hybrid)
- Use trajectories as a part of a larger controller composition

As long as your planner outputs something that meets the `Trajectory` interface, the `TrajectoryFollower` can execute it. This separation of planning and execution gives you maximum flexibility.

---

<!-- page: controllers/index | Controllers -->

# Controllers

Tool Reference

The `isaacsim.robot_motion.controllers` package provides controllers for manipulator and wheeled-robot motion control. These controllers implement the `BaseController` interface from the [Motion Generation API](Robot_Simulation.md), accepting `RobotState` setpoints and returning joint commands.

`DifferentialIKController` converts desired tool poses into joint position and velocity targets. `JointImpedanceController` computes joint efforts from desired positions and measured joint states, with optional dynamics compensation. `OperationalSpaceController` combines tool pose and wrench targets into joint efforts. The differential drive, Ackermann, and holonomic controllers convert motion commands into wheel velocity and steering position targets, as appropriate for each robot.

| Tutorial | Description |
| --- | --- |
| [Controller deployment using OmniGraph](Robot_Simulation.md) | Deploy controllers with action graphs, follow the arm and wheeled-robot tutorials, or implement a custom controller. |
| [Differential Drive Tutorial](Robot_Simulation.md) | Drive a Jetbot using `DifferentialDriveController`. Covers wheel geometry parameters, velocity setpoint encoding, and applying joint velocity outputs to the articulation. |
| [Ackermann Tutorial](Robot_Simulation.md) | Control a car-like Leatherback or rear-steer ForkliftC using `AckermannController`. Covers velocity-vector encoding, direct-command mode, and configuring front vs. rear steering layouts. |
| [Holonomic Tutorial](Robot_Simulation.md) | Drive a Kaya robot with full lateral mobility using `HolonomicController`. Covers reading wheel geometry from USD with `HolonomicRobotUsdSetup`, mecanum angle configuration, and body-twist setpoints. |
| [Joint Impedance Tutorial](Robot_Simulation.md) | Control a Franka arm with `JointImpedanceController`. Covers importing an open USD stage, dynamics compensation, and applying joint efforts from interactive position targets. |
| [Differential IK Tutorial](Robot_Simulation.md) | Make a Franka arm track a draggable cube with `DifferentialIKController`. Covers defining a tool frame, importing an open USD stage, and applying joint position and velocity targets. |
| [Operational Space Tutorial](Robot_Simulation.md) | Slide a Franka tool across a table with `OperationalSpaceController`. Covers operational and sensor frames, hybrid motion/force control, and applying joint efforts from tool-mounted wrench measurements. |

---

<!-- page: controllers/tutorial_differential_drive | Differential Drive Tutorial -->

# Differential Drive Tutorial

Tutorial

This tutorial demonstrates how to use `DifferentialDriveController` to drive a Jetbot with interactive speed and angular rate sliders.

By the end of this tutorial, you’ll understand:

- How to configure `DifferentialDriveController` with wheel geometry
- How the `control_point` site is defined between the wheels
- How to encode a forward-speed and yaw-rate command as a site setpoint
- How to apply joint velocity targets from the controller output

**Prerequisites**

Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand the `BaseController` interface and `RobotState`.

Run the example from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/differential_drive.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\differential_drive.py
```

Every code snippet below is taken from that script.

The script opens Isaac Sim with a Jetbot on a flat stage and two slider windows — one for linear speed [m/s] and one for angular rate [rad/s]. Drag the sliders to adjust the robot’s speed and turning rate in real time.

## How It Works

Differential drive kinematics converts a desired linear speed \(v\) and yaw rate \(\omega\) into per-wheel angular velocities:

\[\omega_L = \frac{2v - \omega \cdot b}{2r}, \quad \omega_R = \frac{2v + \omega \cdot b}{2r}\]

where \(b\) is the wheel-base (centre-to-centre distance) and \(r\) is the wheel radius. `DifferentialDriveController` performs this calculation on every call to `forward()`.

## The Control Point

**The `control_point` site sits midway between the two wheels. Commands are interpreted in its frame: forward speed along +X, yaw rate about +Z.**

Commands describe motion **at the control point**, midway between the wheels. For example, a forward-speed command of 0.5 m/s asks that point to move forward at 0.5 m/s. Supply its linear and angular velocities through `setpoint_state.sites`.

The site name defaults to `"control_point"` and is configurable via the `control_point_name` constructor argument. The frame axes are configurable too — `forward_direction` defaults to +X and `rotation_direction` to +Z, as drawn above.

## Setting Up the Controller

As always, start by defining the `RobotSpec` you want to control. It declares the robot’s joint names and control sites:

```python
    robot_spec = mg.RobotSpec(joint_space=robot.dof_names, site_space=["control_point"])
```

Construct the controller once before the simulation loop, providing the spec and the wheel-specific geometry:

```python
controller = ctrl.DifferentialDriveController(
    robot_spec=robot_spec,
    left_wheel_joint=LEFT_WHEEL_JOINT,
    right_wheel_joint=RIGHT_WHEEL_JOINT,
    wheel_radius=WHEEL_RADIUS,  # metres
    wheel_base=WHEEL_BASE,  # metres, centre-to-centre
    max_linear_speed=MAX_SPEED,  # optional clamp [m/s]
    max_angular_speed=MAX_YAW_RATE,  # optional clamp [rad/s]
)
```

Call `reset` before the loop. This controller is stateless, so the call below returns `True` immediately:

```python
controller.reset(t=0.0)
```

## Creating a Setpoint

Encode the desired linear speed and yaw rate as linear and angular velocities on the `"control_point"` site:

```python
# Both linear and angular velocities are required on the control point site.
setpoint = robot_spec.spatial_state(
    linear_velocities=wp.array([[v, 0.0, 0.0]], dtype=wp.float32),
    angular_velocities=wp.array([[0.0, 0.0, omega]], dtype=wp.float32),
    as_robot_state=True,
)
```

The controller projects these onto its `forward_direction` (default `+X`) and `rotation_direction` (default `+Z`) axes; only the components along those axes affect the output. **Both** `linear_velocities` and `angular_velocities` must be present on the site — the controller returns `None` if either is missing.

## Running the Controller

In each physics step, call `forward()` and apply the joint velocity targets. Resolve the controller’s output joint *names* against the articulation:

```python
desired_state = controller.forward(setpoint_state=setpoint, t=0.0)

if desired_state is not None and desired_state.joints is not None:
    if desired_state.joints.velocities is not None:
        robot.set_dof_velocity_targets(
            desired_state.joints.velocities,
            dof_indices=robot.get_dof_indices(desired_state.joints.velocity_names),
        )
```

The output contains targets only for the two wheel joints. Each row in `desired_state.joints.velocities` corresponds to the same row in `desired_state.joints.velocity_names`. The snippet maps those names to the articulation’s DOF indices before applying the targets.

`velocity_indices` instead indexes `robot_spec.joint_space`. In this example, that order matches the articulation because the spec uses `robot.dof_names`. Mapping by name also works when the spec and articulation use different joint orders.

**Jetbot steered with speed and yaw-rate sliders.**

**Note**

The Jetbot model wheels cannot rotate at arbitrary speeds (it models a real robot). Therefore, if modifying the maximum forward and rotational speeds in the python examples, keep in mind that the wheels may saturate.

## Summary

This tutorial demonstrated:

1. **Controller setup**: Providing wheel geometry and joint names at construction
2. **Setpoint encoding**: Wrapping linear and angular velocities in a site `RobotState`
3. **Control loop**: Calling `forward()` every step and applying joint velocity targets

### Next Steps

- [Ackermann tutorial](Robot_Simulation.md) — four-wheeled steering with front or rear steer layouts
- [Holonomic tutorial](Robot_Simulation.md) — mecanum and omni-wheel robots with full lateral mobility
- [Controller composition](Robot_Simulation.md) — chaining and combining controllers for complex behaviors

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: controllers/tutorial_ackermann | Ackermann Tutorial -->

# Ackermann Tutorial

Tutorial

This tutorial demonstrates how to use `AckermannController` to drive car-like and forklift robots. The companion example supports two vehicles and two command modes, all adjustable at runtime with sliders.

By the end of this tutorial, you’ll understand:

- How the Ackermann geometric model is encoded as a velocity-vector setpoint
- Where the control point sits, and why rear-wheel steering moves it off the vehicle
- How to configure the controller for front-wheel or rear-wheel steering
- When to command a site velocity, and when to command steering directly

**Prerequisites**

Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand the `BaseController` interface and `RobotState`.

Run an example from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/ackermann.py
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/ackermann.py --forklift
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/ackermann.py --direct
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/ackermann.py --forklift --direct
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\ackermann.py
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\ackermann.py --forklift
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\ackermann.py --direct
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\ackermann.py --forklift --direct
```

Every code snippet below is taken from that script.

The script opens Isaac Sim with the selected robot and two slider windows — one for linear speed [m/s] and one for body turning angle [rad].

## How It Works

The Ackermann geometric model relates a body turning angle \(\theta\) to the individual inner and outer steering angles using the no-slip constraint:

\[\tan(\delta_\text{inner}) = \frac{b}{R - t/2}, \quad \tan(\delta_\text{outer}) = \frac{b}{R + t/2}\]

where \(b\) is the wheel-base, \(t\) is the track width, and the turning radius is \(R = b / \tan\theta\). The steerable-wheel angular velocities are then derived from the per-wheel path radii. Non-steerable wheels, when present, are driven too: each turns at \((v\cos\theta - \omega d) / r\), where \(d\) is its signed offset from the centreline, so the inner and outer wheels differ across the axle.

## The Control Point

The `AckermannController` interprets site commands at the control point. Its position depends on which axle steers.

### Front-Wheel Steering

**With front-wheel steering the control point is the midpoint of the steering axle. The instantaneous centre of rotation (ICR) lies on the non-steering (rear) axle.**

For a front-steering vehicle the `control_point` is the point midway between the two steering wheels, and the command is that point’s velocity: \([v\cos\theta,\, v\sin\theta,\, 0]\) sends the front axle midpoint off at speed \(v\), heading \(\theta\) from the vehicle’s forward axis. The rear axle midpoint travels straight ahead at \(v\cos\theta\), with no lateral velocity — the ICR always lies on the non-steering axle.

### Rear-Wheel Steering

Rear-steering vehicles — forklifts, mainly — are less obvious. Pass `steerable_wheels_at_rear=True` and the controller negates the steering angles internally, so positive \(\theta\) still curves left. But the control point is no longer the steering-axle midpoint.

Instead, take the midpoint of the two steering (rear) wheels and **reflect it across the non-steering axle**. That lands one wheel-base *ahead* of the front axle: a point rigidly attached to the vehicle, but floating in space in front of it.

**With rear-wheel steering the control point is the steering-axle midpoint mirrored across the non-steering axle, landing one wheel-base ahead of the vehicle. No point *between* the axles moves left, yet the vehicle as a whole curves left.**

Odd as that sounds, there is no better candidate. Command a rear-steering vehicle forward-and-left, then look for a point on it moving forward-and-left: there isn’t one. The front axle midpoint goes straight ahead, the rear axle midpoint swings *right* as the back end kicks out, and every point between them falls somewhere in between. The vehicle is still turning left — it is arcing about an ICR off to its left — and the reflected point is the one point rigidly attached to it whose velocity matches where the vehicle as a whole is going.

**Note**

The reflection is an *interpretation*, not a step in the code. The controller only negates the steering angles for rear-steer vehicles; the yaw rate and wheel speeds are computed identically either way. The reflected point is simply where that arithmetic puts the commanded velocity.

In both layouts the site name defaults to `"control_point"` and is configurable via `control_point_name`, and the axes follow `forward_direction` (default +X) and `rotation_direction` (default +Z).

## Setting Up the Controller

As always, start by defining the `RobotSpec` you want to control. It declares joint names, control sites, and any signals. Here, the speed and turning-angle signals are available for direct-command mode:

```python
    speed_signal = mg.SignalKey("linear_speed", wp.float32)
    angle_signal = mg.SignalKey("turning_angle", wp.float32)
    robot_spec = mg.RobotSpec(
        joint_space=robot.dof_names,
        site_space=["control_point"],
        signals=[speed_signal, angle_signal],
    )
```

Use a setup function with the joint names and geometry for your robot:

**Front-wheel steering (Leatherback)**:

```python
def setup_leatherback_controller(robot_spec: mg.RobotSpec, *, direct_command: bool = False) -> ctrl.AckermannController:
    """Create a front-wheel-steering controller for the Leatherback."""
    return ctrl.AckermannController(
        robot_spec=robot_spec,
        left_steerable_wheel_joint="Wheel__Knuckle__Front_Left",
        right_steerable_wheel_joint="Wheel__Knuckle__Front_Right",
        left_steering_joint="Knuckle__Upright__Front_Left",
        right_steering_joint="Knuckle__Upright__Front_Right",
        left_non_steerable_wheel_joint="Wheel__Upright__Rear_Left",
        right_non_steerable_wheel_joint="Wheel__Upright__Rear_Right",
        steerable_wheel_radius=0.052,  # metres
        wheel_base=0.320,  # metres
        track_width=0.242,  # metres
        max_linear_speed=1.5,  # m/s
        max_turning_angle=math.pi / 2.0 - 0.05,  # radians
        direct_command=direct_command,
    )
```

**Rear-wheel steering (ForkliftC)** — note the larger wheel base, the separate front-axle radius and track width, and the rear-steer flag:

```python
def setup_forklift_controller(robot_spec: mg.RobotSpec, *, direct_command: bool = False) -> ctrl.AckermannController:
    """Create a rear-wheel-steering controller for the ForkliftC."""
    return ctrl.AckermannController(
        robot_spec=robot_spec,
        left_steerable_wheel_joint="left_back_wheel_joint",
        right_steerable_wheel_joint="right_back_wheel_joint",
        left_steering_joint="left_rotator_joint",
        right_steering_joint="right_rotator_joint",
        left_non_steerable_wheel_joint="left_front_wheel_joint",
        right_non_steerable_wheel_joint="right_front_wheel_joint",
        steerable_wheel_radius=0.255,  # metres (rear axle)
        non_steerable_wheel_radius=0.325,  # metres (front axle)
        wheel_base=1.652,  # metres
        track_width=1.140,  # metres (rear axle)
        non_steerable_track_width=1.044,  # metres (front axle)
        steerable_wheels_at_rear=True,
        max_linear_speed=4.5,  # m/s
        max_turning_angle=math.pi / 2.0 - 0.05,  # radians
        direct_command=direct_command,
    )
```

Call the setup function for your robot with the shared `robot_spec`. Both functions use site commands by default; pass `direct_command=True` to use the speed and turning-angle signals instead.

`steerable_wheels_at_rear=True` inverts the turn direction internally, so positive \(\theta\) still steers left — and it moves the control point, as described [above](Robot_Simulation.md). The non-steerable wheel parameters are optional, falling back to the steerable values unless the two axles differ.

## Commanding a Velocity

This controller works like every other controller in the API: you state the velocity you want a point to have, and the wheels take whatever angles and speeds produce it without slipping. You never specify a steering angle.

For an Ackermann vehicle that is a linear velocity on the `"control_point"` site, with speed \(v\) and turning angle \(\theta\) packed into a single vector:

```python
setpoint = robot_spec.spatial_state(
    linear_velocities=wp.array([[v * math.cos(theta), v * math.sin(theta), 0.0]], dtype=wp.float32),
    as_robot_state=True,
)
```

The controller recovers the speed from that vector’s length and the turning angle from its direction, `atan2(v_y, v_x)` — negating both components when reversing so the angle stays measured from the direction of travel.

This is the interface you want most of the time: anything upstream that produces a site velocity — a planner, a path follower, another controller — can drive the vehicle without knowing it is Ackermann.

### At Zero Speed

At zero speed the command stops implying a steering angle: `[0, 0, 0]` carries no heading, and `atan2(0, 0)` has no answer. Below a small speed threshold the controller holds the last turning angle it computed, so the wheels stay where they were last steered. This is also what keeps steering stable through a forward↔reverse transition, where the velocity passes through zero.

## Direct-Command Mode

Holding the previous angle is the right default, but it means you cannot *choose* a steering angle while the vehicle is stopped. When you need that — pre-positioning the wheels before moving off, or teleop where the steering wheel turns while parked — set `direct_command=True` and supply the `linear_speed` and `turning_angle` signals in the setpoint state:

```python
setpoint = robot_spec.state(
    linear_speed=wp.array([v], dtype=wp.float32),
    turning_angle=wp.array([theta], dtype=wp.float32),
)
desired_state = controller.forward(setpoint_state=setpoint, t=0.0)
```

The keyword arguments `linear_speed` and `turning_angle` match the names passed to `SignalKey` when defining the spec above. `robot_spec.state(...)` uses those names to assign values to the declared signals; they are not fixed parameters of `state()`.

In this mode, the controller reads the two signals and ignores site velocities. A speed of 0.0 m/s and a turning angle of 0.4 rad steer the wheels while the vehicle stays put. An upstream controller must produce these signals to drive this mode.

## Controller Output

`forward()` returns a `RobotState` with:

- **velocity targets** for all wheel joints (steerable and non-steerable) in `desired_state.joints.velocities`
- **position targets** for the two steering joints in `desired_state.joints.positions`

Apply both to the articulation each physics step:

```python
if desired_state is not None and desired_state.joints is not None:
    if desired_state.joints.velocities is not None:
        robot.set_dof_velocity_targets(
            desired_state.joints.velocities,
            dof_indices=robot.get_dof_indices(desired_state.joints.velocity_names),
        )
    if desired_state.joints.positions is not None:
        robot.set_dof_position_targets(
            desired_state.joints.positions,
            dof_indices=robot.get_dof_indices(desired_state.joints.position_names),
        )
```

Each row in `desired_state.joints.velocities` corresponds to the same row in `velocity_names`; each row in `positions` corresponds to the same row in `position_names`. Map each name list to the articulation’s DOF indices separately, since the velocity targets and position targets apply to different joints.

**Leatherback driven with speed and turning-angle sliders (front-wheel steering).**

**ForkliftC driven with speed and turning-angle sliders (rear-wheel steering, `--forklift`).**

**Note**

The Leatherback and ForkliftC models cannot rotate their wheels or steer at arbitrary speeds (they model real robots). Therefore, if modifying the maximum speed and turning-angle values in the python examples, keep in mind that the wheels may saturate.

## Summary

This tutorial demonstrated:

1. **Velocity commands**: Stating the velocity of a point and letting the wheels resolve the geometry
2. **Direct-command mode**: Taking explicit control of the steering angle, including at zero speed
3. **Front vs rear steering**: Configuring `steerable_wheels_at_rear` for forklifts
4. **Output structure**: Applying velocity and position targets from `forward()`

### Next Steps

- [Differential drive tutorial](Robot_Simulation.md) — simpler two-wheel controller
- [Holonomic tutorial](Robot_Simulation.md) — full lateral mobility with mecanum and omni wheels

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: controllers/tutorial_holonomic | Holonomic Tutorial -->

# Holonomic Tutorial

Tutorial

This tutorial demonstrates how to use `HolonomicController` to drive a Kaya robot with full lateral mobility, using interactive sliders.

By the end of this tutorial, you’ll understand:

- How `HolonomicController` computes per-wheel velocities from a body twist
- How to place the control site with a pose, independently of the wheel geometry
- How to use `HolonomicRobotUsdSetup` to read wheel geometry directly from USD
- How to provide a body-twist setpoint as a site `RobotState`

**Prerequisites**

Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand the `BaseController` interface and `RobotState`.

Run an example from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/holonomic.py

# ... or with the command site moved to the front of the wheel base
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/holonomic.py --front-control-point
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\holonomic.py

# ... or with the command site moved to the front of the wheel base
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\holonomic.py --front-control-point
```

Every code snippet below is taken from that script.

The script opens Isaac Sim with a Kaya on a flat stage and three slider windows, one per component of the body twist:

| Slider | Motion |
| --- | --- |
| Forward speed (+x) | Drive forward or backward |
| Strafe speed (+y) | Slide left or right without turning |
| Yaw rate (+z) | Rotate counter-clockwise or clockwise |

Unlike a differential drive base, all three are independent — set a forward speed *and* a strafe speed *and* a yaw rate at once and the robot does all three simultaneously.

## How It Works

You give the controller a body twist — a linear velocity \(v_c\) for the control site and a yaw rate \(\omega\) — and it works out how fast each wheel must spin. That happens in two steps.

**First, how fast does each wheel need to move?** The robot is rigid, so if the control site moves at \(v_c\) while the body turns at \(\omega\), the centre of wheel \(i\) travels at \(v_c + \omega \times r_i\), where \(r_i\) is that wheel’s position relative to the site. A wheel cannot move in every direction, though: spinning it drives the wheel centre along one axis, \(a_i\), while the rollers let it slide freely across that axis (both dependent on the mecanum angles). So only the component along \(a_i\) has to come from spinning the wheel:

\[u_i = a_i^T(v_c + \omega \times r_i)\]

**Second, how fast must the joint turn to produce that?** A wheel rolling without slipping moves its centre at radius × spin rate, so divide \(u_i\) by the wheel radius \(\rho_i\) — with one correction: on a mecanum wheel the rollers sit at an angle \(\gamma_i\), so only part of the wheel’s rotation drives along \(a_i\).

\[\dot{\phi}_i = \frac{u_i}{\rho_i \cos \gamma_i}\]

### Wheel geometry

The equations above use the following wheel directions. For wheel \(i\), express them in the command-site frame:

- \(R_i\) is the rotational part of the pose of wheel \(i\) relative to the command-site frame.
- \(s_i = \operatorname{normalize}(R_i\,\mathtt{wheel\_axis})\) is the positive wheel spin axis. Positive wheel speed follows the right-hand rule about \(s_i\).
- \(n = \operatorname{normalize}(\mathtt{rotation\_direction})\) is the positive up and yaw axis.
- \(d_i = \operatorname{normalize}(s_i \times n)\) is the positive rolling direction of the wheel disc.

The public input `mecanum_angles[i]` is \(\beta_i\), in degrees. \(\beta_i\) is the right-handed angle about \(n\) from \(-s_i\) to the roller’s long axis \(a_i\). At the ground contact, \(a_i\) is also the no-slip direction. Equivalently,

\[\begin{split}\gamma_i &= \beta_i - 90^\circ, \\ a_i &= \operatorname{Rot}(n, \gamma_i)d_i,\end{split}\]

where \(\operatorname{Rot}(n, \gamma_i)\) is a right-handed rotation about \(n\). Thus, \(\gamma_i\) is a derived roller offset, not the public mecanum-angle input. A value of \(\beta_i=90^\circ\) gives \(a_i=d_i\); \(45^\circ\) and \(135^\circ\) describe the two mecanum handednesses.

A free-spinning roller axis has no distinguished end. Interpret \(\beta_i\) modulo \(180^\circ\) in the range \([0^\circ,180^\circ)\); for example, \(-135^\circ\) and \(45^\circ\) describe the same roller geometry.

Define these directions at the roller that is *at the bottom of the wheel and touching the ground*. The figure shows a ground-plane projection of that same bottom-contact roller, not a roller at the top of the wheel.

**The mecanum angle is defined at the wheel’s bottom-contact roller.**

Both steps depend only on fixed geometry, so the controller works all of this out once at construction and each `forward()` call is a small matrix multiply.

## The Control Site

Your setpoint is interpreted **at the control site**: \(v_c\) is the velocity of that point, and \(\omega\) turns the robot about it. When the controller is computing, every \(r_i\) above is measured from it too, so moving the site changes what the same command means.

The controller reads commands from a named site in `setpoint_state.sites`. Choose its name with `control_point_name`, which defaults to `"control_point"`.

What differs here is that you can choose where the site goes. A differential drive robot has a natural control point: the midpoint of its two wheels, the one point the kinematics actually solve for. An Ackermann vehicle has one too, fixed by which axle steers. A holonomic base has none — it translates and rotates freely, so no location is privileged by its geometry. The control site can be placed at any location whose velocity you want to command: the centre of the base body, a payload centre, or a camera mount.

**The commanded twist applies here: \(v_c\) is this point’s velocity, and \(\omega\) turns the robot about it.**

### Moving the Site

Place it with `command_site_position` and `command_site_quaternion`, expressed in the same frame you gave the wheel poses in. That is the only rule. The site pose defaults to identity, which leaves the site at that frame’s origin — for the Kaya, the centre of the wheel base. `rotation_direction` is read in the site frame too, so its default `[0, 0, 1]` means the site’s own +Z.

**Offsetting the site forward puts the commanded point out in front of the robot, so a yaw command swings the whole body around it instead of spinning in place.**

The example moves the site forward when using `--front-control-point`, marking the site with a small red sphere. Run the example with and without the argument: with the default site the robot spins on the spot; with the site moved forward the same command sends it arcing around the marker.

## Reading Wheel Geometry from USD

Rather than measuring the wheels by hand, use `HolonomicRobotUsdSetup` to read them from the authored USD prim attributes:

```python
# Read the authored wheel geometry from the asset.
kaya_setup = HolonomicRobotUsdSetup(
    robot_prim_path="/World/Kaya",
    com_prim_path="/World/Kaya/base_link/control_offset",
)
wheel_radius, wheel_positions, wheel_orientations, mecanum_angles, wheel_axis, up_axis = (
    kaya_setup.get_holonomic_controller_params()
)
```

The helper measures everything relative to `com_prim_path`, so that prim’s frame is the one your site pose is expressed in.

**Note**

This only works on an asset whose wheel geometry is authored in USD. `HolonomicRobotUsdSetup` searches the robot prim’s subtree for joints carrying an `isaacmecanumwheel:angle` attribute, then reads the roller angle and the `isaacmecanumwheel:radius` from each one it finds. The Kaya ships with both authored. On a robot that lacks them the helper finds no wheels and raises, in which case measure the wheels yourself and pass `wheel_radius`, `wheel_positions`, `wheel_orientations`, and `mecanum_angles` to the controller directly.

## Setting Up the Controller

As always, start by defining the `RobotSpec` you want to control. It declares the robot’s joint names and control sites:

```python
robot_spec = mg.RobotSpec(joint_space=list(my_kaya.dof_names), site_space=["control_point"])
```

Pass the spec and the geometry returned by `HolonomicRobotUsdSetup` to the controller:

```python
controller = ctrl.HolonomicController(
    robot_spec=robot_spec,
    wheel_joint_names=WHEEL_JOINTS,
    wheel_radius=wheel_radius,
    wheel_positions=wheel_positions,
    wheel_orientations=wheel_orientations,
    mecanum_angles=mecanum_angles,  # authored per wheel; 90 on the Kaya, i.e. plain omni wheels
    wheel_axis=wheel_axis,
    rotation_direction=up_axis,
    command_site_position=command_site_position,
)
```

`mecanum_angles` comes from USD along with everything else — 90° per wheel on the Kaya, and the X- or O-pattern angles on a true mecanum robot.

`command_site_position` above is what moves the site; the example computes it from the wheel-base radius when you pass `--front-control-point`:

```python
command_site_position = np.zeros(3)
if args.front_control_point:
    wheel_base_radius = float(np.max(np.linalg.norm(wheel_positions, axis=1)))
    command_site_position = np.array([FRONT_CONTROL_POINT_SCALE * wheel_base_radius, 0.0, 0.0])
```

## Commanding a Velocity

As with the other controllers, you state the motion you want the control site to have and the wheels resolve the rest. Here that is a full planar twist — `[vx, vy, wz]` — because a holonomic base can translate and rotate independently:

```python
setpoint = robot_spec.spatial_state(
    linear_velocities=wp.array([[command[0], command[1], 0.0]], dtype=wp.float32),
    angular_velocities=wp.array([[0.0, 0.0, command[2]]], dtype=wp.float32),
    as_robot_state=True,
)
```

## Running the Controller

Call `forward()` every physics step and apply the resulting per-wheel velocity targets:

```python
desired = controller.forward(setpoint_state=setpoint, t=0.0)
if desired is not None and desired.joints is not None:
    my_kaya.set_dof_velocity_targets(
        desired.joints.velocities,
        dof_indices=my_kaya.get_dof_indices(desired.joints.velocity_names),
    )
```

Each row in `desired.joints.velocities` corresponds to the same row in `desired.joints.velocity_names`. The snippet maps those names to the articulation’s DOF indices before applying the targets, so it also works when the output order differs from `WHEEL_JOINTS`.

**Kaya with the control site at the wheel-base centre (default).**

**Kaya rotating around the translated control site (`--front-control-point`).**

**Note**

The Kaya model wheels cannot rotate at arbitrary speeds (it models a real robot). Therefore, if modifying the maximum linear and angular speeds in the python examples, keep in mind that the wheels may saturate.

## Summary

This tutorial demonstrated:

1. **The control site**: Placing it with a pose given in the wheel measurement frame
2. **Wheel geometry from USD**: Using `HolonomicRobotUsdSetup` to avoid measuring by hand
3. **Mecanum angles**: Setting 90° for omni wheels or per-wheel angles for mecanum layouts
4. **Twist commands**: Stating `[vx, vy, wz]` for the site and letting the wheels resolve it
5. **Output application**: Mapping named velocity outputs back to joint indices

### Next Steps

- [Differential drive tutorial](Robot_Simulation.md) — simpler two-wheel controller
- [Ackermann tutorial](Robot_Simulation.md) — four-wheeled steering for car-like vehicles and forklifts

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: controllers/tutorial_joint_impedance | Joint Impedance Tutorial -->

# Joint Impedance Tutorial

Tutorial

This tutorial demonstrates how to use `JointImpedanceController` to control a Franka arm with interactive joint position sliders.

By the end of this tutorial, you’ll understand:

- How joint impedance control converts position and velocity errors into efforts
- How to create the controller from an open USD stage and configure its gains and compensation flags
- How to provide measured joint states and apply the controller’s efforts
- Which articulation settings to check for effort control

The sections below explain how the controller works, then walk through controller creation and the control loop. A scene configuration checklist at the end explains the articulation settings used by the example.

**Prerequisites**

Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand the `BaseController` interface and `RobotState`.

Run the example from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/joint_impedance.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\joint_impedance.py
```

Every code snippet below is taken from that script. The interactive example opens a Franka and a slider for each of its seven arm joints. Move the sliders to change the desired positions in radians.

## How It Works

You give the controller desired joint positions and velocities, together with measured joint positions and velocities. It computes joint efforts that pull the robot toward the target and damp its motion.

The feedback term combines position and velocity errors:

\[u = K_p (q_\mathrm{des} - q) + K_d (\dot{q}_\mathrm{des} - \dot{q})\]

where \(q\) and \(\dot{q}\) are measured joint positions and velocities, and \(q_\mathrm{des}\) and \(\dot{q}_\mathrm{des}\) are their targets. The gains \(K_p\) (`stiffness`) and \(K_d\) (`damping`) determine how strongly the controller responds to each error. In this example, sliders set the desired positions and the desired velocities are zero.

By default, the controller uses its internal dynamics model to account for joint inertia, velocity-dependent effects, and gravity. It computes the joint efforts \(\tau\) as:

\[\tau = M(q) u + c(q, \dot{q}) + g(q)\]

Here, \(M(q)\) is the mass matrix, \(c(q, \dot{q})\) accounts for Coriolis and centrifugal effects, and \(g(q)\) compensates for gravity. You can configure these contributions with the `use_inertia_decoupling`, `use_coriolis_compensation`, and `use_gravity_compensation` flags, respectively. Each flag defaults to `True`. Disabling inertia decoupling uses \(u\) directly as the feedback effort; disabling either compensation flag omits its added effort.

`JointImpedanceController` performs this calculation on every call to `forward()` and returns efforts for the selected controlled joints. You then apply those efforts to the `Articulation` using `set_dof_efforts()`.

## Creating the Controller

Start with a robot loaded into the scene and an `Articulation` for it. The example’s `setup_scene` helper loads the Franka and returns its articulation.

**Note**

The articulation has important setup requirements for joint impedance control. Review the [Scene Configuration Checklist](Robot_Simulation.md) at the end of this tutorial. Apply the scene settings before creating the controller so its imported dynamics model includes those settings.

Define a `RobotSpec` containing all of the articulation’s joint names. Dynamics compensation depends on the configuration and motion of the whole articulation, including joints you are not controlling. The estimated state must therefore always provide the full joint position and velocity vectors, including the fingers in this example.

```python
# The model needs measurements for every joint, including the uncontrolled fingers.
spec = RobotSpec(joint_space=robot.dof_names)
```

This does not require applying efforts to every joint. The example defines `controlled_joint_names` as the names `panda_joint1` through `panda_joint7` and passes them as `controlled_joint_names` to select only the seven arm joints.

Construct the controller once with `from_usd_stage`. Pass the open USD stage and the prim path enclosing the complete robot articulation:

```python
# Import the authored USD before starting physics. Read all joints, control only the arm.
controller = JointImpedanceController.from_usd_stage(
    stage=stage_utils.get_current_stage(backend="usd"),
    prim_path="/World/Franka",
    robot_spec=spec,
    controlled_joint_names=controlled_joint_names,
    stiffness=100.0,
    damping=20.0,
    device="cpu",
)
controller.reset(t=0.0)
```

The factory imports the robot, including unsaved stage edits, into an internal dynamics model. Create it after authoring the scene settings so both models use those values. This import happens once; later stage edits do not update the controller model. During simulation, `forward()` receives the current joint measurements explicitly.

The robot must be a single fixed-base articulation with scalar moving joints and unique joint leaf names. The stage must use meters and kilograms. Gravity comes from the stage’s physics scene when one is present; otherwise, it defaults to Earth gravity along the negative stage up axis. A stage with multiple physics scenes requires an explicit `gravity` argument.

`controlled_joint_names` selects the joints that receive efforts and defines the order of per-joint gain arrays. A scalar `stiffness` or `damping` applies to every selected joint; Warp arrays allow different gains per joint. The example uses the CPU for the controller’s dynamics model. On both CPU and CUDA, the controller captures its dynamics step during construction and replays it on each call. State validation, joint-name matching, and input copies remain outside the graph.

The controller combines position and velocity feedback with optional dynamics compensation. These three flags are all enabled by default in the example:

| Flag | Effect when enabled |
| --- | --- |
| `use_gravity_compensation` | Adds efforts that compensate for gravity, helping the arm hold its pose. |
| `use_coriolis_compensation` | Adds efforts that compensate for velocity-dependent Coriolis and centrifugal effects. |
| `use_inertia_decoupling` | Multiplies the position and velocity feedback term by the model’s mass matrix, accounting for joint inertia and coupling between joints. |

With inertia decoupling enabled, `stiffness` has units of 1/s² and `damping` has units of 1/s. With it disabled, the gains instead convert position and velocity errors directly to efforts. Changing this flag changes the meaning of the gains, so retune them when switching modes. Increasing stiffness makes the response to position error stronger; damping opposes velocity error.

### Live Gains

Both `stiffness` and `damping` can be supplied in two ways:

- **Fixed values:** Pass the value to the constructor, as in the example above.
- **Live values:** Pass a signal to the constructor, then provide its value through `setpoint_state.signals` on every `forward()` step.

For live stiffness, declare a signal in `RobotSpec` and pass it as the controller’s `stiffness` argument. Damping stays fixed at 20:

```python
# Define a signal with one stiffness value per arm joint. You choose its name.
stiffness_signal = SignalKey("tracking_gain", wp.float32, (7,))

# Declare the signal so it can be included in the robot state.
spec = RobotSpec(joint_space=robot.dof_names, signals=[stiffness_signal])

# Import the authored USD before starting physics. Read all joints, control only the arm.
controller = JointImpedanceController.from_usd_stage(
    stage=stage_utils.get_current_stage(backend="usd"),
    prim_path="/World/Franka",
    robot_spec=spec,
    controlled_joint_names=controlled_joint_names,
    # Read stiffness from this signal on every forward step.
    stiffness=stiffness_signal,
    damping=20.0,
    device="cpu",
)
controller.reset(t=0.0)
```

Run the example with `--live-stiffness` to adjust this gain using a slider:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/joint_impedance.py --live-stiffness
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\joint_impedance.py --live-stiffness
```

## Running the Controller

The `setup_sliders` helper creates sliders using the asset’s joint position limits. Each loop iteration reads their values:

```python
# Sliders change the position setpoint, not the robot state.
target_positions = wp.array(
    [model.get_value_as_float() for model in position_models],
    dtype=wp.float32,
    device="cpu",
)
```

Pack these positions into the setpoint state:

```python
# Pack the position setpoint into a `RobotState` for the controller to track.
target = spec.joint_state(
    names=controlled_joint_names,
    positions=target_positions,
    as_robot_state=True,
)
```

With `--live-stiffness`, also include the stiffness slider value in the setpoint on every step. The same value fills all seven joint entries:

```python
# Supply the position target and current stiffness in the same state.
target = spec.state(
    joints=spec.joint_state(names=controlled_joint_names, positions=target_positions),
    tracking_gain=wp.full((1, 7), stiffness_model.get_value_as_float(), dtype=wp.float32, device="cpu"),
)
```

The measured state, `forward()` call, and application of joint efforts are the same in both modes.

The setpoint needs positions only for the controlled joints. Omitting target velocities requests zero velocity. Moving a slider changes the target immediately; the example does not generate a smooth trajectory between targets.

Read positions and velocities for all model joints, call `forward()`, and apply the returned efforts before the next application update:

```python
# Feed back all measured joint positions and velocities in the articulation's joint order.
measured = spec.joint_state(
    positions=robot.get_dof_positions(),
    velocities=robot.get_dof_velocities(),
    as_robot_state=True,
)

# Run the controller!
desired = controller.forward(estimated_state=measured, setpoint_state=target, t=step / 60.0)
if desired is None:
    raise RuntimeError("Joint impedance controller could not compute efforts.")

# Apply only the controlled joints, matching returned efforts to simulator joints by name.
robot.set_dof_efforts(
    desired.joints.efforts,
    dof_indices=robot.get_dof_indices(desired.joints.effort_names),
)
simulation_app.update()
step += 1
```

The output contains efforts only for the controlled joints. Map `effort_names` to articulation indices so each effort reaches the correct joint, even if the controller and articulation use different joint orders. The measured state must contain both positions and velocities for every moving joint in the imported model, including the uncontrolled fingers.

Try moving one slider at a time, then adjust the gains or compensation flags and restart the example to compare the response. With `--live-stiffness`, move the stiffness slider to compare responses without restarting.

**Franka arm driven by joint impedance control with joint position sliders.**

**Adjusting joint stiffness changes the arm’s tracking response while the controller runs.**

## Scene Configuration Checklist

The `setup_scene` helper creates a PhysX scene and loads the Franka asset. PhysX simulates the robot, while the controller uses an internal dynamics model to compute joint efforts. After loading the asset, the helper configures the articulation before physics starts:

```python
robot = Articulation("/World/Franka")

# Relax the arm's physical velocity limits to explore unsaturated controller step responses.
robot.set_dof_max_velocities(1000.0, dof_indices=robot.get_dof_indices(controlled_joint_names))

# Add joint inertia to the simulated articulation.
robot.set_dof_armatures(0.1)  # Authors `physxJoint:armature` before physics starts.

# The internal dynamics model reads `newton:armature`. Set it to the same value
# as the physics engine's armature (`physxJoint:armature` for PhysX here).
stage = stage_utils.get_current_stage(backend="usd")
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Franka")):
    if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
        prim.CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float).Set(0.1)
```

The helper then disables the arm drives and sets the simulation time step:

```python
# Disable built-in PD drives so they do not add efforts on top of the impedance controller commands.
robot.set_dof_gains(stiffnesses=0.0, dampings=0.0, dof_indices=robot.get_dof_indices(controlled_joint_names))
SimulationManager.setup_simulation(dt=1.0 / 60.0)
```

Check that the articulation is configured for effort control and that its properties match the controller model. The armature value, raised velocity limits, and time step below are choices for this example, not required values for every robot:

- **Velocity limits:** The example raises the arm’s limits to 1000 rad/s so velocity saturation does not dominate large slider steps. This is an exploration setting, not a physical speed specification for the Franka. With the asset’s original limits, the simulator can constrain motion that the controller’s dynamics calculation predicts, changing the response.
- **Armature:** An armature of 0.1 adds inertia at each joint. The internal dynamics model reads `newton:armature`, which must match the armature used by the physics engine. In this example, `set_dof_armatures(0.1)` authors `physxJoint:armature` for PhysX, and the loop sets `newton:armature` to the same value. Set both before creating the controller so its internal dynamics model accounts for the same added inertia as the simulated robot.
- **Drive gains:** Setting the arm’s built-in stiffness and damping to zero prevents its position drives from adding efforts to the impedance controller’s commands. The finger drives remain enabled.
- **Time step:** The simulation uses a physics time step of 1/60 second. The example also uses this interval for the controller timestamps.

Joint positions and velocities are initialized separately. These setters require physics tensors, so `initialize_robot` starts playback and updates the application before setting the arm pose and zeroing velocities:

```python
def initialize_robot(robot: Articulation, arm_indices: wp.array, pose: wp.array) -> None:
    """Start physics and initialize the arm at rest at its target pose."""  # noqa: D202 - Separate the tutorial comment from the docstring.

    # Position and velocity setters require physics tensors, created by `app_utils.play()`
    # and the first `simulation_app.update()`.
    app_utils.play()
    simulation_app.update()
    robot.set_dof_positions(pose, dof_indices=arm_indices)
    robot.set_dof_velocities(0.0)
```

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: controllers/tutorial_differential_ik | Differential IK Tutorial -->

# Differential IK Tutorial

Tutorial

This tutorial demonstrates how to use `DifferentialIKController` to make a Franka arm track a target cube that you move in the viewport.

By the end of this tutorial, you’ll understand:

- How differential inverse kinematics converts tool pose errors into joint targets
- How to define a tool frame and create the controller from an open USD stage
- How to provide measured joint states and apply the controller’s outputs
- Which scene settings to check for position and velocity control

The sections below explain how the controller works, then walk through controller creation and the tracking loop. A scene configuration checklist at the end explains the setup used by the example.

**Prerequisites**

Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand the `BaseController` interface and `RobotState`.

Run the example from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/differential_ik.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\differential_ik.py
```

Every code snippet below is taken from that script. The example selects the red target cube at `/World/target`. Use the viewport’s translate or rotate gizmo to change its pose and watch the arm follow it.

## How It Works

Differential inverse kinematics (IK) solves for joint velocities \(\dot{q}_{\mathrm{cmd}}\) that move a tool toward a desired position and orientation. The controller provides several solvers for this calculation, selected with `ik_method`.

On each call to `forward()`, the controller uses its current joint configuration and an internal kinematic model to estimate the tool pose and compute the Jacobian. With internal integration enabled, this configuration comes from the controller’s integrated joint state; otherwise, it comes from `estimated_state`. The desired tool pose comes from `setpoint_state`.

For the example’s full pose task, the Jacobian relates joint velocities \(\dot{q}\) to the tool’s linear velocity \(v\) and angular velocity \(\omega\):

\[\begin{split}\begin{bmatrix} v \\ \omega \end{bmatrix} = J(q)\dot{q}\end{split}\]

To choose the tool velocity we want, first compute the error between the setpoint pose and the pose estimated by the internal model:

\[\begin{split}e = \begin{bmatrix} p_{\mathrm{des}} - p \\ e_R \end{bmatrix}\end{split}\]

Here, \(p\) and \(p_{\mathrm{des}}\) are the current and desired tool positions. The orientation error \(e_R\) is a rotation vector: its direction is the rotation axis and its magnitude is the angle in radians needed to align the current tool orientation with the target. Both errors and the Jacobian use world coordinates. The columns of \(J\) correspond to the controlled joints.

For the scalar `bandwidth` gain \(k\) used in this example, the requested tool velocities are proportional to that error:

\[\begin{split}\begin{bmatrix} v_{\mathrm{cmd}} \\ \omega_{\mathrm{cmd}} \end{bmatrix} = k e\end{split}\]

The IK solver then finds joint velocities that produce these tool velocities:

\[\begin{split}J(q)\dot{q}_{\mathrm{cmd}} \approx \begin{bmatrix} v_{\mathrm{cmd}} \\ \omega_{\mathrm{cmd}} \end{bmatrix}\end{split}\]

This feedback makes the tool approach a stationary target like a first-order filter. Ideally, when the requested tool velocity is achieved, the position error obeys \(\dot{e}_p = -k e_p\), giving \(e_p(t) = e_p(0)\exp(-kt)\). The time constant is \(1/k\) seconds: after that time, about 37% of the initial error remains. Small orientation errors behave similarly. Increasing bandwidth requests faster convergence; damping, joint limits, and imperfect joint tracking can change the actual response.

With the default solver, `ik_method="damped_least_squares"`, the solution is:

\[\begin{split}\dot{q}_{\mathrm{cmd}} = J^T\left(JJ^T + \lambda^2 I\right)^{-1} \begin{bmatrix} v_{\mathrm{cmd}} \\ \omega_{\mathrm{cmd}} \end{bmatrix} = k\,J^T\left(JJ^T + \lambda^2 I\right)^{-1}e\end{split}\]

Here, \(\lambda\) is `damping` and \(I\) is the identity matrix. The damping term reduces large velocity commands near singular configurations, where some tool motions are difficult to achieve. Increasing damping reduces sensitivity near singularities but can slow convergence.

These equations assume the default unit task-axis weights and no secondary joint objectives. The implementation applies bandwidth after the Jacobian solve; for a scalar \(k\), this is equivalent to scaling the tool error first as shown above. With per-joint bandwidth gains, a diagonal gain matrix instead scales the solved joint velocities.

You can select a different solver with `ik_method`:

| Solver | How it computes the joint motion |
| --- | --- |
| `damped_least_squares` | Uses the equation above with the specified `damping`. This is the default. |
| `pseudo_inverse` | Uses the undamped pseudoinverse, \(\dot{q}_{\mathrm{cmd}} = k J^+ e\). Requires at least as many controlled joints as active task axes and can produce large velocities near singularities. |
| `transpose` | Uses \(\dot{q}_{\mathrm{cmd}} = k J^T e\), without a matrix inversion. Its response depends on the robot’s configuration and the bandwidth gain. |
| `adaptive_damping` | Uses damped least squares but increases damping as the smallest singular value of the Jacobian decreases toward zero. |
| `truncated_svd` | Uses a singular value decomposition (SVD) to discard task directions whose singular values are at or below `truncated_svd_threshold`. |

For every solver other than `damped_least_squares`, pass `damping=None`. Adaptive damping also requires `adaptive_damping_min`, `adaptive_damping_max`, and `adaptive_damping_threshold`. Truncated SVD requires `truncated_svd_threshold`. Leave these solver-specific options unset for other methods. This example selects adaptive damping and adds a secondary posture objective for the Franka’s redundant arm.

The Franka has seven arm joints for a six-dimensional tool-pose task. The remaining freedom allows the arm’s posture to change without changing the tool pose. Null-space posture control biases that freedom toward a preferred joint configuration, helping prevent drift into undesirable arm poses:

\[ \begin{align}\begin{aligned}\dot{q}_{\mathrm{cmd}} = \dot{q}_{\mathrm{task}} + N K_{\mathrm{posture}}(q_{\mathrm{posture}} - q)\\N = I - J^T(JJ^T + \lambda_{\mathrm{null}}^2 I)^{-1}J\end{aligned}\end{align} \]

Here, \(K_{\mathrm{posture}}\) is `null_space_stiffness`, and \(\lambda_{\mathrm{null}}\) is `null_space_damping`.

The controller returns joint positions as well as joint velocities. It computes each position target by integrating the commanded joint velocity from a starting joint position:

\[q_{\mathrm{cmd}} = q_{\mathrm{start}} + \Delta t\,\dot{q}_{\mathrm{cmd}}\]

Here, \(\Delta t\) is the elapsed time since the previous successful call (or reset). The boolean `use_internal_integration` selects where the starting position comes from:

- **False — start from measurements on every step.** Each call uses the measured joint positions from `estimated_state` as \(q_{\mathrm{start}}\). The next command therefore starts from the robot’s actual configuration, including any tracking lag or disturbance.
- **True — maintain an internal desired state (the default).** Initialize this state from measurements with `reset(estimated_state=..., t=...)`. Each call then starts from the previous commanded positions and saves the new targets as the starting positions for the next step. Measurements do not overwrite the controlled joints’ internal state on each call.

The selected state also determines the tool pose, Jacobian, and posture-control calculations. Uncontrolled joints, such as the fingers, always use live measurements.

Internal integration generates a continuous desired trajectory without feeding the joint drives’ tracking lag back into every IK step. This can make tracking smoother and more stable. However, the internal desired state can drift from the real robot if the robot cannot follow the commands. Using measurements on every step keeps the calculation tied to the real configuration, but also makes it respond to measurement noise and tracking lag.

With internal integration enabled, call `reset(estimated_state=..., t=...)` to synchronize the internal state with the robot again, for example after teleporting it or recovering from a large tracking error.

You apply both position and velocity targets to the `Articulation`’s joint drives. The controller does not plan a collision-free path, so start with small cube motions within the robot’s reachable workspace.

## Creating the Controller

Start with a robot loaded into the scene and an `Articulation` for it. The example’s `setup_scene` helper loads the Franka and adds a target cube.

**Note**

The articulation and tool frame have important setup requirements. Review the [Scene Configuration Checklist](Robot_Simulation.md) at the end of this tutorial. Complete the scene setup before creating the controller so its internal kinematic model includes those settings.

Define the point on the robot that should follow the cube. The example adds an ordinary USD transform named `tool` as a child of the hand, with an offset of 10 cm along the hand’s local Z axis:

```python
# This ordinary `Xform` defines the tool center 10 cm along the hand's local Z axis.
stage_utils.define_prim("/World/Franka/panda_hand/tool", "Xform")
tool_frame = XformPrim(
    "/World/Franka/panda_hand/tool",
    translations=[0.0, 0.0, 0.1],
    reset_xform_op_properties=True,
)
```

This transform defines the tool’s position and orientation relative to its parent link. `reset_xform_op_properties=True` creates the transform operations needed to set the new frame’s local translation.

Create a `RobotSpec` containing all articulation joint names and the tool frame’s leaf name.

```python
# Measure every joint, including the fingers; command the named `tool` frame.
spec = RobotSpec(joint_space=robot.dof_names, site_space=["tool"])
```

Select the seven arm joints as `controlled_joint_names` and construct the controller from the open stage. Pass the path enclosing the complete robot and the full path to the tool transform. The example also configures bandwidth, adaptive damping, and null-space posture control to tune the response and keep the redundant arm near a preferred posture. These settings are explained in [How It Works](Robot_Simulation.md):

```python
controlled_joint_names = [f"panda_joint{i}" for i in range(1, 8)]
controller = DifferentialIKController.from_usd_stage(
    stage=stage_utils.get_current_stage(backend="usd"),
    prim_path="/World/Franka",
    tool_prim_path="/World/Franka/panda_hand/tool",
    robot_spec=spec,
    controlled_joint_names=controlled_joint_names,
    bandwidth=10.0,
    damping=None,
    ik_method="adaptive_damping",
    adaptive_damping_min=3e-2,
    adaptive_damping_max=0.5,
    adaptive_damping_threshold=0.05,
    use_null_space_posture_control=True,
    null_space_stiffness=2.0,
    null_space_damping=0.05,
    device="cpu",
)
```

The example uses adaptive damping and tracks all six tool axes: three position axes and three orientation axes. The main options are:

| Option | Purpose |
| --- | --- |
| `use_internal_integration` | Defaults to `True`: advance controlled joints from previous commands. Set to `False` to integrate from measured joint positions on every call. |
| `bandwidth` | Scales commanded joint velocities. A scalar applies to all controlled joints; a Warp array supplies a gain for each joint in `controlled_joint_names` order. |
| `damping` | Sets the fixed damped least-squares regularization strength. The example passes `None` because adaptive damping computes its own value. |
| `axis_weight` | Weights the six world-space task axes, position followed by orientation. Zero weights disable axes; for example, disable all three orientation axes for position-only tracking. |

The example uses `bandwidth=10.0` and varies task damping between 0.03 and 0.5, increasing it when the smallest singular value falls below 0.05. It enables posture control with `null_space_stiffness=2.0` and an independent projector damping of 0.05.

### Live Gains

Gains such as `bandwidth`, `damping`, `null_space_stiffness`, and `null_space_damping` can be supplied in two ways:

- **Fixed values:** Pass the value to the constructor, as in the example above.
- **Live values:** Pass a signal to the constructor, then provide its value through `setpoint_state.signals` on every `forward()` step.

For live bandwidth, declare a signal in `RobotSpec` and pass it as the controller’s `bandwidth` argument:

```python
# Define a signal with one bandwidth value per arm joint. You choose its name.
bandwidth_signal = SignalKey("tracking_gain", wp.float32, (7,))

# Declare the signal so it can be included in the robot state.
spec = RobotSpec(joint_space=robot.dof_names, site_space=["tool"], signals=[bandwidth_signal])
controlled_joint_names = [f"panda_joint{i}" for i in range(1, 8)]
controller = DifferentialIKController.from_usd_stage(
    stage=stage_utils.get_current_stage(backend="usd"),
    prim_path="/World/Franka",
    tool_prim_path="/World/Franka/panda_hand/tool",
    robot_spec=spec,
    controlled_joint_names=controlled_joint_names,
    # Read bandwidth from this signal on each forward step.
    bandwidth=bandwidth_signal,
    damping=None,
    ik_method="adaptive_damping",
    adaptive_damping_min=3e-2,
    adaptive_damping_max=0.5,
    adaptive_damping_threshold=0.05,
    use_null_space_posture_control=True,
    null_space_stiffness=2.0,
    null_space_damping=0.05,
    device="cpu",
)
```

Run the example with `--live-bandwidth` to adjust this gain using a slider:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/differential_ik.py --live-bandwidth
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\differential_ik.py --live-bandwidth
```

## Running the Controller

The target is a cube with no rigid-body or collision behavior. Its world pose supplies the desired tool pose:

```python
# A visual `Cube` supplies the desired world pose; it has no rigid-body or collision API.
target_cube = Cube(
    paths="/World/target",
    sizes=0.04,
    positions=[0.5, 0.0, 0.6],
    orientations=[0.0, 1.0, 0.0, 0.0],
    colors=[1.0, 0.0, 0.0],
)
```

Initialize the robot and save that bent-arm configuration as the posture target. Keep this target fixed while you move the cube:

```python
# Keep the initial bent-arm pose as the persistent null-space posture target.
pose = initialize_robot(robot, controlled_joint_names)
posture = spec.joint_state(names=controlled_joint_names, positions=pose)
```

After starting physics and initializing the robot, reset the controller with the current simulation time and full measured joint state. This initializes both the integration clock and the internal joint state:

```python
# `reset()` initializes the clock and synchronizes the internal state to the robot.
initial_state = spec.joint_state(
    positions=robot.get_dof_positions(),
    velocities=robot.get_dof_velocities(),
    as_robot_state=True,
)
previous_time = SimulationManager.get_simulation_time()
if not controller.reset(estimated_state=initial_state, t=previous_time):
    raise RuntimeError("Differential IK controller could not reset.")
```

Each loop iteration combines the cube’s world pose for `tool` with the fixed joint posture target in one `RobotState`. Positions use meters, and quaternions use scalar-first `(w, x, y, z)` order:

```python
# Read the cube's world pose each frame so viewport edits immediately change the goal.
positions, orientations = target_cube.get_world_poses()
target = spec.state(
    sites=spec.spatial_state(names=["tool"], positions=positions, orientations=orientations),
    joints=posture,
)
```

With `--live-bandwidth`, also include the slider value in the setpoint signals on every step. The same value fills all seven joint entries; the leading dimension represents one robot:

```python
# Read the cube's world pose each frame so viewport edits immediately change the goal.
positions, orientations = target_cube.get_world_poses()
target = spec.state(
    sites=spec.spatial_state(names=["tool"], positions=positions, orientations=orientations),
    joints=posture,
    tracking_gain=wp.full((1, 7), bandwidth_model.get_value_as_float(), dtype=wp.float32, device="cpu"),
)
```

The `forward()` call and application of joint targets are the same in both modes.

Read the complete measured joint state and call `forward()` with the current simulation time. Apply the returned position and velocity targets to the articulation before the next application update:

```python
# Supply full measurements; controlled joints use internal state, while fingers stay measured.
measured = spec.joint_state(
    positions=robot.get_dof_positions(),
    velocities=robot.get_dof_velocities(),
    as_robot_state=True,
)
current_time = SimulationManager.get_simulation_time()
# Resynchronize after playback resumes or the simulation clock moves backward.
if needs_reset or current_time < previous_time:
    if not controller.reset(estimated_state=measured, t=current_time):
        raise RuntimeError("Differential IK controller could not reset.")
    needs_reset = False
desired = controller.forward(
    estimated_state=measured,
    setpoint_state=target,
    t=current_time,
)
if desired is None:
    raise RuntimeError("Differential IK controller could not compute joint targets.")
previous_time = current_time

# Apply both outputs to the articulation's drives, resolving joint indices by name.
robot.set_dof_position_targets(
    desired.joints.positions,
    dof_indices=robot.get_dof_indices(desired.joints.position_names),
)
robot.set_dof_velocity_targets(
    desired.joints.velocities,
    dof_indices=robot.get_dof_indices(desired.joints.velocity_names),
)
simulation_app.update()
```

The output contains only the controlled arm joints. Resolve output names to articulation indices so each command reaches the correct joint. The fingers remain under their existing joint drives.

Try translating the cube a few centimeters, then rotating it. Adjust `bandwidth`, the adaptive damping parameters, or `null_space_stiffness` and restart the example to compare the response. With `--live-bandwidth`, move the bandwidth slider to compare responses without restarting.

**Franka arm tracking a target cube with differential IK and null-space posture control.**

**Adjusting the bandwidth slider changes the Franka’s tracking response while the controller runs.**

## Scene Configuration Checklist

The `setup_scene` helper makes two adjustments to improve tracking during rapid target changes:

```python
robot = Articulation("/World/Franka")

# Added joint inertia improves PhysX drive tracking during rapid target changes.
robot.set_dof_armatures(0.1)

# Relax arm velocity limits so saturation does not dominate fast cube dragging.
robot.set_dof_max_velocities(1000.0, dof_indices=robot.get_dof_indices([f"panda_joint{i}" for i in range(1, 8)]))
```

- **Add armature:** `set_dof_armatures(0.1)` adds joint inertia, helping stabilize the joint drives and reduce jitter. This represents motor inertia reflected through the transmission, which can be significant in industrial robots.
- **Raise velocity limits:** `set_dof_max_velocities(1000.0, ...)` prevents the arm’s original speed limits from clipping the requested motion and causing tracking lag when you drag the cube quickly. This high limit is for exploring controller behavior, not a realistic operating speed for the Franka.

Tune the armature and velocity limits for your own robot.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: controllers/tutorial_operational_space | Operational Space Tutorial -->

# Operational Space Tutorial

Tutorial

This tutorial demonstrates how to use `OperationalSpaceController` to slide a Franka tool across a tilted table while controlling its pressing force.

By the end of this tutorial, you’ll understand:

- How operational-space control combines tool motion and wrench feedback.
- How to define the task and sensor frames and create the controller from an open USD stage.
- How to provide joint and wrench measurements and apply the returned efforts.
- Which scene settings to check for contact and effort control.

The sections below explain how the controller works, then walk through controller creation and the control loop. A scene configuration checklist at the end explains the setup used by the example.

**Prerequisites**

Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand the `BaseController` interface and `RobotState`.

Run the example from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/operational_space.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\operational_space.py
```

Every code snippet below is taken from that script. The example provides sliders for X and Y offsets along the table and a desired pressing force. A readout displays the force measured through the tool’s fixed joint.

## How it works

Operational-space control computes joint efforts from a desired tool pose, twist, and wrench. A *twist* combines linear and angular velocity; a *wrench* combines force and moment. The controller uses measured joint positions and velocities with an internal dynamics model to calculate the tool’s current pose, twist, Jacobian, and inertia.

The motion term combines pose and velocity errors:

\[u = K_p e + K_d (v_\mathrm{des} - v)\]

Here:

- \(u\) is the motion feedback term, interpreted as a task-space acceleration command when inertia decoupling is enabled.
- \(e\) combines the desired-minus-current position error and an orientation error expressed as a rotation vector.
- \(v\) and \(v_\mathrm{des}\) are the current and desired tool twists.
- \(K_p\) and \(K_d\) are the motion gains supplied by `motion_stiffness` and `motion_damping`.

Omitting the target twist requests zero velocity.

`use_wrench_feedforward` applies a desired wrench directly. `use_wrench_feedback` adds a correction proportional to the difference between desired and measured wrenches, scaled by `wrench_stiffness`. `wrench_selection_axes` selects the axes where these terms act.

With both wrench options enabled and motion control on all six axes, as configured here, the task wrench and joint efforts are:

\[\begin{split}w_\mathrm{cmd} &= \Lambda(q) u + S_w \left[w_\mathrm{des} + K_f(w_\mathrm{des} - w_\mathrm{meas})\right] \\ \tau &= J(q)^T w_\mathrm{cmd} + g(q) + \tau_\mathrm{null}\end{split}\]

All task quantities in these equations use the operational frame:

- \(q\) is the measured joint configuration.
- \(\Lambda(q)\) is the tool’s task-space inertia matrix.
- \(w_\mathrm{cmd}\) is the combined motion and force-control wrench in operational space (the Cartesian space of the task).
- \(w_\mathrm{des}\) and \(w_\mathrm{meas}\) are the desired and measured wrenches, with moments about the TCP.
- \(S_w\) is the wrench selection matrix defined by `wrench_selection_axes` and the selection frames.
- \(K_f\) is the wrench feedback gain supplied by `wrench_stiffness`.
- \(J(q)\) maps controlled-joint velocities to tool twist; its transpose maps the task wrench to joint efforts.
- \(\tau\) is the effort command for the controlled joints.
- \(g(q)\) is the gravity-compensation effort.
- \(\tau_\mathrm{null}\) maintains a preferred joint posture in the null space of the primary tool task.

For more information on the operational-space formulation, see O. Khatib, [A unified approach for motion and force control of robot manipulators: The operational space formulation](https://doi.org/10.1109/JRA.1987.1087068), *IEEE Journal of Robotics and Automation*, 3(1):43–53, 1987.

`use_inertia_decoupling` and `use_gravity_compensation` default to `True`. Disabling inertia decoupling omits the multiplication by \(\Lambda\); disabling gravity compensation omits \(g\). `use_null_space_control` enables the secondary posture task for a redundant robot such as the seven-joint Franka.

The example selects only Z for wrench control. Motion control remains active on all axes, with softer stiffness and damping along Z. This lets you move across the table while damping motion toward and away from the surface. The selection weights do not have to partition motion and force control into disjoint axes.

You apply the returned efforts to the `Articulation` with `set_dof_efforts()`. The controller does not integrate a position target.

## Creating the controller

Start with a robot in the scene and an `Articulation` for it. The example’s `setup_scene` helper mounts a small spherical tool, named `probe`, on the hand through a fixed joint and creates a table beneath it. The sphere is the rigid body at `/World/Franka/probe`.

**Note**

Review the [Scene configuration checklist](Robot_Simulation.md) at the end of this tutorial. Apply those settings before creating the controller so its internal dynamics model imports the same properties.

Three frames define this task:

- **Operational frame:** Located at `TABLE_TOP` on the table surface. It shares the table’s 20-degree tilt toward the robot. X and Y lie along the surface; positive Z is its outward normal, not world Z. Desired tool poses, twists, and wrench components use this frame. Desired moments are taken about the tool center point (TCP).
- **TCP frame (``tool``):** Located at the sphere’s tip, at `/World/Franka/probe/tool`. Its desired orientation points the tool into the surface along the negative operational-space Z axis.
- **Sensor frame (``probe``):** Uses the sphere’s own frame, located at its center and coincident with the fixed joint’s child frame. Measured forces use these local axes, and measured moments are about this origin. The incoming fixed-joint wrench provides the measurement; no separate sensor prim is created.

The table geometry and controller share this pose:

```python
# Tilt the surface 20 degrees toward the robot, keeping the center of its top face fixed.
TABLE_TOP = [0.5, 0.0, 0.35]
TABLE_ROTATION = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.radians(-20.0))
TABLE_POSE = wp.transform(wp.vec3(*TABLE_TOP), TABLE_ROTATION)
```

Changing the tilt rotates both the table and the operational frame. Slider positions and the desired force remain expressed in table coordinates. The desired tool quaternion also remains relative to this frame, so the tool stays perpendicular to the surface without changing the setpoint code.

The TCP is an ordinary transform beneath the tool’s rigid body:

```python
# The TCP is the sphere's tip; the wrapper shifts sensor moments from the center to this point.
stage_utils.define_prim("/World/Franka/probe/tool", "Xform")
tool = XformPrim("/World/Franka/probe/tool", translations=[0.0, 0.0, TOOL_RADIUS], reset_xform_op_properties=True)
```

Define a `RobotSpec` containing all joint names and both site names. The `tool` site holds desired pose and wrench values in `setpoint_state`; the `probe` site holds measured forces and moments in `estimated_state`. The site names `tool` and `probe` must match the leaf names of `tool_prim_path` and `sensor_prim_path`, respectively.

Because the controller performs internal calculations for dynamics quantities (mass matrices, gravity vector, etc), the controller requires the complete measured joint positions and velocities.

```python
spec = RobotSpec(joint_space=robot.dof_names, site_space=["tool", "probe"])
```

Create the controller once with `from_usd_stage`. Supply the complete articulation subtree, the TCP and sensor paths, and the task settings introduced in [How it works](Robot_Simulation.md):

```python
controlled_joint_names = [f"panda_joint{i}" for i in range(1, 8)]

# The operational frame sits on the table: X/Y are tangential, and +Z is the outward normal.
controller = OperationalSpaceController.from_usd_stage(
    stage=stage_utils.get_current_stage(backend="usd"),
    prim_path="/World/Franka",
    tool_prim_path="/World/Franka/probe/tool",
    sensor_prim_path="/World/Franka/probe",
    robot_spec=spec,
    controlled_joint_names=controlled_joint_names,
    operational_frame_pose_world=TABLE_POSE,
    motion_stiffness=wp.spatial_vector(600.0, 600.0, 50.0, 600.0, 600.0, 600.0),
    motion_damping=wp.spatial_vector(49.0, 49.0, 14.0, 49.0, 49.0, 49.0),
    use_wrench_feedforward=True,
    use_wrench_feedback=True,
    wrench_stiffness=0.5,
    wrench_selection_axes=wp.spatial_vector(0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    use_null_space_control=True,
    null_space_stiffness=10.0,
    null_space_damping=6.3,
    device="cpu",
)
```

The factory imports the current stage, including unsaved edits, and resolves the fixed sensor-to-TCP transform. Subsequent stage edits do not update the internal model. The robot must be a single fixed-base articulation with scalar moving joints and unique moving-joint leaf names, on a stage using meters and kilograms. The sensor must be rigidly connected to the TCP.

The example uses position control along the operational-space X and Y axes to move the tool across the table, and force control along Z to press against it. A small amount of position control remains active along Z to improve stability when tracking very low forces. The controller also maintains the tool’s desired orientation.

Motion stiffness and damping are 600 and 49 for X, Y, and orientation, reduced to 50 and 14 along Z. The wrench feedback gain is 0.5. The six-axis gain order is X, Y, Z, followed by rotation about X, Y, Z. With inertia decoupling enabled, motion stiffness has units of 1/s² and motion damping has units of 1/s. `wrench_stiffness` is dimensionless.

The main optional settings are:

| Option | Purpose |
| --- | --- |
| `motion_selection_axes` | Weights the six motion axes; defaults to all ones. The example keeps this default. |
| `wrench_selection_axes` | Weights the six wrench axes; required when either wrench option is enabled. |
| `use_partial_inertia_decoupling` | Ignores translation/rotation inertia coupling. Defaults to `False`. |
| `use_motion_wrench_projection` | Applies motion selection again after inertia decoupling. Defaults to `False`. |
| `use_null_space_control` | Enables posture control. The example supplies stiffness 10.0 and damping 6.3. |

On CPU and CUDA, construction captures the dynamics and wrench conversions. Each `forward()` call updates the input buffers and replays the graph.

### Live Gains

Gains such as `motion_stiffness`, `motion_damping`, and `wrench_stiffness` can be supplied in two ways:

- **Fixed values:** Pass the value to the constructor, as in the example above.
- **Live values:** Pass a signal to the constructor, then provide its value through `setpoint_state.signals` on every `forward()` step.

For live motion stiffness, declare a signal in `RobotSpec` and pass it as the controller’s `motion_stiffness` argument:

```python
# Define a signal for six motion gains: translation XYZ, then rotation XYZ.
stiffness_signal = SignalKey("tracking_gain", wp.float32, (6,))

# Declare the signal so it can be included in the robot state.
spec = RobotSpec(joint_space=robot.dof_names, site_space=["tool", "probe"], signals=[stiffness_signal])

controlled_joint_names = [f"panda_joint{i}" for i in range(1, 8)]

# The operational frame sits on the table: X/Y are tangential, and +Z is the outward normal.
controller = OperationalSpaceController.from_usd_stage(
    stage=stage_utils.get_current_stage(backend="usd"),
    prim_path="/World/Franka",
    tool_prim_path="/World/Franka/probe/tool",
    sensor_prim_path="/World/Franka/probe",
    robot_spec=spec,
    controlled_joint_names=controlled_joint_names,
    operational_frame_pose_world=TABLE_POSE,
    # Read motion stiffness from this signal on every forward step.
    motion_stiffness=stiffness_signal,
    motion_damping=wp.spatial_vector(49.0, 49.0, 14.0, 49.0, 49.0, 49.0),
    use_wrench_feedforward=True,
    use_wrench_feedback=True,
    wrench_stiffness=0.5,
    wrench_selection_axes=wp.spatial_vector(0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    use_null_space_control=True,
    null_space_stiffness=10.0,
    null_space_damping=6.3,
    device="cpu",
)
```

Run the example with `--live-stiffness` to adjust X/Y motion stiffness using a slider. Z and orientation stiffness keep their existing values:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.controllers/operational_space.py --live-stiffness
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.controllers\operational_space.py --live-stiffness
```

## Running the controller

Start physics, initialize the arm, and retain its bent-arm configuration as the null-space posture target. Resolve the probe link for wrench measurements:

```python
# Retain a bent-arm posture in the redundant joint space while the tool follows the task.
app_utils.play()
simulation_app.update()
pose = wp.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.7], dtype=wp.float32, device="cpu")
robot.set_dof_positions(pose, dof_indices=robot.get_dof_indices(controlled_joint_names))
robot.set_dof_velocities(0.0)
posture = spec.joint_state(names=controlled_joint_names, positions=pose)
sensor_indices = robot.get_link_indices("probe")
controller.reset(t=0.0)
```

To create the setpoint state, the X, Y and desired pressing force are read from the sliders. The tool target is combined with the fixed posture target into a single `RobotState`:

```python
# Targets use the tilted table frame: negative Z presses into the surface.
target = spec.state(
    sites=spec.spatial_state(
        names=["tool"],
        positions=wp.array([[x, y, 0.0]], dtype=wp.float32, device="cpu"),
        orientations=wp.array([[0.0, 1.0, 0.0, 0.0]], dtype=wp.float32, device="cpu"),
        forces=wp.array([[0.0, 0.0, -press_force]], dtype=wp.float32, device="cpu"),
        moments=wp.zeros((1, 3), dtype=wp.float32, device="cpu"),
    ),
    joints=posture,
)
```

With `--live-stiffness`, also include the slider value in the setpoint on every step. The `tracking_gain` signal holds all six motion stiffness values:

```python
stiffness = stiffness_model.get_value_as_float()

# Targets use the tilted table frame: negative Z presses into the surface.
target = spec.state(
    sites=spec.spatial_state(
        names=["tool"],
        positions=wp.array([[x, y, 0.0]], dtype=wp.float32, device="cpu"),
        orientations=wp.array([[0.0, 1.0, 0.0, 0.0]], dtype=wp.float32, device="cpu"),
        forces=wp.array([[0.0, 0.0, -press_force]], dtype=wp.float32, device="cpu"),
        moments=wp.zeros((1, 3), dtype=wp.float32, device="cpu"),
    ),
    joints=posture,
    # Change X/Y stiffness; keep Z and orientation gains fixed.
    tracking_gain=wp.array(
        [[stiffness, stiffness, 50.0, 600.0, 600.0, 600.0]], dtype=wp.float32, device="cpu"
    ),
)
```

The measured state, `forward()` call, and application of joint efforts are the same in both modes.

To create the estimated state, read complete joint measurements and the tool’s incoming fixed-joint wrench:

```python
# Read the tool's incoming joint wrench in its local frame, at its center (N and N*m).
forces, moments = robot.get_link_incoming_joint_force(link_indices=sensor_indices)
measured = spec.state(
    joints=spec.joint_state(positions=robot.get_dof_positions(), velocities=robot.get_dof_velocities()),
    sites=spec.spatial_state(names=["probe"], forces=forces.reshape((1, 3)), moments=moments.reshape((1, 3))),
)
```

`get_link_incoming_joint_force()` reports the wrench in the joint’s child frame, which coincides with the probe frame in this setup. Its arrays have shape `(robots, links, 3)`; reshaping `(1, 1, 3)` to `(1, 3)` supplies the shape expected by `spatial_state`.

Call `forward()` and apply the returned joint efforts:

```python
desired = controller.forward(
    estimated_state=measured, setpoint_state=target, t=SimulationManager.get_simulation_time()
)
if desired is None:
    raise RuntimeError("Operational-space controller could not compute joint efforts.")
robot.set_dof_efforts(desired.joints.efforts, dof_indices=robot.get_dof_indices(desired.joints.effort_names))
```

Only the controlled arm joints receive efforts. Resolve the returned names to articulation indices, then call `simulation_app.update()` to advance the simulation.

Try changing the X or Y slider by a few centimeters, then increase the pressing-force target. With `--live-stiffness`, move the stiffness slider to compare the table-plane tracking response without restarting.

**Franka tool following table-plane position targets while controlling its pressing force.**

**Adjusting X/Y motion stiffness changes the tool’s table-plane tracking response while the controller runs.**

## Scene configuration checklist

The `setup_scene` helper prepares the articulation before importing the controller model:

```python
robot = Articulation("/World/Franka")
arm_indices = robot.get_dof_indices(controlled_joint_names)

# Effort control replaces the arm's PD drives. Matching armature keeps both dynamics models consistent.
robot.set_dof_gains(stiffnesses=0.0, dampings=0.0, dof_indices=arm_indices)
robot.set_dof_armatures(0.1)
robot.set_dof_max_velocities(1000.0, dof_indices=arm_indices)

# The core setter authors PhysX armature; the internal model reads `newton:armature`.
for joint_path in robot.dof_paths[0]:
    stage.GetPrimAtPath(joint_path).CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float).Set(0.1)

# A small physics step resolves the stiff tool/table contact during force feedback.
SimulationManager.setup_simulation(dt=PHYSICS_DT)
```

- **Disable arm drives:** Zero stiffness and damping prevent built-in position drives from adding efforts on top of the controller’s commands.
- **Match armature:** Added joint inertia helps stabilize effort control. `set_dof_armatures(0.1)` authors `physxJoint:armature`; the internal dynamics model reads `newton:armature`. Both must use the same value.
- **Raise arm velocity limits:** The example uses 1000 rad/s to keep velocity saturation from dominating the response. This is an exploration setting, not a realistic operating speed for the Franka.
- **Resolve contact:** A physics step of 1/240 second and low-friction tool/table materials help resolve contact and permit sliding. The probe’s fixed joint supplies the wrench; the example does not read a surface contact sensor.

These values are choices for this example. Tune them for your robot and contact geometry.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: cumotion/index | cuMotion Integration -->

# cuMotion Integration

Tool Reference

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

Tutorial

This tutorial covers loading robot configurations for use with the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration. Pre-configured robots (Franka, UR10) can be loaded directly. For a custom robot, you first need URDF and XRDF files — the next tutorial, [Generating an XRDF file](Robot_Simulation.md), covers how to create custom XRDF files with the Robot Description Editor.

By the end of this tutorial, you’ll understand:

- How to load pre-configured or custom robot configurations using `load_cumotion_supported_robot()` and `load_cumotion_robot()`
- How to use robot configurations with [cuMotion](https://nvidia-isaac.github.io/cumotion/) components

**Prerequisites**

- Basic understanding of URDF file format

## Overview

An [XRDF](https://nvidia-isaac-ros.github.io/concepts/manipulation/xrdf.html) file is the main configuration file required by [cuMotion](https://nvidia-isaac.github.io/cumotion/) for a specific robot. It supplements the robot’s URDF with [cuMotion](https://nvidia-isaac.github.io/cumotion/)-specific data: collision-sphere geometries, self-collision settings, and additional joint properties.

**Active and Fixed Joints**

A key aspect of the XRDF is defining the robot’s configuration space. Joints are classified as either *active* or *fixed*. Active joints are directly controlled by [cuMotion](https://nvidia-isaac.github.io/cumotion/); fixed joints are held at a specified default position. For example, on a seven-DOF arm with an attached gripper, the arm joints are active and the gripper joints are fixed. The fixed-joint positions define the robot’s default configuration, which is used for null-space behavior in reactive control.

**Collision Spheres**

[cuMotion](https://nvidia-isaac.github.io/cumotion/) uses a set of spheres attached to each robot link for collision avoidance. These spheres must roughly cover the robot’s surface. The *cuMotion/Lula Robot Description Editor* provides tools to generate and tune this sphere set for any robot. See [Generating an XRDF file](Robot_Simulation.md).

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
- The **Robot Description Editor** (extension: `isaacsim.robot_setup.xrdf_editor`) generates the XRDF file, including collision spheres, joint properties, tool frames, and self-collision rules. See [Generating an XRDF file](Robot_Simulation.md).

**Note**

For a complete step-by-step walkthrough generating XRDF and URDF files for a UR10e with a Robotiq 2F-140 gripper, see [Generate Robot Description Files and Collision Spheres](Robot_Setup.md).

## Loading Robot Configurations

Once you have URDF and XRDF files, load them into a `CumotionRobot` object, which encapsulates all data needed to work with [cuMotion](https://nvidia-isaac.github.io/cumotion/):

- `robot_description`: The [cuMotion](https://nvidia-isaac.github.io/cumotion/) robot description loaded from URDF/XRDF files, including default joint positions and tool frame names
- `kinematics`: The [cuMotion](https://nvidia-isaac.github.io/cumotion/) kinematics solver for forward kinematics and Jacobian computation
- `controlled_joint_names`: List of joint names controlled by [cuMotion](https://nvidia-isaac.github.io/cumotion/)
- `directory`: Path to the robot configuration directory (useful for loading related config files)

The provided functions for loading a `CumotionRobot` object are:

- `load_cumotion_supported_robot()` - Load a pre-configured robot from the cuMotion package.
- `load_cumotion_robot()` - Load a custom robot from a given directory.

### Loading Supported Robots

The easiest way to get started is to use a pre-configured robot that comes with the cuMotion package. Currently supported robots include:

- **franka** - Franka Emika Panda robot
- **ur10** - Universal Robots UR10 robot

```python
    import isaacsim.robot_motion.cumotion as cu_mg

    # Load a supported robot
    robot = cu_mg.load_cumotion_supported_robot("franka")
```

The function automatically locates the robot configuration directory within the package and loads the URDF and XRDF files. If the robot name is not supported, a `FileNotFoundError` will be raised.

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
        robot_spec=robot_spec,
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
        robot_spec=robot_spec,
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

- [Generating an XRDF file](Robot_Simulation.md) - Creating XRDF files for custom robots using the Robot Description Editor
- [World Interface tutorial](Robot_Simulation.md) - Setting up world state for motion planning
- [RMPflow tutorial](Robot_Simulation.md) - Using robot configurations with reactive control
- [Graph Planner tutorial](Robot_Simulation.md) - Using robot configurations with path planning
- [Trajectory Generator tutorial](Robot_Simulation.md) - Using robot configurations for trajectory generation
- [Trajectory Optimizer tutorial](Robot_Simulation.md) - Using robot configurations for trajectory optimization
- [cuMotion](https://nvidia-isaac.github.io/cumotion/) library documentation - Understanding URDF/XRDF requirements and kinematics API

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: cumotion/tutorial_xrdf_editor | Generating an XRDF file -->

# Generating an XRDF file

This tutorial is for users who need to configure a custom robot that is not available through `load_cumotion_supported_robot()`. It shows how to use the **Robot Description Editor** to generate an [XRDF](https://nvidia-isaac-ros.github.io/concepts/manipulation/xrdf.html) file for use with [cuMotion](https://nvidia-isaac.github.io/cumotion/). The editor lets you define joint properties and collision-sphere geometry directly from a robot USD asset on the stage, then export the result as an XRDF file.

## Prerequisites

- Enable the **cuMotion/Lula Robot Description Editor** extension: go to **Window > Extensions**, search for `isaacsim.robot_setup.xrdf_editor`, click **ENABLE**, and check **AUTOLOAD**.
- A robot USD asset loaded on the stage as a single Articulation. Open the file by dragging it onto an empty stage rather than opening it directly.

**Note**

The **Robot Description Editor** is not compatible with [Instanceable Assets](Isaac_Lab.md). An XRDF file generated for a non-instanceable asset will still work on an instanceable version of that asset.

To use the editor, uncheck the `Instanceable` checkbox for all geometry prims in the robot hierarchy. Find this setting in the **Property** panel when a geometry prim is selected.

**Uncheck the `Instanceable` checkbox (highlighted in red) for all geometry prims before using the Robot Description Editor.**

## Getting started

Open the **Robot Description Editor** from the menu bar: **Tools > Robotics > cuMotion/Lula Robot Description Editor**.

Click the **Play** button. In the **Selection Panel**, select the prim path of your robot Articulation from the **Select Articulation** field. After the articulation is selected, the **Select Link** drop-down populates with the robot’s link names and all other panels fill with robot-specific data.

**Important**

Keep the simulation running until you have exported the XRDF file.

## Set joint properties

In the **Set Joint Properties** panel, assign a **Joint Position** and a **Joint Status** to each joint:

- *Active joints* are directly controlled by [cuMotion](https://nvidia-isaac.github.io/cumotion/) — typically each joint in the robot arm. At least one joint must be marked as active.
- *Fixed joints* are held at a constant default position — typically the gripper joints. The fixed-joint positions define the robot’s default configuration and influence null-space behavior during reactive control.

## Adding collision spheres

[cuMotion](https://nvidia-isaac.github.io/cumotion/) uses a set of spheres attached to each robot link for collision avoidance. Add spheres one link at a time by selecting a link from the **Select Link** field.

The **Link Sphere Editor** panel offers three methods:

- **Add Sphere**: Add a single sphere at a specified translation relative to the link origin. Adjust it after creation by moving the prim on the stage or editing its radius.
- **Connect Spheres**: Select two existing spheres under a link and fill the gap with a specified number of interpolated spheres, sized to cover the cone section between them.
- **Generate Spheres**: Select a mesh defining the link volume and automatically generate N spheres to cover it. A preview appears before you confirm with **Generate Spheres**. This method requires a watertight triangle mesh. For links with simple cylindrical shapes, **Connect Spheres** typically gives better coverage.

The **Editor Tools** panel provides **Undo** / **Redo**, sphere color controls, and a robot-visibility toggle.

**Sphere tuning tips**

- Size spheres to cover the link without being oversized — large spheres increase solver conservatism and can degrade motion quality.
- More spheres improves collision accuracy but reduces solver performance. Find the minimum count that gives adequate coverage.
- For long cylindrical links, generate spheres on each end and use **Connect Spheres** to fill the middle evenly.
- Use **Scale Spheres in Link** to resize all spheres on a link uniformly.
- **Generate Spheres** requires a watertight triangle mesh. If it fails for a link, place spheres manually using **Add Sphere** and **Connect Spheres**.

## Exporting an XRDF file

After completing joint properties and collision spheres, export the XRDF file: **Export To File > Export to cuMotion XRDF**. Use `.xrdf` as the file extension (`.yaml` is also accepted if you are using Lula, the legacy precursor to [cuMotion](https://nvidia-isaac.github.io/cumotion/)). The **Export** button becomes available once you enter a valid path.

A version drop-down lets you choose XRDF format version 1.0 or 2.0 (version 2.0 is recommended; version 1.0 uses `collision`, version 2.0 uses `world_collision`). When exporting, the editor:

- Creates a single collision group used for both `world_collision` (or `collision` in version 1.0) and `self_collision`, populated with the spheres you defined.
- Sets each link in `self_collision` to ignore its parent link and any sibling links that share the same parent.
- Does not write Tool Frames.
- Does not write Modifiers.

You can stop the simulation after the file is saved.

### Merging with an existing XRDF file

If the file path points to an existing XRDF file, an option to **Merge With Existing XRDF** appears. When merging, the editor:

- Copies Tool Frames from the existing file.
- Copies Modifiers from the existing file.
- Copies `self_collision > ignore` entries from the existing file when the `self_collision > geometry` matches the exported collision group geometry.
- Copies collision spheres from the existing file for any links not represented in the editor.

## Adding a tool frame

[cuMotion](https://nvidia-isaac.github.io/cumotion/) requires a tool frame in the XRDF file to define the end-effector reference for motion planning. The Robot Description Editor does not write tool frames, so you must add one manually after exporting.

Open the exported XRDF file in a text editor and add a `tool_frames` entry, substituting the name of your robot’s end-effector link:

```yaml
tool_frames: ["wrist_3_link"]
```

If you are using the **Merge With Existing XRDF** option, tool frames from the existing file are preserved automatically — see [Merging with an existing XRDF file](Robot_Simulation.md) above.

## Importing an XRDF file

To load an existing XRDF file into the editor: **Import From File > Import XRDF File**. Both format version 1.0 and 2.0 are supported. The editor imports collision spheres and joint properties; Modifiers, Tool Frames, and `self_collision` entries are not imported. Importing overwrites all current editor state.

## Summary

This tutorial covered:

1. **Extension setup**: Enabling the Robot Description Editor and preparing the robot asset
2. **Joint properties**: Classifying joints as active or fixed and setting default positions
3. **Collision spheres**: Adding per-link spheres using Add Sphere, Connect Spheres, and Generate Spheres
4. **XRDF export**: Exporting the XRDF file, choosing a format version, and optionally merging with an existing file
5. **Tool frame**: Manually adding a tool frame to the exported XRDF
6. **XRDF import**: Loading an existing XRDF file back into the editor

The XRDF file produced here is the required input for all [cuMotion](https://nvidia-isaac.github.io/cumotion/) motion planning and control components.

### Next steps

- [World Interface tutorial](Robot_Simulation.md) - Setting up world state for motion planning
- [RMPflow tutorial](Robot_Simulation.md) - Reactive, obstacle-aware motion control
- [Graph Planner tutorial](Robot_Simulation.md) - Sampling-based path planning
- [Trajectory Generator tutorial](Robot_Simulation.md) - Trajectory-based motion
- [Trajectory Optimizer tutorial](Robot_Simulation.md) - Optimization-based trajectory planning
- [cuMotion](https://nvidia-isaac.github.io/cumotion/) library documentation - Advanced XRDF and kinematics configuration

---

<!-- page: cumotion/tutorial_world_interface | cuMotion World Interface Tutorial -->

# cuMotion World Interface Tutorial

Tutorial

This tutorial demonstrates how to use the `CumotionWorldInterface` class in the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration to manage world state, obstacles, and robot base transforms for motion planning and control.

By the end of this tutorial, you’ll understand:

- How to set up a `CumotionWorldInterface`
- How to discover obstacles using `SceneQuery`
- How to configure obstacle representations and safety tolerances
- How to synchronize obstacle transforms

**Prerequisites**

- Review the [Scene Interaction](Robot_Simulation.md) tutorial to understand `SceneQuery`, `WorldBinding`, `ObstacleStrategy`, and the `WorldInterface` interface.
- Know how to add collider presets to objects in Isaac Sim. You can add a collider preset by selecting an object in the stage tree, going to the **Property** tab, clicking the `+ Add` button, and selecting **Physics > Colliders Preset** (or **Physics > Rigid Body with Colliders Preset** for dynamic objects).

To follow along with the tutorial, run your Isaac Sim instance. Open **Window > Browsers > Robotics Examples**, then select **Motion Generation > cuMotion > World Interface**. Within the `isaacsim.robot_motion.cumotion.examples` extension, there is a fully functional example of the `CumotionWorldInterface` being used to manage world state, discover obstacles, and synchronize obstacle transforms.

## Key Concepts

The `CumotionWorldInterface` is the bridge between Isaac Sim’s USD scene and [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s collision world. It works together with the Motion Generation API classes to provide a complete world state management:

- **WorldInterface Implementation**: `CumotionWorldInterface` implements the `WorldInterface` interface from the [Motion Generation API](Robot_Simulation.md), enabling use with `WorldBinding` and other Motion Generation API components
- **cuMotion World Management**: Manages obstacles in [cuMotion](https://nvidia-isaac.github.io/cumotion/)’s internal world representation, providing a `world_view` for collision queries
- **Debug Visualization**: Optional visualization of collision geometries for debugging

The `CumotionWorldInterface` works with [Motion Generation API](Robot_Simulation.md) classes:

- `SceneQuery` discovers objects in the USD scene
- `ObstacleStrategy` configures how obstacle geometries are approximated
- `WorldBinding` initializes obstacle geometry from USD and synchronizes obstacle transforms to [cuMotion](https://nvidia-isaac.github.io/cumotion/) using the world interface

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
    obstacle_strategy.set_default_configuration(
        Mesh, ObstacleConfiguration(representation="obb", safety_tolerance=0.01)
    )
    obstacle_strategy.set_default_configuration(
        Cone, ObstacleConfiguration(representation="obb", safety_tolerance=0.01)
    )
    obstacle_strategy.set_default_configuration(
        Cylinder, ObstacleConfiguration(representation="obb", safety_tolerance=0.01)
    )
```

## Creating the World Interface and World Binding

The `WorldBinding` can connect a `CumotionWorldInterface` with the USD scene. This tutorial injects a `KitCumotionDebugVisualizer` into the world interface, which will:

- Create debug visualizations of the obstacles existing in the `cumotion.World`
- Those objects will be colored in red to indicate that they are enabled for collision checking (no-go region).
- Those objects will be colored in green to indicate that they are disabled for collision checking (go region).

```python
    # Create world interface with optional debug visualizations
    world_interface = CumotionWorldInterface(debug_visualizer=KitCumotionDebugVisualizer())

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

Synchronize the world binding each frame to track moving obstacles, as covered in the [Scene Interaction](Robot_Simulation.md) tutorial.

**Synchronize transforms** Update the positions and orientations of tracked obstacles:

```python
    # Update the positions and orientations of tracked obstacles.
    world_binding.synchronize_transforms()
```

The binding reads obstacle shape properties, local scales, and collision-enabled state during initialization. It does not synchronize changes to those properties at runtime. Rebuild the binding when the obstacle configuration changes.

**Note**

The synchronization method described above is only used for collision objects that you are tracking. The robot base position is not automatically synchronized, and robot base pose is not generally part of the `WorldInterface` interface. The `CumotionWorldInterface` provides an additional function to update the robot base pose, which is covered in the section that follows.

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
- Run the example to synchronize the USD object’s transform with the internal cuMotion obstacle, represented as a red OBB.

**Moving a single obstacle around the scene.**

**Adding obstacles**

In the example video below, we:

- Create a Sphere
- Add collider Rigid Body with Colliders preset to the Sphere (so it is a physics collision and a dynamic object)
- Reset the example (which re-generates the `CumotionWorldInterface` and its managed `cumotion.World`)
- The Sphere is automatically found by the `SceneQuery` and added to the *cumotion.World* through the `WorldBinding` and `CumotionWorldInterface`.

**Adding a ball obstacle to the scene.**

**Changing obstacle representations**

To learn further, try changing some settings in the `ObstacleStrategy` and see how the `CumotionWorldInterface` and `cumotion.World` react. For example, you can add a `Mesh` obstacle and represent it as `TRIANGULATED_MESH` instead of `OBB` to compare collision accuracy. In the interactive example’s `scenario.py`, configure the default representation for `Mesh` as follows:

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from isaacsim.core.experimental.objects import Mesh
from isaacsim.robot_motion.experimental.motion_generation import ObstacleConfiguration, ObstacleStrategy

obstacle_strategy = ObstacleStrategy()
obstacle_strategy.set_default_configuration(
    Mesh,
    ObstacleConfiguration(
        representation="triangulated_mesh",
        safety_tolerance=0.1,
    ),
)
```

Reload the example and select **RESET** to rebuild the `WorldBinding`. This setting applies only to `Mesh` prims; the `Cone` and `Cylinder` defaults remain `OBB`. The following two videos show meshes represented as `OBB` and `TRIANGULATED_MESH`, respectively.

**Representing a mesh as `OBB`**

**Representing a mesh as `TRIANGULATED_MESH`**

## Summary

This tutorial demonstrated:

1. **World Interface Setup**: Creating a `CumotionWorldInterface` (often using `WorldBinding` for centralized world state management)
2. **Obstacle Discovery**: Using `SceneQuery` to discover objects in the USD scene
3. **Obstacle Configuration**: Configuring obstacle representations and safety tolerances with `ObstacleStrategy`
4. **World Synchronization**: Synchronizing tracked obstacle transforms and rebuilding the binding when obstacle properties change
5. **Debug Visualizations**: Enabling visualizations to understand obstacle representations

The [cuMotion](https://nvidia-isaac.github.io/cumotion/) world interface provides a centralized, efficient way to manage world state for all motion planning and control algorithms.

### Next Steps

- [RMPflow tutorial](Robot_Simulation.md) - Using the world interface with reactive control
- [Graph Planner tutorial](Robot_Simulation.md) - Collision-free path planning with obstacles
- [Trajectory Generator tutorial](Robot_Simulation.md) - Smooth path execution (collision-unaware)
- [Trajectory Optimizer tutorial](Robot_Simulation.md) - Optimization-based planning with world awareness

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: cumotion/tutorial_rmpflow | RMPflow Tutorial -->

# RMPflow Tutorial

Tutorial

This tutorial demonstrates how to use the `RmpFlowController` class in the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration to generate smooth, reactive motions that reach task-space targets while avoiding dynamic obstacles.

By the end of this tutorial, you’ll understand:

- How to create and configure the `RmpFlowController`
- How to update world state for dynamic environments

**Prerequisites**

- Review the [Robot Configuration tutorial](Robot_Simulation.md) to understand how to load robot configurations.
- Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand the `BaseController` interface and `RobotState`.
- Review the [World Interface tutorial](Robot_Simulation.md) to understand how to set up `CumotionWorldInterface`.

To follow along with the tutorial, run your Isaac Sim instance. Open **Window > Browsers > Robotics Examples**, then select **Motion Generation > cuMotion > RMPflow**. Within the `isaacsim.robot_motion.cumotion.examples` extension, there is a fully functional example of RMPflow including following a target, world awareness, and obstacle avoidance.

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

    robot_spec = mg.RobotSpec(joint_space=robot_joint_space, site_space=robot_site_space)

    # Create RMPflow controller
    controller = RmpFlowController(
        cumotion_robot=cumotion_robot,
        cumotion_world_interface=world_binding.get_world_interface(),
        robot_spec=robot_spec,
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

Use the controller’s shared `RobotSpec` to build states. `joint_state(...)` uses the spec’s joint order, and `spatial_state(...)` selects the tool frame by name. Set `as_robot_state=True` to return a complete `RobotState`.

RMPflow needs measured joint state at reset and a target pose during control. For details on `RobotState` creation, see the [Motion Generation API documentation](Robot_Simulation.md).

**Estimated State** (current robot configuration):

```python
    estimated_state = robot_spec.joint_state(
        positions=articulation.get_dof_positions(),
        as_robot_state=True,
    )
```

**Setpoint State** (target end-effector pose):

```python
        target_positions, target_orientations = target_object.get_world_poses()
        setpoint_state = robot_spec.spatial_state(
            names=[tool_frame],
            positions=target_positions,
            orientations=target_orientations,
            as_robot_state=True,
        )
```

## Resetting the Controller

Before the controller can be used, it must be reset once with measured joint positions and clock time, using `reset(estimated_state=estimated_state, t=t)`. The `reset()` method:

- Clears any internal RMPflow setpoints on the tool frame
- Sets the joint-space setpoint equal to the current estimated joint pose of the robot (i.e., initial desired state is where the robot already is, which is the safest)
- Initializes the internal RMPflow algorithm

The `forward()` method **cannot** run before `reset()` is called successfully (it must return `True`).

```python
    if not controller.reset(estimated_state=estimated_state, t=0.0):
        raise RuntimeError("Controller reset failed. Check that estimated_state contains all required joint positions.")
```

## Running the Controller

The controller uses the `BaseController` interface. In each update step, you need to:

1. Create a setpoint state with the target end-effector pose.
2. Call `forward(setpoint_state=setpoint_state, t=t)`; RMPflow integrates its internal state after reset.
3. Apply the resulting desired state to the robot.

If the setpoint state is set to `None`, then the controller continues to track the prior setpoint state.

```python
        # RMPflow integrates its internal state after reset; no measurement is needed here.
        desired_state = controller.forward(setpoint_state=setpoint_state, t=t)
        if desired_state is not None and desired_state.joints.positions is not None:
            articulation.set_dof_position_targets(
                positions=desired_state.joints.positions,
                dof_indices=desired_state.joints.position_indices,
            )
```

## Updating World State

The world binding must be updated each frame to track moving obstacles and robot base movements. This is critical for dynamic environments:

```python
        world_binding.get_world_interface().update_world_to_robot_root_transforms(articulation.get_world_poses())
        world_binding.synchronize_transforms()
```

For more details on world state synchronization, see the [World Interface tutorial](Robot_Simulation.md).

## Accessing cuMotion Parameters

The controller provides access to the underlying [cuMotion](https://nvidia-isaac.github.io/cumotion/) RMPflow configuration for parameter modification:

```python
    rmpflow_config = controller.get_rmp_flow_config()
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

The following videos show RMPflow as demonstrated in the `isaacsim.robot_motion.cumotion.examples` extension. These videos do not pass a debug visualizer to `CumotionWorldInterface`, so no prims visualize the internal cuMotion World objects.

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

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: cumotion/tutorial_graph_planner | Graph-Based Motion Planner Tutorial -->

# Graph-Based Motion Planner Tutorial

Tutorial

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

To follow along with the tutorial, run your Isaac Sim instance. Open **Window > Browsers > Robotics Examples**, then select **Motion Generation > cuMotion > Graph Planner**. Within the `isaacsim.robot_motion.cumotion.examples` extension, there is a fully functional example of graph-based motion planning being used to plan collision-free paths.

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

    completed = SignalKey("trajectory_completed", wp.bool)
    robot_spec = RobotSpec(joint_space=robot_joint_space, signals=[completed])
    trajectory = path.to_minimal_time_joint_trajectory(
        max_velocities=max_velocities,
        max_accelerations=max_accelerations,
        robot_spec=robot_spec,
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
    completed = trajectory.robot_spec.signals["trajectory_completed"]
    follower = TrajectoryFollower(robot_spec=trajectory.robot_spec, completion_signal=completed)

    # Set the trajectory
    follower.set_trajectory(trajectory)

    # Reset the follower (sets start time)
    if not follower.reset(t=t):
        raise RuntimeError("TrajectoryFollower reset failed.")

    # In your control loop, call forward to get desired state
    desired_state = follower.forward(t=t)
    while True:
        if desired_state is None:
            raise RuntimeError("TrajectoryFollower failed.")
        if desired_state.signals[completed].numpy()[0]:
            break
        if desired_state.joints.positions is not None:
            # Apply desired state to robot
            articulation.set_dof_position_targets(
                positions=desired_state.joints.positions,
                dof_indices=desired_state.joints.position_indices,
            )
        # Update simulation
        simulation_app.update()
        t += step  # Advance time
        desired_state = follower.forward(t=t)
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

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: cumotion/tutorial_trajectory_generator | Trajectory Generator Tutorial -->

# Trajectory Generator Tutorial

Tutorial

This tutorial explores how the `TrajectoryGenerator` in the [cuMotion](https://nvidia-isaac.github.io/cumotion/) integration can be used to create smooth, time-optimal trajectories from waypoints or path specifications.

By the end of this tutorial, you’ll understand:

- How to generate trajectories from C-space waypoints
- How to create and use path specifications
- How to convert between world coordinates and robot base frame coordinates
- How to execute trajectories using the `Trajectory` interface

**Prerequisites**

- Review the [Robot Configuration tutorial](Robot_Simulation.md) to understand how to load robot configurations.
- Review the [Trajectory Planning and Execution](Robot_Simulation.md) tutorial to understand the Trajectory interface.

To follow along with the tutorial, run your Isaac Sim instance. Open **Window > Browsers > Robotics Examples**, then select **Motion Generation > cuMotion > Trajectory Generator**. Within the `isaacsim.robot_motion.cumotion.examples` extension, there is an example of the `TrajectoryGenerator` being used to generate trajectories from C-space waypoints and path specifications.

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
        robot_spec=RobotSpec(joint_space=articulation.dof_names),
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
    completed = trajectory.robot_spec.signals["trajectory_completed"]
    follower = TrajectoryFollower(robot_spec=trajectory.robot_spec, completion_signal=completed)

    # Set the trajectory
    follower.set_trajectory(trajectory)

    # Reset the follower (sets start time)
    if not follower.reset(t=t):
        raise RuntimeError("TrajectoryFollower reset failed.")

    # In your control loop, call forward to get desired state
    desired_state = follower.forward(t=t)
    while True:
        if desired_state is None:
            raise RuntimeError("TrajectoryFollower failed.")
        if desired_state.signals[completed].numpy()[0]:
            break
        if desired_state.joints.positions is not None:
            # Apply desired state to robot
            articulation.set_dof_position_targets(
                positions=desired_state.joints.positions,
                dof_indices=desired_state.joints.position_indices,
            )
        # Update simulation
        simulation_app.update()
        t += step  # Advance time
        desired_state = follower.forward(t=t)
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

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: cumotion/tutorial_trajectory_optimizer | Trajectory Optimizer Tutorial -->

# Trajectory Optimizer Tutorial

Tutorial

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

To follow along with the tutorial, run your Isaac Sim instance. Open **Window > Browsers > Robotics Examples**, then select **Motion Generation > cuMotion > Trajectory Optimizer**. Within the `isaacsim.robot_motion.cumotion.examples` extension, there is a fully functional example of trajectory optimization including collision-free planning and trajectory execution.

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
        robot_spec=RobotSpec(joint_space=robot_joint_space),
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
    completed = trajectory.robot_spec.signals["trajectory_completed"]
    follower = TrajectoryFollower(robot_spec=trajectory.robot_spec, completion_signal=completed)

    # Set the trajectory
    follower.set_trajectory(trajectory)

    # Reset the follower (sets start time)
    if not follower.reset(t=t):
        raise RuntimeError("TrajectoryFollower reset failed.")

    # In your control loop, call forward to get desired state
    desired_state = follower.forward(t=t)
    while True:
        if desired_state is None:
            raise RuntimeError("TrajectoryFollower failed.")
        if desired_state.signals[completed].numpy()[0]:
            break
        if desired_state.joints.positions is not None:
            # Apply desired state to robot
            articulation.set_dof_position_targets(
                positions=desired_state.joints.positions,
                dof_indices=desired_state.joints.position_indices,
            )
        # Update simulation
        simulation_app.update()
        t += step  # Advance time
        desired_state = follower.forward(t=t)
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

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: pink/index | PINK Integration -->

# PINK Integration

Tool Reference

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

- **BaseController Implementation**: `PinkIKController` implements the `BaseController` interface, enabling composition with `SelectableController`, `CombinedController`, `ChainedController`, and `TrajectoryFollower`

**Note**

PINK does not implement `WorldInterface` for external obstacle tracking. Its collision avoidance is limited to self-collision and workspace barriers. For external obstacle-aware motion, use the [cuMotion integration](Robot_Simulation.md).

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

Tutorial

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
- [PINK documentation](https://pink-kinematics.github.io/pink/) - Full PINK API reference

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: pink/tutorial_ik_controller | IK Controller Tutorial -->

# IK Controller Tutorial

Tutorial

This tutorial demonstrates how to use the `PinkIKController` to generate smooth, reactive motions that track end-effector targets. This is the PINK analog to the cuMotion `RmpFlowController`.

By the end of this tutorial, you’ll understand:

- How to create and configure the `PinkIKController`
- How to use the `BaseController` interface (`reset` / `forward`) for closed-loop IK
- How to provide end-effector targets via `RobotState`

**Prerequisites**

- Review the [Robot Configuration tutorial](Robot_Simulation.md) to understand how to load robot configurations.
- Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand the `BaseController` interface and `RobotState`.

To follow along with the tutorial, run your Isaac Sim instance on Linux x86_64. Open **Window > Browsers > Robotics Examples**, then select **Motion Generation > PINK > IK Controller**. Within the `isaacsim.robot_motion.pink.examples` extension, the **IK Controller** example provides a fully functional demonstration of end-effector tracking.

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
    pink_robot = load_pink_supported_robot("franka")
    robot_spec = mg.RobotSpec(joint_space=articulation.dof_names, site_space=["panda_hand"])
    controller = PinkIKController(
        pink_robot=pink_robot,
        robot_spec=robot_spec,
        tool_frame="panda_hand",
        position_cost=1.0,
        orientation_cost=1.0,
        posture_cost=1e-3,
        dt=1.0 / 60.0,
    )
```

Pass the same `robot_spec` to the controller and use its state helpers for controller inputs.

The controller needs:

- **Robot configuration**: A `PinkRobot` loaded via `load_pink_robot()` or `load_pink_supported_robot()`
- **Robot spec**: A `RobotSpec` containing the ordered articulation joint names and the Pinocchio end-effector frame names
- **Tool frame**: The Pinocchio frame name to track. Must exist in both the Pinocchio model and `robot_spec.site_space`
- **Task costs**: Weights controlling the trade-off between position accuracy, orientation accuracy, and posture regularization
- **dt**: The integration timestep in seconds, which **must** match the rate at which `forward()` is called. There is no default; omitting it is a `TypeError`

**Note**

The `tool_frame` must be a frame name as it appears in the Pinocchio model (parsed from the URDF), which may differ from Isaac Sim prim path names. Use `robot.model.frames[i].name` to list available frames.

## Creating RobotState Objects

The controller requires `RobotState` objects for the estimated state (current robot state) and setpoint state (target end-effector pose). For details on `RobotState` creation, see the [Motion Generation API documentation](Robot_Simulation.md).

`robot_spec.joint_state(...)` uses the spec’s joint order. `as_robot_state=True` wraps the joint data for the controller.

**Estimated State** (current robot configuration):

```python
        estimated_state = robot_spec.joint_state(
            positions=articulation.get_dof_positions(),
            as_robot_state=True,
        )
```

`robot_spec.spatial_state(...)` uses one shared name list for position and orientation. The cube specifies the `panda_hand` pose directly.

**Setpoint State** (target end-effector pose):

```python
        target_positions, target_orientations = target_cube.get_world_poses()
        setpoint_state = robot_spec.spatial_state(
            positions=target_positions,
            orientations=target_orientations,
            as_robot_state=True,
        )
```

## Resetting the Controller

Before the controller can be used, it must be reset once with the estimated state. The `reset()` method:

- Creates the internal PINK `Configuration` from the current joint positions
- Initializes the `FrameTask` target to the current end-effector pose
- Initializes the `PostureTask` target to the current joint configuration

The `forward()` method returns `None` before `reset()` is called successfully.

```python
    if not controller.reset(estimated_state=estimated_state, t=0.0):
        raise RuntimeError("Controller reset failed. Check the measured joint state.")
```

## Running the Controller

In each physics step, follow the same pattern as any `BaseController`:

1. Get the current robot state (estimated state)
2. Create a setpoint state with the target end-effector pose
3. Call `forward()`
4. Apply the resulting desired state to the robot

```python
    sim_time = 0.0
    for _ in range(10):
        simulation_app.update()
        # <start-estimated-snippet>
        estimated_state = robot_spec.joint_state(
            positions=articulation.get_dof_positions(),
            as_robot_state=True,
        )
        # <end-estimated-snippet>
        # <start-setpoint-snippet>
        target_positions, target_orientations = target_cube.get_world_poses()
        setpoint_state = robot_spec.spatial_state(
            positions=target_positions,
            orientations=target_orientations,
            as_robot_state=True,
        )
        # <end-setpoint-snippet>

        # Solve IK using the measured state at every step.
        desired_state = controller.forward(estimated_state=estimated_state, setpoint_state=setpoint_state, t=sim_time)
        if desired_state is not None and desired_state.joints.positions is not None:
            articulation.set_dof_position_targets(
                positions=desired_state.joints.positions,
                dof_indices=desired_state.joints.position_indices,
            )
        sim_time += 1.0 / 60.0
```

If the setpoint state is `None`, the controller continues to track the prior target.

## Choosing a QP Solver

PINK supports multiple QP solver backends through the `qpsolvers` package. The `solver` parameter selects which one to use:

- `"osqp"` (default) - Sparse, fast for small-to-large problems
- `"clarabel"` - Interior-point method, robust for ill-conditioned problems

```python
    controller = PinkIKController(
        pink_robot=pink_robot,
        robot_spec=robot_spec,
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
- [PINK documentation](https://pink-kinematics.github.io/pink/) - Full task, limit, and barrier API reference

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: pink/tutorial_multi_task | Multi-Task Tutorial -->

# Multi-Task Tutorial

Tutorial

This tutorial demonstrates how to combine multiple weighted PINK tasks for more complex IK behaviors. You’ll learn how task weights control the trade-off between competing objectives and how to add safety barriers.

By the end of this tutorial, you’ll understand:

- How to combine `FrameTask`, `PostureTask`, and `DampingTask`
- How task cost weights affect the IK solution
- How to add extra tasks and barriers to `PinkIKController`
- How to use `SelfCollisionBarrier` for collision avoidance

**Prerequisites**

- Review the [Robot Configuration tutorial](Robot_Simulation.md) to understand robot loading.
- Review the [IK Controller tutorial](Robot_Simulation.md) to understand the basic controller workflow.

To follow along with the tutorial, run your Isaac Sim instance on Linux x86_64. Open **Window > Browsers > Robotics Examples**, then select **Motion Generation > PINK > Multi-Task**. The **Multi-Task** example provides an interactive demonstration with runtime cost-weight adjustment.

## Task Composition

PINK solves a single QP that combines all tasks into a weighted least-squares objective:

\[\min_{v} \sum_{\text{task } e} \| J_e(q) \, v + \alpha \, e(q) \|^2_{W_e}\]

where \(v\) is the joint velocity, \(J_e\) is the task Jacobian, \(e(q)\) is the task error, \(\alpha\) is the gain, and \(W_e = \text{diag}(\text{cost})\) is the weight matrix. Higher cost means the solver tries harder to satisfy that task.

The key insight is that tasks **compete** when they cannot all be satisfied simultaneously. Cost weights determine which tasks take priority.

## Using Multiple Tasks with PinkIKController

The `PinkIKController` manages a `FrameTask` and optional `PostureTask` internally. To add more tasks, pass them via the `extra_tasks` parameter. Share one `RobotSpec` with the state helpers shown in the IK Controller tutorial. This configuration-only example uses the model’s joint names; when driving an Isaac Sim articulation, use `articulation.dof_names` for its full joint order:

```python
    import pink.tasks
    from isaacsim.robot_motion.pink import PinkIKController, load_pink_supported_robot

    pink_robot = load_pink_supported_robot("franka")
    robot_spec = mg.RobotSpec(joint_space=pink_robot.controlled_joint_names, site_space=["panda_hand"])

    # Create a DampingTask to minimize joint velocities
    damping_task = pink.tasks.DampingTask(cost=1e-4)

    controller = PinkIKController(
        pink_robot=pink_robot,
        robot_spec=robot_spec,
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
        pink_robot=pink_robot,
        robot_spec=robot_spec,
        tool_frame="panda_hand",
        position_cost=10.0,
        orientation_cost=0.0,
        posture_cost=1e-3,
        dt=1.0 / 60.0,
    )

    # Smooth motion with loose tracking
    damping_task = pink.tasks.DampingTask(cost=1e-2)
    controller = PinkIKController(
        pink_robot=pink_robot,
        robot_spec=robot_spec,
        tool_frame="panda_hand",
        position_cost=0.5,
        orientation_cost=0.5,
        posture_cost=1e-2,
        extra_tasks=[damping_task],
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

Load your robot with collision geometry enabled, then pass the barrier to a controller using the same `robot_spec` as its state helpers:

```python
def create_collision_controller(urdf_path: str, srdf_path: str, robot_spec: mg.RobotSpec) -> PinkIKController:
    """Create a controller for a robot with collision geometry and an SRDF."""
    pink_robot = load_pink_robot(
        urdf_path=urdf_path,
        srdf_path=srdf_path,
        build_collision_model=True,
    )
    from pink.barriers import SelfCollisionBarrier

    barrier = SelfCollisionBarrier(
        n_collision_pairs=min(10, len(pink_robot.collision_model.collisionPairs)),
        d_min=0.02,  # minimum allowed distance (meters)
        safe_displacement_gain=1.0,
    )

    return PinkIKController(
        pink_robot=pink_robot,
        robot_spec=robot_spec,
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

Refer to the [PINK documentation](https://pink-kinematics.github.io/pink/) for full API details on each task type.

## Updating Extra Task Targets with pre_step_callback

The controller automatically updates targets for its managed `FrameTask` (from `setpoint_state.sites`) and `PostureTask` (from `setpoint_state.joints`). Extra tasks are **not** auto-updated, tasks like `DampingTask` or `JointCouplingTask` that have fixed or no targets work as-is, but tasks that need per-step target updates require the `pre_step_callback` parameter.

Some tasks may need per-step updates because their targets change over time:

- `ComTask` – if the desired center-of-mass follows a trajectory, the target must be set each step
- `RelativeFrameTask` – to maintain the current relative pose between two frames as the robot moves, the target must be refreshed from the live configuration each step
- `LowAccelerationTask` – requires `set_last_integration(v_prev, dt)` each step to know the previous velocity

The callback is invoked during each `forward()` call, after the configuration is updated from the estimated state but before `solve_ik` runs. It receives the current PINK `Configuration` and the `setpoint_state`. This example uses Franka frame names; replace the frames and center-of-mass target for your robot:

```python
    from pink.tasks import ComTask, RelativeFrameTask

    relative_task = RelativeFrameTask(
        "panda_hand",
        "panda_link0",
        position_cost=1.0,
        orientation_cost=0.5,
    )
    com_task = ComTask(cost=0.1)
    desired_com_position = np.array([0.0, 0.0, 0.3])

    def update_targets(configuration, setpoint_state) -> None:
        relative_task.set_target_from_configuration(configuration)
        com_task.set_target(desired_com_position)

    controller = PinkIKController(
        pink_robot=pink_robot,
        robot_spec=robot_spec,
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
- [PINK documentation](https://pink-kinematics.github.io/pink/) - Full API reference for tasks, limits, and barriers

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_motion_experimental/leapp_policy_deployment | LEAPP policy deployment -->

# [LEAPP](https://nvidia-isaac.github.io/leapp/) policy deployment

Tutorial

`LeappController` deploys externally trained policies in Isaac Sim using [LEAPP](https://nvidia-isaac.github.io/leapp/) exports.

A [LEAPP](https://nvidia-isaac.github.io/leapp/) export includes:

- **The policy’s computational graph**, saved as one or more model files. This can include supported preprocessing, model inference, and action processing.

- **A YAML description of the pipeline**, including connections between models and the names, shapes, and data types of their input and output tensors.

- **Tensor semantic annotations**, when supplied during export. A tensor may carry, for example:
  - Joint positions.
  - A reference frame’s twist (linear and angular velocity).
  - A named signal containing a camera image.

  Shape and data type alone do not tell you which of these quantities a tensor carries; its semantic annotations provide that meaning. They can also identify which joints or frames the values belong to and whether an input is a measured value or a setpoint.

`LeappController` uses these [tensor semantics](https://nvidia-isaac.github.io/leapp/semantics/usage.html) to read the policy’s inputs from `RobotState` and write its outputs into a returned `RobotState`.

In this tutorial, you will learn:

- [Light introduction to LEAPP](Robot_Simulation.md): annotate a simplified policy and understand its exported YAML.
- [LeappController](Robot_Simulation.md): create a minimal `RobotSpec`, load an exported policy, and provide a target state.
- [Running an example](Robot_Simulation.md): run the exported policy in a simple scene and apply its joint efforts to a robot.

Run the example from your Isaac Sim installation directory.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.leapp_deploy/leapp_joint_effort.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.leapp_deploy\leapp_joint_effort.py
```

The example opens Isaac Sim with a blue cube on a horizontal slider. Move `/World/Target` along X between -1 m and 1 m; the slider follows the red target. The example runs until you close the window.

All Python snippets in this tutorial come directly from that standalone script. Open it to follow the scene setup, export, and read/compute/act loop.

## Light introduction to [LEAPP](https://nvidia-isaac.github.io/leapp/)

**Note**

**This section is for learning only.** It uses a heavily simplified, hand-written policy to explain [LEAPP](https://nvidia-isaac.github.io/leapp/) annotations and the exported YAML. It is not a trained network or a guide to training a policy. To deploy an existing [LEAPP](https://nvidia-isaac.github.io/leapp/) export, you can go directly to [LeappController](Robot_Simulation.md).

[LEAPP](https://nvidia-isaac.github.io/leapp/) (Lightweight Export Annotations for Policy Pipelines) exports a policy’s computation, including supported preprocessing and action processing. The export contains model artifacts and a YAML file describing how to run them.

### Start with a policy without annotations

Our entire demonstration policy is this calculation:

```python
effort = 8.0 * (target - measured)
```

`measured` is the current joint position; `target` is the desired position. The policy produces an effort proportional to their difference. A full trained policy would typically contain a neural network and additional processing; this one-line policy keeps the export process easy to follow.

### Add [LEAPP](https://nvidia-isaac.github.io/leapp/) annotations

The export has four steps. These excerpts come from the runnable example; `directory` is the folder where it saves the export.

**1. Start recording.**

`leapp.start` begins recording the computation.

```python
import leapp
import torch

# Avoid the TorchScript NVRTC architecture error on DGX Spark (GB10).
is_dgx_spark = torch.cuda.is_available() and "GB10" in torch.cuda.get_device_name()
export_backend = "onnx-dynamo" if is_dgx_spark else "jit-trace"
leapp.start("joint_effort", save_path=str(directory))
```

**2. Mark the inputs and explain what they mean.**

We supply two different values: **where the slider is now** and **where we want it to go**. For export, the example tries measured positions of 0.0 m and 0.25 m (`measured_position_m`), with a target of 0.5 m in both cases.

Both position tensors have shape `[1, 1]`. The `axes` list describes those two dimensions in the same order:

- `SYSTEM` describes the first dimension: which robot the values belong to. Its size is 1 because this example has one robot.
- `ELEMENT` describes the second dimension: which joint each value belongs to. Its size is 1 because there is one joint. `["slider"]` gives that joint’s name.

Here, the elements are joints; for a spatial tensor, they would be named frames.

Both inputs use `joint_position`, but **only the target sets ``is_setpoint=True``**. This tells `LeappController` to read the target from `setpoint_state`, while the measured position comes from `estimated_state`.

```python
# Sample values: where the slider is, and where we want it to go.
measured_sample = torch.tensor([[measured_position_m]])
target_sample = torch.tensor([[0.5]])  # Target position: 0.5 m.

# Describe the two dimensions of each [1, 1] position tensor, in order.
axes = [
    # First dimension: which robot the values belong to (one robot here).
    leapp.Axis(leapp.AxisKind.SYSTEM),
    # Second dimension: which joint each value belongs to (only "slider" here).
    leapp.Axis(leapp.AxisKind.ELEMENT, ["slider"]),
]

# A measured joint position (is_setpoint defaults to False).
measured_input = leapp.joint_position("measured_position", measured_sample, axes=axes)

# A requested joint position: mark it explicitly as a setpoint.
target_input = leapp.joint_position(
    "target_position",
    target_sample,
    axes=axes,
    is_setpoint=True,
)

# Register both inputs and use the returned tensors in the policy.
measured, target = leapp.annotate.input_tensors("policy", [measured_input, target_input])
```

`input_tensors` registers the two annotated inputs and returns the tensors used in the calculation. The numbers above are sample inputs for [LEAPP](https://nvidia-isaac.github.io/leapp/) to record and check the export; they do not train the policy or fix its inputs permanently. At runtime, the controller supplies the current measured and target values on each call.

**3. Run the calculation and mark the output.**

The policy calculation stays the same. `joint_effort` labels its result as joint efforts. `output_tensors` marks the output boundary and uses `export_backend`: ONNX (`onnx-dynamo`) on DGX Spark when PyTorch detects GB10, or TorchScript (`jit-trace`) otherwise.

```python
effort = 8.0 * (target - measured)
leapp.annotate.output_tensors(
    "policy", [leapp.joint_effort("effort", effort, axes=axes)], export_with=export_backend
)
```

**4. Finish recording and save the export.**

The example calls `leapp.stop()` in a `finally` block so recording always ends, even if the calculation fails. It then writes and validates the bundle:

```python
# Write the model and YAML, and check the export against the recorded samples.
leapp.compile_graph(visualize=False, validate=True, strict=True)
```

### Read the exported YAML

These excerpts show the example’s generated YAML for TorchScript. On DGX Spark, the ONNX export uses `model_path: policy.onnx` instead of `policy.pt`. Checksums and export-machine information are omitted:

```yaml
models:
  policy:
    inputs:
    - name: measured_position
      dtype: float32
      shape: [1, 1]
      type: tensor
      kind: joint/position
      axes:
      - kind: system
      - kind: element
        names:
        - slider
    - name: target_position
      dtype: float32
      shape: [1, 1]
      type: tensor
      kind: joint/position
      axes:
      - kind: system
      - kind: element
        names:
        - slider
      is_setpoint: true
    outputs:
    - name: effort
      dtype: float32
      shape: [1, 1]
      type: tensor
      kind: joint/effort
      axes:
      - kind: system
      - kind: element
        names:
        - slider
    parameters:
      model_path: policy.pt
```

```yaml
pipeline:
  data_flow: {}
  feedback_flow: {}
  inputs:
    policy: [measured_position, target_position]
  outputs:
    policy: [effort]
```

Notice three things:

1. `measured_position` has kind `joint/position`. `target_position` has the same kind and `is_setpoint: true`. Both name the `slider` joint.
2. The YAML describes both inputs and the `joint/effort` output, including their shapes, data types, and axes. `pipeline` lists the policy’s external inputs and outputs.
3. `model_path` points to the exported policy artifact, relative to the YAML file.

`LeappController` uses the tensor semantics to handle these steps for you:

- **Prepare the inputs.** It reads the required values from the input `RobotState` objects and arranges them into the tensors the policy expects. In this example, measured positions come from `estimated_state.joints` and target positions come from `setpoint_state.joints`.
- **Run the policy graph.** It passes those tensors through the exported computation.
- **Build the output state.** It places the output values in the appropriate fields of a returned `RobotState`. Here, the output becomes joint efforts in `desired_state.joints.efforts`.

Your application then applies those efforts to the robot in Isaac Sim.

See the [official LEAPP documentation](https://nvidia-isaac.github.io/leapp/) to learn more about exporting policies.

## LeappController

Enable `isaacsim.robot_motion.leapp_deploy` and keep the YAML and its referenced artifacts together. The controller loads the export using a `RobotSpec` that defines the joint names, frame names, and signals available to the policy.

For this example, create the smallest required specification directly from the YAML, then construct the controller:

```python
from isaacsim.robot_motion.leapp_deploy import LeappController, create_minimal_robot_spec

spec = create_minimal_robot_spec(export_path)
controller = LeappController(export_path, robot_spec=spec)
```

`create_minimal_robot_spec` reads the external input and output descriptions. Here it creates a specification with one joint, `slider`. It does not read the scene or fill in measured values. If you already have a suitable `RobotSpec`, pass it to `LeappController` instead.

Use the same specification to construct the target state. Each step reads the movable target cube’s X position (initially 0.5 m):

```python
# Read the movable target's X position and use it as the joint setpoint.
target_positions, _ = target.get_world_poses()
target_position = target_positions.numpy()[0, 0]
setpoint_state = spec.joint_state(
    positions=wp.array([target_position], dtype=wp.float32, device="cpu"),
    as_robot_state=True,
)
```

`as_robot_state=True` wraps the joint values in a `RobotState`. Before running the policy, `controller.reset(t=0.0)` restores any feedback state saved in the export.

## Running an example

The standalone example creates a cube on a horizontal slider and commands it toward the red target marker. Move `/World/Target` along X to change the target while the example runs. The slider travels between -1 m and 1 m; Y and Z movement does not change its setpoint. Its policy uses only measured and target joint positions:

`effort = 8 × (target_position - measured_position)`

This is a deterministic demonstration policy, not a trained network. It makes the state mapping easy to inspect. The scene provides joint damping.

The script exports the simplified policy locally, loads it through `LeappController`, and runs it in the scene.

**Note**

On DGX Spark, if the CUDA execution provider is unavailable, the example logs `CUDA execution provider not available. Falling back to CPU.` once at Warning level. The policy runs on the CPU and the example continues. ONNX Runtime can also report a native Warning about a missing `/sys/class/drm/card0/device/vendor` file during device discovery; this does not prevent CPU inference.

To reuse artifacts generated by the standalone script, pass the exported YAML path to `--policy`.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot_motion.leapp_deploy/leapp_joint_effort.py --policy _build/leapp_joint_effort/joint_effort/joint_effort.yaml
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.robot_motion.leapp_deploy\leapp_joint_effort.py --policy _build\leapp_joint_effort\joint_effort\joint_effort.yaml
```

On each step, the example reads the slider’s measured position, creates the estimated state, runs the policy, and applies its returned effort. Here, `step / 120.0` is the elapsed simulation time in seconds:

```python
# Read the robot's measured joint position.
positions = robot.get_dof_positions(dof_indices=joint_indices).numpy()[0]

# Put the measured position into a RobotState for the policy.
estimated_state = spec.joint_state(
    positions=wp.array(positions, dtype=wp.float32, device="cpu"),
    as_robot_state=True,
)

# <start-setpoint>
# Read the movable target's X position and use it as the joint setpoint.
target_positions, _ = target.get_world_poses()
target_position = target_positions.numpy()[0, 0]
setpoint_state = spec.joint_state(
    positions=wp.array([target_position], dtype=wp.float32, device="cpu"),
    as_robot_state=True,
)
# <end-setpoint>

# Run the policy using the measured state and the target state.
desired_state = controller.forward(
    estimated_state=estimated_state,
    setpoint_state=setpoint_state,
    t=step / 120.0,
)

# Check that the policy returned joint commands.
if desired_state is None or desired_state.joints is None:
    raise RuntimeError("The policy did not return joint efforts")

# Apply the returned efforts to the matching robot joints.
robot.set_dof_efforts(
    desired_state.joints.efforts,
    dof_indices=robot.get_dof_indices(desired_state.joints.effort_names),
)
```

`forward` returns a new desired state; it does not move the robot itself. The example uses the returned joint names when applying efforts and checks each output against the demo’s equation. The standalone launcher prints the maximum error when its loop finishes.

**A [LEAPP](https://nvidia-isaac.github.io/leapp/) policy driving the blue slider toward the movable red target.**

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_motion_experimental/omnigraph/index | Controller deployment using OmniGraph -->

# Controller deployment using OmniGraph

Tool Reference

Use `isaacsim.robot_motion.nodes` to deploy Motion Generation controllers in OmniGraph. The graph declares the robot’s interface, constructs a controller from a factory, and supplies the states it needs. Save the graph as part of your USD stage to preserve its wiring and configuration. You can configure built-in factories in the editor. Custom factories require Python registration in each Isaac Sim session that runs the graph.

## Tutorials

Start from **Motion Generation Controller** in the **OmniGraph Controllers** section of **Tools > Robotics**. The preset wires the graph for the selected robot. Each tutorial shows how to choose the goal and feedback inputs and configure the controller factory. If the preset is unavailable, enable `isaacsim.robot_motion.nodes.ui` in **Window > Extensions**.

| Tutorial | What you build |
| --- | --- |
| [Velocity control using the differential controller](Robot_Simulation.md) | Command forward speed and yaw rate, convert them into wheel velocity targets, and drive, turn, reverse, and stop Jetbot. |
| [Position control for a robot arm](Robot_Simulation.md) | Move Franka FR3 to editable tool positions using differential IK, joint feedback, and physics drives. |
| [Register and deploy a custom controller](Robot_Simulation.md) | Register an existing controller or deploy a custom Ackermann wrapper that drives and steers ForkliftC through its rear wheels. |

See [Controller node reference](Robot_Simulation.md) for all node inputs, state-handle rules, and troubleshooting.

## Prerequisites

- For the menu preset, enable `isaacsim.robot_motion.nodes.ui`. It loads the nodes extension as a dependency. For graphs built from Python, enable `isaacsim.robot_motion.nodes`.
- Use a stage with a physics scene and configure the robot’s joint drives for the commanded quantities. Revolute positions use radians and prismatic positions use meters. The tutorial setup scripts configure PhysX scenes.

**Important**

The runtime accepts `isaacsim.robot_motion.experimental.motion_generation.BaseController`. Use an adapter that implements this interface for controllers based on the deprecated `isaacsim.core.api.controllers.BaseController`.

## How the graph works

1. The graph declares a shared `RobotSpec` and uses it to construct the controller. The spec defines the ordered joints, sites, and any custom signals.
2. Each tick, **Controller Runtime** calls the controller with the current simulation time and any connected measured or setpoint states. Each state can supply a subset of the quantities defined by the spec.
3. **Apply Joint State** submits the position and velocity targets and joint efforts returned by the controller. The drives, limits, and contacts determine how the robot moves through physics.

## Graph responsibilities

The table describes the nodes in the [arm position-control graph](Robot_Simulation.md) shown below.

| Responsibility | Graph nodes |
| --- | --- |
| Trigger graph execution. | **On Playback Tick** starts the execution chain on each playback tick. |
| Describe the robot. | **Create Robot Spec** declares the shared ordered joints and named sites. All controllers and states for one robot use an equal spec. |
| Construct a controller. | **Create Controller** selects a registered factory and passes its JSON constructor parameters. The constructed instance is cached while its configuration remains unchanged. |
| Supply input states. | **Compose Robot State from Spatial State** builds the tool goal shown above. **Read Robot State** supplies the measured joint state for differential IK. Use **Compose Robot State from Joint State** for joint setpoints and **Compose Robot State** for mixed data. |
| Execute the controller. | **Controller Runtime** manages initialization and calls `forward()` with the optional estimate, setpoint, and current simulation time. |
| Command the articulation. | **Apply Joint State** submits position/velocity drive targets and efforts. It moves the robot through physics. |
| Supply the shared clock. | **Isaac Read Simulation Time** connects the same simulation time to the state producers, runtime, and application node. |

## Combine controllers and command types

Set **Create Controller > Factory** to `combined` when several controllers should contribute to one desired state. For example, a single graph can apply arm positions, wheel velocities, and gripper efforts from three child controllers.

```text
Create Controller (factory = "combined")
   → Controller Runtime
       → Apply Joint State
```

One **Controller Runtime** calls the Motion Generation `CombinedController`. Its children receive the same input states and time, and each contributes its own entries to the result. Two children writing the same quantity for the same joint cause a conflict. Separate quantities, such as a position target and a feedforward effort, can coexist on one joint.

See [Combined-controller parameters](Robot_Simulation.md) for the JSON format and [Apply joint commands](Robot_Simulation.md) for drive settings.

---

<!-- page: robot_motion_experimental/omnigraph/tutorial_differential_drive | Velocity control using the differential controller -->

# Velocity control using the differential controller

Use the built-in differential-drive controller to turn Jetbot’s body velocity commands into velocity targets for its two driven wheels.

## Prerequisites

- Enable `isaacsim.robot_motion.nodes.ui` in **Window > Extensions** if the preset is missing.
- The setup script loads the multiphysics Jetbot USD from the configured asset root. To use a local copy or accessible asset URL, set `JETBOT_USD` in the script.

## Create the graph from the preset

With playback stopped, use a PhysX stage containing Jetbot or run the [setup script](Robot_Simulation.md) with `BUILD_GRAPH = False`.

1. Select Jetbot in the **Stage** panel. The setup script places it at `/World/Jetbot`.
2. Under **Tools > Robotics**, in **OmniGraph Controllers**, select **Motion Generation Controller**.
3. Confirm the selected **Robot Prim** and set **Goal Type** to **Spatial State**. Leave **Read Joint Feedback** off.
4. Select **Create Graph**. The preset wires the graph and fills **Joint Names** and **Robot Path**.

## Configure the controller and goal

Select the nodes below and edit their settings in the **Property** panel.

| Node | Settings |
| --- | --- |
| **Create Robot Spec** | Check that **Joint Names** includes `["left_wheel_joint", "right_wheel_joint"]` and set **Site Names** to `["control_point"]`. |
| **Create Controller** | Set **Factory** to `differential_drive` and enter the JSON below in **Parameters**. |
| **Compose Robot State from Spatial State** | Set **Names** to `["control_point"]`. |

Enter these **Parameters** on **Create Controller**.

```json
{
  "left_wheel_joint": "left_wheel_joint",
  "right_wheel_joint": "right_wheel_joint",
  "wheel_radius": 0.03,
  "wheel_base": 0.1125
}
```

## Add velocity controls

1. Drag two **Make Array** nodes into the **Action Graph**. Rename them **LinearVelocityTarget** and **AngularVelocityTarget** to tell them apart.
2. In the **Property** panel for each node, set **Array Type** to `double[3][]` and `arraySize` to `1`. Set the X, Y, and Z fields of `input0` to `(0.10, 0, 0)` on the linear node and `(0, 0, 0)` on the angular node.
3. Connect **Array** from the linear node to **Linear Velocities** and **Array** from the angular node to **Angular Velocities** on **Compose Robot State from Spatial State**.

## Drive the robot

Press **Play**. Select each **Make Array** node and edit `input0` in the **Property** panel. Use linear X for forward speed and angular Z for yaw rate.

| Motion | Linear `input0` (m/s) | Angular `input0` (rad/s) |
| --- | --- | --- |
| Drive forward. | `(0.10, 0, 0)` | `(0, 0, 0)` |
| Drive a left arc. | `(0.10, 0, 0)` | `(0, 0, 1.20)` |
| Turn left in place. | `(0, 0, 0)` | `(0, 0, 1.50)` |
| Reverse. | `(-0.08, 0, 0)` | `(0, 0, 0)` |
| Stop. | `(0, 0, 0)` | `(0, 0, 0)` |

## Generate the scene and graph from a script

**Warning**

Running the script replaces the current stage. Save your work first.

1. Download `the complete setup script`.
2. Run it in **Window > Script Editor**. The default creates the graph and starts playback. For the preset walkthrough, set `BUILD_GRAPH = False` before running it.
3. Open `/MotionGenerationGraph` in **Window > Graph Editors > Action Graph**.

**Complete setup script**

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Build a differential-drive velocity-control example in the Isaac Sim Script Editor."""

import asyncio
import json

import omni.kit.app

manager = omni.kit.app.get_app().get_extension_manager()
if not manager.set_extension_enabled_immediate("isaacsim.robot_motion.nodes", True):
    raise RuntimeError("Enable isaacsim.robot_motion.nodes before running this example.")

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.graph.core as og
import omni.usd
from isaacsim.core.rendering_manager import ViewportManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.nodes import create_controller_graph
from isaacsim.storage.native import get_assets_root_path_async
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, UsdUI

ROBOT_PATH = "/World/Jetbot"
JETBOT_ASSET_PATH = "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda"
# Set this to a local path or accessible URL to use another copy of Jetbot.
JETBOT_USD = None
# Set this to False to prepare the scene for the preset walkthrough.
BUILD_GRAPH = True

GEOMETRY = {
    "left_wheel_joint": "left_wheel_joint",
    "right_wheel_joint": "right_wheel_joint",
    "wheel_radius": 0.03,
    "wheel_base": 0.1125,
}


def create_velocity_graph() -> None:
    """Build the spatial-goal preset and configure Jetbot's differential drive."""
    graph = create_controller_graph(ROBOT_PATH, goal="spatial")
    path = str(graph.GetPath())
    goal_path = f"{path}/ComposeRobotStateFromSpatialState"
    og.Controller.attribute(f"{path}/CreateRobotSpec.inputs:siteNames").set(["control_point"])
    og.Controller.attribute(f"{path}/CreateController.inputs:factory").set("differential_drive")
    og.Controller.attribute(f"{path}/CreateController.inputs:parameters").set(json.dumps(GEOMETRY))
    og.Controller.attribute(f"{goal_path}.inputs:names").set(["control_point"])
    keys = og.Controller.Keys
    og.Controller.edit(
        path,
        {
            keys.CREATE_NODES: [
                ("LinearVelocityTarget", "omni.graph.nodes.ConstructArray"),
                ("AngularVelocityTarget", "omni.graph.nodes.ConstructArray"),
            ],
            keys.SET_VALUES: [
                ("LinearVelocityTarget.inputs:arrayType", "double[3][]"),
                ("LinearVelocityTarget.inputs:input0", (0.10, 0.0, 0.0)),
                ("AngularVelocityTarget.inputs:arrayType", "double[3][]"),
                ("AngularVelocityTarget.inputs:input0", (0.0, 0.0, 0.0)),
            ],
        },
    )
    og.Controller.connect(f"{path}/LinearVelocityTarget.outputs:array", f"{goal_path}.inputs:linearVelocities")
    og.Controller.connect(f"{path}/AngularVelocityTarget.outputs:array", f"{goal_path}.inputs:angularVelocities")
    for name, y in (("LinearVelocityTarget", -325), ("AngularVelocityTarget", -495)):
        UsdUI.NodeGraphNodeAPI.Apply(graph.GetChild(name)).CreatePosAttr().Set(Gf.Vec2f(720, y))


async def create_velocity_control_example() -> None:
    """Load Jetbot and optionally build the graph and start playback."""
    usd_path = JETBOT_USD
    if usd_path is None:
        assets_root = await get_assets_root_path_async()
        usd_path = assets_root + JETBOT_ASSET_PATH
    app_utils.stop()
    await omni.kit.app.get_app().next_update_async()
    await omni.usd.get_context().new_stage_async()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    if not SimulationManager.switch_physics_engine("physx"):
        raise RuntimeError("This example requires PhysX.")
    stage_utils.add_reference_to_stage(usd_path, ROBOT_PATH)
    floor = UsdGeom.Cube.Define(stage, "/World/Floor")
    floor.CreateSizeAttr().Set(1.0)
    UsdGeom.Xformable(floor).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    UsdGeom.Xformable(floor).AddScaleOp().Set(Gf.Vec3f(20, 20, 0.1))
    floor.CreateDisplayColorAttr().Set([Gf.Vec3f(0.25, 0.28, 0.3)])
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    # Visual reference lines spaced 0.10 m apart make body motion easy to see.
    for index in range(-4, 8):
        marker = UsdGeom.Cube.Define(stage, f"/World/DistanceMarker_{index + 4}")
        marker.CreateSizeAttr().Set(1.0)
        UsdGeom.Xformable(marker).AddTranslateOp().Set(Gf.Vec3d(index * 0.10, 0, 0.001))
        UsdGeom.Xformable(marker).AddScaleOp().Set(Gf.Vec3f(0.003, 2, 0.002))
        marker.CreateDisplayColorAttr().Set([Gf.Vec3f(0.16, 0.19, 0.21)])
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr().Set(1000)
    sun = UsdLux.DistantLight.Define(stage, "/World/Key")
    sun.CreateIntensityAttr().Set(1200)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35, 20, 25))
    if BUILD_GRAPH:
        create_velocity_graph()
    SimulationManager.setup_simulation(dt=1.0 / 60.0)
    camera = UsdGeom.Camera.Define(stage, "/World/DemoCamera")
    camera.CreateFocalLengthAttr().Set(32)
    ViewportManager.set_camera_view(camera, eye=[0.72, -0.76, 0.66], target=[0.2, 0.09, 0.12])
    viewport = ViewportManager.get_viewport_api()
    if viewport is not None:
        ViewportManager.set_camera(camera, render_product_or_viewport=viewport)
    if BUILD_GRAPH:
        app_utils.play()


if __name__ == "__main__":
    velocity_example_task = asyncio.ensure_future(create_velocity_control_example())
```

## What’s next

Stop playback and choose **File > Save As** to save the stage as a USD file. The file preserves the Action Graph and its velocity settings.

- Try rear-wheel drive and steering on ForkliftC. See [Register and deploy a custom controller](Robot_Simulation.md).
- Add joint feedback and follow a tool position target. See [Position control for a robot arm](Robot_Simulation.md).

---

<!-- page: robot_motion_experimental/omnigraph/tutorial_joint_position | Position control for a robot arm -->

# Position control for a robot arm

Move the Franka FR3 tool to world-space targets using `DifferentialIKController`.

## Prerequisites

- Be familiar with how `DifferentialIKController` uses joint feedback to track a tool target. See the [Differential IK tutorial](Robot_Simulation.md).
- Enable `isaacsim.robot_motion.nodes.ui` in **Window > Extensions** if the preset is missing.
- The setup script loads the multiphysics Franka FR3 USD from the configured asset root. To use a local copy or accessible asset URL, set `FR3_USD` in the script.

## Create the graph from the preset

With playback stopped, run the [setup script](Robot_Simulation.md) with `BUILD_GRAPH = False`. If you use an existing PhysX stage, place the FR3 at `/World/Franka` with its tool frame at `/World/Franka/fr3_hand_tcp`. The factory uses these paths.

1. Select `/World/Franka` in the **Stage** panel.
2. Under **Tools > Robotics**, in **OmniGraph Controllers**, select **Motion Generation Controller**.
3. Confirm the selected **Robot Prim** and set **Goal Type** to **Spatial State**. Turn on **Read Joint Feedback**.
4. Select **Create Graph**. The preset wires the graph and fills **Joint Names** and **Robot Path**.

## Configure the controller and goal

Select the nodes below and edit their settings in the **Property** panel.

| Node | Configuration |
| --- | --- |
| **Create Robot Spec** | Set **Site Names** to `["fr3_hand_tcp"]`. |
| **Create Controller** | Set **Factory** to `tutorial_differential_ik` and **Parameters** to `{"bandwidth": 4.0, "damping": 0.05}`. |
| **Compose Robot State from Spatial State** | Set **Names** to `["fr3_hand_tcp"]`. Leave **Orientations** empty. |
| **Read Robot State** | Leave the optional site mappings empty to read joint feedback. |

## Add a tool position control

1. Drag a **Make Array** node into the **Action Graph** and name it **ToolPositionTarget**.
2. In the **Property** panel, set **Array Type** to `double[3][]` and `arraySize` to `1`. Set the X, Y, and Z fields of `input0` to `(0.50, 0.0, 0.52)`.
3. Connect **Array** to **Positions** on **Compose Robot State from Spatial State**.

## Register the controller

The setup script registers `tutorial_differential_ik`. For a saved stage, run the block below in **Window > Script Editor** before playback. The factory uses FR3’s `fr3_hand_tcp` frame and controls its seven arm joints.

**Register the differential IK factory**

```python
import omni.kit.app

manager = omni.kit.app.get_app().get_extension_manager()
for extension in ("isaacsim.robot_motion.nodes", "omni.graph.action"):
    if not manager.set_extension_enabled_immediate(extension, True):
        raise RuntimeError(f"Enable the {extension} extension before running this example.")

import isaacsim.robot_motion.experimental.motion_generation as mg
import omni.usd
import warp as wp
from isaacsim.robot_motion.controllers import DifferentialIKController
from isaacsim.robot_motion.nodes import register_controller_factory, unregister_controller_factory

ARM_PATH = "/World/Franka"
TOOL_SITE = "fr3_hand_tcp"
TOOL_PATH = f"{ARM_PATH}/{TOOL_SITE}"
JOINT_NAMES = [f"fr3_joint{index}" for index in range(1, 8)]


# <factory-start>
def create_differential_ik(*, robot_spec: mg.RobotSpec, bandwidth: float, damping: float) -> DifferentialIKController:
    """Import Franka FR3 and build a controller for its tool position.

    Args:
        robot_spec: Interface containing the arm joints and tool site.
        bandwidth: Gain that converts position error to a tool velocity.
        damping: Damped least squares regularization.

    Returns:
        A differential IK controller for the current stage's tutorial arm.
    """
    return DifferentialIKController.from_usd_stage(
        stage=omni.usd.get_context().get_stage(),
        prim_path=ARM_PATH,
        tool_prim_path=TOOL_PATH,
        robot_spec=robot_spec,
        controlled_joint_names=JOINT_NAMES,
        bandwidth=bandwidth,
        damping=damping,
        axis_weight=wp.spatial_vector(1, 1, 1, 0, 0, 0),
        use_internal_integration=False,
        device="cpu",
    )


unregister_controller_factory("tutorial_differential_ik")
register_controller_factory("tutorial_differential_ik", create_differential_ik)
```

## Change the target and observe the motion

Press **Play**. Select **ToolPositionTarget** and edit `input0` in the **Property** panel. Try `(0.50, 0.0, 0.52)` (green), `(0.42, -0.20, 0.57)` (orange), and `(0.50, 0.18, 0.43)` (blue). These are world positions in meters. The controller leaves tool orientation unconstrained.

## Generate the scene and graph from a script

**Warning**

Running the script replaces the current stage. Save your work first.

1. Download `the complete setup script`.
2. Run it in **Window > Script Editor**. The default creates the graph and starts playback. For the preset walkthrough, set `BUILD_GRAPH = False` before running it.
3. Open `/MotionGenerationGraph` in **Window > Graph Editors > Action Graph**.

**Complete setup script**

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Track tool position targets with Franka FR3 in the Isaac Sim Script Editor."""

from __future__ import annotations

import asyncio
import json
import math

# <registration-start>
import omni.kit.app

manager = omni.kit.app.get_app().get_extension_manager()
for extension in ("isaacsim.robot_motion.nodes", "omni.graph.action"):
    if not manager.set_extension_enabled_immediate(extension, True):
        raise RuntimeError(f"Enable the {extension} extension before running this example.")

import isaacsim.robot_motion.experimental.motion_generation as mg
import omni.usd
import warp as wp
from isaacsim.robot_motion.controllers import DifferentialIKController
from isaacsim.robot_motion.nodes import register_controller_factory, unregister_controller_factory

ARM_PATH = "/World/Franka"
TOOL_SITE = "fr3_hand_tcp"
TOOL_PATH = f"{ARM_PATH}/{TOOL_SITE}"
JOINT_NAMES = [f"fr3_joint{index}" for index in range(1, 8)]


# <factory-start>
def create_differential_ik(*, robot_spec: mg.RobotSpec, bandwidth: float, damping: float) -> DifferentialIKController:
    """Import Franka FR3 and build a controller for its tool position.

    Args:
        robot_spec: Interface containing the arm joints and tool site.
        bandwidth: Gain that converts position error to a tool velocity.
        damping: Damped least squares regularization.

    Returns:
        A differential IK controller for the current stage's tutorial arm.
    """
    return DifferentialIKController.from_usd_stage(
        stage=omni.usd.get_context().get_stage(),
        prim_path=ARM_PATH,
        tool_prim_path=TOOL_PATH,
        robot_spec=robot_spec,
        controlled_joint_names=JOINT_NAMES,
        bandwidth=bandwidth,
        damping=damping,
        axis_weight=wp.spatial_vector(1, 1, 1, 0, 0, 0),
        use_internal_integration=False,
        device="cpu",
    )


unregister_controller_factory("tutorial_differential_ik")
register_controller_factory("tutorial_differential_ik", create_differential_ik)
# <factory-end>

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.graph.core as og
from isaacsim.core.rendering_manager import ViewportManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.nodes import create_controller_graph
from isaacsim.storage.native import get_assets_root_path_async
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics, UsdUI

FR3_ASSET_PATH = "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaFR3/fr3/fr3.usda"
# Set this to a local path or accessible URL to use another copy of Franka FR3.
FR3_USD = None
# Set this to False to prepare the scene for the preset walkthrough.
BUILD_GRAPH = True
START_POSE = (0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.7)
TARGETS = [(0.50, 0.0, 0.52), (0.42, -0.20, 0.57), (0.50, 0.18, 0.43)]
TARGET_COLORS = [(0.32, 0.88, 0.45), (0.90, 0.50, 0.14), (0.23, 0.61, 0.93)]


def set_initial_pose(arm: Usd.Prim) -> None:
    """Start the FR3 in a bent pose and set matching drive targets."""
    positions = dict(zip(JOINT_NAMES, START_POSE))
    for prim in Usd.PrimRange(arm):
        name = prim.GetName()
        if name in positions and prim.IsA(UsdPhysics.RevoluteJoint):
            position = math.degrees(positions[name])
            PhysxSchema.JointStateAPI(prim, "angular").CreatePositionAttr().Set(position)
            UsdPhysics.DriveAPI(prim, "angular").CreateTargetPositionAttr().Set(position)


def create_position_graph() -> None:
    """Build the spatial-goal preset with measured arm joint feedback."""
    graph = create_controller_graph(ARM_PATH, goal="spatial", read_feedback=True)
    path = str(graph.GetPath())
    goal_path = f"{path}/ComposeRobotStateFromSpatialState"
    og.Controller.attribute(f"{path}/CreateRobotSpec.inputs:siteNames").set([TOOL_SITE])
    og.Controller.attribute(f"{path}/CreateController.inputs:factory").set("tutorial_differential_ik")
    og.Controller.attribute(f"{path}/CreateController.inputs:parameters").set(
        json.dumps({"bandwidth": 4.0, "damping": 0.05})
    )
    og.Controller.attribute(f"{goal_path}.inputs:names").set([TOOL_SITE])
    keys = og.Controller.Keys
    og.Controller.edit(
        path,
        {
            keys.CREATE_NODES: [("ToolPositionTarget", "omni.graph.nodes.ConstructArray")],
            keys.SET_VALUES: [
                ("ToolPositionTarget.inputs:arrayType", "double[3][]"),
                ("ToolPositionTarget.inputs:input0", TARGETS[0]),
            ],
        },
    )
    og.Controller.connect(f"{path}/ToolPositionTarget.outputs:array", f"{goal_path}.inputs:positions")
    UsdUI.NodeGraphNodeAPI.Apply(graph.GetChild("ToolPositionTarget")).CreatePosAttr().Set(Gf.Vec2f(720, -325))


async def create_position_control_example() -> None:
    """Load Franka FR3 and optionally build the graph and start playback."""
    usd_path = FR3_USD
    if usd_path is None:
        assets_root = await get_assets_root_path_async()
        usd_path = assets_root + FR3_ASSET_PATH
    app_utils.stop()
    await app_utils.update_app_async(steps=2)
    await omni.usd.get_context().new_stage_async()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    if not SimulationManager.switch_physics_engine("physx"):
        raise RuntimeError("This example requires PhysX.")
    arm = stage_utils.add_reference_to_stage(usd_path, ARM_PATH)
    set_initial_pose(arm)
    for index, ((x, y, z), color) in enumerate(zip(TARGETS, TARGET_COLORS), start=1):
        marker = UsdGeom.Sphere.Define(stage, f"/World/Target{index}")
        marker.CreateRadiusAttr().Set(0.014)
        marker.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        marker.CreateDisplayColorAttr().Set([Gf.Vec3f(*color)])
    floor = UsdGeom.Cube.Define(stage, "/World/Floor")
    floor.CreateSizeAttr().Set(1)
    UsdGeom.Xformable(floor).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.03))
    UsdGeom.Xformable(floor).AddScaleOp().Set(Gf.Vec3f(2, 2, 0.05))
    floor.CreateDisplayColorAttr().Set([Gf.Vec3f(0.2, 0.23, 0.27)])
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr().Set(400)
    sun = UsdLux.DistantLight.Define(stage, "/World/Key")
    sun.CreateIntensityAttr().Set(1200)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35, 20, 25))
    if BUILD_GRAPH:
        create_position_graph()
    SimulationManager.setup_simulation(dt=1.0 / 60.0)
    camera = UsdGeom.Camera.Define(stage, "/World/DemoCamera")
    camera.CreateFocalLengthAttr().Set(32)
    ViewportManager.set_camera_view(camera, eye=[1.35, -1.4, 1.18], target=[0.28, 0, 0.47])
    viewport = ViewportManager.get_viewport_api()
    if viewport is not None:
        ViewportManager.set_camera(camera, render_product_or_viewport=viewport)
    if BUILD_GRAPH:
        app_utils.play()


if __name__ == "__main__":
    position_example_task = asyncio.ensure_future(create_position_control_example())
```

## What’s next

Stop playback and choose **File > Save As** to save the stage as a USD file. The file preserves the Action Graph and its tool target. When you reopen it in a new Isaac Sim session, [register the differential IK factory again](Robot_Simulation.md) before pressing **Play**.

- Use the same preset to drive Jetbot with a built-in controller. See [Velocity control using the differential controller](Robot_Simulation.md).
- Register a controller that adapts an existing controller’s output. See [Register and deploy a custom controller](Robot_Simulation.md).

---

<!-- page: robot_motion_experimental/omnigraph/tutorial_custom_controller | Register and deploy a custom controller -->

# Register and deploy a custom controller

Drive and steer ForkliftC with a wrapper around `AckermannController`. The wrapper shows how to filter joint commands and register the resulting controller. It commands the rear axle while the front wheels roll freely.

## Prerequisites

- Be familiar with how `AckermannController` uses control-point velocity to command a rear-steered vehicle. See the [Ackermann tutorial](Robot_Simulation.md).
- Enable `isaacsim.robot_motion.nodes.ui` in **Window > Extensions** if the preset is missing.
- The setup script loads the multiphysics ForkliftC USD from the configured Isaac Sim asset root at `Isaac/Robots_Multiphysics/IsaacSim/ForkliftC/forklift_c/forklift_c.usda`. If you have a local copy of ForkliftC, set `FORKLIFT_USD` in the script to its path.

## Create the graph from the preset

With playback stopped, use a PhysX stage containing ForkliftC or run the [setup script](Robot_Simulation.md) with `BUILD_GRAPH = False`.

1. Select ForkliftC in the **Stage** panel. The setup script places it at `/World/Forklift`.
2. Under **Tools > Robotics**, in **OmniGraph Controllers**, select **Motion Generation Controller**.
3. Confirm the selected **Robot Prim** and set **Goal Type** to **Spatial State**. Leave **Read Joint Feedback** off.
4. Select **Create Graph**. The preset wires the graph and fills **Joint Names** and **Robot Path**.

## Configure the controller and goal

Select the nodes below and edit their settings in the **Property** panel.

| Node | Configuration |
| --- | --- |
| **Create Robot Spec** | Set **Site Names** to `["control_point"]`. |
| **Create Controller** | Set **Factory** to `tutorial_rear_wheel_drive` and enter the JSON below in **Parameters**. |
| **Compose Robot State from Spatial State** | Set **Names** to `["control_point"]`. Connect **Linear Velocities** as shown below and leave the other quantities empty. |

Enter these **Parameters** on **Create Controller**.

```json
{
  "wheel_radius": 0.255,
  "wheel_base": 1.652,
  "track_width": 1.140,
  "front_wheel_radius": 0.325,
  "front_track_width": 1.044
}
```

All dimensions are in meters. `wheel_radius` and `track_width` describe the rear axle.

## Add a velocity control

1. Drag a **Make Array** node into the **Action Graph** and name it **ControlPointVelocityTarget**.
2. In the **Property** panel, set **Array Type** to `double[3][]` and `arraySize` to `1`. Set the X, Y, and Z fields of `input0` to `(1.0, 0, 0)`.
3. Connect **Array** to **Linear Velocities** on **Compose Robot State from Spatial State**.

## Register the controller

The setup script registers `tutorial_rear_wheel_drive`. For a saved stage, run the block below in **Window > Script Editor** before playback.

**Complete registration-only Script Editor block**

```python
import omni.kit.app

manager = omni.kit.app.get_app().get_extension_manager()
if not manager.set_extension_enabled_immediate("isaacsim.robot_motion.nodes", True):
    raise RuntimeError("Enable isaacsim.robot_motion.nodes before running this example.")

import isaacsim.robot_motion.experimental.motion_generation as mg
import warp as wp
from isaacsim.robot_motion.controllers import AckermannController
from isaacsim.robot_motion.nodes import register_controller_factory, unregister_controller_factory

STEERING_JOINTS = ["left_rotator_joint", "right_rotator_joint"]
FRONT_WHEELS = ["left_front_wheel_joint", "right_front_wheel_joint"]
REAR_WHEELS = ["left_back_wheel_joint", "right_back_wheel_joint"]


# <controller-start>
class RearWheelDriveController(mg.BaseController):
    """Reuse Ackermann geometry while commanding only ForkliftC's rear axle.

    Args:
        robot_spec: Shared interface containing the forklift joints and control_point site.
        wheel_radius: Rear wheel radius, in meters.
        wheel_base: Front-to-rear axle distance, in meters.
        track_width: Left-to-right rear wheel distance, in meters.
        front_wheel_radius: Front wheel radius, in meters.
        front_track_width: Left-to-right front wheel distance, in meters.
    """

    def __init__(
        self,
        *,
        robot_spec: mg.RobotSpec,
        wheel_radius: float,
        wheel_base: float,
        track_width: float,
        front_wheel_radius: float,
        front_track_width: float,
    ) -> None:
        self._ackermann = AckermannController(
            robot_spec=robot_spec,
            left_steerable_wheel_joint=REAR_WHEELS[0],
            right_steerable_wheel_joint=REAR_WHEELS[1],
            left_steering_joint=STEERING_JOINTS[0],
            right_steering_joint=STEERING_JOINTS[1],
            left_non_steerable_wheel_joint=FRONT_WHEELS[0],
            right_non_steerable_wheel_joint=FRONT_WHEELS[1],
            steerable_wheel_radius=wheel_radius,
            non_steerable_wheel_radius=front_wheel_radius,
            wheel_base=wheel_base,
            track_width=track_width,
            non_steerable_track_width=front_track_width,
            steerable_wheels_at_rear=True,
            max_linear_speed=1.5,
            max_turning_angle=0.6,
            device="cpu",
        )

    @property
    def robot_spec(self) -> mg.RobotSpec:
        """Return the interface shared with the wrapped controller."""
        return self._ackermann.robot_spec

    def reset(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> bool:
        """Reset the wrapped controller with the runtime's state and simulation time.

        Args:
            estimated_state: Optional measured robot state.
            setpoint_state: Desired control-point velocity.
            t: Current simulation time, in seconds.
            **kwargs: Additional controller arguments.

        Returns:
            Whether initialization succeeded.
        """
        return self._ackermann.reset(estimated_state=estimated_state, setpoint_state=setpoint_state, t=t, **kwargs)

    def forward(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> mg.RobotState | None:
        """Keep steering positions and rear-wheel velocities from the Ackermann output.

        Args:
            estimated_state: Optional measured robot state.
            setpoint_state: Desired control-point velocity in the vehicle body frame.
            t: Current simulation time, in seconds.
            **kwargs: Additional controller arguments.

        Returns:
            Sparse joint commands, or None if the wrapped controller cannot produce a state.
        """
        desired = self._ackermann.forward(estimated_state=estimated_state, setpoint_state=setpoint_state, t=t, **kwargs)
        if desired is None:
            return None
        joints = desired.joints
        # Select by name: the shared spec's ordering need not match the controller's output ordering.
        velocities = joints.velocities.numpy()
        rear_velocities = wp.array(
            [velocities[joints.velocity_names.index(name)] for name in REAR_WHEELS],
            dtype=wp.float32,
            device="cpu",
        )
        return self.robot_spec.joint_state(
            positions=(joints.position_names, joints.positions),
            velocities=(REAR_WHEELS, rear_velocities),
            as_robot_state=True,
        )


# <controller-end>
# Re-running this example replaces only its own registration. Stop and restart playback
# to discard any controller instance already cached by a Create Controller node.
unregister_controller_factory("tutorial_rear_wheel_drive")
register_controller_factory("tutorial_rear_wheel_drive", RearWheelDriveController)
```

You can also [register an existing controller](Robot_Simulation.md) directly. Use a wrapper like this one to customize which joints receive commands.

## Change the command and observe the vehicle

For an existing stage, remove the angular drives from `left_front_wheel_joint` and `right_front_wheel_joint`. The setup script does this for you.

Press **Play**. Select **ControlPointVelocityTarget** and edit `input0` in the **Property** panel. Use X for forward speed and Y for lateral speed at the [Ackermann control point](Robot_Simulation.md).

| Motion | `input0` (m/s, body frame) | Expected response |
| --- | --- | --- |
| Straight forward | `(1.0, 0.0, 0.0)` | Rear wheels point straight and drive forward. |
| Forward left turn | `(1.0, 0.45, 0.0)` | Rear wheels steer right and drive at different speeds. The forklift arcs left. |
| Reverse with steering | `(-0.8, -0.36, 0.0)` | Negative rear-wheel speeds with steering maintained. |
| Stop | `(0.0, 0.0, 0.0)` | Rear-wheel speed targets become zero. |

## Implement the custom behavior

The wrapper implements `BaseController` and delegates `reset()` to `AckermannController`. Its `forward()` keeps the rear steering positions and selects the rear wheel speeds by name. It returns both in one `RobotState`.

**RearWheelDriveController implementation**

```python
class RearWheelDriveController(mg.BaseController):
    """Reuse Ackermann geometry while commanding only ForkliftC's rear axle.

    Args:
        robot_spec: Shared interface containing the forklift joints and control_point site.
        wheel_radius: Rear wheel radius, in meters.
        wheel_base: Front-to-rear axle distance, in meters.
        track_width: Left-to-right rear wheel distance, in meters.
        front_wheel_radius: Front wheel radius, in meters.
        front_track_width: Left-to-right front wheel distance, in meters.
    """

    def __init__(
        self,
        *,
        robot_spec: mg.RobotSpec,
        wheel_radius: float,
        wheel_base: float,
        track_width: float,
        front_wheel_radius: float,
        front_track_width: float,
    ) -> None:
        self._ackermann = AckermannController(
            robot_spec=robot_spec,
            left_steerable_wheel_joint=REAR_WHEELS[0],
            right_steerable_wheel_joint=REAR_WHEELS[1],
            left_steering_joint=STEERING_JOINTS[0],
            right_steering_joint=STEERING_JOINTS[1],
            left_non_steerable_wheel_joint=FRONT_WHEELS[0],
            right_non_steerable_wheel_joint=FRONT_WHEELS[1],
            steerable_wheel_radius=wheel_radius,
            non_steerable_wheel_radius=front_wheel_radius,
            wheel_base=wheel_base,
            track_width=track_width,
            non_steerable_track_width=front_track_width,
            steerable_wheels_at_rear=True,
            max_linear_speed=1.5,
            max_turning_angle=0.6,
            device="cpu",
        )

    @property
    def robot_spec(self) -> mg.RobotSpec:
        """Return the interface shared with the wrapped controller."""
        return self._ackermann.robot_spec

    def reset(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> bool:
        """Reset the wrapped controller with the runtime's state and simulation time.

        Args:
            estimated_state: Optional measured robot state.
            setpoint_state: Desired control-point velocity.
            t: Current simulation time, in seconds.
            **kwargs: Additional controller arguments.

        Returns:
            Whether initialization succeeded.
        """
        return self._ackermann.reset(estimated_state=estimated_state, setpoint_state=setpoint_state, t=t, **kwargs)

    def forward(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> mg.RobotState | None:
        """Keep steering positions and rear-wheel velocities from the Ackermann output.

        Args:
            estimated_state: Optional measured robot state.
            setpoint_state: Desired control-point velocity in the vehicle body frame.
            t: Current simulation time, in seconds.
            **kwargs: Additional controller arguments.

        Returns:
            Sparse joint commands, or None if the wrapped controller cannot produce a state.
        """
        desired = self._ackermann.forward(estimated_state=estimated_state, setpoint_state=setpoint_state, t=t, **kwargs)
        if desired is None:
            return None
        joints = desired.joints
        # Select by name: the shared spec's ordering need not match the controller's output ordering.
        velocities = joints.velocities.numpy()
        rear_velocities = wp.array(
            [velocities[joints.velocity_names.index(name)] for name in REAR_WHEELS],
            dtype=wp.float32,
            device="cpu",
        )
        return self.robot_spec.joint_state(
            positions=(joints.position_names, joints.positions),
            velocities=(REAR_WHEELS, rear_velocities),
            as_robot_state=True,
        )
```

## Generate the scene and graph from a script

**Warning**

Running the script replaces the current stage. Save your work first.

1. Download `the complete setup script`.
2. Run it in **Window > Script Editor**. The default creates the graph and starts playback. For the preset walkthrough, set `BUILD_GRAPH = False` before running it.
3. Open `/MotionGenerationGraph` in **Window > Graph Editors > Action Graph**.

**Complete setup script**

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Drive and steer ForkliftC through its rear wheels from an Action Graph."""

from __future__ import annotations

# <registration-start>
import omni.kit.app

manager = omni.kit.app.get_app().get_extension_manager()
if not manager.set_extension_enabled_immediate("isaacsim.robot_motion.nodes", True):
    raise RuntimeError("Enable isaacsim.robot_motion.nodes before running this example.")

import isaacsim.robot_motion.experimental.motion_generation as mg
import warp as wp
from isaacsim.robot_motion.controllers import AckermannController
from isaacsim.robot_motion.nodes import register_controller_factory, unregister_controller_factory

STEERING_JOINTS = ["left_rotator_joint", "right_rotator_joint"]
FRONT_WHEELS = ["left_front_wheel_joint", "right_front_wheel_joint"]
REAR_WHEELS = ["left_back_wheel_joint", "right_back_wheel_joint"]


# <controller-start>
class RearWheelDriveController(mg.BaseController):
    """Reuse Ackermann geometry while commanding only ForkliftC's rear axle.

    Args:
        robot_spec: Shared interface containing the forklift joints and control_point site.
        wheel_radius: Rear wheel radius, in meters.
        wheel_base: Front-to-rear axle distance, in meters.
        track_width: Left-to-right rear wheel distance, in meters.
        front_wheel_radius: Front wheel radius, in meters.
        front_track_width: Left-to-right front wheel distance, in meters.
    """

    def __init__(
        self,
        *,
        robot_spec: mg.RobotSpec,
        wheel_radius: float,
        wheel_base: float,
        track_width: float,
        front_wheel_radius: float,
        front_track_width: float,
    ) -> None:
        self._ackermann = AckermannController(
            robot_spec=robot_spec,
            left_steerable_wheel_joint=REAR_WHEELS[0],
            right_steerable_wheel_joint=REAR_WHEELS[1],
            left_steering_joint=STEERING_JOINTS[0],
            right_steering_joint=STEERING_JOINTS[1],
            left_non_steerable_wheel_joint=FRONT_WHEELS[0],
            right_non_steerable_wheel_joint=FRONT_WHEELS[1],
            steerable_wheel_radius=wheel_radius,
            non_steerable_wheel_radius=front_wheel_radius,
            wheel_base=wheel_base,
            track_width=track_width,
            non_steerable_track_width=front_track_width,
            steerable_wheels_at_rear=True,
            max_linear_speed=1.5,
            max_turning_angle=0.6,
            device="cpu",
        )

    @property
    def robot_spec(self) -> mg.RobotSpec:
        """Return the interface shared with the wrapped controller."""
        return self._ackermann.robot_spec

    def reset(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> bool:
        """Reset the wrapped controller with the runtime's state and simulation time.

        Args:
            estimated_state: Optional measured robot state.
            setpoint_state: Desired control-point velocity.
            t: Current simulation time, in seconds.
            **kwargs: Additional controller arguments.

        Returns:
            Whether initialization succeeded.
        """
        return self._ackermann.reset(estimated_state=estimated_state, setpoint_state=setpoint_state, t=t, **kwargs)

    def forward(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> mg.RobotState | None:
        """Keep steering positions and rear-wheel velocities from the Ackermann output.

        Args:
            estimated_state: Optional measured robot state.
            setpoint_state: Desired control-point velocity in the vehicle body frame.
            t: Current simulation time, in seconds.
            **kwargs: Additional controller arguments.

        Returns:
            Sparse joint commands, or None if the wrapped controller cannot produce a state.
        """
        desired = self._ackermann.forward(estimated_state=estimated_state, setpoint_state=setpoint_state, t=t, **kwargs)
        if desired is None:
            return None
        joints = desired.joints
        # Select by name: the shared spec's ordering need not match the controller's output ordering.
        velocities = joints.velocities.numpy()
        rear_velocities = wp.array(
            [velocities[joints.velocity_names.index(name)] for name in REAR_WHEELS],
            dtype=wp.float32,
            device="cpu",
        )
        return self.robot_spec.joint_state(
            positions=(joints.position_names, joints.positions),
            velocities=(REAR_WHEELS, rear_velocities),
            as_robot_state=True,
        )


# <controller-end>
# Re-running this example replaces only its own registration. Stop and restart playback
# to discard any controller instance already cached by a Create Controller node.
unregister_controller_factory("tutorial_rear_wheel_drive")
register_controller_factory("tutorial_rear_wheel_drive", RearWheelDriveController)
# <registration-end>

import asyncio
import json

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import omni.graph.core as og
import omni.usd
from isaacsim.core.rendering_manager import ViewportManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot_motion.nodes import create_controller_graph
from isaacsim.storage.native import get_assets_root_path_async
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdUI

ROBOT_PATH = "/World/Forklift"
FORKLIFT_ASSET_PATH = "/Isaac/Robots_Multiphysics/IsaacSim/ForkliftC/forklift_c/forklift_c.usda"
# Set this to a local path or accessible URL to use a different copy of ForkliftC.
FORKLIFT_USD = None
# Set this to False to prepare the scene for the preset walkthrough.
BUILD_GRAPH = True
GEOMETRY = {
    "wheel_radius": 0.255,
    "wheel_base": 1.652,
    "track_width": 1.140,
    "front_wheel_radius": 0.325,
    "front_track_width": 1.044,
}


def make_front_wheels_passive(forklift: Usd.Prim) -> None:
    """Remove the front wheel drives in this stage so the wheels can roll freely.

    Args:
        forklift: Prim referencing the ForkliftC articulation.

    Raises:
        RuntimeError: If the expected front wheel joints cannot be configured.
    """
    front_joints = {
        prim.GetName(): prim
        for prim in Usd.PrimRange(forklift)
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in FRONT_WHEELS
    }
    for name in FRONT_WHEELS:
        joint = front_joints.get(name)
        if joint is None:
            raise RuntimeError(f"ForkliftC is missing its front wheel joint {name!r}.")
        if joint.HasAPI(UsdPhysics.DriveAPI, "angular"):
            joint.RemoveAPI(UsdPhysics.DriveAPI, "angular")
        if joint.HasAPI(UsdPhysics.DriveAPI, "angular"):
            raise RuntimeError(f"Could not remove the front wheel drive on {joint.GetPath()}.")


def create_graph() -> None:
    """Build the spatial-goal preset and configure it for ForkliftC."""
    graph = create_controller_graph(ROBOT_PATH, goal="spatial")
    path = str(graph.GetPath())
    goal_path = f"{path}/ComposeRobotStateFromSpatialState"
    og.Controller.attribute(f"{path}/CreateRobotSpec.inputs:siteNames").set(["control_point"])
    og.Controller.attribute(f"{path}/CreateController.inputs:factory").set("tutorial_rear_wheel_drive")
    og.Controller.attribute(f"{path}/CreateController.inputs:parameters").set(json.dumps(GEOMETRY))
    og.Controller.attribute(f"{goal_path}.inputs:names").set(["control_point"])
    keys = og.Controller.Keys
    og.Controller.edit(
        path,
        {
            keys.CREATE_NODES: [("ControlPointVelocityTarget", "omni.graph.nodes.ConstructArray")],
            keys.SET_VALUES: [
                ("ControlPointVelocityTarget.inputs:arrayType", "double[3][]"),
                ("ControlPointVelocityTarget.inputs:input0", (1.0, 0.0, 0.0)),
            ],
        },
    )
    og.Controller.connect(f"{path}/ControlPointVelocityTarget.outputs:array", f"{goal_path}.inputs:linearVelocities")
    UsdUI.NodeGraphNodeAPI.Apply(graph.GetChild("ControlPointVelocityTarget")).CreatePosAttr().Set(Gf.Vec2f(720, -325))


async def create_example() -> None:
    """Load ForkliftC and optionally build the graph and start playback."""
    usd_path = FORKLIFT_USD
    if usd_path is None:
        assets_root = await get_assets_root_path_async()
        usd_path = assets_root + FORKLIFT_ASSET_PATH
    app_utils.stop()
    await app_utils.update_app_async(steps=2)
    await omni.usd.get_context().new_stage_async()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    if not SimulationManager.switch_physics_engine("physx"):
        raise RuntimeError("This example requires PhysX.")
    forklift = stage_utils.add_reference_to_stage(usd_path, ROBOT_PATH)
    make_front_wheels_passive(forklift)
    floor = UsdGeom.Cube.Define(stage, "/World/Floor")
    floor.CreateSizeAttr().Set(1.0)
    UsdGeom.Xformable(floor).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.025))
    UsdGeom.Xformable(floor).AddScaleOp().Set(Gf.Vec3f(40, 40, 0.05))
    floor.CreateDisplayColorAttr().Set([Gf.Vec3f(0.22, 0.25, 0.28)])
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    for index in range(-8, 9):
        marker = UsdGeom.Cube.Define(stage, f"/World/Marker_{index + 8}")
        marker.CreateSizeAttr().Set(1.0)
        UsdGeom.Xformable(marker).AddTranslateOp().Set(Gf.Vec3d(float(index), 0, 0.001))
        UsdGeom.Xformable(marker).AddScaleOp().Set(Gf.Vec3f(0.015, 20, 0.002))
        marker.CreateDisplayColorAttr().Set([Gf.Vec3f(0.16, 0.18, 0.20)])
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr().Set(800)
    light = UsdLux.DistantLight.Define(stage, "/World/Key")
    light.CreateIntensityAttr().Set(1200)
    UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(-35, 20, 25))
    if BUILD_GRAPH:
        create_graph()
    SimulationManager.setup_simulation(dt=1.0 / 60.0)
    camera = UsdGeom.Camera.Define(stage, "/World/DemoCamera")
    camera.CreateFocalLengthAttr().Set(34)
    ViewportManager.set_camera_view(camera, eye=[10, -11, 9], target=[2.0, 0.8, 0.8])
    viewport = ViewportManager.get_viewport_api()
    if viewport is not None:
        ViewportManager.set_camera(camera, render_product_or_viewport=viewport)
    if BUILD_GRAPH:
        app_utils.play()


if __name__ == "__main__":
    rear_wheel_drive_task = asyncio.ensure_future(create_example())
```

## What’s next

Stop playback and choose **File > Save As** to save the stage as a USD file. The file preserves the Action Graph and its velocity settings. When you reopen it in a new Isaac Sim session, [register the rear-wheel-drive factory again](Robot_Simulation.md) before pressing **Play**.

- Try a built-in controller for a two-wheel robot. See [Velocity control using the differential controller](Robot_Simulation.md).
- Use measured joint positions to track a Cartesian target. See [Position control for a robot arm](Robot_Simulation.md).

---

<!-- page: robot_motion_experimental/omnigraph/node_reference | Controller node reference -->

# Controller node reference

All ten node types use the prefix `isaacsim.robot_motion.nodes.`. For example, **Controller Runtime** has the type `isaacsim.robot_motion.nodes.ControllerRuntime`. Each node has `execIn` and `execOut`. A successful invocation emits `execOut`; an unsuccessful invocation suppresses downstream execution and invalidates its managed object output.

| Node and type suffix | Purpose and inputs | Outputs and behavior |
| --- | --- | --- |
| **Create Robot Spec** `CreateRobotSpec` | Declare `jointNames` and `siteNames` in their complete, shared order. | `robotSpec`. Reuses the spec until the names change. To declare typed custom signals, publish a Python-created `RobotSpec` with `ObjectSlot`. |
| **Create Controller** `CreateController` | Construct a controller from `robotSpec`, a registered `factory` name, and a JSON object in `parameters`. Parameters use the Python constructor’s keyword names; supply `robot_spec` through its dedicated input. | `controller` and `robotSpec`. On each execution, checks the spec, factory, and **Parameters** text against the cached configuration. Use a built-in name or [register a controller factory](Robot_Simulation.md) before graph execution. |
| **Compose Robot State** `ComposeRobotState` | Supply `robotSpec`, `time`, and any joint or site arrays. `jointNames` and `siteNames` select shared subsets for their respective arrays; empty names select the complete space. Optional `baseState` preserves other data and must have been produced at the same simulation time. Stale or untimed base states fail composition without publishing an output. | `robotState`. Empty arrays mean absent quantities. Supports joint positions, velocities, and efforts; site positions, wxyz orientations, linear and angular velocities, forces, moments, and force positions. Rejects overlaps with `baseState`. Chain composers or merge states for different per-quantity subsets. |
| **Compose Robot State from Joint State** `ComposeRobotStateFromJointState` | Supply `robotSpec`, `time`, optional joint `names`, and at least one of `positions`, `velocities`, or `efforts`. Empty names use the complete joint space. | `robotState` from `spec.joint_state(..., as_robot_state=True)`. Empty arrays omit quantities. Use this focused node for joint-only setpoints. |
| **Compose Robot State from Spatial State** `ComposeRobotStateFromSpatialState` | Supply `robotSpec`, `time`, optional site `names`, and at least one of `positions`, `orientations`, `linearVelocities`, `angularVelocities`, `forces`, `moments`, or `forcePositions`. Empty names use the complete site space. | `robotState` from `spec.spatial_state(..., as_robot_state=True)`. Orientations use wxyz quaternions. Use this focused node for site-only setpoints; keep all quantities in the frame expected by the controller. |
| **Read Robot State** `ReadRobotState` | Supply `robotSpec`, `robotPath`, and `time`. Optionally map `siteNames` to matching `sitePrimPaths` and enable `readEfforts`. | `robotState` with joint positions and velocities in spec order, optional measured projected joint efforts, and optional site world poses with wxyz orientations. Does not infer site twists, wrenches, or custom signals. |
| **Controller Runtime** `ControllerRuntime` | Execute `controller` with `time`, optional `estimatedState` and `setpointState`, and optional Python dictionary `arguments`. A zero state handle passes `None`. `reset` requests reset on its rising edge. Extra arguments cannot override `estimated_state`, `setpoint_state`, or `t`. | Complete `desiredState`. Calls `reset()` before first `forward()`. Resets again on controller replacement, time rewind, or Stop/Play. A failed reset, exception, or `None` result produces no execution output. Each controller instance has one owning runtime. |
| **Merge Robot States** `MergeRobotStates` | Combine required `stateA` and `stateB` at `time`. Chain nodes to merge more than two states. | `robotState`. Requires equal specs and current timestamps. Rejects overlapping joint/quantity entries, site/quantity entries, or signal keys. Missing input is a failure; this node does not silently drop a controller or choose a priority. |
| **Robot State to Joint Commands** `RobotStateToJointCommands` | Convert `robotState` at the current `time` into articulation inputs. | `jointNames`, `positionCommand`, `velocityCommand`, and `effortCommand`. Uses full spec joint order, an empty array for an absent quantity, and NaN for an absent entry in a present quantity. No joint commands means no `execOut`. |
| **Apply Joint State** `ApplyJointState` | Supply a current `robotState`, `robotPath`, and `time`. Joint names are resolved from the shared spec; only supplied joint quantities are commanded. | `execOut` after submitting position/velocity drive targets and joint efforts. The robot moves through physics; this node does not teleport it. Execution completion means commands were submitted, not that the targets were reached. Site-only states produce no commands or execution output. |

**Note**

`RobotSpec`, controller, state, and extra-argument pins carry managed Python object handles, not joint arrays or raw Python addresses. Treat their numeric values as opaque. Producers own the objects for a particular graph instance; their handles expire on reset or removal. Recreate handles by executing producer nodes after loading a saved graph. Do not enter a saved nonzero handle manually.

Custom producers can use `ObjectSlot` and `resolve_object` from `isaacsim.robot_motion.nodes`. Use the scope `(node.get_graph().get_path_to_graph(), graph_instance_id)` from the OGN instance callback, timestamp state publications, and close slots on reset and removal. This path preserves application-specific signal arrays and other Python dependencies.

## Apply joint commands

Use **Apply Joint State** to submit drive targets and efforts directly to the articulation. Each joint receives only the quantities supplied for it. For example, a combined controller can set arm positions and wheel velocities in the same state. For a joint controlled purely by effort, set its drive stiffness and damping to zero.

Use **Robot State to Joint Commands** to inspect or process the command arrays or to use **Articulation Controller**’s command conditioning inputs. To command the robot through **Articulation Controller**, set its robot path and connect `execOut` to `execIn`. Connect `jointNames`, `positionCommand`, `velocityCommand`, and `effortCommand` to their matching inputs.

## Register a controller factory

You can use an existing controller. **Create Controller** recognizes `differential_drive`, `holonomic`, `ackermann`, and `combined` as built-in factories. Enter the built-in name in **Factory** and its [JSON arguments](Robot_Simulation.md) in **Parameters**.

To use another existing `BaseController` class, register the class under a unique name if its constructor accepts `robot_spec` and the keyword arguments you supply in **Parameters**. Use a Python factory function when you need to supply a model, world binding, or other Python dependency during construction. The function must return a fresh controller using the shared `RobotSpec`. Write a new controller class when you need different control behavior.

Run the registration in the same Isaac Sim process that will execute the graph, before its first execution. If you launch Isaac Sim from a standalone Python script, start `SimulationApp` and enable `isaacsim.robot_motion.nodes` before importing and calling `register_controller_factory`.

### Graph built in the editor

Open **Window > Script Editor** and run this example before pressing **Play**. It registers the existing `AckermannController` as `tutorial_ackermann`.

```python
import omni.kit.app

manager = omni.kit.app.get_app().get_extension_manager()
if not manager.set_extension_enabled_immediate("isaacsim.robot_motion.nodes", True):
    raise RuntimeError("Enable isaacsim.robot_motion.nodes before registering a controller.")

from isaacsim.robot_motion.controllers import AckermannController
from isaacsim.robot_motion.nodes import register_controller_factory, unregister_controller_factory

# Remove only this tutorial's previous registration so the snippet can be rerun.
unregister_controller_factory("tutorial_ackermann")
register_controller_factory("tutorial_ackermann", AckermannController)
```

Set **Factory** on **Create Controller** to `tutorial_ackermann`. Connect **Robot Spec**, then supply your robot’s joint names and geometry with the [Ackermann JSON parameters](Robot_Simulation.md).

### Graph built by a setup script

Put the registration in the setup script before creating and starting the graph. The [Franka FR3 setup script](Robot_Simulation.md) registers a factory function at the top of the script. The function constructs the existing `DifferentialIKController` from the active stage and tool frame. The script then sets **Factory** to `tutorial_differential_ik` and **Parameters** to `{"bandwidth": 4.0, "damping": 0.05}` before starting playback.

**Show the FR3 factory registration**

```python
import omni.kit.app

manager = omni.kit.app.get_app().get_extension_manager()
for extension in ("isaacsim.robot_motion.nodes", "omni.graph.action"):
    if not manager.set_extension_enabled_immediate(extension, True):
        raise RuntimeError(f"Enable the {extension} extension before running this example.")

import isaacsim.robot_motion.experimental.motion_generation as mg
import omni.usd
import warp as wp
from isaacsim.robot_motion.controllers import DifferentialIKController
from isaacsim.robot_motion.nodes import register_controller_factory, unregister_controller_factory

ARM_PATH = "/World/Franka"
TOOL_SITE = "fr3_hand_tcp"
TOOL_PATH = f"{ARM_PATH}/{TOOL_SITE}"
JOINT_NAMES = [f"fr3_joint{index}" for index in range(1, 8)]


# <factory-start>
def create_differential_ik(*, robot_spec: mg.RobotSpec, bandwidth: float, damping: float) -> DifferentialIKController:
    """Import Franka FR3 and build a controller for its tool position.

    Args:
        robot_spec: Interface containing the arm joints and tool site.
        bandwidth: Gain that converts position error to a tool velocity.
        damping: Damped least squares regularization.

    Returns:
        A differential IK controller for the current stage's tutorial arm.
    """
    return DifferentialIKController.from_usd_stage(
        stage=omni.usd.get_context().get_stage(),
        prim_path=ARM_PATH,
        tool_prim_path=TOOL_PATH,
        robot_spec=robot_spec,
        controlled_joint_names=JOINT_NAMES,
        bandwidth=bandwidth,
        damping=damping,
        axis_weight=wp.spatial_vector(1, 1, 1, 0, 0, 0),
        use_internal_integration=False,
        device="cpu",
    )


unregister_controller_factory("tutorial_differential_ik")
register_controller_factory("tutorial_differential_ik", create_differential_ik)
```

### Registration from an extension

For the example below, declare `isaacsim.robot_motion.nodes` and `isaacsim.robot_motion.controllers` as dependencies in your extension’s `extension.toml`. Expose the module containing the class through `[[python.module]]`. Enable the extension before playing a graph that uses its factory. Stop playback before disabling the extension.

**Show the extension lifecycle example**

```python
import omni.ext
from isaacsim.robot_motion.controllers import AckermannController
from isaacsim.robot_motion.nodes import register_controller_factory, unregister_controller_factory


class ControllerRegistrationExtension(omni.ext.IExt):
    """Own a factory registration for as long as this extension is enabled."""

    def on_startup(self, ext_id: str) -> None:
        """Register a constructor after the extension dependencies are enabled.

        Args:
            ext_id: Identifier assigned by the extension manager.
        """
        register_controller_factory("extension_ackermann", AckermannController)

    def on_shutdown(self) -> None:
        """Remove this extension's registration after its graphs have stopped."""
        unregister_controller_factory("extension_ackermann")
```

For this example, set **Factory** to `extension_ackermann` and use the [Ackermann parameters](Robot_Simulation.md).

A saved USD graph stores the factory name and parameters. When you reopen a graph that uses a custom factory in a new Isaac Sim session, rerun the registration or enable its extension before pressing **Play**.

## Controller factory JSON parameters

Set **Create Controller > Factory** to one of the four built-in names below and put a JSON object in **Parameters**. The keys match the Python constructor’s keyword arguments. Connect `robot_spec` through **Robot Spec**; including it in JSON is rejected. Use JSON `true`, `false`, and `null` rather than Python `True`, `False`, and `None`. Editing the **Parameters** text, including whitespace, rebuilds the controller on the next execution. Editing a runtime setpoint reuses the cached controller.

Joint names must appear in the shared spec. Declare `control_point_name` as a site for controllers using site setpoints. For other factory names, see [register a controller factory](Robot_Simulation.md).

### Differential-drive parameters

`factory = "differential_drive"` constructs `DifferentialDriveController`.

| Parameter | JSON value | Default | Meaning |
| --- | --- | --- | --- |
| `left_wheel_joint` | string | Required | Left driven wheel joint declared in the shared spec. |
| `right_wheel_joint` | string | Required | Right driven wheel joint declared in the shared spec. |
| `wheel_radius` | number | Required | Positive wheel radius in meters. |
| `wheel_base` | number | Required | Positive left-to-right wheel separation in meters; this is the track width for differential drive. |
| `control_point_name` | string | `"control_point"` | Name of the command site declared in the shared spec; site velocities use the controller’s expected frame. |
| `forward_direction` | number[3] | `[1.0, 0.0, 0.0]` | Vehicle forward axis in the body frame; normalized at construction. |
| `rotation_direction` | number[3] | `[0.0, 0.0, 1.0]` | Yaw axis. Must be nonzero; differential-drive and Ackermann axes must be nearly perpendicular to forward. |
| `max_linear_speed` | number or null | `null` | Positive linear-speed limit in m/s; null leaves speed unlimited. |
| `max_angular_speed` | number or null | `null` | Positive yaw-rate limit in rad/s; null leaves yaw rate unlimited. |
| `max_wheel_speed` | number or null | `null` | Positive wheel-speed limit in rad/s; null leaves wheel speed unlimited. |
| `device` | string or null | `null` | Warp device, for example “cpu” or “cuda:0”; null selects Warp’s default device. |

Example **Parameters**:

```json
{
  "left_wheel_joint": "left_wheel_joint",
  "right_wheel_joint": "right_wheel_joint",
  "wheel_radius": 0.03,
  "wheel_base": 0.1125
}
```

### Holonomic parameters

`factory = "holonomic"` constructs `HolonomicController`.

| Parameter | JSON value | Default | Meaning |
| --- | --- | --- | --- |
| `wheel_joint_names` | string[N] | Required | Unique wheel joints in the same order as all per-wheel arrays. |
| `wheel_radius` | number or number[N] | Required | Positive wheel radii in meters; a scalar broadcasts to all wheels. |
| `wheel_positions` | number[N][3] | Required | Wheel centers in meters, in the same frame as command_site_position. |
| `wheel_orientations` | number[N][4] | Required | Wheel orientations as wxyz quaternions, in the same frame as command_site_quaternion. |
| `mecanum_angles` | number or number[N] or null | `null` | Roller angles in degrees: 90 for omni wheels, 45/135 for mecanum. Null uses 90 for every wheel. |
| `wheel_axis` | number[3] or null | `null` | Local wheel spin axis; null uses [1, 0, 0]. |
| `command_site_position` | number[3] or null | `null` | Command-site origin in the wheel-position frame, in meters; null uses [0, 0, 0]. |
| `command_site_quaternion` | number[4] or null | `null` | Command-site orientation in wxyz order; null uses [1, 0, 0, 0]. |
| `rotation_direction` | number[3] or null | `null` | Yaw axis expressed in the command-site frame; null uses [0, 0, 1]. |
| `max_linear_speed` | number or null | `null` | Positive linear-speed limit in m/s; null leaves speed unlimited. |
| `max_angular_speed` | number or null | `null` | Positive yaw-rate limit in rad/s; null leaves yaw rate unlimited. |
| `max_wheel_speed` | number or null | `null` | Positive wheel-speed limit in rad/s; null leaves wheel speed unlimited. |
| `control_point_name` | string | `"control_point"` | Name of the command site declared in the shared spec; site velocities use the controller’s expected frame. |
| `device` | string or null | `null` | Warp device, for example “cpu” or “cuda:0”; null selects Warp’s default device. |

Example **Parameters**:

```json
{
  "wheel_joint_names": [
    "front_left",
    "front_right",
    "rear_left",
    "rear_right"
  ],
  "wheel_radius": 0.08,
  "wheel_positions": [
    [
      0.3,
      0.2,
      0
    ],
    [
      0.3,
      -0.2,
      0
    ],
    [
      -0.3,
      0.2,
      0
    ],
    [
      -0.3,
      -0.2,
      0
    ]
  ],
  "wheel_orientations": [
    [
      1,
      0,
      0,
      0
    ],
    [
      1,
      0,
      0,
      0
    ],
    [
      1,
      0,
      0,
      0
    ],
    [
      1,
      0,
      0,
      0
    ]
  ],
  "mecanum_angles": [
    45,
    135,
    135,
    45
  ],
  "wheel_axis": [
    0,
    1,
    0
  ]
}
```

### Ackermann parameters

`factory = "ackermann"` constructs `AckermannController`.

| Parameter | JSON value | Default | Meaning |
| --- | --- | --- | --- |
| `left_steerable_wheel_joint` | string | Required | Left steerable wheel rolling joint, receiving a velocity target. |
| `right_steerable_wheel_joint` | string | Required | Right steerable wheel rolling joint, receiving a velocity target. |
| `left_steering_joint` | string | Required | Left steering joint, receiving a position target. |
| `right_steering_joint` | string | Required | Right steering joint, receiving a position target. |
| `steerable_wheel_radius` | number | Required | Positive steerable-wheel radius in meters. |
| `wheel_base` | number | Required | Positive front-to-rear axle distance in meters. |
| `track_width` | number | Required | Positive left-to-right separation of the steerable wheels in meters. |
| `left_non_steerable_wheel_joint` | string or null | `null` | Optional left non-steerable rolling joint. Supply both non-steerable joint names together. |
| `right_non_steerable_wheel_joint` | string or null | `null` | Optional right non-steerable rolling joint. Supply both non-steerable joint names together. |
| `non_steerable_wheel_radius` | number or null | `null` | Positive radius in meters; null uses steerable_wheel_radius. |
| `non_steerable_track_width` | number or null | `null` | Positive non-steerable axle track in meters; null uses track_width. |
| `max_linear_speed` | number or null | `null` | Positive linear-speed limit in m/s; null leaves speed unlimited. |
| `max_turning_angle` | number or null | `null` | Positive steering-angle limit in radians, at most pi/2. |
| `steerable_wheels_at_rear` | boolean | `false` | True selects rear-wheel steering, as on a forklift. This does not select rear-wheel propulsion. |
| `direct_command` | boolean | `false` | False reads a control-point velocity. True reads the predefined linear_speed and turning_angle signals; see the signal note below. |
| `control_point_name` | string | `"control_point"` | Name of the command site declared in the shared spec; site velocities use the controller’s expected frame. |
| `forward_direction` | number[3] | `[1.0, 0.0, 0.0]` | Vehicle forward axis in the body frame; normalized at construction. |
| `rotation_direction` | number[3] | `[0.0, 0.0, 1.0]` | Yaw axis. Must be nonzero; differential-drive and Ackermann axes must be nearly perpendicular to forward. |
| `device` | string or null | `null` | Warp device, for example “cpu” or “cuda:0”; null selects Warp’s default device. |

The `linear_speed_signal` and `turning_angle_signal` constructor arguments are Python `SignalKey` objects and cannot be supplied through JSON. With `direct_command = true`, the defaults are scalar float32 signals named `linear_speed` (m/s) and `turning_angle` (radians). Declare these keys in a Python-created `RobotSpec` and publish it through an `ObjectSlot`; the basic **Create Robot Spec** node declares only joints and sites. A custom factory can bind different signal keys. The spatial-state composer supplies site data, so use the default site mode with that composer.

The built-in controller commands all configured wheel rolling joints. To command only a rear steering axle, set `steerable_wheels_at_rear` to `true` and omit the optional non-steerable wheel joints. The [custom-controller tutorial](Robot_Simulation.md) demonstrates filtering a full command with a wrapper.

Example **Parameters**:

```json
{
  "left_steerable_wheel_joint": "front_left_wheel",
  "right_steerable_wheel_joint": "front_right_wheel",
  "left_steering_joint": "front_left_steer",
  "right_steering_joint": "front_right_steer",
  "steerable_wheel_radius": 0.1,
  "wheel_base": 0.62,
  "track_width": 0.42,
  "left_non_steerable_wheel_joint": "rear_left_wheel",
  "right_non_steerable_wheel_joint": "rear_right_wheel"
}
```

### Combined-controller parameters

`factory = "combined"` constructs the existing motion-generation `CombinedController`. It accepts one JSON key:

| Parameter | JSON value | Meaning |
| --- | --- | --- |
| `controllers` | Array of objects, required | At least two child constructor recipes, each with a `factory` string and an optional `parameters` object. Omitted child parameters default to `{}`. |

Each child factory may be a built-in name or a custom registered constructor. Child recipes may contain only `factory` and `parameters`. `robot_spec` is supplied from the parent’s **Robot Spec** pin to every child; it cannot be overridden in child JSON. All returned controllers must expose an equal spec. Custom factories must return fresh instances. Nested `combined` recipes use the same format.

Example **Parameters** for two differential-drive axle controllers on a four-wheel skid-steer robot. Declare `front_left`, `front_right`, `rear_left`, and `rear_right` in the shared spec, with the `control_point` site:

```json
{
  "controllers": [
    {
      "factory": "differential_drive",
      "parameters": {
        "left_wheel_joint": "front_left",
        "right_wheel_joint": "front_right",
        "wheel_radius": 0.10,
        "wheel_base": 0.40
      }
    },
    {
      "factory": "differential_drive",
      "parameters": {
        "left_wheel_joint": "rear_left",
        "right_wheel_joint": "rear_right",
        "wheel_radius": 0.10,
        "wheel_base": 0.40
      }
    }
  ]
}
```

Connect the resulting controller to one **Controller Runtime** and its desired state to one **Apply Joint State**. Every child receives the same input states, time, and extra arguments. The structure combines the children’s outputs using motion-generation’s conflict rules; a missing child output or overlap produces no combined desired state. A failed child reset prevents runtime execution.

The node caches the whole tree. A change to any child’s constructor configuration creates a replacement tree; changes to setpoints reuse the existing one. Only the combined controller handle is exposed, so the graph does not run its children through additional runtime nodes.

### Tutorial factory parameters

The [custom-controller tutorial](Robot_Simulation.md) registers `tutorial_rear_wheel_drive`. This is an example factory, not a built-in name. It requires these JSON parameters:

| Parameter | JSON value | Meaning |
| --- | --- | --- |
| `wheel_radius` | Positive number, required | Rear wheel radius in meters, `0.255` for ForkliftC. |
| `wheel_base` | Positive number, required | Front-to-rear axle distance in meters, `1.652` for ForkliftC. |
| `track_width` | Positive number, required | Rear track width in meters, `1.140` for ForkliftC. |
| `front_wheel_radius` | Positive number, required | Front wheel radius in meters, `0.325` for ForkliftC. |
| `front_track_width` | Positive number, required | Front track width in meters, `1.044` for ForkliftC. |

```json
{
  "wheel_radius": 0.255,
  "wheel_base": 1.652,
  "track_width": 1.140,
  "front_wheel_radius": 0.325,
  "front_track_width": 1.044
}
```

The wrapper uses the ForkliftC wheel and steering joint names and the `control_point` site, sets maximum speed to 1.5 m/s and maximum turning angle to 0.6 radians, and uses the CPU. Other parameters from the built-in Ackermann table are not accepted by this wrapper. Register a different factory to expose another interface.

The tutorial aliases `tutorial_ackermann` and `extension_ackermann` use the same parameters as `ackermann`. The arm example registers `tutorial_differential_ik` with two required numeric parameters, `bandwidth` (position-error gain) and `damping` (damped least squares regularization). Use `{"bandwidth": 4.0, "damping": 0.05}` with the tutorial arm. The factory builds the model from the active stage and supplies the other solver options in Python. See [Position control for a robot arm](Robot_Simulation.md). Application-defined factories document their own additional keyword arguments.

## Execution and troubleshooting

| Symptom | Check |
| --- | --- |
| The graph stops at controller construction. | [Register the factory](Robot_Simulation.md) before playback in the current session. Use a JSON object in `parameters` and match the factory’s keyword names. |
| State or command conversion reports a stale state. | Connect **Isaac Read Simulation Time**’s `simulationTime` output to every `time` input. Execute each required producer before its consumer on the current tick. Setpoints can persist across ticks. Measured states, merge inputs, and command states must match the current time. |
| A merge fails. | Check spec equality, required input availability, timestamps, and overlapping joint/quantity, site/quantity, or signal entries. The merger has no implicit priority. |
| Commands do not reach the robot. | Connect the execution output and desired state to **Apply Joint State**, and use the same clock for state production and application. Check the articulation root path, actual joint names, joint limits, and drive configuration. |
| The robot retains its previous target after a failure. | A suppressed execution output does not issue zero commands or clear an articulation’s previously applied target. Implement a separate application watchdog or other failure policy when needed. |
| You need to restart controller history. | Set **Controller Runtime**’s `reset` input from false to true, rewind time, replace the controller, or stop and restart playback. Pause retains history. Use a separate controller instance for each runtime. |
| Measurements lack a site velocity, wrench, or sensor signal. | Read Robot State supplies joint data and optional world-frame site poses. Compose missing quantities from application-specific producers. Keep spatial frame conventions consistent with the controller’s expectations. |

See [Articulation Controller](Robot_Simulation.md) for the downstream node and [OmniGraph custom Python nodes](Omnigraph.md) for application-specific producers.

---

<!-- page: state_machine_tutorials/tutorial_state_machines | State Machines for Robot Behavior -->

# State Machines for Robot Behavior

Tutorial

These tutorials demonstrate reactive manipulation tasks (Franka block stacking and UR10 bin palletizing) using Python libraries and the native Omniverse Behavior Tree runtime.

**Prerequisites**

- Review the [Controllers and the RobotState](Robot_Simulation.md) tutorial to understand `RobotState`, `BaseController`, and controller composition.

**Running the examples**

Run the commands from the Isaac Sim installation directory.

The standalone Python examples for these tutorials are packaged under `standalone_examples/tutorials/state_machine/`.

## When to reach for a state machine

When you first write a controller for a multi-step task, a few `if/elif` branches are usually enough: check what the robot just finished, then decide what to do next. But as the task grows – more steps, more recovery cases – that branching piles up inside one class, and the code gets hard to read and harder to extend.

A [state machine](https://en.wikipedia.org/wiki/Finite-state_machine) is the usual answer. It models the robot as being in exactly one named state at a time, with explicit rules for which states transition to which others. Each state and transition gets its own labeled spot instead of another branch in a growing chain. Reach for one when:

- the task has more than a few ordered steps (approach, grasp, lift, transport, place, …), or
- an event should interrupt the current action sequence, such as re-grasping a dropped object or replanning around a moved obstacle.

This page is in two parts:

1. **A state-machine-free controller** (`franka_pick_place_ifelse.py`). One controller class owns the whole task. It works, but it shows why growing `if/elif` logic becomes hard to maintain.
2. **Separating task logic from control.** The Python Franka examples share one controller stack; the UR10 example uses its own controllers. Four approaches organize the task logic differently.
   - A **library-free FSM** (`franka_pick_place_fsm.py`). `PickPlacePhase` names each phase, `PickPlaceState` stores one transfer’s data, and `FrankaStackingFSM` owns the task decisions and transitions. Best when the task is a fixed sequence of phases and you want no extra dependencies.
   - A **behavior tree** with [py_trees](https://py-trees.readthedocs.io) (`franka_pick_place_py_trees.py`). Each motion or gripper action is a reusable leaf `Behaviour`; recovery branches sit at the top of the tree so they automatically interrupt normal flow. Best when several recovery branches must preempt each other in a clear priority order.
   - A **USD-native behavior tree** with Omniverse Behavior Tree (`franka_pick_place.json`). Registered Python nodes provide robot operations; JSON composes them into behavior that runs from the USD stage and is inspectable in the Behavior Tree UI.
   - A **declarative FSM** with [transitions](https://github.com/pytransitions/transitions) (`ur10_palletizing_transitions.py`). A UR10 picks bins off a conveyor; some arrive upside-down, so the robot either goes straight to the pallet or detours through a flip jig. That fork lives as one row in a transition table instead of an `if/else` in step code. Best when the graph is small but a few edges branch on world state.

## A state-machine-free controller

The 4-cube stacker (red -> blue -> green -> yellow), written without a separate state-machine abstraction. `FrankaStackingIfElseController` owns both task decisions and robot control: it advances a phase with `if/elif` logic, drives the arm controller, and merges arm and finger commands. Task context is spread across instance attributes such as `_color`, `_phase`, `_pickup_position`, and `_aborted`.

**`forward()`: decide, react, and drive the arm and hand.**

```python
    def forward(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        observation: Observation,
        **kwargs: object,
    ) -> mg.RobotState | None:
        """Decide, react, and drive the arm and hand -- all in one method."""
        if not mg.check_robot_state_specs(self.robot_spec, estimated_state, setpoint_state):
            return None
        target_reached = self._target_reached(observation)
        gripper_reached = self._gripper_reached(observation)

        # Decide what to work on, react to the world, and advance the phase.
        if (self._color is None or self._phase >= len(_PHASES)) and not self._select_next_cube(observation):
            self.done = True
            self._color = None
        elif self._cube_was_dropped(observation):
            print(f"[drop] {self._color} fell out of gripper, re-decide")
            self._color = None
        else:
            self._restart_pickup_if_cube_moved(observation)
            self._advance_if_ready(observation, target_reached, gripper_reached)

        # Turn the current phase into an arm target and a gripper command, run
        # the arm controller, and merge the finger command into its output.
        phase = _PHASES[self._phase] if self._is_active() else "release"
        self._target = self._compute_target(observation) if self._is_active() else None
        self._gripper_open = phase not in _CLOSED_PHASES
        setpoint = (
            None
            if self._target is None
            else self.robot_spec.spatial_state(
                names=[self._tool_frame],
                positions=wp.array([self._target.tolist()], dtype=wp.float32),
                orientations=wp.array([_DOWN_ORIENTATION.tolist()], dtype=wp.float32),
                as_robot_state=True,
            )
        )
        arm_state = self._arm_controller.forward(
            estimated_state=estimated_state, setpoint_state=setpoint, t=t, **kwargs
        )
        gripper_state = self.robot_spec.joint_state(
            names=self._finger_names,
            positions=wp.array(
                [self._config.open_position if self._gripper_open else self._config.closed_position]
                * len(self._finger_names),
                dtype=wp.float32,
            ),
            as_robot_state=True,
        )
        out_state = self.robot_spec.state()
        for state in (arm_state, gripper_state):
            out_state = mg.combine_robot_states(out_state, state)
            if out_state is None:
                return None
        return out_state
```

The controller does three jobs every tick:

1. **Grade the previous command**: did the arm reach its target, and did the gripper reach its width?
2. **Decide and react**: choose the next cube, recover from moved or dropped cubes, and advance the phase.
3. **Drive the robot**: turn the current phase into an arm target and a gripper width, run the arm controller, and merge the finger command into its output.

This works, but it scales poorly:

- Task context is spread across attributes instead of grouped in a state object.
- Each new phase or recovery case adds another branch.

This controller is a useful starting point, but new behavior keeps growing the same class. The next section separates task logic from robot control before introducing the state-machine examples.

### Run it

**Linux**

```bash
./python.sh standalone_examples/tutorials/state_machine/franka_pick_place_ifelse.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\tutorials\state_machine\franka_pick_place_ifelse.py
```

Press Play, then drag a cube mid-stack to trigger the reactive checks.

## Separating control from task logic

A structured design separates small controllers that move the robot from the task policy that selects each phase. The controllers do not make task decisions, and the task policy does not access robot APIs.

The Franka examples build the control side once, then pair it with either the library-free FSM or the behavior tree shown below.

### Small, single-purpose controllers

`GripperController` commands the two Franka finger joints to one fixed width. The task policy decides when to open or close:

**`GripperController`: command the hand to one width.**

```python
class GripperController(mg.BaseController):
    """Command the Franka finger joints to one fixed position.

    Args:
        robot_spec: Shared robot interface.
        finger_joint_names: Finger joints to command.
        target_position: Position commanded to each finger joint.

    Raises:
        ValueError: If robot_spec is not a RobotSpec.

    Example:

        .. code-block:: python

            >>> controller = GripperController(
            ...     robot_spec=spec, finger_joint_names=("finger",), target_position=0.0
            ... )
    """

    def __init__(
        self, *, robot_spec: mg.RobotSpec, finger_joint_names: tuple[str, ...], target_position: float
    ) -> None:
        self._robot_spec: mg.RobotSpec = robot_spec
        if not isinstance(self._robot_spec, mg.RobotSpec):
            raise ValueError("robot_spec must be a RobotSpec.")
        joint_space = robot_spec.joint_space
        self._joint_space = joint_space
        self._finger_names = [name for name in finger_joint_names if name in joint_space]
        self._positions = wp.array([target_position] * len(self._finger_names), dtype=wp.float32)

    @property
    def robot_spec(self) -> mg.RobotSpec:
        """Return the shared robot interface.

        Returns:
            The spec supplied when constructing this controller.

        Example:

            .. code-block:: python

                >>> controller.robot_spec is spec
                True
        """
        return self._robot_spec

    def reset(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> bool:
        if not mg.check_robot_state_specs(self.robot_spec, estimated_state, setpoint_state):
            return False
        return True

    def forward(
        self,
        *,
        estimated_state: mg.RobotState | None = None,
        setpoint_state: mg.RobotState | None = None,
        t: float,
        **kwargs: object,
    ) -> mg.RobotState | None:
        """Return the finger position command when both states share this spec."""

        if not mg.check_robot_state_specs(self.robot_spec, estimated_state, setpoint_state):
            return None
        return self.robot_spec.joint_state(names=self._finger_names, positions=self._positions, as_robot_state=True)
```

The arm controller uses the `mg.BaseController` interface; these examples use the cuMotion `RmpFlowController`.

Two `CombinedController` instances pair arm motion with open and closed gripper commands.

**Pair the arm with an open or closed gripper.**

```python
        # Pair the arm controller with an open or closed gripper. Each pair is a
        # single controller that moves the arm and holds the hand at one width.
        open_gripper = GripperController(
            robot_spec=self.robot_spec,
            finger_joint_names=_FINGER_JOINTS,
            target_position=config.open_position,
        )
        closed_gripper = GripperController(
            robot_spec=self.robot_spec,
            finger_joint_names=_FINGER_JOINTS,
            target_position=config.closed_position,
        )
        open_and_move = mg.CombinedController([arm_controller, open_gripper])
        close_and_move = mg.CombinedController([arm_controller, closed_gripper])
```

### Selecting controllers with a SelectableController

`SelectableController` stores controllers by integer phase key. Its constructor selects the signal that carries the requested phase; declare that signal in the shared `RobotSpec`.

**Build the container: one controller per phase.**

```python
        # Map every phase to the pair it needs. The container swaps between them
        # by integer phase key and resets the selected controller on phase changes.
        self._controllers = mg.SelectableController(
            controller_options={
                PickPlacePhase.PRE_GRASP: open_and_move,
                PickPlacePhase.APPROACH: open_and_move,
                PickPlacePhase.GRASP: close_and_move,
                PickPlacePhase.LIFT: close_and_move,
                PickPlacePhase.TRANSPORT: close_and_move,
                PickPlacePhase.LOWER: close_and_move,
                PickPlacePhase.RELEASE: open_and_move,
                PickPlacePhase.RETRACT: open_and_move,
            },
            initial_controller_selection=PickPlacePhase.PRE_GRASP,
            selection_signal=self.robot_spec.signals["pick_place_phase"],
        )
```

Each tick, `PickPlaceController` passes the policy’s phase to the policy-independent selector through `setpoint_state.signals`, which runs the mapped controller:

**Pass the phase and arm target through the setpoint.**

```python
        # Pass the selected phase alongside the arm target.
        arm_setpoint = (
            None
            if self._target is None
            else self.robot_spec.spatial_state(
                names=[self._tool_frame],
                positions=wp.array([self._target.tolist()], dtype=wp.float32),
                orientations=wp.array([_DOWN_ORIENTATION.tolist()], dtype=wp.float32),
                as_robot_state=True,
            )
        )
        # The policy chose a phase; the container maps it to the matching
        # controller and runs it. This is the only line that couples the
        # task decision to the low-level controllers.
        setpoint = self.robot_spec.state(
            sites=None if arm_setpoint is None else arm_setpoint.sites,
            signals={self.robot_spec.signals["pick_place_phase"]: wp.array([phase], dtype=int, device="cpu")},
        )
        return self._controllers.forward(estimated_state=estimated_state, setpoint_state=setpoint, t=t, **kwargs)
```

The Franka FSM and behavior-tree examples share `FrankaStackingSceneIO` and `PickPlaceController`; only the task policy differs. The UR10 example uses the same separation with its own controller sequences.

## Library-free FSM

Same 4-cube stacker demo as above, now with a state machine. The integer phase counter is replaced by named `PickPlacePhase` enum values. The `PickPlaceState` dataclass stores the active cube, destination, current phase, timing, and cached snapshots that recovery checks need. `FrankaStackingFSM` owns this state and returns a `PickPlaceDecision`. It has no scene or robot-controller access. `PickPlaceController` – the controller built above – evaluates completion of its previous command, runs the FSM, and hands the resulting phase to the container.

**`PickPlaceState`: active-transfer data.**

```python
@dataclass
class PickPlaceState:
    """State for one active cube transfer."""

    color: str
    destination: np.ndarray
    phase: PickPlacePhase
    phase_started: float
    settle_started: float | None = None
    pickup_position: np.ndarray | None = None
    cube_reference_xy: np.ndarray | None = None
    aborted: bool = False

    @property
    def holding(self) -> bool:
        return self.phase in {PickPlacePhase.LIFT, PickPlacePhase.TRANSPORT, PickPlacePhase.LOWER}
```

The eight enum values are `PRE_GRASP`, `APPROACH`, `GRASP`, `LIFT`, `TRANSPORT`, `LOWER`, `RELEASE`, and `RETRACT`. The controller uses the *live* cube pose while the robot approaches, then switches to the frozen `pickup_position` snapshot after the grasp.

**Eight-phase pick-and-place ring. Drop detection clears the active transfer while the robot holds a cube; pickup resync returns to `PRE_GRASP` if the cube moves during the approach.**

The reactive checks live at the top of `forward()`; they run *before* the regular phase dispatch:

**`forward()`: per-step reactive checks.**

```python
    def forward(self, observation: Observation, *, target_reached: bool, gripper_reached: bool) -> PickPlaceDecision:
        """Advance once from an observation and controller feedback."""
        if self._active is None:
            self._active = self._select_next_cube(observation)
            if self._active is None:
                return PickPlaceDecision(done=True)

        if self._cube_was_dropped(observation):
            print(f"[drop] {self._active.color} fell out of gripper, re-decide")
            self._active = None
            return PickPlaceDecision()

        self._restart_pickup_if_cube_moved(observation)
        self._advance_if_ready(observation, target_reached, gripper_reached)
        return self._decision()
```

Two per-tick reactive checks run here:

- **Drop detection**: if we’re holding a cube and the cube has drifted > 10 cm from the EE link, the gripper lost it. Clear the active task, let the next `forward()` re-decide. The controller emits a safe hold/open command.
- **Pickup resync**: if we’re approaching a cube that’s still on the ground (no `pickup_position` yet) and the cube has been pushed > 5 cm from where we initially saw it, return to `PRE_GRASP` so the descent re-aims from a clean start.

A third reactive check, **stack-validity check**, runs on each named phase advance rather than every tick:

**`_advance`: phase-boundary stack-health check.**

```python
    def _advance(self, observation: Observation, reason: str = "ok") -> None:
        active = self._active
        assert active is not None
        print(f"  [{active.color}] {active.phase.name.lower()} done ({reason})")
        if active.phase is PickPlacePhase.RETRACT:
            self._active = None
            return

        active.phase = self._NEXT_PHASE[active.phase]
        active.phase_started = observation.time
        active.settle_started = None
        if active.phase is PickPlacePhase.GRASP:
            active.pickup_position = observation.cube_positions[active.color].copy()
        if active.holding and not active.aborted and not self._stack_below_is_valid(active.color, observation):
            print(f"[abort] stack invalid below {active.color}, returning to spawn")
            active.destination = self._config.spawn_positions[active.color].copy()
            active.aborted = True
```

On each phase advance, if we’re holding a cube and any cube *below* it in the stack order has been displaced:

1. Retarget the destination to that cube’s spawn so the held cube is dropped safely.
2. After the active transfer finishes, `_select_next_cube()` picks up the displaced cube and re-stacks.

When `RETRACT` completes, the FSM clears `PickPlaceState` so the next `forward()` selects the next cube.

### Run it

**Linux**

```bash
./python.sh standalone_examples/tutorials/state_machine/franka_pick_place_fsm.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\tutorials\state_machine\franka_pick_place_fsm.py
```

Press Play in the viewport. Drag a cube while the robot is mid-stack to see the stack recovery path return the held cube before re-stacking.

## Behavior tree with py_trees

Same 4-cube stacker demo and `FrankaStackingSceneIO` backend, implemented as a [py_trees behavior tree](https://py-trees.readthedocs.io). Key concepts:

- **Tree of nodes.** Each leaf `Behaviour` returns `RUNNING`, `SUCCESS`, or `FAILURE` on every tick.
- **Composite nodes** (`Sequence`, `Selector`) decide which child to run next from those return values.
- **Blackboard**: a shared key-value store any node can read or write, used here for `pick_target`, `holding`, and `pickup_position`.

Two reusable leaf `Behaviour` classes cover the demo:

- `Phase` – all motion and gripper phases.
- `Action` – blackboard updates.

**Leaf Behaviour classes for motion and gripper actions.**

```python
class Phase(py_trees.behaviour.Behaviour):
    """Run one phase using the current observation and prior-command feedback."""

    def __init__(self, context: _Context, phase: PickPlacePhase, *, spawn: bool = False, drift: bool = False) -> None:
        super().__init__(phase.name.title())
        self.context = context
        self.phase = phase
        self.spawn = spawn
        self.drift = drift
        self.bb = py_trees.blackboard.Client(name=self.name)
        for key in ("pick_target", "holding", "pickup_position"):
            self.bb.register_key(key, access=py_trees.common.Access.READ)
            self.bb.register_key(key, access=py_trees.common.Access.WRITE)

    def initialise(self) -> None:
        """Reset phase timing."""
        self._started = self.context.observation.time
        self._settle_started: float | None = None
        self._anchor_xy: np.ndarray | None = None
        self._first_tick = True
        if self.phase is PickPlacePhase.GRASP:
            color = self.bb.pick_target
            self.bb.pickup_position = self.context.observation.cube_positions[color].copy()

    def update(self) -> py_trees.common.Status:
        """Emit the phase decision and report progress."""
        observation = self.context.observation
        color = self.bb.holding if self.spawn else self.bb.pick_target
        self._publish_decision(color)
        if self._pickup_target_drifted(observation, color):
            print(f"  [{self.name}] target drifted, restarting pickup")
            return S.FAILURE
        return S.SUCCESS if self._phase_finished(observation) else S.RUNNING

    def _publish_decision(self, color: str) -> None:
        destination = (
            self.context.config.spawn_positions[color] if self.spawn else self.context.config.stack_positions[color]
        )
        pickup = self.bb.pickup_position if self.bb.pickup_position is not None else None
        self.context.decision = PickPlaceDecision(
            phase=self.phase,
            color=color,
            destination=destination,
            pickup_position=pickup,
        )

    def _pickup_target_drifted(self, observation: Observation, color: str) -> bool:
        if not self.drift:
            return False
        current_xy = observation.cube_positions[color][:2]
        if self._anchor_xy is None:
            self._anchor_xy = current_xy.copy()
            return False
        return bool(np.linalg.norm(current_xy - self._anchor_xy) > self.context.config.cube_move_tolerance)

    def _phase_finished(self, observation: Observation) -> bool:
        elapsed = max(0.0, observation.time - self._started)
        if self.phase is PickPlacePhase.GRASP:
            return elapsed >= self.context.config.minimum_duration
        if self.phase is PickPlacePhase.RELEASE:
            return elapsed >= self.context.config.minimum_duration and self.context.gripper_reached

        if not self._first_tick and self.context.target_reached:
            if self._settle_started is None:
                self._settle_started = observation.time
        else:
            self._settle_started = None
        self._first_tick = False
        settled = (
            self._settle_started is not None
            and observation.time - self._settle_started >= self.context.config.settle_duration
        )
        short = self.phase in {
            PickPlacePhase.APPROACH,
            PickPlacePhase.LIFT,
            PickPlacePhase.TRANSPORT,
            PickPlacePhase.LOWER,
        }
        timeout = self.context.config.short_phase_timeout if short else self.context.config.phase_timeout
        if elapsed >= self.context.config.minimum_duration and settled:
            return True
        if elapsed >= timeout:
            print(f"  [{self.name}] timeout, advancing")
            return True
        return False


class Action(py_trees.behaviour.Behaviour):
    """Run one blackboard action."""

    def __init__(self, name: str, action: Callable[[], None]) -> None:
        super().__init__(name)
        self._action = action

    def update(self) -> py_trees.common.Status:
        """Run the action."""
        self._action()
        return S.SUCCESS
```

Each pick-and-place action is one leaf node in the tree. The composition lives in `build_tree`:

**`build_tree`: root Selector, recovery branches, normal flow.**

```python
def build_tree(context: _Context) -> py_trees.trees.BehaviourTree:
    """Build the reactive stacking tree."""
    bb = py_trees.blackboard.Client(name="stacking")
    for key in ("pick_target", "holding", "pickup_position"):
        bb.register_key(key, access=py_trees.common.Access.READ)
        bb.register_key(key, access=py_trees.common.Access.WRITE)
    bb.pick_target, bb.holding, bb.pickup_position = "", None, None

    phase = lambda value, **kwargs: Phase(context, value, **kwargs)
    action = lambda name, fn: Action(name, fn)

    def clear_dropped() -> None:
        bb.holding = None
        context.decision = PickPlaceDecision()

    pickup = py_trees.composites.Sequence(
        "Pickup",
        memory=True,
        children=[phase(PickPlacePhase.PRE_GRASP), phase(PickPlacePhase.APPROACH, drift=True)],
    )
    place = py_trees.composites.Sequence(
        "Place",
        memory=True,
        children=[
            phase(PickPlacePhase.LIFT),
            phase(PickPlacePhase.TRANSPORT),
            phase(PickPlacePhase.LOWER),
            phase(PickPlacePhase.RELEASE),
            phase(PickPlacePhase.RETRACT),
            action("ClearHolding", lambda: setattr(bb, "holding", None)),
        ],
    )
    normal = py_trees.composites.Sequence(
        "Normal",
        memory=True,
        children=[
            SelectNextCube(context, bb),
            pickup,
            phase(PickPlacePhase.GRASP),
            action("MarkHolding", lambda: setattr(bb, "holding", bb.pick_target)),
            place,
        ],
    )
    drop_recovery = py_trees.composites.Sequence(
        "DropRecovery",
        memory=True,
        children=[
            CubeDropped(context, bb),
            action("ClearDropped", clear_dropped),
        ],
    )
    stack_recovery = py_trees.composites.Sequence(
        "StackRecovery",
        memory=True,
        children=[
            StackBelowBroken(context, bb),
            phase(PickPlacePhase.LIFT, spawn=True),
            phase(PickPlacePhase.TRANSPORT, spawn=True),
            phase(PickPlacePhase.LOWER, spawn=True),
            phase(PickPlacePhase.RELEASE, spawn=True),
            phase(PickPlacePhase.RETRACT, spawn=True),
            action("ClearHolding", lambda: setattr(bb, "holding", None)),
        ],
    )
    root = py_trees.composites.Selector(
        "Root",
        memory=False,
        children=[AllStacked(context, bb), drop_recovery, stack_recovery, normal],
    )
    tree = py_trees.trees.BehaviourTree(root)
    tree.setup()
    return tree
```

The tree’s shape is the standard reactive-tree pattern:

- **Root** is a `Selector(memory=False)`. A `Selector` tries its children left-to-right and stops at the first one that returns `RUNNING` or `SUCCESS`; `memory=False` means it restarts from the leftmost child every tick instead of resuming where it left off. Recovery branches placed left of normal flow therefore win automatically the moment they activate.
- `Sequence` nodes (used inside the recovery branches and the `Pickup`, `Place`, and `Normal` subtrees) run their children left-to-right and fail as soon as one child fails. One `FAILURE` aborts the whole subtree, which lets us turn any leaf’s failure into a clean restart.
- `AllStacked` is the leftmost terminal condition.
- **Drop recovery** is the highest-priority recovery branch: `CubeDropped? -> ClearDropped`. The tree controller emits the safe hold/open command.
- **Stack recovery** sits between drop recovery and normal flow: `StackBelowBroken? -> drive to spawn, release`.
- **Normal flow** is the rightmost branch: `SelectNextCube` writes the blackboard target, then `Pickup`, `Grasp`, and `Place` run the transfer.

Each `Behaviour` declares which blackboard keys it reads and writes, so the data flow is explicit.

Cube-drift handling uses `Phase(drift=True)` as a normal-flow restart:

1. The cube moves past the drift threshold – leaf returns `FAILURE`.
2. Enclosing `Sequence` propagates the failure up.
3. Next tick the root `Selector` re-enters the normal branch from scratch, restarting the pickup.

**Behavior tree for the Franka stacker. Recovery branches sit left of normal flow so they preempt automatically when their conditions fire.**

### Run it

**Linux**

```bash
./python.sh standalone_examples/tutorials/state_machine/franka_pick_place_py_trees.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\tutorials\state_machine\franka_pick_place_py_trees.py
```

The console prints the unicode tree every 60 frames; watch the `[*]` status indicators move as branches activate.

## Behavior tree with Omniverse Behavior Tree

Omniverse Behavior Tree provides a Kit-native runtime, JSON descriptors, typed ports and blackboards, USD attachment, and a visual editor. In this example, two Frankas dismantle a six-cube pyramid and each build a three-cube stack. Python nodes handle robot actions and coordination, while one reusable JSON descriptor defines the task.

See the [Behavior Tree User Guide](https://docs.omniverse.nvidia.com/kit/docs/behavior-tree/latest/user-guide.html) for authoring and debugging, and the [API Reference](https://docs.omniverse.nvidia.com/kit/docs/behavior-tree/latest/api.html) for custom node libraries.

This example highlights five useful patterns:

- **Custom node library.** Python nodes use cuMotion RMPflow for motion and provide gripper control, cube reservation, task checks, and recovery. The `@node` decorator declares each node and its typed ports. The `on_tick` method returns `RUNNING`, `SUCCESS`, or `FAILURE`.
- **One shared descriptor.** `franka_pick_place.json` composes those nodes with `Selector`, `Sequence`, `Repeat`, and `Timeout`. Both Frankas run separate instances of this same file.
- **Local and shared blackboards.** Local variables hold each robot’s current cube, target paths, and recovery keys. `/BehaviorTreeBlackboard` holds cube reservations, the center-workspace lock, and placement counts shared by both robots. Motion and check ports bind to local paths in JSON; coordination nodes access shared state directly.
- **Reactive recovery.** Motion, gripper, and verification nodes set a per-robot flag when a cube moves or drops. A higher-priority branch uses `CheckBlackboard` in lower-priority abort mode to wait for the cube to settle, stage above its new pose, and retry the same reservation. Recovery retries nonconverging targets, logs a warning every five seconds, and resumes pickup when the cube becomes reachable.
- **USD-managed execution.** `BehaviorTreeAPI` on `/World/franka_left` and `/World/franka_right` links the JSON and shared blackboard. Pressing **Play** creates and ticks both instances; the Behavior Tree window shows their live status.

**`FrankaAcquireCube`: reserve shared work and populate local state.**

```python
@node(
    type="FrankaAcquireCube",
    doc="Atomically reserve the next pyramid cube and publish robot-local motion targets.",
    keywords=["franka", "coordination", "blackboard", "reservation"],
)
class FrankaAcquireCube(_FrankaNodeBase):
    """Reserve one shared cube and configure target Xforms for this robot."""

    def on_tick(self, context: IBehaviorActionNodeContext) -> NodeStatus:
        """Acquire the center-zone lock and reserve the next available cube."""
        if self._resolve_robot() is None:
            return self._status_while_resolving()

        shared = context.get_blackboard()
        local = _get_local_blackboard(context)
        if local is None:
            carb.log_error("[FrankaAcquireCube] Tree-local blackboard is unavailable")
            return NodeStatus.FAILURE

        robot_id = _get_robot_id(self.get_prim_path())
        current_cube = _get_local_string(local, "current_cube")
        center_owner = str(_blackboard_get(shared, "center_owner", "") or "")
        if center_owner and center_owner != robot_id:
            return NodeStatus.RUNNING

        selected_new_cube = not current_cube
        if selected_new_cube:
            cube_paths = _PYRAMID_CUBE_PATHS
            if robot_id == "right":
                cube_paths = tuple(_PYRAMID_CUBE_PATHS[index] for index in (0, 2, 1, 5, 4, 3))
            for cube_path in cube_paths:
                state_key = f"cube_state:{cube_path}"
                if _blackboard_get(shared, state_key, "available") == "available":
                    current_cube = cube_path
                    break
        if not current_cube:
            return NodeStatus.FAILURE

        placed_count = int(_blackboard_get(shared, f"placed_count:{robot_id}", 0))
        try:
            cube_position = RigidPrim(current_cube).get_world_poses()[0].numpy()[0]
            stack_y = -0.28 if robot_id == "left" else 0.28
            goal_position = np.asarray([0.46, stack_y, 0.025 + 0.05 * placed_count], dtype=np.float32)
            target_root = f"/World/Targets/{robot_id}"
            target_positions = {
                "approach_target": cube_position + np.asarray([0.0, 0.0, 0.20]),
                "grasp_target": cube_position + np.asarray([0.0, 0.0, 0.09]),
                "lift_target": np.asarray([cube_position[0], cube_position[1], 0.35]),
                "place_approach_target": goal_position + np.asarray([0.0, 0.0, 0.325]),
                "place_target": goal_position + np.asarray([0.0, 0.0, 0.125]),
                "retract_target": goal_position + np.asarray([0.0, 0.0, 0.325]),
                "object_goal": goal_position,
            }
            target_paths = {name: f"{target_root}/{name}" for name in target_positions}
            for name, position in target_positions.items():
                XformPrim(target_paths[name]).set_world_poses(positions=position)
        except (IndexError, RuntimeError, ValueError) as exc:
            carb.log_error(f"[FrankaAcquireCube] Failed to prepare targets for '{current_cube}': {exc}")
            return NodeStatus.FAILURE

        if selected_new_cube:
            shared[f"cube_state:{current_cube}"] = f"reserved:{robot_id}"
            shared["center_owner"] = robot_id
            local["current_cube"] = current_cube
        local["recovery_key"] = f"recovery_requested:{robot_id}"
        local["completion_key"] = f"stack_complete:{robot_id}"
        if local["completion_key"] not in shared:
            shared[local["completion_key"]] = False
        for name, target_path in target_paths.items():
            local[name] = target_path
        _set_pickup_reference(local, cube_position)
        shared[local["recovery_key"]] = False
        return NodeStatus.SUCCESS
```

**`FrankaRecoverCube`: move back above a moved or dropped cube.**

```python
@node(
    type="FrankaRecoverCube",
    doc="Restage above a cube that moved during pickup or fell from the gripper.",
    keywords=["franka", "manipulation", "recovery", "reactive"],
    ports=[
        value_port("movement_tolerance", 0.008),
        value_port("staging_height", 0.20),
        value_port("position_tolerance", 0.025),
        value_port("stable_duration", 0.20),
        value_port("warning_interval", 5.0),
        value_port("end_effector_yaw_degrees", 90.0),
    ],
)
class FrankaRecoverCube(_FrankaNodeBase):
    """Reactive recovery branch for moved or dropped reserved cubes."""

    def __init__(self) -> None:
        super().__init__()
        self._last_cube_position: np.ndarray | None = None
        self._stable_elapsed = 0.0
        self._warning_elapsed = 0.0
        self._motion_started = False

    def on_init(self, context: IBehaviorActionNodeContext) -> None:
        """Initialize recovery stability tracking."""
        super().on_init(context)
        self._last_cube_position = None
        self._stable_elapsed = 0.0
        self._warning_elapsed = 0.0
        self._motion_started = False

    def on_reset(self, reason: NodeResetReason) -> None:
        """Release robot state and reset recovery stability tracking."""
        super().on_reset(reason)
        self._last_cube_position = None
        self._stable_elapsed = 0.0
        self._warning_elapsed = 0.0
        self._motion_started = False

    def on_tick(self, context: IBehaviorActionNodeContext) -> NodeStatus:
        """Preempt the transfer and restage above the cube when recovery is needed."""
        robot = self._resolve_robot()
        if robot is None:
            return self._status_while_resolving()

        shared = context.get_blackboard()
        local = _get_local_blackboard(context)
        current_cube = _get_local_string(local, "current_cube")
        if local is None or not current_cube:
            return NodeStatus.FAILURE

        try:
            cube_position = RigidPrim(current_cube).get_world_poses()[0].numpy()[0]
        except (IndexError, RuntimeError, ValueError) as exc:
            carb.log_error(f"[FrankaRecoverCube] Failed to read recovery state for '{current_cube}': {exc}")
            return NodeStatus.FAILURE

        movement_tolerance = float(context.get_input("movement_tolerance"))
        recovery_key = _get_local_string(local, "recovery_key")
        recovery_requested = bool(_blackboard_get(shared, recovery_key, False)) if recovery_key else False
        if not recovery_requested:
            return NodeStatus.FAILURE

        robot_id = _get_robot_id(self.get_prim_path())
        center_owner = str(_blackboard_get(shared, "center_owner", "") or "")
        if center_owner and center_owner != robot_id:
            return NodeStatus.RUNNING

        warning_interval = float(context.get_input("warning_interval"))
        if warning_interval <= 0.0:
            carb.log_error("[FrankaRecoverCube] 'warning_interval' must be positive")
            return NodeStatus.FAILURE
        shared["center_owner"] = robot_id
        shared[f"cube_state:{current_cube}"] = f"reserved:{robot_id}"
        delta_time = context.get_delta_time()
        try:
            robot.open_gripper()
            if self._last_cube_position is None:
                self._last_cube_position = cube_position.copy()
                self._stable_elapsed = 0.0
            elif float(np.linalg.norm(cube_position - self._last_cube_position)) > movement_tolerance * 0.5:
                self._stable_elapsed = 0.0
                self._last_cube_position = cube_position.copy()
                self._motion_started = False
            else:
                self._stable_elapsed += delta_time

            _update_pick_targets(local, cube_position)
            staging_position = cube_position + np.asarray(
                [0.0, 0.0, float(context.get_input("staging_height"))], dtype=np.float32
            )
            XformPrim(str(local["approach_target"])).set_world_poses(positions=staging_position)
            orientation = _get_downward_orientation(robot, float(context.get_input("end_effector_yaw_degrees")))
            robot.move_to_pose(
                position=staging_position,
                orientation=orientation,
                delta_time=delta_time,
                reset=not self._motion_started,
            )
            self._motion_started = True
            current_position, _ = robot.get_tool_pose()
            position_error = float(np.linalg.norm(current_position[0] - staging_position))
        except (IndexError, RuntimeError, ValueError) as exc:
            carb.log_error(f"[FrankaRecoverCube] Failed to restage above '{current_cube}': {exc}")
            return NodeStatus.FAILURE

        stable_duration = float(context.get_input("stable_duration"))
        position_tolerance = float(context.get_input("position_tolerance"))
        if position_error > position_tolerance:
            self._warning_elapsed += delta_time
            if self._warning_elapsed >= warning_interval:
                carb.log_warn(
                    f"[FrankaRecoverCube] Motion to '{current_cube}' has not converged for "
                    f"'{robot_id}' after another {warning_interval:.2f} seconds; still trying"
                )
                self._warning_elapsed %= warning_interval
            return NodeStatus.RUNNING
        self._warning_elapsed = 0.0
        if self._stable_elapsed < stable_duration:
            return NodeStatus.RUNNING

        shared[recovery_key] = False
        self._last_cube_position = None
        self._stable_elapsed = 0.0
        self._warning_elapsed = 0.0
        self._motion_started = False
        return NodeStatus.FAILURE
```

The gripper uses physical contact, not a fixed joint, with a 90-degree wrist yaw for clearance. After pickup, `FrankaCalibratePlaceTargets` adjusts the place target from the measured cube pose. The center lock is released after lift, so one robot can transport while the other starts its next pickup.

The sample stage contains:

- `/World/Pyramid/*`: the six source cubes.
- `/World/Targets/left/*` and `/World/Targets/right/*`: target Xforms for each robot.
- `/BehaviorTreeBlackboard`: shared coordination state.

### Run it

1. Launch the Isaac Sim full application.
2. In the Content Browser, open `[Isaac Sim Assets Path]/Isaac/Samples/BehaviorTree/FrankaPickPlace/franka_pick_place.usd`. `[Isaac Sim Assets Path]` is the path to the [Isaac Sim Assets](Isaac_Sim_Assets.md).
3. Open **Window > Behavior > Behavior Tree** to inspect the descriptor. Use **Target Prim** to switch between `/World/franka_left` and `/World/franka_right`.
4. Press **Play**. The robots reserve and move cubes concurrently until each stack contains three cubes. Both trees finish with `SUCCESS`; the timeline continues playing.
5. Reload the USD to run the demo again from its initial state.

The sample asset folder also contains `franka_pick_place.json`. If you copy the USD elsewhere, copy the JSON with it or update the USD’s `omni:behavior:tree:descriptorFile` asset path.

## Declarative FSM

**Scenario**: a UR10 picks small KLT bins off a moving conveyor and stacks them onto a 3x3 single-layer pallet (9 positions). Bins spawn with a 50% chance of being upside-down; the FSM routes them through a flip-station jig before placing.

This demo uses the cuMotion `RmpFlowController` for end-effector target tracking. Each loop reads a `PalletizerObservation`, runs a `PalletizerController`, then applies its `PalletizerCommand` through `BinStackingContext`. The controller runs `PalletizerFSM` internally; the FSM returns `PalletizerDecision` values and never accesses prims, the articulation, the gripper API, or RMPflow directly.

How `transitions` works:

- The FSM is one Python list of `{trigger, source, dest}` rows.
- The library generates one method per trigger name on the model (`PalletizerFSM`). Calling `self.pick_done()` fires that transition.
- Two rows can share a trigger. A guard predicate (`conditions=` or `unless=`) picks the destination, keeping the routing in the table instead of an `if/else` in your step code.

**5 states + 6 transitions (two pairs share a trigger).**

```python
    _STATES = ["idle", "picking", "flipping", "placing", "done"]

    _TRANSITIONS = [
        {"trigger": "go_pick", "source": "idle", "dest": "picking"},
        {"trigger": "pick_done", "source": "picking", "dest": "flipping", "conditions": "needs_flip"},
        {"trigger": "pick_done", "source": "picking", "dest": "placing", "unless": "needs_flip"},
        {"trigger": "flip_done", "source": "flipping", "dest": "picking"},
        {
            "trigger": "place_done",
            "source": "placing",
            "dest": "done",
            "conditions": "placement_completes_stack",
        },
        {
            "trigger": "place_done",
            "source": "placing",
            "dest": "idle",
            "unless": "placement_completes_stack",
        },
    ]
```

The two shared-trigger pairs:

- `pick_done` from `picking` goes to `flipping` when the guard `needs_flip` returns `True` (bin came off the conveyor upside-down), otherwise to `placing`.
- `place_done` from `placing` goes to `done` when the guard `placement_completes_stack` returns `True`, otherwise back to `idle` for the next bin.

`model=self` attaches the generated trigger methods directly onto the FSM instance. `transitions` then picks up the following by name from `self`:

- **Guard predicates**: `needs_flip`, `placement_completes_stack`.

Define a method with the right name and it gets called at the right time.

**UR10 palletizing FSM. Edges labeled by trigger; the two pairs that share a trigger (`pick_done` and `place_done`) branch on a guard predicate.**

A state’s *work* (moving the arm, opening the gripper, waiting) is broken into a list of small sequential substeps. `PalletizerController` builds and runs the list selected by `PalletizerFSM`. This is the same separation as the Franka examples – the FSM chooses a state, and a controller turns it into motion – with a state-local substep list in place of a shared container:

- `_SubStateResult.done` advances the controller to the next substep.
- List exhausted -> the controller reports completion to the FSM.
- The FSM fires the matching trigger (for example, `pick_done`), and `Machine` follows the conditional edge to the next state.

**`_load_sequence_for_state`: controller sequences selected by the FSM.**

```python
    def _load_sequence_for_state(self, state: str, observation: PalletizerObservation) -> None:
        if state == "picking":
            pickup_wait = (
                _Wait(wait_time=1.0) if self._picking_after_flip else _Wait(wait_time=1.0, pause_conveyor_on_done=True)
            )
            lift = (
                TimedLift(height=0.3, duration=0.1)
                if observation.active_bin_needs_flip
                else _LiftToClearance(height=0.5)
            )
            self._sequence = [
                pickup_wait,
                ReachToPick(),
                _Wait(wait_time=1.0),
                CloseSuctionGripper(),
                lift,
            ]
        elif state == "flipping":
            self._sequence = [
                OrientToHome(),
                MoveToFlipStation(),
                OpenSuctionGripper(),
                _Wait(wait_time=0.25),
                ReleaseFlipStationBin(),
                OrientToHome(),
            ]
        elif state == "placing":
            self._sequence = [
                ReachToPlace(),
                _Wait(wait_time=0.5),
                OpenSuctionGripper(),
                TimedLift(height=0.1, duration=0.25),
                OrientToHome(),
            ]
        else:
            self._sequence = []
        self._sequence_index = 0
        if self._sequence:
            self._sequence[0].enter(observation)
```

All eight substeps are demo-local classes:

- `ReachToPick` / `ReachToPlace` – IK pose targets with approach corridors.
- `MoveToFlipStation` – fixed pose.
- `OrientToHome` – joint-space reset (see note below).
- `CloseSuctionGripper` / `OpenSuctionGripper` – gripper.
- `_Wait` – fixed delay.
- `TimedLift` – fixed-duration vertical lift.

The flipping and placing controller sequences compose the same primitives in different orders.

### Run it

**Linux**

```bash
./python.sh standalone_examples/tutorials/state_machine/ur10_palletizing_transitions.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\tutorials\state_machine\ur10_palletizing_transitions.py
```

## Choosing your approach

Start without a separate state-machine abstraction. If a few `if/elif` branches stay easy to read, that is all you need. Reach for a state machine once new steps and recovery cases make one controller class hard to maintain. From there, the right structure depends on how the logic branches:

- **Library-free FSM** for a fixed sequence of phases with a small, fixed set of reactive checks. Use an enum for named phases and a dataclass for active-transfer data so the per-tick code stays flat.
- `py_trees` when several recovery cases need to preempt normal flow in a clear priority order. The tree’s left-to-right shape encodes the priority.
- **Omniverse Behavior Tree** when the tree should be a reusable JSON/USD asset, run with the timeline, and be inspectable in the Behavior Tree UI. Robot operations still live in registered Python node classes.
- `transitions` when the state graph is small but branchy. Routing decisions live in the table instead of nested `if/else` in your step code.

These aren’t mutually exclusive: a production system might use `transitions` for the high-level task graph and a behavior tree (or library-free phase code) inside each state.

`py_trees` and Omniverse Behavior Tree are parallel authoring choices, not drop-in API replacements for each other. `py_trees` is Python-native and application-owned. Omniverse Behavior Tree is Kit-native, descriptor-driven, and attached to USD prims.

## Approach corridors and posture biasing

**Approach corridors** bend the end effector’s path along a chosen axis instead of cutting straight through obstacles.

- **Franka demos** use simple scene geometry, a looser convergence threshold, and a settle buffer.
- **Transitions demo** uses `MotionCommand.approach_params` and `shift_for_approach` to shape the approach path.

**Posture biasing** softly biases redundant-DOF arms toward a preferred joint posture. None of the demos use this directly:

- **Franka demos** are 7-DOF but do not set explicit posture targets; they only tune cuMotion’s c-space metric.
- **Transitions demo** is 6-DOF (no redundancy) and uses an explicit `joint_target` substep (`OrientToHome`) when a specific posture is needed.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: robot_simulation/index | (Deprecated) Robot Simulation -->

# (Deprecated) Robot Simulation

Tool Reference

This section retains legacy articulation and mobile robot controller references for existing projects. For new development, use [Robot Motion](Robot_Simulation.md) and the [experimental articulation API](Python_Scripting_and_Tutorials.md).

**Note**

The Articulation Controller and wheeled robot OmniGraph nodes documented in these references remain available. The deprecation of the legacy Python APIs does not deprecate those nodes.

## Legacy controllers and replacements

| Legacy reference | Current workflow |
| --- | --- |
| [Articulation Controller](Robot_Simulation.md) | Use `isaacsim.core.experimental.prims.Articulation` for joint position, velocity, and effort control. See [Robot Simulation Snippets](Python_Scripting_and_Tutorials.md). |
| [Mobile Robot Controllers](Robot_Simulation.md) | Use the [Controllers](Robot_Simulation.md) tutorials for differential-drive, Ackermann, and holonomic robots, or deploy controllers through [OmniGraph](Robot_Simulation.md). |
| [Robot Motion Generation](Robot_Simulation.md) | Use [cuMotion](Robot_Simulation.md) for collision-aware motion generation and [PINK](Robot_Simulation.md) for differential inverse kinematics. See the [migration guide](Release_Notes.md). |

## Current tools and simulation guidance

The following pages remain current. They are available through Robot Setup, Physics Simulation, Develop and Integrate, or the policy deployment tutorials. The deprecated label above applies to the legacy controller references, not these tools.

- [Virtual Gantry](Robot_Simulation.md) suspends a robot during bring-up and policy testing.
- [Surface Gripper](Robot_Simulation.md) models suction-style grasping.
- [Grasp Editor](Robot_Simulation.md) authors and tests grasps.
- [Reinforcement Learning Policies Examples](Robot_Simulation.md) deploys trained robot policies.
- [Simulation development tips](Development_Tools.md) covers performance, timing, and wheeled-robot friction.
- [Physics simulation tips](Physics.md) covers colliders and masses.
- [Gripper troubleshooting](Robot_Setup.md) covers grasping problems.
- [Robot Setup related concepts](Robot_Setup.md) links to simulation and Core API concepts.

---

<!-- page: robot_simulation/articulation_controller | Articulation Controller -->

# Articulation Controller

Tool Reference

**Deprecated**

This page documents the legacy `ArticulationController` / `SingleArticulation` / `ArticulationAction` Python API, which has been deprecated. For new development, use the `Articulation` class from `isaacsim.core.experimental.prims`. See [Robot Simulation Snippets](Python_Scripting_and_Tutorials.md) for end-to-end examples covering DOF position, velocity, and effort control, and the [Articulation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html#isaacsim.core.experimental.prims.Articulation) API reference for the full method list.

**The OmniGraph node at the end of this page is still fully supported**, and wraps the updated [Articulation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html#isaacsim.core.experimental.prims.Articulation) class.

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

usd_path = "/Path/To/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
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

usd_path = "/Path/To/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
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

If joint indices are not specified (`joint_indices` is `None`), the commands apply to all joints of the robot. A command value of `0.0` is a valid target and does not mean the joint is unactuated.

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
    usd_path = get_assets_root_path() + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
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
    usd_path = get_assets_root_path() + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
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
| **positionCommand** | Desired joint positions in stage units for prismatic joints or radians for revolute joints. Leave empty if not using position control |
| **velocityCommand** | Desired joint velocities in stage units/s for prismatic joints or rad/s for revolute joints. Leave empty if not using velocity control |
| **effortCommand** | Desired joint efforts/torques. Leave empty if not using effort control |
| **positionScale**, **velocityScale**, **effortScale** | Optional `double[]` multipliers for the corresponding command. Empty means a scale of 1 |
| **positionOffset**, **velocityOffset**, **effortOffset** | Optional `double[]` offsets added after scaling. Empty means an offset of 0 |
| **positionLimit**, **velocityLimit**, **effortLimit** | Optional `double[]` bounds applied after scaling and offset. Empty means no bounds |

### Usage Guidelines

**Important**

**Parameter Validation**: Ensure joint commands match the order and number of joint indices or joint names. With neither selection specified, provide a command for every joint; scalar commands can also broadcast to all joints. An explicit selection requires one command value per selected joint.

**Note**

**Control Method Limitation**: A joint can only be controlled by one method at a time. For example, a joint cannot be controlled by both position and effort commands simultaneously.

### Scale, Offset, and Limits

Use these optional inputs to convert upstream commands into joint units and constrain them before they reach the robot. For each active command channel, the node applies `command * scale + offset`, then clips the result to the configured bounds. Leaving all three settings empty preserves the existing command behavior. These settings affect only the OmniGraph node; they do not change the standalone Python articulation setters.

Let `N` be the number of selected joints, or the articulation’s total joint count when no selection is specified. Scale and offset accept one value shared by all selected joints or `N` values in selection order. Scale is dimensionless; offset and limit values use the corresponding command’s units, such as radians for revolute positions and newton-meters for revolute efforts using force drives. When any setting is configured and no joints are explicitly selected, the command must contain either one value or one value per joint. A scalar command is expanded to all joints before applying per-joint settings.

The length of a limit array determines its meaning:

| Number of values | Meaning |
| --- | --- |
| 0 | No bounds |
| 1 | A shared symmetric magnitude bound: `[L]` clips every selected joint to `[-L, L]` |
| `N` | Per-joint symmetric magnitude bounds: `[L0, L1, ...]` |
| `2N` | Per-joint lower/upper pairs: `[lower0, upper0, lower1, upper1, ...]` |

For two selected joints, a two-value limit array means two symmetric bounds, not a shared lower/upper pair. To use the same asymmetric interval for several joints, repeat its lower/upper pair for each joint. Symmetric bounds must be nonnegative; positive infinity leaves a joint unbounded. Lower/upper pairs must be ordered and may use negative or positive infinity for an unbounded side. Scale and offset values must be finite, and limits must not contain NaN. An infinite bound does not permit an infinite target: whenever any setting is configured, the result after clipping must be finite. An infinite command is accepted only if the affine transformation and clipping produce a finite target.

A NaN command entry means “leave this joint unchanged”. The node skips it and the matching scale, offset, and bounds before performing the arithmetic. Per-joint settings still refer to the original selection order, including skipped joints. An empty command ignores that channel’s settings. Settings persist when playback stops and starts.

All active channels are validated before any targets are written. Invalid settings, or a clipped result that cannot be represented as a finite 32-bit backend target, reject the whole update and produce an error identifying the input and robot path. Commands with all settings empty retain the existing NaN filtering and infinity handling.

For example, a torque-controlled robot with four selected revolute joints can use different actuator ratings:

```text
jointIndices = [0, 1, 2, 3]
effortCommand = [2.0, -2.0, 2.0, -2.0]
effortScale = [50.0, 50.0, 200.0, 200.0]
effortLimit = [60.0, 60.0, 240.0, 240.0]
```

The resulting effort commands are `[60.0, -60.0, 240.0, -240.0]` newton-meters. For two selected revolute joints with asymmetric position ranges, use lower/upper pairs:

```text
jointIndices = [1, 3]
positionCommand = [-3.0, 3.0]
positionOffset = [0.5]
positionLimit = [-1.0, 2.0, -0.5, 1.5]
```

After adding the offset and clipping, the position targets are `[-1.0, 1.5]` radians. These configured bounds are independent of USD drive limits; the node does not infer actuator ratings from the robot.

### Example Usage

For a complete example of the articulation controller OmniGraph node in action, see the `mock_robot_rigged` asset in the Content Browser at **Isaac Sim > Samples > Rigging > MockRobot > mock_robot_rigged.usd**.

---

<!-- page: robot_simulation/mobile_robot_controllers | Mobile Robot Controllers -->

# Mobile Robot Controllers

Tool Reference

**Note**

This page covers legacy mobile robot controller interfaces. For new development, use the [Controllers](Robot_Simulation.md) tutorials for differential-drive, Ackermann, and holonomic robots. For action graphs, see [Controller deployment using OmniGraph](Robot_Simulation.md).

## Differential controller

The differential controller uses the speed differential between the left and right wheels to control the robot’s linear and angular velocity. The differential robot enables the robot to turn in place and is used in the Clearpath Dingo-D (DD100) robot.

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
jetbot_asset_path = assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda"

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

### Wheel geometry

The controller derives one no-slip direction for each wheel from its pose and mecanum angle. Express all wheel poses and vectors below in the wheel-geometry reference frame. This is the frame in which `wheel_positions` and `wheel_orientations` are expressed; `HolonomicRobotUsdSetup` uses the `com_prim_path` frame.

For wheel \(i\):

- \(R_i\) is the rotational part of the pose of wheel \(i\) relative to the wheel-geometry reference frame.
- \(s_i = \operatorname{normalize}(R_i\,\mathtt{wheel\_axis})\) is the positive wheel spin axis. Positive wheel speed follows the right-hand rule about \(s_i\).
- \(n = \operatorname{normalize}(\mathtt{up\_axis})\) is the positive up and yaw axis.
- \(d_i = \operatorname{normalize}(s_i \times n)\) is the positive rolling direction of the wheel disc.

The Python input `mecanum_angles[i]` and OmniGraph input `mecanumAngles[i]` are \(\beta_i\), in degrees. \(\beta_i\) is the right-handed angle about \(n\) from \(-s_i\) to the roller’s long axis \(a_i\). At the ground contact, \(a_i\) is also the no-slip direction. Equivalently,

\[\begin{split}\gamma_i &= \beta_i - 90^\circ, \\ a_i &= \operatorname{Rot}(n, \gamma_i)d_i,\end{split}\]

where \(\operatorname{Rot}(n, \gamma_i)\) is a right-handed rotation about \(n\). Therefore, \(\beta_i=90^\circ\) gives \(a_i=d_i\), while \(45^\circ\) and \(135^\circ\) describe the two mecanum handednesses.

A free-spinning roller axis has no distinguished end. Interpret \(\beta_i\) modulo \(180^\circ\) in the range \([0^\circ,180^\circ)\); for example, \(-135^\circ\) and \(45^\circ\) describe the same roller geometry.

Define these directions at the roller that is *at the bottom of the wheel and touching the ground*. The figure shows a ground-plane projection of that same bottom-contact roller, not a roller at the top of the wheel.

**The mecanum angle is defined at the wheel’s bottom-contact roller.**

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
| mecanumAngles | Mecanum roller-axis angles in degrees, interpreted modulo 180 degrees |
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
kaya_asset_path = assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Kaya/kaya.usda"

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
| invertSteering | Set to true for rear-wheel-steered robots such as forklifts, where the steering joints actuate the rear axle and the front wheels stay fixed in heading |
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
leatherback_asset_path = assets_root_path + "/Isaac/Robots_Multiphysics/NVIDIA/Leatherback/leatherback.usda"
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
desired_steering_angle = 0.3  # rad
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

**Leatherback driven with front-wheel steering.**

### Rear-wheel steering

Use `invert_steering=True` when the robot steers with its *rear* wheels, not its front wheels. This mode is intended for rear-steered vehicles such as forklifts: the front wheels stay fixed in heading, and the rear axle carries the steering joints. The controller still takes the same speed and steering-angle commands as in the front-steering case.

The example uses an Isaac Sim ForkliftC asset with rear rotator joints, a wheel base of 1.65 m, track width of 1.05 m, front wheel radius of 0.325 m, and rear wheel radius of 0.255 m.

```python
# Ackermann steering example for rear-wheel-steered robots (for example, a forklift).
# Set invert_steering=True when the rear axle carries the steering joints.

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
forklift_asset_path = assets_root_path + "/Isaac/Robots/IsaacSim/ForkliftC/forklift_c.usd"
forklift_prim_path = "/World/Forklift"

stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)
stage_utils.add_reference_to_stage(
    usd_path=assets_root_path + "/Isaac/Environments/Grid/default_environment.usd",
    path="/World/ground",
)
dome_light = DomeLight("/World/DomeLight")
dome_light.set_intensities(500)
stage_utils.add_reference_to_stage(usd_path=forklift_asset_path, path=forklift_prim_path)

my_forklift = Articulation(forklift_prim_path)

# Rear steering joints (position control) and all four wheels (velocity control).
steering_joint_names = [
    "left_rotator_joint",
    "right_rotator_joint",
]
wheel_joint_names = [
    "left_front_wheel_joint",
    "right_front_wheel_joint",
    "left_back_wheel_joint",
    "right_back_wheel_joint",
]

steering_dof_indices = my_forklift.get_dof_indices(steering_joint_names)
wheel_dof_indices = my_forklift.get_dof_indices(wheel_joint_names)

wheel_base = 1.65
track_width = 1.05
front_wheel_radius = 0.325
back_wheel_radius = 0.255
desired_forward_vel = 1.5  # m/s
desired_steering_angle = 0.3  # rad
acceleration = 0.0
steering_velocity = 0.0
dt = 0.0

controller = AckermannController(
    wheel_base=wheel_base,
    track_width=track_width,
    front_wheel_radius=front_wheel_radius,
    back_wheel_radius=back_wheel_radius,
    invert_steering=True,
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
        my_forklift.set_dof_position_targets(
            joint_positions,
            dof_indices=steering_dof_indices,
        )
        my_forklift.set_dof_velocity_targets(
            joint_velocities,
            dof_indices=wheel_dof_indices,
        )
    if args.test and step_count >= max_test_steps:
        break

app_utils.stop()
simulation_app.close()
```

**ForkliftC turning with `invert_steering=True`.**

---

<!-- page: manipulators/motion_generation_overview | Motion Generation (Deprecated) -->

# Motion Generation (Deprecated)

Tool Reference

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features.

Lula is a high-performance motion generation library for robotic manipulation. RMPflow provides real-time, reactive local policies to guide a robot manipulator to a task space target while avoiding dynamic obstacles. A suite of Rapidly-exploring Random Tree (RRT) algorithms, including RRT-Connect and JT-RRT, deliver global planning solutions in static environments. Additionally, the trajectory generation tools in Lula provide time-optimal trajectories for paths described as a series of c-space and task-space moves. Finally, Lula provides interfaces to the performant forward and inverse kinematic solvers underpinning the higher-level motion generation tools.

NVIDIA Isaac Sim also interfaces with [cuRobo](https://curobo.org), a high-performance, GPU-accelerated robotics motion generation library that adds additional features to NVIDIA Isaac Sim such as batched collision-free inverse kinematics, collision-free motion planning, and reactive control in the presence of obstacles represented as meshes or Nvblox maps. For more information, see the [cuRobo tutorial](Robot_Simulation.md).

## Examples

**Interactive Examples**

To locate the interactive examples, go to **Window > Browsers > Robotics Examples** and open the **Robotics Examples** tab if it is not already open. Select one of the following examples from the browser, then use the controls on the right side of the browser window to run it.

- Franka Follow Target Example: **Manipulation > Follow Target (cuMotion)**
- UR10 Follow Target Example: **Manipulation > Follow Target (UR10)**
- UR10 Palletizing Example: **Manipulation > UR10 Palletizing**
- RoboFactory Example: **Multi-Robot > RoboFactory**
- RoboParty Example: **Multi-Robot > RoboParty**
- cuMotion Examples: **Motion Generation > cuMotion**
- PINK Examples (Linux x86_64 only): **Motion Generation > PINK**

**Note**

Pressing **STOP**, then **PLAY** in this workflow might not reset the world properly. Use the **RESET** button instead.

**Standalone Examples**

To run a standalone example, navigate to your `<isaac_sim_root_dir>`, then use `./python.sh` for Linux or `python.bat` for Windows to run the example scripts listed here.

- Follow Target with RMPflow (Franka): `standalone_examples/api/isaacsim.robot_motion.examples/manipulation/follow_target.py --robot franka`
- Follow Target with RMPflow (UR10): `standalone_examples/api/isaacsim.robot_motion.examples/manipulation/follow_target.py --robot ur10`

For wheeled-robot control examples, see [Controllers](Robot_Simulation.md).

---

<!-- page: manipulators/concepts/index | Motion Generation -->

# Motion Generation

Tool Reference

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

<!-- page: manipulators/manipulators_robot_description_editor | Lula Robot Description and XRDF Editor -->

# Lula Robot Description and XRDF Editor

Tool Reference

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

Open the **Robot Description Editor** from **Tools > Robotics > cuMotion/Lula Robot Description Editor**. To get started, open the USD file of your chosen robot and click the **Play** button on the main simulation toolbar.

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

Tool Reference

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

This tutorial shows how the [RMPflow](Robot_Simulation.md) class in the [Motion Generation](Robot_Simulation.md) can be used to generate smooth motions to reach task-space targets while avoiding dynamic obstacles. This tutorial demonstrates how:

- `RmpFlow` can be directly instantiated and used to generate motions using a custom robot description file
- `RmpFlow` can be loaded and used on supported robots
- built-in debugging features can improve easy of use and integration

## Getting Started

**Prerequisites**

- Complete the [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md) tutorial prior to beginning this tutorial.

To follow along with the tutorial, run your Isaac Sim 6.0 instance. Then open **Window > Extensions**, search for **Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the *isaacsim.robot_motion.motion_generation.examples* extension, there is a fully functional example of RMPflow including following a target, world awareness, and a debugging option. The sections of this tutorial build up the file `scenario.py` from basic functionality to the completed code.

Each example in this extension keeps its code in two main files. `ui_builder.py` builds the example panel: a **World Controls** frame with **LOAD** and **RESET** buttons, and a **Run Scenario** frame with a **RUN**/**STOP** button. `scenario.py` contains the example logic that `ui_builder.py` calls: **LOAD** creates the world and calls `load_example_assets()` and then `setup()`, **RESET** calls `reset()`, and while **RUN** is active, `update(step)` is called on every physics step until you press **STOP**.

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
        path_to_robot_usd = (
            get_assets_root_path() + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
        )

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
        path_to_robot_usd = (
            get_assets_root_path() + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
        )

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
        path_to_robot_usd = (
            get_assets_root_path() + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
        )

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
        path_to_robot_usd = (
            get_assets_root_path() + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
        )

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

Tool Reference

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

This tutorial shows how the [Lula RRT](Robot_Simulation.md) class in the [Motion Generation](Robot_Simulation.md) extension can be used to produce a collision free path from a starting configuration space (c-space) position to a c-space or task-space target.

## Getting Started

**Prerequisites**

- Complete the [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md) tutorial prior to beginning this tutorial.
- You can reference the Lula Robot Description Editor to understand how to generate your own robot_description.yaml file to be able to use RRT on unsupported robots.

To follow along with the tutorial, run your Isaac Sim 6.0 instance. Then open **Window > Extensions**, search for **Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the *isaacsim.robot_motion.motion_generation.examples* extension, there is a fully functional example of RRT being used to plan to a task-space target. The sections of this tutorial build up the file `scenario.py` from basic functionality to the completed code.

Each example in this extension keeps its code in two main files. `ui_builder.py` builds the example panel: a **World Controls** frame with **LOAD** and **RESET** buttons, and a **Run Scenario** frame with a **RUN**/**STOP** button. `scenario.py` contains the example logic that `ui_builder.py` calls: **LOAD** creates the world and calls `load_example_assets()` and then `setup()`, **RESET** calls `reset()`, and while **RUN** is active, `update(step)` is called on every physics step until you press **STOP**.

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

You can reference the `docstring` to the function `RRT.set_param()` in our [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/deprecated/isaacsim.robot_motion.motion_generation/docs/index.html) for a description of each parameter.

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
        path_to_robot_usd = (
            get_assets_root_path() + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
        )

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

The `PathPlannerVisualizer` class is called a “Visualizer” because it is only meant to give a visualization of an output plan, but it is not likely to be useful beyond this. By densely linearly interpolating an `RRT` plan, the resulting trajectory is far from time-optimal or smooth. To follow a plan in a more theoretically sound way, the output of `RRT` can be combined with the `LulaTrajectoryGenerator`.

## Summary

This tutorial reviews using the `RRT` class to generate a collision-free path through an environment from a starting position to a task-space target.

### Further Learning

To understand the motivation behind the structure and usage of `RRT` in NVIDIA Isaac Sim, reference the [Motion Generation](Robot_Simulation.md) page.

---

<!-- page: manipulators/manipulators_lula_kinematics | Lula Kinematics Solver -->

# Lula Kinematics Solver

Tool Reference

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

This tutorial shows how the [Lula Kinematics Solver](Robot_Simulation.md) class is used to compute forward and inverse kinematics on a robot in NVIDIA Isaac Sim.

## Getting Started

**Prerequisites**

- Complete the [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md) tutorial prior to beginning this tutorial.
- You can reference the [Lula Robot Description and XRDF Editor](Robot_Simulation.md) to understand how to generate your own *robot_description.yaml* file to be able to use `LulaKinematicsSolver` on unsupported robots.

To follow along with the tutorial, run your Isaac Sim 6.0 instance. Then open **Window > Extensions**, search for **Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the *isaacsim.robot_motion.motion_generation.examples* extension, there is a fully functional example using a `LulaKinematicsSolver` to track a task-space target. The sections of this tutorial build up the file `scenario.py` from basic functionality to the completed code.

Each example in this extension keeps its code in two main files. `ui_builder.py` builds the example panel: a **World Controls** frame with **LOAD** and **RESET** buttons, and a **Run Scenario** frame with a **RUN**/**STOP** button. `scenario.py` contains the example logic that `ui_builder.py` calls: **LOAD** creates the world and calls `load_example_assets()` and then `setup()`, **RESET** calls `reset()`, and while **RUN** is active, `update(step)` is called on every physics step until you press **STOP**.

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
        path_to_robot_usd = (
            get_assets_root_path() + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
        )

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

Tool Reference

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features over Lula.

This tutorial explores how the [Lula Trajectory Generator](Robot_Simulation.md) in the [Motion Generation](Robot_Simulation.md) extension can be used to create both task-space and c-space trajectories that can be easily applied to a simulated robot `Articulation`.

## Getting Started

**Prerequisites**

- Complete the [Adding a Manipulator Robot](Python_Scripting_and_Tutorials.md) tutorial prior to beginning this tutorial.
- You can reference the [Lula Robot Description and XRDF Editor](Robot_Simulation.md) to understand how to generate your own `robot_description.yaml` file to be able to use the [Lula Trajectory Generator](Robot_Simulation.md) on unsupported robots.

To follow along with the tutorial, run your Isaac Sim 6.0 instance. Then open **Window > Extensions**, search for **Motion Generation Examples** (`isaacsim.robot_motion.motion_generation.examples`), and enable it. If you cannot find it, remove `@feature` from the Extensions search bar and search again. Within the *isaacsim.robot_motion.motion_generation.examples* extension, there an example of the `LulaTaskSpaceTrajectorygenerator` and `LulaCSpaceTrajectoryGenerator` being used to generate trajectories connecting specified c-space and task-space points. The sections of this tutorial build up the file `scenario.py` from basic functionality to the completed code.

Each example in this extension keeps its code in two main files. `ui_builder.py` builds the example panel: a **World Controls** frame with **LOAD** and **RESET** buttons, and a **Run Scenario** frame with a **RUN**/**STOP** button. `scenario.py` contains the example logic that `ui_builder.py` calls: **LOAD** creates the world and calls `load_example_assets()` and then `setup()`, **RESET** calls `reset()`, and while **RUN** is active, `update(step)` is called on every physics step until you press **STOP**.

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
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots_Multiphysics/UniversalRobots/ur10/ur10.usda"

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
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots_Multiphysics/UniversalRobots/ur10/ur10.usda"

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
        path_to_robot_usd = get_assets_root_path() + "/Isaac/Robots_Multiphysics/UniversalRobots/ur10/ur10.usda"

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

Tool Reference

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

Tool Reference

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

<!-- page: robot_simulation/ext_isaacsim_robot_policy_example | Reinforcement Learning Policies Examples in Isaac Sim -->

# Reinforcement Learning Policies Examples in Isaac Sim

## About

The isaac_sim_policy_example Extension is a framework and has a set of helper functions to deploy Isaac Lab Reinforcement Learning Policies in Isaac Sim. For details for training and building the policy in Isaac Sim, visit [deploying policy in Isaac Sim](Isaac_Lab.md).

This Extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.robot.policy.examples`. To run examples below activate **Window** > **Browsers** > **Robotics Examples** which will open the `Robotics Examples` tab.

## Physics Engines and Sim-to-Sim Transfer

Isaac Sim supports PhysX and Newton physics backends. These examples select the policy, environment configuration, and actuator implementation that match the active engine. Select the physics engine before loading an example. To change engines, stop and reload the example so its robot and controller are reconstructed for the new backend.

**Note**

Newton support is experimental and less mature than the default PhysX backend. In these policy examples, Newton is currently supported for Unitree H1, Boston Dynamics Spot, Unitree Go2, and ANYmal C. The Pollen Robotics MicroDuck navigation example runs on Newton only. The Franka policy example is not currently supported with Newton.

Running a policy trained with one physics engine on another is known as sim-to-sim policy transfer. Cross-engine evaluation can expose differences in dynamics, contacts, actuator behavior, and joint or link ordering. Observation and action remapping or engine-specific asset and configuration tuning may be required; successful execution with one backend does not guarantee identical behavior with another.

For backend setup and compatibility details, see [Newton Physics Backend](Physics.md). For the cross-engine policy workflow, see [Sim-to-Sim Policy Transfer in Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/experimental-features/newton-physics-integration/sim-to-sim.html).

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

### Pollen Robotics MicroDuck Goal Navigation Example

1. The Pollen Robotics MicroDuck navigation example can be accessed by creating an empty stage.
2. Open the example menu using **Robotics Examples** > **POLICY** > **MicroDuck Navigation**.
3. Press **LOAD** to open the scene. The example switches the physics engine to Newton and restores the previous engine when the stage or the example window closes.

This example uses a MicroDuck Flat Terrain Velocity Policy trained in Isaac Lab to control the biped’s locomotion. A goal navigator built on the [Motion Generation API](Robot_Simulation.md) plans a path around the props and turns each waypoint into a velocity command. It recovers from falls and stalls, and restarts the robot when recovery fails.

Controls:

- Set Goal: click the floor. Goals inside a prop or outside the walkable area are rejected.
- **Goal Preset**: select a predefined goal.
- **RESTART**: respawn the robot at its start pose.
- The status line shows the navigation mode, the distance to the goal, the number of restarts, and any navigation notice, such as why a goal was rejected.
- If the policy fails, the status line asks you to press **RESTART** or **RESET**.

### Franka Panda Open Drawer Example

1. The Franka Panda Open Drawer example can be accessed by creating a empty stage.
2. Open the example menu using **Robotics Examples** > **POLICY** > **Franka**.
3. Press **LOAD** to open the scene.

This example uses the Franka Open Drawer Policy trained in Isaac Lab to control the robot’s arm. The robot opens the drawer and holds it open until the scene resets. The reset interval is the selected policy’s configured episode duration in simulation time, not wall-clock time.

## Policies Files

The policies used in the examples are trained in Isaac Lab. Franka policy paths below are relative to `Isaac/Samples/Policies` in the configured asset collection; the other policies are available at the linked URLs:

|  |  |  |
| --- | --- | --- |
| Name | Policy | Parameters |
| H1 Flat Terrain Policy (PhysX) | [H1 Flat Terrain Policy (PhysX)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/h1/physx_policy.pt) | [H1 Flat Terrain Policy (PhysX) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/h1/physx_env.yaml) |
| H1 Flat Terrain Policy (Newton) | [H1 Flat Terrain Policy (Newton)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/h1/newton_policy.pt) | [H1 Flat Terrain Policy (Newton) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/h1/newton_env.yaml) |
| Spot Flat Terrain Policy (PhysX) | [Spot Flat Terrain Policy (PhysX)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/Spot_Policies/physx_policy.pt) | [Spot Flat Terrain Policy (PhysX) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/Spot_Policies/physx_env.yaml) [Spot Flat Terrain Policy Network Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/Spot_Policies/agent.yaml) |
| Spot Flat Terrain Policy (Newton) | [Spot Flat Terrain Policy (Newton)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/Spot_Policies/newton_policy.pt) | [Spot Flat Terrain Policy (Newton) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/Spot_Policies/newton_env.yaml) |
| ANYmal C Flat Terrain Policy (PhysX) | [ANYmal C Flat Terrain Policy (PhysX)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/Anymal_Policies/anymal_policy.pt) | [ANYmal C Flat Terrain Policy (PhysX) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/Anymal_Policies/anymal_env.yaml) [ANYmal C Flat Terrain Policy Network Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/Anymal_Policies/agent.yaml) |
| ANYmal C Flat Terrain Policy (Newton) | [ANYmal C Flat Terrain Policy (Newton)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/Anymal_Policies/anymal_newton_policy.pt) | [ANYmal C Flat Terrain Policy (Newton) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/Anymal_Policies/anymal_newton_env.yaml) |
| Franka Panda Open Drawer Policy (PhysX) | `Franka_Policies/Open_Drawer_Policy/physx_policy.onnx` (also `physx_policy.pt`) | `physx_env.yaml` and `physx_IO_descriptors.yaml` in the same folder |
| Franka Panda Open Drawer Policy (Newton) | `Franka_Policies/Open_Drawer_Policy/newton_policy.onnx` (also `newton_policy.pt`) | `newton_env.yaml` and `newton_IO_descriptors.yaml` in the same folder |
| Go2 Flat Terrain Policy (PhysX) | [Go2 Flat Terrain Policy (PhysX)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/go2/physx_policy.pt) | [Go2 Flat Terrain Policy (PhysX) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/go2/physx_env.yaml) |
| Go2 Flat Terrain Policy (Newton) | [Go2 Flat Terrain Policy (Newton)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/go2/newton_policy.pt) | [Go2 Flat Terrain Policy (Newton) Environment Parameters](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/Samples/Policies/go2/newton_env.yaml) |
| MicroDuck Flat Terrain Velocity Policy (Newton) | [MicroDuck Flat Terrain Velocity Policy (Newton)](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/IsaacContrib-Velocity-Flat-MicroDuck_recovery_newtonmjwarp_none_rsl_rl.pt) | Environment parameters are generated by the example, which also converts the RSL-RL checkpoint to TorchScript when it first loads. |

**Note**

The policies can also be downloaded directly from the Content Browser by right clicking the policy and selecting `Download`.

**Warning**

The example policies uses separate robots for physx and newton, depending on the physics engine selected initially. Switching the physics engine will require the robot to be respawned.

## API Documentation

See the [API documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.robot.policy.examples/docs/index.html) for complete usage information.

## Standalone Examples

**Note**

Each standalone example except `microduck_navigation_standalone.py` accepts `--device cpu` or `--device cuda` and `--engine physx` or `--engine newton`. They use PhysX and CUDA by default. The MicroDuck example always uses Newton and CUDA.

The robot-specific locomotion examples are not interactive: each drives a scripted, closed loop of base-frame velocity commands and renders the commanded course beside the path the robot actually travels. The MicroDuck example instead visits a scripted sequence of goals. For keyboard-driven locomotion or click-to-place goals, use the interactive examples in the **Robotics Examples** browser.

Run the standalone commands from your Isaac Sim installation directory.

**h1_standalone.py**

- In this standalone example, a flat terrain policy controls a Unitree H1 through a scripted sequence.

  Set `--num-robots` to the number of robots. Set `--env-url` to a path starting from the Isaac Sim asset root, including the leading forward slash. Keep forward slashes in the asset path on both platforms.

  The command below spawns five robots on a flat grid.

  **Linux**

  ```bash
  ./python.sh standalone_examples/api/isaacsim.robot.policy.examples/h1_standalone.py --num-robots 5 --env-url /Isaac/Environments/Grid/default_environment.usd
  ```

  **Windows PowerShell**

  ```powershell
  .\python.bat standalone_examples\api\isaacsim.robot.policy.examples\h1_standalone.py --num-robots 5 --env-url /Isaac/Environments/Grid/default_environment.usd
  ```

**spot_standalone.py**

- This standalone example demonstrates a Boston Dynamics Spot controlled by a flat terrain policy, following a set of predetermined command sequences. It may be run via the following command:

  **Linux**

  ```bash
  ./python.sh standalone_examples/api/isaacsim.robot.policy.examples/spot_standalone.py
  ```

  **Windows PowerShell**

  ```powershell
  .\python.bat standalone_examples\api\isaacsim.robot.policy.examples\spot_standalone.py
  ```

**anymal_standalone.py**

- This standalone example demonstrates an ANYmal C robot that is controlled by a neural network policy. The rough terrain policy was trained in Isaac Lab and takes as input the state of the robot, the commanded base velocity, and the surrounding terrain and outputs joint position targets. The example may be run via the following command:

  **Linux**

  ```bash
  ./python.sh standalone_examples/api/isaacsim.robot.policy.examples/anymal_standalone.py
  ```

  **Windows PowerShell**

  ```powershell
  .\python.bat standalone_examples\api\isaacsim.robot.policy.examples\anymal_standalone.py
  ```

**cartpole_standalone.py**

- This standalone example demonstrates a cartpole balanced by a policy trained in Isaac Lab. The policy observes no command channel, so the example steps it without one and the cart keeps the pole upright indefinitely. It may be run via the following command:

  **Linux**

  ```bash
  ./python.sh standalone_examples/api/isaacsim.robot.policy.examples/cartpole_standalone.py
  ```

  **Windows PowerShell**

  ```powershell
  .\python.bat standalone_examples\api\isaacsim.robot.policy.examples\cartpole_standalone.py
  ```

**microduck_navigation_standalone.py**

- This standalone example demonstrates a Pollen Robotics MicroDuck walking to five goals in order through a cluttered warehouse corner. A Motion Generation goal navigator plans around the props and drives the Isaac Lab velocity policy. Each goal has a 45-second simulated time limit; after a timeout, the robot moves to the next goal. It may be run via the following command:

  **Linux**

  ```bash
  ./python.sh standalone_examples/api/isaacsim.robot.policy.examples/microduck_navigation_standalone.py
  ```

  **Windows PowerShell**

  ```powershell
  .\python.bat standalone_examples\api\isaacsim.robot.policy.examples\microduck_navigation_standalone.py
  ```

- Add `--test` to run headless, visit only the first two goals, and exit with a non-zero code if the robot does not reach them or the policy fails.

**policy_omnigraph_standalone.py**

- This example demonstrates a selected robot controlled by the **Run Robot Policy** OmniGraph node. It selects the matching policy artifacts and scene timing, then opens the Action Graph with playback stopped and command `(0, 0, 0)`. Run the ANYmal example from your Isaac Sim installation directory:

  **Linux**

  ```bash
  ./python.sh standalone_examples/api/isaacsim.robot.policy.examples/policy_omnigraph_standalone.py --robot anymal --engine physx --device cuda
  ```

  **Windows PowerShell**

  ```powershell
  .\python.bat standalone_examples\api\isaacsim.robot.policy.examples\policy_omnigraph_standalone.py --robot anymal --engine physx --device cuda
  ```

  Press **Play**, select **Run Robot Policy**, and edit **Command** to set base-frame X/Y velocity in m/s and yaw rate in rad/s. Choose `anymal`, `go2`, `spot`, or `h1` with `--robot`. Use `--command VX VY YAW_RATE` to set an initial command and `--play` to start playback automatically.

  For graph import and custom policies, see [Deploy robot policies in OmniGraph](Isaac_Lab.md).

---

<!-- page: manipulators/concepts/kinematics_solver | Kinematics Solvers -->

# Kinematics Solvers

Tool Reference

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

<!-- page: manipulators/concepts/lula_rrt | Lula RRT -->

# Lula RRT

Tool Reference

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

<!-- page: manipulators/concepts/motion_gen_api | Motion Generation Extension API Documentation -->

# Motion Generation Extension API Documentation

Tool Reference

**Deprecated**

For new development, consider using the newer [Robot Motion (Experimental)](Robot_Simulation.md) API, which provides improved interfaces and additional features.

See the Isaac Sim Motion Generation Extension [API Documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/deprecated/isaacsim.robot_motion.motion_generation/docs/index.html) for usage information. This API content is part of the broader Omniverse API documentation.

---

<!-- page: manipulators/concepts/motion_policy | Motion Policy Algorithm -->

# Motion Policy Algorithm

Tool Reference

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

<!-- page: manipulators/concepts/path_planner | Path Planner Algorithm -->

# Path Planner Algorithm

Tool Reference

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

<!-- page: manipulators/concepts/rmpflow | RMPflow -->

# RMPflow

Tool Reference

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

Tool Reference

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

<!-- page: manipulators/concepts/trajectory_interface | Trajectory Generation -->

# Trajectory Generation

Tool Reference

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
