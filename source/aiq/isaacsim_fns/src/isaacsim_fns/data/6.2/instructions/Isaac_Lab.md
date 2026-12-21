# Isaac Lab

Source: Isaac Sim 6.2.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.2.0/)

- Deploying Policies
- Deploying policies in Isaac Sim
- Instanceable Assets

<!-- page: isaac_lab_tutorials/index | Deploying Policies -->

# Deploying Policies

## Overview

Isaac Lab is the official robot learning framework for Isaac Sim, providing APIs and examples for reinforcement learning, imitation learning, and more. The framework provides the ability to design tasks in different workflows, including a modular design to easily and efficiently create robot learning environments, while leveraging the latest simulation capabilities.

Some of its core features include:

- Modular configuration-driven system to easily create and modify environments
- Flexible user-designed workflow for optimized performance
- Suite of robot learning environments for training and evaluation
- Support for different reinforcement learning and imitation learning libraries
- Connection to peripheral devices, such as game-pads and keyboards, for collecting demonstrations
- Ability to augment simulation with custom actuator models for sim-to-real transfer

## Isaac Lab Resources

Before selecting an Isaac Lab release, check [Cross-product compatibility](Installation.md) for the supported simulator pairing. Follow the policy’s physics-backend requirements when deploying a trained policy.

For more information and documentation for Isaac Lab, see the following external references:

- [Isaac Lab Repository](https://github.com/isaac-sim/IsaacLab)
- [Isaac Lab Documentation](https://isaac-sim.github.io/IsaacLab)

## Suggested Isaac Sim Tutorials

The following set of tutorials details usage of reinforcement learning related components in Isaac Sim.

**Robot Setup**

- [Importing URDF](Importers_and_Exporters.md)
- [Importing MJCF](Importers_and_Exporters.md)
- [Simulation Fundamentals](Physics.md)

**Deploying Policies**

- [Rigging a Legged Robot for Policy Inference](Robot_Setup.md)
- [Policy Deployment](Isaac_Lab.md)
- [Reinforcement Learning Policies Examples in Isaac Sim](Robot_Simulation.md)
- [Policy Deployment in ROS 2](ROS_2.md)

**Data Generation**

- [Instanceable Assets](Isaac_Lab.md)

**Python Scripting**

- [Python Scripting](Python_Scripting_and_Tutorials.md)

## Deprecated Frameworks

Isaac Lab will be replacing previously released frameworks for robot learning and reinforcement learning, including [IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) for the [Isaac Gym Preview Release](https://developer.nvidia.com/isaac-gym), [OmniIsaacGymEnvs](https://github.com/isaac-sim/OmniIsaacGymEnvs) for Isaac Sim, and [Orbit](https://isaac-orbit.github.io) for Isaac Sim.

These frameworks are now deprecated in favor of continuing development in Isaac Lab. We encourage users of these frameworks to migrate your work over to Isaac Lab. Migration guides are available to support the migration process:

- Migrating from IsaacGymEnvs and Isaac Gym Preview Release: [link](https://isaac-sim.github.io/IsaacLab/main/source/migration/migrating_from_isaacgymenvs.html)
- Migrating from OmniIsaacGymEnvs: [link](https://isaac-sim.github.io/IsaacLab/main/source/migration/migrating_from_omniisaacgymenvs.html)
- Migrating from Orbit: [link](https://isaac-sim.github.io/IsaacLab/main/source/migration/migrating_from_orbit.html)

---

<!-- page: isaac_lab_tutorials/tutorial_policy_deployment | Deploying policies in Isaac Sim -->

# Deploying policies in Isaac Sim

This tutorial explains how to deploy a locomotion policy trained in Isaac Lab by using `isaacsim.robot.policy.examples`. The deployment API consumes the exported policy model, `env.yaml`, and `IO_descriptors.yaml` instead of requiring application code to manually reconstruct observation tensors, action transforms, joint ordering, or policy cadence.

This workflow is useful for testing a trained policy with navigation, localization, ROS 2, or other application logic in Isaac Sim.

## Learning objectives

In this tutorial, you will learn how to:

1. Run the bundled H1 and Spot locomotion examples.
2. Export the policy model, environment configuration, and IO descriptors from Isaac Lab.
3. Understand the separate roles of `env.yaml` and `IO_descriptors.yaml`.
4. Deploy bundled and custom policies with `RobotPolicyRunner`.
5. Use the required spawn, initialize, step, reset, and cleanup order.
6. Diagnose artifact, interface, and simulation mismatches.

## Demos

First activate **Windows** > **Examples** > **Robotics Examples** to open the `Robotics Examples` tab.

### Unitree H1 humanoid example

1. Create an empty stage.
2. Open **Robotics Examples** > **POLICY** > **Humanoid**.
3. Select **LOAD** to open the scene.

This example uses an H1 flat-terrain policy trained in Isaac Lab.

Controls:

- Forward: UP ARROW / NUM 8
- Turn Left: LEFT ARROW / NUM 4
- Turn Right: RIGHT ARROW / NUM 6

### Boston Dynamics Spot quadruped example

1. Create an empty stage.
2. Open **Robotics Examples** > **POLICY** > **Quadruped**.
3. Select **LOAD** to open the scene.

This example uses a Spot flat-terrain policy trained in Isaac Lab.

Controls:

- Forward: UP ARROW / NUM 8
- Backward: DOWN ARROW / NUM 2
- Move Left: LEFT ARROW / NUM 4
- Move Right: RIGHT ARROW / NUM 6
- Turn Left: N / NUM 7
- Turn Right: M / NUM 9

**Note**

See [isaac sim policy example extension document](Robot_Simulation.md) for the standalone examples and bundled policy files.

## Export a policy from Isaac Lab

Train and verify the policy in Isaac Lab before deploying it in Isaac Sim. See the [Isaac Lab reinforcement learning tutorial](https://isaac-sim.github.io/IsaacLab/main/source/tutorials/03_envs/run_rl_training.html) for the complete training workflow.

For example, train the H1 flat-terrain policy and request IO descriptor export:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --headless \
    --export_io_descriptors
```

Export the trained policy by running the corresponding `play.py` workflow:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
    --task Isaac-Velocity-Flat-H1-v0 \
    --num_envs 32
```

An Isaac Lab run used for deployment contains the following files:

```text
logs/rsl_rl/<task>/<run>/
|-- exported/
|   `-- policy.pt
|-- io_descriptors/
|   `-- IO_descriptors.yaml
`-- params/
    |-- env.yaml
    `-- agent.yaml
```

`policy.pt` is the deployable TorchScript model. A raw `model_<iteration>.pt` training checkpoint is not a deployment model. ONNX policies are also supported when packaged as `policy.onnx`.

## Deployment artifacts

The exported files have separate responsibilities:

| Artifact | Responsibility |
| --- | --- |
| `policy.pt` or `policy.onnx` | The learned model used for inference. |
| `IO_descriptors.yaml` | The ordered model interface: observation and action terms, shapes, selected joint names, offsets, scales, and clipping. |
| `env.yaml` | Deployment configuration such as physics timing, robot spawn properties, initial state, joint gains and limits, and actuator models. |
| `agent.yaml` | Training configuration such as the actor and critic architecture and PPO parameters. It is retained for provenance but is not required for deployment. |

### IO descriptors

`IO_descriptors.yaml` is generated by inspecting the running Isaac Lab environment. It records:

- observation and action terms in model tensor order;
- resolved tensor shapes and data types;
- exact joint and body names selected by each term;
- resolved default-position and default-velocity offsets;
- action scales, offsets, clipping, and output width; and
- semantic metadata such as implementation path, units, and axes.

In `env.yaml`, an action may select joints with a name-matching pattern instead of listing each joint explicitly. For example, `.*` is a regular expression that matches every joint name; the pattern itself does not define an order. During export, Isaac Lab resolves the pattern against the robot and writes the selected joint names to `IO_descriptors.yaml` in the exact order used by the trained action tensor.

The following excerpt from `IO_descriptors.yaml` shows a joint-position action and its ordered list of controlled joints:

```yaml
actions:
- name: joint_position_action
  full_path: isaaclab.envs.mdp.actions.joint_actions.JointPositionAction
  action_type: JointAction
  shape: [12]
  dtype: torch.float32
  joint_names:
  - FL_hip_joint
  - FL_thigh_joint
  - FL_calf_joint
  # Remaining joints omitted.
  scale: 0.25
  offset:
  - 0.1
  - 0.8
  - -1.5
  # Remaining offsets omitted.
```

Another excerpt from `IO_descriptors.yaml` shows how an observation record identifies its exact model slice:

```yaml
observations:
  policy:
  - name: joint_pos_rel
    full_path: isaaclab.envs.mdp.observations.joint_pos_rel
    observation_type: JointState
    shape: [12]
    dtype: torch.float32
    joint_names:
    - FL_hip_joint
    - FL_thigh_joint
    - FL_calf_joint
    # Remaining joints omitted.
    joint_pos_offsets:
    - 0.1
    - 0.8
    - -1.5
    # Remaining offsets omitted.
    overloads:
      clip: null
      scale: null
      history_length: 0
      flatten_history_dim: true
```

The descriptor is the deployment contract for constructing model inputs and decoding model outputs. Its term order and resolved joint names remove the need for application code to hard-code tensor slices or assume that articulation order matches training order.

See [Isaac Lab IO Descriptors 101](https://isaac-sim.github.io/IsaacLab/main/source/policy_deployment/01_io_descriptors/io_descriptors_101.html) for descriptor export and custom-term authoring.

### Environment configuration

`env.yaml` is required to reproduce policy-critical settings from the training environment, including:

- simulation `dt`, render interval, and policy decimation;
- robot USD and initial root and joint state;
- joint stiffness, damping, armature, friction, effort limits, and velocity limits; and
- implicit or explicit actuator configuration and associated learned actuator models.

The observations section still records configured preprocessing such as clipping, scaling, history, modifiers, and optional training-time corruption. For example:

```yaml
observations:
  policy:
    concatenate_terms: true
    concatenate_dim: -1
    enable_corruption: false
    base_lin_vel:
      func: isaaclab.envs.mdp.observations:base_lin_vel
      params: {}
      modifiers: null
      noise:
        func: isaaclab.utils.noise.noise_model:uniform_noise
        operation: add
        n_min: -0.1
        n_max: 0.1
      clip: null
      scale: null
      history_length: 0
      flatten_history_dim: true
```

Training-time noise is not automatically part of deterministic policy deployment. The automatic binding applies supported scales, clips, offsets, and ordering from the descriptor. Descriptor metadata can also report history and modifiers, but custom history or modifier behavior requires a deployment implementation that reproduces it. `env.yaml` supplies the remaining simulation and actuator configuration.

**Note**

Isaac Lab-to-Isaac Sim parity depends strongly on the exported `env.yaml` configuration. If deployment behavior differs from Isaac Lab, first verify that the exported configuration matches the training environment and that all policy-critical settings were applied in Isaac Sim.

## Deploy with RobotPolicyRunner

`RobotPolicyRunner` provides one lifecycle for bundled and custom policies. It resolves the artifact for the selected physics engine, spawns the robot, derives the policy interface from the IO descriptor, loads the model, configures the articulation and actuators, and applies the policy at the cadence exported in `env.yaml`.

### Bundled policy

Bundled examples provide a `get_<robot>_spec()` factory. The following is the complete policy-specific portion of a Spot deployment:

```python
import numpy as np

from isaacsim.robot.policy.examples import RobotPolicyRunner, get_spot_spec

# Author the robot while the timeline is stopped.
spot = RobotPolicyRunner(get_spot_spec(), prim_path="/World/Spot")
spot.spawn()

# Start physics before initializing the articulation and policy runtime.
spot.initialize()

# Call exactly once per physics tick. The runner owns policy decimation.
def on_physics_step(dt: float) -> None:
    command = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    spot.step(dt, command)
```

The available bundled factories are `get_anymal_spec()`, `get_spot_spec()`, `get_go2_spec()`, `get_h1_spec()`, `get_cartpole_spec()`, and `get_franka_spec()`.

### Custom policy

For an Isaac Lab training-run directory, create the artifact and deployment specification as follows:

```python
from isaacsim.robot.policy.examples import PolicyArtifact, PolicySpec, RobotPolicyRunner

artifact = PolicyArtifact.from_training_run(
    "/path/to/logs/rsl_rl/my_task/2026-07-20_10-00-00"
)
spec = PolicySpec(
    name="my_robot_policy",
    usd_path="/path/to/robot.usd",
    engines={"physx": artifact},
)

runner = RobotPolicyRunner(spec, prim_path="/World/Robot")
runner.spawn()  # While stopped.
```

After physics starts, call `runner.initialize()` and then `runner.step(dt, command)` once per physics tick, as shown for the bundled policy.

Use `PolicyArtifact.from_bundle()` for a flat directory containing `policy.pt` or `policy.onnx`, `env.yaml`, and `IO_descriptors.yaml`. Use `PolicyArtifact.from_files()` when the artifact paths are stored separately. Local paths and `omniverse://` URLs are supported.

### Lifecycle order

Use the following order:

1. Construct the runner and call `spawn()` while the timeline is stopped.
2. Start physics and call `initialize()`.
3. Call `step(dt, command)` exactly once per physics tick. Do not add another decimation counter.
4. Before replaying or teleporting, restore the robot state and then call `initialize()` again to reset policy and actuator state from the final restored state.
5. Call `close()` during teardown.

Tick zero performs inference. Between policy ticks, the physics engine holds the last command. The caller continues to own the stage, timeline, physics callback, and external reset operation.

### Supported and custom terms

Automatic descriptor binding supports the observation and joint-action terms implemented by `isaacsim.robot.policy.examples`. These include base linear and angular velocity, projected gravity, planar velocity commands, absolute or default-relative joint position and velocity, previous action, and joint position, velocity, or effort outputs.

Unsupported term paths fail during binding instead of silently guessing their behavior. A policy with a custom observation or action term must provide an explicit `PolicySpec.binding`. If the term reads task state outside the robot articulation, also provide a `task_state_provider` to `RobotPolicyRunner`.

## Actuator models

When `env.yaml` declares a supported actuator model, `RobotPolicyRunner` configures it as part of initialization. The application does not manually convert policy position targets to effort. See [Newton Actuators](Physics.md) for supported actuator models and behavior.

## Debugging

### Verify the policy in Isaac Lab

First verify the exported checkpoint with the matching Isaac Lab task and `play.py` workflow. If the policy fails in its training environment, Isaac Sim deployment is not the first divergence.

### Verify artifact provenance

Keep the model, `env.yaml`, and IO descriptor from the same task configuration and training run. Record the Isaac Lab, Isaac Sim, physics-engine, robot-asset, and actuator versions. A policy can load successfully while behaving incorrectly when artifacts from different runs or software versions are mixed.

### Verify descriptor binding

The descriptor contains the trained joint names and term order. Every exported policy joint must exist on the deployed articulation, but the articulation’s array order does not need to match the training order because the runner binds by name.

To inspect the deployed articulation names:

```python
# Open your USD and PLAY the simulation before running this snippet
# Change the path to the robot you want to inspect
prim = Articulation(paths="/World/Robot")
print(str(prim.dof_names))
```

Compare these names with the descriptor’s `joint_names` entries. A missing joint, unsupported term path, or model input/output width mismatch is reported during initialization.

### Verify robot and physics properties

If the interface binds but rollout behavior diverges, compare the physical configuration next. Some physics properties are consumed when the articulation is imported, so they must be authored before physics starts.

Use the following snippet to inspect the deployed joint properties:

```python
# Open your USD and PLAY the simulation before running this snippet
# Change the path to the robot you want to inspect
prim = Articulation(paths="/World/Robot")
print("DOF names:", prim.dof_names)
print("DOF types:", prim.dof_types)
print("DOF limits:", prim.get_dof_limits())
print("DOF gains (stiffness, damping):", prim.get_dof_gains())
print("DOF max efforts:", prim.get_dof_max_efforts())
print("DOF max velocities:", prim.get_dof_max_velocities())
print("DOF drive types:", prim.get_dof_drive_types())
print("DOF friction:", prim.get_dof_friction_properties())
print("DOF armatures:", prim.get_dof_armatures())
```

Compare the runtime values with `env.yaml` and the descriptor’s resolved articulation data. Also verify that the active physics engine, simulation `dt`, policy decimation, robot USD, initial state, gains, limits, and actuator model match training.

## Sim-to-real deployment

After validating the policy with the rest of your application stack in Isaac Sim, validate the hardware interface, timing, safety limits, observations, and action semantics before deploying on a physical robot.

## Further learning

- [Tutorial: Deploying AGILE WBC on the Unitree G1](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/tutorials/deploy_agile.html) — Test an AGILE Whole-Body Control policy trained in Isaac Lab on a Unitree G1 in Isaac Sim, and deploy the same controller stack to hardware with Isaac ROS Deploy.
- [Closing the Sim-to-Real Gap: Training Spot Quadruped Locomotion with NVIDIA Isaac Lab](https://developer.nvidia.com/blog/closing-the-sim-to-real-gap-training-spot-quadruped-locomotion-with-nvidia-isaac-lab/) — Follow a Spot reinforcement learning and sim-to-real workflow with Isaac Lab.

---

<!-- page: isaac_lab_tutorials/tutorial_instanceable_assets | Instanceable Assets -->

# Instanceable Assets

Reinforcement learning often requires training in large simulation scenes with multiple clones of the same robots. As we add more and more robots into the simulation environment, the memory consumption also increases for each additional set of robot and mesh assets added. To reduce memory consumption, we can take advantage of USD’s [Scenegraph Instancing](https://graphics.pixar.com/usd/dev/api/_usd__page__scenegraph_instancing.html) functionality to mark common meshes shared by different copies of the same robots as *instanceable*.

By doing so, each copy of the robot will reference a single copy of meshes, avoiding the need to create multiple copies of the same meshes in the scene, thus reducing memory usage in the overall simulation environment.

## Learning Objectives

In this tutorial, we will show how to create instanceable assets in Isaac Sim. We will

1. Explain requirements for making assets instanceable
2. Use the URDF and MJCF importers to create instanceable assets
3. Show utility methods to convert existing assets to instanceable assets

*10-15 Minute Tutorial*

## Getting Started

- Please refer to USD Documentation on [Scenegraph Instancing](https://graphics.pixar.com/usd/dev/api/_usd__page__scenegraph_instancing.html) for more details on instancing.
- Please refer to [Tutorial: Import URDF](Importers_and_Exporters.md) and [Tutorial: Import MJCF](Importers_and_Exporters.md) for more details on importer functionalities.

## Hierarchy Requirement for Instanceable Assets

USD prohibits modifying properties of prims on descendants of instanced prims. Therefore, we generally only perform instancing on mesh prims for robot assets, since properties on meshes will not differ across different environments during simulation. However, the transforms of the meshes may be different during simulation when robots in each environment are being moved in varying ways. Thus, we have to define the topology of our robot hierarchy in a specific structure in the asset tree definition in order for the instanceable flag to take action.

To mark any mesh or primitive geometry prim in the asset as instanceable, the mesh prim requires a parent Xform prim to be present, which will be used to add a reference to a master USD file containing definition of the mesh prim.

For example, the following definition cannot be marked instanceable:

```none
World
  |_ Robot
       |_ Collisions
               |_ Sphere
               |_ Box
```

Instead, it will have to be modified to:

```none
World
  |_ Robot
       |_ Collisions
               |_ Sphere_Xform
               |      |_ Sphere
               |_ Box_Xform
                      |_ Box
```

Any references that exist on the original *Sphere* and *Box* prims would have to be moved to *Sphere_Xform* and *Box_Xform* prims.

## Using URDF and MJCF Importers

Isaac Sim provides two importers - URDF and MJCF - for converting robot assets to USD format to be used in Isaac Sim. Both importers support the option to import robot assets directly as instanceable assets. By selecting this option, imported assets will be split into two separate USD files that follow the above hierarchy definition. Any mesh data will be written to an USD stage to be referenced by the main USD stage, which contains the main robot definition.

To use the Instanceable option in the importers, first check the *Create Instanceable Asset* option. Then, specify a file path to indicate the location for saving the mesh data in the *Instanceable USD Path* textbox. This will default to *./instanceable_meshes.usd*, which will generate a file *instanceable_meshes.usd* that is saved to the current directory.

Once the asset is imported with these options enabled, you will see the robot definition in the stage - we will refer to this stage as the master stage. If we expand the robot hierarchy in the Stage, we will notice that the parent prims that have mesh descendants have been marked as Instanceable and they reference a prim in our *Instanceable USD Path* USD file. We are also no longer able to modify attributes of descendant meshes.

To add our instanced asset into a new stage, we will simply need to add our master USD file.

## Modifying Existing Assets

Due to limitations of the topology requirement for making assets instanceable, it is not as straightforward to convert existing non-instanceable assets to become instanceable. Here, we will try to provide a few small utility methods to help make the process simpler.

All utilities should be copied into and run from the script editor, which can be opened from *Window > Script Editor*.

First, we need to make sure our existing asset follows the hierarchy constraint defined above, where all mesh prims have a parent XForm prim present that can be used to mark the prim as instanceable. To help with the process of creating new parent prims, we provide a utility method *create_parent_xforms()* below to automatically insert a new Xform prim as a parent of every mesh prim in the stage.

```python
import omni.client
import omni.usd
from pxr import Sdf, UsdGeom


def create_parent_xforms(asset_usd_path, source_prim_path, save_as_path=None):
    """Adds a new UsdGeom.Xform prim for each Mesh/Geometry prim under source_prim_path.
    Moves material assignment to new parent prim if any exists on the Mesh/Geometry prim.

    Args:
        asset_usd_path (str): USD file path for asset
        source_prim_path (str): USD path of root prim
        save_as_path (str): USD file path for modified USD stage. Defaults to None, will save in same file.
    """
    omni.usd.get_context().open_stage(asset_usd_path)
    stage = omni.usd.get_context().get_stage()

    prims = [stage.GetPrimAtPath(source_prim_path)]
    edits = Sdf.BatchNamespaceEdit()
    while len(prims) > 0:
        prim = prims.pop(0)
        print(prim)
        if prim.GetTypeName() in ["Mesh", "Capsule", "Sphere", "Box"]:
            new_xform = UsdGeom.Xform.Define(stage, str(prim.GetPath()) + "_xform")
            print(prim, new_xform)
            edits.Add(Sdf.NamespaceEdit.Reparent(prim.GetPath(), new_xform.GetPath(), 0))
            continue

        children_prims = prim.GetChildren()
        prims = prims + children_prims

    stage.GetRootLayer().Apply(edits)

    if save_as_path is None:
        omni.usd.get_context().save_stage()
    else:
        omni.usd.get_context().save_as_stage(save_as_path)
```

This method can be run on an existing non-instanced USD file for an asset from the script editor, where:

- *asset_usd_path* is the file path to the current existing USD asset
- *source_prim_path* is the USD prim path to the root prim of the asset
- *save_as_path* is a different file path to same the modified asset to. This can be left unspecified to overwrite the existing file.

```python
create_parent_xforms(asset_usd_path=ASSET_USD_PATH, source_prim_path=SOURCE_PRIM_PATH, save_as_path=SAVE_AS_PATH)
```

It is worth noting that any [USD Relationships](https://graphics.pixar.com/usd/dev/api/class_usd_relationship.html) on the referenced meshes will be removed. This is because those USD Relationships originally have targets set to prims in the original prim that may no longer be valid and hence cannot be accessed from the new stage. Common examples of USD Relationships that could exist on the meshes are visual materials, physics materials, and filtered collision pairs. Therefore, it is recommended to set these USD Relationships on the meshes’ parent Xforms instead of the meshes themselves.

The above method can also be run as part of an overall conversion process, which is defined in the utility below. This utility will first insert new parent prims if *create_xforms=True* is specified, and generate a new USD file that is used for referencing. It will then traverse through the asset tree and mark the parent prim of any mesh or primitive type prims as instanceable, along with inserting a reference to the mesh USD stage.

```python
def convert_asset_instanceable(asset_usd_path, source_prim_path, save_as_path=None, create_xforms=True):
    """Makes all mesh/geometry prims instanceable.
    Can optionally add UsdGeom.Xform prim as parent for all mesh/geometry prims.
    Makes a copy of the asset USD file, which will be used for referencing.
    Updates asset file to convert all parent prims of mesh/geometry prims to reference cloned USD file.

    Args:
        asset_usd_path (str): USD file path for asset
        source_prim_path (str): USD path of root prim
        save_as_path (str): USD file path for modified USD stage. Defaults to None, will save in same file.
        create_xforms (bool): Whether to add new UsdGeom.Xform prims to mesh/geometry prims.
    """

    if create_xforms:
        create_parent_xforms(asset_usd_path, source_prim_path, save_as_path)
        asset_usd_path = save_as_path

    instance_usd_path = ".".join(asset_usd_path.split(".")[:-1]) + "_meshes.usd"
    omni.client.copy(asset_usd_path, instance_usd_path)
    omni.usd.get_context().open_stage(asset_usd_path)
    stage = omni.usd.get_context().get_stage()

    prims = [stage.GetPrimAtPath(source_prim_path)]
    while len(prims) > 0:
        prim = prims.pop(0)
        if prim:
            if prim.GetTypeName() in ["Mesh", "Capsule", "Sphere", "Box"]:
                parent_prim = prim.GetParent()
                if parent_prim and not parent_prim.IsInstance():
                    parent_prim.GetReferences().AddReference(
                        assetPath=instance_usd_path, primPath=str(parent_prim.GetPath())
                    )
                    parent_prim.SetInstanceable(True)
                    continue

            children_prims = prim.GetChildren()
            prims = prims + children_prims

    if save_as_path is None:
        omni.usd.get_context().save_stage()
    else:
        omni.usd.get_context().save_as_stage(save_as_path)
```

## Summary

This tutorial covered the following topics:

1. Requirements for creating instanceable assets
2. Using the URDF and MJCF Importers to create instanceable assets
3. Making existing assets instanceable
