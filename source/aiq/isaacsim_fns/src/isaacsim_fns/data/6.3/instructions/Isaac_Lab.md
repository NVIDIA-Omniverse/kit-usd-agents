# Isaac Lab

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Deploying Policies
- Deploy with Python scripting
- Deploy with OmniGraph
- Instanceable Assets

<!-- page: isaac_lab_tutorials/index | Deploying Policies -->

# Deploying Policies

## Overview

Deploy a trained robot policy in Isaac Sim to test it with your scene and application. Isaac Lab provides the training framework; choose a deployment workflow based on where inference runs and how you want to connect the controller to simulation.

## Choose a deployment workflow

**Deploy with Python**

Run inference inside Isaac Sim with `isaacsim.robot.policy.examples`. Choose either interface:

| Interface | What it is | Choose this if |
| --- | --- | --- |
| [Python scripting](Isaac_Lab.md) | Direct control of `RobotPolicyRunner` from Python. | You need custom policy inputs, reset behavior, or in general, more flexibility or control when the policy runs. |
| [OmniGraph](Isaac_Lab.md) | A UI wrapper around the **same** Python runner that handles lifecycle callbacks for you. | You want to adjust commands interactively and visually, without writing controller code. |

**Deploy through ROS 2**

| Interface | What it is | Choose this if |
| --- | --- | --- |
| [ROS 2](ROS_2.md) | An external policy controller that exchanges robot state and commands with Isaac Sim through ROS 2. | You want to test a ROS 2 controller stack intended for deployment on robot hardware, integrate an existing ROS 2 application, or run inference on a different machine from the simulator. |

All workflows require the robot configuration, observation and action interfaces, and control timing to match the trained policy.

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
- [Deploy with Python scripting](Isaac_Lab.md)
- [Deploy with OmniGraph](Isaac_Lab.md)
- [Reinforcement Learning Policies Examples in Isaac Sim](Robot_Simulation.md)
- [Policy Deployment in ROS 2](ROS_2.md)

**Data Generation**

- [Instanceable Assets](Isaac_Lab.md)

**Python Scripting**

- [Python Scripting](Python_Scripting_and_Tutorials.md)

## Deprecated Frameworks

Isaac Lab will be replacing previously released frameworks for robot learning and reinforcement learning, including [IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) for the [Isaac Gym Preview Release](https://developer.nvidia.com/isaac-gym), [OmniIsaacGymEnvs](https://github.com/isaac-sim/OmniIsaacGymEnvs) for Isaac Sim, and [Orbit](https://isaac-orbit.github.io) for Isaac Sim.

Use these archived guides to migrate projects from the deprecated frameworks to Isaac Lab 2.x:

- [Migrate from IsaacGymEnvs and Isaac Gym Preview Release](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/migration/migrating_from_isaacgymenvs.html).
- [Migrate from OmniIsaacGymEnvs](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/migration/migrating_from_omniisaacgymenvs.html).
- [Migrate from Orbit](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/migration/migrating_from_orbit.html).

---

<!-- page: isaac_lab_tutorials/tutorial_policy_deployment | Deploy with Python scripting -->

# Deploy with Python scripting

This tutorial explains how to deploy a locomotion policy trained in Isaac Lab with Python by using `isaacsim.robot.policy.examples`. The deployment API consumes the exported policy model, `env.yaml`, and `IO_descriptors.yaml` instead of requiring application code to manually reconstruct observation tensors, action transforms, joint ordering, or policy cadence.

This workflow is useful for testing a trained policy with navigation, localization, ROS 2, or other application logic in Isaac Sim.

The training and export commands in this guide target **Isaac Lab 3.0** with RSL-RL.

Use Python when your application needs control over simulation callbacks, resets, or custom policy inputs. For a UI workflow that wraps the same `RobotPolicyRunner`, see [Deploy with OmniGraph](Isaac_Lab.md).

## Learning objectives

In this tutorial, you will learn how to:

1. Run the bundled H1 and Spot locomotion examples.
2. Export the policy model, environment configuration, and IO descriptors from Isaac Lab.
3. Understand the separate roles of `env.yaml` and `IO_descriptors.yaml`.
4. Deploy bundled and custom policies with `RobotPolicyRunner`.
5. Use the required spawn, initialize, step, reset, and cleanup order.
6. Diagnose artifact, interface, and simulation mismatches.

Enable `isaacsim.robot.policy.examples` and use the physics engine required by the policy. See [Cross-product compatibility](Installation.md) for supported Isaac Lab and simulator pairings.

## Demos

First activate **Window** > **Browsers** > **Robotics Examples** to open the `Robotics Examples` tab.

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

Train and verify the policy in an Isaac Lab 3.0 training environment before deploying it in Isaac Sim. Use the simulator version supported by that Isaac Lab release for training. See [Cross-product compatibility](Installation.md) and the [Isaac Lab reinforcement learning tutorial](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/run_rl_training.html) for the complete training workflow.

From the root of the Isaac Lab checkout, train the H1 flat-terrain policy and request IO descriptor export.

**Linux**

```bash
./isaaclab.sh train \
    --rl_library rsl_rl \
    --task Isaac-Velocity-Flat-H1 \
    --export_io_descriptors
```

**Windows (Command Prompt)**

```winbatch
isaaclab.bat train ^
    --rl_library rsl_rl ^
    --task Isaac-Velocity-Flat-H1 ^
    --export_io_descriptors
```

Export and verify your chosen checkpoint with the `play` command. Replace the checkpoint path with your own.

**Linux**

```bash
./isaaclab.sh play \
    --rl_library rsl_rl \
    --task Isaac-Velocity-Flat-H1 \
    --checkpoint /absolute/path/to/run/model_1000.pt \
    --num_envs 32
```

**Windows (Command Prompt)**

```winbatch
isaaclab.bat play ^
    --rl_library rsl_rl ^
    --task Isaac-Velocity-Flat-H1 ^
    --checkpoint "C:\path\to\run\model_1000.pt" ^
    --num_envs 32
```

If you use a different task, reuse any configuration overrides from training. `--rl_library rsl_rl` selects the RSL-RL backend. The playback command exports `policy.pt` and `policy.onnx` beside the selected checkpoint in the `exported` directory.

An Isaac Lab run used for deployment contains the following files:

```text
logs/rsl_rl/<task>/<run>/
|-- exported/
|   |-- policy.pt
|   `-- policy.onnx
|-- io_descriptors/
|   `-- IO_descriptors.yaml
`-- params/
    |-- env.yaml
    `-- agent.yaml
```

`policy.pt` is the deployable TorchScript model. A raw `model_<iteration>.pt` training checkpoint is not a deployment model. ONNX policies are also supported when packaged as `policy.onnx`. Exported formats depend on the training framework and model architecture.

If the run has no IO descriptor, export one from the same task configuration before deployment. The `--export_io_descriptors` training option requires a manager-based environment.

## Deployment artifacts

The exported files have separate responsibilities:

| Artifact | Responsibility |
| --- | --- |
| `policy.pt` or `policy.onnx` | The learned model used for inference. |
| `IO_descriptors.yaml` | The ordered model interface: observation and action terms, shapes, selected joint names, offsets, scales, and clipping. |
| `env.yaml` | Deployment configuration such as physics timing, robot spawn properties, initial state, joint gains and limits, and actuator models. |
| `agent.yaml` | Training configuration such as the actor and critic architecture and PPO parameters. It is retained for provenance but is not required for deployment. |
| Model SHA-256 digest | Identifies the exact exported model bytes. Required as `model_sha256` for TorchScript; bundled specifications already supply their trusted digests. |

### Model integrity

For a TorchScript export you produced, compute its SHA-256 digest at export time and retain it with the release artifacts:

```bash
sha256sum /absolute/path/to/run/exported/policy.pt
```

Pass the full 64-character hexadecimal value as `model_sha256` when creating the artifact, or as **Model Sha256** on the OmniGraph node. For a model supplied by someone else, obtain the expected digest from its trusted publisher. The loader compares the model bytes with that digest before TorchScript deserialization. The digest identifies the model; it does not cover the YAML files or establish trust in an unknown publisher. ONNX does not require this field.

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

Training-time noise is not automatically part of deterministic policy deployment. The automatic binding applies supported scales, clips, offsets, and ordering from the descriptor. The controller also maintains exported observation history at policy ticks and resets it with the controller. Custom observation modifiers still require a deployment implementation that reproduces their behavior. `env.yaml` supplies the remaining simulation and actuator configuration.

**Note**

Isaac Lab-to-Isaac Sim parity depends strongly on the exported `env.yaml` configuration. If deployment behavior differs from Isaac Lab, first verify that the exported configuration matches the training environment and that all policy-critical settings were applied in Isaac Sim.

## Policy timing

The environment YAML defines `sim.dt` in seconds and `decimation`, the number of physics steps between policy evaluations. For example:

```yaml
sim:
  dt: 0.005
  render_interval: 4
decimation: 4
```

This configuration uses 200 Hz physics and 50 Hz inference: `physics_rate = 1 / sim.dt` and `policy_rate = 1 / (sim.dt * decimation)`. `render_interval` controls how many physics steps occur per rendered frame when the application uses that setting; it does not replace policy decimation. Viewport FPS is a wall-clock rendering measurement, not the policy’s simulated-time inference rate.

Configure the Physics Scene before playback. In PhysX, set **Time Steps Per Second** to `1 / sim.dt`. In Python, with a Physics Scene already present, use `SimulationManager.set_physics_dt(config.timing.physics_dt)`. If your application also controls render timing, use `RenderingManager.set_dt(config.timing.physics_dt * config.timing.render_interval)`.

Call the runner on every physics tick; it performs inference at the exported decimation. Its `step(dt, command)` parameter does not reconfigure physics. The OmniGraph adapter additionally checks the scene timestep and rejects a mismatch; it has no manual timestep input.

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
    "/path/to/logs/rsl_rl/my_task/2026-07-20_10-00-00",
    model_sha256="<trusted 64-character SHA-256 of exported/policy.pt>",
)
spec = PolicySpec(
    name="my_robot_policy",
    usd_path="/path/to/robot.usd",
    engines={"physx": artifact},
)

runner = RobotPolicyRunner(spec, prim_path="/World/Robot")
runner.spawn()  # While stopped.
```

Set the scene timestep to `runner.physics_dt` before playback. After physics starts, call `runner.initialize()` and then `runner.step(dt, command)` once per physics tick.

Use `PolicyArtifact.from_bundle()` for a flat directory containing `policy.pt` or `policy.onnx`, `env.yaml`, and `IO_descriptors.yaml`. Use `PolicyArtifact.from_files()` when the artifact paths are stored separately. Local paths, `https://`, and `omniverse://` URLs are supported. Supply `model_sha256` whenever selecting TorchScript.

### Lifecycle order

Use the following order:

1. Construct the runner and call `spawn()` while the timeline is stopped.
2. Set the scene timestep from the export, start physics, and call `initialize()`.
3. Call `step(dt, command)` exactly once per physics tick. Do not add another decimation counter.
4. Before replaying or teleporting, restore the robot state and then call `initialize()` again to reset policy and actuator state from the final restored state.
5. Call `close()` during teardown.

Tick zero performs inference. Between policy ticks, the physics engine holds the last command. The caller continues to own the stage, timeline, physics callback, and external reset operation.

### Supported and custom terms

Automatic descriptor binding supports the observation and joint-action terms implemented by `isaacsim.robot.policy.examples`. These include base linear and angular velocity, projected gravity, planar velocity commands, absolute or default-relative joint position and velocity, previous action, and joint position, velocity, or effort outputs.

Unsupported term paths fail during binding instead of silently guessing their behavior. A policy with a custom observation or action term must provide an explicit `PolicySpec.binding`. If the term reads task state outside the robot articulation, also provide a `task_state_provider` to `RobotPolicyRunner`. These hooks belong to the Python API; they are not inputs on the **Run Robot Policy** node. Exported observation history alone does not require a custom binding.

## Actuator models

When `env.yaml` declares a supported actuator model, `RobotPolicyRunner` configures it as part of initialization. The application does not manually convert policy position targets to effort. See [Actuators](Physics.md) for supported actuator models and behavior.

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

- [Deploy robot policies in OmniGraph](Isaac_Lab.md) — Import an example policy graph or connect your own robot and exported policy.
- [Tutorial: Deploying AGILE WBC on the Unitree G1](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_deploy/tutorials/deploy_agile.html) — Test an AGILE Whole-Body Control policy trained in Isaac Lab on a Unitree G1 in Isaac Sim, and deploy the same controller stack to hardware with Isaac ROS Deploy.
- [Closing the Sim-to-Real Gap: Training Spot Quadruped Locomotion with NVIDIA Isaac Lab](https://developer.nvidia.com/blog/closing-the-sim-to-real-gap-training-spot-quadruped-locomotion-with-nvidia-isaac-lab/) — Follow a Spot reinforcement learning and sim-to-real workflow with Isaac Lab.

---

<!-- page: isaac_lab_tutorials/tutorial_policy_omnigraph | Deploy with OmniGraph -->

# Deploy with OmniGraph

OmniGraph provides a convenient UI for deploying supported locomotion policies using the same underlying `RobotPolicyRunner` as [Python scripting](Isaac_Lab.md). Its **Run Robot Policy** node handles initialization, physics-step execution, and cleanup, so you can connect a robot and policy through the UI and save the graph in USD without writing lifecycle callbacks.

## Before you begin

Before following this tutorial, read the Python guide from [Export a policy from Isaac Lab](Isaac_Lab.md) through [Policy timing](Isaac_Lab.md). These sections explain the model, `env.yaml`, `IO_descriptors.yaml`, model digest, and timing requirements shared by both workflows. Then return here to connect the policy with OmniGraph.

- Enable `isaacsim.robot.policy.examples` in **Window > Extensions**.
- Use a robot with one articulation under a non-instanceable root. Its joint names and physical configuration must match the policy’s training robot.
- Add a ground surface with collision and a Physics Scene to your environment. Select the physics engine that matches the policy artifacts before starting playback.
- Stop playback before importing a graph, preparing the robot, or changing its target or artifact paths.

A policy graph USD contains the graph and its artifact references. It does not contain the robot, ground, or Physics Scene. Importing it does not set the scene timestep or prepare the robot’s import-time physics properties. Prepare those settings before starting playback. The standalone launcher performs that setup for its example scene.

## Use an example policy graph

The policy graph asset location is `Isaac/Samples/Policies/{Robot}` under your configured Isaac Sim asset root. The robot folders and matching USDs are listed below; USD paths are also relative to the asset root.

| Robot | Policy folder (`{Robot}`) | Robot USD |
| --- | --- | --- |
| ANYmal-C | `Anymal_Policies` | `Isaac/IsaacLab/Robots/ANYbotics/ANYmal-C/anymal_c.usd` |
| Go2 | `go2` | `Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd` |
| Spot | `Spot_Policies` | `Isaac/Robots/BostonDynamics/spot/spot.usd` |
| H1 (PhysX) | `h1` | `Isaac/Robots/Unitree/H1/h1.usd` |
| H1 (Newton) | `h1` | `Isaac/IsaacLab/Robots/Unitree/H1/h1_minimal.usd` |

Each policy folder uses `physx_policy_graph.usda` and `newton_policy_graph.usda` for the corresponding engine. These graphs already specify the matching model, environment configuration, IO descriptor, and model digest. Changing the active engine does not switch those artifact paths.

### Example drag-and-drop workflow

This workflow works with any preset robot listed above. The following steps use ANYmal-C as the example.

1. Open your environment with playback stopped. Add the ANYmal-C robot USD from the table and place it above the ground at its intended standing height. Keep its root non-instanceable.
2. For PhysX, select the Physics Scene in the **Stage** panel and set **Time Steps Per Second** to `200`, because the ANYmal policy uses a physics timestep of `0.005` seconds. For Newton, set the Physics Scene’s timestep to `0.005` seconds. See [Policy timing](Isaac_Lab.md).
3. In the **Content** browser, navigate to `Isaac/Samples/Policies/Anymal_Policies`. Drag `physx_policy_graph.usda` into the scene. Use `newton_policy_graph.usda` when running Newton.
4. Open **Window > Graph Editors > Action Graph**, choose **Edit**, and select the imported graph. Select its **Run Robot Policy** node, named `Policy` in the example graph.
5. In the node’s **Property** panel, use **targetPrim > Add Target** to select the ANYmal robot root in your stage, such as `/World/anymal_c`. Select exactly one robot, not the graph or a joint.
6. Leave **Command** at `(0, 0, 0)` and press **Play**. The controller initializes the exported joint defaults and runs the policy. Then try a small **X velocity (m/s)** command, such as `0.2`, with the other components at zero.
7. Save your stage to preserve the graph reference, robot target, and scene settings.

The recording shows importing a local ANYmal graph, assigning the robot target, and changing the velocity command. The robot, ground, and Physics Scene are already present.

**ANYmal policy graph setup and command control.**

### Launch the complete example scene

To create the ground, robot, Physics Scene, and policy graph together, run from your Isaac Sim installation directory:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.robot.policy.examples/policy_omnigraph_standalone.py \
    --robot anymal --engine physx --device cuda
```

**Windows (Command Prompt)**

```winbatch
python.bat standalone_examples\api\isaacsim.robot.policy.examples\policy_omnigraph_standalone.py ^
    --robot anymal --engine physx --device cuda
```

The launcher opens the Action Graph with playback stopped and command `(0, 0, 0)`. Press **Play** when ready. Choose `anymal`, `go2`, `spot`, or `h1`; optional arguments include `--engine newton`, `--device cpu`, `--command VX VY YAW_RATE`, and `--play` to start playback automatically.

## Use your own robot and policy

Export the model, environment YAML, and IO descriptor from the same training run as described in [Export a policy from Isaac Lab](Isaac_Lab.md). A raw training checkpoint cannot be used as the model. For this node, use a `.onnx` ONNX model or a `.pt` TorchScript model; the filename extension selects the inference backend.

### Check policy compatibility

The node supports descriptor-based locomotion policies with exactly one three-component planar velocity command, `[vx, vy, yaw_rate]`. Supported observations include base linear and angular velocity, projected gravity, joint position and velocity, and previous action. Supported actions are joint position, velocity, and effort commands. Exported observation history is handled by the policy controller.

An IO descriptor does not implement arbitrary training code. Policies that need custom observation terms, additional task inputs, or a custom binding must use the Python `RobotPolicyRunner` API and a corresponding deployment implementation. The graph node does not expose `PolicySpec.binding` or `task_state_provider`. See [Deploy with RobotPolicyRunner](Isaac_Lab.md).

### Wire a prepared robot

Start with your robot in the scene, its physics and material settings configured to match training, and the scene timestep set to the exported `sim.dt`.

1. With playback stopped, open **Window > Graph Editors > Action Graph** and create an Action Graph.
2. Add **On Physics Step** and **Run Robot Policy**.
3. Connect **On Physics Step: Step** to **Run Robot Policy: Exec In**.
4. Select **Run Robot Policy** and set **targetPrim** to your robot root.
5. Fill in **modelPath**, **envConfigPath**, and **descriptorPath** with the paths to your exported model, environment YAML, and IO descriptor. Use files from the same training run.
6. For a TorchScript `.pt` model, provide its trusted SHA-256 digest in **modelSha256**. For an ONNX `.onnx` model, leave this field empty. See [Model integrity](Isaac_Lab.md).
7. Leave **Command** at `(0, 0, 0)` and press **Play**. Then test small velocity commands within the policy’s trained range.

The recording shows adding the two nodes, connecting them, and selecting the robot target:

| Input | Value |
| --- | --- |
| `targetPrim` | Exactly one prepared robot articulation or its parent prim. |
| `modelPath` | Exported `.onnx` or TorchScript `.pt` model. |
| `envConfigPath` | Environment YAML from the same training configuration. |
| `descriptorPath` | Matching IO descriptor YAML. |
| `modelSha256` | Trusted model SHA-256 digest; required for TorchScript `.pt`, optional for ONNX `.onnx`. |
| `command` | Base-frame X velocity in m/s, Y velocity in m/s, and yaw rate in rad/s. |

Use **On Physics Step**, rather than **On Playback Tick**, so execution follows physics ticks. The policy node sets the graph’s pipeline stage to **On Demand**. There is no manual `dt` input: the node checks the scene timestep against the exported timing. The runner applies decimation internally; do not add a second execution gate. It writes joint commands directly, so no **Articulation Controller** node is needed. Remove other controllers that write to the same joints.

## Save and share the graph

Save the stage to keep the graph, its input values, and its robot target. When you import a graph into another scene, select the robot in **targetPrim** and configure that scene’s physics timestep.

Saving a USD does not copy the policy files into it. Share the model, environment YAML, IO descriptor, and any actuator model files with the USD, or use URLs accessible to everyone who opens it.

For local files, use absolute paths or paths relative to the saved USD file containing the input values. Use absolute paths or URLs while the stage is unsaved. On another machine, check that all paths are valid and enable `isaacsim.robot.policy.examples` before pressing **Play**.

## Troubleshooting

- **No robot target:** Select exactly one robot using **targetPrim > Add Target**. The target must contain one articulation and must not be an instance or instance proxy.
- **Physics timestep mismatch:** Stop playback and set the active Physics Scene to the exported rate. For `sim.dt: 0.005`, this is 200 Hz, regardless of the viewport FPS. If the reported rate still differs from the selected scene, check for additional Physics Scenes and save and reopen the stage to reinitialize scene discovery.
- **Missing files or digest mismatch:** Check all artifact paths and use the digest for the exact exported model. Keep the model and both YAML files from the same training run.
- **Unsupported terms or tensor sizes:** Check the descriptor and model together. A custom policy may require a Python binding instead of this node.
- **Robot barely moves or falls:** Verify the command, robot USD, root placement, joint friction, actuator configuration, and ground contacts. Check that another controller is not writing to the same joints. Use the robot USD from the matching preset, not a similarly named asset.

After correcting an execution error, use **Stop**, then **Play** to retry. Errors remain latched until Stop. Pause retains controller history; Stop releases the runtime so the next Play initializes it again. Stop before changing the target, artifact files, or physics engine.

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
