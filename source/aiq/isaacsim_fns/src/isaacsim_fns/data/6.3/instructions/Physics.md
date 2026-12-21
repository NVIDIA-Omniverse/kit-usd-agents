# Physics

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Actuators
- Set Up Actuators from Python
- Author and Parse Actuators from USD
- Author Actuators from UI
- Drive an Actuated Robot from OmniGraph
- Tips
- Physics
- Physics Simulation Fundamentals
- Physics simulation tips
- Physics Data Flow and Engine Integration
- Newton Physics Backend
- Closed-loop DR Legs with Newton and Kamino
- Hydroelastic Contact
- Configure Hydroelastic Contact for a Nut-and-Bolt Assembly
- MPM Simulation
- Omniverse™ Physics and PhysX SDK Limitations
- Physics Inspector
- Physics Static Collision Extension
- Simulation Data Visualizer

<!-- page: newton_actuators_tutorials/index | Actuators -->

# Actuators

Tool Reference

**Note**

The `isaacsim.core.experimental.actuators` extension is **experimental**. Public APIs may contain breaking changes in future releases.

Actuators let you define a robot’s actuator behavior once, and run it identically in both Isaac Sim and Isaac Lab. The model is authored in USD (or built in Python) and travels with the robot asset, so the same actuator runs across applications without rewriting application-specific control code.

**Important**

Although these actuators are provided by the Newton library, they do **not** require Newton to be the physics backend. The actuators are evaluated on the application side and work with either supported physics backend (PhysX SDK or [Newton](Physics.md)). No backend switch is required to use them.

This tutorial series walks through driving a Franka Panda with external actuators, set up three different ways: from Python, in USD, and through an OmniGraph node.

## Why use actuators?

Actuators give you:

- **Cross-application portability.** Author an actuator model once and run it unchanged in both Isaac Sim and Isaac Lab — no rewrites or application-specific control code.
- **Modular actuator models.** Compose a controller with optional clamping stages and an input delay from the `newton.actuators` library.
- **USD authoring.** Actuator parameters can be authored directly onto a robot asset so the configuration travels with the USD file.

The rest of this series covers the Isaac Sim runtime class, `ArticulationActuators`, which discovers and applies these actuators on each physics tick.

## Anatomy of an actuator

Each actuator is a pipeline of three optional stages applied to one joint:

```text
target --> [delay] --> [controller] --> [clamping_1] --> … --> effort
```

- **CommandInterfaceDelay** *(optional)* — buffers the input target for *N* physics steps before the controller sees it. Models communication or actuator response latency.
- **Drive** *(required)* — the control law that produces a raw effort from the joint state and the (possibly delayed) target. Built-in controllers include `ActuatorControlPD`, `ActuatorControlPID`, `ActuatorControlNeuralMLP`, and `ActuatorControlNeuralLSTM`.
- **Clamping** *(optional, ordered list)* — post-drive stages that saturate or reshape the effort. Built-in clampings include `ClampingMaxEffort` (symmetric saturation), `ClampingEffortSpeed` (linear torque-speed envelope), and `ClampingPositionBased` (joint-position-dependent effort lookup).

Each stage is implemented as a Warp-accelerated subclass of `newton.actuators.ActuatorControlBase`, `ClampingBase`, or `CommandInterfaceDelay` provided by the `newton.actuators` library.

## The `ArticulationActuators` class

`ArticulationActuators` wraps a single `Articulation` and is responsible for, on each physics tick:

1. Reading joint positions and velocities from the articulation.
2. Stepping every owned actuator (delay –> controller –> clamping).
3. Writing the resulting per-DOF effort back to the articulation.
4. Zeroing the joint’s USD `DriveAPI` gains so the USD Physics drive does not fight the actuator output.

Three construction paths are supported:

**Discover from USD**

Pass an articulation root path. The constructor traverses the USD subtree, parses every `NewtonActuator` prim it finds, validates the target relationships, and builds the corresponding `Actuator` objects.

```python
    from isaacsim.core.experimental.actuators import ArticulationActuators

    actuated = ArticulationActuators(franka_path)
    # Compatible actuators are grouped, so one batch can drive several DOFs.
    print(f"Discovered {len(actuated.actuated_dof_indices)} actuated DOFs in {len(actuated.actuators)} batches")
    print(f"Actuated DOF indices: {actuated.actuated_dof_indices}")
```

Walked through in detail in [Author and Parse Actuators from USD](Physics.md).

**Build in Python**

Skip USD discovery and supply a list of `ActuatorConfig` objects paired with DOF names. Useful when the asset has no authored actuators or when iterating on parameters.

```python
    from isaacsim.core.experimental.actuators import ArticulationActuators
    from isaacsim.core.experimental.prims import Articulation

    # One Franka, so `n_robots` is 1 and each gain array has seven entries.
    n_robots = len(Articulation(FRANKA_PRIM_PATH))
    # Parameter arrays follow this joint-name order, not the articulation DOF index order.
    arm_joints = [f"panda_joint{i}" for i in range(1, 8)]
    config = build_pd_actuator_config(n_robots, KP_GAINS, KD_GAINS)

    actuated = ArticulationActuators.from_actuators(
        FRANKA_PRIM_PATH,
        actuators=[(config, arm_joints)],
    )

    print(f"Actuator groups: {len(actuated.actuators)}, arm joints: {len(arm_joints)}.")

    # A small armature on every DOF improves numerical stability when joints
    # are driven externally (the Newton-actuator effort can excite high-frequency
    # modes that the implicit USD drive would normally damp).  Real motors and
    # gearboxes also carry rotor inertia, so a non-zero armature is closer to
    # physical reality regardless of stability concerns.
    actuated.articulation.set_dof_armatures(0.1)
```

Walked through in detail in [Set Up Actuators from Python](Physics.md).

**Direct UI Authoring**

Create an actuator directly in the Isaac Sim UI with **Create** > **Physics** > **Newton** > **Newton actuator**

Walked through in detail in [Author Actuators from UI](Physics.md).

By default the wrapper registers a pre-physics callback and steps every actuator automatically; pass `auto_step_pre_physics=False` to drive stepping manually.

## Limitations

The current release makes a few simplifying assumptions you should be aware of before designing around it:

- **Only single-DOF joints can be externally actuated.** An actuator’s `newton:targets` relationship must point at a `PhysicsRevoluteJoint` or `PhysicsPrismaticJoint` prim, and exactly one such joint per actuator. Other joint types (e.g. `PhysicsSphericalJoint`, `PhysicsDistanceJoint`, `PhysicsFixedJoint`, or D6 joints) are not currently accepted.

## Learning Objectives

By the end of this series, you will be able to:

- **Build** an actuator in Python from stock Newton components, attach it to an articulation, and drive a robot to a position target.
- **Author** `NewtonActuator` prims onto a robot asset so the actuator configuration travels with the USD file across applications.
- **Drive** an actuated robot from OmniGraph using the `Articulation Actuators` node.

## Tutorials in This Series

- [Set Up Actuators from Python](Physics.md)
- [Author and Parse Actuators from USD](Physics.md)
- [Author Actuators from UI](Physics.md)
- [Drive an Actuated Robot from OmniGraph](Physics.md)

To get started, see [Set Up Actuators from Python](Physics.md).

### Related pages

- [Tips](Physics.md)

---

<!-- page: newton_actuators_tutorials/newton_actuators_python | Set Up Actuators from Python -->

# Set Up Actuators from Python

Tool Reference

**Note**

The `isaacsim.core.experimental.actuators` extension is **experimental**. APIs may change between releases.

This tutorial walks through building actuators in Python and attaching them to a Franka robot, without authoring any USD.

Just like how an `Articulation` object can represent multiple simulated robots in a batch, one `ArticulationActuators` object can manage many simulated actuators across those robots in the batch, organized into **actuator groups** for batched evaluation. Actuators in a group share the same drive type and pipeline structure, while their gains and effort limits can differ. This example uses one Franka with seven arm actuators in one group.

By the end of this tutorial you’ll know how to:

- Build an `ActuatorConfig` from the stock `newton.actuators` drives, clamping stages, and delays.
- Construct an `ArticulationActuators` from a list of Python configs, with one config controlling multiple joints.
- Drive an articulation to a position target through the actuator pipeline.

All code examples come from the standalone script `newton_actuators_python_example.py`.

Run it from your Isaac Sim installation directory.

**Linux**

```bash
# Actuators Python example
./python.sh standalone_examples/api/isaacsim.core.experimental.actuators/newton_actuators_python_example.py
```

**Windows PowerShell**

```powershell
# Actuators Python example
.\python.bat standalone_examples\api\isaacsim.core.experimental.actuators\newton_actuators_python_example.py
```

**Prerequisites**

- Read [Actuators](Physics.md) for the high-level structure of an actuator pipeline.

## Building a stock PD actuator config

`ActuatorConfig` is a thin bundle of three components: a required Newton `ActuatorControlBase` plus an optional list of `ClampingBase` stages and an optional `CommandInterfaceDelay`. The simplest case is a PD drive with no clamping and no delay. The `controller` field holds the drive. Here, `kp` and `kd` are lists of gains for the target joints on one robot, in the order of their names. For this single Franka, each list contains seven entries:

```python
def build_pd_actuator_config(n_robots: int, kp: list[float], kd: list[float]) -> ActuatorConfig:
    """Build an ActuatorConfig with a Newton ``ActuatorControlPD``.

    Args:
        n_robots: Number of robot instances covered by the actuator group.
        kp: Per-joint proportional gains in target name order, repeated for each robot.
        kd: Per-joint derivative gains in target name order, repeated for each robot.

    Returns:
        Actuator configuration containing the gains for every robot and target joint.
    """
    import warp as wp
    from isaacsim.core.experimental.actuators import ActuatorConfig
    from newton.actuators import ActuatorControlPD

    # Each array has `n_robots * len(kp)` entries. For this single Franka,
    # supply one gain per joint; joints in the same group can have different gains.
    pd_config = ActuatorConfig(
        controller=ActuatorControlPD(
            kp=wp.array(kp * n_robots, dtype=wp.float32),
            kd=wp.array(kd * n_robots, dtype=wp.float32),
        )
    )
    return pd_config
```

**Note**

Every per-actuator array needs `n_robots * n_target_dofs` entries. Here, `n_robots` is 1 and `n_target_dofs` is 7, so supply seven gains. Component parameters declared as shared, such as `CommandInterfaceDelay.max_delay`, apply to the entire group and are not repeated.

## Adding clamping and delay

Most real actuators need at least an effort limit. Append clamping stages to `ActuatorConfig.clamping` and optionally add a `CommandInterfaceDelay` for command-input latency. The `max_effort` list follows the same joint order as the gains. The `delay_steps` array also needs one entry per actuator:

```python
def build_pd_with_clamping_and_delay(
    n_robots: int, kp: list[float], kd: list[float], max_effort: list[float]
) -> ActuatorConfig:
    """Build an ActuatorConfig with PD control plus a max-effort clamp and an input delay.

    Each list describes the target joints on one robot, in target name order.
    Repeat the whole list for every robot instance.

    Args:
        n_robots: Number of robot instances covered by the actuator group.
        kp: Per-joint proportional gains in target name order, repeated for each robot.
        kd: Per-joint derivative gains in target name order, repeated for each robot.
        max_effort: Per-joint effort limits in target name order, repeated for each robot.

    Returns:
        Actuator configuration containing PD control, effort clamping, and a two-step input delay.
    """
    import warp as wp
    from isaacsim.core.experimental.actuators import ActuatorConfig
    from newton.actuators import ActuatorControlPD, ClampingMaxEffort, CommandInterfaceDelay

    config = ActuatorConfig(
        controller=ActuatorControlPD(
            kp=wp.array(kp * n_robots, dtype=wp.float32),
            kd=wp.array(kd * n_robots, dtype=wp.float32),
        ),
        clamping=[
            ClampingMaxEffort(max_effort=wp.array(max_effort * n_robots, dtype=wp.float32)),
        ],
        delay=CommandInterfaceDelay(
            delay_steps=wp.array([2] * (n_robots * len(kp)), dtype=wp.int32),
            max_delay=2,
        ),
    )
    return config
```

Three clamping types ship with Newton:

- `ClampingMaxEffort` — symmetric saturation to `[-max_effort, +max_effort]`.
- `ClampingEffortSpeed` — linear torque-speed effort limit.
- `ClampingPositionBased` — joint-position-dependent effort lookup table.

### Run with clamping and delay

Pass `--non-ideal` in the terminal to run the example with per-actuator effort limits and a two-step input delay:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.core.experimental.actuators/newton_actuators_python_example.py --non-ideal
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.core.experimental.actuators\newton_actuators_python_example.py --non-ideal
```

Without this flag, the example uses a PD drive without clamping or delay. Both modes use one group for all seven Franka arm actuators.

## Group joints in one config

Use `from_actuators()` to skip USD discovery and supply the configs directly. Pair each config with a **list of DOF names** to place the corresponding actuators in one group. A single DOF name is also accepted for a group containing one joint.

Joints in a group share the drive type, clamping stages, and delay structure, but their per-actuator parameters can differ. Here, every arm joint has a different `kp`, `kd`, and effort limit while sharing one actuator config. The effort limits are used by the `--non-ideal` variant:

```python
# Entries follow `panda_joint1` through `panda_joint7` order.
# `KP_GAINS[3] = 16.0` applies to `panda_joint4`, the fourth joint in the group.
# One actuator group can use different gains and effort limits for every joint.
KP_GAINS = [32.0, 30.0, 28.0, 16.0, 24.0, 22.0, 20.0]
KD_GAINS = [8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0]
MAX_EFFORTS = [90.0, 85.0, 80.0, 75.0, 20.0, 18.0, 16.0]
```

Build one config with those arrays and pass all seven arm joint names:

```python
    from isaacsim.core.experimental.actuators import ArticulationActuators
    from isaacsim.core.experimental.prims import Articulation

    # One Franka, so `n_robots` is 1 and each gain array has seven entries.
    n_robots = len(Articulation(FRANKA_PRIM_PATH))
    # Parameter arrays follow this joint-name order, not the articulation DOF index order.
    arm_joints = [f"panda_joint{i}" for i in range(1, 8)]
    config = build_pd_actuator_config(n_robots, KP_GAINS, KD_GAINS)

    actuated = ArticulationActuators.from_actuators(
        FRANKA_PRIM_PATH,
        actuators=[(config, arm_joints)],
    )

    print(f"Actuator groups: {len(actuated.actuators)}, arm joints: {len(arm_joints)}.")

    # A small armature on every DOF improves numerical stability when joints
    # are driven externally (the Newton-actuator effort can excite high-frequency
    # modes that the implicit USD drive would normally damp).  Real motors and
    # gearboxes also carry rotor inertia, so a non-zero armature is closer to
    # physical reality regardless of stability concerns.
    actuated.articulation.set_dof_armatures(0.1)
```

This creates **one actuator group** controlling the seven Franka arm joints. The wrapper steps that group once per physics step, processing all its actuators in parallel. Supplying seven separate `(config, name)` pairs creates seven groups instead; `from_actuators` does not merge them. Grouping reduces the number of actuator step calls and associated kernel launches. It does not reduce the number of actuators being simulated.

Use separate configs when joints need different drive types, clamping stages, or shared component parameters. A difference in per-actuator gains or effort limits alone does not require a separate config.

An empty target list, an unknown DOF name, or a DOF repeated within or across groups raises `ValueError`. Unknown-name errors also list the available DOFs.

**Note**

The construction snippet ends with a call to `set_dof_armatures()`. An armature is virtual rotor inertia that many physics engines add to joints to improve numerical stability. For externally-driven joints the actuator effort can excite high-frequency dynamics that the implicit USD drive normally damps for you. Real motors and gearboxes also carry significant rotor inertia, so a non-zero armature is closer to physical reality regardless of stability concerns. If you observe high-frequency instability, increasing the armature value may help.

## Driving the robot

By default, `ArticulationActuators` registers a callback that runs immediately before every physics step. On each call the callback reads the current joint state and target, evaluates each actuator group’s pipeline, and writes the resulting joint effort to the articulation. You don’t drive this loop yourself; once the `ArticulationActuators` wrapper is constructed, the actuators are live.

To send commands, write to the underlying `Articulation` exactly as you would without actuators; the callback picks the targets up on the next tick:

```python
    articulation = actuated.articulation

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    simulation_app.update()

    # Send a per-DOF position target. The PD drive reads it each tick.
    # Values match the Franka robot descriptor's default_q (home pose).
    target_positions = [0.8, -1.3, 0.0, -2.87, 0.0, 2.0, 0.75]
    arm_dof_indices = articulation.get_dof_indices(ARM_JOINTS)
    articulation.set_dof_position_targets(
        positions=target_positions,
        dof_indices=arm_dof_indices,
    )

    for _ in range(num_steps):  # ~4 seconds at 60 Hz
        simulation_app.update()
```

**The Franka converges to the home pose under the PD actuators, then has a feedforward applied at one joint.**

You can also send a feedforward effort that is added on top of the drive output via `set_dof_feedforward_effort_targets()`. With `kp` and `kd` set to zero this becomes a pure open-loop torque drive:

```python
    # Feedforward effort is added on top of the drive output every tick.
    # With kp = kd = 0 it becomes the entire output — a pure open-loop torque drive.
    feedforward_efforts = [50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    actuated.set_dof_feedforward_effort_targets(
        feedforward_efforts,
        dof_indices=arm_dof_indices,
    )
```

**Note**

You don’t have to attach an explicit actuator to every joint. In this tutorial the seven arm joints get explicit actuators while the two finger joints do not; those finger joints keep their authored `UsdPhysics.DriveAPI` stiffness and damping and behave exactly as they would on a stock Franka.

**Note**

The method `set_dof_feedforward_effort_targets()` only affects joints that have an explicit actuator. A feedforward value written to a DOF without an explicit actuator has no effect.

When you’re done, tear the wrapper down. `ArticulationActuators` is a context manager; `__exit__` calls `actuated.close()`, which deregisters all `SimulationManager` callbacks owned by the instance. The recommended idiom is to construct the wrapper directly inside the `with` statement so its lifetime is bounded by the block (`construct` below is whichever factory you wrote — for example `from_actuators()` or the `construct_articulation_actuators` helper from earlier in this tutorial):

```python
        # Recommended teardown pattern: construct ``ArticulationActuators`` inside
        # the ``with`` statement so the wrapper's lifetime is bounded by the block.
        # ``__exit__`` calls ``actuated.close()``, which deregisters every
        # ``SimulationManager`` lifecycle callback owned by the instance and is
        # guaranteed to run even if the body raises.
        with construct() as actuated:
            drive_to_target(actuated, num_steps=10 if args.test else 240)
```

If a `with` block isn’t convenient — for example, when the construction and use happen in different scopes — call `actuated.close()` explicitly when finished. Either path unhooks the pre-physics callback so the wrapper stops updating actuator efforts each tick; the articulation itself is unaffected and continues to exist on the stage.

**Note**

The built-in drives, clampings, and delays cover almost every case. If you do need something custom, `ActuatorConfig` accepts any user-written subclass of `newton.actuators.ActuatorControlBase`, `ClampingBase`, or `CommandInterfaceDelay` — refer to the Newton documentation for the base-class contracts. Custom subclasses cannot be authored in USD; attach them via `from_actuators()`.

## What’s next

- [Author and Parse Actuators from USD](Physics.md) — bake an actuator configuration into the robot USD so it is rebuilt automatically on load and travels with the asset between Isaac Sim and Isaac Lab.
- [Drive an Actuated Robot from OmniGraph](Physics.md) — drive an actuated robot from OmniGraph.

---

<!-- page: newton_actuators_tutorials/newton_actuators_usd | Author and Parse Actuators from USD -->

# Author and Parse Actuators from USD

Tool Reference

**Note**

The `isaacsim.core.experimental.actuators` extension is **experimental**. The Newton USD schema names (`NewtonActuator`, `NewtonPDControlAPI`, …) are part of the shared Newton schema and are also subject to change.

This tutorial shows how to bake an actuator configuration directly into a robot’s USD file, so that the actuator pipeline is reconstructed automatically every time the asset is loaded — by either Isaac Sim or Isaac Lab.

Authoring actuators on the asset is the recommended path when:

- You want the same robot file to behave identically across applications (Isaac Sim and Isaac Lab).
- You are bundling a robot package for distribution: hand-tuned gains, effort limits, and motor curves all travel with the file.

By the end of this tutorial you’ll know how to:

- Author `NewtonActuator` prims with the `add_actuator()` helper.
- Inspect the resulting USDA so you can hand-edit it later.
- Save the stage and re-open it so the actuators are discovered automatically.

All code examples come from the complete, runnable file `newton_actuators_usd_example.py`.

Run the example from your Isaac Sim installation directory.

**Linux**

```bash
# Actuators USD example
./python.sh standalone_examples/api/isaacsim.core.experimental.actuators/newton_actuators_usd_example.py
```

**Windows PowerShell**

```powershell
# Actuators USD example
.\python.bat standalone_examples\api\isaacsim.core.experimental.actuators\newton_actuators_usd_example.py
```

**Prerequisites**

- Read [Actuators](Physics.md) for the actuator pipeline overview.
- Familiarity with USD references and API schemas.

## The actuator USD schema

An actuator is a USD prim of type `NewtonActuator`, placed under the articulation root inside an `Actuators` scope. It carries:

- A `newton:targets` relationship pointing at the joint it drives
- One **controller** API schema (e.g. `NewtonPDControlAPI`, `NewtonPIDControlAPI`, `NewtonNeuralControlAPI`) and the corresponding `newton:*` attributes.
- Zero or more **clamping** API schemas (`NewtonMaxEffortClampingAPI`, `NewtonEffortSpeedClampingAPI`, `NewtonPositionBasedClampingAPI`).
- An optional **delay** API schema (`NewtonActuatorDelayAPI`).

A minimal authored prim looks like:

```usda
def NewtonActuator "panda_joint1_actuator" (
    prepend apiSchemas = ["NewtonPDControlAPI", "NewtonMaxEffortClampingAPI"]
)
{
    rel newton:targets = </World/Franka/panda_link0/panda_joint1>
    float newton:kp = 400.0
    float newton:kd = 40.0
    float newton:maxEffort = 87.0
}
```

**Note**

The Python runtime `ArticulationActuators` can model many physical actuators, and a Newton `Actuator` can batch multiple physical actuators. Each USD `NewtonActuator` prim represents one physical actuator with one target joint and scalar PD/PID gains. Author a separate prim for each joint.

Any application that understands the Newton USD schema can parse the same prim and recover the same actuator pipeline. This is what lets the same asset move between Isaac Sim and Isaac Lab.

## Authoring with `add_actuator`

Hand-writing USDA is fine for one-off tweaks, but for setup-time configuration the easiest path is the `add_actuator()` helper. It takes Python config dataclasses, validates them, defines the `NewtonActuator` prim under `{articulation_root}/Actuators/{name}`, applies the appropriate API schemas, and authors the corresponding `newton:*` attributes — all in one call.

```python
    from isaacsim.core.experimental.actuators import (
        MaxEffortClampingConfig,
        PDControlConfig,
        add_actuator,
    )

    # Per-joint kp, kd, and effort limits
    JOINT_PARAMS = {
        "panda_joint1": {"kp": 67.0, "kd": 8.0, "max_effort": 1000.0},
        "panda_joint2": {"kp": 66.0, "kd": 8.0, "max_effort": 1000.0},
        "panda_joint3": {"kp": 65.0, "kd": 8.0, "max_effort": 1000.0},
        "panda_joint4": {"kp": 64.0, "kd": 8.0, "max_effort": 1000.0},
        "panda_joint5": {"kp": 63.0, "kd": 8.0, "max_effort": 1000.0},
        "panda_joint6": {"kp": 62.0, "kd": 8.0, "max_effort": 1000.0},
        "panda_joint7": {"kp": 61.0, "kd": 8.0, "max_effort": 1000.0},
    }

    for joint_name, p in JOINT_PARAMS.items():
        add_actuator(
            franka_path,
            target_names=joint_name,
            name=f"{joint_name}_actuator",
            controller=PDControlConfig(kp=p["kp"], kd=p["kd"]),
            clamping=[MaxEffortClampingConfig(max_effort=p["max_effort"])],
        )
```

The `target_names` argument accepts a joint name as a string or a list containing exactly one joint name and matches against the **leaf segment** of its USD path. Passing `"panda_joint1"` resolves to the full path of that joint under the articulation root. The helper validates that the name matches exactly one joint; if the name is ambiguous or absent, it raises `ValueError`. Empty lists and lists containing multiple names also raise `ValueError`. To author actuators for multiple joints, call `add_actuator` once per joint, with a distinct actuator name for each call, as shown above.

Each clamping type may appear at most once per actuator. Multiple clamps can be composed together:

```python
clamping=[
    MaxEffortClampingConfig(max_effort=87.0),
    DCMotorClampingConfig(saturation_effort=120.0, velocity_limit=10.0, max_motor_effort=87.0),
]
```

### Inspecting the authored prims

The standalone script flattens the `Actuators` subtree to USDA and prints it to the terminal right after authoring, so you can verify exactly what was written before exporting. The output should look like:

```text
=== Authored Newton actuator prims (USDA) ===
#usda 1.0

over "panda"
{
    def "Actuators"
    {
        def NewtonActuator "panda_joint1_actuator" (
            prepend apiSchemas = ["NewtonPDControlAPI", "NewtonMaxEffortClampingAPI"]
        )
        {
            float newton:bias = 0
            float newton:kd = 8
            float newton:kp = 67
            float newton:maxEffort = 1000
            rel newton:targets = </panda/panda_link0/panda_joint1>
        }

        def NewtonActuator "panda_joint2_actuator" (
            prepend apiSchemas = ["NewtonPDControlAPI", "NewtonMaxEffortClampingAPI"]
        )
        {
            float newton:bias = 0
            float newton:kd = 8
            float newton:kp = 66
            float newton:maxEffort = 1000
            rel newton:targets = </panda/panda_link1/panda_joint2>
        }

        def NewtonActuator "panda_joint3_actuator" (
            prepend apiSchemas = ["NewtonPDControlAPI", "NewtonMaxEffortClampingAPI"]
        )
        {
            float newton:bias = 0
            float newton:kd = 8
            float newton:kp = 65
            float newton:maxEffort = 1000
            rel newton:targets = </panda/panda_link2/panda_joint3>
        }

        def NewtonActuator "panda_joint4_actuator" (
            prepend apiSchemas = ["NewtonPDControlAPI", "NewtonMaxEffortClampingAPI"]
        )
        {
            float newton:bias = 0
            float newton:kd = 8
            float newton:kp = 64
            float newton:maxEffort = 1000
            rel newton:targets = </panda/panda_link3/panda_joint4>
        }

        def NewtonActuator "panda_joint5_actuator" (
            prepend apiSchemas = ["NewtonPDControlAPI", "NewtonMaxEffortClampingAPI"]
        )
        {
            float newton:bias = 0
            float newton:kd = 8
            float newton:kp = 63
            float newton:maxEffort = 1000
            rel newton:targets = </panda/panda_link4/panda_joint5>
        }

        def NewtonActuator "panda_joint6_actuator" (
            prepend apiSchemas = ["NewtonPDControlAPI", "NewtonMaxEffortClampingAPI"]
        )
        {
            float newton:bias = 0
            float newton:kd = 8
            float newton:kp = 62
            float newton:maxEffort = 1000
            rel newton:targets = </panda/panda_link5/panda_joint6>
        }

        def NewtonActuator "panda_joint7_actuator" (
            prepend apiSchemas = ["NewtonPDControlAPI", "NewtonMaxEffortClampingAPI"]
        )
        {
            float newton:bias = 0
            float newton:kd = 8
            float newton:kp = 61
            float newton:maxEffort = 1000
            rel newton:targets = </panda/panda_link6/panda_joint7>
        }
    }
}
```

The parent `"panda"` prim shows up as an `over` because the printed layer only contains the authored `Actuators` subtree — the rest of the Franka asset lives in the original USD file and is composed in at load time. Each `NewtonActuator` carries the controller and clamping API schemas, the corresponding `newton:*` attributes, and a `newton:targets` relationship pointing at the joint it drives.

## Saving the stage

Once authored, the actuator prims are part of the stage and persist exactly like any other USD content. Flatten the stage to a single file so it can be distributed:

```python
    stage = stage_utils.get_current_stage(backend="usd")
    stage.Export(out_path.as_posix())
```

Open the exported file in any USD-aware text editor or USD viewer to confirm the `Actuators` scope, the `newton:*` attributes, and the `newton:targets` relationships are intact.

## Discovering authored actuators

When you construct `ArticulationActuators` with just an articulation root, it walks the USD subtree, finds every `NewtonActuator` prim, parses its applied API schemas, and rebuilds the actuator pipeline:

```python
    from isaacsim.core.experimental.actuators import ArticulationActuators

    actuated = ArticulationActuators(franka_path)
    # Compatible actuators are grouped, so one batch can drive several DOFs.
    print(f"Discovered {len(actuated.actuated_dof_indices)} actuated DOFs in {len(actuated.actuators)} batches")
    print(f"Actuated DOF indices: {actuated.actuated_dof_indices}")
```

No further wiring is needed — the pre-physics callback is registered automatically and the actuators take over the moment the timeline starts.

## Round-trip: author, save, re-open, discover

The most useful pattern is the full round-trip: author once on a base asset, flatten to disk, then load the saved file in any application that understands the Newton schema:

```python
    success, stage = stage_utils.open_stage(out_path.as_posix())
    assert success, f"Failed to open exported stage at {out_path}"

    # The articulation root is the asset's default prim, preserved by Export.
    franka_path = stage.GetDefaultPrim().GetPath().pathString

    from isaacsim.core.experimental.actuators import ArticulationActuators

    # Use ArticulationActuators as a context manager so its SimulationManager
    # callbacks are deregistered deterministically on exit.
    with ArticulationActuators(franka_path) as actuated:
        # For sim stability, and simulation of the reflected inertia (armature) of the actuator.
        actuated.articulation.set_dof_armatures(0.1)
        try:
            assert len(actuated.actuated_dof_indices) == 7, "Expected 7 actuated DOFs on the Franka arm"

            timeline = omni.timeline.get_timeline_interface()
            timeline.play()
            simulation_app.update()
            for _ in range(120):
                simulation_app.update()
        finally:
            omni.timeline.get_timeline_interface().stop()
```

The same exported file can be loaded in Isaac Lab, where its runtime integration layer parses the same `NewtonActuator` prims and recovers the same effective control law.

## Hand-editing authored actuators

After authoring, the Franka actuators on the example asset look like this in the saved USDA:

```usda
def Scope "Actuators"
{
    def NewtonActuator "panda_joint1_actuator" (
        prepend apiSchemas = ["NewtonPDControlAPI", "NewtonMaxEffortClampingAPI"]
    )
    {
        rel newton:targets = </World/Franka/panda_link0/panda_joint1>
        float newton:kp = 400.0
        float newton:kd = 40.0
        float newton:maxEffort = 87.0
    }

    # ... one prim per joint ...
}
```

Tweaks like adjusting a gain or raising an effort cap can be made by editing attributes directly.

## Limitations

- **Custom drive subclasses.** Subclasses of `newton.actuators.ActuatorControlBase` defined in user code (see [Set Up Actuators from Python](Physics.md)) do not have a corresponding USD schema and cannot be authored or discovered this way. Use the Python construction path for those.
- **Homogeneous instances.** When the articulation prim is referenced multiple times (a robot fleet), all instances share the same authored actuator parameters.

## What’s next

- [Author Actuators from UI](Physics.md) — authoring actuators from UI
- [Drive an Actuated Robot from OmniGraph](Physics.md) — drive a USD-authored actuated robot from OmniGraph using the `Articulation Actuators` node.

---

<!-- page: newton_actuators_tutorials/newton_actuators_ui | Author Actuators from UI -->

# Author Actuators from UI

Tool Reference

**Note**

Though `NewtonActuator` is not specific to Newton, the UI elements for creating it and its related schemas are provided by `isaacsim.physics.newton.ui`. The standard Isaac Sim application loads this extension. You can author actuators with either PhysX or Newton selected.

## Start Isaac Sim

Launch Isaac Sim using `./isaac-sim.sh` on Linux or `isaac-sim.bat` on Windows. Keep the timeline stopped while creating an actuator. No physics backend switch is required.

## Load In Franka Asset

You can find the Franka Panda example used in the python and usd example in **Content** > **Isaac** > **Robots** > **FrankaRobotics** > **FrankaPanda** > **franka.usd**

## Create an actuator

Stop the simulation, then choose **Create** > **Physics** > **Newton** > **Newton actuator**.

1. Choose the Franka **Articulation** and `panda_joint1` in **Target joint**.
2. Set **Name** to `panda_joint1_actuator` and **Drive** to **PD**.
3. Set **Kp** to `32` and **Kd** to `8`. Leave **Const Effort** at `0`.
4. Under **Clamping**, enable **Max Effort** and set its value to `1000`.
5. Click **Create**.

The dialog separates configuration into three sections:

- **Drive**: choose **PD**, **PID**, or **Neural** and edit its parameters.
- **Delay**: enable the checkbox to set the delay in simulation steps.
- **Clamping**: independently enable **Max Effort**, **DC Motor**, and **Position Based**. Multiple clamping types can be enabled together.

Only the selected drive and enabled stages are authored. Switching drives preserves delay and clamping settings. Disabling an optional stage hides its fields and excludes it from validation; its values remain available when re-enabled. Lookup tables accept comma-separated numbers. **Create** remains disabled until the selected joint, destination, and enabled settings are valid. The status text explains what is missing.

If no articulation is available, create or import one with a movable joint, then click **Refresh**. The actuator is created under the articulation’s `Actuators` scope in the current edit layer. **Cancel** leaves the stage unchanged, and **Undo** reverses the complete creation.

After creation, edit values in **Properties**. The existing **Add** > **Physics** > **Newton** options remain available to add delay and clamping. To replace a drive, remove its controller section in **Properties**, then add the replacement from that menu. Repeat for `panda_joint2` through `panda_joint7`, with one actuator per joint.

You can use the PD settings from the python tutorial.

```python
KP_GAINS = [32.0, 32.0, 32.0, 16.0, 32.0, 32.0, 32.0]
KD_GAINS = [8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0]
MAX_EFFORTS = [1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0]
```

## What’s next

- [Drive an Actuated Robot from OmniGraph](Physics.md) — drive a USD-authored actuated robot from OmniGraph using the `Articulation Actuators` node.

---

<!-- page: newton_actuators_tutorials/newton_actuators_omnigraph | Drive an Actuated Robot from OmniGraph -->

# Drive an Actuated Robot from OmniGraph

Tool Reference

**Note**

The `isaacsim.core.experimental.actuators` extension is **experimental**. Node inputs and behavior may change in future releases.

This tutorial walks through driving an actuated robot from OmniGraph using the **Articulation Actuators** node provided by `isaacsim.core.experimental.actuators`.

The node is intentionally thin: on each `execIn` pulse it lazily constructs an `ArticulationActuators` for the configured `robotPath` and (optionally) writes a feedforward effort target. All actuator pipeline parameters — controllers, clamping, delays — come from `NewtonActuator` prims authored on the asset.

**Important**

**The Articulation Actuators node only works on robots whose actuators are authored in USD.** It does not expose the Python construction path (`ArticulationActuators.from_actuators`). If your actuator configuration is Python-built or relies on a custom `newton.actuators.ActuatorControlBase` subclass, drive it from a Python script or a custom OmniGraph Python node instead — see [Set Up Actuators from Python](Physics.md).

By the end of this tutorial you’ll know how to:

- Build a minimal OmniGraph that drives a USD-authored actuated robot.
- Send per-DOF feedforward effort commands through the node.

Run the example from your Isaac Sim installation directory.

**Linux**

```bash
# Actuators OmniGraph example
./python.sh standalone_examples/api/isaacsim.core.experimental.actuators/newton_actuators_omnigraph_example.py
```

**Windows PowerShell**

```powershell
# Actuators OmniGraph example
.\python.bat standalone_examples\api\isaacsim.core.experimental.actuators\newton_actuators_omnigraph_example.py
```

**Prerequisites**

- A robot asset with `NewtonActuator` prims already authored — see [Author and Parse Actuators from USD](Physics.md).
- Familiarity with [OmniGraph](Omnigraph.md).

## The Articulation Actuators node

The node ships under the **Newton Actuators** category in the graph editor’s node search. Its full name is `Articulation Actuators`.

Inputs:

| Name | Type | Description |
| --- | --- | --- |
| `execIn` | execution | Trigger pulse. When `autoStepPrePhysics` is true, this is a no-op for stepping but still drives feedforward writes. |
| `robotPath` | string | Articulation root prim path. Changing this after first compute destroys and recreates the underlying `ArticulationActuators`. |
| `autoStepPrePhysics` | bool | When true (default), the underlying wrapper registers a pre-physics callback and steps the actuators automatically every tick. When false, the node calls `step_actuators` itself on each `execIn`. |
| `stepDt` | double | Physics timestep (seconds) used when `autoStepPrePhysics` is false. Default `0.016667` (60 Hz). |
| `feedforwardCommand` | float[] | Per-DOF feedforward effort. Empty array skips the call. |
| `indices` | int[] | Articulation instance indices the feedforward applies to. Empty array applies to all instances. |
| `dofIndices` | int[] | DOF indices the feedforward applies to. Empty array applies to all DOFs. |

The node has no output pins; effort is written directly to the articulation.

## The example graph

The example graph used by this tutorial looks like this:

**The example Action Graph opened in the editor: tick driver, robot-path constant, per-DOF pose constants feeding a target-position array, the Articulation Actuators node, and the Articulation Controller node.**

It contains:

- **On Playback Tick** — emits an execution event every frame while the simulation is playing.
- **Robot Path** (a *Constant String* node) — holds the articulation root prim path. Wiring it once and fanning it out keeps a single source of truth so the actuator and controller nodes can never drift out of sync.
- **Target Positions** (a *Construct Array* node, sized to the articulation’s DOF count) — aggregates one value per DOF into the `double[]` `positionCommand` the controller expects. For a Franka that’s 9 entries: 7 arm joints followed by 2 finger joints.
- **Pose0 … Pose8** (one *Constant Double* per DOF) — the actual home-pose numbers. Each is wired into the corresponding `inputN` slot of the Construct Array. Splitting the targets across one constant per DOF makes it trivial to inspect and tweak any single joint target in the editor.
- **Articulation Actuators** — the experimental actuator node. Reads `robotPath` from the constant.
- **Articulation Controller** — the standard Isaac Sim node that writes position / velocity / effort commands onto the articulation. Reads `robotPath` from the same constant and `positionCommand` from the Construct Array’s output.

The wiring is:

- Both the Articulation Actuators and the Articulation Controller have their `execIn` connected to On Playback Tick’s `tick`.
- The Robot Path constant feeds `robotPath` on both actuator-side nodes.
- Each Pose constant feeds the corresponding `inputN` slot on the Construct Array; the Construct Array’s `array` output feeds `positionCommand` on the Articulation Controller.

**Note**

The Articulation Actuators node only needs to fire **once** to bootstrap itself: on its first `execIn` pulse it lazily constructs the underlying `ArticulationActuators`, which then registers its own pre-physics callback and runs the actuators on every physics step independent of further graph ticks. We still feed it from On Playback Tick in this example because subsequent ticks are what re-apply the `feedforwardCommand` input (when wired).

The Articulation Controller, by contrast, does need to tick every frame so its `positionCommand` is re-asserted onto the articulation.

## Authoring the graph

In a typical workflow you author this graph by hand in the Action Graph editor — drop in the nodes shown above, fill in the constant string with the articulation root path and the per-DOF Constant Doubles with your target joint positions, and wire them up as described. See [Isaac Sim OmniGraph Tutorial](Omnigraph.md) for a walkthrough of the editor.

To reproduce the screenshot above without authoring the graph by hand, a runnable companion script is provided at `standalone_examples/api/isaacsim.core.experimental.actuators/newton_actuators_omnigraph_example.py`. It opens the Franka asset, authors actuator prims onto it, builds the graph programmatically, plays the simulation, and keeps the kit window open so you can open the Action Graph editor and inspect or modify the graph live:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.core.experimental.actuators/newton_actuators_omnigraph_example.py
```

**Windows PowerShell**

```powershell
.\python.bat standalone_examples\api\isaacsim.core.experimental.actuators\newton_actuators_omnigraph_example.py
```

Once the script is running you can edit the per-DOF Constant Double values directly in the graph editor and watch the robot follow the new targets in real time:

**Editing the per-DOF target values in the Action Graph editor drives the Franka through the Articulation Controller and the authored Newton actuators.**

## Adding a feedforward source

Feedforward effort is added on top of the controller output by every actuator each tick. It is the right input for gravity-compensation torques, learned residual policies, or any open-loop torque component.

Wire a per-DOF `float[]` array (typically a **Constant Float Array** node, or any upstream node that produces a `float[]`) into the **feedforwardCommand** input of the Articulation Actuators node. If the array is shorter than the full DOF count, also wire a per-DOF `int[]` index array into **dofIndices** so the actuator knows which DOFs the feedforward applies to.

## Manual stepping (advanced)

Setting `autoStepPrePhysics` to **false** disables the pre-physics callback that the underlying `ArticulationActuators` registers, and the node steps the actuators itself on each `execIn` pulse using `stepDt`.

This is useful when you need:

- Deterministic ordering between feedforward writes and the actuator step inside the same graph evaluation tick, or
- Stepping at a rate other than the physics rate (e.g. for analysis).

Be aware that the timeline still drives physics independently — manually stepping the actuators faster than physics is usually not useful. In nearly all cases the default (auto-stepping) is what you want.

## Limitations

- **USD discovery only.** The node has no Python equivalent of `from_actuators()`. If your actuator pipeline is built in Python, drive it with a Python script (see [Set Up Actuators from Python](Physics.md)) or wrap it in a custom OmniGraph Python node.

---

<!-- page: newton_actuators_tutorials/newton_actuators_tips | Tips -->

# Tips

Tool Reference

A short collection of practical tips for getting stable, realistic behavior out of externally-driven actuators.

## Add armature for stability and realism

Externally-driven joints can excite high-frequency dynamics that the implicit USD drive normally damps for you. The simplest fix — and one that also makes the simulation more physically realistic — is to add a small **armature** (virtual rotor inertia) to every actuated DOF via `set_dof_armatures()`.

For a typical DC motor driving a joint through a gearbox, the effective armature seen at the joint is:

\[I_\text{armature} \;=\; I_\text{rotor} \cdot N^2\]

where \(I_\text{rotor}\) is the motor’s rotor inertia and \(N\) is the gear ratio. Real actuators with very high gear ratios contribute *significant* armature at the joint — often dominating all other inertias of the robot — so a non-zero armature is closer to physical reality regardless of stability concerns.

## Increase the physics rate for high-gain actuators

If your controller gains are very high (stiff PD, aggressive PID, neural policies that produce large efforts), the physics integrator may be coarse at the default 60 Hz timestep. Raising the physics rate will make the integration for accurate. Real actuators often run in the range of 1-10 kHz to achieve very low tracking errors while maintaining stability. Such high rates are not are not currently recommended in Isaac Sim, but increasing the physics rate can still significantly increase accuracy when very low tracking error is desired.

```python
from isaacsim.core.simulation_manager import SimulationManager

SimulationManager.set_physics_dt(1.0 / 120.0)
```

The cost is proportionally more compute per simulated second.

## Symptom: high-frequency vibration

If your robot exhibits visible high-frequency oscillation — typically faster than the natural frequency of the joints — it almost always means one of the two tips above is being violated:

- The actuated joints are missing armature (or have far less than the real hardware would carry through its gearbox).
- The physics rate is too low for the gains you’re using.

The fix is one (or both) of:

- Increase the armature on the affected DOFs (start by ~10× the value you have, or compute it from the rotor-inertia / gear-ratio formula above).
- Increase the physics rate (e.g. from 60 Hz to 120 or 200 Hz).

---

<!-- page: physics/index | Physics -->

# Physics

Tool Reference

On a high-level, simulations with Omniverse™ Physics work as follows:

- The USD Physics schema of robot and environment assets are parsed and corresponding simulation objects are created in the selected physics backend.
- Then, for each discrete-time step of the simulation, Physics advances the simulation objects given their current state and additional inputs such as, for example, control-policy torques.
- The updated state is written back to USD by default, where the state can be further processed by the user, a reinforcement-learning policy, or other extensions such as the Omniverse RTX Renderer.
- Omniverse™ Physics propagates runtime changes to physics parameters in USD to the physics objects.

Isaac Sim supports multiple physics backends: the default [PhysX](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/index.html) backend and the experimental [Newton](Physics.md) backend.

- [Physics Simulation Fundamentals](Physics.md)
- [Physics simulation tips](Physics.md)
- [Physics Data Flow and Engine Integration](Physics.md)
- [Newton Physics Backend](Physics.md)
- [Omniverse™ Physics and PhysX SDK Limitations](Physics.md)

## Tools

- [Physics Inspector](Physics.md)
- [Physics Static Collision Extension](Physics.md)
- [Simulation Data Visualizer](Physics.md)

## Additional Resources

- Omniverse™ Physics [core documentation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/index.html) and [programming guide](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/index.html)
- [USD Physics Schemas](https://openusd.org/release/api/usd_physics_page_front.html) and PhysX SDK-engine-specific [Physx Schemas](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/annotated.html)
- Explore further Omniverse [simulation extensions](https://docs.omniverse.nvidia.com/extensions/latest/ext_simulation.html#simoverview).
- [PhysX SDK](https://nvidia-omniverse.github.io/PhysX/physx/5.4.2/index.html)
- [Omniverse Visual Debugger](https://nvidia-omniverse.github.io/PhysX/physx/5.4.2/docs/OmniVisualDebugger.html)
- [Flow: Fluid Dynamics](https://docs.omniverse.nvidia.com/extensions/latest/ext_fluid-dynamics.html)
- [NVIDIA Warp](https://nvidia.github.io/warp/index.html)

---

<!-- page: physics/simulation_fundamentals | Physics Simulation Fundamentals -->

# Physics Simulation Fundamentals

Tool Reference

## Physics in USD Schemas

The physics properties of assets are all well-defined using [USD Physics Schemas](https://openusd.org/release/api/usd_physics_page_front.html) and [Physx Schemas](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/annotated.html) . The documentation of Physics properties and how to access them in code is defined in C++, but you can follow [these guidelines](https://developer.nvidia.com/usd/apinotes) to find the equivalent calls in Python. For example, where generic names are used to represent an arbitrary API, the general usage is:

```python
import omni.usd
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()
prim = stage.GetPrimAtPath("/Path/To/Prim")
physics_api_prim = UsdPhysics.SomePhysicsAPI(prim)
physx_api_prim = PhysxSchema.AnotherPhysxAPI(prim)

# Check if the API is Applied, if not, Apply it.
if not physics_api_prim:
    physics_api_prim = UsdPhysics.SomePhysicsAPI.Apply(prim)

physics_attr = physics_api_prim.GetSomePhysicsAttr()
physx_attr = physx_api_prim.GetPhysxAttr()

# Check if Attribute is authored, otherwise create it
if not physics_attr:
    physics_attr = physics_api_prim.CreateSomePhysicsAttr(1.0)
print(physics_attr.Get())
physics_attr.Set(10.0)
```

In some cases, you may need to have additional parameters when casting the Prim to a given API, for example, [Joint State](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_joint_state_a_p_i.html#afff2009176797852a1389d7244caa875) does require the joint type (“Prismatic”, or “Angular”, for instance). In these cases the C++ signature will contain a “TfToken” type. Replace it with a basic string and it should work in Python.

If you need to know the attribute name of some physics attribute you see on the UI, Hover over the attribute in the properties panel, and it will show its name in the tooltip. The attribute name standard is `schema_name:attribute_name`, so for example something like `physics:velocity` on a rigid body means it’s using the Physics Rigid Body API and the attribute name is `velocity`, so the corresponding attribute getter would be `UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr()`.

## Simulation Timeline

Simulation time **differs** from real-time. Depending on system configuration and the size of the simulated environment, each time step may be computed faster or slower than the time it’s simulating, resulting in a warped speed if results are presented sequentially (often, physics simulation in Isaac Sim is faster than real-time). To mitigate this, Isaac Sim is configured by default with a limiter to match real-time speed.

Moreover, the simulation may run at a faster pace than rendering, meaning there may be more than one simulation time-step occurring in the background for every rendered frame. In the simplified example below, the simulation is set to run at 120 time steps per second, while rendering is set to 60 frames per second, resulting in two physics steps per rendered frame:

**Note**

The physics step time doesn’t necessarily coincide with system time (from the simulation start). In cases where the simulation can run faster than real-time, it’s possible to run an accelerated version of the simulation in a timeline without rendering or frame-rate blocking.

Ideally, simulation and rendering would match or be multiples of each other, but when this isn’t the case, each rendered frame may contain an uneven number of simulation timesteps. For example, simulation set to 100 steps per second, rendering set to 30 frames per second, resulting in most render updates having 3 simulation steps but occasionally 4 in a frame.

There are three event streams on the timeline (among a few others, but these are notably the most relevant for Isaac Sim). You can subscribe directly to Simulation Events or to Frame update events, either pre or post-rendering. OmniGraph nodes are typically updated on a pre-render event, but there are ways to set them to update on different events, such as every physics step.

### Configuring Frame Rate

The stage’s **Timecodes per second** can be configured by adjusting the current stage metadata. In the **Layer** tab, select the **Root Layer**, and in the properties panel modify the **Timecodes per second** property. Under the GUI default `/app/player/useFixedTimeStepping=true`, the timeline uses `1 / TimeCodesPerSecond` as its per-tick `dt`, so this value sets the simulation’s wall-clock playback rate as well as the recorded animation rate. The physics step rate is configured separately on the Physics Scene (see **Configuring Simulation Timesteps** below); for the relationship between the three rates, see [Architecture: Timeline, Physics, and the Renderer](Sensors.md).

### Configuring Simulation Timesteps

Simulation steps per second are determined in the Physics Scene. If there’s no Physics scene in your stage, it uses the default value, which is 60 steps per second.

To add a Simulation Scene element:

1. Click on **Create** > **Physics** > **Simulation Scene**.
2. Select the Simulation scene.
3. In the Properties panel check the element **Simulation Steps per Second**.

For more details on other parameters in the Physics Scene, refer to [Omniverse Physics Developer Guide](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/index.html).

## Simulation Components

Prims in a USD stage do not have physics enabled by default, but you may add simulation properties through the UI or using Python scripts. The following creates an example scene to which elements are added as we progress through the basic physics object types.

To begin, create a new scene and add a ground plane to it: **File** > **New**, then **Create** > **Physics** > **Ground Plane**.

### Rigid Body

This is the most basic element. Adding rigid body dynamics enables an element to be subject to gravitational acceleration and other external forces.

1, Add a container to use as our Rigid Body: **Create** > **Xform**. 2. Move it up to `Z=10` in the properties panel. 3. To make it a rigid body, right-click on it in the stage, then **Add** > **Physics** > **Rigid Body**.

Verify that the Xform is now be a rigid body, although you may not see much because it has no visual meshes.

You can fix that by nesting a Cube in it:

1. **Create** > **Mesh** > **Cube**, and drag it into the Xform.
2. Ensure the cube’s Translate is set to [0,0,0.5].

After you’ve completed the same setup as the screenshot above, hit play and see what happens:

Review the following:

- Notice how the Z position gets updated as the object falls - this is because we are highlighting the rigid body directly. Try again selecting the cube, and you’ll notice that it doesn’t change.
- The cube falls straight through the ground. We need to let the simulation know it needs to collide with other objects.

### Colliders

To make our rigid body collide, you must indicate to the simulation that you want it to. For that, there’s the Collider API.

1. Select the Cube prim, and click on the **Add Button** > **Physics** > **Collider**.
2. Run the simulation again and verify that the rigid body stops at the ground.

Colliders can also be added to non-movable objects. Let’s experiment:

1. Create a new cube and place it at Z=3.0.
2. Then change its scale to [2,2,0.01] to create a 2x2 meter platform.
3. Add the collider to it just like before, without adding the Rigid body.

Play the simulation again, and verify that this is the result:

Raise the Xform position to `Z=80`. Play the simulation again.

With this example, you are solving some of the common issues of physics simulation. Because time is discretized, if objects move too fast, during one time-step the object is above the platform, and in the next it has completely passed through it, with no collision captured. This doesn’t occur with the ground plane because it implements a “force field” that pushes penetrated objects towards the ground surface.

To remedy this, enable an option in the physics scene called **Enable CCD** (Continuous Collision Detection). CCD sweeps the object from one pose to the next. This option must also be enabled in the rigid body itself:

1. Select the Xform.
2. In the properties panel, enable CCD under the rigid body properties.

There are other ways to solve this issue, but for this scenario, this is the most effective.

Remember that collision has nothing to do with what you see on screen. For instance, you could hide the cube and the collider would behave the same, or you could add another cube or a sphere under Xform and it would have no effect unless you apply the Collision API to it.

Many object colliders are made using a composition of multiple mesh elements, giving it its shape and behavior. They work as a single rigid body even if they are physically separated on the stage, as long as they are all children of a rigid body.

Try adding and removing colliders to this rigid body or adding more rigid bodies to this scene and see how they behave.

#### Convex Hull

This next experiment with colliders removes the platform you added before and returns our Xform to `Z=10`.

1. Add a Torus mesh in the place of the platform at `Z=3.0` and scale it to [5.0, 5.0, 5.0].
2. **Add** > **Physics** > **Rigid Body With Colliders Preset**.
3. Run the simulation.

The Cube sits on top of the torus hole because the default approximation for mesh geometry is a convex hull. This is an approximation that the simulation engine can process efficiently, i.e. they are a good choice for performant simulations. We will review more complex, and therefore more computationally expensive approximations below.

To see the collision shape in use:

1. Click on the eye icon on the top-left side of the Viewport.
2. **Show by type** > **Physics** > **Colliders** > **Selected**.
3. Verify that green lines appear on the Torus.

This is a debug view of the collision shape.

You can also view a solid display of the colliders by opening the Physics debug menu: 1. **Window** > **Simulation** > **Debug**. 2. In the debug window, scroll to “Collision Mesh Debug Visualization”. 3. Check “Solid Mesh Collision Visualization”. 4 Verify that when you select the torus, its shape displays solidly.

|  |  |
| --- | --- |
|  |  |

#### Convex Decomposition

At a small expense, the torus collider can have the hole by a composition of convex shapes. This composition can be:

- manually created by adding multiple shapes
- computed with Physics Convex Decomposition

1. Select the Torus.
2. In the properties panel, scroll down to the Collision section, and select **Convex Decomposition** from the drop-down.
3. By opening the Advanced tab, you can adjust the parameters until you find a decomposition to your satisfaction.

**Note**

Fewer convex hulls typically results in higher performance.

In the Simulation Debug tab, you can also increase the Explode View distance to split the collider shapes and better understand how the composition is made.

The Collider drop-down contains more options to explore, like Bounding Cube and Sphere - the cheapest collisions possible, and a mode “Sphere Approximation”, which is similar to Convex decomposition but directly uses a group of spheres instead of conforming meshes.

**Note**

While triangle mesh and mesh simplification are not supported by rigid bodies and fall back to convex hull, it is possible to use a triangle mesh geometry directly on a rigid body by adding a signed-distance field to it; select **SDF Mesh** in the approximation drop-down to do so.

For more details on Rigid Bodies and Colliders, check [Rigid Body Simulation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/rigid_bodies.html) and [Colliders](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/collision.html).

#### Contact and Rest Offset

In the Collider Advanced tab, there are two more parameters that can be important tuning parameters when there are collision issues, in particular with small and thin objects.

The Rest Offset can be tuned to inflate or shrink the collision geometry set; it can be useful to adjust in cases where the visual mesh is larger or smaller than the collision geometry so that the collision locations are consistent with the visual representation.

The Contact Offset dictates how far from the collision geometry, irrespective of Rest Offset, the simulation engine starts generating contact constraints. The tradeoff for tuning the contact offset is performance vs. collision fidelity: A larger Contact Offset results in many contact constraints being generated which is more computationally expensive; a smaller offset can result in issues with contacts being detected too late, and symptoms include jittering or missed contacts or even tunneling (see notes on CCD above).

### Contacts and Friction

Besides making sure that object do not interpenetrate, collisions can transfer or dissipate energy as modeled by restitution and friction.

The parameters for the contact model are available in Physics materials. To create a Physics material:

1. Go to **Create** > **Physics** > **Physics Material**.
2. Select Rigid Body Material.

Physics materials are typically assigned to **Collider Geometry** but behave analogous to USD render materials otherwise; see [Physics Materials](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/index.html) for a full explanation of USD material resolution logic. For example, you may assign different materials to different collision geometry of a rigid body, or you may assign a material to the rigid body prim and configure it to override any materials set on the collider children.

To assign a physics material:

1. Select the collider prim.
2. Scroll to the Collider settings.
3. In Physics Materials on Selected Models, select the desired material. The list only allows picking materials that have physics properties.

Note that you may also add a physics material to a render material with **“Add”** > **Physics** > **Rigid Body Material** and assign the material in the render material section; the physics properties will be picked up.

#### Compliant Contacts

You may configure the rigid material to produce compliant (i.e. spring-damper) contact dynamics in the Advanced tab. This may be useful for approximating deformable bodies with rigid bodies.

#### Combine Modes

Because contacts are an interaction between two bodies, each contact parameter is not enough to describe how this interaction plays out. Just like in the real world, one surface material property may dominate the interaction or they may seamlessly combine into an average value. To replicate that, friction, restitution, and compliant-contact damping have a configurable combine mode field. Because both sides of the contact have this combine mode, the precedence of the combine mode matters:

The lower in the drop-down, the lower the priority of a mode in a combine mismatch resolution; so `average < min < multiply < max`.

For example, if Collider A has a friction combine mode *average* while Collider B has *min*, their interaction resolves as the minimum friction between the two. If a body C with combine mode *max* contacts A and B, the friction between A and C are resolved with *max*, as well as B and C.

### Joints

Robots are typically composed of multiple jointed rigid bodies. Joints create constraints between two bodies. In the following, you use a **Revolute Joint**, but the steps are similar for other joint types, see a list in [Joints](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/joints.html#joints).

You must configure the relative pose of the joint frames for each body to be jointed. Find more details, in particular the local scaling aspect of joint frames in the [Joint Frames Section](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/joints.html#jointframes).

Note that when creating a joint through the UI, the joint’s frames are set to match the pose of the second rigid body selected for the creation.

Now create a joint as follows:

1. Select first the Xform rigid body, and then the Torus rigid body.
2. Go to **Create** > **Physics** > **Joints** > **(Joint Type)**.

For this tutorial, use the **Revolute Joint** type. Because the Torus was selected second, the joint is at its center.

You will notice a circle on-screen, representing the origin and range of motion for the joint. If you start the simulation now, the Torus and Cube fall together. When the torus hits the ground, the cube stops moving. It’s in a stable position, but if you nudge it, it moves down in a circular pattern. Interact with the cube by pressing shift and left-clicking the cube.

Check the properties panel and review the following attributes:

1. Body 0: /World/XForm
2. Body 1: /World/Torus

These are the Poses relative to the bodies. You will notice that Position 0 is `Z=-7.0`.

1. Position 0: `[0, 0, -7.0]`
2. Rotation 0: `[0, 0, 0.0]`
3. Position 1: `[0, 0, 0.0]`
4. Rotation 1: `[0, 0, 0.0]`

**Note**

When setting up joints that are part of an articulation, make sure that Body 0 will be the parent of Body 1 in the articulation-tree hierarchy. This way, joint-related quantities like link incoming joint forces or joint drive targets have a one-to-one correspondence in the PhysX SDK and USD.

#### Joint Axis

A revolute joint provides one degree of freedom and you may choose what axis of the joint frames is free. By default, the X axis is selected. You can change that in Properties, under the Revolute Joint section.

#### Joint Limits

The joint limits determine how far the joint can move from its original position. By default, when a joint is created, it comes without limits. With the joint selected, scroll down in the Properties panel and modify the Lower Limit and Upper Limit under the Revolute Joint section. Remember that USD uses degrees, not radians to represent angles.

#### Adding a Joint Drive

You may control the position and velocity of the degree of freedom that the joint added using a Joint Drive. You can do that by clicking the **Add Button** > **Physics** > **Angular Drive**. For details on configuring a joint drive, refer to [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md).

## Articulation

An articulation is an optimized simulation structure for jointed bodies that provides superior performance, fidelity, and features for robotics. There are some limitations regarding topology (loop-closing) and joint support, which you can learn about in [Articulations](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/articulations.html#articulations). For a complete guide in tuning articulations, refer to [Articulation Stability Guide](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/guides/articulation_stability_guide.html).

For overall Simulation Hints and FAQ, refer to [Physx Simulation Hints and FAQ](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides.html).

## Stepping an OmniGraph with Physics

To guarantee one graph step per physics step at the moment it happens, you must use a modified version of an OmniGraph.

1. Create a new Action Graph through **Create** > **Visual Scripting** > **Action Graph**.
2. Select the created graph on the stage and in the **Raw USD Properties** section, in the pipeline stage, select *PipelineStageOnDemand*.
3. On the Action Graph window, search for **On Physics Step**. Drag and Drop it on your OmniGraph.
4. Continue your OmniGraph as usual.

---

<!-- page: physics/physics_tips | Physics simulation tips -->

# Physics simulation tips

Developer Reference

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

<!-- page: physics/new_physics_engine | Physics Data Flow and Engine Integration -->

# Physics Data Flow and Engine Integration

Tool Reference

This page describes how physics data moves through Isaac Sim and how to integrate a new physics engine. The first section summarizes the three data pathways (USD, Fabric, and Physics Tensors) and the unified API layer. The second section explains the steps to implement a new backend that plugs into these same pathways.

## Physics Data Flow

Isaac Sim uses three data pathways to move physics data between user code, the active physics engine, and the rendering pipeline: USD, Fabric, and Physics Tensors. On top of these, `isaacsim.core.experimental` provides a unified API that abstracts backend differences and is the recommended way to interact with simulation data.

**Physics data flow architecture in Isaac Sim.**

### Data Pathways Explained

**USD** is the authoring and persistence format. It stores scene structure, transforms, physics properties, and visual properties. Physics properties use USD Physics and engine-specific schemas. Use USD before and after play for scene authoring, initial configuration, and persisting state. It is not designed for per-frame bulk reads. For runtime performance use Fabric or Tensors.

**Fabric** is a GPU-accelerated runtime data store, populated from USD at load and updated by the active engine for each frame. It holds world transforms (for example, `omni:fabric:worldMatrix`) and is the bridge between simulation and rendering. Use Fabric when you need high-performance read access to transforms during simulation.

**Physics Tensors** provide batch read/write access to engine state (articulations, rigid bodies, contacts) and are available only after play. Create a `SimulationView` and view objects (for example, `ArticulationView`, `RigidBodyView`) to exchange data in NumPy, PyTorch, or Warp. Use Tensors for control loops, RL policies, and high-throughput state exchange. Both PhysX SDK and Newton expose a tensor API that conforms to the same view interface.

**Unified API (``isaacsim.core.experimental``):** The recommended approach is to use the prim wrappers (`XformPrim`, `RigidPrim`, `ArticulationPrim`), which abstract over USD, Fabric, and Tensors and auto-select the appropriate backend. When the simulation is running, operations route to the active engine’s tensor API. Refer to the [Core API Overview](Python_Scripting_and_Tutorials.md) for details on the Core Experimental API.

### Per-Engine Data Pathways

Both PhysX SDK and Newton import USD at initialization, write transforms to Fabric each frame, and provide a Tensor API with the same view types. PhysX SDK also supports a Fabric/USD change listener for runtime USD edits and extends the tensor API to deformable bodies. Newton does not; see [Runtime change tracking](Physics.md). Newton’s tensor API covers rigid bodies, articulations, and rigid contacts.

### Choosing a Pathway

Choose:

- **USD** for authoring and persistence
- **Fabric** for runtime transforms (for example, for rendering)
- **Tensors** for batch state read/write (RL, control, contact forces)

For engine-agnostic code the preference is to use **isaacsim.core.experimental**.

## Implementing a Physics Engine

To integrate a new physics engine with Isaac Sim, you must:

- plug into the same data flow
- parse USD at initialization
- write body transforms to Fabric each frame
- expose a Tensor API that matches the expected view interface

The runtime then drives your engine using the unified physics interface (`omni.physics.core`), making it available to `SimulationManager`, `isaacsim.core.experimental`, and the tensor API.

The `isaacsim.physics.newton` extension is the reference implementation.

### Architecture Overview

The integration connects your engine to the three data pathways described above. Five components are involved:

- **Simulation Function adapters** — How the runtime drives simulation steps that include, attach/detach a USD stage, run a step (`simulate`), fetch results, and expose step/contact callbacks and capability queries.
- **Stage Update Function adapters** — How the runtime handles stage and timeline events including, play, pause, reset, load physics from USD, and release resources.
- **Registration** — A `Simulation` object holds your Simulation Function and Stage Update Function adapters. You can register it with the physics interface under a name (for example `"newton"`) so the `SimulationManager` can activate it.
- **Fabric synchronization** — For each frame, write your engine’s body transforms into Fabric so that the renderer can display the scene.
- **Tensor API** — A `SimulationView` and view classes (for example, `ArticulationView`, `RigidBodyView`) that wrap your engine state and use the existing NumPy/PyTorch/Warp frontends so that your user code can read/write the state in bulk.

**Engine integration architecture.**

### Integration Flow

**Startup:** The extension creates the engine stage and the Simulation Function and Stage Update Function adapters, builds a `Simulation` object from them, and registers it with `get_physics_interface().register_simulation(simulation, "your_engine_name")`. Optionally it switches the active engine to the new one using `SimulationManager`.

**When the user hits Play:** The runtime calls your Stage Update Function adapters (for example, `on_attach`, `force_load_physics_from_usd()`) to parse the USD stage and build simulation objects.

Each frame it calls `simulate(elapsed_time, current_time)` to advance the engine and then write updated transforms to Fabric so that rendering stays in sync. Any code that you have that uses `SimulationView` or `ArticulationView` talks to your tensor backend, which reads and writes your engine’s buffers.

**Shutdown:** The extension unregisters the simulation and releases resources; if it had auto-switched, it switches back to the default engine.

For a complete example, refer to the `isaacsim.physics.newton` extension:

- `impl.simulation_functions` and `impl.stage_update_functions` implement the two adapter interfaces
- `impl.fabric` handles Fabric writes
- `impl.tensors` implements the view classes
- `impl.register_simulation` and `impl.extension` tie registration and lifecycle together

### Engine Switching at Runtime

`SimulationManager.switch_physics_engine(name)` activates the engine registered under that name:

- it deactivates the current engine (Stage Update Function adapters `on_detach`)
- activates the new one (`on_attach`)
- invalidates existing simulation views
- triggers a fresh load from USD on the new engine.

Only one engine is active at a time. To switch it you must change it before starting the simulation.

---

<!-- page: physics/newton_physics | Newton Physics Backend -->

# Newton Physics Backend

Tool Reference

Isaac Sim supports multiple physics backends. In addition to the default PhysX SDK backend, you can now use Newton as the simulation backend.

[Newton](https://newton-physics.github.io/newton/) is a GPU-accelerated, extensible, and differentiable physics simulation engine designed for robotics and research. Built on [NVIDIA Warp](https://nvidia.github.io/warp/) and integrating [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), Newton provides high-performance simulation with multiple solver implementations, including XPBD, MuJoCo, Featherstone, and SemiImplicit. Newton is an open-source project maintained by Disney Research, Google DeepMind, and NVIDIA.

**Note**

Isaac Sim uses the Newton, Warp, and MuJoCo versions tested with each release. Installing a different Newton release or an editable Newton source checkout in the same Python environment can replace those packages or make the environment incompatible. Use a separate environment for Newton source development. See [Isaac Sim pip installation](Installation.md).

See [Cross-product compatibility](Installation.md) for the Newton version pinned to this simulator release and the related ROS workspace, Isaac ROS, and Isaac Lab versions.

## Overview

Isaac Sim integrates Newton through three key extensions:

- **isaacsim.physics.newton**: The Newton physics backend implementation that:
  - Parses the USD stage and builds Newton simulation objects
  - Synchronizes simulation state with Fabric for rendering and data access
  - Provides a tensor-based API (`isaacsim.physics.newton.tensors`) compatible with NumPy, PyTorch, and Warp
  - Registers Newton with the unified physics interface
- **isaacsim.core.simulation_manager**: `SimulationManager` provides functionality for switching between physics engines at runtime, along with scene configuration classes (`PhysicsScene`, `NewtonMjcScene`) for Newton-specific settings.
- **isaacsim.core.experimental.prims**: Uses `isaacsim.physics.newton.tensors` as its tensor backend when Newton is active. This extension provides engine-agnostic prim wrappers that work consistently across all physics backends.

When Newton is active, it replaces PhysX as the simulation backend while maintaining compatibility with standard USD Physics schemas used by your robot and environment assets.

### Using the Experimental Core API

The `isaacsim.core.experimental` extension provides engine-agnostic building blocks that ensure compatibility across different physics backends. User extensions and applications are highly recommended to use `isaacsim.core.experimental` to write simulation code that works with all physics backends (PhysX, Newton). Refer to [Core Experimental API documentation](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/docs/overview/experimental.html) for more details.

## Launching Isaac Sim with Newton

The default full application loads Newton alongside PhysX and starts with PhysX selected. Launch the standard Isaac Sim application:

**Linux**

```bash
./isaac-sim.sh
```

**Windows**

```bat
isaac-sim.bat
```

With the timeline stopped, select **Newton** from the physics engine selector at the top left of the viewport. You can also call `SimulationManager.switch_physics_engine("newton")` as shown below; the API stops the timeline automatically before switching. Selecting Newton makes the PhysX simulation backend inactive.

To select Newton at startup, append `--/exts/isaacsim.physics.newton/auto_switch_on_startup=true` to the standard launcher. Launch the standard WebRTC streaming application on the simulation host with the same setting. A separate Newton launcher is not required:

**Linux**

```bash
./isaac-sim.streaming.sh --/exts/isaacsim.physics.newton/auto_switch_on_startup=true
```

**Windows**

```bat
isaac-sim.streaming.bat --/exts/isaacsim.physics.newton/auto_switch_on_startup=true
```

**Docker**

Add `-e ISAACSIM_PHYSICS_ENGINE=newton` to the `docker run` options before the image name. Inside the container, start the standard streaming app:

```bash
/isaac-sim/runheadless.sh
```

Wait for the application to finish loading, then connect from your client machine using the setup and connection instructions in [Livestream Clients](Installation.md). Confirm that the viewport physics engine selector shows **Newton** before starting the simulation.

## Switching Physics Engines at Runtime

You can switch between physics engines programmatically using the `SimulationManager` class. Use `get_available_physics_engines()` to list registered engines and `switch_physics_engine()` to activate Newton:

```python
from isaacsim.core.simulation_manager import SimulationManager

engines = SimulationManager.get_available_physics_engines(verbose=True)
success = SimulationManager.switch_physics_engine("newton")
if success:
    print("Switched to Newton physics engine")
```

**Note**

For a valid engine request, `switch_physics_engine()` automatically stops a playing or paused timeline and runs stop callbacks before switching. The timeline remains stopped afterward; start playback explicitly to simulate with the selected engine. An unavailable engine returns `False` without stopping the timeline or changing the active engine. A successful switch deactivates the previous engine and activates the new one. Currently, only one physics engine can be active at a time. Standalone scripts using an application experience that does not load Newton must enable `isaacsim.physics.newton` and `isaacsim.physics.newton.tensors` before switching.

You can also switch between the physics engines with the UI button located on the top left of the viewport. The `SimulationManager` physics registry callback also stops a playing or paused timeline when the viewport selector changes the active backend. Press **Play** to resume after switching.

**The physics engine selector in the viewport menu.**

## Switching Newton Solver at Runtime

Switch Newton solvers at runtime using the UI dropdown or the Python API.

**Important**

**Kamino is experimental.** Evaluate it for rigid-body mechanisms that need kinematic loops and hard contact constraints, and only if your workflow can tolerate changes to solver behavior, feature support, performance, or APIs. See the [Newton Kamino documentation](https://newton-physics.github.io/newton/stable/solvers/kamino.html) for details.

```python
from isaacsim.core.simulation_manager import PhysicsScene, SimulationManager
from isaacsim.physics.newton import switch_newton_solver

engines = SimulationManager.get_available_physics_engines(verbose=True)
success = SimulationManager.switch_physics_engine("newton")
physics_scene = PhysicsScene("/World/PhysicsScene")
if success:
    switch_newton_solver("vbd", physics_scene.prim)
```

## Basic Usage Example

The following example demonstrates setting up a simple physics scene with Newton:

```python
import omni.kit.actions.core
import omni.timeline
import omni.usd
from isaacsim.core.experimental.objects import Cube, Plane
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.mjc_scene import NewtonMjcScene
from pxr import Sdf, UsdGeom, UsdLux, UsdPhysics

omni.usd.get_context().new_stage()
SimulationManager.switch_physics_engine("newton")
stage = omni.usd.get_context().get_stage()

# Enable camera light and add distant light
action_registry = omni.kit.actions.core.get_action_registry()
action_registry.get_action("omni.kit.viewport.menubar.lighting", "set_lighting_mode_camera").execute()
UsdLux.DistantLight.Define(stage, Sdf.Path("/DistantLight")).CreateIntensityAttr(500)

# Create physics scene
mjc_scene = NewtonMjcScene("/World/PhysicsScene")
mjc_scene.set_gravity((0.0, 0.0, -9.81))

# Create ground plane (collision + visual)
UsdGeom.Xform.Define(stage, "/World/GroundPlane")
Plane("/World/GroundPlane/CollisionPlane", axes="Z")
UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath("/World/GroundPlane/CollisionPlane"))
visual_mesh = UsdGeom.Mesh.Define(stage, "/World/GroundPlane/VisualMesh")
size = 50.0
visual_mesh.CreatePointsAttr([(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)])
visual_mesh.CreateFaceVertexCountsAttr([4])
visual_mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
visual_mesh.CreateDisplayColorAttr([(0.5, 0.5, 0.5)])

# Create dynamic cube
Cube("/World/Cube", sizes=0.5, positions=[[0.0, 0.0, 2.0]])
cube_prim = stage.GetPrimAtPath("/World/Cube")
UsdPhysics.CollisionAPI.Apply(cube_prim)
UsdPhysics.RigidBodyAPI.Apply(cube_prim)

# Start simulation
timeline = omni.timeline.get_timeline_interface()
timeline.play()
```

## Scene Configuration

### Newton USD Schemas

Newton uses custom USD schemas to configure physics scenes. The [Newton USD Schemas](https://github.com/newton-physics/newton-usd-schemas) project provides extensions to OpenUSD’s UsdPhysics specification, allowing USD layers to fully specify Newton runtime parameters. These schemas follow a minimalist approach, capturing parameters that generalize across simulators and have clear physical meaning. Please refer to the `newton-usd-schemas` project for the supported Newton schemas.

### PhysicsScene Base Class

The `PhysicsScene` class provides a Python interface to the `NewtonSceneAPI` schema attributes. When you create a `PhysicsScene`, it automatically applies the `NewtonSceneAPI` to the underlying USD prim, allowing you to configure common Newton settings:

```python
from isaacsim.core.simulation_manager import PhysicsScene, SimulationManager

SimulationManager.switch_physics_engine("newton")
physics_scene = PhysicsScene("/World/PhysicsScene")
physics_scene.set_gravity((0.0, 0.0, -9.81))
physics_scene.set_dt(0.001)
physics_scene.set_enabled_gravity(True)
physics_scene.set_max_solver_iterations(100)
```

### Newton Solver Scene Classes

For each newton solver, a solver scene class derived from the `PhysicsScene` is provided. For instance, for MuJoCo, `NewtonMjcScene` class provides the python interface to author the USD attributes associated with Newton’s MuJoCo solver. XPBD, VBD, Kamino, each newton solver has its own `NewtonScene` python class.

When a `NewtonScene` class is applied to a `PhysicsScene` prim, it will switch the `PhysicsScene` to the proper solver by removing all other solver schemas and applying the selected solver schema. Please note that this process will only remove the solver schema, any authored attributes for each solver will remain on the `PhysicsScene` prim.

For instance, construct a `NewtonVbdScene` python class on a `PhysicsScene` prim that currently has `MjcSceneAPI`, will remove `MjcSceneAPI` and apply `NewtonVbdSceneAPI` instead.

The following example sets the USD solver attributes on a MuJoCo scene:

```python
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.mjc_scene import NewtonMjcScene

SimulationManager.switch_physics_engine("newton")
mjc_scene = NewtonMjcScene("/World/PhysicsScene")
mjc_scene.set_dt(0.002)
mjc_scene.set_integrator("implicit")  # euler, rk4, implicit, implicitfast
mjc_scene.set_solver("newton")  # pgs, cg, newton
mjc_scene.set_iterations(100)
mjc_scene.set_tolerance(1e-8)
mjc_scene.set_cone("elliptic")  # pyramidal, elliptic
```

### Solver Configurations

Each Newton solve contains variaty of solver settings. However, not all solver settings are exposed as USD attributes. To accommodate the missing solver settings from the usd attributes, a separate solver configuration class is provided for each newton solver.

The following example sets the additional MuJoCo solver parameters using the `MuJoCoSolverConfig`:

```python
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.physics.newton import MuJoCoSolverConfig, acquire_stage

SimulationManager.switch_physics_engine("newton")
mjc_config = MuJoCoSolverConfig()
mjc_config.use_mujoco_cpu = True
mjc_config.use_mujoco_contacts = True
newton_stage = acquire_stage()
newton_stage.cfg.solver_cfg = mjc_config
newton_stage.initialize_newton(newton_stage.device)
```

### Robot Simulation Example

The following example loads a Franka robot and simulates it with Newton:

```python
import omni.kit.actions.core
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.mjc_scene import NewtonMjcScene
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import Sdf, UsdLux

omni.usd.get_context().new_stage()
SimulationManager.switch_physics_engine("newton")
stage = omni.usd.get_context().get_stage()

action_registry = omni.kit.actions.core.get_action_registry()
action_registry.get_action("omni.kit.viewport.menubar.lighting", "set_lighting_mode_camera").execute()
UsdLux.DistantLight.Define(stage, Sdf.Path("/DistantLight")).CreateIntensityAttr(500)

mjc_scene = NewtonMjcScene("/World/PhysicsScene")
mjc_scene.set_dt(0.002)
mjc_scene.set_integrator("implicit")
mjc_scene.set_gravity((0.0, 0.0, -9.81))

asset_path = get_assets_root_path() + "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"
add_reference_to_stage(usd_path=asset_path, prim_path="/World/Franka")

timeline = omni.timeline.get_timeline_interface()
timeline.play()
```

**The physics engine selector in the viewport menu.**

For more on the physics umbrella UI (engine selector, scene settings, and related controls), see [Omni Physics UI documentation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/physics_umbrella/physics_umbrella_ui.html).

**Note**

Newton uses NVIDIA Warp to compile GPU kernels at runtime. The first time you simulate an asset, compilation can take several minutes, depending on your machine and the asset’s complexity. Isaac Sim and its streaming viewport may appear frozen during compilation. Check the terminal or application logs for compilation progress and wait for compilation to finish. Compiled kernels are cached for subsequent runs, but changes to an asset’s degrees of freedom can require recompilation.

To compare simulation results between Newton and PhysX:

- stop the simulation
- switch the physics engine from “newton” to “physx” using the menu shown above
- play the simulation again

## Limitations

### One solver per scene

Newton does not support multiple Newton solvers in the same scene. Each physics scene must declare exactly one Newton solver schema, for example `MjcSceneAPI` or `NewtonVbdSceneAPI`. If a physics scene declares more than one solver schema, Newton logs *“[Newton] Multiple solver APIs detected on physics scene.”* and does not initialize that scene.

Apply a solver by constructing the matching `NewtonScene` class on the physics scene prim. That constructor removes the other solver schemas, so you do not need to remove them manually. For details, see [Newton Solver Scene Classes](Physics.md).

### Deformable bodies

Newton supports deformable simulation only through the MPM solver, and only for point deformables: a `UsdGeom.Points` prim that applies `NewtonPointsDeformableSimAPI` and a deformable body API. Isaac Sim creates these prims for you through the MPM domain presets. See [MPM Simulation](Physics.md).

**Note**

The MPM presets author `OmniPhysicsDeformableBodyAPI`, the Kit-registered deformable body schema. Newton’s importer consumes the proposed `PhysicsDeformableBodyAPI` instead. On import, the MPM solver adapter copies the `omniphysics:*` properties to their `physics:*` equivalents on a private stage copy and adds `PhysicsDeformableBodyAPI` there. The adapter never modifies the stage you authored, so a preset-created stage keeps `OmniPhysicsDeformableBodyAPI` only. Expect `OmniPhysicsDeformableBodyAPI` when you inspect a stage in Isaac Sim; expect `PhysicsDeformableBodyAPI` in the importer’s private stage.

The following deformable features are not supported:

- **Surface and volume deformables**: mesh-based surface and tet-mesh volume deformables run only with the PhysX backend. Newton’s MPM solver simulates point deformables, not mesh deformables.
- **Deformable tensor views**: the Newton tensor API covers rigid bodies, articulations, and rigid contacts. Deformable body tensor views run only with PhysX. See [Physics Data Flow and Engine Integration](Physics.md).

To simulate a stage with Newton, keep only point deformables in the scene and use the MPM solver, or switch to PhysX for stages that require mesh deformables.

### Runtime change tracking

Newton does not apply USD property edits made while the simulation is playing. PhysX does, through its USD change listener. This includes Property-panel edits (for example, a joint drive target) and dragging an asset with the viewport transform gizmo during **Play**.

To apply such a change with Newton, either stop the simulation, edit the property or pose, and press **Play** again, or set values through the physics tensor API (or `isaacsim.core.experimental`) while running. There is no UI path for live Newton updates of those properties.

See [Physics Data Flow and Engine Integration](Physics.md).

### Physics steps during initialization

Isaac Sim takes two physics steps when it initializes physics. This happens when the timeline starts playing, or when you call `SimulationManager.initialize_physics()`. Before your first step, the simulation time and the number of physics steps already read two steps, and the bodies have moved from their authored state by two steps. The PhysX backend behaves the same way.

Take these two steps into account when you compare results with a simulation that starts from the authored state.

### Asset compatibility

Not all existing PhysX-based assets in Isaac Sim are compatible with Newton. These assets are tuned for PhysX and may not produce optimal results with Newton/MuJoCo out of the box. You may need to adjust physics parameters (contact settings, solver iterations, timestep) to achieve the desired simulation behavior.

The following Newton/MuJoCo constraints may prevent assets from loading or simulating correctly:

- **Missing Newton joint-limit parameters**: Legacy assets authored only for PhysX typically do not contain the joint-limit stiffness and damping parameters that Newton uses to model soft joint limits. Newton falls back to `NewtonConfig.joint_limit_ke` and `NewtonConfig.joint_limit_kd` when these parameters are absent. The defaults provided by `isaacsim.physics.newton` can be too small for a specific robot, which can allow excessive joint-limit penetration and destabilize the simulation. Symptoms can include `NaN` or infinite state values. If this occurs, tune `joint_limit_ke` and `joint_limit_kd` for the robot and apply the configuration through `configure_newton()` before starting the simulation. Alternatively, apply `NewtonJointAPI` to the affected joints and author appropriate `newton:limitStiffness` and `newton:limitDamping` values in the asset. For D6 joints, author the corresponding axis-specific Newton limit stiffness and damping attributes.

- **Reversed joint direction**: Newton requires that `physics:body0` is the parent body and `physics:body1` is the child body on every joint prim. Assets authored for PhysX often have these swapped. Newton reports *“Reversed joints are not supported”* and does not start. Fix by swapping `physics:body0` and `physics:body1` on the affected joint prims, or re-export the asset from a URDF/MJCF importer that targets Newton.

- **Closed kinematic chains**: Newton does not support loop (closed-chain) joints. Robots with parallel linkage mechanisms will fail with *“Joint graph contains a cycle”*. These assets require breaking the loop at one joint or will need to wait for closed-chain support in a future release.

- **Minimum body mass and inertia**: Newton’s solver enforces a minimum mass and inertia for all dynamic bodies. Links with near-zero or unset mass will cause initialization to fail with *“mass and inertia of moving bodies must be larger than mjMINVAL”*. Ensure all rigid bodies have non-zero mass and inertia properties set (see [Asset Validation](Robot_Setup.md)), or mark the affected links as kinematic.

- **Zero-size collision shapes**: Newton requires all collision geometry to have non-zero dimensions. A box, sphere, or capsule shape with any zero half-extent, often used as a placeholder in PhysX assets, triggers *“Only plane shapes are allowed to have a size of zero”*. Replace zero-size shapes with properly sized geometry or remove them.

- **Joints outside articulation roots**: All joints must belong to an articulation (a prim with `UsdPhysics.ArticulationRootAPI`). Joints that exist outside any articulation root, which PhysX can simulate as free joints, cause Newton to report *“Found N joint(s) not belonging to any articulation”* and fail initialization.

- **USD stage composition errors**: Newton’s stage parser is stricter than PhysX about USD composition validity. Stages with unresolved reference prims, missing payloads, or sublayer cycles that PhysX silently ignores will fail Newton initialization with *“USD stage has composition errors”*. Resolve all composition errors (visible in the USD Composer stage panel) before switching to Newton.

- **Negative scale transforms**: Newton’s USD import pipeline does not correctly handle negative scale transforms on collision shapes, leading to incorrect geometry and simulation artifacts, often surfacing as a misleading *“The model must have at least one joint”* error rather than a message about the scale. PhysX handles negative scale by mirroring collision geometry; Newton does not. Avoid negative scale transforms on collision shapes and use explicitly mirrored meshes instead. This is a known issue being worked on for a future Newton release.

- **Scenes without joints**: Newton’s MuJoCo solver currently requires at least one joint in the model. A rigid body with no collision geometry and no explicitly authored mass has zero mass from Newton’s perspective; zero-mass bodies are skipped when Newton assigns free joints to floating bodies, leaving no joints in the model and failing with *“The model must have at least one joint to be able to convert it to MuJoCo”*. As a workaround, add collision geometry to the rigid body or explicitly author a mass via `UsdPhysics.MassAPI`. This is a known parser limitation being addressed so that free rigid bodies are handled automatically in a future release.

- **Non-unit linear units**: Newton does not support USD stages with `metersPerUnit` other than `1.0`. Such stages trigger a warning. Newton does not convert units on import. Set `metersPerUnit` to `1.0` and author geometry in meters before simulating with Newton.

- **Mass and density without inertia**: Newton does not support rigid bodies that author both `physics:mass` and `physics:density` without `physics:diagonalInertia`. That combination triggers a warning; Newton ignores body-level density and uses the authored mass. PhysX accepts this combination without that warning. Prefer authoring `physics:mass` with `physics:diagonalInertia`, or density alone so inertia can be derived from collision geometry.

- **Contact count limit**: The MuJoCo Warp solver pre-allocates a fixed contact buffer (`nconmax`, default 200). Scenes that generate more simultaneous contacts than this limit will drop the excess contacts each step, producing incorrect simulation results. If you see *“Number of Newton contacts (N) exceeded MJWarp limit”* printed to stdout, increase `nconmax` via the Newton stage solver config before simulation starts:

  ```python
  import isaacsim.physics.newton as newton_ext
  
  ns = newton_ext.acquire_stage()
  if ns is not None:
      ns.cfg.solver_cfg.nconmax = 1000
  ```

With the new asset structure and MJCF/URDF importers, we are working toward converting each asset to both PhysX schemas and MJC USD schemas. This will enable consistent simulation behavior between the original MJCF asset (using MuJoCo) and the converted MJC USD asset (using Newton).

**Note**

Newton integration in Isaac Sim is experimental. The API and features may change in future releases. Many Isaac Sim features and workflows that do not use the experimental core API are not yet supported with the Newton backend; support is being actively developed for the next release. The Newton backend in Isaac Sim has been tested only with a limited set of robots, including G1, H1, T1, UR5e, Wonik Allegro, and Shadow Hand.

## Authoring Newton Asset In IsaacSim

Newton related schemas can be found under **Add Button** > **Physics** > **Newton** sub-menus. The schemas will only show when the current simulators are set to Newton.

## Additional Resources

- [Newton Physics Documentation](https://newton-physics.github.io/newton/)
- [Newton USD Schemas](https://github.com/newton-physics/newton-usd-schemas)
- [NVIDIA Warp Documentation](https://nvidia.github.io/warp/)
- [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)
- [Omni Physics UI documentation](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/physics_umbrella/physics_umbrella_ui.html) (physics umbrella UI, engine selector, scene settings)

---

<!-- page: physics/kamino_closed_loop | Closed-loop DR Legs with Newton and Kamino -->

# Closed-loop DR Legs with Newton and Kamino

Closed-loop mechanisms contain joint chains that reconnect to form a loop. Their passive joints must follow the driven joints while keeping those loops closed. This walkthrough uses the Disney Research DR Legs robot to show how to prepare such a mechanism for [Newton’s experimental Kamino solver](Physics.md) in Isaac Sim.

The robot’s pelvis is attached to a fixed test stand. Twelve joint drives hold the assembled pose while the passive linkages respond to gravity. This setup lets you inspect loop closure without a locomotion controller.

By the end of this walkthrough, you will know how to:

- Configure an articulation with closing joints outside its articulation tree.
- Author the robot and Kamino solver settings through USD properties or Python.
- Select PADMM or Split Constraint Coupling (SCC) dynamics within Kamino.
- Distinguish saved scene properties from runtime configuration.
- Inspect actuated and passive coordinates and measure positional loop closure.

For the Newton backend overview, see [Newton Physics Backend](Physics.md).

## Start with Newton

Launch the standard Isaac Sim application (`./isaac-sim.sh` or `isaac-sim.bat`). With the timeline stopped, select **Newton** from the physics engine selector at the top left of the viewport. Keep the timeline stopped while you configure the robot and physics scene.

For each authoring step, either follow the manual instructions or run the equivalent snippet in **Window** > **Script Editor**. Run the loading snippet first, then complete each setup section in the same Script Editor session before continuing. To build and run the scene directly, use the [standalone example](Physics.md).

## Load the DR Legs robot

Open **Window** > **Script Editor**, paste the following script, and run it. The script creates a stage with meters as its length unit and Z as its up axis, then references the robot at `/World/DrLegs` and raises the pelvis to the height of the fixed test stand.

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load dr legs."""

import asyncio

import omni.usd
from isaacsim.core.experimental.utils import app as app_utils
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.storage.native import get_assets_root_path_async, path_join
from pxr import Gf, Usd, UsdGeom

ROBOT_PATH = "/World/DrLegs"
ROOT_PATH = f"{ROBOT_PATH}/pelvis"
CLOSURE_NAMES = ("j5_l_i", "j5_r_i", "j9_l_i", "j9_l_o", "j9_r_i", "j9_r_o")


async def load_dr_legs() -> None:
    global stage, asset_path
    app_utils.stop()
    await app_utils.update_app_async()
    asset_root = await get_assets_root_path_async()
    if asset_root is None:
        raise RuntimeError("Could not find the Isaac Sim assets root.")
    asset_path = path_join(asset_root, "Isaac/Robots/DisneyResearch/dr_legs/dr_legs.usda")
    await omni.usd.get_context().new_stage_async()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    SimulationManager.switch_physics_engine("newton")
    robot = UsdGeom.Xform.Define(stage, ROBOT_PATH)
    robot.GetPrim().GetReferences().AddReference(asset_path)
    robot.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.4))
    await app_utils.update_app_async()


asyncio.ensure_future(load_dr_legs())
```

Wait for the robot to finish loading before running the next snippet. The source asset contains 31 rigid bodies and 36 revolute joints. Author the following changes in the current stage so the referenced asset remains reusable.

## Configure the articulation and closing joints

An articulation tree cannot contain cycles. Choose six joints as closing constraints outside the tree, while leaving them enabled as physical joints. Kamino enforces these constraints along with the tree joints to retain the complete mechanism.

Either author the following properties manually or run the snippet below.

1. In the Stage panel, select `/World/DrLegs/pelvis`. Apply `ArticulationRootAPI` through **Add** > **Physics** > **Articulation Root**.
2. Add **Physics** > **Newton** > **Newton Articulation Root** to the same prim. The corresponding schema is `NewtonArticulationRootAPI`. Author `newton:selfCollisionEnabled` as `false` to disable self-collision.
3. Under `/World/DrLegs/Joints`, select each of `j5_l_i`, `j5_r_i`, `j9_l_i`, `j9_l_o`, `j9_r_i`, and `j9_r_o`. In the Property panel, set `physics:excludeFromArticulation` to `true` and leave `physics:jointEnabled` set to `true`.

Excluding a joint from the articulation changes the tree representation; disabling the joint would remove the physical constraint and open the loop.

The following snippet applies both articulation APIs, disables self-collision, and marks all six closing joints in the currently open stage. It performs the same USD authoring as the manual steps above; you do not need to do both.

```python
import omni.usd
from pxr import UsdPhysics

stage = omni.usd.get_context().get_stage()
root = stage.GetPrimAtPath("/World/DrLegs/pelvis")
UsdPhysics.ArticulationRootAPI.Apply(root)
root.ApplyAPI("NewtonArticulationRootAPI")
root.GetAttribute("newton:selfCollisionEnabled").Set(False)

for name in ("j5_l_i", "j5_r_i", "j9_l_i", "j9_l_o", "j9_r_i", "j9_r_o"):
    joint = UsdPhysics.Joint(stage.GetPrimAtPath(f"/World/DrLegs/Joints/{name}"))
    joint.CreateExcludeFromArticulationAttr(True)
    joint.CreateJointEnabledAttr(True)
```

## Anchor the pelvis and set holding gains

The test stand fixes the pelvis to the world. The asset identifies twelve actuators through angular `DriveAPI` instances. Their drives hold the assembled pose while the remaining joints stay passive.

Either author the following setup manually or run the snippet below:

1. Create a fixed joint at `/World/Anchor`. Leave `physics:body0` unset to use the world frame, and set `physics:body1` to `/World/DrLegs/pelvis`.
2. Set `physics:localPos0` and `physics:localRot0` to the pelvis’s current world position and orientation. Leave `physics:localPos1` at `(0, 0, 0)` and `physics:localRot1` at the identity rotation. The pelvis has its own transform inside the asset, so the robot container’s translation alone does not locate the anchor correctly. The snippet below computes this pose.
3. On each of the twelve joints with an angular drive, set stiffness to `10.0` and damping to `2.0`. Retain the authored position targets and effort limits. Do not add drives to the passive joints.

This Script Editor snippet creates the anchor and updates only the existing angular drives. Run it with the timeline stopped, before the first **Play**:

```python
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()
root = stage.GetPrimAtPath("/World/DrLegs/pelvis")
pelvis_world = UsdGeom.XformCache().GetLocalToWorldTransform(root)
anchor = UsdPhysics.FixedJoint.Define(stage, "/World/Anchor")
anchor.CreateBody0Rel().ClearTargets(True)
anchor.CreateBody1Rel().SetTargets([root.GetPath()])
anchor.CreateLocalPos0Attr(Gf.Vec3f(pelvis_world.ExtractTranslation()))
anchor.CreateLocalRot0Attr(Gf.Quatf(pelvis_world.ExtractRotationQuat()))
anchor.CreateLocalPos1Attr(Gf.Vec3f(0))
anchor.CreateLocalRot1Attr(Gf.Quatf(1))

for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/DrLegs")):
    if prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
        drive = UsdPhysics.DriveAPI(prim, "angular")
        drive.CreateStiffnessAttr(10.0)
        drive.CreateDampingAttr(2.0)
```

## Configure Kamino scene properties

Either configure the scene manually as described below or run the equivalent `NewtonKaminoScene` snippet after the property table.

Create a physics scene at `/World/PhysicsScene`. Select it in the Stage panel and choose **Add** > **Physics** > **Newton** > **Newton Kamino Scene** in the Property panel. This applies `NewtonKaminoSceneAPI` and its base `NewtonSceneAPI`. Select **Kamino** in the scene’s **Solver** property (`newton:solver`).

Kamino offers two forward dynamics methods: PADMM and Split Constraint Coupling (SCC). SCC solves bilateral joint constraints with a direct factorization and couples them to an iterative unilateral solve for joint limits, friction, bounded drive efforts, and contacts. Both methods use the same robot setup and loop-closure diagnostics in this walkthrough.

For PADMM, use the following USD properties:

| USD property | Value |
| --- | --- |
| `physics:gravityDirection` | `(0, 0, -1)` |
| `physics:gravityMagnitude` | `9.81` |
| `newton:timeStepsPerSecond` | `240` |
| `newton:kamino:dynamicsSolver` | `padmm` |
| `newton:maxSolverIterations` | `20` |
| `newton:kamino:padmm:primalTolerance` | `1e-4` |
| `newton:kamino:padmm:dualTolerance` | `1e-4` |
| `newton:kamino:padmm:complementarityTolerance` | `1e-4` |

The physics rate controls the step size. The iteration limit and convergence tolerances control how much work Kamino can do to solve the constraints at each step. Start with 20 iterations and the tolerances above for this robot. If you change the mechanism or drive settings, check loop closure again before raising the iteration limit or tightening the tolerances; both can increase simulation cost.

To use SCC instead, add **Physics** > **Newton** > **Newton Kamino SCC Scene** to the physics scene. This applies `NewtonKaminoSccSceneAPI` and selects SCC. Keep the gravity, physics rate, and iteration limit above, then use:

| USD property | Value |
| --- | --- |
| `newton:kamino:dynamicsSolver` | `scc` |
| `newton:kamino:scc:tolerance` | `1e-4` |
| `newton:kamino:scc:bilateral:numericalSolver` | `lltb` |
| `newton:kamino:scc:unilateral:numericalSolver` | `pgs` |
| `newton:kamino:scc:unilateral:pgs:omega` | `1.0` |
| `newton:kamino:scc:unilateral:pgs:sweepsPerIteration` | `2` |
| `newton:kamino:scc:warmstarting` | `containers` |

For SCC, `newton:maxSolverIterations` limits the outer alternating iterations, not the unilateral solver’s inner steps. PADMM’s three residual tolerances do not configure SCC. SCC’s `tolerance` controls its projected-update and full-system checks. The bilateral solver also accepts `lltbrcm` for reordered factorization.

To use accelerated projected gradient descent (APGD) instead of projected Gauss-Seidel (PGS), set `newton:kamino:scc:unilateral:numericalSolver` to `apgd`. Its controls are:

- `newton:kamino:scc:unilateral:apgd:maxIterations` (default `64`): accepted steps per frozen-correction solve.
- `newton:kamino:scc:unilateral:apgd:maxNonlinearCorrections` (default `1`): friction fixed-point corrections per unilateral phase.
- `newton:kamino:scc:unilateral:apgd:tolerance` (default `1e-5`): inner and nonlinear natural-map residual tolerance, separate from SCC’s full-system tolerance.

Only the selected unilateral method’s tuning fields are read. Increasing APGD’s inner iteration budget does not replace increasing the nonlinear correction budget when the friction correction remains unconverged.

The following Script Editor snippet creates the scene and authors the settings through `NewtonKaminoScene`. Set `dynamics_solver` to `"scc"` to select SCC, or leave it as `"padmm"` for the original setup. The selector explicitly authors `newton:kamino:dynamicsSolver` so a previous PADMM opinion or API ordering cannot mask the SCC selection:

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure the Kamino scene."""

from isaacsim.core.simulation_manager import NewtonKaminoScene

scene = NewtonKaminoScene("/World/PhysicsScene")
scene.set_dt(1.0 / 240.0)
scene.set_gravity((0.0, 0.0, -9.81))
# Choose "padmm" or "scc" before starting simulation.
dynamics_solver = "padmm"
scene.set_dynamics_solver(dynamics_solver)
scene.set_max_solver_iterations(20)
if dynamics_solver == "padmm":
    scene.set_padmm_tolerances(1e-4, 1e-4, 1e-4)
else:
    scene.prim.GetAttribute("newton:kamino:scc:tolerance").Set(1e-4)
```

These properties are stored in the USD stage. Save the stage to retain the robot overrides and solver settings.

## Configure runtime stepping

After authoring the scene and before pressing **Play**, run:

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure runtime."""

from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.physics.newton import KaminoSolverConfig, NewtonConfig, configure_newton

SimulationManager.set_device("cuda:0")
configure_newton(
    NewtonConfig(
        solver_cfg=KaminoSolverConfig(),
        time_step_app=True,
        use_cuda_graph=True,
    )
)
```

This snippet selects GPU physics and enables CUDA graphs to reduce per-step launch overhead. The first **Play** can take longer while solver kernels compile; judge playback speed after initialization.

An empty `KaminoSolverConfig` reads the solver settings from the USD scene and enables Kamino forward kinematics for closed-loop mechanisms. Passing an explicit solver configuration replaces those settings, including the dynamics method. The `NewtonConfig` options above configure the running application; rerun this snippet whenever you open or reload the stage.

For a Python-only override, construct `newton.solvers.SolverKamino.Config(dynamics_solver="scc", use_fk_solver=True)` and pass it as `KaminoSolverConfig(config=config)`. Keep `use_fk_solver=True` for a closed-loop mechanism; without it, writing joint positions or velocities raises an error. Configure the `scc` and nested `scc.apgd` fields of the configuration before initialization; these runtime options are not saved to USD.

## Inspect actuated and passive joints

Create an `Articulation` wrapper for the pelvis. The following metadata is available before play and remains consistent during simulation:

| Quantity | DR Legs |
| --- | --- |
| Rigid-body links | 31 |
| Public articulation DOFs (tree coordinates) | 30 |
| Actuated coordinates | 12 |
| Passive tree coordinates | 18 |
| Retained closing constraints outside the tree | 6 |

The 30 reported DOFs are articulation tree coordinates. Closing constraints restrict their allowed motion, so the tree DOF count is distinct from both the number of actuators and the mechanism’s independent mobility.

```python
import omni.usd
from isaacsim.core.experimental.prims import Articulation
from pxr import Usd, UsdPhysics

stage = omni.usd.get_context().get_stage()
ROOT_PATH = "/World/DrLegs/pelvis"
driven_paths = [
    str(prim.GetPath())
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/DrLegs"))
    if prim.HasAPI(UsdPhysics.DriveAPI, "angular")
]
```

```python
robot = Articulation(ROOT_PATH)
pre_play = (robot.num_dofs, robot.dof_names, robot.dof_paths, robot.dof_types)
if robot.num_dofs != 30:  # Twelve actuated and eighteen passive tree coordinates.
    raise RuntimeError(f"Expected 30 tree DOFs, found {robot.num_dofs}")
driven_indices = [robot.dof_paths[0].index(path) for path in driven_paths]
if len(set(driven_indices)) != 12:
    raise RuntimeError(f"Expected twelve distinct actuated tree coordinates, found {len(set(driven_indices))}")
print(f"DR Legs: {robot.num_dofs} tree DOFs, {len(driven_indices)} actuators, six loop constraints")
```

Use the authored drive paths to identify the twelve actuated DOF indices. Read the passive joint states as simulation outputs.

## Run and check loop closure

Press **Play**. The pelvis stays fixed while the passive linkages respond to gravity and the drives hold the assembled pose. To frame the robot, select `/World/DrLegs` in the Stage panel and press **F**. Enable **Camera Light** from the viewport **Lighting** menu if needed.

Verify that the runtime model retains the six named closing constraints. For each revolute joint, transform the parent and child anchors into world space and measure their separation in meters.

```python
def max_closure_error() -> float:
    """Return the largest distance in meters between the six revolute loop anchors.

    Returns:
        Largest world-space anchor separation, in meters, among the six closing joints.

    Raises:
        RuntimeError: The closing joints differ from the expected set, or body poses or velocities are
            not finite.
    """
    import numpy as np
    import warp as wp
    from isaacsim.physics.newton import acquire_stage

    runtime = acquire_stage()
    model = runtime.model
    closure_indices = np.flatnonzero(model.joint_articulation.numpy() < 0)
    closure_names = {model.joint_label[j].rsplit("/", 1)[-1] for j in closure_indices}
    if closure_names != set(CLOSURE_NAMES):
        raise RuntimeError(f"Expected closing joints {CLOSURE_NAMES}; found {sorted(closure_names)}")
    parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
    parent_frames, child_frames = model.joint_X_p.numpy(), model.joint_X_c.numpy()
    body_poses = runtime.state_0.body_q.numpy()
    if not (np.isfinite(body_poses).all() and np.isfinite(runtime.state_0.body_qd.numpy()).all()):
        raise RuntimeError("DR Legs rigid-body poses or velocities contain non-finite values")
    errors = []
    for joint in closure_indices:
        parent = wp.transform_point(wp.transform(*body_poses[parents[joint]]), wp.vec3(*parent_frames[joint, :3]))
        child = wp.transform_point(wp.transform(*body_poses[children[joint]]), wp.vec3(*child_frames[joint, :3]))
        errors.append(float(np.linalg.norm(np.asarray(parent) - np.asarray(child))))
    return max(errors)
```

While the simulation is playing, run the function above and call it from the Script Editor:

```python
print(f"Maximum loop-anchor separation: {max_closure_error():.6g} m")
```

The standalone script samples this separation throughout the simulation and checks it against a 1 mm threshold. This diagnostic measures positional closure; rotational alignment and overall solver convergence require separate checks.

## Result

The video shows the assembled robot from several angles while Kamino simulates the passive linkages and enforces the six closing constraints. The pelvis remains attached to the test stand.

Your browser does not support the video tag.

## Standalone example

The standalone script loads the same robot, authors the articulation and world anchor, configures Kamino, and simulates six seconds. From the Isaac Sim installation directory, run:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.physics.newton/dr_legs.py
```

**Windows**

```batch
python.bat standalone_examples\api\isaacsim.physics.newton\dr_legs.py
```

The default method is PADMM. To run the same scene with SCC, append `--dynamics-solver scc`:

```bash
./python.sh standalone_examples/api/isaacsim.physics.newton/dr_legs.py --dynamics-solver scc
```

Use `--asset-path` to select a local USD and `--device cpu` to use CPU physics. Add `--test` to run two three-second stop/play cycles with positional loop-closure checks. Run each method separately to check the same mechanism with both solvers; neither method changes the articulation topology or actuator counts.

## Kamino query limitations

Articulation dynamics tensors and incoming joint-force queries are currently unsupported for Kamino loop-connected articulations. A tree-style incoming wrench cannot represent the multiple reaction paths in a closed mechanism. Mimic constraints are also unsupported.

## Troubleshooting

- **Robot jumps when you press Play:** stop the timeline and check the fixed anchor. Its world-side frame must match the pelvis’s full world pose, including the transform authored inside the asset.
- **Slow playback:** use GPU physics with CUDA graphs enabled as shown above. Initial kernel compilation can delay the first run.
- **Zero DOFs or orphan-joint errors:** verify that `ArticulationRootAPI` is applied to the referenced pelvis and that the six cut names match the asset.
- **Joint count differs from DOF count:** the six closing joints are constraints outside the articulation tree. This setup reports 30 tree DOFs.
- **Missing meshes:** use the published asset tree or copy its mesh dependencies together with the USD; changing only the top-level file path is insufficient.
- **Changed asset topology:** update the root path, closing-joint names, actuator selection, and expected counts to match the asset revision.

---

<!-- page: physics/hydroelastic_contact | Hydroelastic Contact -->

# Hydroelastic Contact

Tool Reference

Hydroelastic contact is a contact model in the Newton physics backend that resolves collisions over a contact *area* rather than at a few discrete points. Each participating surface is treated as a thin compliant layer. When two such layers overlap, Newton extracts a contact patch and distributes the normal force across it. This representation improves force and torque estimates for conforming and large-area contacts.

This page describes the contact model, the stages of the collision pipeline, and the parameters that control it. Per-shape behavior is authored in USD through `NewtonSDFCollisionAPI`; pipeline-wide behavior is set at runtime through `HydroelasticConfig`. For the Newton backend overview, see [Newton Physics Backend](Physics.md).

## Overview

Rigid contact in most engines uses point contacts: the solver finds one or a few points where two shapes penetrate and applies forces there. This is efficient for convex shapes but degrades for several common cases:

- Flat-on-flat contact, where the chosen points jump between steps and destabilize the pose.
- Large contact patches, where a single point misrepresents the pressure distribution.
- Pairs of differing material stiffness, where geometry alone does not determine the result.

Hydroelastic contact addresses these cases by modeling each surface as a compliant layer. Where two layers overlap, Newton computes a contact patch (an area) and integrates the normal force over it. Tangential friction is still applied by the solver at discrete contact points placed on the patch.

Hydroelastic contact is opt-in. Both shapes in a pair must enable it in USD, both must carry valid signed distance field (SDF) data, and the runtime pipeline must have the hydroelastic path enabled. The full set of conditions is listed in the [requirements note](Physics.md).

## When To Use Hydroelastic Contact

| Use hydroelastic contact | Use the default contact path |
| --- | --- |
| Grasping, pushing, and sliding manipulation | Locomotion and convex-on-convex contact |
| Flat or conforming contact patches | Plane and heightfield colliders |
| Tasks that need stable force and torque | Workloads that prioritize minimal setup and speed |

Hydroelastic contact requires volumetric shapes with SDF data. It is not supported for planes, heightfields, or non-watertight meshes.

## How It Works

### Signed Distance Fields

Each participating collider stores a signed distance field \(\phi(\mathbf{x})\), which gives the distance from a point to the shape surface:

- \(\phi > 0\) outside the solid,
- \(\phi = 0\) on the surface,
- \(\phi < 0\) inside the solid.

The resolution and stored band of \(\phi\) are set per shape through the USD attributes in [Per-Shape Configuration (USD Attributes)](Physics.md).

**Signed distance field iso-contours, overlapping bodies, and interface field construction.**

Panel A shows a single shape’s signed distance field, with iso-contours that follow the surface. Panel B shows two overlapping bodies; the dashed curve is the contact patch where the interface field is zero. Panel C shows construction of the interface field \(f\), the contact interface where \(f = 0\), and the effective pair stiffness.

### The Interface Field

The contact patch must account for material stiffness, not geometry alone. The simple midsurface \(\phi_A - \phi_B = 0\) marks the points equidistant from both surfaces, so a stiff shape and a soft shape with identical geometry would produce the same patch. To avoid this, Newton defines a pressure-balance field over the overlap region (where \(\phi_A < 0\) and \(\phi_B < 0\)):

\[f = \tilde{k}_a\,\phi_A - \tilde{k}_b\,\phi_B , \qquad \tilde{k}_a = \frac{k_a}{\sqrt{k_a k_b}}, \qquad \tilde{k}_b = \frac{k_b}{\sqrt{k_a k_b}}, \qquad \tilde{k}_a\,\tilde{k}_b = 1 ,\]

where \(k_a\) and \(k_b\) are the per-shape hydroelastic stiffness values. The contact patch is the zero set \(\{f = 0\}\), which is equivalent to \(k_a\,\phi_A = k_b\,\phi_B\): the softer shape (smaller \(k\)) deforms further to balance a stiffer partner. Outside the overlap region Newton falls back to \(f = \phi_A - \phi_B\) for gap-style detection. The field \(f\) is a scalar that locates the patch surface; it is not a force or a stress.

### From Patch to Contact Forces

After the patch surface is extracted as a triangle mesh, Newton computes a contact contribution per triangle:

1. Area \(A\) and outward unit normal \(\mathbf{n}\) from the triangle geometry.
2. Penetration depth \(\delta\), the average of \(\phi_B\) at the three vertices (negative when penetrating).
3. A scalar weight \(w = A\,(-\delta)\) and a force contribution \(\mathbf{F} = w\,\mathbf{n}\).

The pair stiffness passed to the solver combines the two per-shape values in series:

\[k_{\mathrm{eff}} = \frac{k_a k_b}{k_a + k_b} .\]

Per contact, the effective spring stiffness is \(c = A\,k_{\mathrm{eff}}\), and penalty solvers apply a normal force \(f_n \approx c\,d\), where \(d\) is the penetration along \(\mathbf{n}\). When contact reduction is enabled, many triangles are merged into fewer contacts and \(c\) is rescaled so the aggregate normal force is preserved.

**The contact patch (green) is aggregated into per-triangle weights, written to the contact buffer with stiffness \(c\), and converted by the solver into a normal force.**

**Note**

All solvers receive the same contact buffer: contact points, normals, and an optional per-contact stiffness \(c\). Standard shape materials (stiffness, damping, friction) still apply, and a positive per-contact \(c\) overrides the default contact stiffness.

**MuJoCo** uses \(c\) and converts it into the constraint solver reference and impedance. **XPBD** does not use \(c\); it applies position projection from geometry. The patch still improves force and torque on XPBD, but not stiffness-based compliance.

## Collision Pipeline

The hydroelastic path runs as a sequence of stages each step. Per-shape inputs come from USD; pipeline-wide options come from the runtime configuration.

**Pipeline stages and where USD versus runtime configuration apply.**

The pipeline comprises the following stages:

- **Broad phase** — Selects candidate shape pairs where both shapes are hydroelastic.
- **Sparse SDF broad phase** — Performs a bounding-box test, then lists near-surface regions on the finer shape.
- **Octree iso-refinement** — Locates the regions the interface \(\{f = 0\}\) may cross.
- **Surface extraction** — Builds the triangle mesh of \(\{f = 0\}\) using marching cubes.
- **Contact generation** — Computes \(A\), \(\delta\), \(\mathbf{n}\), and the stiffness \(c\) per triangle.
- **Contact reduction** — Optionally merges contacts while preserving the aggregate force and torque.
- **Solver** — Applies the normal force and friction from the resulting contacts.

### Sparse Signed Distance Fields

A dense SDF stored at high resolution scales with the full volume of a shape’s bounding box. Most of that volume carries no useful contact information, because interaction happens only near surfaces. Newton therefore stores the field sparsely: high resolution is retained in a narrow band around the surface, while the interior and surrounding empty space are stored coarsely. Memory then scales with surface area rather than volume, while distances and gradients remain accurate where contacts form. The band depth and field resolution are set per shape in USD.

When a hydroelastic pair passes the broad phase, a bounding-box test first determines whether the two fields can overlap; pairs that cannot are discarded. For the remaining pairs, the finer shape is searched against the other, and its near-surface regions become the candidate set for refinement. This stage is intentionally coarse: it establishes only that the bodies may touch and which regions warrant closer examination.

### Octree Iso-Refinement

The contact patch is a thin surface, so only a small fraction of the candidate regions lies close enough to matter. Newton narrows the search hierarchically. Each candidate region is subdivided repeatedly, and at every level a conservative test discards any sub-region that cannot contain the interface: if the interface value at the center is too large relative to the sub-region size, the surface cannot cross it. Sub-regions far outside the stored narrow band of either shape are skipped as well. Subdivision continues until the surviving regions are small enough to feed surface extraction. This refinement is the main runtime acceleration of the hydroelastic path. It has no dedicated tuning parameters; its behavior follows from the per-shape field resolution and narrow-band settings in USD.

### Surface Extraction and Contact Reduction

Marching cubes converts the sampled scalar field into a triangle mesh of the isosurface \(\{f = 0\}\). Newton runs it only on the locations kept by refinement, so the cost scales with the size of the patch rather than the volume of the shapes. For each triangle, the pipeline records the outward normal and centroid (the contact point), the penetration depth from \(\phi_B\), and the area, scaled down when only part of the triangle lies inside the overlap.

When two surfaces nearly coincide, edge crossings can produce degenerate, near-zero-area triangles. Newton clamps these crossings slightly toward the interior to keep triangles well formed. The clamp is controlled by `mc_edge_clamp_min` and can be reduced toward zero for high-fidelity cases such as threaded fasteners.

Surface extraction can produce many small contacts across one patch. Contact reduction is an optional stage that replaces them with a smaller representative set while keeping the aggregate force and torque close to the full patch. Nearby contributions are grouped, a representative position, normal, and depth are computed per group, and the stiffness is rescaled so the total normal-force response is preserved. Reduction is controlled entirely by the runtime configuration and has no per-shape USD attributes.

## Per-Shape Configuration (USD Attributes)

Per-shape behavior is authored by applying `NewtonSDFCollisionAPI` to a collision shape prim. Applying this schema enables SDF generation for the shape and inherits `NewtonCollisionAPI` and `PhysicsCollisionAPI`.

### Hydroelastic Attributes

| USD attribute | Type | Default | Description |
| --- | --- | --- | --- |
| `newton:hydroelasticEnabled` | bool | `false` | Opt-in for this shape. Both shapes in a pair must be `true` for hydroelastic contacts to be generated. |
| `newton:hydroelasticStiffness` | float | `1e10` | Per-shape stiffness \(k\) in N/m³. Higher values produce stiffer contacts; lower values produce softer contacts. Consulted only when `newton:hydroelasticEnabled` is `true`. It does not enable hydroelastic contact on its own. |

### SDF Grid Attributes

These attributes control how the signed distance field is generated and stored. An SDF is required for hydroelastic contact.

| USD attribute | Type | Default | Description |
| --- | --- | --- | --- |
| `newton:sdfMaxResolution` | int | `64` | Maximum grid dimension along the longest axis. Must be divisible by 8. Higher values capture finer surface detail at higher memory cost. |
| `newton:sdfTargetVoxelSize` | float | unset | Target voxel size in meters. When set to a positive value, it takes precedence over `newton:sdfMaxResolution`. |
| `newton:sdfNarrowBandInner` | float | `-0.1` | Inner extent of the stored narrow band in meters, measured inside the surface (negative). |
| `newton:sdfNarrowBandOuter` | float | `0.1` | Outer extent of the stored narrow band in meters, measured outside the surface (positive). |
| `newton:sdfPadding` | float | engine default | Extra padding in meters added to the SDF bounding box, extending the region where distance queries are valid. |
| `newton:sdfTextureFormat` | token | `uint16` | Storage precision for SDF voxels: `uint8` (least memory), `uint16`, or `float32` (full precision). |

### Contact Offset Attributes

These attributes are provided by the base `NewtonCollisionAPI` and apply to the shape’s collision surface.

| USD attribute | Type | Default | Description |
| --- | --- | --- | --- |
| `newton:contactMargin` | float | `0` | Outward inflation of the collision surface in meters. Margins of the two shapes are summed at contact. Useful for thin shells and cloth. Comparable to the PhysX rest offset. |
| `newton:contactGap` | float | engine default | Additional separation in meters at which contacts are added to the solver. Larger values detect contacts earlier and help avoid tunneling. Comparable to the PhysX contact offset minus rest offset. |

## Runtime Configuration

Pipeline-wide behavior is set through `HydroelasticConfig`, nested in `CollisionConfig` on `NewtonConfig`. This configuration is not stored in USD. Apply it with `configure_newton()` after loading the stage and before starting the simulation.

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply HydroelasticConfig through configure_newton before simulation starts."""

from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.physics.newton import CollisionConfig, HydroelasticConfig, NewtonConfig, configure_newton

SimulationManager.switch_physics_engine("newton")
configure_newton(
    NewtonConfig(
        collision_cfg=CollisionConfig(
            hydroelastic=HydroelasticConfig(
                enabled=True,
                reduce_contacts=True,
            ),
        ),
    )
)
```

The main runtime switches are `enabled` (run the hydroelastic path when hydroelastic shapes are present) and `reduce_contacts` (merge patch triangles into fewer solver contacts). Rerun the configuration after opening or reloading a stage. Defaults and the remaining fields on `HydroelasticConfig` and `CollisionConfig` are listed in the [isaacsim.physics.newton Python API](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.physics.newton/docs/index.html).

**Note**

Hydroelastic contact is generated for a pair only when all of the following hold:

1. `HydroelasticConfig.enabled` is `True` in the runtime configuration.
2. Both shapes set `newton:hydroelasticEnabled = true` in USD.
3. Both shapes carry valid SDF data (`NewtonSDFCollisionAPI` applied).
4. Both shapes are volumetric, not planes or heightfields.

## Additional Resources

- [Configure Hydroelastic Contact for a Nut-and-Bolt Assembly](Physics.md)
- [Newton Physics Backend](Physics.md)
- [Newton Collisions documentation](https://newton-physics.github.io/newton/stable/concepts/collisions.html#hydroelastic-contacts)
- [Newton USD Schemas](https://github.com/newton-physics/newton-usd-schemas)

---

<!-- page: physics/hydroelastic_contact_walkthrough | Configure Hydroelastic Contact for a Nut-and-Bolt Assembly -->

# Configure Hydroelastic Contact for a Nut-and-Bolt Assembly

Tool Reference

Hydroelastic contact represents interaction over a contact patch rather than only at a small set of points. This contact model is useful for conforming geometry, where the shape of the interface affects the forces, torques, and relative motion between bodies.

This walkthrough uses a threaded nut-and-bolt assembly to demonstrate how to prepare existing USD collision meshes for Newton hydroelastic contact in the Isaac Sim UI. It also distinguishes the contact properties authored on the USD assets from the collision-pipeline settings configured at runtime.

By the end of this walkthrough you will know how to:

- Prepare existing collision meshes for hydroelastic contact from the Property panel.
- Configure SDF detail and contact properties for conforming geometry.
- Distinguish asset-level USD properties from runtime `NewtonConfig` settings.
- Validate the authored contact pair in simulation.

For the contact model and parameter reference, see [Hydroelastic Contact](Physics.md).

## Prerequisites

- Isaac Sim with the Newton backend available (`isaacsim.physics.newton`).

## Start with Newton

Hydroelastic contact is available only with the Newton physics engine. Launch the standard Isaac Sim application (`./isaac-sim.sh` or `isaac-sim.bat`). With the timeline stopped, select **Newton** from the physics engine selector at the top left of the viewport and confirm that Newton is active. See [Newton Physics Backend](Physics.md) for programmatic switching and startup selection.

The Newton schema entries under **Add** > **Physics** > **Newton** appear only when Newton is the active engine. Without them, you cannot apply `NewtonSDFCollisionAPI` from the UI.

## Load the nut and bolt

The Factory assets provide collision meshes for the example nut and bolt. Open **Window** > **Script Editor**, paste the following script, and run it. The script creates a new stage, loads both assets, and places the nut on the bolt tip with a small initial thread engagement.

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and position the Factory nut-and-bolt assets."""

import asyncio
import math

import isaacsim.core.experimental.utils.stage as stage_utils
import omni.kit.actions.core
import omni.kit.app
from isaacsim.core.experimental.prims import XformPrim
from isaacsim.storage.native import get_assets_root_path_async
from pxr import UsdPhysics

BOLT_PATH = "/World/bolt"
NUT_PATH = "/World/nut"
BOLT_BODY_PATH = f"{BOLT_PATH}/factory_bolt_loose"
BOLT_ROOT_JOINT_PATH = f"{BOLT_PATH}/root_joint"

BOLT_TIP_HEIGHT = 0.035
NUT_MESH_BASE_OFFSET = 0.010
NUT_ENGAGEMENT = 0.0005
NUT_YAW = math.pi / 8.0


async def load_factory_fasteners_async() -> None:
    """Create a stage and place the Factory nut on the bolt tip."""
    assets_root_path = await get_assets_root_path_async()
    if assets_root_path is None:
        raise RuntimeError("Could not find the Isaac Sim assets root.")

    await stage_utils.create_new_stage_async()
    action_registry = omni.kit.actions.core.get_action_registry()
    action_registry.get_action("omni.kit.viewport.menubar.lighting", "set_lighting_mode_camera").execute()

    factory_directory = f"{assets_root_path}/Isaac/IsaacLab/Factory"

    stage_utils.add_reference_to_stage(
        usd_path=f"{factory_directory}/factory_bolt_m16.usd",
        path=BOLT_PATH,
    )
    XformPrim(BOLT_PATH, reset_xform_op_properties=True).set_local_poses(
        translations=[[0.0, 0.0, 0.0]],
        orientations=[[1.0, 0.0, 0.0, 0.0]],
    )

    stage = stage_utils.get_current_stage(backend="usd")
    bolt_body = stage.GetPrimAtPath(BOLT_BODY_PATH)
    # Keep the bolt fixed as a static collider instead of a one-joint articulation.
    bolt_body.RemoveAPI(UsdPhysics.RigidBodyAPI)
    bolt_body.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    stage.GetPrimAtPath(BOLT_ROOT_JOINT_PATH).SetActive(False)

    stage_utils.add_reference_to_stage(
        usd_path=f"{factory_directory}/factory_nut_m16.usd",
        path=NUT_PATH,
    )
    XformPrim(NUT_PATH, reset_xform_op_properties=True).set_local_poses(
        translations=[[0.0, 0.0, BOLT_TIP_HEIGHT - NUT_MESH_BASE_OFFSET - NUT_ENGAGEMENT]],
        orientations=[[math.cos(NUT_YAW * 0.5), 0.0, 0.0, math.sin(NUT_YAW * 0.5)]],
    )

    await omni.kit.app.get_app().next_update_async()


asyncio.ensure_future(load_factory_fasteners_async())
```

This setup uses an asynchronous function because asset-root lookup, stage creation, and the final Kit update must be awaited. The remaining Script Editor snippets on this page perform synchronous USD authoring and do not require an asynchronous wrapper.

The script also converts the bolt from a fixed-base articulation to a static collider and enables **Camera Light**. The nut remains dynamic so gravity can engage the threads. To enable the same lighting mode manually, open the viewport **Lighting** menu and select **Camera Light**.

## Apply Newton SDF Collider

Hydroelastic contact needs a signed distance field (SDF) on each participating collider. Applying **Newton SDF Collider** is the UI step that opts a mesh into that path: it adds `NewtonSDFCollisionAPI`, enables SDF generation for the shape, and inherits `NewtonCollisionAPI` and `PhysicsCollisionAPI`.

1. In the Stage panel, select the bolt collision mesh at `/World/bolt/factory_bolt_loose/collisions`.
2. In the Property panel, click **Add** > **Physics** > **Newton** > **Newton SDF Collider**.
3. Repeat for the nut collision mesh at `/World/nut/factory_nut_loose/collisions`.

Both shapes in a pair must carry this API. Applying it on only one mesh does not produce hydroelastic contacts.

## Enable hydroelastic contact

`NewtonSDFCollisionAPI` alone prepares the SDF. You still have to enable hydroelastic contact on each shape and size the SDF so the helical thread is resolved. With each collider selected after applying **Newton SDF Collider**, set the attributes in the Property panel:

1. Set **Hydroelastic Enabled** (`newton:hydroelasticEnabled`) to `true` on both the nut and the bolt colliders.
2. Set **Hydroelastic Stiffness** (`newton:hydroelasticStiffness`) to `1e11`. The default `1e10` contact is too compliant for reliable thread engagement at this scale.
3. Set **SDF Max Resolution** (`newton:sdfMaxResolution`) high enough for the thread detail. `128` is a reasonable starting value for these Factory meshes.
4. Optionally tighten **SDF Narrow Band Inner** / **Outer** for fine features (for example `-0.005` and `0.005`).
5. Set **Contact Margin** (`newton:contactMargin`) and **Contact Gap** (`newton:contactGap`) to `0.0`. A 5 mm gap per collider spans several 2 mm thread pitches and can destabilize engagement, causing the nut to tip off the bolt.

Both shapes must have `newton:hydroelasticEnabled = true`. Enabling the attribute on only one shape of a pair does not produce hydroelastic contacts.

The Factory assets also carry the PhysX SDF collider setup. `NewtonSDFCollisionAPI` supersedes it, and Newton warns that `physics:approximation` is ignored. Setting **Approximation** to `none` on the collider clears the warning.

After completing the UI steps, you can perform the same authoring through the Script Editor. The following script applies `NewtonSDFCollisionAPI` and the hydroelastic settings described above to both Factory collision meshes:

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure the Factory colliders for Newton hydroelastic contact."""

import omni.usd
from pxr import Sdf

COLLIDER_PATHS = (
    "/World/bolt/factory_bolt_loose/collisions",
    "/World/nut/factory_nut_loose/collisions",
)


def configure_hydroelastic_colliders() -> None:
    """Configure both fastener colliders for hydroelastic contact."""
    stage = omni.usd.get_context().get_stage()

    for collider_path in COLLIDER_PATHS:
        prim = stage.GetPrimAtPath(collider_path)
        if not prim.IsValid():
            raise RuntimeError(f"Collider prim does not exist: {collider_path}")
        if not prim.HasAPI("NewtonSDFCollisionAPI"):
            prim.ApplyAPI("NewtonSDFCollisionAPI")

        prim.GetAttribute("newton:hydroelasticEnabled").Set(True)
        prim.GetAttribute("newton:hydroelasticStiffness").Set(1.0e11)
        prim.GetAttribute("newton:sdfMaxResolution").Set(128)
        prim.GetAttribute("newton:sdfNarrowBandInner").Set(-0.005)
        prim.GetAttribute("newton:sdfNarrowBandOuter").Set(0.005)
        prim.GetAttribute("newton:contactMargin").Set(0.0)
        # Avoid separated contact patches spanning multiple thread pitches.
        prim.GetAttribute("newton:contactGap").Set(0.0)
        approximation_attr = prim.GetAttribute("physics:approximation")
        if not approximation_attr.IsValid():
            approximation_attr = prim.CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token)
        approximation_attr.Set("none")


configure_hydroelastic_colliders()
```

## Bind a contact material

`NewtonSDFCollisionAPI` configures the collision representation, but it does not define friction or other material response. In this example, friction determines whether the nut turns along the thread or locks on the first engagement. With the default friction of `1.0`, the nut wedges after a few millimeters.

1. Select **Create** > **Physics** > **Physics Material**, choose **Rigid Body Material**, and create the material at `/World/PhysicsMaterials/fastener`.
2. On the material, set **Static Friction** and **Dynamic Friction** to `0.01` and **Restitution** to `0.0`.
3. With the material selected, choose **Add** > **Physics** > **Newton** > **Newton Material**. Set **Torsional Friction** and **Rolling Friction** to `0.0`, **Contact Stiffness** to `1e7`, and **Contact Damping** to `1e4`.
4. Select the bolt collision mesh. In **Physics Materials on Selected Models**, bind `/World/PhysicsMaterials/fastener`.
5. Repeat the material binding for the nut collision mesh.

The following Script Editor snippet performs the same setup. It creates the material, applies `NewtonMaterialAPI`, authors the USD Physics and Newton material properties, and binds the material to both collision meshes for the physics purpose.

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Author and bind a low-friction Newton contact material."""

import omni.usd
from pxr import UsdPhysics, UsdShade

COLLIDER_PATHS = (
    "/World/bolt/factory_bolt_loose/collisions",
    "/World/nut/factory_nut_loose/collisions",
)


def bind_fastener_material() -> None:
    """Create a Newton material and bind it to both fastener colliders."""
    stage = omni.usd.get_context().get_stage()

    material = UsdShade.Material.Define(stage, "/World/PhysicsMaterials/fastener")
    material_api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    material_api.CreateStaticFrictionAttr().Set(0.01)
    material_api.CreateDynamicFrictionAttr().Set(0.01)
    material_api.CreateRestitutionAttr().Set(0.0)

    material_prim = material.GetPrim()
    if not material_prim.HasAPI("NewtonMaterialAPI"):
        material_prim.ApplyAPI("NewtonMaterialAPI")
    material_prim.GetAttribute("newton:torsionalFriction").Set(0.0)
    material_prim.GetAttribute("newton:rollingFriction").Set(0.0)
    material_prim.GetAttribute("newton:contactStiffness").Set(1.0e7)
    material_prim.GetAttribute("newton:contactDamping").Set(1.0e4)

    for collider_path in COLLIDER_PATHS:
        collider_prim = stage.GetPrimAtPath(collider_path)
        if not collider_prim.IsValid():
            raise RuntimeError(f"Collider prim does not exist: {collider_path}")
        UsdShade.MaterialBindingAPI.Apply(collider_prim).Bind(
            material,
            UsdShade.Tokens.weakerThanDescendants,
            materialPurpose="physics",
        )


bind_fastener_material()
```

## Configure solver and pipeline settings

The USD work above makes the shapes hydroelastic-ready. Threaded contact also depends on the simulation rate, MuJoCo friction-cone model, and runtime collision-pipeline capacity. Apply these settings after loading the stage and before pressing **Play**:

- A physics rate of 240 Hz with `num_substeps` set to `2`, so contact is resolved at 480 Hz for the 2 mm thread pitch.
- The MuJoCo friction cone overridden to `elliptic` through `MuJoCoSolverConfig`. The default pyramidal cone introduces directional bias that destabilizes contact on the helical thread.
- `rigid_contact_max` and the MuJoCo `nconmax` and `njmax` raised well above their defaults. A hydroelastic patch on a helical thread produces hundreds of contacts per step, and the defaults (1000 pipeline contacts and 200 solver contacts) drop them, which lets the nut pass through the bolt.
- `mc_edge_clamp_min` of `0.0`. The marching-cubes edge clamp biases contact surface vertices, and threading is sensitive to that bias.
- `buffer_mult_iso` of `2`. The iso-surface buffers must hold the full thread patch; the default size overflows and drops contacts.

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure the MuJoCo solver and runtime collision pipeline."""

from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.physics.newton import (
    CollisionConfig,
    HydroelasticConfig,
    MuJoCoSolverConfig,
    NewtonConfig,
    configure_newton,
)

MAX_CONTACTS = 40_000

SimulationManager.switch_physics_engine("newton")
SimulationManager.setup_simulation(dt=1.0 / 240.0, device="cuda")

configure_newton(
    NewtonConfig(
        num_substeps=2,
        solver_cfg=MuJoCoSolverConfig(
            njmax=MAX_CONTACTS,
            nconmax=MAX_CONTACTS,
            cone="elliptic",
        ),
        collision_cfg=CollisionConfig(
            rigid_contact_max=MAX_CONTACTS,
            hydroelastic=HydroelasticConfig(mc_edge_clamp_min=0.0, buffer_mult_iso=2),
        ),
    )
)
```

The snippet sets the 240 Hz physics timestep through `SimulationManager`, then calls `configure_newton()` with the elliptic friction-cone override and runtime collision-pipeline settings. Leaving `MuJoCoSolverConfig.cone` set to `None` preserves the value authored on the physics scene. Rerun the snippet whenever you open or reload the stage. Defaults for other fields (`enabled`, `reduce_contacts`, and so on) are listed in [Hydroelastic Contact](Physics.md) and the [isaacsim.physics.newton Python API](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/extensions/isaacsim.physics.newton/docs/index.html).

The resulting motion is shown below.

Your browser does not support the video tag.

## Standalone example

If you prefer not to author in the UI, the same scene can be built and run from a standalone script:

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.physics.newton/nut_bolt_hydroelastic.py
```

**Windows**

```batch
python.bat standalone_examples\api\isaacsim.physics.newton\nut_bolt_hydroelastic.py
```

That script loads the Factory USDs, applies `NewtonSDFCollisionAPI` and the contact material on the colliders, configures the solver and pipeline, and then waits for you to press **Play**.

## Additional resources

- [Hydroelastic Contact](Physics.md) — contact model and parameter reference.
- [Newton Physics Backend](Physics.md) — Newton backend overview.
- [Newton USD Schemas](https://github.com/newton-physics/newton-usd-schemas)

---

<!-- page: physics/mpm_simulation | MPM Simulation -->

# MPM Simulation

MPM stands for Material Point Method. MPM solver is a simulation solver in Newton Physics backend that specifically suitable for materials that undergo plastic fracturing. Common materials that are simulated with MPM methods are: snow, sand, and fluid.

MPM is the only Newton solver in Isaac Sim that simulates deformables, and it supports point deformables only: a `UsdGeom.Points` prim that applies `NewtonPointsDeformableSimAPI` and a deformable body API. The MPM domain presets author `OmniPhysicsDeformableBodyAPI`, the Kit-registered deformable body schema. Newton’s importer consumes the proposed `PhysicsDeformableBodyAPI` instead, so on import the MPM solver adapter translates `omniphysics:*` properties to `physics:*` and adds `PhysicsDeformableBodyAPI` on a private stage copy. Your authored stage is never modified and keeps `OmniPhysicsDeformableBodyAPI` only. Surface deformables (`UsdGeom.Mesh`) and volume deformables (`UsdGeom.TetMesh`) are not supported by MPM and run only with the PhysX backend. See [Deformable bodies](Physics.md).

This page will walk through how to create a MPM simulation in Isaac Sim with Newton backend, and how to tune the physical parameters for each effect.

## MPM Simulation In IsaacSim With Newton

For a quick start, we provided some MPM presets in IsaacSim when using the Newton solver. MPM sample domain can be found under **Create** > **Physics** > **Newton** sub-menus.

The preset of snow and sphere initial domain will create the following simulation:

### MPM Solver Attributes

| USD attribute | Type | Default | Description |
| --- | --- | --- | --- |
| `newton:mpm:tolerance` | float | `1e-4` | Convergence tolerance for the rheology solver. |
| `newton:mpm:rheologySolvers` | token array | `["auto"]` | A sequence with more than one entry warm-starts solvers from left to right. Each “auto” entry selects an implementation based on the velocity basis and is resolved in place. At least one solver must be provided. |
| `newton:mpm:voxelSize` | float | `-inf` | MPM background-grid voxel size. If is set to `-inf`, the engine’s default should be used instead. Any authored numeric value is interpreted in the stage’s distance units. |
| `newton:mpm:gridType` | token | `sparse` | Background-grid allocation strategy. |
| `newton:mpm:gridPadding` | int | `0` | umber of empty cells allocated around the particle bounds. |
| `newton:mpm:maxActiveCellCount` | int | `-1` | Maximum number of active grid cells. `-1` means unlimited. |
| `newton:mpm:transferScheme` | token | `apic` | Particle-grid transfer scheme. |
| `newton:mpm:integrationScheme` | token | `pic` | Particle-grid transfer scheme. |
| `newton:mpm:criticalFraction` | float | `0` | Particle volume fraction below which the yield surface collapses. |
| `newton:mpm:airDrag` | float | `-inf` | Numerical drag coefficient for background air. `-inf` means the engine default will be used. |
| `newton:mpm:colliderBasisType` | token | `serendipity` | Basis family used to sample colliders. For the `particle` family, basis order and discontinuity are ignored and point capacity is engine-defined. |
| `newton:mpm:colliderBasisOrder` | int | `2` | Polynomial order of the collider basis. This attribute is ignored when `newton:mpm:colliderBasisType` is `particle`. |
| `newton:mpm:colliderDiscontinuousBasis` | bool | `false` | Whether the collider basis is discontinuous between grid cells. Ignored for the `particle` family and at order zero, where the basis is inherently discontinuous. |
| `newton:mpm:strainBasisType` | token | `linear` | Basis family used to represent strain. For the `particle` family, basis order and discontinuity are ignored and point capacity is engine-defined. |
| `newton:mpm:strainBasisOrder` | int | `0` | Polynomial order of the strain basis. This attribute is ignored when `newton:mpm:strainBasisType` is `particle` |
| `newton:mpm:strainDiscontinuousBasis` | bool | `false` | Whether the strain basis is discontinuous between grid cells. Ignored for the `particle` family and at order zero, where the basis is inherently discontinuous. |
| `newton:mpm:velocityBasisOrder` | int | `1` | Polynomial order of the velocity basis. |

### MPM Material Attributes

| USD attribute | Type | Default | Description |
| --- | --- | --- | --- |
| `newton:mpm:youngsModulus` | float | `-inf` | Young’s modulus. If `newton:mpm:youngsModulus` is set to `-inf`, the engine’s default should be used instead. |
| `newton:mpm:poissonsRatio` | float | `0.3` | Poisson’s ratio for the elastic response. |
| `newton:mpm:elasticDamping` | float | `0` | Absolute elastic damping coefficient. |
| `newton:mpm:internalFriction` | float | `0.5` | Internal friction coefficient. This controls the MPM pressure-dependent yield response rather than surface contact. |
| `newton:mpm:yieldPressure` | float | `-inf` | Compressive pressure at which the material yields. If `newton:mpm:yieldPressure` is set to `-inf`, the engine’s default should be used instead. |
| `newton:mpm:tensileYieldRatio` | float | `0` | Ratio of tensile to compressive yield pressure. |
| `newton:mpm:yieldStress` | float | `0` | Pressure-independent deviatoric yield stress. Added on top of the pressure-dependent yield stress defined by `newton:mpm:internalFriction`. |
| `newton:mpm:viscosity` | float | `0` | Plastic viscosity. |
| `newton:mpm:initialPlasticVolumeStrain` | float | `1` | Initial plastic volume strain used by the hardening model. |
| `newton:mpm:hardening` | float | `0` | Isotropic hardening coefficient applied to the yield surface. Defines how quickly the yield surface expands and shrinks with the plastic volume. A value of zero disables the hardening model. |
| `newton:mpm:hardeningRate` | float | `1` | Plastic-volume update rate under compression. |
| `newton:mpm:softeningRate` | float | `1` | Plastic-volume update rate under expansion. |
| `newton:mpm:dilatancy` | float | `0` | Dilatancy coefficient coupling shear flow to volume change. |

### MPM Material Presets

In our examples, we provided the following preset values to represent sand, snow, and jelly.

| Material Parameters | Youngs Modulus | Poisson Ratio | Internal Friction | Yield Pressure | Tensile Yield Ratio | Hardening | Dilatancy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sand | 1.0e15 | 0.3 | 0.68 | 1.0e12 | 0.0 | 0.0 | 0.0 |
| Snow | 1.4e6 | 0.3 | 0.5 | 1.4e6 | 0.2 | 10.0 | 1.0 |
| Jelly | 5.0e4 | 0.45 | 0.5 | 1.0e15 | 1.0 | 0.0 | 1.0 |

## Limitations

### Static colliders only

MPM does not support moving colliders. Every collider in an MPM scene must be static: its pose must not change during the simulation. MPM samples the collider geometry at initialization and does not re-sample it as the scene evolves, so a moving collider does not push the particles and can let them pass through it.

MPM enforces this by rejecting scenes that contain rigid bodies or articulations, with the error *“MPM supports static colliders only; remove rigid bodies and articulations from this scene”*. Kinematic and animated colliders are rigid bodies, so MPM rejects them the same way. Static colliders are imported as fixed shape geometry with no body.

To simulate an object interacting with MPM particles, keep the object static and let the particles flow around it. Use a rigid-body solver when you need moving colliders, and see [One solver per scene](Physics.md) for the solver selection rules.

MPM also does not support resuming a simulation. Particles and material history reset when you stop the timeline, so restart the simulation from the beginning.

## Additional Resources

- [Newton Physics Backend](Physics.md)
- [Newton USD Schemas](https://github.com/newton-physics/newton-usd-schemas)

---

<!-- page: physics/physics_resources | Omniverse™ Physics and PhysX SDK Limitations -->

# Omniverse™ Physics and PhysX SDK Limitations

Tool Reference

This section provides a table of known limitations with the PhysX engine and workarounds.

| Feature | Description of Limitation | Recommended Workaround | IsaacSim GPU RL Perf Impact | Perf Impact Reason |
| --- | --- | --- | --- | --- |
| Custom Geometry GPU pipeline contact reports | Custom geometry contact data is not made available via the tensor API GPU contact information getters. | Use GPU native collision approximation like convex hull, SDF tri-mesh, base geoms like sphere/box/capsule. Disable custom geometry cylinders and cones in physics stage settings. | Yes | Contacts are generated by CPU custom geometry callbacks |
| Custom Geometry collision against GPU Features | Custom geometry does not collide with GPU features (particles and deformable bodies), and may have poor collision quality against SDF tri-mesh colliders. | Use GPU native collision approximation like convex hull, SDF tri-mesh, base geoms like sphere/box/capsule. Disable custom geometry cylinders and cones in physics stage settings. | Yes | Contacts are generated by CPU custom geometry callbacks |
| Particles and deformable body contact reports | Particles and deformable body do not support contact reports | NA | No |  |
| Simulation-resume determinacy | Replaying a simulation from an in-contact simulation state saved out in the middle of a simulation run can be nondeterministic. The PhysX SDK is using internal contact state that can persist over multiple simulation steps and that cannot currently be serialized and recovered from USD data. | Restart simulations from the beginning to achieve determinism. | No | NA |
| Conveyor Belts / Kinematics with nonzero velocity | - Deformable bodies and particles do not support conveyor belts and will not contact/fall through. - Collision behavior between conveyor belts and SDF tri-mesh dynamics is inadequate | Do not use the conveyor belt feature with particles, deformable bodies, or SDF tri-mesh collision geometry. Use rigid bodies with non-SDF collision geometry instead. | Yes | The conveyor belt feature will trigger a CPU code path, so it is best to avoid for maximum GPU pipeline performance. |
| Isosurface | Isosurface may be leaking memory | Do not use isosurface feature if memory leaks are an issue. It is a render-only feature and does not affect underlying fluid simulation. | Yes | Memory leak will lead to out of memory (OOM) |
| Deformable Bodies and Particles static friction | Static friction is not supported. | NA | No |  |
| Deformable Bodies and Particle Friction Combine Mode | Friction combine mode is not supported. Any interaction is using the dynamic friction set on the particle/deformable actor. | NA | No |  |
| Particles simulation | Particles can roll off flat collision surfaces that are perpendicular to gravity due to solver ghost forces. | NA | No |  |
| Articulation Tendons | The simulation fidelity and behavior can be inadequate. Articulation joint incoming force reported will be excessively high when using nonzero TGS velocity iterations. | Fixed tendons: Use the [Mimic Joint feature](https://docs.omniverse.nvidia.com/kit/docs/omni_usd_schema_physics/latest/physxschema/class_physx_schema_physx_mimic_joint_a_p_i.html). Spatial tendons: Apply external forces to the links to mimic the spatial tendons. Force sensing: Use TGS with zero velocity iterations. | No |  |
| GPU Convex Hull Vertex/Face Limit | For performance/memory footprint, the SDK limits GPU-compatible convex hulls to 64 vertices and faces. This can lead to poor approximation quality to the asset collider tri-mesh. | Use convex decomposition or SDF tri-meshes to capture details better. Be aware that a convex decomposition with the same set of vertices as a single convex hull may not produce the exact same behavior because contact detection runs on each convex independently. | Yes | Switching to convex decomposition or SDF will have a simulation perf impact due to higher computational cost. |
| Spherical Articulation Joints on links with nonidentity center-of-mass transform (cmasslocalpose) | Joint limits and drives for spherical articulation joints may not respond correctly in certain joint state ranges if the articulation joint is setup on a link with nonidentity mass frame setup (cmasslocalpose) | If possible, transform asset such that prim and mass frame coincide such that an identity transform can be used for the mass frame. | No |  |
| TGS Velocity Iterations | - With the current release (2023.1), the PhysX SDK no longer silently converts velocity iterations exceeding four to position iterations. Omniverse Physics will issue a corresponding warning to the log. This changing of iteration counts can affect physics behavior. | - manually converting the velocity iterations >4 to position iterations in assets to recover the behavior before the fix - try setting zero or very few velocity iterations - try the PGS solver | No |  |
| D6 Joint Drive | D6 Joint Drive does not behave exactly as expected when the TGS solver is employed. | If there are drive behavior issues then use PGS instead. | No |  |
| D6 Joint Drive | D6 Joint Drive does not work well with a combination of TGS and velocity iterations. | When TGS is employed it is recommended to focus computational effort on position iterations and to have zero velocity iterations. | No |  |
| Articulation Link Force Sensors | The force sensors are deprecated and will be removed in a future version. They reported incorrect/implausible values for many use cases. | Use contact force reports or link incoming joint force instead. | No |  |
| Articulation Joint Solver Forces | The joint solver force reporting is deprecated and will be removed in a future version. The reported forces were incorrect/implausible. | Use link incoming joint force reporting instead. | No |  |
| Particle Cloth | Particle cloth will be deprecated when replaced with surface deformable bodies when they are ready. We don’t have an ETA for this yet. | Do not use particle cloth. | No |  |
| Articulation Loop-closing using D6 Joints | We have seen issues with loop-closures using D6 Joints where the simulation goes unstable, mainly using GPU simulation. | Try increasing simulation time steps per second on the scene (i.e. decrease the simulation time step), try increasing articulation solver iterations, and try PGS and TGS solvers. | No |  |
| Articulation joint friction | There are reports of differing effective joint friction between PGS and TGS solver. The friction model may not be suitable for all applications,see details in the [API documentation](https://nvidia-omniverse.github.io/PhysX/physx/5.3.0/_api_build/class_px_articulation_joint_reduced_coordinate.html#_CPPv4N36PxArticulationJointReducedCoordinate22setFrictionCoefficientEK6PxReal). | A more common velocity-proportional dynamic friction model can be implemented using a joint drive with zero target velocity and a suitable damping parameter. | No |  |

---

<!-- page: physics/joint_inspector | Physics Inspector -->

# Physics Inspector

Tool Reference

Detailed documentation regarding the Physics Inspector can be found [here](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/ux/source/omni.physx.supportui/docs/dev_guide/authoring_tools.html#physics-inspector).

Note that the path to enable the Physics Inspector and the Physics Authoring Tool bar described on the page linked above is slightly different than in Isaac Sim. In Isaac Sim, the paths are below:

1. Physics Authoring Toolbar: Tools > Physics Toolbar
2. Physics Inspector: Tools > Physics > Physics Inspector

**Warning**

Since the Physics Inspector partially initializes `omni.physx`, it is expected for general simulations to not behave properly. Such behaviour can be reversed by simply closing the Physics Inspector window/panel.

---

<!-- page: physics/physics_static_collision | Physics Static Collision Extension -->

# Physics Static Collision Extension

Tool Reference

The [Physics Static Collision Extension](Physics.md) Extension is used to visualize collision meshes. Use this Utility extension to add static collision APIs to an entire [Stage](Glossary.md). The extension can also be used to remove all physics related APIs for testing purposes.

This extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.utils.physics`.

To access this Extension, go to the top menu bar and click **Tools** > **Physics API Editor**.

**Note**

Dynamic objects are currently not supported.

## User Interface

The User Interface provides options to add or clear static collision on selected static objects.

### Configuration Options

- **Apply to children**: Recursively create collision on all selected children; otherwise, create collision for just the selected object.
- **Visible only**: Ensure the prim is visible before creating collision. (Ignores hidden prims)
- **Collision Type**: Type of collision approximation to use
- **Apply Static**: Applies collision to the current selection.
- **Remove Collision API**: Clears the collision from the current selection.
- **Remove All Physics APIs**: Remove all Physics-related APIs (including collision) from the current selection.

### Enable Visualization

To visualize collision in any viewport:

1. **Select**: the eye icon.
2. **Select**: Show by type.
3. **Select**: Physics Mesh.
4. **Check**: All.

**Note**

Enable visualization **after** collision APIs have been applied or removed. Otherwise there will be a loss in performance while the extension traverses the desired subtree.

---

<!-- page: physics/ext_isaacsim_inspect_physics | Simulation Data Visualizer -->

# Simulation Data Visualizer

Tool Reference

The [Simulation Data Visualizer](Physics.md) is used to visualize information for the selected prim. You can use this tool to better understand the behaviors of physics-enabled geometry during simulation.

If a non-physics prim is selected, position changes over the course of simulation are tracked. However, when a physics element is selected, it shows more physics properties, including position and velocities (linear, angular).

## Conventions

The simulation data visualizer provides the following information:

- **Position**: in [Stage](Glossary.md) *units [X, Y, Z]*
- **Rotation**: in *degrees [X, Y, Z]*
- **Linear Velocity**: in [Stage](Glossary.md) *units/s*
- **Angular Velocity**: in *degrees/s*
- **Linear Acceleration**: in [Stage](Glossary.md) *units/s^2*
- **Mass**: in [Stage](Glossary.md) *mass unit*
- **Moment of Inertia**: in [Stage](Glossary.md) *mass unit**[Stage](Glossary.md) *units^2*

For velocities, there’s a fourth plot *M*, which is the magnitude of the vector.

## Inspect Physics Example

To run this utility:

1. Open the Simulation Data Visualizer by going to the **Visibility Menu (eye icon on viewport) > Show by Type > Physics > Simulation Data Visualizer**.
2. Activate **Window** > **Browsers** > **Robotics Examples** which will open the `Robotics Examples` tab.
3. Load some simulation-ready example, such as the Franka pick-and-place example, by clicking **Robotics Examples > Manipulation > Pick and Place**.
4. Press the **Load Robot** button.
5. Select the **/World/Franka/panda_hand** prim from the [Stage](Glossary.md).
6. Press the **START** button to begin simulating.

After simulation starts, the physics state of the selected rigid body updates in the **Inspect Physics** window.
