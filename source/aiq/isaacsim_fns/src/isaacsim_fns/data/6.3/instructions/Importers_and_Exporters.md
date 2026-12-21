# Importers and Exporters

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Importers and Exporters
- URDF Importer Extension
- USD to URDF Exporter Extension
- MJCF Importer Extension
- ShapeNet Importer
- Formats
- Importer and Exporter Tutorials Series
- Tutorial: Import URDF
- Tutorial: Export URDF
- Tutorial: Import MJCF
- Tutorial: ShapeNet Importer

<!-- page: importer_exporter/importers_exporters | Importers and Exporters -->

# Importers and Exporters

Tool Reference

## URDF

## MJCF

## CAD

## Shapenet (Deprecated)

## Formats

## Tutorials

---

<!-- page: importer_exporter/ext_isaacsim_asset_importer_urdf | URDF Importer Extension -->

# URDF Importer Extension

Tool Reference

**Note**

The `isaacsim.asset.importer.urdf` extension contains its conversion API, `isaacsim.asset.importer.urdf.URDFImporter`.

The [URDF Importer Extension](Importers_and_Exporters.md) is used to import URDF representations of robots. [Unified Robot Description Format (URDF)](http://wiki.ros.org/urdf/XML/model), is an XML format for representing a robot model in ROS.

To Import URDF files, go to the top menu bar and click **File > Import**.

This extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.asset.importer.urdf`.

Import results are logged in the **Output Log**, accessible from the bottom of the screen. The **Output Log** will display any errors or warnings that occur during the import process. For more detailed log information, open Isaac Sim’s log file, change the console to Info mode, or start Isaac Sim with the parameter `--verbose` to display results in the terminal output.

**Note**

The Imported model follows the [Isaac Sim Asset Structure](Asset_Structure.md) convention, and the meshes are already instantiable to optimize performance.

## Conventions

**Note**

To comply with USD prim name conventions, special characters in link, joint, mesh names, and all other reference asset filenames are not supported and will be replaced with an underscore. In the event that the name starts with an underscore due to the replacement, an *a* is pre-pended. It is recommended to make these name changes in the URDF directly.

Refer to the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of NVIDIA Isaac Sim conventions.

## Import Options

****USD Output**: Specifies where the generated USD file will be saved. By default, this is set to “Same as Imported Model(Default)”,**

which saves the USD file in the same directory as the source URDF file. Users can click the folder icon to select a different output location.

**ROS Package List**: Add ROS package name/path mappings to resolve *package://* URLs in the URDF file. Click “Add Row” to add multiple package mappings.

****Colliders**:**

- **Collision From Visuals**: When enabled, collision geometry is generated from the visual meshes in the URDF file. This is useful when the URDF file doesn’t have explicit collision geometry defined. When this option is checked, the Collision Type dropdown becomes visible.

- ****Collision Type**: Select between:**

  - **Convex Hull**: Creates a convex hull around the visual mesh.
  - **Convex Decomposition**: Decomposes the visual mesh into multiple convex pieces for more accurate collision detection.
  - **Bounding Sphere**: Uses a simple bounding sphere approximation.
  - **Bounding Cube**: Uses a simple bounding box approximation.

- **Allow Self-Collision**: When enabled, allows the robot model to collide with itself. This can be useful for certain simulation scenarios but may cause instability if collision meshes between links are self-intersecting.

****Options**:**

- **Robot Type**: Sets the `isaac:robotType` attribute on the imported robot’s schema. Choose from: Default, End Effector, Manipulator, Humanoid, Wheeled, Holonomic, Quadruped, Mobile Manipulators, or Aerial.

- **Base Type**: Tri-state control of how the robot’s root link is anchored.

  - **Source** (default): leaves the source URDF authoring untouched.
  - **Fixed**: adds a world-to-root fixed joint and relocates `ArticulationRootAPI` to the correct ancestor prim.
  - **Mobile**: removes any existing world-to-root fixed joint so the robot is free to translate and rotate.

  Maps directly onto the `fix_base: bool | None` field on `URDFImporterConfig` (`None` / `True` / `False`).

- **Add Reference to Stage**: References the imported USD into the current stage instead of opening it. Disabled by default.

- **Merge Mesh**: When enabled, merges meshes where possible to optimize the model. This can reduce the number of prims in the resulting USD file and improve performance.

- **Decimate Meshes**: When enabled, simplifies visual meshes after optional mesh merging while leaving collision and proxy meshes unchanged.

- **Max Mean Error (mm)**: Sets the maximum mean geometric error for mesh decimation from `0.01` through `10.0` millimeters.

- **Debug Mode**: When enabled, activates debug mode to preserve the intermediate files and asset transformer reports

## Importing URDF from a ROS 2 Node

To import from a live ROS 2 node, launch Isaac Sim from a terminal where you have sourced the ROS 2 workspace that provides the robot. The sourced workspace must include the node that publishes `robot_description` and every robot description or mesh package referenced by `package://` URLs.

The bundled ROS 2 libraries that the Isaac Sim launchers configure are enough for the ROS 2 Bridge runtime, but they do not provide robot-specific packages or `package://` resource paths. If the robot comes from a custom package, source that package workspace before launching Isaac Sim.

Install and enable the extension `isaacsim.ros2.urdf` to enable this feature. This will open a standalone URDF importer UI that allows to define a ROS 2 Node containing a robot description.

To select the appropriate node, type in the name of the node in the `Node` text box. If changes were made to the import settings, or to the published node hit Refresh. If the node name is in

**Note**

This feature is only available when the ROS 2 bridge is enabled.

For more on how to use the ROS 2 URDF Importer, refer to the [Import from ROS 2 Node](Importers_and_Exporters.md) Tutorial.

**Note**

If no output folder is selected, the USD is written to a system temp directory alongside the intermediate URDF file. A warning is logged with the output path. Set the **USD Output** folder in the import window to control where the USD is saved.

## Robot Properties

There might be many properties you want to tune on your robot. These properties can be spread across many different schemas and APIs.

The general steps of getting and setting a parameter are:

1. Find which API is the parameter under. Most common ones can be found in the [OpenUSD Python API reference](https://docs.omniverse.nvidia.com/kit/docs/pxr-usd-api/latest/pxr.html).
2. Get the prim handle that the API is applied to. For example, articulation and drive APIs are applied to joints, and MassAPIs are applied to the rigid bodies.
3. Get the handle to the API. From there on, you can Get or Set the attributes associated with that API.

For example, if you want to set the wheel’s drive velocity and the actuators’ stiffness, find the DriveAPI:

```python
# -- Test setup --
import omni.usd
from pxr import UsdGeom, UsdPhysics

stage = omni.usd.get_context().get_stage()
UsdGeom.Xform.Define(stage, "/dd100")
UsdGeom.Xform.Define(stage, "/dd100/Physics")
UsdGeom.Xform.Define(stage, "/dd100/Physics/front_left_wheel_joint")
UsdGeom.Xform.Define(stage, "/dd100/Physics/front_right_wheel_joint")
left_joint = UsdPhysics.RevoluteJoint.Define(stage, "/dd100/Physics/front_left_wheel_joint")
right_joint = UsdPhysics.RevoluteJoint.Define(stage, "/dd100/Physics/front_right_wheel_joint")
UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath("/dd100/Physics/front_left_wheel_joint"), "angular")
UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath("/dd100/Physics/front_right_wheel_joint"), "angular")
# -- End test setup --
# get handle to the Drive API for both wheels
left_wheel_drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath("/dd100/Physics/front_left_wheel_joint"), "angular")
right_wheel_drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath("/dd100/Physics/front_right_wheel_joint"), "angular")

# Set the velocity drive target in degrees/second
left_wheel_drive.GetTargetVelocityAttr().Set(150)
right_wheel_drive.GetTargetVelocityAttr().Set(150)

# Set the drive damping, which controls the strength of the velocity drive
left_wheel_drive.GetDampingAttr().Set(15000)
right_wheel_drive.GetDampingAttr().Set(15000)

# Set the drive stiffness, which controls the strength of the position drive
# In this case because we want to do velocity control this should be set to zero
left_wheel_drive.GetStiffnessAttr().Set(0)
right_wheel_drive.GetStiffnessAttr().Set(0)
```

Alternatively you can use the [Omniverse Commands Tool Extension](Debugging_Profiling.md) to change a value in the UI and get the associated Omniverse command that changes the property.

**Note**

- The drive stiffness parameter should be set when using position control on a joint drive.
- The drive damping parameter should be set when using velocity control on a joint drive.
- A combination of setting stiffness and damping on a drive will result in both targets being applied, this can be useful in position control to reduce vibrations.

**Note**

See the [Gain Tuner Extension](Robot_Setup.md) tutorial to tune the gains for your robot.

## Multi-Physics Engine Support

The URDF importer authors standard USD Physics data and shared Newton joint properties for multi-physics engine support. PhysX, Newton, and MuJoCo consume these shared properties where applicable.

The conversion is done automatically when the URDF importer is used. You can use the [Gain Tuner Extension](Robot_Setup.md) tutorial to tune the gains for your robot with the multi-physics engine.

| URDF source | Authored USD attribute | MuJoCo representation | Notes |
| --- | --- | --- | --- |
| `<limit effort>` | `PhysicsDriveAPI:<axis>` `drive:<axis>:physics:maxForce` | `mjc:forceRange:max` and `mjc:forceRange:min` | The minimum MuJoCo force is the negative of the maximum force. |
| `<limit velocity>` | `NewtonJointAPI` `newton:velocityLimit` | Shared `newton:velocityLimit` | Revolute and continuous limits are converted from radians per second to degrees per second. The legacy `urdf:limit:velocity` custom attribute is read only when no Newton value is authored. |
| `<dynamics damping>` | `NewtonJointAPI` `newton:damping` | Shared `newton:damping` | This is passive joint damping. It is separate from `PhysicsDriveAPI` damping, which is an actuator gain. |
| `<dynamics friction>` | `NewtonJointAPI` `newton:friction` | Shared `newton:friction` | New imports do not author the deprecated `PhysxJointAPI.jointFriction` or `mjc:frictionloss` aliases. |
| Importer drive stiffness and damping | `PhysicsDriveAPI:<axis>` `drive:<axis>:physics:stiffness` and `drive:<axis>:physics:damping` | `mjc:gainPrm`, `mjc:biasPrm`, `mjc:gainType`, and `mjc:biasType` | Position control maps stiffness and damping to fixed-gain, affine-bias MuJoCo actuator parameters. Velocity control uses zero stiffness and maps damping to the velocity gain. |
| Importer drive effort limit | `PhysicsDriveAPI:<axis>` `drive:<axis>:physics:maxForce` | `mjc:forceRange:max` and `mjc:forceRange:min` | Drive configuration can override the effort-derived value. |
| Existing armature metadata | `NewtonJointAPI` `newton:armature` | Shared `newton:armature` | URDF has no native armature field. Existing Newton armature metadata is preserved. New imports do not author the deprecated `PhysxJointAPI.armature` or `mjc:armature` aliases. |
| Legacy calibration reference or importer drive target | `PhysicsDriveAPI:<axis>` `drive:<axis>:physics:targetPosition` | `mjc:ref` | `mjc:ref` is a joint reference position, not a general drive target. Preserve this mapping only for compatible round-trip data. |

`PhysxJointAPI` is not authored on ordinary imported joints. `PhysxJointAxisAPI` is reserved for supported per-axis PhysX tuning, such as rotational axes on generated PhysX D6 joints; it is not a replacement schema applied to every URDF joint.

**Important**

USD Physics uses PD controller for position control and P controller for velocity control, which is different from MJCF’s general controller formulation F = gain * control + bias, so only fixed gain type and affine bias type are supported. For mujoco backend, you can alter the gain and bias type and parameters to have other controller formulations.

**Note**

**Mimic joints:**

The URDF importer supports conversion of mimic (dependent) joints, allowing one joint’s motion to follow another with scaling and offset. URDF `<mimic>` tags use `joint`, `multiplier`, and `offset` to express the relationship `follower = offset + multiplier * leader`.

When importing, the mimic attributes are written through `NewtonMimicAPI` on the follower joint:

- `newton:mimicJoint` is a relationship targeting the leader joint.
- `newton:mimicCoef1` stores the multiplier (scale).
- `newton:mimicCoef0` stores the offset.

The runtime consumes `NewtonMimicAPI` directly, so no equivalent `PhysxMimicJointAPI` is authored.

See source code for precise logic and usage.

## Articulation Root API

The URDF importer applies the standard `UsdPhysics.ArticulationRootAPI` and the `NewtonArticulationRootAPI` on the root link of the URDF file. Self-collision behavior is authored via `newton:selfCollisionEnabled` and consumed by the runtime directly; the PhysX-specific `PhysxArticulationAPI` is no longer authored.

## Custom Isaac Sim URDF Attributes and Tags

Custom URDF attributes are parsed as scopes in the USD Exchange USD file, however most of the attributes are not supported in Isaac Sim and disgarded by the URDF Importer in post processing for cleaniness of the stage.

## References

Refer to the [Asset Structure](Asset_Structure.md) for more information about the asset structure.

## Examples

For usage examples, refer to the [Tutorial: Import URDF](Importers_and_Exporters.md) .

---

<!-- page: importer_exporter/ext_omni_exporter_urdf | USD to URDF Exporter Extension -->

# USD to URDF Exporter Extension

Tool Reference

## Overview

The USD to URDF Exporter is a tool to convert a USD stage or file to a [URDF](http://wiki.ros.org/urdf/XML/model) file. A user just needs to open a stage with the desired USD they want to export, and provide the path to directory where the new URDF file will be saved, or the path to the new URDF file directly.

To enable this extension, open the **Extension Manager** window by navigating to **Window** > **Extensions**, and enable `isaacsim.asset.exporter.urdf`.

Once enabled, the USD to Exporter is accessed by going to the top Menu Bar and clicking **File** > **Export to URDF**. Mesh files are saved by default to a *meshes* directory, which is placed in the same directory as the new URDF file. Additional options are available that allow customization of some parts of the conversion.

## Parameters

### URDF version compatibility

Leave this option disabled to export URDF 1.2. URDF 1.2 is recommended because it preserves native capsules and acceleration, deceleration, and jerk limits. It also represents unavailable effort and velocity limits as unbounded instead of inventing physical constraints.

Enable **Make URDF 1.0 Compatible** only when the destination parser supports URDF 1.0 but rejects URDF 1.2. Compatibility mode makes these changes:

- Writes `version="1.0"` on the `robot` element.
- Replaces each capsule with a cylinder that has the same radius and total end-to-end length. The cylinder preserves the capsule bounds, but its flat ends do not preserve the capsule shape exactly. The exporter logs a warning for each approximation.
- Omits acceleration, deceleration, and jerk limits because URDF 1.0 does not support them. The exporter logs a warning when it omits these limits.
- Writes `100000` when effort or velocity is unavailable or non-finite. Treat these values as parser-compatibility placeholders, not validated robot limits. Review them before using the URDF for control or safety decisions.

Python callers select the format with `UsdToUrdfConverter(..., urdf_version="1.0")` or `UsdToUrdfConverter(..., urdf_version="1.2")`. The standalone `--urdf-version` flag accepts `1.0` or `1.2` and defaults to `1.2`. Run the exporter from the Isaac Sim installation directory and replace the input and output paths.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.asset.exporter.urdf/urdf_export.py \
    --usd-path /path/to/robot.usd \
    --output-dir /path/to/output \
    --urdf-version 1.0
```

**Windows (Command Prompt)**

```winbatch
python.bat standalone_examples\api\isaacsim.asset.exporter.urdf\urdf_export.py ^
    --usd-path "C:\path\to\robot.usd" ^
    --output-dir "C:\path\to\output" ^
    --urdf-version 1.0
```

**Output File/Directory**

The file path for the new URDF file. The file path conventionally ends with the extension `.urdf`.

Or a directory path where new URDF file will be saved. The new URDF file will have the same name as the USD.

**Mesh Directory Path**

The directory where the meshes will be saved for the URDF (defaults to the same directory as the as where the URDF file is saved).

**Mesh Path Prefix**

A prefix to apply to each *mesh filename*. For example, to set the mesh file paths to valid URI with the file scheme, set the mesh path prefix to `file://`.

**Root Prim Path**

The root prim within the USD stage of the kinematic tree to be exported to URDF. The default is the default prim of the USD file.

**Visualize Collisions**

If set, the collision meshes are included as visual meshes in the resulting URDF.

## Notes

- URDF files do not support kinematic loops. If the USD file has a kinematic loop, the converter will fail. Try manually break the loop first.
- URDF files require a parent link and a child link when defining a joint, they do not allow having a joint with a single link. If there are such joints in the USD file, for example, an unattached end-effector, the converter will likely produce inconsistent joint transforms and fail.

---

<!-- page: importer_exporter/ext_isaacsim_asset_importer_mjcf | MJCF Importer Extension -->

# MJCF Importer Extension

Tool Reference

**Note**

The `isaacsim.asset.importer.mjcf` extension contains its conversion API, `isaacsim.asset.importer.mjcf.MJCFImporter`.

The [MJCF Importer Extension](Importers_and_Exporters.md) Extension is used to import MuJoCo representations of robots. [MuJoCo Modeling XML File (MJCF)](https://mujoco.readthedocs.io/en/latest/modeling.html), is an XML format for representing a robot model in the MuJoCo simulator.

To access this extension, go to the top menu bar and click **File > Import**.

This extension is enabled by default. If it is ever disabled, it can be re-enabled from the [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html) by searching for `isaacsim.asset.importer.mjcf`.

## Conventions

**Note**

Special characters in link or joint names are not supported and are replaced with an underscore. In the event that the name starts with an underscore due to the replacement, an *a* is pre-pended. It is recommended to make these name changes in the MJCF directly.

Refer to the [Isaac Sim Conventions](Isaac_Sim_Conventions.md) documentation for a complete list of NVIDIA Isaac Sim conventions.

### User Interface

## Import Options

****USD Output**: Specifies where the generated USD file will be saved. By default, this is set to “Same as Imported Model(Default)”,**

which saves the USD file in the same directory as the source MJCF file. Users can click the folder icon to select a different output location.

****Colliders**:**

- **Collision From Visuals**: When enabled, collision geometry is generated from the visual meshes in the MJCF file. This is useful when the MJCF file doesn’t have explicit collision geometry defined. When this option is checked, the Collision Type dropdown becomes visible.

- ****Collision Type**: Select between:**

  - **Convex Hull**: Creates a convex hull around the visual mesh.
  - **Convex Decomposition**: Decomposes the visual mesh into multiple convex pieces for more accurate collision detection.
  - **Bounding Sphere**: Uses a simple bounding sphere approximation.
  - **Bounding Cube**: Uses a simple bounding box approximation.

- **Allow Self-Collision**: When enabled, allows the robot model to collide with itself. This can be useful for certain simulation scenarios but may cause instability if collision meshes between links are self-intersecting.

****Options**:**

- **Robot Type**: Sets the `isaac:robotType` attribute on the imported robot’s schema. Choose from: Default, End Effector, Manipulator, Humanoid, Wheeled, Holonomic, Quadruped, Mobile Manipulators, or Aerial.

- **Base Type**: Tri-state control of how the robot’s root link is anchored.

  - **Source** (default): leaves the source MJCF authoring untouched.
  - **Fixed**: adds a world-to-root fixed joint and relocates `ArticulationRootAPI` to the correct ancestor prim.
  - **Mobile**: removes any existing world-to-root fixed joint so the robot is free to translate and rotate.

  Maps directly onto the `fix_base: bool | None` field on `MJCFImporterConfig` (`None` / `True` / `False`).

- **Add Reference to Stage**: References the imported USD into the current stage instead of opening it. Disabled by default.

- **Import Scene**: When enabled, imports the MJCF simulation settings along with the model.

- **Merge Mesh**: When enabled, merges meshes where possible to optimize the model. This can reduce the number of prims in the resulting USD file and improve performance.

- **Decimate Meshes**: When enabled, simplifies visual meshes after optional mesh merging while leaving collision and proxy meshes unchanged.

- **Max Mean Error (mm)**: Sets the maximum mean geometric error for mesh decimation from `0.01` through `10.0` millimeters.

- **Debug Mode**: When enabled, activates debug mode to preserve the intermediate files and asset transformer reports

### Robot Properties

There might be many properties you want to tune on your robot. These properties can be spread across many different Schemas and APIs.

The general steps of getting and setting a parameter are:

1. Find which API the parameter is under. Most common ones can be found in the [Pixar USD API](https://docs.omniverse.nvidia.com/kit/docs/pxr-usd-api/latest/index.html).
2. Get the prim handle that the API is applied to. For example, Articulation and Drive APIs are applied to joints, and MassAPIs are applied to the rigid bodies.
3. Get the handle to the API. From there on, you can Get or Set the attributes associated with that API.

For example, if you want to set the wheel’s drive velocity and the actuators’ stiffness, you must find the DriveAPI:

```python
# get handle to the Drive API for both wheels
left_wheel_drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath("/dd100/Physics/front_left_wheel_joint"), "angular")
right_wheel_drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath("/dd100/Physics/front_right_wheel_joint"), "angular")

# Set the velocity drive target in degrees/second
left_wheel_drive.GetTargetVelocityAttr().Set(150)
right_wheel_drive.GetTargetVelocityAttr().Set(150)

# Set the drive damping, which controls the strength of the velocity drive
left_wheel_drive.GetDampingAttr().Set(15000)
right_wheel_drive.GetDampingAttr().Set(15000)

# Set the drive stiffness, which controls the strength of the position drive
# In this case because we want to do velocity control this should be set to zero
left_wheel_drive.GetStiffnessAttr().Set(0)
right_wheel_drive.GetStiffnessAttr().Set(0)
```

Alternatively you can use the [Omniverse Commands Tool Extension](Debugging_Profiling.md) to change a value in the UI and get the associated Omniverse command that changes the property.

**Note**

- The drive stiffness parameter should be set when using position control on a joint drive.
- The drive damping parameter should be set when using velocity control on a joint drive.
- A combination of setting stiffness and damping on a drive will result in both targets being applied, this can be useful in position control to reduce vibrations.

**Note**

See the [Gain Tuner Extension](Robot_Setup.md) tutorial to tune the gains for your robot.

### Multi-Physics Engine Support

The MJCF importer preserves shared Newton joint properties and converts MuJoCo actuator data to standard USD Physics drives for multi-physics engine support. Ordinary joints retain their `NewtonJointAPI` authoring. When the PhysX variant combines an over-constrained joint group into a D6 joint, supported rotational tuning is copied to `PhysxJointAxisAPI` instances.

The conversion is done automatically when the MJCF importer is used. You can use the [Gain Tuner Extension](Robot_Setup.md) tutorial to tune the gains for your robot with the multi-physics engine.

| MJCF source | Authored or preserved USD attribute | PhysX D6 representation | Notes |
| --- | --- | --- | --- |
| Fixed `mjc:gainType` and affine `mjc:biasType` | Select how `mjc:gainPrm` and `mjc:biasPrm` map to `PhysicsDriveAPI` | The generated D6 uses the matching per-axis `PhysicsDriveAPI`. | Other MuJoCo gain and bias models are preserved for MuJoCo but are not converted to a USD Physics drive. |
| Position actuator `mjc:gainPrm = [kp, 0, ...]` and `mjc:biasPrm = [0, -kp, -kd, ...]` | `PhysicsDriveAPI:<axis>` `drive:<axis>:physics:stiffness` and `drive:<axis>:physics:damping` | Matching per-axis drive stiffness and damping. | The importer sets stiffness to `kp` and damping to `kd`. |
| Velocity actuator `mjc:gainPrm = [kd, 0, ...]` and `mjc:biasPrm = [0, 0, -kd, ...]` | `PhysicsDriveAPI:<axis>` with zero stiffness and damping set to `kd` | Matching per-axis drive with zero stiffness and damping set to `kd`. | Unsupported parameter layouts remain available to MuJoCo but do not produce a USD Physics drive. |
| mjc:forceRange:max | `PhysicsDriveAPI:<axis>` `drive:<axis>:physics:maxForce` | Matching per-axis drive `maxForce`. | USD Physics uses a symmetric maximum force. The importer warns when the magnitude of `mjc:forceRange:min` differs from `mjc:forceRange:max`. |
| newton:friction | `NewtonJointAPI` `newton:friction` | `physxJointAxis:<axis>:staticFrictionEffort` and `physxJointAxis:<axis>:dynamicFrictionEffort` | Preserved unchanged on ordinary joints. Current imports do not author the deprecated `mjc:frictionloss` or `PhysxJointAPI.jointFriction` aliases. |
| newton:armature | `NewtonJointAPI` `newton:armature` | `physxJointAxis:<axis>:armature` | Preserved unchanged on ordinary joints. Current imports do not author the deprecated `mjc:armature` or `PhysxJointAPI.armature` aliases. |
| newton:damping | `NewtonJointAPI` `newton:damping` | `physxJointAxis:<axis>:viscousFrictionCoefficient` | Passive joint damping is separate from actuator damping authored through `PhysicsDriveAPI`. |
| Existing newton:velocityLimit | `NewtonJointAPI` `newton:velocityLimit` | `physxJointAxis:<axis>:maxJointVelocity` | Existing canonical velocity-limit metadata is preserved. |
| mjc:ref | `PhysicsDriveAPI:<axis>` `drive:<axis>:physics:targetPosition` | Matching per-axis drive target. | `mjc:ref` is a joint reference position, so this mapping is only equivalent for compatible actuator data. |

`PhysxJointAxisAPI` tuning is supported on the `rotX`, `rotY`, and `rotZ` axes of generated PhysX D6 joints. OVPhysX does not consume these properties on translational D6 axes; the importer logs a warning when such tuning cannot be represented.

**Warning**

USD Physics uses PD controller for position control and P controller for velocity control, which is different from MJCF’s general controller formulation F = gain * control + bias, so only fixed gain type and affine bias type are supported. If the gain type or bias type is not “fixed” or “affine”, the physics drive stiffness and damping will not be created, please check the MJCF actuator attributes and adjust the gain type and bias type accordingly.

**Note**

**Mimic joints:**

The MJCF importer supports conversion of mimic (dependent) joints, allowing one joint’s motion to follow another with scaling and offset. In MuJoCo/MJCF, mimic relationships use `mimicJoint` plus `mimicCoef` to model a higher-order relationship between the follower and leader joint. The importer captures the first-order term (offset and scale) so the runtime can enforce `follower = mimicCoef0 + mimicCoef1 * leader`.

When importing, the mimic attributes are written through `NewtonMimicAPI` on the follower joint:

- `newton:mimicJoint` is a relationship targeting the leader joint.
- `newton:mimicCoef1` stores the scale factor.
- `newton:mimicCoef0` stores the offset.

The runtime consumes `NewtonMimicAPI` directly, so no equivalent `PhysxMimicJointAPI` is authored.

See source code for precise logic and usage.

### Articulation Root API

The MJCF importer applies the standard `UsdPhysics.ArticulationRootAPI` and the `NewtonArticulationRootAPI` on the root link of the MJCF file. Self-collision behavior is authored via `newton:selfCollisionEnabled` and consumed by the runtime directly; the PhysX-specific `PhysxArticulationAPI` is no longer authored.

### Known Issues

#### Multi-DOF Joints Between the Same Body Pair

In USD, a joint is a kinematic constraint between two rigid bodies and locks every degree of freedom except the joint’s own axis. A revolute joint, for example, has one DOF and removes the other five.

MuJoCo treats a joint as a single degree of freedom and lets you stack several single-axis joints between the same body pair to express a multi-DOF connection. An `x`-axis revolute joint and a `y`-axis revolute joint between the same parent and child body together form a 2-DOF rotational joint. PhysX rejects this layout because it produces multiple constraints between the same body pair (a “closed articulation”).

When `run_multi_physics_conversion` is enabled (the default), the MJCF importer fixes this automatically in the PhysX variant after the asset transformer runs. The post-processing pass walks every joint in `payloads/Physics/physx.usda`, groups them by their `(body0, body1)` targets, retypes the first joint in each over-constrained group to a `PhysicsJoint` (D6) with per-axis `LimitAPI`/`DriveAPI` instances, deactivates the remaining joints via `active = false`, and redirects any `NewtonMimicAPI.newton:mimicJoint` reference at the new D6 host. All edits are confined to the PhysX overlay layer; the base `physics.usda` is untouched, so the MuJoCo/Newton variants still see the original per-DOF joints. As a result, a control policy trained against one variant cannot be transferred directly to the other.

Two MJCF authoring patterns produce a result the D6 cannot represent exactly:

- **Off-axis joints** that share the same nominal `physics:axis` token. The MJCF→USD converter normalizes any vec3 axis to one of `"X"`/`"Y"`/`"Z"` and bakes the actual direction into `localRot0`/`localRot1`. If two joints in the same group end up with the same token, only the first one is folded into the D6; the second is deactivated and its DOF is dropped. A warning is logged for the dropped joint.
- **No recognizable ``physics:axis``**. The joint cannot be assigned a D6 axis and is treated the same as the duplicate-axis case (deactivated, DOF dropped).

If you want to retain every DOF and you can edit the MJCF, the manual workaround is to insert a zero-mass dummy link between the parent and child and split the multi-DOF joint into one single-DOF joint per intermediate edge.

### References

Refer to the [Asset Structure](Asset_Structure.md) for more information about the asset structure.

### Tutorial

Review [Tutorial: Import MJCF](Importers_and_Exporters.md).

---

<!-- page: importer_exporter/ext_omni_isaac_shapenet | ShapeNet Importer -->

# ShapeNet Importer

Tool Reference

**Warning**

[DEPRECATED]: omni.isaac.shapenet is deprecated. You can import ShapeNet models as you would any other OBJ file.

The [ShapeNet Importer](Importers_and_Exporters.md) Extension allowed import and conversion of 3D models from the [ShapeNet V2 database](https://shapenet.org/) into Omniverse as [USD](Glossary.md) files.

---

<!-- page: importer_exporter/formats | Formats -->

# Formats

Tool Reference

The standard format used in Omniverse is USD for scenes and MDL for materials. You need to convert your content to be usable in Omniverse, if coming from external applications. Omniverse offers several ways to manage such content.

## Asset Converter

Apps in Omniverse are loaded with the Asset Converter extension. With it, you can convert models into USD using the [Asset Converter](https://docs.omniverse.nvidia.com/extensions/latest/ext_asset-converter.html) service. Below is a list of formats it can convert to USD.

| Format | Name | Description |
| --- | --- | --- |
| `.fbx` | Autodesk FBX Interchange File | Common 3D model saved in the Autodesk Filmbox format |
| `.obj` | Object File Format | Common 3D Model format |
| `.gltf` | GL Transmission Format File | Common 3D Scene Description |

## Materials

NVIDIA has developed a custom schema in USD to represent material assignments and specify material parameters. In Omniverse, these specialized USD’s get an extension change to `.MDL` signifying that it is represented in NVIDIA’s open-source MDL (Material Definition Language).

---

<!-- page: importer_exporter/importer_exporter_tutorials | Importer and Exporter Tutorials Series -->

# Importer and Exporter Tutorials Series

This series of tutorials walks you through the process of importing and exporting assets in Isaac Sim.

---

<!-- page: importer_exporter/import_urdf | Tutorial: Import URDF -->

# Tutorial: Import URDF

Tutorial

## Learning Objectives

This tutorial shows how to import a URDF and convert it to a USD in NVIDIA Isaac Sim. After this tutorial, you can use URDF files in your pipeline while using NVIDIA Isaac Sim.

*10-15 Minutes Tutorial*

## Getting Started

**Prerequisites**

- Review the [Isaac Sim Basics](Quick_Tutorials.md) prior to beginning this tutorial.
- Check the [URDF Importer Extension](Importers_and_Exporters.md) for more details on the extension.

**Direct Import UI**

To import a UR10 URDF from the *Built in URDF* files that come with the extension:

1. Enable the *isaacsim.asset.importer.urdf* extension in NVIDIA Isaac Sim if it is not automatically loaded by going to **Window > Extensions** and enable *isaacsim.asset.importer.urdf*.

   - **In this example, import the *ur10.urdf* that is included in the URDF importer extension. To find it:**
   
     - Click on the file icon beside *AUTOLOAD* to find the *isaacsim.asset.importer.urdf* extension.
     - Navigate to `/data/urdf/robots/ur10/urdf` and find `ur10.urdf`, and copy this path.

2. Accesses the URDF extension by going to the **File > Import**, and select an URDF file you want to import. In this case, paste the path above to the navigation bar and left-click on **ur10.urdf**.

3. Specify the settings you want to use to import UR10 with:

   - Set USD Ouptut to your desired output location for the USD.
   - Select or enter an address to store the output USD file.
   - Select **Merge Mesh** to merge the meshes under a rigid body into a single mesh.
   - Optionally select **Decimate Meshes** to simplify visual meshes. Set **Max Mean Error (mm)** from `0.01` through `10.0` to control the allowed geometric error.
   - Select **Allow Self-Collision** for the Colliders section and leave everything else as default.

   **Note**

   You must have write access to the output directory used for import, it will default to the same directory as your URDF.

   **Important**

   **Merge Mesh** replaces source mesh prims with merged geometry. **Decimate Meshes** changes authored visual mesh geometry. Collision and proxy meshes are not decimated. When both options are enabled, merging runs before decimation.

4. Click the **Import** button to add the robot to the stage.

5. Visualize the collision meshes, not all the rigid bodies need to have collision properties, and collision meshes are often a simplified mesh compared to the visual ones. Therefore you might want to visualize the collision mesh for inspection.

   - To visualize collision in any viewport:

   - **Select**: the eye icon in the upper left corner of the viewport.
   - **Select**: Show by type.
   - **Select**: Physics.
   - **Select**: Colliders.
   - **Check**: All.

**Note**

See the [Tutorial 11: Tuning Joint Drive Gains](Robot_Setup.md) tutorial to tune the gains for your robot.

- Set the joint drive type to **Velocity** drive for the velocity controlled joints (that is, wheels), and **Position** for the position controlled joints (that is, steering joint).
- Set the **Joint Drive Strength** to the desired level. This will be imported as the joint’s damping parameter. Joint stiffness are always set to zero in velocity drive mode.

**Note**

If you are importing a torque controlled mobile robot such as a quadruped:

- Set the joint drive type to **None** drive for the torque controlled joints (that is, legs), and **Position** or **Velocity** for the position or velocity controlled joints.
- Set the **Joint Drive Strength** to the desired level. For the torque controlled drives, stiffness and damping have no effect and will be imported as zero.

**Python API**

1. Open the **Script Editor**. Go to the top Menu Bar and click **Window > Script Editor**.

2. The window for the **Script Editor** is visible in the workspace.

3. Copy the following code into the **Script Editor** window.

   ```python
   """Test the documented example workflow for importing and configuring URDF."""
   
   import os
   
   import isaacsim.core.experimental.utils.stage as stage_utils
   import omni
   from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
   
   # Get path to extension data:
   ext_manager = omni.kit.app.get_app().get_extension_manager()
   ext_id = ext_manager.get_enabled_extension_id("isaacsim.asset.importer.urdf")
   extension_path = ext_manager.get_extension_path(ext_id)
   # import URDF
   
   importer = URDFImporter(
       URDFImporterConfig(
           urdf_path=os.path.normpath(os.path.join(extension_path, "data", "urdf", "robots", "ur10", "urdf", "ur10.urdf")),
           usd_path=os.path.normpath(os.path.join(extension_path, "data", "urdf", "robots", "ur10", "urdf", "ur10.usd")),
           merge_mesh=True,
           allow_self_collision=True,
       )
   )
   output_path = importer.import_urdf()
   
   print(output_path)
   result, stage = stage_utils.open_stage(output_path)
   ```

To enable visual-mesh decimation through the Python API, set the following fields on `URDFImporterConfig`:

```python
config = URDFImporterConfig(
    urdf_path="/path/to/robot.urdf",
    usd_path="/path/to/output",
    merge_mesh=True,
    decimate_meshes=True,
    mesh_decimation_max_mean_error_mm=1.0,
)
output_path = URDFImporter(config).import_urdf()
```

`mesh_decimation_max_mean_error_mm` accepts values from `0.01` through `10.0` millimeters. Decimation targets visual meshes with `default` or `render` purpose and leaves collision or proxy geometry unchanged.

**Python Standalone Script**

Run the standalone importer from the root of the Isaac Sim installation.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.asset.importer.urdf/urdf_import.py --test
```

**Windows (Command Prompt)**

```winbatch
python.bat standalone_examples\api\isaacsim.asset.importer.urdf\urdf_import.py --test
```

**Args:**

- `--urdf`: Path to a URDF file (.urdf) or a directory containing URDF files to import.
- `--usd-path`: Directory to write converted USD assets.
- `--robot-type`: Robot type for the Isaac robot schema. One of: Default, End Effector, Manipulator, Humanoid, Wheeled, Holonomic, Quadruped, Mobile Manipulators, Aerial (default: Default).
- `--merge-mesh`: Merge meshes after conversion.
- `--decimate-meshes`: Decimate visual meshes after optional mesh merging.
- `--mesh-decimation-max-mean-error-mm`: Maximum allowed mean geometric error for mesh decimation from `0.01` through `10.0` millimeters (default: `1.0`).
- `--merge-fixed-joints`: Merge fixed joints where possible to optimize the model.
- `--debug-mode`: Enable debug mode and keep intermediate outputs.
- `--collision-from-visuals`: Generate collision geometry from visuals.
- `--collision-type`: Collision geometry type (e.g. “Convex Hull”, “Convex Decomposition”, “Bounding Sphere”, “Bounding Cube”).
- `--allow-self-collision`: Allow self-collision for the imported asset.
- `--fix-base` / `--no-fix-base`: Tri-state base-type toggle. Pass `--fix-base` to anchor the robot to the world via a fixed joint. Pass `--no-fix-base` to strip any existing world-to-root fixed joint so the robot is floating-base. Omit the flag entirely to leave the source asset’s base authoring untouched (default).
- `--link-density`: Default density (kg/m^3) for rigid body links with no explicit mass.
- `--joint-drive-type`: Joint drive type applied to all joints (`force` or `acceleration`).
- `--joint-target-type`: Joint target type applied to all joints (`none`, `position`, or `velocity`).
- `--override-joint-stiffness`: Joint stiffness in Nm/rad (revolute) or N/m (prismatic) applied to all joints.
- `--override-joint-damping`: Joint damping in Nm*s/rad (revolute) or N*s/m (prismatic) applied to all joints.
- `--ros-package`: ROS package mapping in format `name:path`. Can be specified multiple times for multiple packages.
- `--run-asset-transformer`: Run asset transformer after conversion (default: True).
- `--run-multi-physics-conversion`: Run multi-physics conversion after conversion (default: True).
- `--test`: Use the built-in `carter.urdf` test asset and write output to a temp directory.

To import your own model with mesh simplification, replace the input and output paths in the command below.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.asset.importer.urdf/urdf_import.py \
    --urdf /path/to/ur10.urdf \
    --usd-path /path/to/output \
    --merge-mesh \
    --decimate-meshes \
    --mesh-decimation-max-mean-error-mm 1.0
```

**Windows (Command Prompt)**

```winbatch
python.bat standalone_examples\api\isaacsim.asset.importer.urdf\urdf_import.py ^
    --urdf "C:\path\to\ur10.urdf" ^
    --usd-path "C:\path\to\output" ^
    --merge-mesh ^
    --decimate-meshes ^
    --mesh-decimation-max-mean-error-mm 1.0
```

**Import from ROS 2 Node**

Importing a URDF through a ROS 2 node is a powerful way to integrate NVIDIA Isaac Sim with your existing ROS 2 workflow. This allows you to import a URDF from a ROS 2 node and use it in NVIDIA Isaac Sim, also indirectly enabling importing XACRO definitions without explicit conversion to URDF.

**Note**

These steps for importing from a running ROS 2 node require Isaac Sim on Linux.

**Prerequisites**

- [ROS 2](Installation.md), installing ros may require root or sudo access.
- A ROS 2 workspace with a robot description (for example [Universal Robots ROS 2 Description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description) ).
- Follow the tutorials on how to [set up a ROS 2 workspace](https://docs.ros.org/en/jazzy/Tutorials/Beginner-Client-Libraries/Creating-A-Workspace/Creating-A-Workspace.html) and include a robot description like the one in this example, along with all its dependencies.

**Steps**

- **Terminal 1**

  - Source ROS 2
  - Launch a transform publisher for the robot description node (for example `ros2 launch ur_description view_ur.launch.py ur_type:=ur10e`).

- **Terminal 2**

  - Source ROS 2
  - Pick the ROS 2 node name for the node just created with `ros2 node list`. For example, `robot_state_publisher`.

- **Terminal 3**

  - Source ROS 2
  - Start Isaac Sim
  - Install and enable the extension `isaacsim.ros2.urdf`
  - Open the URDF Importer using the **File > Import from ROS 2 URDF Node** menu
  - Put the node name in the text box
  - Click Find Node to find the node
  - Define an output directory. If not defined, the USD is written to a system temp directory and a warning is logged with the path.
  - Import

**Extra steps to try:**

- **Terminal 1**

  - Stop the publisher, change it to another robot and start service again (for example, `ros2 launch ur_description view_ur.launch.py ur_type:=ur3`)

- **Terminal 3**

  - Click the **Find Node** button
  - Change the output directory
  - Import

The robot is now imported into the stage. You can now use it in your simulation. You can perform additional changes to the asset after it’s imported, such as adding sensors, changing materials, and updating the joint drives and configuration to achieve a more stable simulation. Robots are mapped as Articulations in the simulation, and for a complete guide in tuning articulations, refer to [Articulation Stability Guide](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/guides/articulation_stability_guide.html).

## Summary

This tutorial covered the following topics:

1. Importing URDF file using GUI
2. Importing URDF file using Python
3. Importing URDF file using a ROS Node
4. Using the imported URDF in a Task
5. Visualizing collision meshes
6. Setting up importing a robot with the UI through the built-in examples

### Further Learning

Checkout [URDF Importer Extension](Importers_and_Exporters.md) to learn more about the different configuration settings to import a URDF in NVIDIA Isaac Sim.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: importer_exporter/export_urdf | Tutorial: Export URDF -->

# Tutorial: Export URDF

Tutorial

## Learning Objectives

This tutorial explores exporting a URDF file from USD in NVIDIA Isaac Sim. After this tutorial, you will be able to convert robot USD files to URDF files using NVIDIA Isaac Sim.

*10-20 Minute Tutorial*

## Getting Started

**Prerequisites**

- Review the [Isaac Sim Basics](Quick_Tutorials.md) prior to beginning this tutorial.

## Exporting A Robot

To convert a robot USD file to a URDF file and cover some advanced options:

### Enable the Exporter Extension

To enable the exporter extension:

1. Navigate to **Windows > Extensions** and type `urdf` in the search bar, then enable the USD to URDF exporter extension.

   This will add the **File > Export to URDF** menu option.

2. Select it to open the extension, verify that the user interface is similar to:

3. Open the USD for the Franka robot, which is found in the Isaac asset root path at `/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda`.

   After the USD finishes loading:

4. Open the **File > Export to URDF** menu option. A select file dialog will appear.

5. Select the destination file and folder.

6. Click **Export**.

7. Open the output folder to view the resulting files.

8. Verify that a `franka.urdf` file and a `meshes` directory is present. The `meshes` directory contains the mesh files for the robot.

To check the results:

- The URDF can be imported back to USD and opened in Isaac Sim. Refer to the [Import URDF](Importers_and_Exporters.md) tutorial for the steps to do that.
- Review the results with this [URDF Viewer Example](https://gkjohnson.github.io/urdf-loaders/javascript/example/bundle/index.html) website. Drag the output directory directly into the site to view the URDF file, and examine the joints.

### Import Options

#### URDF version compatibility

Leave **Make URDF 1.0 Compatible** disabled for the recommended URDF 1.2 output. Enable it only when the destination parser requires URDF 1.0. Compatibility output approximates capsules and replaces or omits URDF 1.2 joint-limit data. Review [URDF version compatibility](Importers_and_Exporters.md) for the exact transformations and limitations.

#### Mesh Folder Name

The folder name for where the mesh `.obj` files are saved. Defaults to the name `meshes`, and is placed in the same directory as where the URDF file is saved.

#### Mesh Path Prefix

There are three options for the mesh path prefix:

1. Absolute path (default), defined by the prefix `file://`
2. package path, defined by the prefix `package://`
3. Relative path, defined by the prefix `./`

When using the `package://` prefix, the package name needs to be specified in the `Package Name` field. If left blank, the package name will be the name of the urdf file.

#### Root Prim Path

If you are exporting a robot directly from its asset file, the default prim would be the root prim for it, but if exporting from a scene that contains a robot and multiple other objects, you can elect to export only the robot by specifying which prim represents it.

#### Collision Objects

In a URDF file, a link often has two separate meshes associated with it:

- a visual mesh
- a collision mesh

In USD there is no distinction between a visual mesh and a collision mesh. USD prims can have the `PhysicsCollisionAPI` attached to them, which tells the physics engine to resolve the motion of the body as it touches other bodies. Additionally, prims can be set to be visible or invisible. The USD to URDF exporter creates visual meshes and collision meshes for each link based on if it has the `PhysicsCollisionAPI` applied to it and if it is visible.

To explore how geometry prims map to visual and collision meshes in the URDF, add a geometry prim to the Franka robot and export it in different ways to verify what is created with each of the resulting URDF files.

1. Open the USD for the Franka robot (found at `/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda`).

2. Right click the `panda_hand` Xform prim, and from the contextual menu select **Create > Mesh > Sphere**.

3. Select the new `Sphere` Mesh prim, and change the scaling for the x, y, and z components to all be `0.3`.

4. Verify that the Franka is similar to:

5. Export your current stage by following the steps discussed above and outlined below (there is no need to save your changes).

   - Open the **USD to URDF Exporter** menu.
   - Select an output directory.
   - Press the **EXPORT** button.

6. Drag your output directory into the [URDF Viewer Example](https://gkjohnson.github.io/urdf-loaders/javascript/example/bundle/index.html) website to view the results.

7. Verify that your results are similar to:

8. Enable the **Show Collision** option, which visualizes all the collisions meshes and highlights them with a gold color.

9. Observe how the sphere is not highlighted with the gold color, that is because in the URDF it is not a collision mesh it is a visual mesh.

10. Back in the Franka USD, add the collision API to the sphere.

    This can be done by selecting the `Sphere` prim and clicking the **+Add** button in the prim’s property menu.

11. Select **Physics > Colliders Preset**.

12. After adding the collision API to the sphere, re-export the USD stage to URDF and drag the output directory into the URDF viewer again. You might need to refresh the viewer’s webpage before dragging in the new URDF.

13. Verify that your Franka is similar to:

14. Enable the **Show Collision** option.

15. Observe that this time the sphere is highlighted with the gold color.

    That is because the sphere is both a collision mesh and a visual mesh in the URDF file.

16. Back in the Franka USD, make the sphere invisible by disabling the “eye” icon next to the `Sphere` prim.

17. After making the sphere invisible, re-export the USD stage to URDF and drag the output directory into the URDF viewer again.

    Initially the sphere is not there, but after enabling **Show Collision**, the sphere is highlighted with the gold color. This is because the sphere is a collision mesh, but not a visual mesh in the URDF file.

18. Verify that you have something similar to:

To export link collision meshes correctly to URDF, they must have the collision API and must be set to invisible. To make all collision API prims into visual meshes, regardless of the visibility state of the prim, enable the `Visualize Collisions` option under the advanced options of the USD to URDF Exporter.

## Limitations

The USD format offers much greater expressiveness and provides more capabilities compared to URDF. The set of all scenes and robots that can be described using USD is a superset to those that can be described with URDF. Meaning all scenes and robots that can be described by a URDF file can also be described by a USD file, but not vice versa. Therefore, there is no direct one-to-one mapping between USDs and URDFs. Consequently, when converting a USD file to a URDF file, several assumptions are made and constraints are imposed.

Here is list of constraints for the USD in order for the USD to URDF exporter to succeed.

- The kinematic structure of the robot must be a tree structure
- Scaling on sphere shapes must be the same for every axis
- Scaling on cylinder shapes must be the same for radius axes (that is, the non-height axes)
- The coordinates for each body frame of a joint must be co-located and aligned
- Parent link prims should be `Body 0`, and child link prims should be `Body 1` of the joint
- Joint prims must be either `prismatic`, `revolute`, or `fixed`
- Link prims must be `Xform`.
- Sensor prims must be either `Camera` or `IsaacImuSensor`
- Geometry prims must be either `Cube`, `Sphere`, `Cylinder`, or `Mesh`
- Geometry prims must be “leafs” in the kinematic tree

If your USD violates one of these constraints an error is thrown.

**Note**

Depending on the robot structure, some body names might be overridden because of the merging of different frames. Review the output and verify that it is accurate.

## Summary

This tutorial covered the following topics:

1. Exporting URDF files using the exporter GUI
2. Validating the URDF result by viewing in a viewer
3. Understanding how collision and visual meshes in the URDF are controlled from the USD
4. Outline the limitation of the USD to URDF exporter

### Further Learning

Review [USD to URDF Exporter Extension](Importers_and_Exporters.md) to learn more about other configuration options.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: importer_exporter/import_mjcf | Tutorial: Import MJCF -->

# Tutorial: Import MJCF

Tutorial

## Learning Objectives

This tutorial shows how to import a MJCF model and convert it to a USD in NVIDIA Isaac Sim. After this tutorial, you can use MJCF files in your pipeline while using NVIDIA Isaac Sim.

*5-10 Minute Tutorial*

## Getting Started

**Prerequisites**

- Review the [Isaac Sim Basics](Quick_Tutorials.md) prior to beginning this tutorial.

## Using the MJCF Importer

Begin by importing an Ant MJCF from the *Built in MJCF* files that come with the extension.

1. Load the MJCF Importer extension, which should be automatically loaded when NVIDIA Isaac Sim opens and can be accessed from the **File** > **Import** menu. If not MJCF files are not listed in the import formats, go to **Window** > **Extensions** and enable `isaacsim.asset.importer.mjcf` and `isaacsim.asset.importer.mjcf.ui` extensions.

2. In the file selection dialog box, navigate to the desired folder, and select the desired MJCF file. For this example, use the Ant `nv_ant.xml` file that comes with this extension, included in the extension assets. To find it:

   - Click on the folder icon beside *AUTOLOAD* to find the **isaacsim.asset.importer.mjcf** extension.
   - Navigate to `/data/mjcf` and find `nv_ant.xml` file.

3. Change the import options according to the your needs. Check [Import Options](Importers_and_Exporters.md) for more information on the import options.

   - Select **Merge Mesh** to merge visual meshes grouped under each rigid body.
   - Optionally select **Decimate Meshes** to simplify visual meshes. Set **Max Mean Error (mm)** from `0.01` through `10.0` to control the allowed geometric error.

   **Important**

   **Merge Mesh** replaces source mesh prims with merged geometry. **Decimate Meshes** changes authored visual mesh geometry. Collision and proxy meshes are not decimated. When both options are enabled, merging runs before decimation.

4. Click the **Import** button to add the robot to the stage.

The robot is now imported into the stage. You can now use it in your simulation. You can perform additional changes to the asset after it’s imported, such as adding sensors, changing materials, and updating the joint drives and configuration to achieve a more stable simulation. Robots are mapped as articulations in the simulation, and for a complete guide in tuning articulations, refer to [Articulation Stability Guide](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/guides/articulation_stability_guide.html).

## Importing MJCF Using Python API

Do the exact same thing with Python scripting instead.

1. Open the **Script Editor**. Go to the top Menu Bar and click **Window > Script Editor**.

2. The window for the **Script Editor** is visible in the workspace.

3. Copy the following code into the **Script Editor** window.

   ```python
   import isaacsim.core.experimental.utils.stage as stage_utils
   import omni.usd
   from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig
   from pxr import Gf, PhysicsSchemaTools, Sdf, UsdLux, UsdPhysics
   
   # create new stage
   omni.usd.get_context().new_stage()
   
   # Get path to extension data:
   ext_manager = omni.kit.app.get_app().get_extension_manager()
   ext_id = ext_manager.get_enabled_extension_id("isaacsim.asset.importer.mjcf")
   extension_path = ext_manager.get_extension_path(ext_id)
   
   # setting up import configuration:
   import_config = MJCFImporterConfig(mjcf_path=extension_path + "/data/mjcf/nv_ant.xml")
   
   # import MJCF
   importer = MJCFImporter(import_config)
   output_usd_path = importer.import_mjcf()
   
   # open the imported USD file into the current stage
   result, stage = stage_utils.open_stage(output_usd_path)
   
   # enable physics
   scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/physicsScene"))
   
   # set gravity
   scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
   scene.CreateGravityMagnitudeAttr().Set(9.81)
   
   # add lighting
   distantLight = UsdLux.DistantLight.Define(stage, Sdf.Path("/DistantLight"))
   distantLight.CreateIntensityAttr(500)
   ```

   To enable visual-mesh decimation through the Python API, configure the importer as follows:

   ```python
   config = MJCFImporterConfig(
       mjcf_path="/path/to/robot.xml",
       usd_path="/path/to/output",
       merge_mesh=True,
       decimate_meshes=True,
       mesh_decimation_max_mean_error_mm=1.0,
   )
   output_path = MJCFImporter(config).import_mjcf()
   ```

   `mesh_decimation_max_mean_error_mm` accepts values from `0.01` through `10.0` millimeters. Decimation targets visual meshes with `default` or `render` purpose and leaves collision or proxy geometry unchanged.

4. Click the **Run (Ctrl + Enter)** button to import the Ant robot.

## Importing MJCF Using Python Standalone

Run the standalone importer from the root of the Isaac Sim installation.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.asset.importer.mjcf/mjcf_import.py --test --usd-path "$HOME/mjcf_output"
```

**Windows (Command Prompt)**

```winbatch
python.bat standalone_examples\api\isaacsim.asset.importer.mjcf\mjcf_import.py --test --usd-path "%USERPROFILE%\mjcf_output"
```

**Args:**

- `--mjcf`: Path to an MJCF file (.xml) or a directory containing MJCF files to import.
- `--usd-path`: Directory to write converted USD assets.
- `--robot-type`: Robot type for the Isaac robot schema. One of: Default, End Effector, Manipulator, Humanoid, Wheeled, Holonomic, Quadruped, Mobile Manipulators, Aerial (default: Default).
- `--import-scene`: Import the MJCF simulation settings along with the model (default: True).
- `--merge-mesh`: Merge meshes after conversion.
- `--decimate-meshes`: Decimate visual meshes after optional mesh merging.
- `--mesh-decimation-max-mean-error-mm`: Maximum allowed mean geometric error for mesh decimation from `0.01` through `10.0` millimeters (default: `1.0`).
- `--debug-mode`: Enable debug mode and keep intermediate outputs.
- `--collision-from-visuals`: Generate collision geometry from visuals.
- `--collision-type`: Collision geometry type (e.g. “Convex Hull”, “Convex Decomposition”, “Bounding Sphere”, “Bounding Cube”).
- `--allow-self-collision`: Allow self-collision for the imported asset.
- `--fix-base` / `--no-fix-base`: Tri-state base-type toggle. Pass `--fix-base` to anchor the robot to the world via a fixed joint. Pass `--no-fix-base` to strip any existing world-to-root fixed joint so the robot is floating-base. Omit the flag entirely to leave the source asset’s base authoring untouched (default).
- `--link-density`: Default density (kg/m^3) for rigid body links with no explicit mass.
- `--override-gain-type`: MuJoCo actuator gain type (e.g. `"fixed"`).
- `--override-bias-type`: MuJoCo actuator bias type (e.g. `"affine"`).
- `--override-gain-prm`: MuJoCo actuator gain parameter array (up to 10 floats, space-separated).
- `--override-bias-prm`: MuJoCo actuator bias parameter array (up to 10 floats, space-separated).
- `--run-asset-transformer`: Run asset transformer after conversion (default: True).
- `--run-multi-physics-conversion`: Run multi-physics conversion after conversion (default: True).
- `--test`: Use the built-in `nv_ant.xml` test asset. Set `--usd-path` to a directory where you can write the output.

To import your own model with mesh simplification, replace the input and output paths in the command below.

**Linux**

```bash
./python.sh standalone_examples/api/isaacsim.asset.importer.mjcf/mjcf_import.py \
    --mjcf /path/to/nv_ant.xml \
    --usd-path /path/to/output \
    --merge-mesh \
    --decimate-meshes \
    --mesh-decimation-max-mean-error-mm 1.0
```

**Windows (Command Prompt)**

```winbatch
python.bat standalone_examples\api\isaacsim.asset.importer.mjcf\mjcf_import.py ^
    --mjcf "C:\path\to\nv_ant.xml" ^
    --usd-path "C:\path\to\output" ^
    --merge-mesh ^
    --decimate-meshes ^
    --mesh-decimation-max-mean-error-mm 1.0
```

## Known Issues

In USD, a joint is defined as a kinematics constraint between two rigid bodies. When a joint is created, the DOF is limited only to the axis of the joint. For example, a revolute joint has only one DOF, and removes the other five DOFs.

In MuJoCo, a joint is defined as a degree of freedom, enabling multiple joints to be combined together to create more degrees of freedoms. For example, an x-axis revolute joint and a y-axis revolute joint can be combined together to create a 2D x-y axis revolute joint. This is not supported in USD, if two revolute joints between two bodies are defined, the system would form a kinematic loop, and become overconstrained.

The MJCF importer automatically converts multi-DOF joints between the same body pair into a single D6 joint in the PhysX variant. The physics and MuJoCo/Newton variants keep the original per-DOF joints. Newton armature, damping, friction, and velocity-limit values are copied to `PhysxJointAxisAPI` for supported rotational D6 axes. OVPhysX does not consume these tuning properties on translational D6 axes and logs a warning when they cannot be represented. Because of these structural differences, policies and tuning cannot transfer directly between the variants.

If you want to retain every DOF and avoid this conversion, you can edit the MJCF to insert a zero-mass dummy link between the parent and child and split the multi-DOF joint into one single-DOF joint per intermediate edge. For example, two revolute joints between body A and body B become: a revolute between A and a dummy link, plus a revolute between the dummy link and B.

## Summary

This tutorial covered the following topics:

1. Importing MJCF file using GUI
2. Importing MJCF file using Python API
3. Importing MJCF file using Python Standalone

### Further Learning

Review [MJCF Importer Extension](Importers_and_Exporters.md) to learn more about the different configuration settings to import a MJCF in NVIDIA Isaac Sim. Learn how to use the [Gain Tuner Extension](Robot_Setup.md) to tune the gains for your robot.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)

---

<!-- page: importer_exporter/shapenet_importer | Tutorial: ShapeNet Importer -->

# Tutorial: ShapeNet Importer

Tutorial

**Warning**

[DEPRECATED]: omni.isaac.shapenet is deprecated. You can import ShapeNet models as you would any other OBJ file.

[Back to Gallery View](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/learn/gallery_view.html)
