# Asset Structure

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

<!-- page: robot_setup/asset_structure | Asset Structure -->

# Asset Structure

Developer Reference

Isaac Sim structured assets separate geometry, materials, robot metadata, and physics into reusable USD layers. Open the composed robot asset to work with these components together. The layer structure determines where each kind of information belongs; you do not need to open each file separately for routine edits.

For authoring, use [Layer Stack](Robot_Setup.md) to inspect which layer supplies a value and [Saving Layered Assets](Robot_Setup.md) to review where changes will be saved. Use [Asset Transformer](Robot_Setup.md) when preparing or reorganizing an asset’s structure.

## The benefits of this structure are:

- Separation of USD components into multiple files for reviewing
- Isolate attributes for different physics engines to prevent clashing
- Use of layers, payloads, and variants for different robot use cases.
- Store different physics tuning parameters for different physics engines
- Ascii based structure is easy to read and edit by hand, as well as track changes with version control systems.

### Asset Source

Assets in this stage represent their raw form as imported from their original file format. They are typically organized into:

1. **Base Asset (** `base.usda` **):** Contains the full structural hierarchy of the asset, such as robot assemblies.
2. **Geometries (** `geometries.usd` **):** Includes individual meshes.
3. **Instances (** `instances.usda` **)**: Composes geometries, materials, and colliders into visual and collision meshes.
4. **Materials (** `materials.usda` **)**: A collection of materials used by the asset.
5. **Physics (** `physics.usd` **)**: Includes the USD / Newton physics setup for the asset.
6. **MuJoCo (** `mujoco.usda` **)**: Includes the MuJoCo physics setup for the asset.
7. **PhysX (** `physx.usda` **)**: Includes the PhysX physics setup for the asset.
8. **Robot (** `robot.usda` **)**: Includes the robot schema for the asset.

### Expanding the asset structure

Through payloads and variants, the asset structure can be expanded to include more features. Examples of such features are:

1. **End Effectors Stacks (** `gripper.usda` **)**: Adds end effector such as grippers or suction cups for simulations.
2. **Control Stack (** `control.usd` **)**: Adds specific control parameters for connecting controllers to the robot.
3. **ROS Integration Stack (** `ros.usd` **)**: Configures ROS OmniGraph for the robot for publishing and subscribing to ROS topics.

## Guidelines

- Keep original import inputs separate from your editable simulation package so you can repeat an import without overwriting downstream work. Make a writable copy of a catalog asset, including its referenced and payload files, before editing.
- Preserve prim paths relied on by joints, references, and other features. When changing the hierarchy, update those connections as part of the change.
- Review destination layers before saving. A change to a shared layer affects every composition that uses it, including other physics variants.

## Transformation

Transformation prepares an imported asset for simulation when its hierarchy or geometry needs reorganizing. For example, a source asset can contain nested rigid bodies that need a different arrangement for simulation. Apply the preparation steps appropriate to your asset:

- **Reorganizing Structure**:

  - Create the simulation structure (for example, separating visuals and colliders as needed).
  - Adjust the hierarchy to fit simulation requirements.

- **Optimizing Meshes**:

  - Merge meshes that will function as a single rigid body.
  - Simplify the material count into a single visual material list.
  - Clean and format meshes as instantiable references to enhance performance.

**Note**

Skip preparation steps that the asset does not need. Saving edits with a transformer profile routes authored changes; it does not rerun the full transformation pipeline or optimize the asset’s geometry.

### Features

Simulation features are added in this stage and each feature is defined as a separate lightweight layer that builds on top of the transformed asset. These features include, but are not limited to, physics setups, sensor configurations, and control graphs.

## Author an existing structured asset

1. Open the composed robot asset from your writable package and select the physics variant you want to work with.
2. Edit the robot in the open stage. You can change properties, apply schemas, and create prims without choosing a destination file for every operation. These edits are authored to the current USD edit target.
3. Use **Window > Layer Stack** when you need to inspect a value’s source, edit a specific layer’s opinion, or review a move or copy between layers.
4. With **Transformer profile driven** save behavior, press **Ctrl+S** and review the proposed destinations. The selected profile can route prim definitions, applied schemas, and properties to different layers. Resolve items that need attention and confirm the save.
5. Reopen the asset and check that the edited values compose as intended and their opinions reside in the expected layers.

Routing depends on the selected profile and the asset’s composition. A new feature layer does not automatically acquire routing rules. See [Saving Layered Assets](Robot_Setup.md) for preferences, unresolved edits, and a runnable Franka example. **Direct layer save** uses the native save behavior without distributing edits through a transformer profile.

## Author layers manually

Use manual authoring when you need full control over the edit target and layer composition, or do not want a transformer profile to distribute your edits.

1. Open the composed asset so you can see the result of your changes in context.
2. In **Edit > Preferences > Stage > Save options**, set **Save Behavior** to **Direct layer save**.
3. Select the intended USD edit target before authoring. Use the file roles below to choose the layer that should own the change. Alternatively, use **Layer Stack** to edit an existing opinion in a specific layer.
4. Make your changes and inspect their composed result. A stronger opinion can mask a value authored in your chosen layer.
5. Save the edited layers with the native layer-saving controls. Reopen the composed asset and verify the values and their owning layers.

For a feature that you want to author in a separate stage, use the manual feature-stage procedure below. Both approaches preserve explicit control over where opinions are authored; they do not require profile-driven saving.

## Create a separate feature layer

When a feature needs its own payload and selectable variant, use a separate feature stage. Set **Save Behavior** to **Direct layer save** and build the connection manually:

1. Create a feature stage, or open an existing feature stage, and temporarily add the optimized asset as a sublayer for authoring context.
2. Author the feature in the feature stage’s root layer.
3. Remove the temporary sublayer reference before saving the feature file. Muting the sublayer does not remove the stored dependency.
4. Add the feature file as a payload on the composed asset. Use a variant when the feature should be selectable, then save the composition changes.
5. Reopen the composed asset and verify that enabling the feature loads its prims and properties without a dependency back to the authoring stage.

## Example Features

- **Physics (** `physics.usd` **)**: Adds rigid bodies, joints, and articulations.
- **MuJoCo (** `mujoco.usda` **)**: Adds MuJoCo physics specific setup.
- **Control Graphs (** `asset_control.usd` **)**: Adds control features for simulations.
- **ROS Integration (** `asset_ros.usd` **)**: Configures ROS OmniGraph functionalities.
- **Gripper (** `robotiq_2f_140.usda` **)**: Adds gripper features for simulations.

### Composition of Final Asset

The final composed asset is represented in the `asset.usd` file, which integrates all the necessary components for simulation. This is achieved through the following composition process:

- ****Sublayers**:**

  - The neutral physics asset (`physics.usda`) is included as a sublayer for `physx.usda` and `mujoco.usda` to provide the core physics setup.

- ****Payloads**:**

  - Features such as end effectors (`gripper.usda`) and control graphs (`asset_control.usda`) are dynamically added as payloads. This allows for flexible and efficient loading of components.

- ****References**:**

  - The simulation-ready structure (`base.usda`) is added as a reference to the default prim.

- ****Variants**:**

  - The composed asset can select physics payloads through a `Physics` variant set, enabling different physics setups without duplicating the base structure.

This modular approach ensures that the final asset file is both lightweight and highly flexible, making it easy to adapt to different simulation scenarios.

To keep assets organized and maintainable, it is recommended that you follow the structure and guidelines outlined above. This will help streamline the asset creation process and improve overall simulation performance.

It is also suggested that you keep the assets organized in folders, with the source assets in their own folder, and all features in a features folder, while the final asset is saved in the root folder. By default Isaac Sim importers for robots follow this structure.

## Saving layered assets

For edits to an existing structured robot, review the destination layers when you save. See [Saving Layered Assets](Robot_Setup.md) for the save workflow and [Layer Stack](Robot_Setup.md) for inspecting and editing individual layer opinions.

## Robot Schema

The [Robot Schema](Omniverse_and_USD.md) provides a way to describe the robot structure agnostic of the simulation asset structure. The robot schema must be included as a sublayer on the robot asset.

### Key Definitions and Notes

- **Add-ons**: - Features that have the simulation asset as a temporary sublayer used during feature creation. It is called the Add-on. The sublayer connection is broken before saving the feature asset.
- **Payloads**: Dynamically loadable components that reduce memory overhead and improve modularity.

### File-by-file explanation for the Inspire Hand asset

The following walkthrough explains each file’s role in the Inspire Hand package. Treat these roles as a guide to destination ownership. For routine changes, edit the composed robot and review the suggested destinations when saving. Use **Layer Stack** for deliberate edits to a specific layer. Exact filenames and routes depend on the package and selected profile. When following the manual workflow, the guidance below identifies which file to choose as your edit target.

1. `geometries.usd` - Mesh data only
   - Stores mesh topology and vertex data in binary USD for performance.
   - Should not contain physics tuning, robot metadata, or runtime-specific attributes.
   - Edit this layer when geometry itself changes (for example, after CAD updates).

   Example:

   ```usd
   def Mesh "right_thumb_1"
   {
       int[] faceVertexCounts = [4, 4, 4]
       int[] faceVertexIndices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
       point3f[] points = [(0, 0, 0), (0.01, 0, 0), (0.01, 0.02, 0), (0, 0.02, 0)]
   }
   ```

2. `materials.usda` - Material definitions
   - Contains material prims and shader bindings (for example MDL shader attributes).
   - Keeps look-development separate from geometry and simulation logic.
   - Edit this file when changing visual appearance without touching structure or physics.

   Example:

   ```usd
   def Material "Plastic_ABS"
   {
       prepend token outputs:mdl:surface.connect = </Materials/Plastic_ABS/Shader.outputs:out>
   
       def Shader "Shader"
       {
           token info:implementationSource = "sourceAsset"
           asset info:mdl:sourceAsset = @../Materials/Plastic_ABS.mdl@
           token info:mdl:sourceAsset:subIdentifier = "Plastic_ABS"
           color3f inputs:diffuse_tint = (1, 1, 1)
       }
   }
   ```

3. `instances.usda` - Mesh, material, and collider assembly
   - References mesh prims from `geometries.usd` and applies materials.
   - Common place to define visual vs. collision mesh composition and collision approximation.
   - Edit this file for collider representation choices (for example convex hull vs. mesh).

   Example:

   ```usd
   def Xform "right_thumb_1" (
       prepend references = @geometries.usd@</Geometries/right_thumb_1>
   )
   {
       over "right_thumb_1" (
           apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
       )
       {
           token physics:approximation = "convexHull"
           token purpose = "guide"
       }
   }
   ```

4. `robot.usda` - Robot schema and metadata
   - Applies Isaac robot schema and robot-level metadata (description, namespace, joint rels).
   - Keeps robot identity and metadata separate from visual and physics composition.
   - Edit this file for robot metadata and schema relationships, not for mesh or dynamics.

   Example:

   ```usd
   over "inspire_hand" (
       prepend apiSchemas = ["IsaacRobotAPI"]
   )
   {
       string isaac:description = "Inspire RH56DFX hand"
       string isaac:namespace = "inspire_hand"
       rel isaac:physics:robotJoints = [</inspire_hand/Physics/right_thumb_1_joint>]
   }
   ```

5. `base.usda` - Simulation-ready structure
   - Organizes the transformed kinematic hierarchy and references reusable instances.
   - Defines transforms and structure used by downstream simulation feature layers.
   - Edit this layer when restructuring hierarchy for simulation compatibility.

   Example:

   ```usd
   def Xform "right_thumb_1"
   {
       quatf xformOp:orient = (1, 0, 0, 0)
       float3 xformOp:scale = (1, 1, 1)
       double3 xformOp:translate = (0.01696, 0.02045, 0.0667)
       uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
   
       def Xform "instance" (
           instanceable = true
           prepend references = @instances.usda@</Instances/right_thumb_1>
       )
       {
       }
   }
   ```

6. `physics.usda` - USD / Newton physics setup
   - Defines common physics setup: rigid bodies, masses, joints, and articulation structure.
   - Serves as a neutral physics layer that specialized runtimes build on.
   - Edit this file for core physical behavior that should apply across runtimes.

   Example:

   ```usd
   def PhysicsRevoluteJoint "right_thumb_1_joint" (
       prepend apiSchemas = ["PhysicsDriveAPI:angular", "PhysicsJointStateAPI:angular"]
   )
   {
       uniform token physics:axis = "Z"
       prepend rel physics:body0 = </inspire_hand/r_base_link>
       prepend rel physics:body1 = </inspire_hand/right_thumb_1>
       float physics:lowerLimit = 0
       float physics:upperLimit = 75
   }
   ```

7. `mujoco.usda` - MuJoCo physics setup
   - Holds MuJoCo-specific attributes and tuning values.
   - Isolates MuJoCo behavior so it does not clash with PhysX or neutral physics.
   - Edit this file only for MuJoCo runtime tuning.

   Example:

   ```usd
   over "right_thumb_1_joint"
   {
       custom string mujoco:actuatorType = "position"
       custom float mujoco:damping = 0.2
       custom float mujoco:frictionloss = 0.01
   }
   ```

8. `physx.usda` - PhysX physics setup
   - Holds PhysX-specific APIs and tuning (for example mimic setup or solver-related attributes).
   - Typically composes the neutral physics layer and adds PhysX-only details.
   - Edit this file for PhysX runtime behavior, not shared cross-engine behavior.

   Example:

   ```usd
   over "right_thumb_4_joint" (
       prepend apiSchemas = ["PhysxJointAPI", "PhysxMimicJointAPI:rotX"]
   )
   {
       float physxMimicJoint:rotX:gearing = -0.7508
       float physxMimicJoint:rotX:naturalFrequency = 25
       rel physxMimicJoint:rotX:referenceJoint = </inspire_hand/Physics/right_thumb_3_joint>
   }
   ```

9. `interface.usda` - Final composed interface asset
   - Exposes the final robot prim that consumers load in simulation scenes.
   - Composes base structure by reference and adds optional features through payloads/variants.
   - Edit this file to control composition entry points and variant-driven feature selection.

   Example:

   ```usd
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
       }
   }
   ```

## Choose the destination by its role

When reviewing a save, use the layer roles above to check the recommendation. Shared physics belongs in the neutral physics layer; engine-specific tuning belongs in the corresponding engine layer. A prim’s structural definition and its applied physics schemas can belong to different layers.

For changes to mesh data, reusable instances, or package composition, inspect the relevant layer explicitly. A transformer profile does not replace checking references, joint targets, or feature connections after a structural change. The examples above describe layer responsibilities, not a guarantee that every profile routes every edit to those files.
