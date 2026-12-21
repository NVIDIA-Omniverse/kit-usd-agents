# Omniverse and USD

Source: Isaac Sim 6.0.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.0.0/)

- Omniverse and USD
- OpenUSD Fundamentals
- Working with USD
- USD Tools
- Building C++ USD Plugins Against the Standalone Installer
- Robot Schema
- Sensor Schema
- Commands

<!-- page: omniverse_usd/index | Omniverse and USD -->

# Omniverse and USD

## USD

## Omniverse

---

<!-- page: omniverse_usd/open_usd | OpenUSD Fundamentals -->

# OpenUSD Fundamentals

The language used in Isaac Sim to describe the robot and its environment is the [Universal Scene Description (USD)](https://openusd.org/release/index.html).

## Why USD?

USD enables seamless interchange of 3D content among diverse content creation apps with its rich, extensible language. With concepts of layering and variants, it’s a powerful tool that enables live collaboration on the same asset and scene. And when properly used, it permits working on assets without overwriting and erasing someone else’s work.

USD provides a text-based format for direct editing (*.usda). For higher performance and space optimization, there is a binary-encoded format (*.usd). All aspects of USD can be accessed through coding in C++ or Python.

APIs are available for you to set up a scene or tune a robot directly in USD, but, typically it is not necessary to use them.

## Hello World

Let’s start by creating a basic USD file from code:

```python
xformPrim = UsdGeom.Xform.Define(stage, "/hello")
spherePrim = UsdGeom.Sphere.Define(stage, "/hello/world")
# stage.GetRootLayer().SaveAs('/path/to/hello_world.usda')
print(stage.GetRootLayer().ExportToString())
```

Uncomment the line `stage.GetRootLayer().SaveAs('/path/to/hello_world.usda')` and replace `/path/to/` with the desired save folder, you can execute this code in the script editor (**Window > Script Editor**) in Isaac Sim, and it yields the following USD file:

```USD
#usda 1.0

def Xform "hello"
{
    def Sphere "world"
    {
    }
}
```

This example contains a couple of powerful things we can take away from it:

- **Type**: Elements in USD (called *Prims*) have a defined type. In the case of `hello`, it is of type `Xform`, a type used everywhere, and it defines elements that contain a transform in the world. `World` is of type *Sphere*, which represents a primitive geometry.
- **Composition**: Prims can have *nested prims*. These nested prims are, for all effects, fully defined elements, with their own attributes.
- **Introspection**: If uncommented, the line `generic_spherePrim = stage.DefinePrim('/hello/world_generic', 'Sphere')` would yield a sphere just like the `/hello/world`. Prim types can be defined directly through their schema name.
- **Namespaces**: Both *Xform* and *Sphere* are part of the standard pxr namespace *UsdGeom*, a set of types that represent geometry elements in the scene.

You can open this USD file in Isaac Sim in the script editor window with:

```python
import omni

omni.usd.get_context().open_stage("/path/to/hello_world.usda")
```

### Inspecting and Authoring Properties

With a basic scene, you can start making modifications to the elements. Start by opening and getting the elements from the scene:

```python
xform = stage.GetPrimAtPath("/hello")
sphere = stage.GetPrimAtPath("/hello/world")
print(xform.GetPropertyNames())
print(sphere.GetPropertyNames())
```

The output for the code above is:

```bash
['proxyPrim', 'purpose', 'visibility', 'xformOpOrder']
['doubleSided', 'extent', 'orientation', 'primvars:displayColor' 'primvars:displayOpacity', 'proxyPrim', 'purpose', 'radius', 'visibility', 'xformOpOrder']
```

USD offers polymorphism. If you review both lists you can see the common attributes. By having a common `XFormable` ancestor, Xforms and Spheres share a subset of properties, while sphere contains some unique elements that only make sense for its specialization (for example, *radius*).

To update these attributes, you can append the following to the code above:

```python
radiusAttr = sphere.GetAttribute("radius")
print(radiusAttr.Get())
radiusAttr.Set(0.50)
print(radiusAttr.Get())
```

Because the stage was still open from the previous sample, you’ll see the sphere reducing from radius 1.0 to 0.5, but it also prints these values in the console.

To move the sphere to a new position use `xformOpOrder`, which is common to `Xform` and `Sphere`. Many different transforms can be applied to a prim, each from potentially different layers. The `xformOpOrder` tracks and manages the different transforms, it is like a list of `Xform` operations, applied in the order specified from first to last.

Our sphere doesn’t have its own, so to create a new one:

```python
translation = Gf.Vec3d(1, 0, 0)
sphere_xformable = UsdGeom.Xformable(sphere)
move_sphere_op = sphere_xformable.AddTranslateOp(opSuffix="moveSphereOp")
move_sphere_op.Set(translation)
```

Notice that the sphere has jumped to a new position along the X-axis. Alternatively, you could apply the translation to the parent `xform` instead.

```python
translation = Gf.Vec3d(0, 0, 1)
xform_xformable = UsdGeom.Xformable(xform)
move_parent_op = xform_xformable.AddTranslateOp(opSuffix="moveParentOp")
move_parent_op.Set(translation)
```

Verify that you see the sphere jump to a new location, which is the composition of both the parent and child transforms.

A consequence of the universal nature of USD is that when you fetch a prim by path, it is always of type `prim` and needs to be cast appropriately before performing operations with or on it.

To create and bind a material to the prim to change its color, first create it:

```python
# create the material and shader
material_path = "/hello/material"
mat_prim = stage.DefinePrim(Sdf.Path(material_path), "Material")
material_prim = UsdShade.Material.Get(stage, mat_prim.GetPath())

shader_path = stage.DefinePrim(Sdf.Path("{}/Shader".format(material_path)), "Shader")
shader_prim = UsdShade.Shader.Get(stage, shader_path.GetPath())

with Sdf.ChangeBlock():
    # connect up the shader graph
    shader_out = shader_prim.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material_prim.CreateSurfaceOutput("mdl").ConnectToSource(shader_out)
    material_prim.CreateVolumeOutput("mdl").ConnectToSource(shader_out)
    material_prim.CreateDisplacementOutput("mdl").ConnectToSource(shader_out)
    shader_prim.GetImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
    shader_prim.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader_prim.SetSourceAssetSubIdentifier("OmniPBR", "mdl")

    omni.usd.create_material_input(
        mat_prim,
        "diffuse_color_constant",
        Gf.Vec3f(1, 0, 0),
        Sdf.ValueTypeNames.Color3f,
    )
    omni.usd.create_material_input(
        mat_prim,
        "emissive_color",
        Gf.Vec3f(1, 0, 0),
        Sdf.ValueTypeNames.Color3f,
    )
```

Material color shading is complicated. After creating the prim and appropriate attributes, you must link those attributes and properties together to form a `shader graph` that is processed to produce the desired material effect. After it’s created, the material can then be bound to the prim, thus changing its apparent color in the viewport.

```python
# bind the material
material = UsdShade.Material(material_prim)
binding_api = UsdShade.MaterialBindingAPI.Apply(sphere)
binding_api.Bind(material)
```

If you save the stage and examine the USDA file, you can see the material.

```USD
#usda 1.0

def Material "material"
{
    token outputs:mdl:displacement.connect = </hello/material/Shader.outputs:out>
    token outputs:mdl:surface.connect = </hello/material/Shader.outputs:out>
    token outputs:mdl:volume.connect = </hello/material/Shader.outputs:out>

    def Shader "Shader"
    {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
        color3f inputs:diffuse_color_constant = (1, 0, 0) (
            customData = {
                float3 default = (0.2, 0.2, 0.2)
            }
            displayGroup = "Albedo"
            displayName = "Albedo Color"
            doc = "This is the albedo base color"
            hidden = false
            renderType = "color"
        )
        color3f inputs:emissive_color = (1, 0, 0) (
            customData = {
                float3 default = (1, 0.1, 0.1)
            }
            displayGroup = "Emissive"
            displayName = "Emissive Color"
            doc = "The emission color"
            hidden = false
            renderType = "color"
        )
        token outputs:out
    }
}
```

and specifically, the `diffuse_color_constant` attribute type. To directly modify this attribute to change the color of our sphere:

```python
new_shader = UsdShade.Shader.Get(stage, "/hello/material/Shader")
new_shader.GetInput("diffuse_color_constant").Set(Gf.Vec3f(0, 0, 1))
```

Of course, this level of direct manipulation of USD can become tedious. For situations like this, there are a set of predefined commands through the kit API, which dramatically simplifies working with USD in code. For example, you could have done the following instead:

```python
omni.kit.commands.execute(
    "CreateAndBindMdlMaterialFromLibrary",
    mdl_name="OmniSurface.mdl",
    mtl_name="OmniSurface",
    mtl_created_list=["/Looks/OmniSurface"],
)

new_material = UsdShade.Material.Get(stage, "/Looks/OmniSurface")

binding_api = UsdShade.MaterialBindingAPI.Apply(sphere)
binding_api.Bind(new_material)
```

## Further Reading

For a complete tutorial on USD, see the [openUSD tutorials](https://openusd.org/release/tut_usd_tutorials.html). With a few tweaks, as shown on the basic examples above, these tutorials can be run from the Script editor or in the [Isaac Python shell](Python_Scripting_and_Tutorials.md).

For more in-depth content, see [guided learning](https://docs.omniverse.nvidia.com/usd/latest/learn-openusd/guided-learning.html#openusd-guided-learning) content or the [independent learning](https://docs.omniverse.nvidia.com/usd/latest/learn-openusd/independent-learning.html).

## Units in USD

By default, Isaac Sim USD uses the following default units:

| Unit | Default |
| --- | --- |
| Distance | meters (m) |
| Time | seconds (s) |
| Mass | Kilogram (kg) |
| Angle | Degrees |

For more Isaac Sim conventions, see [Isaac Sim Conventions](Isaac_Sim_Conventions.md).

There are cases when assets coming from different apps follow a different standard. By default, Isaac Sim has enabled the [Metrics Assembler](https://docs.omniverse.nvidia.com/extensions/latest/ext_metrics_assembler.html), which automatically converts the asset scale for the distance unit, mass unit, and Up Axis.

For more details about how USD handles units, see [Units in USD](https://docs.omniverse.nvidia.com/usd/latest/learn-openusd/independent/units.html).

## Useful USD Snippets

Here are some useful snippets that can be useful when dealing with USD in code. These snippets assume that `stage` and `prim`: are respectively pxr.UsdStage and pxr.UsdPrim types, and if any additional type is used, the necessary imports are included in the snippet.

### Traversing Stage or Prim

```python
# For stage traversal there's a built-in method:
for a in stage.Traverse():
    do_something(a)

# For prim, it's not the same method though
from pxr import Usd

prim = stage.GetDefaultPrim()
for a in Usd.PrimRange(prim):
    do_something(a)
```

### Working with Multiple Layers

```python
from pxr import Sdf

# Get References to all layers
root_layer = stage.GetRootLayer()
session_layer = stage.GetSessionLayer()

# Add a SubLayer to the Root Layer
additional_layer = layer = Sdf.Layer.FindOrOpen("my_layer.usd")
root_layer.subLayerPaths.append(additional_layer.identifier)

# Set Edit Layer
# Method 1
with Usd.EditContext(stage, root_layer):
    do_something()

# Method 2
stage.SetEditTarget(additional_layer)


# Make non-persistent changes to the stage (won't be saved regardless if you call stage.Save)

with Usd.EditContext(stage, session_layer):
    do_something()
```

### Converting Transform Pose in Position, Orient, Scale

**Note**

You can use this to create a *set_pose* method that receives a transform and applies to the prim.

```python
import omni.usd
from pxr import Gf, Usd, UsdGeom


def convert_ops_from_transform(prim: Usd.Prim):

    # Get the Xformable from prim
    xform = UsdGeom.Xformable(prim)

    # Gets local transform matrix - used to convert the Xform Ops.
    pose = omni.usd.get_local_transform_matrix(prim)

    # Compute Scale
    x_scale = Gf.Vec3d(pose[0][0], pose[0][1], pose[0][2]).GetLength()
    y_scale = Gf.Vec3d(pose[1][0], pose[1][1], pose[1][2]).GetLength()
    z_scale = Gf.Vec3d(pose[2][0], pose[2][1], pose[2][2]).GetLength()

    # Clear Transforms from xform.
    xform.ClearXformOpOrder()

    # Add the Transform, orient, scale set
    xform_op_t = xform.AddXformOp(UsdGeom.XformOp.TypeTranslate, UsdGeom.XformOp.PrecisionDouble, "")
    xform_op_r = xform.AddXformOp(UsdGeom.XformOp.TypeOrient, UsdGeom.XformOp.PrecisionDouble, "")
    xform_op_s = xform.AddXformOp(UsdGeom.XformOp.TypeScale, UsdGeom.XformOp.PrecisionDouble, "")

    xform_op_t.Set(pose.ExtractTranslation())
    xform_op_r.Set(pose.ExtractRotationQuat().GetNormalized())
    xform_op_s.Set(Gf.Vec3d(x_scale, y_scale, z_scale))
```

---

<!-- page: omniverse_usd/intro_to_usd | Working with USD -->

# Working with USD

## Learning Objectives

This tutorial covers how to:

- save USD stages
- load and reference existing USD stages
- Organize stage tree hierarchy

## Saving Options

- **Save**: To save the current USD stage, go to the Menu Bar and click *Files > Save* or *Files > Save As ..* to save as a new file.
- **Save Flattened As**: Saves the current USD file while merging all components to one mesh.
- **as .usda files**: You have the option to save as `.usda` file instead of `.usd` file. `.usda` file is a human-readable text file format for the given USD stage.
- **Collect Assets**: If your current stage used many reference USD stages, materials, and textures from other folders and servers, you must *Collect Assets* to make sure all the external references that are used in your stage get collected in one folder. To do so, save the current USD locally, then find it in the *Content* tab, right-click on it, and select *Collect Asset*.

## Loading Options

- **Open**: To load a USD stage, go to Menu Bar and click *Files > Open*. This opens the USD stage for direct editing.
- **Add Reference**: *Files > Add Reference* adds a USD file as a reference. Or find the file in the *Content* Tab and drag it into the viewport. You can not edit the referenced USD.

### Set the Stage for a Reference

To demonstrate adding a file as reference, save the current stage with the cube and cylinders as a mock robot. First, you must rearrange the rigid bodies on the stage into a hierarchical structure with meaningful names. Put all the rigid body parts of the robot under a single [Prim](Glossary.md).

1. Right click inside the *Stage* tab, select *Create > Xform*.
2. Rename the newly added [Xform](https://docs.omniverse.nvidia.com/utilities/latest/common/glossary-of-terms.html#term-XForm) to *mock_robot*. The Prim appears under the *World* prim.
3. Drag and drop the Cube, both Cylinders, Physics Material, and Looks folder under *mock_robot*.
4. Rename the Cube and Cylinders to the body, wheel_left, and wheel_right.
5. Save the stage as an USD file.
6. Open a new stage.
7. Load the USD file as a reference, either *Files > Add Reference* or drag the file from *Content* on to the stage. It loads the referenced USD under a Prim withe the same name as the USD filename.
8. Validate that it loaded everything under the original `World(defaultPrim)`, including `PhysicsScene`, `defaultLight`, and `GroundPlane`. This may not be optimal if you are loading multiple USD references that all have their own version of PhysicsScenes and defaultLights. You cannot delete them on the new stage because they are loaded by reference, but deleting them in the original USD would make it difficult to work within those USD stages.

To have the necessary environment set up in the USD stages but not export them when they are being referenced, you need to move non-referenced items out of the default Prim:

- Select the robot’s parent prim on stage, in this tutorial */mock_robot*.
- Open the menu *Edit* while the prim is selected, and click on *unparent*.
- Validate that instead of being under *World*, *mock_robot* is parallel to *World*.
- Right-click on the robot prim again on stage, and *Set as a Default Prim*. Save.
- Open a new stage and load the same file again as a reference, verify that only the robot is imported.

## Summary

In this tutorial, you learned how to save and open USD files.

### Further Readings

More on [File Menu](https://docs.omniverse.nvidia.com/composer/latest/menu_file.html), [Collect Assets](https://docs.omniverse.nvidia.com/extensions/latest/ext_collect.html), and others in [Composer](https://docs.omniverse.nvidia.com/composer/latest/index.html).

---

<!-- page: omniverse_usd/usd_tools | USD Tools -->

# USD Tools

## USD Paths

The USD contains paths to all of these assets which can become invalid for many reasons. For example, moving the files around in the local file system during reorganization.

The USD Paths tool lets you edit these paths and has find and replace functionality.

A video tutorial can be found in the Omniverse tutorial [USD Paths](https://docs.omniverse.nvidia.com/extensions/latest/ext_usd-paths.html)

## Variant Presenter

The Variant Presenter provides a menu to view and manage variants and variant groups. More details can be found in the Omniverse tutorial [Variant Presenter](https://docs.omniverse.nvidia.com/extensions/latest/ext_variant-presenter.html)

## Variant Editor

The Variant Editor provides an interface for adding, removing, and modifying variants in USD. More details can be found in the Omniverse tutorial [Variant Editor](https://docs.omniverse.nvidia.com/extensions/latest/ext_variant-editor.html)

---

<!-- page: omniverse_usd/building_cpp_usd_plugins | Building C++ USD Plugins Against the Standalone Installer -->

# Building C++ USD Plugins Against the Standalone Installer

The standalone Isaac Sim installer ships the USD runtime shared libraries (under `extscache/omni.usd.libs-*/bin/`) and the matching Python bindings, but it does not ship the C++ headers or the `pxrConfig.cmake` package-config files needed to compile your own native USD plugins. This page describes a supported workflow for obtaining matching headers and linking native plugins against the USD libraries that Isaac Sim loads at runtime.

If you are developing in-tree against a Kit C++ extension template, use the workflow described in [CLI extension templates](Templates.md) instead. The page below is specifically for building standalone native USD plugins (those discovered and loaded via `Plug::Load()` at runtime) against an installed Isaac Sim package.

## When You Need This

You need this workflow when you are building a C++ USD plugin that must be loaded into a Isaac Sim process, and you are starting from the standalone installer rather than the source repository.

USD discovers your plugin at runtime by walking `PXR_PLUGINPATH_NAME`, parsing its `plugInfo.json`, and then calling `Plug::Load()`. `Plug::Load()` performs a normal `dlopen()` on your shared library, which means your plugin must be ABI-compatible with the USD runtime libraries already loaded in the Isaac Sim process.

## Prerequisites

Inside the standalone installer, locate the bundled packman launcher and the manifest that pins all of Isaac Sim’s external dependencies:

```bash
<isaac-sim-install>/kit/dev/tools/packman/packman
<isaac-sim-install>/kit/dev/all-deps.packman.xml
```

Open `all-deps.packman.xml` and find the `usd-release` dependency entry. It contains an inner `<package>` element whose `name` and `version` attributes identify the exact OpenUSD build that Isaac Sim was compiled against — for example:

```xml
<dependency name="usd-release">
    <package name="usd.py312.manylinux_2_35_x86_64.stock.release"
             version="0.25.11.kit.2-gl.19811"/>
</dependency>
```

The `name` is platform- and Python-version-encoded; copy both attributes verbatim into your own packman project file (see below).

You also need the Python development headers that ship inside the installer:

```bash
<isaac-sim-install>/kit/python/include/python3.XX/
```

The USD `Ar` and `Tf` headers transitively include Boost.Python via `TfPyObjWrapper`, so even a plugin that does not directly call Python must be able to `#include <Python.h>`.

## Pull Matching USD Dev Artifacts With Packman

Create a small packman project file next to your plugin source — for example, `usd-dev.packman.xml`:

```xml
<project toolsVersion="6.0">
  <!--
    Replace PACKAGE_NAME_FROM_ALL_DEPS and VERSION_FROM_ALL_DEPS with
    the inner <package> element's name and version copied verbatim
    from the usd-release entry in
    <isaac-sim-install>/kit/dev/all-deps.packman.xml.
  -->
  <dependency name="usd-release" linkPath="_deps/usd-release">
    <package name="PACKAGE_NAME_FROM_ALL_DEPS" version="VERSION_FROM_ALL_DEPS"/>
  </dependency>
</project>
```

Then pull the matching dev artifacts using the packman bundled with the installer:

```bash
<isaac-sim-install>/kit/dev/tools/packman/packman pull \
    usd-dev.packman.xml --platform linux-x86_64
```

After `packman pull` finishes, `_deps/usd-release/` will contain the USD development tree:

```bash
_deps/usd-release/
  include/
    pxr/        # OpenUSD C++ headers; in OpenUSD 25.x and later,
                # Boost.Python is vendored under pxr/external/boost/
    tbb/        # TBB headers used by USD
  lib/          # Packman-built USD libraries (do NOT link against these)
  pxrConfig.cmake
  cmake/
```

Use `include/` for compilation. `pxrConfig.cmake` is shipped in the drop, but it transitively `find_dependency()`-loads the `*Config.cmake` files for TBB, MaterialX, Imath, and OpenSubdiv, and the `usd-release` packman drop does not include them. A plain `find_package(pxr REQUIRED)` therefore fails to resolve. The recipe in the next section sidesteps this by pointing CMake at `include/` directly. **Do not** link your plugin against the libraries under `_deps/usd-release/lib/` — see the next section.

## Compile and Link

The build needs:

- Headers from `_deps/usd-release/include/` and from `<isaac-sim-install>/kit/python/include/python3.XX/`.
- Link directory `<isaac-sim-install>/extscache/omni.usd.libs-*/bin/` (the libraries Isaac Sim loads at runtime), **not** `_deps/usd-release/lib/`.
- Link libraries `usd_ar`, `usd_sdf`, `usd_tf`, `usd_plug`, `usd_vt` (add more as your plugin requires).
- Linker flag `-Wl,--no-as-needed` around those libraries.

The same paths and flags apply to any build system, but how each tool expresses them differs — some accept absolute filesystem paths directly, others encourage wrapping pre-built libraries as targets or referencing them through workspace-local paths. Use whatever mechanism is idiomatic for your build system. As an example, in CMake:

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_usd_plugin LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Python development headers shipped inside Isaac Sim.
set(ISAAC_SIM_INSTALL "/path/to/isaac-sim" CACHE PATH "Isaac Sim install root")
set(ISAAC_SIM_USD_LIBS "${ISAAC_SIM_INSTALL}/extscache/omni.usd.libs-<version>/bin"
    CACHE PATH "Directory containing libusd_*.so shipped with Isaac Sim")
set(ISAAC_SIM_PYTHON_INCLUDE "${ISAAC_SIM_INSTALL}/kit/python/include/python3.XX"
    CACHE PATH "Python development headers shipped inside Isaac Sim")

add_library(my_usd_plugin SHARED my_usd_plugin.cpp)

# Use the packman-pulled headers directly; do not call find_package(pxr).
# See the prose above for why pxrConfig.cmake is intentionally bypassed.
target_include_directories(my_usd_plugin PRIVATE
    "${CMAKE_SOURCE_DIR}/_deps/usd-release/include"
    "${ISAAC_SIM_PYTHON_INCLUDE}"
)

# Link against the USD libraries Isaac Sim actually loads at runtime,
# not the libraries packman pulled. Linking against packman's libs
# produces a binary that resolves to one set of pxrInternal_v0_* symbols
# at link time and a (potentially different) set at runtime, which
# manifests as undefined-symbol errors inside Plug::Load().
target_link_directories(my_usd_plugin PRIVATE "${ISAAC_SIM_USD_LIBS}")
target_link_libraries(my_usd_plugin PRIVATE
    -Wl,--no-as-needed
    usd_ar
    usd_sdf
    usd_tf
    usd_plug
    usd_vt
    -Wl,--as-needed
)
```

Two link-line details matter:

1. `-Wl,--no-as-needed` is required around the `usd_*` libraries. Without it, the linker drops any USD library whose symbols are only referenced through the C++ vtable and RTTI of your plugin class — and for any class discovered by `Plug` that is essentially every USD library you depend on. The result is a plugin that links cleanly but fails inside `Plug::Load()` at runtime with undefined-symbol errors against `pxrInternal_v0_*::...`.
2. The library search path passed to the linker must be `<isaac-sim-install>/extscache/omni.usd.libs-*/bin/`, **not** `_deps/usd-release/lib/`. The packman-pulled libraries are built with the same OpenUSD version but are not necessarily the exact same binaries Isaac Sim ships, and any mismatch (including build flags or symbol versioning) produces silent ABI breakage.

At runtime, set `PXR_PLUGINPATH_NAME` (or place your `plugInfo.json` under a directory USD already scans) so that Isaac Sim discovers your plugin during stage open.

## Plugin Source Requirements

USD’s plugin registration macros (`TF_REGISTRY_FUNCTION`, `TF_REGISTRY_FUNCTION_WITH_TAG`) expand at global namespace scope and reference unqualified `Tf_RegistryInit` and the per-library tag `MFB_ALT_PACKAGE_NAME`. Two source-level requirements are not optional:

1. Define three preprocessor macros at compile time, one per plugin target. They identify the plugin to USD’s registry; the values are conventionally the same short name in three case variants. In CMake, this looks like:

   ```cmake
   target_compile_definitions(my_usd_plugin PRIVATE
       MFB_PACKAGE_NAME=myUsdPlugin
       MFB_ALT_PACKAGE_NAME=myUsdPlugin
       MFB_PACKAGE_MODULE=MyUsdPlugin
   )
   ```

2. Place `PXR_NAMESPACE_USING_DIRECTIVE` near the top of any translation unit that uses `TF_REGISTRY_FUNCTION`, so that the unqualified `Tf_RegistryInit` inside the macro expansion resolves to the OpenUSD inline namespace:

   ```cpp
   #include <pxr/pxr.h>
   #include <pxr/base/tf/type.h>
   #include <pxr/usd/ar/resolver.h>
   
   PXR_NAMESPACE_USING_DIRECTIVE
   
   class MyResolver : public ArResolver { /* ... */ };
   
   TF_REGISTRY_FUNCTION(TfType) {
       TfType::Define<MyResolver, TfType::Bases<ArResolver>>();
   }
   ```

Without either, the plugin will not compile.

## Keeping Headers and Runtime In Sync

OpenUSD encodes its release version in the `pxrInternal_v0_*` inline namespace. A plugin compiled against one OpenUSD release cannot be loaded into a process that links a different OpenUSD release — the mangled symbol names will not match, and you will see undefined-symbol errors inside `Plug::Load()`.

The OpenUSD version shipped inside Isaac Sim can change across releases. The table below records known mappings; always confirm the exact version by inspecting the `usd-release` entry inside the `all-deps.packman.xml` of the installer you are targeting.

| Isaac Sim version | OpenUSD version | Inline namespace (`pxrInternal_v0_*`) |
| --- | --- | --- |
| 5.1.0 | 24.05 | `pxrInternal_v0_24_5__pxrReserved__` |
| 6.0.0 | 25.11 | `pxrInternal_v0_25_11__pxrReserved__` |

**Caution**

The packman approach in this page automatically pulls the matching OpenUSD headers for the installer you target, so you should not need to read the inline-namespace strings yourself. They are listed here only as a diagnostic aid: if you see an undefined symbol that contains `pxrInternal_v0_24_5` but your plugin was compiled against `pxrInternal_v0_25_11`, the headers and runtime are out of sync and the link step is pointing at the wrong USD libraries. Confirm the exact namespace string for your installer with `nm -D --defined-only extscache/omni.usd.libs-*/bin/libusd_tf.so | head` before relying on this table.

## Related

- [CLI extension templates](Templates.md) — in-tree C++ Kit extension development against the Isaac Sim source repository. Use this workflow when you can build inside the repo; use the page above when you can only build against the standalone installer.
- [USD Tools](Omniverse_and_USD.md) — GUI-side USD tooling shipped with Isaac Sim.

---

<!-- page: omniverse_usd/robot_schema | Robot Schema -->

# Robot Schema

The Robot Schema extends OpenUSD with a set of applied API schemas that describe robotic structures in a standardized, composable way. It builds on USD Common definitions and the Physics Schema for kinematic tree definitions, providing the canonical representation for robots in Isaac Sim.

The schema is implemented across two extensions:

- `isaacsim.robot.schema` – Schema definitions, application helpers, and programmatic utilities for traversing and maintaining robot structures.
- `isaacsim.robot.schema.ui` – Interactive [Robot Inspector Window](Robot_Setup.md) for viewing robot kinematic trees in multiple display modes, selectively masking and bypassing components, anchoring links to the world, and visualizing joint connections in the viewport.

# Schema Overview

The Robot Schema defines five applied API schemas and two typed schema:

| Schema | Purpose |
| --- | --- |
| **IsaacRobotAPI** | Root definition applied to the robot’s top-level prim. Holds metadata and ordered lists of links and joints. |
| **IsaacLinkAPI** | Flags a rigid body (or other simulated body) as a link in the robot composition. |
| **IsaacJointAPI** | Flags a physics joint as part of the robot composition and carries DOF ordering information. |
| **IsaacSiteAPI** | Marks a point of interest on the robot (tool mount, sensor location, end-effector frame). |
| **IsaacAttachmentPointAPI** | Defines attachment points used by surface grippers. |
| **IsaacNamedPose** | Typed prim schema storing a named joint configuration with an IK target transform, used by the [Robot Poser](Robot_Setup.md). |
| **IsaacSurfaceGripper** | Typed prim schema for surface-gripper mechanics (grip forces, distances, retry behavior). |

## Robot API

`IsaacRobotAPI` is applied to the robot’s root prim and serves as the single source of truth for the robot’s composition and metadata.

**Relationships**

| Relationship | Description |
| --- | --- |
| `isaac:physics:robotLinks` | Ordered list of links that compose the robot, starting with the base link. May include sites interleaved after their parent links. |
| `isaac:physics:robotJoints` | Ordered list of joints connecting the links. |
| `isaac:robot:namedPoses` | List of [IsaacNamedPose](Omniverse_and_USD.md) prims defining stored joint configurations for the robot. |

**Attributes**

| Attribute | Type | Description |
| --- | --- | --- |
| `isaac:description` | String | Free-form text describing the robot’s purpose and capabilities. |
| `isaac:namespace` | String | Unique namespace identifier used for component messaging. |
| `isaac:robotType` | Token | Category of robot, such as `Manipulator`, `Humanoid`, or `Mobile Base`. |
| `isaac:license` | Token | License under which the robot asset is distributed. |
| `isaac:source` | String | URL or reference to the original asset source. |
| `isaac:version` | String | Semantic version number of the robot asset. |
| `isaac:changelog` | String[] | Ordered list of change descriptions across asset revisions. |

**Note**

The Links and Joints lists need only contain elements relevant for reporting. The full kinematic tree may contain additional elements not present in these lists.

## Link API

`IsaacLinkAPI` is applied to each body that participates in the robot composition. It acts as a flag indicating that the prim should appear in robot state reporting.

| Attribute | Type | Description |
| --- | --- | --- |
| `isaac:nameOverride` | String | Optional custom name used instead of the prim name when reporting robot state. |

Links are not restricted to rigid bodies. The API can be applied to deformable bodies or other simulation types, though computing robot state from non-rigid links requires custom handling.

All links that belong to the robot must have `IsaacLinkAPI` applied, regardless of whether they appear in the `IsaacRobotAPI` links list.

## Joint API

`IsaacJointAPI` is applied to physics joints that participate in the robot composition. It flags the joint for inclusion and carries DOF ordering information.

| Attribute | Type | Description |
| --- | --- | --- |
| `isaac:nameOverride` | String | Optional custom name used instead of the prim name when reporting robot state. |
| `isaac:physics:DofOffsetOpOrder` | Token[] | Ordered list of degree-of-freedom tokens (`TransX`, `TransY`, `TransZ`, `RotX`, `RotY`, `RotZ`) defining the flattened DOF index ordering. Single-DOF joints (revolute, prismatic) and zero-DOF joints (fixed) do not require this attribute. |

All joints that belong to the robot must have `IsaacJointAPI` applied, regardless of whether they appear in the `IsaacRobotAPI` joints list.

**Note**

In prior revisions, per-axis DOF offset attributes (`isaac:physics:Tr_X:DoFOffset`, etc.) were used instead of the token array. These are deprecated. Use `UpdateDeprecatedJointDofOrder` or `UpdateDeprecatedSchemas` to migrate existing assets.

## Site API

`IsaacSiteAPI` describes points of interest on the robot – tool attachment frames, sensor mount locations, end-effector reference frames, and similar.

| Attribute | Type | Description |
| --- | --- | --- |
| `isaac:Description` | String | Description of the site, such as `"Tool Attachment Point"`. |
| `isaac:forwardAxis` | Token | Axis considered the forward direction of the site (`X`, `Y`, or `Z`). |

Sites are included in the `robotLinks` relationship. They can be placed immediately after their parent link or grouped at the end of the list, controlled by the `sites_last` parameter during population.

**Note**

`IsaacSiteAPI` replaces the deprecated `IsaacReferencePointAPI`. Robots still carrying the old schema will function but emit deprecation warnings. Use `UpdateDeprecatedSchemas` to migrate.

## Named Pose

`IsaacNamedPose` is a typed prim schema (inheriting from `Xform`) that stores a reusable joint configuration for a segment of the robot’s kinematic chain. Each named pose captures the joints between a start link and an end link/site, the corresponding joint values, and the target end-effector transform encoded in the prim’s Xform ops.

Named poses are collected under a `Named_Poses` scope beneath the robot root prim and registered via the `isaac:robot:namedPoses` relationship on `IsaacRobotAPI`. They are created and managed through the [Robot Poser](Robot_Setup.md) UI or programmatically via the `isaacsim.robot.poser` API.

**Relationships**

| Relationship | Description |
| --- | --- |
| `isaac:robot:pose:startLink` | The start link of the kinematic chain covered by this pose. |
| `isaac:robot:pose:endLink` | The end link or site of the kinematic chain. |
| `isaac:robot:pose:joints` | Ordered list of joint prims in the chain between the start and end links. |

**Attributes**

| Attribute | Type | Description |
| --- | --- | --- |
| `isaac:robot:pose:valid` | Bool | Whether the stored pose represents a valid IK solution. |
| `isaac:robot:pose:jointValues` | Float[] | Joint values in USD native units (degrees for revolute, meters for prismatic), ordered to match the `joints` relationship. |
| `isaac:robot:pose:jointFixed` | Bool[] | Per-joint fixed flags. When `True`, the corresponding joint is held constant during IK solving. |

Because `IsaacNamedPose` inherits from `Xform`, its translate and orient ops store the target end-effector pose in the robot’s coordinate frame. Moving the prim in the viewport updates this target, and the [Robot Poser](Robot_Setup.md) can track the prim’s transform in real time to solve IK continuously.

# Composing Robots

Robot compositions are built by applying `IsaacRobotAPI` to each sub-robot’s root prim. The final assembly is achieved by either:

- Adding a sub-robot’s root prim to the parent robot’s links and joints lists, which causes the parent to recursively include the sub-robot’s full kinematic tree.
- Selecting specific links and joints from sub-robots and adding them directly to the parent robot’s lists.

# Applying the Robot Schema

All robots in Isaac Sim’s asset library and those imported through [URDF Importer Extension](Importers_and_Exporters.md) or [MJCF Importer Extension](Importers_and_Exporters.md) have the Robot Schema pre-applied. For robots imported in prior versions or from external sources, the schema must be applied manually.

## Through the GUI

1. Select the root prim of the robot in the Stage panel.
2. In the Properties panel, click the **+ Add** button.
3. Select **Isaac > Robot Schema > Robot API**.

This applies `IsaacRobotAPI` to the root prim and automatically traverses the physics articulation to apply `IsaacLinkAPI` and `IsaacJointAPI` to all discovered bodies and joints.

Properties for each schema appear in the Properties panel under their respective API sections (displayed in purple).

If the robot structure changes over time (for instance, new links or joints are added), either manually apply the individual APIs to new prims, or reapply the Robot API to the root prim to re-run automatic population.

**Note**

When applying the schema, if your asset follows the [Asset Structure](Asset_Structure.md) guidelines, apply it either in the base layer or in a dedicated robot schema layer – not directly in the interface layer. Auto-population requires authored physics, so temporarily add the physics layer as a sublayer during schema application, then remove it before saving.

## Through Code

The following snippet applies the Robot Schema programmatically. Following the [Asset Structure](Asset_Structure.md) guidelines, the schema is authored in a separate layer so it remains independent of other payloads and is easy to update as the schema evolves.

```python
import omni.usd
import pxr
import usd.schema.isaac.robot_schema as rs
from pxr import Sdf, Usd, UsdGeom

stage = omni.usd.get_context().get_stage()
robot_asset_path = "/".join(stage.GetRootLayer().identifier.split("/")[:-1])  # Get the asset path from the stage
robot_asset = ".".join(
    stage.GetRootLayer().identifier.split("/")[-1].split(".")[:-1]
)  # Get the asset name from the stage
schema_asset = f"configuration/{robot_asset}_robot_schema.usda"
edit_layer = Sdf.Layer.FindOrOpen(f"{robot_asset_path}/{schema_asset}")
if not edit_layer:
    edit_layer = Sdf.Layer.CreateNew(f"{robot_asset_path}/{schema_asset}")
# Add sublayer to the stage, but as a relative path, only if not already present
if schema_asset not in stage.GetRootLayer().subLayerPaths:
    stage.GetRootLayer().subLayerPaths.append(schema_asset)
# Make all edits in the edit layer
with pxr.Usd.EditContext(stage, edit_layer):

    default_prim = stage.GetDefaultPrim()

    # Apply the Robot API to the default prim, and auto-populate the Links and Joints lists
    rs.ApplyRobotAPI(default_prim)


edit_layer.Save()
stage.Save()
```

# Editing in the Properties Panel

When a prim with `IsaacRobotAPI` is selected, the Properties panel shows a dedicated **Robot Schema** widget that consolidates the robot metadata, the link/joint relationship lists, and a maintenance toolbar in a single Figma-style layout. The widget is provided by `isaacsim.gui.property` and replaces the generic relationship/attribute editors that previously surfaced these properties.

The widget is split into three collapsible sections.

## Robot Schema (Metadata)

The first collapsible section binds each scalar [Robot API](Omniverse_and_USD.md) attribute to an inline editor.

| Field | Editor | Notes |
| --- | --- | --- |
| **Description** | Text field | Free-form text. Updated on field commit (Enter / focus loss). |
| **License** | Drop-down | Populated from the schema’s `allowedTokens` so only recognized SPDX-style identifiers can be selected. |
| **Namespace** | Text field | Used for component messaging. |
| **Robot Type** | Drop-down with **(Other)** entry | Selecting **(Other)** appends a side text field for typing a custom token; selecting any predefined value clears the override. |
| **Source** | Text field | URL or reference to the original asset. |
| **Version** | Text field | Semantic version string. |
| **Changelog** | Inline editable list with **+** and **−** buttons | New entries are prepended; each entry exposes a remove button. The full list is written back as a USD string array. |

## Robot Joints and Robot Links

The next two sections expose the `isaac:physics:robotJoints` and `isaac:physics:robotLinks` relationships as scrollable, drag-reorderable lists.

Each row shows:

- A numeric index (only for direct children, not for sub-robot rows).
- A grab handle for drag-and-drop reordering. Dragging a row reveals a horizontal drop indicator at the insertion point.
- The target prim’s display name. Hovering shows a tooltip with the full prim path. Double-clicking selects the prim on the stage.
- A trailing remove button that drops the entry from the relationship.

### Adding entries

The **Add Joint** and **Add Link** buttons open a stage prim picker pre-filtered to compatible prims:

- **Add Joint** – shows prims with `IsaacJointAPI` or `IsaacRobotAPI`.
- **Add Link** – shows prims with `IsaacLinkAPI`, `IsaacSiteAPI`, or `IsaacRobotAPI`.

### Sub-robot rows

When a row targets a prim that itself has `IsaacRobotAPI`, a disclosure triangle appears next to the label. Expanding the row displays a read-only, indented preview of that sub-robot’s matching relationship – joints in the joints list, links in the links list. The preview recurses up to four levels deep so deeply nested compositions stay legible.

. Maintenance Toolbar ——————-

Two buttons at the bottom of the widget keep the relationships consistent with the underlying physics articulation and the asset’s layer stack:

| Control | Behavior |
| --- | --- |
| **Re-Calculate Robot Tree** | Calls `RecalculateRobotSchema`: rescans the articulation, appends newly discovered links and joints, and removes invalid targets. Existing valid items keep their order. |
| **Force Update** (checkbox) | When ticked, the next **Re-Calculate Robot Tree** discards the current `robotLinks`/`robotJoints` order and rewrites both relationships from scratch. |
| **Save to Robot Layer** | Calls `SaveRobotSchemaToRobotLayer` to flush the current order to the layer that authors `IsaacRobotAPI`. Other layers (references, attachments, sublayers) are left untouched. A warning is logged if no authoring layer can be located. |

## Other Robot Schema Widgets

Selecting a prim with one of the other Robot Schema APIs surfaces a focused widget for that schema:

- **Robot Link** (`IsaacLinkAPI`) – exposes the optional `isaac:nameOverride` attribute.
- **Robot Joint** (`IsaacJointAPI`) – exposes `isaac:nameOverride`, `isaac:physics:DofOffsetOpOrder`, and the `isaac:actuator` flag.
- **Robot Site** (`IsaacSiteAPI`) – exposes the site description and forward-axis token; available on any `Xformable` prim.

Each widget has a remove button in its header that drops the schema and clears its authored properties. Use the **+ Add** menu’s `Isaac/Robot Schema/...` entries to apply any of these schemas to a new prim.

# Parsing Robot Structure

The robot kinematic tree is derived from the Physics Schema augmented with Robot Schema relationships. Parsing proceeds as follows:

1. Collect links from the `robotLinks` relationship on the `IsaacRobotAPI` prim.
2. Collect joints from the `robotJoints` relationship.
3. Starting from the first link (the base link), perform a breadth-first traversal through joints to connected links, building a tree.

The tree must be acyclic. Joints that would form loops must have their **Exclude from Articulation** attribute set; otherwise, loops are broken arbitrarily during parsing based on visit order.

## Example

1. In the Content Browser, drag a UR10e robot (`Robots/UniversalRobots/ur10e/ur10e.usd`) onto the stage.
2. In the Variant selection menu in the Properties panel, select the Robotiq 2f-140 gripper variant.

1. Open the Script Editor via **Window > Script Editor** and run:

   ```python
   import omni.usd
   from pxr import Usd, UsdGeom
   
   # For legacy reasons, we need to import the schema from the usd.schema.isaac package
   from usd.schema.isaac import robot_schema
   
   stage = omni.usd.get_context().get_stage()
   prim = stage.GetPrimAtPath("/World/ur10e")
   
   
   robot_tree = robot_schema.utils.GenerateRobotLinkTree(stage, prim)
   
   robot_schema.utils.PrintRobotTree(robot_tree)
   ```

   The console output:

   ```c++
   base_link
     shoulder_link
       upper_arm_link
         forearm_link
           wrist_1_link
             wrist_2_link
               wrist_3_link
                 robotiq_base_link
                   left_outer_knuckle
                     left_outer_finger
                     left_inner_finger
                       left_inner_knuckle
                   right_outer_knuckle
                     right_outer_finger
                     right_inner_finger
                       right_inner_knuckle
   ```

Note how the gripper appears in the robot structure even though it is a separate sub-robot composed into the UR10e. Select the UR10e prim on the stage to see how the Robot Lists include `ee_link`.

# Utility Functions

The `isaacsim.robot.schema` extension provides a comprehensive set of utility functions in the `utils` module, accessible via:

```python
from usd.schema.isaac.robot_schema import utils
```

## Traversal and Tree Generation

| Function | Description |
| --- | --- |
| `GenerateRobotLinkTree(stage, robot_link_prim)` | Builds and returns a `RobotLinkNode` tree representing the robot’s kinematic structure. Returns the root node. |
| `GetAllRobotLinks(stage, robot_link_prim, include_reference_points)` | Returns all links of the robot. Retrieves from schema relationships and supplements with any missing links discovered through articulation traversal. |
| `GetAllRobotJoints(stage, robot_link_prim, parse_nested_robots)` | Returns all joints of the robot. Retrieves from schema relationships and supplements with any missing joints from articulation traversal. |
| `GetJointBodyRelationship(joint_prim, bodyIndex)` | Returns the target path for a joint’s body connection (index 0 or 1). Returns `None` if the joint is excluded from articulation. |
| `GetJointPose(robot_prim, joint_prim)` | Returns the joint’s pose as a 4x4 matrix in the robot’s coordinate frame. |
| `GetLinksFromJoint(root, joint_prim)` | Given a tree root and a joint, returns two lists: links before the joint (toward the base) and links after the joint (toward the leaves). |
| `PrintRobotTree(root, indent)` | Prints an indented text representation of the link tree to the console. |

The `RobotLinkNode` class (from `isaacsim.robot.schema.utils`) represents a node in the kinematic tree:

| Attribute | Description |
| --- | --- |
| `prim` | The USD prim for this link. |
| `name` | Prim name (or `None`). |
| `path` | Prim path (or `None`). |
| `parent` | Parent `RobotLinkNode` (`None` for root). |
| `children` | List of child `RobotLinkNode` instances. |

## Schema Population

| Function | Description |
| --- | --- |
| `PopulateRobotSchemaFromArticulation(stage, robot_prim, articulation_prim, *, detect_sites, sites_last)` | Traverses the physics articulation graph via DFS, applies `IsaacLinkAPI` and `IsaacJointAPI` to discovered prims, and writes the ordered `robotLinks` and `robotJoints` relationships. Optionally detects and applies `IsaacSiteAPI` to leaf Xforms under links. |
| `RecalculateRobotSchema(stage, robot_prim, articulation_prim, *, detect_sites, sites_last)` | Similar to `PopulateRobotSchemaFromArticulation` but preserves the existing order of valid items. New links and joints are appended; invalid targets are removed. Use this for incremental updates. |

Both functions accept:

- `detect_sites` (bool): When `True`, child Xforms with no children under each link are detected and have `IsaacSiteAPI` applied automatically.
- `sites_last` (bool): When `False`, detected sites are inserted immediately after their parent link. When `True`, all sites are appended at the end of the links list.

## Site Detection and Management

| Function | Description |
| --- | --- |
| `DetectAndApplySites(stage, robot_prim, *, sites_last)` | Scans all links under a robot for child Xforms that qualify as sites (leaf Xforms with no children, no existing APIs). Applies `IsaacSiteAPI` to each. Returns `(all_sites, sites_by_parent_path)`. |
| `AddSitesToRobotLinks(robot_prim, sites, sites_by_parent, *, sites_last)` | Adds detected sites to the `robotLinks` relationship, either interleaved after their parent link or appended at the end. |

## Validation and Maintenance

| Function | Description |
| --- | --- |
| `ValidateRobotSchemaRelationships(robot_prim)` | Checks all targets in `robotLinks` and `robotJoints`. Returns `(valid_links, invalid_links, valid_joints, invalid_joints)`. |
| `EnsurePrependListForRobotRelationships(robot_prim)` | Rebuilds `robotLinks` and `robotJoints` using USD prepend list operations for correct layering behavior. |
| `RebuildRelationshipAsPrepend(prim, rel_name, targets)` | Low-level helper that rebuilds a single relationship using prepend list operations. |
| `UpdateDeprecatedSchemas(robot_prim)` | Traverses the robot subtree and replaces `IsaacReferencePointAPI` with `IsaacSiteAPI`. Also migrates deprecated per-axis DOF offset attributes on joints. |
| `UpdateDeprecatedJointDofOrder(joint_prim)` | Migrates a single joint’s deprecated per-axis `DoFOffset` attributes to the `DofOffsetOpOrder` token array. Removes the deprecated attributes from the edit layer. |

## Named Pose Query

| Function | Description |
| --- | --- |
| `GetAllNamedPoses(stage, robot_prim)` | Returns all [IsaacNamedPose](Omniverse_and_USD.md) prims registered in the robot’s `namedPoses` relationship. |
| `GetNamedPoseStartLink(named_pose_prim)` | Returns the start link path from the named pose. |
| `GetNamedPoseEndLink(named_pose_prim)` | Returns the end link / site path from the named pose. |
| `GetNamedPoseJoints(named_pose_prim)` | Returns the ordered list of joint paths in the pose’s kinematic chain. |
| `GetNamedPoseJointValues(named_pose_prim)` | Returns the stored joint values array (native USD units). |
| `GetNamedPoseJointFixed(named_pose_prim)` | Returns the per-joint fixed flags array. |
| `GetNamedPoseValid(named_pose_prim)` | Returns whether the stored pose is valid. |

# Kinematics

The `isaacsim.robot.schema` extension includes a pure-Python kinematics stack for forward kinematics, Jacobian computation, and inverse kinematics. These modules are used internally by the [Robot Poser](Robot_Setup.md) and are available for direct use.

```python
from usd.schema.isaac.robot_schema.ik_solver import IKSolver, IKSolverRegistry
from usd.schema.isaac.robot_schema.kinematic_chain import KinematicChain
from usd.schema.isaac.robot_schema.math import Joint, Transform
```

## Math Primitives

The `math` module (`usd.schema.isaac.robot_schema.math`) provides foundational data structures and pure math utilities with no USD stage or simulation dependencies.

**Data structures**

| Class | Description |
| --- | --- |
| `Transform` | Rigid SE(3) transform (translation `t` + quaternion `q` in `[w, x, y, z]` order). Supports composition via `@`, inversion via `inv()`. |
| `Joint` | Single joint in a kinematic chain. Stores the screw axis (`w` for revolute, `v` for prismatic), home pose, joint limits (`lower`, `upper`), an optional trailing tip offset, and the USD `prim_path`. The `exp(q)` method returns the relative transform for a given joint value. |

**Quaternion utilities**

| Function | Description |
| --- | --- |
| `quat_mul(q1, q2)` | Hamilton product of two quaternions. |
| `quat_conj(q)` | Quaternion conjugate. |
| `quat_rotate(q, v)` | Rotate a 3D vector by a unit quaternion. |
| `axis_angle_to_quat(axis, angle)` | Build a unit quaternion from axis-angle representation. |
| `quat_to_matrix(q)` | Convert a unit quaternion to a 3x3 rotation matrix. |

**Linear algebra**

| Function | Description |
| --- | --- |
| `skew(v)` | 3x3 skew-symmetric matrix for cross-product with `v`. |
| `adjoint(T)` | 6x6 adjoint matrix for a rigid transform `T`. |

## Kinematic Chain

The `kinematic_chain` module (`usd.schema.isaac.robot_schema.kinematic_chain`) provides the `KinematicChain` class that caches the robot’s kinematic tree and builds an ordered joint chain between a start and end prim for FK and IK computation.

| Method / Property | Description |
| --- | --- |
| `KinematicChain(stage, robot_prim, start_prim, end_prim)` | Constructor. Builds the kinematic tree once and extracts the joint chain between the two prims. `start_prim` and `end_prim` are optional; when omitted the cached tree is available for teleport operations without IK. |
| `compute_fk(q)` | Compute end-effector FK for joint configuration `q`. Returns `(Transform, per_joint_transforms)`. |
| `compute_fk_and_jacobian(q)` | Fused single-pass FK and spatial Jacobian computation. Returns `(Transform, 6xN Jacobian)`. |
| `read_joint_states()` | Read current USD joint state for the chain joints. Returns a dict of prim-path to value (radians or meters). |
| `teleport(joint_dict)` | Apply joint values by propagating FK body transforms through the kinematic tree. For use when simulation is stopped. |
| `teleport_anchored(joint_dict)` | Apply joint values while keeping a fixed prim’s world position unchanged. Handles backward (child-to-parent) joints by rigidly correcting the robot after FK propagation. |
| `joints` | Ordered list of `Joint` objects in the chain. |
| `tree_root` | Cached kinematic tree root node. |

## IK Solver Interface

The `ik_solver` module (`usd.schema.isaac.robot_schema.ik_solver`) defines an abstract solver interface and a global registry.

| Class / Function | Description |
| --- | --- |
| `IKSolver` | Abstract base class. Subclasses implement `solve(chain, target, q0, **kwargs)` returning joint values that achieve the target pose. |
| `IKSolverRegistry.register(name, solver_cls, *, default)` | Register an IK solver class under the given name. Set `default=True` to make it the default solver. |
| `IKSolverRegistry.get(name)` | Return a new instance of the solver registered under the given name. `None` returns the default solver. |
| `IKSolverRegistry.available()` | List all registered solver names. |
| `pose_error(Td, T)` | Compute 6-DOF pose error between desired and actual transforms. Returns a 6-vector `[rot_x, rot_y, rot_z, pos_x, pos_y, pos_z]`. |

Custom IK solvers can be registered at import time and used by the Robot Poser by passing their name to the `solver_name` parameter.

## Levenberg-Marquardt Solver

The `lm_ik` module (`usd.schema.isaac.robot_schema.lm_ik`) provides the default IK solver registered as `"lm"`. It implements Levenberg-Marquardt optimization with adaptive damping, joint-limit clamping, null-space bias toward joint mid-range, and per-joint fixed masks.

| Parameter | Default | Description |
| --- | --- | --- |
| `lam` | `1e-3` | Initial LM damping factor. Adapts automatically: shrinks on progress, grows on overshoot. |
| `iters` | `30` | Maximum iterations. |
| `tol` | `1e-6` | Convergence tolerance on the weighted cost. |
| `w_rot` | `1.0` | Weight on rotational error components. |
| `w_pos` | `1.0` | Weight on positional error components. |
| `max_step` | `0.5` | Maximum joint-space step per iteration (prevents wild jumps). |
| `null_space_bias` | `0.05` | Strength of null-space bias toward joint mid-range. Helps escape singular configurations. |
| `joint_fixed` | `None` | Boolean mask of chain length. `True` locks that DOF (Jacobian column zeroed). |

# Named Pose CRUD

The `isaacsim.robot.poser` extension provides higher-level CRUD and I/O operations for [IsaacNamedPose](Omniverse_and_USD.md) prims. These functions build on the [Kinematic Chain](Omniverse_and_USD.md) and IK solver to create, retrieve, apply, and export named poses.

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
| `store_named_pose(stage, robot_prim, pose_name, pose_result)` | Creates an `IsaacNamedPose` prim, writes joint values, relationships, and the target Xform, and registers it in the robot’s `namedPoses` relationship. |
| `get_named_pose(stage, robot_prim, pose_name)` | Retrieves a stored pose as a `PoseResult` dataclass. |
| `list_named_poses(stage, robot_prim)` | Returns the names of all named poses on the robot. |
| `delete_named_pose(stage, robot_prim, pose_name)` | Removes the pose prim and its entry from the `namedPoses` relationship. |
| `apply_pose_by_name(stage, robot_prim, pose_name)` | Applies a stored pose to the robot. Teleports when simulation is stopped; drives via joint targets when running. |
| `export_poses(stage, robot_prim, filepath)` | Exports all named poses to a JSON file. |
| `import_poses(stage, robot_prim, filepath)` | Imports named poses from a JSON file and stores them on the robot. |

**Note**

`pose_name` is sanitized via `pxr.Tf.MakeValidIdentifier()` before being used as a prim name. Characters outside ASCII `[A-Za-z0-9_]` are replaced with `_`, and a leading `_` is prepended when the input would otherwise start with a digit. Distinct inputs that sanitize to the same identifier (for example `"home:v2"` and `"home/v2"`) refer to the same stored pose; `store_named_pose` logs a warning when this overwrites an existing pose.

For interactive authoring of named poses, see the [Robot Poser](Robot_Setup.md) documentation.

The `isaacsim.robot.schema` extension provides a comprehensive set of utility functions in the `utils` module, accessible via:

```python
from usd.schema.isaac.robot_schema import utils
```

## Traversal and Tree Generation

| Function | Description |
| --- | --- |
| `GenerateRobotLinkTree(stage, robot_link_prim)` | Builds and returns a `RobotLinkNode` tree representing the robot’s kinematic structure. Returns the root node. |
| `GetAllRobotLinks(stage, robot_link_prim, include_reference_points)` | Returns all links of the robot. Retrieves from schema relationships and supplements with any missing links discovered through articulation traversal. |
| `GetAllRobotJoints(stage, robot_link_prim, parse_nested_robots)` | Returns all joints of the robot. Retrieves from schema relationships and supplements with any missing joints from articulation traversal. |
| `GetJointBodyRelationship(joint_prim, bodyIndex)` | Returns the target path for a joint’s body connection (index 0 or 1). Returns `None` if the joint is excluded from articulation. |
| `GetJointPose(robot_prim, joint_prim)` | Returns the joint’s pose as a 4x4 matrix in the robot’s coordinate frame. |
| `GetLinksFromJoint(root, joint_prim)` | Given a tree root and a joint, returns two lists: links before the joint (toward the base) and links after the joint (toward the leaves). |
| `PrintRobotTree(root, indent)` | Prints an indented text representation of the link tree to the console. |

The `RobotLinkNode` class (from `isaacsim.robot.schema.utils`) represents a node in the kinematic tree:

| Attribute | Description |
| --- | --- |
| `prim` | The USD prim for this link. |
| `name` | Prim name (or `None`). |
| `path` | Prim path (or `None`). |
| `parent` | Parent `RobotLinkNode` (`None` for root). |
| `children` | List of child `RobotLinkNode` instances. |

## Schema Population

| Function | Description |
| --- | --- |
| `PopulateRobotSchemaFromArticulation(stage, robot_prim, articulation_prim, *, detect_sites, sites_last)` | Traverses the physics articulation graph via BFS, applies `IsaacLinkAPI` and `IsaacJointAPI` to discovered prims, and writes the ordered `robotLinks` and `robotJoints` relationships. Optionally detects and applies `IsaacSiteAPI` to leaf Xforms under links. |
| `RecalculateRobotSchema(stage, robot_prim, articulation_prim, *, detect_sites, sites_last)` | Similar to `PopulateRobotSchemaFromArticulation` but preserves the existing order of valid items. New links and joints are appended; invalid targets are removed. Use this for incremental updates. |

Both functions accept:

- `detect_sites` (bool): When `True`, child Xforms with no children under each link are detected and have `IsaacSiteAPI` applied automatically.
- `sites_last` (bool): When `False`, detected sites are inserted immediately after their parent link. When `True`, all sites are appended at the end of the links list.

## Site Detection and Management

| Function | Description |
| --- | --- |
| `DetectAndApplySites(stage, robot_prim, *, sites_last)` | Scans all links under a robot for child Xforms that qualify as sites (leaf Xforms with no children, no existing APIs). Applies `IsaacSiteAPI` to each. Returns `(all_sites, sites_by_parent_path)`. |
| `AddSitesToRobotLinks(robot_prim, sites, sites_by_parent, *, sites_last)` | Adds detected sites to the `robotLinks` relationship, either interleaved after their parent link or appended at the end. |

## Validation and Maintenance

| Function | Description |
| --- | --- |
| `ValidateRobotSchemaRelationships(robot_prim)` | Checks all targets in `robotLinks` and `robotJoints`. Returns `(valid_links, invalid_links, valid_joints, invalid_joints)`. |
| `EnsurePrependListForRobotRelationships(robot_prim)` | Rebuilds `robotLinks` and `robotJoints` using USD prepend list operations for correct layering behavior. |
| `RebuildRelationshipAsPrepend(prim, rel_name, targets)` | Low-level helper that rebuilds a single relationship using prepend list operations. |
| `UpdateDeprecatedSchemas(robot_prim)` | Traverses the robot subtree and replaces `IsaacReferencePointAPI` with `IsaacSiteAPI`. Also migrates deprecated per-axis DOF offset attributes on joints. |
| `UpdateDeprecatedJointDofOrder(joint_prim)` | Migrates a single joint’s deprecated per-axis `DoFOffset` attributes to the `DofOffsetOpOrder` token array. Removes the deprecated attributes from the edit layer. |

# Asset Structure

Following the guidelines for [Asset Structure](Asset_Structure.md), apply the Robot Schema on a separate layer and load it as a sublayer on the robot asset. This keeps the schema isolated from physics and geometry payloads, making it straightforward to update as the schema evolves across releases.

---

<!-- page: omniverse_usd/sensor_schema | Sensor Schema -->

# Sensor Schema

The Sensor Schema extends OpenUSD with typed prim schemas for the physics-based sensors in Isaac Sim. All sensor schemas inherit from a common `IsaacBaseSensor` base class and are defined in the `isaacsim.robot.schema` extension alongside the [Robot Schema](Omniverse_and_USD.md).

The schema source lives in `source/extensions/isaacsim.robot.schema/sensor_schema/SensorSchema.usda`.

## Base Sensor

`IsaacBaseSensor` is the abstract base class for all typed sensor prims. It inherits from `Xformable`, so every sensor has a position and orientation on the stage.

| Attribute | Type | Description |
| --- | --- | --- |
| `enabled` | Bool | Set to `True` to enable this sensor, `False` to disable. |

## Contact Sensor (`IsaacContactSensor`)

`IsaacContactSensor` measures contact forces between the prim it is attached to and other prims in the scene. It inherits from `IsaacBaseSensor`.

See [Contact sensor](Sensors.md) for usage documentation.

| Attribute | Type | Description |
| --- | --- | --- |
| `threshold` | Float2 | Min and max force detected by this sensor, in (kg) * (stage length unit) / (second)^2. |
| `radius` | Float | Radius of the contact sensor sphere, in stage length units. A value of `-1` uses the prim’s collision geometry. |
| `color` | Float4 | Color of the contact sensor visualization sphere (R, G, B, A). |
| `sensorPeriod` | Float | **Deprecated** since `isaacsim.robot.schema` 6.2.0. Only used by the deprecated `isaacsim.sensors.physx` extension. Time between measurements in simulator seconds. |

## IMU Sensor (`IsaacImuSensor`)

`IsaacImuSensor` measures linear acceleration, angular velocity, and orientation of the prim it is attached to. It inherits from `IsaacBaseSensor`.

See [IMU sensor](Sensors.md) for usage documentation.

| Attribute | Type | Description |
| --- | --- | --- |
| `sensorPeriod` | Float | **Deprecated** since `isaacsim.robot.schema` 6.2.0. Only used by the deprecated `isaacsim.sensors.physx` extension. Time between measurements in simulator seconds. |
| `linearAccelerationFilterWidth` | Int | Number of linear acceleration measurements used in the rolling average filter. |
| `angularVelocityFilterWidth` | Int | Number of angular velocity measurements used in the rolling average filter. |
| `orientationFilterWidth` | Int | Number of orientation measurements used in the rolling average filter. |

## Raycast Sensor (`IsaacRaycastSensor`)

`IsaacRaycastSensor` is a physics-raycast-based sensor with explicit per-ray origin offsets, direction vectors, and optional time offsets. It inherits from `IsaacBaseSensor` and is used by the `isaacsim.sensors.experimental.physics` extension.

See [Physics raycast sensor](Sensors.md) for usage documentation.

Origins and directions are specified in the sensor prim’s local coordinate frame. At each physics step the sensor’s world transform is computed from the current rigid-body pose, optionally extrapolated forward using linear/angular velocity when a non-zero `rayTimeOffset` is specified. Each ray’s local origin and direction are then transformed into world space for the raycast.

All attributes are read once when the sensor is first evaluated after simulation starts. Changing attribute values while the simulation is playing has no effect; stop and restart the simulation to pick up changes.

| Attribute | Type | Description |
| --- | --- | --- |
| `numRays` | UInt | Number of rays cast by this sensor. `rayOrigins` and `rayDirections` must each have exactly this many elements. |
| `minRange` | Float | Minimum detection range in stage length units. Rays start at `origin + direction * minRange`. |
| `maxRange` | Float | Maximum detection range in stage length units. |
| `rayOrigins` | Float3[] | Per-ray origin translations in the sensor’s local coordinate frame. |
| `rayDirections` | Float3[] | Per-ray cast direction vectors in the sensor’s local coordinate frame. Vectors are normalized before use. |
| `rayTimeOffsets` | Float[] | Per-ray time offsets in seconds. When provided, only rays whose time offsets fall within the current physics step’s time window are fired. The sweep period equals `max(rayTimeOffsets)`. If empty, all rays fire every step. |
| `outputFrameOfReference` | Token | Coordinate frame for hit positions and normals: `SENSOR` (default) or `WORLD`. |
| `reportHitPrimPaths` | Bool | When `True`, the sensor reading includes the USD prim path of each hit surface. |

## Deprecated Sensor Schemas

The following sensor schemas are defined in `SensorSchema.usda` but are deprecated:

- **IsaacLightBeamSensor** – Deprecated since `isaacsim.robot.schema` 6.2.0. Use `IsaacRaycastSensor` with `isaacsim.sensors.experimental.physics` instead. See [Migrating to the physics raycast sensor](Sensors.md).

The `IsaacRtxLidarSensorAPI` and `IsaacRtxRadarSensorAPI` are applied API schemas for the RTX sensor pipeline and are not physics-based sensors. See [RTX Sensors](Sensors.md) for RTX sensor documentation.

---

<!-- page: omniverse_usd/omniverse_tools | Commands -->

# Commands

You can run many of the UI commands through `omni.kit.commands.execute("CommandName", args)`. To find a list of available commands, and what args to use, open **Window > Commands**, then click on `Search Commands`. On the window that appears, you will find an extensive list of all the commands available, and their respective documentation. Each command comes from a source Extension, and enabling/disabling extensions will change the list of available commands.

More information can be found [Command History](https://docs.omniverse.nvidia.com/extensions/latest/ext_command-history.html)

# Registered Actions

An action is a pre-defined sequence of API and/or UI commands. Open the **Utilities > Registered Actions** to see a list of all the registered actions. The actions are registered by the extensions, and enabling/disabling extensions will change the list of available actions. Double clicking on the action name will execute the action.

You can also call these functions from Python scripts when using the `onclick_action` variable.

You can create your own actions using [Kit Action API](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/latest/guide/extensions_api.html#actions-api):

```python
import omni.kit.actions.core

extension_id = "my.extension"
action_name = "my_action"
action_function_callable = lambda: None

action_registry = omni.kit.actions.core.get_action_registry()
action_registry.register_action(
    extension_id,
    action_name,
    action_function_callable,
)

# deregistered action at extension shutdown
action_registry.deregister_action(
    extension_id,
    action_name,
)
```
