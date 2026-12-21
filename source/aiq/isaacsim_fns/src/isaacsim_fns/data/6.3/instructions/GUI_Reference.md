# GUI Reference

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- GUI
- Create Menu
- Replicator menu
- Where Kit menu items appear in Isaac Sim
- Preferences
- Selection Modes
- Layout Templates

<!-- page: gui/index | GUI -->

# GUI

Developer Reference

The GUI interface provides access to most of the tools available in Isaac Sim. Here are the frequently used general tools in Isaac Sim. Many additional GUI-based tools can also be found [Omniverse Extension Documentations](https://docs.omniverse.nvidia.com/extensions/latest/ext_core.html).

- [User Interface Reference](User_Interface_Reference.md)
- [Keyboard Shortcuts Reference](Keyboard_Shortcuts_Reference.md)
- [Create Menu](GUI_Reference.md)
- [Replicator menu](GUI_Reference.md)
- [Preferences](GUI_Reference.md)
- [Selection Modes](GUI_Reference.md)
- [Browsers](Browsers.md)

## GUI Extensions Used in Isaac Sim

These items link to GUI elements that are extensions that are maintained by other products:

- [Opening Page](User_Interface_Reference.md)
- [Viewport](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_viewport.html)
- [Extension Manager](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_extension-manager.html)
- [Stage](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_stage.html)
- [Property Window](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_property-panel.html)
- [Script Editor](https://docs.omniverse.nvidia.com/extensions/latest/ext_script-editor.html)
- [Layers](https://docs.omniverse.nvidia.com/extensions/latest/ext_core/ext_layers.html)
- [Console](https://docs.omniverse.nvidia.com/extensions/latest/ext_console.html)
- [Layout Templates](GUI_Reference.md)

---

<!-- page: gui/menu_create | Create Menu -->

# Create Menu

Developer Reference

This table outlines the common things needed for scene creation and layout in Isaac Sim under the Create tab.

| Menu Items | Action |
| --- | --- |
| Light | Create custom Lights. See the Lighting docs for details. |
| Camera | Add Cameras to the stage. |
| Material | Create Omniverse Materials based on templates. |
| Physics | See the [Physics](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/index.html) docs for details. |
| Sensors | Adds [cameras](Sensors.md) and [RTX-based](Sensors.md), [PhysX-based](Sensors.md), or [physics-based](Sensors.md) sensors to the Stage. |
| Robots | Adds different robots to the Stage. |
| Environments | Adds different environments to the Stage. |
| April Tag | Adds [April Tag Asset](Isaac_Sim_Assets.md) to the Stage. |

---

<!-- page: gui/menu_replicator | Replicator menu -->

# Replicator menu

Developer Reference

Use **Tools > Replicator** to generate, visualize, and record synthetic data with [Replicator](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator.html). Entries depend on the enabled extensions.

| Menu item | Action |
| --- | --- |
| **Semantics Schema Editor** | Add semantic information. See [Semantics Schema Editor](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/semantics_schema_editor.html). |
| **Synthetic Data Recorder** | Configure and record synthetic data. See [Synthetic Data Recorder](Synthetic_Data_Generation.md). |
| **Replicator YAML** | Generate datasets from YAML configurations. See [Replicator YAML Manual](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/yaml_manual.html#replicator-yaml-manual). |
| **Preview** | Run one randomization iteration without writing data. Available when the orchestrator is stopped. |
| **Play Controls** | Show or hide the **Orchestrator Play Controls** window. The check mark indicates that the window is open. |

**Preview** and **Play Controls** appear under the **Orchestrator** separator in the Replicator menu. The separator is a section label. **Preview** remains a one-shot action; its indicator is active only while the preview runs.

## Play controls

Open **Tools > Replicator > Play Controls** to control the Replicator orchestrator. The window replaces the separate **Start**, **Pause**, **Resume**, **Step**, and **Stop** menu actions.

| Button | Behavior |
| --- | --- |
| **Step Back** | Disabled because the Replicator orchestrator does not support stepping backward. |
| **Play / Pause** | Click the triangle to start or resume. While running, the triangle changes to pause bars; click them to pause. When paused, the triangle returns so you can resume. |
| **Stop** | Click the square to stop. The square turns blue when stopped, and the Play / Pause button returns to a triangle. |
| **Step Forward** | Run one Replicator iteration and pause. If running, pause first and then step. Configured writers can write data during this iteration. |

Load or create a Replicator setup before clicking **Play**. Play is disabled when the stage has no Replicator graph. Opening the controls does not create a graph or a `/Replicator` scope. Replicator setup scripts and operations such as **Step Forward** can initialize this infrastructure, including an SDG pipeline graph, to evaluate randomizations and capture data.

## Replicator and simulation controls

Use the main vertical [toolbar](User_Interface_Reference.md) to play, pause, or stop the simulation timeline for physics and animation. Use **Orchestrator Play Controls** to run Replicator randomizations and synthetic data capture. Data is written only when writers are configured; **Preview** does not write data.

Isaac Sim enables Replicator’s **Capture On Play** setting by default, which connects simulation playback to configured Replicator capture through Kit’s existing integration. The controls display the orchestrator’s reported state. Use the square **Stop** button in **Orchestrator Play Controls** to stop Replicator. When Capture On Play is enabled, this also stops the simulation timeline. Disabling Capture On Play allows Replicator capture to be controlled independently of simulation playback.

---

<!-- page: gui/reference_menu_relocations | Where Kit menu items appear in Isaac Sim -->

# Where Kit menu items appear in Isaac Sim

Developer Reference

Isaac Sim uses the `isaacsim.gui.menu` extension to organize selected menu entries differently from stock Kit applications. For example, an extension can register **Window > Animation > Retargeting** in Kit, while Isaac Sim displays it as **Tools > Animation > Retargeting**.

Use this table when documentation for a Kit extension names a path that differs in Isaac Sim. The table reflects entries relocated by `isaacsim.gui.menu`. Visible entries depend on which extensions are enabled.

## Relocated menu items

| Path in stock Kit | Path in Isaac Sim |
| --- | --- |
| `Create > AOV` | `Create > Arbitrary Output Variables (AOV)` |
| `Create > Light` | `Create > Lights` |
| `Create > Material` | `Create > Materials` |
| `Create > Visual Scripting` | `Create > Graphs` |
| `File > Collect As...` | `File > Collect and Save As...` |
| `File > URDF Exporter` | `File > Export to URDF` |
| `Replicator > Preview` | `Tools > Replicator > Preview` |
| `Tools > Animation > Convert > USD TimeSample to Curves` | `Tools > Animation > Timesamples to Curves` |
| `Tools > Animation > Curve Processing > Simplify Curve` | `Tools > Animation > Simplify Animation Curve` |
| `Tools > Variants > Variant Editor` | `Tools > USD > Variant Editor` |
| `Tools > Variants > Variant Presenter` | `Tools > USD > Variant Presenter` |
| `Window > Actions` | `Utilities > Registered Actions` |
| `Window > Animation > Retargeting` | `Tools > Animation > Retargeting` |
| `Window > Animation > Stage Recorder` | `Tools > Animation > Stage Recorder` |
| `Window > Browsers > Examples` | `Window > Browsers > Omniverse Examples` |
| `Window > Content` | `Window > Browsers > Content` |
| `Window > Fullscreen Mode` | `Layouts > Fullscreen Mode` |
| `Window > Layout > Load Layout...` | `Layouts > Load Layout` |
| `Window > Layout > Save Layout...` | `Layouts > Save Layout` |
| `Window > Main ToolBar` | `Tools > Main ToolBar` |
| `Window > Physics > Character Controller` | `Tools > Physics > PhysX Character Controller` |
| `Window > Physics > Collision Groups Filtering Matrix` | `Tools > Physics > Collision Groups Filtering Matrix` |
| `Window > Physics > Debug` | `Utilities > Physics Debugger` |
| `Window > Physics > Demo Scenes` | `Window > Browsers > Physics Examples` |
| `Window > Physics > Settings` | `Window > Physics Stage Settings` |
| `Window > Profiler` | `Utilities > Profiler` |
| `Window > UI Toggle Visibility` | `Layouts > UI Toggle Visibility` |
| `Window > USD Paths` | `Tools > USD > USD Paths` |
| `Window > Visual Scripting > Action Graph` | `Window > Graph Editors > Action Graph` |
| `Window > Visual Scripting > Generic Graph` | `Window > Graph Editors > Generic Graph` |
| `Window > Visual Scripting > Toolkit` | `Utilities > OmniGraph Tool Kit` |
| `Window > Warp > Sample Scenes` | `Window > Browsers > Warp Sample Scenes` |

## Menu section labels

Labeled separators group related items within a menu. They do not open submenus.

- **Window > Browsers** groups **Omniverse Examples**, **Physics Examples**, **Robotics Examples**, and **Warp Sample Scenes** under the **Examples** separator. For example, open **Window > Browsers > Robotics Examples** directly.
- **Tools > Robotics** groups asset tools under **Asset Editors** and controller shortcuts under **OmniGraph Controllers**. Select tools directly from Robotics, for example **Tools > Robotics > Gain Tuner** or **Tools > Robotics > Differential Controller**.

Available entries depend on the enabled extensions. Window entries show a check mark while their window is open; closing the window clears its check mark.

## Menu entries Isaac Sim does not show

The Isaac Sim menu layout intentionally excludes these registered entries from the rendered menu bar.

- `Help > Developers Manual`
- `Help > Discover Kit SDK`
- `Profiler > Profile Startup (Restart)`
- `Profiler > Start\Stop`
- `Replicator`
- `Replicator > Capture On Play`
- `Replicator > Pause`
- `Replicator > Resume`
- `Replicator > Start`
- `Replicator > Starting...`
- `Replicator > Step`
- `Replicator > Stop`
- `Replicator > Stopping...`

Use **Tools > Replicator > Play Controls** for start, pause, resume, step, and stop operations. See [Play controls](GUI_Reference.md).

**Note**

These changes come from the `isaacsim.gui.menu` extension. For other entries, consult the extension’s documentation and the enabled extensions. See also [Menu Bar](User_Interface_Reference.md).

---

<!-- page: gui/preferences | Preferences -->

# Preferences

Developer Reference

The Preferences panel is found under `Edit > Preferences` and hosts a list of settings that are applicable to the current app. Here we list the most commonly modified ones. These settings apply to the entire application and are not stored with individual USD stages.

## Audio

There are some application preferences that can help to control the behavior of audio output globally in Omniverse USD Composer. These preferences affect all USD stages loaded in Omniverse USD Composer. These settings are not stored as part of the USD stage. The app preferences window can be opened by going to the **Edit** menu and choosing **Preferences**. The audio preferences can be found by selecting **Audio** in the sections list on the left.

### Audio Output

Input and Output device preferences.

| Option | Description |
| --- | --- |
| Output Device | Displays a drop-down box containing the names of all audio output devices connected to the system. This may be used to select the desired device for output in Omniverse USD Presenter. This affects output for the main USD stage and all UI audio. Once a device is selected from the list, the **Apply** button must be pushed to accept the change. Changing both this setting and the speaker configuration below will cause the output of all open audio contexts to be changed. If the state of devices attached to the system has changed recently (that is: a new device was connected or a device was disconnected from the system), the **Refresh** button can be used to collect the new device list. By default, the system’s default output device will be chosen. If the selected device is disconnected from the system between launches of Omniverse USD Presenter or the device list changes between launches, the previously selected device will attempt to be found first on the next launch. If it is still attached to the system, it will be used. If it could not be found in the device list, the system’s default output device will be used instead. |
| Input Device | Displays a drop-down box containing the names of all audio input devices connected to the system. This may be used to select the desired device to use for recording in Omniverse View. This affects input for all USD stages. Once a device is selected from the list, the **Apply** button must be pushed to accept the change. The input device is unaffected by the “Speaker Configuration” setting. If the state of devices attached to the system has changed recently (that is: a new device was connected or a device was disconnected from the system), the **Refresh** button can be used to collect the new device list. By default, the system’s default input device will be chosen. If the selected device is disconnected from the system between launches of Omniverse USD Presenter or the device list changes between launches, the previously selected device will attempt to be found first on the next launch. If it is still attached to the system, it will be used. If it could not be found in the device list, the system’s default output device will be used instead. |
| Speaker Configuration | Sets the speaker configuration to use for output. All configurations are supported regardless of the device’s capabilities (that is: a 5.1 configuration is still supported on a stereo device). In the case the output mode is not directly supported by the selected device, the final output of the audio system will be down-mixed to the device’s preferred configuration. As much of the original stream as is possible will be preserved in the down-mixed output. If the “auto-detect” configuration is selected, the output will try to match the device’s preferred format. Note that this could result in extra processing requirements on some devices due to the larger number of speaker channels. The **Apply** button must be pushed (or Omniverse USD Composer relaunched) after changing this setting for this to take effect. The **Refresh** button refreshes the device lists for audio input and output. If a new device is connected to the system or an existing device is removed, pushing this button will refresh the device lists to reflect the new device sets for both input and output. Note: this button may disappear in the future in favor of auto-detecting system device changes. |
| Apply | Applies all changes to the audio input and output device selections. This will have no effect if none of the options have changed. However, if a device is in use at the time (that is: actively recording audio or actively playing audio in a stage), this could result in a brief interruption in audio. It is best to ensure that all audio recording and playback has been stopped before pushing this button. |

### Audio Parameters

| Option | Description |
| --- | --- |
| Auto Stream Threshold | Defines the asset size at which the audio system will decide to stream a compressed audio asset instead of decompress it into memory. This threshold is expressed in kilobytes. If this is set to zero the auto-streaming feature will be disabled. If this is set to any larger value, any compressed audio asset with a decompressed size larger than this threshold will be streamed from the original compressed object instead of being decompressed. The benefit of this is lower memory usage and faster asset loading. However, streaming sounds do require slightly more processing time. The default value is 0KB. |

### Audio Player Parameters

| Option | Description |
| --- | --- |
| Auto Stream Threshold | Defines the asset size at which the audio player will decompress a compressed asset on-the-fly during playback instead of decompressing it into memory on load. This has the benefit of using less memory and allowing playback to start sooner (for large assets at least). This threshold is expressed in kilobytes. If set to zero, all assets will be decompressed before playing. If set to a non-zero value, any compressed asset with a decompressed size larger than this value will be decompressed as it plays. This defaults to 256KB. |
| Close Audio Player on Stop | Determines whether the audio player will close on its own once the first playback of a sound completes. This is useful when previewing large numbers of audio assets from the content browser. If this option is left unchecked, the audio player window will remain open after playback completes. This defaults to unchecked. |

### Volume Levels

Adjust volume properties of sounds.

| Option | Description |
| --- | --- |
| Master Volume | Defines the master volume level for all audio output. All other volume levels are effectively multiplied by this volume level to get the final overall volume. Setting this to 0.0 will result in silence (though audio data will still be fully processed). Setting this to 1.0 will be full volume. The volume level changes linearly across this range. This defaults to 1.0. If the selected device is disconnected from the system between launches or the device list changes between launches, the previously selected device will attempt to be found first on the next launch. If it is still attached to the system, it will be used. If it could not be found in the device list, the system’s default output device will be used instead. |
| USD Volume | Defines the volume level to be used by all audio for the USD stage audio output. This affects all spatial and non-spatial sounds. Setting this to 0.0 will result in silence (though audio data will still be fully processed). Setting this to 1.0 will be full volume. The volume level changes linearly across this range. This defaults to 1.0. |
| Spatial Voice Volume | Defines the volume level to be used for all spatial sounds in the USD stage. This volume level is effectively multiplied by the “USD Volume” level setting as well before output to get the final volume level for spatial sounds. Setting this to 0.0 will result in silence (though audio data will still be fully processed). Setting this to 1.0 will be full volume. The volume level changes linearly across this range. This defaults to 1.0. |
| Non-spatial Voice Volume | Defines the volume level to be used for all non-spatial sounds in the USD stage. This volume level is effectively multiplied by the “USD Volume” level setting as well before output to get the final volume level for non-spatial sounds. Setting this to 0.0 will result in silence (though audio data will still be fully processed). Setting this to 1.0 will be full volume. The volume level changes linearly across this range. This defaults to 1.0. |
| UI Audio Volume | Defines the volume level to be used for all UI audio sounds in Omniverse USD Presenter. Setting this to 0.0 will result in silence (though audio data will still be fully processed). Setting this to 1.0 will be full volume. The volume level changes linearly across this range. This defaults to 1.0. |

### Debug

Sound debugging options.

| Option | Description |
| --- | --- |
| Stream Dump Filename | Defines the filename to be used when dumping the USD stage audio output to file. This will be written out in WAVE file format regardless of the extension on the filename. The channel count and data format will match the current output device’s selected channel count and format. This file will be written to disk as audio is played and will always try to remain within a few milliseconds of audio away from what is playing on the device (as close as possible). The output file must be on a local file volume. Sending output to an Omniverse location is not supported. Once stream dumping is enabled, the output file will be created and it will be written to as new audio data is produced. The output will continue until stream dumping is disabled or The Omniverse App is exited. The default value for this setting is an empty string. Note that as long as this feature is left enabled, data will continue to be written to the output file. Since this is written as uncompressed data, this file will tend to grow rather quickly. For example, a 48KHz stereo floating point signal will write approximately 22MB per minute. For this reason, the “Enable Stream Dump” setting is not persistent in this Omniverse app’s user configuration. It will always be off when the Omniverse App launches. |
| Enable Stream Dump | Defines whether stream dumping is currently enabled. As soon as this is enabled and a valid filename is selected in “Stream Dump Filename”, writing to the output file will begin. Stream dumping will continue until this setting is disabled or this Omniverse app is exited. This setting does not persist in this Omniverse app’s user configuration. It will always be disabled on a fresh launch. |

## Capture Screenshot

### Capture Screenshot

| Option | Description |
| --- | --- |
| Path to Save Screenshots | The path where captured screenshots are saved. |
| Capture only 3D viewport | Checked (Default): Will only Capture the Viewport. Unchecked: Captures Interface and Viewport. |

## Datetime Format

### Datetime Format

| Option | Description |
| --- | --- |
| Display Date As | Sets the format of the datetime string in the screenshot filename. MM/DD/YYYY (Default): Month/Day/Year DD.MM.YYYY: Day.Month.Year DD-MM-YYYY: Day-Month-Year YYYY-MM-DD: Year-Month-Day YYYY/MM/DD: Year/Month/Day YYYY.MM.DD: Year.Month.Day |

## Developer

### Throttle Rendering

| Option | Description |
| --- | --- |
| Async Rendering | Toggles asynchronous rendering. This defaults to unchecked. |
| Skip Rendering While Minimized | Toggles skipping rendering while the viewport is minimized. This defaults to unchecked. |
| Yield ‘ms’ while in focus | Sets the amount of time [ms] to yield while the viewport is in focus. This defaults to 0ms. |
| Yield ‘ms’ while not in focus | Sets the amount of time [ms] to yield while the viewport is not in focus. This defaults to 0ms. |
| Enable UI FPS Limit | Limits the Viewport rendering framerate to the specified FPS Limit. This defaults to checked. |
| UI FPS Limit uses Busy Loop | Limits the Viewport rendering framerate with a busy loop. This defaults to unchecked. |
| UI FPS Limit | Sets the framerate in frames per second (FPS) if Set FPS Limit is checked. This defaults to 120 FPS. |

### Mip Mapping in ui.image

| Option | Description |
| --- | --- |
| Generate Mips | Toggles mip mapping in ui.image. This defaults to unchecked. |

## Live

### Join Live

| Option | Description |
| --- | --- |
| Quick Join Enabled | Toggles quick join for live sessions. This defaults to checked. |
| Session List Selection | Selects the live session to join. This defaults to the last session. |

## Material

### Material

| Option | Description |
| --- | --- |
| Binding Strength | Sets the binding strength for the material to be weaker or stronger than descendants. This defaults to weaker than descendants. |

### Render Context Material Network

| Option | Description |
| --- | --- |
| Render Context Material Network | If a UsdShade.Material prim contains definitions for multiple contexts, this list defines the order in which those contexts are selected. |

## Stage

### New Stage

Parameters used to establish new stages when created.

| Option | Description |
| --- | --- |
| Default Up Axis | Sets the default up axis for new stages. This defaults to Z. |
| Default Animation Rate | Sets the default animation rate for new stages. This defaults to 60.0. |
| Default Meters per Unit | Sets the default meters per unit for new stages. This defaults to 1.0. |
| Default Time Code Range | Sets the default time code range for new stages. This defaults to 0.0 to 1000000.0. |
| Default DefaultPrim Name | Sets the default default prim name for new stages. This defaults to World. |
| Interpolation Type | Sets the default interpolation type for new stages. This defaults to Linear. |
| Start with Transform Op on Prim Creation | Toggles enabling a transform op on prim creation for new stages. This defaults to checked. |
| Default Transform Op Type | Sets the default transform op type for new stages. This defaults to `Scale, Orient, Translate`. |
| Default Rotation Order | Sets the default rotation order for new stages. This defaults to ZYX. |
| Default XForm Op Order | Sets the default xform op order for new stages. This defaults to `xformOp:translate, xformOp:orient, xformOp:scale`. |
| Default XForm Precision | Sets the default xform precision for new stages. This defaults to Double. |

### Authoring

| Option | Description |
| --- | --- |
| Keep Prim World Transform when ReParenting | When reparenting a prim, this setting determines if the prim’s world transform is kept, inherited from the parent, or determined manually by the user. This defaults to Inherit Parent Transform. |
| Set Instanceable when Creating Reference | Toggles setting the prim to instanceable when creating a reference. This defaults to unchecked. |
| Transform Gizmo Manipulates Separately | Toggles the transform gizmo manipulating the prim separately or as a group. This defaults to unchecked. |

### Logging

| Option | Description |
| --- | --- |
| Mute USD Coding Error from USD Diagnostic Manager | Toggles muting USD coding errors from the USD Diagnostic Manager. This defaults to unchecked. |

## Template Startup

### New Stage Template

| Option | Description |
| --- | --- |
| Path to User Templates | The path to the user templates. This defaults to `${app_documents}/scripts/new_stage`. |
| Default Template | The default template to use when creating a new stage. This defaults to sunlight. |

## Rendering

### White Mode

| Option | Description |
| --- | --- |
| Material | Sets the material used in White Mode. This defaults to DebugWhite. |
| Exception | Excludes this list of prims from White Mode. This defaults to `GizmoTex, Gizmo, OmniGlass, SunsetSkyMat`. |

---

<!-- page: gui/selection-modes | Selection Modes -->

# Selection Modes

Developer Reference

There are two selection modes in Omniverse: Selection by *type* and selection by *model kind*. Selection by *type* selects as deep in the tree possible and Selection by *model kind* starts at the clicked mesh and searches up the stage tree until it finds a prim of the currently specified *model kind*. A prim’s *type* is set when the prim is created and a prim’s *kind* is a property that can be set by the user in the properties window.

## Changing Selection Mode

To toggle between *type* and *model kind* selection, click on the top-most icon in the toolbar immediately to the right of the viewport as shown below:

**Click on the selection mode button to toggle between *type* and *model kind* selection.**

**Note**

Press T Hot-Key to quickly toggle between selection modes. Press Q Hot-Key to switch to select from a transform mode.

In addition, right clicking the selection mode button displays the selection rollout, which has specific *type* and *kind* options. These options will be explained in the respective *type* and *model kind* subsections.

**Right click on the selection mode button to display *type* and *model kind* selection mode options.**

### Type Selection

The selection toggle button will appear as two grey boxes and one orange box as shown below to indicate *type* selection mode.

**Two grey boxes and one orange box will display in the selection mode toggle button if *type* selection is active.**

While in this mode, clicking on an item in the viewport will select the lowest corresponding item in the stage tree. This will typically be a mesh, but could also be a light or a camera.

After right clicking the selection mode toggle button there are four filtering options for this selection mode: *All Prim Types*, *Meshes*, *Lights* and *Cameras*. *All Prim Types* is selected by default and does not filter the selection. *Meshes*, *Lights* and *Cameras* will filter the selection by the specified *type*.

The prim type is set when a prim is created and cannot be edited; it is inherent to the prim.

**Note**

When in prim mode, you can select a parent group by selecting the containment outline (bounding box).

### Model Kind Selection

The selection toggle button will appear as a single grey box as shown below to indicate *model kind* selection mode.

**A single grey box will display in the selection mode toggle button if *model kind* selection is active.**

While in this mode, clicking on an item in the viewport will start with the deepest item in the stage tree (what *type* mode would have selected) and then search up the tree for the first prim of the corresponding *kind*. The *Kind* is an attribute which can be set in the properties pane for any prim.

After right clicking the selection mode toggle button there are five filtering options for this selection mode: *All Model Kinds*, *Assembly*, *Group*, *Component* and *Subcomponent*. *All Model Kinds* is selected by default and will simply select the first prim with any *Kind* set. *Assembly*, *Group*, *Component* and *Subcomponent* will each navigate up the tree until encountering a prim of the specified *kind*.

So, a user can allow for sophisticated hierarchical group selection by purposefully choosing *Model Kind* selection filters and setting the *kind* attribute throughout their stage structure.

---

<!-- page: gui/layouts | Layout Templates -->

# Layout Templates

Developer Reference

As you explore and use Isaac Sim tools, you may find yourself having preferences in how your windows and tools are arranged. We offers layout templates and the ability to save custom GUI layouts to be loaded later. The **Layouts** menu is located in the top navigation bar, and the predefined layouts are listed under **Templates**.

The predefined layouts in the **Layouts** menu both opens up the frequently used tools for a specific usecase and arranges them in a way that is most convenient.

1. **Default**: for general use
2. **Visual Scripting**: for usecases that frequently opens OmniGraph Editors (e.g. ROS)
3. **Replicator**: opens and arranges the frequently used Replicator tools, such as the Semantic Schema Editor, Synthetic Data Recorder, and Script Editor
4. **Occupancy Map Generation**: opens the Occupancy Map window, as well as an additional viewport with the top-down view of the scene
5. **Action and Event Data Generation** [[1]](GUI_Reference.md): opens and arranges the frequently used Action and Event Data Generation tools, such as Actor SDG, Object SDG, and Camera Placement.

[[1](GUI_Reference.md)]

visible only when relevant extensions are enabled.

You can also save your own custom layouts by clicking on the **Save Layout** button in the top-right corner of the window. Layouts are saved as JSON files, and you load them by clicking on the **Load Layout** button in the menu and locate the desired layout file.

Additional information can be found in [Omniverse Layouts](https://docs.omniverse.nvidia.com/extensions/latest/ext_layouts.html).
