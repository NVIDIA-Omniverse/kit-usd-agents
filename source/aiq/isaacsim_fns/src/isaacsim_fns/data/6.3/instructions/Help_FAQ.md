# Help & FAQ

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

- Help & FAQ
- Isaac Sim Developer Resources
- FAQ
- Troubleshooting

<!-- page: overview/help | Help & FAQ -->

# Help & FAQ

---

<!-- page: overview/isaac_sim_forums | Isaac Sim Developer Resources -->

# Isaac Sim Developer Resources

## GitHub (recommended)

**[Link to Isaac Sim GitHub Issues](https://github.com/isaac-sim/IsaacSim/issues)**

GitHub Issues should only be used to track executable pieces of work with a definite scope and a clear deliverable. These can be fixing bugs, documentation issues, new features, or general updates.

**[Link to Isaac Sim GitHub Discussions](https://github.com/isaac-sim/IsaacSim/discussions)**

Please use GitHub Discussions for discussing ideas, asking questions, and requests for new features.

## Forum

**[Link To NVIDIA Forums](https://forums.developer.nvidia.com/c/omniverse/simulation/69)**

This link takes you to the NVIDIA Developer Forums. You must have a user name and password to access the site.

## Discord

**[Link to Isaac Sim Discord Channel](http://discord.gg/nvidiaomniverse)**

Within the **NVIDIA Omniverse** Discord server, search for the **isaac-sim** forum.

---

<!-- page: overview/faq_index | FAQ -->

# FAQ

**General**

Is there a way to use Isaac Sim without an internet connection?

Yes. Download the [Latest Release](Installation.md) of Isaac Sim Assets Packs. See [Local asset packs](Installation.md) to run local assets.

Is there a way to use Isaac Sim without downloading it locally?

Yes. See [Cloud Deployment](Installation.md)

**Performance**

Isaac Sim is loading very slowly.

The first time you open NVIDIA Isaac Sim, it may take a while for the materials to compile.

If a large asset is loading very slowly, it is likely that the materials are compiling. This should happen only on first load of the asset.

See [Location for Isaac Sim shader cache](Installation.md) for location of the local shader cache.

For more information, see [Workstation Installation](Installation.md) for how to install.

Isaac Sim is running very slowly.

To speed up the simulation, you can reduce the complexity of the scene and robot, such as reducing the number of joints and links, simplify collision geometry and texture. You can also modify simulation step settings. For more information, see [Isaac Sim Performance Optimization Handbook](Isaac_Sim_Performance_Optimization_Handbook.md).

**Additional FAQ Pages**

Many sections have dedicated FAQ and troubleshooting pages, check them for more targeted information.

- [Installation FAQ](Installation.md)
- [License FAQ](Licenses.md)
- [Simulation development tips](Development_Tools.md)

---

<!-- page: overview/troubleshooting | Troubleshooting -->

# Troubleshooting

This page serves as a central hub for troubleshooting information across Isaac Sim components. For detailed troubleshooting guidance on specific components, follow the links below.

## Isaac Sim Issues

### ROS 2 Troubleshooting

### Replicator

### Robot Setup

- [Robot Setup Troubleshooting](Robot_Setup.md)

### Occupancy Maps and Conveyors

- [Occupancy Map troubleshooting](Digital_Twin.md)
- [Conveyor Belt troubleshooting](Digital_Twin.md)

## Common Issues

### Installation Issues

#### Linux Driver Installation

- See [Linux Troubleshooting](https://docs.omniverse.nvidia.com/dev-guide/latest/linux-troubleshooting.html) to resolve driver installation issues on Linux.
- We recommend installing the **Latest Production Branch Version drivers** from the [Unix Driver Archive](https://www.nvidia.com/en-us/drivers/unix/) using the `.run` installer on Linux, if you are on a new GPU or experiencing issues with current drivers.

### Performance Issues

#### Tracy Profiler

For performance troubleshooting, you can use the Tracy profiler to gauge the performance of various components of the application. See [Profiling Performance Using Tracy](Debugging_Profiling.md) for details on using Tracy for performance profiling.

#### Simulation Frame Rates

If you observe publish rates that differ from the target simulation frame rate, first confirm you set the rate coherently using the `SimulationManager.setup_simulation` + `RenderingManager.set_dt` pair documented at [Setting the Simulation Rate](ROS_2.md). Setting only one of the three rate clocks (loop rate, timeline `timeCodesPerSecond`, physics `timeStepsPerSecond`) produces non-obvious slow-motion or fast-forward behavior - see [Architecture: Timeline, Physics, and the Renderer](Sensors.md).

If the rate is set coherently and the issue persists, try:

1. Running Isaac Sim with factory settings to clear any persistent simulation frame rate settings:

   **Linux**

   ```bash
   ./isaac-sim.sh --reset-user
   ```

   **Windows**

   ```bat
   .\isaac-sim.bat --reset-user
   ```

2. Check your computer’s CPU usage to identify bottlenecks. If Isaac Sim is exhibiting incredibly high usage, try running with *Fabric* enabled.

#### Choppy or Slow Animation Playback (Fixed Time Stepping)

If USD scenes containing keyframe animations play back smoothly in USD Composer (or in Isaac Sim 4.5) but appear slow, choppy, or lag wall-clock when played in Isaac Sim 5.0 or later, the cause is **Fixed Time Stepping**.

The full Isaac Sim experience enables Fixed Time Stepping by default (in `isaacsim.exp.full.kit`) so that `SimulationApp` and other scripted workflows step the timeline deterministically. Under Fixed Time Stepping, the timeline advances by a fixed `dt` per loop tick rather than by wall-clock time, so if the renderer cannot sustain the target rate (typically 60 Hz on heavy scenes), simulated time — including animation playback — falls behind real time. This behavior is documented for `/app/player/useFixedTimeStepping` in the `omni.timeline` Kit reference, which recommends **Variable** stepping for animation-only scenarios.

For interactive GUI animation playback on heavy scenes, launch with the following overrides to opt the experience into Variable stepping:

**Linux**

```bash
./isaac-sim.sh \
    --/app/player/useFixedTimeStepping=false \
    --/app/runLoops/main/manualModeEnabled=false \
    --/exts/isaacsim.core.throttling/enable_manualmode=false
```

**Windows (Command Prompt)**

```bat
.\isaac-sim.bat ^
    --/app/player/useFixedTimeStepping=false ^
    --/app/runLoops/main/manualModeEnabled=false ^
    --/exts/isaacsim.core.throttling/enable_manualmode=false
```

All three flags are required: the first two switch the timeline and main loop out of fixed/manual stepping at startup, and the third prevents the `isaacsim.core.throttling` extension from re-enabling manual mode on every Play (see `_on_play` in `source/extensions/isaacsim.core.throttling/isaacsim/core/throttling/extension.py`). Disabling these defaults gives up determinism for scripted simulation runs, so use them for animation review / authoring workflows rather than for `SimulationApp` jobs that rely on a fixed per-step `dt`.

The Isaac Sim Base experience (`isaacsim.exp.base.kit`) already sets `player.useFixedTimeStepping = false` for the same reason, which is why scenes played from Base or from USD Composer do not exhibit this lag.

If you are authoring the scene rather than just reviewing it, prefer one of the alternatives described in [Alternatives to Animated USD with a Fixed Manual Step Size](Development_Tools.md) over relying on the GUI launch-flag workaround — those keep determinism for `SimulationApp` and remain correct under any time-stepping mode.

#### Reducing Log Output

There can be many warnings and other messages when running Isaac Sim. You can reduce log output using command line arguments:

```bash
--/log/level=error --/log/fileLogLevel=error --/log/outputStreamLevel=error
```

### UI Issues

When the frame rate is low, the UI response may be sluggish. This can be resolved using “Ctrl + click” instead of the standard “click” to select objects.

### Windows-Specific Issues

#### Thread Cleanup

When running standalone examples in Windows, threads may not be properly cleaned up when the application is closed. This can usually be ignored because the application will still successfully close. As a workaround, add multiple `standalone_app.update()` calls before calling `standalone_app.close()`.

#### File Path Length

The `omni.kit.telemetry` extension startup error with code `(error = 206)` on Windows is caused by a file path exceeding the length limit. Verify that the file path of `omni.telemetry.transmitter.exe` does not exceed 260 characters.

CAD converter startup can also fail in deep installations, with missing-module or insufficient-memory errors from `omni.kit.converter.dgn_core`, `omni.kit.converter.jt_core`, or `omni.kit.converter.hoops_core`. Windows application launchers automatically use a short directory junction under your temporary directory when the installation root exceeds 100 characters. The junction points to the same installation and is reused for subsequent launches. Direct Kit and Python launches do not use this launcher workaround.

If automatic junction creation fails, the launcher prints a diagnostic and continues from the original path. Launch from a shorter installation directory or create a junction manually. In PowerShell, change to the installation folder containing `isaac-sim.bat`, choose an unused junction path, and run:

```powershell
New-Item -ItemType Junction -Path 'C:\i63' -Target (Get-Location).Path
& 'C:\i63\isaac-sim.bat' --no-window
```

Check the new Kit log for converter startup errors. Enabling Windows long paths alone does not resolve the CAD converter failure on affected installations.

#### GPU Overclocking

If you encounter the error message `Windows fatal exception: int divide by zero` once the app is started, it could be due to GPU overclocking software such as MSI Afterburner. Try disabling such software to resolve the issue.

### Python Issues

Python errors related to `tkinter` indicate the user is attempting to use `tkinter` with the Python distribution shipped with Isaac Sim. This is not supported.

## Additional Resources

For a comprehensive list of known issues and their workarounds, see [Known Issues](Release_Notes.md).
