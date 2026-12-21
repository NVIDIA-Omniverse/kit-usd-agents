# Quick Install

Source: Isaac Sim 6.3.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.3.0/)

<!-- page: installation/quick-install | Quick Install -->

# Quick Install

The Quick Install can be used for demos and to get a quick working idea of what the full product can do. After completing the quick install, you can create a room with a robot in it, which provides an even fuller picture of the product capabilities. These instructions are aimed at installation by someone with basic computer knowledge.

For a quick install on Linux or Windows:

1. Download the current Isaac Sim standalone package for your platform from the [Latest Release](Installation.md) section.

   **Note**

   - On Linux, install `unzip` before extracting the package.
   - Keep at least 50 GB of free disk space available. The downloaded package and extracted installation can temporarily require about 40 GB together.
   - Running on a remote or headless machine? Use `isaac-sim.streaming.sh` or `isaac-sim.streaming.bat` and connect with the [Isaac Sim WebRTC Streaming Client](Installation.md).
   - The first launch can take several minutes while the shader cache warms up. Watch the terminal output until the final load message appears.
   - The **Simple Room** and **Franka Emika Panda Arm** steps download assets over HTTPS from the Isaac Sim asset service. Hosts on restricted networks need outbound HTTPS access to the asset service, or can use [local asset packs](Installation.md) for air-gapped environments.

2. From the terminal or command line, execute the following commands:

   **Linux (x86_64)**

   ```bash
   mkdir ~/isaacsim
   cd ~/Downloads
   unzip "isaac-sim-standalone-6.3.0-linux-x86_64.zip" -d ~/isaacsim
   cd ~/isaacsim
   ./post_install.sh
   ./isaac-sim.sh
   ```

   **Linux (aarch64)**

   ```bash
   mkdir ~/isaacsim
   cd ~/Downloads
   unzip "isaac-sim-standalone-6.3.0-linux-aarch64.zip" -d ~/isaacsim
   cd ~/isaacsim
   ./post_install.sh
   ./isaac-sim.sh
   ```

   **Windows**

   ```bat
   mkdir C:\isaacsim
   cd /d "%USERPROFILE%\Downloads"
   tar -xvzf "isaac-sim-standalone-6.3.0-windows-x86_64.zip" -C C:\isaacsim
   cd /d C:\isaacsim
   type VERSION
   ```

   Check that the output starts with `6.3.0`. If the file is missing or shows a different version, stop and extract the 6.3.0 archive into an empty folder. Check the version again before continuing.

   ```bat
   post_install.bat
   isaac-sim.bat
   ```

   Final load message example:

3. After the Isaac Sim development environment opens fully, verify that you can see:

4. Select **Create > Environment > Simple Room**.

5. Select **Create > Robots > Franka Emika Panda Arm**.

6. On the leftmost side of your screen, look for an arrow button, and press it to play a short simulation.

## Further Reading

Try out the following tutorials:

- [Isaac Sim Basic Usage Tutorial](Quick_Tutorials.md)
- [Basic Robot Tutorial](Quick_Tutorials.md)

Then you can try [Robot Setup Tutorials Series](Robot_Setup.md).
