# Installation

Source: Isaac Sim 6.0.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.0.0/)

- Installation
- Isaac Sim Requirements
- Download Isaac Sim
- Workstation Installation
- Container Installation
- Cloud Deployment
- Isaac Launchable Deployment
- NVIDIA Brev Deployment
- AWS Deployment
- Azure Deployment
- Google Cloud Deployment
- Tencent Cloud Deployment
- Alibaba Cloud Deployment
- Volcano Engine Deployment
- Baidu Cloud Deployment
- Remote Workstation Deployment
- Livestream Clients
- Python Environment Installation
- ROS 2 Installation (Default)
- ROS 2 Installation (Other Platforms)
- Setup Tips

<!-- page: installation/index | Installation -->

# Installation

Isaac Sim installation is available for Windows and Linux. It can be installed in a container, on a workstation, in the cloud, using livestream, or in a Python environment. Your hardware setup can also be customized depending on how you intend to use Isaac Sim.

The quick install is the easiest way to get started. It walks you through the installation of Isaac Sim for Windows or Linux and shows you how to create a basic room with a robot arm on a table.

## Section Contents

### Quick Install

The quick install is designed to allow you to install and try out some of the Isaac Sim features in less than three hours.

- [Quick Install](Quick_Install.md)

### Full Requirements and Download Instructions

Depending on how your organization intends to use Isaac Sim, requirements and the files you need to download vary.

- [Isaac Sim Requirements](Installation.md)
- [Download Isaac Sim](Installation.md)

### Detailed Install Options

Isaac Sim is typically installed as part of interconnected products that you use to provide solutions. The following topics walk you through some of those install options.

- [Workstation Installation](Installation.md)
- [Container Installation](Installation.md)
- [Cloud Deployment](Installation.md)
- [Livestream Clients](Installation.md)
- [Python Environment Installation](Installation.md)
- [ROS 2 Installation (Default)](Installation.md)

### Install Tips and Troubleshooting

The typical Isaac Sim installation is a combination of open-source and proprietary software. Not all scenarios can be predicted, so the following topics can provide guidance when you run into issues:

- [Setup Tips](Installation.md)
- [Linux Troubleshooting](https://docs.omniverse.nvidia.com/dev-guide/latest/linux-troubleshooting.html)

---

<!-- page: installation/requirements | Isaac Sim Requirements -->

# Isaac Sim Requirements

**Hint**

By installing Isaac Sim, you can run the [Isaac Sim Compatibility Checker](Installation.md) lightweight app to check if your machine meets the system requirements and compatibility.

## System Requirements

**Requirements for x86_64**

| Element | Minimum Spec | Good | Ideal |
| --- | --- | --- | --- |
| OS | Ubuntu 22.04/24.04 Windows 11 | Ubuntu 22.04/24.04 Windows 11 | Ubuntu 22.04/24.04 Windows 11 |
| CPU | Intel Core i7 (7th Generation) AMD Ryzen 5 | Intel Core i7 (9th Generation) AMD Ryzen 7 | Intel Core i9, X-series or higher AMD Ryzen 9, Threadripper or higher |
| Cores | 4 | 8 | 16 |
| RAM [[1]](Installation.md) | 32GB | 64GB | 64GB |
| Storage | 50GB SSD | 500GB SSD | 1TB NVMe SSD |
| GPU | GeForce RTX 4080 | GeForce RTX 5080 | RTX PRO 6000 Blackwell |
| VRAM [[1]](Installation.md) | 16GB [[2]](Installation.md) | 16GB | 48GB |
| Driver [[3]](Installation.md) | Linux: [580.95.05](https://www.nvidia.com/en-us/drivers/details/254666/) Windows: [581.42](https://www.nvidia.com/en-us/drivers/details/254655/) | Linux: [580.95.05](https://www.nvidia.com/en-us/drivers/details/254666/) Windows: [581.42](https://www.nvidia.com/en-us/drivers/details/254655/) | Linux: [580.95.05](https://www.nvidia.com/en-us/drivers/details/254666/) Windows: [581.42](https://www.nvidia.com/en-us/drivers/details/254655/) |

[1] ([1](Installation.md),[2](Installation.md))

More RAM and VRAM is recommended for advanced usage of Isaac Sim. Isaac Lab usage will require additional RAM and VRAM for training.

[[2](Installation.md)]

GPUs with less than 16GB VRAM may be insufficient to run a complex scene rendering more than 16MP per frame. Consider upgrading to a higher spec if that is your use case.

[[3](Installation.md)]

Isaac Sim was tested on these driver versions. See [Technical Requirements](https://docs.omniverse.nvidia.com/dev-guide/latest/common/technical-requirements.html) for recommended driver versions.

**Note**

- The Isaac Sim container is only supported on Linux.
- An Internet connection is required to access the Isaac Sim assets online and to run some extensions. Allow outbound HTTPS access to `omniverse-content-production.s3-us-west-2.amazonaws.com` when using the default online asset root.
- GPUs without RT Cores (A100, H100) are not supported.
- Due to VRAM constraints, some tutorials and benchmarks may not run on GPU below the minimum specifications. Workflows leveraging a large number of sensors are particularly affected.
- See [Linux Troubleshooting](https://docs.omniverse.nvidia.com/dev-guide/latest/linux-troubleshooting.html) to resolve driver installation issues on Linux.
- We recommend installing the **Latest Production Branch Version drivers** from the [Unix Driver Archive](https://www.nvidia.com/en-us/drivers/unix/) using the `.run` installer on Linux if you are on a new GPU or experiencing issues with the current drivers.
- Windows 10 is not supported. Microsoft ended Windows 10 support on October 14, 2025, and no longer provides free security, feature, or technical updates for it.

**Requirements for aarch64**

| Element | Specifications |
| --- | --- |
| Device | NVIDIA DGX™ Spark |
| OS | NVIDIA DGX OS 7 |
| Driver [[4]](Installation.md) | [580.142](https://www.nvidia.com/download/driverResults.aspx/265446/en-us/) |

[[4](Installation.md)]

Isaac Sim was tested on these driver versions. See [Technical Requirements](https://docs.omniverse.nvidia.com/dev-guide/latest/common/technical-requirements.html) for recommended driver versions.

**Note**

- Isaac Sim aarch64 builds are currently only supported on DGX Spark system.
- The Isaac Sim container is only supported on Linux.
- An Internet connection is required to access the Isaac Sim assets online and to run some extensions.

Limitations

**Warning**

**Here are the limitations of running Isaac Sim 6.0 on DGX Spark:**

- [cuRobo and cuMotion](Robot_Simulation.md) is not supported.

---

<!-- page: installation/download | Download Isaac Sim -->

# Download Isaac Sim

**Warning**

- Omniverse Launcher, Nucleus Workstation, and Nucleus Cache will be deprecated and will no longer be available starting October 1, 2025.
- For those who want to use Nucleus and Live Sync after October 1, 2025, please use [Enterprise Nucleus Server](https://docs.omniverse.nvidia.com/nucleus/latest/enterprise.html).
- Nucleus Cache is replaced by [Hub Workstation Cache](https://docs.omniverse.nvidia.com/utilities/latest/cache/hub-workstation.html).

**Note**

- Using the latest version of Isaac Sim is recommended to receive the latest security patches and bug-fixes.
- By downloading or using the NVIDIA Isaac Sim WebRTC Streaming Client, you agree to the [NVIDIA Isaac Sim WebRTC Streaming Client License Agreement](Licenses.md).
- The Isaac Sim WebRTC Streaming Client is a native desktop application for connecting to a headless Isaac Sim instance. As an alternative, a [web-based viewer](Installation.md) can be deployed via Docker Compose with no client installation required. See [Livestream Clients](Installation.md) for a comparison of both options.

## Latest Release

| Name | Version | Release Date | Links | MD5 |
| --- | --- | --- | --- | --- |
| Isaac Sim | 6.0.0 | June 2026 | [Linux (x86_64)](https://downloads.isaacsim.nvidia.com/isaac-sim-standalone-6.0.0-linux-x86_64.zip) | `40ec5248271a0c2e7bc03f1ae725ca4c` |
| [Linux (aarch64)](https://downloads.isaacsim.nvidia.com/isaac-sim-standalone-6.0.0-linux-aarch64.zip) | `4b27cd783479d6eceb4d7cef32ef3e3d` |  |  |  |
| [Windows](https://downloads.isaacsim.nvidia.com/isaac-sim-standalone-6.0.0-windows-x86_64.zip) | `4b49a4258792f09300ece31be1b6cfd9` |  |  |  |
| Isaac Sim WebRTC Streaming Client | 2.0.0 | June 2026 | [Linux (x86_64)](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-linux-x86_64.deb) | `07bd252432fb92b93bdb33b337455827` |
| [Linux (aarch64)](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-linux-aarch64.deb) | `ecf0c1c3d2ded205aa2ed79d99f513c7` |  |  |  |
| [Windows](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-windows-x86_64.exe) | `d701f275b0b5e1f48f1852c335c72bc1` |  |  |  |
| [macOS (x86_64)](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-macos-x86_64.dmg) | `311683386a7cd176aee89b9f3ba0d0f2` |  |  |  |
| [macOS (aarch64)](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-macos-aarch64.dmg) | `1291ed7c3ecc72a4b731a901506d7cda` |  |  |  |
| Isaac Sim Assets | 6.0.0 | June 2026 | [Complete (Part 1 of 5)](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.001.zip) | `401e58c4e08c906fab5fc6fa6825c1cb` |
| [Complete (Part 2 of 5)](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.002.zip) | `201941c1f0cdc91346cc40a941d8afaf` |  |  |  |
| [Complete (Part 3 of 5)](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.003.zip) | `8cf4da965aed1a1eca5a9362f689bda8` |  |  |  |
| [Complete (Part 4 of 5)](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.004.zip) | `14c023814d805c927e9c8cf766213ee1` |  |  |  |
| [Complete (Part 5 of 5)](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.005.zip) | `ab770e11d0365c6b4a3591caf5daf5bb` |  |  |  |

The Complete Pack is split into five parts. Use the MD5 checksums above with the [Local Assets Packs](Installation.md) Aria2 example to resume interrupted downloads and verify each part, then combine and extract them.

---

<!-- page: installation/install_workstation | Workstation Installation -->

# Workstation Installation

The workstation installation is recommended if you want to run Isaac Sim as a GUI application on Windows or Linux with a GPU.

**See also**

- [Differences Between Workstation And Docker](Installation.md)
- [Local Assets Packs](Installation.md)
- [Isaac Sim Launch Scripts](Installation.md) for additional scripts like the warmup script to pre-warm the shader cache before running Isaac Sim.

**Note**

- Omniverse Launcher, Nucleus Workstation, and Nucleus Cache will be deprecated and will no longer be available starting October 1, 2025.

- For those who want to use Nucleus and Live Sync after October 1, 2025, please use [Enterprise Nucleus Server](https://docs.omniverse.nvidia.com/nucleus/latest/enterprise.html).

- Nucleus Cache is replaced by [Hub Workstation Cache](https://docs.omniverse.nvidia.com/utilities/latest/cache/hub-workstation.html).

- If you have issues installing [Hub Workstation Cache](https://docs.omniverse.nvidia.com/utilities/latest/cache/hub-workstation.html) in Windows, run:

  ```bat
  mklink /d %APPDATA%\ov %LOCALAPPDATA%\ov
  ```

## Isaac Sim Compatibility Checker

The **Isaac Sim Compatibility Checker** is a lightweight extension within NVIDIA Isaac Sim that programmatically checks the above requirements and indicates which of them are valid, or not, for running NVIDIA Isaac Sim on the machine.

The Compatibility Checker can be run either from a binary installation (Workstation, Container or Open-Source repository) or from Python packages (*pip* install), as follows:

- From binary installation ([Workstation](Installation.md) or [Open-Source repository](https://github.com/isaac-sim/IsaacSim) setup):

  1. Install/build Isaac Sim according to the target setup workflow.
  2. Run the `isaac-sim.compatibility_check.sh` script on Linux, or the `isaac-sim.compatibility_check.bat` script on Windows.

- From Python packages (*pip* install):

  1. Follow the instructions to [install Isaac Sim from Python packages](Installation.md).
  
     **Hint**
  
     You can use `pip install isaacsim[compatibility-check]` to install a **minimal setup** for the Compatibility Checker extension instead of installing the full version.
  
  2. Run the `isaacsim isaacsim.exp.compatibility_check` command.

- From [Container](Installation.md):

  - Run headless:

  ```console
  $ docker run --entrypoint bash -it --gpus all --rm --network=host \
      nvcr.io/nvidia/isaac-sim:6.0.0 ./isaac-sim.compatibility_check.sh --/app/quitAfter=10 --no-window
  ```

  - Run as GUI:

  ```console
  $ xhost +local:
  $ docker run --entrypoint bash -it --gpus all --rm --network=host \
      -e "PRIVACY_CONSENT=Y" \
      -v $HOME/.Xauthority:/isaac-sim/.Xauthority \
      -e DISPLAY \
      nvcr.io/nvidia/isaac-sim:6.0.0 ./isaac-sim.compatibility_check.sh
  ```

### Verifying Compatibility

The Compatibility Checker highlights, in color, the following states:

- **green** excellent
- **light-green** good
- **orange** enough, more is recommended
- **red** not enough/unsupported

The Compatibility Checker checks:

- **NVIDIA GPU:** Driver version, RTX-capable GPU, GPU VRAM
- **CPU, RAM and Storage:** CPU processor, Number of CPU cores, RAM, Available storage space
- **Others:** Operating system, Display

The **Test Kit** button, launches a minimal Kit application (in headless mode) and checks if its execution was successful or not, reporting the result on the panel next to it.

## Workstation Setup

1. Review the requirements. See [Isaac Sim Requirements](Installation.md).
2. Optionally, for the full development install, make sure you have [Visual Studio Code](https://code.visualstudio.com/download) to view and debug source code.

## Isaac Sim Install and Launch

The Isaac Sim app can be run directly from the command line with `isaac-sim.bat` or `./isaac-sim.sh`.

The first run of the Isaac Sim app takes some time to warm up the shader cache.

To run Isaac Sim with a fresh config, use the `--reset-user` flag when running **Isaac Sim** in command line.

Nucleus, Cache, and Hub are not needed to run Isaac Sim.

1. Download the [Latest Release](Installation.md) of **Isaac Sim** for your platform to the `Downloads` folder.

2. Create a folder named `isaacsim` at `c:/` or at the root of your Linux environment.

3. Unzip the package to that folder.

4. Navigate to that folder.

5. To create a symlink to the **extension_examples** for the tutorials, run the `post_install` script. The script can be run at this stage or after installation.

   - On Linux, run `./post_install.sh`.
   - On Windows, double click `post_install.bat`.

6. Use one of the following methods to run **Isaac Sim**:
   - On Linux, run `./isaac-sim.sh`.
   - On Windows, run `isaac-sim.bat`.

7. The Isaac Sim main app will start.

   A command window opens and runs scripts.

   You may need to login to Omniverse.

   The command window continues running scripts.

   Then the Isaac Sim GUI window opens with nothing displayed in it. It can take 5-10 minutes to complete.

8. Proceed to [Quick Tutorials](Quick_Tutorials.md) to begin the first Basic Tutorial.

**Note**

There may be situations in which an internal conflict causes failures within the cache and configuration systems of Isaac Sim (for example, if there is a version mismatch between a source installation and a python package installation). If this occurs, the following may prove useful:

- The `--reset-user` flag can be used to reset the user configuration to its default state.
- The `clear_caches.sh` and `.bat` scripts can be used to clear the cache in Linux and Windows respectively.

## Example Installation

For example, from the command line, execute the following commands:

**Linux (x86_64)**

```bash
mkdir ~/isaacsim
cd ~/Downloads
unzip "isaac-sim-standalone-6.0.0-linux-x86_64.zip" -d ~/isaacsim
cd ~/isaacsim
./post_install.sh
./isaac-sim.sh
```

**Linux (aarch64)**

```bash
mkdir ~/isaacsim
cd ~/Downloads
unzip "isaac-sim-standalone-6.0.0-linux-aarch64.zip" -d ~/isaacsim
cd ~/isaacsim
./post_install.sh
./isaac-sim.sh
```

**Windows**

```bat
mkdir C:\isaacsim
cd %USERPROFILE%/Downloads
tar -xvzf "isaac-sim-standalone-6.0.0-windows-x86_64.zip" -C C:\isaacsim
cd C:\isaacsim
post_install.bat
isaac-sim.bat
```

Final load message example:

## Building from Source

For developers who want to build Isaac Sim from source instead of using a pre-built binary, see the [Isaac Sim GitHub README](https://github.com/isaac-sim/IsaacSim/blob/main/README.md) for prerequisites, build instructions, and advanced build options.

To build and deploy a Docker container from source, see the [Docker Build Tools README](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md).

---

<!-- page: installation/install_container | Container Installation -->

# Container Installation

The container installation of Isaac Sim is recommended for deployment on remote headless servers or the Cloud using a Docker container running Linux.

**See also**

- [Differences Between Workstation And Docker](Installation.md)

## Container Setup

1. Ensure your system meets the [System Requirements](Installation.md) for running NVIDIA Isaac Sim.
2. Install Docker:

```bash
# Docker installation using the convenience script
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Post-install steps for Docker
sudo groupadd docker
sudo usermod -aG docker $USER
newgrp docker

# Verify Docker
docker run hello-world
```

**See also**

- [Install Docker Engine on Ubuntu](https://docs.docker.com/engine/install/ubuntu)
- [Post-installation steps for Linux](https://docs.docker.com/engine/install/linux-postinstall)

3. Install the NVIDIA Container Toolkit:

```bash
# Configure the repository
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
    && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list \
    && \
    sudo apt-get update

# Install the NVIDIA Container Toolkit packages
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# Configure the container runtime
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Verify NVIDIA Container Toolkit
docker run --rm --runtime=nvidia --gpus all nvcr.io/nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
```

**Note**

- Install the latest version of [NVIDIA Container Toolkit](https://github.com/NVIDIA/nvidia-container-toolkit) to get security fixes.
- The validation step uses the NGC-hosted CUDA base image (`nvcr.io/nvidia/cuda`), which is public and avoids Docker Hub’s anonymous pull rate limits (HTTP `429 Too Many Requests`). The image is multi-arch, so the same tag runs on Linux x86_64 and aarch64.
- If a step that pulls from Docker Hub (for example `docker run hello-world`) fails with `429 Too Many Requests`, run `docker login` first or retry later, since Docker Hub enforces rate limits on anonymous pulls.

## Container Deployment

This section describes how to run the NVIDIA Isaac Sim container in headless mode with livestreaming.

**Steps:**

1. Setup and install the container prerequisites. See [Container Setup](Installation.md) above.
2. Run the following command to confirm your GPU driver version:

```bash
nvidia-smi
```

3. Pull the [Isaac Sim Container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim):

```bash
docker pull nvcr.io/nvidia/isaac-sim:6.0.0
```

4. Create the cached volume mounts on host. Each directory maps to a container volume mount in the `docker run` command below:

```bash
mkdir -p ~/docker/isaac-sim/cache/main
mkdir -p ~/docker/isaac-sim/cache/computecache
mkdir -p ~/docker/isaac-sim/config
mkdir -p ~/docker/isaac-sim/data
mkdir -p ~/docker/isaac-sim/logs
mkdir -p ~/docker/isaac-sim/pkg
mkdir -p ~/.cache/ov/hub
sudo chown -R 1234:1234 ~/docker/isaac-sim ~/.cache/ov/hub
```

5. Run the Isaac Sim container with an interactive Bash session:

```bash
docker run --name isaac-sim --entrypoint bash -it --gpus all -e "ACCEPT_EULA=Y" --rm --network=host \
    -e "PRIVACY_CONSENT=Y" \
    -v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw \
    -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
    -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
    -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
    -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
    -v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
    -v ~/.cache/ov/hub:/var/cache/hub:rw \
    -u 1234:1234 \
    nvcr.io/nvidia/isaac-sim:6.0.0
```

**Important**

`--network=host` is required for WebRTC livestreaming. The NVIDIA streaming SDK binds its UDP media socket to the `ISAACSIM_HOST` address, which must be a real network interface inside the container. Docker bridge networking (`-p` port publishing) does not work because the host IP is not available inside the container’s network namespace — signaling may connect, but the video stream will not.

**Note**

- The Isaac Sim container now runs as a rootless user.
- The Isaac Sim container now supports multi-arch. The same tag can be run on Linux x86_64 and aarch64 systems.
- By using the `-e "ACCEPT_EULA=Y"` flag, you accept the license agreement of the image found at [NVIDIA Omniverse License Agreement](Licenses.md).
- By using the `-e "PRIVACY_CONSENT=Y"` flag, you opt-in to the data collection agreement found at [Data Collection & Usage](Data_Collection_Usage.md). You may opt-out by not setting this flag.
- The `-e "PRIVACY_USERID=<email>"` flag can optionally be set for tagging the session logs.
- Add the `--runtime=nvidia` flag if there are issues detecting the GPU in the container.
- For enterprise users, see [Enterprise Nucleus Server](https://docs.omniverse.nvidia.com/nucleus/latest/enterprise/installation/install-ove-nucleus.html).
- The Isaac Sim container uses assets in the Cloud if no Nucleus server is available.

When using a separate Nucleus server:

- See [Problem Connecting to Docker Container](Installation.md) to expose all ports of the container and connect to an external Nucleus server.
- See [Setting the Default Nucleus Server](Installation.md) to set the default Nucleus server.
- See [Setting the Default Username and Password for Connecting to the Nucleus Server](Installation.md) to set the default credentials for any Nucleus server.

**Environment Variables**

The following environment variables can be passed to `docker run` with `-e` to control container behavior:

| Variable | Required | Description |
| --- | --- | --- |
| `ACCEPT_EULA` | Yes | Accept the license agreement (set to `Y`). |
| `PRIVACY_CONSENT` | No | Opt-in to data collection (set to `Y`). See [Data Collection & Usage](Data_Collection_Usage.md). |
| `PRIVACY_USERID` | No | Tag telemetry data with a user ID (for example an email address). See [Data Collection & Usage](Data_Collection_Usage.md). |
| `OMNI_SERVER` | No | Override the default asset root (passed as `--/persistent/isaac/asset_root/default`). |
| `ISAACSIM_HOST` | No | Public or private IP of the host for livestream. Default: `127.0.0.1`. |
| `ISAACSIM_SIGNAL_PORT` | No | WebRTC signaling port. Default: `49100`. |
| `ISAACSIM_STREAM_PORT` | No | WebRTC media streaming port. Default: `47998`. |

6. Check if your system is compatible with Isaac Sim:

```bash
./isaac-sim.compatibility_check.sh --/app/quitAfter=10 --no-window
```

**Note**

- To run the Compatibility Checker separately:

```bash
docker run --entrypoint bash -it --gpus all --rm --network=host \
    nvcr.io/nvidia/isaac-sim:6.0.0 ./isaac-sim.compatibility_check.sh --/app/quitAfter=10 --no-window
```

- You should see the text “System checking result: PASSED” if your system is compaitble.

7. Start Isaac Sim with native livestream mode:

```bash
./runheadless.sh -v
```

**Streaming Ports**

If the host firewall is active (e.g. UFW), allow the following ports:

| Port | Protocol | Purpose |
| --- | --- | --- |
| `8210` | TCP | Web viewer (Docker Compose only) |
| `49100` | TCP | WebRTC signaling |
| `47998` | UDP | WebRTC media stream |

If you override ports via `ISAACSIM_SIGNAL_PORT`, `ISAACSIM_STREAM_PORT`, or `WEB_VIEWER_PORT`, open those ports instead.

**Note**

- **Before running a livestream client, you must have the Isaac Sim app loaded and ready.**

  It may take a few minutes for Isaac Sim to completely load.

- The -v flag is used to show additional logs while the shader cache is being warmed up.

- To confirm this, look out for this line in the console or the logs:

```text
Isaac Sim Full Streaming App is loaded.
```

- The first time loading Isaac Sim, it takes a while for the shaders to be cached. Subsequent runs of Isaac Sim are quicker because the shaders are cached and the cache is mounted when the container runs.
- See [Save Isaac Sim Configs on Local Disk](Installation.md) to make Isaac Sim configs and cache persistent when using containers.

8. Connect the native [Isaac Sim WebRTC Streaming Client](Installation.md) to view Isaac Sim. Download it from the [Latest Release](Installation.md) section, enter the IP address of the host, and click **Connect**.

   Alternatively, if you prefer a browser-based viewer with no client installation, use the [Docker Compose deployment](Installation.md) below instead of the manual `docker run` workflow above.

9. Proceed to [Quick Tutorials](Quick_Tutorials.md) to begin your first tutorial.

**Note**

- Some tutorials that use the Content Browser may not work when using the Isaac Sim container with no Nucleus connected.

- It is recommended to use the Workstation Isaac Sim from the Omniverse Launcher to run all tutorials.

- The Isaac Sim container supports running our Python apps and standalone examples in headless mode only.

- The latest NVIDIA drivers may not be fully supported for some features like livestreaming. See [Technical Requirements](https://docs.omniverse.nvidia.com/dev-guide/latest/common/technical-requirements.html) for recommended drivers.

- See also [Isaac Sim Dockerfiles](https://github.com/isaac-sim/IsaacSim/tree/main/tools/docker) to build your own custom Isaac Sim container.

- You can debug [Python Scripts Running in Docker](Debugging_Profiling.md).

- **Stale volume mounts**: Old cached data in Docker volume mount directories can cause crashes, config errors, or livestream failures. Remove the existing mounts and recreate them:

  ```bash
  sudo rm -rf ~/docker/isaac-sim
  mkdir -p ~/docker/isaac-sim/cache/main
  mkdir -p ~/docker/isaac-sim/cache/computecache
  mkdir -p ~/docker/isaac-sim/config
  mkdir -p ~/docker/isaac-sim/data
  mkdir -p ~/docker/isaac-sim/logs
  mkdir -p ~/docker/isaac-sim/pkg
  mkdir -p ~/.cache/ov/hub
  sudo chown -R 1234:1234 ~/docker/isaac-sim ~/.cache/ov/hub
  ```

- **Second browser cannot connect**: Only one browser tab or window can be connected to Isaac Sim at a time. Close the existing browser session before opening a new one.

- **Clipboard not working in web viewer**: The browser Clipboard API requires a secure context. When accessing the web viewer over HTTP from a non-localhost address, clipboard forwarding is blocked. In Chrome, open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add the web viewer URL (e.g. `http://192.168.1.100:8210`), and relaunch the browser.

**Tip**

To build a Docker image from source instead of pulling from NGC, see the [Docker Build Tools README](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md). The README also covers multi-instance deployment with dedicated GPUs, cloud VM configuration (AWS, GCP, Azure), and advanced Docker options.

## Hub Workstation Cache

[Hub Workstation Cache](https://docs.omniverse.nvidia.com/utilities/latest/cache/hub-workstation.html) is a service that speeds up USD workflows by caching storage-derived data locally. When running Isaac Sim in a container, Hub should also run as a container on the same host so that all Kit-based clients can benefit from the shared cache.

**Note**

Hub Workstation Cache is designed for **local workstation use only** — for example, bare-metal runs or containers on a local workstation. It is not intended for multi-user servers or cloud deployments. For distributed or cloud caching, see [Derived Data Cache Service (DDCS)](https://docs.nvidia.com/cloud-functions/current/latest/ddcs.html).

The Hub Workstation Cache image is public and can be pulled without logging in to `nvcr.io`. If your Docker client is already logged in to `nvcr.io`, NGC checks whether the governing terms have been accepted for your NGC organization before allowing the pull.

Before pulling the Hub image with Docker credentials, open the [Hub Workstation Cache Container](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/omniverse/containers/hub_workstation_cache?version=2.0.0) page in a browser, sign in to NGC, select version `2.0.0`, and accept the governing terms. NGC requires terms acceptance once per NGC organization. For the official NGC procedure, see [NGC Accepting Terms Before Downloading](https://docs.nvidia.com/ngc/latest/ngc-catalog-user-guide.html#accepting-terms-before-downloading).

If Docker reports `DENIED` with `Please accept license on the browser to be able to download`, either accept the terms in the browser for the same NGC organization used by `docker login nvcr.io`, or log out of `nvcr.io` before pulling this public image anonymously:

```console
$ docker logout nvcr.io
$ docker pull nvcr.io/nvidia/omniverse/hub_workstation_cache:2.0.0
```

**Accept the NGC governing terms for the Hub Workstation Cache image before pulling with Docker credentials.**

Start the Hub container **before** launching Isaac Sim:

```bash
mkdir -p ~/.cache/ov/hub
sudo chown -R 1234:1234 ~/.cache/ov/hub
docker run --name hub-cache --rm -d --network=host \
    -v ~/.cache/ov/hub:/var/cache/hub:rw \
    -u 1234:1234 \
    nvcr.io/nvidia/omniverse/hub_workstation_cache:2.0.0
```

Once the container is running, the Hub settings UI is available at `http://localhost:14090/index.html`.

The Isaac Sim container is pre-configured to discover Hub at runtime via the following environment variables baked into the image:

| Variable | Value | Purpose |
| --- | --- | --- |
| `HUB__CACHE__PATH` | `/var/cache/hub` | Tells the local Hub executable where to find the cache |
| `HUB__ARGS__DETECT_ONLY` | `true` | Prevents the client from starting its own Hub instance |
| `OMNICLIENT_HUB_EXE` | `/usr/local/bin/hub` | Path to the Hub executable used for client coordination |

The `~/.cache/ov/hub:/var/cache/hub` volume mount in the Isaac Sim `docker run` examples maps the same host directory into both containers so they share the cache. `--network=host` is required so the Hub client inside Isaac Sim can reach the Hub service on `localhost`.

For more details, see the [Hub as a Docker Container](https://docs.omniverse.nvidia.com/utilities/latest/cache/hub-workstation.html#hub-as-a-docker-container) documentation.

## Docker Compose Deployment (Isaac Sim + Web Viewer)

Docker Compose can deploy Isaac Sim and a web-based WebRTC streaming client together. This is a simpler alternative to the manual `docker run` workflow above, and does not require downloading a native streaming client.

For full details on Docker Compose configuration, multi-instance deployment, and environment variables, see the [Docker README](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md).

The `docker-compose.yml` in `tools/docker/` handles volume mounts, GPU assignment, networking, and health checks automatically. The web viewer is built from the [NVIDIA Omniverse Web SDK](https://docs.omniverse.nvidia.com/ov-web-sdk/latest/web-sample/overview.html).

**Note**

Docker Compose web viewer deployment is supported only on Ubuntu hosts and DGX Spark systems. Windows hosts, including WSL, are not supported.

**Warning**

Isaac Sim and the web viewer are designed for use on private/trusted networks. They do not include authentication or encryption. If you need to expose them over the Internet, add a reverse proxy with HTTPS/TLS and authentication (e.g. nginx with SSL certificates and basic auth). Users are responsible for securing any public-facing deployments.

**Quick Start:**

```bash
# Create cache/log mounts (use uid 1234 to match container user)
mkdir -p ~/docker/isaac-sim/{cache/main,cache/computecache,config,data,logs,pkg}
mkdir -p ~/.cache/ov/hub
sudo chown -R 1234:1234 ~/docker/isaac-sim ~/.cache/ov/hub

# Build the Isaac Sim image (one-time)
./tools/docker/prep_docker_build.sh --build --x86_64
./tools/docker/build_docker.sh --x86_64

# Launch both services
docker compose -p isim -f tools/docker/docker-compose.yml up --build -d

# Check the web viewer URL
docker compose -p isim logs web-viewer
```

**Note**

On DGX Spark, use `--aarch64` instead of `--x86_64` in the build commands above.

Open the URL shown in the logs (e.g. `http://<host-ip>:8210`) in a Chromium-based browser.

If Docker Compose reports a Hub startup or connectivity issue after a previous test, restart the Hub container from [Hub Workstation Cache](Installation.md) and retry Docker Compose.

To use a prebuilt NGC image instead of building locally:

```bash
ISAAC_SIM_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0 docker compose -p isim -f tools/docker/docker-compose.yml up --build -d
```

To stop:

```bash
docker compose -p isim -f tools/docker/docker-compose.yml down
```

**Note**

- The web viewer bakes the signaling host and ports at build time. Use `--build` when changing `ISAACSIM_HOST` or port variables.
- If Docker startup fails after an interrupted build, failed extraction, or disk-full event, clean the generated Docker build context and rebuild from a known-good build output. See the [Docker README troubleshooting section](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md#troubleshooting) for recovery steps.
- Docker Compose supports multi-instance deployment with dedicated GPUs, custom signal/stream ports, and more. See the [Docker README](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md) for full configuration details.

## Container Deployment with GUI

This section describes how to run the NVIDIA Isaac Sim container with GUI.

**Steps:**

1. Setup and install the container prerequisites. See [Container Setup](Installation.md) above.
2. Run the following command to confirm your GPU driver version:

```bash
nvidia-smi
```

3. Pull the [Isaac Sim Container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim):

```bash
docker pull nvcr.io/nvidia/isaac-sim:6.0.0
```

4. Create the cached volume mounts on host. Each directory maps to a container volume mount in the `docker run` command below:

```bash
mkdir -p ~/docker/isaac-sim/cache/main
mkdir -p ~/docker/isaac-sim/cache/computecache
mkdir -p ~/docker/isaac-sim/config
mkdir -p ~/docker/isaac-sim/data
mkdir -p ~/docker/isaac-sim/logs
mkdir -p ~/docker/isaac-sim/pkg
mkdir -p ~/.cache/ov/hub
sudo chown -R 1234:1234 ~/docker/isaac-sim ~/.cache/ov/hub
```

5. Run the Isaac Sim container with an interactive Bash session:

```bash
xhost +local:
docker run --name isaac-sim --entrypoint bash -it --gpus all -e "ACCEPT_EULA=Y" --rm --network=host \
    -e "PRIVACY_CONSENT=Y" \
    -v $HOME/.Xauthority:/isaac-sim/.Xauthority \
    -e DISPLAY \
    -v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw \
    -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
    -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
    -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
    -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
    -v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
    -v ~/.cache/ov/hub:/var/cache/hub:rw \
    -u 1234:1234 \
    nvcr.io/nvidia/isaac-sim:6.0.0
```

6. Check if your system is compatible with Isaac Sim:

```bash
./isaac-sim.compatibility_check.sh
```

7. Start Isaac Sim with GUI:

```bash
./runapp.sh
```

8. Proceed to [Quick Tutorials](Quick_Tutorials.md) to begin your first tutorial.

**Warning**

- Running Isaac Sim with GUI in the container is generally not recommended.
- The application experience may not be as expected. For a full GUI app experience please run Isaac Sim with the [Workstation Installation](Installation.md).

---

<!-- page: installation/install_cloud | Cloud Deployment -->

# Cloud Deployment

Isaac Sim is offered as a container that runs locally or on NVIDIA Brev and other Cloud service providers with the ability to stream the application directly to your desktop. This cloud-based delivery provides the latest RTX graphics and performance to any desktop system without requiring local NVIDIA RTX GPUs.

We have the following options available depending on your Cloud provider.

| Cloud Environment | Link |
| --- | --- |
| Isaac Launchable | [Isaac Launchable Instructions](Installation.md) |
| NVIDIA Brev | [NVIDIA Brev Instructions](Installation.md) |
| AWS | [Amazon Web Instructions](Installation.md) |
| Azure | [Microsoft Cloud Instructions](Installation.md) |
| GCP | [Google Cloud Instructions](Installation.md) |
| Tencent | [Tencent Cloud Instructions](Installation.md) |
| Alibaba | [Alibaba Cloud Instructions](Installation.md) |
| Volcano Engine | [Volcano Engine Instructions](Installation.md) |
| Baidu | [Baidu Cloud Instructions](Installation.md) |
| Remote | [Remote Workstation Instructions](Installation.md) |

**Note**

- The links above provide Cloud Deployment instructions that include where you can access your instances via SSH and a remote desktop client.
- The [Isaac Automator](https://github.com/isaac-sim/IsaacAutomator) is an advanced tool that helps to automate a custom Isaac Sim deployment to public clouds. This tool allows you to access Isaac Sim instances via SSH, web-based VNC client, and remote desktop clients. AWS, Azure, GCP, and Alibaba Cloud are supported.
- If you have trouble or concerns, make your voice heard on the [Omniverse Forums](https://forums.developer.nvidia.com/c/omniverse/simulation/69).

---

<!-- page: installation/install_advanced_cloud_setup_launchable | Isaac Launchable Deployment -->

# Isaac Launchable Deployment

Isaac Launchable offers a simplified approach to trying [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and Isaac Sim.

Through this project, users can interact with Isaac Sim and [Isaac Lab](https://github.com/isaac-sim/IsaacLab) purely from a web browser, with one tab running Visual Studio Code for development and command execution, and another tab providing the streamed user interface for Isaac Sim.

Launchables are provided by [NVIDIA Brev](https://developer.nvidia.com/brev), using this repo as a template. Launchables are preconfigured, fully optimized compute and software environments. They allow users to start projects without extensive setup or configuration.

## Requirements

The requirements for running the Isaac Launchable is:

1. An NVIDIA Brev account.

## Setup

Follow these steps to deploy the Isaac Lab Launchable on NVIDIA Brev:

1. Navigate to the [Isaac Launchable](https://brev.nvidia.com/launchable/deploy/now?launchableID=env-35JP2ywERLgqtD0b0MIeK1HnF46) page.
2. Click the **Deploy Launchable** button to spin up the instance.
3. Wait for the instance to be fully ready on Brev: running, built, and the setup script has completed (the first launch can take a while).
4. On the Brev instance page, scroll to the “Using Secure Links” section.
5. Click the arrow icon next to the Shareable URL.
6. Login with your NVIDIA Brev account.
7. Inside Visual Studio Code, continue with the [README](https://github.com/isaac-sim/isaac-launchable/blob/main/isaac-lab/vscode/README.md) instructions.
8. Now you’re in the Visual Studio Code dev environment!

**See also**

- [Isaac Launchable Repository](https://github.com/isaac-sim/isaac-launchable)
- [NVIDIA Brev Deployment](Installation.md)

---

<!-- page: installation/install_advanced_cloud_setup_brev | NVIDIA Brev Deployment -->

# NVIDIA Brev Deployment

## Requirements

The requirements for running NVIDIA Isaac Sim on NVIDIA Brev are:

1. An NVIDIA Brev account.

## Setup

Follow these steps to launch a GPU instance in VM Mode on NVIDIA Brev:

1. Navigate to [NVIDIA Brev](https://developer.nvidia.com/brev).
2. Click **Get Started** to sign in or create and account.
3. Click **Create New Instance**

4. Select **1x NVIDIA L40S** GPU.

5. Name the instance and click **Deploy**.

6. Wait for the VM to be ready.

7. Expose ports **49100**, **47998**, and **8210** only to your IP for security and access to WebRTC live streaming. Port 8210 is used by the web viewer when using Docker Compose.

8. Click **Open Notebook** at the top of the page.

9. Open the **Terminal** in the Jupyter Notebook page.

## Running Isaac Sim Container

For container deployment and livestreaming, see [Container Deployment](Installation.md) for full setup instructions.

The recommended approach for streaming on a cloud VM is to use **Docker Compose**, which handles volume mounts, GPU assignment, networking, and health checks automatically. Retrieve the public IP and launch with:

```console
$ PUBLIC_IP=$(curl -s ifconfig.me)
$ mkdir -p ~/docker/isaac-sim/{cache/main,cache/computecache,config,data,logs,pkg}
$ sudo chown -R 1234:1234 ~/docker
$ ISAACSIM_HOST=$PUBLIC_IP ISAAC_SIM_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0 \
    docker compose -p isim -f tools/docker/docker-compose.yml up --build -d
```

Then open `http://<PUBLIC_IP>:8210` in a Chromium-based browser.

**Warning**

Isaac Sim livestreaming is designed for use on private or trusted networks. The streaming endpoints do not include authentication or encryption. Make sure the exposed ports are restricted to your client IP. If you need broader access, add a reverse proxy with HTTPS/TLS and authentication. Users are responsible for securing any public-facing deployments.

**See also**

- [Container Deployment](Installation.md) for manual `docker run` instructions
- [Docker Compose Deployment (Isaac Sim + Web Viewer)](Installation.md) for Docker Compose configuration details
- [Livestream Clients](Installation.md) for streaming client options
- [Docker README](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md) for advanced Docker options and multi-instance deployment

---

<!-- page: installation/install_advanced_cloud_setup_aws | AWS Deployment -->

# AWS Deployment

## Requirements

The requirements for running NVIDIA Isaac Sim on Amazon Web Services (AWS) are:

1. An AWS account that is able to launch an EC2 instance with RTX GPU support.
2. An Amazon EC2 [key pair](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-key-pairs.html) for authentication.
3. An Amazon EC2 [security group](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-security-groups.html) to control access to ports:
   - TCP Port 22 for SSH
   - TCP Port 8443 for DCV
   - TCP Port 49100 for WebRTC streaming
   - UDP Port 47998 for WebRTC streaming
4. [PuTTY](https://www.chiark.greenend.org.uk/~sgtatham/putty/latest.html), or other SSH terminal client to connect to the AMI instance.
5. [DCV Client](https://www.amazondcv.com) or Remote Desktop app (For Windows EC2 instance).

## Setup

Follow these steps to launch an AWS EC2 instance:

1. Navigate to the [AWS Marketplace](https://aws.amazon.com/marketplace/search/results?searchTerms=isaac+sim) and search for “isaac sim”.
2. Select one of the instance type below:

**Linux Instance**

**NVIDIA Isaac Sim™ Development Workstation (Linux)**

- This will create an EC2 instance based on Ubuntu.

**Windows Instance**

**NVIDIA Isaac Sim™ Development Workstation (Windows)**

- This will create an EC2 instance based on Windows Server.

3. To deploy an AWS EC2 instance, click the **View purchase options** button.
4. If you have not already subscribed to the software, you will need to *Accept Terms* the first time. (This may take a few minutes to complete.)
5. When the subscription is complete, click the **Continue to Configuration** button.
6. On the *Configure this software* page, click the **Continue to Launch** button.
7. On the *Launch this software* page:
   - Set the **Choose Action** option to **Launch through EC2**.
   - Click the **Launch** button.
8. On the *Launch an instance* page, name your instance.
9. Set the *Instance type* to **g6e.2xlarge** or **g7e.8xlarge**, if not already listed.
10. Set the *Key Pair (login)* to use your pre-configured [key pair](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-key-pairs.html).
11. In the *Network settings* section, select the **Select existing security group** option. In the **Common security groups** dropdown, select your [security group](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-security-groups.html).
12. In the **Summary** section on the right side of the page, click **Launch instance**.
13. Locate your named instance in the table. It will take a few moments for the instance state to change from *Initializing* to *Running*. Once it’s running, it’s available to be connected to.

## Connect

Before you log in, make sure that:

- The AMI instance is running
- [PuTTY](https://www.chiark.greenend.org.uk/~sgtatham/putty/latest.html) (or other SSH terminal software) is installed
- The [DCV Client](https://www.amazondcv.com) is installed
- Your [key pair](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-key-pairs.html) is created

Follow the instructions below depending on the OS you are running and the instance type:

**Linux Instance**

1. Copy the Public IP Address of your instance. You can find this by:
   - Clicking the checkbox next to your instance to select it.
   - In the information panel below the table, find the **Public IPv4 address** and copy it.

2. Open up PuTTY
   - In the *Host Name (or IP Address)* input, paste your instances Public IPv4 address.
   - Expand *Connection > SSH > Auth >* **Credentials**. Browse to the location of your Key Pair, and select it.
   - Select **Open** in the PuTTY dialog to connect.

   **Note**

   Using the Terminal, you can connect using the command `ssh -i <my_key_pair>.pem ubuntu@<public_ip>`.

3. When you are connected to the AMI, change the password. The password **must** be changed for DCV to connect in a later step.
   - Change the password for the Ubuntu account in order to use the DCV client. Use the following command to change the password: `sudo passwd ubuntu`.

   **Note**

   The password needs to be set via SSH each time a new instance is created, this is by design for security.
   - Enter a new password.
   - Check your session is running by using the following command: `sudo dcv list-sessions`. (There should be a ‘console’ session running.)

**Windows Instance**

1. Select your instance from the EC2 page and from the toolbar select **Connect**.
2. On the *Connect to instance* page select the **RDP Client** tab.
3. Set your username and then select **Get password**.
4. Upload your private key file associated with the instance and select **Decrypt password**.
5. Use this username and password to log in when you connect with the [DCV Client](https://www.amazondcv.com) or Remote Desktop app.

### Connect to the Instance with DCV Client

The [DCV Client](https://www.amazondcv.com) is available for Windows, macOS, and Linux. Install it on your local machine, then:

1. Open the locally installed [DCV Client](https://www.amazondcv.com) and enter the Public IP Address of your instance in this format `https://<public_ip>:8443`, followed by clicking **Connect**.
   - If you see the Server Identity Check message, click **Trust and Connect**.
   - Log in by entering the username `ubuntu` (or your Windows username) and the password that was set in a previous step, followed by clicking **Login**.
   - The desktop GUI will now be displayed in the DCV window.

**Note**

You can also use the DCV Web Browser Client by navigating to `https://<public_ip>:8443` on a browser.

You have now logged in and your AWS instance is ready for use.

## Running Isaac Sim

1. Follow the instructions below depending on the EC2 instance type selected in the previous section:

**Linux Instance**

1. Open Terminal and run the commands below:

```console
sudo chown -R ubuntu:root /opt/IsaacSim
cd ~/IsaacSim
./post_install.sh
./warmup.sh
./isaac-sim.sh
```

**Note**

The warm up script may take 15 minutes or longer to complete.

**Windows Instance**

1. Using the File Explorer, navigate to `C:\IsaacSim`.
2. Run `post_install.bat`.
3. Run `warmup.bat`.
4. Run `isaac-sim.bat`.

**Note**

The warm up script may take 15 minutes or longer to complete.

2. Proceed to [Quick Tutorials](Quick_Tutorials.md) to begin the first Basic Tutorial.

**See also**

[Using Omniverse AMIs on the AWS Marketplace](https://docs.omniverse.nvidia.com/developer_workstations/latest/aws/overview.html)

## Running Isaac Sim Container

**Warning**

Isaac Sim livestreaming is designed for use on private or trusted networks. The streaming endpoints do not include authentication or encryption. When deploying on cloud VMs, restrict the streaming ports (49100/tcp, 47998/udp, 8210/tcp) to your client IP in the EC2 Security Group rather than allowing all traffic. If you need broader access, add a reverse proxy with HTTPS/TLS and authentication. Users are responsible for securing any public-facing deployments.

1. Follow the instructions below on a Linux EC2 instance:

**Linux Instance**

1. Open ports for WebRTC Streaming:

```console
sudo ufw allow 49100/tcp comment 'Isaac Sim WebRTC signal'
sudo ufw allow 47998/udp comment 'Isaac Sim WebRTC stream'
sudo ufw allow 8210/tcp  comment 'Isaac Sim web viewer (Docker Compose)'
sudo ufw reload
```

Also add corresponding inbound rules to the EC2 **Security Group**:

| Port | Protocol | Purpose |
| --- | --- | --- |
| `49100` | TCP | WebRTC signaling |
| `47998` | UDP | WebRTC media stream |
| `8210` | TCP | Web viewer (Docker Compose only) |

Restrict the **Source** to your client IP (e.g. `<your-ip>/32`) rather than `0.0.0.0/0` to avoid exposing the unauthenticated stream to the public Internet.

2. Install the NVIDIA Container Toolkit:

```console
# Configure the repository
$ curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
    && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list \
    && \
    sudo apt-get update

# Install the NVIDIA Container Toolkit packages
$ sudo apt-get install -y nvidia-container-toolkit
$ sudo systemctl restart docker

# Configure the container runtime
$ sudo nvidia-ctk runtime configure --runtime=docker
$ sudo systemctl restart docker

# Verify NVIDIA Container Toolkit
$ docker run --rm --runtime=nvidia --gpus all nvcr.io/nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
```

3. Pull the [Isaac Sim Container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim):

```console
$ docker pull nvcr.io/nvidia/isaac-sim:6.0.0
```

4. Create the cached volume mounts on host:

```console
$ mkdir -p ~/docker/isaac-sim/cache/main/ov
$ mkdir -p ~/docker/isaac-sim/cache/main/warp
$ mkdir -p ~/docker/isaac-sim/cache/computecache
$ mkdir -p ~/docker/isaac-sim/config
$ mkdir -p ~/docker/isaac-sim/data/documents
$ mkdir -p ~/docker/isaac-sim/data/Kit
$ mkdir -p ~/docker/isaac-sim/logs
$ mkdir -p ~/docker/isaac-sim/pkg
$ sudo chown -R 1234:1234 ~/docker/isaac-sim
```

5. Run the Isaac Sim container with an interactive Bash session:

```console
$ docker run --name isaac-sim --entrypoint bash -it --gpus all -e "ACCEPT_EULA=Y" --rm --network=host \
    -e "PRIVACY_CONSENT=Y" \
    -v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw \
    -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
    -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
    -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
    -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
    -v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
    -u 1234:1234 \
    nvcr.io/nvidia/isaac-sim:6.0.0
```

**Note**

- By using the `-e "ACCEPT_EULA=Y"` flag, you accept the license agreement of the image found at [NVIDIA Omniverse License Agreement](Licenses.md).
- By using the `-e "PRIVACY_CONSENT=Y"` flag, you opt-in to the data collection agreement found at [Data Collection & Usage](Data_Collection_Usage.md). You may opt-out by not setting this flag.
- The `-e "PRIVACY_USERID=<email>"` flag can optionally be set for tagging the session logs.
- Add the `--runtime=nvidia` flag if there are issues detecting the GPU in the container.

6. Start Isaac Sim with native livestream mode:

```console
$ PUBLIC_IP=$(curl -s ifconfig.me) && ./runheadless.sh --/exts/omni.kit.livestream.app/primaryStream/publicIp=$PUBLIC_IP --/exts/omni.kit.livestream.app/primaryStream/signalPort=49100 --/exts/omni.kit.livestream.app/primaryStream/streamPort=47998
```

7. Connect to the same public IP address of the instance using the [Isaac Sim WebRTC Streaming Client](Installation.md) app.

Alternatively, use Docker Compose to deploy Isaac Sim with a browser-based web viewer instead of the native streaming client:

```console
$ ISAACSIM_HOST=$PUBLIC_IP ISAAC_SIM_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0 \
    docker compose -p isim -f tools/docker/docker-compose.yml up --build -d
```

Then open `http://<PUBLIC_IP>:8210` in a Chromium-based browser. See [Docker Compose Deployment (Isaac Sim + Web Viewer)](Installation.md) or the [Docker README](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md) for full details.

**See also**

- [Container Deployment](Installation.md)
- [Livestream Clients](Installation.md)

---

<!-- page: installation/install_advanced_cloud_setup_azure | Azure Deployment -->

# Azure Deployment

## Requirements

The requirements for running NVIDIA Isaac Sim on Microsoft Azure are:

- A Microsoft Azure Portal account that is able to launch a Virtual Machine with GPU support.
- The Remote Desktop Connection application for connecting into a Windows-based VMI.
- To connect to a graphical desktop on Linux-based VMIs, an application such as [Cendio’s ThinLinc](https://www.cendio.com//) is required to be installed on both the VDI (server) and local workstation (client).

## Setup

Proceed to [Using Omniverse VDIs on the Microsoft Azure Marketplace](https://docs.omniverse.nvidia.com/developer_workstations/latest/azure/overview.html).

---

<!-- page: installation/install_advanced_cloud_setup_gcp | Google Cloud Deployment -->

# Google Cloud Deployment

## Requirements

The requirements for running NVIDIA Isaac Sim on Google Cloud are:

- A Google Cloud account with Compute Engine access that is able to create a Virtual Machine with GPU support.

- A GCP virtual machine with the following recommended specifications:

  **T4**

  - **GPU**: nvidia-tesla-t4
  - **Machine type**: n1-standard-8 or better
  - **Image**: Ubuntu 22.04 LTS

  **L4**

  - **GPU**: nvidia-l4
  - **Machine type**: g2-standard-4 or better
  - **Image**: Ubuntu 22.04 LTS

## Setup

To launch the GCP virtual machine, use the following steps:

1. Search for [GPU Zones](https://cloud.google.com/compute/docs/gpus/gpu-regions-zones) with the NVIDIA T4 or L4 GPU model.

2. Create a [Default VPC network](https://cloud.google.com/vpc/docs/create-modify-vpc-networks).

3. Setup [SSH connection to VM instances](https://cloud.google.com/community/tutorials/ssh-via-iap) using a browser.

4. Follow the steps in [Launch Cloud Shell](https://cloud.google.com/shell/docs/launching-cloud-shell) to start Cloud Shell session on GCP.

5. Run the following command in the Cloud Shell session to create a VM. Replace <project_name> and <instance_name>. The zone is set to **us-central1-a** in this example, but can be replaced with the zones from step 1.

   **T4**

   ```console
   $ gcloud compute \
   --project "<project_name>" \
   instances create "<instance_name>" \
   --zone "us-central1-a" \
   --machine-type "n1-standard-8" \
   --subnet "default" \
   --metadata="install-nvidia-driver=True" \
   --maintenance-policy "TERMINATE" \
   --accelerator type=nvidia-tesla-t4,count=1 \
   --image "ubuntu-2204-jammy-v20230919" \
   --image-project "ubuntu-os-cloud" \
   --boot-disk-size "100" \
   --boot-disk-type "pd-ssd"
   ```

   **L4**

   ```console
   $ gcloud compute \
   --project "<project_name>" \
   instances create "<instance_name>" \
   --zone "us-central1-a" \
   --machine-type "g2-standard-4" \
   --subnet "default" \
   --metadata="install-nvidia-driver=True" \
   --maintenance-policy "TERMINATE" \
   --accelerator type=nvidia-l4,count=1 \
   --image "ubuntu-2204-jammy-v20230919" \
   --image-project "ubuntu-os-cloud" \
   --boot-disk-size "100" \
   --boot-disk-type "pd-ssd"
   ```

6. Follow the steps in [Connect to Linux VMs using Google tools](https://cloud.google.com/compute/docs/instances/connecting-to-instance) to connect to the VM.

7. Follow the steps in [Install NVIDIA driver](https://cloud.google.com/compute/docs/gpus/install-drivers-gpu).

   ```console
   $ curl https://raw.githubusercontent.com/GoogleCloudPlatform/compute-gpu-installation/main/linux/install_gpu_driver.py --output install_gpu_driver.py
   $ sudo python3 install_gpu_driver.py
   ```

8. See [Container Installation](Installation.md) to install the Docker and NVIDIA Container Toolkit.

9. Proceed to [Container Deployment](Installation.md).

---

<!-- page: installation/install_advanced_cloud_setup_tencent | Tencent Cloud Deployment -->

# Tencent Cloud Deployment

## Requirements

Here are the requirements for running NVIDIA Isaac Sim on Tencent Cloud:

- A Tencent Cloud account with Computing Instance access that is able to create a Virtual Machine with GPU support.

- An Cloud Virtual Machine with the following recommended specifications:

  - **GPU**: NVIDIA Tesla T4
  - **Machine type**: [GN7](https://www.tencentcloud.com/document/product/560/19701#GN7)
  - **Image**: Ubuntu Server 18.04.1 LTS

## Setup

To log in to Tencent Cloud, use the following steps:

1. Go to the [Tencent Cloud homepage](https://www.tencentcloud.com/).
2. Click **Log in**.
3. Select enterprise user login, click **CAM user sign in**.
4. Enter **Root account ID**, **Sub-user name**, and **Password**. Then click **Sign in**.
5. Enter the following page:

To launch the Tencent Cloud Virtual Machine, use the following steps:

1. In the **Products** drop-down tab, click **04 Cloud Virtual Machine**.

2. Click **Get Started**.

3. Enter the **Cloud Virtual Machine** page, select **Instances** in the leftmost column, you can create a new instance through the **Create** button, or start an existing instance by using the **Start Up** button. Here, use the **Create** button to create a new instance.

4. Enter the **Cloud Virtual Machine (CVM)** interface as follows, and create a cloud service instance.

5. For Basic configurations, choose **Spot instances** for **T4** graphics card. **China**, **Guangzhou** are selected for the region, **Random** is selected for the Availability Zone. You can also choose according to your needs.

6. For Instance configurations, choose **GPU-based**, **GPU Compute GN7** (that is, **T4** graphics card). For the operating system of the instance, select **Ubuntu**, **18.04** version. Do not check **Install GPU driver automatically**. Select **500GB** or larger capacity for Storage.

7. After **Select basic configurations** is completed, click **Next: Configure network and host**, and click **Confirm**.

8. To create a network, click **create a VPC** and **a subnet** respectively to create a private network and a subnet. Then follow the prompts. For network **Bandwidth**, select **20Mbps**.

   **Note**

   - When creating a **subnet**, the region selection of **Availability zone** must be the same as **Availability zone** of **Instance configurations** in **Select basic configurations** section.

9. Mandatory. Select **Security Group** to ensure that all the ports required for Isaac Sim remote connection are open. For simplicity, you can choose **Open all ports**. During actual operation, to ensure security, you must select a port that is open to the outside world.

   **Note**

   - Pay special attention here, you must ensure that all the ports required by Isaac Sim are opened and secure. Open TCP port **49100** (WebRTC signaling), UDP port **47998** (WebRTC media stream), and TCP port **8210** (web viewer, Docker Compose only). Restrict access to your client IP for security.
   - For streaming client options (native desktop app or web-based viewer via Docker Compose), see [Livestream Clients](Installation.md).

10. For Other Settings, create a key for **ssh** connections. You can select an existing secret key or create a new secret key. The secret key is a file in ***.pem** format.

11. After **Config network and host** is complete, click **Next: Confirm configuration**.

12. After the instance has been created successfully, you can start the instance, and access the instance through the public network IP.

13. See [Container Installation](Installation.md) to install NVIDIA Drivers and other dependencies on the VM.

14. Proceed to [Container Deployment](Installation.md).

---

<!-- page: installation/install_advanced_cloud_setup_alibaba | Alibaba Cloud Deployment -->

# Alibaba Cloud Deployment

## Requirements

The requirements for running NVIDIA Isaac Sim on Alibaba Cloud are:

- An Alibaba Cloud account with ECS Instance access that is able to create a Virtual Machine with GPU support.

- A GPU-accelerated compute-optimized instance with the following recommended specifications:

  - **GPU**: NVIDIA Tesla T4
  - **Instance type**: ecs.gn6i-c40g1.10xlarge
  - **Image**: Ubuntu Server 18.04 LTS

## Setup

To launch the Alibaba ECS Instance, use the following steps:

1. Go to the [Alibaba Cloud homepage](https://us.alibabacloud.com/). Click **Log In**.

2. Select **RAM User** to log in.

3. As shown in the figure below, click the upper left corner, select **Cloud Server ECS**, click **Instance**, and click **Create Instance** to enter the instance creation interface.

4. Create instance - basic configuration.

   As shown in the figure below, the basic configuration (configure as needed):

   - Choose payment mode.
   - Select the region and available area.
   - Select the instance, here select **T4** GPU.
   - The usage time of preemptible instances.
   - Number of purchased instances: **1**.
   - Select image: **Ubuntu**, **18.04 64 bit**.
   - Select storage, and set the cloud disk size to **500G**.
   - Click **Next: Network and Security Groups**.

5. Create instance - Network and Security Group as shown below, network and security group (configure as needed).

6. Select the network, you can select an existing network, such as **isaac-sim-vpc-sh / vpc-uf6uov4wgyl1ru928mlbk** in this example. Or create a new **VPC**, click **Go to the console to create>**. A new **private network** can be created.

7. Select a security group, you can select an existing security group, such as **isaac-sim-open-all-ports/sg-uf6ix68ocmepok99yn2v** in this example. Or create a new security group, click **New Security Group>**. You can create a new **Security Group**.

   **Note**

   - Pay special attention here to ensure that all the ports required by Isaac Sim are opened and secure. Open TCP port **49100** (WebRTC signaling), UDP port **47998** (WebRTC media stream), and TCP port **8210** (web viewer, Docker Compose only). Restrict access to your client IP for security.
   - For streaming client options (native desktop app or web-based viewer via Docker Compose), see [Livestream Clients](Installation.md).

8. Open ports as needed.

9. Click **Next: System Configuration**.

10. Create instance - system configuration as shown below, the system configuration (configure as needed).

    - Login credentials, select **key pair**.
    - Login name, select **root**.
    - Key pair, you can choose an existing key, or create a new key, the key is a file in **.pem** format.
    - Instance name.
    - Click **Next: Group Settings**.

11. Create instance - group configuration.

    - The default setting is good.
    - Click **Confirm Order**.

12. Confirm the order.

    - Click **Create instance**.

13. After the instance has been created successfully, you can start the instance, and access the instance through the public network IP.

14. See [Container Installation](Installation.md) to install NVIDIA drivers and other dependencies on the VM.

15. Proceed to [Container Deployment](Installation.md).

---

<!-- page: installation/install_advanced_cloud_setup_volcano | Volcano Engine Deployment -->

# Volcano Engine Deployment

## Requirements

Volcano Engine provides veOmniverse services which are fully equipped with Isaac Sim, Isaac Lab, and Isaac Sim assets, all integrated with Nucleus. Additionally, Volcano Engine offers a wealth of ready-to-use USD assets, enabling to leverage high-quality resources for realistic simulations. The requirements for running Omniverse Isaac Sim on Volcano Engine simply are :

- A Volcano Engine account with access to the veOmniverse, which can create a launcher service with GPU support.

- A GPU-accelerated compute-optimized instance with the following recommended specifications:

  - **GPU**: NVIDIA L40
  - **Service specification**: 仿真计算ls1n2.1x
  - **Image**: Ubuntu Server 22.04 LTS

## Setup

To launch veOmniverse Server, use the following steps:

1. Go to the [Volcano Engine](https://www.volcengine.com/) homepage. Follow the path in the image to select the veOmniverse product.
2. Click the login （登陆）button in the top right corner to log in to Volcano Engine.
3. If you haven’t applied for veOmniverse access yet, you will see the interface below. Click the “Apply for Experience”（申请体验）button as shown in the image to request service access from the Volcano team.
4. Once you have applied for the access and received approval, you can directly log in to the [veOmniverse console](https://console.volcengine.com/omniverse) and be directed to the launcher page.
5. On the launcher page, as shown in the image below, you can create and manage launcher services that can run NVIDIA Isaac Sim and Omniverse Nucleus.
6. Creating a launcher is a simple process. Click the “Create” button in the top left corner to enter the creation page. Fill in the basic information, select the simulation computing service “仿真计算Is1n2.1x” and proceed to create it with payment.
7. Once the creation is completed, you can manage the launcher services on the list page. Simply copy the IP address and login credentials to access remotely via VDI.
8. After logging into the launcher, the system comes pre-installed with commonly used tools such as Isaac Sim and Isaac Lab. These tools are continuously updated and ready for direct use.

---

<!-- page: installation/install_advanced_cloud_setup_baidu | Baidu Cloud Deployment -->

# Baidu Cloud Deployment

## Requirements

Baidu AIHC Platform provides rapid deployment of Isaac Sim and pre-installs some USD assets for Isaac Sim. The requirements for running NVIDIA Isaac Sim on Baidu AIHC are as follows:

- Possess an account with access to Baidu AIHC Platform, and be able to purchase AIHC resource pools and GPU nodes.
- GPU-accelerated nodes, with recommended types including L20.

## Setup

To start the deployment of Isaac Sim on Baidu AIHC Platform, follow the steps below:

1. Navigate to the [Baidu AIHC Platform](https://cloud.baidu.com/product/aihc.html?track=d14999a11fc652a0f2b2c64cad2eae4400c75f47500d0870) homepage. As shown in the figure below, select “**Buy Now**” to access the **Baidu · AI Heterogeneous Computing Platform**.
2. As shown in the figure, first select “**Quick Start**” in the left navigation bar, then search for “Isaac Sim” — you will find the quick start guide for Isaac Sim immediately.
3. After accessing it, select “**Open in Development Machine**” and fill in the following information:
   1. Resource Configuration
   
      1. Enter the instance name
      2. Version Content Selection Isaac Sim
      3. Select the already created resource pool and queue
      4. Resource Specifications: Choose GPU type (L20), number of GPUs (1), CPU cores (8 or more), and memory (64GiB or more)
   
   2. Environment Configuration:
   
      1. Enter the cloud disk capacity (500GiB recommended)
      2. Storage Mounting: Mount the USD assets of Isaac Sim to the container by default
   
   3. Access Configuration: Select as needed
   
   4. Then confirm the payment and create the instance
4. After successful creation, you can log in to the development machine using WebIDE.

---

<!-- page: installation/install_advanced_remote_setup | Remote Workstation Deployment -->

# Remote Workstation Deployment

## Requirements

The requirements for running NVIDIA Isaac Sim on a headless remote workstation are:

- See [System Requirements](Installation.md).
- See [Container Installation](Installation.md).

## Setup

Follow these steps to access a remote Ubuntu workstation:

1. If you have access to the remote workstation physically, install an SSH server to allow remote access:

   ```console
   $ sudo apt update
   $ sudo apt install openssh-server
   ```

2. Run the following command to get the remote workstation IP address:

   ```console
   $ ifconfig
   ```

3. Run the following command to access the remote workstation:

   ```console
   $ ssh <remote_workstation_username>@<remote_workstation_ip_address>
   <remote_workstation_username>@<remote_workstation_ip_address>'s password:
   ```

4. Proceed to [Container Deployment](Installation.md).

---

<!-- page: installation/manual_livestream_clients | Livestream Clients -->

# Livestream Clients

This section shows you the methods of livestreaming a headless instance of Isaac Sim.

**Warning**

Isaac Sim livestreaming (both the native desktop client and the web-based viewer) is designed for use on private or trusted networks. The streaming endpoints do not include authentication or encryption. Do **not** expose them on the public Internet without additional safeguards such as a reverse proxy with HTTPS/TLS and authentication (e.g. nginx with SSL certificates and basic auth). When deploying on cloud VMs, restrict the streaming ports to your client IP using firewall rules. Users are responsible for securing any public-facing deployments.

**Note**

- Only one method of streaming can be used at a time for each Isaac Sim instance.
- Only one client can access an Isaac Sim instance at a time.
- To exit the Isaac Sim app remotely: Click the **File** menu, then click **Exit** in the streamed Isaac Sim app. Next, close the Isaac Sim WebRTC Streaming Client app.
- Livestreaming is not supported when Isaac Sim is run on the A100 GPU. NVENC (NVIDIA Encoder) is required for livestreaming and is not included in the A100 GPU.
- See [Video Encode and Decode Support Matrix](https://developer.nvidia.com/video-encode-decode-support-matrix) for supported GPU with NVENC.
- By downloading or using the NVIDIA Isaac Sim WebRTC Streaming Client, you agree to the [NVIDIA Isaac Sim WebRTC Streaming Client License Agreement](Licenses.md).
- Client platform support and Isaac Sim host platform support are separate. Use the downloads listed in the [Latest Release](Installation.md) section for supported client packages.

There are two ways to connect to a livestreaming Isaac Sim instance:

- **Isaac Sim WebRTC Streaming Client** — A native desktop application available for Windows, macOS, and Linux. Download it from the [Latest Release](Installation.md) section. Best suited for local or same-network connections.
- **Web-based viewer (Docker Compose)** — A browser-based client deployed alongside Isaac Sim using Docker Compose. Runs in any Chromium-based browser with no installation required. Recommended for cloud and remote deployments. See [Web-Based Streaming Client (Docker Compose)](Installation.md) below.

## Isaac Sim WebRTC Streaming Client

Isaac Sim WebRTC Streaming Client is the recommended streaming client to view Isaac Sim remotely on your desktop or workstation without a powerful GPU.

1. To use the Isaac Sim WebRTC Streaming Client, run Isaac Sim using one of the following methods:

**Linux**

See [Workstation Installation](Installation.md) for full installation instructions.

```bash
cd ~/isaacsim
./isaac-sim.streaming.sh
```

**Windows**

See [Workstation Installation](Installation.md) for full installation instructions.

```bat
cd C:\isaacsim
isaac-sim.streaming.bat
```

**Docker (x86_64)**

See [Container Installation](Installation.md) for full installation instructions.

```bash
cd /isaac-sim
./runheadless.sh
```

**Important**

The container must be started with `--network=host` for livestreaming to work. Docker bridge networking (`-p` port mapping) does not work with WebRTC because the host IP is not reachable from inside the container’s network namespace.

For a simpler setup, Docker Compose is recommended for containerized streaming. It handles volume mounts, GPU assignment, networking, and health checks automatically. See [Web-Based Streaming Client (Docker Compose)](Installation.md) below or the [Docker README](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md) for details.

**PIP**

See [Python Environment Installation](Installation.md) for full installation instructions.

```bash
isaacsim isaacsim.exp.full.streaming --no-window
```

**Python Sample**

See [Python Environment](Python_Scripting_and_Tutorials.md) for full installation instructions.

```bash
./python.sh standalone_examples/api/isaacsim.simulation_app/livestream.py
```

**Note**

- The machine running Isaac Sim must have an NVIDIA GPU with NVENC support and a compatible NVIDIA driver. On Linux hosts, `nvidia-smi` confirms the GPU and driver version. In containers, confirm the NVIDIA Container Toolkit exposes the encode library with `ldconfig -p | grep libnvidia-encode`.
- To run Isaac Sim on remote instance to be connected via the Internet, add these flags: `--/exts/omni.kit.livestream.app/primaryStream/publicIp=<PUBLIC_IP> --/exts/omni.kit.livestream.app/primaryStream/signalPort=49100 --/exts/omni.kit.livestream.app/primaryStream/streamPort=47998`
- For an example in a Docker container:

```bash
PUBLIC_IP=$(curl -s ifconfig.me) && ./runheadless.sh --/exts/omni.kit.livestream.app/primaryStream/publicIp=$PUBLIC_IP --/exts/omni.kit.livestream.app/primaryStream/signalPort=49100 --/exts/omni.kit.livestream.app/primaryStream/streamPort=47998
```

- Use the same Public IP in the **Isaac Sim WebRTC Streaming Client** app.

- The following ports must be opened on the host running Isaac Sim:

  | Port | Protocol | Purpose |
  | --- | --- | --- |
  | `49100` | TCP | WebRTC signaling |
  | `47998` | UDP | WebRTC media stream |
  | `8210` | TCP | Web viewer (Docker Compose only) |

- If the client shows a black screen or the ports are not listening, first confirm the Isaac Sim app reached the loaded state. For containers, confirm the container was started with `--network=host`. For cloud or remote hosts, confirm the public IP passed to Isaac Sim is the same IP used by the client. Firewalls must allow both TCP `49100` and UDP `47998`; opening only TCP ports is not sufficient for WebRTC media.

2. Make sure that the Isaac Sim app is loaded and ready. It can take a few minutes for Isaac Sim to be completely loaded the first time.
3. To confirm this, look for the following message in the terminal/console output or the application logs. This line may not appear when running using PIP or Python Sample.

```console
Isaac Sim Full Streaming App is loaded.
```

4. Download **Isaac Sim WebRTC Streaming Client** from the [Latest Release](Installation.md) section for your platform.
5. Run the **Isaac Sim WebRTC Streaming Client** app.

6. Use the default **127.0.0.1** IP address as the server to connect to a local instance of Isaac Sim.
7. Click **Connect**. The connection process may take a few moments. You should see the Isaac Sim interface appear in the client window once connected.

**Note**

- Isaac Sim WebRTC Streaming Client is recommended to be used within the same network as an Isaac Sim headless instance.

- To connect to a headless instance of Isaac Sim in the same network, replace **127.0.0.1** with the IP address of the machine running Isaac Sim.

- On Linux: install the Debian package.

  - Debian package (Ubuntu / Debian, with menu integration):
  
    ```bash
    sudo dpkg -i ./isaacsim-webrtc-streaming-client-*-linux-*.deb
    sudo apt -f install
    dpkg -l | grep isaacsim-webrtc-streaming-client
    ```
  
    Then launch **Isaac Sim WebRTC Streaming Client** from the application menu or run `isaacsim-webrtc-streaming-client` from a terminal.
  
  - No FUSE or AppImage runtime is required by the package; it runs on Ubuntu 22.04, 24.04, and later without additional system libraries beyond a standard desktop environment.
  
  - On Ubuntu 24.04 or later, Electron’s sandbox requires unprivileged user namespaces. If the client fails to launch with a SUID sandbox error, enable them with:
  
    ```bash
    sudo sysctl -w kernel.unprivileged_userns_clone=1
    sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0
    ```
  
    The `sysctl -w` settings are temporary and reset after reboot. To make them persistent, add them to a file under `/etc/sysctl.d/`:
  
    ```bash
    sudo tee /etc/sysctl.d/99-electron-sandbox.conf >/dev/null <<'EOF'
    kernel.unprivileged_userns_clone=1
    kernel.apparmor_restrict_unprivileged_userns=0
    EOF
    sudo sysctl --system
    ```

- On Windows:

  - If you have issues connecting to a local or remote Isaac Sim instance, make sure the */kit/kit.exe* and **Isaac Sim WebRTC Streaming Client** app is on the allow list in the Windows Firewall.

- On Mac:

  - Open the DMG file then click and drag the **Isaac Sim WebRTC Streaming Client** app to the **Applications** folder icon to install.
  - When streaming Isaac Sim app, use `Ctrl+C` and `Ctrl+V` to copy and paste respectively within the streamed app.
  - To copy from host to client, use `⌘C` and `Ctrl+V`.

- To reload the connection, click **Reload** in the **View** menu. This may be useful if you see a blank screen after some time.

## Web-Based Streaming Client (Docker Compose)

As an alternative to the native desktop client, you can stream Isaac Sim to any Chromium-based browser using a web-based WebRTC client deployed alongside Isaac Sim via Docker Compose.

For full details on Docker Compose configuration, multi-instance deployment, and environment variables, see the [Docker README](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md).

This method does not require downloading or installing a native application. The web viewer is built from the [NVIDIA Omniverse Web SDK](https://docs.omniverse.nvidia.com/ov-web-sdk/latest/web-sample/overview.html) (`@nvidia/create-ov-web-rtc-app`) and connects to Isaac Sim over WebRTC.

**Note**

Docker Compose web viewer deployment is supported only on Ubuntu hosts and DGX Spark systems. Windows hosts, including WSL, are not supported.

**Quick Start:**

```bash
# Create cache/log mounts (use uid 1234 to match container user)
mkdir -p ~/docker/isaac-sim/{cache/main,cache/computecache,config,data,logs,pkg}
mkdir -p ~/.cache/ov/hub
sudo chown -R 1234:1234 ~/docker ~/.cache/ov/hub

# Build the Isaac Sim image (skip if using a prebuilt NGC image)
./tools/docker/prep_docker_build.sh --build --x86_64
./tools/docker/build_docker.sh --x86_64

# Launch Isaac Sim + web viewer
docker compose -p isim -f tools/docker/docker-compose.yml up --build -d

# Check the web viewer URL
docker compose -p isim logs web-viewer
```

**Note**

On DGX Spark, use `--aarch64` instead of `--x86_64` in the build commands above.

Open the URL shown in the logs (e.g. `http://<host-ip>:8210`) in a Chromium-based browser.

If Docker Compose reports a Hub startup or connectivity issue after a previous test, restart the Hub container from [Hub Workstation Cache](Installation.md) and retry Docker Compose.

To use a prebuilt NGC image instead of building locally:

```bash
ISAAC_SIM_IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0 docker compose -p isim -f tools/docker/docker-compose.yml up --build -d
```

**Keyboard Shortcuts:**

| Action | Windows / Linux | Mac |
| --- | --- | --- |
| Copy / paste | **Ctrl+C** / **Ctrl+V** | **Ctrl+C** / **Ctrl+V** |
| Refresh the browser page | **F5** or **Ctrl+R** | **Fn+F5** or **Cmd+R** |
| Maximize viewport in Isaac Sim | **F7** | **Fn+F7** |
| Toggle browser fullscreen | **F11** | **Shift+Fn+F11** |
| Open DevTools | **F12** | **Fn+F12** or **Cmd+Option+I** |

**Note**

- The browser Clipboard API requires a secure context. When accessing the web viewer over HTTP from a non-localhost address, clipboard forwarding to Isaac Sim is blocked. To enable it in Chrome, open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add the web viewer URL (e.g. `http://192.168.1.100:8210`), and relaunch Chrome.
- The web viewer supports multi-instance deployment with dedicated GPUs, custom ports, and more. See the [Docker README](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md) for full configuration details.

---

<!-- page: installation/install_python | Python Environment Installation -->

# Python Environment Installation

This section presents the following contents:

- [Install Isaac Sim using PIP](Installation.md) in a (virtual) Python environment
- Using the Isaac Sim [Default Python Environment](Installation.md)

# Install Isaac Sim using PIP

**Note**

- Isaac Sim requires **Python 3.12**. Visit the [Python download page](https://www.python.org/downloads/) to get a suitable version.
- On Linux, GLIBC 2.35+ (`manylinux_2_35_x86_64`) version compatibility is required for pip to discover and install the Python packages. Check the GLIBC version using the command `ldd --version`.
- On Windows, it may be necessary to [enable long path](https://pip.pypa.io/warnings/enable-long-paths) support to avoid installation errors due to OS limitations.

**Note**

**Building Isaac Sim pip wheels from source.** To produce your own `.whl` files (for example, to test a local modification or a specific branch) instead of installing the pre-built wheels below, see the [PIP Packages](https://github.com/isaac-sim/IsaacSim/blob/main/README.md#pip-packages) section of the Isaac Sim GitHub README.

Isaac Sim provides several Python [namespace packages](https://packaging.python.org/en/latest/guides/packaging-namespace-packages/) that allow you to compose an Isaac Sim app by parts using a Python package manager (for example: [pip](https://pip.pypa.io/)). The following tables list the available *Isaac Sim - Python packages*.

| Package | Description |
| --- | --- |
| `isaacsim` | A metapackage that defines optional dependencies for installing some or all of the other Python packages |
|  |  |
| `isaacsim-kernel` | Isaac Sim kernel |
| `isaacsim-app` | Isaac Sim components for application setup |
| `isaacsim-asset` | Isaac Sim components for asset import, creation and management |
| `isaacsim-benchmark` | Isaac Sim components for benchmarking |
| `isaacsim-code-editor` | Isaac Sim components for scripting and code edition |
| `isaacsim-core` | Isaac Sim core extensions and APIs |
| `isaacsim-cortex` | Isaac Sim components to enable the Cortex decision framework for intelligent robot behavior |
| `isaacsim-example` | Isaac Sim examples |
| `isaacsim-gui` | Isaac Sim components for the graphical user interface (GUI) |
| `isaacsim-replicator` | Isaac Sim components to enable the Replicator framework for synthetic data generation pipelines and services |
| `isaacsim-rl` | Isaac Sim components for reinforcement learning |
| `isaacsim-robot` | Isaac Sim’s robot models and APIs |
| `isaacsim-robot-motion` | Isaac Sim components for motion generation pipelines and algorithms |
| `isaacsim-robot-setup` | Isaac Sim components for robot setup |
| `isaacsim-ros2` | Isaac Sim components for ROS 2 system integration |
| `isaacsim-sensor` | Isaac Sim components to simulate sensors |
| `isaacsim-storage` | Isaac Sim components for storage system |
| `isaacsim-template` | Isaac Sim templates |
| `isaacsim-test` | Isaac Sim components for testing |
| `isaacsim-utils` | Isaac Sim utilities |

| Package | Description |
| --- | --- |
| `isaacsim-extscache-kit` | Kit extensions cache for Isaac Sim |
| `isaacsim-extscache-kit-sdk` | Kit-SDK extensions cache for Isaac Sim |
| `isaacsim-extscache-physics` | Physics extensions cache for Isaac Sim |

## Installation Using PIP

1. Create and activate the virtual environment (optional, but highly recommended):

   **venv module**

   **Ubuntu**

   ```text
   python3.12 -m venv env_isaacsim
   source env_isaacsim/bin/activate
   ```

   **Windows**

   ```batch
   python3.12 -m venv env_isaacsim
   env_isaacsim\Scripts\activate
   ```

   **Conda**

   ```text
   conda create -n env_isaacsim python=3.12
   conda activate env_isaacsim
   ```

   Make sure pip is updated (`pip install --upgrade pip`) after activating the environment and before proceeding with installation.

2. Install PyTorch compiled with CUDA enabled:

   **CUDA 12**

   ```text
   pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
   ```

   **CUDA 13**

   ```text
   pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
   ```

3. Install *Isaac Sim - Python packages*:

   **(Virtual) Python environment**

   **Full Isaac Sim**

   ```text
   pip install isaacsim[all,extscache]==6.0.0.1 --extra-index-url https://pypi.nvidia.com
   ```

   **Isaac Sim Bundle**

   ```text
   pip install isaacsim[BUNDLE]==6.0.0.1 --extra-index-url https://pypi.nvidia.com
   ```

   | Bundle | Description |
   | --- | --- |
   | `all` | Install all the main Python packages |
   | `extscache` | Install the packages that cache the Omniverse extension dependencies |
   | `compatibility-check` | Install the packages to run the Isaac Sim Compatibility Checker extension |
   | `ros2` | Install all the packages that enable ROS 2 system integration |

   **Specific Isaac Sim Package**

   ```text
   pip install isaacsim-PACKAGE_SUBNAME==6.0.0.1 --extra-index-url https://pypi.nvidia.com
   ```

   **Notebook (for example: Jupyter, Colab)**

   **Full Isaac Sim**

   ```text
   !pip install isaacsim[all,extscache]==6.0.0.1 --extra-index-url https://pypi.nvidia.com
   ```

   **Isaac Sim Bundle**

   ```text
   !pip install isaacsim[BUNDLE]==6.0.0.1 --extra-index-url https://pypi.nvidia.com
   ```

   | Bundle | Description |
   | --- | --- |
   | `all` | Install all the main Python packages |
   | `extscache` | Install the packages that cache the Omniverse extension dependencies |
   | `compatibility-check` | Install the packages to run the Isaac Sim Compatibility Checker extension |
   | `ros2` | Install all the packages that enable ROS 2 system integration |

   **Specific Isaac Sim Package**

   ```text
   !pip install isaacsim-PACKAGE_SUBNAME==6.0.0.1 --extra-index-url https://pypi.nvidia.com
   ```

   The installation path can be queried with the command `pip show isaacsim`.

## Running Isaac Sim

**Note**

You must agree and accept the [Omniverse License Agreement](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/common/licenses.html) (EULA) to use Isaac Sim. The EULA can be accepted in two ways, through system environment variables or by responding to a prompt:

**Prompting at Runtime**

The first time `isaacsim` is imported, a prompt asks you to accept the EULA at runtime. After the EULA is accepted, you will not see it again. If the EULA is not accepted, the execution will be terminated.

```ini
By installing or using Omniverse Kit, I agree to the terms of NVIDIA OMNIVERSE LICENSE AGREEMENT (EULA)
in https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html

Do you accept the EULA? (Yes/No):
```

**Environment Variable**

By setting the `OMNI_KIT_ACCEPT_EULA` environment variable to `YES`, `Y` or `1` (case insensitive), the interpreter will not prompt for EULA acceptance at runtime.

**Command line Interface**

**Ubuntu**

```bash
export OMNI_KIT_ACCEPT_EULA=YES
```

**Windows**

```batch
set OMNI_KIT_ACCEPT_EULA=YES
```

**Python Script**

Add the following statements at the beginning of the script or notebook cell before importing `isaacsim`:

```python
import os

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
```

**Warning**

- Some Python packages required by some Isaac Sim extensions or examples may not be included as dependencies. However, it is possible to install them using the command `pip install DEPENDENCY_NAME`.
- On DGX Spark / [aarch64 architecture](Installation.md), it may be necessary to preload (`LD_PRELOAD`) the `libgomp` shared library for some modules to be loaded. When the `isaacsim` package is imported, a check will be performed, after which a message providing preload instructions may be displayed.

### Launching Isaac Sim Experiences

**Hint**

To launch the (standard) Isaac Sim app, run the `isaacsim` command in the terminal.

The installation registers a Python entry point (`isaacsim`) that allows launching experience (`.kit`) files. The experience file can be defined by its:

- absolute or relative file path

- file name, with/without `.kit` file extension (search paths: `isaacsim/apps`, `omni/apps`)

  ```bash
  isaacsim path/to/experience_file.kit [arguments]
  ```

The following table lists the most common *Isaac Sim - Python packages* commands to launch experiences:

| Command | Description |
| --- | --- |
| `isaacsim isaacsim.exp.compatibility_check` | Compatibility check: a lightweight extension that programmatically checks for Isaac Sim requirements. |
| `isaacsim isaacsim.exp.full` | Standard Isaac Sim app, as it is executed from binary. It is the default experience if no experience file is specified (for example: `isaacsim`). |
| `isaacsim isaacsim.exp.full.streaming --no-window` | Headless livestreaming Isaac Sim (WebRTC protocol). Connect using the native [WebRTC Streaming Client](Installation.md). See [Livestream Clients](Installation.md) for all streaming options. |

### Running Python Scripts

Run the following command to execute a Python script in the (virtual) environment:

```bash
python path/to/script.py
```

### Running in Interactive Interpreter or Notebooks

When running in interactive interpreter or Notebooks (for example: Jupyter, Colab), you must import the `isaacsim` package to access the [SimulationApp](Python_Scripting_and_Tutorials.md) class. For convenience, the `isaacsim` package exposes that class (implemented in the `isaacsim.simulation_app` extension).

**Using *isaacsim***

```python
import isaacsim
from isaacsim.simulation_app import SimulationApp

simulation_app = SimulationApp({"headless": True})
# perform any Isaac Sim / Omniverse imports after instantiating the class
```

**Using *isaacsim.simulation_app***

```python
import isaacsim
from isaacsim.simulation_app import SimulationApp

simulation_app = SimulationApp({"headless": True})
# perform any Isaac Sim / Omniverse imports after instantiating the class
```

**Note**

Calling the `SimulationApp.close` method on Notebooks causes a kernel interruption and termination.

## Generating VS Code Settings

Because of the structure resulting from the installation, VS Code IntelliSense (code completion, parameter info, and member lists) will not work by default. To set it up (define the search paths for import resolution, the path to the default Python interpreter, and other settings), for a given workspace folder, run the following command:

```bash
python -m isaacsim --generate-vscode-settings
```

**Note**

The command will generate a `.vscode/settings.json` file in the workspace folder. If the file already exists, it will be overwritten (a confirmation prompt will be shown first).

# Default Python Environment

It is possible to run Isaac Sim natively from Python rather than as a standalone executable. This provides more low-level control over how to initialize, setup, and manage an Omniverse application. Isaac Sim provides a built-in Python 3.12 environment that packages can use, similar to a system-level Python install. We recommend using this Python environment when running the Python scripts.

Run the following from the Isaac Sim root folder to start a Python script in this environment:

```bash
./python.sh path/to/script.py
```

**Note**

- On Windows use `python.bat` instead of `python.sh`.

- If you need to install additional packages using *pip*, run the following:

  ```bash
  ./python.sh -m pip install name_of_package_here
  ```

See the [Python Environment](Python_Scripting_and_Tutorials.md) manual for more details about `python.sh`.

## Jupyter Notebook Setup

Jupyter Notebook is supported on Linux only.

Jupyter Notebooks that use Isaac Sim can be executed as follows:

```bash
./jupyter_notebook.sh path/to/notebook.ipynb
```

The first time you run `jupyter_notebook.sh`, it installs the Jupyter Notebook package into the Isaac Sim Python environment, this can take several minutes.

See the [Jupyter Notebook](Development_Tools.md) documentation for more details.

## Visual Studio Code Support

Using Visual Studio Code for tutorials and examples is recommended.

The Isaac Sim package provides a `.vscode` workspace with a pre-configured environment that provides the following:

- Launch configurations for running in standalone Python mode or the interactive GUI
- An environment for Python auto-complete

You can open this workspace by opening the main Isaac Sim package folder in Visual Studio Code (VS Code).

See the [Visual Studio Code (VS Code)](Development_Tools.md) documentation for details about the VS Code workspace.

## Advanced: Running in Docker

Start the Docker container following the instructions in [Container Deployment](Installation.md) up to step 7.

After the Isaac Sim container is running, you can run a Python script or Jupyter Notebook from the sections above.

**Note**

- You can install additional packages using *pip*:

  ```bash
  ./python.sh -m pip install name_of_package_here
  ```

- See [Save Docker Image](Installation.md) for committing the image and making the Python setup installation persistent.

---

<!-- page: installation/install_ros | ROS 2 Installation (Default) -->

# ROS 2 Installation (Default)

NVIDIA Isaac Sim provides a ROS 2 bridge for ROS system integration. The same set of common components are used to define the types of data being published and received by the simulator.

Isaac Sim supported ROS distros are:

| Platform | ROS 2 |
| --- | --- |
| Ubuntu 24.04 | Jazzy (recommended) |
| Ubuntu 22.04 | Humble, Jazzy |
| Windows 11 | Humble |

For the ROS 2 bridge, Isaac Sim is compatible with **ROS 2 Jazzy** and **ROS 2 Humble**.

**Attention**

**Experimental: Native ROS 2 Distro Support** – Isaac Sim now experimentally supports loading any ROS 2 distro that is natively installed on your platform (Ubuntu 22.04 or Ubuntu 24.04). To use this, source your locally installed ROS 2 distro and launch Isaac Sim from the same terminal. While Humble and Jazzy remain the officially tested and recommended distros, other natively supported distros may work with this workflow.

ROS 2 Jazzy on Ubuntu 24.04 is recommended. If you wish to proceed with any other configuration, refer to the ROS 2 installation guide for your platform, [ROS 2 Installation (Other Platforms)](Installation.md).

All steps moving forward assume you are using **Ubuntu 24.04 and ROS 2 Jazzy**.

# Install ROS 2 (Ubuntu 24.04 and ROS 2 Jazzy)

1. Download ROS 2 Jazzy following the instructions on the official website:

   - [ROS 2 Jazzy Ubuntu 24.04](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debians.html)

2. (Optional) Run the command below to install the package on your system. If you have built ROS 2 from source, clone the package and include it in your ROS 2 installation workspace before re-building. If you don’t need to run the vision_msgs publishers, you can skip this step. Some message types (`Detection2DArray` and `Detection3DArray`, which are used for publishing bounding boxes) in the ROS 2 Bridge depend on the [vision_msgs_package](https://github.com/ros-perception/vision_msgs/tree/ros2).

   ```c++
   sudo apt install ros-jazzy-vision-msgs
   ```

3. (Optional) Run the command below to install the package on your system. If you have built ROS 2 from source, clone the package and include it in your ROS 2 installation workspace before re-building. If you don’t need to run the `ackermann_msgs` publishers/subscribers, you can skip this step. Some message types (`AckermannDriveStamped` used for publishing and subscribing to Ackermann steering commands) in the ROS 2 Bridge depend on the [ackermann_msgs_package](https://github.com/ros-drivers/ackermann_msgs/tree/ros2).

   ```c++
   sudo apt install ros-jazzy-ackermann-msgs
   ```

4. Ensure that the ROS environment is sourced in the terminal or in your `~/.bashrc` file. You must perform this step each time and before using any ROS commands.

   ```c++
   source /opt/ros/jazzy/setup.bash
   ```

To install the ROS 2 workspaces and run our tutorials, follow the steps in the [Isaac Sim ROS Workspaces](Installation.md) section.

# Isaac Sim ROS Workspaces

The ROS 2 workspaces contain the necessary packages to run our ROS 2 tutorials and examples.

## Included ROS 2 Packages

A list of sample ROS 2 packages created for NVIDIA Isaac Sim:

- **carter_navigation**: Contains the required launch file and ROS 2 navigation parameters for the NVIDIA Carter robot.
- **cmdvel_to_ackermann**: Contains a script file and launch file used to convert command velocity messages (Twist message type) to Ackermann Drive messages (`AckermannDriveStamped` message type).
- **custom_message**: Contains the required launch file and ROS 2 navigation parameters for the NVIDIA Carter robot.
- **h1_fullbody_controller**: Contains the required launch files, parameters and scripts for running a full body controller for the H1 humanoid robot.
- **isaac_compressed_image_decoder**: Contains a decoder node for converting H.264 compressed images (`sensor_msgs/CompressedImage`) back to raw `sensor_msgs/Image` messages using [PyAV](https://pyav.org/).
- **isaac_moveit**: Contains the launch files and parameter to run Isaac Sim with the MoveIt2 stack.
- **isaac_ros_navigation_goal**: Used to automatically set random or user-defined goal poses in ROS 2 Navigation.
- **isaac_ros2_messages**: A custom set of ROS 2 service interfaces for retrieving poses as well as listing prims and manipulate their attributes.
- **isaacsim_bringup**: Contains launch files and scripts for running and launching Isaac Sim as a ROS 2 node.
- **isaac_tutorials**: Contains launch files, RViz2 config files, and scripts for the tutorial series.
- **iw_hub_navigation**: Contains the required launch file and ROS 2 navigation parameters for the iw.hub robot.

**Important**

Source your ROS 2 workspace each time a new terminal is opened or whenever a new ROS 2 package is included. Then, run Isaac Sim from the same terminal.

## Setup ROS 2 Workspaces

To run the ROS 2 tutorials and examples, it’s necessary to source your ROS 2 installation workspace in the terminal you plan to work in.

1. To build the Isaac Sim ROS workspaces, ensure you have a system install of the [Install ROS 2 (Ubuntu 24.04 and ROS 2 Jazzy)](Installation.md).

   **Important**

   You are also able to build the workspaces using a ROS Docker container, as described in [Running ROS in Docker Containers](Installation.md). Return to this step after setting up your Docker container.

2. Clone the Isaac Sim ROS Workspace Repository from [https://github.com/isaac-sim/IsaacSim-ros_workspaces](https://github.com/isaac-sim/IsaacSim-ros_workspaces).

   A few ROS packages are needed to go through the Isaac Sim ROS 2 tutorial series. The entire ROS 2 workspaces are included with the necessary packages.

3. If you have built ROS 2 from source, replace the `source /opt/ros/<ros_distro>/setup.bash` command with `source <path_ros2_ws>/install/setup.bash` before building additional workspaces.

4. To build the ROS 2 workspace, you might need to install additional packages:

   ```bash
   # For rosdep install command
   sudo apt install python3-rosdep build-essential
   # For colcon build command
   sudo apt install python3-colcon-common-extensions
   ```

5. Ensure that your native ROS 2 has been sourced:

   ```bash
   source /opt/ros/jazzy/setup.bash
   ```

6. Resolve any package dependencies from the root of the ROS 2 workspace by running the following command:

   ```bash
   cd jazzy_ws
   git submodule update --init --recursive # If using docker, perform this step outside the container and relaunch the container
   rosdep install -i --from-path src --rosdistro jazzy -y
   ```

7. Build the workspace:

   ```bash
   colcon build
   ```

   Under the root directory, new `build`, `install`, and `log` directories are created.

8. To start using the ROS 2 packages built within this workspace, open a new terminal and source the workspace with the following commands:

   ```bash
   source /opt/ros/jazzy/setup.bash
   cd jazzy_ws
   source install/local_setup.bash
   ```

# Configuring Options and Enabling Internal ROS Libraries (Optional)

If you require ROS Docker containers and do not have a native installation of ROS 2 available, you can run Isaac Sim with the internal ROS libraries that ship with Isaac Sim.

## Using Internal Isaac Sim ROS Libraries

In Ubuntu 24.04, Isaac Sim automatically loads the **internal ROS 2 Jazzy** libraries, if no other ROS libraries are sourced. Use the regular launch command to run Isaac Sim with the ROS 2 Bridge enabled.

```bash
./isaac-sim.sh
```

**Note**

The *ROS_DISTRO* environment variable is used to check whether ROS has been sourced.

### Using Terminal or Enable ROS 2 Python Standalone Scripts

If you are using `./python.sh` to run standalone Isaac Sim scripts, you must manually enable the internal libs.

To directly set a specific internal ROS 2 library, you must set the following environment variables in a new terminal or command prompt before running Isaac Sim. If Isaac Sim is installed in a non-default location, replace `isaac_sim_package_path` environment variable with the path to your Isaac Sim installation root folder.

- To run Isaac Sim using manually selected ROS 2 internal libraries (override to Jazzy):

  ```bash
  export isaac_sim_package_path=$HOME/isaacsim
  
  export ROS_DISTRO=jazzy
  
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  
  # Can only be set once per terminal.
  # Setting this command multiple times will append the internal library path again potentially leading to conflicts
  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$isaac_sim_package_path/exts/isaacsim.ros2.core/jazzy/lib
  
  # Run Isaac Sim
  $isaac_sim_package_path/isaac-sim.sh
  ```

- To run using Standalone Scripts:

  ```bash
  export isaac_sim_package_path=$HOME/isaacsim
  
  export ROS_DISTRO=jazzy
  
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  
  # Can only be set once per terminal.
  # Setting this command multiple times will append the internal library path again potentially leading to conflicts
  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$isaac_sim_package_path/exts/isaacsim.ros2.core/jazzy/lib
  
  # Run Isaac Sim Standalone scripts
  $isaac_sim_package_path/python.sh <path/to/standalone/script>
  ```

# Enabling the ROS 2 Bridge

The instructions [On Linux with Fast DDS](Installation.md) are the recommended way to enable the ROS 2 bridge.

You can also enable:

- [On Linux using Cyclone DDS](Installation.md).
- [On Linux using Zenoh](Installation.md).

## On Linux with Fast DDS

**Preparation**

**Single Machine**

If using the ROS 2 Bridge to communicate with ROS 2 nodes running on the same machine, use the default configuration of FastDDS. This ensures you are using shared memory transport resulting in the best simulation performance.

**Multiple Machines or Docker**

If you intend to use the ROS 2 bridge to connect to ROS nodes on different machines on the same network, before launching Isaac Sim, you must set the Fast DDS middleware on **all terminals** that will be passing ROS 2 messages and enable UDP transport:

1. Ensure `fastdds.xml` file and environment variable are set:

- If you followed [Setup ROS 2 Workspaces](Installation.md), a `fastdds.xml` file is located at the root of the <ros2_ws> folder. Set the environment variable by typing `export FASTRTPS_DEFAULT_PROFILES_FILE=<path_to_ros2_ws>/fastdds.xml` in all the terminals that will use ROS 2 functions.

- If you DID NOT follow [Setup ROS 2 Workspaces](Installation.md), create a file named `fastdds.xml` under `~/.ros/`, paste the following snippet link into the file:

  ```bash
  <?xml version="1.0" encoding="UTF-8" ?>
  
  <license>Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
  NVIDIA CORPORATION and its licensors retain all intellectual property
  and proprietary rights in and to this software, related documentation
  and any modifications thereto.  Any use, reproduction, disclosure or
  distribution of this software and related documentation without an express
  license agreement from NVIDIA CORPORATION is strictly prohibited.</license>
  
  
  <profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles" >
      <transport_descriptors>
          <transport_descriptor>
              <transport_id>UdpTransport</transport_id>
              <type>UDPv4</type>
          </transport_descriptor>
      </transport_descriptors>
  
      <participant profile_name="udp_transport_profile" is_default_profile="true">
          <rtps>
              <userTransports>
                  <transport_id>UdpTransport</transport_id>
              </userTransports>
              <useBuiltinTransports>false</useBuiltinTransports>
          </rtps>
      </participant>
  </profiles>
  ```

1. Run `export FASTRTPS_DEFAULT_PROFILES_FILE=~/.ros/fastdds.xml` in the terminals that will use ROS 2 functions.
2. (Optional) Run `export ROS_DOMAIN_ID=(id_number)` before launching Isaac Sim. Later you can decide whether to use this `ROS_DOMAIN_ID` inside your environment, or explicitly use a different ID number for any given topic.
3. Source your ROS 2 installation or internal ROS 2 libraries and workspace before launching Isaac Sim.

## On Linux using Cyclone DDS

Isaac Sim supports Cyclone DDS middleware on Linux with ROS 2 Humble and Jazzy. The ROS 2 bridge uses Fast DDS when `RMW_IMPLEMENTATION` is unset. To switch to Cyclone DDS, stop Isaac Sim, run `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` in the terminal, and relaunch.

### Enabling the ROS Bridge using Cyclone DDS

1. Follow the [ROS 2 Humble installation steps](https://docs.ros.org/en/humble/Installation/RMW-Implementations/DDS-Implementations/Working-with-Eclipse-CycloneDDS.html) or [ROS 2 Jazzy installation steps](https://docs.ros.org/en/jazzy/Installation/RMW-Implementations/DDS-Implementations/Working-with-Eclipse-CycloneDDS.html) to setup Cyclone DDS for your ROS 2 installation.

   **Note**

   Isaac Sim ROS 2 Humble and Jazzy [internal libraries](Installation.md) include Cyclone DDS compiled with Python 3.12.

2. Before running Isaac Sim, make sure to set the `RMW_IMPLEMENTATION` environment variable. Moving forward, if any examples show setting the environment variable to `rmw_fastrtps_cpp` you can replace it with the command:

   ```bash
   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
   ```

## On Linux using Zenoh

Isaac Sim supports RMW Zenoh middleware for Linux and ROS 2 Jazzy. [Zenoh](https://zenoh.io/) is an open source communication protocol designed for efficient data distribution across heterogeneous systems, providing an alternative to traditional DDS implementations.

**Note**

Currently, Isaac Sim Zenoh interfaces do not come packaged with internal libraries. Please install RMW Zenoh on your system and source it before running Isaac Sim.

For more details on Zenoh, see the [ROS 2 Zenoh documentation](https://docs.ros.org/en/jazzy/Installation/RMW-Implementations/Non-DDS-Implementations/Working-with-Zenoh.html).

**Installing and running Zenoh**

1. Install the Zenoh RMW implementation for ROS 2 Jazzy:

   ```bash
   sudo apt install ros-jazzy-rmw-zenoh-cpp
   ```

2. In a **separate terminal**, source ROS 2 and start the Zenoh router. The router must be running before any ROS 2 nodes can discover each other:

   ```bash
   # Terminal 1: Start the Zenoh router
   source /opt/ros/jazzy/setup.bash
   ros2 run rmw_zenoh_cpp rmw_zenohd
   ```

   **Note**

   Without the Zenoh router, nodes will not be able to discover each other since multicast discovery is disabled by default in the node’s session config. Instead, nodes receive discovery information about other peers via the Zenoh router’s gossip functionality.

3. Before running Isaac Sim, set the `RMW_IMPLEMENTATION` environment variable in the terminal where you will launch Isaac Sim. Moving forward, if any examples show setting the environment variable to `rmw_fastrtps_cpp` you can replace it with the command below:

   ```bash
   export RMW_IMPLEMENTATION=rmw_zenoh_cpp
   ```

4. Source ROS 2 and run Isaac Sim:

   ```bash
   source /opt/ros/jazzy/setup.bash
   ./isaac-sim.sh
   ```

5. For any additional terminals running ROS 2 nodes that need to communicate with Isaac Sim, ensure the same environment variable is set:

   ```bash
   export RMW_IMPLEMENTATION=rmw_zenoh_cpp
   source /opt/ros/jazzy/setup.bash
   # Run your ROS 2 commands
   ```

## Disabling the ROS Bridge in `isaac-sim.sh`

To disable the ROS bridge, use the following steps:

1. Open the file located at `~/isaacsim/apps/isaacsim.exp.full.kit`.
2. Find the line `isaac.startup.ros_bridge_extension = "isaacsim.ros2.bridge"`.
3. Change it to `isaac.startup.ros_bridge_extension = ""` to disable the ROS 2 bridge.
4. Save and close the file.

# Running ROS in Docker Containers

1. Ensure you have already cloned [Isaac Sim ROS Workspace Repository](https://github.com/isaac-sim/IsaacSim-ros_workspaces).

2. **Navigate to the root of the cloned repo and run the following command. If the repo was cloned to a different location, make sure to update the path in `~/IsaacSim-ros_workspaces` to the correct one:**

   ```bash
   cd ~/IsaacSim-ros_workspaces
   git submodule update --init --recursive
   ```

3. Run the appropriate ROS 2 Docker container and mount the appropriate workspace from the Isaac Sim ROS Workspaces repo. If the repo was cloned to a different location, make sure to update the path in `-v ~/IsaacSim-ros_workspaces` to the correct one:

   **x86_64**

   ```bash
   xhost +
   
   docker run -it --rm --net=host --env="DISPLAY" --env="ROS_DOMAIN_ID" -v ~/IsaacSim-ros_workspaces/jazzy_ws:/jazzy_ws --name ros_ws_docker osrf/ros:jazzy-desktop /bin/bash
   ```

   **aarch64 (DGX Spark)**

   ```bash
   xhost +
   
   docker run -it --rm --net=host --env="DISPLAY" --env="ROS_DOMAIN_ID" -v ~/IsaacSim-ros_workspaces/jazzy_ws:/jazzy_ws --name ros_ws_docker arm64v8/ros:jazzy /bin/bash
   ```

   Here `--net=host` allows communication between Isaac Sim and ROS Docker containers. `xhost +` and `--env="DISPLAY"` facilitate passing the DISPLAY environment variable, which enables GUI applications, such as `rviz` to open from the Docker container. `--name <container name>` allows you to refer to the container with a fixed name.

4. Inside the Docker container navigate to the ROS workspace.

   ```bash
   cd /${ROS_DISTRO}_ws
   ```

5. Inside the Docker container, set the `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable following instructions in [On Linux with Fast DDS](Installation.md).

6. To install additional dependencies, build the workspace, and source the workspace after it’s built:

   ```bash
   cd /${ROS_DISTRO}_ws
   apt-get update
   git submodule update --init --recursive # If using docker, perform this step outside the container and relaunch the container
   rosdep install --from-paths src --ignore-src --rosdistro=$ROS_DISTRO -y
   source /opt/ros/$ROS_DISTRO/setup.sh
   colcon build
   source install/local_setup.bash
   ```

7. If you need to open a new terminal, open the existing Docker:

   ```bash
   docker exec -it ros_ws_docker /bin/bash -c 'source /opt/ros/$ROS_DISTRO/setup.bash; exec bash'
   ```

8. Optionally, to test your installation you can setup a basic publisher of clocks inside Isaac Sim using the OmniGraph node [Isaac Sim OmniGraph Tutorial](Omnigraph.md):

   1. Press *play* in the simulator.
   2. Open a separate terminal, open the Docker, set the `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable.
   3. Source ROS 2.
   4. Verify that `ros2 topic echo /clock` prints the timestamps coming from Isaac Sim.

---

<!-- page: installation/install_ros_other_platforms | ROS 2 Installation (Other Platforms) -->

# ROS 2 Installation (Other Platforms)

NVIDIA Isaac Sim provides a ROS 2 bridge for ROS system integration. The same set of common components are used to define the types of data being published and received by the simulator.

The Isaac Sim supported ROS distros are:

| Platform | ROS Distro | ROS Installation Notes |
| --- | --- | --- |
| Ubuntu 24.04 | Jazzy (recommended) | See [ROS 2 Installation (Default)](Installation.md) |
| Ubuntu 22.04 | Humble | Use default installation (Python 3.10). Use Python 3.12 build of ROS 2 Workspace to use custom ROS interfaces with Isaac Sim. |
| Ubuntu 22.04 | Jazzy | Build from source (Python 3.10). Use Python 3.12 build of ROS 2 Workspace to use custom ROS interfaces with Isaac Sim. |
| Windows 11 | Humble | WSL installation (Deprecated). Custom ROS Interfaces are not supported. |
| Windows 11 | Jazzy | **Pixi**: Pixi-based native ROS installation. Isaac Sim can source the Pixi ROS installation directly. **WSL (Deprecated)**: Custom ROS Interfaces are not supported. |

For the ROS 2 bridge, Isaac Sim is compatible with **ROS 2 Humble** and **ROS 2 Jazzy**.

**Attention**

**Experimental: Native ROS 2 Distro Support** – Isaac Sim now experimentally supports loading any ROS 2 distro that is natively installed on your platform (Ubuntu 22.04 or Ubuntu 24.04). To use this, source your locally installed ROS 2 distro and launch Isaac Sim from the same terminal. While Humble and Jazzy remain the officially tested and recommended distros, other natively supported distros may work with this workflow.

ROS 2 Jazzy on Ubuntu 24.04 is recommended. Refer to [ROS 2 Installation (Default)](Installation.md), if that is your mode of installation. Otherwise, verify or choose your configuration to continue:

### ROS 2 Setup

Platform:

Ros Distro:

Package Type:

Install Method:

# Install ROS 2

1. Download ROS 2 following the instructions on the official website:
   - [ROS 2 Humble Ubuntu 22.04](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debians.html)

2. (Optional) Some message types (Detection2DArray and Detection3DArray used for publishing bounding boxes) in the ROS 2 Bridge depend on the [vision_msgs_package](https://github.com/ros-perception/vision_msgs/tree/ros2). Run the command below to install the package on your system. If you have built ROS 2 from source, clone the package and include it in your ROS 2 installation workspace before re-building. If you don’t need to run the `vision_msgs` publishers, you can skip this step.

   ```c++
   sudo apt install ros-humble-vision-msgs
   ```

3. (Optional) Some message types (`AckermannDriveStamped` used for publishing and subscribing to Ackermann steering commands) in the ROS 2 Bridge depend on the [ackermann_msgs_package](https://github.com/ros-drivers/ackermann_msgs/tree/ros2). Run the command below to install the package on your system. If you have built ROS 2 from source, clone the package and include it in your ROS 2 installation workspace before re-building. If you don’t need to run the `ackermann_msgs` publishers or subscribers, you can skip this step.

   ```c++
   sudo apt install ros-humble-ackermann-msgs
   ```

4. Ensure that the ROS environment is sourced in the terminal or in your `~/.bashrc` file. You must perform this step each time and before using any ROS commands:

   ```c++
   source /opt/ros/humble/setup.bash
   ```

**Note**

For Linux, you can not source this installation in the same terminal as running Isaac Sim. Source with Isaac Sim internal ROS libraries, Python 3.12, before running Isaac Sim.

1. Download and build ROS 2 Jazzy from source following the instructions on the official website:
   - [ROS 2 Jazzy Ubuntu 22.04](https://docs.ros.org/en/jazzy/Installation/Alternatives/Ubuntu-Development-Setup.html)

2. (Optional) Some message types (`Detection2DArray` and `Detection3DArray`, which are used for publishing bounding boxes) in the ROS 2 Bridge depend on the [vision_msgs_package](https://github.com/ros-perception/vision_msgs/tree/ros2). Clone the linked repository and build it in a ROS workspace. If you don’t need to run the `vision_msgs` publishers, you can skip this step.

3. (Optional) Clone the linked repository and build it in a ROS workspace. If you have built ROS 2 from source, clone the package and include it in your ROS 2 installation workspace before re-building. If you don’t need to run the `ackermann_msgs` publishers or subscribers, you can skip this step. Some message types (`AckermannDriveStamped` used for publishing and subscribing to Ackermann steering commands) in the ROS 2 Bridge depend on the [ackermann_msgs_package](https://github.com/ros-drivers/ackermann_msgs/tree/ros2).

4. Ensure that the ROS environment is sourced in the terminal or in your `~/.bashrc` file. You must perform this step each time and before using any ROS commands:

   ```c++
   . ~/ros2_jazzy/install/local_setup.bash
   ```

**Note**

For Linux, you can not source this installation in the same terminal as running Isaac Sim. Source with Isaac Sim internal ROS libraries, Python 3.12, before running Isaac Sim.

**Note**

Pixi-based native ROS 2 installation is only supported with **ROS 2 Jazzy** at this time. Please select Jazzy as your ROS 2 distro, or switch to the WSL2 install method to use Humble.

Use WSL2 to run ROS 2 on Windows, which communicates with the Isaac Sim ROS Bridge run using internal ROS 2 libraries.

1. Install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/) on your Windows machine.

2. Open Powershell with Admin privileges and change the WSL version to 2.

   ```c++
   wsl --set-default-version 2
   ```

3. Install Ubuntu 22.04 distro inside WSL.

   ```c++
   wsl --install -d Ubuntu-22.04
   ```

4. After the installation is complete, restart the machine and open the Ubuntu 22.04 app in Windows. It takes a few moments to install.

   **Note**

   If you encounter errors with enabling virtualization, follow the [Windows virtualization enabling instructions](https://support.microsoft.com/en-us/windows/enable-virtualization-on-windows-11-pcs-c5578302-6e43-4b4b-a449-8ced115f58e1).

5. After Ubuntu 22.04 is installed in WSL2, download ROS 2 following the instructions on the official website:
   - [ROS 2 Humble Ubuntu 22.04](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debians.html)

6. (Optional) Some message types (`Detection2DArray` and `Detection3DArray`, which are used for publishing bounding boxes) in the ROS 2 Bridge depend on the [vision_msgs_package](https://github.com/ros-perception/vision_msgs/tree/ros2). Run the command below to install the package on your system. If you have built ROS 2 from source, clone the package and include it in your ROS 2 installation workspace before re-building. If you don’t need to run the `vision_msgs` publishers, you can skip this step.

   ```c++
   sudo apt install ros-humble-vision-msgs
   ```

7. (Optional) Some message types (`AckermannDriveStamped` used for publishing and subscribing to Ackermann steering commands) in the ROS 2 Bridge depend on the [ackermann_msgs_package](https://github.com/ros-drivers/ackermann_msgs/tree/ros2). Run the command below to install the package on your system. If you have built ROS 2 from source, clone the package and include it in your ROS 2 installation workspace before re-building. If you don’t need to run the `ackermann_msgs` publishers or subscribers, you can skip this step.

   ```c++
   sudo apt install ros-humble-ackermann-msgs
   ```

8. Ensure that the ROS environment is sourced in the terminal or in your WSL2 `~/.bashrc` file. You must perform this step each time and before using any ROS commands:

   ```c++
   source /opt/ros/humble/setup.bash
   ```

9. After ROS 2 installation is complete, open WSL2 and run the following command to get the IP address of WSL2:

   ```c++
   hostname -I
   ```

10. Open Powershell as Admin and run the following command to retrieve the IPv4 address of the Windows host:

    ```c++
    ipconfig /all
    ```

11. Set the variables in Powershell according to the respective IP addresses:

    ```c++
    $Windows_IP = "<WINDOWS_IP>"
    $WSL2_IP = "<WSL2_IP>"
    ```

12. Setup port forwarding in Powershell for the specific ports used by default DDS (FastDDS) in ROS:

    ```c++
    netsh interface portproxy add v4tov4 listenport=7400 listenaddress=$Windows_IP connectport=7400 connectaddress=$WSL2_IP
    netsh interface portproxy add v4tov4 listenport=7410 listenaddress=$Windows_IP connectport=7410 connectaddress=$WSL2_IP
    netsh interface portproxy add v4tov4 listenport=9387 listenaddress=$Windows_IP connectport=9387 connectaddress=$WSL2_IP
    ```

After the ROS Bridge is enabled on Isaac Sim and the Windows network settings have been applied, Isaac Sim is able to communicate with ROS 2 nodes in WSL2.

Use WSL2 to run ROS 2 on Windows, which communicates with the Isaac Sim ROS Bridge run using internal ROS 2 libraries.

1. Install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/) on your Windows machine.

2. Open Powershell with Admin privileges and change the WSL version to 2.

   ```c++
   wsl --set-default-version 2
   ```

3. Install Ubuntu 24.04 distro inside WSL.

   ```c++
   wsl --install -d Ubuntu-24.04
   ```

4. After the installation is complete, restart the machine and open the Ubuntu 24.04 app in Windows. It takes a few moments to install.

   **Note**

   If you encounter errors with enabling virtualization, follow the [Windows virtualization enabling instructions](https://support.microsoft.com/en-us/windows/enable-virtualization-on-windows-11-pcs-c5578302-6e43-4b4b-a449-8ced115f58e1).

5. After Ubuntu 24.04 is installed in WSL2, download ROS 2 following the instructions on the official website:
   - [ROS 2 Jazzy Ubuntu 24.04](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debians.html)

6. (Optional) Some message types (`Detection2DArray` and `Detection3DArray`, which are used for publishing bounding boxes) in the ROS 2 Bridge depend on the [vision_msgs_package](https://github.com/ros-perception/vision_msgs/tree/ros2). Run the command below to install the package on your system. If you have built ROS 2 from source, clone the package and include it in your ROS 2 installation workspace before re-building. If you don’t need to run the `vision_msgs` publishers, you can skip this step.

   ```c++
   sudo apt install ros-jazzy-vision-msgs
   ```

7. (Optional) Some message types (`AckermannDriveStamped` used for publishing and subscribing to Ackermann steering commands) in the ROS 2 Bridge depend on the [ackermann_msgs_package](https://github.com/ros-drivers/ackermann_msgs/tree/ros2). Run the command below to install the package on your system. If you have built ROS 2 from source, clone the package and include it in your ROS 2 installation workspace before re-building. If you don’t need to run the `ackermann_msgs` publishers or subscribers, you can skip this step.

   ```c++
   sudo apt install ros-jazzy-ackermann-msgs
   ```

8. Ensure that the ROS environment is sourced in the terminal or in your WSL2 `~/.bashrc` file. You must perform this step each time and before using any ROS commands:

   ```c++
   source /opt/ros/jazzy/setup.bash
   ```

9. After ROS 2 installation is complete, open WSL2 and run the following command to get the IP address of WSL2:

   ```c++
   hostname -I
   ```

10. Open Powershell as Admin and run the following command to retrieve the IPv4 address of the Windows host:

    ```c++
    ipconfig /all
    ```

11. Set the variables in Powershell according to the respective IP addresses:

    ```c++
    $Windows_IP = "<WINDOWS_IP>"
    $WSL2_IP = "<WSL2_IP>"
    ```

12. Setup port forwarding in Powershell for the specific ports used by default DDS (FastDDS) in ROS:

    ```c++
    netsh interface portproxy add v4tov4 listenport=7400 listenaddress=$Windows_IP connectport=7400 connectaddress=$WSL2_IP
    netsh interface portproxy add v4tov4 listenport=7410 listenaddress=$Windows_IP connectport=7410 connectaddress=$WSL2_IP
    netsh interface portproxy add v4tov4 listenport=9387 listenaddress=$Windows_IP connectport=9387 connectaddress=$WSL2_IP
    ```

After the ROS Bridge is enabled on Isaac Sim and the Windows network settings have been applied, Isaac Sim is able to communicate with ROS 2 nodes in WSL2.

The Pixi workspace installs ROS 2 Jazzy natively on Windows via [RoboStack](https://robostack.github.io/) conda packages. WSL2 is not required, and all Isaac Sim ROS 2 tutorials are supported.

ROS 2 Jazzy is installed automatically as part of the Pixi workspace. No separate ROS 2 installation is needed. Ensure the following prerequisites are met before proceeding to the workspace setup:

| Requirement | Notes |
| --- | --- |
| Windows 11 x64 |  |
| [pixi](https://pixi.sh) | `winget install prefix-dev.pixi` |
| [Git for Windows](https://git-scm.com/download/win) | Required to clone the workspace repository. |
| MSVC Build Tools 2022 | Select the “Desktop development with C++” workload. Required for source builds. To get VS 2022 specifically, scroll to “Older Downloads” on the [Visual Studio downloads page](https://visualstudio.microsoft.com/vs/older-downloads/) and expand **2022**. |
| [Isaac Sim 6.0](https://developer.nvidia.com/isaac-sim) | Install the standalone Isaac Sim package following [Workstation Setup](Installation.md). The Pixi workspace expects it at `C:\\isaacsim` (the default `isaac_sim_package_path`); if you extracted elsewhere, update the value under `[target.win.activation]` in `pixi.toml`. Enable the ROS 2 bridge extension inside Isaac Sim. |

Continue to [Isaac Sim ROS Workspaces](Installation.md) to clone and set up the Pixi workspace.

To install the ROS 2 workspaces and run our tutorials, follow the steps in the [Isaac Sim ROS Workspaces](Installation.md) section.

# Isaac Sim ROS Workspaces

The ROS 2 workspaces contain the necessary packages to run our ROS 2 tutorials and examples.

## Included ROS 2 Packages

A list of sample ROS 2 packages created for NVIDIA Isaac Sim:

- **carter_navigation**: Contains the required launch file and ROS 2 navigation parameters for the NVIDIA Carter robot.
- **cmdvel_to_ackermann**: Contains a script file and launch file used to convert command velocity messages (Twist message type) to Ackermann Drive messages (`AckermannDriveStamped` message type).
- **custom_message**: Contains the required launch file and ROS 2 navigation parameters for the NVIDIA Carter robot.
- **h1_fullbody_controller**: Contains the required launch files, parameters and scripts for running a full body controller for the H1 humanoid robot.
- **isaac_compressed_image_decoder**: Contains a decoder node for converting H.264 compressed images (`sensor_msgs/CompressedImage`) back to raw `sensor_msgs/Image` messages using [PyAV](https://pyav.org/).
- **isaac_moveit**: Contains the launch files and parameter to run Isaac Sim with the MoveIt2 stack.
- **isaac_ros_navigation_goal**: Used to automatically set random or user-defined goal poses in ROS 2 Navigation.
- **isaac_ros2_messages**: A custom set of ROS 2 service interfaces for retrieving poses as well as listing prims and manipulate their attributes.
- **isaacsim_bringup**: Contains launch files and scripts for running and launching Isaac Sim as a ROS 2 node.
- **isaac_tutorials**: Contains launch files, RViz2 config files, and scripts for the tutorial series.
- **iw_hub_navigation**: Contains the required launch file and ROS 2 navigation parameters for the iw.hub robot.

## Setup ROS 2 Workspaces

To run our ROS 2 tutorials and examples, you must source your ROS 2 installation workspace in the terminal you plan to work in.

1. To build the Isaac Sim ROS workspaces, ensure you have followed [Install ROS 2](Installation.md).

   **Important**

   You are also able to build the workspaces using a ROS Docker container, as described in [Running ROS in Docker Containers](Installation.md). Return to this step after setting up your Docker container.

2. Clone the Isaac Sim ROS Workspace Repository from [https://github.com/isaac-sim/IsaacSim-ros_workspaces](https://github.com/isaac-sim/IsaacSim-ros_workspaces).

   A few ROS packages are necessary for the Isaac Sim ROS 2 tutorial series. The entire ROS 2 workspaces are included with the necessary packages.

3. If you have built ROS 2 from source, replace the `source /opt/ros/<ros_distro>/setup.bash` command with `source <path_ros2_ws>/install/setup.bash` before building additional workspaces.

4. To build the ROS 2 workspace, you might need to install additional packages:

   ```bash
   # For rosdep install command
   sudo apt install python3-rosdep build-essential
   # For colcon build command
   sudo apt install python3-colcon-common-extensions
   ```

5. Ensure that your native ROS 2 has been sourced:

   ```bash
   source /opt/ros/humble/setup.bash
   ```

6. Resolve any package dependencies from the root of the ROS 2 workspace by running the following command:

   ```bash
   cd humble_ws
   git submodule update --init --recursive # If using docker, perform this step outside the container and relaunch the container
   rosdep install -i --from-path src --rosdistro humble -y
   ```

7. Build the workspace:

   ```bash
   colcon build
   ```

   Under the root directory, new `build`, `install`, and `log` directories are created.

8. To start using the ROS 2 packages built within this workspace, open a new terminal and source the workspace with the following commands:

   ```bash
   source /opt/ros/humble/setup.bash
   cd humble_ws
   source install/local_setup.bash
   ```

**Custom ROS Interfaces**

If you want to use `rclpy` and custom ROS 2 packages with Isaac Sim, your ROS 2 workspace must also be built with Python 3.12 which Isaac Sim will interface. Dockerfiles are included with the [Isaac Sim ROS Workspaces repository](https://github.com/isaac-sim/IsaacSim-ros_workspaces) that build minimal dependencies of ROS 2 with Python 3.12.

Additionally, Dockerfiles are included to build the ROS 2 workspace with Python 3.12. Packages built using this Dockerfile can be used directly with `rclpy` and can be sourced to run the Isaac Sim ROS 2 Bridge.

1. To use the Dockerfile to build ROS 2 and the workspace with Python 3.12:

   ```bash
   cd IsaacSim-ros_workspaces
   
   ./build_ros.sh -d humble -v 22.04
   ```

   The minimal `humble_ws` needed to run Isaac Sim is under *build_ws/humble/humble_ws*. Additional workspaces can also be created and built in this Dockerfile.

2. Open a new terminal and source the ROS 2 Python 3.12 build:

   ```bash
   source build_ws/humble/humble_ws/install/local_setup.bash
   ```

3. In the same terminal, source the built ROS 2 workspace:

   ```bash
   source build_ws/humble/isaac_sim_ros_ws/install/local_setup.bash
   ```

4. Run Isaac Sim from the same terminal. The sourced workspace contains the minimal ROS 2 Humble dependencies needed to enable the ROS 2 bridge.

5. To run external nodes, use a different terminal and source the Python 3.10 build of the workspace in the default ROS distro as explained at the beginning of this section.

Since ROS 2 Jazzy is not natively supported on Ubuntu 22.04, Docker is required to build the ROS 2 workspaces.

1. Clone the Isaac Sim ROS Workspace Repository from [https://github.com/isaac-sim/IsaacSim-ros_workspaces](https://github.com/isaac-sim/IsaacSim-ros_workspaces).

   A few ROS packages are necessary for the Isaac Sim ROS 2 tutorial series. The entire ROS 2 workspaces are included with the necessary packages.

2. Follow the instructions in [Running ROS in Docker Containers](Installation.md) to build and source the workspace using a ROS Docker container.

**Custom ROS Interfaces**

If you want to use `rclpy` and custom ROS 2 packages with Isaac Sim, your ROS 2 workspace must also be built with Python 3.12 which Isaac Sim will interface. Dockerfiles are included with the [Isaac Sim ROS Workspaces repository](https://github.com/isaac-sim/IsaacSim-ros_workspaces) that build minimal dependencies of ROS 2 with Python 3.12.

Packages built using this Dockerfile can be used directly with `rclpy` and can be sourced to run the Isaac Sim ROS 2 Bridge.

1. To use the Dockerfile to build ROS 2 and the workspace with Python 3.12:

   ```bash
   cd IsaacSim-ros_workspaces
   
   ./build_ros.sh -d jazzy -v 22.04
   ```

   The minimal `jazzy_ws` needed to run Isaac Sim is under *build_ws/jazzy/jazzy_ws*. Additional workspaces can also be created and built in this Dockerfile.

2. Open a new terminal and source the ROS 2 Python 3.12 build:

   ```bash
   source build_ws/jazzy/jazzy_ws/install/local_setup.bash
   ```

3. In the same terminal, source the built ROS 2 workspace:

   ```bash
   source build_ws/jazzy/isaac_sim_ros_ws/install/local_setup.bash
   ```

4. Run Isaac Sim from the same terminal. The sourced workspace contains the minimal ROS 2 Jazzy dependencies needed to enable the ROS 2 bridge.

5. To run external nodes, use the Docker container as described in [Running ROS in Docker Containers](Installation.md).

**Note**

Pixi-based native ROS 2 installation is only supported with **ROS 2 Jazzy** at this time. Please select Jazzy as your ROS 2 distro, or switch to the WSL2 install method to use Humble.

To run our ROS 2 tutorials and examples, it’s necessary to source your ROS 2 installation workspace in the WSL2 terminal you plan to work in.

1. Open the Ubuntu 22.04 app (WSL2) in Windows and wait for the WSL2 terminal to be available.

2. To build the Isaac Sim ROS workspaces, ensure you have followed [Install ROS 2](Installation.md) in WSL2.

3. Clone the Isaac Sim ROS Workspace Repository from [https://github.com/isaac-sim/IsaacSim-ros_workspaces](https://github.com/isaac-sim/IsaacSim-ros_workspaces).

   A few ROS packages are needed to go through the Isaac Sim ROS 2 tutorial series. The entire ROS 2 workspaces are included with the necessary packages.

4. If you have built ROS 2 from source, replace the `source /opt/ros/<ros_distro>/setup.bash` command with `source <path_ros2_ws>/install/setup.bash` before building additional workspaces.

5. To build the ROS 2 workspace, you might need to install additional packages:

   ```bash
   # For rosdep install command
   sudo apt install python3-rosdep build-essential
   # For colcon build command
   sudo apt install python3-colcon-common-extensions
   ```

6. Ensure that your native ROS 2 has been sourced:

   ```bash
   source /opt/ros/humble/setup.bash
   ```

7. Resolve any package dependencies from the root of the ROS 2 workspace by running the following commands:

   ```bash
   cd humble_ws
   git submodule update --init --recursive # If using Docker, perform this step outside the container and relaunch the container
   rosdep install -i --from-path src --rosdistro humble -y
   ```

8. Build the workspace:

   ```bash
   colcon build
   ```

   Under the root directory, new `build`, `install`, and `log` directories are created.

9. To start using the ROS 2 packages built within this workspace, open a new terminal and source the workspace with the following commands:

   ```bash
   source /opt/ros/humble/setup.bash
   cd humble_ws
   source install/local_setup.bash
   ```

To run our ROS 2 tutorials and examples, it’s necessary to source your ROS 2 installation workspace in the WSL2 terminal you plan to work in.

1. Open the Ubuntu 24.04 app (WSL2) in Windows and wait for the WSL2 terminal to be available.

2. To build the Isaac Sim ROS workspaces, ensure you have followed [Install ROS 2](Installation.md) in WSL2.

3. Clone the Isaac Sim ROS Workspace Repository from [https://github.com/isaac-sim/IsaacSim-ros_workspaces](https://github.com/isaac-sim/IsaacSim-ros_workspaces).

   A few ROS packages are needed to go through the Isaac Sim ROS 2 tutorial series. The entire ROS 2 workspaces are included with the necessary packages.

4. If you have built ROS 2 from source, replace the `source /opt/ros/<ros_distro>/setup.bash` command with `source <path_ros2_ws>/install/setup.bash` before building additional workspaces.

5. To build the ROS 2 workspace, you might need to install additional packages:

   ```bash
   # For rosdep install command
   sudo apt install python3-rosdep build-essential
   # For colcon build command
   sudo apt install python3-colcon-common-extensions
   ```

6. Ensure that your native ROS 2 has been sourced:

   ```bash
   source /opt/ros/jazzy/setup.bash
   ```

7. Resolve any package dependencies from the root of the ROS 2 workspace by running the following command:

   ```bash
   cd jazzy_ws
   git submodule update --init --recursive # If using docker, perform this step outside the container and relaunch the container
   rosdep install -i --from-path src --rosdistro jazzy -y
   ```

8. Build the workspace:

   ```bash
   colcon build
   ```

   Under the root directory, new `build`, `install`, and `log` directories are created.

9. To start using the ROS 2 packages built within this workspace, open a new terminal and source the workspace with the following commands:

   ```bash
   source /opt/ros/jazzy/setup.bash
   cd jazzy_ws
   source install/local_setup.bash
   ```

The Pixi workspace bundles ROS 2 Jazzy via [RoboStack](https://robostack.github.io/) conda packages and uses [Zenoh](https://zenoh.io/) as the RMW middleware, eliminating the need for WSL2 or DDS port forwarding. Pixi manages every dependency — ROS 2, the MSVC-compatible compilers, `colcon`, and CMake — inside a project-local environment, so no system-wide ROS installation is required.

**Warning**

Keep the workspace root short on Windows, such as `C:\\IsaacSim-ros_workspaces`. Long paths can exceed the 260-character Windows path limit and cause Pixi build or launch errors.

1. Clone the Isaac Sim ROS Workspace Repository:

   ```winbatch
   git clone https://github.com/isaac-sim/IsaacSim-ros_workspaces.git C:\\IsaacSim-ros_workspaces
   ```

2. Open a Command Prompt and navigate to the Jazzy workspace:

   ```winbatch
   cd C:\\IsaacSim-ros_workspaces\\jazzy_ws
   ```

3. Install all ROS 2 Jazzy packages and build dependencies (this may take several minutes on first run):

   ```winbatch
   pixi install
   ```

4. Build the workspace with MSVC:

   ```winbatch
   pixi run build
   ```

   The `build` task runs `colcon build --merge-install` under the Pixi-managed MSVC toolchain.

   **Note**

   The build uses `--merge-install` to keep the install tree flat and avoid Windows `MAX_PATH` issues.

   **Note**

   After the first successful build, Pixi sources `install\\setup.bat` automatically whenever you enter `pixi shell` or invoke `pixi run`. Your built packages are available without any manual sourcing.

**Running Isaac Sim with the Pixi workspace**

**Note**

`RMW_IMPLEMENTATION=rmw_zenoh_cpp` is set permanently in the Pixi workspace configuration. Zenoh is enabled by default for all ROS 2 nodes started via `pixi shell` or `pixi run`.

Start each of the following in a **separate** Command Prompt, in order:

**Terminal 1 — Start the Zenoh router**

The Zenoh router must be running before any ROS 2 nodes start:

```winbatch
cd C:\\IsaacSim-ros_workspaces\\jazzy_ws
pixi run zenoh
```

**Terminal 2 — Start Isaac Sim**

The workspace exposes a `sim` task that launches Isaac Sim with the ROS 2 bridge already enabled:

```winbatch
cd C:\\IsaacSim-ros_workspaces\\jazzy_ws
pixi run sim
```

**Note**

The `sim` task uses the `isaac_sim_package_path` environment variable defined under `[target.win.activation]` in `pixi.toml` (default: `C:\\isaacsim`). Edit that value if Isaac Sim is installed in a different location.

**Note**

For Pixi workflows, run standalone scripts with the Pixi Python environment, for example `pixi run python <path\\to\\script.py>` or `python <path\\to\\script.py>` inside `pixi shell`. Do not use the bundled `python.bat` or `python.sh` launchers, because Pixi installs Isaac Sim from PyPI into the active environment.

To verify the ROS 2 bridge from within Isaac Sim:

- Click through **Tools > Robotics > ROS 2 OmniGraphs > Clock > OK**.
- Press the **Play** button.

**Terminal 3 — Run ROS 2 commands**

Run any `ros2` command through `pixi run` (or enter `pixi shell` once and call `ros2` directly):

```winbatch
cd C:\\IsaacSim-ros_workspaces\\jazzy_ws
pixi run ros2 topic list
```

You should see at minimum:

```text
/clock
/parameter_events
/rosout
```

**Note**

On Windows you may see a symlink warning from the ROS logger: `[WinError 1314] A required privilege is not held by the client`. This is harmless. To suppress it, enable **Developer Mode** in Windows Settings > System > For developers.

**Adding dependencies**

When you add new dependencies to a `package.xml` file, regenerate `pixi.toml` so the new packages are pulled in on the next `pixi install`:

```winbatch
pixi ros init --distro jazzy
```

To add a conda package directly:

```winbatch
pixi add <package-name>
```

To add a PyPI package:

```winbatch
pixi add --pypi <package-name>
```

If `pixi.toml` contains entries marked `# NOT FOUND` after running `pixi ros init`, the package could not be resolved from the default channels. Options:

- Re-run init with a custom channel: `pixi ros init --distro jazzy --channel https://prefix.dev/my-channel`.
- Add the channel manually: `pixi project channel add <channel-url>`.
- Verify the package name in `package.xml`.
- Install from PyPI instead: `pixi add --pypi <package-name>`.
- Contribute the package to [ros-jazzy on RoboStack](https://github.com/RoboStack/ros-jazzy) if it is missing from the default ROS channel.

**Common issues**

- **Build fails** — Confirm all dependencies installed cleanly with `pixi install`, then clean and rebuild:

  ```winbatch
  pixi run clean
  pixi run build
  ```

- **``ros2`` command not found** — The ROS environment must be activated. Either prefix the command with `pixi run` (for example, `pixi run ros2 topic list`) or enter `pixi shell` first.

- **Active ROS environment detected** — If `pixi ros init` warns about an active ROS installation, you have ROS sourced elsewhere on your machine. Remove any manual `source` calls or environment overrides from your startup scripts and restart the terminal. Pixi manages the ROS environment automatically — no manual sourcing is needed.

# Configuring Options and Enabling Internal ROS Libraries

Because you are already sourcing the Python 3.12 build of ROS 2 and the Python 3.12 build of your ROS 2 workspace, you would not need to enable the internal ROS 2 libraries that ship with Isaac Sim.

If you meet the following configurations, you must run Isaac Sim with the internal ROS libraries that ship with Isaac Sim:

- Need to use ROS Docker containers
- Have a ROS 2 workspace built locally, but you only plan on using default or command ROS interfaces (for example, `std_msgs`, `geometry_msgs`, `nav_msgs`)

In Ubuntu 22.04, Isaac Sim interactive GUI automatically loads the **internal ROS 2 Humble** libraries if no other ROS libraries are sourced. Use the regular launch command to run Isaac Sim with the ROS 2 Bridge enabled.

```bash
./isaac-sim.sh
```

**Note**

The `ROS_DISTRO` environment variable is used to check whether ROS has been sourced.

**Running Standalone Scripts**

If you are using `./python.sh` to run standalone Isaac Sim scripts, you must manually enable the internal `libs`.

To directly set a specific internal ROS 2 library, you must set the following environment variables in a new terminal or command prompt before running Isaac Sim. If Isaac Sim is installed in a non-default location, replace `isaac_sim_package_path` environment variable with the path to your Isaac Sim installation root folder.

- For running Standalone Scripts:

  ```bash
  export isaac_sim_package_path=$HOME/isaacsim
  
  export ROS_DISTRO=humble
  
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  
  # Can only be set once per terminal.
  # Setting this command multiple times will append the internal library path again potentially leading to conflicts
  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$isaac_sim_package_path/exts/isaacsim.ros2.core/humble/lib
  
  # Run Isaac Sim Standalone scripts
  $isaac_sim_package_path/python.sh <path/to/standalone/script>
  ```

Because you are already sourcing the Python 3.12 build of ROS 2 and the Python 3.12 build of your ROS 2 workspace, you do not need to enable the internal ROS 2 libraries that ship with Isaac Sim.

If you meet the following configuration, you must run Isaac Sim with the internal ROS libraries that ship with Isaac Sim.

- Need to use ROS Docker containers
- Have a ROS 2 workspace built locally, but you only plan on using default or command ROS interfaces (for example, `std_msgs`, `geometry_msgs`, `nav_msgs`).

In Ubuntu 22.04, the Isaac Sim interactive GUI automatically loads the **internal ROS 2 Humble** libraries, if no other ROS libraries are sourced. Therefore, you must manually override that setting to use Jazzy internal ROS 2 libs.

**Note**

The `ROS_DISTRO` environment variable is used to check whether ROS has been sourced.

**Running Standalone Scripts or Manually Specify ROS 2 Internal Libraries**

If you are using `./python.sh` to run standalone Isaac Sim scripts, you must manually enable the internal libs.

To directly set a specific internal ROS 2 library, you must set the following environment variables in a new terminal or command prompt before running Isaac Sim. If Isaac Sim is installed in a non-default location, replace `isaac_sim_package_path` environment variable with the path to your Isaac Sim installation root folder.

- To run Isaac Sim using manually selected ROS 2 internal libraries (override to Jazzy):

  ```bash
  export isaac_sim_package_path=$HOME/isaacsim
  
  export ROS_DISTRO=jazzy
  
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  
  # Can only be set once per terminal.
  # Setting this command multiple times will append the internal library path again potentially leading to conflicts
  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$isaac_sim_package_path/exts/isaacsim.ros2.core/jazzy/lib
  
  # Run Isaac Sim Standalone scripts
  $isaac_sim_package_path/isaac-sim.sh
  ```

- To run using standalone scripts:

  ```bash
  export isaac_sim_package_path=$HOME/isaacsim
  
  export ROS_DISTRO=jazzy
  
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  
  # Can only be set once per terminal.
  # Setting this command multiple times will append the internal library path again potentially leading to conflicts
  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$isaac_sim_package_path/exts/isaacsim.ros2.core/jazzy/lib
  
  # Run Isaac Sim Standalone scripts
  $isaac_sim_package_path/python.sh <path/to/standalone/script>
  ```

**Note**

Pixi-based native ROS 2 installation is only supported with **ROS 2 Jazzy** at this time. Please select Jazzy as your ROS 2 distro, or switch to the WSL2 install method to use Humble.

In Windows, Isaac Sim automatically loads the **internal ROS 2 Humble** libraries, if no other ROS libraries are sourced. Enable the ROS 2 Bridge and run Isaac Sim using:

**CMD Prompt**

```winbatch
set isaac_sim_package_path=C:\isaacsim

REM Run Isaac Sim with ROS 2 Bridge Enabled
%isaac_sim_package_path%\isaac-sim.bat --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
```

**Powershell**

```winbatch
# Set environment variables

$env:isaac_sim_package_path = "C:\isaacsim"

# Run Isaac Sim with ROS 2 Bridge Enabled
& "$env:isaac_sim_package_path\isaac-sim.bat" --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
```

**Running Standalone Scripts**

If you are using `./python.bat` to run standalone Isaac Sim scripts, you must manually enable the internal `libs`.

**CMD Prompt**

```winbatch
set isaac_sim_package_path=C:\isaacsim

set ROS_DISTRO=humble

set RMW_IMPLEMENTATION=rmw_fastrtps_cpp

REM Can only be set once per terminal.
REM Setting this command multiple times will append the internal library path again potentially leading to conflicts
set PATH=%PATH%;%isaac_sim_package_path%\exts\isaacsim.ros2.core\humble\lib

REM Run Isaac Sim Standalone scripts
%isaac_sim_package_path%\python.bat <path/to/standalone/script>
```

**Powershell**

```winbatch
# Set environment variables

$env:isaac_sim_package_path = "C:\isaacsim"
$env:ROS_DISTRO = "humble"
$env:RMW_IMPLEMENTATION = "rmw_fastrtps_cpp"

# Only set this once per session to avoid path conflicts
$env:PATH = "$env:PATH;$env:isaac_sim_package_path\exts\isaacsim.ros2.core\humble\lib"

# Run Run Isaac Sim Standalone scripts
& "$env:isaac_sim_package_path\python.bat" <path/to/standalone/script>
```

In Windows, Isaac Sim automatically loads the **internal ROS 2 Humble** libraries, if no other ROS libraries are sourced. To manually override that setting to enable Jazzy internal ROS 2 libs, enable the ROS 2 Bridge and run Isaac Sim using:

**CMD Prompt**

```winbatch
set isaac_sim_package_path=C:\isaacsim

set ROS_DISTRO=jazzy

set RMW_IMPLEMENTATION=rmw_fastrtps_cpp

REM Can only be set once per terminal.
REM Setting this command multiple times will append the internal library path again potentially leading to conflicts
set PATH=%PATH%;%isaac_sim_package_path%\exts\isaacsim.ros2.core\jazzy\lib

REM Run Isaac Sim with ROS 2 Bridge Enabled
%isaac_sim_package_path%\isaac-sim.bat --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
```

**Powershell**

```winbatch
# Set environment variables

$env:isaac_sim_package_path = "C:\isaacsim"
$env:ROS_DISTRO = "jazzy"
$env:RMW_IMPLEMENTATION = "rmw_fastrtps_cpp"

# Only set this once per session to avoid path conflicts
$env:PATH = "$env:PATH;$env:isaac_sim_package_path\exts\isaacsim.ros2.core\jazzy\lib"

# Run Isaac Sim with ROS 2 Bridge Enabled
& "$env:isaac_sim_package_path\isaac-sim.bat" --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
```

**Running Standalone Scripts**

If you are using `./python.bat` to run standalone Isaac Sim scripts, you must manually enable the internal `libs`.

**CMD Prompt**

```winbatch
set isaac_sim_package_path=C:\isaacsim

set ROS_DISTRO=jazzy

set RMW_IMPLEMENTATION=rmw_fastrtps_cpp

REM Can only be set once per terminal.
REM Setting this command multiple times will append the internal library path again potentially leading to conflicts
set PATH=%PATH%;%isaac_sim_package_path%\exts\isaacsim.ros2.core\jazzy\lib

REM Run Isaac Sim Standalone scripts
%isaac_sim_package_path%\python.bat <path/to/standalone/script>
```

**Powershell**

```winbatch
# Set environment variables

$env:isaac_sim_package_path = "C:\isaacsim"
$env:ROS_DISTRO = "jazzy"
$env:RMW_IMPLEMENTATION = "rmw_fastrtps_cpp"

# Only set this once per session to avoid path conflicts
$env:PATH = "$env:PATH;$env:isaac_sim_package_path\exts\isaacsim.ros2.core\jazzy\lib"

# Run Run Isaac Sim Standalone scripts
& "$env:isaac_sim_package_path\python.bat" <path/to/standalone/script>
```

With the Pixi workspace, ROS 2 Jazzy and Zenoh middleware are pre-configured. You do not need to set internal ROS 2 library paths manually.

Run standalone scripts with the Pixi Python environment:

```winbatch
pixi run python <path\\to\\standalone\\script.py>
```

# Enabling the ROS 2 Bridge

The instructions [Enabling the ROS 2 Bridge using Fast DDS](Installation.md) are the recommended way to enable the ROS 2 bridge.

You can alternatively enable:

- [Enabling the ROS 2 Bridge using Cyclone DDS](Installation.md).
- [Enabling the ROS 2 Bridge using Zenoh (ROS 2 Jazzy)](Installation.md).

## Enabling the ROS 2 Bridge using Fast DDS

**Single Machine**

If using the ROS 2 Bridge to communicate with ROS 2 nodes running on the same machine, use the default configuration of FastDDS. This ensures you are using shared memory transport resulting in the best simulation performance.

**Multiple Machines or Docker**

If you intend to use the ROS 2 bridge to connect to ROS nodes on different machines on the same network, before launching Isaac Sim, you need to set the Fast DDS middleware on **all terminals** that will be passing ROS 2 messages and enable UDP transport:

1. Ensure `fastdds.xml` exists and that environment variables are set:
   - If you followed [Setup ROS 2 Workspaces](Installation.md), a `fastdds.xml` file is located at the root of the <ros2_ws> folder. Set the environment variable by typing `export FASTRTPS_DEFAULT_PROFILES_FILE=<path_to_ros2_ws>/fastdds.xml` in all the terminals that will use ROS 2 functions.
   
   - If you DID NOT follow [Setup ROS 2 Workspaces](Installation.md), create a file named `fastdds.xml` under `~/.ros/`, paste the following snippet link into the file:
   
     ```bash
     <?xml version="1.0" encoding="UTF-8" ?>
     
     <license>Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
     NVIDIA CORPORATION and its licensors retain all intellectual property
     and proprietary rights in and to this software, related documentation
     and any modifications thereto.  Any use, reproduction, disclosure or
     distribution of this software and related documentation without an express
     license agreement from NVIDIA CORPORATION is strictly prohibited.</license>
     
     
     <profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles" >
        <transport_descriptors>
              <transport_descriptor>
                 <transport_id>UdpTransport</transport_id>
                 <type>UDPv4</type>
              </transport_descriptor>
        </transport_descriptors>
     
        <participant profile_name="udp_transport_profile" is_default_profile="true">
              <rtps>
                 <userTransports>
                    <transport_id>UdpTransport</transport_id>
                 </userTransports>
                 <useBuiltinTransports>false</useBuiltinTransports>
              </rtps>
        </participant>
     </profiles>
     ```
2. Run `export FASTRTPS_DEFAULT_PROFILES_FILE=~/.ros/fastdds.xml` in the terminals that will use ROS 2 functions.
3. (Optional) Run `export ROS_DOMAIN_ID=(id_number)` before launching Isaac Sim. Later you can decide whether to use this `ROS_DOMAIN_ID` inside your environment, or explicitly use a different ID number for any given topic.
4. Source your ROS 2 installation or internal ROS 2 libraries and workspace before launching Isaac Sim.

To use the ROS 2 bridge to connect to ROS nodes in WSL2, you must set the Fast DDS middleware on **all terminals** that will be passing ROS 2 messages and enable UDP transport:

1. If you DID NOT follow [Setup ROS 2 Workspaces](Installation.md), create a file named `fastdds.xml` under `C:\.ros\`, paste the following snippet link into the file:

   ```bash
   <?xml version="1.0" encoding="UTF-8" ?>
   
   <license>Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto.  Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.</license>
   
   
   <profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles" >
      <transport_descriptors>
            <transport_descriptor>
               <transport_id>UdpTransport</transport_id>
               <type>UDPv4</type>
            </transport_descriptor>
      </transport_descriptors>
   
      <participant profile_name="udp_transport_profile" is_default_profile="true">
            <rtps>
               <userTransports>
                  <transport_id>UdpTransport</transport_id>
               </userTransports>
               <useBuiltinTransports>false</useBuiltinTransports>
            </rtps>
      </participant>
   </profiles>
   ```

2. Run `set FASTRTPS_DEFAULT_PROFILES_FILE=C:\.ros\fastdds.xml` in the terminals that will use ROS 2 functions.

3. (Optional) Run `set ROS_DOMAIN_ID=(id_number)` before launching Isaac Sim. Later you can decide whether to use this `ROS_DOMAIN_ID` inside your environment, or explicitly use a different ID number for any given topic.

4. Ensure the internal ROS 2 libraries are sourced in the same terminal before launching Isaac Sim.

**Note**

Fast DDS is not applicable for Pixi-based installations. Pixi uses Zenoh middleware, which is supported. See [Enabling the ROS 2 Bridge using Zenoh (ROS 2 Jazzy)](Installation.md).

## Enabling the ROS 2 Bridge using Cyclone DDS

Isaac Sim supports Cyclone DDS middleware on Linux with ROS 2 Humble and Jazzy. The ROS 2 bridge uses Fast DDS when `RMW_IMPLEMENTATION` is unset. To switch to Cyclone DDS, stop Isaac Sim, run `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` in the terminal, and relaunch.

**Note**

Isaac Sim supports Cyclone DDS middleware for Linux only. Windows WSL2 is not supported at this time.

**Note**

Cyclone DDS is not applicable for Pixi-based installations. Pixi uses Zenoh middleware, which is supported. See [Enabling the ROS 2 Bridge using Zenoh (ROS 2 Jazzy)](Installation.md).

### Enabling the ROS Bridge using Cyclone DDS (Linux Only)

**Note**

Windows WSL2 is not supported at this time.

**Note**

Cyclone DDS is not applicable for Pixi-based installations. Pixi uses Zenoh middleware. See [Enabling the ROS 2 Bridge using Zenoh (ROS 2 Jazzy)](Installation.md).

1. Follow the [ROS 2 Humble installation steps](https://docs.ros.org/en/humble/Installation/RMW-Implementations/DDS-Implementations/Working-with-Eclipse-CycloneDDS.html) or [ROS 2 Jazzy installation steps](https://docs.ros.org/en/jazzy/Installation/RMW-Implementations/DDS-Implementations/Working-with-Eclipse-CycloneDDS.html) to setup Cyclone DDS for your ROS 2 installation.

   **Note**

   Isaac Sim ROS 2 Humble and Jazzy [internal libraries](Installation.md) include Cyclone DDS compiled with Python 3.12.

2. Before running Isaac Sim, make sure to set the `RMW_IMPLEMENTATION` environment variable. Moving forward, if any examples show setting the environment variable to `rmw_fastrtps_cpp` you can replace it with the command below:

   ```bash
   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
   ```

## Enabling the ROS 2 Bridge using Zenoh (ROS 2 Jazzy)

**Note**

Zenoh middleware support via WSL2 is untested on Windows at this time.

The Pixi workspace uses Zenoh (`rmw_zenoh_cpp`) as the default middleware. Zenoh is pre-configured as part of the workspace setup. Refer to the [Isaac Sim ROS Workspaces](Installation.md) section above for running instructions.

**Note**

Zenoh middleware support is untested on Ubuntu 22.04 with ROS 2 Humble due to Python 3.12 compilation requirements. For ROS 2 Humble, use Fast DDS or Cyclone DDS.

**Note**

Zenoh middleware support is untested on Ubuntu 22.04 with ROS 2 Jazzy at this time.

Isaac Sim supports Zenoh middleware for Linux and ROS 2 Jazzy. [Zenoh](https://zenoh.io/) is an open source communication protocol designed for efficient data distribution across heterogeneous systems, providing an alternative to traditional DDS implementations.

**Note**

Isaac Sim does not ship with internal Zenoh libraries. You must build Zenoh with Python 3.12 and source it before running Isaac Sim.

For more details on Zenoh, review the [ROS 2 Zenoh documentation](https://docs.ros.org/en/jazzy/Installation/RMW-Implementations/Non-DDS-Implementations/Working-with-Zenoh.html).

**Installing and running Zenoh**

1. Ensure you have already cloned the Isaac Sim ROS Workspace Repository from [https://github.com/isaac-sim/IsaacSim-ros_workspaces](https://github.com/isaac-sim/IsaacSim-ros_workspaces). If not, follow the steps in [Setup ROS 2 Workspaces](Installation.md).

2. Clone the `rmw_zenoh` repository into the `jazzy_ws/src` directory:

   ```bash
   cd IsaacSim-ros_workspaces/jazzy_ws/src
   git clone https://github.com/ros2/rmw_zenoh.git -b jazzy
   ```

3. Use the Dockerfile to build ROS 2 and the workspace (including Zenoh) with Python 3.12:

   ```bash
   cd IsaacSim-ros_workspaces
   
   ./build_ros.sh -d jazzy -v 22.04
   ```

   The built workspace including Zenoh is under `build_ws/jazzy/jazzy_ws`.

4. In a **separate terminal**, start the Zenoh router. The router must be running before any ROS 2 nodes can discover each other.

   Use the Docker container from the [Running ROS in Docker Containers](Installation.md) section. If you have not already started the `ros_ws_docker` container, follow the steps there first. Then, inside the container, install `ros-jazzy-rmw-zenoh-cpp` and start the router:

   ```bash
   # Inside the ros_ws_docker container
   apt-get update && apt-get install -y ros-jazzy-rmw-zenoh-cpp
   source /opt/ros/jazzy/setup.bash
   export RMW_IMPLEMENTATION=rmw_zenoh_cpp
   ros2 run rmw_zenoh_cpp rmw_zenohd
   ```

   **Note**

   Without the Zenoh router, nodes will not be able to discover each other because multicast discovery is disabled by default in the node’s session config. Instead, nodes receive discovery information about other peers through the Zenoh router’s gossip functionality.

5. Before running Isaac Sim, set the `RMW_IMPLEMENTATION` environment variable in the terminal where you will launch Isaac Sim. Moving forward, if any examples show setting the environment variable to `rmw_fastrtps_cpp` you can replace it with the command below:

   ```bash
   export RMW_IMPLEMENTATION=rmw_zenoh_cpp
   ```

6. Source the Python 3.12 build of both `jazzy_ws` and `isaac_sim_ros_ws`, then run Isaac Sim:

   ```bash
   cd IsaacSim-ros_workspaces
   source build_ws/jazzy/jazzy_ws/install/local_setup.bash
   source build_ws/jazzy/isaac_sim_ros_ws/install/local_setup.bash
   cd ~/isaacsim
   ./isaac-sim.sh
   ```

7. For any additional terminals running ROS 2 nodes that need to communicate with Isaac Sim, open a new terminal in the same Docker container:

   ```bash
   docker exec -it ros_ws_docker /bin/bash -c \
     "source /opt/ros/jazzy/setup.bash && \
      export RMW_IMPLEMENTATION=rmw_zenoh_cpp && \
      cd /jazzy_ws && source install/local_setup.bash && \
      bash"
   ```

## Disabling the ROS Bridge in `isaac-sim.sh`

**Note**

In Windows, the ROS Bridge is disabled by default.

To disable the ROS bridge, use the following steps:

1. Open the file located at `~/isaacsim/apps/isaacsim.exp.full.kit`.
2. Find the line `isaac.startup.ros_bridge_extension = "isaacsim.ros2.bridge"`.
3. Change it to `isaac.startup.ros_bridge_extension = ""` to disable the ROS 2 bridge.
4. Save and close the file.

# Running ROS in Docker Containers

**Note**

The Docker workflow is not supported on Windows WSL2.

**Note**

The Docker workflow is not required for Pixi-based installations. The Pixi workspace handles all dependencies natively.

1. Ensure you have already cloned [Isaac Sim ROS Workspace Repository](https://github.com/isaac-sim/IsaacSim-ros_workspaces).

2. Navigate to the root of the cloned repo and run the following command. If the repo was cloned to a different location, make sure to update the path in `~/IsaacSim-ros_workspaces` to the correct one:

   ```bash
   cd ~/IsaacSim-ros_workspaces
   git submodule update --init --recursive
   ```

3. Run the appropriate ROS 2 Docker container and mount the appropriate workspace from the Isaac Sim ROS Workspaces repo. If the repo was cloned to a different location, make sure to update the path in `-v ~/IsaacSim-ros_workspaces` to the correct one.

   ```bash
   xhost +
   
   docker run -it --net=host --env="DISPLAY" --env="ROS_DOMAIN_ID" -v ~/IsaacSim-ros_workspaces/humble_ws:/humble_ws --name ros_ws_docker osrf/ros:humble-desktop /bin/bash
   ```

   ```bash
   xhost +
   
   docker run -it --net=host --env="DISPLAY" --env="ROS_DOMAIN_ID" -v ~/IsaacSim-ros_workspaces/jazzy_ws:/jazzy_ws --name ros_ws_docker osrf/ros:jazzy-desktop /bin/bash
   ```

   Here `--net=host` allows communication between Isaac Sim and ROS Docker containers, while `xhost +` and `--env="DISPLAY"` facilitate passing through the DISPLAY environment variable, which enables GUI applications, such as `rviz`, to open from the Docker container. `--name <container name>` allows you to refer to the container with a fixed name.

4. Inside the Docker container navigate to the ros workspace.

   ```bash
   cd /${ROS_DISTRO}_ws
   ```

5. Inside the Docker container, set the `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable as per instructions in [Enabling the ROS 2 Bridge using Fast DDS](Installation.md).

6. To install additional dependencies, build the workspace, and source the workspace after it’s built:

   ```bash
   cd /${ROS_DISTRO}_ws
   apt-get update
   git submodule update --init --recursive # If using Docker, perform this step outside the container and relaunch the container
   rosdep install --from-paths src --ignore-src --rosdistro=$ROS_DISTRO -y
   source /opt/ros/$ROS_DISTRO/setup.sh
   colcon build
   source install/local_setup.bash
   ```

7. If you need to open a new terminal, open the existing Docker:

   ```bash
   docker exec -it ros_ws_docker /bin/bash -c 'source /opt/ros/$ROS_DISTRO/setup.bash; exec bash'
   ```

8. Optionally, to test your installation you can setup a basic publisher of clocks inside Isaac Sim using the OmniGraph node [Isaac Sim OmniGraph Tutorial](Omnigraph.md):
   1. Press **play** in the simulator.
   2. Open a separate terminal, open the Docker, set the `FASTRTPS_DEFAULT_PROFILES_FILE` environment variable.
   3. Source ROS 2.
   4. Verify that `ros2 topic echo /clock` prints the timestamps coming from Isaac Sim.

9. (Optional) To save the container with all installed dependencies and built workspaces as a new Docker image for future use:
   1. Open a new terminal on the host and commit the container to an image:
   
      ```bash
      docker commit ros_ws_docker isaac_sim_ros_ws:latest
      ```
   
   2. Remove the old container before starting a new one with the same name:
   
      ```bash
      docker rm ros_ws_docker
      ```
   
   3. To reuse the saved image in a future session, start a new container from it:
   
      ```bash
      xhost +
      
      docker run -it --net=host --env="DISPLAY" --env="ROS_DOMAIN_ID" -v ~/IsaacSim-ros_workspaces/humble_ws:/humble_ws --name ros_ws_docker isaac_sim_ros_ws:latest /bin/bash
      ```
   
      ```bash
      xhost +
      
      docker run -it --net=host --env="DISPLAY" --env="ROS_DOMAIN_ID" -v ~/IsaacSim-ros_workspaces/jazzy_ws:/jazzy_ws --name ros_ws_docker isaac_sim_ros_ws:latest /bin/bash
      ```
   
   4. Inside the container, source the workspace and it is ready to use without rebuilding:
   
      ```bash
      source /opt/ros/$ROS_DISTRO/setup.bash
      cd /${ROS_DISTRO}_ws
      source install/local_setup.bash
      ```

---

<!-- page: installation/install_faq | Setup Tips -->

# Setup Tips

**Isaac Sim Modes**

Isaac Sim Full App

This is the main windowed Isaac Sim application.

This mode includes all Isaac Sim extensions and most of them are enabled by default.

Isaac Sim Full Streaming App (using Isaac Sim WebRTC Streaming Client)

This is a headless version of Isaac Sim. It can be run remotely on a workstation with an RTX GPU and accessed from the [Isaac Sim WebRTC Streaming Client](Installation.md) app available for Linux, Windows and macOS, or from a [web-based viewer](Installation.md) deployed via Docker Compose.

This mode includes all Isaac Sim extensions and most of them are enabled by default.

Isaac Sim Python

This is a mini app to run the Python samples.

- See [Python Environment](Python_Scripting_and_Tutorials.md).

Isaac Sim Launch Scripts

**Linux**

| Script | Description |
| --- | --- |
| `isaac-sim.sh` | Isaac Sim full app |
| `isaac-sim.streaming.sh` | Isaac Sim headless full app with Isaac Sim WebRTC Streaming Client service |
| `isaac-sim.fabric.sh` | Isaac Sim full app with *Fabric* enabled |
| `isaac-sim.xr.vr.sh` | Isaac Sim base app with XR and VR enabled |
| `jupyter_notebook.sh` | Isaac Sim Jupyter Notebook executable |
| `python.sh` | Isaac Sim Python executable |
| `setup_python_env.sh` | Isaac Sim Python environment setup |
| `clear_caches.sh` | Script to clear local caches |
| `post_install.sh` | Script to be run once after install |
| `warmup.sh` | Script to warm up the shader cache |

**Windows**

| Script | Description |
| --- | --- |
| `isaac-sim.bat` | Isaac Sim full app |
| `isaac-sim.streaming.bat` | Isaac Sim headless full app with Isaac Sim WebRTC Streaming Client service |
| `isaac-sim.fabric.bat` | Isaac Sim full app with *Fabric* enabled |
| `isaac-sim.xr.vr.bat` | Isaac Sim base app with XR and VR enabled |
| `python.bat` | Isaac Sim Python executable |
| `setup_python_env.bat` | Isaac Sim Python environment setup |
| `clear_caches.bat` | Script to clear local caches |
| `post_install.bat` | Script to be run once after install |
| `warmup.bat` | Script to warm up the shader cache |

**Docker (x86_64)**

| Script | Description |
| --- | --- |
| `runapp.sh` | Script to run Isaac Sim as a windowed app |
| `runheadless.sh` | Script to run Isaac Sim headless with Isaac Sim WebRTC Streaming Client service |
| `jupyter_notebook.sh --allow-root` | Isaac Sim Jupyter Notebook executable |
| `python.sh` | Isaac Sim Python executable |
| `setup_python_env.sh` | Isaac Sim Python environment setup |
| `clear_caches.sh` | Script to clear local caches |
| `warmup.sh` | Script to warm up the shader cache |

**Docker (aarch64)**

| Script | Description |
| --- | --- |
| `runapp.sh` | Script to run Isaac Sim as a windowed app |
| `python.sh` | Isaac Sim Python executable |
| `setup_python_env.sh` | Isaac Sim Python environment setup |
| `clear_caches.sh` | Script to clear local caches |
| `warmup.sh` | Script to warm up the shader cache |

**Isaac Sim CLI Launch flags**

| Flag | Description |
| --- | --- |
| `--/path/to/key=value` | instruct to supersede configuration key with given value. |
| `--clear-cache` | Clear $cache folder before starting. |
| `--clear-data` | Clear $data folder before starting. |
| `--disable-ext-startup` | Do not startup any extensions, only load them. |
| `--enable EXT_ID` | Enable extension (short hand to add extension to enabled list). |
| `--exec SCRIPT ARGS..., -e SCRIPT ARGS...` | execute a console command on startup |
| `--ext-folder PATH` | Add extension folder to look extensions in. |
| `--ext-path PATH` | Add direct extension path (allows adding single extension). |
| `--ext-precache-mode` | Only resolve and download all extensions, exit right after. |
| `--help`, `-h` | this help message |
| `--info`, `-v` | show info log output in console |
| `--list-exts` | List all local extensions and quit. |
| `--list-registry-exts` | List all registry extensions and quit. |
| `--merge-config, -m=<file>` | merge configuration file. |
| `--portable` | Enable portable mode. Portable root defaults to ${kit} path. |
| `--portable-root PATH` | Enable portable mode and place data/cache/logs folders there. |
| `--publish EXT_ID` | Publish extension to the registry and quit. |
| `--publish-overwrite` | Allow overwriting extension in registry when publishing. |
| `--reset-user` | Do not load persistent settings from user.config file. |
| `--unpublish EXT_ID` | Unpublish extension from the registry and quit. |
| `--update-exts` | Look for latest versions in extension registry and update for all enabled extensions. |
| `--verbose`, `-vv` | show verbose log output in console |
| `--wait-debugger`, `-d` | Suspend execution and wait for debugger to attach. |

**Kit Extension Registry**

Kit Extension Registry

**Note**

As of Isaac Sim 6.0, Kit extension registries are now managed automatically by the Kit SDK. If you have custom `.kit` files or configuration overrides that specify Kit registry settings, you should remove them.

**Migration for Isaac Sim 6.0 and later:** If you have custom `.kit` configuration files or user configuration overrides that include Kit registry settings under `[settings.exts."omni.kit.registry.nucleus"]`, we recommend removing them for compatibility.

Kit SDK now handles registry configuration automatically, and custom registry overrides are no longer needed. Removing these settings ensures compatibility with Isaac Sim 6.0 and later versions.

To add custom registries, go to **Window** > **Extensions** and add the new custom registry in the **Extension Registries** section.

**Differences Between Workstation And Docker**

Differences Between Workstation And Docker

There are two methods to install Isaac Sim:

1. [Workstation Installation](Installation.md) is recommended for **Workstation** users.
2. [Container Installation](Installation.md) is recommended for remote headless servers or the Cloud using a **Docker** container.

**Note**

Here are the main differences between Workstation and Docker installations:

- The Isaac Sim Docker container does not include Nucleus and will access assets directly from the Cloud by default.
- The recommnded root folder of the workstation package is at **~/isaacsim** or **C:\isaacsim**, while the root folder in the Docker container is **/isaac-sim**.
- See [Location for Isaac Sim app](Installation.md) for differences in common paths.

**Common Path Locations**

Location for Isaac Sim app

**Linux**

```bash
~/isaacsim
```

**Windows**

```bat
C:\isaacsim
```

**Docker**

```bash
/isaac-sim
```

Location for Isaac Sim logs

**Linux**

```bash
~/.nvidia-omniverse/logs/Kit/Isaac-Sim
```

**Windows**

```bat
%userprofile%\.nvidia-omniverse\logs\Kit\Isaac-Sim
```

**Docker**

```bash
/root/.nvidia-omniverse/logs/Kit/Isaac-Sim
```

Location for Isaac Sim shader cache

**Linux**

```bash
~/.cache/ov/Kit
```

**Windows**

```bat
%userprofile%\AppData\Local\ov\cache\Kit
```

**Docker**

```bash
/root/.cache/ov/Kit
```

Location for Isaac Sim configs

**Linux**

```bash
~/.local/share/ov/data/Kit/Isaac-Sim
```

**Windows**

```bat
%userprofile%\AppData\Local\ov\data\Kit\Isaac-Sim
```

**Docker**

```bash
/root/.local/share/ov/data/Kit/Isaac-Sim
```

**Multi-GPU**

Multi-GPU

Multi-GPU support and specific GPU settings can be activated using the usual configurations methods, either by command line …

```console
./isaac-sim.sh --/renderer/multiGpu/enabled=true
```

…or by kit configuration in Python…

```python
import carb.settings

settings = carb.settings.get_settings()

# set different types into different keys
# guideline: each extension puts settings in /ext/[ext name]/ and lists them extension.toml for discoverability
settings.set("/renderer/multiGPU/enabled", True)
```

Some useful settings include, but are not limited to….

- `/renderer/multiGpu/Enabled=true` enables multiple GPUs for rendering
- `/renderer/multiGpu/autoEnable=true` enables multi GPU rendering if available
- `/renderer/multiGpu/maxGpuCount=2` sets the maximum number of GPUs to be allocated for rendering
- `/renderer/activeGpu=0` sets the active GPU according to *nvidia-smi*

**Assets**

Local Assets Packs

Isaac Sim [Local Assets Packs](Installation.md) are available to be used locally and in an air-gapped environment.

1. Download the **Isaac Sim Assets Complete Pack** from the [Latest Release](Installation.md) section. The example below shows using Aria2 to resume interrupted downloads and verify each file with its MD5 checksum.

**Linux**

```bash
sudo apt install aria2
cd ~/Downloads
aria2c -c --checksum=md5=401e58c4e08c906fab5fc6fa6825c1cb "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.001.zip"
aria2c -c --checksum=md5=201941c1f0cdc91346cc40a941d8afaf "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.002.zip"
aria2c -c --checksum=md5=8cf4da965aed1a1eca5a9362f689bda8 "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.003.zip"
aria2c -c --checksum=md5=14c023814d805c927e9c8cf766213ee1 "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.004.zip"
aria2c -c --checksum=md5=ab770e11d0365c6b4a3591caf5daf5bb "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.005.zip"
```

**Windows**

```bat
winget install --id=aria2.aria2 -e
cd %USERPROFILE%/Downloads
aria2c -c --checksum=md5=401e58c4e08c906fab5fc6fa6825c1cb "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.001.zip"
aria2c -c --checksum=md5=201941c1f0cdc91346cc40a941d8afaf "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.002.zip"
aria2c -c --checksum=md5=8cf4da965aed1a1eca5a9362f689bda8 "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.003.zip"
aria2c -c --checksum=md5=14c023814d805c927e9c8cf766213ee1 "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.004.zip"
aria2c -c --checksum=md5=ab770e11d0365c6b4a3591caf5daf5bb "https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.0.0.005.zip"
```

If Aria2 reports a checksum failure, remove the failed part and rerun the command for that file before combining the parts.

2. Unzip packages to a folder.

**Linux**

```bash
mkdir ~/isaacsim_assets
cd ~/Downloads
cat isaac-sim-assets-complete-6.0.0.001.zip isaac-sim-assets-complete-6.0.0.002.zip isaac-sim-assets-complete-6.0.0.003.zip isaac-sim-assets-complete-6.0.0.004.zip isaac-sim-assets-complete-6.0.0.005.zip > isaac-sim-assets-complete-6.0.0.zip
unzip "isaac-sim-assets-complete-6.0.0.zip" -d ~/isaacsim_assets
```

**Windows**

```bat
mkdir C:\isaacsim_assets
cd %USERPROFILE%/Downloads
copy /b isaac-sim-assets-complete-6.0.0.001.zip + isaac-sim-assets-complete-6.0.0.002.zip + isaac-sim-assets-complete-6.0.0.003.zip + isaac-sim-assets-complete-6.0.0.004.zip + isaac-sim-assets-complete-6.0.0.005.zip isaac-sim-assets-complete-6.0.0.zip
tar -xvzf "isaac-sim-assets-complete-6.0.0.zip" -C C:\isaacsim_assets
```

**Note**

All five asset packs are required and they need to be combined into a single root folder (for example, *~/isaacsim_assets/Assets/Isaac/6.0*).

This root folder (*~/isaacsim_assets/Assets/Isaac/6.0*) must contain both the *NVIDIA* and *Isaac* folders.

3. Follow the instructions to [setup Isaac Sim](Installation.md), then edit the **isaacsim.exp.base.kit** file.

**Linux**

Edit the **/home/<username>/isaacsim/apps/isaacsim.exp.base.kit** file and add the settings below:

```console
[settings]
persistent.isaac.asset_root.default = "/home/<username>/isaacsim_assets/Assets/Isaac/6.0"

exts."isaacsim.gui.content_browser".folders = [
    "/home/<username>/isaacsim_assets/Assets/Isaac/6.0/Isaac/Robots",
    "/home/<username>/isaacsim_assets/Assets/Isaac/6.0/Isaac/Robots_Multiphysics",
    "/home/<username>/isaacsim_assets/Assets/Isaac/6.0/Isaac/People",
    "/home/<username>/isaacsim_assets/Assets/Isaac/6.0/Isaac/IsaacLab",
    "/home/<username>/isaacsim_assets/Assets/Isaac/6.0/Isaac/Props",
    "/home/<username>/isaacsim_assets/Assets/Isaac/6.0/Isaac/Environments",
    "/home/<username>/isaacsim_assets/Assets/Isaac/6.0/Isaac/Materials",
    "/home/<username>/isaacsim_assets/Assets/Isaac/6.0/Isaac/Samples",
    "/home/<username>/isaacsim_assets/Assets/Isaac/6.0/Isaac/Sensors",
]
```

**Windows**

Edit the **C:/isaacsim/apps/isaacsim.exp.base.kit** file and add the settings below:

```console
[settings]
persistent.isaac.asset_root.default = "C:/isaacsim_assets/Assets/Isaac/6.0"

exts."isaacsim.gui.content_browser".folders = [
    "C:/isaacsim_assets/Assets/Isaac/6.0/Isaac/Robots",
    "C:/isaacsim_assets/Assets/Isaac/6.0/Isaac/Robots_Multiphysics",
    "C:/isaacsim_assets/Assets/Isaac/6.0/Isaac/People",
    "C:/isaacsim_assets/Assets/Isaac/6.0/Isaac/IsaacLab",
    "C:/isaacsim_assets/Assets/Isaac/6.0/Isaac/Props",
    "C:/isaacsim_assets/Assets/Isaac/6.0/Isaac/Environments",
    "C:/isaacsim_assets/Assets/Isaac/6.0/Isaac/Materials",
    "C:/isaacsim_assets/Assets/Isaac/6.0/Isaac/Samples",
    "C:/isaacsim_assets/Assets/Isaac/6.0/Isaac/Sensors",
]
```

4. Run Isaac Sim with the flag below to use the local assets.

**Linux**

```console
./isaac-sim.sh --/persistent/isaac/asset_root/default="/home/<username>/isaacsim_assets/Assets/Isaac/6.0"
```

**Windows**

```console
.\isaac-sim.bat --/persistent/isaac/asset_root/default="C:/isaacsim_assets/Assets/Isaac/6.0"
```

**Note**

- The *persistent.isaac.asset_root.default* setting can either be set in the .kit settings file (Step 3) or using the commandline (Step 4). The default is set to *https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0*
- The *persistent.isaac.asset_root.default* setting is used in the Python code that calls the *get_assets_root_path_async`* or *get_assets_root_path`* functions.
- The *exts.”isaacsim.gui.content_browser”.folders* setting is used in the [Content Browser](Browsers.md).

Asset Root Resolution Order

The `persistent.isaac.asset_root.default` setting is resolved from multiple sources. The following table lists them from **highest to lowest priority**:

| Priority | Source | Example |
| --- | --- | --- |
| 1 | `ISAACSIM_ASSET_ROOT` environment variable | `export ISAACSIM_ASSET_ROOT=https://my-server` |
| 2 | Command-line argument | `--/persistent/isaac/asset_root/default=https://my-server` |
| 3 | Experience (`.kit`) file | `persistent.isaac.asset_root.default = "https://my-server"` |
| 4 | Extension default (`extension.toml`) | `persistent.isaac.asset_root.default = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0"` |

At startup the `isaacsim.storage.native` extension reads the `ISAACSIM_ASSET_ROOT` environment variable and, if set, overwrites the setting regardless of any value provided by a `.kit` file or command-line argument. When the variable is unset, the normal Kit settings precedence applies (CLI > `.kit` > `extension.toml`).

Assets Check

In the Isaac Sim app, to verify the access to the assets, go to the **Utilities** menu. Then click **Check Default Assets Root Path**.

If manually downloading the assets pack from the previous section, the logs should show:

**Linux**

```console
[139.213s] Checking for Isaac Sim Assets...
[139.218s] Isaac Sim assets found: /home/<username>/isaacsim_assets/Assets/Isaac/6.0
```

**Windows**

```console
[139.213s] Checking for Isaac Sim Assets...
[139.218s] Isaac Sim assets found: C:\isaacsim_assets\Assets\Isaac\5.0
```

By default, the logs should show:

```console
[139.213s] Checking for Isaac Sim Assets...
[139.218s] Isaac Sim assets found: https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0
```

**Docker**

Save Isaac Sim Configs on Local Disk

To keep Isaac Sim configuration and data persistent when running in a container, use the flags below when running the Docker container.

```console
-v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw                    #For cache
-v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw  #For cache
-v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw          #For log files
-v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw      #For config files
-v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw            #For data
-v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw              #For apps
-u 1234:1234                                                             #To set user permissions
```

```console
$ sudo docker run --name isaac-sim --entrypoint bash -it --gpus all -e "ACCEPT_EULA=Y" --rm --network=host \
-v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw \
-v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
-v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
-v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
-v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
-v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
-u 1234:1234 \
nvcr.io/nvidia/isaac-sim:6.0.0
```

**Note**

These flags will use the use Home folder to save the Isaac Sim cache, logs, config, and data.

Problem Connecting to Docker Container

To resolve some problems connecting to a Docker container, try using the **–network=host** flag when running the Docker container.

```console
$ sudo docker run --gpus all -e "ACCEPT_EULA=Y" --rm --network=host nvcr.io/nvidia/isaac-sim:6.0.0
```

**Note**

This flag is needed to connect to a Nucleus server.

Reading the Logs in a Container

To ensure NVIDIA Isaac Sim is running in a container, you can read the logs:

1. If the NVIDIA Isaac Sim container is on a remote machine, SSH into the Docker host using a terminal. Run this command from where your pem key folder is; replace the `<public_ip_address>` with your instance or remote host IP address:

```console
$ ssh -i "yourkey.pem" ubuntu@<public_ip_address>
```

2. Access the running container as follows:

```console
$ docker exec -it <container_id_or_name> bash
$ cd /root/.nvidia-omniverse/logs/Kit/Isaac-Sim/<version_number>
```

Restarting the Container

The steps below are used to restart a headless container.

1. SSH into the host machine or AWS instance running the NVIDIA Isaac Sim Container.

```console
$ ssh -i "<ssh_key_name>.pem" ubuntu@<public_ip_address>
```

2. List all running containers and find the container ID running NVIDIA Isaac Sim.

```console
$ sudo docker ps
CONTAINER ID        IMAGE
823686a7036d      nvcr.io/nvidia/isaac-sim...2021.2.1
```

3. Restart the container.

```console
$ sudo docker restart [CONTAINER ID]
```

4. View the Docker logs.

```console
$ sudo docker logs [CONTAINER ID]
```

Restart NVIDIA Isaac Sim inside Docker

If you want to restart NVIDIA Isaac Sim while keeping Docker running, you must start the Docker with Bash as the entrypoint so that you can manually start or stop NVIDIA Isaac Sim.

1. Start the Docker with Bash, and start NVIDIA Isaac Sim manually.

```console
$ sudo docker run -it --entrypoint bash --gpus all -e "ACCEPT_EULA=Y" --rm --network=host nvcr.io/nvidia/isaac-sim:6.0.0
$ ./runheadless.sh
```

2. Proceed to [Isaac Sim WebRTC Streaming Client](Installation.md) to connect the native streaming client and view NVIDIA Isaac Sim remotely. See [Livestream Clients](Installation.md) for all streaming options.

3. When you need to exit, in a separate terminal start an interactive bash session inside the same container that’s running the headless server and kill the NVIDIA Isaac Sim related processes.

```console
$ docker exec -it <container_id> bash
$ pkill omniverse-kit
```

4. Restart NVIDIA Isaac Sim.

```console
$ ./runheadless.sh
```

Save Docker Image

If you made significant changes inside the Docker, for example, installed ROS or other libraries, you may want to save the Docker image so that you can restart the Docker without having to reinstall everything.

1. Find the container’s ID and commit it.

```console
$ docker ps
$ docker commit <CONTAINER ID> <new docker name>
```

2. To reload a specific Docker:

```console
$ docker run -it --entrypoint bash --gpus all -e "ACCEPT_EULA=Y" --rm --network=host -d <new Docker name>
```

Create a Cached Docker Image

Creating a local cached image of Isaac Sim will help improve the load times of running Isaac Sim in a container as well as having custom pre-installed dependencies.

1. To create this cached image, first pull and run the latest Isaac Sim container from NGC.

```console
$ docker pull nvcr.io/nvidia/isaac-sim:6.0.0
$ docker run --name isaac-sim --entrypoint bash -it --rm --gpus all --network=host \
    -e "ACCEPT_EULA=Y" -e "PRIVACY_CONSENT=Y" \
    nvcr.io/nvidia/isaac-sim:6.0.0
```

2. Install any dependencies (for example, ROS or other libraries) and warm up the shader cache.

```console
$ ./python.sh -m pip install stable-baselines3 tensorboard
$ ./python.sh standalone_examples/api/isaacsim.simulation_app/hello_world.py -v
$ ./runheadless.sh -v --/app/quitAfter=1000
```

3. Create the cached Docker image.

```console
$ docker commit isaac-sim isaac-sim-cached
```

4. Save the Docker image to a compressed archive to transfer it to another machine, if needed.

```console
$ docker save isaac-sim-cached | gzip > isaac-sim-cached.tar.gz
```

5. Load the compressed archive as a Docker image.

```console
$ docker load -i isaac-sim-cached.tar.gz isaac-sim-cached
```

6. Run this cached image.

```console
$ docker run --name isaac-sim-cached --entrypoint bash -it --gpus all --rm --network=host \
    -e "ACCEPT_EULA=Y" -e "PRIVACY_CONSENT=Y" \
    isaac-sim-cached
```

Setting up Docker

After you have Docker on Linux installed, follow the instructions at [Post-installation steps for Linux](https://docs.docker.com/engine/install/linux-postinstall) to set it up so that you would not need to use *sudo* to run a Docker container.

Mount a Folder to the Container

To add data from the host machine to a container, you must mount a folder.

```console
$ sudo docker run --gpus all --rm -e "ACCEPT_EULA=Y" -v ~/docker/isaac-sim/documents:/root/Documents:rw nvcr.io/nvidia/isaac-sim:6.0.0
```

**Note**

Can now copy files to docker/isaac-sim/documents in your Home folder and it will show up in the Isaac Sim container at /root/Documents.

**Cloud**

Getting IP Addresses of AWS EC2 Instance

To get the public and private IP addresses of an AWS EC2 instance, go to the **Instances** section of the **EC2 Dashboard** and select the instance. Refer to the image below for an example of the Private and Public IPs:

SSH into the AWS EC2 Instance

If you need to directly access an AWS EC2 instance that was created from the deployment above, run these steps to SSH into the instance:

```console
$ ssh -i "<ssh_key_name>.pem" ubuntu@<public_ip_address>
```

Creating AWS Access Key

Create an AWS Access Key by following the instructions here:

[Managing access keys (console)](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_credentials_access-keys.html#Using_CreateAccessKey)

Creating SSH Key

**On Linux**

1. Run:

```console
$ mkdir ~/.ssh
$ chmod 700 ~/.ssh
$ ssh-keygen -t rsa
```

2. Enter your passphrase twice.
3. Your public key is at **.ssh/id_rsa.pub** in your home folder and private key at **.ssh/id_rsa**.

**On Windows**

1. Download [PuTTYgen](https://www.puttygen.com).

2. Launch PuTTYgen, and click on “Generate a public/private key pair”.

3. Click on **Save public key** and name the file “${ssh_key_name}.pub”. This is your Public Key file.

4. From the **Conversions** menu, select **Export OpenSSH key** and name the file “${ssh_key_name}.pem”. This is your Private Key file.

5. Edit the properties of the “${ssh_key_name}.pem” file.

   - Go to security settings, click **Advanced**
   - Remove inheritance
   - Set current user as owner of the file and full permissions to only that user
   - This is to prevent permission errors when trying to SSH into the instance

**Nucleus**

Assets on Nucleus

To access the Isaac Sim assets, access to the Internet is required.

**Note**

- The Isaac Sim assets are also available in the main **/NVIDIA/Assets/Isaac** folder in every Nucleus server.

Setting the Default Nucleus Server

1. To set the default Nucleus server when running natively, open the `user.config.json` file for editing and locate the following line:

```console
"persistent": {
    "isaac": {
        "asset_root": {
            "default": "omniverse://localhost/NVIDIA/Assets/Isaac/6.0",
        }
    },
},
```

2. Change `localhost` to the IP address of the Nucleus server.

**Note**

- Location of `user.config.json` file:

  - Linux: `~/.local/share/ov/data/Kit/Isaac-Sim/5.0/user.config.json`
  - Windows: `C:\Users\{username}\AppData\Local\ov\data\Kit\Isaac-Sim\5.0\user.config.json`

- The folder in the **persistent/isaac/asset_root/default** setting should contain both the **Isaac** and the **NVIDIA** folder.

3. You could also run Isaac Sim with this flag:

```console
--/persistent/isaac/asset_root/default="omniverse://<ip_address>/NVIDIA/Assets/Isaac/6.0"
```

4. To set the default Nucleus server when running in Docker, use the flag `-e "OMNI_SERVER=omniverse://<ip_address>/NVIDIA/Assets/Isaac/6.0"`, where `<ip_address>` is the IP address of the Nucleus server.

```console
$ sudo docker run --gpus all -e "ACCEPT_EULA=Y" -e "OMNI_SERVER=omniverse://<ip_address>/NVIDIA/Assets/Isaac/6.0" --rm --network=host nvcr.io/nvidia/isaac-sim:6.0.0
```

Setting the Default Username and Password for Connecting to the Nucleus Server

1. Use the following commands to set the default credentials when running natively:

```console
$ export OMNI_USER=<username>
$ export OMNI_PASS=<password>
```

2. To set the default credentials when running in Docker, use the flag `-e "OMNI_USER=<username>" -e "OMNI_PASS=<password>"` (the default is “admin” for each).

```console
$ sudo docker run --gpus all -e "ACCEPT_EULA=Y" -e "OMNI_USER=<username>" -e "OMNI_PASS=<password>" --rm --network=host nvcr.io/nvidia/isaac-sim:6.0.0
```
