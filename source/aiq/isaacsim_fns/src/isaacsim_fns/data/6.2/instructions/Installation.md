# Installation

Source: Isaac Sim 6.2.0 documentation (https://docs.isaacsim.omniverse.nvidia.com/6.2.0/)

- Installation
- Isaac Sim Requirements
- Cross-product compatibility
- Download Isaac Sim
- Accessing assets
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
- ROS 2 installation
- Setup Tips

<!-- page: installation/index | Installation -->

# Installation

Isaac Sim runs on Windows and Linux. Tell us how you want to run it, and we’ll point you to the right setup.

**Warning**

Ubuntu 22.04 support in Isaac Sim is deprecated and will be removed in a future release.

### Find your setup

Goal:

Environment:

The fastest way to try Isaac Sim: a working local setup in under three hours, then build a simple room with a robot in it.

Start the Quick Install

Guided install for Windows or Linux, aimed at first-time users.

[Quick Install](Quick_Install.md)

Run Isaac Sim as a GUI application on a Windows or Linux machine with a GPU.

Workstation Setup

Install the full app and local dependencies.

**Best for:** Local GUI development with a GPU

[Workstation Installation](Installation.md)

Run Isaac Sim in a Docker container on Linux for headless and repeatable setups.

Container Setup

Deploy Isaac Sim with Docker.

**Best for:** Headless servers and reproducible deployments

[Container Installation](Installation.md)

Deploy Isaac Sim on GPU instances from major cloud providers.

Cloud Setup

Run on AWS, Azure, GCP, and more.

**Best for:** Running Isaac Sim in the cloud

[Cloud Deployment](Installation.md)

Install the Isaac Sim Python package for pip, conda, CI, and Python-first workflows.

Python Environment

Install the Isaac Sim package with pip or conda.

**Best for:** pip or conda, CI, and Python-first workflows

[Python Environment Installation](Installation.md)

## Before You Install

Confirm your hardware and drivers, then download the release for your platform.

[RequirementsCheck hardware, driver, and platform requirements.](Installation.md)[CompatibilityMatch Newton, ROS workspaces, Isaac ROS, and Isaac Lab to your release.](Installation.md)[DownloadGet the latest Isaac Sim release for your platform.](Installation.md)[Accessing AssetsUse hosted, regional, or local asset storage.](Installation.md)

## Connect, Extend, and Get Help

[ROS 2 BridgeConnect Isaac Sim to ROS 2 for robot system integration.](Installation.md)[Livestream ClientsStream the Isaac Sim viewport to a remote client.](Installation.md)[Setup Tips & FAQCommon installation fixes and frequently asked questions.](Installation.md)[TroubleshootingResolve driver, GPU, and platform setup issues.](Help_FAQ.md)

---

<!-- page: installation/requirements | Isaac Sim Requirements -->

# Isaac Sim Requirements

**Hint**

By installing Isaac Sim, you can run the [Isaac Sim Compatibility Checker](Installation.md) lightweight app to check if your machine meets the system requirements and compatibility.

For Newton, ROS workspace, Isaac ROS, and Isaac Lab version pairings, see [Cross-product compatibility](Installation.md).

## System Requirements

**Warning**

Ubuntu 22.04 support in Isaac Sim is deprecated and will be removed in a future release.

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
| Driver [[3]](Installation.md) | Linux: [595.58.03](https://www.nvidia.com/en-us/drivers/details/265870/) Windows: [595.97](https://www.nvidia.com/en-us/drivers/details/265877/) | Linux: [595.58.03](https://www.nvidia.com/en-us/drivers/details/265870/) Windows: [595.97](https://www.nvidia.com/en-us/drivers/details/265877/) | Linux: [595.58.03](https://www.nvidia.com/en-us/drivers/details/265870/) Windows: [595.97](https://www.nvidia.com/en-us/drivers/details/265877/) |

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
| Driver [[4]](Installation.md) | [580.159.03](https://www.nvidia.com/en-us/drivers/details/267260/) |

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

<!-- page: installation/compatibility | Cross-product compatibility -->

# Cross-product compatibility

Use this matrix to select Newton, ROS workspaces, Isaac ROS, and Isaac Lab for your Isaac Sim release. Matching a release number alone does not establish compatibility for every physics backend, policy, or custom ROS interface. Hardware and driver requirements are listed separately in [Isaac Sim Requirements](Installation.md).

| Component | Isaac Sim 6.1.0 | Isaac Sim 6.2.0 | Reference |
| --- | --- | --- | --- |
| Newton runtime | Newton 1.5.0, as listed in the [6.1.0 release notes](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/overview/release_notes.html). | Bundled Newton 1.6.1 and MuJoCo / MuJoCo Warp 3.12.0. | [Newton Physics Backend](Physics.md). |
| ROS workspace | Published workspace release `IsaacSim-6.1.0`. | Use the matching workspace release `IsaacSim-6.2.0`. | [ROS workspace releases](https://github.com/isaac-sim/IsaacSim-ros_workspaces/releases); [Build the ROS workspace](Installation.md). |
| Isaac ROS | See the [Isaac ROS compatibility table](ROS_2.md). | See the [Isaac ROS compatibility table](ROS_2.md). | [Isaac ROS release notes](https://nvidia-isaac-ros.github.io/releases/index.html). |
| Isaac Lab | Supports Isaac Lab `v3.0.0-EA`. | Supports Isaac Lab `v3.0.0-GA`. | [Isaac Lab version dependency table](https://github.com/isaac-sim/IsaacLab#isaac-sim-version-dependency). |

For Isaac ROS, use only pairings explicitly listed in its compatibility table; do not infer support for unlisted releases.

Do not substitute the ROS workspace repository’s default branch and assume compatibility. Custom ROS interfaces must match the ROS distribution and Python version described in [ROS 2 installation](Installation.md).

Keep the bundled Newton dependencies together instead of upgrading Newton independently in the simulator’s Python environment. For Isaac Lab policies, follow the policy’s documented simulator and physics-backend requirements; a simulator pairing does not guarantee that a policy trained with another backend will behave identically.

## Identify your build

Check your Isaac Sim version in **Help > About** or the installation’s `VERSION` file.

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
| Isaac Sim | 6.2.0 | October 2026 | [Linux (x86_64)](https://downloads.isaacsim.nvidia.com/isaac-sim-standalone-6.2.0-linux-x86_64.zip) | `dde88af0b6423dd3135727385a344fb3` |
| [Linux (aarch64)](https://downloads.isaacsim.nvidia.com/isaac-sim-standalone-6.2.0-linux-aarch64.zip) | `535e23a85a36f6e159e3d92cc7d957b3` |  |  |  |
| [Windows](https://downloads.isaacsim.nvidia.com/isaac-sim-standalone-6.2.0-windows-x86_64.zip) | `86dabd127e9e8c225c239b41a8e3909b` |  |  |  |
| Isaac Sim WebRTC Streaming Client | 2.0.0 | June 2026 | [Linux (x86_64)](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-linux-x86_64.deb) | `07bd252432fb92b93bdb33b337455827` |
| [Linux (aarch64)](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-linux-aarch64.deb) | `ecf0c1c3d2ded205aa2ed79d99f513c7` |  |  |  |
| [Windows](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-windows-x86_64.exe) | `d701f275b0b5e1f48f1852c335c72bc1` |  |  |  |
| [macOS (x86_64)](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-macos-x86_64.dmg) | `311683386a7cd176aee89b9f3ba0d0f2` |  |  |  |
| [macOS (aarch64)](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-2.0.0-macos-aarch64.dmg) | `1291ed7c3ecc72a4b731a901506d7cda` |  |  |  |
| Isaac Sim Assets | 6.2.0 | October 2026 | [Complete (Part 1 of 5)](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.2.0.001.zip) | `5206aa3b08a86ac8e0b7fed086db26f1` |
| [Complete (Part 2 of 5)](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.2.0.002.zip) | `a5f940171a402453ec146cdd2095119c` |  |  |  |
| [Complete (Part 3 of 5)](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.2.0.003.zip) | `397d0bdbc36d20a98eca983c871b8cb8` |  |  |  |
| [Complete (Part 4 of 5)](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.2.0.004.zip) | `be3a88b15d83ac8615c51520c2f2f95a` |  |  |  |
| [Complete (Part 5 of 5)](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.2.0.005.zip) | `5f47abe66975cc9929dae78b7184b284` |  |  |  |

The Complete Pack is one ZIP64 archive split into five parts, not five independently extractable ZIP files. Download all five parts and verify every part with the MD5 checksums above or the [SHA-256 manifest](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.2.0.sha256). The [MD5 manifest](https://downloads.isaacsim.nvidia.com/isaac-sim-assets-complete-6.2.0.md5) and [download helper](https://downloads.isaacsim.nvidia.com/download-isaac-sim-assets-6.2.0.sh) are also available. The Bash helper downloads, checks the MD5 hashes, combines, and extracts the parts. See [Local asset packs](Installation.md) for manual extraction.

---

<!-- page: installation/accessing_assets | Accessing assets -->

# Accessing assets

Isaac Sim loads assets from the primary hosted service by default. You can select an Asset Region Profile when a regional service provides better access, or use a local asset pack for offline and air-gapped environments.

## Asset Region Profiles

An Asset Region Profile selects a compatible asset root and configures any storage settings required for that service. Isaac Sim provides these profiles:

| Profile | Use |
| --- | --- |
| `us` | Primary asset service used by a fresh configuration and for explicit switchback. |
| `china` | Regional asset service for users in mainland China. |

**Linux**

```bash
export ISAACSIM_ASSET_REGION_PROFILE=china
./isaac-sim.sh
```

**Windows**

```bat
set ISAACSIM_ASSET_REGION_PROFILE=china
isaac-sim.bat
```

The selected profile’s asset root is stored in the persistent asset-root setting. Unsetting `ISAACSIM_ASSET_REGION_PROFILE` alone does not restore a previously selected root. To return to the primary service, clear `ISAACSIM_ASSET_ROOT` and select the `us` profile for the next launch. You can then leave the profile unset for later launches.

The `china` profile publishes an [asset availability manifest](https://assets.simready.cn/manifests/isaac/6.1/asset-availability.csv). The `isaac_version` field identifies the asset release. Each `asset_path` is the full path to a file relative to the versioned asset root’s `Isaac` directory. A `status` value of `available` reports that the file is mirrored, `reason_code` explains other statuses when provided, and `checked_at` records when the status last changed. The manifest covers files under the root’s `Isaac` directory; it does not confirm the availability of other paths.

Use the resolved asset root from Isaac Sim APIs when constructing asset paths. Do not hardcode the profile’s storage endpoint or derive direct object URLs from the manifest.

## Local asset packs

The downloadable Isaac Sim asset packs are built from the default Asset Region Profile’s asset set. Use a local asset pack when the host cannot access a hosted asset service.

1. Download every part of the **Isaac Sim Assets** Complete Pack from [Latest Release](Installation.md). Verify each part with the MD5 checksum in the download table.

   To resume an interrupted download and verify it in one command, you can use `aria2c -c --checksum=md5=<md5> "<download-url>"` with the values from the download table.

2. Combine the parts and extract the complete archive. Replace `VERSION` with the full asset-pack version from the download table.

   **Linux**

   ```bash
   ASSET_PACK_VERSION=VERSION
   mkdir -p ~/isaacsim_assets
   cd ~/Downloads
   cat "isaac-sim-assets-complete-${ASSET_PACK_VERSION}".0??.zip > "isaac-sim-assets-complete-${ASSET_PACK_VERSION}.zip"
   unzip "isaac-sim-assets-complete-${ASSET_PACK_VERSION}.zip" -d ~/isaacsim_assets
   ```

   **Windows**

   ```bat
   set "ASSET_PACK_VERSION=VERSION"
   mkdir C:\isaacsim_assets
   cd %USERPROFILE%\Downloads
   copy /b "isaac-sim-assets-complete-%ASSET_PACK_VERSION%.0??.zip" "isaac-sim-assets-complete-%ASSET_PACK_VERSION%.zip"
   tar -xf "isaac-sim-assets-complete-%ASSET_PACK_VERSION%.zip" -C C:\isaacsim_assets
   ```

3. Confirm that the extracted versioned asset root contains both the `Isaac` and `NVIDIA` directories. Set `ISAACSIM_ASSET_ROOT` to that root and start Isaac Sim. Replace `VERSION_DIRECTORY` below with the version directory in the extracted pack.

   **Linux**

   ```bash
   export ISAACSIM_ASSET_ROOT="$HOME/isaacsim_assets/Assets/Isaac/VERSION_DIRECTORY"
   ./isaac-sim.sh
   ```

   **Windows**

   ```bat
   set ISAACSIM_ASSET_ROOT=C:\isaacsim_assets\Assets\Isaac\VERSION_DIRECTORY
   isaac-sim.bat
   ```

## Asset root resolution order

The asset root is resolved in this order, from highest to lowest priority:

| Priority | Source | Example |
| --- | --- | --- |
| 1 | `ISAACSIM_ASSET_ROOT` environment variable | `export ISAACSIM_ASSET_ROOT=https://my-server` |
| 2 | Asset Region Profile | `ISAACSIM_ASSET_REGION_PROFILE=us` |
| 3 | Command-line argument | `--/persistent/isaac/asset_root/default=https://my-server` |
| 4 | Experience (`.kit`) file | `persistent.isaac.asset_root.default = "https://my-server"` |
| 5 | Extension default | Primary US asset root |

`ISAACSIM_ASSET_ROOT` always takes precedence. When neither environment variable is set, normal Kit settings precedence applies to command-line, experience, and extension values. Both environment-variable workflows write the persistent asset-root setting. To restore the primary root after using a profile or local pack, clear `ISAACSIM_ASSET_ROOT` and launch once with `ISAACSIM_ASSET_REGION_PROFILE=us`.

If a selected profile appears to be ignored, clear the higher-priority `ISAACSIM_ASSET_ROOT` environment variable and restart Isaac Sim:

**Linux**

```bash
unset ISAACSIM_ASSET_ROOT
```

**Windows Command Prompt**

```bat
set ISAACSIM_ASSET_ROOT=
```

**Windows PowerShell**

```powershell
Remove-Item Env:ISAACSIM_ASSET_ROOT -ErrorAction SilentlyContinue
```

## Verify asset access

In the Isaac Sim app, select **Utilities** > **Check Default Assets Root Path**. The log reports the resolved root when it is reachable.

In Python, use `isaacsim.storage.native.get_assets_root_path()` or `isaacsim.storage.native.get_assets_root_path_async()` to resolve and validate the configured root before joining it with relative asset paths.

---

<!-- page: installation/install_workstation | Workstation Installation -->

# Workstation Installation

The workstation installation is recommended if you want to run Isaac Sim as a GUI application on Windows or Linux with a GPU.

**See also**

- [Differences Between Workstation And Docker](Installation.md)
- [Local asset packs](Installation.md)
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
      nvcr.io/nvidia/isaac-sim:6.2.0 ./isaac-sim.compatibility_check.sh --/app/quitAfter=10 --no-window
  ```

  - Run as GUI:

  ```console
  $ xhost +local:
  $ docker run --entrypoint bash -it --gpus all --rm --network=host \
      -e "PRIVACY_CONSENT=Y" \
      -v $HOME/.Xauthority:/isaac-sim/.Xauthority \
      -e DISPLAY \
      nvcr.io/nvidia/isaac-sim:6.2.0 ./isaac-sim.compatibility_check.sh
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

8. Proceed to [Isaac Sim Basics](Quick_Tutorials.md) to begin the first Basic Tutorial.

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
unzip "isaac-sim-standalone-6.2.0-linux-x86_64.zip" -d ~/isaacsim
cd ~/isaacsim
./post_install.sh
./isaac-sim.sh
```

**Linux (aarch64)**

```bash
mkdir ~/isaacsim
cd ~/Downloads
unzip "isaac-sim-standalone-6.2.0-linux-aarch64.zip" -d ~/isaacsim
cd ~/isaacsim
./post_install.sh
./isaac-sim.sh
```

**Windows**

```bat
mkdir C:\isaacsim
cd %USERPROFILE%/Downloads
tar -xvzf "isaac-sim-standalone-6.2.0-windows-x86_64.zip" -C C:\isaacsim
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
docker pull nvcr.io/nvidia/isaac-sim:6.2.0
```

4. Create the cached volume mounts on host. Each directory maps to a container volume mount in the `docker run` command below:

```bash
mkdir -p ~/docker/isaac-sim/cache/main
mkdir -p ~/docker/isaac-sim/cache/computecache
mkdir -p ~/docker/isaac-sim/cache/kit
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
    -v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw \
    -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
    -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
    -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
    -v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
    -v ~/.cache/ov/hub:/var/cache/hub:rw \
    -u 1234:1234 \
    nvcr.io/nvidia/isaac-sim:6.2.0
```

**Warning**

Isaac Sim runs as user `1234:1234`. The `:rw` mount option does not grant write permission on the host. Before you bind-mount a host directory for writable user data, grant UID 1234 write access.

If `setfacl` is unavailable on Ubuntu, install the `acl` package with `sudo apt install acl`.

For example, keep the existing owner of a stage directory and make new files writable by both the host user and the container user with POSIX access control lists (ACLs):

```bash
mkdir -p ~/my-stages
setfacl -m u:1234:rwx ~/my-stages
setfacl -d -m u:1234:rwx ~/my-stages
setfacl -d -m u:$(id -u):rwx ~/my-stages
```

Then add the following volume to the `docker run` command and save stages under `/workspace`:

```bash
-v ~/my-stages:/workspace:rw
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
    nvcr.io/nvidia/isaac-sim:6.2.0 ./isaac-sim.compatibility_check.sh --/app/quitAfter=10 --no-window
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

9. Proceed to [Isaac Sim Basics](Quick_Tutorials.md) to begin your first tutorial.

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
  mkdir -p ~/docker/isaac-sim/cache/kit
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

## Extension Hot Reloading in the Container

Isaac Sim reloads a Python extension when its source files change, but the file watcher that detects those changes is disabled by default inside a container. Edits made on the host to a mounted extension are ignored until the application is restarted.

To develop extensions against the container, mount your extension directory into the container and pass `--/app/extensions/fsWatcherEnabled=true` at startup. The shipped experiences already search `extsUser`, so mounting there requires no additional arguments:

```bash
docker run --name isaac-sim --entrypoint bash -it --gpus all -e "ACCEPT_EULA=Y" --rm --network=host \
    -e "PRIVACY_CONSENT=Y" \
    -v ~/my-extensions:/isaac-sim/extsUser:ro \
    -u 1234:1234 \
    nvcr.io/nvidia/isaac-sim:6.2.0
```

Then start Isaac Sim with the setting:

```bash
./isaac-sim.sh --enable my.custom.extension --/app/extensions/fsWatcherEnabled=true
```

The same setting works with livestreaming:

```bash
./runheadless.sh --enable my.custom.extension --/app/extensions/fsWatcherEnabled=true
```

Saving a change on the host now shuts down and restarts the extension inside the running container.

**Note**

- To mount the extensions somewhere other than `extsUser`, add `--ext-folder <container path>`.
- Extensions that set `reloadable = false` under `[core]` in their `extension.toml` are never reloaded, even with the watcher enabled. Several shipped extensions opt out this way.
- The setting must be supplied at launch. The watcher is created for each extension search path during startup, so enabling the setting on a running application has no effect.
- File change notifications propagate across a bind mount, so no additional Docker options are required.
- The mounted directory must be readable by the container user, which is `1234:1234` by default.
- The watcher is disabled by default in containers because recursive watches over large mounted directory trees add startup time and consume file handles. Enable it only for development.

## Hub Workstation Cache

[Hub Workstation Cache](https://docs.omniverse.nvidia.com/utilities/latest/cache/hub-workstation.html) is a service that speeds up USD workflows by caching storage-derived data locally. When running Isaac Sim in a container, Hub should also run as a container on the same host so that all Kit-based clients can benefit from the shared cache.

**Note**

Hub Workstation Cache is designed for **local workstation use only** — for example, bare-metal runs or containers on a local workstation. It is not intended for multi-user servers or cloud deployments. For distributed or cloud caching, see [Derived Data Cache Service (DDCS)](https://docs.nvidia.com/cloud-functions/current/latest/ddcs.html).

The Hub Workstation Cache image is public and can be pulled without logging in to `nvcr.io`. If your Docker client is already logged in to `nvcr.io`, NGC checks whether the governing terms have been accepted for your NGC organization before allowing the pull.

Before pulling the Hub image with Docker credentials, open the [Hub Workstation Cache Container](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/omniverse/containers/hub_workstation_cache?version=2.2.0) page in a browser, sign in to NGC, select version `2.2.0`, and accept the governing terms. NGC requires terms acceptance once per NGC organization. For the official NGC procedure, see [NGC Accepting Terms Before Downloading](https://docs.nvidia.com/ngc/latest/ngc-catalog-user-guide.html#accepting-terms-before-downloading).

If Docker reports `DENIED` with `Please accept license on the browser to be able to download`, either accept the terms in the browser for the same NGC organization used by `docker login nvcr.io`, or log out of `nvcr.io` before pulling this public image anonymously:

```console
$ docker logout nvcr.io
$ docker pull nvcr.io/nvidia/omniverse/hub_workstation_cache:2.2.0
```

**Accept the NGC governing terms for the Hub Workstation Cache image before pulling with Docker credentials.**

Start the Hub container **before** launching Isaac Sim:

```bash
mkdir -p ~/.cache/ov/hub
sudo chown -R 1234:1234 ~/.cache/ov/hub
docker run --name hub-cache --rm -d --network=host \
    -v ~/.cache/ov/hub:/var/cache/hub:rw \
    -u 1234:1234 \
    nvcr.io/nvidia/omniverse/hub_workstation_cache:2.2.0
```

Once the container is running, the Hub settings UI is available at `http://localhost:14090/index.html`.

The Isaac Sim container is pre-configured to discover Hub at runtime via the following environment variables baked into the image:

| Variable | Value | Purpose |
| --- | --- | --- |
| `HUB__CACHE__PATH` | `/var/cache/hub` | Tells the local Hub executable where to find the cache |
| `HUB__ARGS__DETECT_ONLY` | `true` | Prevents the client from starting its own Hub instance |
| `OMNICLIENT_HUB_EXE` | `/usr/local/bin/hub` | Path to the Hub executable used for client coordination |

The `~/.cache/ov/hub:/var/cache/hub` volume mount in the Isaac Sim `docker run` examples maps the same host directory into both containers so they share the cache. `--network=host` is required so the Hub client inside Isaac Sim can reach the Hub service on `localhost`.

**Note**

Running Isaac Sim without a Hub service is supported. Because the container sets `HUB__ARGS__DETECT_ONLY=true`, the Hub client looks for a Hub service during startup, and when none is listening it logs dozens of warnings over roughly ten seconds:

```text
[Warning] [carb.omniclient.plugin] OmniHub: Hub encountered error. Trying to reconnect to Hub.
retry_reason="Hub failed to launch: ..."
```

The retries then stop and Isaac Sim continues without caching. These warnings are expected in that configuration and do not indicate a failed startup. Start the Hub container shown above to remove them.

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
mkdir -p ~/docker/isaac-sim/{cache/main,cache/computecache,cache/kit,config,data,logs,pkg}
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
ISAAC_SIM_IMAGE=nvcr.io/nvidia/isaac-sim:6.2.0 docker compose -p isim -f tools/docker/docker-compose.yml up --build -d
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
docker pull nvcr.io/nvidia/isaac-sim:6.2.0
```

4. Create the cached volume mounts on host. Each directory maps to a container volume mount in the `docker run` command below:

```bash
mkdir -p ~/docker/isaac-sim/cache/main
mkdir -p ~/docker/isaac-sim/cache/computecache
mkdir -p ~/docker/isaac-sim/cache/kit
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
    -v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw \
    -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
    -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
    -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
    -v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
    -v ~/.cache/ov/hub:/var/cache/hub:rw \
    -u 1234:1234 \
    nvcr.io/nvidia/isaac-sim:6.2.0
```

6. Check if your system is compatible with Isaac Sim:

```bash
./isaac-sim.compatibility_check.sh
```

7. Start Isaac Sim with GUI:

```bash
./runapp.sh
```

8. Proceed to [Isaac Sim Basics](Quick_Tutorials.md) to begin your first tutorial.

**Warning**

- Running Isaac Sim with GUI in the container is generally not recommended.
- The application experience may not be as expected. For a full GUI app experience please run Isaac Sim with the [Workstation Installation](Installation.md).
- GUI mode requires a **real local display**. It does not work over a remote or virtual display (for example, NoMachine, VNC, or DCV) or on a headless server with no connected monitor: the renderer cannot create a Vulkan swapchain and aborts with `Failed to initialize graphics environment` (`vkCreateSwapchainKHR` returns `VkResult: UNKNOWN_ERROR`).
- To run Isaac Sim on a remote or headless host, use [headless mode with livestreaming](Installation.md) instead.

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
$ mkdir -p ~/docker/isaac-sim/{cache/main,cache/computecache,cache/kit,config,data,logs,pkg}
$ sudo chown -R 1234:1234 ~/docker
$ ISAACSIM_HOST=$PUBLIC_IP ISAAC_SIM_IMAGE=nvcr.io/nvidia/isaac-sim:6.2.0 \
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

2. Proceed to [Isaac Sim Basics](Quick_Tutorials.md) to begin the first Basic Tutorial.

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
$ docker pull nvcr.io/nvidia/isaac-sim:6.2.0
```

4. Create the cached volume mounts on host:

```console
$ mkdir -p ~/docker/isaac-sim/cache/main/ov
$ mkdir -p ~/docker/isaac-sim/cache/main/warp
$ mkdir -p ~/docker/isaac-sim/cache/computecache
$ mkdir -p ~/docker/isaac-sim/cache/kit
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
    -v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw \
    -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
    -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
    -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
    -v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
    -u 1234:1234 \
    nvcr.io/nvidia/isaac-sim:6.2.0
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
$ ISAACSIM_HOST=$PUBLIC_IP ISAAC_SIM_IMAGE=nvcr.io/nvidia/isaac-sim:6.2.0 \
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

For Newton physics with WebRTC streaming in an installed package, launch `./isaac-sim.newton.streaming.sh` on Linux or `isaac-sim.newton.streaming.bat` on Windows. The combined launcher starts headlessly with Newton selected instead of PhysX.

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

For the Newton streaming launcher, wait for this message instead:

```console
Isaac Sim Streaming (Newton Physics) App is loaded.
```

The earlier `Started primary stream server on signal port 49100 and stream port 47998` message indicates that the streaming server is listening, but the application may still be loading.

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
mkdir -p ~/docker/isaac-sim/{cache/main,cache/computecache,cache/kit,config,data,logs,pkg}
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
ISAAC_SIM_IMAGE=nvcr.io/nvidia/isaac-sim:6.2.0 docker compose -p isim -f tools/docker/docker-compose.yml up --build -d
```

**Custom streaming ports**

You can change the WebRTC signaling and media ports independently of the web viewer’s HTTP port. After completing the Docker Compose setup above, run the following from the repository root:

```bash
ISAACSIM_HOST=192.168.1.100 \
ISAACSIM_SIGNAL_PORT=49200 \
ISAACSIM_STREAM_PORT=48100 \
WEB_VIEWER_PORT=8211 \
  docker compose -p isim -f tools/docker/docker-compose.yml up --build -d
```

Replace `192.168.1.100` with the server IP address reachable from your client. Open `http://192.168.1.100:8211` in your browser. Keep `--build` when changing these settings because the web viewer embeds its connection settings at build time.

Allow the selected ports through the server firewall and any cloud security group, restricted to your client IP:

| Setting | Example port | Purpose |
| --- | --- | --- |
| `ISAACSIM_SIGNAL_PORT` | TCP `49200` | WebRTC signaling |
| `ISAACSIM_STREAM_PORT` | UDP `48100` | WebRTC media |
| `WEB_VIEWER_PORT` | TCP `8211` | Browser page |

For a direct Isaac Sim launch, the equivalent server settings are `--/exts/omni.kit.livestream.app/primaryStream/signalPort=49200` and `--/exts/omni.kit.livestream.app/primaryStream/streamPort=48100`. Configure your streaming client to use the same ports; changing only the server is not sufficient. The Compose example configures both sides for you.

**Note**

`--/exts/omni.services.transport.server.http/port` changes the HTTP port of a Kit-hosted service, when enabled. It does not change the WebRTC signaling or media ports, or the separate Docker Compose web viewer. Use `WEB_VIEWER_PORT` for the Compose viewer.

For multiple instances on one host, choose unused ports for each instance and separate Compose project names and data directories. See the multi-instance example in the [Docker multi-instance example](https://github.com/isaac-sim/IsaacSim/blob/main/tools/docker/README.md#multiple-instances-with-dedicated-gpus).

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

**Warning**

Install Isaac Sim in a dedicated Python environment. The pip packages declare a tested dependency set and pin some packages, including Newton, Warp, and MuJoCo, to specific versions. Installing them in an existing environment can upgrade, downgrade, or replace installed distributions, including editable source installations. Use a separate environment when you develop Newton or another dependency from source.

**Tip**

Using ROS 2 on Windows? You can install these packages in the Pixi-managed ROS 2 environment instead of creating a separate virtual environment.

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

   **Note**

   Conda setup may require `libstdc++` with `CXXABI_1.3.15` (check it with the command `strings /usr/lib/x86_64-linux-gnu/libstdc++.so.6 | grep CXXABI`). If it is missing, either install GCC 13 (`apt-get install gcc-13`) or run `conda install -c conda-forge "libstdcxx-ng>=13"` in the active environment.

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
   pip install isaacsim[all,extscache]==6.2.0.0 --extra-index-url https://pypi.nvidia.com
   ```

   **Isaac Sim Bundle**

   ```text
   pip install isaacsim[BUNDLE]==6.2.0.0 --extra-index-url https://pypi.nvidia.com
   ```

   | Bundle | Description |
   | --- | --- |
   | `all` | Install all the main Python packages |
   | `extscache` | Install the packages that cache the Omniverse extension dependencies |
   | `compatibility-check` | Install the packages to run the Isaac Sim Compatibility Checker extension |
   | `ros2` | Install all the packages that enable ROS 2 system integration |

   **Specific Isaac Sim Package**

   ```text
   pip install isaacsim-PACKAGE_SUBNAME==6.2.0.0 --extra-index-url https://pypi.nvidia.com
   ```

   **Notebook (for example: Jupyter, Colab)**

   **Full Isaac Sim**

   ```text
   !pip install isaacsim[all,extscache]==6.2.0.0 --extra-index-url https://pypi.nvidia.com
   ```

   **Isaac Sim Bundle**

   ```text
   !pip install isaacsim[BUNDLE]==6.2.0.0 --extra-index-url https://pypi.nvidia.com
   ```

   | Bundle | Description |
   | --- | --- |
   | `all` | Install all the main Python packages |
   | `extscache` | Install the packages that cache the Omniverse extension dependencies |
   | `compatibility-check` | Install the packages to run the Isaac Sim Compatibility Checker extension |
   | `ros2` | Install all the packages that enable ROS 2 system integration |

   **Specific Isaac Sim Package**

   ```text
   !pip install isaacsim-PACKAGE_SUBNAME==6.2.0.0 --extra-index-url https://pypi.nvidia.com
   ```

   The installation path can be queried with the command `pip show isaacsim`.

## Running Isaac Sim

**Note**

You must agree and accept the [Omniverse License Agreement](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/licenses.html) (EULA) to use Isaac Sim. The EULA can be accepted in two ways, through system environment variables or by responding to a prompt:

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

**Note**

Linux pip installations do not run the `python.sh` or `isaac-sim.sh` launchers used by binary installations. When no ROS 2 environment is sourced, the ROS 2 Bridge extension configures the bundled ROS 2 libraries automatically. If the ROS 2 Bridge prints environment setup warnings and your workflow does not use ROS 2, you can ignore them. If you want to use a system ROS 2 installation, custom message packages, or a custom RMW implementation, source that environment in the same terminal before launching Isaac Sim.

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

<!-- page: installation/install_ros | ROS 2 installation -->

# ROS 2 installation

Install [Isaac Sim 6.2.0](https://developer.nvidia.com/isaac-sim) using [Workstation Setup](Installation.md), then select your configuration. Ubuntu 24.04 with Jazzy is recommended. The simulator includes ROS libraries for the default interfaces. External nodes need their own ROS environment; custom interfaces also need a build compatible with the simulator’s Python 3.12 runtime.

### ROS 2 Setup

Platform:

Ubuntu Version:

Ros Distro:

Package Type:

Install Method:

Default ROS Interfaces use the bundled message types. **Custom ROS Interfaces** require generated Python modules built for the simulator’s Python 3.12 runtime; keep native Python 3.10 ROS in a separate external-node terminal.

**Warning**

Humble on Ubuntu 24.04 is not supported. Select Jazzy, or use Humble on Ubuntu 22.04.

**Note**

This page documents the native Windows Pixi procedure for Jazzy. Release notes and newer workspace configurations include additional Humble/Pixi support, but the Humble Windows procedure is not verified here. Select Jazzy for this walkthrough, or WSL2 (deprecated) for the documented Humble path. See the [workspace configurations](https://github.com/isaac-sim/IsaacSim-ros_workspaces).

# Install ROS 2

Follow the [ROS 2 Jazzy Debian installation](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html). In each **external-node terminal**, source ROS:

```bash
source /opt/ros/jazzy/setup.bash
```

Follow the [ROS 2 Humble Debian installation](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html). In each **external-node terminal**, source ROS:

```bash
source /opt/ros/humble/setup.bash
```

For external nodes, use [Build external Jazzy nodes in Docker](Installation.md) or an advanced [Jazzy source build](https://docs.ros.org/en/jazzy/Installation/Alternatives/Ubuntu-Development-Setup.html). Jazzy Debian packages are unavailable on Ubuntu 22.04. Only if you choose the native source-build alternative, source its completed installation in the external-node terminal:

```bash
source ~/ros2_jazzy/install/setup.bash
```

Pixi supplies native ROS 2 Jazzy and build dependencies. Install Windows 11 x64, [Git](https://git-scm.com/download/win), [Pixi 0.68.0 or later](https://pixi.sh/latest/installation/) (`winget install prefix-dev.pixi`), and [MSVC Build Tools 2022](https://visualstudio.microsoft.com/vs/older-downloads/) with **Desktop development with C++**. No separate system ROS or WSL is needed.

1. In **PowerShell as Administrator**, install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) with Ubuntu 22.04. Skip installation if this WSL2 distribution already exists:

   ```powershell
   wsl --install -d Ubuntu-22.04
   ```

2. Restart Windows if prompted, then open the Ubuntu 22.04 app and complete its first-time user setup. For virtualization errors, follow the [Windows virtualization instructions](https://support.microsoft.com/en-us/windows/enable-virtualization-on-windows-11-pcs-c5578302-6e43-4b4b-a449-8ced115f58e1).

3. Check the distribution version in PowerShell:

   ```powershell
   wsl --list --verbose
   ```

   If Ubuntu-22.04 shows version 1, convert it before continuing:

   ```powershell
   wsl --set-version Ubuntu-22.04 2
   ```

   For future distributions, `wsl --set-default-version 2` selects WSL2 by default.

4. Inside WSL, install [ROS 2 Humble](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html).

In each **WSL external-node terminal**, source ROS:

```bash
source /opt/ros/humble/setup.bash
```

The simulator runs on Windows. This WSL workflow is deprecated; custom interfaces are not supported.

1. In **PowerShell as Administrator**, install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) with Ubuntu 24.04. Skip installation if this WSL2 distribution already exists:

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

2. Restart Windows if prompted, then open the Ubuntu 24.04 app and complete its first-time user setup. For virtualization errors, follow the [Windows virtualization instructions](https://support.microsoft.com/en-us/windows/enable-virtualization-on-windows-11-pcs-c5578302-6e43-4b4b-a449-8ced115f58e1).

3. Check the distribution version in PowerShell:

   ```powershell
   wsl --list --verbose
   ```

   If Ubuntu-24.04 shows version 1, convert it before continuing:

   ```powershell
   wsl --set-version Ubuntu-24.04 2
   ```

   For future distributions, `wsl --set-default-version 2` selects WSL2 by default.

4. Inside WSL, install [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html).

In each **WSL external-node terminal**, source ROS:

```bash
source /opt/ros/jazzy/setup.bash
```

The simulator runs on Windows. This WSL workflow is deprecated; custom interfaces are not supported.

# Build the ROS workspace

The clone commands select the workspace release for Isaac Sim 6.2.0. If you already have a clone, follow [Reuse an existing workspace clone](Installation.md) before building.

Check [Cross-product compatibility](Installation.md) for the matching workspace release. Do not replace the release tag with the default branch and assume compatibility.

Build this workspace only for tutorials or packages you need. In the sourced external-node terminal:

1. **Install the build tools.**

   ```bash
   sudo apt install python3-rosdep python3-colcon-common-extensions build-essential
   ```

2. **Prepare rosdep.** Run this initialization only if rosdep has not already been initialized:

   ```bash
   sudo rosdep init
   ```

   Update the dependency database, including when initialization was already done:

   ```bash
   rosdep update
   ```

3. **Get the workspace.** For a new clone:

   ```
   git clone --branch IsaacSim-6.2.0 --recurse-submodules https://github.com/isaac-sim/IsaacSim-ros_workspaces.git ~/IsaacSim-ros_workspaces
   ```

   If you already have the repository, follow [Reuse an existing workspace clone](Installation.md) instead of cloning again.

4. **Install package dependencies.** Enter the workspace for the ROS distro sourced above:

   ```bash
   cd ~/IsaacSim-ros_workspaces/${ROS_DISTRO}_ws
   ```

   For custom interfaces, add your packages to `src` before installing dependencies and building.

   ```bash
   rosdep install --from-paths src --ignore-src --rosdistro "$ROS_DISTRO" -y
   ```

5. **Build the workspace.**

   ```bash
   colcon build
   ```

6. **Activate the built packages** in this external-node terminal:

   ```bash
   source install/local_setup.bash
   ```

   In each new terminal, source ROS first, then `~/IsaacSim-ros_workspaces/<distro>_ws/install/local_setup.bash`. For source-built ROS, use its `install/setup.bash` for the first step.

Build this workspace only for tutorials or packages you need. In the sourced external-node terminal:

1. **Install the build tools.**

   ```bash
   sudo apt install python3-rosdep python3-colcon-common-extensions build-essential
   ```

2. **Prepare rosdep.** Run this initialization only if rosdep has not already been initialized:

   ```bash
   sudo rosdep init
   ```

   Update the dependency database, including when initialization was already done:

   ```bash
   rosdep update
   ```

3. **Get the workspace.** For a new clone:

   ```
   git clone --branch IsaacSim-6.2.0 --recurse-submodules https://github.com/isaac-sim/IsaacSim-ros_workspaces.git ~/IsaacSim-ros_workspaces
   ```

   If you already have the repository, follow [Reuse an existing workspace clone](Installation.md) instead of cloning again.

4. **Install package dependencies.** Enter the workspace for the ROS distro sourced above:

   ```bash
   cd ~/IsaacSim-ros_workspaces/${ROS_DISTRO}_ws
   ```

   For custom interfaces, add your packages to `src` before installing dependencies and building.

   ```bash
   rosdep install --from-paths src --ignore-src --rosdistro "$ROS_DISTRO" -y
   ```

5. **Build the workspace.**

   ```bash
   colcon build
   ```

6. **Activate the built packages** in this external-node terminal:

   ```bash
   source install/local_setup.bash
   ```

   In each new terminal, source ROS first, then `~/IsaacSim-ros_workspaces/<distro>_ws/install/local_setup.bash`. For source-built ROS, use its `install/setup.bash` for the first step.

Build this workspace only for tutorials or packages you need. In the sourced external-node terminal inside WSL:

1. **Install the build tools.**

   ```bash
   sudo apt install python3-rosdep python3-colcon-common-extensions build-essential
   ```

2. **Prepare rosdep.** Run this initialization only if rosdep has not already been initialized:

   ```bash
   sudo rosdep init
   ```

   Update the dependency database, including when initialization was already done:

   ```bash
   rosdep update
   ```

3. **Get the workspace.** For a new clone:

   ```
   git clone --branch IsaacSim-6.2.0 --recurse-submodules https://github.com/isaac-sim/IsaacSim-ros_workspaces.git ~/IsaacSim-ros_workspaces
   ```

   If you already have the repository, follow [Reuse an existing workspace clone](Installation.md) instead of cloning again.

4. **Install package dependencies.** Enter the workspace for the ROS distro sourced above:

   ```bash
   cd ~/IsaacSim-ros_workspaces/${ROS_DISTRO}_ws
   ```

   Install the dependencies for the packages in `src`.

   ```bash
   rosdep install --from-paths src --ignore-src --rosdistro "$ROS_DISTRO" -y
   ```

5. **Build the workspace.**

   ```bash
   colcon build
   ```

6. **Activate the built packages** in this external-node terminal:

   ```bash
   source install/local_setup.bash
   ```

   In each new terminal, source ROS first, then `~/IsaacSim-ros_workspaces/<distro>_ws/install/local_setup.bash`. For source-built ROS, use its `install/setup.bash` for the first step.

The native Jazzy workspace uses Python 3.12 and can also be sourced in the simulator terminal.

**Alternative: build external packages with source-built Jazzy**

Complete the linked native Jazzy source installation first. This uses native Python 3.10 for external nodes, separately from the simulator’s Python 3.12 build.

Build this workspace only for tutorials or packages you need. In the sourced external-node terminal:

1. **Install the build tools.**

   ```bash
   sudo apt install python3-rosdep python3-colcon-common-extensions build-essential
   ```

2. **Prepare rosdep.** Run this initialization only if rosdep has not already been initialized:

   ```bash
   sudo rosdep init
   ```

   Update the dependency database, including when initialization was already done:

   ```bash
   rosdep update
   ```

3. **Get the workspace.** For a new clone:

   ```
   git clone --branch IsaacSim-6.2.0 --recurse-submodules https://github.com/isaac-sim/IsaacSim-ros_workspaces.git ~/IsaacSim-ros_workspaces
   ```

   If you already have the repository, follow [Reuse an existing workspace clone](Installation.md) instead of cloning again.

4. **Install package dependencies.** Enter the workspace for the ROS distro sourced above:

   ```bash
   cd ~/IsaacSim-ros_workspaces/${ROS_DISTRO}_ws
   ```

   For custom interfaces, add your packages to `src` before installing dependencies and building.

   ```bash
   rosdep install --from-paths src --ignore-src --rosdistro "$ROS_DISTRO" -y
   ```

5. **Build the workspace.**

   ```bash
   colcon build
   ```

6. **Activate the built packages** in this external-node terminal:

   ```bash
   source install/local_setup.bash
   ```

   In each new terminal, source ROS first, then `~/IsaacSim-ros_workspaces/<distro>_ws/install/local_setup.bash`. For source-built ROS, use its `install/setup.bash` for the first step.

After this native build, skip the Docker procedure below. For default interfaces, continue to [Launch the simulator](Installation.md); for custom interfaces, also complete [Build simulator interfaces with Python 3.12 (x86_64)](Installation.md) for the simulator.

Build external Jazzy nodes in Docker

Use this container for external Jazzy nodes on Ubuntu 22.04 unless you chose the native source-build alternative above. Skip this external-node build if you only need the custom Python 3.12 simulator interfaces below.

Install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) and configure [Docker access for your account](https://docs.docker.com/engine/install/linux-postinstall/). Clone on the host if needed:

```
git clone --branch IsaacSim-6.2.0 --recurse-submodules https://github.com/isaac-sim/IsaacSim-ros_workspaces.git ~/IsaacSim-ros_workspaces
```

For an existing clone, follow [Reuse an existing workspace clone](Installation.md) **on the host** before mounting it. First configure [Configure Fast DDS over UDP](Installation.md), then configure the host simulator for the same distro, domain, and transport. This container runs external nodes, not the simulator or custom-interface build. The WSL Docker workflow is not supported by this guide.

```bash
ros_distro=humble
ros_image=osrf/ros:humble-desktop
```

```bash
ros_distro=jazzy
ros_image=osrf/ros:jazzy-desktop
```

For aarch64 (DGX Spark), use `ros_image=arm64v8/ros:jazzy` instead.

**Optional GUI applications in the container**

This requires a working host X11/XWayland display and socket.

1. **Before starting the container:** run `xhost +si:localuser:root` on the host. Add `-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix:rw` before the image name in the `docker run` command below.
2. **Inside the container:** install `ros-${ROS_DISTRO}-rviz2` if needed, source ROS, and run `rviz2`.
3. **After closing GUI apps:** revoke display access on the host with `xhost -si:localuser:root`.

Start the container from the host terminal. The mounts share your workspace and UDP profile with the container:

```bash
docker run -it --net=host --name ros_ws_docker \
  -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/fastdds.xml \
  -v "$HOME/.ros/fastdds.xml:/fastdds.xml:ro" \
  -v "$HOME/IsaacSim-ros_workspaces/${ros_distro}_ws:/${ros_distro}_ws" \
  "$ros_image" /bin/bash
```

In the **container shell**:

1. **Activate ROS and enter the mounted workspace.** Add any custom packages to its `src` directory before installing dependencies:

   ```bash
   source /opt/ros/$ROS_DISTRO/setup.bash
   cd /${ROS_DISTRO}_ws
   ```

2. **Install the build tools.**

   ```bash
   apt-get update
   apt-get install -y python3-rosdep python3-colcon-common-extensions build-essential
   ```

3. **Prepare rosdep.** If it has not already been initialized in this container, run:

   ```bash
   rosdep init
   ```

   Refresh the dependency database:

   ```bash
   rosdep update
   ```

4. **Install workspace dependencies.**

   ```bash
   rosdep install --from-paths src --ignore-src --rosdistro "$ROS_DISTRO" -y
   ```

5. **Build the workspace.**

   ```bash
   colcon build
   ```

6. **Activate the built packages** in this container shell:

   ```bash
   source install/local_setup.bash
   ```

Open additional shells with `docker exec -it ros_ws_docker /bin/bash`, then source both `/opt/ros/$ROS_DISTRO/setup.bash` and `/${ROS_DISTRO}_ws/install/local_setup.bash`. Verify with `ros2 topic echo /clock` while the simulator publishes.

See [Reuse or save a ROS container](Installation.md) to reopen or save this container.

Build simulator interfaces with Python 3.12 (x86_64)

With [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) installed and usable by your account, clone the workspace recursively if needed and place custom packages under `humble_ws/src`. From the repository root:

```bash
cd ~/IsaacSim-ros_workspaces
./build_ros.sh -d humble -v 22.04
```

This produces both a Python 3.12 ROS installation and the custom workspace for the simulator. External nodes keep their separate native/container build.

Build simulator interfaces with Python 3.12 (x86_64)

With [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) installed and usable by your account, clone the workspace recursively if needed and place custom packages under `jazzy_ws/src`. From the repository root:

```bash
cd ~/IsaacSim-ros_workspaces
./build_ros.sh -d jazzy -v 22.04
```

This produces both a Python 3.12 ROS installation and the custom workspace for the simulator. External nodes keep their separate native/container build.

In **Command Prompt**, clone to a short path to avoid Windows path-length failures:

```
git clone --branch IsaacSim-6.2.0 --recurse-submodules https://github.com/isaac-sim/IsaacSim-ros_workspaces.git C:\IsaacSim-ros_workspaces
cd /d C:\IsaacSim-ros_workspaces\jazzy_ws
```

In `pixi.toml`, set `isaac_sim_package_path` under `[target.win.activation]` to your Isaac Sim binary installation or source build (default `C:\isaacsim`), then **install the environment**:

```winbatch
pixi install
```

Add custom packages to `jazzy_ws/src` before building. If they introduce dependencies, update the manifest using the maintenance steps below, then run `pixi install` again.

Build the workspace with the configured `colcon build --merge-install` task:

```winbatch
pixi run build
```

Subsequent `pixi run` or `pixi shell` commands activate ROS and the built workspace automatically.

**Optional: install Isaac Sim Python packages in Pixi**

From `jazzy_ws`, install into Pixi’s Python environment:

```
pixi run python -m pip install "isaacsim[all,extscache,ros2]==6.2.0.0" --extra-index-url https://pypi.nvidia.com
```

This is not recorded in `pixi.toml` or `pixi.lock`; repeat it if you recreate the environment. The `sim` task still launches the local installation configured above. See [Install Isaac Sim using PIP](Installation.md) for Python-package usage.

**Pixi maintenance and troubleshooting**

- **Build fails:** run `pixi install` and resolve any errors, then run `pixi run clean` followed by `pixi run build`.
- **Add package.xml dependencies:** run `pixi ros init --distro jazzy`. Review the regenerated manifest to preserve Isaac Sim tasks and activation settings, then run `pixi install` and rebuild.
- **Add packages directly:** use `pixi add <package>` for conda packages or `pixi add --pypi <package>` for PyPI.
- **Unresolved dependencies / # NOT FOUND:** check the names in `package.xml`. Add a channel that supplies the package with `pixi workspace channel add <channel-url>`, or regenerate with `pixi ros init --distro jazzy --channel <channel-url>`. If appropriate, use the PyPI package instead or contribute the missing ROS package to [RoboStack](https://github.com/RoboStack/ros-jazzy).
- **ros2 command not found:** use `pixi run ros2 ...` or enter `pixi shell` before running ROS commands.
- **Active ROS environment detected:** start a clean terminal without manually sourced ROS or ROS environment overrides. Pixi manages activation itself.
- **Logger symlink warning (WinError 1314):** a log-symlink privilege warning is harmless. Enable Windows **Developer Mode** to allow symlink creation without elevation.

See the [Pixi channel command](https://pixi.prefix.dev/latest/reference/cli/pixi/workspace/channel/add/) for channel configuration.

**Included ROS packages**

See the [Humble packages](https://github.com/isaac-sim/IsaacSim-ros_workspaces/tree/main/humble_ws/src) and [Jazzy packages](https://github.com/isaac-sim/IsaacSim-ros_workspaces/tree/main/jazzy_ws/src). The sample packages include:

- `carter_navigation` and `iw_hub_navigation`: robot navigation launch files and parameters.
- `cmdvel_to_ackermann`: Twist-to-Ackermann command conversion.
- `custom_message`: sample custom message interface.
- `h1_fullbody_controller`: H1 full-body controller launch files, parameters, and scripts.
- `isaac_compressed_image_decoder`: H.264/HEVC compressed image decoding to ROS images.
- `isaac_moveit`: MoveIt integration launch files and parameters.
- `isaac_ros_navigation_goal`: random or user-defined navigation goals.
- `isaac_ros2_messages`: services for poses, prims, and attributes.
- `isaacsim_bringup`: launch Isaac Sim as a ROS 2 node.
- `isaac_tutorials`: tutorial launch files, RViz configurations, and scripts.

The workspace dependency steps above install [vision_msgs_package](https://github.com/ros-perception/vision_msgs/tree/ros2) for bounding boxes and [ackermann_msgs_package](https://github.com/ros-drivers/ackermann_msgs/tree/ros2) for Ackermann steering through rosdep or Pixi. No separate package installation is needed when using the tutorial workspace.

# Launch the simulator

Open a **separate, clean simulator terminal** with `ROS_DISTRO` unset. For remote/container nodes, configure [Configure Fast DDS over UDP](Installation.md) first. Do not source an incompatible Python 3.10 environment into this terminal. If you built custom packages, activate the compatible Python 3.12 workspace first:

```bash
source /opt/ros/jazzy/setup.bash
source ~/IsaacSim-ros_workspaces/jazzy_ws/install/local_setup.bash
```

Launch Isaac Sim in this terminal; adjust `~/isaacsim` if installed elsewhere. Without a sourced ROS environment, the launcher selects the bundled libraries; otherwise it preserves your environment:

```bash
~/isaacsim/isaac-sim.sh
```

Open a **separate, clean simulator terminal** with `ROS_DISTRO` unset. Do not source an incompatible Python 3.10 environment into this terminal. For remote/container nodes, configure [Configure Fast DDS over UDP](Installation.md) first. Adjust the installation path if needed:

```bash
~/isaacsim/isaac-sim.sh
```

The launcher selects bundled Humble, Fast DDS, and the ROS bridge.

Ubuntu 22.04 defaults to Humble. In a **fresh simulator terminal**, select both the Jazzy distro and bundled library path before launch. Set the library path once per terminal; setting only `ROS_DISTRO` prevents automatic bundled-library setup. For Docker nodes, configure [Configure Fast DDS over UDP](Installation.md) before launching.

Configure the simulator environment:

```bash
export isaac_sim_package_path="$HOME/isaacsim"
export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH="$isaac_sim_package_path/exts/isaacsim.ros2.core/jazzy/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Launch Isaac Sim in the same terminal:

```bash
"$isaac_sim_package_path/isaac-sim.sh"
```

Configure [Configure Fast DDS over UDP](Installation.md) first for remote/container nodes. Use a **clean simulator terminal**. Do not add bundled-library overrides or source Ubuntu 24.04 container binaries on the Ubuntu 22.04 host.

1. **Activate the Python 3.12 build.** Source ROS first, then the custom workspace:

   ```bash
   cd ~/IsaacSim-ros_workspaces
   source build_ws/humble/humble_ws/install/local_setup.bash
   source build_ws/humble/isaac_sim_ros_ws/install/local_setup.bash
   ```

2. **Launch Isaac Sim** in the same terminal:

   ```bash
   ~/isaacsim/isaac-sim.sh
   ```

Configure [Configure Fast DDS over UDP](Installation.md) first for remote/container nodes. Use a **clean simulator terminal**. Do not add bundled-library overrides or source Ubuntu 24.04 container binaries on the Ubuntu 22.04 host.

1. **Activate the Python 3.12 build.** Source ROS first, then the custom workspace:

   ```bash
   cd ~/IsaacSim-ros_workspaces
   source build_ws/jazzy/jazzy_ws/install/local_setup.bash
   source build_ws/jazzy/isaac_sim_ros_ws/install/local_setup.bash
   ```

2. **Launch Isaac Sim** in the same terminal:

   ```bash
   ~/isaacsim/isaac-sim.sh
   ```

Open three **Command Prompt** terminals in `C:\IsaacSim-ros_workspaces\jazzy_ws`. Terminal 1 — start the Zenoh router. Leave it running:

```winbatch
pixi run zenoh
```

Terminal 2 — launch Isaac Sim. The `sim` task enables the bridge in your configured local installation. Leave it running:

```winbatch
pixi run sim
```

Terminal 3 — run external nodes. Use `pixi run ros2` commands for the verification below.

For Windows and WSL on the same machine, use WSL’s default [NAT networking](https://learn.microsoft.com/en-us/windows/wsl/networking) with explicit DDS peers. TCP port forwarding does not carry DDS UDP.

1. In WSL, find the Windows host address (the default gateway) and WSL’s IPv4 address on `eth0` (omit the `/prefix` suffix):

   ```bash
   ip -4 route show default
   ip -4 -brief address show eth0
   ```

2. Configure [Configure Fast DDS over UDP](Installation.md) in WSL. Replace the two address placeholders in the WSL profile below, then copy it to `C:\ros\fastdds.xml` on Windows, creating the directory if needed. Recheck the addresses after restarting WSL and update **both copies** if they change.

3. In **Administrator PowerShell**, allow inbound UDP for the simulator. Adjust the executable path; for standalone Python, use `kit\python\kit.exe`. Resolve any existing firewall **Block** rule for that executable first; block rules override allow rules.

   ```powershell
   New-NetFirewallRule -DisplayName "Isaac Sim ROS UDP" -Direction Inbound -Action Allow -Protocol UDP -Program "C:\isaacsim\kit\kit.exe"
   ```

   On Windows 11, also allow DDS through the WSL Hyper-V firewall for `ROS_DOMAIN_ID=0`:

   ```powershell
   New-NetFirewallHyperVRule -Name "IsaacSim-WSL-DDS" -DisplayName "Isaac Sim WSL DDS" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol UDP -LocalPorts 7400-7649
   ```

   This range covers the first 120 DDS participants. For another domain ID, add `250 * ROS_DOMAIN_ID` to both port limits.

Use a fresh **Windows Command Prompt or PowerShell** terminal. Adjust the installation path below and set PATH once per terminal. These settings override the Windows Jazzy/Zenoh default.

**Command Prompt**

Configure the Windows bridge environment:

```winbatch
set "isaac_sim_package_path=C:\isaacsim"
set "ROS_DISTRO=humble"
set "RMW_IMPLEMENTATION=rmw_fastrtps_cpp"
set "ROS_DOMAIN_ID=0"
set "FASTRTPS_DEFAULT_PROFILES_FILE=C:\ros\fastdds.xml"
set "PATH=%isaac_sim_package_path%\exts\isaacsim.ros2.core\%ROS_DISTRO%\lib;%PATH%"
```

Launch Isaac Sim in the same terminal:

```winbatch
"%isaac_sim_package_path%\isaac-sim.bat" --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
```

**PowerShell**

Configure the Windows bridge environment:

```powershell
$env:isaac_sim_package_path = "C:\isaacsim"
$env:ROS_DISTRO = "humble"
$env:RMW_IMPLEMENTATION = "rmw_fastrtps_cpp"
$env:ROS_DOMAIN_ID = "0"
$env:FASTRTPS_DEFAULT_PROFILES_FILE = "C:\ros\fastdds.xml"
$env:PATH = "$env:isaac_sim_package_path\exts\isaacsim.ros2.core\$env:ROS_DISTRO\lib;$env:PATH"
```

Launch Isaac Sim in the same terminal:

```powershell
& "$env:isaac_sim_package_path\isaac-sim.bat" --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
```

**Command Prompt**

Configure the Windows bridge environment:

```winbatch
set "isaac_sim_package_path=C:\isaacsim"
set "ROS_DISTRO=jazzy"
set "RMW_IMPLEMENTATION=rmw_fastrtps_cpp"
set "ROS_DOMAIN_ID=0"
set "FASTRTPS_DEFAULT_PROFILES_FILE=C:\ros\fastdds.xml"
set "PATH=%isaac_sim_package_path%\exts\isaacsim.ros2.core\%ROS_DISTRO%\lib;%PATH%"
```

Launch Isaac Sim in the same terminal:

```winbatch
"%isaac_sim_package_path%\isaac-sim.bat" --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
```

**PowerShell**

Configure the Windows bridge environment:

```powershell
$env:isaac_sim_package_path = "C:\isaacsim"
$env:ROS_DISTRO = "jazzy"
$env:RMW_IMPLEMENTATION = "rmw_fastrtps_cpp"
$env:ROS_DOMAIN_ID = "0"
$env:FASTRTPS_DEFAULT_PROFILES_FILE = "C:\ros\fastdds.xml"
$env:PATH = "$env:isaac_sim_package_path\exts\isaacsim.ros2.core\$env:ROS_DISTRO\lib;$env:PATH"
```

Launch Isaac Sim in the same terminal:

```powershell
& "$env:isaac_sim_package_path\isaac-sim.bat" --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge
```

# Verify the connection

1. In the simulator, choose **Tools > Robotics > ROS 2 OmniGraphs > Clock > OK**.
2. Press **Play**.
3. In the external-node terminal, echo `/clock` using the selected workflow below. Timestamps confirm publication. Use the same middleware and `ROS_DOMAIN_ID` for all participants, including any explicit ROS 2 Context node domain. The examples use domain `0`; choose another domain if needed and set the same value everywhere.

```bash
ros2 topic echo /clock
```

```bash
ros2 topic echo /clock
```

```bash
ros2 topic echo /clock
```

```winbatch
pixi run ros2 topic echo /clock
```

**Example OmniGraph for publishing simulation time on `/clock`.**

See [Isaac Sim OmniGraph Tutorial](Omnigraph.md) for working with ROS 2 OmniGraphs.

# Additional options

**Reuse an existing workspace clone**

Preserve any local work before switching releases. From the repository root, check `git status`. Use a separate clone if you need to keep another release’s build or local changes.

Fetch tags and select the release matching these docs:

```
git fetch --tags
git switch --detach IsaacSim-6.2.0
```

Initialize the selected release’s submodules before building (on the host for Docker):

```bash
git submodule update --init --recursive
```

Rebuild for the selected release; do not reuse incompatible `build`, `install`, and `log` outputs. On Windows/Pixi, run `pixi install`, `pixi run clean`, then `pixi run build` from the selected workspace. For colcon builds, move the old build directories aside or use a fresh clone before rebuilding.

**Standalone Python scripts**

Scripts must enable `isaacsim.ros2.bridge` and update the application before importing generated custom interfaces.

Use the simulator environment configured above and replace the app command with:

```bash
~/isaacsim/python.sh <path/to/standalone/script.py>
```

Use the simulator environment configured above and replace the app command with:

```bash
~/isaacsim/python.sh <path/to/standalone/script.py>
```

Keep the Zenoh router running. Open a **clean terminal outside Pixi** with `ROS_DISTRO` unset. Activate only `local_setup` for custom packages; `setup` would also import Pixi’s underlay. Skip activation if no custom packages are needed. Adjust the workspace and simulator paths if necessary.

**Command Prompt**

Activate custom packages, if needed:

```winbatch
call "C:\IsaacSim-ros_workspaces\jazzy_ws\install\local_setup.bat"
```

Run the script with the bundled launcher:

```winbatch
"C:\isaacsim\python.bat" "<standalone-script.py>"
```

**PowerShell**

Activate custom packages, if needed:

```powershell
. "C:\IsaacSim-ros_workspaces\jazzy_ws\install\local_setup.ps1"
```

Run the script with the bundled launcher:

```powershell
& "C:\isaacsim\python.bat" "<standalone-script.py>"
```

The launcher supplies bundled Jazzy/Zenoh, libraries, and package index when `ROS_DISTRO` is unset; explicit settings are preserved.

In the configured Windows simulator terminal, keep the selected distro, library path, and Fast DDS settings. Replace the app command with:

**Command Prompt**

```winbatch
"%isaac_sim_package_path%\python.bat" "<standalone-script.py>"
```

**PowerShell**

```powershell
& "$env:isaac_sim_package_path\python.bat" "<standalone-script.py>"
```

**Fast DDS networking for remote nodes and containers**

Configure Fast DDS over UDP

Local native ROS nodes on the same Linux host normally need no extra network setup.

Single-host Linux uses Fast DDS shared memory by default. For remote machines, containers, or WSL, allow DDS UDP traffic and create `~/.ros/fastdds.xml` (`mkdir -p ~/.ros`) with:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>UdpTransport</transport_id>
      <type>UDPv4</type>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="udp_transport_profile" is_default_profile="true">
    <rtps>
      <userTransports><transport_id>UdpTransport</transport_id></userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
    </rtps>
  </participant>
</profiles>
```

Before launching nodes, set these in **every communicating Linux terminal**:

```bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$HOME/.ros/fastdds.xml"
export ROS_DOMAIN_ID=0
```

Copy the profile to each machine and use its local path. Windows bridge settings are in [Launch the simulator](Installation.md).

Single-host Linux uses Fast DDS shared memory by default. For remote machines, containers, or WSL, allow DDS UDP traffic and create `~/.ros/fastdds.xml` (`mkdir -p ~/.ros`) with:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>UdpTransport</transport_id>
      <type>UDPv4</type>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="udp_transport_profile" is_default_profile="true">
    <rtps>
      <userTransports><transport_id>UdpTransport</transport_id></userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
    </rtps>
  </participant>
</profiles>
```

Before launching nodes, set these in **every communicating Linux terminal**:

```bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$HOME/.ros/fastdds.xml"
export ROS_DOMAIN_ID=0
```

Copy the profile to each machine and use its local path. Windows bridge settings are in [Launch the simulator](Installation.md).

For Windows and WSL on the same machine, create `~/.ros/fastdds.xml` in WSL (`mkdir -p ~/.ros`). Replace `WINDOWS_HOST_IP` and `WSL_IP` with the NAT addresses from [Launch the simulator](Installation.md):

```xml
<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>UdpTransport</transport_id>
      <type>UDPv4</type>
      <maxInitialPeersRange>120</maxInitialPeersRange>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="udp_transport_profile" is_default_profile="true">
    <rtps>
      <builtin>
        <initialPeersList>
          <locator><udpv4><address>WINDOWS_HOST_IP</address></udpv4></locator>
          <locator><udpv4><address>WSL_IP</address></udpv4></locator>
        </initialPeersList>
      </builtin>
      <userTransports><transport_id>UdpTransport</transport_id></userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
    </rtps>
  </participant>
</profiles>
```

Before launching nodes, set these in **every communicating Linux terminal**:

```bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$HOME/.ros/fastdds.xml"
export ROS_DOMAIN_ID=0
```

Copy the profile to each machine and use its local path. Windows bridge settings are in [Launch the simulator](Installation.md).

**External ROS nodes in Docker**

Follow [Build external Jazzy nodes in Docker](Installation.md) in the workspace build steps above.

Install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) and configure [Docker access for your account](https://docs.docker.com/engine/install/linux-postinstall/). Clone on the host if needed:

```
git clone --branch IsaacSim-6.2.0 --recurse-submodules https://github.com/isaac-sim/IsaacSim-ros_workspaces.git ~/IsaacSim-ros_workspaces
```

For an existing clone, follow [Reuse an existing workspace clone](Installation.md) **on the host** before mounting it. First configure [Configure Fast DDS over UDP](Installation.md), then configure the host simulator for the same distro, domain, and transport. This container runs external nodes, not the simulator or custom-interface build. The WSL Docker workflow is not supported by this guide.

```bash
ros_distro=humble
ros_image=osrf/ros:humble-desktop
```

```bash
ros_distro=jazzy
ros_image=osrf/ros:jazzy-desktop
```

For aarch64 (DGX Spark), use `ros_image=arm64v8/ros:jazzy` instead.

**Optional GUI applications in the container**

This requires a working host X11/XWayland display and socket.

1. **Before starting the container:** run `xhost +si:localuser:root` on the host. Add `-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix:rw` before the image name in the `docker run` command below.
2. **Inside the container:** install `ros-${ROS_DISTRO}-rviz2` if needed, source ROS, and run `rviz2`.
3. **After closing GUI apps:** revoke display access on the host with `xhost -si:localuser:root`.

Start the container from the host terminal. The mounts share your workspace and UDP profile with the container:

```bash
docker run -it --net=host --name ros_ws_docker \
  -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/fastdds.xml \
  -v "$HOME/.ros/fastdds.xml:/fastdds.xml:ro" \
  -v "$HOME/IsaacSim-ros_workspaces/${ros_distro}_ws:/${ros_distro}_ws" \
  "$ros_image" /bin/bash
```

In the **container shell**:

1. **Activate ROS and enter the mounted workspace.** Add any custom packages to its `src` directory before installing dependencies:

   ```bash
   source /opt/ros/$ROS_DISTRO/setup.bash
   cd /${ROS_DISTRO}_ws
   ```

2. **Install the build tools.**

   ```bash
   apt-get update
   apt-get install -y python3-rosdep python3-colcon-common-extensions build-essential
   ```

3. **Prepare rosdep.** If it has not already been initialized in this container, run:

   ```bash
   rosdep init
   ```

   Refresh the dependency database:

   ```bash
   rosdep update
   ```

4. **Install workspace dependencies.**

   ```bash
   rosdep install --from-paths src --ignore-src --rosdistro "$ROS_DISTRO" -y
   ```

5. **Build the workspace.**

   ```bash
   colcon build
   ```

6. **Activate the built packages** in this container shell:

   ```bash
   source install/local_setup.bash
   ```

Open additional shells with `docker exec -it ros_ws_docker /bin/bash`, then source both `/opt/ros/$ROS_DISTRO/setup.bash` and `/${ROS_DISTRO}_ws/install/local_setup.bash`. Verify with `ros2 topic echo /clock` while the simulator publishes.

See [Reuse or save a ROS container](Installation.md) to reopen or save this container.

Install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) and configure [Docker access for your account](https://docs.docker.com/engine/install/linux-postinstall/). Clone on the host if needed:

```
git clone --branch IsaacSim-6.2.0 --recurse-submodules https://github.com/isaac-sim/IsaacSim-ros_workspaces.git ~/IsaacSim-ros_workspaces
```

For an existing clone, follow [Reuse an existing workspace clone](Installation.md) **on the host** before mounting it. First configure [Configure Fast DDS over UDP](Installation.md), then configure the host simulator for the same distro, domain, and transport. This container runs external nodes, not the simulator or custom-interface build. The WSL Docker workflow is not supported by this guide.

```bash
ros_distro=humble
ros_image=osrf/ros:humble-desktop
```

```bash
ros_distro=jazzy
ros_image=osrf/ros:jazzy-desktop
```

For aarch64 (DGX Spark), use `ros_image=arm64v8/ros:jazzy` instead.

**Optional GUI applications in the container**

This requires a working host X11/XWayland display and socket.

1. **Before starting the container:** run `xhost +si:localuser:root` on the host. Add `-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix:rw` before the image name in the `docker run` command below.
2. **Inside the container:** install `ros-${ROS_DISTRO}-rviz2` if needed, source ROS, and run `rviz2`.
3. **After closing GUI apps:** revoke display access on the host with `xhost -si:localuser:root`.

Start the container from the host terminal. The mounts share your workspace and UDP profile with the container:

```bash
docker run -it --net=host --name ros_ws_docker \
  -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  -e FASTRTPS_DEFAULT_PROFILES_FILE=/fastdds.xml \
  -v "$HOME/.ros/fastdds.xml:/fastdds.xml:ro" \
  -v "$HOME/IsaacSim-ros_workspaces/${ros_distro}_ws:/${ros_distro}_ws" \
  "$ros_image" /bin/bash
```

In the **container shell**:

1. **Activate ROS and enter the mounted workspace.** Add any custom packages to its `src` directory before installing dependencies:

   ```bash
   source /opt/ros/$ROS_DISTRO/setup.bash
   cd /${ROS_DISTRO}_ws
   ```

2. **Install the build tools.**

   ```bash
   apt-get update
   apt-get install -y python3-rosdep python3-colcon-common-extensions build-essential
   ```

3. **Prepare rosdep.** If it has not already been initialized in this container, run:

   ```bash
   rosdep init
   ```

   Refresh the dependency database:

   ```bash
   rosdep update
   ```

4. **Install workspace dependencies.**

   ```bash
   rosdep install --from-paths src --ignore-src --rosdistro "$ROS_DISTRO" -y
   ```

5. **Build the workspace.**

   ```bash
   colcon build
   ```

6. **Activate the built packages** in this container shell:

   ```bash
   source install/local_setup.bash
   ```

Open additional shells with `docker exec -it ros_ws_docker /bin/bash`, then source both `/opt/ros/$ROS_DISTRO/setup.bash` and `/${ROS_DISTRO}_ws/install/local_setup.bash`. Verify with `ros2 topic echo /clock` while the simulator publishes.

See [Reuse or save a ROS container](Installation.md) to reopen or save this container.

**Reuse or save a ROS container**

**Resume the existing container.** After exiting its shell, restart it from the host:

```bash
docker start -ai ros_ws_docker
```

If it is already running, open another shell with `docker exec -it ros_ws_docker /bin/bash`. Do not repeat `docker run` with the same name while that container exists.

In every new container shell, source ROS, then the mounted workspace:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
source /${ROS_DISTRO}_ws/install/local_setup.bash
```

**Save installed dependencies as an image (optional).** Exit the container shell so it stops, then run these commands on the host:

```bash
docker commit ros_ws_docker isaac_sim_ros_ws:latest
```

The image excludes bind-mounted files. Keep the host workspace and Fast DDS profile: they are still required when you reuse the image.

To replace the stopped container with one from the saved image, remove it:

```bash
docker rm ros_ws_docker
```

In the host terminal, set the distro and image variables from the selected Docker setup, then override the image:

```bash
ros_image=isaac_sim_ros_ws:latest
```

Repeat the selected [Docker setup](Installation.md)’s `docker run` command with the same workspace/profile mounts and network settings. Source ROS and the workspace in the new shell as above.

**Cyclone DDS**

Bundled Humble/Jazzy libraries include Cyclone DDS. Install it for external ROS using the official [Humble](https://docs.ros.org/en/humble/Installation/RMW-Implementations/DDS-Implementations/Working-with-Eclipse-CycloneDDS.html) or [Jazzy](https://docs.ros.org/en/jazzy/Installation/RMW-Implementations/DDS-Implementations/Working-with-Eclipse-CycloneDDS.html) instructions. Set `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` in all participating terminals and restart nodes.

Bundled Humble/Jazzy libraries include Cyclone DDS. Install it for external ROS using the official [Humble](https://docs.ros.org/en/humble/Installation/RMW-Implementations/DDS-Implementations/Working-with-Eclipse-CycloneDDS.html) or [Jazzy](https://docs.ros.org/en/jazzy/Installation/RMW-Implementations/DDS-Implementations/Working-with-Eclipse-CycloneDDS.html) instructions. Set `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` in all participating terminals and restart nodes.

Cyclone DDS is not supported for Windows WSL. The documented Pixi workflow uses Zenoh.

**Zenoh**

Pixi already configures Zenoh. Use [Launch the simulator](Installation.md) or the [standalone instructions](Installation.md).

Zenoh in Windows WSL is untested; use Fast DDS.

Zenoh with Humble on Ubuntu 22.04 is untested; use Fast DDS or Cyclone DDS.

Linux bundled libraries do not include Zenoh; install or build it. See the [ROS Zenoh reference](https://docs.ros.org/en/jazzy/Installation/RMW-Implementations/Non-DDS-Implementations/Working-with-Zenoh.html).

Install Zenoh for the system ROS installation:

```bash
sudo apt install ros-jazzy-rmw-zenoh-cpp
```

Router terminal: source ROS and start the router. Leave it running:

```bash
source /opt/ros/jazzy/setup.bash
ros2 run rmw_zenoh_cpp rmw_zenohd
```

Simulator terminal: activate ROS and select Zenoh:

```bash
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
```

Launch Isaac Sim in that terminal:

```bash
~/isaacsim/isaac-sim.sh
```

External-node terminals: use the same ROS setup script and RMW setting before starting nodes.

Linux bundled libraries do not include Zenoh; install or build it. See the [ROS Zenoh reference](https://docs.ros.org/en/jazzy/Installation/RMW-Implementations/Non-DDS-Implementations/Working-with-Zenoh.html).

Ubuntu 22.04/Jazzy (untested): add Zenoh to the Python 3.12 build:

```bash
cd ~/IsaacSim-ros_workspaces/jazzy_ws/src
git clone -b jazzy https://github.com/ros2/rmw_zenoh.git
```

Rebuild the Python 3.12 environment on the host:

```bash
cd ~/IsaacSim-ros_workspaces
./build_ros.sh -d jazzy -v 22.04
```

Container setup: install Zenoh in the [Jazzy container](Installation.md):

```bash
apt-get update
apt-get install -y ros-jazzy-rmw-zenoh-cpp
```

Router terminal (container): start the router and leave it running:

```bash
source /opt/ros/jazzy/setup.bash
ros2 run rmw_zenoh_cpp rmw_zenohd
```

Simulator terminal (host): open a clean terminal and activate the Python 3.12 build with Zenoh:

```bash
cd ~/IsaacSim-ros_workspaces
source build_ws/jazzy/jazzy_ws/install/local_setup.bash
source build_ws/jazzy/isaac_sim_ros_ws/install/local_setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
```

Launch Isaac Sim in that host terminal:

```bash
~/isaacsim/isaac-sim.sh
```

Additional container terminals must source ROS and the workspace and override `RMW_IMPLEMENTATION=rmw_zenoh_cpp` before starting nodes.

**Bridge startup and experimental distributions**

Disable bridge startup with `~/isaacsim/isaac-sim.sh --/isaac/startup/ros_bridge_extension=""`. Humble and Jazzy are tested. Other natively installed ROS distributions on Ubuntu 22.04/24.04 are experimental: source a compatible environment before launch; arbitrary distro/Python combinations are not guaranteed.

Disable bridge startup with `~/isaacsim/isaac-sim.sh --/isaac/startup/ros_bridge_extension=""`. Humble and Jazzy are tested. Other natively installed ROS distributions on Ubuntu 22.04/24.04 are experimental: source a compatible environment before launch; arbitrary distro/Python combinations are not guaranteed.

Windows disables automatic bridge startup by default; the Pixi task and WSL commands above enable it explicitly.

For a persistent change, set `isaac.startup.ros_bridge_extension = ""` in `apps/isaacsim.exp.full.kit`.

# Next steps

Continue to [ROS 2 Reference Architecture](ROS_2.md) for the bridge architecture and tutorials.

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
| `isaac-sim.newton.streaming.sh` | Isaac Sim headless Newton app with Isaac Sim WebRTC Streaming Client service |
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
| `isaac-sim.newton.streaming.bat` | Isaac Sim headless Newton app with Isaac Sim WebRTC Streaming Client service |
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

Configure multi-GPU rendering from the command line:

```console
./isaac-sim.sh --/renderer/multiGpu/enabled=true
```

You can also configure the renderer through Carbonite settings in a running application:

```python
import carb.settings

settings = carb.settings.get_settings()

# set different types into different keys
# guideline: each extension puts settings in /ext/[ext name]/ and lists them extension.toml for discoverability
settings.set("/renderer/multiGPU/enabled", True)
```

The following settings control renderer GPU selection:

- `/renderer/multiGpu/enabled=true` enables multiple GPUs for rendering.
- `/renderer/multiGpu/autoEnable=true` enables multi-GPU rendering when multiple GPUs are available.
- `/renderer/multiGpu/maxGpuCount=2` sets the maximum number of GPUs allocated for rendering.
- `/renderer/activeGpu=0` selects one physical GPU using the order reported by `nvidia-smi`.
- `/renderer/multiGpu/activeCudaGpus=0,` selects renderer GPUs using CUDA device order. This order honors `CUDA_VISIBLE_DEVICES`. Keep the trailing comma for a single GPU so Kit parses the value as a list.

For standalone Python workflows, use the `active_cuda_gpus` launch option with `isaacsim.simulation_app.SimulationApp`:

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from isaacsim import SimulationApp

# CUDA index 0 follows CUDA_VISIBLE_DEVICES ordering rather than physical GPU ordering.
simulation_app = SimulationApp({"active_cuda_gpus": [0], "multi_gpu": False})

try:
    simulation_app.update()
finally:
    simulation_app.close()
```

Do not combine `active_cuda_gpus` with `active_gpu`. Use `active_gpu` when you need physical GPU order, and use `active_cuda_gpus` when GPU selection must follow CUDA order. A one-element `active_cuda_gpus` list restricts rendering to one GPU even when multi-GPU rendering is enabled.

**Assets**

Asset service selection, local asset packs, root precedence, and verification are documented in [Accessing assets](Installation.md).

**Docker**

Save Isaac Sim Configs on Local Disk

To keep Isaac Sim configuration and data persistent when running in a container, use the flags below when running the Docker container.

```console
-v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw                    #For cache
-v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw  #For cache
-v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw                  #For cache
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
-v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw \
-v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
-v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
-v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
-v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
-u 1234:1234 \
nvcr.io/nvidia/isaac-sim:6.2.0
```

**Note**

These flags will use the use Home folder to save the Isaac Sim cache, logs, config, and data.

Problem Connecting to Docker Container

To resolve some problems connecting to a Docker container, try using the **–network=host** flag when running the Docker container.

```console
$ sudo docker run --gpus all -e "ACCEPT_EULA=Y" --rm --network=host nvcr.io/nvidia/isaac-sim:6.2.0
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
$ sudo docker run -it --entrypoint bash --gpus all -e "ACCEPT_EULA=Y" --rm --network=host nvcr.io/nvidia/isaac-sim:6.2.0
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
$ docker pull nvcr.io/nvidia/isaac-sim:6.2.0
$ docker run --name isaac-sim --entrypoint bash -it --rm --gpus all --network=host \
    -e "ACCEPT_EULA=Y" -e "PRIVACY_CONSENT=Y" \
    nvcr.io/nvidia/isaac-sim:6.2.0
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
$ sudo docker run --gpus all --rm -e "ACCEPT_EULA=Y" -v ~/docker/isaac-sim/documents:/root/Documents:rw nvcr.io/nvidia/isaac-sim:6.2.0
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
            "default": "omniverse://localhost/NVIDIA/Assets/Isaac/6.2",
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
--/persistent/isaac/asset_root/default="omniverse://<ip_address>/NVIDIA/Assets/Isaac/6.2"
```

4. To set the default Nucleus server when running in Docker, use the flag `-e "OMNI_SERVER=omniverse://<ip_address>/NVIDIA/Assets/Isaac/6.2"`, where `<ip_address>` is the IP address of the Nucleus server.

```console
$ sudo docker run --gpus all -e "ACCEPT_EULA=Y" -e "OMNI_SERVER=omniverse://<ip_address>/NVIDIA/Assets/Isaac/6.2" --rm --network=host nvcr.io/nvidia/isaac-sim:6.2.0
```

Setting the Default Username and Password for Connecting to the Nucleus Server

1. Use the following commands to set the default credentials when running natively:

```console
$ export OMNI_USER=<username>
$ export OMNI_PASS=<password>
```

2. To set the default credentials when running in Docker, use the flag `-e "OMNI_USER=<username>" -e "OMNI_PASS=<password>"` (the default is “admin” for each).

```console
$ sudo docker run --gpus all -e "ACCEPT_EULA=Y" -e "OMNI_USER=<username>" -e "OMNI_PASS=<password>" --rm --network=host nvcr.io/nvidia/isaac-sim:6.2.0
```
