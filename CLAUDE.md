# twin_builder

Builds offline digital twins of real spaces from a handheld Unitree L2 lidar
(later fused with Insta360 imagery). Owner: Stuart.

## Repository map

- `design_docs/` - LaTeX specifications, one subdirectory per document.
  `design_docs/lidar_reconstruction/` is the maths spec for the lidar pipeline.
  The owner compiles these on Windows in TeXstudio. Edit them only when asked.
- `src/` - ROS 2 Humble workspace (Unitree `unilidar_sdk2` driver). Used **only**
  to record bags. Built with colcon.
  `src/unilidar_sdk2` is a git submodule of Unitree's upstream repository: read
  it for reference, never modify it.
  Our own ROS packages (e.g. `src/data_collector`, recording launch files) must
  build and run on both ROS 2 Humble (Ubuntu 22.04, the test workstation) and
  Jazzy (Ubuntu 24.04, the Raspberry Pi 5 capture rig). Avoid distro-specific
  APIs; where unavoidable, branch on `ROS_DISTRO`.
- `lidar/` - the offline processing package (`twinlidar`). It has its own
  `CLAUDE.md` with the rules for working there. It is marked `COLCON_IGNORE`.

## Rules that apply everywhere

- ROS and the processing code never share a shell or an environment. Recording
  shells source `/opt/ros/humble/setup.bash`; processing shells run
  `conda activate twin` and never source ROS.
- No GPL-licensed code or dependencies anywhere in this repository.
- When giving the owner shell commands to run, give **one command at a time**,
  read-only diagnosis before any fix. Never hand over a multi-line block to paste.
- Do not install into conda `base` or the system Python.
