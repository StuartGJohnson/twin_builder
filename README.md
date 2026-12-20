# twin_builder

Offline digital twins of real spaces, built from a handheld Unitree L2 lidar and,
later, Insta360 imagery.

## Lidar Reconstruction

This is the first stage of the lidar and Insta360 fusion: a lidar-only
reconstruction. It takes raw L2 recordings (point returns with per-point times,
plus the IMU) and estimates the sensor trajectory and the scene surfaces jointly,
aiming for surfaces as thin as the sensor noise allows. Camera fusion and
texturing build on its trajectory and geometry later.

The processing code is the `twinlidar` package in [`lidar/`](lidar/). ROS 2 is
used only to record bags ([`src/`](src/)).

### Lidar Reconstruction Design

The maths specification is
[`design_docs/lidar_reconstruction/main.pdf`](design_docs/lidar_reconstruction/main.pdf)
(LaTeX source in the same folder). It defines every equation, default parameter,
file format and test, and the code follows it chapter by chapter.

### Simulated lidar output

Every pipeline stage is first tested on synthetic recordings with exact ground
truth (spec Chapter 12). The generator ray casts four scenes: a furnished room, a
long corridor, a cluttered room with a railing and a glass pane, and an outdoor
patch with terrain and trees. A simulated operator walks a loop through each
scene, carrying the sensor on the tilted handheld mount.

The scan follows the L2's pattern as measured on a real recording. Returns arrive
at 64,000 per second in packets of 300. Each packet sweeps the beam over the top
of the dome, while the head turns slowly about the dome axis. Returns therefore
crowd towards the dome axis, which this mount points forward and down at the
floor.

The generator writes:

* the files the ingest stage would produce;
* an MCAP bag in the driver's message layout;
* the true trajectory and scene mesh;
* a list of injected faults: clock offset, half-rate hardware clock, transport
  delays, dropped packets, a ghost, a moving box, and the operator's body and
  rig.

Ingesting the generated bag reproduces the generated arrays bit for bit.

```
twinlidar synthetic <out_dir> --scene room|corridor|clutter|outdoor [--preview <png_dir>]
```

![Cluttered room, 60 s walk](lidar/docs/images/synthetic/clutter_walk.png)

*Cluttered room, 60 s walk (3.8 million returns).* Every return is placed in the
world with the true sensor pose at its own timestamp; one point per 4 cm voxel is
shown, ceiling removed. The black line is the lidar's path.

![Outdoor patch, 60 s walk](lidar/docs/images/synthetic/outdoor_walk.png)

*Outdoor patch, 60 s walk (3.1 million returns).* Terrain with tree trunks and
leaf clusters; one point per 10 cm voxel is shown. Rays that hit nothing (sky)
return no point.

Static-start views from a single pose, and the room and corridor walks, are in
[`lidar/docs/images/synthetic/`](lidar/docs/images/synthetic/).
