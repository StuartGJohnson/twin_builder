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

### Trajectory segmenting (global consistency)

The initial trajectory (spec Chapter 5) is built window by window, so a single
bad stretch can misplace everything after it. The global consistency stage
(spec Chapter 6, "Segments and global consistency", in
[`main.pdf`](design_docs/lidar_reconstruction/main.pdf)) corrects this:

1. It cuts the trajectory into 2 s segments. Each segment becomes a rigid point
   cloud with one pose, its *anchor*.
2. Where segments overlap, it registers them against each other: GICP from the
   current poses, and also a gravity-aware 4-DoF search where a segment is next
   to a stretch the initialiser flagged as suspect.
3. A robust pose graph solves for the anchors that make the segments agree. It
   discards registrations that disagree with the rest.
4. Each accepted loop closure is checked against free space: a hypothesis that
   puts a surface where another segment saw through to something further away is
   rejected.
5. A new trajectory is fitted through the corrected anchors, with the IMU.

```
twinlidar consistency <session_dir>
```

![Injected segment error, 60 s room](lidar/docs/images/consistency/injected_error_room_60s.png)

*60 s synthetic room, true trajectory with one segment moved by 0.5 m and turned
10°.* Left: the room built from the starting anchors, with the misplaced
segment's walls doubled and rotated. Middle: the room built from the corrected
anchors, with the loop closures coloured by outcome. Right: each anchor's error
against truth. Segment 15 goes from 500 mm / 10° to 3.2 mm / 0.05°. Local GICP
pulled it back from the wrong start in all 27 of its overlapping pairs. The two
extra hypotheses from the global search (a 180° flip and a 90° turn of the
near-symmetric room) were rejected by free space.

![60 s room from the initial trajectory](lidar/docs/images/consistency/room_60s.png)

*The same room, starting from the Chapter 5 trajectory.* That trajectory is
already within 3.5 mm and 0.06° of truth, so there is little to correct: the
error ends within 2.6 mm. The 12 rejected registrations had slid along the
room's near-symmetric axis while still passing the registration acceptance
test. The robust pose graph discarded them.

### Plane refinement

The last millimetres come from the surfaces themselves (spec Chapter 7, "Plane
refinement", in [`main.pdf`](design_docs/lidar_reconstruction/main.pdf)). A wall
seen many times should be as thin as the sensor's noise. This stage moves the
trajectory until it is:

1. It places every return with the current trajectory and divides space into
   voxels, splitting each one until its returns lie on a single plane.
2. It adjusts the trajectory to bring the returns onto those planes, together
   with the IMU. At the finest voxel size it also adjusts the lidar's mounting
   pose and clock offset.
3. It repeats this with 2 m, 1 m and 0.5 m voxels.
4. Every second round it looks for surfaces that other rays saw through. Those
   returns are labelled dynamic, or, if they come mostly from one trajectory
   segment, that segment is reported for re-registration.

```
twinlidar plane-refinement <session_dir> [--plots <png_dir>]
```

![Plane model, 60 s room](lidar/docs/images/plane_refinement/room_60s_planes.png)

*Plane model of the 60 s synthetic room.* Each patch is a 10 cm piece of a planar
voxel, coloured by its thickness over what sensor noise alone would give. Open
wall and floor are at 1.0. The dark bands along the edges are voxels that hold two
surfaces but still pass the spec's planarity test (`kappa` = 3).

![Trajectory error, 60 s room](lidar/docs/images/plane_refinement/room_60s_trajectory.png)

*Trajectory error before and after.* Those two-surface voxels tilt the map slowly
from round to round: the position error grows from 1.8 to 2.8 mm RMS, within the
1 cm target but worse than the start.

![Plane model with kappa 1.5](lidar/docs/images/plane_refinement/room_60s_kappa1.5_planes.png)

![Trajectory error with kappa 1.5](lidar/docs/images/plane_refinement/room_60s_kappa1.5_trajectory.png)

*The same with `kappa` = 1.5.* The edge voxels are split further, and the error
falls to 1.2 mm and 0.023° RMS.

![Labels with a moving box](lidar/docs/images/plane_refinement/moving_box_30s_labels.png)

*Labels in a 30 s room where a box slides past the back wall.* The box's front
face is labelled dynamic (right). The volume it sweeps ends in non-planar voxels
(middle), which do not vote. Some edges of the fixed furniture are also labelled
dynamic.
