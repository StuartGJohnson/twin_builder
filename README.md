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
   with the IMU. At the finest voxel size it also adjusts the lidar's clock
   offset, if the recording turns enough to show it. The factory mounting pose
   stays fixed.
3. It repeats this with 2 m, 1 m and 0.5 m voxels.
4. Every second round it looks for surfaces that other rays saw through. Those
   returns are labelled dynamic, or, if they come mostly from one trajectory
   segment, that segment is withheld until the next check, which judges it
   afresh. Segments that fail the last check are reported as misplaced.

```
twinlidar plane-refinement <session_dir> [--plots <png_dir>]
```

With `--plots` it draws the trajectory, the plane model, the reconstruction
(planes plus the returns that fit no plane, which is what meshing receives) and
the labels. The examples below ran the whole pipeline on synthetic rooms, from
the initial trajectory through global consistency.

| | 60 s room | 30 s room | 30 s room, moving box |
|---|---|---|---|
| Position error, before → after (RMS) | 1.84 → 0.41 mm | 2.04 → 0.48 mm | 2.31 → 0.71 mm |
| Rotation error without the tilt, before → after (RMS) | 0.067 → 0.013° | 0.067 → 0.014° | 0.066 → 0.013° |
| Tilt of the whole map, before → after | 0.013 → 0.015° | 0.005 → 0.021° | 0.008 → 0.036° |
| Residuals over sensor noise (pooled RMS) | 1.004 | 1.004 | 1.021 |
| Planes to the true surface (RMS by area) | 2.20 mm | 1.82 mm | 1.80 mm |

What the synthetic tests have shown so far:

* **How strict the plane test is matters.** A looser limit accepted voxels holding
  two surfaces, which slowly tilted the map. The present limit (`kappa` = 1.5)
  leaves residuals at the level of sensor noise.
* **The mounting pose is best left alone.** When it was adjusted too, it absorbed
  other errors, and the position error grew in both 30 s rooms. With it fixed, a
  4 ms clock offset is still recovered to within 0.01 ms.
* **A moving object barely affects the trajectory**, because only returns on planes
  steer it. It does stay in the reconstruction (below).
* **A misplaced trajectory segment is found and withheld.** A segment put in the
  wrong place on purpose failed every check, with and without the moving box, and
  no other segment was withheld in those runs.
* **A poor start can look like a misplaced segment, but only at first.** With 2 cm
  and 0.2° of error added on purpose, the first check withheld a good segment in
  two of six runs. The next check let it back in, and none was withheld at the end.
* **The tilt of the whole map is a separate matter.** Returns from a room cannot
  show that the map is tilted as a whole; only gravity and the accelerometer can.
  It grows slightly here but stays far below the 0.2° limit.

Still open: with the moving box, the misplaced segment held 47% of the suspect
returns at one check, close to the 40% limit. Two misplaced segments in one
recording have not been tested.

#### 60 s room

![Plane model, 60 s room](lidar/docs/images/plane_refinement/room_60s_planes.png)

*Plane model.* Each patch is a 10 cm piece of a planar voxel, coloured by its
thickness over what sensor noise alone would give. Open wall and floor are at
1.0; the darker patches sit at edges and corners.

![Trajectory error, 60 s room](lidar/docs/images/plane_refinement/room_60s_trajectory.png)

*Trajectory error before and after.*

![Reconstruction, 60 s room](lidar/docs/images/plane_refinement/room_60s_reconstruction.png)

*Reconstruction.* Planes in grey; in orange, the returns that fit no plane, mostly
edges and the round column.

#### 30 s room, with and without a moving box

The same walk twice: once with nothing moving, and once while a box slides along
one wall at 0.5 m/s. To generate the second recording, pass `twinlidar synthetic`
a `--config` file with `duration_s: 30.0` and `faults: {moving_object: true}`.

![Reconstruction, 30 s room without the moving box](lidar/docs/images/plane_refinement/room_30s_reconstruction.png)

*Reconstruction without the moving box.*

![Reconstruction, 30 s room with the moving box](lidar/docs/images/plane_refinement/moving_box_30s_reconstruction.png)

*Reconstruction with the moving box.* The walls and floor are about as accurate as
without it, but the volume the moving box swept is left behind in orange. 55% of
the moving box's returns fit no plane, so meshing receives them. This is a known
limitation of this stage: meshing will have to clear the volume, using the rays
that crossed it before and after the moving box.

![Plane model, 30 s room with the moving box](lidar/docs/images/plane_refinement/moving_box_30s_planes.png)

*Plane model with the moving box.* The moving box itself is gone: only 2% of its
returns are left in planes. It does leave darker patches, up to about 1.5 on the
colour scale, on the floor under its path and on the wall behind it. There the
measured thickness really is up to 1.5 times what sensor noise gives, but the
surface itself is not thicker. Thickness is an RMS distance from the plane, which
squares each distance, so a few returns far from the plane count for a lot.

For example, one dark 0.5 m patch of wall holds 2,357 returns. Seven of them lie
about 14 cm in front of the wall, and those seven raise its thickness from 7.5 mm
(sensor noise alone) to 10.7 mm. The stray returns come from the moving box in two
ways:

* **On the wall**, some beams clipped the edge of the moving box and also hit the
  wall, which gives a range in between. They are rejected as outliers, and they
  shift the wall by only about 0.1 mm.
* **On the floor**, 1.4% of the returns come from the lowest few centimetres of the
  moving box's sides. They lift the floor by about 0.5 mm on average, and by about
  1.5 mm in the worst patches. About half of them lie so close to the floor that
  they are kept as part of it.

![Trajectory error, 30 s room with the moving box](lidar/docs/images/plane_refinement/moving_box_30s_trajectory.png)

*Trajectory error with the moving box, before and after.*

![Labels, 30 s room with the moving box](lidar/docs/images/plane_refinement/moving_box_30s_labels.png)

*Labels with the moving box.* 40% of the moving box is labelled dynamic, mostly its
front face (right), and 55% non-planar (middle). Some faces of the fixed furniture are also
labelled dynamic.
