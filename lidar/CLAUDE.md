# twinlidar - offline lidar reconstruction

## Source of truth

The specification is `../design_docs/lidar_reconstruction/` (build `main.tex`,
or read `chapters/*.tex` directly). It defines every equation, default parameter,
file format and test. Appendix A gives the package layout, the artefacts passed
between stages and the trajectory file format.

- Cite spec labels in docstrings and comments, e.g. `# eq:body-score`,
  `# sec:grouping`. Every function that implements an equation names it.
- Default parameters come from the spec's `\assume{}` items and live in
  `configs/<stage>.yaml`, not in code.
- If the code must deviate from the spec, or the spec is wrong or ambiguous,
  stop and say so, and propose the spec change. Do not silently diverge.
  Do not edit the spec unless asked.
- Each chapter's "Implementation" box lists the tests that define done.

## Environment

- `conda activate twin` (env at `~/anaconda3/envs/twin`; recipe in
  `environment.yml`). Never source ROS in this shell. `PYTHONNOUSERSITE=1` is set.
- Install packages from conda-forge first. Use pip only for packages conda-forge
  lacks, always as `python -m pip ...` inside `twin`, and run it with `--dry-run`
  first; abort if it would replace numpy, scipy, torch or gtsam.
- Bags are read with `rosbags`, never `rclpy`. Only `ingest/` reads bags.

## Commands

- Build and install in editable mode (also rebuilds the C++ extension):
  `python -m pip install -e . --no-build-isolation`
- Tests: `pytest` (fast) and `pytest -m slow` (synthetic end-to-end runs).
- Type check: `pyright` (strict mode, configured in `pyproject.toml`).
- Lint and format: `ruff check` and `ruff format`; C++: `clang-format`.
- Run a stage: `twinlidar <stage> <session_dir> [--config file.yaml]`.

## Conventions that bite (spec Chapter 2)

- Quaternions are Hamilton, written `(w, x, y, z)`. Only `twinlidar.conventions`
  converts between quaternion orders or libraries. Nowhere else.
- Transforms are `T_AB` = frame B to frame A. Perturbations are on the right,
  tangent ordered rotation first, matching GTSAM `Pose3`.
- SI units throughout. Timestamps are `int64` nanoseconds; relative times inside
  a solve are `float64` seconds. Poses and knots are `float64`; raw point
  coordinates may be `float32`.
- The L2 IMU orientation quaternion is never used.

## Python style

- Full type annotations on every function, method and module-level name;
  `pyright --strict` must pass. No `Any` without a comment saying why.
- Annotate array shapes and dtypes with `jaxtyping`, e.g.
  `Float64[np.ndarray, "N 3"]`, `Float[torch.Tensor, "B K F"]`.
- Configs and records are frozen `dataclasses`. No mutable module globals.
- Pure functions where practical; I/O only at stage boundaries.
- Vectorise with NumPy or PyTorch; no per-point Python loops over large arrays.
- Docstrings state units, frames and shapes of every argument.

## C++ extension (`cpp/` -> `twinlidar._core`)

C++ is only for hot spots: the custom GTSAM factors and per-point inner loops.
Write the NumPy reference version first; port to C++ only when profiling shows
the need, and keep the Python version as the test oracle.

- C++17, built by scikit-build-core against the GTSAM, Eigen and pybind11 of the
  `twin` env. Warnings on (`-Wall -Wextra`), and warning-free.
- The boundary is NumPy arrays in and out, never GTSAM objects (spec,
  sec:language-split). Release the GIL in long-running calls.
- Factors derive from `gtsam::NoiseModelFactorN`, use analytic Jacobians, and
  each Jacobian has a test against `gtsam::numericalDerivative`.
- Use fixed-size Eigen types where sizes are known; no raw `new`/`delete`;
  `const` wherever possible.
- Every `.cpp` file (other than the pybind11 module file) has a matching `.hpp`
  header that declares its public classes and functions, with `#pragma once`
  and doc comments stating units, frames and shapes. Never put declarations only
  in a `.cpp`, and never deliver a `.cpp` without its header. Layout:
  `cpp/include/twinlidar/<name>.hpp` and `cpp/src/<name>.cpp`; bindings live in
  `cpp/src/bindings.cpp` and include the headers, not the sources.
- Headers include what they use and nothing more; templates and small inline
  functions may live in the header.
- Every C++ function has a pytest that checks it against the Python reference.

## Testing

- Every Jacobian is checked numerically, including near-singular cases
  (rotation angle near 0 and near pi).
- Tests are deterministic: fixed seeds; synthetic scenes from spec Chapter 12.
- When tests fail, re-run only the failing ones while fixing; run the full suite
  before declaring done.
- Never skip, weaken or delete a test to make it pass.

## Dependencies and licences

- No GPL or AGPL code or dependencies. Before adding any dependency, check its
  licence file and add it to the licence table in spec Appendix A.
- BALM, HBA, FAST-LIO and point_lio_ros2 are GPL: cite as papers, never copy.

## Working with the owner

- One pipeline stage per branch and pull request, in spec order.

## Branch workflow

- Stage branches are `lidar-<stage>`. Conventions and ingest share the existing
  branch `lidar-ingest`; later stages get their own (e.g. `lidar-init`).
- The owner pushes spec updates to `master` on GitHub. When asked to pick them up:
  1. Commit the current work on the stage branch first, even if tests fail; the
     commit message says which tests fail and why.
  2. The owner runs `git fetch origin` (the SSH key needs their agent), then
     merge `origin/master` into the stage branch. Never rebase a shared branch.
  3. Do not resolve conflicts in `design_docs/`: abort or leave them, and report
     the conflicting files. Conflicts in `lidar/` code may be resolved.
  4. Read `git diff <last merged master commit>..origin/master -- design_docs/` and
     update code, configs and tests to match; report anything still at odds.
- Commit only when asked; never push, and never merge into `master`.
- Never commit files you did not create (stray CSVs, scripts, other packages).
- Shell commands for the owner: one at a time, read-only checks first.
- Report results with numbers (metrics from spec Chapter 11), not adjectives.
