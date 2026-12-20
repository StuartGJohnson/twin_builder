"""The operator and rig hardware carried with the sensor (sec:synthetic, Fault injection).

Meshes are attached to the rig frame R (origin at the lidar, x forward, y left,
z up), not to L, so what is visible follows from the mount. The operator stands
behind the sensor held at chest height (dome up: head and shoulders rise above the
sensor's xy plane): a torso cylinder (radius 0.2 m, height 0.6 m), a head sphere
and a raised arm, which sway relative to the rig with band-limited motion below
1 Hz (5 cm, 5 deg). Rigid hardware: a handle below the sensor, and a mast with a
small camera box 0.3 m above the lidar, 0.6 m sideways. Optionally a second mast
directly above the dome (sec:eval-body variant).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float64

from twinlidar.conventions import so3_exp
from twinlidar.synthetic.config import OperatorConfig
from twinlidar.synthetic.meshes import Part, box, cylinder, merge, sphere
from twinlidar.synthetic.motion import Wobble, band_limited

# Return labels (truth/points.parquet). Labels >= BODY are sensor-fixed.
WORLD, MOVING, BODY, HANDLE, OFFSET_MAST, AXIS_MAST = 0, 1, 2, 3, 4, 5
LABEL_NAMES: dict[int, str] = {
    WORLD: "world",
    MOVING: "moving_object",
    BODY: "operator_body",
    HANDLE: "handle",
    OFFSET_MAST: "offset_mast",
    AXIS_MAST: "axis_mast",
}

PIVOT = np.array([-0.4, 0.0, -0.25])  # body sway pivot (waist), rig frame


def body_parts() -> list[Part]:
    """Torso, head and raised arm, in the body frame (= rig frame at zero sway)."""
    return [
        Part("torso", cylinder((-0.4, 0.0, -0.5), (-0.4, 0.0, 0.1), 0.2), 0.3),
        Part("head", sphere((-0.4, 0.0, 0.25), 0.11), 0.3),
        Part("arm", cylinder((-0.35, -0.2, 0.05), (-0.05, -0.3, 0.35), 0.045, 12), 0.3),
    ]


def rig_parts(axis_mast: bool) -> list[tuple[int, Part]]:
    """Rigid hardware in the rig frame, with labels."""
    out = [
        (HANDLE, Part("handle", cylinder((0.0, 0.0, -0.05), (0.0, 0.0, -0.45), 0.02, 12), 0.5)),
        (
            OFFSET_MAST,
            Part(
                "offset_mast",
                merge(
                    [
                        cylinder((0.0, 0.6, -0.05), (0.0, 0.6, 0.3), 0.015, 12),
                        box((-0.05, 0.57, 0.3), (0.05, 0.63, 0.36)),
                    ]
                ),
                0.5,
            ),
        ),
    ]
    if axis_mast:
        out.append(
            (
                AXIS_MAST,
                Part(
                    "axis_mast",
                    merge(
                        [
                            cylinder((0.0, 0.0, 0.05), (0.0, 0.0, 0.3), 0.015, 12),
                            box((-0.05, -0.03, 0.3), (0.05, 0.03, 0.36)),
                        ]
                    ),
                    0.5,
                ),
            )
        )
    return out


@dataclass(frozen=True)
class Sway:
    """Body pose relative to the rig: rotation about PIVOT and an offset."""

    rot: Wobble  # rotation vector (rad), 3 columns
    off: Wobble  # offset (m), 3 columns

    def to_body(
        self,
        t: Float64[np.ndarray, " N"],
        o_r: Float64[np.ndarray, "N 3"],
        d_r: Float64[np.ndarray, "N 3"],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rays from the rig frame into the swaying body frame."""
        r_s = so3_exp(self.rot(t))
        off = self.off(t)
        o_b = np.einsum("nji,nj->ni", r_s, o_r - PIVOT - off) + PIVOT
        d_b = np.einsum("nji,nj->ni", r_s, d_r)
        return o_b, d_b


def make_sway(cfg: OperatorConfig, rng: np.random.Generator) -> Sway:
    """Band-limited sway below ``sway_max_hz`` with amplitude ``sway_m`` / ``sway_deg``.

    The amplitudes are RMS / sqrt(2) per axis so that the peak stays near the configured value.
    """
    return Sway(
        rot=band_limited(rng, 3, math.radians(cfg.sway_deg) / math.sqrt(6.0), cfg.sway_max_hz, 6),
        off=band_limited(rng, 3, cfg.sway_m / math.sqrt(6.0), cfg.sway_max_hz, 6),
    )
