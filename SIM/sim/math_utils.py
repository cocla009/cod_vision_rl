"""Batched SO(3), quaternion, and coordinate transform utilities (PyTorch GPU)."""
from __future__ import annotations
import torch
import math


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angle in radians to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def euler_yaw_elev_roll_to_rotmat(
    yaw: torch.Tensor,
    elev: torch.Tensor,
    roll: torch.Tensor,
) -> torch.Tensor:
    """
    Convert (yaw CCW around +Z, elev UP around -Y, roll around +X) to 3x3 rotation matrix.
    Convention: +X forward, +Y left, +Z up.
      R = Rz(yaw) @ Ry(-elev) @ Rx(roll)
    Verify: R @ [1, 0, 0]^T = [cos(yaw)*cos(elev), sin(yaw)*cos(elev), sin(elev)]^T.
    Shapes: yaw, elev, roll: [...,] -> returns [..., 3, 3].
    """
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    cp, sp = torch.cos(elev), torch.sin(elev)  # Ry(-elev) uses pitch_y = -elev
    cr, sr = torch.cos(roll), torch.sin(roll)

    # Ry(-elev) = [[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]]
    # Rz(yaw) @ Ry(-elev) @ Rx(roll):
    r00 = cy * cp
    r01 = -cy * sp * sr - sy * cr
    r02 = -cy * sp * cr + sy * sr

    r10 = sy * cp
    r11 = -sy * sp * sr + cy * cr
    r12 = -sy * sp * cr - cy * sr

    r20 = sp
    r21 = cp * sr
    r22 = cp * cr

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def rotmat_to_6d(R: torch.Tensor) -> torch.Tensor:
    """Continuous 6D rotation representation (first two columns of R): [..., 3, 3] -> [..., 6]."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """Batched 3x3 rotation matrix to unit quaternion [w, x, y, z] with w >= 0."""
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    trace = m00 + m11 + m22

    w = torch.sqrt(torch.clamp(1.0 + trace, min=1e-8)) * 0.5
    x = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-8)) * 0.5
    y = torch.sqrt(torch.clamp(1.0 - m00 + m11 - m22, min=1e-8)) * 0.5
    z = torch.sqrt(torch.clamp(1.0 - m00 - m11 + m22, min=1e-8)) * 0.5

    x = torch.copysign(x, R[..., 2, 1] - R[..., 1, 2])
    y = torch.copysign(y, R[..., 0, 2] - R[..., 2, 0])
    z = torch.copysign(z, R[..., 1, 0] - R[..., 0, 1])

    q = torch.stack([w, x, y, z], dim=-1)
    q = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-8)
    return q


def gravity_in_body(R_world_body: torch.Tensor) -> torch.Tensor:
    """Projected unit gravity vector [0, 0, -1] expressed in body frame: R^T @ [0, 0, -1]."""
    return -R_world_body[..., 2, :]


def dir_to_yaw_elev(direction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert 3D vector [..., 3] to (yaw CCW, elev UP) in radians."""
    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]
    horiz = torch.clamp(torch.sqrt(x * x + y * y), min=1e-8)
    yaw = torch.atan2(y, x)
    elev = torch.atan2(z, horiz)
    return yaw, elev


def small_angle_rotmat(rx: torch.Tensor, ry: torch.Tensor, rz: torch.Tensor) -> torch.Tensor:
    """Build exact rotation matrix from XYZ Euler angles [...,] -> [..., 3, 3]."""
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)
