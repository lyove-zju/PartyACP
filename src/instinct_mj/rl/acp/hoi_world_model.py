"""Multi-object + visual-latent differentiable world model for ACP HOI extension.

Extends ``instinct_mj.rl.supermimic.networks.WorldModel`` to jointly predict:
- Robot pelvis-rooted generalized-coordinate velocity increments (semi-implicit integration),
- Up to ``max_objects`` (K) movable rigid-body object 6-DoF velocity increments (masked by ``obj_valid``),
- Dual-channel contact logits for the 9 ACP contact links (terrain contact + object contact),
- Visual latent increment ``dz`` for the tracker's depth-camera encoder (imagination without rendering).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from instinct_mj.rl.supermimic.mdp import invariant_features
from instinct_mj.rl.supermimic.networks import WorldModel, mlp, run_mlp
from instinct_mj.rl.supermimic.rotations import (
    mat_to_6d,
    mat_to_quat,
    mm,
    mv,
    quat_to_mat,
    so3_exp,
    yaw_mat,
)

from .kinematics import ACPKinematics

ROOT_ORI_SCALE = math.sqrt(0.5)

# Flat per-object state in replay buffer: pos(3) + quat_wxyz(4) + lin_vel(3) + ang_vel(3)
OBJ_STATE_DIM = 13
# Per-object pelvis-yaw invariant features: rel_pos(3) + rel_rot6d(6) + rel_v(3) + rel_w(3) + valid(1)
OBJ_FEAT_DIM = 16
# Per-object body-frame velocity increments for semi-implicit integration: dv_o(3) + dw_o(3)
OBJ_OUT_DIM = 6


def _smooth_speed(velocity: torch.Tensor) -> torch.Tensor:
    """Smooth the norm near zero in fp32 and preserve zero at rest."""
    eps = 1e-6
    squared = velocity.float().square().sum(dim=-1, keepdim=True)
    return squared / ((squared + eps**2).sqrt() + eps)


def flatten_object_state(
    S_obj: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Pack ``(p_o, R_o, v_o, w_o)`` into flat ``(..., K, 13)`` tensor for replay storage."""
    p_o, R_o, v_o, w_o = S_obj
    q_o = mat_to_quat(R_o)
    return torch.cat((p_o, q_o, v_o, w_o), dim=-1)


def unflatten_object_state(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack flat ``(..., K, 13)`` tensor into ``(p_o, R_o, v_o, w_o)``."""
    p_o, q_o, v_o, w_o = x.split((3, 4, 3, 3), dim=-1)
    R_o = quat_to_mat(q_o)
    return p_o, R_o, v_o, w_o


def object_invariant_features(
    S_rob: tuple[torch.Tensor, ...],
    S_obj: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    obj_valid: torch.Tensor,
    obj_props: torch.Tensor,
) -> torch.Tensor:
    """Express up to K movable objects in the robot pelvis yaw frame and concatenate static properties.

    Args:
        S_rob: ``(p, R, v, w, q, qd)`` with ``p: (B, 3)``, ``R: (B, 3, 3)``.
        S_obj: ``(p_o, R_o, v_o, w_o)`` with leading shape ``(B, K, ...)``.
        obj_valid: ``(B, K)`` bool mask indicating active objects in each environment.
        obj_props: ``(B, K, D_prop)`` static object properties (e.g. half-extents 3, mass 1, friction 1).
    Returns:
        ``(B, K * (OBJ_FEAT_DIM + D_prop))`` flattened feature tensor.
    """
    p, R = S_rob[0], S_rob[1]
    p_o, R_o, v_o, w_o = S_obj
    Ht = yaw_mat(R).transpose(-1, -2).unsqueeze(1)  # (B, 1, 3, 3)

    rel_p = mv(Ht, p_o - p.unsqueeze(1))
    rel_R = mat_to_6d(mm(Ht, R_o))
    rel_v = mv(Ht, v_o)
    rel_w = mv(Ht, w_o)
    mask = obj_valid.float().unsqueeze(-1)

    feat = torch.cat((rel_p, rel_R, rel_v, rel_w, obj_props), dim=-1) * mask
    feat = torch.cat((feat, mask), dim=-1)
    return feat.flatten(1)


def sample_box_surface_points(
    half_extents: torch.Tensor,
    points_per_face: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic stratified surface points & outward normals on an axis-aligned box.

    Args:
        half_extents: ``(..., 3)`` box half-extents ``(hx, hy, hz)``.
        points_per_face: samples per face (total ``M = 6 * points_per_face``; e.g. 6 -> 36 points).
    Returns:
        ``(local_pts, local_normals)`` each of shape ``(..., 6 * points_per_face, 3)``.
    """
    device, dtype = half_extents.device, half_extents.dtype
    lead = half_extents.shape[:-1]
    hx, hy, hz = half_extents.unbind(-1)

    # Stratified 2D grid on [-0.8, 0.8]^2 for each face
    n_u = max(1, int(math.ceil(math.sqrt(points_per_face))))
    n_v = max(1, int(math.ceil(points_per_face / n_u)))
    u = torch.linspace(-0.8, 0.8, n_u, device=device, dtype=dtype)
    v = torch.linspace(-0.8, 0.8, n_v, device=device, dtype=dtype)
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    uv = torch.stack((uu.flatten(), vv.flatten()), dim=-1)[:points_per_face]  # (P, 2)
    pu, pv = uv[:, 0], uv[:, 1]
    ones = torch.ones_like(pu)
    zeros = torch.zeros_like(pu)

    def _expand(t: torch.Tensor) -> torch.Tensor:
        return t.view(*([1] * len(lead)), -1).expand(*lead, -1)

    u_e, v_e, one_e, zero_e = _expand(pu), _expand(pv), _expand(ones), _expand(zeros)
    hx_e, hy_e, hz_e = hx.unsqueeze(-1), hy.unsqueeze(-1), hz.unsqueeze(-1)

    face_pts = [
        torch.stack((hx_e * one_e, hy_e * u_e, hz_e * v_e), dim=-1),   # +x
        torch.stack((-hx_e * one_e, hy_e * u_e, hz_e * v_e), dim=-1),  # -x
        torch.stack((hx_e * u_e, hy_e * one_e, hz_e * v_e), dim=-1),   # +y
        torch.stack((hx_e * u_e, -hy_e * one_e, hz_e * v_e), dim=-1),  # -y
        torch.stack((hx_e * u_e, hy_e * v_e, hz_e * one_e), dim=-1),   # +z
        torch.stack((hx_e * u_e, hy_e * v_e, -hz_e * one_e), dim=-1),  # -z
    ]
    face_norms = [
        torch.stack((one_e, zero_e, zero_e), dim=-1),
        torch.stack((-one_e, zero_e, zero_e), dim=-1),
        torch.stack((zero_e, one_e, zero_e), dim=-1),
        torch.stack((zero_e, -one_e, zero_e), dim=-1),
        torch.stack((zero_e, zero_e, one_e), dim=-1),
        torch.stack((zero_e, zero_e, -one_e), dim=-1),
    ]
    return torch.cat(face_pts, dim=-2), torch.cat(face_norms, dim=-2)


def transform_object_surface_points(
    S_rob: tuple[torch.Tensor, ...],
    S_obj: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    local_pts: torch.Tensor,
    local_normals: torch.Tensor,
    obj_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform K x M object surface points into robot pelvis-yaw frame for ``HoiAttentionContactPlanner``.

    Args:
        S_rob: robot state tuple ``(p, R, ...)``.
        S_obj: ``(p_o, R_o, v_o, w_o)`` with shape ``(B, K, ...)``.
        local_pts: ``(B, K, M, 3)`` surface points in each object's body frame.
        local_normals: ``(B, K, M, 3)`` outward unit normals in each object's body frame.
        obj_valid: ``(B, K)`` bool mask.
    Returns:
        ``(obj_pts_feat, obj_pts_pos, obj_pts_valid)`` with shapes:
        - ``obj_pts_feat``: ``(B, K*M, 9)`` = ``[pos_pelvis_yaw(3), normal_pelvis_yaw(3), vel_pelvis_yaw(3)]``
        - ``obj_pts_pos``: ``(B, K*M, 3)`` physical 3D contact coordinates in pelvis-yaw frame
        - ``obj_pts_valid``: ``(B, K*M)`` bool mask
    """
    p_rob, R_rob = S_rob[0], S_rob[1]
    p_o, R_o, v_o, w_o = S_obj
    B, K, M, _ = local_pts.shape

    Ht = yaw_mat(R_rob).transpose(-1, -2)[:, None, None]  # (B, 1, 1, 3, 3)
    R_o_exp = R_o.unsqueeze(2)                            # (B, K, 1, 3, 3)

    # World-frame surface point offset from object center: r_w = R_o @ p_local
    r_w = mv(R_o_exp, local_pts)                          # (B, K, M, 3)
    pts_w = p_o.unsqueeze(2) + r_w
    norms_w = mv(R_o_exp, local_normals)
    # Rigid-body surface point velocity: v_pt = v_o + w_o x r_w
    vel_w = v_o.unsqueeze(2) + torch.cross(w_o.unsqueeze(2).expand_as(r_w), r_w, dim=-1)

    pts_b = mv(Ht, pts_w - p_rob[:, None, None, :])
    norms_b = mv(Ht, norms_w)
    vel_b = mv(Ht, vel_w)

    valid_km = obj_valid.unsqueeze(-1).expand(B, K, M).reshape(B, K * M)
    mask_f = valid_km.float().unsqueeze(-1)
    pts_b_flat = pts_b.reshape(B, K * M, 3) * mask_f
    feat_flat = torch.cat((pts_b, norms_b, vel_b), dim=-1).reshape(B, K * M, 9) * mask_f
    return feat_flat, pts_b_flat, valid_km


def box_link_features(link_p, link_v, S_obj, half_extents):
    """Return (B, K, links, 6) point-to-box features in the box frame.

    Link origins are point proxies, not the robot collision surfaces. Closing
    speed is positive on approach. At an interior point project to the nearest
    face; ties use the first axis and the positive face at zero.
    """
    p, R, v, w = S_obj
    Rt = R.transpose(-1, -2).unsqueeze(2)
    local = mv(Rt, link_p[:, None] - p[:, :, None])
    h = half_extents.unsqueeze(2)
    q = local.abs() - h
    face, axis = q.max(-1, keepdim=True)
    face_n = torch.zeros_like(q).scatter(-1, axis, 1.0) * torch.where(local < 0, -1.0, 1.0)
    offset = local - local.clamp(-h, h)
    sq = offset.square().sum(-1, keepdim=True)
    outside_n = offset / sq.clamp_min(1e-12).sqrt()
    normal = torch.where(sq > 1e-12, outside_n, face_n)
    sdf = _smooth_speed(offset) + face.clamp_max(0)
    surface = local - offset - face.clamp_max(0) * face_n
    # Rotate the relative motion into box coordinates before taking the cross product.
    relative = mv(Rt, link_v[:, None] - v[:, :, None]) - torch.linalg.cross(
        mv(Rt, w[:, :, None]), surface
    )
    closing = -(relative * normal).sum(-1, keepdim=True)
    tangent = _smooth_speed(relative + closing * normal)
    return torch.cat((sdf, normal, closing, tangent), -1)


def scaled_contact_features(features: torch.Tensor, dt: float) -> torch.Tensor:
    """Scale distance and speeds, then extrapolate the signed gap by one control step."""
    gap, normal, closing, tangent = features.split((1, 3, 1, 1), -1)
    return torch.cat((gap / 0.05, normal, closing / 0.5, tangent / 0.5, (gap - dt * closing) / 0.05), -1)


class BoxContactSpheres(nn.Module):
    """Select the closest collision sphere independently for each (box, link)."""

    def __init__(self, fits):
        super().__init__()
        centers, radii = zip(*fits)
        self.sizes = tuple(len(r) for r in radii)
        if not all(self.sizes) or any(len(c) != len(r) for c, r in zip(centers, radii)):
            raise ValueError("Each contact link needs matching, nonempty sphere centers and radii.")
        self.register_buffer("centers", torch.cat([torch.as_tensor(c, dtype=torch.float32) for c in centers]))
        self.register_buffer("radii", torch.cat([torch.as_tensor(r, dtype=torch.float32) for r in radii]))
        owner = torch.repeat_interleave(torch.arange(len(fits)), torch.tensor(self.sizes))
        self.register_buffer("owner", owner, persistent=False)

    @classmethod
    def simplified_g1(cls):
        from .body_spheres import load
        from .planner import CONTACT_LINKS

        fitted = load(simplified=True)
        return cls([fitted[name] for name in CONTACT_LINKS])

    def forward(self, fk, S_obj, half_extents):
        p, R, v, w = fk
        offset = mv(R[:, self.owner], self.centers)
        centers = p[:, self.owner] + offset
        speeds = v[:, self.owner] + torch.linalg.cross(w[:, self.owner], offset)
        features = box_link_features(centers, speeds, S_obj, half_extents)
        gap = features[..., 0] - self.radii
        # A hard minimum is piecewise differentiable. Gather all six features
        # from the same sphere, including its rigid-body velocity.
        chunks = []
        for d, f in zip(gap.split(self.sizes, -1), features.split(self.sizes, -2)):
            distance, idx = d.min(-1, keepdim=True)
            selected = f[..., 1:].gather(-2, idx.unsqueeze(-1).expand(-1, -1, 1, 5)).squeeze(-2)
            chunks.append(torch.cat((distance, selected), -1))
        return torch.stack(chunks, -2)


class MultiObjectWorldModel(WorldModel):
    """Differentiable world model for robot + up to K movable rigid bodies + visual latent z."""

    def __init__(
        self,
        scan_dim: int,
        num_contact: int,
        xi_dim: int,
        z_dim: int = 0,
        max_objects: int = 4,
        obj_prop_dim: int = 5,
        hidden=(2048, 2048, 2048),
        num_joints: int = 23,
        act=nn.GELU,
        *,
        object_velocity_gate: bool = False,
        decoupled_object_dynamics: bool = False,
        contact_kinematics: ACPKinematics | None = None,
        contact_spheres: BoxContactSpheres | None = None,
        calibrate_contact_geometry: bool = False,
    ):
        self.max_objects = max_objects
        self.obj_prop_dim = obj_prop_dim
        self.base_scan_dim = scan_dim
        self.obj_in_dim = max_objects * (OBJ_FEAT_DIM + obj_prop_dim)
        self.obj_out_dim = max_objects * OBJ_OUT_DIM
        self.single_contact_dim = num_contact
        self.object_velocity_gate = object_velocity_gate
        self.decoupled_object_dynamics = decoupled_object_dynamics

        # Dual-channel contact logits: [terrain_contact (num_contact), object_contact (num_contact)]
        super().__init__(
            scan_dim=scan_dim + self.obj_in_dim,
            num_contact=2 * num_contact,
            xi_dim=xi_dim,
            z_dim=z_dim,
            hidden=hidden,
            num_joints=num_joints,
            act=act,
        )
        total_out = self.wm_out + self.obj_out_dim + self.num_contact + self.z_dim
        self.net = mlp(self.in_dim + self.z_dim, list(hidden), total_out, act=act, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            c_start = self.wm_out + self.obj_out_dim
            self.net[-1].bias[c_start : c_start + self.num_contact] = -3.0
        self.denormalize_output = False  # Official semi-implicit ACP path
        self.obj_free_net = None
        if decoupled_object_dynamics:
            self.obj_free_net = mlp(10 + obj_prop_dim, [64, 64], OBJ_OUT_DIM, act=nn.GELU, layer_norm=True)
            nn.init.zeros_(self.obj_free_net[-1].weight)
            nn.init.zeros_(self.obj_free_net[-1].bias)
        self.contact_kinematics = contact_kinematics
        self.calibrate_contact_geometry = calibrate_contact_geometry
        if calibrate_contact_geometry and contact_kinematics is None:
            raise ValueError("Calibrated geometry requires contact kinematics.")
        if contact_spheres is not None and (contact_kinematics is None or len(contact_spheres.sizes) != num_contact):
            raise ValueError("Sphere geometry needs FK and matching contact links.")
        self.contact_spheres = contact_spheres
        self.contact_geometry_net = None
        if contact_kinematics is not None:
            if contact_kinematics.num_primary != num_contact or obj_prop_dim < 3:
                raise ValueError("Geometry head requires one FK point per contact link and three half-extents.")
            self.contact_geometry_net = mlp(7 if calibrate_contact_geometry else 6, [32, 32], 1, act=nn.GELU, layer_norm=True)
            nn.init.zeros_(self.contact_geometry_net[-1].weight)
            nn.init.zeros_(self.contact_geometry_net[-1].bias)

    def load_hoi_weights(self, state: dict[str, torch.Tensor]) -> None:
        """Migrate geometry and append zero visual channels to nonvisual checkpoints."""
        if self.z_dim and state["net.0.weight"].shape[1] == self.in_dim:
            state = dict(state)
            # Retain all robot/object/contact rows. The initial z prediction is z_next = z.
            state["net.0.weight"] = F.pad(state["net.0.weight"], (0, self.z_dim))
            last = f"net.{len(self.net) - 1}"
            state[last + ".weight"] = F.pad(state[last + ".weight"], (0, 0, 0, self.z_dim))
            state[last + ".bias"] = F.pad(state[last + ".bias"], (0, self.z_dim))
            for name, value in (("z_mean", 0.), ("z_std", 1.), ("dz_std", 1.)):
                if state[name].numel():
                    raise ValueError("Nonvisual checkpoint has nonempty latent statistics.")
                state[name] = state[name].new_full((self.z_dim,), value)
        first = "contact_geometry_net.0.weight"
        if self.calibrate_contact_geometry and first in state and state[first].shape == (32, 6):
            # Preserve legacy logits by undoing the input scaling in the first
            # layer. The newly added forecast column starts with zero weight.
            weight = state[first]
            expanded = weight.new_zeros(32, 7)
            expanded[:, :6] = weight * weight.new_tensor([0.05, 1., 1., 1., 0.5, 0.5])
            state = {**state, first: expanded}
        if self.contact_geometry_net is not None and not any(k.startswith("contact_geometry_net.") for k in state):
            state = dict(state)
            if self.contact_spheres is not None:
                state.update(self.contact_spheres.state_dict(prefix="contact_spheres."))
            last = len(self.contact_geometry_net) - 1
            for k, tensor in self.contact_geometry_net.state_dict().items():
                state[f"contact_geometry_net.{k}"] = torch.zeros_like(tensor) if k.startswith(f"{last}.") else tensor
        self.load_state_dict(state, strict=True)

    def load_from_static_wm(self, state: dict[str, torch.Tensor]) -> None:
        """Warm-start from a static-terrain ``WorldModel`` checkpoint by zero-initializing object columns/heads."""
        dst = self.state_dict()
        old_in = state["in_norm.mean"].numel()
        if old_in == self.in_dim:
            self.load_hoi_weights(state)
            return

        old_w0 = state["net.0.weight"]
        old_in_with_z = old_w0.shape[1]
        old_z = old_in_with_z - old_in
        if old_z and old_z != self.z_dim:
            raise ValueError(f"z_dim mismatch during warm-start: checkpoint {old_z} vs model {self.z_dim}")

        with torch.no_grad():
            # Input normalization: copy base robot+scan stats; keep object stats at mean=0, var=1
            for k, default in (("in_norm.mean", 0.0), ("in_norm.var", 1.0)):
                merged = torch.full_like(dst[k], default)
                merged[:old_in] = state[k]
                dst[k] = merged
            dst["in_norm.count"] = state["in_norm.count"].clone()

            # First linear layer: [base_in | obj_in (zeros) | z]
            w0 = torch.zeros_like(dst["net.0.weight"])
            w0[:, :old_in] = old_w0[:, :old_in]
            if old_z:
                w0[:, self.in_dim :] = old_w0[:, old_in:]
            dst["net.0.weight"] = w0
            dst["net.0.bias"] = state["net.0.bias"].clone()

            # Hidden layers: identical shapes
            last_idx = len(self.net) - 1
            for k, v in state.items():
                if k.startswith("net.") and not k.startswith("net.0.") and not k.startswith(f"net.{last_idx}."):
                    if k in dst and dst[k].shape == v.shape:
                        dst[k] = v.clone()
                elif k in ("z_mean", "z_std", "dz_std") and k in dst and dst[k].shape == v.shape:
                    dst[k] = v.clone()

            # Restore the initial object heads even when reusing an already trained model.
            w_last_src = state[f"net.{last_idx}.weight"]
            b_last_src = state[f"net.{last_idx}.bias"]
            w_last = torch.zeros_like(dst[f"net.{last_idx}.weight"])
            b_last = torch.zeros_like(dst[f"net.{last_idx}.bias"])
            if self.obj_free_net is not None:
                free_last = len(self.obj_free_net) - 1
                for key in ("weight", "bias"):
                    name = f"obj_free_net.{free_last}.{key}"
                    dst[name] = torch.zeros_like(dst[name])

            # Robot state increments
            w_last[: self.wm_out] = w_last_src[: self.wm_out]
            b_last[: self.wm_out] = b_last_src[: self.wm_out]
            # Terrain contact logits
            c_dst = self.wm_out + self.obj_out_dim
            c_src = self.wm_out
            c_n = self.single_contact_dim
            b_last[c_dst + c_n : c_dst + 2 * c_n] = -3.0
            w_last[c_dst : c_dst + c_n] = w_last_src[c_src : c_src + c_n]
            b_last[c_dst : c_dst + c_n] = b_last_src[c_src : c_src + c_n]
            # Visual latent head
            if old_z:
                w_last[-self.z_dim :] = w_last_src[-self.z_dim :]
                b_last[-self.z_dim :] = b_last_src[-self.z_dim :]

            dst[f"net.{last_idx}.weight"] = w_last
            dst[f"net.{last_idx}.bias"] = b_last

        self.load_hoi_weights({k: v for k, v in dst.items() if not k.startswith("contact_geometry_net.")})

    def step_hoi(
        self,
        S_rob: tuple[torch.Tensor, ...],
        S_obj: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        obj_valid: torch.Tensor,
        obj_props: torch.Tensor,
        a: torch.Tensor,
        xi_n: torch.Tensor,
        scan: torch.Tensor,
        z: torch.Tensor | None = None,
        *,
        return_geometry: bool = False,
    ):
        """One differentiable world-model step for robot + K movable objects + visual latent."""
        if self.integrator != "semi_implicit":
            raise ValueError("MultiObjectWorldModel requires set_integrator('semi_implicit', dt, decimation).")
        p, R, v, w, q, qd = S_rob
        p_o, R_o, v_o, w_o = S_obj
        B = p.shape[0]

        obj_feat = object_invariant_features(S_rob, S_obj, obj_valid, obj_props)
        x_raw = torch.cat((invariant_features(S_rob), a, xi_n, scan, obj_feat), dim=-1)
        x = self.in_norm(x_raw)
        if self.z_dim > 0:
            assert z is not None, "z must be provided when z_dim > 0"
            x = torch.cat((x, (z - self.z_mean) / self.z_std), dim=-1)

        y = run_mlp(self.net, x)
        d_rob = y[..., : self.wm_out]
        d_obj = y[..., self.wm_out : self.wm_out + self.obj_out_dim].view(B, self.max_objects, OBJ_OUT_DIM)
        c_start = self.wm_out + self.obj_out_dim
        logits = y[..., c_start : c_start + self.num_contact]
        c_terrain_logits = logits[..., : self.single_contact_dim]
        c_obj_logits = logits[..., self.single_contact_dim :]
        by_object = c_obj_logits[:, None, :]
        if return_geometry and self.contact_geometry_net is None:
            raise ValueError("Geometry logits requested without a geometry head.")
        if self.contact_geometry_net is not None:
            fk = self.contact_kinematics.forward(*S_rob)
            if self.contact_spheres is None:
                features = box_link_features(fk[0], fk[2], S_obj, obj_props[..., :3])
            else:
                features = self.contact_spheres(fk, S_obj, obj_props[..., :3])
            if self.calibrate_contact_geometry:
                features = scaled_contact_features(features, self.dt)
            correction = run_mlp(self.contact_geometry_net, features).squeeze(-1)
            by_object = (by_object + correction).masked_fill(~obj_valid[..., None], -1e4)
            # Preserve the public (B, links) output for the existing any-object labels.
            c_obj_logits = by_object.amax(dim=1)
        z1 = None if self.z_dim == 0 else z + y[..., c_start + self.num_contact :] * self.dz_std

        c, dt = self.substep_c, self.dt

        # 1) Robot semi-implicit Euler integration
        _, _, dv, dw, _, dqd = d_rob.split((3, 3, 3, 3, self.num_joints, self.num_joints), dim=-1)
        dv_w = mv(R, dv)
        p1 = p + dt * (v + c * dv_w)
        R1 = mm(R, so3_exp(dt * (mv(R.transpose(-1, -2), w) + c * dw)))
        S_rob_next = (p1, R1, v + dv_w, w + mv(R, dw), q + dt * (qd + c * dqd), qd + dqd)

        # 2) Movable objects semi-implicit Euler integration (masked by obj_valid)
        if self.obj_free_net is not None or self.object_velocity_gate:
            # Each object has its own link maximum when geometry is enabled.
            p_contact = by_object.amax(dim=-1, keepdim=True).sigmoid()
            speed = _smooth_speed(v_o) / 0.05
            angular_speed = _smooth_speed(w_o) / 0.5
            p_moving = torch.tanh(speed + angular_speed)
            if self.obj_free_net is not None:
                # Object-frame gravity and velocities are invariant to world yaw.
                # The shared free branch has no action or robot input. A false
                # positive in the contact head can still transmit an action gradient.
                Rt = R_o.transpose(-1, -2)
                free = torch.cat((p_o[..., 2:3], -R_o[..., 2, :], mv(Rt, v_o), mv(Rt, w_o), obj_props), -1)
                d_obj = p_moving * run_mlp(self.obj_free_net, free) + p_contact * d_obj
            else:
                gate = p_contact + (1.0 - p_contact) * p_moving
                d_obj = d_obj * gate
        mask = obj_valid.float().unsqueeze(-1)  # (B, K, 1)
        dv_o_b = d_obj[..., :3] * mask
        dw_o_b = d_obj[..., 3:] * mask
        dv_o_w = mv(R_o, dv_o_b)
        p_o1 = p_o + dt * (v_o + c * dv_o_w) * mask
        R_o1 = mm(R_o, so3_exp(dt * (mv(R_o.transpose(-1, -2), w_o) + c * dw_o_b) * mask))
        v_o1 = (v_o + dv_o_w) * mask
        w_o1 = (w_o + mv(R_o, dw_o_b)) * mask
        S_obj_next = (p_o1, R_o1, v_o1, w_o1)

        result = S_rob_next, S_obj_next, c_terrain_logits, c_obj_logits, z1
        if return_geometry:
            # Auxiliary supervision uses the same any-object link labels as the main head.
            geo_logits = correction.masked_fill(~obj_valid[..., None], -1e4).amax(1)
            return (*result, torch.where(obj_valid.any(-1, keepdim=True), geo_logits, 0.0))
        return result


def hoi_branch_response_loss(
    position: torch.Tensor,
    velocity: torch.Tensor,
    target_position: torch.Tensor,
    target_velocity: torch.Tensor,
    sigma_p: float = 0.02,
    sigma_v: float = 0.2,
) -> torch.Tensor:
    """Compare paired position and velocity responses over the whole window.

    Inputs have shape (pairs, 2, time, xyz). Both branches must share the
    initial simulator state and use opposite perturbations in the same order.
    """
    if position.ndim != 4 or position.shape[1] != 2 or position.shape[-1] != 3:
        raise ValueError("Expected (pairs, 2, time, 3) branch trajectories.")
    if any(x.shape != position.shape for x in (velocity, target_position, target_velocity)):
        raise ValueError("All branch trajectories must have the same shape.")
    if sigma_p <= 0 or sigma_v <= 0:
        raise ValueError("Branch response scales must be positive.")

    def error(pred, target, scale):
        delta = (pred[:, 0] - pred[:, 1]) - (target[:, 0] - target[:, 1])
        return (delta / scale).square().sum(-1).mean()

    return error(position, target_position, sigma_p) + error(velocity, target_velocity, sigma_v)


def hoi_object_contact_bce(logits: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
    """Unreduced BCE for the max-over-links gate used in object integration."""
    if logits.shape != contact.shape or logits.ndim < 1 or logits.shape[-1] == 0:
        raise ValueError("Expected matching contact tensors with a nonempty link axis.")
    return nn.functional.binary_cross_entropy_with_logits(
        logits.float().amax(-1), contact.float().amax(-1), reduction="none"
    )


def hoi_ghost_response_loss(
    position: torch.Tensor,
    velocity: torch.Tensor,
    any_hit: torch.Tensor,
    sigma_p: float = 0.005,
    sigma_v: float = 0.05,
) -> torch.Tensor:
    """Penalize paired response only for fully isolated, same-start trajectories.

    any_hit[pair, side, time] includes all robot links and simulation substeps.
    A single contact on either side excludes the entire pair.
    """
    if position.ndim != 4 or position.shape[1] != 2 or position.shape[-1] != 3:
        raise ValueError("Expected (pairs, 2, time, 3) branch trajectories.")
    if velocity.shape != position.shape or any_hit.shape != position.shape[:-1]:
        raise ValueError("Velocity and contact masks must match the paired trajectories.")
    if sigma_p <= 0 or sigma_v <= 0:
        raise ValueError("Ghost response scales must be positive.")
    isolated = ~any_hit.bool().any(dim=(1, 2))
    dp = (position[:, 0] - position[:, 1]) / sigma_p
    dv = (velocity[:, 0] - velocity[:, 1]) / sigma_v
    error = (dp.square() + dv.square()).sum(-1).mean(-1)
    return (error * isolated).sum() / isolated.sum().clamp_min(1)


def hoi_object_wm_loss(
    S_obj_hat: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    S_obj_gt: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    obj_valid: torch.Tensor,
    nominal: tuple[float, float, float, float] = (0.05, 0.1, 0.5, 1.0),
) -> torch.Tensor:
    """Masked Bryson normalized loss over up to K movable objects."""
    p_h, R_h, v_h, w_h = S_obj_hat
    p_g, R_g, v_g, w_g = S_obj_gt
    blocks = (
        (p_h - p_g, nominal[0]),
        ((R_h - R_g).flatten(-2) * ROOT_ORI_SCALE, nominal[1]),
        (v_h - v_g, nominal[2]),
        (w_h - w_g, nominal[3]),
    )
    total = torch.zeros(obj_valid.shape, dtype=p_h.dtype, device=p_h.device)
    width_sum = 0
    for err, nom in blocks:
        total = total + (err**2).sum(-1) / (nom**2)
        width_sum += err.shape[-1]
    per_obj = total / width_sum
    mask = obj_valid.float()
    return (per_obj * mask).sum() / mask.sum().clamp_min(1.0)
