"""Analytic differentiable MDP terms for multi-object HOI in ACP + SuperMimic.

Provides:
- Stage 1/2 differentiable object tracking rewards (``hoi_object_tracking_rewards``)
- Stage 3 differentiable object goal-reaching rewards with ``hard=False/True`` parity mode (``hoi_object_goal_rewards``)
- Soft/hard object deviation termination (``hoi_object_termination``)
- Privileged multi-object critic feature builder (``hoi_critic_features``)
"""

from __future__ import annotations

import torch

from instinct_mj.rl.supermimic.rotations import mat_to_6d, mm, mv, rot_angle_sq, yaw_mat
from .hoi_world_model import object_invariant_features


def hoi_object_tracking_rewards(
    S_obj_hat: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    S_obj_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    obj_valid: torch.Tensor,
    sigmas: tuple[float, float, float, float] = (0.25, 0.4, 0.8, 2.0),
) -> dict[str, torch.Tensor]:
    """Differentiable Stage 1/2 object-tracking rewards averaged over valid objects."""
    p_h, R_h, v_h, w_h = S_obj_hat
    p_r, R_r, v_r, w_r = S_obj_ref
    mask = obj_valid.float()
    denom = mask.sum(dim=-1).clamp_min(1.0)
    has_obj = (mask.sum(dim=-1) > 0).float()

    pos_err = ((p_h - p_r) ** 2).sum(dim=-1)
    ori_err = rot_angle_sq(R_h, R_r)
    vel_err = ((v_h - v_r) ** 2).sum(dim=-1)
    ang_err = ((w_h - w_r) ** 2).sum(dim=-1)

    return {
        "track_obj_pos": has_obj * torch.exp(-(pos_err * mask).sum(dim=-1) / (denom * sigmas[0] ** 2)),
        "track_obj_ori": has_obj * torch.exp(-(ori_err * mask).sum(dim=-1) / (denom * sigmas[1] ** 2)),
        "track_obj_vel": has_obj * torch.exp(-(vel_err * mask).sum(dim=-1) / (denom * sigmas[2] ** 2)),
        "track_obj_ang_vel": has_obj * torch.exp(-(ang_err * mask).sum(dim=-1) / (denom * sigmas[3] ** 2)),
    }


def object_goal_motion(p_o, v_o, goal, *, xy_thresh, v_cap, hard, z_thresh=0.10, tau_pos=0.05, tau_vel=0.05):
    """Per-object motion reward and proximity gates shared by tracking and box placement."""
    delta = goal[..., :2] - p_o[..., :2]
    d_xy = delta.norm(dim=-1)
    direction = delta / d_xy.clamp_min(1e-4).unsqueeze(-1)
    v_to_goal = (v_o[..., :2] * direction).sum(dim=-1)
    v_norm = v_o[..., :2].norm(dim=-1)
    dz = (goal[..., 2] - p_o[..., 2]).abs()
    if hard:
        at_xy = (d_xy < xy_thresh).float()
        at_z = (dz < z_thresh).float()
        moving_ok = ((v_to_goal > 0.05) & (v_norm <= v_cap)).float()
    else:
        at_xy = torch.sigmoid((xy_thresh - d_xy) / tau_pos)
        at_z = torch.sigmoid((z_thresh - dz) / tau_pos)
        moving_ok = torch.sigmoid((v_to_goal - 0.05) / tau_vel) * torch.sigmoid((v_cap - v_norm) / tau_vel)
    return (1.0 - at_xy) * moving_ok + at_xy * at_z, at_xy, at_z


def hoi_object_goal_rewards(
    S_obj_hat: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    obj_goal_pos: torch.Tensor,
    obj_goal_R: torch.Tensor,
    obj_goal_mask: torch.Tensor,
    *,
    xy_thresh: float = 0.25,
    z_thresh: float = 0.10,
    ori_sigma: float = 0.5,
    v_cap: float = 1.5,
    tau_pos: float = 0.05,
    tau_vel: float = 0.05,
    hard: bool = False,
) -> dict[str, torch.Tensor]:
    """Differentiable Stage 3 goal-reaching rewards for moving/placing target object(s).

    Mirrors ``stage3_mdp.py``: ``hard=False`` relaxes indicator gates to sigmoids for BPTT,
    while ``hard=True`` evaluates exact indicators for real-env parity checks.
    """
    p_o, R_o, v_o, _ = S_obj_hat
    mask = obj_goal_mask.float()                  # (B, K) objects with active placement goals
    denom = mask.sum(dim=-1).clamp_min(1.0)
    has_goal = (mask.sum(dim=-1) > 0).float()

    move_obj, at_xy, at_z = object_goal_motion(
        p_o, v_o, obj_goal_pos, xy_thresh=xy_thresh, v_cap=v_cap, hard=hard,
        z_thresh=z_thresh, tau_pos=tau_pos, tau_vel=tau_vel,
    )
    ori_err = rot_angle_sq(R_o, obj_goal_R)
    place_obj = at_xy * at_z * torch.exp(-ori_err / (ori_sigma**2))

    return {
        "move_obj2goal": has_goal * (move_obj * mask).sum(dim=-1) / denom,
        "place_obj_at_goal": has_goal * (place_obj * mask).sum(dim=-1) / denom,
    }


def hoi_object_termination(
    S_obj_hat: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    S_obj_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    obj_valid: torch.Tensor,
    *,
    pos_thresh: float = 0.5,
    ori_thresh: float = 1.2,
    softness: float = 0.05,
    hard: bool = False,
) -> torch.Tensor:
    """Per-env soft (or hard) termination probability when any valid object deviates beyond thresholds."""
    p_h, R_h, _, _ = S_obj_hat
    p_r, R_r, _, _ = S_obj_ref
    pos_ratio = (p_h - p_r).norm(dim=-1) / pos_thresh
    ori_ratio = rot_angle_sq(R_h, R_r).clamp_min(0.0).sqrt() / ori_thresh
    ratio = torch.maximum(pos_ratio, ori_ratio)
    ratio = torch.where(obj_valid, ratio, torch.zeros_like(ratio))
    max_ratio = ratio.max(dim=-1).values
    has_obj = obj_valid.any(dim=-1)
    if hard:
        return (has_obj & (max_ratio > 1.0)).float()
    prob = torch.sigmoid((max_ratio - 1.0) / softness)
    return torch.where(has_obj, prob, torch.zeros_like(prob))


def hoi_critic_features(
    S_rob: tuple[torch.Tensor, ...],
    S_obj: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    obj_valid: torch.Tensor,
    obj_props: torch.Tensor,
    obj_goal_pos: torch.Tensor | None = None,
    obj_goal_R: torch.Tensor | None = None,
) -> torch.Tensor:
    """Privileged object features appended to Vm / Vfs critics."""
    base_feat = object_invariant_features(S_rob, S_obj, obj_valid, obj_props)
    if obj_goal_pos is None or obj_goal_R is None:
        return base_feat
    p_o, R_o, _, _ = S_obj
    Ht = yaw_mat(S_rob[1]).transpose(-1, -2).unsqueeze(1)
    mask = obj_valid.float().unsqueeze(-1)
    goal_dp = mv(Ht, obj_goal_pos - p_o) * mask
    goal_dR = mat_to_6d(mm(R_o.transpose(-1, -2), obj_goal_R)) * mask
    goal_feat = torch.cat((goal_dp, goal_dR), dim=-1).flatten(1)
    return torch.cat((base_feat, goal_feat), dim=-1)
