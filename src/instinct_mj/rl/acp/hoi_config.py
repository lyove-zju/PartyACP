"""Runner configuration for multi-object HOI extension on ACP + SuperMimic."""

from __future__ import annotations

from dataclasses import dataclass

from .config import ACPRunnerCfg


@dataclass(kw_only=True)
class ACPHoiRunnerCfg(ACPRunnerCfg):
    """Extends ``ACPRunnerCfg`` with multi-object world model, dual-stream planner, and HOI reward weights."""

    # ---- multi-object capacity & geometry ----
    max_objects: int = 4
    """Maximum number of movable rigid-body objects K tracked simultaneously per environment."""
    obj_points_per_face: int = 6
    """Surface samples per box face for HoiAttentionContactPlanner (total M = 6 * obj_points_per_face)."""
    obj_prop_dim: int = 5
    """Per-object static property vector dim: half_extents(3) + mass(1) + friction(1)."""

    # ---- world model HOI losses & warm start ----
    obj_wm_loss_weight: float = 1.0
    """Weight of ``hoi_object_wm_loss`` relative to robot generalized-coordinate WM loss."""
    obj_contact_loss_weight: float = 0.5
    """Weight of the 9-link object-contact BCE head in the world-model update."""
    object_velocity_gate: bool = False
    """Gate object increments with the predicted contact and the current object speed."""
    decoupled_object_dynamics: bool = False
    """Separate object-only free motion from contact increments. Takes precedence over object_velocity_gate."""
    hoi_warm_start_wm: str = ""
    """Optional path to a static-terrain ACP sidecar checkpoint for zero-init warm start of MultiObjectWorldModel."""
    hoi_warm_start_actor: str = ""
    """Optional flat ACP model_*.pt checkpoint. Expand the actor and policy normalization for the box observation."""

    # ---- HOI reward weights (Stage 1/2 tracking & Stage 3 goal reaching) ----
    w_track_obj_pos: float = 2.5
    w_track_obj_ori: float = 1.5
    w_track_obj_vel: float = 1.0
    w_track_obj_ang_vel: float = 0.5
    w_move_obj2goal: float = 30.0
    w_place_obj_at_goal: float = 20.0

    # ---- 3D contact hindsight labeling ----
    hoi_contact_force_threshold: float = 1.0
    """3D contact force norm ||F_xyz|| threshold [N] for HOI hindsight contact onset detection."""
