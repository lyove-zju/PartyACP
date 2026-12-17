"""Hindsight contact labeling (ACP paper, Table S5): label each step with the body's next new contact in the episode."""

from __future__ import annotations

import torch

from .layout import PROPRIO_HIST_STEPS, PROPRIO_STEP_DIM


def label_episode(
    contact_force_z: torch.Tensor,
    body_pos_w: torch.Tensor,
    base_pos_w: torch.Tensor,
    base_yaw: torch.Tensor,
    force_threshold: float = 1.0,
    min_segment: int = 10,
    horizon: int = 75,
    footprint: tuple[tuple[float, float], tuple[float, float]] = ((-0.8, 0.8), (-0.5, 0.5)),
    *,
    on_object: torch.Tensor | None = None,
    object_min_segment: int = 1,
) -> tuple[torch.Tensor, ...]:
    """contact_force_z (T, 9), body_pos_w (T, 9, 3), base_pos_w (T, 3), base_yaw (T,), all at 50 Hz. ``contact_force_z`` is the vertical contact force [N] (paper: |F_z| > 1 N).

    Returns target_pos (T, 9, 3) in the gravity-aligned, yaw-rotated, base-centered frame of each step and
    target_flag (T, 9). The target of step t is the position at the first contact onset in (t, t + horizon]."""
    T, nb = contact_force_z.shape
    dev = contact_force_z.device
    contact = contact_force_z.abs() > force_threshold
    # drop contact segments shorter than ``min_segment`` steps
    prev = torch.cat([torch.zeros_like(contact[:1]), contact[:-1]])
    if on_object is not None:
        # A planted foot can transfer directly from floor to box without an unloaded frame.
        prev[1:] &= on_object[1:] == on_object[:-1]
    start = contact & ~prev
    run_id = torch.cumsum(start.long(), dim=0) * contact  # 0 = no contact
    counts = torch.zeros(T + 1, nb, dtype=torch.long, device=dev).scatter_add_(0, run_id, torch.ones_like(run_id))
    minimum = min_segment if on_object is None else torch.where(on_object, object_min_segment, min_segment)
    onset = start & (counts.gather(0, run_id) >= minimum)
    # next onset strictly after t: reverse cumulative min over the onset indices
    idx = torch.arange(T, device=dev)[:, None].expand(T, nb)
    rc = torch.where(onset, idx, torch.full_like(idx, T)).flip(0).cummin(0).values.flip(0)
    nxt = torch.cat([rc[1:], torch.full_like(rc[:1], T)])  # (T, 9)
    exists = nxt <= idx + horizon
    exists &= nxt < T
    p_w = body_pos_w[nxt.clamp(max=T - 1), torch.arange(nb, device=dev)[None]]  # (T, 9, 3)
    d = p_w - base_pos_w[:, None]
    c, s = torch.cos(base_yaw)[:, None], torch.sin(base_yaw)[:, None]
    p_b = torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], dim=-1)
    (x0, x1), (y0, y1) = footprint
    flag = exists & (p_b[..., 0] >= x0) & (p_b[..., 0] <= x1) & (p_b[..., 1] >= y0) & (p_b[..., 1] <= y1)
    if on_object is not None:
        # Only terrain candidates are restricted to the scanner footprint.
        obj = exists & on_object[nxt.clamp(max=T - 1), torch.arange(nb, device=dev)[None]]
        flag |= obj
        return p_b * flag[..., None], flag, obj
    return p_b * flag[..., None], flag


def label_episode_hoi(
    contact_force_xyz: torch.Tensor,
    body_pos_w: torch.Tensor,
    base_pos_w: torch.Tensor,
    base_yaw: torch.Tensor,
    force_threshold: float = 1.0,
    min_segment: int = 10,
    horizon: int = 75,
    footprint: tuple[tuple[float, float], tuple[float, float]] = ((-0.8, 0.8), (-0.5, 0.5)),
    *,
    on_object: torch.Tensor | None = None,
    object_min_segment: int = 1,
) -> tuple[torch.Tensor, ...]:
    """3D contact-force hindsight labeling for movable-object HOI (``||F_xyz|| > force_threshold``).

    With on_object, return a third mask identifying future object contacts, including brief push impulses.
    """
    force_norm = contact_force_xyz.norm(dim=-1)  # (T, 9)
    return label_episode(
        contact_force_z=force_norm,
        body_pos_w=body_pos_w,
        base_pos_w=base_pos_w,
        base_yaw=base_yaw,
        force_threshold=force_threshold,
        min_segment=min_segment,
        horizon=horizon,
        footprint=footprint,
        on_object=on_object,
        object_min_segment=object_min_segment,
    )


def episode_success_reference(start_phase: float, end_phase: float) -> bool:
    """Reference-tracking episode is kept if it starts at the beginning and reaches the end of the motion."""
    return start_phase <= 0.1 and end_phase >= 0.9


def episode_success_goal(min_xy_dist_while_z_ok: float) -> bool:
    """Goal-reaching episode is kept if the base got within 0.5 m horizontally while within 0.1 m vertically."""
    return min_xy_dist_while_z_ok <= 0.5


class HindsightReplay:
    """GPU ring buffer of labeled planner samples."""

    # TODO: terrain-tile partitioning and quality-based eviction.
    shapes = dict(proprio=(PROPRIO_HIST_STEPS * PROPRIO_STEP_DIM,), goal=(3,), points=(187, 3), target_pos=(9, 3), target_flag=(9,))

    def __init__(self, capacity: int, device: str = "cpu"):
        self.capacity, self.device = capacity, device
        self.data = {k: torch.zeros(capacity, *s, dtype=torch.bool if k == "target_flag" else torch.float32, device=device) for k, s in self.shapes.items()}
        self.ptr, self.size = 0, 0

    def __len__(self) -> int:
        return self.size

    def add(self, batch: dict[str, torch.Tensor]) -> None:
        n = batch["proprio"].shape[0]
        if n > self.capacity:  # keep the newest ``capacity`` samples
            batch = {k: v[-self.capacity:] for k, v in batch.items()}
            n = self.capacity
        idx = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        for k, buf in self.data.items():
            buf[idx] = batch[k].to(self.device, buf.dtype)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, n: int) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (n,), device=self.device)
        return {k: v[idx] for k, v in self.data.items()}


class HoiHindsightReplay(HindsightReplay):
    """GPU ring buffer for ``HoiAttentionContactPlanner`` storing terrain points + K*M object surface points."""

    def __init__(self, capacity: int, num_obj_points: int, obj_pt_feat_dim: int = 9, device: str = "cpu", *, track_source=False):
        self.capacity, self.device = capacity, device
        self.shapes = dict(
            proprio=(PROPRIO_HIST_STEPS * PROPRIO_STEP_DIM,),
            goal=(3,),
            points=(187, 3),
            obj_points_feat=(num_obj_points, obj_pt_feat_dim),
            obj_points_pos=(num_obj_points, 3),
            obj_points_valid=(num_obj_points,),
            target_pos=(9, 3),
            target_flag=(9,),
        )
        if track_source:
            self.shapes["target_object"] = (9,)
        bool_keys = {"target_flag", "obj_points_valid", "target_object"}
        self.data = {
            k: torch.zeros(capacity, *s, dtype=torch.bool if k in bool_keys else torch.float32, device=device)
            for k, s in self.shapes.items()
        }
        self.ptr, self.size = 0, 0
