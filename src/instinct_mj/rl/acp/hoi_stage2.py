"""Box-aware contact planning and per-episode hindsight in the scanner's estimated yaw frame."""

import warnings

import torch

from instinct_mj.rl.supermimic.rotations import axis_angle_to_mat
from .hindsight import episode_success_reference, label_episode_hoi
from .hoi_planner import hoi_planner_loss
from .hoi_world_model import sample_box_surface_points, transform_object_surface_points
from .stage2 import PlannerTrainer


class BoxSurface:
    """A single fixed box template shared across real, replay and imagined states."""

    def __init__(self, half_extents, points_per_face):
        if points_per_face < 1:
            raise ValueError("At least one surface point per face is required.")
        self.points, self.normals = sample_box_surface_points(half_extents, points_per_face)
        self.axis = half_extents.new_tensor([0., 0., 1.])

    def __call__(self, pose, obj, valid):
        position, yaw = pose
        rotation = axis_angle_to_mat(self.axis, yaw)
        shape = (*valid.shape, -1, 3)
        return transform_object_surface_points(
            (position, rotation), obj, self.points.expand(shape), self.normals.expand(shape), valid,
        )


def merge_contacts(terrain, box, fresh, threshold):
    """Select the larger simultaneous net force, retaining its solver point and contact source."""
    tf, tp, terrain_found = terrain
    bf, bp, box_found = box
    tn = torch.where(terrain_found, tf.norm(dim=-1), 0.)
    bn = torch.where(box_found, bf.norm(dim=-1), 0.)
    active = (torch.maximum(tn, bn) > threshold) & ~fresh[:, None]
    on_box = active & (bn > tn)
    force = torch.where(on_box[..., None], bf, tf)
    point = torch.where(on_box[..., None], bp, tp)
    return (torch.where(active[..., None], force, 0.), on_box), torch.where(active[..., None], point, 0.)


class HoiEpisodeRecorder:
    """Bounded per-env storage. Preserve pre-action inputs and never label across a reset."""

    def __init__(self, num_envs, steps, device):
        if steps < 1:
            raise ValueError("Recorder capacity must be positive.")
        self.steps = steps
        self.overflow_episodes = 0
        self.rows = torch.arange(num_envs, device=device)
        self.count = torch.zeros_like(self.rows)
        self.data = {}

    def step(self, **values):
        if not self.data:
            for name, value in values.items():
                dtype = torch.float16 if name in ("proprio", "points", "goal") else value.dtype
                self.data[name] = torch.empty(len(self.rows), self.steps + 1, *value.shape[1:], device=value.device, dtype=dtype)
        # The spare slot absorbs overflow without corrupting the contiguous prefix or syncing the GPU every step.
        t = self.count.clamp_max(self.steps)
        for name, buf in self.data.items():
            buf[self.rows, t] = values[name].to(buf.dtype)
        self.count += 1

    def finish(self, ids, replay, *, success_only, threshold, object_min_segment):
        lengths = self.count[ids]
        phases = self.data["phase"]
        info = torch.stack((ids, lengths, phases[ids, 0], phases[ids, (lengths - 1).clamp(0, self.steps)]), -1).tolist()
        overflow = sum(length > self.steps for _, length, _, _ in info)
        if overflow:
            self.overflow_episodes += overflow
            warnings.warn(f"Dropping {overflow} HOI episodes longer than {self.steps} frames.", RuntimeWarning, stacklevel=2)
        episodes = samples = 0
        for row, length, start, end in info:
            if not 0 < length <= self.steps:
                continue
            if success_only and not episode_success_reference(start, end):
                continue
            batch = {name: value[int(row), :int(length)] for name, value in self.data.items()}
            pos, valid, source = label_episode_hoi(
                batch["force"], batch["contact"], batch["pelvis"], batch["yaw"], force_threshold=threshold,
                on_object=batch["on_object"], object_min_segment=object_min_segment,
            )
            batch.update(target_pos=pos, target_flag=valid, target_object=source)
            replay.add({key: batch[key] for key in replay.shapes})
            episodes += 1
            samples += int(length)
        self.count[ids] = 0
        return episodes, samples


class HoiPlannerTrainer(PlannerTrainer):
    def batch_loss(self, batch, sl, valid_batch):
        points = batch["points"][sl]
        valid = batch["obj_points_valid"][sl]
        out = self.planner.forward_hoi(batch["proprio"][sl], batch["goal"][sl], points, batch["obj_points_feat"][sl], valid)
        flags = batch["target_flag"][sl]
        loss, parts = hoi_planner_loss(
            out, points, batch["obj_points_pos"][sl], valid, batch["target_pos"][sl], flags,
            affordance_norm=valid_batch, occupancy_weight=1. / self.sub_batches,
        )
        # PlannerTrainer sums affordance contributions and averages the other metrics.
        parts["occupancy"] *= self.sub_batches
        parts["occ_acc"] = ((out["occ_logit"] > 0) == flags).float().mean()
        parts.pop("loss")
        return loss, parts
