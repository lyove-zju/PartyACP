"""Collect single-box transitions through the ACP runner's existing reset hooks."""

import torch

from instinct_mj.tasks.acp.hoi_scene import BOX_CONTACT_SENSOR, BOX_ENTITY, AcpBoxCfg, box_state_from_scene
from .buffer import ACPReplayBuffer
from .planner import CONTACT_LINKS
from .runner import ACPRunner


class AcpBoxCollector(ACPRunner):
    """Reuse the real ACP rollout for data collection with a single box."""

    def __init__(self, *args, box_cfg: AcpBoxCfg, **kwargs):
        super().__init__(*args, **kwargs)
        self.box = self.unwrapped.scene[BOX_ENTITY]
        self.box_sensor = self.unwrapped.scene[BOX_CONTACT_SENSOR]
        names = [name.rsplit("/", 1)[-1] for name in self.box_sensor.primary_names]
        self.box_contact_order = [names.index(link) for link in CONTACT_LINKS]
        self.box_valid = torch.ones((self.N, 1), dtype=torch.bool, device=self.device)
        self.box_props = torch.tensor(box_cfg.properties, device=self.device).expand(self.N, 1, -1)

    def make_buffer(self) -> ACPReplayBuffer:
        return ACPReplayBuffer(self.cfg["buffer_steps"], self.N, self.device, depth_spec=self.depth_spec, max_objects=1)

    def box_state(self) -> torch.Tensor:
        return box_state_from_scene(self.unwrapped)

    def box_contact_force(self) -> torch.Tensor:
        """World force at the strongest substep for each ACP contact link."""
        history = self.box_sensor.data.force_history[:, self.box_contact_order]
        strongest = history.square().sum(-1).argmax(-1)
        return history.gather(2, strongest[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)

    def step_context(self) -> dict:
        return {"obj_s": self.box_state(), "obj_valid": self.box_valid, "obj_props": self.box_props}

    def before_reset(self, ctx: dict, done: torch.Tensor, terminated: torch.Tensor, contact: torch.Tensor) -> None:
        ctx["obj_s1"] = self.box_state()
        threshold = self.cfg.get("hoi_contact_force_threshold", self.reader.contact_threshold)
        ctx["contact_obj"] = (self.box_contact_force().norm(dim=-1) > threshold).float()

    def buffer_fields(self, ctx: dict) -> dict:
        return ctx

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        raise RuntimeError("AcpBoxCollector only collects rollouts. HOI model and policy updates require a HOI runner.")
