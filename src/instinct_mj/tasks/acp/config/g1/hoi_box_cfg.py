"""Single-box ACP task for the flat jogging reference tile."""

from dataclasses import dataclass, field

from instinct_mj.rl.acp.hoi_config import ACPHoiRunnerCfg
from instinct_mj.tasks.acp.hoi_scene import BOX_REWARD_WEIGHTS, AcpBoxCfg, add_acp_box_objective
from .acp_tracking_cfg import G1AcpTrackV1EnvCfg
from .rl_cfg import G1AcpTrackRunnerCfg


@dataclass(kw_only=True)
class G1AcpBoxEnvCfg(G1AcpTrackV1EnvCfg):
    box: AcpBoxCfg = field(default_factory=lambda: AcpBoxCfg(spawn_xy=(0.0, -0.65)))
    run_name: str = "g1AcpBoxV1"

    def __post_init__(self):
        super().__post_init__()
        add_acp_box_objective(self, self.box)
        for name in ("base_xy_too_far", "foot_pos_too_far"):
            self.terminations[name].params["distance_threshold"] = 0.75
        self.curriculum["episode_start"].params.update(mode="uniform", uniform_max_phase=0.2)


@dataclass(kw_only=True)
class G1AcpBoxRunnerCfg(G1AcpTrackRunnerCfg, ACPHoiRunnerCfg):
    experiment_name: str = "g1AcpBoxV1"
    max_objects: int = 1
    w_move_obj2goal: float = BOX_REWARD_WEIGHTS["move_obj2goal"]
    w_place_obj_at_goal: float = BOX_REWARD_WEIGHTS["place_obj_at_goal"]
    w_stop_obj_at_goal: float = BOX_REWARD_WEIGHTS["stop_obj_at_goal"]
    cuda_graph_wm: bool = False
    cuda_graph_policy: bool = False
    compile: bool = False
    compile_policy: bool = False
    checkpoint_imagination: bool = False
