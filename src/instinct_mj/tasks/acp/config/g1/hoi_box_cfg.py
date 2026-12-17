"""Single-box ACP task for the flat jogging reference tile."""

from dataclasses import dataclass, field

from instinct_mj.rl.acp.hoi_config import ACPHoiRunnerCfg
from instinct_mj.tasks.acp.hoi_scene import BOX_REWARD_WEIGHTS, AcpBoxCfg, add_acp_box_objective, configure_box_observation
from .acp_tracking_cfg import G1AcpTrackV1EnvCfg
from .rl_cfg import AcpDepthPolicyCfg, G1AcpTrackRunnerCfg


@dataclass(kw_only=True)
class G1AcpBoxEnvCfg(G1AcpTrackV1EnvCfg):
    box: AcpBoxCfg = field(default_factory=lambda: AcpBoxCfg(spawn_xy=(0.0, -0.65)))
    run_name: str = "g1AcpBoxV1"

    def configure_perception(self):
        super().configure_perception()
        configure_box_observation(self, self.box)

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


@dataclass(kw_only=True)
class G1AcpDepthBoxRunnerCfg(G1AcpBoxRunnerCfg):
    experiment_name: str = "g1AcpDepthBoxV1"
    policy: AcpDepthPolicyCfg = field(default_factory=AcpDepthPolicyCfg)
    wm_amp: str = "bf16"


@dataclass(kw_only=True)
class G1AcpBoxStage2RunnerCfg(G1AcpBoxRunnerCfg):
    """Continue a single-box Stage 1 checkpoint with the ACP Stage 2 schedule."""

    experiment_name: str = "g1AcpBoxStage2V1"
    contact_source: str = "mixed"
    train_planner: bool = True
    restart_iteration: bool = True
    wm_only_iters: int = 0
    eta_obs_start_iter: int = 1000
    eta_rew_start_iter: int = 3000
    eta_ann_iters: int = 4000
    planner_updates_per_iter: int = 1
    object_velocity_gate: bool = True
    decoupled_object_dynamics: bool = True
    object_contact_spheres: bool = True
    calibrate_contact_geometry: bool = True
    wm_amp: str = "bf16"


@dataclass(kw_only=True)
class G1AcpDepthBoxStage2RunnerCfg(G1AcpBoxStage2RunnerCfg):
    experiment_name: str = "g1AcpDepthBoxStage2V1"
    policy: AcpDepthPolicyCfg = field(default_factory=AcpDepthPolicyCfg)


@dataclass(kw_only=True)
class G1AcpBoxStage3RunnerCfg(G1AcpBoxStage2RunnerCfg):
    """Motion and object-goal critics on the same single-box trajectory."""

    experiment_name: str = "g1AcpBoxStage3V1"
    contact_source: str = "planner"
    vfs_lr: float = 1e-3
    vfs_warmup_iters: int = 500
    return_norm_momentum: float = .99
    box_goal_weight: float = .5


@dataclass(kw_only=True)
class G1AcpDepthBoxStage3RunnerCfg(G1AcpBoxStage3RunnerCfg):
    experiment_name: str = "g1AcpDepthBoxStage3V1"
    policy: AcpDepthPolicyCfg = field(default_factory=AcpDepthPolicyCfg)
