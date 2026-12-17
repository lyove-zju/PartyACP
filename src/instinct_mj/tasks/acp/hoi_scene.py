"""Opt-in movable box for a flat ACP terrain tile."""

from dataclasses import dataclass

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.envs.mdp import reset_root_state_uniform
from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from instinct_mj.rl.acp.hoi_mdp import object_goal_motion
from instinct_mj.rl.acp.hoi_world_model import OBJ_FEAT_DIM, object_invariant_features, unflatten_object_state
from instinct_mj.rl.acp.planner import CONTACT_LINKS
from instinct_mj.rl.supermimic.rotations import mv, quat_to_mat, yaw_mat
from .acp_env_cfg import AcpTrackEnvCfg

BOX_ENTITY = "hoi_box"
BOX_CONTACT_SENSOR = "hoi_box_contact"
BOX_POINT_SENSOR = "hoi_box_contact_points"
BOX_OBSERVATION_DIM = OBJ_FEAT_DIM + 5 + 3
BOX_REWARD_WEIGHTS = {"move_obj2goal": 15.0, "place_obj_at_goal": 20.0, "stop_obj_at_goal": 20.0}
BOX_REWARD_NAMES = tuple(BOX_REWARD_WEIGHTS)
BOX_STOP_SIGMA = 0.45  # Training reward only. Evaluation still uses 0.15 m/s.


@dataclass(frozen=True)
class AcpBoxCfg:
    """Box dimensions and spawn location relative to a flat tile's origin."""

    half_extents: tuple[float, float, float] = (0.16, 0.16, 0.16)
    mass: float = 3.0
    friction: float = 0.6
    spawn_xy: tuple[float, float] = (0.95, -0.5)
    ground_z: float = 0.0
    goal_offset_xy: tuple[float, float] = (0.0, -0.45)

    @property
    def properties(self) -> tuple[float, ...]:
        return (*self.half_extents, self.mass, self.friction)

    def spec(self) -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name="box")
        body.add_freejoint()
        body.add_geom(
            name="surface",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=self.half_extents,
            mass=self.mass,
            friction=(self.friction, 0.005, 0.0001),
            group=2,
            rgba=(0.75, 0.45, 0.2, 1.0),
        )
        return spec


def add_acp_box(cfg: AcpTrackEnvCfg, box: AcpBoxCfg) -> None:
    """Add one free body, a separate box contact sensor, and a per-env reset."""
    if BOX_ENTITY in cfg.scene.entities:
        raise ValueError(f"Scene already contains {BOX_ENTITY!r}")
    cfg.scene.entities[BOX_ENTITY] = EntityCfg(
        spec_fn=box.spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(*box.spawn_xy, box.ground_z + box.half_extents[2]),
        ),
    )
    cfg.scene.sensors += (
        ContactSensorCfg(
            name=BOX_CONTACT_SENSOR,
            primary=ContactMatch(mode="body", pattern=CONTACT_LINKS, entity="robot"),
            secondary=ContactMatch(mode="geom", pattern="surface", entity=BOX_ENTITY),
            secondary_policy="error",
            fields=("force",),
            reduce="netforce",
            history_length=cfg.decimation,
        ),
        ContactSensorCfg(
            name=BOX_POINT_SENSOR,
            primary=ContactMatch(mode="body", pattern=CONTACT_LINKS, entity="robot"),
            secondary=ContactMatch(mode="geom", pattern="surface", entity=BOX_ENTITY),
            secondary_policy="error",
            fields=("found", "force", "pos"),
            reduce="maxforce",
            num_slots=1,
        ),
    )
    cfg.events["reset_hoi_box"] = EventTermCfg(
        mode="reset",
        func=reset_root_state_uniform,
        params={"asset_cfg": SceneEntityCfg(BOX_ENTITY), "pose_range": {}},
    )


def box_goal_position(env, box: AcpBoxCfg):
    x, y = box.spawn_xy
    dx, dy = box.goal_offset_xy
    origins = env.scene.env_origins
    local = origins.new_tensor((x + dx, y + dy, box.ground_z + box.half_extents[2]))
    return (origins + local).unsqueeze(1)


def box_state_from_scene(env):
    data = env.scene[BOX_ENTITY].data
    return torch.cat((data.root_link_pose_w, data.root_link_vel_w), dim=-1).unsqueeze(1)


def box_observation(robot, obj, valid, props, goal):
    state = object_invariant_features(robot, obj, valid, props)
    pelvis_yaw_t = yaw_mat(robot[1]).transpose(-1, -2).unsqueeze(1)
    goal_rel = mv(pelvis_yaw_t, goal - obj[0]) * valid.unsqueeze(-1)
    return torch.cat((state, goal_rel.flatten(1)), dim=-1)


def observe_box(env, box: AcpBoxCfg):
    robot = env.scene["robot"].data
    obj = unflatten_object_state(box_state_from_scene(env))
    p, R = robot.root_link_pos_w, quat_to_mat(robot.root_link_quat_w)
    valid = torch.ones_like(obj[0][..., 0], dtype=torch.bool)
    props = p.new_tensor(box.properties).expand(env.num_envs, 1, -1)
    return box_observation((p, R), obj, valid, props, box_goal_position(env, box))


def box_rewards(obj, goal, valid, *, hard=False):
    """Keep a position gradient at high speed and reward braking near the goal."""
    position, _, velocity, _ = obj
    move, _, _ = object_goal_motion(position, velocity, goal, xy_thresh=0.15, v_cap=0.7, hard=hard)
    distance_sq = (position[..., :2] - goal[..., :2]).square().sum(-1)
    speed_sq = velocity[..., :2].square().sum(-1)
    place = torch.exp(-distance_sq / 0.25**2)
    stop = place * torch.exp(-speed_sq / BOX_STOP_SIGMA**2)
    weights = valid.float() / valid.sum(-1, keepdim=True).clamp_min(1)
    return {
        "move_obj2goal": (move * weights).sum(-1),
        "place_obj_at_goal": (place * weights).sum(-1),
        "stop_obj_at_goal": (stop * weights).sum(-1),
    }


def reward_box(env, box: AcpBoxCfg, term: str):
    obj = unflatten_object_state(box_state_from_scene(env))
    valid = torch.ones_like(obj[0][..., 0], dtype=torch.bool)
    return box_rewards(obj, box_goal_position(env, box), valid, hard=True)[term]


def configure_box_observation(cfg: AcpTrackEnvCfg, box: AcpBoxCfg) -> None:
    """Only the heightmap baseline observes the object state and relative goal."""
    policy = cfg.observations["policy"].terms
    if cfg.tracker_perception == "depth":
        policy.pop(BOX_ENTITY, None)
    else:
        policy[BOX_ENTITY] = ObservationTermCfg(func=observe_box, params={"box": box})


def add_acp_box_objective(cfg: AcpTrackEnvCfg, box: AcpBoxCfg) -> None:
    add_acp_box(cfg, box)
    configure_box_observation(cfg, box)
    for name, weight in BOX_REWARD_WEIGHTS.items():
        cfg.rewards["rewards"][name] = RewardTermCfg(func=reward_box, params={"box": box, "term": name}, weight=weight)
