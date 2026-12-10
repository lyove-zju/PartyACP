"""Opt-in movable box for a flat ACP terrain tile."""

from dataclasses import dataclass

import mujoco
from mjlab.entity import EntityCfg
from mjlab.envs.mdp import reset_root_state_uniform
from mjlab.managers import EventTermCfg, SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from instinct_mj.rl.acp.planner import CONTACT_LINKS
from .acp_env_cfg import AcpTrackEnvCfg

BOX_ENTITY = "hoi_box"
BOX_CONTACT_SENSOR = "hoi_box_contact"


@dataclass(frozen=True)
class AcpBoxCfg:
    """Box dimensions and spawn location relative to a flat tile's origin."""

    half_extents: tuple[float, float, float] = (0.16, 0.16, 0.16)
    mass: float = 3.0
    friction: float = 0.6
    spawn_xy: tuple[float, float] = (0.95, -0.5)
    ground_z: float = 0.0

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
    )
    cfg.events["reset_hoi_box"] = EventTermCfg(
        mode="reset",
        func=reset_root_state_uniform,
        params={"asset_cfg": SceneEntityCfg(BOX_ENTITY), "pose_range": {}},
    )
