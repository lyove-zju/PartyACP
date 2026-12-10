"""Generate reproducible G1 push episodes and exact MuJoCo replay states."""

import argparse
import re
from pathlib import Path

import mujoco as mj
import numpy as np

from instinct_mj.assets.acp_g1 import get_acp_g1_spec
from instinct_mj.rl.acp.planner import CONTACT_LINKS
from instinct_mj.tasks.acp.config.g1.acp_tracking_cfg import G1_CFG
from instinct_mj.tasks.acp.hoi_scene import AcpBoxCfg

DECIMATION = 4
DT = 0.02
EPISODE_STEPS = 80
STATE_SPEC = mj.mjtState.mjSTATE_INTEGRATION


class PushSim:
    """Native MuJoCo with the ACP robot, PD gains and box on a fixed platform."""

    def __init__(self):
        self.box = AcpBoxCfg()
        spec = get_acp_g1_spec(simplified_collision=True)
        spec.option.timestep = DT / DECIMATION
        spec.option.iterations = spec.option.ls_iterations = 50
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=(3, 3, 0.1))
        self.platform_z = 0.64
        spec.worldbody.add_geom(
            name="platform", type=mj.mjtGeom.mjGEOM_BOX,
            pos=(0.55, -0.24, self.platform_z - 0.03), size=(0.33, 0.38, 0.03),
            friction=(0.6, 0.005, 0.0001),
        )
        spec.attach(self.box.spec(), prefix="hoi_", frame=spec.worldbody.add_frame())
        self.model = spec.compile()
        self.data = mj.MjData(self.model)
        self.joint_ids = np.flatnonzero(self.model.jnt_type == int(mj.mjtJoint.mjJNT_HINGE))
        self.names = [self.model.joint(int(j)).name for j in self.joint_ids]
        assert len(self.names) == 23
        self.qadr = self.model.jnt_qposadr[self.joint_ids]
        self.vadr = self.model.jnt_dofadr[self.joint_ids]
        self.limits = self.model.jnt_range[self.joint_ids]
        self.arm = np.array([i for i, n in enumerate(self.names) if n.startswith("right_shoulder") or n == "right_elbow_joint"])
        self.wrist = self.model.body("right_wrist_yaw_link").id
        self.box_geom = self.model.geom("hoi_surface").id
        box_joint = self.model.body("hoi_box").jntadr[0]
        self.box_qadr, self.box_vadr = self.model.jnt_qposadr[box_joint], self.model.jnt_dofadr[box_joint]
        self.links = {self.model.body(name).id: i for i, name in enumerate(CONTACT_LINKS)}
        self.stance = np.array([
            next((value for pattern, value in G1_CFG.init_state.joint_pos.items() if re.fullmatch(pattern, name)), 0)
            for name in self.names
        ])
        actuators = [
            next(cfg for cfg in G1_CFG.articulation.actuators if any(re.fullmatch(pat, name) for pat in cfg.target_names_expr))
            for name in self.names
        ]
        self.kp = np.array([cfg.stiffness for cfg in actuators])
        self.kd = np.array([cfg.damping for cfg in actuators])
        self.effort = np.array([cfg.effort_limit for cfg in actuators])
        self.state_size = mj.mj_stateSize(self.model, STATE_SPEC)

    def reset(self, box_xy):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.stance
        self.data.qpos[self.box_qadr:self.box_qadr + 7] = [*box_xy, self.platform_z + self.box.half_extents[2], 1, 0, 0, 0]
        mj.mj_forward(self.model, self.data)

    def snapshot(self):
        state = np.empty(self.state_size)
        mj.mj_getState(self.model, self.data, state, STATE_SPEC)
        return state

    def restore(self, state):
        mj.mj_setState(self.model, self.data, state, STATE_SPEC)
        mj.mj_forward(self.model, self.data)

    def state(self):
        qpos, qvel = self.data.qpos, self.data.qvel
        box_pose = qpos[self.box_qadr:self.box_qadr + 7]
        box_vel = qvel[self.box_vadr:self.box_vadr + 6]
        matrix = np.empty(9)
        mj.mju_quat2Mat(matrix, box_pose[3:])
        box_state = np.r_[box_pose, box_vel[:3], matrix.reshape(3, 3) @ box_vel[3:]]
        mj.mju_quat2Mat(matrix, qpos[3:7])
        robot = np.r_[qpos[:7], qvel[:3], matrix.reshape(3, 3) @ qvel[3:6], qpos[self.qadr], qvel[self.vadr]]
        return robot, box_state

    def arm_target(self, xyz, start):
        """Solve wrist positions on the initial stance using the native Jacobian."""
        target = start.copy()
        jac = np.zeros((3, self.model.nv))
        for _ in range(40):
            self.data.qpos[self.qadr] = target
            mj.mj_kinematics(self.model, self.data)
            mj.mj_comPos(self.model, self.data)
            err = xyz - self.data.xpos[self.wrist]
            if np.linalg.norm(err) < 0.001:
                break
            mj.mj_jacBody(self.model, self.data, jac, None, self.wrist)
            arm_jac = jac[:, self.vadr[self.arm]]
            shift = arm_jac.T @ np.linalg.solve(arm_jac @ arm_jac.T + 0.002 * np.eye(3), err)
            target[self.arm] += np.clip(shift, -0.18, 0.18)
            target = np.clip(target, self.limits[:, 0], self.limits[:, 1])
        return target

    def step(self, action):
        # The action is a PD target in radians. Pelvis support makes short,
        # untrained trajectories repeatable while leaving the base dynamic.
        data = self.data
        force = np.zeros(len(CONTACT_LINKS))
        wrench = np.zeros(6)
        for _ in range(DECIMATION):
            torque = self.kp * (action - data.qpos[self.qadr]) - self.kd * data.qvel[self.vadr]
            data.qfrc_applied[self.vadr] = np.clip(torque, -self.effort, self.effort)
            data.qfrc_applied[:3] = 2100 * (self.model.qpos0[:3] - data.qpos[:3]) - 150 * data.qvel[:3]
            data.qfrc_applied[3:6] = -800 * data.qpos[4:7] - 35 * data.qvel[3:6]
            mj.mj_step(self.model, data)
            for i, contact in enumerate(data.contact):
                geom1, geom2 = contact.geom
                if self.box_geom not in (geom1, geom2):
                    continue
                other = geom2 if geom1 == self.box_geom else geom1
                link = self.links.get(self.model.geom_bodyid[other])
                if link is not None:
                    mj.mj_contactForce(self.model, data, i, wrench)
                    force[link] = max(force[link], np.linalg.norm(wrench[:3]))
        return force


def phase_labels(contact):
    """0 free, 1 onset, 2 interior of contact run, 3 release."""
    phase = np.zeros(contact.shape, dtype=np.uint8)
    phase[contact] = 2
    previous = np.r_[False, contact[:-1]]
    phase[contact & ~previous] = 1
    phase[~contact & previous] = 3
    return phase


def collect(episodes: int, output: Path, seed: int):
    if episodes < 60 or episodes > 100 or episodes % 5:
        raise ValueError("Choose 60–100 episodes, divisible by five for an exact 80/20 split.")
    sim = PushSim()
    rng = np.random.default_rng(seed)
    rollouts = []
    for ep in range(episodes):
        control = ep % 5 == 4
        direction = (-1, 0, 1)[(ep // 5 + ep % 5) % 3]
        amplitude = (0.13, 0.18, 0.23, 0.28)[ep % 5] if not control else 0.18
        y = -0.245 + rng.uniform(-0.014, 0.014)
        x = 0.36 + rng.uniform(-0.02, 0.02)
        spawn = (x + (0.35 if control else 0.0), y)
        sim.reset(spawn)
        wrist_height = 0.82 + rng.uniform(-0.014, 0.014)
        approach = np.array([x - 0.26, y, wrist_height])
        start = sim.arm_target(approach, sim.stance)
        targets = []
        for t in range(EPISODE_STEPS):
            progress = np.interp(t, [0, 10, 50, 58, 76, 79], [0, 0, 1, 1, 0, 0])
            tip = approach + progress * np.array([amplitude, direction * 0.09, 0])
            targets.append(sim.arm_target(tip, start if not targets else targets[-1]))
        sim.reset(spawn)
        sim.data.qpos[sim.qadr] = start
        mj.mj_forward(sim.model, sim.data)
        states, forces, snapshots = [sim.state()], [], []
        for action in targets:
            snapshots.append(sim.snapshot())
            forces.append(sim.step(action))
            states.append(sim.state())
        robot, box = map(np.stack, zip(*states))
        force = np.stack(forces)
        phase = phase_labels((force > 1).any(axis=-1))
        rollouts.append((robot, box, targets, force, snapshots, phase))
    arrays = {key: np.stack(items) for key, items in zip(("robot", "box", "action", "force", "snapshot", "phase"), zip(*rollouts))}
    # Each block of five contains one control. Split contacts and controls separately.
    control_ids = np.arange(4, episodes, 5)
    push_ids = np.setdiff1d(np.arange(episodes), control_ids)
    rng.shuffle(control_ids)
    rng.shuffle(push_ids)
    validation = np.sort(np.r_[control_ids[:int(len(control_ids)*0.2)], push_ids[:int(len(push_ids)*0.2)]])
    train = np.setdiff1d(np.arange(episodes), validation)
    assert len(validation) == episodes // 5
    for ids in (train, validation):
        counts = np.bincount(arrays["phase"][ids].ravel(), minlength=4)
        print("episodes", len(ids), "phase counts", counts.tolist(), "box max x displacement",
              float(np.max(np.ptp(arrays["box"][ids, :, 0], axis=1))))
        assert (counts > 0).all(), counts
    assert not (arrays["force"][control_ids] > 1).any(), "Control episodes touched the box."
    assert all(np.isfinite(a).all() for a in arrays.values())
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays, train=train, validation=validation, controls=control_ids, box_props=sim.box.properties)
    print(f"Saved {episodes} episodes / {episodes * EPISODE_STEPS} transitions to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episodes", type=int, default=75)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    collect(args.episodes, args.output, args.seed)
