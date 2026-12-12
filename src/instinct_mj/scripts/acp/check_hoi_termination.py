"""Count pre-reset termination flags on paired flat and single-box rollouts."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import torch
from pytorch_kinematics.mjcf import JOINT_TYPE_MAP

from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.supermimic.rotations import quat_to_mat
from instinct_mj.tasks.acp.config.g1 import acp_tracking_cfg
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls
from .check_hoi_box import make_subset
from .train_hoi_box_experiment import EVAL_ENVS, EVAL_SEEDS

FLAT_TASK = "Instinct-ACP-Track-G1-v1"
BOX_TASK = "Instinct-ACP-Box-Track-G1-v1"
TRACKING = {"base_xy_too_far", "foot_pos_too_far"}
BALANCE = {"base_pos_too_far", "base_pg_too_far", "contact_violation"}


@torch.no_grad()
def evaluate(task, checkpoint, seed, ignore_tracking):
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = EVAL_ENVS
    cfg.seed = seed
    cfg.auto_reset = False
    cfg.sim.mujoco.iterations = cfg.sim.mujoco.ls_iterations = 50
    cfg.curriculum["episode_start"].params.update(mode="uniform", uniform_max_phase=0.2)
    if ignore_tracking:
        for name in TRACKING:
            cfg.terminations.pop(name)
    env = load_env_cls(task)(cfg=cfg, device="cuda:0")
    try:
        vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
        runner = load_runner_cls(task)(vec, load_instinct_rl_cfg(task).to_dict(), device="cuda:0")
        runner.load(str(checkpoint))
        actor = runner.get_inference_policy()
        obs, _ = vec.reset()
        device = env.device
        ended = torch.zeros(EVAL_ENVS, dtype=torch.bool, device=device)
        ever_box_contact = torch.zeros_like(ended)
        names = tuple(env.termination_manager.active_terms)
        robot = env.scene["robot"].data
        results = []
        for step in range(1, env.max_episode_length + 3):
            obs, _, done, _ = vec.step(actor(obs))
            fresh = (done.bool() & ~ended).nonzero().flatten()
            if task == BOX_TASK:
                ever_box_contact |= (runner.box_contact_force().norm(dim=-1) > 1).any(-1)
            if len(fresh):
                flags = torch.stack([env.termination_manager.get_term(name)[fresh] for name in names], dim=-1)
                assert flags.any(-1).all(), "A completed episode has no recorded termination."
                height = (robot.root_link_pos_w[fresh, 2] - env.scene.env_origins[fresh, 2]).cpu().tolist()
                upright = quat_to_mat(robot.root_link_quat_w[fresh])[..., 2, 2]
                tilt = torch.rad2deg(upright.clamp(-1, 1).acos()).cpu().tolist()
                for index, active, z, angle, touched in zip(
                    fresh.tolist(), flags.cpu().tolist(), height, tilt, ever_box_contact[fresh].tolist(),
                ):
                    results.append(dict(seed=seed, env=index, steps=step,
                                        triggered=[name for name, enabled in zip(names, active) if enabled],
                                        pelvis_height_m=z, pelvis_tilt_deg=angle,
                                        box_contact=bool(touched) if task == BOX_TASK else None))
                ended[fresh] = True
            if ended.all():
                assert len(results) == EVAL_ENVS
                return results
            reset_ids = done.nonzero().flatten()
            if len(reset_ids):
                reset_obs, _ = vec.reset_envs(reset_ids)
                obs = torch.where(done.bool()[:, None], reset_obs, obs)
        raise RuntimeError("Some first episodes did not finish.")
    finally:
        env.close()


def summarize(episodes):
    terms = Counter(t for ep in episodes for t in ep["triggered"])
    combinations = Counter(" + ".join(ep["triggered"]) for ep in episodes)
    tracking_only = [ep for ep in episodes if set(ep["triggered"]) <= TRACKING]
    balance = [ep for ep in episodes if BALANCE.intersection(ep["triggered"])]

    def physical_state(rows):
        return {
            key: torch.tensor([ep[key] for ep in rows]).quantile(torch.tensor([0.1, 0.5, 0.9])).tolist()
            for key in ("pelvis_height_m", "pelvis_tilt_deg")
        } if rows else None

    return dict(
        episodes=len(episodes), mean_steps=sum(ep["steps"] for ep in episodes) / len(episodes),
        terms=terms, combinations=combinations, tracking_only=len(tracking_only), balance=len(balance),
        tracking_only_p10_p50_p90=physical_state(tracking_only), balance_p10_p50_p90=physical_state(balance),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("flat_checkpoint", type=Path)
    parser.add_argument("box_checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--box-without-tracking", action="store_true")
    args = parser.parse_args()
    joint_types = {int(key): value for key, value in JOINT_TYPE_MAP.items()}
    JOINT_TYPE_MAP.clear()
    JOINT_TYPE_MAP.update(joint_types)
    with tempfile.TemporaryDirectory(prefix="acp-termination-") as temp:
        subset = Path(temp)
        make_subset(args.dataset.expanduser().resolve(), subset)
        motion = acp_tracking_cfg.motion_reference_cfg.motion_buffers["TerrainMotion"]
        motion.path, motion.metadata_yaml = str(subset), str(subset / "metadata.yaml")
        configs = [
            ("flat", FLAT_TASK, args.flat_checkpoint, False),
            ("box", BOX_TASK, args.box_checkpoint, False),
        ]
        if args.box_without_tracking:
            configs = [("box_without_tracking", BOX_TASK, args.box_checkpoint, True)]
        results = dict(seeds=EVAL_SEEDS, envs_per_seed=EVAL_ENVS)
        for key, task, checkpoint, ignore in configs:
            episodes = [row for seed in EVAL_SEEDS for row in evaluate(task, checkpoint, seed, ignore)]
            summary = summarize(episodes)
            print("[termination audit]", key, json.dumps(summary), flush=True)
            results[key] = dict(checkpoint=str(checkpoint), summary=summary, episodes=episodes)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
