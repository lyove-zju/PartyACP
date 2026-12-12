"""Train the single-box ACP task and evaluate paired held-out reset seeds."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from pytorch_kinematics.mjcf import JOINT_TYPE_MAP

from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.acp.hoi_runner import AcpBoxRunner
from instinct_mj.tasks.acp.config.g1 import acp_tracking_cfg
from instinct_mj.tasks.acp.hoi_scene import box_goal_position
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg
from .check_hoi_box import make_subset
from .check_hoi_runner import TASK

EVAL_SEEDS = (101, 102, 103, 104, 105, 106, 107, 108)
EVAL_ENVS = 16


def make_env(num_envs, seed, *, task=TASK, match_box_starts=False, start_at_first_frame=False):
    cfg = load_env_cfg(task)
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.auto_reset = False
    cfg.sim.mujoco.iterations = cfg.sim.mujoco.ls_iterations = 50
    if match_box_starts:
        cfg.curriculum["episode_start"].params.update(mode="uniform", uniform_max_phase=0.2)
    if start_at_first_frame:
        cfg.curriculum["episode_start"].params["mode"] = "start"
    env = load_env_cls(task)(cfg=cfg, device="cuda:0")
    return env, InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")


def goal_direction(box):
    offset = torch.tensor(box.goal_offset_xy, device="cuda:0")
    return torch.nn.functional.normalize(offset, dim=0)


class MeasuredBoxRunner(AcpBoxRunner):
    """Report real transitions and completed episodes in training order."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.direction = goal_direction(self.box_cfg)
        self.episode_start_xy = self.box_state()[:, 0, :2].clone()
        self.metrics = torch.zeros(7, device=self.device)

    def before_reset(self, ctx, done, terminated, contact):
        super().before_reset(ctx, done, terminated, contact)
        length = self.unwrapped.episode_length_buf
        start = ctx["obj_s"][:, 0, :2]
        self.episode_start_xy = torch.where((length <= 1)[:, None], start, self.episode_start_xy)
        position = ctx["obj_s1"][:, 0, :3]
        progress = (position[:, :2] - self.episode_start_xy) @ self.direction
        goal_dist = (position - ctx["obj_goal"][:, 0]).norm(dim=-1)
        self.metrics += torch.stack((
            ctx["contact_obj"].any(-1).sum(),
            torch.full((), self.N, device=self.device),
            done.sum(),
            length[done].sum(),
            progress[done].sum(),
            (done & (progress >= 0.25)).sum(),
            (done & (goal_dist < 0.15)).sum(),
        ))

    def collect(self, steps, stats):
        super().collect(steps, stats)
        if self.it > 0 and (self.it + 1) % self.cfg["log_interval"] == 0:
            contact, total, done, length, progress, moved, placed = self.metrics.tolist()
            report = dict(iteration=self.it + 1, transitions=int(total), episodes=int(done),
                          contact_rate=contact / max(total, 1), episode_length_steps=length / max(done, 1),
                          goal_axis_displacement_cm=100 * progress / max(done, 1),
                          displacement_success=moved / max(done, 1), goal_success=placed / max(done, 1),
                          peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                          peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            print("[box train]", json.dumps(report), flush=True)
            with (Path(self.log_dir) / "train_metrics.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps(report) + "\n")
            self.metrics.zero_()


def train(args):
    env, vec = make_env(args.num_envs, 42)
    try:
        agent = load_instinct_rl_cfg(TASK).to_dict()
        agent.update(
            wm_only_iters=2, wm_batch=args.wm_batch, pi_batch=args.pi_batch, wm_batches=2,
            warmup_steps=64, buffer_steps=256, log_interval=10, save_interval=50, seed=42,
            wm_amp="bf16", object_velocity_gate=True, hoi_warm_start_wm=str(args.static_sidecar),
            hoi_warm_start_actor=str(args.static_actor) if args.static_actor is not None else "",
        )
        runner = MeasuredBoxRunner(vec, agent, log_dir=str(args.output), device="cuda:0")
        if args.resume is not None:
            runner.load(str(args.resume))
        runner.setup_training()
        if hasattr(runner, "static_actor_action_error"):
            transfer = dict(static_actor=str(args.static_actor), static_world_model=str(args.static_sidecar),
                            max_initial_action_error=runner.static_actor_action_error)
            (args.output / "actor_transfer.json").write_text(json.dumps(transfer, indent=2), encoding="utf-8")
        original = args.output / "model_0.pt"
        if not original.exists() and args.resume is None:
            runner.save(str(original))
        torch.cuda.reset_peak_memory_stats()
        runner.learn(args.iterations)
        peak = dict(allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
        (args.output / "torch_peak.json").write_text(json.dumps(peak, indent=2), encoding="utf-8")
        print("[box memory]", json.dumps(peak), flush=True)
    finally:
        env.close()


@torch.no_grad()
def evaluate(checkpoint, seed, *, include_speed=False):
    env, vec = make_env(EVAL_ENVS, seed)
    try:
        runner = AcpBoxRunner(vec, load_instinct_rl_cfg(TASK).to_dict(), device="cuda:0")
        runner.load(str(checkpoint))
        actor = runner.get_inference_policy()
        obs, _ = vec.reset()
        initial = runner.box_state()[:, 0, :3]
        goal = box_goal_position(env, runner.box_cfg)[:, 0]
        direction = goal_direction(runner.box_cfg)
        ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        lengths, progress, distances, contacts = (torch.zeros_like(ended, dtype=torch.float32) for _ in range(4))
        final_speed = torch.zeros_like(distances)
        for _ in range(env.max_episode_length + 2):
            obs, _, done, _ = vec.step(actor(obs))
            box_state = runner.box_state()[:, 0]
            position = box_state[:, :3]
            hit = (runner.box_contact_force().norm(dim=-1) > 1).any(-1)
            lengths += ~ended
            contacts += hit & ~ended
            new_end = done.bool() & ~ended
            progress[new_end] = (position[new_end, :2] - initial[new_end, :2]) @ direction
            distances[new_end] = (position[new_end] - goal[new_end]).norm(dim=-1)
            final_speed[new_end] = box_state[new_end, 7:9].norm(dim=-1)
            ended |= new_end
            if ended.all():
                break
            reset_ids = done.nonzero().flatten()
            if len(reset_ids):
                reset_obs, _ = vec.reset_envs(reset_ids)
                obs = torch.where(done.bool()[:, None], reset_obs, obs)
        if not ended.all():
            raise RuntimeError("Evaluation did not finish every first episode.")
        values = torch.stack((lengths, progress, distances, contacts, final_speed), -1).cpu()
        assert torch.isfinite(values).all()
        return values if include_speed else values[:, :4]
    finally:
        env.close()


def evaluate_checkpoints(output, iterations):
    results = {"seeds": EVAL_SEEDS, "envs_per_seed": EVAL_ENVS}
    for iteration in (0, iterations):
        per_seed = {seed: evaluate(output / f"model_{iteration}.pt", seed, include_speed=True) for seed in EVAL_SEEDS}
        length, progress, distance, contacts, speed = torch.cat(list(per_seed.values())).unbind(-1)
        placed = distance < 0.15
        results[str(iteration)] = dict(
            episodes=len(length), episode_length_steps=length.mean().item(),
            goal_axis_displacement_cm=100 * progress.mean().item(),
            final_goal_distance_cm=100 * distance.mean().item(),
            displacement_success=int((progress >= 0.25).sum()),
            goal_success=int(placed.sum()),
            low_speed_success=int((placed & (speed <= 0.15)).sum()),
            overshoots=int((progress >= 0.60).sum()),
            contact_rate=(contacts.sum() / length.sum()).item(),
            per_seed={str(seed): rows[:, :4].tolist() for seed, rows in per_seed.items()},
            final_speed_xy_m_s={str(seed): rows[:, 4].tolist() for seed, rows in per_seed.items()},
        )
        print("[box eval]", iteration, {k: v for k, v in results[str(iteration)].items() if not isinstance(v, dict)}, flush=True)
    (output / "eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("static_sidecar", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--wm-batch", type=int, default=256)
    parser.add_argument("--pi-batch", type=int, default=256)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--static-actor", type=Path, help="Flat ACP model_*.pt for zero-expanded actor and normalizer transfer")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.resume is None and not args.evaluate_only and (args.output / "model_0.pt").exists():
        parser.error("Output already has a training run. Use a fresh directory or --resume.")
    joint_types = {int(key): value for key, value in JOINT_TYPE_MAP.items()}
    JOINT_TYPE_MAP.clear()
    JOINT_TYPE_MAP.update(joint_types)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="acp-box-experiment-") as temp:
        subset = Path(temp)
        make_subset(args.dataset.expanduser().resolve(), subset)
        motion = acp_tracking_cfg.motion_reference_cfg.motion_buffers["TerrainMotion"]
        motion.path, motion.metadata_yaml = str(subset), str(subset / "metadata.yaml")
        if not args.evaluate_only:
            train(args)
        evaluate_checkpoints(args.output, args.iterations)


if __name__ == "__main__":
    main()
