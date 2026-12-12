"""Run the single-box ACP task and verify real collection and 32-step BPTT."""

import argparse
import tempfile
from pathlib import Path

import torch

from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.tasks.acp.config.g1 import acp_tracking_cfg
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls
from .check_hoi_box import make_subset

TASK = "Instinct-ACP-Box-Track-G1-v1"


def check_runner(subset, log_dir, warm_start, num_envs, iterations, wm_amp):
    motion = acp_tracking_cfg.motion_reference_cfg.motion_buffers["TerrainMotion"]
    motion.path, motion.metadata_yaml = str(subset), str(subset / "metadata.yaml")
    cfg = load_env_cfg(TASK)
    cfg.seed = 42
    cfg.scene.num_envs = num_envs
    cfg.sim.mujoco.iterations = cfg.sim.mujoco.ls_iterations = 50
    env = load_env_cls(TASK)(cfg=cfg, device="cuda:0")
    try:
        vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
        agent = load_instinct_rl_cfg(TASK).to_dict()
        agent.update(
            wm_only_iters=2, wm_batch=64, pi_batch=32, wm_batches=2, warmup_steps=64,
            buffer_steps=256, log_interval=1, seed=42, wm_amp=wm_amp,
            object_velocity_gate=True, hoi_warm_start_wm=str(warm_start),
        )
        runner = load_runner_cls(TASK)(vec, agent, log_dir=str(log_dir), device="cuda:0")
        runner.setup_training()
        print(f"[hoi smoke] horizon={runner.horizon}, actor_obs={runner.policy_obs_dim}, wm_in={runner.wm.in_dim}", flush=True)
        assert runner.horizon == 32

        models = {"world_model": runner.wm, "actor": runner.ac.actor, "critic": runner.critic}
        before = {name: [p.detach().cpu().clone() for p in model.parameters()] for name, model in models.items()}
        runner.learn(iterations)
        for name, model in models.items():
            after = [p.detach().cpu() for p in model.parameters()]
            delta = max((p - q).abs().max().item() for p, q in zip(after, before[name]))
            assert all(torch.isfinite(p).all() for p in after) and delta > 0, name
            print(f"[hoi smoke] {name} parameter max delta={delta:.7g}")

        starts, history = runner.sample_valid_starts(agent["pi_batch"])
        imagined = runner._imagine(starts, history)
        reward, _, _, _ = runner.imagination_aux_objective(imagined)
        action_grad, = torch.autograd.grad(reward.sum(), imagined["As"][0])
        assert torch.isfinite(action_grad).all() and action_grad.norm() > 0
        replay = runner.buffer
        contacts = replay.data["contact_obj"][:replay.size].bool().any(-1)
        assert contacts.any(), "The smoke run collected no robot-box contact."
        assert torch.isfinite(replay.data["obj_s1"][:replay.size]).all()
        assert (log_dir / f"acp_state_{iterations}.pt").is_file()
        print(f"[hoi smoke] contact transitions={int(contacts.sum())}/{contacts.numel()}")
        print(f"[hoi smoke] box reward gradient to first action={action_grad.norm().item():.7g}")
        print(f"[hoi smoke] peak torch memory={torch.cuda.max_memory_allocated()/2**20:.1f} MiB")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("static_sidecar", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--wm-amp", choices=("none", "bf16"), default="bf16")
    args = parser.parse_args()
    if args.iterations <= 2:
        parser.error("--iterations must be greater than the two world-model-only updates")
    from pytorch_kinematics.mjcf import JOINT_TYPE_MAP

    joint_types = {int(key): value for key, value in JOINT_TYPE_MAP.items()}
    JOINT_TYPE_MAP.clear()
    JOINT_TYPE_MAP.update(joint_types)
    with tempfile.TemporaryDirectory(prefix="acp-box-runner-") as temp:
        subset = Path(temp)
        make_subset(args.dataset.expanduser().resolve(), subset)
        args.output.mkdir(parents=True, exist_ok=True)
        check_runner(subset, args.output, args.static_sidecar, args.num_envs, args.iterations, args.wm_amp)


if __name__ == "__main__":
    main()
