"""Train the original ACP actor on the same flat reference used for single-box HOI."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from pytorch_kinematics.mjcf import JOINT_TYPE_MAP

from instinct_mj.rl.acp.runner import ACPRunner
from instinct_mj.tasks.acp.config.g1 import acp_tracking_cfg
from instinct_mj.tasks.registry import load_instinct_rl_cfg
from .check_hoi_box import make_subset
from .train_hoi_box_experiment import EVAL_ENVS, EVAL_SEEDS, make_env

TASK = "Instinct-ACP-Track-G1-v1"


def train(args):
    env, vec = make_env(64, 42, task=TASK)
    try:
        cfg = load_instinct_rl_cfg(TASK).to_dict()
        cfg.update(
            wm_only_iters=2, wm_batch=256, pi_batch=256, wm_batches=2,
            warmup_steps=64, buffer_steps=256, log_interval=10, save_interval=50,
            seed=42, wm_amp="bf16", compile=False, compile_policy=False,
            cuda_graph_wm=not args.eager, cuda_graph_policy=not args.eager,
        )
        runner = ACPRunner(vec, cfg, log_dir=str(args.output), device="cuda:0")
        if args.resume is not None:
            runner.load(str(args.resume))
        runner.setup_training()
        if args.resume is None:
            runner.save(str(args.output / "model_0.pt"))
        torch.cuda.reset_peak_memory_stats()
        runner.learn(args.iterations)
        print("[flat memory] peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)
    finally:
        env.close()


@torch.no_grad()
def evaluate(checkpoint, seed, *, first_frame=False):
    env, vec = make_env(EVAL_ENVS, seed, task=TASK, match_box_starts=not first_frame, start_at_first_frame=first_frame)
    try:
        runner = ACPRunner(vec, load_instinct_rl_cfg(TASK).to_dict(), device="cuda:0")
        runner.load(str(checkpoint))
        actor = runner.get_inference_policy()
        obs, _ = vec.reset()
        ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        finished_clip = torch.zeros_like(ended)
        lengths = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        for _ in range(env.max_episode_length + 2):
            obs, _, done, _ = vec.step(actor(obs))
            lengths += ~ended
            terms = env.termination_manager
            finished_clip |= ~ended & done.bool() & terms.get_term("dataset_exhausted") & ~terms.terminated
            ended |= done.bool()
            if ended.all():
                return lengths.cpu(), finished_clip.cpu()
            reset_ids = done.nonzero().flatten()
            if len(reset_ids):
                reset_obs, _ = vec.reset_envs(reset_ids)
                obs = torch.where(done.bool()[:, None], reset_obs, obs)
        raise RuntimeError("Flat policy evaluation did not finish every first episode.")
    finally:
        env.close()


def evaluate_checkpoint(checkpoint, *, first_frame=False):
    by_seed = {seed: evaluate(checkpoint, seed, first_frame=first_frame) for seed in EVAL_SEEDS}
    lengths = torch.cat([length for length, _ in by_seed.values()]).float()
    clean_end = torch.cat([finished for _, finished in by_seed.values()])
    return {
        "episodes": len(lengths), "mean_steps": lengths.mean().item(), "median_steps": lengths.median().item(),
        "episodes_at_least_100_steps": int((lengths >= 100).sum()),
        "clean_reference_ends": int(clean_end.sum()),
        "per_seed": {str(seed): dict(lengths=length.tolist(), clean_reference_end=finished.tolist())
                     for seed, (length, finished) in by_seed.items()},
    }


def evaluate_checkpoints(output, iterations, *, milestone=False):
    result = {"seeds": EVAL_SEEDS, "envs_per_seed": EVAL_ENVS}
    if milestone:
        result["iteration"] = iterations
        checkpoint = output / f"model_{iterations}.pt"
        for label, first_frame in (("early_phase", False), ("frame_zero", True)):
            report = evaluate_checkpoint(checkpoint, first_frame=first_frame)
            result[label] = report
            print("[flat milestone]", iterations, label, {k: v for k, v in report.items() if k != "per_seed"}, flush=True)
        (output / f"eval_{iterations}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return
    for iteration in (0, iterations):
        report = evaluate_checkpoint(output / f"model_{iteration}.pt")
        report["per_seed"] = {seed: row["lengths"] for seed, row in report["per_seed"].items()}
        result[str(iteration)] = report
        print("[flat eval]", iteration, {k: v for k, v in result[str(iteration)].items() if k != "per_seed"}, flush=True)
    (output / "eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--milestone-eval", action="store_true", help="Evaluate just the target checkpoint from both reset protocols.")
    args = parser.parse_args()
    if args.resume is None and not args.evaluate_only and (args.output / "model_0.pt").exists():
        parser.error("Use a fresh output directory or --resume.")
    types = {int(key): value for key, value in JOINT_TYPE_MAP.items()}
    JOINT_TYPE_MAP.clear()
    JOINT_TYPE_MAP.update(types)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="acp-flat-baseline-") as folder:
        subset = Path(folder)
        make_subset(args.dataset.expanduser().resolve(), subset)
        motion = acp_tracking_cfg.motion_reference_cfg.motion_buffers["TerrainMotion"]
        motion.path, motion.metadata_yaml = str(subset), str(subset / "metadata.yaml")
        if not args.evaluate_only:
            train(args)
        evaluate_checkpoints(args.output, args.iterations, milestone=args.milestone_eval)


if __name__ == "__main__":
    main()
