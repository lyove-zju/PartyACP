"""Compare Stage 1, Stage 2 with reference commands and Stage 2 with planner commands at matching resets."""

import argparse
import csv
import gc
import json
from pathlib import Path

import torch

from instinct_mj.rl.acp.sim import ACPSimReader
from instinct_mj.rl.supermimic.mdp import flatten_state
from . import train_hoi_box_experiment as exp


@torch.no_grad()
def evaluate(task, path, mode, seed):
    env, vec = exp.make_env(exp.EVAL_ENVS, seed, task=task)
    try:
        # Construct the same modules before resetting, including in the reference controls.
        runner = exp.AcpBoxRunner(vec, exp.load_instinct_rl_cfg(task).to_dict(), device="cuda:0")
        if mode != "stage1":
            assert "planner_state_dict" in torch.load(path, map_location="cpu", weights_only=True)
        runner.load(str(path))
        if mode != "planner":
            runner.planner = None
        actor = runner.get_inference_policy()
        obs, _ = vec.reset()
        initial = runner.box_state()[:, 0, :3].clone()
        goal = exp.box_goal_position(env, runner.box_cfg)[:, 0].clone()
        direction = exp.goal_direction(runner.box_cfg)
        reset = torch.cat([flatten_state(ACPSimReader(env).state()), runner.box_state()[:, 0]], -1)
        ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        length, hits, dwell = (torch.zeros_like(ended, dtype=torch.long) for _ in range(3))
        result = torch.zeros(env.num_envs, 6, device=env.device)
        for _ in range(env.max_episode_length + 2):
            obs, _, done, _ = vec.step(actor(obs))
            box = runner.box_state()[:, 0]
            net = (box[:, :2] - initial[:, :2]) @ direction
            distance = (box[:, :3] - goal).norm(dim=-1)
            speed = box[:, 7:9].norm(dim=-1)
            length += ~ended
            hits += (runner.box_contact_force().norm(dim=-1) > 1).any(-1) & ~ended
            dwell = torch.where((distance < .15) & (speed <= .15), dwell + 1, 0)
            end = done.bool() & ~ended
            result[end] = torch.stack((length, net, distance, speed, hits, dwell), -1)[end]
            ended |= end
            if ended.all():
                break
            ids = done.nonzero().flatten()
            if len(ids):
                fresh, _ = vec.reset_envs(ids)
                obs = torch.where(done.bool()[:, None], fresh, obs)
        assert ended.all() and torch.isfinite(result).all()
        return dict(path=str(path), seed=seed, mode=mode, initial=reset.cpu().tolist(), rows=result.cpu().tolist())
    finally:
        env.close()


def summarize(folder, seeds=range(101, 109)):
    """Check paired resets, then compute seed-level differences and paired episode outcomes."""
    episodes = []
    summary = {}
    data = {}
    initial = []
    for mode in ("stage1", "reference", "planner"):
        runs = [json.loads((folder / f"{mode}_{seed}.json").read_text()) for seed in seeds]
        initial.append(torch.tensor([r["initial"] for r in runs]))
        for run in runs:
            episodes.extend([mode, run["seed"], i, *row] for i, row in enumerate(run["rows"]))
        values = torch.tensor([r["rows"] for r in runs], dtype=torch.float64)
        steps, net, dist, speed, hits, dwell = values.unbind(-1)
        placed = dist < .15
        slow = placed & (speed <= .15)
        data[mode] = net * 100, slow
        summary[mode] = dict(n=steps.numel(), steps=steps.mean().item(), cm=net.mean().item()*100,
                             placed=int(placed.sum()), slow=int(slow.sum()), over=int((net >= .6).sum()),
                             hit=int((hits > 0).sum()), survive32=int((steps > 32).sum()), dwell10=int((dwell >= 10).sum()))
    starts = torch.stack(initial)
    summary["max_reset_delta"] = float((starts.amax(0) - starts.amin(0)).abs().max())
    for control in ("stage1", "reference"):
        delta = (data["planner"][0] - data[control][0]).mean(1)
        a, b = data["planner"][1], data[control][1]
        summary[f"vs_{control}"] = dict(seed_cm=delta.tolist(), improved_seeds=int((delta > 0).sum()),
                                        gained=int((a & ~b).sum()), lost=int((b & ~a).sum()))
    with (folder / "episodes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("mode seed env steps net_m distance_m speed_mps contact_steps dwell".split())
        writer.writerows(episodes)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("stage1", type=Path)
    parser.add_argument("stage2", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    types = {int(k): v for k, v in exp.JOINT_TYPE_MAP.items()}
    exp.JOINT_TYPE_MAP.clear()
    exp.JOINT_TYPE_MAP.update(types)
    motion = exp.acp_tracking_cfg.motion_reference_cfg.motion_buffers["TerrainMotion"]
    motion.path, motion.metadata_yaml = str(args.dataset), str(args.dataset / "metadata.yaml")
    task = "Instinct-ACP-Depth-Box-Stage2-G1-v1" if args.depth else "Instinct-ACP-Box-Stage2-G1-v1"
    for seed in exp.EVAL_SEEDS:
        for mode in ("stage1", "reference", "planner"):
            checkpoint = args.stage1 if mode == "stage1" else args.stage2
            output = args.output / f"{mode}_{seed}.json"
            if output.exists():
                assert json.loads(output.read_text())["path"] == str(checkpoint)
                continue
            result = evaluate(task, checkpoint, mode, seed)
            output.write_text(json.dumps(result, allow_nan=False))
            print("[eval]", seed, mode, torch.tensor(result["rows"]).mean(0).tolist(), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    print(summarize(args.output, exp.EVAL_SEEDS))


if __name__ == "__main__":
    main()
