"""Exercise both single-box value functions, actor warmup, BPTT and a full checkpoint resume."""

import argparse
import json
from pathlib import Path

import torch

from instinct_mj.tasks.registry import load_instinct_rl_cfg, load_runner_cls
from . import train_hoi_box_experiment as exp


def assert_exact(actual, expected):
    """Muon groups include strings and None in addition to tensor optimizer state."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_exact(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_exact(a, b)
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        assert actual == expected, (actual, expected)


def check(vec, task, model, output, iterations):
    cfg = load_instinct_rl_cfg(task).to_dict()
    cfg.update(seed=42, wm_batch=64, pi_batch=32, wm_batches=2, buffer_steps=256, warmup_steps=64,
               latent_windows=32, latent_recon_images=32, log_interval=1, planner_success_only=False,
               planner_min_entries=32, planner_updates_per_iter=2, planner_batch=64, planner_sub_batches=2,
               planner_replay_capacity=4096, vfs_warmup_iters=2)
    runner_cls = load_runner_cls(task)

    class Audit(runner_cls):
        def policy_update(self):
            metrics = super().policy_update()
            row = {k: v.item() for k, v in self.dual_metrics.items()}
            row["iteration"] = self.it + 1
            rows.append(row)
            print("[dual]", json.dumps(row, allow_nan=False))
            return metrics

    rows = []
    r = Audit(vec, cfg, log_dir=str(output), device="cuda:0")
    r.load(str(model))
    r.setup_training()
    assert r.it == 0 and r.eta() == (1., 1.) and r.horizon == 32
    modules = dict(motion=r.critic, box=r.critic_goal, actor=r.ac.actor, wm=r.wm, planner=r.planner)
    before = {key: [p.detach().cpu().clone() for p in net.parameters()] for key, net in modules.items()}
    r.learn(iterations)
    assert len(rows) == iterations and all(row["goal_active"] == (i >= 2) for i, row in enumerate(rows))
    changes = {}
    for key, module in modules.items():
        params = [p.detach().cpu() for p in module.parameters()]
        assert all(torch.isfinite(p).all() for p in params)
        changes[key] = max(float((p-q).abs().max()) for p, q in zip(params, before[key]))
        assert changes[key] > 0, key
    starts, hist = r.sample_valid_starts(cfg["pi_batch"])
    im = r._imagine(starts, hist)
    ref, reward, goal = r.dual_returns(im)
    assert ref["X"].shape[:2] == (33, cfg["pi_batch"])
    grads = {}
    for key, value in (("motion", ref["J"]), ("box", goal), ("box_reward", reward)):
        grad, = torch.autograd.grad(value.sum(), im["As"][0], retain_graph=True)
        assert torch.isfinite(grad).all() and grad.norm() > 0
        grads[key] = float(grad.norm())
    assert abs(r.v_max + r.v_max_goal - r.mdp.max_step_reward(1.) / (1 - cfg["gamma"])) < 1e-4
    assert r.recorder.overflow_episodes == 0
    peak, last, current, missing, new = r.contact_counts.tolist()
    assert peak >= last and peak - missing == current - new
    report = dict(task=task, source=str(model), iterations=iterations, changes=changes, first_action_grad=grads,
                  bounds=[r.v_max, r.v_max_goal], contacts=dict(peak=peak, last_substep=last, post_forward=current,
                  peak_only_vs_last=peak-last, peak_only_vs_forward=missing, forward_only_vs_peak=new),
                  overflow=r.recorder.overflow_episodes, peak_mib=torch.cuda.max_memory_allocated()/2**20, updates=rows)
    del im, ref, reward, goal
    restored = runner_cls(vec, cfg, log_dir=None, device="cuda:0")
    restored.load(str(output / f"model_{iterations}.pt"))
    restored.setup_training()
    assert restored.it == r.it
    for name in ("critic", "critic_goal", "opt_v", "opt_vg", "planner", "wm", "ac"):
        assert_exact(getattr(restored, name).state_dict(), getattr(r, name).state_dict())
    torch.testing.assert_close(restored.return_std, r.return_std, rtol=0, atol=0)
    report["resume_exact"] = True
    (output / "smoke.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    print("[stage3]", {k: v for k, v in report.items() if k != "updates"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", action="store_true")
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if args.iterations <= 2:
        parser.error("Need a policy update after goal critic warmup.")
    args.output.mkdir(exist_ok=True, parents=True)
    types = {int(k): v for k, v in exp.JOINT_TYPE_MAP.items()}
    exp.JOINT_TYPE_MAP.clear()
    exp.JOINT_TYPE_MAP.update(types)
    motion = exp.acp_tracking_cfg.motion_reference_cfg.motion_buffers["TerrainMotion"]
    motion.path, motion.metadata_yaml = str(args.dataset), str(args.dataset / "metadata.yaml")
    task = "Instinct-ACP-Depth-Box-Stage3-G1-v1" if args.depth else "Instinct-ACP-Box-Stage3-G1-v1"
    env, vec = exp.make_env(16, 42, task=task)
    try:
        check(vec, task, args.model, args.output, args.iterations)
    finally:
        env.close()


if __name__ == "__main__":
    main()
