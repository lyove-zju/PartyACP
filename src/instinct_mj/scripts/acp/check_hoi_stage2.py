"""Run the two-stream box planner from a matching Stage 1 model and sidecar."""

import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch

import torch

from instinct_mj.rl.acp.hoi_planner import hoi_planner_loss
from instinct_mj.rl.acp.planner import NUM_POINTS, points_physical
from instinct_mj.tasks.registry import load_instinct_rl_cfg, load_runner_cls
from . import train_hoi_box_experiment as exp


@torch.no_grad()
def verify(runner, initial, routed):
    replay = runner.replay
    n = len(replay)
    data = {k: v[:n] for k, v in replay.data.items()}
    flags = data["target_flag"]
    obj = data["target_object"]
    assert (obj <= flags).all() and obj.any(), "No genuine object onsets in hindsight labels."
    candidates = torch.cat((points_physical(data["points"]), data["obj_points_pos"]), 1)
    rows, links = obj.nonzero(as_tuple=True)
    nearest = (candidates[rows] - data["target_pos"][rows, links, None]).square().sum(-1).argmin(-1)
    hits = nearest[nearest >= NUM_POINTS] - NUM_POINTS
    assert hits.numel(), "No object onset maps to an object token."
    trainer = runner.planner_trainer
    assert trainer.num_updates > 0
    # Same set of real samples for both models, independent of the SGD sampling order.
    def measure(planner):
        total = torch.zeros(2, device=runner.device)
        for i in range(0, n, 32):
            sl = slice(i, i + 32)
            out = planner.forward_hoi(*(data[k][sl] for k in ("proprio", "goal", "points", "obj_points_feat", "obj_points_valid")))
            _, parts = hoi_planner_loss(
                out, data["points"][sl], data["obj_points_pos"][sl], data["obj_points_valid"][sl],
                data["target_pos"][sl], flags[sl], affordance_norm=flags.sum(), occupancy_weight=len(flags[sl]) / n,
            )
            total += torch.stack((parts["affordance"], parts["occupancy"]))
        return total.tolist()

    before, after = measure(initial), measure(runner.planner)
    change = (initial.obj_point_encoder[0].weight - runner.planner.obj_point_encoder[0].weight).abs().max().item()
    assert sum(after) < sum(before) and change > 0, (before, after, change)
    for model in (runner.wm, runner.ac, runner.critic, runner.planner):
        assert all(torch.isfinite(p).all() for p in model.parameters())
    assert runner.eta() == (1., 1.)
    obs = runner.obs
    planned, use = runner.plan_contacts(obs, runner.planner_obs, 1.)
    ref, unused = runner.plan_contacts(obs, runner.planner_obs, 0.)
    targets, valid = runner.real_planner_targets(obs, runner.planner_obs.view(runner.N, NUM_POINTS, 3))
    expected = obs.clone()
    expected[:, runner.targets_slice] = targets.flatten(1)
    assert use.all() and not unused.any()
    torch.testing.assert_close(ref, obs)
    torch.testing.assert_close(planned, expected)
    assert (planned != obs).any()
    start, hist = runner.sample_valid_starts(16)
    assemble = runner.assemble
    injected = []

    def check_imagination(*args):
        obs = assemble(*args)
        use, targets = args[-1]
        injected.append((obs[:, runner.targets_slice], targets.flatten(1), use))
        return obs

    with patch.object(runner, "assemble", check_imagination):
        imagined = runner._imagine(start, hist)
    assert len(injected) == runner.horizon
    actual, wanted, used = (torch.stack(x) for x in zip(*injected))
    assert used.all()
    torch.testing.assert_close(actual, wanted)
    imagined_nonzero = int(actual.reshape(-1, 3).ne(0).any(-1).sum())
    selected, real_nonzero, real_box, errors = torch.stack(routed).sum(0).tolist()
    assert errors == 0
    assert imagined["plan_rew"] and len(imagined["Ptgt"]) == runner.horizon + 1
    assert all(torch.isfinite(t).all() for t, _ in imagined["Ptgt"])
    return dict(samples=n, positive_labels=int(flags.sum()), box_labels=len(rows), box_nearest=len(hits),
                surface_indices=hits.unique().tolist(), planner_updates=trainer.num_updates,
                loss_before=sum(before), loss_after=sum(after), components_before=before, components_after=after,
                object_encoder_change=change, eta=runner.eta(), valid_final=int(valid.sum()),
                selected_environments=selected, real_nonzero=real_nonzero, real_box=real_box,
                imagined_nonzero=imagined_nonzero, imagined_error=float((actual - wanted).abs().max()),
                imagined_targets=len(imagined["Ptgt"]), target_error=float((planned - expected).abs().max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", action="store_true")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--planner-updates", type=int, default=32)
    parser.add_argument("--planner-lr", type=float, default=0.001)
    args = parser.parse_args()
    if args.iterations < 10:
        parser.error("Need at least 10 iterations for the smoke annealing schedule.")
    args.output.mkdir(exist_ok=True, parents=True)
    types = {int(k): v for k, v in exp.JOINT_TYPE_MAP.items()}
    exp.JOINT_TYPE_MAP.clear()
    exp.JOINT_TYPE_MAP.update(types)
    motion = exp.acp_tracking_cfg.motion_reference_cfg.motion_buffers["TerrainMotion"]
    motion.path, motion.metadata_yaml = str(args.dataset), str(args.dataset / "metadata.yaml")
    task = "Instinct-ACP-Depth-Box-Stage2-G1-v1" if args.depth else "Instinct-ACP-Box-Stage2-G1-v1"
    env, vec = exp.make_env(16, 42, task=task)
    try:
        cfg = load_instinct_rl_cfg(task).to_dict()
        cfg.update(seed=42, wm_batch=64, pi_batch=32, wm_batches=2, buffer_steps=256, warmup_steps=64,
                   latent_windows=32, latent_recon_images=32, log_interval=1, planner_success_only=False,
                   planner_min_entries=32, planner_updates_per_iter=args.planner_updates, planner_lr=args.planner_lr,
                   planner_batch=64, planner_sub_batches=2,
                   planner_replay_capacity=4096, eta_obs_start_iter=1, eta_rew_start_iter=3, eta_ann_iters=6)
        r = load_runner_cls(task)(vec, cfg, log_dir=str(args.output), device="cuda:0")
        r.load(str(args.model))
        r.setup_training()
        assert r.it < args.iterations and r.has_depth == args.depth and r.horizon == 32
        first_it = r.it
        for group in r.planner_trainer.opt.param_groups:
            group["lr"] = args.planner_lr
        initial = copy.deepcopy(r.planner)
        plan, decode = r.plan_contacts, r.planner.decode_hoi
        routed = []

        def audit(obs, points, eta):
            decoded = []

            def capture(out, terrain, surface):
                targets, mask = decode(out, terrain, surface)
                on_box = (targets[:, :, None] == surface[:, None]).all(-1).any(-1)
                decoded.append((targets, mask, on_box))
                return targets, mask

            with patch.object(r.planner, "decode_hoi", capture):
                mixed, use = plan(obs, points, eta)
            targets, mask, on_box = decoded[0]
            expected = torch.where(use[:, None], targets.flatten(1), obs[:, r.targets_slice])
            active = use[:, None] & mask & targets.ne(0).any(-1)
            error = (mixed[:, r.targets_slice] != expected).sum()
            routed.append(torch.stack((use.sum(), active.sum(), (active & on_box).sum(), error)))
            return mixed, use

        with patch.object(r, "plan_contacts", audit):
            r.learn(args.iterations)
        result = verify(r, initial, routed)
        result.update(first_iteration=first_it, planner_lr=args.planner_lr, planner_updates_per_iter=args.planner_updates)
        result.update(task=task, iterations=r.it, peak_mib=torch.cuda.max_memory_allocated()/2**20, source=str(args.model))
        print("[stage2]", result)
        (args.output / "smoke.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        assert result["real_box"] and result["imagined_nonzero"], "No nonzero box command in real collection or no imagined target."
    finally:
        env.close()


if __name__ == "__main__":
    main()
