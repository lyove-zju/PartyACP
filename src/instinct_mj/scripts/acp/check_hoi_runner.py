"""Run the single-box ACP task and verify real collection and 32-step BPTT."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.tasks.acp.config.g1 import acp_tracking_cfg
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls
from .check_hoi_box import make_subset

TASK = "Instinct-ACP-Box-Track-G1-v1"
DEPTH_TASK = "Instinct-ACP-Depth-Box-Track-G1-v1"


def check_runner(subset, log_dir, warm_start, num_envs, iterations, wm_amp, *, depth=False, actor=None):
    task = DEPTH_TASK if depth else TASK
    motion = acp_tracking_cfg.motion_reference_cfg.motion_buffers["TerrainMotion"]
    motion.path, motion.metadata_yaml = str(subset), str(subset / "metadata.yaml")
    cfg = load_env_cfg(task)
    cfg.seed = 42
    cfg.scene.num_envs = num_envs
    cfg.sim.mujoco.iterations = cfg.sim.mujoco.ls_iterations = 50
    env = load_env_cls(task)(cfg=cfg, device="cuda:0")
    try:
        vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
        agent = load_instinct_rl_cfg(task).to_dict()
        agent.update(
            wm_only_iters=2, wm_batch=64, pi_batch=32, wm_batches=2, warmup_steps=64,
            buffer_steps=256, log_interval=1, seed=42, wm_amp=wm_amp,
            object_velocity_gate=True, hoi_warm_start_wm=str(warm_start),
        )
        if actor:
            agent["hoi_warm_start_actor"] = str(actor)
        if depth:
            agent.update(decoupled_object_dynamics=True, object_contact_spheres=True,
                         calibrate_contact_geometry=True, latent_windows=32, latent_recon_images=32)
        runner = load_runner_cls(task)(vec, agent, log_dir=str(log_dir), device="cuda:0")
        runner.setup_training()
        print(f"[hoi smoke] horizon={runner.horizon}, actor_obs={runner.policy_obs_dim}, wm_in={runner.wm.in_dim}", flush=True)
        assert runner.horizon == 32

        models = {"world_model": runner.wm, "actor": runner.ac.actor, "critic": runner.critic}
        report = dict(task=task, iterations=iterations, warm_start=str(warm_start), actor_source=str(actor))
        if depth:
            assert runner.has_depth and not runner.has_tracker_scan and "hoi_box" not in runner.obs_format["policy"]
            assert runner.auxiliary_obs_dim == 0 and runner.wm.z_dim == runner.z_dim > 0
            models.update(encoder=runner.depth_enc, decoder=runner.latent_dec)
            report.update(depth_shape=runner.depth_spec.shape, latent_dim=runner.z_dim, non_depth=runner.depth_start)
            box_id = int(runner.box.indexing.geom_ids.item())
            visible = []

            def record_visibility(module, inputs):
                # Inspect actual ray hits at real action selection, excluding padded camera borders.
                ids = runner.camera._read_backend_hit_geom_ids()
                pattern = runner.camera.cfg.pattern
                ids = ids.reshape(runner.N, pattern.height, pattern.width)
                h, w = runner.depth_spec.frame_shape
                y, x = (pattern.height - h) // 2, (pattern.width - w) // 2
                visible.append((ids[:, y:y+h, x:x+w] == box_id).sum((1, 2)))

            hook = runner.depth_enc.register_forward_pre_hook(
                lambda module, inputs: record_visibility(module, inputs) if inputs[0].shape[0] == runner.N else None
            )
        before = {name: [p.detach().cpu().clone() for p in model.parameters()] for name, model in models.items()}
        runner.learn(iterations)
        if depth:
            hook.remove()
            rays = torch.stack(visible)
            assert rays.max() > 0, "No depth rays hit the box."
            report.update(visible_fraction=(rays > 0).float().mean().item(), max_box_pixels=int(rays.max()))
        for name, model in models.items():
            after = [p.detach().cpu() for p in model.parameters()]
            delta = max((p - q).abs().max().item() for p, q in zip(after, before[name]))
            assert all(torch.isfinite(p).all() for p in after) and delta > 0, name
            report[name + "_max_delta"] = delta
            print(f"[hoi smoke] {name} parameter max delta={delta:.7g}")

        starts, history = runner.sample_valid_starts(agent["pi_batch"])
        if depth:
            with torch.no_grad():
                obs = runner.obs[:, :runner.depth_start]
                pixels = runner.obs[:, runner.depth_start:].reshape(-1, *runner.depth_spec.shape)
                a = runner.actor_action(obs, runner.encode_depth(pixels))
                direct = runner.ac.act_inference(runner.pol_norm(runner.obs))
                torch.testing.assert_close(a, direct, atol=2e-5, rtol=1e-4)
                report["policy_path_max_error"] = (a - direct).abs().max().item()
                b = runner.actor_action(obs, runner.encode_depth(torch.zeros_like(pixels)))
                effect = (a - b).abs().mean().item()
                assert effect > 0, "Actor ignores the depth stack."
                report["action_change_zero_depth"] = effect
                report["latent_output_norm"] = runner.wm.net[-1].weight[-runner.z_dim:].norm().item()
                assert report["latent_output_norm"] > 0
        imagined = runner._imagine(starts, history)
        reward, _, _, _ = runner.imagination_aux_objective(imagined)
        action_grad, = torch.autograd.grad(reward.sum(), imagined["As"][0])
        assert torch.isfinite(action_grad).all() and action_grad.norm() > 0
        replay = runner.buffer
        contacts = replay.data["contact_obj"][:replay.size].bool().any(-1)
        assert contacts.any(), "The smoke run collected no robot-box contact."
        assert torch.isfinite(replay.data["obj_s1"][:replay.size]).all()
        assert (log_dir / f"acp_state_{iterations}.pt").is_file()
        report.update(contacts=int(contacts.sum()), transitions=contacts.numel(), action_grad=action_grad.norm().item(),
                      peak_mib=torch.cuda.max_memory_allocated()/2**20)
        (log_dir / "smoke.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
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
    parser.add_argument("--depth", action="store_true", help="Use the depth-only box tracker and calibrated sphere contacts.")
    parser.add_argument("--actor", type=Path, help="Optional heightmap model checkpoint.")
    parser.add_argument("--prepared-subset", action="store_true", help="Use a prepared single-tile dataset as supplied.")
    args = parser.parse_args()
    if args.iterations <= 2:
        parser.error("--iterations must be greater than the two world-model-only updates")
    from pytorch_kinematics.mjcf import JOINT_TYPE_MAP

    joint_types = {int(key): value for key, value in JOINT_TYPE_MAP.items()}
    JOINT_TYPE_MAP.clear()
    JOINT_TYPE_MAP.update(joint_types)
    with tempfile.TemporaryDirectory(prefix="acp-box-runner-") as temp:
        subset = args.dataset.expanduser().resolve() if args.prepared_subset else Path(temp)
        if not args.prepared_subset:
            make_subset(args.dataset.expanduser().resolve(), subset)
        args.output.mkdir(parents=True, exist_ok=True)
        check_runner(subset, args.output, args.static_sidecar, args.num_envs, args.iterations, args.wm_amp,
                     depth=args.depth, actor=args.actor)


if __name__ == "__main__":
    main()
