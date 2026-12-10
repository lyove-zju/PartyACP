"""Check the single-box ACP scene and replay collection on a flat TerrainMotion clip."""

import argparse
import tempfile
from pathlib import Path

import torch
import yaml

from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.rl.acp.hoi_collect import AcpBoxCollector
from instinct_mj.tasks.acp.config.g1 import acp_tracking_cfg
from instinct_mj.tasks.acp.hoi_scene import AcpBoxCfg, add_acp_box
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg

TASK = "Instinct-ACP-Track-G1-v1"
FLAT_CLIP = "rec_bones_jog_ff_loop_180_R_001__A067.npz"


def make_subset(dataset: Path, subset: Path) -> None:
    metadata = yaml.safe_load((dataset / "metadata.yaml").read_text(encoding="utf-8"))
    clip = next((c for c in metadata["motion_files"] if Path(c["motion_file"]).name == FLAT_CLIP), None)
    if clip is None:
        raise ValueError(f"The TerrainMotion dataset does not contain the flat clip {FLAT_CLIP}")
    terrain = next(t for t in metadata["terrains"] if t["terrain_id"] == clip["terrain_id"])
    for name in ("motions", "terrains"):
        (subset / name).symlink_to(dataset / name, target_is_directory=True)
    (subset / "metadata.yaml").write_text(
        yaml.safe_dump({"motion_files": [clip], "terrains": [terrain]}, allow_unicode=True),
        encoding="utf-8",
    )


def check_box(subset: Path, device: str) -> None:
    ref = acp_tracking_cfg.motion_reference_cfg.motion_buffers["TerrainMotion"]
    ref.path, ref.metadata_yaml = str(subset), str(subset / "metadata.yaml")
    cfg = load_env_cfg(TASK)
    cfg.seed = 42
    cfg.scene.num_envs = 8
    cfg.sim.mujoco.iterations = 50
    cfg.sim.mujoco.ls_iterations = 50
    box = AcpBoxCfg()
    add_acp_box(cfg, box)
    env = load_env_cls(TASK)(cfg=cfg, device=device)
    try:
        vec = InstinctRlVecEnvWrapper(env, policy_group="policy", critic_group="critic")
        agent = load_instinct_rl_cfg(TASK).to_dict()
        agent.update(buffer_steps=64, compile=False, compile_policy=False, cuda_graph_wm=False, cuda_graph_policy=False)
        collector = AcpBoxCollector(vec, agent, log_dir=None, device=device, box_cfg=box)
        collector.setup_training()
        default = collector.box_state()[:, 0]
        spawn = env.scene.env_origins + default.new_tensor((*box.spawn_xy, box.ground_z + box.half_extents[2]))
        torch.testing.assert_close(default[:, :3], spawn)
        torch.testing.assert_close(default[:, 7:], torch.zeros_like(default[:, 7:]))

        # Move the boxes in two worlds, then reset only one of them.
        ids = torch.arange(cfg.scene.num_envs // 2, device=device)
        moved = default[ids[:2]].clone()
        moved[:, 0] += 0.2
        collector.box.write_root_state_to_sim(moved, ids[:2])
        env.sim.forward()
        torch.testing.assert_close(collector.box_state()[ids[:2], 0], moved)
        vec.reset_envs(ids[:1])
        torch.testing.assert_close(collector.box_state()[ids[:1], 0], default[ids[:1]])
        torch.testing.assert_close(collector.box_state()[ids[1:2], 0], moved[1:])
        vec.reset_envs(ids[1:2])
        torch.testing.assert_close(collector.box_state()[:, 0], default)
        print("Box spawn and per-environment reset verified.")

        # Send the box toward the leftmost ankle in half the worlds. The other
        # boxes stay at their normal spawn locations as a contact control.
        robot = env.scene["robot"]
        feet, _ = robot.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"))
        ankle_pos = robot.data.body_link_pos_w[ids[:, None], feet]
        ankle = ankle_pos[torch.arange(len(ids), device=device), ankle_pos[..., 0].argmin(dim=1)]
        initial = default[ids].clone()
        initial[:, :2] = ankle[:, :2]
        initial[:, 0] -= box.half_extents[0] + 0.07
        initial[:, 7] = 1.5
        collector.box.write_root_state_to_sim(initial, ids)
        env.sim.forward()
        env.sim.sense()

        stats = {key: [] for key in ("ep_len", "term", "done", "jl_soft", "rec_episodes", "rec_samples")}
        collector.collect(20, stats)
        replay = collector.buffer
        assert replay.size == 20
        states = replay.data["obj_s"][:replay.size]
        next_states = replay.data["obj_s1"][:replay.size]
        contacts = replay.data["contact_obj"][:replay.size].bool()
        assert states.shape == (20, cfg.scene.num_envs, 1, 13)
        assert contacts.shape == (20, cfg.scene.num_envs, 9)
        assert torch.isfinite(states).all() and torch.isfinite(next_states).all()
        assert replay.data["obj_valid"][:replay.size].all()
        torch.testing.assert_close(
            replay.data["obj_props"][:replay.size],
            states.new_tensor(box.properties).expand(replay.size, cfg.scene.num_envs, 1, -1),
        )
        torch.testing.assert_close(states[0, ids, 0], initial)
        continuous = ~replay.data["done"][:replay.size - 1]
        torch.testing.assert_close(states[1:][continuous], next_states[:-1][continuous])
        impact_count = contacts[:, :len(ids)].any(-1).sum().item()
        control_count = contacts[:, len(ids):].any(-1).sum().item()
        assert impact_count > 0 and control_count == 0, (impact_count, control_count)
        assert (next_states[:, ids, 0, :3] - states[:, ids, 0, :3]).norm(dim=-1).max() > 0.01
        print(f"Collected {replay.size * cfg.scene.num_envs} transitions with finite states.")
        print(f"Robot-box contact transitions: {impact_count} in impact worlds, {control_count} in control worlds.")
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="TerrainMotion directory containing metadata.yaml")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    # MuJoCo 4 uses integer joint type values in model views.
    from pytorch_kinematics.mjcf import JOINT_TYPE_MAP

    joint_types = {int(key): value for key, value in JOINT_TYPE_MAP.items()}
    JOINT_TYPE_MAP.clear()
    JOINT_TYPE_MAP.update(joint_types)
    with tempfile.TemporaryDirectory(prefix="acp-box-") as temp:
        subset = Path(temp)
        make_subset(args.dataset.expanduser().resolve(), subset)
        check_box(subset, args.device)


if __name__ == "__main__":
    main()
