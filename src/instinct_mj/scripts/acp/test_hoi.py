"""Unit tests for PartyACP multi-object HOI + visual-latent SuperMimic + dual-stream ACP planner."""

from __future__ import annotations

import pytest
import torch
from instinct_rl.modules.normalizer import EmpiricalNormalization

from instinct_mj.rl.acp.buffer import ACPReplayBuffer
from instinct_mj.rl.acp.hindsight import HoiHindsightReplay, label_episode_hoi
from instinct_mj.rl.acp.hoi_config import ACPHoiRunnerCfg
from instinct_mj.rl.acp.hoi_mdp import (
    hoi_critic_features,
    hoi_object_goal_rewards,
    hoi_object_termination,
    hoi_object_tracking_rewards,
)
from instinct_mj.rl.acp.hoi_planner import HoiAttentionContactPlanner, hoi_planner_loss
from instinct_mj.rl.acp.hoi_warm_start import expand_flat_actor
from instinct_mj.rl.acp.hoi_world_model import (
    OBJ_STATE_DIM,
    MultiObjectWorldModel,
    flatten_object_state,
    hoi_object_wm_loss,
    sample_box_surface_points,
    transform_object_surface_points,
    unflatten_object_state,
)
from instinct_mj.rl.acp.planner import AttentionContactPlanner
from instinct_mj.rl.supermimic.networks import WorldModel
from instinct_mj.tasks.acp.hoi_scene import box_rewards


def _dummy_robot_state(B: int, num_joints: int = 23):
    p = torch.zeros(B, 3)
    p[:, 2] = 0.8
    R = torch.eye(3).unsqueeze(0).expand(B, 3, 3).clone()
    v = torch.zeros(B, 3)
    w = torch.zeros(B, 3)
    q = torch.zeros(B, num_joints)
    qd = torch.zeros(B, num_joints)
    return (p, R, v, w, q, qd)


def _dummy_obj_state(B: int, K: int):
    p_o = torch.randn(B, K, 3) * 0.5
    p_o[..., 2] = 0.4
    R_o = torch.eye(3).view(1, 1, 3, 3).expand(B, K, 3, 3).clone()
    v_o = torch.randn(B, K, 3) * 0.1
    w_o = torch.randn(B, K, 3) * 0.1
    return (p_o, R_o, v_o, w_o)


def test_box_goal_shaping_and_braking_gradients():
    position = torch.zeros(5, 1, 3)
    position[:, 0, 0] = torch.tensor([0.0, 0.10, 0.25, 0.25, 0.0])
    velocity = torch.zeros_like(position)
    velocity[:, 0, 0] = torch.tensor([0.0, -0.15, -0.70, -0.71, 0.0])
    goal = torch.zeros_like(position)
    valid = torch.tensor([[True], [True], [True], [True], [False]])
    obj = (position.requires_grad_(), torch.eye(3).expand(5, 1, 3, 3), velocity.requires_grad_(), torch.zeros_like(velocity))
    hard = box_rewards(obj, goal, valid, hard=True)
    soft = box_rewards(obj, goal, valid)
    torch.testing.assert_close(hard["move_obj2goal"], torch.tensor([1., 1., 1., 0., 0.]))
    for name in ("place_obj_at_goal", "stop_obj_at_goal"):
        torch.testing.assert_close(soft[name], hard[name], rtol=0, atol=0)
        assert soft[name][0] == 1 and soft[name][-1] == 0
    torch.testing.assert_close(soft["place_obj_at_goal"][2], torch.exp(torch.tensor(-1.)))
    torch.testing.assert_close(soft["stop_obj_at_goal"][1], torch.exp(torch.tensor(-1.16)))
    dp, dv = torch.autograd.grad((soft["place_obj_at_goal"] + soft["stop_obj_at_goal"]).sum(), (position, velocity))
    assert torch.isfinite(dp).all() and torch.isfinite(dv).all()
    assert dp[3, 0, 0] < 0 and dv[1, 0, 0] > 0


def test_flatten_unflatten_object_state():
    S_obj = _dummy_obj_state(B=4, K=3)
    flat = flatten_object_state(S_obj)
    assert flat.shape == (4, 3, OBJ_STATE_DIM)
    p2, R2, v2, w2 = unflatten_object_state(flat)
    assert torch.allclose(p2, S_obj[0], atol=1e-5)
    assert torch.allclose(R2, S_obj[1], atol=1e-5)
    assert torch.allclose(v2, S_obj[2], atol=1e-5)
    assert torch.allclose(w2, S_obj[3], atol=1e-5)


def test_multi_object_world_model_step_mask_and_bptt():
    B, K, J, C, XI, SCAN, Z = 8, 4, 23, 9, 110, 187, 32
    wm = MultiObjectWorldModel(
        scan_dim=SCAN,
        num_contact=C,
        xi_dim=XI,
        z_dim=Z,
        max_objects=K,
        obj_prop_dim=5,
        hidden=(128, 128),
        num_joints=J,
    )
    wm.set_integrator("semi_implicit", dt=0.02, decimation=4)

    S_rob = _dummy_robot_state(B, J)
    S_obj = _dummy_obj_state(B, K)
    obj_valid = torch.tensor([[True, True, False, False]] * B)
    obj_props = torch.ones(B, K, 5) * 0.25
    a = torch.randn(B, J, requires_grad=True)
    xi_n = torch.zeros(B, XI)
    scan = torch.zeros(B, SCAN)
    z = torch.randn(B, Z)

    S_rob1, S_obj1, c_ter, c_obj, z1 = wm.step_hoi(S_rob, S_obj, obj_valid, obj_props, a, xi_n, scan, z)
    assert S_rob1[0].shape == (B, 3)
    assert S_obj1[0].shape == (B, K, 3)
    assert c_ter.shape == (B, C)
    assert c_obj.shape == (B, C)
    assert z1.shape == (B, Z)

    # Inactive objects must remain frozen at zero velocity
    assert torch.allclose(S_obj1[2][:, 2:], torch.zeros_like(S_obj1[2][:, 2:]))
    assert torch.allclose(S_obj1[3][:, 2:], torch.zeros_like(S_obj1[3][:, 2:]))

    # BPTT gradient flows from object tracking loss back to robot action a
    loss = hoi_object_wm_loss(S_obj1, S_obj, obj_valid)
    rews = hoi_object_tracking_rewards(S_obj1, S_obj, obj_valid)
    (loss - sum(rews.values()).mean()).backward()
    assert a.grad is not None and torch.isfinite(a.grad).all()


def test_object_velocity_gate_keeps_sliding_deceleration_and_contact_gradient():
    model = MultiObjectWorldModel(0, 9, 0, max_objects=1, hidden=(16, 16), object_velocity_gate=True)
    model.set_integrator("semi_implicit", dt=0.02, decimation=4)
    bias = model.net[-1].bias
    contact = model.wm_out + model.obj_out_dim + model.single_contact_dim
    rotation = torch.eye(3).expand(2, 1, 3, 3)
    speed = torch.tensor([[[0.0, 0.0, 0.0]], [[0.2, 0.0, 0.0]]], requires_grad=True)
    box = torch.zeros(2, 1, 3), rotation, speed, torch.zeros_like(speed)
    rob = _dummy_robot_state(2)
    valid, props = torch.ones(2, 1, dtype=torch.bool), torch.ones(2, 1, 5)
    action, empty = torch.zeros(2, 23), torch.empty(2, 0)
    with torch.no_grad():
        bias[model.wm_out] = -0.1
        bias[contact:] = -8.0
        bias[contact] = -6.0
    _, next_box, _, _, _ = model.step_hoi(rob, box, valid, props, action, empty, empty)
    next_speed = next_box[2][:, 0, 0]
    assert next_speed[0].abs() < 0.001
    assert 0.099 < next_speed[1] < 0.102
    next_speed[0].backward()
    assert torch.isfinite(speed.grad).all()
    assert bias.grad[contact] < 0
    with torch.no_grad():
        bias[contact] = 6.0
        _, next_box, _, _, _ = model.step_hoi(rob, box, valid, props, action, empty, empty)
        assert next_box[2][0, 0, 0] < -0.099
    ungated = MultiObjectWorldModel(0, 9, 0, max_objects=1, hidden=(16, 16))
    ungated.load_state_dict(model.state_dict(), strict=True)


def test_decoupled_slide_and_action_gradient():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        model = MultiObjectWorldModel(0, 9, 0, max_objects=1, hidden=(32, 32), decoupled_object_dynamics=True)
    model.set_integrator("semi_implicit", dt=0.02, decimation=4)
    head = model.net[-1]
    with torch.no_grad():
        # Ensure the contact increment actually depends on the action.
        head.weight[model.wm_out, 0] = 0.3
        head.bias[-9:] = -60
        model.obj_free_net[-1].bias[0] = -0.02
    rob = _dummy_robot_state(2)
    v = torch.tensor([[[0., 0., 0.]], [[0.4, 0., 0.]]], requires_grad=True)
    box = torch.zeros_like(v), torch.eye(3).expand(2, 1, 3, 3), v, torch.zeros_like(v)
    valid, props = torch.ones(2, 1, dtype=torch.bool), torch.ones(2, 1, 5)
    a, empty = torch.zeros(2, 23, requires_grad=True), torch.empty(2, 0)
    state = rob
    obj = box
    for _ in range(8):
        state, obj, *_ = model.step_hoi(state, obj, valid, props, a, empty, empty)
    speed = obj[2][:, 0, 0]
    assert speed[0].abs() < 1e-12 and 0.239 < speed[1] < 0.241
    ga, gv, gf = torch.autograd.grad(speed.sum(), (a, v, model.obj_free_net[-1].bias))
    assert ga.abs().max() < 1e-12 and torch.isfinite(gv).all() and gf[0] > 7
    with torch.no_grad():
        head.bias[-9:] = 30
    _, pushed, *_ = model.step_hoi(rob, box, valid, props, a, empty, empty)
    assert torch.autograd.grad(pushed[2].sum(), a)[0].norm() > 1e-5


def test_free_object_frame_and_mask():
    model = MultiObjectWorldModel(0, 9, 0, max_objects=2, hidden=(16, 16),
                                  object_velocity_gate=True, decoupled_object_dynamics=True)
    model.set_integrator("semi_implicit", dt=0.02, decimation=4)
    with torch.no_grad():
        model.net[-1].bias[-9:] = -60
        model.obj_free_net[-1].weight.fill_(0.01)
    valid = torch.tensor([[True, False]])
    props = torch.ones(1, 2, 5)
    action, empty = torch.zeros(1, 23), torch.empty(1, 0)
    pos, rot, vel, ang = _dummy_obj_state(1, 2)
    yaw = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    shifted = pos @ yaw.T + torch.tensor([3., 5., 0.]), yaw @ rot, vel @ yaw.T, ang @ yaw.T
    def step(obj):
        return model.step_hoi(_dummy_robot_state(1), obj, valid, props, action, empty, empty)[1]
    original, transformed = step((pos, rot, vel, ang)), step(shifted)
    for k in (2, 3):
        torch.testing.assert_close(transformed[k], original[k] @ yaw.T)
        assert torch.count_nonzero(original[k][:, 1]) == 0


@pytest.mark.parametrize("object_velocity_gate,decoupled", [(False, False), (True, False), (False, True)])
def test_warm_start_from_static_world_model(object_velocity_gate, decoupled):
    SCAN, C, XI, Z, J, K = 187, 9, 110, 32, 23, 3
    static_wm = WorldModel(scan_dim=SCAN, num_contact=C, xi_dim=XI, z_dim=Z, hidden=(64, 64), num_joints=J, act=torch.nn.GELU)
    hoi_wm = MultiObjectWorldModel(scan_dim=SCAN, num_contact=C, xi_dim=XI, z_dim=Z, max_objects=K, hidden=(64, 64),
                                   num_joints=J, object_velocity_gate=object_velocity_gate,
                                   decoupled_object_dynamics=decoupled)
    with torch.no_grad():
        hoi_wm.net[-1].bias.fill_(1.0)
        if decoupled:
            hoi_wm.obj_free_net[-1].weight.fill_(1.0)
            hoi_wm.obj_free_net[-1].bias.fill_(1.0)
    hoi_wm.load_from_static_wm(static_wm.state_dict())
    obj_start = hoi_wm.wm_out
    obj_stop = obj_start + hoi_wm.obj_out_dim
    assert torch.count_nonzero(hoi_wm.net[-1].bias[obj_start:obj_stop]) == 0
    assert (hoi_wm.net[-1].bias[obj_stop + C:obj_stop + 2 * C] == -3).all()
    restored = MultiObjectWorldModel(SCAN, C, XI, z_dim=Z, max_objects=K, hidden=(64, 64),
                                     decoupled_object_dynamics=decoupled)
    restored.load_state_dict(hoi_wm.state_dict(), strict=True)
    if decoupled:
        assert hoi_wm.obj_free_net[0].in_features == 15
        assert torch.count_nonzero(hoi_wm.obj_free_net(torch.randn(2, K, 15))) == 0
        assert not any(k.startswith("obj_free_net.") for k in static_wm.state_dict())
        assert torch.count_nonzero(hoi_wm.net[-1].weight[hoi_wm.wm_out:hoi_wm.wm_out + K * 6]) == 0
    else:
        assert hoi_wm.obj_free_net is None
        assert not any(k.startswith("obj_free_net.") for k in hoi_wm.state_dict())
    # Verify robot columns copied and object columns zeroed
    old_in = static_wm.in_dim
    assert torch.allclose(hoi_wm.net[0].weight[:, :old_in], static_wm.net[0].weight[:, :old_in])
    assert torch.allclose(hoi_wm.net[0].weight[:, old_in : hoi_wm.in_dim], torch.zeros_like(hoi_wm.net[0].weight[:, old_in : hoi_wm.in_dim]))


def test_static_actor_warm_start_preserves_actions_and_normalizer():
    def actor_critic(width):
        model = torch.nn.Module()
        model.actor = torch.nn.Sequential(torch.nn.Linear(width, 8), torch.nn.ELU(), torch.nn.Linear(8, 2))
        model.critic = torch.nn.Linear(3, 1)
        model.std = torch.nn.Parameter(torch.tensor([0.4, 0.7]))
        return model

    old, new = actor_critic(4), actor_critic(7)
    old_norm, new_norm = EmpiricalNormalization(4), EmpiricalNormalization(7)
    old_norm.update(torch.randn(64, 4) * 2 + 1)
    old_norm.eval()
    new_norm.eval()
    critic_before = new.critic.weight.detach().clone()
    obs = torch.randn(16, 7)
    checkpoint = {"model_state_dict": old.state_dict(), "policy_normalizer_state_dict": old_norm.state_dict()}
    expand_flat_actor(new, new_norm, checkpoint, 4, obs)
    torch.testing.assert_close(new.actor(new_norm(obs)), old.actor(old_norm(obs[:, :4])))
    obs[:, 4:] += 100
    torch.testing.assert_close(new.actor(new_norm(obs)), old.actor(old_norm(obs[:, :4])))
    assert torch.count_nonzero(new.actor[0].weight[:, 4:]) == 0
    torch.testing.assert_close(new_norm.mean[4:], torch.zeros(3))
    torch.testing.assert_close(new_norm._var[..., 4:], torch.ones(1, 3))
    assert new_norm.count == old_norm.count
    torch.testing.assert_close(new.std, old.std)
    torch.testing.assert_close(new.critic.weight, critic_before)


def test_hoi_planner_dual_stream_and_loss():
    B, K, PPF = 6, 3, 6
    M = 6 * PPF
    planner = HoiAttentionContactPlanner(d=96, num_heads=32, obj_pt_feat_dim=9)
    static_planner = AttentionContactPlanner(d=96, num_heads=32)
    planner.load_from_static_planner(static_planner.state_dict())

    S_rob = _dummy_robot_state(B)
    S_obj = _dummy_obj_state(B, K)
    obj_valid = torch.tensor([[True, False, True]] * B)
    half_extents = torch.full((B, K, 3), 0.25)
    local_pts, local_norms = sample_box_surface_points(half_extents, points_per_face=PPF)
    obj_feat, obj_pos, obj_pts_valid = transform_object_surface_points(S_rob, S_obj, local_pts, local_norms, obj_valid)
    assert obj_feat.shape == (B, K * M, 9)
    assert obj_pos.shape == (B, K * M, 3)
    assert obj_pts_valid.shape == (B, K * M)

    proprio = torch.randn(B, 375)
    goal = torch.randn(B, 3)
    terrain_pts = torch.randn(B, 187, 3)

    out = planner.forward_hoi(proprio, goal, terrain_pts, obj_feat, obj_pts_valid)
    assert out["alpha"].shape == (B, 9, 187 + K * M)
    assert out["occ_logit"].shape == (B, 9)
    # Masked-out object points must receive exactly 0 attention weight
    invalid_alpha = out["alpha"][:, :, 187:][~obj_pts_valid[:, None, :].expand(-1, 9, -1)]
    assert torch.allclose(invalid_alpha, torch.zeros_like(invalid_alpha))

    targets, valid = planner.decode_hoi(out, terrain_pts, obj_pos, k=1)
    assert targets.shape == (B, 9, 3) and valid.shape == (B, 9)

    tgt_pos = torch.randn(B, 9, 3) * 0.3
    tgt_flag = torch.randint(0, 2, (B, 9)).bool()
    loss, info = hoi_planner_loss(out, terrain_pts, obj_pos, obj_pts_valid, tgt_pos, tgt_flag)
    assert torch.isfinite(loss) and "affordance" in info and "occupancy" in info


def test_hoi_hindsight_and_stage3_rewards():
    T = 100
    # Horizontal-only force (pushing a box laterally) must trigger contact in label_episode_hoi
    f_xyz = torch.zeros(T, 9, 3)
    f_xyz[20:40, 7, 0] = 15.0  # left_hand horizontal push (F_z == 0!)
    body_pos = torch.zeros(T, 9, 3)
    body_pos[:, 7, 0] = 0.4
    base_pos = torch.zeros(T, 3)
    base_yaw = torch.zeros(T)
    tgt_pos, tgt_flag = label_episode_hoi(f_xyz, body_pos, base_pos, base_yaw)
    assert tgt_flag[10, 7].item() is True
    assert torch.allclose(tgt_pos[10, 7], torch.tensor([0.4, 0.0, 0.0]), atol=1e-5)

    # Stage 3 soft vs hard goal rewards + termination + critic features
    B, K = 4, 2
    S_rob = _dummy_robot_state(B)
    S_obj = _dummy_obj_state(B, K)
    obj_valid = torch.ones(B, K, dtype=torch.bool)
    obj_props = torch.ones(B, K, 5) * 0.2
    rew_soft = hoi_object_goal_rewards(S_obj, S_obj[0], S_obj[1], obj_valid, hard=False)
    rew_hard = hoi_object_goal_rewards(S_obj, S_obj[0], S_obj[1], obj_valid, hard=True)
    assert (rew_hard["place_obj_at_goal"] > 0.99).all()
    assert (rew_soft["place_obj_at_goal"] > 0.5).all()
    term = hoi_object_termination(S_obj, S_obj, obj_valid, hard=False)
    assert (term < 0.01).all()
    cf = hoi_critic_features(S_rob, S_obj, obj_valid, obj_props, S_obj[0], S_obj[1])
    assert cf.shape[0] == B

    # Buffer & HoiHindsightReplay smoke test
    buf = ACPReplayBuffer(T=32, N=4, device="cpu", max_objects=K, obj_prop_dim=5)
    assert "obj_s" in buf.window_keys and "contact_obj" in buf.window_keys
    rep = HoiHindsightReplay(capacity=64, num_obj_points=K * 36, device="cpu")
    assert len(rep) == 0
    cfg = ACPHoiRunnerCfg()
    assert cfg.max_objects == 4
