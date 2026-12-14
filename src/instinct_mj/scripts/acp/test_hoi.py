"""Unit tests for PartyACP multi-object HOI + visual-latent SuperMimic + dual-stream ACP planner."""

from __future__ import annotations

from types import SimpleNamespace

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
from instinct_mj.rl.acp.hoi_runner import AcpBoxRunner
from instinct_mj.rl.acp.hoi_warm_start import expand_flat_actor
from instinct_mj.rl.acp.hoi_world_model import (
    OBJ_STATE_DIM,
    BoxContactSpheres,
    MultiObjectWorldModel,
    box_link_features,
    flatten_object_state,
    hoi_branch_response_loss,
    hoi_ghost_response_loss,
    hoi_object_contact_bce,
    hoi_object_wm_loss,
    sample_box_surface_points,
    scaled_contact_features,
    transform_object_surface_points,
    unflatten_object_state,
)
from instinct_mj.rl.acp.planner import AttentionContactPlanner
from instinct_mj.rl.supermimic.networks import WorldModel
from instinct_mj.tasks.acp.hoi_scene import box_rewards


def test_gate_bce_uses_strongest_link_and_any_contact():
    logits = torch.full((1, 2, 9), -8.0)
    logits[..., 4] = 2.0
    logits.requires_grad_()
    hit = torch.zeros_like(logits, dtype=torch.bool)
    hit[:, 1, 7] = True
    loss = hoi_object_contact_bce(logits, hit)
    torch.testing.assert_close(loss, torch.nn.functional.softplus(torch.tensor([[2.0, -2.0]])))
    loss.sum().backward()
    assert logits.grad[0, 0, 4] > 0 and logits.grad[0, 1, 4] < 0
    assert logits.grad.count_nonzero() == 2


def test_ghost_excludes_entire_pair_and_handles_empty_mask():
    p = torch.zeros(3, 2, 8, 3)
    v = torch.zeros_like(p)
    p[:, 0, 0, 1] = 0.005
    v[:, 1, 7, 2] = 0.05
    p.requires_grad_()
    v.requires_grad_()
    hit = torch.zeros(3, 2, 8, dtype=torch.bool)
    hit[1, 0, 7] = hit[2, 1, 0] = True
    loss = hoi_ghost_response_loss(p, v, hit)
    torch.testing.assert_close(loss, torch.tensor(2.0 / 8))
    loss.backward()
    for x in (p, v):
        assert x.grad[0].count_nonzero() == 2 and x.grad[1:].count_nonzero() == 0
    zero = hoi_ghost_response_loss(p, v, torch.ones_like(hit))
    assert zero.item() == 0
    assert all(g.count_nonzero() == 0 for g in torch.autograd.grad(zero, (p, v)))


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


def test_box_link_features_motion_and_boundary_gradients():
    p = torch.tensor([[[1.2, 0., 0.], [0., -0.8, 0.], [0., 0., 0.], [1., 1., 0.]]], requires_grad=True)
    v = torch.tensor([[[-1., 3., 0.], [2., -1., 0.], [0., 0., 0.], [0., 0., 0.]]], requires_grad=True)
    center = torch.zeros(1, 1, 3, requires_grad=True)
    spin = torch.tensor([[[0., 0., 2.]]], requires_grad=True)
    obj = center, torch.eye(3)[None, None], torch.zeros_like(center), spin
    f = box_link_features(p, v, obj, torch.ones_like(center))
    # The rotating surface travels at +2 y on the +x face and +2 x on the -y face.
    expected = torch.tensor([[.2, 1., 0., 0., 1., 1.], [-.2, 0., -1., 0., -1., 0.]])
    torch.testing.assert_close(f[0, 0, :2], expected, atol=2e-6, rtol=0)
    # Contributions from opposite faces can cancel for a shared box; check the +x face alone.
    dp, dv, dc, dw = torch.autograd.grad(f[0, 0, 0].sum(), (p, v, center, spin), retain_graph=True)
    torch.testing.assert_close(dp[0, 0], -dc[0, 0])
    torch.testing.assert_close(dp[0, 0, 0], torch.tensor(1.0))
    torch.testing.assert_close(dv[0, 0, 0], torch.tensor(-1.0))
    torch.testing.assert_close(dw[0, 0, 2], torch.tensor(-1.0))
    for grad in torch.autograd.grad(f.sum(), (p, v, center, spin)):
        assert torch.isfinite(grad).all()
    yaw = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    rotated = center, yaw[None, None], obj[2], spin
    torch.testing.assert_close(box_link_features(p @ yaw.T, v @ yaw.T, rotated, torch.ones_like(center)), f)


def test_scaled_contact_features_and_gap_forecast():
    x = torch.tensor([[.01, 1., 0., 0., .5, .25], [.01, 1., 0., 0., -.5, .25]], requires_grad=True)
    scaled = scaled_contact_features(x, dt=.02)
    torch.testing.assert_close(scaled, torch.tensor([[.2, 1., 0., 0., 1., .5, 0.], [.2, 1., 0., 0., -1., .5, .4]]))
    grad = torch.autograd.grad(scaled[:, -1].sum(), x)[0]
    torch.testing.assert_close(grad[:, 0], torch.full((2,), 20.))
    torch.testing.assert_close(grad[:, 4], torch.full((2,), -.4))


def test_geometry_transfer_and_independent_bce():
    kin = SimpleNamespace(num_primary=1, forward=lambda p, R, v, *args: (p[:, None], None, v[:, None], None))
    opts = dict(scan_dim=0, num_contact=1, xi_dim=0, hidden=(16,), max_objects=2, contact_kinematics=kin)
    old = MultiObjectWorldModel(**opts)
    model = MultiObjectWorldModel(**opts, calibrate_contact_geometry=True)
    with torch.no_grad():
        old.contact_geometry_net[-1].weight.fill_(.1)
    model.load_hoi_weights(old.state_dict())
    assert not model.contact_geometry_net[0].weight[:, -1].count_nonzero()
    B = 3
    args = (_dummy_robot_state(B), _dummy_obj_state(B, 2), torch.tensor([[True, False], [True, True], [False, False]]),
            torch.ones(B, 2, 5), torch.zeros(B, 23), torch.empty(B, 0), torch.empty(B, 0))
    for m in (old, model):
        m.set_integrator("semi_implicit", dt=.02, decimation=4)
    pred = model.step_hoi(*args, return_geometry=True)
    torch.testing.assert_close(pred[:5], old.step_hoi(*args))
    torch.testing.assert_close(pred[:5], model.step_hoi(*args))
    aux = pred[5]
    assert aux.shape == (B, 1) and aux[2].item() == 0.
    torch.testing.assert_close(pred[3][:2], aux[:2] - 3.)
    torch.nn.functional.binary_cross_entropy_with_logits(aux[:2], torch.zeros_like(aux[:2])).backward()
    assert model.contact_geometry_net[-1].weight.grad.abs().max() > 0
    assert model.contact_geometry_net[0].weight.grad[:, -1].abs().max() > 0
    assert all(p.grad is None for p in model.net.parameters())


def test_contact_spheres_select_by_surface_gap_and_transport_velocity():
    spheres = BoxContactSpheres([
        ([[0., .5, 0.], [0., -.5, 0.]], [.2, .1]),
        ([[0., 0., 0.]], [.1]),
    ])
    p = torch.zeros(1, 2, 3, requires_grad=True)
    spin = torch.tensor([[[0., 0., 2.], [0., 0., 0.]]], requires_grad=True)
    rot = torch.eye(3).expand(1, 2, 3, 3)
    v = torch.zeros_like(p)
    centers = torch.tensor([[[-2., 0., 0.], [2., -.6, 0.]]])
    half = torch.tensor([[[1., 1., 1.], [1., .2, .2]]])
    f = spheres((p, rot, v, spin), (centers, rot, v, v), half)
    assert f.shape == (1, 2, 2, 6)
    # Both centers have the same gap to box 0. The larger radius wins.
    torch.testing.assert_close(f[0, :, 0, 0], torch.tensor([.8, .9]), atol=2e-6, rtol=0)
    torch.testing.assert_close(f[0, :, 0, 4], torch.ones(2))
    torch.testing.assert_close(f[0, :, 1, 4], torch.zeros(2))
    dp, dw = torch.autograd.grad(f[0, 0, 0, 0] + f[0, 0, 0, 4], (p, spin))
    torch.testing.assert_close(dp[0, 0, 0], torch.tensor(1.))
    torch.testing.assert_close(dw[0, 0, 2], torch.tensor(.5))
    assert not dp[0, 1].count_nonzero() and not dw[0, 1].count_nonzero()


def test_sphere_checkpoint_requires_matching_geometry():
    options = dict(scan_dim=0, num_contact=1, xi_dim=0, hidden=(16,), max_objects=1, decoupled_object_dynamics=True)
    baseline = MultiObjectWorldModel(**options)
    kin = SimpleNamespace(num_primary=1)
    options["contact_kinematics"] = kin
    origin = MultiObjectWorldModel(**options)
    sphere = MultiObjectWorldModel(**options, contact_spheres=BoxContactSpheres([([[.2, 0., 0.]], [.1])]))
    sphere.load_hoi_weights(baseline.state_dict())
    assert not sphere.contact_geometry_net[-1].weight.count_nonzero()
    sphere.load_hoi_weights(sphere.state_dict())
    with pytest.raises(RuntimeError):
        origin.load_hoi_weights(sphere.state_dict())
    with pytest.raises(RuntimeError):
        sphere.load_hoi_weights(origin.state_dict())


def test_geometry_warm_start_and_per_object_gates():
    kin = SimpleNamespace(num_primary=1, forward=lambda p, R, v, *args: (p[:, None], None, v[:, None], None))
    options = dict(scan_dim=0, num_contact=1, xi_dim=0, hidden=(16,), max_objects=4, decoupled_object_dynamics=True)
    old = MultiObjectWorldModel(**options)
    net = MultiObjectWorldModel(**options, contact_kinematics=kin)
    net.set_integrator("semi_implicit", dt=.02, decimation=4)
    with torch.no_grad():
        old.net[-1].bias[old.wm_out:old.wm_out + 24:6] = 1.
        old.net[-1].bias[-1] = 0.
        net.contact_geometry_net[-1].weight.fill_(1.)
    net.load_hoi_weights(old.state_dict())
    assert not net.contact_geometry_net[-1].weight.count_nonzero()
    assert not net.contact_geometry_net[-1].bias.count_nonzero()
    broken = dict(net.state_dict())
    del broken["contact_geometry_net.0.weight"]
    with pytest.raises(RuntimeError):
        net.load_hoi_weights(broken)
    # Make the correction equal to SDF so that each valid box must get its own gate.
    net.contact_geometry_net = torch.nn.Linear(6, 1, bias=False)
    with torch.no_grad():
        net.contact_geometry_net.weight.copy_(torch.tensor([[1., 0., 0., 0., 0., 0.]]))
    state = _dummy_robot_state(1)
    centers = state[0][:, None] + torch.tensor([[[1., 0., 0.], [2., 0., 0.], [5., 0., 0.], [8., 0., 0.]]])
    zeros = torch.zeros_like(centers)
    boxes = centers, torch.eye(3).expand(1, 4, 3, 3), zeros, zeros
    valid = torch.tensor([[True, True, False, False]])
    _, obj, _, contact, _ = net.step_hoi(
        state, boxes, valid, torch.ones(1, 4, 5), torch.zeros(1, 23), torch.empty(1, 0), torch.empty(1, 0)
    )
    torch.testing.assert_close(contact, torch.ones(1, 1))
    torch.testing.assert_close(obj[2][0, :, 0], torch.tensor([.5, .7310586, 0., 0.]))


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


def test_branch_response_loss_cancels_shared_error_and_scores_all_steps():
    target = torch.zeros(2, 2, 8, 3)
    target[:, 0, :, 0] = 0.1
    pos = target + 0.5
    vel = target - 0.3
    pos[:, 0, 1, 1] += 0.02
    vel[:, 1, 2, 2] -= 0.2
    loss = hoi_branch_response_loss(pos.requires_grad_(), vel.requires_grad_(), target, target)
    torch.testing.assert_close(loss, torch.tensor(2 / 8))
    loss.backward()
    for x in (pos, vel):
        assert x.grad.abs().max() > 0
        torch.testing.assert_close(x.grad[:, 0], -x.grad[:, 1])
    with pytest.raises(ValueError):
        hoi_branch_response_loss(pos[:, :1], vel, target, target)


def test_load_decoupled_checkpoint_preserves_object_heads(tmp_path):
    def make(split):
        return MultiObjectWorldModel(0, 9, 0, max_objects=1, hidden=(16, 16), decoupled_object_dynamics=split)

    model = make(True)
    with torch.no_grad():
        model.obj_free_net[-1].bias.fill_(0.125)
        model.net[-1].weight[model.wm_out].fill_(0.5)
        model.in_norm.mean[-1] = 0.9
    path = tmp_path / "split.pt"
    torch.save(model.state_dict(), path)
    runner = SimpleNamespace(wm=make(True), device="cpu")
    AcpBoxRunner.warm_start_world_model(runner, path)
    torch.testing.assert_close(runner.wm.state_dict(), model.state_dict())
    runner.wm = make(False)
    with pytest.raises(ValueError, match="decoupled_object_dynamics"):
        AcpBoxRunner.warm_start_world_model(runner, path)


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
