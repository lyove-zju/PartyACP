"""Fit and evaluate the single-box world model without policy updates."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from instinct_mj.rl.acp.config import ACPRunnerCfg
from instinct_mj.rl.acp.hoi_world_model import MultiObjectWorldModel, hoi_object_wm_loss, object_invariant_features, unflatten_object_state
from instinct_mj.rl.acp.runner import wm_state_error
from instinct_mj.rl.supermimic.mdp import invariant_features
from instinct_mj.rl.supermimic.rotations import quat_to_mat
from .hoi_push_data import DECIMATION, DT

HORIZON = 8
BATCH_SIZE = 128
HIDDEN = (256, 256, 256)
NOMINAL = tuple(float(x) for x in ACPRunnerCfg().wm_nominal.split(","))
PUSH_MARGIN = 0.10
QUIET_DRIFT_M = 0.002


def robot_state(packed):
    p, q, v, w, joints, joint_vel = packed.split((3, 4, 3, 3, 23, 23), dim=-1)
    return p, quat_to_mat(q), v, w, joints, joint_vel


def make_model(device, *, object_velocity_gate=False):
    model = MultiObjectWorldModel(0, 9, 0, max_objects=1, hidden=HIDDEN,
                                  object_velocity_gate=object_velocity_gate).to(device)
    model.set_integrator("semi_implicit", dt=DT, decimation=DECIMATION)
    return model


def rollout(model, robot, box, actions, properties):
    n = actions.shape[0]
    valid = torch.ones((n, 1), dtype=torch.bool, device=actions.device)
    props = properties.expand(n, 1, -1)
    empty = actions.new_empty(n, 0)
    states, objects, contacts = [], [], []
    for action in actions.unbind(dim=1):
        robot, box, _, logits, _ = model.step_hoi(robot, box, valid, props, action, empty, empty)
        states.append(robot)
        objects.append(box)
        contacts.append(logits)
    robot_seq = tuple(torch.stack(fields, dim=1) for fields in zip(*states))
    box_seq = tuple(torch.stack(fields, dim=1) for fields in zip(*objects))
    return robot_seq, box_seq, torch.stack(contacts, dim=1)


def initialize_norm(model, robot, box, actions, properties):
    robot = robot_state(robot.flatten(0, 1))
    box = unflatten_object_state(box.flatten(0, 1).unsqueeze(1))
    valid = torch.ones_like(box[0][..., 0], dtype=torch.bool)
    obj = object_invariant_features(robot, box, valid, properties.expand(*valid.shape, -1))
    model.in_norm.update(torch.cat((invariant_features(robot), actions.flatten(0, 1), obj), dim=-1))


def fit(data, properties, train, steps, masked, branches=None, *, object_velocity_gate=False):
    torch.manual_seed(42)
    model = make_model(properties.device, object_velocity_gate=object_velocity_gate)
    actions = data["action"] if not masked else torch.zeros_like(data["action"])
    norm_robot, norm_box, norm_actions = data["robot"][train, :-1], data["box"][train, :-1], actions[train]
    if branches is not None:
        branch_actions = torch.zeros_like(branches["action"]) if masked else branches["action"]
        norm_robot = torch.cat((norm_robot.flatten(0, 1), branches["robot"][:, :-1].flatten(0, 1)))[:, None]
        norm_box = torch.cat((norm_box.flatten(0, 1), branches["box"][:, :-1].flatten(0, 1)))[:, None]
        norm_actions = torch.cat((norm_actions.flatten(0, 1), branch_actions.flatten(0, 1)))[:, None]
    initialize_norm(model, norm_robot, norm_box, norm_actions, properties)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, fused=properties.is_cuda)
    starts = data["action"].shape[1] - HORIZON + 1
    # Use identical windows for the full model and the separately fitted ablation.
    rng = np.random.default_rng(1729)
    offsets = torch.arange(HORIZON, device=properties.device)
    for step in range(1, steps + 1):
        nominal_count = BATCH_SIZE if branches is None else BATCH_SIZE // 2
        episode = train[torch.as_tensor(rng.integers(len(train), size=nominal_count), device=train.device)]
        begin = torch.as_tensor(rng.integers(starts, size=nominal_count), device=train.device)
        time = begin[:, None] + offsets
        state_time = begin[:, None] + torch.arange(HORIZON + 1, device=train.device)
        robot = data["robot"][episode[:, None], state_time]
        box = data["box"][episode[:, None], state_time]
        command = actions[episode[:, None], time]
        force = data["force"][episode[:, None], time]
        if branches is not None:
            idx = torch.as_tensor(rng.integers(len(branch_actions), size=BATCH_SIZE - nominal_count), device=train.device)
            robot = torch.cat((robot, branches["robot"][idx]))
            box = torch.cat((box, branches["box"][idx]))
            command = torch.cat((command, branch_actions[idx]))
            force = torch.cat((force, branches["force"][idx]))
        rob0 = robot_state(robot[:, 0])
        box0 = unflatten_object_state(box[:, 0, None])
        joint_seq, box_seq, contact_logits = rollout(model, rob0, box0, command, properties)
        robot_target = robot_state(robot[:, 1:])
        box_target = unflatten_object_state(box[:, 1:].unsqueeze(2))
        contact_target = (force > 1).float()
        loss_robot = wm_state_error(joint_seq, robot_target, NOMINAL).mean()
        loss_box = hoi_object_wm_loss(box_seq, box_target, torch.ones_like(contact_target[..., :1], dtype=torch.bool))
        loss_contact = F.binary_cross_entropy_with_logits(contact_logits, contact_target)
        loss = loss_robot + loss_box + 0.5 * loss_contact
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in {1, steps} or step % 100 == 0:
            print(f"masked={masked} step={step} robot={loss_robot.item():.5f} box={loss_box.item():.5f} bce={loss_contact.item():.5f}")
    return model.eval()


@torch.no_grad()
def evaluate(models, data, validation, properties):
    device = properties.device
    starts = data["action"].shape[1] - HORIZON + 1
    episode = validation.repeat_interleave(starts)
    begin = torch.arange(starts, device=device).repeat(len(validation))
    steps = begin[:, None] + torch.arange(HORIZON, device=device)
    box0 = data["box"][episode, begin]
    truth = data["box"][episode, begin + HORIZON]
    phase = data["phase"][episode[:, None], steps]
    pushing = (phase == 2).sum(dim=-1) >= HORIZON // 2
    quiet = (phase == 0).all(dim=-1) & (box0[:, 7:10].norm(dim=-1) < 0.01)
    assert pushing.any() and quiet.any()

    predictions = {
        "constant_velocity": (box0[:, :3] + HORIZON * DT * box0[:, 7:10], box0[:, 7:10]),
    }
    for name, model in models.items():
        positions, velocities = [], []
        for idx in torch.arange(len(episode), device=device).split(BATCH_SIZE):
            ep, t, seq = episode[idx], begin[idx], steps[idx]
            actions = data["action"][ep[:, None], seq]
            if name == "masked_action":
                actions = torch.zeros_like(actions)
            _, box_seq, _ = rollout(model, robot_state(data["robot"][ep, t]), unflatten_object_state(box0[idx, None]), actions, properties)
            positions.append(box_seq[0][:, -1, 0])
            velocities.append(box_seq[2][:, -1, 0])
        predictions[name] = torch.cat(positions), torch.cat(velocities)
    scores = {}
    for name, (position, velocity) in predictions.items():
        scores[name] = {
            "push_position_rmse_m": (position[pushing].sub(truth[pushing, :3]).square().sum(-1).mean().sqrt().item()),
            "push_velocity_rmse_m_s": (velocity[pushing].sub(truth[pushing, 7:10]).square().sum(-1).mean().sqrt().item()),
            "quiet_drift_rmse_m": (position[quiet].sub(box0[quiet, :3]).square().sum(-1).mean().sqrt().item()),
        }
    full = scores["full"]
    passed = full["quiet_drift_rmse_m"] <= QUIET_DRIFT_M and all(
        full[key] <= (1 - PUSH_MARGIN) * scores[baseline][key]
        for baseline in ("constant_velocity", "masked_action")
        for key in ("push_position_rmse_m", "push_velocity_rmse_m_s")
    )
    return dict(push_windows=int(pushing.sum()), quiet_windows=int(quiet.sum()), scores=scores, prediction_passed=passed,
                margin=PUSH_MARGIN, quiet_limit_m=QUIET_DRIFT_M)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    with np.load(args.dataset) as src:
        data = {key: torch.as_tensor(src[key], device=device).float() for key in ("robot", "box", "action", "force", "phase")}
        train = torch.as_tensor(src["train"], device=device)
        validation = torch.as_tensor(src["validation"], device=device)
        properties = torch.as_tensor(src["box_props"], device=device).float()
    models = {"full": fit(data, properties, train, args.steps, False), "masked_action": fit(data, properties, train, args.steps, True)}
    for name, model in models.items():
        torch.save(model.state_dict(), args.output / f"{name}.pt")
    summary = evaluate(models, data, validation, properties)
    if device.type == "cuda":
        summary["torch_peak_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    (args.output / "prediction.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
