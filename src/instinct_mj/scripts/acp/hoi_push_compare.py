"""Fit matched models with branch data and evaluate held-out interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from instinct_mj.rl.acp.hoi_world_model import unflatten_object_state
from .hoi_push_fit import BATCH_SIZE, HORIZON, evaluate, fit, make_model, robot_state, rollout


@torch.no_grad()
def evaluate_branches(models, branch, properties, kinds):
    robot, box, action = branch["robot"], branch["box"], branch["action"]
    roots, alternatives = action.shape[:2]
    robot0, box0 = robot[:, :, 0].flatten(0, 1), box[:, :, 0].flatten(0, 1)
    commands = action.flatten(0, 1)
    truth = box[:, :, -1, :3]
    truth_pairs = truth[:, 1:5] - truth[:, 5:9]
    scores = {}
    for name, model in models.items():
        endpoints = []
        for idx in torch.arange(len(commands), device=commands.device).split(BATCH_SIZE):
            a = commands[idx] if "masked" not in name else torch.zeros_like(commands[idx])
            _, predicted, _ = rollout(model, robot_state(robot0[idx]), unflatten_object_state(box0[idx, None]), a, properties)
            endpoints.append(predicted[0][:, -1, 0])
        pred = torch.cat(endpoints).reshape(roots, alternatives, 3)
        delta = pred[:, 1:5] - pred[:, 5:9]
        scores[name] = {}
        for kind in ("stable", "approach"):
            select = torch.as_tensor(kinds == kind, device=commands.device)
            resolvable = (truth_pairs[select, :, 0].abs() >= 0.001)
            sign = delta[select, :, 0] * truth_pairs[select, :, 0] > 0
            scores[name][kind] = {
                "roots": int(select.sum()),
                "position_rmse_mm": (pred[select].sub(truth[select]).square().sum(-1).mean().sqrt().item() * 1000),
                "paired_response_rmse_mm": (delta[select].sub(truth_pairs[select]).square().sum(-1).mean().sqrt().item() * 1000),
                "resolvable_pairs": int(resolvable.sum()),
                "same_sign": int((sign & resolvable).sum()),
            }
    return scores


@torch.no_grad()
def dynamics_diagnostics(models, data, validation, properties):
    """Measure teacher-forced contact calibration and eight-step free sliding."""
    device = properties.device
    boxes = data["box"][validation]
    robots = data["robot"][validation]
    actions = data["action"][validation]
    free = ~(data["force"][validation] > 1).any(dim=-1)
    speed = boxes[..., 7:10].norm(dim=-1)
    quiet = free & (speed[:, :-1] < 0.01)
    angular_speed = boxes[:, :-1, 10:13].norm(dim=-1)
    quiet &= angular_speed < 0.05
    start_speed = speed[:, :-HORIZON]
    target_drop = start_speed - speed[:, HORIZON:]
    sliding = free.unfold(1, HORIZON, 1).all(dim=-1) & (start_speed >= 0.05) & (target_drop > 0)
    episode, start = sliding.nonzero(as_tuple=True)
    step_offset = torch.arange(HORIZON, device=device)
    flat_boxes = boxes[:, :-1].flatten(0, 1)
    flat_robots = robots[:, :-1].flatten(0, 1)
    flat_actions = actions.flatten(0, 1)
    scores = {}
    for name, model in models.items():
        contact_probs = []
        for begin in range(0, len(flat_actions), BATCH_SIZE):
            selected = slice(begin, begin + BATCH_SIZE)
            action = flat_actions[selected, None]
            if "masked" in name:
                action = torch.zeros_like(action)
            _, _, logits = rollout(model, robot_state(flat_robots[selected]),
                                    unflatten_object_state(flat_boxes[selected, None]), action, properties)
            contact_probs.append(logits[:, 0].amax(dim=-1).sigmoid())
        probability = torch.cat(contact_probs).view_as(free)
        free_prob = probability[free]
        current = {
            "no_contact_frames": int(free.sum()),
            "mean_p_contact_no_contact": free_prob.mean().item(),
            "fraction_no_contact_p_below_0p02": (free_prob < 0.02).float().mean().item(),
            "mean_p_contact_quiet": probability[quiet].mean().item(),
            "sliding_windows": len(start),
        }
        if len(start):
            command = actions[episode[:, None], start[:, None] + step_offset]
            if "masked" in name:
                command = torch.zeros_like(command)
            _, predicted, _ = rollout(model, robot_state(robots[episode, start]),
                                       unflatten_object_state(boxes[episode, start, None]), command, properties)
            terminal_speed = predicted[2][:, -1, 0].norm(dim=-1)
            predicted_drop = start_speed[sliding] - terminal_speed
            current.update(
                mean_true_speed_drop_m_s=target_drop[sliding].mean().item(),
                mean_pred_speed_drop_m_s=predicted_drop.mean().item(),
                speed_drop_rmse_m_s=(predicted_drop - target_drop[sliding]).square().mean().sqrt().item(),
                fraction_decelerated=(predicted_drop > 0).float().mean().item(),
            )
        scores[name] = current
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("branches", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--object-velocity-gate", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    def tensor(value):
        return torch.as_tensor(value, device=device, dtype=torch.float32)

    with np.load(args.dataset) as source:
        data = {key: tensor(source[key]) for key in ("robot", "box", "action", "force", "phase")}
        train = torch.as_tensor(source["train"], device=device)
        validation = torch.as_tensor(source["validation"], device=device)
        properties = tensor(source["box_props"])
    with np.load(args.branches) as source:
        bt, bv = source["train"], source["validation"]
        assert np.isin(source["parent"][bt], train.cpu().numpy()).all()
        assert np.isin(source["parent"][bv], validation.cpu().numpy()).all()
        branch_train = {key: tensor(source[key][bt]).flatten(0, 1) for key in ("robot", "box", "action", "force")}
        branch_val = {key: tensor(source[key][bv]) for key in ("robot", "box", "action")}
        kinds = source["kind"][bv]
    models = {name: fit(data, properties, train, args.steps, masked, branch_train,
                        object_velocity_gate=args.object_velocity_gate)
              for name, masked in (("full", False), ("masked_action", True))}
    for name, model in models.items():
        torch.save(model.state_dict(), args.output / f"{name}.pt")
    summary = evaluate(models, data, validation, properties)
    for name in ("full", "masked_action"):
        model = make_model(device)
        model.load_state_dict(torch.load(args.original / f"{name}.pt", map_location=device, weights_only=True))
        models[f"original_{name}"] = model.eval()
    summary["held_out_branches"] = evaluate_branches(models, branch_val, properties, kinds)
    summary["diagnostics"] = dynamics_diagnostics(models, data, validation, properties)
    summary["object_velocity_gate"] = args.object_velocity_gate
    summary["branch_train_roots"] = len(bt)
    summary["branch_validation_roots"] = len(bv)
    summary["torch_peak_mib"] = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    (args.output / "prediction.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
