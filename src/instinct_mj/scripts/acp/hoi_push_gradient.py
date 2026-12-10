"""Compare BPTT directions with paired MuJoCo rollouts from saved states."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from instinct_mj.rl.acp.hoi_world_model import unflatten_object_state
from .hoi_push_data import PushSim
from .hoi_push_fit import make_model, robot_state, rollout

HORIZON = 4
EPSILON_RAD = 0.035
NOISE_FLOOR_M = 1e-6
REPLAY_TOLERANCE = 1e-7
STABLE_THRESHOLD = 0.8


def select_samples(phase, validation, group, count, horizon=HORIZON):
    rng = np.random.default_rng(415)
    candidates = {}
    for episode in validation:
        times = []
        for t in range(1, phase.shape[1] - horizon + 1):
            sample = phase[episode, t]
            if group == "stable":
                keep = (phase[episode, t - 1:t + horizon] == 2).all()
            else:
                keep = sample == (1 if group == "onset" else 3)
            if keep:
                times.append(t)
        if times:
            rng.shuffle(times)
            candidates[int(episode)] = times
    result = []
    while candidates and len(result) < count:
        for episode in rng.permutation(list(candidates)):
            result.append((int(episode), candidates[episode].pop()))
            if not candidates[episode]:
                del candidates[episode]
            if len(result) == count:
                break
    return result


def forward(sim, snapshot, actions):
    sim.restore(snapshot)
    forces = [sim.step(action) for action in actions]
    return sim.state()[1], np.stack(forces)


def measure(model, data, sim, group, samples, device):
    if not samples:
        return {"metrics": {"count": 0}, "samples": []}
    episode, time = zip(*samples)
    episode, time = np.array(episode), np.array(time)
    actions_np = data["action"][episode[:, None], time[:, None] + np.arange(HORIZON)]
    actions = torch.as_tensor(actions_np, dtype=torch.float32, device=device).requires_grad_()
    robot = robot_state(torch.as_tensor(data["robot"][episode, time], dtype=torch.float32, device=device))
    box = unflatten_object_state(torch.as_tensor(data["box"][episode, time, None], dtype=torch.float32, device=device))
    props = torch.as_tensor(data["box_props"], dtype=torch.float32, device=device)
    _, predicted, _ = rollout(model, robot, box, actions, props)
    gradient = torch.autograd.grad(predicted[0][:, -1, 0, 0].sum(), actions)[0][:, 0].detach().cpu().numpy()
    results = []
    for ep, t, commands, grad in zip(episode, time, actions_np, gradient):
        snapshot = data["snapshot"][ep, t]
        nominal, force = forward(sim, snapshot, commands)
        truth = data["box"][ep, t + HORIZON]
        replay_error = float(np.max(np.abs(nominal - truth)))
        assert replay_error <= REPLAY_TOLERANCE, (ep, t, replay_error)
        np.testing.assert_allclose(force, data["force"][ep, t:t + HORIZON], rtol=1e-6, atol=1e-6)
        norm = float(np.linalg.norm(grad))
        deltas = {}
        if np.isfinite(norm) and norm > 1e-10:
            direction = grad / norm
            for epsilon in (0.02, EPSILON_RAD, 0.05):
                plus, minus = commands.copy(), commands.copy()
                plus[0] += epsilon * direction
                minus[0] -= epsilon * direction
                # All later commands remain identical. State includes the
                # integration warm-start, applied forces and simulation time.
                x_plus = forward(sim, snapshot, plus)[0][0]
                x_minus = forward(sim, snapshot, minus)[0][0]
                deltas[str(epsilon)] = float(x_plus - x_minus)
        results.append(dict(episode=int(ep), frame=int(t), gradient_norm=norm, replay_error=replay_error, deltas_m=deltas))
    metrics = {"count": len(samples), "episodes": len(set(episode)), "replay_max_abs_error": max(s["replay_error"] for s in results)}
    for epsilon in (0.02, EPSILON_RAD, 0.05):
        deltas = np.array([s["deltas_m"].get(str(epsilon), 0.0) for s in results])
        metrics[str(epsilon)] = {
            "positive": int((deltas > NOISE_FLOOR_M).sum()),
            "negative": int((deltas < -NOISE_FLOOR_M).sum()),
            "near_zero": int((np.abs(deltas) <= NOISE_FLOOR_M).sum()),
            "median_delta_m": float(np.median(deltas)),
        }
    print(group, json.dumps(metrics))
    return {"metrics": metrics, "samples": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    model = make_model(args.device)
    model.load_state_dict(torch.load(args.output / "full.pt", weights_only=True, map_location=args.device))
    model.requires_grad_(False).eval()
    with np.load(args.dataset) as src:
        data = dict(src)
    sim = PushSim()
    summary = {}
    for group, count in (("stable", 40), ("onset", 20), ("release", 20)):
        samples = select_samples(data["phase"], data["validation"], group, count)
        summary[group] = measure(model, data, sim, group, samples, args.device)
    stable = summary["stable"]["metrics"]
    summary["passed"] = stable["count"] >= 20 and stable[str(EPSILON_RAD)]["positive"] / stable["count"] >= STABLE_THRESHOLD
    summary["positive_threshold"] = STABLE_THRESHOLD
    summary["primary_epsilon_rad"] = EPSILON_RAD
    summary["noise_floor_m"] = NOISE_FLOOR_M
    (args.output / "gradient.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Stable-contact gradient passed:", summary["passed"])


if __name__ == "__main__":
    main()
