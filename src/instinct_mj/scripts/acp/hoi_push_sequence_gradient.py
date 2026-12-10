"""Compare action gradients for an eight-step shared PD target perturbation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from instinct_mj.rl.acp.hoi_world_model import unflatten_object_state
from .hoi_push_data import PushSim
from .hoi_push_fit import HORIZON, make_model, robot_state, rollout
from .hoi_push_gradient import NOISE_FLOOR_M, REPLAY_TOLERANCE, STABLE_THRESHOLD, forward, select_samples

EPSILONS = (0.02, 0.035, 0.05)
PRIMARY_EPSILON = 0.05
RESOLVABLE_M = 0.001


def gradients(model, source, episode, frame, action, device):
    command = torch.tensor(action, dtype=torch.float32, device=device, requires_grad=True)
    robot = robot_state(torch.as_tensor(source["robot"][episode, frame], device=device, dtype=torch.float32))
    box = unflatten_object_state(torch.as_tensor(source["box"][episode, frame, None], device=device, dtype=torch.float32))
    props = torch.as_tensor(source["box_props"], device=device, dtype=torch.float32)
    _, predicted, _ = rollout(model, robot, box, command, props)
    return torch.autograd.grad(predicted[0][:, -1, 0, 0].sum(), command)[0].detach().cpu().numpy()


def measure(source, sim, samples, model, device, persistent):
    episode, frame = np.array(samples).T
    steps = frame[:, None] + np.arange(HORIZON)
    commands = source["action"][episode[:, None], steps]
    g = gradients(model, source, episode, frame, commands, device)
    # The independent variable is ONE shared offset on the four joints
    # excited during data collection, so sum over timesteps before normalizing.
    arm_grads = g[:, :, sim.arm].sum(axis=1) if persistent else g[:, 0, sim.arm]
    results = []
    for ep, t, actions, grad in zip(episode, frame, commands, arm_grads):
        snapshot = source["snapshot"][ep, t]
        nominal, force = forward(sim, snapshot, actions)
        error = float(np.max(np.abs(nominal - source["box"][ep, t + HORIZON])))
        assert error <= REPLAY_TOLERANCE, (ep, t, error)
        np.testing.assert_allclose(force, source["force"][ep, t:t + HORIZON], atol=1e-6, rtol=1e-6)
        norm = float(np.linalg.norm(grad))
        deltas = {}
        if np.isfinite(norm) and norm > 1e-10:
            direction = np.zeros(actions.shape[-1])
            direction[sim.arm] = grad / norm
            perturbation = np.broadcast_to(direction, actions.shape).copy()
            if not persistent:
                perturbation[1:] = 0
            for epsilon in EPSILONS:
                plus = forward(sim, snapshot, actions + epsilon * perturbation)[0][0]
                minus = forward(sim, snapshot, actions - epsilon * perturbation)[0][0]
                deltas[str(epsilon)] = float(plus - minus)
        results.append(dict(episode=int(ep), frame=int(t), gradient_norm=norm, replay_error=error, deltas_m=deltas))
    summary = {"count": len(samples), "episodes": len(set(episode)), "replay_max_abs_error": max(r["replay_error"] for r in results)}
    for epsilon in EPSILONS:
        xs = np.array([r["deltas_m"].get(str(epsilon), 0.0) for r in results])
        high = np.abs(xs) >= RESOLVABLE_M
        summary[str(epsilon)] = {
            "positive": int((xs > NOISE_FLOOR_M).sum()),
            "negative": int((xs < -NOISE_FLOOR_M).sum()),
            "resolvable": int(high.sum()),
            "resolvable_positive": int((xs[high] > 0).sum()),
            "median_abs_mm": float(np.median(np.abs(xs)) * 1000),
            "median_signed_mm": float(np.median(xs) * 1000),
        }
    return dict(metrics=summary, samples=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("original", type=Path, help="Original full.pt path")
    parser.add_argument("branched", type=Path, help="Full.pt trained with branches")
    parser.add_argument("output", type=Path, help="Output JSON")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--branched-object-velocity-gate", action="store_true",
                        help="Enable the object velocity gate for the candidate checkpoint")
    args = parser.parse_args()
    with np.load(args.dataset) as raw:
        source = dict(raw)
    device = torch.device(args.device)
    sim = PushSim()
    groups = {name: select_samples(source["phase"], source["validation"], name, count, horizon=HORIZON)
              for name, count in (("stable", 40), ("onset", 20), ("release", 20))}
    results = dict(horizon=HORIZON, primary_epsilon_rad=PRIMARY_EPSILON, resolvable_m=RESOLVABLE_M,
                   positive_threshold=STABLE_THRESHOLD, models={})
    for name, path in (("original", args.original), ("branched", args.branched)):
        model = make_model(device, object_velocity_gate=name == "branched" and args.branched_object_velocity_gate)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.requires_grad_(False).eval()
        variants = {}
        for group, samples in groups.items():
            if not samples:
                continue
            variants[group] = measure(source, sim, samples, model, device, persistent=True)
            print(name, group, "sequence", json.dumps(variants[group]["metrics"]))
        variants["stable_first_step"] = measure(source, sim, groups["stable"], model, device, persistent=False)
        print(name, "stable first step", json.dumps(variants["stable_first_step"]["metrics"]))
        results["models"][name] = variants
    stable = results["models"]["branched"]["stable"]["metrics"]
    primary = stable[str(PRIMARY_EPSILON)]
    results["passed"] = (stable["count"] >= 20 and primary["positive"] >= STABLE_THRESHOLD * stable["count"]
                         and primary["median_abs_mm"] >= RESOLVABLE_M * 1000)
    results["branched_object_velocity_gate"] = args.branched_object_velocity_gate
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Stable-contact sequence gradient passed:", results["passed"])


if __name__ == "__main__":
    main()
