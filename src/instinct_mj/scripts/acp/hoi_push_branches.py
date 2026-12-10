"""Fork exact MuJoCo push states into eight-step action interventions."""

import argparse
from pathlib import Path

import numpy as np

from .hoi_push_data import PushSim
from .hoi_push_fit import HORIZON


def branch_states(source, sim, seed):
    rng = np.random.default_rng(seed)
    parent, frame, kinds, commands, robot, box, force = [], [], [], [], [], [], []
    for episode, phase in enumerate(source["phase"]):
        stable = np.array([
            t for t in range(1, len(phase) - HORIZON + 1)
            if (phase[t - 1:t + HORIZON] == 2).all()
        ], dtype=int)
        approach = sorted({
            t - offset for t in np.flatnonzero(phase == 1) for offset in (2, 3)
            if t >= offset and t - offset + HORIZON <= len(phase) and (phase[t - offset:t] == 0).all()
        })
        for kind, candidates, limit in (("stable", stable, 6), ("approach", approach, 3)):
            for t in sorted(rng.choice(candidates, size=min(limit, len(candidates)), replace=False)):
                nominal = source["action"][episode, t:t + HORIZON]
                # Use paired signs and a shared initial state. Vary extension,
                # lateral direction and elevation through the pushing arm.
                directions = rng.normal(size=(4, len(sim.arm)))
                directions[0] = 0
                directions[0, -1] = 1
                directions /= np.linalg.norm(directions, axis=1, keepdims=True)
                directions *= np.array([0.18, 0.08, 0.14, 0.20])[:, None]
                offsets = np.concatenate((np.zeros((1, len(sim.arm))), directions, -directions), axis=0)
                sequence = np.broadcast_to(nominal, (len(offsets), *nominal.shape)).copy()
                sequence[:, :, sim.arm] += offsets[:, None]
                sequence[:, :, sim.arm] = np.clip(sequence[:, :, sim.arm], *sim.limits[sim.arm].T)
                branch_robot, branch_box, branch_force = [], [], []
                for actions in sequence:
                    sim.restore(source["snapshot"][episode, t])
                    states, forces = [sim.state()], []
                    for action in actions:
                        forces.append(sim.step(action))
                        states.append(sim.state())
                    r, b = map(np.stack, zip(*states))
                    branch_robot.append(r)
                    branch_box.append(b)
                    branch_force.append(np.stack(forces))
                np.testing.assert_allclose(branch_box[0], source["box"][episode, t:t + HORIZON + 1], atol=1e-7, rtol=0)
                np.testing.assert_allclose(branch_force[0], source["force"][episode, t:t + HORIZON], atol=1e-6, rtol=1e-6)
                parent.append(episode)
                frame.append(t)
                kinds.append(kind)
                commands.append(sequence)
                robot.append(np.stack(branch_robot))
                box.append(np.stack(branch_box))
                force.append(np.stack(branch_force))
    return dict(parent=np.array(parent), frame=np.array(frame), kind=np.array(kinds),
                action=np.stack(commands), robot=np.stack(robot), box=np.stack(box), force=np.stack(force))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=741)
    args = parser.parse_args()
    with np.load(args.dataset) as raw:
        source = dict(raw)
    sim = PushSim()
    data = branch_states(source, sim, args.seed)
    train = np.flatnonzero(np.isin(data["parent"], source["train"]))
    validation = np.flatnonzero(np.isin(data["parent"], source["validation"]))
    assert not np.intersect1d(data["parent"][train], data["parent"][validation]).size
    assert len(train) + len(validation) == len(data["parent"])
    for name, ids in (("train", train), ("validation", validation)):
        for kind in ("stable", "approach"):
            selected = ids[data["kind"][ids] == kind]
            endpoint = data["box"][selected, :, -1, 0]
            spread = np.ptp(endpoint, axis=1) * 1000
            pairs = (endpoint[:, 1:5] - endpoint[:, 5:9]) * 1000
            print(name, kind, "roots", len(selected), "x range mm (p10/p50/p90)", np.quantile(spread, [.1, .5, .9]),
                  "paired |dx| mm (p50/p90)", np.quantile(np.abs(pairs), [.5, .9]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data, train=train, validation=validation)
    print(f"Saved {len(data['parent'])} parent states × {data['action'].shape[1]} eight-step branches")


if __name__ == "__main__":
    main()
