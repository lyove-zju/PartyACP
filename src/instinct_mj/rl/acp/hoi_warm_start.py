"""Migrate a flat ACP policy to an actor with appended box observations."""

import copy

import torch
from torch import nn


@torch.no_grad()
def expand_flat_actor(ac, normalizer, checkpoint, old_observation_dim, observation):
    """Copy actor weights and empirical statistics, then check action preservation."""
    first_name, first = next((name, layer) for name, layer in ac.actor.named_modules() if isinstance(layer, nn.Linear))
    first_key = f"actor.{first_name}.weight"
    source = checkpoint["model_state_dict"]
    target = ac.state_dict()
    old_weight = source[first_key]
    if old_weight.shape != (first.out_features, old_observation_dim) or first.in_features <= old_observation_dim:
        raise ValueError("The checkpoint must use the original heightmap ACP policy observation.")

    def is_actor(key):
        return key.startswith("actor.") or key in {"std", "log_std"}

    if {k for k in source if is_actor(k)} != {k for k in target if is_actor(k)}:
        raise ValueError("The static and box actor architectures must match.")
    for key, value in source.items():
        if not is_actor(key):
            continue
        if key == first_key:
            target[key] = torch.zeros_like(target[key])
            target[key][:, :old_observation_dim] = value
        else:
            if value.shape != target[key].shape:
                raise ValueError(f"Actor tensor {key} has an incompatible shape.")
            target[key] = value

    old_stats = checkpoint["policy_normalizer_state_dict"]
    stats = normalizer.state_dict()
    if old_stats.keys() != stats.keys() or set(stats) != {"_mean", "_var", "_std", "count"}:
        raise ValueError("Expected matching ACP empirical normalizer statistics.")
    for key, neutral in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
        expected = stats[key].shape[:-1] + (old_observation_dim,)
        if old_stats[key].shape != expected:
            raise ValueError(f"Policy normalizer tensor {key} has an incompatible shape.")
        stats[key] = torch.full_like(stats[key], neutral)
        stats[key][..., :old_observation_dim] = old_stats[key]
    stats["count"] = old_stats["count"]

    ac.load_state_dict(target, strict=True)
    normalizer.load_state_dict(stats, strict=True)
    # Check on the current environment's observations in fp32, independent
    # of GPU matmul precision and the new box values.
    old_actor = copy.deepcopy(ac.actor).cpu().float().eval()
    old_actor.set_submodule(first_name, nn.Linear(old_observation_dim, first.out_features, bias=first.bias is not None))
    old_actor.load_state_dict({key.removeprefix("actor."): value.cpu() for key, value in source.items() if key.startswith("actor.")})
    new_actor = copy.deepcopy(ac.actor).cpu().float().eval()
    obs = observation[:64].cpu().float()
    old_x = (obs[..., :old_observation_dim] - old_stats["_mean"].cpu()) / (old_stats["_std"].cpu() + normalizer.eps)
    new_x = (obs - stats["_mean"].cpu()) / (stats["_std"].cpu() + normalizer.eps)
    expected = old_actor(old_x)
    actual = new_actor(new_x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    return (actual - expected).abs().max().item()
