"""Migrate the ACP policy and offline HOI dynamics to the box runner."""

import copy

import torch
from torch import nn


@torch.no_grad()
def compensate_offline_norm(wm):
    """Fold offline RunningNorm into the first linear layer after loading its statistics.

    The online normalizer floors scan std and passes normalized xi through.
    Express the old input as scale * online_input + offset before applying W.
    """
    norm = wm.in_norm
    old_std = (norm.var + norm.eps**2).sqrt()
    passthrough = getattr(norm, "passthrough", torch.zeros_like(norm.mean, dtype=torch.bool))
    scale = torch.where(passthrough, 1.0, norm.std()) / old_std
    offset = torch.where(passthrough, -norm.mean / old_std, 0.0)
    first = wm.net[0]
    weight = first.weight[:, :wm.in_dim]
    first.bias.add_(weight @ offset)
    weight.mul_(scale)


@torch.no_grad()
def expand_flat_actor(ac, normalizer, checkpoint, old_observation_dim, observation, *, shared_columns=None):
    """Copy shared heightmap policy channels. Omitted inputs are fixed at the source mean."""
    first_name, first = next((name, layer) for name, layer in ac.actor.named_modules() if isinstance(layer, nn.Linear))
    first_key = f"actor.{first_name}.weight"
    source = checkpoint["model_state_dict"]
    target = ac.state_dict()
    old_weight = source[first_key]
    columns = torch.arange(old_observation_dim) if shared_columns is None else shared_columns
    shared = len(columns)
    if old_weight.shape != (first.out_features, old_observation_dim) or first.in_features <= shared:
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
            target[key][:, :shared] = value[:, columns]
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
        stats[key][..., :shared] = old_stats[key][..., columns]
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
    old_x = obs.new_zeros(len(obs), old_observation_dim)
    old_x[:, columns] = (obs[:, :shared] - old_stats["_mean"].cpu()[:, columns]) / (old_stats["_std"].cpu()[:, columns] + normalizer.eps)
    new_x = (obs - stats["_mean"].cpu()) / (stats["_std"].cpu() + normalizer.eps)
    if shared_columns is not None:
        # Depth pixels enter a CNN, not the MLP. Its newly added latent columns are zero.
        new_x = nn.functional.pad(new_x[:, :shared], (0, first.in_features - shared))
    expected = old_actor(old_x)
    actual = new_actor(new_x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    return (actual - expected).abs().max().item()
