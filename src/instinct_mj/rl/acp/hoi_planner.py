"""Dual-stream Attention-based Contact Planner for terrain + movable rigid-body objects (HoiACP).

Extends ``AttentionContactPlanner`` by concatenating K x M movable-object 3D surface tokens
(position, outward normal, surface velocity in pelvis-yaw frame) to the 187 terrain height-scan tokens.
All 9 contact-body queries attend over the unified ``187 + K*M`` candidate surface points with
``key_padding_mask`` masking out absent objects.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .planner import (
    AttentionContactPlanner,
    NUM_BODIES,
    NUM_POINTS,
    SCAN_L,
    SCAN_W,
    points_physical,
)


class HoiAttentionContactPlanner(AttentionContactPlanner):
    """Contact planner attending jointly over 2.5D terrain height-scan points and 3D object surface points."""

    def __init__(self, d: int = 96, num_heads: int = 32, obj_pt_feat_dim: int = 9):
        super().__init__(d=d, num_heads=num_heads)
        self.obj_pt_feat_dim = obj_pt_feat_dim
        self.obj_point_encoder = nn.Sequential(
            nn.Linear(obj_pt_feat_dim, 64),
            nn.ELU(),
            nn.Linear(64, d),
        )
        # Source type embedding: 0 = static terrain height-scan point, 1 = movable object 3D surface point
        self.source_embed = nn.Embedding(2, d)
        nn.init.zeros_(self.source_embed.weight)

    def load_from_static_planner(self, state: dict[str, torch.Tensor]) -> None:
        """Warm-start from a terrain-only ``AttentionContactPlanner`` checkpoint."""
        missing, unexpected = self.load_state_dict(state, strict=False)
        allowed_missing = {
            "obj_point_encoder.0.weight",
            "obj_point_encoder.0.bias",
            "obj_point_encoder.2.weight",
            "obj_point_encoder.2.bias",
            "source_embed.weight",
        }
        bad_missing = set(missing) - allowed_missing
        if bad_missing or unexpected:
            raise ValueError(f"Incompatible static planner checkpoint: missing={bad_missing}, unexpected={unexpected}")

    def attend_masked(
        self,
        query: torch.Tensor,
        feat: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked 32-head cross-attention matching ``AttentionContactPlanner.attend`` numerics."""
        a = self.attn
        d, h = a.embed_dim, a.num_heads
        hd = d // h
        W, b = a.in_proj_weight, a.in_proj_bias
        B = query.shape[0]

        Q = F.linear(query, W[:d], b[:d]).view(B, -1, h, hd).transpose(1, 2)               # (B, h, 9, hd)
        K = F.linear(feat, W[d : 2 * d], b[d : 2 * d]).view(B, -1, h, hd).transpose(1, 2)  # (B, h, P, hd)
        V = F.linear(feat, W[2 * d :], b[2 * d :]).view(B, -1, h, hd).transpose(1, 2)

        logits = (Q.unsqueeze(-2) * K.unsqueeze(-3)).sum(-1) * (hd**-0.5)                 # (B, h, 9, P)
        logits = logits.masked_fill(~key_valid[:, None, None, :], float("-inf"))
        w = torch.softmax(logits, dim=-1)
        out = (w.unsqueeze(-1) * V.unsqueeze(-3)).sum(-2)
        return a.out_proj(out.transpose(1, 2).reshape(B, -1, d)), w.mean(1)

    def forward_hoi(
        self,
        proprio: torch.Tensor,
        goal: torch.Tensor,
        terrain_points: torch.Tensor,
        obj_points_feat: torch.Tensor,
        obj_points_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict affordance distribution over ``187 + K*M`` surface points and per-body occupancy logits.

        Args:
            proprio: ``(B, PROPRIO_DIM)``
            goal: ``(B, 3)``
            terrain_points: ``(B, 187, 3)`` encoded ``(x, y, z_enc)``
            obj_points_feat: ``(B, P_obj, 9)`` object surface points ``[pos(3), normal(3), vel(3)]`` in pelvis-yaw frame
            obj_points_valid: ``(B, P_obj)`` bool mask
        Returns:
            ``dict(alpha=(B, 9, 187 + P_obj), occ_logit=(B, 9))``
        """
        B = terrain_points.shape[0]

        # Stream 1: 2.5D terrain height-scan tokens
        emb = F.elu(self.point_embed(terrain_points))
        hmap = self.height_conv(terrain_points[..., 2].reshape(B, 1, SCAN_W, SCAN_L))
        hmap = hmap.reshape(B, 48, NUM_POINTS).transpose(1, 2)
        feat_terrain = self.map_proj(torch.cat([emb, hmap], dim=-1)) + self.source_embed.weight[0]

        # Stream 2: 3D movable object surface tokens
        feat_obj = self.obj_point_encoder(obj_points_feat) + self.source_embed.weight[1]
        feat_all = torch.cat([feat_terrain, feat_obj], dim=1)

        terrain_valid = torch.ones((B, NUM_POINTS), dtype=torch.bool, device=terrain_points.device)
        key_valid = torch.cat([terrain_valid, obj_points_valid], dim=1)

        # Masked max-pool context + FiLM body queries
        ctx = self.context_mlp(feat_all).masked_fill(~key_valid.unsqueeze(-1), -1e9)
        pooled = ctx.max(dim=1).values
        s = self.shared_mlp(torch.cat([proprio, goal, pooled], dim=-1))
        gamma, beta = self.film(self.body_embed).chunk(2, dim=-1)
        query = gamma[None] * s[:, None] + beta[None]

        att, alpha = self.attend_masked(query, feat_all, key_valid)
        occ_logit = self.occ_head(torch.cat([att, pooled[:, None].expand(-1, NUM_BODIES, -1)], dim=-1)).squeeze(-1)
        return dict(alpha=alpha, occ_logit=occ_logit)

    @staticmethod
    @torch.no_grad()
    def decode_hoi(
        out: dict[str, torch.Tensor],
        terrain_points: torch.Tensor,
        obj_points_pos: torch.Tensor,
        k: int = 1,
        temperature: float = 1.0,
        occ_threshold: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode top-k contact targets ``(B, 9, 3)`` and validity ``(B, 9)`` in pelvis-yaw physical coordinates."""
        all_pts = torch.cat([points_physical(terrain_points), obj_points_pos], dim=1)
        top_a, top_i = out["alpha"].topk(k, dim=-1)
        w = torch.softmax(torch.log(top_a.clamp_min(1e-12)) / temperature, dim=-1)
        pts = torch.gather(all_pts[:, None].expand(-1, NUM_BODIES, -1, -1), 2, top_i[..., None].expand(-1, -1, -1, 3))
        targets = (w[..., None] * pts).sum(dim=2)
        valid = torch.sigmoid(out["occ_logit"]) > occ_threshold
        return targets * valid[..., None], valid


def hoi_planner_loss(
    out: dict[str, torch.Tensor],
    terrain_points: torch.Tensor,
    obj_points_pos: torch.Tensor,
    obj_points_valid: torch.Tensor,
    target_pos: torch.Tensor,
    target_flag: torch.Tensor,
    sigma: float = 0.1,
    affordance_norm: torch.Tensor | None = None,
    occupancy_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Masked soft-target cross-entropy over ``187 + K*M`` surface points + occupancy BCE."""
    B = terrain_points.shape[0]
    all_pts = torch.cat([points_physical(terrain_points), obj_points_pos], dim=1)  # (B, P_tot, 3)
    terrain_valid = torch.ones((B, NUM_POINTS), dtype=torch.bool, device=terrain_points.device)
    key_valid = torch.cat([terrain_valid, obj_points_valid], dim=1)                # (B, P_tot)

    alpha, logit = out["alpha"], out["occ_logit"]
    flag = target_flag.float()

    # 3D isotropic Gaussian target over valid candidate surface points only
    d2 = ((all_pts[:, None, :, :] - target_pos[:, :, None, :]) ** 2).sum(dim=-1)   # (B, 9, P_tot)
    g_logits = (-d2 / (2.0 * sigma * sigma)).masked_fill(~key_valid[:, None, :], float("-inf"))
    p_star = torch.softmax(g_logits, dim=-1)

    log_alpha = torch.log(alpha.clamp_min(1e-12))
    ce = -(p_star * log_alpha).sum(dim=-1) * flag
    denom = flag.sum().clamp_min(1.0) if affordance_norm is None else affordance_norm.clamp_min(1.0)
    loss_aff = ce.sum() / denom
    loss_occ = F.binary_cross_entropy_with_logits(logit, flag) * occupancy_weight
    loss = loss_aff + loss_occ
    return loss, dict(loss=loss.detach(), affordance=loss_aff.detach(), occupancy=loss_occ.detach())
