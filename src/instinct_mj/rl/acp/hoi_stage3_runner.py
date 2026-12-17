"""Single-box Stage 3. One rollout, separate motion and box-goal value functions."""

import torch
from torch import nn

from instinct_mj.rl.supermimic.networks import Critic
from instinct_mj.tasks.acp.hoi_scene import BOX_REWARD_NAMES
from .hoi_runner import AcpBoxRunner
from .optim import MuonAdam
from .stage3_runner import Stage3CriticUpdates


def goal_return(reward, alive, terminal_value, gamma):
    """A transition earns its own reward even when it terminates the rollout."""
    prior = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
    discount = gamma ** torch.arange(len(reward), device=reward.device, dtype=reward.dtype)
    return (discount[:, None] * prior * reward).sum(0) + gamma ** len(reward) * alive[-1] * terminal_value


def actor_objective(motion, box, scales, goal_weight, warm):
    ref = motion.mean() / scales[0]
    if warm:
        return -ref
    return -((1 - goal_weight) * ref + goal_weight * box.mean() / scales[1])


class AcpBoxStage3Runner(Stage3CriticUpdates, AcpBoxRunner):
    """Both objectives observe the same robot, box and reference clock and share the same termination."""

    def setup_training(self):
        c = self.cfg
        if c["contact_source"] != "planner" or not c["train_planner"]:
            raise ValueError("Stage 3 uses and trains the dual-stream planner throughout.")
        if c["no_critic"] or c["freeze_hoi_wm"] or c["abpt_one_step_weight"] or c["imagine_link_hazard_eps"]:
            raise ValueError("Box Stage 3 requires online dynamics, independent critics and full-horizon analytic returns.")
        if not 0 < c["box_goal_weight"] < 1 or c["vfs_warmup_iters"] < 0 or not 0 <= c["return_norm_momentum"] < 1:
            raise ValueError("Invalid goal weight, warmup duration or return momentum.")
        if c["pi_batch"] < 2 or (c["pi_batch"] * c["horizon"]) % c["critic_minibatches"]:
            raise ValueError("Need at least two starts and evenly sized critic minibatches.")
        self._pending_goal = None
        super().setup_training()
        # Vm inherits the Stage 2 critic. Vfs has independent parameters and optimizer
        # moments, using the same privileged input (including box displacement to goal).
        self.critic_goal = Critic(
            self.mdp.critic_dim() + self.auxiliary_critic_dim,
            hidden=[int(h) for h in c["critic_hidden"].split(",")], act=nn.GELU, layer_norm=True, normalize_input=False,
        ).to(self.device)
        self.opt_vg = MuonAdam([self.critic_goal], c["vfs_lr"])
        self.return_std = None
        if self._pending_goal is not None:
            state = self._pending_goal
            self.critic_goal.load_state_dict(state["critic"])
            self.opt_vg.load_state_dict(state["optimizer"])
            self.return_std = state["std"]
            self._pending_goal = None
        self.update_value_bound(1.)
        self.contact_counts = torch.zeros(5, dtype=torch.long, device=self.device)

    def update_value_bound(self, eta_rew):
        names = self.mdp.weights(eta_rew).keys() - set(BOX_REWARD_NAMES)
        self.v_max = self.mdp.max_step_reward(eta_rew, names) / (1 - self.cfg["gamma"])
        self.v_max_goal = self.mdp.max_step_reward(eta_rew, BOX_REWARD_NAMES) / (1 - self.cfg["gamma"])

    def before_reset(self, ctx, done, terminated, contact):
        super().before_reset(ctx, done, terminated, contact)
        # mjlab records substeps newest first. AcpRlEnv then calls sim.forward()
        # on the integrated state, so the current force can differ from history[0].
        peak = ctx["contact_obj"].bool()
        threshold = self.cfg["hoi_contact_force_threshold"]
        data = self.box_sensor.data
        last = data.force_history[:, self.box_contact_order, 0].norm(dim=-1) > threshold
        current = data.force[:, self.box_contact_order].norm(dim=-1) > threshold
        self.contact_counts += torch.stack((peak.sum(), last.sum(), current.sum(), (peak & ~current).sum(), (current & ~peak).sum()))

    def load(self, path):
        info = super().load(path)
        self._resuming_dual = isinstance(info, dict) and info.get("hoi_stage") == 3
        if not self._resuming_dual and self.cfg["restart_iteration"]:
            self.it = 0
        return info

    def save(self, path, infos=None):
        super().save(path, infos={**(infos or {}), "hoi_stage": 3})

    def extra_sidecar_state(self):
        return {"box_goal": dict(critic=self.critic_goal.state_dict(), optimizer=self.opt_vg.state_dict(), std=self.return_std)}

    def restore_extra_sidecar(self, checkpoint):
        if self._resuming_dual != ("box_goal" in checkpoint):
            raise ValueError("Stage mismatch between policy and box critic sidecar.")
        if "planner_trainer" not in checkpoint:
            raise ValueError("Load a Stage 2 or Stage 3 single-box checkpoint with a trained planner.")
        self._pending_goal = checkpoint.get("box_goal")

    def dual_returns(self, im):
        batch, horizon = self.cfg["pi_batch"], self.horizon
        reward, terms, first, rest = self.imagination_aux_objective(im)
        extra = torch.cat((first[None], rest.reshape(horizon, batch, -1)))
        ref = self._return_ref(im, batch, self.v_max, extra=extra)
        if not terms.keys().isdisjoint(ref["terms"]):
            raise ValueError("Box rewards must be excluded from the motion critic.")
        box = reward.reshape(horizon, batch)
        boot = self.value_bound(self.critic_goal(ref["terminal"]), self.v_max_goal)
        goal = goal_return(box, ref["alive"], boot, self.cfg["gamma"])
        ref["terms"].update({name: value.detach().mean() for name, value in terms.items()})
        return ref, box, goal

    def policy_update(self):
        c = self.cfg
        warm = self.it < c["vfs_warmup_iters"]
        starts, hist = self.sample_valid_starts(c["pi_batch"])
        params = [p for module in (self.wm, self.critic, self.critic_goal) for p in module.parameters() if p.requires_grad]
        try:
            for p in params:
                p.requires_grad_(False)
            ref, box, goal = self.dual_returns(self._imagine(starts, hist))
            prev = self.return_std
            has_prev = torch.tensor(prev is not None, device=self.device)
            scales = torch.stack([
                self._scale(j, prev[i] if prev is not None else j.new_zeros(()), has_prev)
                for i, j in enumerate((ref["J"], goal))
            ])
            self.return_std = scales.detach()
            loss = actor_objective(ref["J"], goal, scales, c["box_goal_weight"], warm)
            self.opt_pi.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(self.ac.actor.parameters(), 1., error_if_nonfinite=True)
            nn.utils.clip_grad_value_(self.ac.actor.parameters(), .1)
            self.opt_pi.step()
        finally:
            for p in params:
                p.requires_grad_(True)
        x, done = ref["X"], ref["dones"]
        vm = self._gae_targets(self.critic, x, ref["rews"], done, self.v_max)
        vg = self._gae_targets(self.critic_goal, x, box.detach(), done, self.v_max_goal)
        motion_loss = self._fit_critic(self.critic, self.opt_v, x, vm)
        goal_loss = self._fit_critic(self.critic_goal, self.opt_vg, x, vg)
        with torch.no_grad():
            metrics = ref["terms"]
            metrics.update(jl_soft=self.mdp.joint_violation(ref["S_all"][4])[0], jl_hard=ref["hard"])
            prior = torch.cat((torch.ones_like(done[:1]), ref["alive"][:-1]))
            box_rate = (prior * box).mean() / self.mdp.dt
            self.dual_metrics = dict(motion_loss=motion_loss, goal_loss=goal_loss, motion_std=scales[0], goal_std=scales[1],
                                     motion_return=ref["J"].detach().mean(), goal_return=goal.detach().mean(),
                                     goal_active=loss.new_tensor(float(not warm)), actor_grad=gn)
            if self.writer is not None:
                for key, value in self.dual_metrics.items():
                    self.writer.add_scalar(f"box_stage3/{key}", value, self.it)
            return loss.detach(), motion_loss, ref["reward"] + box_rate, gn, ref["survival"], metrics
