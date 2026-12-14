"""Single-box BPTT on the ACP tracking task's reference robot motion."""

from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

from instinct_mj.rl.supermimic.mdp import unflatten_state
from instinct_mj.tasks.acp.hoi_scene import BOX_OBSERVATION_DIM, BOX_REWARD_NAMES, box_goal_position, box_observation, box_rewards
from .hoi_collect import AcpBoxCollector
from .hoi_warm_start import expand_flat_actor
from .hoi_world_model import BoxContactSpheres, MultiObjectWorldModel, hoi_object_wm_loss, object_invariant_features, unflatten_object_state
from .mdp import NUM_J
from .motion import NUM_CONTACT
from .runner import ACPRunner, POLICY_OBS_DIM


class BoxImagination(NamedTuple):
    state: tuple[torch.Tensor, ...]
    valid: torch.Tensor
    props: torch.Tensor
    goal: torch.Tensor


class AcpBoxRunner(AcpBoxCollector):
    """Reuse the ACP update loop with joint robot/box dynamics and goal rewards."""

    auxiliary_obs_dim = auxiliary_critic_dim = BOX_OBSERVATION_DIM
    learn = ACPRunner.learn

    def __init__(self, env, train_cfg, log_dir=None, device="cuda:0"):
        self.box_cfg = env.unwrapped.cfg.box
        super().__init__(env, train_cfg, log_dir, device, box_cfg=self.box_cfg)
        if tuple(self.obs_format["policy"])[-1] != "hoi_box":
            raise ValueError("Single-box ACP expects the hoi_box term last in the policy group.")

    def setup_training(self):
        c = self.cfg
        if self.has_depth or self.planner is not None or c["term_source"] != "analytic":
            raise ValueError("Single-box ACP uses the heightmap tracker with reference contacts and analytic termination.")
        unsupported = (
            "cuda_graph_wm", "cuda_graph_policy", "compile", "compile_policy", "checkpoint_imagination",
            "wm_ref_contacts", "wm_contact_feedback", "imagine_ref_replay_eps",
        )
        if enabled := [name for name in unsupported if c[name]]:
            raise ValueError(f"Single-box ACP uses eager training without these options: {', '.join(enabled)}")
        if (c["max_objects"], c["obj_prop_dim"]) != (1, 5):
            raise ValueError("Single-box ACP requires one object slot and five object properties.")
        for name in BOX_REWARD_NAMES:
            self.unwrapped.reward_manager.get_term_cfg(name).weight = c[f"w_{name}"]
        super().setup_training()
        self.box_reward_weights = {name: self.mdp.w[name] for name in BOX_REWARD_NAMES}
        warm_start = c["hoi_warm_start_wm"]
        if warm_start and self.resume_path is None:
            self.warm_start_world_model(warm_start)
        actor_checkpoint = c.get("hoi_warm_start_actor")
        if actor_checkpoint and self.resume_path is None:
            path = Path(actor_checkpoint).expanduser()
            static = torch.load(path, map_location="cpu", weights_only=True)
            self.static_actor_action_error = expand_flat_actor(self.ac, self.pol_norm, static, POLICY_OBS_DIM, self.obs)
            print(f"[hoi] Warm-started static actor and normalizer from {path}, "
                  f"max action difference {self.static_actor_action_error:.3g}", flush=True)

    def make_world_model(self, context_dim):
        spheres = BoxContactSpheres.simplified_g1() if self.cfg.get("object_contact_spheres", False) else None
        calibrate = self.cfg.get("calibrate_contact_geometry", False)
        return MultiObjectWorldModel(
            context_dim, NUM_CONTACT, self.mdp.xi_dim, max_objects=1,
            num_joints=NUM_J, object_velocity_gate=self.cfg["object_velocity_gate"],
            decoupled_object_dynamics=self.cfg.get("decoupled_object_dynamics", False),
            contact_kinematics=self.kin if spheres is not None or calibrate or self.cfg.get("object_contact_geometry", False) else None,
            contact_spheres=spheres,
            calibrate_contact_geometry=calibrate,
        ).to(self.device)

    def warm_start_world_model(self, checkpoint):
        path = Path(checkpoint).expanduser()
        state = torch.load(path, map_location=self.device, weights_only=True)
        if "obj_free_net.0.weight" in state:
            if not self.wm.decoupled_object_dynamics:
                raise ValueError("Enable decoupled_object_dynamics to load a decoupled HOI world model.")
            self.wm.load_hoi_weights(state)
            print(f"[hoi] Loaded decoupled world model from {path}", flush=True)
            return
        if "wm" not in state:
            raise ValueError("Provide a static ACP sidecar or a raw decoupled HOI world-model state dict.")
        expected_inputs = self.wm.in_dim - self.wm.obj_in_dim
        if state["wm"]["in_norm.mean"].numel() != expected_inputs:
            raise ValueError(f"The static model must have {expected_inputs} inputs with the matching ACP context.")
        for key in ("xi_mean", "xi_scale"):
            torch.testing.assert_close(state[key], getattr(self.mdp, key))
        self.wm.load_from_static_wm(state["wm"])
        print(f"[hoi] Warm-started static dynamics from {path}", flush=True)

    def make_buffer(self):
        buffer = super().make_buffer()
        buffer.data["obj_goal"] = torch.zeros(buffer.T, self.N, 1, 3, device=self.device)
        buffer.start_keys += ("obj_goal",)
        return buffer

    def step_context(self):
        return {**super().step_context(), "obj_goal": box_goal_position(self.unwrapped, self.box_cfg)}

    def extend_world_model_inputs(self, inputs, state, ctx):
        features = object_invariant_features(
            state, unflatten_object_state(ctx["obj_s"]), ctx["obj_valid"], ctx["obj_props"],
        )
        return torch.cat((inputs, features), -1)

    def wm_update(self):
        c = self.cfg
        window = self.buffer.sample_complete_windows(c["wm_batch"], c["wm_window"])
        if window is None:
            self._report_no_complete_window()
            return None
        xi = self.mdp.normalize_xi(self.xi_of(window["env"], window["xi_dyn"][:, 0]))
        state = unflatten_state(window["s"][:, 0])
        obj = unflatten_object_state(window["obj_s"][:, 0])
        robot_steps, box_steps, terrain_contacts, box_contacts = [], [], [], []
        geometry_contacts = []
        supervise_geometry = self.wm.calibrate_contact_geometry
        for i in range(c["wm_window"]):
            action, prev = window["a"][:, i], window["a_prev"][:, i]
            context = self.wm_context(state, action, prev, xi)
            prediction = self.wm.step_hoi(
                state, obj, window["obj_valid"][:, i], window["obj_props"][:, i], self.mdp.pad(action), xi, context,
                return_geometry=supervise_geometry,
            )
            state, obj, terrain, contact, _ = prediction[:5]
            if supervise_geometry:
                geometry_contacts.append(prediction[5])
            robot_steps.append(state)
            box_steps.append(obj)
            terrain_contacts.append(terrain)
            box_contacts.append(contact)
        robot_seq = tuple(torch.stack(fields, 1) for fields in zip(*robot_steps))
        box_seq = tuple(torch.stack(fields, 1) for fields in zip(*box_steps))
        robot_loss, (last_error, terrain_bce) = self.wm_err(
            robot_seq, torch.stack(terrain_contacts, 1), window["s1"], window["contact"], window["mask"],
        )
        valid = window["obj_valid"] & window["mask"].bool().unsqueeze(-1)
        box_loss = hoi_object_wm_loss(box_seq, unflatten_object_state(window["obj_s1"]), valid)
        contact_bce = F.binary_cross_entropy_with_logits(torch.stack(box_contacts, 1), window["contact_obj"], reduction="none")
        contact_valid = valid.any(-1)
        box_bce = (contact_bce.mean(-1) * contact_valid).sum() / contact_valid.sum().clamp_min(1)
        loss = robot_loss + c["obj_wm_loss_weight"] * box_loss + c["obj_contact_loss_weight"] * box_bce
        if supervise_geometry:
            aux = F.binary_cross_entropy_with_logits(
                torch.stack(geometry_contacts, 1), window["contact_obj"], reduction="none"
            )
            geo_bce = (aux.mean(-1) * contact_valid).sum() / contact_valid.sum().clamp_min(1)
            loss = loss + c.get("geometry_bce_weight", 0.25) * geo_bce
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.wm_params, 1.0, error_if_nonfinite=True)
        self.opt_wm.step()
        self.last_object_losses = {"box_loss": box_loss.detach(), "box_bce": box_bce.detach()}
        if supervise_geometry:
            self.last_object_losses["geometry_bce"] = geo_bce.detach()
        if self.writer is not None:
            for name, value in self.last_object_losses.items():
                self.writer.add_scalar(f"hoi/{name}", value, self.it)
        return {"wm": loss.detach(), "wm8": last_error.detach().mean(), "bce": terrain_bce.detach()}

    def start_imagination_aux(self, start):
        return BoxImagination(unflatten_object_state(start["obj_s"]), start["obj_valid"], start["obj_props"], start["obj_goal"])

    def imagination_aux_obs(self, state, aux):
        return box_observation(state, aux.state, aux.valid, aux.props, aux.goal)

    def imagine_aux_step(self, state, fk, action, previous_action, xi_n, aux):
        context = self.wm_context(state, action, previous_action, xi_n, fk=fk)
        robot, obj, terrain_logits, _, _ = self.wm.step_hoi(
            state, aux.state, aux.valid, aux.props, self.mdp.pad(action), xi_n, context,
        )
        hard = self.mdp.joint_violation(robot[4])[1]
        return (action, robot, self.fk_all(robot), terrain_logits, hard), aux._replace(state=obj)

    def imagination_aux_objective(self, rollout):
        aux0, *future = rollout["aux_history"]
        n = len(future)
        obj = tuple(torch.cat(parts, 0) for parts in zip(*(aux.state for aux in future)))
        valid, props, goal = (x.repeat(n, *([1] * (x.ndim - 1))) for x in (aux0.valid, aux0.props, aux0.goal))
        terms = {name: value * self.box_reward_weights[name] for name, value in box_rewards(obj, goal, valid).items()}
        reward = sum(terms.values()) * self.mdp.dt
        robot = tuple(torch.cat(parts, 0) for parts in zip(*rollout["Ss"]))
        return reward, terms, self.imagination_aux_obs(rollout["S0"], aux0), box_observation(robot, obj, valid, props, goal)
