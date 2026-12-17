"""Single-box BPTT on the ACP tracking task's reference robot motion."""

from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

from instinct_mj.rl.supermimic.mdp import unflatten_state
from instinct_mj.tasks.acp.hoi_scene import (
    BOX_OBSERVATION_DIM,
    BOX_POINT_SENSOR,
    BOX_REWARD_NAMES,
    box_goal_position,
    box_observation,
    box_rewards,
)
from instinct_mj.tasks.acp.mdp.commands import yaw_of_quat
from .hindsight import HoiHindsightReplay
from .hoi_collect import AcpBoxCollector
from .hoi_planner import HoiAttentionContactPlanner
from .hoi_stage2 import BoxSurface, HoiEpisodeRecorder, HoiPlannerTrainer, merge_contacts
from .hoi_warm_start import compensate_offline_norm, expand_flat_actor
from .hoi_world_model import (
    BoxContactSpheres,
    MultiObjectWorldModel,
    hoi_object_contact_bce,
    hoi_object_wm_loss,
    object_invariant_features,
    unflatten_object_state,
)
from .layout import flatten_proprio_history
from .mdp import NUM_J
from .motion import NUM_CONTACT
from .planner import CONTACT_LINKS, NUM_POINTS
from .runner import ACPRunner, PLANNER_PROPRIO, POLICY_OBS_DIM


class BoxImagination(NamedTuple):
    state: tuple[torch.Tensor, ...]
    valid: torch.Tensor
    props: torch.Tensor
    goal: torch.Tensor


class AcpBoxRunner(AcpBoxCollector):
    """Reuse the ACP update loop with joint robot/box dynamics and goal rewards."""

    auxiliary_obs_dim = auxiliary_critic_dim = BOX_OBSERVATION_DIM
    planner_trainer_cls = HoiPlannerTrainer
    learn = ACPRunner.learn

    def __init__(self, env, train_cfg, log_dir=None, device="cuda:0"):
        self.box_cfg = env.unwrapped.cfg.box
        super().__init__(env, train_cfg, log_dir, device, box_cfg=self.box_cfg)
        if self.planner is not None:
            self.surface = BoxSurface(self.box_props[0, 0, :3], self.cfg["obj_points_per_face"])
        policy = tuple(self.obs_format["policy"])
        if self.has_depth:
            if "hoi_box" in policy or self.has_tracker_scan or policy[-3:] != ("contact_targets", "goal_command", "depth_image"):
                raise ValueError("Depth box policy must omit box state and tracker scan and end with targets, goal and depth.")
            self.auxiliary_obs_dim = 0
        elif policy[-1] != "hoi_box":
            raise ValueError("Single-box ACP expects the hoi_box term last in the policy group.")

    def setup_training(self):
        c = self.cfg
        if c["term_source"] != "analytic":
            raise ValueError("Single-box ACP requires analytic termination.")
        if self.has_depth and min(c["latent_windows"], c["latent_recon_images"]) < 1:
            raise ValueError("Depth training requires positive latent window and reconstruction batch sizes.")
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
        if c.get("freeze_hoi_wm", False):
            # RunningNorm.update checks this limit for both immediate and deferred updates.
            self.wm.in_norm.max_count = 0
        actor_checkpoint = c.get("hoi_warm_start_actor")
        if actor_checkpoint and self.resume_path is None:
            path = Path(actor_checkpoint).expanduser()
            static = torch.load(path, map_location="cpu", weights_only=True)
            columns, old_dim = None, POLICY_OBS_DIM
            if self.has_depth:
                old_dim = static["policy_normalizer_state_dict"]["_mean"].shape[-1]
                if old_dim not in (POLICY_OBS_DIM, POLICY_OBS_DIM + BOX_OBSERVATION_DIM):
                    raise ValueError("Depth warm start requires a flat or box heightmap actor.")
                # Retain proprioception, contact targets and motion goal, dropping scan and box.
                columns = torch.cat((torch.arange(self.targets_slice.start),
                                     torch.arange(POLICY_OBS_DIM - (self.depth_start - self.targets_slice.start), POLICY_OBS_DIM)))
            self.static_actor_action_error = expand_flat_actor(
                self.ac, self.pol_norm, static, old_dim, self.obs, shared_columns=columns,
            )
            print(f"[hoi] Warm-started shared actor inputs and normalizer from {path}, "
                  f"max action difference {self.static_actor_action_error:.3g}", flush=True)

    def make_planner(self, device, checkpoint):
        planner = HoiAttentionContactPlanner().to(device)
        if checkpoint:
            state = torch.load(Path(checkpoint).expanduser(), map_location=device, weights_only=True)
            state = state.get("planner_state_dict", state)
            if "source_embed.weight" in state:
                planner.load_state_dict(state)
            else:
                planner.load_from_static_planner(state)
        return planner

    def prepare_planner(self):
        # forward_hoi uses masked attention, not the terrain-only compiled callable.
        if self.cfg["hoi_object_min_segment"] < 1:
            raise ValueError("hoi_object_min_segment must be positive")

    def setup_planner_replay(self):
        self.recorder = HoiEpisodeRecorder(self.N, self.unwrapped.max_episode_length + 1, self.device)
        self.replay = HoiHindsightReplay(
            self.cfg["planner_replay_capacity"], len(self.surface.points), device=self.device, track_source=True,
        )
        self.contact_orders = {}
        for key in ("acp_contact_forces", "acp_contact_points", BOX_POINT_SENSOR):
            names = [n.rsplit("/", 1)[-1] for n in self.unwrapped.scene[key].primary_names]
            self.contact_orders[key] = [names.index(link) for link in CONTACT_LINKS]

    def contact_measurement(self, link_pos, fresh, link_rot=None):
        scene = self.unwrapped.scene

        def read(sensor, order, point_key):
            data = scene[point_key].data
            ids = self.contact_orders[point_key]
            # Use simultaneous net force and max-force point. A substep peak can
            # belong to an earlier collision for which the point is no longer valid.
            force = sensor.data.force.reshape(self.N, -1, 3)[:, order]
            return force, data.pos.reshape(self.N, -1, 3)[:, ids], data.found.reshape(self.N, -1)[:, ids] > 0

        terrain = read(scene["acp_contact_forces"], self.contact_orders["acp_contact_forces"], "acp_contact_points")
        box = read(self.box_sensor, self.box_contact_order, BOX_POINT_SENSOR)
        return merge_contacts(terrain, box, fresh, self.cfg["hoi_contact_force_threshold"])

    @torch.no_grad()
    def record_step(self, obs_pre, planner_obs_pre, est_pos, est_yaw, force_z, contact_pos, f, phase, ctx=None):
        force, on_box = force_z
        features, positions, valid = self.surface(
            (est_pos, est_yaw), unflatten_object_state(ctx["obj_s"]), ctx["obj_valid"],
        )
        clip = self.motion.clip_id[f]
        progress = ((f - self.motion.clip_start[clip]).float() + phase) / (self.motion.clip_len[clip] - 1).float()
        self.recorder.step(
            proprio=obs_pre[:, :PLANNER_PROPRIO], goal=obs_pre[:, self.goal_slice],
            points=planner_obs_pre.reshape(self.N, NUM_POINTS, 3), obj_points_feat=features,
            obj_points_pos=positions, obj_points_valid=valid, force=force, on_object=on_box,
            contact=contact_pos, pelvis=est_pos, yaw=est_yaw, phase=progress,
        )

    def record_episodes(self, done_ids, stats):
        episodes, samples = self.recorder.finish(
            done_ids, self.replay, success_only=self.cfg["planner_success_only"],
            threshold=self.cfg["hoi_contact_force_threshold"], object_min_segment=self.cfg["hoi_object_min_segment"],
        )
        stats["rec_episodes"].append(float(episodes))
        stats["rec_samples"].append(float(samples))

    def _decode_hoi(self, proprio, goal, points, pose, obj, valid):
        features, positions, mask = self.surface(pose, obj, valid)
        out = self.planner.forward_hoi(proprio, goal, points, features, mask)
        return self.planner.decode_hoi(out, points, positions)

    def real_planner_targets(self, obs, points):
        sensor = self.unwrapped.scene["height_scanner"]
        pose = sensor.estimated_pos_w, yaw_of_quat(sensor.estimated_quat_w)
        return self._decode_hoi(obs[:, :PLANNER_PROPRIO], obs[:, self.goal_slice], points, pose,
                                unflatten_object_state(self.box_state()), self.box_valid)

    @torch.no_grad()
    def _plan(self, o_hist, scan, goal_noisy, eta_obs, *, observation_only=False, pose=None, aux=None):
        points = self.mdp.planner_points(scan)
        tgt, valid = self._decode_hoi(flatten_proprio_history(o_hist), goal_noisy, points, pose, aux.state, aux.valid)
        return tgt, valid, torch.rand(len(points), device=self.device) < eta_obs

    def make_world_model(self, context_dim):
        spheres = BoxContactSpheres.simplified_g1() if self.cfg.get("object_contact_spheres", False) else None
        calibrate = self.cfg.get("calibrate_contact_geometry", False)
        return MultiObjectWorldModel(
            context_dim, NUM_CONTACT, self.mdp.xi_dim, self.z_dim, max_objects=1,
            num_joints=NUM_J, object_velocity_gate=self.cfg["object_velocity_gate"],
            decoupled_object_dynamics=self.cfg.get("decoupled_object_dynamics", False),
            contact_kinematics=self.kin if spheres is not None or calibrate or self.cfg.get("object_contact_geometry", False) else None,
            contact_spheres=spheres,
            calibrate_contact_geometry=calibrate,
        ).to(self.device)

    def warm_start_world_model(self, checkpoint):
        path = Path(checkpoint).expanduser()
        state = torch.load(path, map_location=self.device, weights_only=True)
        if "wm" in state and "obj_free_net.0.weight" in state["wm"]:
            for key in ("xi_mean", "xi_scale"):
                torch.testing.assert_close(state[key], getattr(self.mdp, key))
            state = state["wm"]
        if "obj_free_net.0.weight" in state:
            if not self.wm.decoupled_object_dynamics:
                raise ValueError("Enable decoupled_object_dynamics to load a decoupled HOI world model.")
            # Offline RunningNorm has no scan floor. Keep the runner's configured
            # height-scan bounds while loading all learned statistics strictly.
            offline_norm = "in_norm.floor" not in state and hasattr(self.wm.in_norm, "floor")
            if offline_norm:
                state["in_norm.floor"] = self.wm.in_norm.floor.clone()
            self.wm.load_hoi_weights(state)
            if offline_norm:
                compensate_offline_norm(self.wm)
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
        # Keep sampling, replay diagnostics and RNG consumption identical in frozen runs.
        frozen = self.cfg.get("freeze_hoi_wm", False)
        with torch.set_grad_enabled(not frozen):
            return self._box_wm_batch(frozen)

    def _box_wm_batch(self, frozen):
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
        z, latents = None, []
        if self.has_depth:
            k = c["wm_window"]
            batch = min(c["latent_windows"], len(window["env"]))
            depth0, depth1, recon_in, recon_tgt = self.buffer.window_depths(
                window["age0"], window["env"], k, batch, min(c["latent_recon_images"], batch * k),
            )
            z, target = self._depth_targets(depth0, depth1, window["mask"], update_stats=not frozen)
        supervise_geometry = self.wm.calibrate_contact_geometry
        for i in range(c["wm_window"]):
            action, prev = window["a"][:, i], window["a_prev"][:, i]
            context = self.wm_context(state, action, prev, xi)
            prediction = self.wm.step_hoi(
                state, obj, window["obj_valid"][:, i], window["obj_props"][:, i], self.mdp.pad(action), xi, context,
                z=z, return_geometry=supervise_geometry,
            )
            state, obj, terrain, contact, z = prediction[:5]
            if self.has_depth:
                latents.append(z)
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
        logits = torch.stack(box_contacts, 1)
        contact_bce = F.binary_cross_entropy_with_logits(logits, window["contact_obj"], reduction="none")
        contact_valid = valid.any(-1)
        count = contact_valid.sum().clamp_min(1)
        box_bce = (contact_bce.mean(-1) * contact_valid).sum() / count
        gate_bce = (hoi_object_contact_bce(logits, window["contact_obj"]) * contact_valid).sum() / count
        loss = robot_loss + c["obj_wm_loss_weight"] * box_loss + c["obj_contact_loss_weight"] * box_bce
        loss = loss + c.get("object_gate_bce_weight", 0.5) * gate_bce
        if supervise_geometry:
            aux = F.binary_cross_entropy_with_logits(
                torch.stack(geometry_contacts, 1), window["contact_obj"], reduction="none"
            )
            geo_bce = (aux.mean(-1) * contact_valid).sum() / count
            loss = loss + c.get("geometry_bce_weight", 0.25) * geo_bce
        metrics = {}
        if self.has_depth:
            latent, last, recon = self._depth_losses(torch.stack(latents, 1), target, window["mask"], recon_in, recon_tgt)
            loss = loss + c["latent_weight"] * latent + c["latent_recon_weight"] * recon
            metrics.update(latent=latent.detach(), latent_k=last, recon=recon.detach())
        if not frozen:
            self.opt_wm.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.wm_params, 1.0, error_if_nonfinite=True)
            self.opt_wm.step()
        self.last_object_losses = {"box_loss": box_loss.detach(), "box_bce": box_bce.detach(), "gate_bce": gate_bce.detach()}
        if supervise_geometry:
            self.last_object_losses["geometry_bce"] = geo_bce.detach()
        if self.writer is not None:
            for name, value in self.last_object_losses.items():
                self.writer.add_scalar(f"hoi/{name}", value, self.it)
        return {"wm": loss.detach(), "wm8": last_error.detach().mean(), "bce": terrain_bce.detach(), **metrics}

    def start_imagination_aux(self, start):
        return BoxImagination(unflatten_object_state(start["obj_s"]), start["obj_valid"], start["obj_props"], start["obj_goal"])

    def imagination_aux_obs(self, state, aux):
        return box_observation(state, aux.state, aux.valid, aux.props, aux.goal)

    def imagine_aux_step(self, state, fk, action, previous_action, xi_n, aux, z=None):
        context = self.wm_context(state, action, previous_action, xi_n, fk=fk)
        robot, obj, terrain_logits, _, z1 = self.wm.step_hoi(
            state, aux.state, aux.valid, aux.props, self.mdp.pad(action), xi_n, context, z=z,
        )
        hard = self.mdp.joint_violation(robot[4])[1]
        step = (action, robot, self.fk_all(robot), terrain_logits, hard)
        return (*step, z1) if self.has_depth else step, aux._replace(state=obj)

    def imagination_aux_objective(self, rollout):
        aux0, *future = rollout["aux_history"]
        n = len(future)
        obj = tuple(torch.cat(parts, 0) for parts in zip(*(aux.state for aux in future)))
        valid, props, goal = (x.repeat(n, *([1] * (x.ndim - 1))) for x in (aux0.valid, aux0.props, aux0.goal))
        terms = {name: value * self.box_reward_weights[name] for name, value in box_rewards(obj, goal, valid).items()}
        reward = sum(terms.values()) * self.mdp.dt
        robot = tuple(torch.cat(parts, 0) for parts in zip(*rollout["Ss"]))
        return reward, terms, self.imagination_aux_obs(rollout["S0"], aux0), box_observation(robot, obj, valid, props, goal)
