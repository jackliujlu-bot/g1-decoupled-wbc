"""Observations, rewards, and terminations for GR00T Decoupled WBC (G1 29-DoF)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_mul, quat_conjugate

from .g1_wbc_robot import (
    G1_29DOF_JOINT_NAMES,
    G1_GEAR_WBC_DEFAULT_ANGLES_15,
    LOWER_BODY_AND_WAIST_JOINTS,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


def _get_29dof_joint_ids(env: ManagerBasedRlEnv, asset_name: str = "robot") -> torch.Tensor:
    cache_key = f"_g1_29dof_ids_{asset_name}"
    ids = getattr(env, cache_key, None)
    if ids is None:
        robot: Entity = env.scene[asset_name]
        jids, _ = robot.find_joints(G1_29DOF_JOINT_NAMES, preserve_order=True)
        assert len(jids) == 29, f"Expected 29 joints, got {len(jids)}"
        ids = torch.tensor(jids, device=env.device, dtype=torch.long)
        setattr(env, cache_key, ids)
    return ids


def _get_lower15_joint_ids(env: ManagerBasedRlEnv, asset_name: str = "robot") -> torch.Tensor:
    cache_key = f"_g1_lower15_ids_{asset_name}"
    ids = getattr(env, cache_key, None)
    if ids is None:
        robot: Entity = env.scene[asset_name]
        jids, _ = robot.find_joints(LOWER_BODY_AND_WAIST_JOINTS, preserve_order=True)
        assert len(jids) == 15, f"Expected 15 lower+waist joints, got {len(jids)}"
        ids = torch.tensor(jids, device=env.device, dtype=torch.long)
        setattr(env, cache_key, ids)
    return ids


def _get_default_angles_29(env: ManagerBasedRlEnv) -> torch.Tensor:
    cache_key = "_g1_default_angles_29"
    d = getattr(env, cache_key, None)
    if d is None:
        arr = list(G1_GEAR_WBC_DEFAULT_ANGLES_15) + [0.0] * 14
        d = torch.tensor(arr, device=env.device, dtype=torch.float32)
        setattr(env, cache_key, d)
    return d


def _get_torso_body_id(env: ManagerBasedRlEnv, asset_name: str = "robot") -> int:
    cache_key = f"_g1_torso_body_id_{asset_name}"
    bid = getattr(env, cache_key, None)
    if bid is None:
        robot: Entity = env.scene[asset_name]
        bids, _ = robot.find_bodies(("torso_link",))
        bid = int(bids[0])
        setattr(env, cache_key, bid)
    return bid


def _get_foot_body_ids(env: ManagerBasedRlEnv, asset_name: str = "robot") -> torch.Tensor:
    cache_key = f"_g1_foot_body_ids_{asset_name}"
    ids = getattr(env, cache_key, None)
    if ids is None:
        robot: Entity = env.scene[asset_name]
        bids, _ = robot.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True)
        ids = torch.tensor(bids, device=env.device, dtype=torch.long)
        setattr(env, cache_key, ids)
    return ids


def _quat_to_euler_xyz(q: torch.Tensor) -> torch.Tensor:
    """Convert wxyz quaternion (..., 4) to roll, pitch, yaw (..., 3)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    sinp = torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = torch.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp)
    return torch.stack([roll, pitch, yaw], dim=-1)


def _torso_rpy_in_heading_frame(env: ManagerBasedRlEnv, asset_name: str = "robot") -> torch.Tensor:
    """Torso roll, pitch, and relative yaw (torso yaw - pelvis yaw)."""
    robot: Entity = env.scene[asset_name]
    torso_id = _get_torso_body_id(env, asset_name)
    pelvis_q = robot.data.root_link_quat_w
    torso_q = robot.data.body_link_quat_w[:, torso_id, :]

    pelvis_euler = _quat_to_euler_xyz(pelvis_q)
    # Build heading-only quaternion for pelvis yaw
    half_yaw = 0.5 * pelvis_euler[:, 2]
    heading_q = torch.zeros_like(pelvis_q)
    heading_q[:, 0] = torch.cos(half_yaw)
    heading_q[:, 3] = torch.sin(half_yaw)

    torso_in_heading = quat_mul(quat_conjugate(heading_q), torso_q)
    return _quat_to_euler_xyz(torso_in_heading)


# ============================================================================
# Observations (Strictly aligned with GR00T G1GearWbcPolicy: 86-dim per frame)
# ============================================================================


def gear_wbc_single_frame_obs(
    env: ManagerBasedRlEnv,
    command_name: str = "wbc_cmd",
    add_noise: bool = True,
) -> torch.Tensor:
    """Exact 86-dim single-frame observation matching G1GearWbcPolicy.compute_observation().

    Layout:
      [0:3]   loco_cmd * [2.0, 2.0, 0.5]
      [3:4]   height_cmd
      [4:7]   rpy_cmd (roll, pitch, yaw)
      [7:10]  base_ang_vel_b * 0.5
      [10:13] projected_gravity_b
      [13:42] (q_29 - default_29) * 1.0
      [42:71] dq_29 * 0.05
      [71:86] last_action_15
    Total = 86 dims. With history_length=6 -> 516 dims (oldest to newest).
    Zero privileged information leakage.
    """
    robot: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)  # (N, 7)

    cmd_scale = torch.tensor([2.0, 2.0, 0.5], device=env.device)
    scaled_loco = cmd[:, 0:3] * cmd_scale
    height_cmd = cmd[:, 3:4]
    rpy_cmd = cmd[:, 4:7]

    # Pelvis body-frame angular velocity & projected gravity
    ang_vel_b = quat_apply_inverse(robot.data.root_link_quat_w, robot.data.root_link_ang_vel_w)
    proj_grav = robot.data.projected_gravity_b

    jids_29 = _get_29dof_joint_ids(env)
    defaults_29 = _get_default_angles_29(env)
    qj = robot.data.joint_pos[:, jids_29] - defaults_29
    dqj = robot.data.joint_vel[:, jids_29]

    if add_noise:
        # Episode-level constant joint encoder bias (+/-0.02 rad) for Sim2Real robustness
        bias = getattr(env, "_g1_encoder_bias", None)
        if bias is None or bias.shape[0] != env.num_envs:
            bias = torch.empty(env.num_envs, 29, device=env.device).uniform_(-0.02, 0.02)
            setattr(env, "_g1_encoder_bias", bias)
        # Re-sample bias for envs that just reset (episode_length_buf <= 1)
        reset_mask = env.episode_length_buf <= 1
        if torch.any(reset_mask):
            bias[reset_mask] = torch.empty(int(reset_mask.sum()), 29, device=env.device).uniform_(-0.02, 0.02)
        ang_vel_b = ang_vel_b + torch.empty_like(ang_vel_b).uniform_(-0.25, 0.25)
        proj_grav = proj_grav + torch.empty_like(proj_grav).uniform_(-0.06, 0.06)
        qj = qj + bias + torch.empty_like(qj).uniform_(-0.015, 0.015)
        dqj = dqj + torch.empty_like(dqj).uniform_(-1.5, 1.5)

    omega_scaled = ang_vel_b * 0.5
    dqj_scaled = dqj * 0.05
    last_action = env.action_manager.action  # (N, 15)

    obs = torch.cat(
        [
            scaled_loco,
            height_cmd,
            rpy_cmd,
            omega_scaled,
            proj_grav,
            qj,
            dqj_scaled,
            last_action,
        ],
        dim=-1,
    )
    return obs


def critic_privileged_obs(
    env: ManagerBasedRlEnv,
    command_name: str = "wbc_cmd",
    contact_sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
    """Privileged observations for Critic only (never fed to Actor)."""
    robot: Entity = env.scene["robot"]
    lin_vel_b = quat_apply_inverse(robot.data.root_link_quat_w, robot.data.root_link_lin_vel_w)
    base_height = robot.data.root_link_pos_w[:, 2:3]
    torso_rpy = _torso_rpy_in_heading_frame(env)

    sensor: ContactSensor = env.scene[contact_sensor_name]
    contact_found = (sensor.data.found > 0).float()  # (N, 2)
    air_time = sensor.data.current_air_time  # (N, 2)
    contact_force_z = torch.clamp(sensor.data.force[:, :, 2] / 400.0, -2.0, 2.0)  # (N, 2)

    return torch.cat(
        [lin_vel_b, base_height, torso_rpy, contact_found, air_time, contact_force_z],
        dim=-1,
    )


# ============================================================================
# Rewards (Task tracking + Gait naturalness + Anti-reward-hacking + Safety)
# ============================================================================


def track_lin_vel_xy(
    env: ManagerBasedRlEnv, std: float = 0.25, command_name: str = "wbc_cmd"
) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    lin_vel_b = quat_apply_inverse(robot.data.root_link_quat_w, robot.data.root_link_lin_vel_w)
    err = torch.sum(torch.square(cmd - lin_vel_b[:, :2]), dim=-1)
    return torch.exp(-err / (std * std))


def track_ang_vel_z(
    env: ManagerBasedRlEnv, std: float = 0.25, command_name: str = "wbc_cmd"
) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)[:, 2]
    ang_vel_b = quat_apply_inverse(robot.data.root_link_quat_w, robot.data.root_link_ang_vel_w)
    err = torch.square(cmd - ang_vel_b[:, 2])
    return torch.exp(-err / (std * std))


def track_base_height(
    env: ManagerBasedRlEnv, std: float = 0.05, command_name: str = "wbc_cmd"
) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    target_h = env.command_manager.get_command(command_name)[:, 3]
    actual_h = robot.data.root_link_pos_w[:, 2]
    err = torch.square(target_h - actual_h)
    return torch.exp(-err / (std * std))


def track_torso_rpy(
    env: ManagerBasedRlEnv, std: float = 0.15, command_name: str = "wbc_cmd"
) -> torch.Tensor:
    target_rpy = env.command_manager.get_command(command_name)[:, 4:7]
    actual_rpy = _torso_rpy_in_heading_frame(env)
    err = torch.sum(torch.square(target_rpy - actual_rpy), dim=-1)
    return torch.exp(-err / (std * std))


def pelvis_flat_orientation_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    return torch.sum(torch.square(robot.data.projected_gravity_b[:, :2]), dim=-1)


def lin_vel_z_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    lin_vel_b = quat_apply_inverse(robot.data.root_link_quat_w, robot.data.root_link_lin_vel_w)
    return torch.square(lin_vel_b[:, 2])


def ang_vel_xy_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    ang_vel_b = quat_apply_inverse(robot.data.root_link_quat_w, robot.data.root_link_ang_vel_w)
    return torch.sum(torch.square(ang_vel_b[:, :2]), dim=-1)


def feet_air_time_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "wbc_cmd",
    threshold_min: float = 0.30,
    threshold_max: float = 0.55,
) -> torch.Tensor:
    """Strongly reward natural swing air-time (0.30-0.50s) and heavily penalize rapid <0.28s taps."""
    sensor: ContactSensor = env.scene[sensor_name]
    cmd = env.command_manager.get_command(command_name)[:, :3]
    is_moving = (torch.norm(cmd, dim=-1) >= 0.08).float()

    first_contact = sensor.data.last_air_time > 0.0
    in_contact = sensor.data.found > 0
    just_landed = in_contact & (sensor.data.current_contact_time <= env.step_dt * 1.5) & first_contact
    air_t = torch.clamp(sensor.data.last_air_time, 0.0, threshold_max)
    # Heavy penalty for rapid <0.28s taps (pushes cadence into 2.4-3.4 Hz); strong reward for 0.30-0.50s
    delta = torch.where(
        air_t < 0.28,
        -0.8 - 5.0 * (0.28 - air_t),
        torch.clamp(air_t - 0.28, 0.0, 0.22) * 3.5,
    )
    rew = torch.sum(delta * just_landed.float(), dim=-1)
    return rew * is_moving


def feet_symmetry_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "wbc_cmd",
) -> torch.Tensor:
    """Penalize left-right asymmetry in air/contact durations (blocks limping reward hacking)."""
    sensor: ContactSensor = env.scene[sensor_name]
    cmd = env.command_manager.get_command(command_name)[:, :3]
    is_moving = (torch.norm(cmd, dim=-1) >= 0.08).float()

    air_diff = torch.abs(sensor.data.last_air_time[:, 0] - sensor.data.last_air_time[:, 1])
    contact_diff = torch.abs(sensor.data.last_contact_time[:, 0] - sensor.data.last_contact_time[:, 1])
    return (torch.clamp(air_diff, 0.0, 0.5) + torch.clamp(contact_diff, 0.0, 0.5)) * is_moving


def both_feet_air_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
    """Penalize flight phase (both feet off ground simultaneously) to prevent hopping."""
    sensor: ContactSensor = env.scene[sensor_name]
    n_contacts = torch.sum((sensor.data.found > 0).float(), dim=-1)
    return (n_contacts == 0.0).float()


def lower_torque_saturation_penalty(
    env: ManagerBasedRlEnv, soft_ratio: float = 0.72
) -> torch.Tensor:
    """Penalize per-joint torque exceeding soft_ratio * peak_limit (keeps ankle/knee well below 5% sat)."""
    robot: Entity = env.scene["robot"]
    torques = torch.abs(robot.data.actuator_force[:, :15])
    limits = torch.tensor(
        [88, 139, 88, 139, 50, 50, 88, 139, 88, 139, 50, 50, 88, 50, 50],
        device=env.device,
        dtype=torch.float32,
    )
    excess = torch.clamp(torques / limits - soft_ratio, min=0.0)
    return torch.sum(torch.square(excess), dim=-1)


def lower_dof_vel_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize excessive lower-body joint velocity to discourage high-frequency leg oscillation."""
    robot: Entity = env.scene["robot"]
    lower_ids = _get_lower15_joint_ids(env)[:12]
    return torch.sum(torch.square(robot.data.joint_vel[:, lower_ids]), dim=-1)


def gait_phase_contact_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "wbc_cmd",
) -> torch.Tensor:
    """Encourage symmetric alternating L/R stance matching natural ~2.6 steps/s cadence during motion."""
    sensor: ContactSensor = env.scene[sensor_name]
    cmd_term = env.command_manager.get_term(command_name)
    cmd = cmd_term.command[:, :3]
    is_moving = (torch.norm(cmd, dim=-1) >= 0.08).float()

    phase = cmd_term.gait_phase  # [0, 1)
    # L stance in [0, 0.55), R stance in [0.5, 1.0) or [0, 0.05) -> slight double-support overlap
    l_des_contact = (phase < 0.55).float()
    r_des_contact = ((phase >= 0.50) | (phase < 0.05)).float()

    l_act = (sensor.data.found[:, 0] > 0).float()
    r_act = (sensor.data.found[:, 1] > 0).float()

    l_match = 1.0 - torch.abs(l_act - l_des_contact)
    r_match = 1.0 - torch.abs(r_act - r_des_contact)
    return 0.5 * (l_match + r_match) * is_moving


def single_foot_contact_walk(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "wbc_cmd",
) -> torch.Tensor:
    """Encourage alternating single-support gait during walking (prevents double-hop or shuffle)."""
    sensor: ContactSensor = env.scene[sensor_name]
    cmd = env.command_manager.get_command(command_name)[:, :3]
    is_moving = (torch.norm(cmd, dim=-1) >= 0.15).float()
    n_contacts = torch.sum((sensor.data.found > 0).float(), dim=-1)
    return (n_contacts == 1.0).float() * is_moving


def foot_clearance_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "wbc_cmd",
    target_height: float = 0.09,
) -> torch.Tensor:
    """Encourage clear swing-foot lift during walking to avoid foot dragging."""
    robot: Entity = env.scene["robot"]
    sensor: ContactSensor = env.scene[sensor_name]
    cmd = env.command_manager.get_command(command_name)[:, :3]
    is_moving = (torch.norm(cmd, dim=-1) >= 0.10).float()

    foot_ids = _get_foot_body_ids(env)
    foot_pos_z = robot.data.body_link_pos_w[:, foot_ids, 2]  # (N, 2)
    # Ankle roll link is ~0.035m above sole when standing
    sole_z = torch.clamp(foot_pos_z - 0.035, min=0.0)
    foot_vel_xy = torch.norm(robot.data.body_link_lin_vel_w[:, foot_ids, :2], dim=-1)
    in_swing = (sensor.data.found == 0).float()

    clearance_err = torch.square(sole_z - target_height)
    # Remove foot_vel_xy multiplier so policy cannot farm clearance reward by rapid leg flapping
    rew = torch.sum(torch.exp(-clearance_err / (0.04 * 0.04)) * in_swing, dim=-1)
    return rew * is_moving


def foot_slip_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
    """Penalize horizontal velocity of stance foot."""
    robot: Entity = env.scene["robot"]
    sensor: ContactSensor = env.scene[sensor_name]
    foot_ids = _get_foot_body_ids(env)
    in_contact = (sensor.data.found > 0).float()
    foot_vel_xy = torch.norm(robot.data.body_link_lin_vel_w[:, foot_ids, :2], dim=-1)
    return torch.sum(in_contact * torch.square(foot_vel_xy), dim=-1)


def stand_still_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "wbc_cmd",
) -> torch.Tensor:
    """Strong penalty for stepping/drifting/leg motion when velocity command is zero."""
    robot: Entity = env.scene["robot"]
    sensor: ContactSensor = env.scene[sensor_name]
    cmd = env.command_manager.get_command(command_name)[:, :3]
    is_standing = (torch.norm(cmd, dim=-1) < 0.05).float()

    # Penalize lifting feet when commanded to stand still
    feet_lifted = torch.sum((sensor.data.found == 0).float(), dim=-1)
    # Penalize lower-body joint velocity when standing
    lower_ids = _get_lower15_joint_ids(env)[:12]
    leg_vel_norm = torch.sum(torch.square(robot.data.joint_vel[:, lower_ids]), dim=-1)
    return is_standing * (feet_lifted * 1.2 + leg_vel_norm * 0.02)


def feet_distance_penalty(
    env: ManagerBasedRlEnv, min_dist: float = 0.16, max_dist: float = 0.42
) -> torch.Tensor:
    """Keep feet at natural lateral distance (prevent crossing or wide-stance hacking)."""
    robot: Entity = env.scene["robot"]
    foot_ids = _get_foot_body_ids(env)
    pos_l = robot.data.body_link_pos_w[:, foot_ids[0], :]
    pos_r = robot.data.body_link_pos_w[:, foot_ids[1], :]
    diff_b = quat_apply_inverse(robot.data.root_link_quat_w, pos_l - pos_r)
    lat_dist = torch.abs(diff_b[:, 1])
    too_close = torch.clamp(min_dist - lat_dist, min=0.0)
    too_far = torch.clamp(lat_dist - max_dist, min=0.0)
    return too_close + too_far


def lower_joint_deviation_l1(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Gentle regularization on hip_roll & ankle_roll (do NOT penalize hip_yaw so turning is free)."""
    robot: Entity = env.scene["robot"]
    lower_ids = _get_lower15_joint_ids(env)
    # Indices within lower15: hip_roll(1,7), ankle_roll(5,11)
    reg_idx = lower_ids[[1, 5, 7, 11]]
    return torch.sum(torch.abs(robot.data.joint_pos[:, reg_idx]), dim=-1)


def action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    return torch.sum(
        torch.square(env.action_manager.action - env.action_manager.prev_action), dim=-1
    )


def lower_dof_torques_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    lower_ids = _get_lower15_joint_ids(env)
    # Use actuator_force (first 15 actuators correspond to lower15 or match joint_ids)
    # joint_pos_target - joint_pos PD proxy or actuator_force on lower joints
    torques = robot.data.actuator_force[:, :15]
    return torch.sum(torch.square(torques), dim=-1)


def lower_dof_acc_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    lower_ids = _get_lower15_joint_ids(env)
    return torch.sum(torch.square(robot.data.joint_acc[:, lower_ids]), dim=-1)


def lower_dof_pos_limits(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    lower_ids = _get_lower15_joint_ids(env)
    q = robot.data.joint_pos[:, lower_ids]
    soft_lim = robot.data.soft_joint_pos_limits[:, lower_ids, :]
    out_low = torch.clamp(soft_lim[:, :, 0] - q, min=0.0)
    out_high = torch.clamp(q - soft_lim[:, :, 1], min=0.0)
    return torch.sum(out_low + out_high, dim=-1)


def self_collision_cost(
    env: ManagerBasedRlEnv, sensor_name: str = "self_collision", force_threshold: float = 10.0
) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    force_mag = torch.norm(sensor.data.force, dim=-1)
    return torch.sum((force_mag > force_threshold).float(), dim=-1)


def is_alive_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (~env.termination_manager.terminated).float()


# ============================================================================
# Terminations
# ============================================================================


def bad_orientation(env: ManagerBasedRlEnv, limit_angle: float = 1.0) -> torch.Tensor:
    """Terminate if pelvis tilts beyond limit_angle (rad)."""
    robot: Entity = env.scene["robot"]
    return torch.acos(torch.clamp(-robot.data.projected_gravity_b[:, 2], -1.0, 1.0)) > limit_angle


def base_height_below(env: ManagerBasedRlEnv, min_height: float = 0.35) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    return robot.data.root_link_pos_w[:, 2] < min_height
