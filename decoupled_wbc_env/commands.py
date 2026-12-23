"""Command generator for GR00T Decoupled WBC: loco_cmd + height_cmd + rpy_cmd + decoupled upper-body motion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .g1_wbc_robot import UPPER_BODY_ARM_JOINTS

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


@dataclass(kw_only=True)
class DecoupledWbcCommandCfg(CommandTermCfg):
    """Configuration for Decoupled WBC multi-modal command generator."""

    entity_name: str = "robot"

    @dataclass
    class Ranges:
        lin_vel_x: tuple[float, float] = (-0.6, 1.2)
        lin_vel_y: tuple[float, float] = (-0.5, 0.5)
        ang_vel_z: tuple[float, float] = (-1.0, 1.0)
        base_height_stand: tuple[float, float] = (0.54, 0.76)
        base_height_walk: tuple[float, float] = (0.66, 0.76)
        torso_roll: tuple[float, float] = (-0.20, 0.20)
        torso_pitch: tuple[float, float] = (-0.20, 0.30)
        torso_yaw: tuple[float, float] = (-0.35, 0.35)

    ranges: Ranges = field(default_factory=Ranges)
    rel_standing_envs: float = 0.20
    rel_pure_turn_envs: float = 0.20  # Dedicated in-place turning envs
    rel_nominal_height: float = 0.55
    rel_nominal_rpy: float = 0.65
    nominal_height: float = 0.74
    gait_period_s: float = 0.76  # ~2.6 steps/s natural humanoid cadence
    upper_body_resample_interval_s: tuple[float, float] = (2.0, 4.5)
    upper_body_max_speed: float = 2.0  # rad/s smooth interpolation
    rel_upper_body_active: float = 0.75  # 75% envs move arms independently

    def build(self, env: ManagerBasedRlEnv) -> DecoupledWbcCommand:
        return DecoupledWbcCommand(self, env)


# Safe random upper-body joint ranges for G1 14-DoF arms (left 7 + right 7)
# [sh_pitch, sh_roll, sh_yaw, elbow, wr_roll, wr_pitch, wr_yaw]
_LEFT_ARM_LOW = [-1.4, -0.1, -1.0, -0.2, -1.0, -0.6, -0.6]
_LEFT_ARM_HIGH = [0.8, 1.3, 1.0, 1.5, 1.0, 0.6, 0.6]
_RIGHT_ARM_LOW = [-1.4, -1.3, -1.0, -0.2, -1.0, -0.6, -0.6]
_RIGHT_ARM_HIGH = [0.8, 0.1, 1.0, 1.5, 1.0, 0.6, 0.6]


class DecoupledWbcCommand(CommandTerm):
    """Generates [vx, vy, vyaw, height_cmd, roll_cmd, pitch_cmd, yaw_cmd] and drives decoupled upper-body arms."""

    cfg: DecoupledWbcCommandCfg

    def __init__(self, cfg: DecoupledWbcCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]

        # Command tensor: [vx, vy, vyaw, height, roll, pitch, yaw] -> dim 7
        self.wbc_cmd = torch.zeros(self.num_envs, 7, device=self.device)
        self.wbc_cmd[:, 3] = cfg.nominal_height
        self.is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.gait_phase = torch.zeros(self.num_envs, device=self.device)

        # Resolve upper body (14-DoF arm) joint indices in entity
        arm_ids, _ = self.robot.find_joints(UPPER_BODY_ARM_JOINTS, preserve_order=True)
        self.upper_joint_ids = torch.tensor(arm_ids, device=self.device, dtype=torch.long)
        self.num_upper_joints = len(arm_ids)
        assert self.num_upper_joints == 14, f"Expected 14 arm joints, got {self.num_upper_joints}"

        self.upper_low = torch.tensor(_LEFT_ARM_LOW + _RIGHT_ARM_LOW, device=self.device)
        self.upper_high = torch.tensor(_LEFT_ARM_HIGH + _RIGHT_ARM_HIGH, device=self.device)

        # Smoothly interpolated upper-body target & goal
        self.upper_goal = torch.zeros(self.num_envs, 14, device=self.device)
        self.upper_current = torch.zeros(self.num_envs, 14, device=self.device)
        self.upper_time_left = torch.zeros(self.num_envs, device=self.device)

        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.wbc_cmd

    def _update_metrics(self) -> None:
        dt = self._env.step_dt
        max_len = self._env.max_episode_length_s
        lin_vel_b = quat_apply_inverse(self.robot.data.root_link_quat_w, self.robot.data.root_link_lin_vel_w)
        ang_vel_b = quat_apply_inverse(self.robot.data.root_link_quat_w, self.robot.data.root_link_ang_vel_w)
        self.metrics["error_vel_xy"] += (
            torch.norm(self.wbc_cmd[:, :2] - lin_vel_b[:, :2], dim=-1) * dt / max_len
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(self.wbc_cmd[:, 2] - ang_vel_b[:, 2]) * dt / max_len
        )
        self.metrics["error_height"] += (
            torch.abs(self.wbc_cmd[:, 3] - self.robot.data.root_link_pos_w[:, 2]) * dt / max_len
        )

    def _resample_upper_body(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        r = torch.rand(n, 14, device=self.device)
        goal = self.upper_low + r * (self.upper_high - self.upper_low)

        # Some envs keep neutral arms (zeros) so policy also handles static arms cleanly
        neutral_mask = torch.rand(n, device=self.device) > self.cfg.rel_upper_body_active
        goal[neutral_mask] = 0.0
        self.upper_goal[env_ids] = goal

        lo, hi = self.cfg.upper_body_resample_interval_s
        self.upper_time_left[env_ids] = torch.empty(n, device=self.device).uniform_(lo, hi)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        r = torch.empty(n, device=self.device)

        # Sample velocities
        self.wbc_cmd[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
        self.wbc_cmd[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
        self.wbc_cmd[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)

        # Zero out small velocities to create clean standing deadzone
        small_vel = torch.norm(self.wbc_cmd[env_ids, :3], dim=-1) < 0.12
        mode_r = torch.rand(n, device=self.device)
        stand_mask = (mode_r < self.cfg.rel_standing_envs) | small_vel
        pure_turn_mask = (~stand_mask) & (mode_r < self.cfg.rel_standing_envs + self.cfg.rel_pure_turn_envs)

        self.is_standing_env[env_ids] = stand_mask
        self.wbc_cmd[env_ids[stand_mask], :3] = 0.0
        # Dedicated in-place turning (vx=0, vy=0, |vyaw| >= 0.35)
        if torch.any(pure_turn_mask):
            pt_ids = env_ids[pure_turn_mask]
            self.wbc_cmd[pt_ids, 0:2] = 0.0
            sign = torch.where(torch.rand(len(pt_ids), device=self.device) < 0.5, -1.0, 1.0)
            mag = torch.empty(len(pt_ids), device=self.device).uniform_(0.35, 1.0)
            self.wbc_cmd[pt_ids, 2] = sign * mag
        self.gait_phase[env_ids] = torch.rand(n, device=self.device)

        # Sample height command
        h_walk = torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.base_height_walk)
        h_stand = torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.base_height_stand)
        height = torch.where(stand_mask, h_stand, h_walk)
        use_nom_h = torch.rand(n, device=self.device) < self.cfg.rel_nominal_height
        height = torch.where(use_nom_h, torch.full_like(height, self.cfg.nominal_height), height)
        self.wbc_cmd[env_ids, 3] = height

        # Sample torso RPY command (mainly during standing or slow walking)
        roll = torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.torso_roll)
        pitch = torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.torso_pitch)
        yaw = torch.empty(n, device=self.device).uniform_(*self.cfg.ranges.torso_yaw)
        use_nom_rpy = (torch.rand(n, device=self.device) < self.cfg.rel_nominal_rpy) | (
            torch.norm(self.wbc_cmd[env_ids, :2], dim=-1) > 0.6
        )
        self.wbc_cmd[env_ids, 4] = torch.where(use_nom_rpy, torch.zeros_like(roll), roll)
        self.wbc_cmd[env_ids, 5] = torch.where(use_nom_rpy, torch.zeros_like(pitch), pitch)
        self.wbc_cmd[env_ids, 6] = torch.where(use_nom_rpy, torch.zeros_like(yaw), yaw)

        # Also initialize upper body target on reset
        self._resample_upper_body(env_ids)

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        dt = self._env.step_dt
        # Advance gait phase (used only in reward shaping, never fed to Actor)
        self.gait_phase = torch.remainder(self.gait_phase + dt / self.cfg.gait_period_s, 1.0)
        self.upper_time_left -= dt
        resample_ids = torch.where(self.upper_time_left <= 0.0)[0]
        if len(resample_ids) > 0:
            self._resample_upper_body(resample_ids)

        # Smoothly interpolate upper body joints with speed limit (simulating InterpolationPolicy)
        max_delta = self.cfg.upper_body_max_speed * dt
        delta = torch.clamp(self.upper_goal - self.upper_current, -max_delta, max_delta)
        self.upper_current = self.upper_current + delta

        # Directly drive upper-body 14 arm joints (decoupled from lower-body RL action!)
        self.robot.set_joint_position_target(self.upper_current, joint_ids=self.upper_joint_ids)
