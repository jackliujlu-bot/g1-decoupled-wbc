"""Environment configuration for GR00T Decoupled WBC (Unitree G1 29-DoF)."""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from . import mdp
from .commands import DecoupledWbcCommandCfg
from .g1_wbc_robot import (
    LOWER_BODY_AND_WAIST_JOINTS,
    get_g1_wbc_robot_cfg,
)


def g1_decoupled_wbc_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create Unitree G1 Decoupled WBC training/play environment config."""

    # Contact sensors (feet ground contact + self-collision)
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=1,
    )

    scene = SceneCfg(
        num_envs=4096,
        env_spacing=2.5,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": get_g1_wbc_robot_cfg()},
        sensors=(feet_ground_cfg, self_collision_cfg),
    )

    # Observations:
    # Actor: exact 86-dim x 6 history frames = 516 dims (matches G1GearWbcPolicy 100%)
    # Critic: clean 86-dim x 6 history + privileged states
    observations = {
        "actor": ObservationGroupCfg(
            terms={
                "gear_wbc_obs": ObservationTermCfg(
                    func=mdp.gear_wbc_single_frame_obs,
                    params={"command_name": "wbc_cmd", "add_noise": not play},
                    history_length=6,
                    flatten_history_dim=True,
                    delay_min_lag=0,
                    delay_max_lag=0 if play else 1,  # 0-20ms Sim2Real control/obs delay DR
                ),
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
        "critic": ObservationGroupCfg(
            terms={
                "gear_wbc_obs": ObservationTermCfg(
                    func=mdp.gear_wbc_single_frame_obs,
                    params={"command_name": "wbc_cmd", "add_noise": False},
                    history_length=6,
                    flatten_history_dim=True,
                ),
                "privileged": ObservationTermCfg(
                    func=mdp.critic_privileged_obs,
                    params={
                        "command_name": "wbc_cmd",
                        "contact_sensor_name": "feet_ground_contact",
                    },
                ),
            },
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }

    # Actions: ONLY lower body (12) + waist (3) = 15 DoF!
    # Upper body (14 DoF) is decoupled and driven by DecoupledWbcCommand.
    actions = {
        "lower_body_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=LOWER_BODY_AND_WAIST_JOINTS,
            scale=0.25,
            use_default_offset=True,
            preserve_order=True,
        )
    }

    commands = {
        "wbc_cmd": DecoupledWbcCommandCfg(
            resampling_time_range=(4.0, 8.0),
            rel_standing_envs=0.20,
            rel_pure_turn_envs=0.20,
            rel_nominal_height=0.50,
            rel_nominal_rpy=0.60,
            nominal_height=0.74,
            gait_period_s=0.76,
            upper_body_resample_interval_s=(2.0, 4.5),
            upper_body_max_speed=2.0,
            rel_upper_body_active=0.75,
        )
    }

    # Domain Randomization (Pre-training alignment checklist)
    foot_geom_names = tuple(
        f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
    )
    events = {
        "reset_base": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
                "velocity_range": {},
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=envs_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.08, 0.08),
                "velocity_range": (-0.05, 0.05),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
        "foot_friction": EventTermCfg(
            func=dr.geom_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=foot_geom_names),
                "operation": "abs",
                "ranges": (0.3, 1.2),
            },
        ),
        "torso_mass": EventTermCfg(
            func=dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                "operation": "add",
                "ranges": (-1.0, 3.0),
            },
        ),
        "base_com": EventTermCfg(
            func=dr.body_com_offset,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                "operation": "add",
                "ranges": {
                    0: (-0.04, 0.04),
                    1: (-0.03, 0.03),
                    2: (-0.04, 0.04),
                },
            },
        ),
        "pd_gains": EventTermCfg(
            func=dr.pd_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
                "kp_range": (0.85, 1.15),
                "kd_range": (0.85, 1.15),
            },
        ),
        "effort_limits": EventTermCfg(
            func=dr.effort_limits,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
                "effort_limit_range": (0.90, 1.10),
            },
        ),
        "push_robot": EventTermCfg(
            func=envs_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 10.0),
            params={
                "velocity_range": {
                    "x": (-0.6, 0.6),
                    "y": (-0.45, 0.45),
                    "yaw": (-0.4, 0.4),
                }
            },
        ),
    }

    # Rewards: balanced tracking + natural gait + strict stand-still + safety
    rewards = {
        "track_lin_vel_xy": RewardTermCfg(
            func=mdp.track_lin_vel_xy,
            weight=2.4,
            params={"std": 0.25, "command_name": "wbc_cmd"},
        ),
        "track_ang_vel_z": RewardTermCfg(
            func=mdp.track_ang_vel_z,
            weight=2.2,
            params={"std": 0.50, "command_name": "wbc_cmd"},
        ),
        "track_base_height": RewardTermCfg(
            func=mdp.track_base_height,
            weight=2.0,
            params={"std": 0.05, "command_name": "wbc_cmd"},
        ),
        "track_torso_rpy": RewardTermCfg(
            func=mdp.track_torso_rpy,
            weight=1.2,
            params={"std": 0.15, "command_name": "wbc_cmd"},
        ),
        "is_alive": RewardTermCfg(
            func=mdp.is_alive_reward,
            weight=0.5,
        ),
        "pelvis_flat": RewardTermCfg(
            func=mdp.pelvis_flat_orientation_l2,
            weight=-2.0,
        ),
        "lin_vel_z": RewardTermCfg(
            func=mdp.lin_vel_z_l2,
            weight=-0.5,
        ),
        "ang_vel_xy": RewardTermCfg(
            func=mdp.ang_vel_xy_l2,
            weight=-0.05,
        ),
        "feet_air_time": RewardTermCfg(
            func=mdp.feet_air_time_reward,
            weight=5.0,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "wbc_cmd",
                "threshold_min": 0.30,
                "threshold_max": 0.55,
            },
        ),
        "feet_symmetry": RewardTermCfg(
            func=mdp.feet_symmetry_penalty,
            weight=-2.5,
            params={"sensor_name": "feet_ground_contact", "command_name": "wbc_cmd"},
        ),
        "both_feet_air": RewardTermCfg(
            func=mdp.both_feet_air_penalty,
            weight=-2.0,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "single_contact": RewardTermCfg(
            func=mdp.single_foot_contact_walk,
            weight=0.35,
            params={"sensor_name": "feet_ground_contact", "command_name": "wbc_cmd"},
        ),
        "foot_clearance": RewardTermCfg(
            func=mdp.foot_clearance_reward,
            weight=0.4,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "wbc_cmd",
                "target_height": 0.10,
            },
        ),
        "foot_slip": RewardTermCfg(
            func=mdp.foot_slip_penalty,
            weight=-0.35,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "stand_still": RewardTermCfg(
            func=mdp.stand_still_penalty,
            weight=-1.0,
            params={"sensor_name": "feet_ground_contact", "command_name": "wbc_cmd"},
        ),
        "feet_distance": RewardTermCfg(
            func=mdp.feet_distance_penalty,
            weight=-1.5,
            params={"min_dist": 0.16, "max_dist": 0.40},
        ),
        "lower_joint_dev": RewardTermCfg(
            func=mdp.lower_joint_deviation_l1,
            weight=-0.12,
        ),
        "action_rate": RewardTermCfg(
            func=mdp.action_rate_l2,
            weight=-0.06,
        ),
        "lower_dof_vel": RewardTermCfg(
            func=mdp.lower_dof_vel_l2,
            weight=-0.004,
        ),
        "torque_saturation": RewardTermCfg(
            func=mdp.lower_torque_saturation_penalty,
            weight=-4.0,
            params={"soft_ratio": 0.70},
        ),
        "dof_torques": RewardTermCfg(
            func=mdp.lower_dof_torques_l2,
            weight=-1.5e-5,
        ),
        "dof_acc": RewardTermCfg(
            func=mdp.lower_dof_acc_l2,
            weight=-1.5e-7,
        ),
        "dof_pos_limits": RewardTermCfg(
            func=mdp.lower_dof_pos_limits,
            weight=-2.0,
        ),
        "self_collisions": RewardTermCfg(
            func=mdp.self_collision_cost,
            weight=-1.0,
            params={"sensor_name": "self_collision", "force_threshold": 10.0},
        ),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
        "bad_orientation": TerminationTermCfg(
            func=mdp.bad_orientation, params={"limit_angle": 1.0}
        ),
        "base_height_low": TerminationTermCfg(
            func=mdp.base_height_below, params={"min_height": 0.35}
        ),
    }

    # Simulation timing strictly aligned with g1_gear_wbc.yaml:
    # simulation_dt = 0.005 (200 Hz), control_decimation = 4 (50 Hz)
    sim = SimulationCfg(
        njmax=300,
        mujoco=MujocoCfg(
            timestep=0.005,
            iterations=10,
            ls_iterations=20,
            ccd_iterations=50,
        ),
        contact_sensor_maxmatch=64,
    )

    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        sim=sim,
        decimation=4,
        episode_length_s=20.0,
        viewer=ViewerConfig(body_name="torso_link"),
    )

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.events.pop("push_robot", None)

    return cfg
